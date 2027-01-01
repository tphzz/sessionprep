"""Reusable Qt widgets for batch-edit workflows.

The table-edit classes here provide a generic
*multi-select → Alt+Shift+combo → apply to all* pattern that works for
**any** QTableWidget with cell-widget dropdowns.  This replicates the behaviour
found in DAWs, where Shift-selecting multiple tracks and Alt-clicking a control
applies the change to all selected tracks.

How it works
------------
``BatchEditTableWidget`` overrides ``selectionCommand()`` to prevent Qt from
clearing a multi-row selection when a persistent-editor cell widget (e.g. a
combo box) receives focus.  Without the override, ``checkPersistentEditorFocus``
calls ``setCurrentIndex`` which triggers ``ClearAndSelect`` — destroying the
selection the user just made.

Usage
-----
1. Inherit your table from ``BatchEditTableWidget`` instead of ``QTableWidget``.
2. Use ``BatchComboBox`` for cell-widget dropdowns.
3. Connect combo signals to ``textActivated`` (not ``currentTextChanged``) so
   that re-selecting the same value still fires the slot — important for
   applying the current value to the rest of the batch.
4. In your changed-slot::

       if combo.batch_mode:
           combo.batch_mode = False
           keys = table.batch_selected_keys()
           # … apply to each key …
           table.restore_selection(keys)

No app-specific dependencies.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import time as _time

from PySide6.QtCore import Qt, QItemSelectionModel, QLocale, QTimer, Signal, QPoint
from PySide6.QtGui import QBrush, QColor, QPainter, QPalette, QTextDocument
from .theme import UI_SANS_FONT_FAMILY
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .theme import COLORS, CONTENT_INSET, argb_to_qcolor as _argb_to_qcolor, normalize_color_name


_SELECTION_COLOR = QColor(42, 109, 181, 160)  # semi-transparent blue


class ProgressPanel(QWidget):
    """Hidden-by-default status label + progress bar panel.

    Used as a bottom strip below content areas for async operations
    (Transfer, Prepare, etc.).  Callers interact via the public API;
    internal widgets are never accessed directly.
    """

    AUTO_HIDE_MS = 2000

    def __init__(self, parent=None, *, horizontal_inset: int = CONTENT_INSET):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "ProgressPanel {"
            f" background-color: {COLORS['bg']};"
            " border-top: 1px solid #444444;"
            "}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(horizontal_inset, CONTENT_INSET, horizontal_inset, CONTENT_INSET)
        layout.setSpacing(3)
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)
        self._label = QLabel("")
        self._label.setStyleSheet(
            f"color: {COLORS['text']}; font-size: 9pt;")
        header_row.addWidget(self._label, 1)
        self._cancel_cb: Callable[[], None] | None = None
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setObjectName("progressPanelCancelButton")
        self._cancel_btn.setFixedHeight(20)
        self._cancel_btn.setStyleSheet(
            "QPushButton {"
            " background-color: #343434; border: 1px solid #555555; border-radius: 3px;"
            f" color: {COLORS['text']}; font-size: 8.5pt; padding: 0px 10px;"
            "}"
            "QPushButton:hover { background-color: #3e3e3e; border-color: #6a6a6a; }"
            "QPushButton:pressed { background-color: #2b2b2b; }"
            "QPushButton:disabled { color: #888888; border-color: #444444; background-color: #2a2a2a; }"
            'QPushButton[keyboardFocus="true"]:focus { border: 2px solid #4499ff; }'
        )
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        header_row.addWidget(self._cancel_btn, 0)
        layout.addLayout(header_row)
        self._bar = QProgressBar()
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(14)
        layout.addWidget(self._bar)
        self.setVisible(False)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._auto_hide)

    def _on_cancel_clicked(self) -> None:
        cb = self._cancel_cb
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setText("Cancelling\u2026")
        if cb is not None:
            cb()

    def start(
        self,
        text: str = "Preparing\u2026",
        *,
        on_cancel: Callable[[], None] | None = None,
        cancelling: bool = False,
    ):
        """Reset bar to 0 and show the panel with *text*."""
        self._hide_timer.stop()
        self._cancel_cb = on_cancel
        self._cancel_btn.setText("Cancelling\u2026" if cancelling else "Cancel")
        self._cancel_btn.setEnabled(not cancelling)
        self._cancel_btn.setVisible(on_cancel is not None)
        self._bar.setValue(0)
        self._label.setText(text)
        self.setVisible(True)

    def clear_cancel(self) -> None:
        """Clear any pending cancel callback and hide the cancel button."""
        self._cancel_cb = None
        self._cancel_btn.setVisible(False)

    def set_message(self, text: str):
        """Update the status label text."""
        self._label.setText(text)

    def set_progress(self, current: int, total: int):
        """Update the progress bar value."""
        self._bar.setMaximum(max(total, 1))
        self._bar.setValue(current)

    def finish(self, text: str, auto_hide: bool = True):
        """Mark operation as complete: fill the bar, show *text*, auto-hide."""
        self._cancel_cb = None
        self._cancel_btn.setVisible(False)
        self._label.setText(text)
        self._bar.setValue(self._bar.maximum())
        if auto_hide:
            self._hide_timer.start(self.AUTO_HIDE_MS)

    def fail(self, text: str, auto_hide: bool = True):
        """Show failure message and optionally auto-hide."""
        self._cancel_cb = None
        self._cancel_btn.setVisible(False)
        self._label.setText(f"Failed: {text}")
        if auto_hide:
            self._hide_timer.start(self.AUTO_HIDE_MS)

    def _auto_hide(self):
        self._cancel_cb = None
        self._cancel_btn.setVisible(False)
        self.setVisible(False)


_STATE_SELECTED = QStyle.StateFlag.State_Selected
_WHITE_COLOR = QColor("#ffffff")
_DEFAULT_SELECTED_BRUSH = QBrush(QColor(42, 109, 181))


class _RowTintDelegate(QStyledItemDelegate):
    """Item delegate that blends selection highlight with row background.

    Qt's style engine uses ``QPalette::Highlight`` when
    ``State_Selected`` is set, ignoring ``backgroundBrush``.
    We therefore *remove* ``State_Selected`` and feed the correct
    pre-blended colour via ``backgroundBrush`` instead.
    """

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if not (option.state & _STATE_SELECTED):
            return

        option.palette.setColor(QPalette.ColorRole.Text, _WHITE_COLOR)
        option.palette.setColor(QPalette.ColorRole.HighlightedText, _WHITE_COLOR)
        option.state &= ~_STATE_SELECTED
        bg = index.data(Qt.BackgroundRole)
        if bg is not None and isinstance(bg, QBrush) and bg.style() != Qt.BrushStyle.NoBrush:
            gc = bg.color()
            sc = _SELECTION_COLOR
            a = sc.alphaF()
            option.backgroundBrush = QBrush(QColor(
                int(sc.red() * a + gc.red() * (1.0 - a)),
                int(sc.green() * a + gc.green() * (1.0 - a)),
                int(sc.blue() * a + gc.blue() * (1.0 - a)),
            ))
        else:
            option.backgroundBrush = _DEFAULT_SELECTED_BRUSH


_SELECTED_ROW_MARKER = "\n/* selected-row foreground */"


def _set_stylesheet_if_changed(widget: QWidget, css: str) -> None:
    if widget.styleSheet() != css:
        widget.setStyleSheet(css)


def _selected_row_css_rule(widget: QWidget) -> str:
    spin_selector = (
        "QAbstractSpinBox:enabled"
        if widget.property("tableNumericEditor")
        else "QAbstractSpinBox"
    )
    return (
        f"QComboBox, {spin_selector}, QToolButton, QPushButton, QLabel"
        " { color: #ffffff; }"
    )


def _sync_label_semantic_html(widget: QWidget, selected: bool) -> None:
    if not isinstance(widget, QLabel):
        return
    original = widget.property("_semantic_html")
    if selected and original is None and widget.textFormat() == Qt.TextFormat.RichText:
        original = widget.text()
        widget.setProperty("_semantic_html", original)
    if original is None:
        return
    if selected:
        document = QTextDocument()
        document.setHtml(original)
        widget.setTextFormat(Qt.TextFormat.PlainText)
        widget.setText(document.toPlainText())
    else:
        widget.setTextFormat(Qt.TextFormat.RichText)
        widget.setText(original)


class BatchEditTableWidget(QTableWidget):
    """QTableWidget that preserves multi-selection across cell-widget clicks.

    **Problem solved:** In ``ExtendedSelection`` mode, clicking a cell widget
    (e.g. a QComboBox) transfers focus to the widget.  Qt's internal
    ``checkPersistentEditorFocus()`` then calls ``setCurrentIndex(index)``
    which delegates to ``selectionCommand(index, event=None)`` and uses the
    returned ``ClearAndSelect`` flags to destroy the multi-row selection.

    **Fix:** Override ``selectionCommand()`` so that when it is called
    without an event (i.e. from a programmatic ``setCurrentIndex``) and
    there is an active multi-row selection, it returns ``NoUpdate`` instead
    of ``ClearAndSelect``.  This means the current-cell indicator moves to
    the combo's row but the selection stays intact.  All user-initiated
    selection changes (clicks, Ctrl+click, Shift+click) still work
    normally because they always supply a real event.

    Subclasses automatically get:
      - ``batch_selected_keys(key_column=0)`` → ``set[str]`` of item texts
      - ``restore_selection(keys, key_column=0)`` → re-selects by key
      - ``apply_row_color(row, color)`` / ``clear_row_color(row)``
      - Selection-blending delegate (installed automatically)
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._selected_widget_rows: set[int] = set()
        self._batch_depth: int = 0
        self._selection_sync_pending: bool = False
        self.setItemDelegate(_RowTintDelegate(self))
        # Sorting remaps persistent selections without selectionChanged.
        model = self.model()
        model.layoutChanged.connect(self._sync_widget_selection)
        model.rowsInserted.connect(self._sync_widget_selection)
        model.rowsRemoved.connect(self._sync_widget_selection)
        model.modelReset.connect(self._sync_widget_selection)

    @contextlib.contextmanager
    def batch_update(self):
        """Defer repaints and intermediate selection syncs during bulk table population."""
        outer = self._batch_depth == 0
        was_enabled = self.updatesEnabled()
        if outer:
            self.setUpdatesEnabled(False)
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if outer:
                if self._selection_sync_pending:
                    self._selection_sync_pending = False
                    self._sync_widget_selection()
                self.setUpdatesEnabled(was_enabled)

    def selectionChanged(self, selected, deselected):
        super().selectionChanged(selected, deselected)
        self._sync_widget_selection()

    def _sync_widget_selection(self, *_args):
        if self._batch_depth > 0:
            self._selection_sync_pending = True
            return
        rows = {index.row() for index in self.selectionModel().selectedIndexes()}
        previous = getattr(self, "_selected_widget_rows", set())
        self._selected_widget_rows = rows
        for row in previous.symmetric_difference(rows):
            if row < self.rowCount():
                self._refresh_cell_selection(row)

    def setCellWidget(self, row, column, widget):
        super().setCellWidget(row, column, widget)
        if widget is not None:
            selected = row in getattr(self, "_selected_widget_rows", set())
            self._refresh_cell_widget_selection(widget, selected)

    def _refresh_cell_widget_selection(self, widget: QWidget, selected: bool) -> None:
        if widget.property("selectedRow") != selected:
            widget.setProperty("selectedRow", selected)
        if widget.property("preserveSemanticHtmlOnSelect"):
            set_selected = getattr(widget, "set_selected", None)
            if callable(set_selected):
                set_selected(selected, force=True)
            return
        current_ss = widget.styleSheet()
        if selected:
            base = current_ss.split(_SELECTED_ROW_MARKER, 1)[0]
            _set_stylesheet_if_changed(
                widget, base + _SELECTED_ROW_MARKER + _selected_row_css_rule(widget)
            )
        elif _SELECTED_ROW_MARKER in current_ss:
            base = current_ss.split(_SELECTED_ROW_MARKER, 1)[0]
            _set_stylesheet_if_changed(widget, base)
        if selected or widget.property("_semantic_html") is not None:
            _sync_label_semantic_html(widget, selected)

    def _refresh_cell_selection(self, row):
        selected = row in getattr(self, "_selected_widget_rows", set())
        for col in range(self.columnCount()):
            widget = self.cellWidget(row, col)
            if widget is not None:
                self._refresh_cell_widget_selection(widget, selected)

    # ── Row colouring ──────────────────────────────────────────────────────

    def apply_row_color(self, row: int, color: QColor | None):
        """Set *color* as the background for every cell in *row*.

        *color* should already be pre-blended / tinted to the desired
        intensity.  Pass ``None`` to clear the row colour.

        Sets ``BackgroundRole`` on ``QTableWidgetItem`` cells and merges
        ``background-color`` into existing stylesheets on cell widgets.
        """
        if color is not None:
            brush = QBrush(color)
            rgb_str = f"rgb({color.red()}, {color.green()}, {color.blue()})"
        else:
            brush = QBrush()
            rgb_str = None
        selected = row in getattr(self, "_selected_widget_rows", set())

        for col in range(self.columnCount()):
            item = self.item(row, col)
            if item:
                item.setBackground(brush)
            w = self.cellWidget(row, col)
            if w is not None:
                self._apply_widget_row_color(w, rgb_str, selected)

    def refresh_widget_row_color(self, row: int, widget: QWidget, color: QColor | None) -> None:
        """Re-apply group tint and selection foreground to a single cell widget."""
        rgb_str = f"rgb({color.red()}, {color.green()}, {color.blue()})" if color is not None else None
        selected = row in getattr(self, "_selected_widget_rows", set())
        self._apply_widget_row_color(widget, rgb_str, selected)

    def _apply_widget_row_color(
        self, widget: QWidget, rgb_str: str | None, selected: bool
    ) -> None:
        base_ss = widget.property("_base_ss")
        if base_ss is None:
            raw_ss = (widget.styleSheet() or "").split(_SELECTED_ROW_MARKER, 1)[0]
            base_ss = raw_ss.split("\n/* analysis-selected-capsule */", 1)[0]
            widget.setProperty("_base_ss", base_ss)

        if rgb_str:
            trimmed = base_ss.rstrip().rstrip("}").rstrip()
            if trimmed:
                tinted_ss = f"{trimmed} background-color: {rgb_str}; }}"
            else:
                tinted_ss = f"{type(widget).__name__} {{ background-color: {rgb_str}; }}"
        else:
            tinted_ss = base_ss

        if widget.property("selectedRow") != selected:
            widget.setProperty("selectedRow", selected)
        if widget.property("preserveSemanticHtmlOnSelect"):
            _set_stylesheet_if_changed(widget, tinted_ss)
            set_selected = getattr(widget, "set_selected", None)
            if callable(set_selected):
                set_selected(selected, force=True)
            return
        final_ss = (
            tinted_ss + _SELECTED_ROW_MARKER + _selected_row_css_rule(widget)
            if selected
            else tinted_ss
        )
        _set_stylesheet_if_changed(widget, final_ss)
        if selected or widget.property("_semantic_html") is not None:
            _sync_label_semantic_html(widget, selected)

    def clear_row_color(self, row: int):
        """Remove any custom background from *row*."""
        self.apply_row_color(row, None)

    # ── Selection preservation ─────────────────────────────────────────────

    def selectionCommand(self, index, event=None):
        """Prevent ``ClearAndSelect`` when a cell widget receives focus.

        ``checkPersistentEditorFocus()`` calls ``setCurrentIndex(index)``
        which in turn calls ``selectionCommand(index, None)``.  The
        ``None`` event distinguishes this programmatic path from real
        user interactions (mouse/keyboard), which always pass an event.

        The guard is restricted to ``ExtendedSelection`` mode so that
        ``restore_selection()`` (which temporarily switches to
        ``MultiSelection``) can accumulate rows without interference.
        """
        if event is None:
            if self.selectionMode() == QTableWidget.ExtendedSelection:
                if len(self.selectionModel().selectedRows()) > 1:
                    return QItemSelectionModel.NoUpdate
        return super().selectionCommand(index, event)

    # ── Public helpers ────────────────────────────────────────────────────

    def batch_selected_keys(self, key_column: int = 0) -> set[str]:
        """Return key texts for all currently selected rows.

        Parameters
        ----------
        key_column:
            Column whose item text serves as the unique row identifier.
        """
        keys: set[str] = set()
        for idx in self.selectionModel().selectedRows():
            item = self.item(idx.row(), key_column)
            if item:
                keys.add(item.text())
        return keys

    def restore_selection(self, keys: set[str], key_column: int = 0):
        """Re-select rows whose *key_column* text is in *keys*.

        Uses the proven pattern of temporarily switching to
        ``MultiSelection`` mode so that ``selectRow()`` accumulates
        rather than replacing the selection.

        Parameters
        ----------
        keys:
            Set of item texts that identify which rows to select.
        key_column:
            Column whose item text is compared against *keys*.
        """
        if not keys:
            return
        self.clearSelection()
        old_mode = self.selectionMode()
        self.setSelectionMode(QTableWidget.SelectionMode.MultiSelection)
        for row in range(self.rowCount()):
            item = self.item(row, key_column)
            if item and item.text() in keys:
                self.selectRow(row)
        self.setSelectionMode(old_mode)


class TableCellComboBox(QComboBox):
    """Combo box for table cells where wheel means table scroll."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def sizeHint(self):
        size = super().sizeHint()
        size.setWidth(max(size.width(),
                          self.fontMetrics().horizontalAdvance(self.currentText()) + 42))
        return size

    def minimumSizeHint(self):
        return self.sizeHint()

    def wheelEvent(self, event):
        """Let table views scroll instead of changing closed cell combos."""
        popup = self.view()
        if popup is not None and popup.isVisible():
            super().wheelEvent(event)
            return
        event.ignore()


class BatchComboBox(TableCellComboBox):
    """QComboBox that detects Alt+Shift on click for batch-edit mode.

    When the user holds **Alt+Shift** while clicking the combo,
    ``batch_mode`` is set to ``True``.  The connected changed-slot can
    inspect this flag to decide whether to apply the new value to all
    selected rows or just the single row.

    After handling the batch, the slot should reset the flag::

        combo.batch_mode = False
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.batch_mode: bool = False

    def mousePressEvent(self, event):
        mods = QApplication.keyboardModifiers()
        self.batch_mode = bool(
            mods & Qt.AltModifier and mods & Qt.ShiftModifier)
        # Also store as Qt dynamic property so it survives sender()
        # wrapper recreation when slots live on mixin classes.
        self.setProperty("_batch_mode", self.batch_mode)
        super().mousePressEvent(event)


class TableCellDoubleSpinBox(QDoubleSpinBox):
    """Double spin box for table cells where wheel means table scroll."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setProperty("tableNumericEditor", True)

    def wheelEvent(self, event):
        event.ignore()


class BatchToolButton(QToolButton):
    """QToolButton that detects Alt+Shift on click for batch-edit mode.

    When the user holds **Alt+Shift** while clicking the button,
    ``batch_mode`` is set to ``True``.  The connected action-slot can
    inspect this flag to decide whether to apply the toggle to all
    selected rows or just the single row.

    After handling the batch, the slot should reset the flag::

        btn.batch_mode = False
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("compactMenu", True)
        self.batch_mode: bool = False

    def sizeHint(self):
        size = super().sizeHint()
        size.setWidth(max(size.width(),
                          self.fontMetrics().horizontalAdvance(self.text()) + 42))
        return size

    def minimumSizeHint(self):
        return self.sizeHint()

    def mousePressEvent(self, event):
        mods = QApplication.keyboardModifiers()
        self.batch_mode = bool(
            mods & Qt.AltModifier and mods & Qt.ShiftModifier)
        # Also store as Qt dynamic property so it survives sender()
        # wrapper recreation when slots live on mixin classes.
        self.setProperty("_batch_mode", self.batch_mode)
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# Grid-based color picker
# ---------------------------------------------------------------------------



def _contrast_text(qc: QColor) -> str:
    """Return '#000000' or '#ffffff' depending on luminance of *qc*."""
    lum = 0.299 * qc.red() + 0.587 * qc.green() + 0.114 * qc.blue()
    return "#000000" if lum > 128 else "#ffffff"


class _ColorCell(QPushButton):
    """One cell in the color grid — shows color name on a colored background."""

    def __init__(self, name: str, argb: str, selected: bool = False,
                 *, hide_text_below_width: int = 0, parent=None):
        super().__init__(name, parent)
        qc = _argb_to_qcolor(argb)
        text_col = _contrast_text(qc)
        rgb = f"rgb({qc.red()}, {qc.green()}, {qc.blue()})"
        self.setFixedSize(75, 36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        border = "2px solid #ffffff" if selected else "1px solid #222"
        self.setStyleSheet(
            f"QPushButton {{"
            f"  background-color: {rgb}; color: {text_col};"
            f"  border: {border}; border-radius: 2px;"
            f"  font-family: {UI_SANS_FONT_FAMILY};"
            f"  font-size: 8pt; padding: 1px 2px;"
            f"  text-align: center;"
            f"}}"
            f"QPushButton:hover {{"
            f"  border: 2px solid #ffffff;"
            f"}}"
        )
        self.color_name = name
        self._hide_text_below_width = hide_text_below_width
        if name:
            self.setToolTip(name)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._hide_text_below_width > 0:
            shown = "" if self.width() < self._hide_text_below_width else self.color_name
            if self.text() != shown:
                self.setText(shown)


class ColorGridPopup(QFrame):
    """Popup frame showing colors in a fixed-column grid."""

    colorSelected = Signal(str)
    closed = Signal()

    COLUMNS = 23

    def __init__(self, colors: list[dict[str, str]],
                 selected_name: str = "",
                 selected_argb: str = "",
                 parent=None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setFrameShape(QFrame.Shape.Box)
        self.setStyleSheet(
            "ColorGridPopup {"
            "  background-color: #181818;"
            "  border: 2px solid #888;"
            "  border-radius: 3px;"
            "}"
        )

        grid = QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(2)

        # Check if selected_name matches any entry
        has_name_match = any(
            e.get("name") == selected_name for e in colors
        ) if selected_name else False

        for i, entry in enumerate(colors):
            name = entry.get("name", "")
            argb = entry.get("argb", "#ff888888")
            row, col = divmod(i, self.COLUMNS)
            # Highlight by name if possible, otherwise by ARGB
            if has_name_match:
                is_selected = bool(name and name == selected_name)
            else:
                is_selected = bool(selected_argb and argb == selected_argb)
            cell = _ColorCell(name, argb, selected=is_selected, parent=self)
            cell.clicked.connect(
                lambda _checked=False, n=name: self._on_pick(n))
            grid.addWidget(cell, row, col)

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)

    def _on_pick(self, name: str):
        self.colorSelected.emit(name)
        self.close()


class ColorPickerButton(QPushButton):
    """Button that shows the current color and opens a grid popup on click.

    Drop-in replacement for the QComboBox color pickers in groups tables.
    """

    colorChanged = Signal(str)

    def __init__(
        self,
        colors: list[dict[str, str]],
        parent=None,
        *,
        initial_color: str = "",
    ):
        super().__init__(parent)
        self._colors = colors
        self._current = normalize_color_name(initial_color, colors) if initial_color else ""
        self._argb_map: dict[str, str] = {
            c["name"]: c.get("argb", "#ff888888") for c in colors
        }
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._show_popup)
        self._last_popup_close = 0.0
        self._dirty_indicator = False
        self._update_appearance()

    def currentColor(self) -> str:
        """Return the currently selected color name."""
        return self._current

    def setCurrentColor(self, name: str):
        """Set the current color by name (no signal emitted)."""
        self._current = normalize_color_name(name, self._colors)
        self._update_appearance()

    def setDirtyIndicator(self, dirty: bool) -> None:
        """Show a small trailing dirty dot, painted vertically centered."""
        dirty = bool(dirty)
        if self._dirty_indicator == dirty:
            return
        self._dirty_indicator = dirty
        self.update()

    def _update_appearance(self):
        """Update button text and background to reflect the current color."""
        argb = self._argb_map.get(self._current)
        if argb:
            qc = _argb_to_qcolor(argb)
            text_col = _contrast_text(qc)
            rgb = f"rgb({qc.red()}, {qc.green()}, {qc.blue()})"
            self.setText(self._current)
            _set_stylesheet_if_changed(
                self,
                f"QPushButton {{"
                f"  background-color: {rgb}; color: {text_col};"
                f"  border: 1px solid #555; border-radius: 2px;"
                f"  font-size: 8pt; padding: 2px 6px;"
                f"  text-align: left;"
                f"}}"
                f"QPushButton:hover {{ border: 1px solid #aaa; }}",
            )
        else:
            self.setText(self._current or "(no color)")
            _set_stylesheet_if_changed(
                self,
                "QPushButton { background-color: #3a3a3a; color: #dddddd;"
                " border: 1px solid #555; border-radius: 2px;"
                " font-size: 8pt; padding: 2px 6px; text-align: left; }"
                "QPushButton:hover { border: 1px solid #aaa; }",
            )

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._dirty_indicator:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#e53935"))
        painter.setPen(Qt.PenStyle.NoPen)
        size = 6
        x = max(6, self.width() - 13)
        y = (self.height() - size) // 2
        painter.drawEllipse(x, y, size, size)
        painter.end()

    def _show_popup(self):
        # Toggle: suppress reopening if popup just closed (Qt.WindowType.Popup
        # auto-closes on outside click before our handler runs)
        if _time.monotonic() - self._last_popup_close < 0.3:
            return
        current_argb = self._argb_map.get(self._current, "")
        popup = ColorGridPopup(self._colors, self._current,
                               selected_argb=current_argb, parent=self)
        popup.colorSelected.connect(self._on_selected)
        popup.closed.connect(self._on_popup_closed)
        popup.adjustSize()
        # Center the popup horizontally on the button
        btn_center = self.mapToGlobal(
            QPoint(self.width() // 2, self.height()))
        popup_x = btn_center.x() - popup.sizeHint().width() // 2
        popup_y = btn_center.y()
        # Clamp to screen bounds
        screen = self.screen()
        if screen:
            geo = screen.availableGeometry()
            popup_w = popup.sizeHint().width()
            popup_h = popup.sizeHint().height()
            popup_x = max(geo.x(), min(popup_x, geo.right() - popup_w))
            popup_y = max(geo.y(), min(popup_y, geo.bottom() - popup_h))
        popup.move(popup_x, popup_y)
        popup.show()

    def _on_popup_closed(self):
        self._last_popup_close = _time.monotonic()

    def _on_selected(self, name: str):
        if name != self._current:
            self._current = name
            self._update_appearance()
            self.colorChanged.emit(name)


def _aspect_limited_grid_height(
    width: int,
    *,
    columns: int,
    row_count: int,
    cell_height: int,
    max_cell_height_to_width: float,
    margins: tuple[int, int, int, int] = (4, 4, 4, 4),
    spacing: int = 1,
) -> int:
    left, top, right, bottom = margins
    horizontal_margins = left + right
    vertical_margins = top + bottom
    column_gaps = max(0, columns - 1) * spacing
    row_gaps = max(0, row_count - 1) * spacing
    usable_width = max(1, width - horizontal_margins - column_gaps)
    cell_width = usable_width / columns
    max_cell_height = max(
        cell_height,
        int(cell_width * max_cell_height_to_width),
    )
    return vertical_margins + row_count * max_cell_height + row_gaps


class ColorGridPanel(QWidget):
    """Embeddable read-only color grid preview.

    Shows colors in a 23-column matrix. Useful as a palette overview
    in preference pages. Call ``set_colors()`` to refresh.
    Cells stretch horizontally to fill available width.
    """

    colorClicked = Signal(int)

    COLUMNS = 23

    def __init__(self, colors: list[dict[str, str]] | None = None,
                 cell_height: int = 22, stretch_vertical: bool = False,
                 max_cell_height_to_width: float | None = None,
                 parent=None):
        super().__init__(parent)
        self._cell_height = cell_height
        self._stretch_vertical = stretch_vertical
        self._max_cell_height_to_width = max_cell_height_to_width
        self._row_count = 0
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(1)
        if colors:
            self._populate(colors)

    def set_colors(self, colors: list[dict[str, str]]):
        """Refresh the grid with a new color list."""
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self._populate(colors)

    def aspect_limited_height_for_width(self, width: int) -> int:
        """Return the grid height allowed by the configured cell aspect cap."""
        if (
            not self._stretch_vertical
            or self._max_cell_height_to_width is None
            or self._row_count <= 0
            or width <= 0
        ):
            return self.sizeHint().height()

        margins = self._layout.contentsMargins()
        return _aspect_limited_grid_height(
            width,
            columns=self.COLUMNS,
            row_count=self._row_count,
            cell_height=self._cell_height,
            max_cell_height_to_width=self._max_cell_height_to_width,
            margins=(
                margins.left(),
                margins.top(),
                margins.right(),
                margins.bottom(),
            ),
            spacing=self._layout.spacing(),
        )

    def minimum_grid_height(self) -> int:
        """Return the grid height using the configured minimum cell height."""
        if self._row_count <= 0:
            return self.sizeHint().height()
        margins = self._layout.contentsMargins()
        return _aspect_limited_grid_height(
            1,
            columns=self.COLUMNS,
            row_count=self._row_count,
            cell_height=self._cell_height,
            max_cell_height_to_width=0.0,
            margins=(
                margins.left(),
                margins.top(),
                margins.right(),
                margins.bottom(),
            ),
            spacing=self._layout.spacing(),
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_aspect_height_cap()

    def _update_aspect_height_cap(self):
        if (
            self._stretch_vertical
            and self._max_cell_height_to_width is not None
            and self._row_count > 0
        ):
            self.setMaximumHeight(self.aspect_limited_height_for_width(self.width()))
        else:
            self.setMaximumHeight(16777215)

    def _populate(self, colors: list[dict[str, str]]):
        from PySide6.QtWidgets import QSizePolicy
        num_rows = 0
        for i, entry in enumerate(colors):
            name = entry.get("name", "")
            argb = entry.get("argb", "#ff888888")
            row, col = divmod(i, self.COLUMNS)
            num_rows = max(num_rows, row + 1)
            cell = _ColorCell(name, argb, hide_text_below_width=44, parent=self)
            if self._stretch_vertical:
                # Override _ColorCell's setFixedSize — allow dynamic sizing
                cell.setMinimumSize(20, self._cell_height)
                cell.setMaximumSize(16777215, 16777215)  # QWIDGETSIZE_MAX
                cell.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            else:
                cell.setFixedHeight(self._cell_height)
                cell.setMinimumWidth(20)
                cell.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            cell.setCursor(Qt.CursorShape.PointingHandCursor)
            cell.clicked.connect(
                lambda _checked=False, idx=i: self.colorClicked.emit(idx))
            self._layout.addWidget(cell, row, col)
        if self._stretch_vertical:
            for r in range(num_rows):
                self._layout.setRowStretch(r, 1)
            for c in range(self.COLUMNS):
                self._layout.setColumnStretch(c, 1)
        self._row_count = num_rows
        self._update_aspect_height_cap()
