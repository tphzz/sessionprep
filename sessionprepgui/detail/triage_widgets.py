"""Native Qt detection-triage header, note popover, menu, and controller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from sessionpreplib.triage import (
    TRIAGE_ACCEPTED,
    TRIAGE_COMMENT_MAX_LENGTH,
    TRIAGE_DAW_WORK,
    TRIAGE_FALSE_DETECTION,
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_DAW_WORK,
    TRIAGE_FILTER_HANDLED,
    TRIAGE_FILTER_OPEN,
    TRIAGE_FIXED,
    TRIAGE_OPEN,
    TRIAGE_STATUS_ORDER,
    VALID_TRIAGE_FILTERS,
    SessionTriageSummary,
    collect_summary_triage_items,
    collect_track_findings,
    compute_session_triage_summary,
    format_daw_work_punch_list,
    resolve_effective_triage,
    set_detection_triage,
)

if TYPE_CHECKING:
    from ..shell import MainWindowShell
    from ..state import WorkspaceState
    from ..tracks.table_controller import TrackTableController
    from .controller import TrackDetailController


# ---------------------------------------------------------------------------
# Visual tokens for per-detection triage status pills
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TriageVisualStyle:
    """Color and glyph tokens for one triage status pill."""

    glyph: str
    label: str
    menu_desc: str
    bg: str
    border: str
    fg: str


TRIAGE_STYLES: dict[str, TriageVisualStyle] = {
    TRIAGE_OPEN: TriageVisualStyle("", "Open", "Unreviewed", "#2d2d2d", "#555555", "#cccccc"),
    TRIAGE_FIXED: TriageVisualStyle("\u2713", "Fixed", "Resolved", "#1d3322", "#44cc44", "#5ce05c"),
    TRIAGE_ACCEPTED: TriageVisualStyle("\u2713", "Accepted", "Intentional", "#1b3133", "#44cccc", "#68dddd"),
    TRIAGE_DAW_WORK: TriageVisualStyle("\u25cf", "DAW Work", "In DAW", "#362914", "#ffaa00", "#ffc044"),
    TRIAGE_FALSE_DETECTION: TriageVisualStyle("\u00d7", "False Detection", "Not an issue", "#282c32", "#7a8a9c", "#c8d2dc"),
}

_HEADER_WRAP_BELOW = 640
_POPOVER_WRAP_BELOW = 440


def triage_pill_text(status: str, *, is_auto_fixed: bool = False) -> str:
    """Return canonical status text with its distinct shape prefix."""
    st = TRIAGE_STYLES.get(status, TRIAGE_STYLES[TRIAGE_OPEN])
    label = "Fixed (auto)" if (status == TRIAGE_FIXED and is_auto_fixed) else st.label
    return f"{st.glyph} {label}" if st.glyph else label


# ---------------------------------------------------------------------------
# Multi-segment QPainter progress bar
# ---------------------------------------------------------------------------


class TriageProgressBar(QWidget):
    """Compact 6 px multi-segment triage progress bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[tuple[int, str]] = []
        self.setFixedHeight(6)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_summary(self, summary: SessionTriageSummary) -> None:
        self._segments = [
            (summary.fixed_count, "#44cc44"),
            (summary.accepted_count, "#44cccc"),
            (summary.daw_work_count, "#ffaa00"),
            (summary.false_detection_count, "#7a8a9c"),
            (summary.open_count, "#333333"),
        ]
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        clip = QPainterPath()
        clip.addRoundedRect(rect.toRectF(), 3.0, 3.0)
        painter.setClipPath(clip)
        painter.fillRect(rect, QColor("#1a1a1a"))

        active = [(c, col) for c, col in self._segments if c > 0]
        total = sum(c for c, _ in active)
        if total <= 0:
            return
        gap = 2
        usable = max(1, rect.width() - gap * (len(active) - 1))
        x = 0.0
        for idx, (count, color_hex) in enumerate(active):
            if idx == len(active) - 1:
                seg_w = max(2.0, rect.width() - x)
            else:
                seg_w = max(2.0, usable * (count / total))
            painter.fillRect(int(round(x)), 0, int(round(seg_w)), rect.height(), QColor(color_hex))
            x += seg_w + gap


# ---------------------------------------------------------------------------
# Pinned Summary Triage Header (native Fusion widget above ReportBrowser)
# ---------------------------------------------------------------------------


class SummaryTriageHeader(QFrame):
    """Sticky native header above Summary ReportBrowser with progress bar and filter pills."""

    filterChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_filter = TRIAGE_FILTER_ALL
        self._wrapped = False
        self._last_summary: SessionTriageSummary | None = None
        self.setObjectName("summaryTriageHeader")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(
            "QFrame#summaryTriageHeader { background-color: #242424;"
            " border: 1px solid #383838; border-radius: 4px; }"
        )

        root = QVBoxLayout(self)
        root.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(6)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)
        self.progress_label = QLabel(self)
        self.progress_label.setTextFormat(Qt.TextFormat.RichText)
        self.progress_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.progress_label.setStyleSheet("QLabel { background: transparent; border: none; }")
        self.counts_label = QLabel(self)
        self.counts_label.setTextFormat(Qt.TextFormat.RichText)
        self.counts_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.counts_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.counts_label.setStyleSheet("QLabel { background: transparent; border: none; }")
        meta_row.addWidget(self.progress_label, 1)
        meta_row.addWidget(self.counts_label, 1)
        root.addLayout(meta_row)

        self.progress_bar = TriageProgressBar(self)
        root.addWidget(self.progress_bar)

        self._filter_grid = QGridLayout()
        self._filter_grid.setContentsMargins(0, 0, 0, 0)
        self._filter_grid.setHorizontalSpacing(6)
        self._filter_grid.setVerticalSpacing(4)
        self._show_lbl = QLabel("Show:", self)
        self._show_lbl.setStyleSheet("QLabel { color: #a0a0a0; font-weight: 600; background: transparent; border: none; }")
        self._hint_lbl = QLabel("Sorted: Open \u2192 DAW Work \u2192 Handled", self)
        self._hint_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._hint_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._hint_lbl.setStyleSheet("QLabel { color: #a0a0a0; font-size: 8.5pt; background: transparent; border: none; }")
        self.progress_label.setMinimumWidth(0)
        self.counts_label.setMinimumWidth(0)
        self._hint_lbl.setMinimumWidth(0)
        self.setMinimumWidth(0)

        self.filter_buttons: dict[str, QPushButton] = {}
        for key, title in (
            (TRIAGE_FILTER_ALL, "All"),
            (TRIAGE_FILTER_OPEN, "Open"),
            (TRIAGE_FILTER_DAW_WORK, "DAW Work"),
            (TRIAGE_FILTER_HANDLED, "Handled"),
        ):
            btn = QPushButton(f"{title} (0)", self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self._select_filter(k))
            self.filter_buttons[key] = btn

        root.addLayout(self._filter_grid)
        self._layout_filter_controls(wrapped=False)
        self._update_button_styles()
        self.setVisible(False)

    @property
    def active_filter(self) -> str:
        return self._active_filter

    def set_active_filter(self, filter_key: str) -> None:
        if filter_key not in VALID_TRIAGE_FILTERS:
            return
        self._active_filter = filter_key
        self._update_button_styles()
        self._hint_lbl.setVisible(not self._wrapped and filter_key != TRIAGE_FILTER_DAW_WORK)

    def _select_filter(self, filter_key: str) -> None:
        if filter_key == self._active_filter:
            self._update_button_styles()
            return
        self._active_filter = filter_key
        self._update_button_styles()
        self._hint_lbl.setVisible(not self._wrapped and filter_key != TRIAGE_FILTER_DAW_WORK)
        self.filterChanged.emit(filter_key)

    def _update_button_styles(self) -> None:
        accents = {
            TRIAGE_FILTER_ALL: "#4499ff",
            TRIAGE_FILTER_OPEN: "#cccccc",
            TRIAGE_FILTER_DAW_WORK: "#ffaa00",
            TRIAGE_FILTER_HANDLED: "#44cc44",
        }
        for key, btn in self.filter_buttons.items():
            active = key == self._active_filter
            btn.setChecked(active)
            border = accents[key] if active else "#444444"
            bg = "#22364d" if active else "#282828"
            fg = "#ffffff" if active else "#cccccc"
            weight = "600" if active else "400"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border};"
                f" border-radius: 3px; padding: 3px 9px; font-weight: {weight}; }}"
                "QPushButton:hover { background-color: #343434; }"
                "QPushButton:focus { border: 1px solid #4499ff; }"
            )

    def _layout_filter_controls(self, *, wrapped: bool) -> None:
        self._wrapped = wrapped
        while self._filter_grid.count():
            self._filter_grid.takeAt(0)
        for col in range(6):
            self._filter_grid.setColumnStretch(col, 0)
        btns = [
            self.filter_buttons[TRIAGE_FILTER_ALL],
            self.filter_buttons[TRIAGE_FILTER_OPEN],
            self.filter_buttons[TRIAGE_FILTER_DAW_WORK],
            self.filter_buttons[TRIAGE_FILTER_HANDLED],
        ]
        if not wrapped:
            self._filter_grid.addWidget(self._show_lbl, 0, 0)
            for idx, btn in enumerate(btns, start=1):
                self._filter_grid.addWidget(btn, 0, idx)
            self._filter_grid.addWidget(self._hint_lbl, 0, 5, Qt.AlignmentFlag.AlignRight)
            self._filter_grid.setColumnStretch(5, 1)
            self._hint_lbl.setVisible(self._active_filter != TRIAGE_FILTER_DAW_WORK)
        else:
            self._filter_grid.addWidget(self._show_lbl, 0, 0)
            self._filter_grid.addWidget(btns[0], 0, 1)
            self._filter_grid.addWidget(btns[1], 0, 2)
            self._filter_grid.addWidget(btns[2], 1, 1)
            self._filter_grid.addWidget(btns[3], 1, 2)
            self._filter_grid.setColumnStretch(3, 1)
            self._hint_lbl.setVisible(False)

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), 240), hint.height())

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        want_wrap = self.width() < _HEADER_WRAP_BELOW
        if want_wrap != self._wrapped:
            self._layout_filter_controls(wrapped=want_wrap)
        self.counts_label.setVisible(self.width() >= _HEADER_WRAP_BELOW)

    def update_summary(self, summary: SessionTriageSummary | None) -> None:
        self._last_summary = summary
        if summary is None or summary.total_trackable <= 0:
            self.setVisible(False)
            return
        self.setVisible(True)
        info_suffix = (
            f' &nbsp;<span style="color:#a0a0a0;">&middot; {summary.info_count} Info (optional)</span>'
            if summary.info_count > 0
            else ""
        )
        self.progress_label.setText(
            f'<b style="color:#ffffff;">Detection triage:</b> '
            f'<b style="color:#7cc0ff;">{summary.handled_trackable} of {summary.total_trackable} '
            f'handled ({summary.pct_handled}%)</b>{info_suffix}'
        )
        self.counts_label.setText(
            f'<span style="color:#cccccc; font-weight:600;">{summary.open_count} Open</span>'
            f' &nbsp; <span style="color:#5ce05c; font-weight:600;">{summary.fixed_count} Fixed</span>'
            f' &nbsp; <span style="color:#68dddd; font-weight:600;">{summary.accepted_count} Accepted</span>'
            f' &nbsp; <span style="color:#ffc044; font-weight:600;">{summary.daw_work_count} DAW Work</span>'
            f' &nbsp; <span style="color:#c8d2dc; font-weight:600;">{summary.false_detection_count} False Detection</span>'
        )
        self.progress_bar.set_summary(summary)
        self.filter_buttons[TRIAGE_FILTER_ALL].setText(f"All ({summary.total_trackable})")
        self.filter_buttons[TRIAGE_FILTER_OPEN].setText(f"Open ({summary.open_count})")
        self.filter_buttons[TRIAGE_FILTER_DAW_WORK].setText(f"DAW Work ({summary.daw_work_count})")
        self.filter_buttons[TRIAGE_FILTER_HANDLED].setText(f"Handled ({summary.handled_trackable})")
        self._update_button_styles()


# ---------------------------------------------------------------------------
# Anchored Detection Note Popover
# ---------------------------------------------------------------------------


class DetectionNotePopover(QFrame):
    """Floating anchored popover for editing a finding's triage status and optional comment."""

    saved = Signal(str, str, bool)  # (status, comment, preserve_auto)
    cancelled = Signal()

    def __init__(
        self,
        *,
        title: str,
        track_label: str,
        current_status: str,
        is_auto_fixed: bool,
        current_comment: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._selected_status = current_status
        self._initial_status = current_status
        self._is_auto_fixed = is_auto_fixed
        self._status_changed_by_user = False
        self._pills_wrapped = False
        self.setObjectName("detectionNotePopover")
        self.setStyleSheet(
            "QFrame#detectionNotePopover { background-color: #2d2d2d;"
            " border: 1px solid #555555; border-radius: 4px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)
        root.addLayout(self._build_header(title, track_label, is_auto_fixed))
        root.addLayout(self._build_status_grid())
        self.note_edit = self._build_note_editor(current_comment)
        root.addWidget(self.note_edit)
        root.addLayout(self._build_footer(bool(current_comment.strip())))

        self._apply_status_layout(wrapped=False)
        self._refresh_status_styles()

    def _build_header(self, title: str, track_label: str, is_auto_fixed: bool) -> QHBoxLayout:
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        hdr_title = QLabel(f"Triage \u00b7 {title} ({track_label})", self)
        hdr_title.setStyleSheet("QLabel { color: #ffffff; font-weight: 600; background: transparent; border: none; }")
        hdr.addWidget(hdr_title)
        if is_auto_fixed:
            auto_lbl = QLabel("Current: Fixed (auto)", self)
            auto_lbl.setStyleSheet("QLabel { color: #5ce05c; font-size: 8.5pt; background: transparent; border: none; }")
            hdr.addWidget(auto_lbl)
        hdr.addStretch(1)
        close_btn = QPushButton("\u00d7", self)
        close_btn.setFixedSize(22, 22)
        close_btn.setToolTip("Close")
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #b8b8b8; border: none;"
            " padding: 0px; margin: 0px; min-width: 0px; min-height: 0px; font-size: 13pt; }"
            "QPushButton:hover { color: #ffffff; }"
        )
        close_btn.clicked.connect(self._cancel)
        hdr.addWidget(close_btn)
        return hdr

    def _build_status_grid(self) -> QGridLayout:
        self._status_grid = QGridLayout()
        self._status_grid.setContentsMargins(0, 0, 0, 0)
        self._status_grid.setHorizontalSpacing(5)
        self._status_grid.setVerticalSpacing(4)
        self.status_buttons: dict[str, QPushButton] = {}
        for status_key in TRIAGE_STATUS_ORDER:
            btn = QPushButton(triage_pill_text(status_key), self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=status_key: self._pick_status(k))
            self.status_buttons[status_key] = btn
        return self._status_grid

    def _build_note_editor(self, current_comment: str) -> QPlainTextEdit:
        editor = QPlainTextEdit(self)
        editor.setPlaceholderText("Optional note (e.g. why accepted, what to fix in DAW)\u2026")
        editor.setPlainText(current_comment)
        editor.setFixedHeight(68)
        editor.setStyleSheet(
            "QPlainTextEdit { background-color: #1e1e1e; color: #dddddd;"
            " border: 1px solid #4499ff; border-radius: 3px; padding: 6px; }"
        )
        editor.installEventFilter(self)
        return editor

    def _build_footer(self, has_comment: bool) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.clear_btn = QPushButton("Clear note", self)
        self.clear_btn.setVisible(has_comment)
        self.clear_btn.setStyleSheet(
            "QPushButton { background-color: #262626; color: #aaaaaa; border: 1px solid #4a4a4a;"
            " border-radius: 3px; padding: 3px 8px; }"
            "QPushButton:hover { color: #ffffff; border-color: #666666; }"
        )
        self.clear_btn.clicked.connect(self._clear_note)
        self.note_edit.textChanged.connect(
            lambda: self.clear_btn.setVisible(bool(self.note_edit.toPlainText().strip()))
        )
        footer.addWidget(self.clear_btn)
        hint = QLabel("Ctrl+Enter \u00b7 Esc", self)
        hint.setStyleSheet("QLabel { color: #a0a0a0; font-size: 8.5pt; background: transparent; border: none; }")
        footer.addWidget(hint)
        footer.addStretch(1)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.clicked.connect(self._cancel)
        self.save_btn = QPushButton("Save", self)
        self.save_btn.setStyleSheet(
            "QPushButton { background-color: #2a6db5; color: #ffffff; border: 1px solid #4499ff;"
            " border-radius: 3px; padding: 4px 14px; font-weight: 600; }"
            "QPushButton:hover { background-color: #337cc9; }"
        )
        self.save_btn.clicked.connect(self._save)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.save_btn)
        return footer

    @property
    def selected_status(self) -> str:
        return self._selected_status

    def _pick_status(self, status_key: str) -> None:
        self._selected_status = status_key
        self._status_changed_by_user = True
        self._refresh_status_styles()

    def _refresh_status_styles(self) -> None:
        for key, btn in self.status_buttons.items():
            st = TRIAGE_STYLES[key]
            active = key == self._selected_status
            btn.setChecked(active)
            border = "#4499ff" if active else st.border
            bw = "2px" if active else "1px"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {st.bg}; color: {st.fg};"
                f" border: {bw} solid {border}; border-radius: 3px; padding: 3px 7px; font-weight: 600; }}"
            )

    def _apply_status_layout(self, *, wrapped: bool) -> None:
        self._pills_wrapped = wrapped
        while self._status_grid.count():
            self._status_grid.takeAt(0)
        ordered = [self.status_buttons[k] for k in TRIAGE_STATUS_ORDER]
        if not wrapped:
            for col, btn in enumerate(ordered):
                self._status_grid.addWidget(btn, 0, col)
        else:
            for col, btn in enumerate(ordered[:3]):
                self._status_grid.addWidget(btn, 0, col)
            for col, btn in enumerate(ordered[3:]):
                self._status_grid.addWidget(btn, 1, col)

    def _clear_note(self) -> None:
        self.note_edit.clear()
        self.clear_btn.setVisible(False)
        self.note_edit.setFocus()

    def _save(self) -> None:
        text = self.note_edit.toPlainText()[:TRIAGE_COMMENT_MAX_LENGTH]
        preserve_auto = self._is_auto_fixed and not self._status_changed_by_user
        self.saved.emit(self._selected_status, text, preserve_auto)
        self.close()

    def _cancel(self) -> None:
        self.cancelled.emit()
        self.close()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.note_edit and event.type() == QEvent.Type.KeyPress:
            key_ev = event
            if isinstance(key_ev, QKeyEvent):
                if key_ev.key() == Qt.Key.Key_Escape:
                    self._cancel()
                    return True
                if key_ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and (
                    key_ev.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
                ):
                    self._save()
                    return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and (
            event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        ):
            self._save()
            return
        super().keyPressEvent(event)

    def show_anchored(self, anchor_global: QPoint, *, max_width: int = 476) -> None:
        """Position the popover near *anchor_global*, clamping cleanly to screen bounds."""
        screen = QApplication.screenAt(anchor_global) or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 1280, 800)
        target_w = min(max_width, max(320, avail.width() - 24))
        self._apply_status_layout(wrapped=target_w < _POPOVER_WRAP_BELOW)
        self.setFixedWidth(target_w)
        self.adjustSize()
        w, h = self.width(), self.height()
        x = max(avail.left() + 8, min(anchor_global.x() - w // 2, avail.right() - w - 8))
        y = anchor_global.y() + 4
        if y + h > avail.bottom() - 8:
            y = max(avail.top() + 8, anchor_global.y() - h - 28)
        self.move(x, y)
        self.show()
        self.note_edit.setFocus()
        cursor = self.note_edit.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.note_edit.setTextCursor(cursor)


# ---------------------------------------------------------------------------
# Native Fusion Triage Status Menu
# ---------------------------------------------------------------------------


def build_triage_status_menu(
    parent: QWidget,
    *,
    current_status: str,
    is_auto_fixed: bool,
    has_note: bool,
    on_select_status: Callable[[str], None],
    on_edit_note: Callable[[], None],
) -> QMenu:
    """Build the native Fusion dark QMenu for per-detection triage status selection."""
    menu = QMenu(parent)
    for status_key in TRIAGE_STATUS_ORDER:
        st = TRIAGE_STYLES[status_key]
        label = triage_pill_text(status_key, is_auto_fixed=(status_key == TRIAGE_FIXED and is_auto_fixed))
        action = menu.addAction(f"{label}  —  {st.menu_desc}")
        action.setCheckable(True)
        action.setChecked(status_key == current_status)
        action.triggered.connect(lambda _c=False, k=status_key: on_select_status(k))
    menu.addSeparator()
    note_action = menu.addAction("Edit note\u2026" if has_note else "Add / edit note\u2026")
    note_action.triggered.connect(lambda _c=False: on_edit_note())
    return menu


# ---------------------------------------------------------------------------
# Composed TriageController
# ---------------------------------------------------------------------------


class TriageController(QObject):
    """Owns Phase 2 detection-triage menus, popovers, filter state, and UI synchronization."""

    triage_changed = Signal()

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        summary_header: SummaryTriageHeader,
        table_ctrl: TrackTableController,
        detail_ctrl: TrackDetailController,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._summary_header = summary_header
        self._table_ctrl = table_ctrl
        self._detail_ctrl = detail_ctrl
        self._active_popover: DetectionNotePopover | None = None

        self._summary_header.filterChanged.connect(self.set_summary_filter)

    @property
    def active_filter(self) -> str:
        return self._summary_header.active_filter

    @Slot()
    def reset_for_workspace(self) -> None:
        self._summary_header.set_active_filter(TRIAGE_FILTER_ALL)
        self._summary_header.update_summary(None)
        if self._active_popover is not None and isValid(self._active_popover):
            self._active_popover.close()
        self._active_popover = None

    @Slot(str)
    def set_summary_filter(self, filter_key: str) -> None:
        if filter_key not in VALID_TRIAGE_FILTERS:
            return
        self._summary_header.set_active_filter(filter_key)
        self._detail_ctrl.set_summary_triage_filter(filter_key)

    def refresh_summary_header(self) -> None:
        session = self._state.session
        summary = self._state.summary
        if session is None or not summary:
            self._summary_header.update_summary(None)
            return
        stats = compute_session_triage_summary(summary, session)
        self._summary_header.update_summary(stats)

    def _finding_context(
        self, track_filename: str | None, finding_id: str,
    ) -> tuple[str, bool, str, bool, str]:
        """Return ``(title, auto_cleared, current_status, is_auto_fixed, comment)``."""
        session = self._state.session
        triage_map = session.detection_triage if session is not None else {}
        title = finding_id
        auto_cleared = False
        matched = False
        if session is not None and track_filename is not None:
            track = next((t for t in session.tracks if t.filename == track_filename), None)
            if track is not None:
                for f in collect_track_findings(track, session.detectors, triage_map, config=session.config):
                    if f.finding_id == finding_id:
                        title = f.title
                        auto_cleared = f.auto_cleared
                        matched = True
                        break
        if not matched and session is not None and self._state.summary:
            for it in collect_summary_triage_items(self._state.summary, session):
                if it.track_filename == track_filename and it.finding_id == finding_id:
                    title = it.title
                    auto_cleared = it.auto_cleared
                    break
        eff = resolve_effective_triage(triage_map, track_filename, finding_id, auto_cleared=auto_cleared)
        return title, auto_cleared, eff.status, eff.is_auto_fixed, eff.comment

    @Slot(str, str, QPoint)
    def open_status_menu(self, track_key: str, finding_id: str, global_pos: QPoint) -> None:
        session = self._state.session
        if session is None:
            return
        track_filename = track_key or None
        _title, auto_cleared, status, is_auto_fixed, comment = self._finding_context(track_filename, finding_id)
        parent_w = self._shell.dialog_parent()
        menu = build_triage_status_menu(
            parent_w,
            current_status=status,
            is_auto_fixed=is_auto_fixed,
            has_note=bool(comment),
            on_select_status=lambda chosen: self.apply_triage(
                track_filename,
                finding_id,
                status=chosen,
                auto_cleared=auto_cleared,
                preserve_auto=(chosen == TRIAGE_FIXED and is_auto_fixed),
            ),
            on_edit_note=lambda: self.open_note_popover(track_key, finding_id, global_pos),
        )
        try:
            menu.exec(global_pos)
        finally:
            menu.deleteLater()

    @Slot(str, str, QPoint)
    def open_note_popover(self, track_key: str, finding_id: str, global_pos: QPoint) -> None:
        session = self._state.session
        if session is None:
            return
        if self._active_popover is not None and isValid(self._active_popover):
            self._active_popover.close()
        self._active_popover = None
        track_filename = track_key or None
        title, auto_cleared, status, is_auto_fixed, comment = self._finding_context(track_filename, finding_id)
        pop = DetectionNotePopover(
            title=title,
            track_label=track_filename or "Session",
            current_status=status,
            is_auto_fixed=is_auto_fixed,
            current_comment=comment,
            parent=self._shell.dialog_parent(),
        )
        pop.saved.connect(
            lambda st, text, preserve_auto: self.apply_triage(
                track_filename,
                finding_id,
                status=st,
                comment=text,
                auto_cleared=auto_cleared,
                preserve_auto=preserve_auto,
            )
        )
        pop.destroyed.connect(lambda *_a, p=pop: self._clear_popover_ref(p))
        self._active_popover = pop
        pop.show_anchored(global_pos)

    def _clear_popover_ref(self, pop: Any) -> None:
        if self._active_popover is pop:
            self._active_popover = None

    def apply_triage(
        self,
        track_filename: str | None,
        finding_id: str,
        *,
        status: str | None = None,
        comment: str | None = None,
        auto_cleared: bool = False,
        preserve_auto: bool = False,
    ) -> None:
        """Persist a triage edit in memory and synchronize table, File, Summary, and status bar."""
        session = self._state.session
        if session is None:
            return
        set_detection_triage(
            session.detection_triage,
            track_filename,
            finding_id,
            status=status,
            comment=comment,
            auto_cleared=auto_cleared,
            preserve_auto=preserve_auto,
        )
        if track_filename is not None and hasattr(self._table_ctrl, "update_track_row"):
            self._table_ctrl.update_track_row(track_filename)
        else:
            self._table_ctrl.refresh_analysis_column()
        self._detail_ctrl.render_summary()
        if self._state.current_track is not None and (
            track_filename is None or self._state.current_track.filename == track_filename
        ):
            self._detail_ctrl.refresh_file_report(self._state.current_track)
        if self._state.summary:
            stats = compute_session_triage_summary(self._state.summary, session)
            self._summary_header.update_summary(stats)
            if stats.total_trackable > 0:
                self._shell.show_status(
                    f"Triage: {stats.handled_trackable}/{stats.total_trackable} findings handled"
                    f" ({stats.open_count} open \u00b7 {stats.daw_work_count} DAW work)"
                )
        self.triage_changed.emit()

    @Slot()
    def copy_daw_work_punch_list(self) -> None:
        session = self._state.session
        summary = self._state.summary
        if session is None or not summary:
            return
        items = collect_summary_triage_items(summary, session)
        text = format_daw_work_punch_list(items, project_name=session.project_name)
        if not text:
            self._shell.show_status("No DAW Work items to copy.")
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        daw_count = sum(1 for it in items if it.effective.status == TRIAGE_DAW_WORK)
        self._shell.show_status(f"Copied {daw_count} DAW Work item(s) to clipboard.")
