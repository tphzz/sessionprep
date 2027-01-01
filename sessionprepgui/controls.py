"""Shared desktop controls and action behavior."""
from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QSplitter, QToolBar, QToolButton,
    QVBoxLayout, QWidget,
)

from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
)

from .theme import COLORS, CONTENT_INSET


class FormSpinBox(QSpinBox):
    """Integer input sized to match the other controls in a form."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("formNumericEditor", True)

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        # Fusion's spin hint is 3 px shorter and its frame paints 1 px inside each edge.
        return QSize(size.width(), size.height() + 5)

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        return QSize(size.width(), size.height() + 5)


class FormDoubleSpinBox(QDoubleSpinBox):
    """Decimal input with the same sizing as the integer form input."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("formNumericEditor", True)

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        return QSize(size.width(), size.height() + 5)

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        return QSize(size.width(), size.height() + 5)


class FormActionButton(QPushButton):
    """An action that shares a row with a form input."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setProperty("formRowAction", True)


class FormBrowseButton(FormActionButton):
    """A path picker action with room for larger label fonts."""

    def __init__(self, parent=None):
        super().__init__("Browse\u2026", parent)

    def sizeHint(self):
        return super().sizeHint().expandedTo(QSize(80, 0))


def content_splitter(orientation=Qt.Orientation.Horizontal) -> QSplitter:
    """Use one painted logical pixel while Qt keeps its larger drag region."""
    splitter = QSplitter(orientation)
    splitter.setHandleWidth(1)
    return splitter


def inset_pane(
    content: QWidget, margins: tuple[int, int, int, int] = (CONTENT_INSET,) * 4,
) -> QWidget:
    """Give one pane ownership of the gutters surrounding its content."""
    pane = QWidget()
    layout = QVBoxLayout(pane)
    layout.setContentsMargins(*margins)
    layout.setSpacing(0)
    layout.addWidget(content)
    max_width = content.maximumWidth()
    if max_width < pane.maximumWidth():
        pane.setMaximumWidth(max_width + margins[0] + margins[2])
    return pane


def settings_scroll_area(page: QWidget) -> QScrollArea:
    """Inset a settings form from the divider and from a visible scroll rail."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    layout = page.layout()

    def fit_right_gutter(low: int, high: int) -> None:
        right = CONTENT_INSET if high > low else 0
        if layout is not None:
            layout.setContentsMargins(CONTENT_INSET, CONTENT_INSET, right, 0)

    fit_right_gutter(0, 0)
    scroll.verticalScrollBar().rangeChanged.connect(fit_right_gutter)
    scroll.setWidget(page)
    return scroll


class _PrimaryActionBinding(QObject):
    def __init__(self, button: QToolButton, action: QAction):
        super().__init__(button)
        self.button = button
        self.action = action
        self._refreshing = False
        button.setProperty("primaryAction", True)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setFixedHeight(32)
        button.setIconSize(QSize(16, 16))
        button.installEventFilter(self)
        action.changed.connect(self.refresh)
        self.refresh()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.FontChange:
            self.refresh()
        return super().eventFilter(watched, event)

    def refresh(self):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            busy = bool(self.action.property("primaryBusy"))
            if busy and self.action.isEnabled():
                self.action.setEnabled(False)
            self.button.setProperty("primaryBusy", busy)
            label = self.action.text().replace("&", "")
            width = self.button.fontMetrics().horizontalAdvance(label) + 16
            if not self.action.icon().isNull():
                width += self.button.iconSize().width() + 8
            self.button.setFixedWidth(width)
            self.button.setAccessibleName(label)
            self.button.setAccessibleDescription(self.action.toolTip())
            self.button.style().unpolish(self.button)
            self.button.style().polish(self.button)
            self.button.update()
        finally:
            self._refreshing = False


def bind_primary_action(toolbar: QToolBar, action: QAction) -> QToolButton:
    """Keep the existing QAction while giving its tool button a shared role."""
    button = toolbar.widgetForAction(action)
    if not isinstance(button, QToolButton):
        raise TypeError("Primary actions must already belong to a toolbar")
    if button.findChild(_PrimaryActionBinding) is None:
        _PrimaryActionBinding(button, action)
    return button


def set_action_busy(action: QAction, busy: bool, text: str = "") -> None:
    """Show running work without changing ownership of eligibility on exit."""
    was_busy = bool(action.property("primaryBusy"))
    if busy and not was_busy:
        action.setProperty("primaryIdleText", action.text())
        action.setProperty("primaryIdleIcon", action.icon())
    action.setProperty("primaryBusy", busy)
    if busy:
        action.setEnabled(False)
        if text:
            action.setText(text)
        action.setIcon(QIcon())
    elif was_busy:
        action.setText(action.property("primaryIdleText") or action.text())
        action.setIcon(action.property("primaryIdleIcon") or QIcon())
    if busy != was_busy:
        # Dynamic properties alone do not notify bindings when text/icon are unchanged.
        action.changed.emit()


def fit_navigation_pane(splitter: QSplitter) -> None:
    """Start a navigation-tree | page splitter with the tree at its maximum width.

    Without explicit sizes QSplitter may hand the width-capped tree more space
    than its maximum; the surplus is never painted (a dark strip beside the
    handle) until the user drags the handle. Call after adding both panes.
    """
    pane = splitter.widget(0)
    if pane is None or splitter.count() < 2:
        return
    if pane.maximumWidth() >= 16777215:  # QWIDGETSIZE_MAX: no cap, no gap to fix
        return
    width = max(pane.minimumWidth(), pane.maximumWidth())
    splitter.setSizes([width] + [1 << 20] * (splitter.count() - 1))


class ElidingStatusLabel(QLabel):
    """Single-line status label that yields space cleanly and elides right with ellipsis."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        padding_px: int = 16,
        auto_tooltip: bool = True,
        keep_unlaid_out_text: bool = False,
    ) -> None:
        super().__init__(parent)
        self._full_text = ""
        self._padding_px = max(0, int(padding_px))
        self._auto_tooltip = bool(auto_tooltip)
        self._keep_unlaid_out_text = bool(keep_unlaid_out_text)
        self.setMinimumWidth(0)
        self.setWordWrap(False)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:
        return QSize(0, super().sizeHint().height())

    def fullText(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:
        self._full_text = text or ""
        if self._auto_tooltip:
            self.setToolTip(self._full_text)
        self._update_elided_text()

    def clear(self) -> None:
        self.setText("")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._update_elided_text()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided_text()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._update_elided_text()

    def _update_elided_text(self) -> None:
        if not self._full_text:
            if self.text():
                super().setText("")
            return
        avail = max(0, self.contentsRect().width() - self._padding_px)
        if avail <= 0 or (self._keep_unlaid_out_text and not self.isVisible()):
            target = self._full_text if self._keep_unlaid_out_text else ""
            if target != self.text():
                super().setText(target)
            return
        elided = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail)
        if elided != self.text():
            super().setText(elided)


class ElidingBannerLabel(ElidingStatusLabel):
    """Single-line right-eliding label for compact banners with an independent tooltip."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(
            text,
            parent,
            padding_px=0,
            auto_tooltip=False,
            keep_unlaid_out_text=True,
        )
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)


class _SegmentedFocusRing(QWidget):
    """Paint a 2 px keyboard focus outline over joined segments without shifting layout."""

    def paintEvent(self, _event) -> None:
        with QPainter(self) as painter:
            painter.setPen(QPen(QColor(COLORS["information"]), 2))
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 2, 2)


class GainStagingSelector(QFrame):
    """Three-way session gain staging selector (Preserve Mix | Unity | Off)."""

    mode_changed = Signal(str)
    preserve_balance_changed = Signal(bool)

    _MODES: tuple[tuple[str, str, int, str], ...] = (
        (
            GAIN_STAGING_PRESERVE_MIX,
            "Preserve Mix",
            92,
            "Apply Peak-Capped RMS pre-insert gain (Clip Gain / Slot 1 Trim) and inverse "
            "track & bus faders to preserve the incoming rough-mix balance.",
        ),
        (
            GAIN_STAGING_UNITY,
            "Unity",
            64,
            "Apply Peak-Capped RMS pre-insert gain (and linked groups) only, leaving "
            "track & bus faders at 0.0 dB unity. Best for raw or unmixed multitracks.",
        ),
        (
            GAIN_STAGING_OFF,
            "Off",
            52,
            "Bypass Peak-Capped RMS gain staging session-wide: leave Clip Gain / Slot 1 "
            "Trim and all track & bus faders at 0.0 dB. Phase 2 corrective Processing "
            "repairs remain available.",
        ),
    )

    _STYLE = """
        QFrame#faderBalanceSelector { border: 1px solid #555; border-radius: 3px; background: #555; }
        QToolButton#faderBalanceSegment { border: none; background: #3a3a3a; color: #ddd;
                                          padding: 1px 6px; }
        QToolButton#faderBalanceSegment:checked { background: #2a6db5; color: white; font-weight: 600; }
        QToolButton#faderBalanceSegment:disabled { background: #303030; color: #888; }
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("faderBalanceSelector")
        self.setAccessibleName("Gain staging mode")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(self._STYLE)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(1)
        self._group = QButtonGroup(self)
        self.buttons: list[QToolButton] = []
        self._mode_index = {spec[0]: idx for idx, spec in enumerate(self._MODES)}
        for index, (_mode_id, label, min_w, tip) in enumerate(self._MODES):
            btn = QToolButton(self)
            btn.setObjectName("faderBalanceSegment")
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setMinimumSize(min_w, 24)
            btn.setAccessibleName(f"Gain Staging: {label}")
            btn.installEventFilter(self)
            self._group.addButton(btn, index)
            self.buttons.append(btn)
            row.addWidget(btn)
        self._group.idClicked.connect(self._on_id_clicked)
        self._ring = _SegmentedFocusRing(self)
        self._ring.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._ring.hide()
        self.set_mode(GAIN_STAGING_PRESERVE_MIX)

    def _on_id_clicked(self, index: int) -> None:
        mode = self._MODES[index][0]
        self._sync_focus_policies(index)
        self.mode_changed.emit(mode)
        self.preserve_balance_changed.emit(mode == GAIN_STAGING_PRESERVE_MIX)

    def _sync_focus_policies(self, active_index: int) -> None:
        active = self.buttons[active_index]
        self.setFocusProxy(active)
        for part in self.buttons:
            part.setFocusPolicy(
                Qt.FocusPolicy.StrongFocus if part is active else Qt.FocusPolicy.ClickFocus
            )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._ring.setGeometry(self.rect())

    def mode(self) -> str:
        idx = self._group.checkedId()
        return self._MODES[idx][0] if 0 <= idx < len(self._MODES) else GAIN_STAGING_PRESERVE_MIX

    def set_mode(self, mode: str) -> None:
        idx = self._mode_index.get(mode, 0)
        self._group.blockSignals(True)
        self.buttons[idx].setChecked(True)
        self._group.blockSignals(False)
        self._sync_focus_policies(idx)

    def preserve_balance(self) -> bool:
        return self.mode() == GAIN_STAGING_PRESERVE_MIX

    def set_preserve_balance(self, preserve: bool) -> None:
        self.set_mode(GAIN_STAGING_PRESERVE_MIX if preserve else GAIN_STAGING_UNITY)

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        keyboard: bool | None = None
        if kind == QEvent.Type.FocusIn:
            keyboard = event.reason() in (
                Qt.FocusReason.TabFocusReason,
                Qt.FocusReason.BacktabFocusReason,
                Qt.FocusReason.ShortcutFocusReason,
            )
        elif kind in (QEvent.Type.FocusOut, QEvent.Type.MouseButtonPress):
            keyboard = False
        elif kind == QEvent.Type.KeyPress:
            keyboard = True
        if keyboard is not None and self.property("keyboardFocus") != keyboard:
            self.setProperty("keyboardFocus", keyboard)
            self._ring.setVisible(keyboard)
        if kind == QEvent.Type.ShortcutOverride:
            if event.key() == Qt.Key.Key_Space and not event.modifiers():
                event.accept()
                return True
            return False
        if kind == QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End,
        ):
            cur = max(0, self._group.checkedId())
            if event.key() == Qt.Key.Key_Home:
                nxt = 0
            elif event.key() == Qt.Key.Key_End:
                nxt = len(self.buttons) - 1
            elif event.key() == Qt.Key.Key_Left:
                nxt = max(0, cur - 1)
            else:
                nxt = min(len(self.buttons) - 1, cur + 1)
            target = self.buttons[nxt]
            if target.isEnabled():
                target.setFocus(Qt.FocusReason.ShortcutFocusReason)
                target.click()
            return True
        if kind == QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter,
        ):
            if isinstance(watched, QToolButton):
                watched.click()
            return True
        return super().eventFilter(watched, event)


FaderBalanceSelector = GainStagingSelector
