"""Shared desktop controls and action behavior."""
from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QSplitter, QToolBar, QToolButton,
    QVBoxLayout, QWidget,
)

from .theme import COLORS, CONTENT_INSET


class FormSpinBox(QSpinBox):
    """Integer input sized to match the other controls in a form."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("formNumericEditor", True)


class FormDoubleSpinBox(QDoubleSpinBox):
    """Decimal input with the same sizing as the integer form input."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("formNumericEditor", True)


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
    """Single-line toolbar status label that yields space cleanly and exposes full text via tooltip."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = ""
        self.setMinimumWidth(0)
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
        self.setToolTip(self._full_text)
        self._update_elided_text()

    def clear(self) -> None:
        self.setText("")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided_text()

    def _update_elided_text(self) -> None:
        if not self._full_text:
            if self.text():
                super().setText("")
            return
        avail = max(0, self.contentsRect().width() - 16)
        if avail <= 0:
            if self.text():
                super().setText("")
            return
        elided = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail)
        if elided != self.text():
            super().setText(elided)


class _SegmentedFocusRing(QWidget):
    """Paint a 2 px keyboard focus outline over joined segments without shifting layout."""

    def paintEvent(self, _event) -> None:
        with QPainter(self) as painter:
            painter.setPen(QPen(QColor(COLORS["information"]), 2))
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 2, 2)


class FaderBalanceSelector(QFrame):
    """Two-way session fader balance selector (Preserve Mix vs Unity 0.0 dB)."""

    preserve_balance_changed = Signal(bool)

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
        self.setAccessibleName("Fader balance mode")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(self._STYLE)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(1)
        self._group = QButtonGroup(self)
        self.buttons: list[QToolButton] = []
        specs = (
            (
                "Preserve Mix",
                "Preserve incoming rough-mix balance using inverse fader offsets and "
                "balance-preserving bus staging.",
            ),
            (
                "Unity",
                "Ignore incoming mix balance: apply technical Peak-Capped RMS pre-insert gain "
                "(and linked groups) only, and leave track & bus faders at 0.0 dB unity. "
                "Best for raw pre-fader or unmixed multitracks.",
            ),
        )
        for index, (label, tip) in enumerate(specs):
            btn = QToolButton(self)
            btn.setObjectName("faderBalanceSegment")
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setMinimumSize(88, 24)
            btn.setAccessibleName(f"Faders: {label}")
            btn.installEventFilter(self)
            self._group.addButton(btn, index)
            self.buttons.append(btn)
            row.addWidget(btn)
        self._group.idClicked.connect(self._on_id_clicked)
        self._ring = _SegmentedFocusRing(self)
        self._ring.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._ring.hide()
        self.set_preserve_balance(True)

    def _on_id_clicked(self, index: int) -> None:
        preserve = index == 0
        self._sync_focus_policies(preserve)
        self.preserve_balance_changed.emit(preserve)

    def _sync_focus_policies(self, preserve: bool) -> None:
        active = self.buttons[0 if preserve else 1]
        self.setFocusProxy(active)
        for part in self.buttons:
            part.setFocusPolicy(
                Qt.FocusPolicy.StrongFocus if part is active else Qt.FocusPolicy.ClickFocus
            )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._ring.setGeometry(self.rect())

    def preserve_balance(self) -> bool:
        return bool(self.buttons[0].isChecked())

    def set_preserve_balance(self, preserve: bool) -> None:
        idx = 0 if preserve else 1
        self._group.blockSignals(True)
        self.buttons[idx].setChecked(True)
        self._group.blockSignals(False)
        self._sync_focus_policies(preserve)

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
        if kind == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            target = self.buttons[0 if event.key() == Qt.Key.Key_Left else 1]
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
