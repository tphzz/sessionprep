"""Phase 3 waveform transport 3-way stripped-gap playback selector."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from ..theme import COLORS

GAP_MODE_PLAY = "play"
GAP_MODE_STOP = "stop"
GAP_MODE_SKIP = "skip"

_MODES: tuple[tuple[str, str, str], ...] = (
    (
        GAP_MODE_PLAY,
        "Play",
        "Play through stripped gaps \u2014 continuous playback across stripped regions",
    ),
    (
        GAP_MODE_STOP,
        "Stop",
        "Stop on stripped gaps \u2014 stops at each gap boundary; press Play or Space again to jump to the next kept clip",
    ),
    (
        GAP_MODE_SKIP,
        "Skip",
        "Skip stripped gaps (default) \u2014 jumps seamlessly over stripped silent regions",
    ),
)

_PREFIX_BY_TIER: tuple[str, str, str] = ("Stripped gaps:", "Gaps:", "")

_SEGMENT_MIN_WIDTH = 44
_SEGMENT_HEIGHT = 24
_MARGINS_H = 2
_GROUP_SPACING = 6


class _FocusRing(QWidget):
    """Paint keyboard focus ring over the joined segmented frame without shifting layout."""

    def paintEvent(self, _event: QEvent) -> None:
        with QPainter(self) as painter:
            painter.setPen(QPen(QColor(COLORS["information"]), 2))
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 2, 2)


class StrippedGapsModeSelector(QWidget):
    """Compact 3-way segmented control: Stripped gaps: [Play | Stop | Skip].

    Matches ``AuditionSourceSelector`` styling while keeping Spacebar free for
    global waveform transport Play/Stop.
    """

    mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("strippedGapsTransportControl")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._prefix_tier = 0
        self._mode = GAP_MODE_SKIP
        self.buttons: list[QToolButton] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(_MARGINS_H, 0, _MARGINS_H, 0)
        root.setSpacing(_GROUP_SPACING)

        self.prefix_label = QLabel(_PREFIX_BY_TIER[0], self)
        self.prefix_label.setObjectName("strippedGapsPrefix")
        self.prefix_label.setMinimumWidth(0)
        self.prefix_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.prefix_label.setStyleSheet(f"color: {COLORS['metadata']}; font-size: 8.5pt;")
        root.addWidget(self.prefix_label)

        self.segment_frame = self._build_segment_frame()
        root.addWidget(self.segment_frame)

        self._ring = _FocusRing(self.segment_frame)
        self._ring.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._ring.hide()
        self.segment_frame.installEventFilter(self)

        self.set_mode(GAP_MODE_SKIP, emit_signal=False)

    def _build_segment_frame(self) -> QFrame:
        frame = QFrame(self)
        frame.setObjectName("strippedGapsSelector")
        frame.setAccessibleName("Stripped gaps playback mode")
        frame.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        frame.setStyleSheet(
            """
            QFrame#strippedGapsSelector { border: 1px solid #555; border-radius: 3px; background: #555; }
            QToolButton#strippedGapSegment { border: none; background: #3a3a3a; color: #ddd;
                                             padding: 1px 6px; }
            QToolButton#strippedGapSegment:hover:!checked { background: #464646; }
            QToolButton#strippedGapSegment:checked { background: #2a6db5; color: white; font-weight: 600; }
            QToolButton#strippedGapSegment:disabled { background: #303030; color: #888; }
            """
        )
        row = QHBoxLayout(frame)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(1)
        self._group = QButtonGroup(self)
        for index, (mode_key, label, tooltip) in enumerate(_MODES):
            btn = QToolButton(frame)
            btn.setObjectName("strippedGapSegment")
            btn.setText(label)
            btn.setCheckable(True)
            btn.setMinimumSize(_SEGMENT_MIN_WIDTH, _SEGMENT_HEIGHT)
            btn.setFixedHeight(_SEGMENT_HEIGHT)
            btn.setAccessibleName(f"Stripped gaps: {label}")
            btn.setToolTip(tooltip)
            btn.setProperty("gapMode", mode_key)
            btn.installEventFilter(self)
            self._group.addButton(btn, index)
            self.buttons.append(btn)
            row.addWidget(btn)
        self._group.idClicked.connect(self._on_button_clicked)
        return frame

    def mode(self) -> str:
        """Return active mode: ``'play'``, ``'stop'``, or ``'skip'``."""
        return self._mode

    def set_mode(self, mode: str, *, emit_signal: bool = True) -> None:
        """Select a valid stripped-gap playback mode and update roving focus."""
        index = next((i for i, item in enumerate(_MODES) if item[0] == mode), 2)
        resolved = _MODES[index][0]
        changed = resolved != self._mode
        self._mode = resolved
        active = self.buttons[index]
        active.setChecked(True)
        self.setFocusProxy(active)
        for btn in self.buttons:
            btn.setFocusPolicy(
                Qt.FocusPolicy.StrongFocus if btn is active else Qt.FocusPolicy.ClickFocus
            )
        if changed and emit_signal:
            self.mode_changed.emit(resolved)

    def _on_button_clicked(self, index: int) -> None:
        if 0 <= index < len(_MODES):
            self.set_mode(_MODES[index][0], emit_signal=True)

    def prefix_tier(self) -> int:
        """Return current compaction tier (0: full, 1: 'Gaps:', 2: hidden)."""
        return self._prefix_tier

    def set_prefix_tier(self, tier: int) -> None:
        """Apply monotonic prefix compaction tier coordinated by WaveformPanel."""
        clamped = max(0, min(2, int(tier)))
        if clamped == self._prefix_tier:
            return
        self._prefix_tier = clamped
        text = _PREFIX_BY_TIER[clamped]
        self.prefix_label.setText(text)
        self.prefix_label.setVisible(bool(text))
        self.updateGeometry()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.Polish,
        ):
            self.updateGeometry()

    def minimumSizeHint(self) -> QSize:
        """Allow parent transport bar to shrink cleanly down to Tier 2 (segments only)."""
        return QSize(self.width_for_tier(2), _SEGMENT_HEIGHT + 2)

    def sizeHint(self) -> QSize:
        """Report exact preferred width for the active compaction tier."""
        return QSize(self.width_for_tier(self._prefix_tier), _SEGMENT_HEIGHT + 2)

    def width_for_tier(self, tier: int) -> int:
        """Return stable width needed for compaction *tier* without mutating state."""
        clamped = max(0, min(2, int(tier)))
        seg_w = max(self.segment_frame.sizeHint().width(), _SEGMENT_MIN_WIDTH * 3 + 4)
        text = _PREFIX_BY_TIER[clamped]
        if not text:
            return _MARGINS_H * 2 + seg_w
        lbl_w = self.prefix_label.fontMetrics().horizontalAdvance(text) + 2
        return _MARGINS_H * 2 + lbl_w + _GROUP_SPACING + seg_w

    def _sync_keyboard_focus_ring(self, keyboard: bool) -> None:
        if keyboard:
            self._ring.setGeometry(self.segment_frame.rect())
        if self.property("keyboardFocus") != keyboard:
            self.setProperty("keyboardFocus", keyboard)
            self._ring.setVisible(keyboard)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if watched is self.segment_frame:
            if kind == QEvent.Type.Resize:
                self._ring.setGeometry(self.segment_frame.rect())
            return super().eventFilter(watched, event)

        if kind == QEvent.Type.FocusIn:
            reason = event.reason()  # type: ignore[attr-defined]
            self._sync_keyboard_focus_ring(
                reason in (
                    Qt.FocusReason.TabFocusReason,
                    Qt.FocusReason.BacktabFocusReason,
                    Qt.FocusReason.ShortcutFocusReason,
                )
            )
        elif kind in (QEvent.Type.FocusOut, QEvent.Type.MouseButtonPress):
            self._sync_keyboard_focus_ring(False)
        elif kind == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            return self._handle_key_press(watched, event)
        return super().eventFilter(watched, event)

    def _handle_key_press(self, watched: QObject, event: QKeyEvent) -> bool:
        key = event.key()
        if key == Qt.Key.Key_Space:
            # Never steal Space — global waveform Play/Stop remains immediately usable.
            return False
        cur_idx = self.buttons.index(watched) if isinstance(watched, QToolButton) and watched in self.buttons else 0
        target_idx: int | None = None
        if key == Qt.Key.Key_Left:
            target_idx = max(0, cur_idx - 1)
        elif key == Qt.Key.Key_Right:
            target_idx = min(len(self.buttons) - 1, cur_idx + 1)
        elif key == Qt.Key.Key_Home:
            target_idx = 0
        elif key == Qt.Key.Key_End:
            target_idx = len(self.buttons) - 1
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._sync_keyboard_focus_ring(True)
            if isinstance(watched, QToolButton):
                watched.click()
            return True
        if target_idx is not None:
            self._sync_keyboard_focus_ring(True)
            target = self.buttons[target_idx]
            if target.isEnabled():
                target.setFocus(Qt.FocusReason.ShortcutFocusReason)
                target.click()
            return True
        return False
