"""Generic detach / re-attach window and controller for WaveformPanel."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QRect, QSize, Qt, Signal
from PySide6.QtGui import QGuiApplication, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from ..icons import icon
from ..theme import COLORS, apply_dark_theme

if TYPE_CHECKING:
    from .panel import WaveformPanel


_PLACEHOLDER_HEIGHT = 32
_DEFAULT_DETACHED_WIDTH = 1180
_DEFAULT_DETACHED_HEIGHT = 420
_MIN_DETACHED_WIDTH = 560
_MIN_DETACHED_HEIGHT = 240
_MIN_REATTACH_HEIGHT = 180


class _DockedPlaceholderStrip(QFrame):
    """Compact 32 px strip kept inside the owning splitter while WaveformPanel is detached."""

    reattach_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("detachedWaveformPlaceholder")
        self.setFixedHeight(_PLACEHOLDER_HEIGHT)
        self.setStyleSheet(
            f"""
            QFrame#detachedWaveformPlaceholder {{
                background-color: {COLORS['surface']};
                border-top: 1px solid {COLORS['border']};
            }}
            QPushButton#reattachWaveformButton {{
                background-color: #383838;
                color: #e0e0e0;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 2px 10px;
                min-height: 22px;
            }}
            QPushButton#reattachWaveformButton:hover {{
                background-color: #444444;
                border-color: #6a6a6a;
            }}
            QPushButton#reattachWaveformButton[keyboardFocus="true"]:focus {{
                border: 2px solid {COLORS['information']};
            }}
            """
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 10, 0)
        row.setSpacing(8)

        icon_label = QLabel(self)
        icon_label.setPixmap(icon("waveform").pixmap(16, 16))
        row.addWidget(icon_label)

        text_label = QLabel("Waveform preview is open in a separate window", self)
        text_label.setStyleSheet(f"color: {COLORS['metadata']}; background: transparent;")
        row.addWidget(text_label)
        row.addStretch(1)

        self.reattach_button = QPushButton("Re-attach", self)
        self.reattach_button.setObjectName("reattachWaveformButton")
        self.reattach_button.setIcon(icon("attach"))
        self.reattach_button.setIconSize(QSize(14, 14))
        self.reattach_button.setToolTip("Dock the waveform preview back into the main window")
        self.reattach_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.reattach_button.clicked.connect(self.reattach_requested)
        row.addWidget(self.reattach_button)


class DetachedWaveformWindow(QWidget):
    """Dark-themed floating top-level window hosting a live WaveformPanel."""

    reattach_requested = Signal()
    play_toggle_requested = Signal()

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self._panel: WaveformPanel | None = None
        self.setObjectName("detachedWaveformWindow")
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setMinimumSize(_MIN_DETACHED_WIDTH, _MIN_DETACHED_HEIGHT)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        apply_dark_theme(self)

    def set_panel(self, panel: WaveformPanel) -> None:
        """Host *panel* inside this floating window without recreating or reloading it."""
        self._panel = panel
        self._layout.addWidget(panel)
        panel.show()

    def take_panel(self, panel: WaveformPanel) -> None:
        """Detach *panel* cleanly from this window's layout before docking it back."""
        if self._panel is panel:
            self._panel = None
        self._layout.removeWidget(panel)

    def close_for_teardown(self) -> None:
        """Allow actual window destruction during application shutdown or re-attach."""
        self._allow_close = True
        self.close()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.modifiers() == Qt.KeyboardModifier.NoModifier
            and not event.isAutoRepeat()
        ):
            focused = QApplication.focusWidget()
            if event.key() == Qt.Key.Key_Space and not isinstance(
                focused,
                (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox, QAbstractButton),
            ):
                self.play_toggle_requested.emit()
                event.accept()
                return
            if (
                event.key() == Qt.Key.Key_L
                and self._panel is not None
                and isValid(self._panel)
                and not isinstance(
                    focused,
                    (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox),
                )
            ):
                self._panel.toggle_loop()
                event.accept()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        event.ignore()
        self.reattach_requested.emit()


def _clamp_geometry_to_screens(rect: QRect) -> QRect | None:
    """Return *rect* clamped into an intersecting available screen, or ``None`` if off-screen."""
    if not rect.isValid() or rect.width() < _MIN_DETACHED_WIDTH or rect.height() < _MIN_DETACHED_HEIGHT:
        return None
    for screen in QGuiApplication.screens():
        avail = screen.availableGeometry()
        if avail.intersects(rect):
            w = min(rect.width(), avail.width())
            h = min(rect.height(), avail.height())
            x = max(avail.left(), min(rect.x(), avail.right() - w + 1))
            y = max(avail.top(), min(rect.y(), avail.bottom() - h + 1))
            return QRect(x, y, w, h)
    return None


def _default_window_geometry(anchor_widget: QWidget) -> QRect:
    """Compute a centered default floating geometry on the screen of *anchor_widget*."""
    screen = anchor_widget.screen() or QGuiApplication.primaryScreen()
    avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 1920, 1080)
    w = max(_MIN_DETACHED_WIDTH, min(_DEFAULT_DETACHED_WIDTH, avail.width() - 80))
    h = max(_MIN_DETACHED_HEIGHT, min(_DEFAULT_DETACHED_HEIGHT, avail.height() - 120))
    x = avail.left() + max(0, (avail.width() - w) // 2)
    y = avail.top() + max(0, (avail.height() - h) // 2)
    return QRect(x, y, w, h)


class WaveformDetachController(QObject):
    """Generic detach / re-attach coordinator for any splitter-hosted WaveformPanel.

    Follows its owning phase/tab: switching away auto-hides the floating window
    (preserving live audio, overlays, zoom, and geometry) and returning restores it.
    """

    detached_changed = Signal(bool)

    def __init__(
        self,
        panel: WaveformPanel,
        splitter: QSplitter,
        *,
        phase_title: str,
        on_toggle_playback: Callable[[], None] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._panel = panel
        self._splitter = splitter
        self._phase_title = phase_title
        self._on_toggle_playback = on_toggle_playback
        self._splitter_index: int = max(0, splitter.indexOf(panel))
        self._saved_splitter_sizes: list[int] | None = None
        self._saved_geometry: QRect | None = None
        self._owner_active: bool = True
        self._is_detached: bool = False
        self._window: DetachedWaveformWindow | None = None
        self._placeholder: _DockedPlaceholderStrip | None = None

        self._panel.set_detachable(True)
        self._panel.detach_requested.connect(self.toggle_detach)
        self._splitter.destroyed.connect(self._on_splitter_destroyed)

    def _on_splitter_destroyed(self) -> None:
        win = self._window
        self._window = None
        self._placeholder = None
        self._is_detached = False
        if win is not None and isValid(win):
            win.close_for_teardown()
            win.deleteLater()

    @property
    def is_detached(self) -> bool:
        return self._is_detached

    @property
    def window(self) -> DetachedWaveformWindow | None:
        return self._window

    @property
    def placeholder(self) -> _DockedPlaceholderStrip | None:
        return self._placeholder

    def toggle_detach(self) -> None:
        """Toggle between detached floating window and docked splitter state."""
        if self._is_detached:
            self.reattach()
        else:
            self.detach()

    def detach(self) -> None:
        """Move the live WaveformPanel into a floating DetachedWaveformWindow."""
        if not (isValid(self._panel) and isValid(self._splitter)):
            return
        if self._is_detached:
            if self._owner_active and self._window is not None and isValid(self._window):
                self._window.show()
                self._window.raise_()
                self._window.activateWindow()
            return

        idx = self._splitter.indexOf(self._panel)
        if idx < 0:
            return
        self._splitter_index = idx
        self._capture_docked_splitter_sizes()

        win = DetachedWaveformWindow(f"SessionPrep \u2014 Waveform Preview ({self._phase_title})")
        win.reattach_requested.connect(self.reattach)
        if self._on_toggle_playback is not None:
            win.play_toggle_requested.connect(self._on_toggle_playback)

        placeholder = _DockedPlaceholderStrip(self._splitter)
        placeholder.reattach_requested.connect(self.reattach)

        # Reparent panel into win before expanding so the main splitter does not churn outward first.
        win.set_panel(self._panel)
        self._panel.set_expanded(True)
        self._panel.set_detached_ui(True)

        self._splitter.insertWidget(idx, placeholder)
        self._splitter.setCollapsible(idx, False)
        self._collapse_splitter_to_placeholder(idx)

        geom = (
            _clamp_geometry_to_screens(self._saved_geometry)
            if self._saved_geometry is not None
            else None
        ) or _default_window_geometry(self._splitter)
        win.setGeometry(geom)

        self._window = win
        self._placeholder = placeholder
        self._is_detached = True
        if self._owner_active:
            win.show()
            win.raise_()
            win.activateWindow()
            self._panel.waveform.setFocus()
        self.detached_changed.emit(True)

    def reattach(self) -> None:
        """Dock the live WaveformPanel back into its owning splitter with zero reload."""
        if not self._is_detached:
            return
        win = self._window
        placeholder = self._placeholder
        self._window = None
        self._placeholder = None
        self._is_detached = False

        panel_valid = isValid(self._panel)
        splitter_valid = isValid(self._splitter)

        if win is not None and isValid(win):
            if win.isVisible() or win.geometry().isValid():
                self._saved_geometry = QRect(win.geometry())
            if panel_valid:
                win.take_panel(self._panel)

        idx = self._splitter_index
        if placeholder is not None and isValid(placeholder):
            if splitter_valid:
                p_idx = self._splitter.indexOf(placeholder)
                if p_idx >= 0:
                    idx = p_idx
            placeholder.hide()
            placeholder.setParent(None)
            placeholder.deleteLater()

        if panel_valid and splitter_valid:
            idx = max(0, min(idx, self._splitter.count()))
            self._splitter.insertWidget(idx, self._panel)
            self._splitter.setCollapsible(idx, False)
            self._panel.set_detached_ui(False)
            self._panel.set_expanded(True)
            self._panel.show()
            self._restore_docked_splitter_sizes(idx)

        if win is not None and isValid(win):
            win.close_for_teardown()
            win.deleteLater()

        self.detached_changed.emit(False)

    def set_owner_active(self, active: bool) -> None:
        """Follow the owning phase/tab: hide when inactive, restore when active."""
        self._owner_active = bool(active)
        if not self._is_detached or self._window is None or not isValid(self._window):
            return
        if self._owner_active:
            target = self._saved_geometry or self._window.geometry()
            clamped = _clamp_geometry_to_screens(target)
            if clamped is None and isValid(self._splitter):
                clamped = _default_window_geometry(self._splitter)
            if clamped is not None and clamped != self._window.geometry():
                self._window.setGeometry(clamped)
            self._window.show()
            self._window.raise_()
        else:
            if self._window.isVisible():
                self._saved_geometry = QRect(self._window.geometry())
            self._window.hide()

    def dispose(self) -> None:
        """Ensure any floating window is cleanly torn down on application close."""
        if self._is_detached:
            self.reattach()
        elif self._window is not None and isValid(self._window):
            self._window.close_for_teardown()
            self._window.deleteLater()
            self._window = None

    def _capture_docked_splitter_sizes(self) -> None:
        sizes = self._splitter.sizes()
        if len(sizes) <= self._splitter_index:
            return
        if self._panel.is_expanded() and sizes[self._splitter_index] > _PLACEHOLDER_HEIGHT + 40:
            self._saved_splitter_sizes = list(sizes)
        elif self._panel._expanded_splitter_sizes is not None:
            self._saved_splitter_sizes = list(self._panel._expanded_splitter_sizes)
        else:
            self._saved_splitter_sizes = list(sizes)

    def _collapse_splitter_to_placeholder(self, idx: int) -> None:
        sizes = self._splitter.sizes()
        if idx >= len(sizes):
            return
        total = sum(sizes)
        if total <= _PLACEHOLDER_HEIGHT:
            return
        new_sizes = list(sizes)
        freed = new_sizes[idx] - _PLACEHOLDER_HEIGHT
        new_sizes[idx] = _PLACEHOLDER_HEIGHT
        other = 0 if idx != 0 else (1 if len(new_sizes) > 1 else -1)
        if other >= 0:
            new_sizes[other] = max(0, new_sizes[other] + freed)
        self._splitter.setSizes(new_sizes)

    def _restore_docked_splitter_sizes(self, idx: int) -> None:
        current = self._splitter.sizes()
        total = sum(current)
        if total <= 0 or idx >= len(current):
            return
        target = list(self._saved_splitter_sizes or current)
        if len(target) != len(current) or sum(target) <= 0:
            wf_h = min(max(_MIN_REATTACH_HEIGHT, total // 3), total)
            target = list(current)
            target[idx] = wf_h
            other = 0 if idx != 0 else (1 if len(target) > 1 else -1)
            if other >= 0:
                target[other] = max(0, total - wf_h)
            self._splitter.setSizes(target)
            return
        prev_total = sum(target)
        scaled = [round(s * total / prev_total) for s in target]
        if scaled[idx] < _MIN_REATTACH_HEIGHT and total > _MIN_REATTACH_HEIGHT:
            diff = _MIN_REATTACH_HEIGHT - scaled[idx]
            scaled[idx] = _MIN_REATTACH_HEIGHT
            other = 0 if idx != 0 else (1 if len(scaled) > 1 else -1)
            if other >= 0:
                scaled[other] = max(0, scaled[other] - diff)
        self._splitter.setSizes(scaled)
