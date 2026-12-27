"""Shared floating Qt.Tool window, header action button, and orthogonal store for detachable Help."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import QToolButton, QVBoxLayout, QWidget
from shiboken6 import isValid

from .icons import icon
from .settings import sanitize_window_rect, update_app_ui_preferences
from .theme import apply_dark_theme

HELP_FAMILY_SETTING = "setting"
HELP_FAMILY_DETECTOR = "detector"

DEFAULT_HELP_WINDOW_WIDTH = 440
DEFAULT_HELP_WINDOW_HEIGHT = 560
MIN_HELP_WINDOW_WIDTH = 320
MIN_HELP_WINDOW_HEIGHT = 340


class HelpHeaderToolButton(QToolButton):
    """Icon-only Help header button supporting Return/Enter and Space without triggering playback."""

    def __init__(
        self,
        *,
        icon_name: str,
        size: int,
        glyph_size: int = 16,
        object_name: str = "",
        tooltip: str = "",
        accessible_name: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if object_name:
            self.setObjectName(object_name)
        self.setAutoRaise(True)
        self.setIcon(icon(icon_name))
        self.setIconSize(QSize(glyph_size, glyph_size))
        self.setFixedSize(size, size)
        if tooltip:
            self.setToolTip(tooltip)
        if accessible_name:
            self.setAccessibleName(accessible_name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and getattr(event, "key", lambda: None)() == Qt.Key.Key_Space
            and getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)()
            == Qt.KeyboardModifier.NoModifier
        ):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)


def clamp_help_geometry(rect: QRect | None) -> QRect | None:
    """Clamp *rect* into the best-matching monitor's available geometry, or return ``None``."""
    if rect is None or not rect.isValid():
        return None
    if rect.width() < MIN_HELP_WINDOW_WIDTH or rect.height() < MIN_HELP_WINDOW_HEIGHT:
        return None
    best_avail: QRect | None = None
    best_area = 0
    for screen in QGuiApplication.screens():
        avail = screen.availableGeometry()
        inter = avail.intersected(rect)
        if not inter.isEmpty():
            area = inter.width() * inter.height()
            if area > best_area:
                best_area = area
                best_avail = avail
    if best_avail is None:
        return None
    w = max(MIN_HELP_WINDOW_WIDTH, min(rect.width(), best_avail.width()))
    h = max(MIN_HELP_WINDOW_HEIGHT, min(rect.height(), best_avail.height()))
    x = max(best_avail.left(), min(rect.x(), best_avail.right() - w + 1))
    top_min = best_avail.top() + min(32, max(0, best_avail.height() - h))
    y = max(top_min, min(rect.y(), best_avail.bottom() - h + 1))
    return QRect(x, y, w, h)


def default_help_geometry(anchor: QWidget | None) -> QRect:
    """Compute a screen-clamped 440 x 560 geometry beside *anchor*'s window (or right-edge inset)."""
    owner = anchor.window() if (anchor is not None and isValid(anchor)) else None
    screen = (owner.screen() if owner is not None else None) or QGuiApplication.primaryScreen()
    avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 1920, 1080)
    w = max(MIN_HELP_WINDOW_WIDTH, min(DEFAULT_HELP_WINDOW_WIDTH, avail.width() - 48))
    h = max(MIN_HELP_WINDOW_HEIGHT, min(DEFAULT_HELP_WINDOW_HEIGHT, avail.height() - 80))
    if owner is not None and owner.isVisible():
        og = owner.frameGeometry()
        if og.right() + 12 + w <= avail.right():
            x = og.right() + 12
        else:
            x = max(avail.left() + 12, avail.right() - w - 24)
        y = max(avail.top() + 16, min(og.top() + 64, avail.bottom() - h - 16))
        return QRect(x, y, w, h)
    x = max(avail.left() + 12, avail.right() - w - 24)
    y = avail.top() + max(16, (avail.height() - h) // 2)
    return QRect(x, y, w, h)


class HelpWindowStore:
    """Orthogonal persistence store for detached Help preferences and geometries.

    Syncs updates immediately into all registered live config dicts (e.g.
    ``WorkspaceState.config`` and ``PreferencesDialog._config``) and optionally
    persists directly to ``sessionprep.config.json`` independent of Save/Cancel.
    """

    def __init__(
        self,
        *,
        persist_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._detached: dict[str, bool] = {
            HELP_FAMILY_SETTING: False,
            HELP_FAMILY_DETECTOR: False,
        }
        self._geometry: dict[str, QRect | None] = {
            HELP_FAMILY_SETTING: None,
            HELP_FAMILY_DETECTOR: None,
        }
        self._live_configs: list[dict[str, Any]] = []
        self._persist_callback = persist_callback

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        persist_to_disk: bool = False,
    ) -> HelpWindowStore:
        """Create a store initialized from ``config['app']`` and synced back into *config*."""
        cb = update_app_ui_preferences if persist_to_disk else None
        store = cls(persist_callback=cb)
        app = config.get("app", {}) if isinstance(config, dict) else {}
        if isinstance(app, dict):
            for fam in (HELP_FAMILY_SETTING, HELP_FAMILY_DETECTOR):
                store._detached[fam] = bool(app.get(f"{fam}_help_detached", False))
                raw = sanitize_window_rect(app.get(f"{fam}_help_geometry"))
                store._geometry[fam] = (
                    QRect(raw[0], raw[1], raw[2], raw[3]) if raw is not None else None
                )
        store.register_live_config(config)
        return store

    def register_live_config(self, config: dict[str, Any] | None) -> None:
        if isinstance(config, dict) and not any(c is config for c in self._live_configs):
            self._live_configs.append(config)
            self._sync_config(config)

    def unregister_live_config(self, config: dict[str, Any] | None) -> None:
        if config is None:
            return
        self._live_configs = [c for c in self._live_configs if c is not config]

    def _sync_config(self, config: dict[str, Any]) -> None:
        app = config.setdefault("app", {})
        if not isinstance(app, dict):
            return
        for fam in (HELP_FAMILY_SETTING, HELP_FAMILY_DETECTOR):
            app[f"{fam}_help_detached"] = self._detached[fam]
            rect = self._geometry[fam]
            app[f"{fam}_help_geometry"] = (
                [rect.x(), rect.y(), rect.width(), rect.height()] if rect is not None else None
            )

    def is_detached(self, family: str) -> bool:
        return bool(self._detached.get(family, False))

    def geometry(self, family: str) -> QRect | None:
        rect = self._geometry.get(family)
        return QRect(rect) if rect is not None else None

    def set_detached(self, family: str, detached: bool) -> None:
        val = bool(detached)
        self._detached[family] = val
        key = f"{family}_help_detached"
        for cfg in self._live_configs:
            app = cfg.setdefault("app", {})
            if isinstance(app, dict):
                app[key] = val
        if self._persist_callback is not None:
            self._persist_callback({key: val})

    def set_geometry(self, family: str, rect: QRect | None, *, persist: bool = True) -> None:
        clean = QRect(rect) if (rect is not None and rect.isValid()) else None
        self._geometry[family] = clean
        key = f"{family}_help_geometry"
        serialized = (
            [clean.x(), clean.y(), clean.width(), clean.height()] if clean is not None else None
        )
        for cfg in self._live_configs:
            app = cfg.setdefault("app", {})
            if isinstance(app, dict):
                app[key] = serialized
        if persist and self._persist_callback is not None:
            self._persist_callback({key: serialized})


class DetachedHelpWindow(QWidget):
    """Dark-themed floating ``Qt.Tool`` window hosting a live Setting or Detector Help body."""

    user_closed = Signal()
    geometry_committed = Signal(QRect)

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self._allow_close = False
        self._applying_geometry = False
        self._geometry_initialized = False
        self._last_geometry: QRect | None = None
        self._body: QWidget | None = None

        self.setObjectName("detachedHelpWindow")
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setMinimumSize(MIN_HELP_WINDOW_WIDTH, MIN_HELP_WINDOW_HEIGHT)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._esc.activated.connect(self._on_user_close_trigger)

        self._geom_timer = QTimer(self)
        self._geom_timer.setSingleShot(True)
        self._geom_timer.setInterval(300)
        self._geom_timer.timeout.connect(self._emit_committed_geometry)

        apply_dark_theme(self)

    @property
    def hosted_body(self) -> QWidget | None:
        return self._body

    def set_body(self, body: QWidget) -> None:
        """Host *body* inside this floating tool window without recreating it."""
        if self._body is body:
            body.show()
            return
        if self._body is not None and isValid(self._body):
            self._layout.removeWidget(self._body)
            self._body.hide()
        self._body = body
        self._layout.addWidget(body, 1)
        body.show()

    def take_body(self, body: QWidget) -> None:
        """Remove *body* cleanly from this floating window before re-attaching it."""
        if self._body is body:
            self._body = None
        if isValid(body):
            self._layout.removeWidget(body)

    def apply_geometry(self, saved: QRect | None, anchor: QWidget | None) -> None:
        """Apply *saved* clamped to connected screens, or default beside *anchor*."""
        target = clamp_help_geometry(saved) or default_help_geometry(anchor)
        self._applying_geometry = True
        try:
            self.setGeometry(target)
            self._last_geometry = QRect(target)
            self._geometry_initialized = True
        finally:
            self._applying_geometry = False

    def _has_valid_live_geometry(self) -> bool:
        return (
            self.isVisible()
            and not self.isMinimized()
            and self.geometry().isValid()
            and self.width() >= MIN_HELP_WINDOW_WIDTH
            and self.height() >= MIN_HELP_WINDOW_HEIGHT
        )

    def capture_geometry(self) -> QRect | None:
        """Return the latest valid geometry of this floating window."""
        if self._has_valid_live_geometry():
            self._last_geometry = QRect(self.geometry())
        return QRect(self._last_geometry) if self._last_geometry is not None else None

    def close_for_teardown(self) -> None:
        """Close and destroy without emitting ``user_closed`` (app/dialog shutdown)."""
        self._geom_timer.stop()
        self._allow_close = True
        self.close()

    def _on_user_close_trigger(self) -> None:
        self._geom_timer.stop()
        geom = self.capture_geometry()
        if geom is not None:
            self.geometry_committed.emit(geom)
        self.hide()
        self.user_closed.emit()

    def _emit_committed_geometry(self) -> None:
        geom = self.capture_geometry()
        if geom is not None:
            self.geometry_committed.emit(geom)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._on_user_close_trigger()
            event.accept()
            return
        super().keyPressEvent(event)

    def hideEvent(self, event: Any) -> None:
        self._geom_timer.stop()
        super().hideEvent(event)

    def moveEvent(self, event: Any) -> None:
        super().moveEvent(event)
        if not self._applying_geometry and self._geometry_initialized and self._has_valid_live_geometry():
            self._last_geometry = QRect(self.geometry())
            self._geom_timer.start()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if not self._applying_geometry and self._geometry_initialized and self._has_valid_live_geometry():
            self._last_geometry = QRect(self.geometry())
            self._geom_timer.start()

    def closeEvent(self, event: Any) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self._on_user_close_trigger()
        event.accept()
