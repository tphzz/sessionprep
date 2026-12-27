"""Cohesive controller for Settings Help Dock / narrow Popover, row selection, and live Filter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import shiboken6
from PySide6.QtCore import QEvent, QObject, QRect, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.param_help import (
    resolve_choice_labels,
    resolve_param_group,
    resolve_param_help,
)

from ..help_window import (
    DetachedHelpWindow,
    HELP_FAMILY_SETTING,
    HelpWindowStore,
)
from ..theme import COLORS
from .help_dock import (
    ParamHelpBody,
    ParamHelpDock,
    ParamHelpPopover,
    render_page_overview_html,
    render_param_help_html,
)
from .param_form import PathPicker, _read_widget
from .section_card import CollapsibleSectionCard, SettingsSectionCard

NARROW_POPOVER_BREAKPOINT = 900


class _HelpToggleButton(QPushButton):
    """Round checkable ``?`` header button (TabFocus only so clicks leave no focus ring)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("?", parent)
        self.setObjectName("settingsHelpToggle")
        self.setFixedSize(26, 26)
        self.setCheckable(True)
        self.setChecked(False)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Toggle setting help panel (F1)")
        self.setAccessibleName("Toggle setting help")

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)


@dataclass
class _RegisteredPage:
    page_key: str
    page_widget: QWidget
    title: str
    widgets: list[tuple[str, QWidget]]
    tree_item: QTreeWidgetItem | None
    empty_label: QLabel | None = None
    extra_widgets: list[QWidget] = field(default_factory=list)


def _spec_matches_query(spec: Any, query: str) -> bool:
    q = query.strip().lower()
    if not q:
        return True
    help_info = resolve_param_help(spec)
    choice_labels = resolve_choice_labels(spec)
    option_texts = list((help_info.option_effects or {}).values())
    haystack = " ".join(
        [
            str(getattr(spec, "label", "") or ""),
            str(getattr(spec, "key", "") or ""),
            resolve_param_group(spec),
            help_info.summary,
            help_info.what_it_controls,
            " ".join(str(v) for v in choice_labels.values()),
            " ".join(str(v) for v in option_texts),
        ]
    ).lower()
    return q in haystack


def _is_valid(obj: Any) -> bool:
    return obj is not None and shiboken6.isValid(obj)


def _set_row_selected_style(row_container: QWidget | None, selected: bool) -> None:
    if not _is_valid(row_container):
        return
    assert row_container is not None
    if bool(row_container.property("selectedRow")) == selected:
        return
    row_container.setProperty("selectedRow", selected)
    row_container.style().unpolish(row_container)
    row_container.style().polish(row_container)
    row_container.update()


class SettingsHelpController(QObject):
    """Owns row selection, on-demand Help Dock / <900 px Popover / Detached Qt.Tool window, F1/Esc, and live Filter."""

    filter_changed = Signal(str)
    detached_changed = Signal(bool)

    def __init__(
        self,
        host_widget: QWidget,
        *,
        dock_parent: QWidget | None = None,
        help_store: HelpWindowStore | None = None,
        window_parent: QWidget | None = None,
        shared_floating_window: DetachedHelpWindow | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent or host_widget)
        self._host = host_widget
        self._help_store: HelpWindowStore = help_store or HelpWindowStore()
        self._window_parent: QWidget | None = window_parent
        self._shared_floating_window: DetachedHelpWindow | None = shared_floating_window
        self._floating_window: DetachedHelpWindow | None = shared_floating_window
        self._floating_body: ParamHelpBody | None = None
        self._floating_active_key: str | None = None
        self._floating_open: bool = False
        self._owner_active: bool = True
        self._promoting_from_popover: bool = False

        self.dock = ParamHelpDock(dock_parent or host_widget)
        self.popover = ParamHelpPopover(host_widget)
        self.dock.close_requested.connect(self.close_help)
        self.dock.detach_requested.connect(self.detach_help)
        self.popover.closed.connect(self._on_popover_closed)
        self.popover.detach_requested.connect(self.detach_help)
        if shared_floating_window is not None:
            shared_floating_window.user_closed.connect(self._on_floating_user_closed)
            shared_floating_window.geometry_committed.connect(self._on_floating_geometry_committed)

        self._pages: dict[str, _RegisteredPage] = {}
        self._editor_to_entry: dict[QWidget, tuple[str, Any, QWidget]] = {}
        self._row_watch_to_entry: dict[QWidget, tuple[str, Any, QWidget]] = {}
        self._row_container_to_entry: dict[QWidget, tuple[str, Any, QWidget]] = {}
        self._selected_by_page: dict[str, tuple[Any, QWidget]] = {}
        self._active_page_key: str | None = None
        self._active_editor: QWidget | None = None
        self._last_caller: QWidget | None = None
        self._toggle_btn: QPushButton | None = None
        self._filter_edit: QLineEdit | None = None
        self._current_query: str = ""
        self._pre_filter_expanded: dict[CollapsibleSectionCard, bool] = {}
        self._on_before_filter: Callable[[], None] | None = None

        self._f1 = QShortcut(QKeySequence(Qt.Key.Key_F1), host_widget)
        self._f1.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._f1.activated.connect(self.open_help_for_focused)

        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), host_widget)
        self._esc_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._esc_shortcut.setEnabled(False)
        self._esc_shortcut.activated.connect(self._on_escape_shortcut)
        self._host.installEventFilter(self)

    def set_help_store(
        self,
        store: HelpWindowStore,
        *,
        window_parent: QWidget | None = None,
    ) -> None:
        """Bind an application-wide HelpWindowStore and owning window after construction."""
        self._help_store = store
        if window_parent is not None:
            self._window_parent = window_parent

    @property
    def floating_window(self) -> DetachedHelpWindow | None:
        return self._floating_window

    @property
    def floating_body(self) -> ParamHelpBody | None:
        return self._floating_body

    @property
    def is_detached_open(self) -> bool:
        return self._floating_open

    # ── Header control factories ─────────────────────────────────────────

    def build_help_toggle_button(self, parent: QWidget | None = None) -> QPushButton:
        """Create a round checkable ``?`` toggle button bound to this controller."""
        btn = _HelpToggleButton(parent)
        btn.clicked.connect(self._on_toggle_clicked)
        self._toggle_btn = btn
        return btn

    def build_filter_edit(
        self, parent: QWidget | None = None, *, min_width: int = 180
    ) -> QLineEdit:
        """Create a live ``Filter settings…`` search field bound to this controller."""
        edit = QLineEdit(parent)
        edit.setObjectName("settingsFilterEdit")
        edit.setPlaceholderText("Filter settings\u2026")
        edit.setClearButtonEnabled(True)
        edit.setMinimumWidth(min_width)
        edit.setMaximumWidth(280)
        edit.textChanged.connect(self.apply_filter)
        edit.installEventFilter(self)
        self._filter_edit = edit
        return edit

    # ── Page & widget registration ───────────────────────────────────────

    def register_page(
        self,
        page_key: str,
        page_widget: QWidget,
        title: str,
        widgets: list[tuple[str, QWidget]],
        *,
        tree_item: QTreeWidgetItem | None = None,
    ) -> None:
        """Attach row selection, Help triggers, and filter support to all rows on *page_widget*."""
        extra_widgets = [
            w for w in getattr(page_widget, "_extra_help_widgets", ())
            if isinstance(w, QWidget) and getattr(w, "_param_spec", None) is not None
        ]
        empty_label = self._ensure_empty_label(page_widget) if (widgets or extra_widgets) else None
        self._pages[page_key] = _RegisteredPage(
            page_key=page_key,
            page_widget=page_widget,
            title=title,
            widgets=list(widgets),
            tree_item=tree_item,
            empty_label=empty_label,
            extra_widgets=extra_widgets,
        )
        for _key, editor in widgets:
            spec = getattr(editor, "_param_spec", None)
            if spec is not None:
                self._wire_editor(page_key, spec, editor)
        for extra in extra_widgets:
            extra_spec = getattr(extra, "_param_spec", None)
            if extra_spec is not None:
                self._wire_editor(page_key, extra_spec, extra)

    def _ensure_empty_label(self, page_widget: QWidget) -> QLabel | None:
        layout = page_widget.layout()
        if not isinstance(layout, QVBoxLayout):
            return None
        lbl = QLabel("No matching settings on this page.", page_widget)
        lbl.setStyleSheet(f"color: {COLORS['metadata']}; padding: 8px 4px;")
        lbl.setVisible(False)
        layout.insertWidget(max(0, layout.count() - 1), lbl)
        return lbl

    def _wire_editor(self, page_key: str, spec: Any, editor: QWidget) -> None:
        entry = (page_key, spec, editor)
        if isinstance(editor, PathPicker):
            focus_targets: tuple[QWidget, ...] = (editor._line_edit,)
        elif hasattr(editor, "slider") and hasattr(editor, "spin") and isinstance(
            getattr(editor, "slider", None), QWidget
        ):
            focus_targets = (editor.slider, editor.spin)
        else:
            focus_targets = (editor,)
        for target in focus_targets:
            self._editor_to_entry[target] = entry
            target.installEventFilter(self)
            self._watch_row_clicks(target, entry)

        row_container = getattr(editor, "_param_row_container", None)
        if isinstance(row_container, QWidget):
            self._row_container_to_entry[row_container] = entry
            self._watch_row_clicks(row_container, entry)
        for comp in getattr(editor, "_param_row_widgets", ()):
            if isinstance(comp, QWidget):
                self._watch_row_clicks(comp, entry)
        if not (isinstance(row_container, QWidget) and editor.isAncestorOf(row_container)):
            self._watch_row_clicks(editor, entry)

        help_btn = getattr(editor, "_param_help_button", None)
        if isinstance(help_btn, QPushButton):
            help_btn.clicked.connect(
                lambda _checked=False, pk=page_key, ed=editor, sp=spec, btn=help_btn: self._on_row_help_clicked(
                    pk, sp, ed, btn
                )
            )
        self._connect_value_refresh(editor, spec)

    def _watch_row_clicks(self, target: QWidget, entry: tuple[str, Any, QWidget]) -> None:
        if target in self._row_watch_to_entry:
            return
        self._row_watch_to_entry[target] = entry
        target.installEventFilter(self)

    def _connect_value_refresh(self, editor: QWidget, spec: Any) -> None:
        def _refresh(*_args: Any) -> None:
            if not _is_valid(self) or not _is_valid(editor):
                return
            if self._active_editor is editor and self.is_help_visible():
                self._render_active(spec, editor, preserve_scroll=True, focus_body=False)

        if isinstance(editor, PathPicker):
            editor.path_changed.connect(_refresh)
        elif isinstance(editor, QComboBox):
            editor.currentIndexChanged.connect(_refresh)
        elif isinstance(editor, QCheckBox):
            editor.toggled.connect(_refresh)
        elif isinstance(editor, (QSpinBox, QDoubleSpinBox)) or hasattr(editor, "valueChanged"):
            editor.valueChanged.connect(_refresh)
        elif isinstance(editor, QLineEdit):
            editor.textChanged.connect(_refresh)

    # ── Row selection & active page sync ─────────────────────────────────

    @staticmethod
    def _caller_for_editor(editor: QWidget) -> QWidget:
        row_container = getattr(editor, "_param_row_container", None)
        if not editor.isEnabled() and isinstance(row_container, QWidget):
            return row_container
        return editor

    def select_row(self, page_key: str, spec: Any, editor: QWidget) -> None:
        """Mark *editor*'s row as selected for *page_key* and switch open Help Dock/Window live."""
        prev = self._selected_by_page.get(page_key)
        if prev is not None and prev[1] is not editor:
            _set_row_selected_style(getattr(prev[1], "_param_row_container", None), False)
        self._selected_by_page[page_key] = (spec, editor)
        _set_row_selected_style(getattr(editor, "_param_row_container", None), True)
        if (_is_valid(self.dock) and self.dock.isVisible()) or (self._floating_open and self._owner_active):
            same = self._active_editor is editor
            self._active_editor = editor
            self._last_caller = self._caller_for_editor(editor)
            self._render_active(spec, editor, preserve_scroll=same, focus_body=False)

    def selected_row_for_page(self, page_key: str | None = None) -> tuple[Any, QWidget] | None:
        key = page_key if page_key is not None else self._active_page_key
        if not key:
            return None
        pair = self._selected_by_page.get(key)
        if pair is None or not _is_valid(pair[1]):
            return None
        return pair

    def _visible_page_entries(self, page: _RegisteredPage) -> list[tuple[Any, QWidget]]:
        """Return selectable rows on *page* in visual card order, skipping hidden/collapsed rows."""
        ordered: list[tuple[Any, QWidget]] = []
        cards: dict[str, SettingsSectionCard] = getattr(page.page_widget, "_section_cards", {})
        by_row: dict[QWidget, tuple[Any, QWidget]] = {}
        for _k, ed in page.widgets:
            rc = getattr(ed, "_param_row_container", None)
            if isinstance(rc, QWidget) and hasattr(ed, "_param_spec"):
                by_row[rc] = (ed._param_spec, ed)
        for extra in page.extra_widgets:
            rc = getattr(extra, "_param_row_container", None)
            if isinstance(rc, QWidget) and hasattr(extra, "_param_spec"):
                by_row[rc] = (extra._param_spec, extra)
        if cards:
            for card in cards.values():
                if card.isHidden() or (isinstance(card, CollapsibleSectionCard) and not card.is_expanded()):
                    continue
                for rc in card.row_widgets:
                    if not rc.isHidden() and rc in by_row:
                        ordered.append(by_row[rc])
                for extra in card.extra_widgets:
                    extra_spec = getattr(extra, "_param_spec", None)
                    if extra in page.extra_widgets and not extra.isHidden() and extra_spec is not None:
                        ordered.append((extra_spec, extra))
            return ordered
        for _k, ed in page.widgets:
            rc = getattr(ed, "_param_row_container", None)
            target = rc if isinstance(rc, QWidget) else ed
            ed_spec = getattr(ed, "_param_spec", None)
            if not target.isHidden() and ed_spec is not None:
                ordered.append((ed_spec, ed))
        return ordered

    def _scroll_row_into_view(self, row_container: QWidget) -> None:
        parent = row_container.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(row_container, 0, 24)
                return
            parent = parent.parentWidget()

    def step_selected_row(self, delta: int) -> bool:
        """Move row selection up/down by *delta* on the active page and scroll into view."""
        page = self._pages.get(self._active_page_key or "")
        if page is None or delta == 0:
            return False
        entries = self._visible_page_entries(page)
        if not entries:
            return False
        cur = self.selected_row_for_page(page.page_key)
        idx = next((i for i, (_s, ed) in enumerate(entries) if cur and ed is cur[1]), -1)
        next_idx = (0 if delta > 0 else len(entries) - 1) if idx < 0 else max(0, min(len(entries) - 1, idx + delta))
        spec, editor = entries[next_idx]
        self.select_row(page.page_key, spec, editor)
        rc = getattr(editor, "_param_row_container", None)
        if isinstance(rc, QWidget) and _is_valid(rc):
            rc.setFocus(Qt.FocusReason.OtherFocusReason)
            self._scroll_row_into_view(rc)
        return True

    def set_active_page(self, page_key: str) -> None:
        """Track the currently visible page and sync an open Help Dock or detached window to it."""
        self._active_page_key = page_key
        dock_live = _is_valid(self.dock) and self.dock.isVisible()
        float_live = self._floating_open and self._owner_active
        if dock_live or float_live:
            selected = self.selected_row_for_page(page_key)
            if selected is not None:
                spec, editor = selected
                self._active_editor = editor
                self._render_active(spec, editor, focus_body=False)
                return
            self.show_active_page_overview(focus_body=False)

    def refresh_active(self) -> None:
        """Re-render the currently shown parameter (e.g. after a preset switch)."""
        if not _is_valid(self) or not self.is_help_visible():
            return
        editor = self._active_editor
        if editor is not None and _is_valid(editor) and hasattr(editor, "_param_spec"):
            self._render_active(editor._param_spec, editor, preserve_scroll=True, focus_body=False)

    # ── Help display, detach/reattach & focus management ─────────────────

    def is_help_visible(self) -> bool:
        dock_vis = _is_valid(self.dock) and self.dock.isVisible()
        pop_vis = _is_valid(self.popover) and self.popover.isVisible()
        win_vis = (
            self._floating_open
            and self._floating_window is not None
            and _is_valid(self._floating_window)
            and self._floating_window.isVisible()
        )
        return bool(dock_vis or pop_vis or win_vis)

    def _use_popover(self) -> bool:
        width = self._host.width() if _is_valid(self._host) else 0
        return 0 < width < NARROW_POPOVER_BREAKPOINT

    def _resolve_owner_window(self) -> QWidget | None:
        if self._window_parent is not None and _is_valid(self._window_parent):
            return self._window_parent
        if _is_valid(self._host):
            win = self._host.window()
            if win is not None and _is_valid(win):
                return win
        return None

    def _ensure_floating_window(self) -> tuple[DetachedHelpWindow, ParamHelpBody]:
        if self._floating_window is None or not _is_valid(self._floating_window):
            win = DetachedHelpWindow(
                "SessionPrep \u2014 Setting Help",
                parent=self._resolve_owner_window(),
            )
            win.user_closed.connect(self._on_floating_user_closed)
            win.geometry_committed.connect(self._on_floating_geometry_committed)
            self._floating_window = win
        if self._floating_body is None or not _is_valid(self._floating_body):
            body = ParamHelpBody(self._floating_window)
            body.reattach_requested.connect(self.reattach_help)
            body.close_requested.connect(self._on_floating_user_closed)
            self._floating_body = body
        self._floating_body.set_detached_ui(True, narrow_fallback=self._use_popover())
        return self._floating_window, self._floating_body

    def _on_floating_geometry_committed(self, rect: QRect) -> None:
        if not self._owner_active:
            return
        self._help_store.set_geometry(HELP_FAMILY_SETTING, rect, persist=True)

    def _on_floating_user_closed(self) -> None:
        if not _is_valid(self) or not self._floating_open:
            return
        if self._shared_floating_window is not None and not self._owner_active:
            return
        self.close_help(restore_focus=True, activate_owner=True)

    def _sync_controls(self) -> None:
        visible = self.is_help_visible()
        if _is_valid(self._esc_shortcut):
            self._esc_shortcut.setEnabled(visible)
        if _is_valid(self._toggle_btn):
            assert self._toggle_btn is not None
            self._toggle_btn.blockSignals(True)
            self._toggle_btn.setChecked(visible)
            self._toggle_btn.blockSignals(False)

    def _restore_caller_focus(self, *, activate_owner: bool = False) -> None:
        if activate_owner:
            owner = self._resolve_owner_window()
            if owner is not None and owner.isVisible():
                owner.activateWindow()
        caller = self._last_caller
        if _is_valid(caller):
            assert caller is not None
            if (
                caller.isVisible()
                and caller.isEnabled()
                and self._is_in_visible_scroll_viewport(caller)
            ):
                caller.setFocus(Qt.FocusReason.OtherFocusReason)

    def _ref_for_widget(self, spec: Any, editor: QWidget) -> tuple[str, Any]:
        return (
            str(getattr(editor, "_param_ref_label", "Default")),
            getattr(editor, "_param_ref_value", spec.default),
        )

    def _show_in_floating(
        self,
        title: str,
        html: str,
        *,
        active_key: str | None,
        preserve_scroll: bool = False,
        scroll_value: int | None = None,
        focus_body: bool = True,
    ) -> None:
        self.dock.hide()
        self._hide_popover_silently()
        win, body = self._ensure_floating_window()
        was_visible = win.isVisible()
        same_key = active_key is not None and active_key == self._floating_active_key
        self._floating_active_key = active_key
        win.set_body(body)
        body.set_content(title, html, preserve_scroll=(preserve_scroll and same_key))
        if scroll_value is not None:
            body.browser.verticalScrollBar().setValue(scroll_value)
        self._floating_open = True
        if self._owner_active:
            if not was_visible:
                win.apply_geometry(self._help_store.geometry(HELP_FAMILY_SETTING), self._host)
                win.show()
            win.raise_()
            if focus_body:
                win.activateWindow()
                cur_scroll = body.browser.verticalScrollBar().value()
                body.browser.setFocus(Qt.FocusReason.OtherFocusReason)
                body.browser.verticalScrollBar().setValue(cur_scroll)
        self._sync_controls()

    def _hide_popover_silently(self) -> None:
        if _is_valid(self.popover) and self.popover.isVisible():
            self._promoting_from_popover = True
            try:
                self.popover.hide()
            finally:
                self._promoting_from_popover = False

    def _reattach_anchor_widget(self) -> QWidget:
        editor = self._active_editor
        if editor is not None and _is_valid(editor):
            btn = getattr(editor, "_param_help_button", None)
            cand = btn if isinstance(btn, QWidget) else editor
            if _is_valid(cand) and cand.isVisible() and self._is_in_visible_scroll_viewport(cand):
                return cand
        if _is_valid(self._toggle_btn) and self._toggle_btn is not None and self._toggle_btn.isVisible():
            return self._toggle_btn
        return self._host

    @staticmethod
    def _is_in_visible_scroll_viewport(widget: QWidget) -> bool:
        parent = widget.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                vp = parent.viewport()
                top_left = widget.mapTo(vp, widget.rect().topLeft())
                rect = QRect(top_left, widget.size())
                return vp.rect().intersects(rect)
            parent = parent.parentWidget()
        return True

    def _render_active(
        self,
        spec: Any,
        editor: QWidget,
        *,
        anchor: QWidget | None = None,
        preserve_scroll: bool = False,
        scroll_value: int | None = None,
        focus_body: bool = False,
    ) -> None:
        ref_label, ref_value = self._ref_for_widget(spec, editor)
        current_value = _read_widget(editor)
        if self._help_store.is_detached(HELP_FAMILY_SETTING):
            html = render_param_help_html(
                spec, current_value=current_value, ref_label=ref_label, ref_value=ref_value
            )
            self._show_in_floating(
                str(spec.label or spec.key),
                html,
                active_key=str(spec.key),
                preserve_scroll=preserve_scroll,
                scroll_value=scroll_value,
                focus_body=focus_body,
            )
            return
        if self._use_popover():
            self.dock.hide()
            target = anchor or self._reattach_anchor_widget()
            self.popover.show_param_near(
                target,
                spec,
                current_value=current_value,
                ref_label=ref_label,
                ref_value=ref_value,
            )
            if scroll_value is not None:
                self.popover.panel.browser.verticalScrollBar().setValue(scroll_value)
            if focus_body:
                self.popover.panel.browser.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self._hide_popover_silently()
            self.dock.show_param(
                spec,
                current_value=current_value,
                ref_label=ref_label,
                ref_value=ref_value,
                preserve_scroll=preserve_scroll,
            )
            if scroll_value is not None:
                self.dock.panel.browser.verticalScrollBar().setValue(scroll_value)
            if focus_body:
                self.dock.panel.browser.setFocus(Qt.FocusReason.OtherFocusReason)
        self._sync_controls()

    def detach_help(self) -> None:
        """Promote live Dock or narrow Popover into the persistent floating Qt.Tool window."""
        scroll_val = 0
        if _is_valid(self.popover) and self.popover.isVisible():
            scroll_val = self.popover.panel.browser.verticalScrollBar().value()
        elif _is_valid(self.dock) and self.dock.isVisible():
            scroll_val = self.dock.panel.browser.verticalScrollBar().value()
        self._help_store.set_detached(HELP_FAMILY_SETTING, True)
        editor = self._active_editor
        if editor is not None and _is_valid(editor) and hasattr(editor, "_param_spec"):
            self._render_active(
                editor._param_spec, editor, scroll_value=scroll_val, focus_body=True
            )
        else:
            self.show_active_page_overview(scroll_value=scroll_val, focus_body=True)
        self.detached_changed.emit(True)

    def reattach_help(self) -> None:
        """Dock floating Setting Help back into RightHelpDock (or Popover when < 900 px)."""
        scroll_val = (
            self._floating_body.browser.verticalScrollBar().value()
            if (self._floating_body is not None and _is_valid(self._floating_body))
            else 0
        )
        win = self._floating_window
        if win is not None and _is_valid(win):
            geom = win.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_SETTING, geom, persist=True)
            win.hide()
        self._floating_open = False
        self._help_store.set_detached(HELP_FAMILY_SETTING, False)
        owner = self._resolve_owner_window()
        if owner is not None and owner.isVisible():
            owner.activateWindow()
        editor = self._active_editor
        if editor is not None and _is_valid(editor) and hasattr(editor, "_param_spec"):
            self._render_active(
                editor._param_spec,
                editor,
                anchor=self._reattach_anchor_widget(),
                scroll_value=scroll_val,
                focus_body=True,
            )
        else:
            self.show_active_page_overview(
                anchor=self._toggle_btn or self._host,
                scroll_value=scroll_val,
                focus_body=True,
            )
        self.detached_changed.emit(False)

    def set_owner_active(self, active: bool) -> None:
        """Auto-hide detached Setting Help when switching away from its tab/phase or opening modals."""
        self._owner_active = bool(active)
        win = self._floating_window
        if not self._floating_open:
            if (
                self._owner_active
                and _is_valid(self.dock)
                and self.dock.isVisible()
                and self._help_store.is_detached(HELP_FAMILY_SETTING)
            ):
                self.dock.hide()
            self._sync_controls()
            return
        if self._owner_active:
            if not self._help_store.is_detached(HELP_FAMILY_SETTING):
                self._floating_open = False
                self._sync_controls()
                return
            editor = self._active_editor
            if editor is not None and _is_valid(editor) and hasattr(editor, "_param_spec"):
                self._render_active(editor._param_spec, editor, preserve_scroll=True, focus_body=False)
            else:
                self.show_active_page_overview(focus_body=False)
            return
        if win is not None and _is_valid(win) and win.isVisible():
            geom = win.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_SETTING, geom, persist=True)
            if self._shared_floating_window is None:
                win.hide()
        self._sync_controls()

    def transfer_shared_floating_out(self) -> bool:
        """Yield a shared floating window to a sibling tab without hiding it."""
        was_open = self._floating_open
        if was_open:
            win = self._floating_window
            if win is not None and _is_valid(win):
                geom = win.capture_geometry()
                if geom is not None:
                    self._help_store.set_geometry(HELP_FAMILY_SETTING, geom, persist=True)
            self._floating_open = False
        self._owner_active = False
        self._sync_controls()
        return was_open

    def adopt_shared_floating(self) -> None:
        """Take ownership of an already-visible shared floating window without stealing focus."""
        self._owner_active = True
        if not self._help_store.is_detached(HELP_FAMILY_SETTING):
            self._sync_controls()
            return
        selected = self.selected_row_for_page()
        if selected is not None:
            spec, editor = selected
            self._active_editor = editor
            self._render_active(spec, editor, focus_body=False)
            return
        self.show_active_page_overview(focus_body=False)

    def dispose(self) -> None:
        """Save geometry and cleanly tear down any owned floating Setting Help window."""
        win = self._floating_window
        self._floating_open = False
        if win is not None and _is_valid(win) and self._shared_floating_window is None:
            geom = win.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_SETTING, geom, persist=True)
            win.close_for_teardown()
            win.deleteLater()
            self._floating_window = None
            self._floating_body = None
        if _is_valid(self.popover):
            self._hide_popover_silently()

    def _on_row_help_clicked(
        self, page_key: str, spec: Any, editor: QWidget, button: QPushButton
    ) -> None:
        if self.is_help_visible() and self._active_editor is editor:
            self.close_help(restore_focus=button.hasFocus())
            return
        self.select_row(page_key, spec, editor)
        restore_target: QWidget | None = button if button.hasFocus() else None
        self.show_help_for_widget(spec, editor, caller=restore_target, anchor=button)

    def show_help_for_widget(
        self,
        spec: Any,
        editor: QWidget,
        *,
        caller: QWidget | None = None,
        anchor: QWidget | None = None,
    ) -> None:
        """Open Help for *spec* (Detached Qt.Tool if preferred, else Dock >= 900 px or Popover)."""
        same = self._active_editor is editor and self.is_help_visible()
        self._active_editor = editor
        self._last_caller = caller
        self._render_active(
            spec,
            editor,
            anchor=anchor or caller,
            preserve_scroll=same,
            focus_body=self._help_store.is_detached(HELP_FAMILY_SETTING),
        )

    def open_help_for_focused(self) -> None:
        """Open Help for the focused control, else the active page's selected row, else Page Overview."""
        focus = self._host.focusWidget() if _is_valid(self._host) else None
        if focus in self._editor_to_entry:
            page_key, spec, editor = self._editor_to_entry[focus]
            self.select_row(page_key, spec, editor)
            self.show_help_for_widget(spec, editor, caller=focus)
            return
        selected = self.selected_row_for_page()
        if selected is not None:
            spec, editor = selected
            row_container = getattr(editor, "_param_row_container", None)
            caller = (
                row_container
                if (not editor.isEnabled() and isinstance(row_container, QWidget))
                else editor
            )
            self.show_help_for_widget(spec, editor, caller=caller)
            return
        self.show_active_page_overview(
            anchor=self._toggle_btn or self._host,
            focus_body=self._help_store.is_detached(HELP_FAMILY_SETTING),
        )

    def show_active_page_overview(
        self,
        *,
        anchor: QWidget | None = None,
        scroll_value: int | None = None,
        focus_body: bool = False,
    ) -> None:
        """Display the active page's Help overview in Detached Window, Dock, or narrow Popover."""
        page = self._pages.get(self._active_page_key or "")
        title = page.title if page is not None else "Settings"
        specs = (
            [w._param_spec for _, w in page.widgets if hasattr(w, "_param_spec")]
            if page is not None
            else []
        )
        self._active_editor = None
        self._last_caller = anchor if _is_valid(anchor) else self._toggle_btn
        if self._help_store.is_detached(HELP_FAMILY_SETTING):
            self._show_in_floating(
                title,
                render_page_overview_html(title, specs),
                active_key=None,
                scroll_value=scroll_value,
                focus_body=focus_body,
            )
            return
        if self._use_popover():
            self.dock.hide()
            self.popover.show_overview_near(anchor or self._toggle_btn or self._host, title, specs)
            if scroll_value is not None:
                self.popover.panel.browser.verticalScrollBar().setValue(scroll_value)
            if focus_body:
                self.popover.panel.browser.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self._hide_popover_silently()
            self.dock.show_overview(title, specs)
            if scroll_value is not None:
                self.dock.panel.browser.verticalScrollBar().setValue(scroll_value)
            if focus_body:
                self.dock.panel.browser.setFocus(Qt.FocusReason.OtherFocusReason)
        self._sync_controls()

    def close_help(self, *, restore_focus: bool = True, activate_owner: bool = False) -> None:
        """Hide Dock/Popover/Detached Window (keeping detached preference) and restore caller focus."""
        if _is_valid(self.dock):
            self.dock.hide()
        self._hide_popover_silently()
        if self._floating_open:
            self._floating_open = False
            win = self._floating_window
            if win is not None and _is_valid(win):
                geom = win.capture_geometry()
                if geom is not None:
                    self._help_store.set_geometry(HELP_FAMILY_SETTING, geom, persist=True)
                win.hide()
        self._sync_controls()
        if restore_focus:
            self._restore_caller_focus(activate_owner=activate_owner)

    def _on_escape_shortcut(self) -> None:
        if _is_valid(self._filter_edit):
            assert self._filter_edit is not None
            if self._filter_edit.hasFocus() and self._filter_edit.text():
                self._filter_edit.clear()
                return
        if self.is_help_visible():
            self.close_help(restore_focus=True)

    def _on_toggle_clicked(self, checked: bool) -> None:
        if checked:
            self.open_help_for_focused()
        else:
            self.close_help(restore_focus=False)

    def _on_popover_closed(self) -> None:
        if not _is_valid(self) or self._promoting_from_popover:
            return
        self._sync_controls()
        self._restore_caller_focus()

    # ── Event filter (row clicks, focus-follow, resize narrow guard, Esc on filter) ──

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not _is_valid(self) or not hasattr(self, "_host"):
            return False
        etype = event.type()
        if watched is self._host and etype == QEvent.Type.Resize:
            if _is_valid(self.dock) and self.dock.isVisible() and self._use_popover():
                self.dock.hide()
                self._sync_controls()
            if self._floating_body is not None and _is_valid(self._floating_body):
                self._floating_body.update_reattach_tooltip(narrow_fallback=self._use_popover())
            return super().eventFilter(watched, event)

        if watched is self._filter_edit and etype in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            if getattr(event, "key", lambda: None)() == Qt.Key.Key_Escape and self._filter_edit.text():
                if etype == QEvent.Type.ShortcutOverride:
                    event.accept()
                    return True
                self._filter_edit.clear()
                return True

        if etype == QEvent.Type.KeyPress and watched in self._row_container_to_entry:
            key = getattr(event, "key", lambda: None)()
            if key == Qt.Key.Key_Up:
                self.step_selected_row(-1)
                return True
            if key == Qt.Key.Key_Down:
                self.step_selected_row(1)
                return True

        if etype == QEvent.Type.MouseButtonPress and watched in self._row_watch_to_entry:
            page_key, spec, editor = self._row_watch_to_entry[watched]
            if _is_valid(editor):
                self.select_row(page_key, spec, editor)
                if watched in self._row_container_to_entry or isinstance(watched, QLabel):
                    rc = getattr(editor, "_param_row_container", None)
                    if isinstance(rc, QWidget) and _is_valid(rc):
                        rc.setFocus(Qt.FocusReason.MouseFocusReason)
        elif etype == QEvent.Type.FocusIn and watched in self._editor_to_entry:
            page_key, spec, editor = self._editor_to_entry[watched]
            if _is_valid(editor):
                self.select_row(page_key, spec, editor)
        return super().eventFilter(watched, event)

    # ── Live Filter settings… ────────────────────────────────────────────

    def set_before_filter_hook(self, callback: Callable[[], None] | None) -> None:
        """Register a hook invoked before executing a non-empty live settings filter."""
        self._on_before_filter = callback

    def apply_filter(self, query: str) -> int:
        """Filter parameter rows, section cards, and registered tree items by *query*."""
        was_active = bool(self._current_query)
        self._current_query = query.strip()
        active = bool(self._current_query)
        if active and self._on_before_filter is not None:
            self._on_before_filter()
        if active and not was_active:
            self._capture_collapsible_states()

        total_matches = 0
        parent_items: set[QTreeWidgetItem] = set()
        trees: set[QTreeWidget] = set()
        for page in self._pages.values():
            page_matches = self._filter_page(page, self._current_query, active)
            total_matches += page_matches
            item = page.tree_item
            if item is None:
                continue
            if item.treeWidget() is not None:
                trees.add(item.treeWidget())
            if item.childCount() == 0:
                item.setHidden(active and page_matches == 0)
            if item.parent() is not None:
                parent_items.add(item.parent())

        self._update_parent_tree_visibility(parent_items, active)
        if not active and was_active:
            self._restore_collapsible_states()
        elif active:
            self._select_visible_tree_item_if_hidden(trees)
        self.filter_changed.emit(self._current_query)
        return total_matches

    def _capture_collapsible_states(self) -> None:
        self._pre_filter_expanded.clear()
        for page in self._pages.values():
            cards: dict[str, SettingsSectionCard] = getattr(page.page_widget, "_section_cards", {})
            for card in cards.values():
                if isinstance(card, CollapsibleSectionCard):
                    self._pre_filter_expanded[card] = card.is_expanded()

    def _restore_collapsible_states(self) -> None:
        for card, expanded in self._pre_filter_expanded.items():
            if _is_valid(card):
                card.set_expanded(expanded)
        self._pre_filter_expanded.clear()

    def _update_parent_tree_visibility(self, parents: set[QTreeWidgetItem], active: bool) -> None:
        for parent in parents:
            if not active:
                parent.setHidden(False)
                continue
            any_child = any(not parent.child(i).isHidden() for i in range(parent.childCount()))
            parent_page = next((p for p in self._pages.values() if p.tree_item is parent), None)
            self_matches = parent_page is not None and any(
                _spec_matches_query(w._param_spec, self._current_query)
                for _, w in parent_page.widgets
                if hasattr(w, "_param_spec")
            )
            parent.setHidden(not (any_child or self_matches))

    def _select_visible_tree_item_if_hidden(self, trees: set[QTreeWidget]) -> None:
        for tree in trees:
            cur = tree.currentItem()
            if cur is None or not cur.isHidden():
                continue
            first_visible = self._first_visible_leaf(tree)
            if first_visible is not None:
                tree.setCurrentItem(first_visible)

    def _first_visible_leaf(self, tree: QTreeWidget) -> QTreeWidgetItem | None:
        for i in range(tree.topLevelItemCount()):
            top = tree.topLevelItem(i)
            if top is None or top.isHidden():
                continue
            if top.childCount() == 0:
                return top
            for j in range(top.childCount()):
                child = top.child(j)
                if child is not None and not child.isHidden():
                    return child
            return top
        return None

    def _filter_page(self, page: _RegisteredPage, query: str, active: bool) -> int:
        if not page.widgets and not page.extra_widgets:
            custom_filter = getattr(page.page_widget, "apply_filter", None)
            if callable(custom_filter):
                return int(custom_filter(query if active else ""))
            return 0
        matches = 0
        for _key, editor in page.widgets:
            spec = getattr(editor, "_param_spec", None)
            row = getattr(editor, "_param_row_container", editor)
            matched = True if not active else _spec_matches_query(spec, query)
            row.setVisible(matched)
            if matched:
                matches += 1
        for extra in page.extra_widgets:
            spec = getattr(extra, "_param_spec", None)
            rc = getattr(extra, "_param_row_container", None)
            target = rc if (isinstance(rc, QWidget) and not extra.isAncestorOf(rc)) else extra
            matched = True if not active else _spec_matches_query(spec, query)
            target.setVisible(matched)
            if matched:
                matches += 1
        cards: dict[str, SettingsSectionCard] = getattr(page.page_widget, "_section_cards", {})
        for card in cards.values():
            card_visible = card.update_filter_visibility(filter_active=active)
            if active and card_visible and isinstance(card, CollapsibleSectionCard):
                card.set_expanded(True)
        if page.empty_label is not None:
            page.empty_label.setVisible(active and bool(page.widgets or page.extra_widgets) and matches == 0)
        return matches
