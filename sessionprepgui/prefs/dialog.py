"""Preferences dialog — thin orchestrator.

Creates the two-tab shell (Global / Config Presets), wires up the
self-contained page classes, and owns config-preset CRUD via NamedPresetPanel.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shiboken6 import isValid

from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, VALID_GAIN_STAGING_MODES

from ..help_window import DetachedHelpWindow, HELP_FAMILY_SETTING, HelpWindowStore
from ..settings import _build_default_config_preset
from .config_pages import (
    TemplateEditorWidget,
    load_config_widgets,
    merge_config_widgets,
    read_section_values,
)
from .help_controller import SettingsHelpController
from .lazy_pages import LazyConfigPageBook, LazyStackedWidget
from .page_colors import ColorsPage
from .page_general import GeneralPage
from .page_groups import GroupsPage
from .preset_panel import NamedPresetPanel
from ..controls import content_splitter, fit_navigation_pane, inset_pane, settings_scroll_area
from ..theme import WINDOW_MARGIN
from ..change_marker import (
    MARKER_COLUMN_WIDTH, install_button_marker, install_tab_marker,
    set_button_marker, set_item_marker, set_tab_marker, use_marker_tab_bar)

_UNSAVED = "Unsaved changes"


class PreferencesDialog(QDialog):
    """Hierarchical preferences dialog with tree navigation."""

    def __init__(
        self,
        config: dict[str, Any],
        parent=None,
        *,
        initial_preset_section: str | None = None,
        help_store: HelpWindowStore | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(1150, 700)
        self._config = copy.deepcopy(config)
        self._saved = False
        self._original_global_state: dict[str, Any] = {}
        self._original_config_state: dict[str, Any] = {}
        self._calibrated_preset_sections: set[tuple[str, str]] = set()
        self._global_items: dict[str, QTreeWidgetItem] = {}
        self._preset_items: dict[str, QTreeWidgetItem] = {}
        self._loading_cfg_widgets = False
        self._dirty_signals_ready = False
        self._init_help_support(help_store)

        # Config presets working copy {name: structured_dict}
        self._config_presets_data: dict[str, dict[str, Any]] = copy.deepcopy(
            self._config.get("config_presets", {}))
        if "Default" not in self._config_presets_data:
            self._config_presets_data["Default"] = _build_default_config_preset()
        self._preset_origins = {name: name for name in self._config_presets_data}

        # Pipeline widget registry (populated lazily by LazyConfigPageBook)
        self._cfg_widgets: Any = {}
        self._cfg_daw_custom_widgets: Any = {}
        self._preset_signal_chain_previews: list[Any] = []

        # Pages
        self._general_page = GeneralPage()
        self._colors_page = ColorsPage()
        self._groups_page = GroupsPage(
            color_provider=self._colors_page.color_provider,
            all_colors_provider=self._colors_page.all_colors_provider)
        self._colors_page.colorsChanged.connect(
            self._groups_page.refresh_colors)

        self._init_ui()

        # Load all pages after UI is built
        self._general_page.load(self._config)
        self._colors_page.load(self._config)
        self._groups_page.load(self._config)

        active_cfg = self._config.get("app", {}).get(
            "active_config_preset", "Default")
        self._cfg_panel.set_current(active_cfg)
        self._load_cfg_preset_widgets(active_cfg)
        self._original_global_state = self._current_global_state()
        self._original_config_state = self._current_config_state()
        self._connect_dirty_signals()
        self._update_dirty_indicators()
        if initial_preset_section:
            self.select_preset_section(initial_preset_section)
        self._sync_help_tab_ownership()

    def _init_help_support(self, help_store: HelpWindowStore | None) -> None:
        if help_store is not None:
            self._help_store = help_store
            self._help_store.register_live_config(self._config)
        else:
            self._help_store = HelpWindowStore.from_config(self._config, persist_to_disk=False)
        self._help_disposed = False
        self._active_help_tab_index = 0
        self._shared_help_window = DetachedHelpWindow(
            "SessionPrep \u2014 Setting Help", parent=self
        )

    def _sync_help_tab_ownership(self) -> None:
        cur = self._tabs.currentIndex()
        self._active_help_tab_index = cur
        self._global_help_ctrl.set_owner_active(cur == self._global_tab_index)
        self._preset_help_ctrl.set_owner_active(cur == self._preset_tab_index)

    def _dispose_help(self) -> None:
        if self._help_disposed:
            return
        self._help_disposed = True
        if isValid(self._shared_help_window):
            geom = self._shared_help_window.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_SETTING, geom, persist=True)
        self._global_help_ctrl.dispose()
        self._preset_help_ctrl.dispose()
        if isValid(self._shared_help_window):
            self._shared_help_window.close_for_teardown()
            self._shared_help_window.deleteLater()
        self._help_store.unregister_live_config(self._config)

    def done(self, result: int) -> None:
        self._dispose_help()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._dispose_help()
        super().closeEvent(event)

    # ── Public API ────────────────────────────────────────────────────

    def select_preset_section(self, section_key: str) -> bool:
        """Switch to the Config Presets tab and select *section_key* if present."""
        item = self._preset_items.get(section_key)
        if item is None:
            return False
        self._preset_tree.setCurrentItem(item)
        self._on_tree_selection(item, self._preset_stack, self._preset_page_index)
        self._tabs.setCurrentIndex(self._preset_tab_index)
        return True

    @property
    def saved(self) -> bool:
        return self._saved

    def result_config(self) -> dict[str, Any]:
        """Return the edited config (only valid after Save)."""
        return self._config

    def preset_name_after_save(self, previous: str) -> str:
        """Follow the same preset across renames or fall back after deletion."""
        return next(
            (name for name, origin in self._preset_origins.items() if origin == previous),
            "Default",
        )

    def _active_help_controller(self) -> SettingsHelpController:
        if self._tabs.currentIndex() == self._global_tab_index:
            return self._global_help_ctrl
        return self._preset_help_ctrl

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            ctrl = self._active_help_controller()
            if ctrl.is_help_visible():
                ctrl.close_help(restore_focus=True)
                event.accept()
                return
        elif key == Qt.Key.Key_F1:
            self._active_help_controller().open_help_for_focused()
            event.accept()
            return
        super().keyPressEvent(event)

    # ── UI construction ───────────────────────────────────────────────

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, WINDOW_MARGIN)
        root.setSpacing(0)

        self._tabs = QTabWidget()
        use_marker_tab_bar(self._tabs)
        self._tabs.setDocumentMode(True)
        root.addWidget(self._tabs, 1)

        self._tabs.addTab(self._build_global_tab(), "Global")
        self._global_tab_index = 0
        self._preset_tab_index = self._tabs.addTab(
            self._build_preset_tab(), "Config Presets")
        self._tabs.currentChanged.connect(self._on_main_tab_changed)
        install_tab_marker(self._tabs, self._global_tab_index)
        install_tab_marker(self._tabs, self._preset_tab_index)

        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save)
        btn_box.setContentsMargins(WINDOW_MARGIN, 0, WINDOW_MARGIN, 0)
        self._save_btn = btn_box.button(QDialogButtonBox.StandardButton.Save)
        self._save_btn.setText("Save Preferences")
        install_button_marker(self._save_btn)
        self._save_btn.setDefault(True)
        btn_box.accepted.connect(self._on_save)
        btn_box.rejected.connect(self.reject)
        root.addWidget(btn_box)

    def _build_global_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN, 0)
        layout.setSpacing(0)

        self._global_help_ctrl = SettingsHelpController(
            tab,
            dock_parent=tab,
            help_store=self._help_store,
            window_parent=self,
            shared_floating_window=self._shared_help_window,
        )
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 4)
        hdr.setSpacing(8)
        hdr.addStretch(1)
        self._global_filter_edit = self._global_help_ctrl.build_filter_edit(tab)
        self._global_help_btn = self._global_help_ctrl.build_help_toggle_button(tab)
        hdr.addWidget(self._global_filter_edit)
        hdr.addWidget(self._global_help_btn)
        layout.addLayout(hdr)

        splitter = content_splitter()
        self._global_tree = self._make_nav_tree(140, 200)
        splitter.addWidget(inset_pane(
            self._global_tree, (0, WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN)))
        self._global_stack = QStackedWidget()
        splitter.addWidget(inset_pane(self._global_stack, (0, 0, 0, WINDOW_MARGIN)))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        fit_navigation_pane(splitter)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(splitter, 1)
        body.addWidget(self._global_help_ctrl.dock, 0)
        layout.addLayout(body, 1)

        self._global_page_index: dict[int, int] = {}
        self._global_item_keys: dict[int, str] = {}
        self._populate_global_pages()
        return tab

    def _populate_global_pages(self) -> None:
        def add(key: str, label: str, page: QWidget) -> QTreeWidgetItem:
            item = QTreeWidgetItem(self._global_tree, [label, ""])
            item.setFont(0, QFont("", -1, QFont.Weight.Bold))
            self._register_page(item, page, self._global_stack, self._global_page_index)
            self._global_item_keys[id(item)] = key
            return item

        self._global_items["general"] = add("general", "General", self._general_page)
        self._global_items["colors"] = add("colors", "Colors", self._colors_page)
        self._global_items["groups"] = add("groups", "Groups", self._groups_page)
        self._global_help_ctrl.register_page(
            "general",
            self._general_page.param_page,
            "General",
            self._general_page.param_widgets,
            tree_item=self._global_items["general"],
        )
        self._global_help_ctrl.register_page(
            "colors",
            self._colors_page,
            "Colors",
            [],
            tree_item=self._global_items["colors"],
        )
        self._global_help_ctrl.register_page(
            "groups",
            self._groups_page,
            "Groups",
            [],
            tree_item=self._global_items["groups"],
        )
        self._global_help_ctrl.set_active_page("general")

        self._global_tree.expandAll()
        first = self._global_tree.topLevelItem(0)
        if first:
            self._global_tree.setCurrentItem(first)
        self._global_tree.currentItemChanged.connect(self._on_global_tree_changed)

    def _on_global_tree_changed(
        self, cur: QTreeWidgetItem | None, _prev: QTreeWidgetItem | None
    ) -> None:
        self._on_tree_selection(cur, self._global_stack, self._global_page_index)
        if cur is not None:
            key = self._global_item_keys.get(id(cur))
            if key:
                self._global_help_ctrl.set_active_page(key)

    def _make_nav_tree(self, min_w: int, max_w: int) -> QTreeWidget:
        tree = QTreeWidget()
        tree.setColumnCount(2)
        tree.setHeaderHidden(True)
        tree.setMinimumWidth(min_w)
        tree.setMaximumWidth(max_w)
        tree.header().setStretchLastSection(False)
        tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        tree.setColumnWidth(1, MARKER_COLUMN_WIDTH)
        return tree

    def _build_preset_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN, 0)
        layout.setSpacing(0)

        self._preset_help_ctrl = SettingsHelpController(
            tab,
            dock_parent=tab,
            help_store=self._help_store,
            window_parent=self,
            shared_floating_window=self._shared_help_window,
        )
        self._cfg_panel = NamedPresetPanel(
            list(self._config_presets_data),
            label="Config Preset:",
            protected=frozenset({"Default"}),
        )
        self._cfg_panel.preset_switching.connect(self._on_cfg_switching)
        self._cfg_panel.preset_added.connect(self._on_cfg_added)
        self._cfg_panel.preset_duplicated.connect(self._on_cfg_duplicated)
        self._cfg_panel.preset_renamed.connect(self._on_cfg_renamed)
        self._cfg_panel.preset_deleted.connect(self._on_cfg_deleted)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 4)
        top_bar.setSpacing(8)
        top_bar.addWidget(self._cfg_panel, 1)
        self._preset_filter_edit = self._preset_help_ctrl.build_filter_edit(tab)
        self._preset_help_btn = self._preset_help_ctrl.build_help_toggle_button(tab)
        top_bar.addWidget(self._preset_filter_edit)
        top_bar.addWidget(self._preset_help_btn)
        layout.addLayout(top_bar)

        splitter = content_splitter()
        self._preset_tree = self._make_nav_tree(180, 250)
        splitter.addWidget(inset_pane(
            self._preset_tree, (0, WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN)))
        self._preset_stack = LazyStackedWidget()
        splitter.addWidget(inset_pane(self._preset_stack, (0, 0, 0, WINDOW_MARGIN)))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        fit_navigation_pane(splitter)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(splitter, 1)
        body.addWidget(self._preset_help_ctrl.dock, 0)
        layout.addLayout(body, 1)

        self._preset_book = LazyConfigPageBook(
            self._preset_tree,
            self._preset_stack,
            preset_provider=self._active_preset,
            on_section_built=self._on_preset_section_built,
        )
        self._preset_page_index = self._preset_book.page_index
        self._preset_items = self._preset_book.items_by_key
        self._preset_item_keys = self._preset_book.item_keys
        self._cfg_widgets = self._preset_book.widgets
        self._cfg_daw_custom_widgets = self._preset_book.daw_custom_widgets
        self._preset_help_ctrl.set_before_filter_hook(self._preset_book.materialize_all)
        self._preset_tree.expandAll()
        first = self._preset_tree.topLevelItem(0)
        if first:
            self._preset_tree.setCurrentItem(first)
            self._preset_help_ctrl.set_active_page(self._preset_item_keys.get(id(first), "analysis"))
        self._preset_tree.currentItemChanged.connect(self._on_preset_tree_changed)
        return tab

    def _on_main_tab_changed(self, index: int) -> None:
        prev_index = self._active_help_tab_index
        self._active_help_tab_index = index
        if index == self._preset_tab_index:
            cur = self._preset_tree.currentItem()
            if cur is not None:
                self._preset_book.materialize_item(cur)
                key = self._preset_item_keys.get(id(cur))
                if key:
                    self._preset_help_ctrl.set_active_page(key)
        if prev_index == index:
            return
        outgoing = (
            self._global_help_ctrl
            if prev_index == self._global_tab_index
            else self._preset_help_ctrl
        )
        incoming = (
            self._global_help_ctrl
            if index == self._global_tab_index
            else self._preset_help_ctrl
        )
        if outgoing.transfer_shared_floating_out():
            incoming.adopt_shared_floating()
        else:
            incoming.set_owner_active(True)

    def _on_preset_tree_changed(
        self, cur: QTreeWidgetItem | None, _prev: QTreeWidgetItem | None
    ) -> None:
        self._on_tree_selection(cur, self._preset_stack, self._preset_page_index)
        if cur is not None:
            key = self._preset_item_keys.get(id(cur))
            if key:
                self._preset_help_ctrl.set_active_page(key)

    # ── Tree/stack navigation ─────────────────────────────────────────

    def _register_page(self, item: QTreeWidgetItem, page: QWidget,
                       stack: QStackedWidget,
                       index: dict[int, int]) -> None:
        scroll = settings_scroll_area(page)
        idx = stack.addWidget(scroll)
        index[id(item)] = idx

    def _on_preset_section_built(
        self,
        section_key: str,
        item: QTreeWidgetItem,
        page: QWidget,
        section_widgets: list[tuple[str, QWidget]],
        custom_widget: TemplateEditorWidget | None,
    ) -> None:
        preview = getattr(page, "_signal_chain_preview", None)
        if preview is not None and hasattr(preview, "set_gain_staging_mode_provider"):
            if hasattr(preview, "set_caption_context"):
                preview.set_caption_context("preset")
            preview.set_gain_staging_mode_provider(self._current_preset_default_gain_staging_mode)
            self._preset_signal_chain_previews.append(preview)
            if hasattr(preview, "refresh"):
                preview.refresh()
        if section_key == "analysis":
            combo = dict(section_widgets).get("default_gain_staging_mode")
            if isinstance(combo, QComboBox):
                combo.currentIndexChanged.connect(lambda _i: self._refresh_preset_signal_chain_previews())
        self._preset_help_ctrl.register_page(
            section_key,
            page,
            item.text(0),
            section_widgets,
            tree_item=item,
        )
        if self._dirty_signals_ready:
            self._connect_section_dirty_signals(section_widgets, custom_widget)
        if self._original_config_state:
            self._calibrate_section_baseline(
                self._cfg_panel.current_name, section_key, section_widgets, custom_widget
            )

    def _current_preset_default_gain_staging_mode(self) -> str:
        if self._cfg_widgets.is_built("analysis"):
            analysis_widgets = dict(self._cfg_widgets["analysis"])
            combo = analysis_widgets.get("default_gain_staging_mode")
            if isinstance(combo, QComboBox):
                val = combo.currentData()
                if val in VALID_GAIN_STAGING_MODES:
                    return str(val)
        raw = self._active_preset().get("analysis", {}).get(
            "default_gain_staging_mode", GAIN_STAGING_PRESERVE_MIX,
        )
        return str(raw) if raw in VALID_GAIN_STAGING_MODES else GAIN_STAGING_PRESERVE_MIX

    def _refresh_preset_signal_chain_previews(self) -> None:
        for preview in self._preset_signal_chain_previews:
            if hasattr(preview, "refresh"):
                preview.refresh()

    def _on_tree_selection(self, current: QTreeWidgetItem | None,
                           stack: QStackedWidget,
                           index: dict[int, int]) -> None:
        if current is None:
            return
        idx = index.get(id(current))
        if idx is not None:
            stack.setCurrentIndex(idx)

    # ── Dirty indicators ──────────────────────────────────────────────

    def _connect_dirty_signals(self) -> None:
        self._general_page.preferencesChanged.connect(
            self._update_dirty_indicators)
        self._colors_page.colorsChanged.connect(self._update_dirty_indicators)
        self._groups_page.groupsChanged.connect(self._update_dirty_indicators)
        self._dirty_signals_ready = True
        for section, widgets in self._cfg_widgets.built_items():
            dp_id = section.removeprefix("daw_processors.") if section.startswith("daw_processors.") else None
            custom = (
                dict(self._cfg_daw_custom_widgets.built_items()).get(dp_id)
                if dp_id is not None
                else None
            )
            self._connect_section_dirty_signals(widgets, custom)

    def _connect_section_dirty_signals(
        self,
        widgets: list[tuple[str, QWidget]],
        custom_widget: TemplateEditorWidget | None = None,
    ) -> None:
        for _key, widget in widgets:
            self._connect_widget_dirty_signal(widget)
        if custom_widget is not None and hasattr(custom_widget, "templates_changed"):
            custom_widget.templates_changed.connect(self._update_dirty_indicators)

    def _connect_widget_dirty_signal(self, widget: QWidget) -> None:
        if hasattr(widget, "path_changed"):
            widget.path_changed.connect(
                lambda *_: self._update_dirty_indicators())
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(
                lambda *_: self._update_dirty_indicators())
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(lambda *_: self._update_dirty_indicators())
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)) or hasattr(widget, "valueChanged"):
            widget.valueChanged.connect(
                lambda *_: self._update_dirty_indicators())
        elif isinstance(widget, QLineEdit):
            widget.textChanged.connect(
                lambda *_: self._update_dirty_indicators())

    def _current_global_state(self) -> dict[str, Any]:
        return {
            "general": copy.deepcopy(self._general_page.current_values()),
            "colors": copy.deepcopy(self._colors_page.current_values()),
            "groups": copy.deepcopy(self._groups_page.current_values()),
        }

    @staticmethod
    def _get_preset_section(preset: dict[str, Any], section_key: str) -> Any:
        if section_key == "analysis":
            return preset.get("analysis")
        if section_key == "_presentation":
            return preset.get("presentation")
        for prefix, bucket in (
            ("detectors.", "detectors"),
            ("processors.", "processors"),
            ("daw_processors.", "daw_processors"),
        ):
            if section_key.startswith(prefix):
                return preset.get(bucket, {}).get(section_key.removeprefix(prefix))
        return None

    @staticmethod
    def _set_preset_section(preset: dict[str, Any], section_key: str, value: dict[str, Any]) -> None:
        if section_key == "analysis":
            preset["analysis"] = value
        elif section_key == "_presentation":
            preset["presentation"] = value
        elif section_key.startswith("detectors."):
            preset.setdefault("detectors", {})[section_key.removeprefix("detectors.")] = value
        elif section_key.startswith("processors."):
            preset.setdefault("processors", {})[section_key.removeprefix("processors.")] = value
        elif section_key.startswith("daw_processors."):
            preset.setdefault("daw_processors", {})[section_key.removeprefix("daw_processors.")] = value

    def _calibrate_section_baseline(
        self,
        preset_name: str,
        section_key: str,
        section_widgets: list[tuple[str, QWidget]],
        custom_widget: TemplateEditorWidget | None,
    ) -> None:
        """Align unedited original baseline with widget-normalized readback on first lazy load."""
        if not section_widgets and custom_widget is None:
            return
        orig_name = self._preset_origins.get(preset_name)
        if not orig_name or (orig_name, section_key) in self._calibrated_preset_sections:
            return
        orig_preset = self._original_config_state.get("presets", {}).get(orig_name)
        cur_preset = self._config_presets_data.get(preset_name)
        if orig_preset is None or cur_preset is None:
            return
        self._calibrated_preset_sections.add((orig_name, section_key))
        if self._get_preset_section(cur_preset, section_key) != self._get_preset_section(orig_preset, section_key):
            return
        dp_id = section_key.removeprefix("daw_processors.") if section_key.startswith("daw_processors.") else None
        normalized = read_section_values(section_widgets, custom_widget=custom_widget, processor_id=dp_id)
        self._set_preset_section(cur_preset, section_key, copy.deepcopy(normalized))
        self._set_preset_section(orig_preset, section_key, copy.deepcopy(normalized))

    def _current_config_state(self) -> dict[str, Any]:
        presets = copy.deepcopy(self._config_presets_data)
        current_name = self._cfg_panel.current_name
        if current_name:
            current_preset = presets.setdefault(current_name, {})
            merge_config_widgets(current_preset, self._cfg_widgets, self._cfg_daw_custom_widgets)
        return {
            "active": current_name,
            "presets": presets,
        }

    def _set_tree_icon(self, item: QTreeWidgetItem | None,
                       dirty: bool) -> None:
        if item is not None:
            set_item_marker(item, 1, dirty, _UNSAVED)

    def _set_tab_dirty(self, index: int, label: str, dirty: bool) -> None:
        set_tab_marker(self._tabs, index, dirty, _UNSAVED)

    def _update_dirty_indicators(self) -> None:
        if self._loading_cfg_widgets:
            return

        current_global = self._current_global_state()
        global_dirty = False
        for key, item in self._global_items.items():
            dirty = current_global.get(key) != self._original_global_state.get(key)
            self._set_tree_icon(item, dirty)
            global_dirty = global_dirty or dirty

        config_state = self._current_config_state()
        config_dirty = config_state != self._original_config_state
        self._update_config_tree_dirty_indicators()

        self._set_tab_dirty(self._global_tab_index, "Global", global_dirty)
        self._set_tab_dirty(
            self._preset_tab_index, "Config Presets", config_dirty)

        set_button_marker(self._save_btn, global_dirty or config_dirty, _UNSAVED)

    def _update_config_tree_dirty_indicators(self) -> None:
        dirty_keys = self._config_tree_dirty_keys()
        for key, item in self._preset_items.items():
            self._set_tree_icon(item, key in dirty_keys)

    def _config_tree_dirty_keys(self) -> set[str]:
        current_name = self._cfg_panel.current_name
        original_presets = self._original_config_state.get("presets", {})
        original_preset = original_presets.get(current_name)
        if original_preset is None:
            return set(self._preset_items)

        current_preset = copy.deepcopy(
            self._config_presets_data.get(current_name, {}))
        merge_config_widgets(current_preset, self._cfg_widgets, self._cfg_daw_custom_widgets)

        dirty_keys: set[str] = set()
        if current_preset.get("analysis") != original_preset.get("analysis"):
            dirty_keys.add("analysis")
        if current_preset.get("presentation") != original_preset.get("presentation"):
            dirty_keys.add("_presentation")

        for key in self._cfg_widgets:
            if key.startswith("detectors."):
                section_id = key.removeprefix("detectors.")
                current = current_preset.get("detectors", {}).get(section_id)
                original = original_preset.get("detectors", {}).get(section_id)
                if current != original:
                    dirty_keys.add(key)
            elif key.startswith("processors."):
                section_id = key.removeprefix("processors.")
                current = current_preset.get("processors", {}).get(section_id)
                original = original_preset.get("processors", {}).get(section_id)
                if current != original:
                    dirty_keys.add(key)
            elif key.startswith("daw_processors."):
                section_id = key.removeprefix("daw_processors.")
                current = current_preset.get(
                    "daw_processors", {}).get(section_id)
                original = original_preset.get(
                    "daw_processors", {}).get(section_id)
                if current != original:
                    dirty_keys.add(key)

        if any(key.startswith("detectors.") for key in dirty_keys):
            dirty_keys.add("_presentation")
        if any(key.startswith("processors.") for key in dirty_keys):
            dirty_keys.add("_processors")
        if any(key.startswith("daw_processors.") for key in dirty_keys):
            dirty_keys.add("_daw_processors")
        return dirty_keys

    # ── Config preset helpers ─────────────────────────────────────────

    def _active_preset(self) -> dict[str, Any]:
        name = self._cfg_panel.current_name if hasattr(self, "_cfg_panel") else "Default"
        return self._config_presets_data.get(
            name, self._config_presets_data.get("Default", {}))

    def _save_cfg_preset_widgets(self, name: str | None = None) -> None:
        if name is None:
            name = self._cfg_panel.current_name
        if not name:
            return
        preset = self._config_presets_data.setdefault(name, {})
        merge_config_widgets(preset, self._cfg_widgets, self._cfg_daw_custom_widgets)

    def _load_cfg_preset_widgets(self, name: str) -> None:
        preset = self._config_presets_data.get(name, {})
        self._loading_cfg_widgets = True
        try:
            load_config_widgets(
                self._cfg_widgets, preset, self._cfg_daw_custom_widgets)
        finally:
            self._loading_cfg_widgets = False
        if self._original_config_state:
            built_customs = dict(self._cfg_daw_custom_widgets.built_items())
            for section_key, widgets in self._cfg_widgets.built_items():
                dp_id = (
                    section_key.removeprefix("daw_processors.")
                    if section_key.startswith("daw_processors.")
                    else None
                )
                self._calibrate_section_baseline(
                    name, section_key, widgets, built_customs.get(dp_id) if dp_id else None
                )
        self._refresh_preset_signal_chain_previews()
        self._preset_help_ctrl.refresh_active()

    # ── Config preset signal handlers ────────────────────────────────

    def _on_cfg_switching(self, old: str, new: str) -> None:
        if old and old in self._config_presets_data:
            self._save_cfg_preset_widgets(old)  # old name before combo changed
        self._load_cfg_preset_widgets(new)
        self._update_dirty_indicators()

    def _on_cfg_added(self, name: str) -> None:
        self._config_presets_data[name] = _build_default_config_preset()
        self._load_cfg_preset_widgets(name)
        self._update_dirty_indicators()

    def _on_cfg_duplicated(self, source: str, new: str) -> None:
        self._save_cfg_preset_widgets(source)  # capture any unsaved widget edits
        self._config_presets_data[new] = copy.deepcopy(
            self._config_presets_data.get(source, {}))
        self._load_cfg_preset_widgets(new)
        self._update_dirty_indicators()

    def _on_cfg_renamed(self, old: str, new: str) -> None:
        self._config_presets_data[new] = self._config_presets_data.pop(old, {})
        origin = self._preset_origins.pop(old, None)
        if origin is not None:
            self._preset_origins[new] = origin
        self._update_dirty_indicators()

    def _on_cfg_deleted(self, name: str) -> None:
        self._config_presets_data.pop(name, None)
        self._preset_origins.pop(name, None)
        self._load_cfg_preset_widgets(self._cfg_panel.current_name)
        self._update_dirty_indicators()

    # ── Save ─────────────────────────────────────────────────────────

    def _on_save(self) -> None:
        err = self._general_page.validate()
        if err:
            QMessageBox.warning(self, "Invalid Settings", err)
            return

        self._general_page.commit(self._config)
        self._colors_page.commit(self._config)

        # Validate regex patterns across all group presets before committing
        self._groups_page._save_current()
        for preset_name, groups in self._groups_page._presets_data.items():
            for g in groups:
                if g.get("match_method") == "regex" and g.get("match_pattern", ""):
                    try:
                        re.compile(g["match_pattern"])
                    except re.error as e:
                        QMessageBox.warning(
                            self, "Invalid Regex Pattern",
                            f"Group \u201c{g['name']}\u201d in preset "
                            f"\u201c{preset_name}\u201d has an invalid "
                            f"regular expression:\n\n"
                            f"{g['match_pattern']}\n\n{e}")
                        return

        self._groups_page.commit(self._config)

        self._save_cfg_preset_widgets()
        from sessionpreplib.config import validate_structured_config

        for preset_name, preset_data in self._config_presets_data.items():
            errs = validate_structured_config(preset_data)
            if errs:
                QMessageBox.warning(
                    self,
                    "Invalid Configuration Preset",
                    f"Preset \u201c{preset_name}\u201d has an invalid setting:\n\n{errs[0].message}",
                )
                return

        self._config["config_presets"] = copy.deepcopy(self._config_presets_data)
        self._config.setdefault("app", {})[
            "active_config_preset"] = self._cfg_panel.current_name

        # Remove legacy keys
        for legacy in ("gui", "analysis", "detectors", "processors", "daw_processors"):
            self._config.pop(legacy, None)

        self._saved = True
        self.accept()
