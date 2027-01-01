"""Phase 2 Config tab, preset switching, overrides, dirty markers, and impact routing."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QSize, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.config import (
    ConfigChangeImpact,
    FADER_REBALANCE_P95,
    HEADROOM_MODE_CUSTOM,
    VALID_FADER_REBALANCE_MODES,
    classify_structured_config_change,
    resolve_session_config,
)
from sessionpreplib.processors import default_processors
from sessionpreplib.rendering import build_diagnostic_summary

from ..change_marker import MARKER_COLUMN_WIDTH, set_item_marker, set_tab_marker
from ..controls import (
    GainStagingSelector,
    content_splitter,
    fit_navigation_pane,
    inset_pane,
)
from ..help_window import HelpWindowStore
from ..prefs.config_pages import (
    _config_section_values,
    config_param_qualified_path,
    config_preset_value_for_path,
    load_section_widgets,
)
from ..prefs.help_controller import SettingsHelpController
from ..prefs.lazy_pages import LazyConfigPageBook, LazyStackedWidget
from ..prefs.param_form import ConfigResetButton, _read_widget, _set_widget_value
from ..prefs.param_widgets import load_config_widgets
from ..settings import build_defaults, save_config
from ..shell import MainWindowShell
from ..state import WorkspaceState
from ..tracks.table_widgets import (
    DETAIL_TAB_INSET,
    _PHASE_ANALYSIS,
    _TAB_GROUPS,
    _TAB_SESSION,
)
from .analysis_controller import repair_settings_can_apply

if TYPE_CHECKING:
    from PySide6.QtWidgets import QTabWidget


_V14_POST_HEADROOM_PATHS: frozenset[str] = frozenset({
    "analysis.fader_post_headroom_enabled",
    "analysis.fader_post_max_peak_db",
})

_V13_MIGRATION_PATHS: frozenset[str] = frozenset({
    "analysis.fader_headroom_mode",
    "analysis.fader_headroom_db",
    "analysis.fader_post_headroom_enabled",
    "analysis.fader_post_max_peak_db",
    "analysis.fader_rebalance_mode",
    "analysis.fader_outlier_headroom_db",
    "analysis.fader_rebalance_outlier_relax",
    "analysis.fader_strict_bus_relaxation",
})


class _ResponsiveSessionConfigHeader(QWidget):
    """Phase 2 Session Config header that wraps the Gain Staging control below 660 px."""

    WRAP_BREAKPOINT_PX = 660

    def __init__(
        self,
        preset_group: QWidget,
        gs_group: QWidget,
        reset_btn: QWidget,
        tools_row: QHBoxLayout,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._preset_group = preset_group
        self._gs_group = gs_group
        self._reset_btn = reset_btn
        self._wrapped: bool | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 4)
        outer.setSpacing(4)

        self._row1 = QHBoxLayout()
        self._row1.setContentsMargins(0, 0, 0, 0)
        self._row1.setSpacing(8)
        self._row1.addWidget(self._preset_group, 0)
        self._row1.addWidget(self._gs_group, 0)
        self._row1.addStretch(1)
        self._row1.addWidget(self._reset_btn, 0)
        outer.addLayout(self._row1)

        self._wrap_container = QWidget(self)
        self._wrap_row = QHBoxLayout(self._wrap_container)
        self._wrap_row.setContentsMargins(0, 0, 0, 0)
        self._wrap_row.setSpacing(6)
        self._wrap_row.addStretch(1)
        self._wrap_container.hide()
        outer.addWidget(self._wrap_container)

        outer.addLayout(tools_row)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

    def minimumSizeHint(self) -> QSize:
        base = super().minimumSizeHint()
        row1_wrapped_w = (
            self._preset_group.minimumSizeHint().width()
            + self._reset_btn.minimumSizeHint().width()
            + self._row1.spacing()
        )
        gs_w = self._gs_group.minimumSizeHint().width()
        return QSize(max(row1_wrapped_w, gs_w), base.height())

    @property
    def is_wrapped(self) -> bool:
        return bool(self._wrapped)

    def apply_wrap_for_width(self, width: int) -> None:
        want_wrap = 0 < width < self.WRAP_BREAKPOINT_PX
        if want_wrap == self._wrapped:
            return
        self._wrapped = want_wrap
        if want_wrap:
            self._row1.removeWidget(self._gs_group)
            self._gs_group.setParent(self._wrap_container)
            self._wrap_row.insertWidget(0, self._gs_group, 0)
            self._gs_group.show()
            self._wrap_container.show()
        else:
            self._wrap_row.removeWidget(self._gs_group)
            self._gs_group.setParent(self)
            self._row1.insertWidget(1, self._gs_group, 0)
            self._gs_group.show()
            self._wrap_container.hide()
        self.updateGeometry()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.apply_wrap_for_width(self.width())

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.apply_wrap_for_width(self.width())


class SessionConfigController(QObject):
    """Owns Phase 2 Config tab, per-session overrides, preset switching, and impact routing."""

    config_impact_applied = Signal(object)  # ConfigChangeImpact
    daw_refresh_requested = Signal()
    rebalance_config_changed = Signal()
    prepare_stale_requested = Signal()
    repair_plan_requested = Signal(object)  # list[TrackContext]
    reanalyze_phase1_requested = Signal()
    reanalyze_phase2_requested = Signal()
    groups_dirty_refresh_requested = Signal()
    processing_column_refresh_requested = Signal()
    analysis_column_refresh_requested = Signal()
    summary_render_requested = Signal()
    file_report_refresh_requested = Signal(object)  # TrackContext
    waveform_issues_refresh_requested = Signal()
    waveform_colormap_changed = Signal(str)
    balance_toggle_requested = Signal(bool)
    gain_staging_mode_requested = Signal(str)

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        detail_tabs: QTabWidget | None = None,
        on_is_repair_pending_or_running: Callable[[], bool] | None = None,
        help_store: HelpWindowStore | None = None,
        window_parent: QWidget | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._detail_tabs = detail_tabs
        self._on_is_repair_pending_or_running = on_is_repair_pending_or_running
        self._help_store = help_store
        self._window_parent = window_parent
        self._phase_active = True
        self._modal_suspended = False

        self.session_widgets: Any = {}
        self.session_page_index: dict[int, int] = {}
        self.session_item_keys: dict[int, str] = {}
        self.session_dirty_items: dict[str, Any] = {}
        self.session_daw_custom_widgets: Any = {}
        self._signal_chain_previews: list[Any] = []
        self._loading_widgets = False
        self._state.gain_staging_mode_changed.connect(self._on_state_gain_staging_changed)

        self.page = self._build_tab()
        if self._detail_tabs is not None:
            self._detail_tabs.currentChanged.connect(self._on_detail_tab_changed)
        self._sync_help_owner_active()

    # ── UI construction ──────────────────────────────────────────────────

    def _build_tab(self) -> QWidget:
        page = QWidget()
        page.setAutoFillBackground(True)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(DETAIL_TAB_INSET, DETAIL_TAB_INSET, DETAIL_TAB_INSET, 0)
        layout.setSpacing(0)

        self.help_controller = SettingsHelpController(
            page,
            dock_parent=page,
            help_store=self._help_store,
            window_parent=self._window_parent,
        )

        desc = QLabel(
            "Session-local config adjustments. Changes here apply only to the current session."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #888; font-size: 9pt;")
        layout.addWidget(desc)
        layout.addSpacing(DETAIL_TAB_INSET)

        layout.addWidget(self._build_header())
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)
        body_row.addWidget(self._build_tree_and_stack(), 1)
        body_row.addWidget(self.help_controller.dock, 0)
        layout.addLayout(body_row, 1)
        self._build_session_pages()

        self.session_tree.expandAll()
        first = self.session_tree.topLevelItem(0)
        if first:
            self.session_tree.setCurrentItem(first)
            self.help_controller.set_active_page(self.session_item_keys.get(id(first), "analysis"))
        self.session_tree.currentItemChanged.connect(self._on_tree_selection)
        return page

    def _build_header(self) -> _ResponsiveSessionConfigHeader:
        preset_group = QWidget()
        preset_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        preset_lay = QHBoxLayout(preset_group)
        preset_lay.setContentsMargins(0, 0, 0, 0)
        preset_lay.setSpacing(6)
        preset_lay.addWidget(QLabel("Config Preset:"))
        self.config_preset_combo = QComboBox()
        self.config_preset_combo.setMinimumWidth(110)
        self.populate_config_preset_combo()
        self.config_preset_combo.currentTextChanged.connect(self.on_config_preset_changed)
        preset_lay.addWidget(self.config_preset_combo)

        gs_group = QWidget()
        gs_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        gs_lay = QHBoxLayout(gs_group)
        gs_lay.setContentsMargins(0, 0, 0, 0)
        gs_lay.setSpacing(6)
        self.gain_staging_label = QLabel("Gain Staging:")
        gs_lay.addWidget(self.gain_staging_label)
        self.gain_staging_selector = GainStagingSelector()
        self.gain_staging_selector.set_mode(self._state.gain_staging_mode)
        self.gain_staging_selector.mode_changed.connect(self.gain_staging_mode_requested.emit)
        gs_lay.addWidget(self.gain_staging_selector)

        reset_btn = ConfigResetButton("Revert to Preset")
        reset_btn.setToolTip(
            "Discard all session-specific changes and reload from the selected config preset."
        )
        reset_btn.clicked.connect(self.on_session_config_reset)

        tools_row = QHBoxLayout()
        tools_row.setContentsMargins(0, 0, 0, 0)
        tools_row.setSpacing(8)
        self.filter_edit = self.help_controller.build_filter_edit(min_width=120)
        self.filter_edit.setMaximumWidth(16777215)
        tools_row.addWidget(self.filter_edit, 1)
        self.help_toggle_btn = self.help_controller.build_help_toggle_button()
        tools_row.addWidget(self.help_toggle_btn, 0)

        self.header_widget = _ResponsiveSessionConfigHeader(
            preset_group, gs_group, reset_btn, tools_row,
        )
        return self.header_widget

    @Slot(str)
    def _on_state_gain_staging_changed(self, mode: str) -> None:
        if hasattr(self, "gain_staging_selector"):
            self.gain_staging_selector.set_mode(mode)
        self.refresh_signal_chain_previews()

    def _build_tree_and_stack(self):
        splitter = content_splitter()
        self.session_tree = QTreeWidget()
        self.session_tree.setColumnCount(2)
        self.session_tree.setHeaderHidden(True)
        self.session_tree.setMinimumWidth(160)
        self.session_tree.setMaximumWidth(220)
        self.session_tree.header().setStretchLastSection(False)
        self.session_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.session_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.session_tree.setColumnWidth(1, MARKER_COLUMN_WIDTH)
        splitter.addWidget(
            inset_pane(self.session_tree, (0, DETAIL_TAB_INSET, DETAIL_TAB_INSET, DETAIL_TAB_INSET))
        )

        self.session_stack = LazyStackedWidget()
        splitter.addWidget(inset_pane(self.session_stack, (0, 0, 0, DETAIL_TAB_INSET)))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        fit_navigation_pane(splitter)
        return splitter

    def _build_session_pages(self) -> None:
        self._session_book = LazyConfigPageBook(
            self.session_tree,
            self.session_stack,
            preset_provider=self._state.effective_session_config,
            on_section_built=self._on_session_section_built,
            on_reset=self.on_session_config_field_reset,
            session_local=True,
        )
        self.session_page_index = self._session_book.page_index
        self.session_dirty_items = self._session_book.items_by_key
        self.session_item_keys = self._session_book.item_keys
        self.session_widgets = self._session_book.widgets
        self.session_daw_custom_widgets = self._session_book.daw_custom_widgets
        self.help_controller.set_before_filter_hook(self._session_book.materialize_all)

    def set_phase_active(self, active: bool) -> None:
        self._phase_active = bool(active)
        self._sync_help_owner_active()

    def set_modal_suspended(self, suspended: bool) -> None:
        self._modal_suspended = bool(suspended)
        self._sync_help_owner_active()

    def _sync_help_owner_active(self) -> None:
        tab_active = (
            self._detail_tabs is None
            or self._detail_tabs.currentIndex() == _TAB_SESSION
        )
        self.help_controller.set_owner_active(
            self._phase_active and not self._modal_suspended and tab_active
        )

    def dispose(self) -> None:
        self.help_controller.dispose()

    def _on_detail_tab_changed(self, index: int) -> None:
        if index == _TAB_SESSION:
            cur = self.session_tree.currentItem()
            if cur is not None:
                self._session_book.materialize_item(cur)
                key = self.session_item_keys.get(id(cur))
                if key:
                    self.help_controller.set_active_page(key)
        self._sync_help_owner_active()

    def _on_session_section_built(
        self,
        section_key: str,
        tree_item: Any,
        page: QWidget,
        section_widgets: list[tuple[str, QWidget]],
        custom_widget: Any,
    ) -> None:
        self._loading_widgets = True
        try:
            load_section_widgets(
                section_key,
                section_widgets,
                self._state.effective_session_config(),
                custom_widget,
                reference_preset=self._state.session_baseline_preset(),
            )
        finally:
            self._loading_widgets = False
        preview = getattr(page, "_signal_chain_preview", None)
        if preview is not None and hasattr(preview, "set_gain_staging_mode_provider"):
            if hasattr(preview, "set_caption_context"):
                preview.set_caption_context("session")
            preview.set_gain_staging_mode_provider(lambda: self._state.gain_staging_mode)
            preview.gain_staging_switch_requested.connect(self.gain_staging_mode_requested.emit)
            preview.balance_switch_requested.connect(lambda: self.balance_toggle_requested.emit(True))
            self._signal_chain_previews.append(preview)
            if hasattr(preview, "refresh"):
                preview.refresh()
        elif preview is not None and hasattr(preview, "set_preserve_balance_provider"):
            preview.set_preserve_balance_provider(lambda: self._state.preserve_incoming_balance)
            preview.balance_switch_requested.connect(lambda: self.balance_toggle_requested.emit(True))
            self._signal_chain_previews.append(preview)
            if hasattr(preview, "refresh"):
                preview.refresh()
        self.help_controller.register_page(
            section_key,
            page,
            tree_item.text(0),
            section_widgets,
            tree_item=tree_item,
        )
        self._connect_section_dirty_signals(section_key, section_widgets, custom_widget)

    def _on_tree_selection(self, current: Any, _previous: Any) -> None:
        if current is None:
            return
        idx = self.session_page_index.get(id(current))
        if idx is not None:
            self.session_stack.setCurrentIndex(idx)
        key = self.session_item_keys.get(id(current))
        if key:
            self.help_controller.set_active_page(key)

    # ── Preset combo & widget loading ────────────────────────────────────

    def select_daw_processor_page(self, label: str = "Pro Tools") -> bool:
        """Select the named DAW processor entry in the Phase 2 Config tree."""
        for i in range(self.session_tree.topLevelItemCount()):
            top = self.session_tree.topLevelItem(i)
            if top is None:
                continue
            for j in range(top.childCount()):
                child = top.child(j)
                if child is not None and child.text(0).strip().lower() == label.strip().lower():
                    self.session_tree.setCurrentItem(child)
                    return True
        return False

    def populate_config_preset_combo(self) -> None:
        combo = self.config_preset_combo
        presets = self._state.config.get(
            "config_presets", build_defaults().get("config_presets", {})
        )
        active = self._state.active_config_preset_name
        combo.blockSignals(True)
        combo.clear()
        for name in presets:
            combo.addItem(name)
        idx = combo.findText(active)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        elif combo.count() > 0:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def refresh_signal_chain_previews(self) -> None:
        """Refresh embedded Pro Tools / DAWproject live signal-chain previews."""
        for preview in self._signal_chain_previews:
            if hasattr(preview, "refresh"):
                preview.refresh()

    def init_session_config(self) -> None:
        self.populate_config_preset_combo()
        if hasattr(self, "gain_staging_selector"):
            self.gain_staging_selector.set_mode(self._state.gain_staging_mode)
        self.load_session_widgets(self._state.effective_session_config())
        self.refresh_signal_chain_previews()
        if self._detail_tabs is not None:
            self._detail_tabs.setTabEnabled(_TAB_SESSION, True)
        self.refresh_phase2_dirty_indicators()

    def load_session_widgets(self, preset: dict[str, Any]) -> None:
        self._loading_widgets = True
        try:
            load_config_widgets(
                self.session_widgets,
                preset,
                self.session_daw_custom_widgets,
                reference_preset=self._state.session_baseline_preset(),
            )
        finally:
            self._loading_widgets = False
        self.refresh_dirty_indicators()
        self.help_controller.refresh_active()

    # ── Reset & edit handlers ────────────────────────────────────────────

    @Slot()
    def on_session_config_reset(self) -> None:
        old_config = self._state.effective_session_config()
        self._state.session_overrides.clear()
        if self._state.rebalance_baseline_token is not None:
            self._state.set_legacy_rebalance_baseline(None)
        preset = self._state.session_baseline_preset()
        self.load_session_widgets(preset)
        self.refresh_effective_config(classify_structured_config_change(old_config, preset))
        self._shell.show_status("Session config reverted to preset.")

    def on_session_config_field_reset(self, path: str, widget: Any) -> None:
        if not self._state.session or self._loading_widgets:
            return
        old_config = self._state.effective_session_config()
        preset_value = config_preset_value_for_path(
            self._state.session_baseline_preset(), path, widget._param_spec.default
        )
        self._state.session_overrides.pop(path, None)
        self._loading_widgets = True
        try:
            _set_widget_value(widget, preset_value)
            widget._set_param_reference(preset_value=preset_value)
        finally:
            self._loading_widgets = False
        self.apply_session_config_edit(old_config)

    def _connect_section_dirty_signals(
        self,
        section: str,
        widgets: list[tuple[str, QWidget]],
        custom_widget: Any = None,
    ) -> None:
        for key, widget in widgets:
            self._connect_widget_dirty_signal(config_param_qualified_path(section, key), widget)
        if custom_widget is not None and section.startswith("daw_processors."):
            processor_id = section.removeprefix("daw_processors.")
            path = f"daw_processors.{processor_id}.{processor_id}_templates"
            custom_widget.templates_changed.connect(
                lambda p=path, w=custom_widget: self.on_session_config_value_changed(p, w.get_templates())
            )

    def _connect_widget_dirty_signal(self, path: str, widget: Any) -> None:
        def edited(*_args: Any) -> None:
            self.on_session_config_value_changed(path, _read_widget(widget))

        if hasattr(widget, "path_changed"):
            widget.path_changed.connect(edited)
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(edited)
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(edited)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)) or hasattr(widget, "valueChanged"):
            widget.valueChanged.connect(edited)
        elif isinstance(widget, QLineEdit):
            widget.textChanged.connect(edited)

    def on_session_config_value_changed(self, path: str, value: Any) -> None:
        if not self._state.session or self._loading_widgets:
            return
        from sessionpreplib.config import validate_structured_config

        old_config = self._state.effective_session_config()
        baseline_tok = self._state.rebalance_baseline_token
        migrating_v14 = baseline_tok == "legacy_v13_no_post_cap" and path in _V14_POST_HEADROOM_PATHS
        migrating_v13 = (
            baseline_tok in ("legacy_p100", "legacy_v12") and path in _V13_MIGRATION_PATHS
        ) or migrating_v14
        base_preset = self._state.active_preset() if migrating_v13 else self._state.session_baseline_preset()
        preserve_custom = (
            migrating_v13
            and path == "analysis.fader_headroom_db"
            and old_config.get("analysis", {}).get("fader_headroom_mode") == HEADROOM_MODE_CUSTOM
        )
        candidate_overrides = {**self._state.session_overrides, path: value}
        if preserve_custom:
            candidate_overrides["analysis.fader_headroom_mode"] = HEADROOM_MODE_CUSTOM
        candidate_cfg = resolve_session_config(base_preset, candidate_overrides)
        errs = validate_structured_config(candidate_cfg)
        if errs:
            self._shell.show_status(f"Invalid setting (not applied): {errs[0].message}")
            return
        if migrating_v13:
            self._state.set_legacy_rebalance_baseline(None)
            if preserve_custom:
                if config_preset_value_for_path(base_preset, "analysis.fader_headroom_mode") == HEADROOM_MODE_CUSTOM:
                    self._state.session_overrides.pop("analysis.fader_headroom_mode", None)
                else:
                    self._state.session_overrides["analysis.fader_headroom_mode"] = HEADROOM_MODE_CUSTOM
            if config_preset_value_for_path(base_preset, path) == value:
                self._state.session_overrides.pop(path, None)
            else:
                self._state.session_overrides[path] = value
            self.load_session_widgets(self._state.effective_session_config())
        else:
            self._state.session_overrides[path] = value
        self.apply_session_config_edit(old_config)
        if migrating_v14:
            self._shell.show_status("Upgraded recalled v13 session to v14 post-fader headroom; updated live.")
        elif migrating_v13:
            self._shell.show_status("Migrated recalled session to v14 fader placement; updated live.")

    def apply_session_config_edit(self, old_config: dict[str, Any]) -> None:
        impact = classify_structured_config_change(old_config, self._state.effective_session_config())
        self.refresh_dirty_indicators()
        self.refresh_effective_config(impact)
        repair_busy = bool(
            self._on_is_repair_pending_or_running and self._on_is_repair_pending_or_running()
        )
        if (impact.requires_phase1 or impact.requires_phase2) and repair_busy:
            phase = "Track Layout" if impact.requires_phase1 else "Phase 2 analysis"
            self._shell.show_status(
                f"Repair checks update automatically. Rerun {phase} to refresh the full session."
            )
        elif impact.requires_phase1:
            self._shell.show_status(
                "Config changed: rerun Track Layout to apply Phase 1 detector settings."
            )
        elif impact.requires_phase2:
            self._shell.show_status("Config changed: press Reanalyze to update Phase 2.")
        elif impact.has_rebalance_change:
            self._shell.show_status("Config changed: fader rebalance updated live.")
        elif impact.daw_keys:
            self._shell.show_status("Config changed: Phase 3 DAW settings updated.")

    # ── Preset switching & impact routing ────────────────────────────────

    @Slot(str)
    def on_config_preset_changed(self, name: str) -> None:
        presets = self._state.config.get(
            "config_presets", build_defaults().get("config_presets", {})
        )
        if name not in presets:
            return
        old_config = self._state.effective_session_config()
        new_config = resolve_session_config(presets[name], self._state.session_overrides)
        impact = classify_structured_config_change(old_config, new_config)

        if self._state.session is not None and not self._confirm_preset_switch(name, impact):
            self.config_preset_combo.blockSignals(True)
            self.config_preset_combo.setCurrentText(self._state.active_config_preset_name)
            self.config_preset_combo.blockSignals(False)
            return

        self._state.set_legacy_rebalance_baseline(None)
        self._state.active_config_preset_name = name
        if self._state.session is None:
            self._state.config.setdefault("app", {})["active_config_preset"] = name
            save_config(self._state.config)
        self.load_session_widgets(new_config)
        self.apply_config_change_impact(impact)

    def _confirm_preset_switch(self, name: str, impact: ConfigChangeImpact) -> bool:
        intro = (
            f"Switching to \u201c{name}\u201d updates inherited settings.\n\n"
            "Session overrides and group assignments will be preserved."
        )
        if impact.requires_phase1:
            intro += "\n\nThe new preset changes Track Layout analysis settings."
        elif impact.requires_phase2:
            intro += "\n\nThe new preset changes Phase 2 analysis or gain planning settings."
        if impact.requires_phase1 or impact.requires_phase2:
            return self.confirm_config_change_reanalysis(impact, intro=intro)
        ans = QMessageBox.question(
            self._shell.dialog_parent(),
            "Switch config preset?",
            intro + "\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return ans == QMessageBox.StandardButton.Yes

    def confirm_config_change_reanalysis(self, impact: ConfigChangeImpact, *, intro: str) -> bool:
        parent = self._shell.dialog_parent()
        if impact.requires_phase1:
            ans = QMessageBox.question(
                parent,
                "Rerun Track Layout?",
                intro
                + "\n\nThese changes affect Track Layout checks such as "
                "dual-mono or one-sided-silence detection. Rerun Track "
                "Layout now to apply them to the current session?\n\n"
                "Topology may change, so review Phase 1 before continuing.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            return ans == QMessageBox.StandardButton.Yes
        if impact.requires_phase2:
            ans = QMessageBox.question(
                parent,
                "Reanalyze Phase 2?",
                intro
                + "\n\nThese changes affect Phase 2 analysis or gain planning. "
                "Reanalyze Phase 2 now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            return ans == QMessageBox.StandardButton.Yes
        return True

    def apply_config_change_impact(self, impact: ConfigChangeImpact) -> None:
        reanalyzing = impact.requires_phase1 or impact.requires_phase2
        self.refresh_effective_config(impact, reanalyzing=reanalyzing)
        if impact.requires_phase1:
            self.reanalyze_phase1_requested.emit()
        elif impact.requires_phase2:
            self.reanalyze_phase2_requested.emit()
        elif not (impact.presentation_keys and self._state.session):
            self.refresh_config_changed_display()
        self.config_impact_applied.emit(impact)

    def refresh_effective_config(self, impact: ConfigChangeImpact, *, reanalyzing: bool = False) -> None:
        if impact.daw_keys:
            self.daw_refresh_requested.emit()
        if any(key.startswith("processors.") and key.endswith("_enabled") for key in impact.phase2_keys):
            self.refresh_enabled_processors()
        if impact.requires_phase1 or impact.requires_phase2:
            self.prepare_stale_requested.emit()
        session = self._state.session
        if session and not reanalyzing and impact.has_rebalance_change:
            self.rebalance_config_changed.emit()
        if session and self._shell.is_phase_enabled(_PHASE_ANALYSIS) and not reanalyzing:
            if impact.repair_keys:
                self.repair_plan_requested.emit(session.tracks)
            elif impact.requires_phase1 or impact.requires_phase2:
                flat = self._state.flat_config()
                tracks = [
                    t for t in session.tracks
                    if t.repair_recipe.active or repair_settings_can_apply(t, flat)
                ]
                if tracks:
                    self.repair_plan_requested.emit(tracks)
        if impact.presentation_keys and session:
            self.refresh_presentation()

    @Slot(str)
    def set_rebalance_mode_override(self, mode: str) -> None:
        """Update session-local ``analysis.fader_rebalance_mode`` from Phase 3 toolbar without reanalysis."""
        norm = str(mode or "").strip().lower()
        if norm not in VALID_FADER_REBALANCE_MODES:
            return
        migrated_v13 = False
        recalled_mode = str(
            self._state.effective_session_config()
            .get("analysis", {})
            .get("fader_rebalance_mode", FADER_REBALANCE_P95)
        )
        if self._state.rebalance_baseline_token is not None and norm != recalled_mode:
            self._state.set_legacy_rebalance_baseline(None)
            migrated_v13 = True
        baseline = str(
            self._state.session_baseline_preset()
            .get("analysis", {})
            .get("fader_rebalance_mode", FADER_REBALANCE_P95)
        )
        if norm == baseline:
            self._state.session_overrides.pop("analysis.fader_rebalance_mode", None)
        else:
            self._state.session_overrides["analysis.fader_rebalance_mode"] = norm
        if self._state.session is not None:
            self.load_session_widgets(self._state.effective_session_config())
            self.refresh_dirty_indicators()
        self.rebalance_config_changed.emit()
        if migrated_v13:
            self._shell.show_status("Migrated recalled session to v13 fader placement; updated live.")

    def refresh_config_changed_display(self) -> None:
        if self._state.session:
            self.summary_render_requested.emit()
        cmap = self._state.config.get("app", {}).get("spectrogram_colormap", "magma")
        self.waveform_colormap_changed.emit(cmap)
        if self._state.current_track:
            self.file_report_refresh_requested.emit(self._state.current_track)

    def refresh_enabled_processors(self) -> None:
        session = self._state.session
        if not session:
            return
        flat = self._state.flat_config()
        new_processors = []
        for proc in default_processors():
            proc.configure(flat)
            if proc.enabled:
                new_processors.append(proc)
        new_processors.sort(key=lambda p: p.priority)
        session.processors = new_processors
        self.processing_column_refresh_requested.emit()

    def refresh_presentation(self) -> None:
        session = self._state.session
        if not session:
            return
        from sessionpreplib.audio import dbfs_offset

        flat = self._state.flat_config()
        if "dbfs_convention" in flat:
            session.config["dbfs_convention"] = flat["dbfs_convention"]
        for det in session.detectors:
            det.configure(flat)
        offset = dbfs_offset(flat)
        for proc in session.processors:
            if hasattr(proc, "_db_offset"):
                proc._db_offset = offset
        self._state.summary = build_diagnostic_summary(session, remaining=True)
        self.summary_render_requested.emit()
        self.analysis_column_refresh_requested.emit()
        if self._state.current_track:
            self.file_report_refresh_requested.emit(self._state.current_track)
            self.waveform_issues_refresh_requested.emit()
        cmap = self._state.config.get("app", {}).get("spectrogram_colormap", "magma")
        self.waveform_colormap_changed.emit(cmap)

    # ── Dirty indicators ─────────────────────────────────────────────────

    def phase2_change_tooltip(self, index: int) -> str:
        name = (
            self._state.active_session_preset
            if index == _TAB_GROUPS
            else self._state.active_config_preset_name
        ) or ""
        kind = "group preset" if index == _TAB_GROUPS else "preset"
        return f"Changed from {kind} \u201c{name}\u201d" if name else f"Changed from {kind}"

    @Slot(int, str, bool)
    def set_detail_tab_dirty(self, index: int, _label: str, dirty: bool) -> None:
        if self._detail_tabs is not None:
            set_tab_marker(self._detail_tabs, index, dirty, self.phase2_change_tooltip(index))

    def refresh_phase2_dirty_indicators(self) -> None:
        self.groups_dirty_refresh_requested.emit()
        self.refresh_dirty_indicators()

    def refresh_dirty_indicators(self) -> None:
        dirty_keys = self.session_config_dirty_keys()
        tooltip = self.phase2_change_tooltip(_TAB_SESSION)
        for key, item in self.session_dirty_items.items():
            set_item_marker(item, 1, key in dirty_keys, tooltip)
        self.set_detail_tab_dirty(_TAB_SESSION, "Config", bool(dirty_keys))

    def session_config_dirty_keys(self) -> set[str]:
        if not self._state.session or not self.session_widgets:
            return set()
        current = self._state.effective_session_config()
        preset = self._state.session_baseline_preset()
        dirty_keys: set[str] = set()
        if _config_section_values(current, "analysis") != _config_section_values(preset, "analysis"):
            dirty_keys.add("analysis")
        if _config_section_values(current, "gain_staging") != _config_section_values(preset, "gain_staging"):
            dirty_keys.add("gain_staging")
        if current.get("presentation") != preset.get("presentation"):
            dirty_keys.add("_presentation")

        for key in self.session_widgets:
            for prefix in ("detectors.", "processors.", "daw_processors."):
                if key.startswith(prefix):
                    group_key = prefix[:-1]
                    section_id = key.removeprefix(prefix)
                    if current.get(group_key, {}).get(section_id) != preset.get(group_key, {}).get(section_id):
                        dirty_keys.add(key)

        if any(key.startswith("detectors.") for key in dirty_keys):
            dirty_keys.add("_presentation")
        if any(key.startswith("daw_processors.") for key in dirty_keys):
            dirty_keys.add("_daw_processors")
        return dirty_keys
