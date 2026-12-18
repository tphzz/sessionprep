"""Phase 3 (Session Assembly) controller: processors, fetch, assembly, folder tree."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
import logging
import os
import re
from typing import Any
import uuid

from PySide6.QtCore import QObject, QThread, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox, QTreeWidgetItem
from shiboken6 import isValid

from sessionpreplib.config import flatten_structured_config
from sessionpreplib.daw_processor import is_repaired_transfer_track
from sessionpreplib.daw_processors import create_runtime_daw_processors
from sessionpreplib.daw_processors.cubase_signal_flow import (
    CLIP_GAIN_CUBASE_MODES,
    effective_cubase_insert_track_trim,
    normalize_cubase_gain_mode,
    resolve_cubase_track_staging,
)
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    CLIP_GAIN_DAWPROJECT_MODES,
    resolve_dawproject_track_staging,
)
from sessionpreplib.daw_processors.logic_signal_flow import (
    REGION_GAIN_LOGIC_MODES,
    normalize_logic_gain_mode,
    resolve_logic_track_staging,
)
from sessionpreplib.daw_processors.reaper_signal_flow import (
    ITEM_GAIN_REAPER_MODES,
    normalize_reaper_gain_mode,
    resolve_reaper_track_staging,
)
from sessionpreplib.daw_processors.reaper_trim import (
    REAPER_TRIM_PLUGIN_LABELS,
    normalize_reaper_trim_plugin,
)
from sessionpreplib.daw_processors.studiopro_signal_flow import (
    CLIP_GAIN_STUDIOPRO_MODES,
    TRIM_PLUGIN_INPUT_FX,
    effective_studiopro_insert_track_trim,
    normalize_studiopro_gain_mode,
    normalize_studiopro_trim_plugin,
    resolve_studiopro_track_staging,
)
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    SessionContext,
    TransferEntry,
)
from sessionpreplib.signal_flow import resolve_effective_gain_mode

from ..analysis.worker import DawCheckWorker, DawFetchWorker, SessionAssemblyWorker
from ..controls import set_action_busy
from ..shell import MainWindowShell
from ..state import WorkspaceState
from ..theme import COLORS, PT_DEFAULT_COLORS
from ..tracks.group_utils import group_color_map, normalize_session_groups, tint_group_color
from ..tracks.table_widgets import _PHASE_SETUP, _SETUP_RIGHT_PLACEHOLDER, _SETUP_RIGHT_TREE
from .banners import (
    CompactSummarySpec,
    build_compact_daw_summary,
    format_compact_bus_token,
    format_compact_gain_mode,
    format_full_gain_mode_label,
)
from .capabilities import coerce_gui_daw_config
from .page import SessionAssemblyPage
from .signal_flow_controller import SignalFlowController
from .strip_controller import StripSilencePreviewController

log = logging.getLogger(__name__)


class SessionAssemblyController(QObject):
    """Owns Phase 3 (Session Assembly) page, workers, folder tree, and assignments."""

    transfer_finished = Signal(bool, str)
    setup_table_refresh_requested = Signal()
    clear_workspace_requested = Signal()
    edit_protools_config_requested = Signal()
    edit_daw_config_requested = Signal(str)
    open_log_viewer_requested = Signal()
    session_config_overrides_changed = Signal()

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        on_capture_session_state: Callable[[], dict[str, Any]],
        on_enqueue_batch_item: Callable[[Any], bool],
        on_is_prepare_running: Callable[[], bool],
        playback: Any = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._on_capture_session_state = on_capture_session_state
        self._on_enqueue_batch_item = on_enqueue_batch_item
        self._on_is_prepare_running = on_is_prepare_running

        self.check_worker: DawCheckWorker | None = None
        self.pending_after_check: Callable[[], None] | None = None
        self.fetch_worker: DawFetchWorker | None = None
        self.transfer_worker: SessionAssemblyWorker | None = None
        self.setup_table_populating: bool = False
        self._offline_ptx_ready: bool | None = None
        self._dawproject_ready: bool | None = None
        self._last_dawproject_audit_warnings: tuple[str, ...] = ()

        self.page = SessionAssemblyPage()
        self.signal_flow_ctrl = SignalFlowController(
            self._state,
            self.page.signal_flow_panel,
            self.page.right_tabs,
            get_pt_options=self._protools_ptx_options,
            get_dp_options=self._dawproject_options,
            get_rp_options=self._reaper_options,
            get_lp_options=self._logic_options,
            get_sp_options=self._studiopro_options,
            get_cb_options=self._cubase_options,
            parent=self,
        )
        self.strip_ctrl = StripSilencePreviewController(
            self._state,
            self._shell,
            self.page,
            playback=playback,
            get_dawproject_topology=lambda: self.signal_flow_ctrl.current_topology,
            parent=self,
        )
        self.strip_ctrl.strip_summary_changed.connect(self._refresh_active_daw_summary_text)
        self.strip_ctrl.session_config_overrides_changed.connect(self._on_strip_session_defaults_saved)
        self._shell.register_phase_progress_layout(_PHASE_SETUP, self.page.main_layout)
        self._connect_page_signals()
        self.configure_daw_processors()
        self.populate_daw_combo()
        self.page.daw_combo.currentIndexChanged.connect(self._on_daw_combo_changed)

    def _connect_page_signals(self) -> None:
        p = self.page
        p.reset_manifest_action.triggered.connect(self.reset_manifest)
        p.fetch_action.clicked.connect(lambda _c=False: self.fetch(ignore_cache=False))
        p.fetch_cached_action.triggered.connect(lambda _c=False: self.fetch(ignore_cache=False))
        p.fetch_ignore_cache_action.triggered.connect(lambda _c=False: self.fetch(ignore_cache=True))
        p.auto_assign_action.triggered.connect(self.auto_assign)
        p.unassign_all_action.triggered.connect(self.unassign_all)
        p.transfer_action.triggered.connect(self.transfer)
        p.setup_table.customContextMenuRequested.connect(self._on_setup_table_context_menu)
        p.setup_table.itemChanged.connect(self._on_setup_table_item_changed)
        p.project_name_edit.textChanged.connect(self._on_project_name_changed)
        p.open_project_btn.clicked.connect(self._on_open_active_project_folder)
        p.folder_tree.tracks_dropped.connect(self.assign_tracks_to_folder)
        p.folder_tree.tracks_unassigned.connect(self.unassign_tracks)
        p.edit_config_btn.clicked.connect(self._emit_edit_daw_config)
        p.open_pt_settings_btn.clicked.connect(self._emit_edit_daw_config)
        p.signal_flow_panel.edit_config_requested.connect(self._emit_edit_daw_config)
        p.open_log_btn.clicked.connect(self.open_log_viewer_requested.emit)
        self.signal_flow_ctrl.signal_flow_updated.connect(self._on_signal_flow_updated)
        self._last_leaf_shift_db: float = 0.0

    # ── Lifecycle & workspace clearing ───────────────────────────────────

    @Slot(bool)
    def set_setup_table_populating(self, value: bool) -> None:
        self.setup_table_populating = value

    def clear_workspace(self) -> None:
        set_action_busy(self.page.transfer_action, False)
        self.page.setup_table.setRowCount(0)
        self.page.folder_tree.clear()
        self.page.clear_rollback_notice()
        self.page.set_dawproject_donor_warning("")
        self.page.set_gain_staging_warning("")
        self.page.set_leaf_balance_summary("")
        self._last_leaf_shift_db = 0.0
        self.page.edit_config_btn.setEnabled(False)
        self.signal_flow_ctrl.clear_workspace()
        self.strip_ctrl.clear_workspace()
        self.page.right_stack.setCurrentIndex(_SETUP_RIGHT_PLACEHOLDER)
        self.page.project_name_edit.clear()
        self._refresh_offline_ptx_readiness()
        self._refresh_dawproject_readiness()
        self._refresh_reaper_readiness()
        self._refresh_logic_readiness()
        self._refresh_studiopro_readiness()
        self._refresh_cubase_readiness()
        self.page.set_dawproject_donor_warning("")

    def has_running_workers(self) -> bool:
        for kind in (DawCheckWorker, DawFetchWorker, SessionAssemblyWorker):
            if any(isValid(w) and w.isRunning() for w in self.findChildren(kind)):
                return True
        return False

    def dispose(self) -> None:
        self.pending_after_check = None
        self.signal_flow_ctrl.dispose()
        self.strip_ctrl.dispose()
        for attr in ("check_worker", "fetch_worker", "transfer_worker"):
            worker = getattr(self, attr, None)
            if isinstance(worker, QThread) and isValid(worker) and worker.isRunning():
                worker.requestInterruption()
                worker.wait()
            setattr(self, attr, None)

    def _on_strip_session_defaults_saved(self) -> None:
        """Immediately apply session-local Strip Silence defaults to active DAW processors."""
        flat = coerce_gui_daw_config(self._state.flat_config())
        for dp in self._state.daw_processors:
            dp.configure(flat)
        if self._state.active_daw_processor is not None:
            self._state.active_daw_processor.configure(flat)
        self.session_config_overrides_changed.emit()

    def mark_signal_flow_stale(self) -> None:
        """Invalidate any cached Signal Flow preview after Phase 2 or config edits."""
        self.signal_flow_ctrl.mark_stale()

    @Slot()
    def on_prepare_state_changed(self) -> None:
        """Refresh Phase 3 controls, routing cues, summary, and Strip Silence cache on Prepare state change."""
        self.update_lifecycle_buttons()
        if self._state.session is not None and self._state.session.transfer_manifest:
            self.populate_folder_tree()
            self._refresh_active_daw_summary_text()
        self.signal_flow_ctrl.mark_stale()
        self.strip_ctrl.invalidate_audio_cache()

    @Slot()
    def on_prepare_completed(self) -> None:
        """Refresh Phase 3 routing tree, summary bar, and Strip Silence cache after Prepare."""
        self._refresh_auto_blank_folders()
        if getattr(self._state.active_daw_processor, "is_blank_project", False):
            self.signal_flow_ctrl.sync_from_session()
        self.populate_folder_tree()
        self._refresh_active_daw_summary_text()
        self.update_lifecycle_buttons()
        self.signal_flow_ctrl.mark_stale()
        self.strip_ctrl.invalidate_audio_cache()

    @Slot()
    def on_balance_mode_changed(self) -> None:
        """Refresh Phase 3 summaries, warnings, and Signal Flow staleness on Gain Staging switch."""
        self.signal_flow_ctrl.mark_stale()
        self._refresh_active_daw_summary_text()
        dp_state = (
            self._state.session.daw_state.get(self._state.active_daw_processor.id, {})
            if self._state.session is not None and self._state.active_daw_processor is not None
            else {}
        )
        self._update_leaf_balance_footer(dp_state.get("signal_flow"))

    def _repaired_wav_counts(self) -> tuple[int, int, bool]:
        session = self._state.session
        if session is None or not session.transfer_manifest:
            return 0, 0, False
        out_map = {t.filename: t for t in session.output_tracks}
        repaired = sum(
            1
            for entry in session.transfer_manifest
            if (tc := out_map.get(entry.output_filename)) is not None and is_repaired_transfer_track(session, tc)
        )
        return repaired, len(session.transfer_manifest), session.prepare_state != "ready"

    def _repaired_wav_summary_fragment(self) -> str:
        repaired, total, stale = self._repaired_wav_counts()
        if repaired <= 0:
            return ""
        return f"Repaired WAVs: {repaired}/{total} (re-Prepare needed)" if stale else f"Repaired WAVs: {repaired}/{total} auto-routed"

    def _shared_summary_extras(self) -> tuple[list[str], list[tuple[str, str]]]:
        tokens: list[str] = []
        details: list[tuple[str, str]] = []
        repaired, total, stale = self._repaired_wav_counts()
        if repaired > 0:
            tokens.append(f"Repaired {repaired}/{total} (re-Prepare)" if stale else f"Repaired {repaired}/{total}")
            details.append((
                "Repaired WAVs",
                f"{repaired}/{total} tracks (re-Prepare needed)" if stale else f"{repaired}/{total} tracks auto-routed",
            ))
        strip_compact = self.strip_ctrl.format_compact_summary_fragment()
        strip_full = self.strip_ctrl.format_summary_fragment()
        if strip_compact:
            tokens.append(strip_compact)
            details.append(("Strip Silence", strip_full.removeprefix("Strip Silence: ").strip()))
        return tokens, details

    def _sync_fader_only_warning(self, opts: dict[str, Any]) -> None:
        if (
            opts.get("gain_staging_mode") != GAIN_STAGING_OFF
            and not opts.get("preserve_balance", True)
            and opts.get("preset_gain_mode") == "fader_only"
        ):
            self.page.set_gain_staging_warning(
                "Fader-only preset has no pre-insert stage in Unity mode",
                tooltip=(
                    "Fader-only preset with Gain Staging: Unity has no pre-insert "
                    "gain stage \u2014 choose Clip Gain / Slot 1 Trim in Session Config."
                ),
            )
            return
        self.page.set_gain_staging_warning("")

    def _emit_edit_daw_config(self) -> None:
        mode = self.signal_flow_ctrl.active_daw_mode()
        if mode == "dawproject":
            self.edit_daw_config_requested.emit("DAWproject")
        elif mode == "reaper":
            self.edit_daw_config_requested.emit("REAPER")
        elif mode == "logic":
            self.edit_daw_config_requested.emit("Logic Pro")
        elif mode == "studiopro":
            self.edit_daw_config_requested.emit("Fender Studio Pro")
        elif mode == "cubase":
            self.edit_daw_config_requested.emit("Cubase / Nuendo")
        else:
            self.edit_daw_config_requested.emit("Pro Tools")
            self.edit_protools_config_requested.emit()

    def _protools_ptx_options(self) -> dict[str, Any]:
        flat = self._state.flat_config()
        gs_mode = self._state.gain_staging_mode
        pt = self.signal_flow_ctrl.active_protools_processor()
        preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        preset_mode = str(flat.get("protools_gain_mode", "clip_gain_and_fader"))
        return {
            "auto_route": bool(flat.get("protools_auto_route_folders", True)),
            "preset_gain_mode": preset_mode,
            "gain_mode": resolve_effective_gain_mode(preset_mode, gain_staging_mode=gs_mode),
            "gain_staging_mode": gs_mode,
            "preserve_balance": preserve,
            "trim_plugin": str(flat.get("protools_trim_plugin", "auto") or "auto"),
            "auto_group_folders": bool(flat.get("protools_auto_group_folders", True)),
            "link_template_vcas": bool(flat.get("protools_link_template_vcas", True)),
            "group_type": str(flat.get("protools_group_type", "Mix/Edit")),
            "stage_bus_faders": (gs_mode != GAIN_STAGING_OFF) and bool(flat.get("protools_stage_bus_faders", True)),
            "pan_law_db": float(flat.get("protools_pan_law_db", -3.0)),
            "fader_ceiling_db": float(pt.fader_ceiling_db) if pt is not None else 12.0,
            "is_blank_project": bool(pt.is_blank_project) if pt is not None else False,
            "remove_unused_aux_tracks": bool(flat.get("protools_remove_unused_aux_tracks", True)),
        }

    def _dawproject_options(self) -> dict[str, Any]:
        flat = self._state.flat_config()
        dp = self.signal_flow_ctrl.active_dawproject_processor()
        gs_mode = self._state.gain_staging_mode
        preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        preset_mode = str(flat.get("dawproject_gain_mode", "trim_and_fader"))
        return {
            "preset_gain_mode": preset_mode,
            "gain_mode": resolve_effective_gain_mode(preset_mode, gain_staging_mode=gs_mode),
            "gain_staging_mode": gs_mode,
            "preserve_balance": preserve,
            "insert_track_trim": bool(flat.get("dawproject_insert_track_trim", True)),
            "trim_plugin": str(flat.get("dawproject_trim_plugin", "auto") or "auto"),
            "apply_trim_gain": bool(flat.get("dawproject_apply_trim_gain", True)),
            "stage_bus_faders": (gs_mode != GAIN_STAGING_OFF) and bool(flat.get("dawproject_stage_bus_faders", True)),
            "pan_law_db": float(flat.get("dawproject_pan_law_db", -3.0)),
            "remove_unused_buses": bool(flat.get("dawproject_remove_unused_buses", True)),
            "fader_ceiling_db": float(dp.fader_ceiling_db) if dp is not None else 6.0,
            "is_blank_project": bool(dp.is_blank_project) if dp is not None else False,
        }

    def _reaper_options(self) -> dict[str, Any]:
        flat = self._state.flat_config()
        rp = self.signal_flow_ctrl.active_reaper_processor()
        gs_mode = self._state.gain_staging_mode
        preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        preset_mode = normalize_reaper_gain_mode(flat.get("reaper_gain_mode"))
        return {
            "preset_gain_mode": preset_mode,
            "gain_mode": resolve_effective_gain_mode(preset_mode, gain_staging_mode=gs_mode),
            "gain_staging_mode": gs_mode,
            "preserve_balance": preserve,
            "insert_track_trim": bool(flat.get("reaper_insert_track_trim", False)),
            "trim_plugin": normalize_reaper_trim_plugin(flat.get("reaper_trim_plugin")),
            "apply_trim_gain": bool(flat.get("reaper_apply_trim_gain", True)),
            "stage_bus_faders": (gs_mode != GAIN_STAGING_OFF) and bool(flat.get("reaper_stage_bus_faders", True)),
            "pan_law_db": float(flat.get("reaper_pan_law_db", 0.0)),
            "remove_empty_folders": bool(flat.get("reaper_remove_empty_folders", True)),
            "apply_track_colors": bool(flat.get("reaper_apply_track_colors", True)),
            "fader_ceiling_db": float(rp.fader_ceiling_db) if rp is not None else 12.0,
            "is_blank_project": bool(rp.is_blank_project) if rp is not None else False,
        }

    def _logic_options(self) -> dict[str, Any]:
        flat = self._state.flat_config()
        lp = self.signal_flow_ctrl.active_logic_processor()
        gs_mode = self._state.gain_staging_mode
        preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        preset_mode = normalize_logic_gain_mode(flat.get("logic_gain_mode"))
        return {
            "preset_gain_mode": preset_mode,
            "gain_mode": resolve_effective_gain_mode(preset_mode, gain_staging_mode=gs_mode),
            "gain_staging_mode": gs_mode,
            "preserve_balance": preserve,
            "insert_track_trim": bool(flat.get("logic_insert_track_trim", False)),
            "apply_trim_gain": bool(flat.get("logic_apply_trim_gain", True)),
            "stage_bus_faders": (gs_mode != GAIN_STAGING_OFF) and bool(flat.get("logic_stage_bus_faders", True)),
            "pan_law_db": float(flat.get("logic_pan_law_db", -3.0)),
            "hide_unused_stacks": bool(flat.get("logic_hide_unused_stacks", True)),
            "apply_track_colors": bool(flat.get("logic_apply_track_colors", True)),
            "fader_ceiling_db": float(lp.fader_ceiling_db) if lp is not None else 6.0,
            "is_blank_project": bool(lp.is_blank_project) if lp is not None else False,
        }

    def _studiopro_options(self) -> dict[str, Any]:
        flat = self._state.flat_config()
        sp = self.signal_flow_ctrl.active_studiopro_processor()
        gs_mode = self._state.gain_staging_mode
        preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        preset_mode = normalize_studiopro_gain_mode(flat.get("studiopro_gain_mode"))
        eff_mode = resolve_effective_gain_mode(preset_mode, gain_staging_mode=gs_mode)
        return {
            "preset_gain_mode": preset_mode,
            "gain_mode": eff_mode,
            "gain_staging_mode": gs_mode,
            "preserve_balance": preserve,
            "insert_track_trim": effective_studiopro_insert_track_trim(
                eff_mode, bool(flat.get("studiopro_insert_track_trim", False))
            ),
            "trim_plugin": normalize_studiopro_trim_plugin(flat.get("studiopro_trim_plugin")),
            "apply_trim_gain": bool(flat.get("studiopro_apply_trim_gain", True)),
            "stage_bus_faders": (gs_mode != GAIN_STAGING_OFF) and bool(flat.get("studiopro_stage_bus_faders", True)),
            "auto_route_folders": bool(flat.get("studiopro_auto_route_folders", True)),
            "remove_empty_folders": bool(flat.get("studiopro_remove_empty_folders", True)),
            "apply_track_colors": bool(flat.get("studiopro_apply_track_colors", True)),
            "fader_ceiling_db": float(sp.fader_ceiling_db) if sp is not None else 10.0,
            "is_blank_project": bool(sp.is_blank_project) if sp is not None else False,
        }

    def _cubase_options(self) -> dict[str, Any]:
        flat = self._state.flat_config()
        cb = self.signal_flow_ctrl.active_cubase_processor()
        gs_mode = self._state.gain_staging_mode
        preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        preset_mode = normalize_cubase_gain_mode(flat.get("cubase_gain_mode"))
        eff_mode = resolve_effective_gain_mode(preset_mode, gain_staging_mode=gs_mode)
        return {
            "preset_gain_mode": preset_mode,
            "gain_mode": eff_mode,
            "gain_staging_mode": gs_mode,
            "preserve_balance": preserve,
            "insert_track_trim": effective_cubase_insert_track_trim(
                eff_mode, bool(flat.get("cubase_insert_track_trim", False))
            ),
            "apply_trim_gain": bool(flat.get("cubase_apply_trim_gain", True)),
            "stage_bus_faders": (gs_mode != GAIN_STAGING_OFF) and bool(flat.get("cubase_stage_bus_faders", True)),
            "auto_route_folders": bool(flat.get("cubase_auto_route_folders", True)),
            "remove_empty_folders": bool(flat.get("cubase_remove_empty_folders", True)),
            "apply_track_colors": bool(flat.get("cubase_apply_track_colors", True)),
            "fader_ceiling_db": float(cb.fader_ceiling_db) if cb is not None else 6.0,
            "is_blank_project": bool(cb.is_blank_project) if cb is not None else False,
        }

    def _active_mode_options(self, mode: str) -> dict[str, Any]:
        if mode == "cubase":
            return self._cubase_options()
        if mode == "studiopro":
            return self._studiopro_options()
        if mode == "logic":
            return self._logic_options()
        if mode == "reaper":
            return self._reaper_options()
        if mode == "dawproject":
            return self._dawproject_options()
        return self._protools_ptx_options()

    def _mode_can_shift(self, mode: str, opts: dict[str, Any]) -> bool:
        if mode == "dawproject":
            return self._dawproject_can_shift(opts)
        if mode in ("reaper", "logic", "studiopro", "cubase"):
            return bool(opts["stage_bus_faders"]) and (
                opts["gain_mode"] == "clip_gain_and_fader"
                or (opts["apply_trim_gain"] and opts["insert_track_trim"] and opts["gain_mode"] == "trim_and_fader")
            )
        if mode == "protools":
            return opts["gain_mode"] == "clip_gain_and_fader" and bool(opts["stage_bus_faders"])
        return False

    def _dawproject_can_shift(self, opts: dict[str, Any]) -> bool:
        if not opts["stage_bus_faders"]:
            return False
        if opts["gain_mode"] == "clip_gain_and_fader":
            return True
        topo = self.signal_flow_ctrl.current_topology
        has_cal = bool(getattr(topo, "has_calibrated_donor", False))
        return bool(
            opts["apply_trim_gain"]
            and opts["insert_track_trim"]
            and has_cal
            and opts["gain_mode"] == "trim_and_fader"
        )

    @Slot(object)
    def _on_signal_flow_updated(self, graph_dict: dict[str, Any] | None) -> None:
        mode = self.signal_flow_ctrl.active_daw_mode()
        can_shift = (
            self._mode_can_shift(mode, self._active_mode_options(mode))
            if mode in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase")
            else False
        )
        raw_shift = (graph_dict or {}).get("leaf_fader_shift_db", 0.0) if (can_shift and isinstance(graph_dict, dict)) else 0.0
        shift = float(raw_shift) if isinstance(raw_shift, (int, float)) and not isinstance(raw_shift, bool) else 0.0
        if abs(shift - self._last_leaf_shift_db) >= 0.05:
            self._last_leaf_shift_db = shift
            self.setup_table_refresh_requested.emit()
        self._update_leaf_balance_footer(graph_dict)

    def _update_leaf_balance_footer(self, graph_dict: dict[str, Any] | None) -> None:
        mode = self.signal_flow_ctrl.active_daw_mode()
        if mode not in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase") or not isinstance(graph_dict, dict):
            self.page.set_leaf_balance_summary("")
            return
        opts = self._active_mode_options(mode)
        uses_clip = (
            mode == "protools"
            or (mode == "dawproject" and opts["gain_mode"] in CLIP_GAIN_DAWPROJECT_MODES)
            or (mode == "reaper" and opts["gain_mode"] in ITEM_GAIN_REAPER_MODES)
            or (mode == "logic" and opts["gain_mode"] in REGION_GAIN_LOGIC_MODES)
            or (mode == "studiopro" and opts["gain_mode"] in CLIP_GAIN_STUDIOPRO_MODES)
            or (mode == "cubase" and opts["gain_mode"] in CLIP_GAIN_CUBASE_MODES)
        )
        nodes = graph_dict.get("nodes") or {}
        leaf_sums: list[float] = []
        for n in nodes.values():
            if not isinstance(n, dict) or n.get("track_type") not in ("Audio", "Instrument"):
                continue
            if n.get("post_fader_peak_db") is None or n.get("is_muted") or n.get("is_inactive") or n.get("is_parallel_parked"):
                continue
            bk = float(n.get("baked_gain_db") or 0.0)
            pre = float(n.get("clip_gain_db") or 0.0) if uses_clip else float(n.get("leaf_trim_db") or 0.0)
            fd = float(n.get("recommended_fader_db") or 0.0)
            leaf_sums.append(round(bk + pre + fd, 1))
        if not leaf_sums:
            self.page.set_leaf_balance_summary("")
            return
        spread = round(max(leaf_sums) - min(leaf_sums), 1)
        const_sum = sorted(leaf_sums)[len(leaf_sums) // 2]
        can_shift = self._mode_can_shift(mode, opts)
        shift = float(graph_dict.get("leaf_fader_shift_db") or 0.0) if can_shift else 0.0
        sum_txt = "0.0 dB" if abs(const_sum) < 0.05 else f"{const_sum:+.1f} dB"
        if mode == "cubase" and not uses_clip:
            pre_lbl = "pre-gain"
        elif mode == "studiopro" and not uses_clip:
            pre_lbl = "pre-insert trim"
        else:
            pre_lbl = "slot 1 trim" if not uses_clip else "clip gain"
        if opts.get("gain_staging_mode") == GAIN_STAGING_OFF:
            self.page.set_leaf_balance_summary(
                f"Gain Staging: Off \u2014 {len(leaf_sums)} active tracks (0.0 dB pre-insert & faders)",
                shifted=False,
            )
        elif not opts.get("preserve_balance", True) and opts["gain_mode"] == "none":
            self.page.set_leaf_balance_summary(
                f"Gain Staging: Unity \u2014 {len(leaf_sums)} active tracks (0.0 dB faders)",
                shifted=False,
            )
        elif not opts.get("preserve_balance", True) and opts["gain_mode"] in ("clip_gain_unity", "trim_unity"):
            self.page.set_leaf_balance_summary(
                f"Gain Staging: Unity \u2014 {len(leaf_sums)} active tracks (per-track {pre_lbl}, 0.0 dB faders)",
                shifted=False,
            )
        elif opts["gain_mode"] in ("clip_gain_unity", "trim_unity"):
            self.page.set_leaf_balance_summary(
                f"Unity-fader mode: {len(leaf_sums)} active tracks (per-track {pre_lbl}, 0.0 dB faders)",
                shifted=False,
            )
        elif spread > 0.2:
            self.page.set_leaf_balance_summary(f"Leaf balance spread: \u00b1{spread:.1f} dB across {len(leaf_sums)} active tracks", shifted=False)
        elif abs(shift) >= 0.05:
            self.page.set_leaf_balance_summary(
                f"Leaf balance: each of {len(leaf_sums)} tracks nets {sum_txt} ({pre_lbl} + fader; includes {shift:+.1f} dB headroom shift)",
                shifted=True,
            )
        else:
            self.page.set_leaf_balance_summary(
                f"Leaf balance: each of {len(leaf_sums)} tracks nets {sum_txt} ({pre_lbl} + fader; \u00b1{spread:.1f} dB)",
                shifted=False,
            )

    @staticmethod
    def _resolve_dawproject_trim_summary(
        opts: dict[str, Any],
        topo: Any,
        *,
        is_trim_mode: bool,
        is_blank: bool,
        gs_off: bool,
    ) -> tuple[str | None, str, str]:
        donor = getattr(topo, "donor_plugin_name", None) if topo is not None else None
        has_cal = bool(getattr(topo, "has_calibrated_donor", False))
        if not opts["insert_track_trim"]:
            return (None if gs_off else "Trim Off"), "Off", ""
        if topo is None:
            return (None if gs_off else "Template unavailable"), "Template unavailable", ""
        if donor:
            mode_tag = (
                "calibrated" if (opts["apply_trim_gain"] and has_cal and is_trim_mode)
                else "unity 0.0 dB \u00b7 uncalibrated" if (opts["apply_trim_gain"] and is_trim_mode)
                else "unity 0.0 dB"
            )
            trim_tok = None if gs_off else (str(donor) if mode_tag == "calibrated" else f"{donor} (0 dB)")
            return trim_tok, f"{donor} ({mode_tag} \u00b7 VST2 excluded)", ""
        detail = "None (Blank DAWproject)" if (is_blank and not is_trim_mode) else "No VST3 donor (VST2 excluded)"
        tok = None if (gs_off or (is_blank and not is_trim_mode)) else "No VST3 Trim"
        warn = (
            ("Blank DAWproject has no template VST3 donor \u2014 Slot 1 insert skipped" if is_trim_mode else "")
            if is_blank
            else "No VST3 Trim donor in template (VST2 excluded) \u2014 Slot 1 insert skipped"
        )
        return tok, detail, warn

    def _sync_dawproject_summary(self) -> None:
        if self.signal_flow_ctrl.active_daw_mode() != "dawproject":
            return
        opts = self._dawproject_options()
        is_clip_mode = opts["gain_mode"] in CLIP_GAIN_DAWPROJECT_MODES
        is_trim_mode = opts["gain_mode"] in ("trim_and_fader", "trim_unity")
        is_blank = bool(opts.get("is_blank_project"))
        gs_off = opts.get("gain_staging_mode") == GAIN_STAGING_OFF
        self.page.set_setup_gain_column_label("Clip Gain" if is_clip_mode else "Slot 1 Trim")
        topo = self.signal_flow_ctrl.current_topology
        has_cal = bool(getattr(topo, "has_calibrated_donor", False))
        trim_tok, trim_detail, no_donor_msg = self._resolve_dawproject_trim_summary(
            opts, topo, is_trim_mode=is_trim_mode, is_blank=is_blank, gs_off=gs_off,
        )
        if not self._last_dawproject_audit_warnings:
            self.page.set_dawproject_donor_warning(no_donor_msg, is_blank_project=is_blank)
        bus_tok, bus_detail = format_compact_bus_token(opts, can_trim_bus=bool(opts["apply_trim_gain"] and has_cal))
        prune_tok = "Prune" if (not is_blank and opts["remove_unused_buses"]) else ""
        prune_detail = (
            "Auto-submix folders \u2192 Master" if is_blank
            else ("Prune unused buses" if opts["remove_unused_buses"] else "Keep unused buses")
        )
        extra_toks, extra_details = self._shared_summary_extras()
        summary, tip = build_compact_daw_summary(CompactSummarySpec(
            target_title="DAWproject (Blank)" if is_blank else "DAWproject (.dawproject)",
            is_blank_project=is_blank,
            mode_token=format_compact_gain_mode("dawproject", opts),
            mode_detail=format_full_gain_mode_label("dawproject", opts),
            tokens=tuple(t for t in (trim_tok, bus_tok, prune_tok, *extra_toks) if t),
            detail_rows=(
                ("VST3 Trim", trim_detail),
                ("Bus Staging", bus_detail),
                ("Orphan Buses" if not is_blank else "Folders", prune_detail),
                *extra_details,
            ),
        ))
        self.page.set_summary_text(summary, tip)
        self._sync_fader_only_warning(opts)

    def _sync_reaper_summary(self) -> None:
        if self.signal_flow_ctrl.active_daw_mode() != "reaper":
            return
        opts = self._reaper_options()
        is_blank = bool(opts["is_blank_project"])
        gs_off = opts.get("gain_staging_mode") == GAIN_STAGING_OFF
        self.page.set_setup_gain_column_label("Item Gain" if opts["gain_mode"] in ITEM_GAIN_REAPER_MODES else "Slot 1 Trim")
        trim_key = str(opts["trim_plugin"])
        trim_lbl = REAPER_TRIM_PLUGIN_LABELS.get(trim_key, "JSFX utility/volume")
        reaper_trim_short = {
            "jsfx_volume": "JSFX Trim",
            "auto": "Auto Trim",
            "trackcontrol": "TrackControl",
            "protility": "Protility",
        }
        trim_short = reaper_trim_short.get(trim_key, trim_lbl)
        bus_tok, bus_detail = format_compact_bus_token(opts, can_trim_bus=bool(opts["apply_trim_gain"]))
        prune_tok = "Prune" if (not is_blank and opts["remove_empty_folders"]) else ""
        extra_toks, extra_details = self._shared_summary_extras()
        summary, tip = build_compact_daw_summary(CompactSummarySpec(
            target_title="REAPER (Blank)" if is_blank else "REAPER (.rpp)",
            is_blank_project=is_blank,
            mode_token=format_compact_gain_mode("reaper", opts),
            mode_detail=format_full_gain_mode_label("reaper", opts),
            tokens=tuple(t for t in (None if gs_off else trim_short, bus_tok, prune_tok, *extra_toks) if t),
            detail_rows=(
                ("Bus Trim", trim_lbl),
                ("Bus Staging", bus_detail),
                ("Folders", "Auto-folders from SessionPrep groups" if is_blank else ("Prune empty folders & unused buses" if opts["remove_empty_folders"] else "Keep unused folders")),
                ("Media", "<ProjectDir>/Media/"),
                *extra_details,
            ),
        ))
        self.page.set_summary_text(summary, tip)
        self._sync_fader_only_warning(opts)

    def _sync_logic_summary(self) -> None:
        if self.signal_flow_ctrl.active_daw_mode() != "logic":
            return
        opts = self._logic_options()
        is_blank = bool(opts["is_blank_project"])
        gs_off = opts.get("gain_staging_mode") == GAIN_STAGING_OFF
        self.page.set_setup_gain_column_label("Region Gain" if opts["gain_mode"] in REGION_GAIN_LOGIC_MODES else "Slot 1 Trim")
        bus_tok, bus_detail = format_compact_bus_token(opts, can_trim_bus=bool(opts["apply_trim_gain"]))
        hide_tok = "Hide unused" if (not is_blank and opts["hide_unused_stacks"]) else ""
        extra_toks, extra_details = self._shared_summary_extras()
        summary, tip = build_compact_daw_summary(CompactSummarySpec(
            target_title="Logic Pro (Blank)" if is_blank else "Logic Pro (.logicx)",
            is_blank_project=is_blank,
            mode_token=format_compact_gain_mode("logic", opts),
            mode_detail=format_full_gain_mode_label("logic", opts),
            tokens=tuple(t for t in (None if gs_off else "Utility Gain", bus_tok, hide_tok, *extra_toks) if t),
            detail_rows=(
                ("Bus Trim", "Utility \u2192 Gain"),
                ("Bus Staging", bus_detail),
                ("Track Stacks", "Auto-stacks from SessionPrep groups" if is_blank else ("Hide unused Track Stacks" if opts["hide_unused_stacks"] else "Keep all Track Stacks")),
                ("Media", "<Project>.logicx/Media/Audio Files/"),
                *extra_details,
            ),
        ))
        self.page.set_summary_text(summary, tip)
        self._sync_fader_only_warning(opts)

    def _sync_studiopro_summary(self) -> None:
        if self.signal_flow_ctrl.active_daw_mode() != "studiopro":
            return
        opts = self._studiopro_options()
        is_blank = bool(opts["is_blank_project"])
        gs_off = opts.get("gain_staging_mode") == GAIN_STAGING_OFF
        self.page.set_setup_gain_column_label("Clip Gain" if opts["gain_mode"] in CLIP_GAIN_STUDIOPRO_MODES else "Pre-Insert Trim")
        bus_tok, bus_detail = format_compact_bus_token(opts, can_trim_bus=bool(opts["apply_trim_gain"]))
        is_ifx = opts["trim_plugin"] == TRIM_PLUGIN_INPUT_FX
        trim_short, trim_detail = ("InputFX", "InputFX Trim") if is_ifx else ("Mixtool", "Slot 1 Mixtool")
        prune_tok = "Prune" if (not is_blank and opts["remove_empty_folders"]) else ""
        extra_toks, extra_details = self._shared_summary_extras()
        summary, tip = build_compact_daw_summary(CompactSummarySpec(
            target_title="Fender Studio Pro (Blank)" if is_blank else "Fender Studio Pro (.song)",
            is_blank_project=is_blank,
            mode_token=format_compact_gain_mode("studiopro", opts),
            mode_detail=format_full_gain_mode_label("studiopro", opts),
            tokens=tuple(t for t in (None if gs_off else trim_short, bus_tok, prune_tok, *extra_toks) if t),
            detail_rows=(
                ("Bus Trim", trim_detail),
                ("Bus Staging", bus_detail),
                ("Folders", "Zero-donor auto-folders" if is_blank else ("Prune empty folders & unused buses" if opts["remove_empty_folders"] else "Keep unused folders")),
                ("Media", "Media/"),
                *extra_details,
            ),
        ))
        self.page.set_summary_text(summary, tip)
        self._sync_fader_only_warning(opts)

    def _sync_cubase_summary(self) -> None:
        if self.signal_flow_ctrl.active_daw_mode() != "cubase":
            return
        opts = self._cubase_options()
        is_blank = bool(opts["is_blank_project"])
        gs_off = opts.get("gain_staging_mode") == GAIN_STAGING_OFF
        self.page.set_setup_gain_column_label("Clip Gain" if opts["gain_mode"] in CLIP_GAIN_CUBASE_MODES else "Pre-Gain")
        bus_tok, bus_detail = format_compact_bus_token(opts, can_trim_bus=bool(opts["apply_trim_gain"]))
        prune_tok = "Prune" if (not is_blank and opts["remove_empty_folders"]) else ""
        extra_toks, extra_details = self._shared_summary_extras()
        mode_tok = format_compact_gain_mode("cubase", opts)
        bus_trim_tok = None if (gs_off or mode_tok.startswith("Pre-Gain")) else "Pre-Gain"
        summary, tip = build_compact_daw_summary(CompactSummarySpec(
            target_title="Cubase / Nuendo (Blank)" if is_blank else "Cubase / Nuendo (.cpr)",
            is_blank_project=is_blank,
            mode_token=mode_tok,
            mode_detail=format_full_gain_mode_label("cubase", opts),
            tokens=tuple(t for t in (bus_trim_tok, bus_tok, prune_tok, *extra_toks) if t),
            detail_rows=(
                ("Bus Trim", "Channel Strip Pre-Gain"),
                ("Bus Staging", bus_detail),
                ("Folders", "Zero-donor auto-folders" if is_blank else ("Prune empty folders, unused buses & VCAs" if opts["remove_empty_folders"] else "Keep unused folders")),
                ("Media", "Audio/"),
                *extra_details,
            ),
        ))
        self.page.set_summary_text(summary, tip)
        self._sync_fader_only_warning(opts)

    def _refresh_active_daw_summary_text(self) -> None:
        mode = self.signal_flow_ctrl.active_daw_mode()
        if mode == "dawproject":
            self._sync_dawproject_summary()
        elif mode == "reaper":
            self._sync_reaper_summary()
        elif mode == "logic":
            self._sync_logic_summary()
        elif mode == "studiopro":
            self._sync_studiopro_summary()
        elif mode == "cubase":
            self._sync_cubase_summary()
        elif mode == "protools":
            self._refresh_protools_summary_text()

    def _refresh_auto_blank_folders(self) -> None:
        """Sync auto-generated blank-project folders from live session groups once manifest exists."""
        session = self._state.session
        proc = self._state.active_daw_processor
        if session is None or proc is None or not getattr(proc, "is_blank_project", False):
            return
        if not (
            _is_offline_ptx_processor(proc)
            or _is_dawproject_processor(proc)
            or _is_logic_processor(proc)
            or _is_studiopro_processor(proc)
            or _is_cubase_processor(proc)
        ):
            return
        if not session.transfer_manifest:
            return
        gui_cfg = session.config.get("gui")
        gui_dict = dict(gui_cfg) if isinstance(gui_cfg, dict) else {}
        gui_dict["groups"] = normalize_session_groups(self._state.config, self._state.session_groups)
        gui_dict["colors"] = deepcopy(self._state.config.get("colors", PT_DEFAULT_COLORS))
        session.config["gui"] = gui_dict
        proc.fetch(session)

    def on_phase_entered(self) -> None:
        """Evaluate Phase 3 default UI state (such as Strip Silence waveform auto-expand)."""
        if self._state.session is not None:
            self._refresh_auto_blank_folders()
            if self.signal_flow_ctrl.current_topology is None:
                self.sync_protools_ui_mode()
                if (
                    self.signal_flow_ctrl.active_daw_mode() in ("reaper", "logic", "studiopro", "cubase")
                    or bool(getattr(self._state.active_daw_processor, "is_blank_project", False))
                ) and self._state.session.transfer_manifest:
                    self.populate_folder_tree()
            elif self._state.session.transfer_manifest:
                if getattr(self._state.active_daw_processor, "is_blank_project", False):
                    self.signal_flow_ctrl.sync_from_session()
                self.populate_folder_tree()
                self._refresh_active_daw_summary_text()
            self.update_lifecycle_buttons()
        self.strip_ctrl.maybe_auto_expand_for_strip_silence()

    def _sync_offline_template_mode(
        self,
        refresh_readiness: Callable[[], None],
        sync_summary: Callable[[], None],
    ) -> None:
        if self._state.session is not None or self._shell.current_phase() == _PHASE_SETUP:
            refresh_readiness()
            self.update_lifecycle_buttons()
        else:
            self._dawproject_ready = None
            self._last_dawproject_audit_warnings = ()
        sync_summary()

    def sync_protools_ui_mode(self) -> None:
        mode = self.signal_flow_ctrl.active_daw_mode()
        pt = self.signal_flow_ctrl.active_protools_processor()
        dp = self.signal_flow_ctrl.active_dawproject_processor()
        rp = self.signal_flow_ctrl.active_reaper_processor()
        lp = self.signal_flow_ctrl.active_logic_processor()
        sp = self.signal_flow_ctrl.active_studiopro_processor()
        cb = self.signal_flow_ctrl.active_cubase_processor()
        is_blank = any(bool(p.is_blank_project) for p in (pt, dp, rp, lp, sp, cb) if p is not None)
        self.page.set_daw_mode(mode, is_blank_project=is_blank)
        self.page.edit_config_btn.setEnabled(self._state.session is not None)
        if mode not in ("dawproject", "reaper", "logic", "studiopro", "cubase"):
            self._dawproject_ready = None
            self._last_dawproject_audit_warnings = ()
        if mode == "basic":
            self._last_leaf_shift_db = 0.0
            self.page.set_leaf_balance_summary("")
            self.page.set_gain_staging_warning("")
            self.strip_ctrl.on_daw_mode_deactivated()
            return
        if self._state.session is not None:
            self._refresh_auto_blank_folders()
            if is_blank and (self._state.session.daw_state.get(getattr(self._state.active_daw_processor, "id", "")) or {}).get("folders"):
                self.page.right_stack.setCurrentIndex(_SETUP_RIGHT_TREE)
        self.signal_flow_ctrl.sync_from_session()
        dispatch: dict[str, tuple[Callable[[], None], Callable[[], None]]] = {
            "dawproject": (self._refresh_dawproject_readiness, self._sync_dawproject_summary),
            "reaper": (self._refresh_reaper_readiness, self._sync_reaper_summary),
            "logic": (self._refresh_logic_readiness, self._sync_logic_summary),
            "studiopro": (self._refresh_studiopro_readiness, self._sync_studiopro_summary),
            "cubase": (self._refresh_cubase_readiness, self._sync_cubase_summary),
        }
        if mode in dispatch:
            self._sync_offline_template_mode(*dispatch[mode])
            return
        self._refresh_protools_summary_text()
        self.update_lifecycle_buttons()

    def _refresh_protools_summary_text(self) -> None:
        if self.signal_flow_ctrl.active_daw_mode() != "protools":
            return
        opts = self._protools_ptx_options()
        is_blank = bool(opts.get("is_blank_project", False))
        is_offline = _is_offline_ptx_processor(self._state.active_daw_processor)
        target_title = (
            "Pro Tools (Offline Blank)" if is_blank
            else ("Pro Tools (Offline .ptx)" if is_offline else "Pro Tools (Live PTSL + .ptx)")
        )
        bus_tok, bus_detail = format_compact_bus_token(opts, can_trim_bus=True)
        if opts["stage_bus_faders"] and opts.get("gain_staging_mode") != GAIN_STAGING_OFF:
            bus_detail = f"{bus_detail} \u00b7 {opts['pan_law_db']:.1f} dB pan law"
        route_tok = "Auto-route" if (not is_blank and opts["auto_route"]) else ""
        grp_tok = (
            ("Groups + VCAs" if opts["link_template_vcas"] else "Groups")
            if (not is_blank and opts["auto_group_folders"]) else ""
        )
        grp_detail = (
            f"On ({opts['group_type']}{' + VCAs' if opts['link_template_vcas'] else ''})"
            if opts["auto_group_folders"] else "Off"
        )
        extra_toks, extra_details = self._shared_summary_extras()
        detail_rows: list[tuple[str, str]] = [("Bus Staging", bus_detail)]
        if is_blank:
            detail_rows.append(("Folders", "Auto-folders from SessionPrep groups"))
        else:
            detail_rows.append(("Auto-route", "On" if opts["auto_route"] else "Off"))
            detail_rows.append(("Groups", grp_detail))
        detail_rows.extend(extra_details)
        summary, tip = build_compact_daw_summary(CompactSummarySpec(
            target_title=target_title,
            is_blank_project=is_blank,
            mode_token=format_compact_gain_mode("protools", opts),
            mode_detail=format_full_gain_mode_label("protools", opts),
            tokens=tuple(t for t in (bus_tok, route_tok, grp_tok, *extra_toks) if t),
            detail_rows=tuple(detail_rows),
        ))
        self.page.set_summary_text(summary, tip)
        self._sync_fader_only_warning(opts)

    def _refresh_offline_ptx_readiness(self) -> None:
        """Refresh compact toolbar readiness badge & recovery banner for Offline .ptx mode."""
        proc = self._state.active_daw_processor
        if not _is_offline_ptx_processor(proc):
            self._offline_ptx_ready = None
            if (
                not _is_dawproject_processor(proc)
                and not _is_reaper_processor(proc)
                and not _is_logic_processor(proc)
                and not _is_studiopro_processor(proc)
                and not _is_cubase_processor(proc)
            ):
                self.page.set_offline_not_ready_notice("")
            return
        ok, message = proc.check_connectivity()
        self._offline_ptx_ready = bool(ok)
        is_blank = bool(getattr(proc, "is_blank_project", False))
        if ok:
            self.page.daw_check_label.setText("\u25cf Blank project ready" if is_blank else "\u25cf Offline .ptx ready")
            self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            ptxt = proc.resolve_template_ptxt_path() if hasattr(proc, "resolve_template_ptxt_path") else None
            self.page.daw_check_label.setToolTip(str(ptxt) if ptxt else message)
            self.page.set_offline_not_ready_notice("")
        else:
            self.page.daw_check_label.setText("\u25b2 Offline .ptx not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(message)
            self.page.set_offline_not_ready_notice(f"Offline .ptx not ready \u2014 {message}")

    def _refresh_dawproject_readiness(self) -> None:
        """Refresh compact toolbar readiness badge & audit/recovery banner for DAWproject / REAPER."""
        proc = self._state.active_daw_processor
        if _is_reaper_processor(proc):
            self._refresh_reaper_readiness()
            return
        if _is_logic_processor(proc):
            self._refresh_logic_readiness()
            return
        if _is_studiopro_processor(proc):
            self._refresh_studiopro_readiness()
            return
        if _is_cubase_processor(proc):
            self._refresh_cubase_readiness()
            return
        if not _is_dawproject_processor(proc) or not hasattr(proc, "audit_template"):
            self._dawproject_ready = None
            self._last_dawproject_audit_warnings = ()
            return
        try:
            audit = proc.audit_template(self._state.session, config=self._state.flat_config())
        except Exception as exc:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            msg = str(exc) or "Invalid DAWproject template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(msg)
            self.page.set_offline_not_ready_notice(
                f"DAWproject template not ready \u2014 {msg}",
                button_text="Open DAWproject Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        if not audit.is_valid:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            err = audit.errors[0] if audit.errors else "Invalid DAWproject template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(err)
            self.page.set_offline_not_ready_notice(
                f"DAWproject template not ready \u2014 {err}",
                button_text="Open DAWproject Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        self._dawproject_ready = True
        self._last_dawproject_audit_warnings = audit.warnings
        self.page.set_offline_not_ready_notice("")
        if audit.warnings:
            n_warn = len(audit.warnings)
            if audit.is_blank_project:
                self.page.daw_check_label.setText("\u25cf Blank project ready")
                self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            else:
                self.page.daw_check_label.setText(f"\u25b2 Template audit ({n_warn})")
                self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.set_audit_warnings(audit.warnings, is_blank_project=audit.is_blank_project)
            self.page.daw_check_label.setToolTip("\n".join(audit.warnings))
        else:
            lbl = "\u25cf Blank project ready" if audit.is_blank_project else "\u25cf Template ready"
            self.page.daw_check_label.setText(lbl)
            self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            self.page.daw_check_label.setToolTip(audit.template_path or "Blank DAWproject")
            self.page.set_audit_warnings(())
            self._sync_dawproject_summary()

    def _refresh_reaper_readiness(self) -> None:
        """Refresh compact toolbar readiness badge & audit/recovery banner for REAPER."""
        proc = self._state.active_daw_processor
        if not _is_reaper_processor(proc) or not hasattr(proc, "audit_template"):
            return
        try:
            audit = proc.audit_template(self._state.session, config=self._state.flat_config())
        except Exception as exc:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            msg = str(exc) or "Invalid REAPER template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(msg)
            self.page.set_offline_not_ready_notice(
                f"REAPER template not ready \u2014 {msg}", button_text="Open REAPER Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        if not audit.is_valid:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            err = audit.errors[0] if audit.errors else "Invalid REAPER template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(err)
            self.page.set_offline_not_ready_notice(
                f"REAPER template not ready \u2014 {err}", button_text="Open REAPER Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        self._dawproject_ready = True
        self._last_dawproject_audit_warnings = audit.warnings
        self.page.set_offline_not_ready_notice("")
        if audit.warnings:
            n_warn = len(audit.warnings)
            self.page.daw_check_label.setText(f"\u25b2 Template audit ({n_warn})")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip("\n".join(audit.warnings))
            self.page.set_audit_warnings(audit.warnings, is_blank_project=audit.is_blank_project)
        else:
            lbl = "\u25cf Blank project ready" if audit.is_blank_project else "\u25cf Template ready"
            self.page.daw_check_label.setText(lbl)
            self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            self.page.daw_check_label.setToolTip(audit.template_path or "Blank REAPER Project (no template)")
            self.page.set_audit_warnings(())

    def _refresh_logic_readiness(self) -> None:
        """Refresh compact toolbar readiness badge & audit/recovery banner for Logic Pro."""
        proc = self._state.active_daw_processor
        if not _is_logic_processor(proc) or not hasattr(proc, "audit_template"):
            return
        try:
            audit = proc.audit_template(self._state.session, config=self._state.flat_config())
        except Exception as exc:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            msg = str(exc) or "Invalid Logic Pro template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(msg)
            self.page.set_offline_not_ready_notice(
                f"Logic Pro template not ready \u2014 {msg}", button_text="Open Logic Pro Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        if not audit.is_valid:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            err = audit.errors[0] if audit.errors else "Invalid Logic Pro template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(err)
            self.page.set_offline_not_ready_notice(
                f"Logic Pro template not ready \u2014 {err}", button_text="Open Logic Pro Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        self._dawproject_ready = True
        self._last_dawproject_audit_warnings = audit.warnings
        self.page.set_offline_not_ready_notice("")
        if audit.warnings:
            n_warn = len(audit.warnings)
            self.page.daw_check_label.setText(f"\u25b2 Template audit ({n_warn})")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip("\n".join(audit.warnings))
            self.page.set_audit_warnings(audit.warnings, is_blank_project=audit.is_blank_project)
        else:
            lbl = "\u25cf Blank project ready" if audit.is_blank_project else "\u25cf Template ready"
            self.page.daw_check_label.setText(lbl)
            self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            self.page.daw_check_label.setToolTip(audit.template_path or "Blank Logic Pro Project (bundled seed)")
            self.page.set_audit_warnings(())

    def _refresh_studiopro_readiness(self) -> None:
        """Refresh compact toolbar readiness badge & audit/recovery banner for Fender Studio Pro."""
        proc = self._state.active_daw_processor
        if not _is_studiopro_processor(proc) or not hasattr(proc, "audit_template"):
            return
        try:
            audit = proc.audit_template(self._state.session, config=self._state.flat_config())
        except Exception as exc:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            msg = str(exc) or "Invalid Fender Studio Pro template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(msg)
            self.page.set_offline_not_ready_notice(
                f"Fender Studio Pro template not ready \u2014 {msg}", button_text="Open Studio Pro Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        if not audit.is_valid:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            err = audit.errors[0] if audit.errors else "Invalid Fender Studio Pro template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(err)
            self.page.set_offline_not_ready_notice(
                f"Fender Studio Pro template not ready \u2014 {err}", button_text="Open Studio Pro Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        self._dawproject_ready = True
        self._last_dawproject_audit_warnings = audit.warnings
        self.page.set_offline_not_ready_notice("")
        if audit.warnings:
            n_warn = len(audit.warnings)
            self.page.daw_check_label.setText(f"\u25b2 Template audit ({n_warn})")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip("\n".join(audit.warnings))
            self.page.set_audit_warnings(audit.warnings, is_blank_project=audit.is_blank_project)
        else:
            lbl = "\u25cf Blank project ready" if audit.is_blank_project else "\u25cf Template ready"
            self.page.daw_check_label.setText(lbl)
            self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            self.page.daw_check_label.setToolTip(audit.template_path or "Blank Fender Studio Pro Project (zero-donor)")
            self.page.set_audit_warnings(())

    def _refresh_cubase_readiness(self) -> None:
        """Refresh compact toolbar readiness badge & audit/recovery banner for Cubase / Nuendo."""
        proc = self._state.active_daw_processor
        if not _is_cubase_processor(proc) or not hasattr(proc, "audit_template"):
            return
        try:
            audit = proc.audit_template(self._state.session, config=self._state.flat_config())
        except Exception as exc:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            msg = str(exc) or "Invalid Cubase / Nuendo template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(msg)
            self.page.set_offline_not_ready_notice(
                f"Cubase / Nuendo template not ready \u2014 {msg}", button_text="Open Cubase / Nuendo Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        if not audit.is_valid:
            self._dawproject_ready = False
            self._last_dawproject_audit_warnings = ()
            err = audit.errors[0] if audit.errors else "Invalid Cubase / Nuendo template."
            self.page.daw_check_label.setText("\u25b2 Template not ready")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip(err)
            self.page.set_offline_not_ready_notice(
                f"Cubase / Nuendo template not ready \u2014 {err}", button_text="Open Cubase / Nuendo Settings\u2026",
            )
            self.page.set_dawproject_donor_warning("")
            return
        self._dawproject_ready = True
        self._last_dawproject_audit_warnings = audit.warnings
        self.page.set_offline_not_ready_notice("")
        if audit.warnings:
            n_warn = len(audit.warnings)
            self.page.daw_check_label.setText(f"\u25b2 Template audit ({n_warn})")
            self.page.daw_check_label.setStyleSheet("color: #e6a23c;")
            self.page.daw_check_label.setToolTip("\n".join(audit.warnings))
            self.page.set_audit_warnings(audit.warnings, is_blank_project=audit.is_blank_project)
        else:
            lbl = "\u25cf Blank project ready" if audit.is_blank_project else "\u25cf Template ready"
            self.page.daw_check_label.setText(lbl)
            self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            self.page.daw_check_label.setToolTip(audit.template_path or "Blank Cubase / Nuendo Project (zero-donor)")
            self.page.set_audit_warnings(())

    # ── DAW processor configuration & template bindings ──────────────────

    def configure_daw_processors(self) -> None:
        """Rebuild DAW processor list from the current flat config."""
        processors = create_runtime_daw_processors(
            coerce_gui_daw_config(self._state.flat_config()), include_disabled=True,
        )
        previous = self._state.daw_template_bindings
        self._state.daw_template_bindings = {dp.id: dp.template_identity for dp in processors}
        self._state.daw_processors = [dp for dp in processors if dp.enabled]
        if self._state.session:
            self._state.session.daw_state = self.rebind_daw_state(
                self._state.session.daw_state, previous
            )

    def matching_daw_id(self, previous_id: str | None, previous_bindings: dict[str, Any]) -> str | None:
        """Find the same template, including when its index changes."""
        if previous_id is None:
            return None
        identity = previous_bindings.get(previous_id)
        current = self._state.daw_template_bindings
        if identity is None:
            return None
        if current.get(previous_id) == identity:
            return previous_id
        matching = [dp_id for dp_id, key in current.items() if key == identity]
        if len(matching) == 1 and list(previous_bindings.values()).count(identity) == 1:
            return matching[0]
        return None

    def rebind_daw_state(self, daw_state: dict[str, Any], previous_bindings: dict[str, Any]) -> dict[str, Any]:
        if previous_bindings == self._state.daw_template_bindings:
            return daw_state
        rebound = {
            dp_id: value
            for dp_id, value in daw_state.items()
            if dp_id not in previous_bindings and dp_id not in self._state.daw_template_bindings
        }
        for previous_id in daw_state.keys() & previous_bindings.keys():
            new_id = self.matching_daw_id(previous_id, previous_bindings)
            if new_id is not None:
                rebound[new_id] = daw_state[previous_id]
        return rebound

    def restore_daw_bindings(self, data: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        daw_state = deepcopy(data.get("daw_state", {}))
        active_id = data.get("active_daw_processor_id")
        saved_config = data.get("session_config")
        if not isinstance(saved_config, dict):
            return daw_state, active_id
        previous = {
            dp.id: dp.template_identity
            for dp in create_runtime_daw_processors(
                coerce_gui_daw_config(flatten_structured_config(saved_config)), include_disabled=True,
            )
        }
        return self.rebind_daw_state(daw_state, previous), self.matching_daw_id(active_id, previous)

    def populate_daw_combo(self, preferred_id: str | None = None) -> None:
        selected = -1
        combo = self.page.daw_combo
        combo.blockSignals(True)
        combo.clear()
        for i, dp in enumerate(self._state.daw_processors):
            if dp.enabled:
                combo.addItem(dp.name, i)
                if selected < 0 or dp.id == preferred_id:
                    selected = combo.count() - 1
        combo.setCurrentIndex(selected)
        combo.blockSignals(False)
        if combo.count() > 0:
            self._on_daw_combo_changed(selected)
        else:
            self._state.active_daw_processor = None
            self._last_leaf_shift_db = 0.0
            self.page.daw_check_label.setText("")
            self.page.daw_check_label.setToolTip("")
            self.page.clear_rollback_notice()
            self.page.set_dawproject_donor_warning("")
            self.page.set_offline_not_ready_notice("")
            self._offline_ptx_ready = None
            self._dawproject_ready = None
            self._last_dawproject_audit_warnings = ()
            self.signal_flow_ctrl.on_daw_processor_changed()
            self.sync_protools_ui_mode()
            self.update_lifecycle_buttons()

    def refresh_from_config(self) -> None:
        """Rebuild DAW processors and related Phase 3 UI from current config."""
        active_id = getattr(self._state.active_daw_processor, "id", None)
        previous = self._state.daw_template_bindings
        self.configure_daw_processors()
        self.populate_daw_combo(self.matching_daw_id(active_id, previous))
        self.signal_flow_ctrl.mark_stale()
        self.strip_ctrl.refresh_setup_table_cells()
        self.update_lifecycle_buttons()

    def daw_operation_running(self) -> bool:
        return any(
            w is not None for w in (self.check_worker, self.fetch_worker, self.transfer_worker)
        )

    def update_lifecycle_buttons(self) -> None:
        """Enable/disable Fetch/Transfer/Assign buttons based on active processor state."""
        p = self.page
        set_action_busy(p.transfer_action, self.transfer_worker is not None, "Creating\u2026")
        if self.daw_operation_running():
            for widget in (
                p.fetch_action,
                p.fetch_menu_button,
                p.auto_assign_action,
                p.unassign_all_action,
                p.transfer_action,
                p.reset_manifest_action,
            ):
                widget.setEnabled(False)
            return

        has_processor = self._state.active_daw_processor is not None
        is_auto_blank = (
            _is_offline_ptx_processor(self._state.active_daw_processor)
            or _is_dawproject_processor(self._state.active_daw_processor)
            or _is_logic_processor(self._state.active_daw_processor)
            or _is_studiopro_processor(self._state.active_daw_processor)
            or _is_cubase_processor(self._state.active_daw_processor)
        ) and bool(getattr(self._state.active_daw_processor, "is_blank_project", False))
        p.fetch_action.setEnabled(has_processor and not is_auto_blank)
        p.fetch_menu_button.setEnabled(has_processor and not is_auto_blank)
        dp_id = self._state.active_daw_processor.id if has_processor else None
        dp_state = (
            self._state.session.daw_state.get(dp_id, {})
            if self._state.session and dp_id
            else {}
        )
        has_folders = bool(dp_state.get("folders"))
        has_assignments = bool(dp_state.get("assignments"))
        p.auto_assign_action.setEnabled(has_folders)
        p.unassign_all_action.setEnabled(has_assignments)
        p.transfer_action.setEnabled(
            has_processor
            and has_assignments
            and not self._on_is_prepare_running()
            and self._offline_ptx_ready is not False
            and self._dawproject_ready is not False
        )
        p.transfer_action.setText("Enqueue >>" if self._shell.is_batch_mode() else "Create")
        self._update_create_action_tooltip()
        p.reset_manifest_action.setEnabled(
            bool(self._state.session and self._state.session.transfer_manifest)
        )

    @Slot(int)
    def _on_daw_combo_changed(self, index: int) -> None:
        if index < 0 or index >= self.page.daw_combo.count():
            self._state.active_daw_processor = None
        else:
            proc_idx = self.page.daw_combo.itemData(index)
            self._state.active_daw_processor = self._state.daw_processors[proc_idx]
        self.page.daw_check_label.setText("")
        self.page.daw_check_label.setToolTip("")
        self._last_leaf_shift_db = 0.0
        self.page.clear_rollback_notice()
        self.page.set_dawproject_donor_warning("")
        self.signal_flow_ctrl.on_daw_processor_changed()
        self.sync_protools_ui_mode()
        self._refresh_offline_ptx_readiness()
        self.populate_folder_tree()
        self.setup_table_refresh_requested.emit()
        current_phase = getattr(self._shell, "current_phase", None)
        if callable(current_phase) and current_phase() == _PHASE_SETUP:
            self.strip_ctrl.maybe_auto_expand_for_strip_silence()
        self.update_lifecycle_buttons()

    # ── Connectivity check & Fetch ───────────────────────────────────────

    def run_daw_check_then(self, processor: Any, on_success: Callable[[], None]) -> None:
        self.pending_after_check = on_success
        if _is_offline_ptx_processor(processor):
            label = "Checking offline template\u2026"
        elif _is_dawproject_processor(processor):
            label = "Checking DAWproject template\u2026"
        elif _is_reaper_processor(processor):
            label = "Checking REAPER project\u2026"
        elif _is_logic_processor(processor):
            label = "Checking Logic Pro project\u2026"
        elif _is_studiopro_processor(processor):
            label = "Checking Fender Studio Pro song\u2026"
        elif _is_cubase_processor(processor):
            label = "Checking Cubase / Nuendo project\u2026"
        else:
            label = "Connecting\u2026"
        self.page.daw_check_label.setText(label)
        self.page.daw_check_label.setStyleSheet(f"color: {COLORS['dim']};")
        worker = DawCheckWorker(processor, parent=self)
        self.check_worker = worker
        worker.result.connect(self._on_daw_check_result)
        worker.finished.connect(self._shell.resume_close_after_daw)
        worker.finished.connect(worker.deleteLater)
        self.update_lifecycle_buttons()
        worker.start()

    @Slot(bool, str)
    def _on_daw_check_result(self, ok: bool, message: str) -> None:
        worker = self.check_worker
        if worker is None:
            return
        self.check_worker = None
        if self._shell.is_closing_after_daw():
            return
        active = self._state.active_daw_processor
        if active is not None and worker._processor.template_identity != active.template_identity:
            self.pending_after_check = None
            self.update_lifecycle_buttons()
            return
        if ok:
            if _is_offline_ptx_processor(worker._processor):
                self._refresh_offline_ptx_readiness()
            elif _is_dawproject_processor(worker._processor):
                self._refresh_dawproject_readiness()
            elif _is_reaper_processor(worker._processor):
                self._refresh_reaper_readiness()
            elif _is_logic_processor(worker._processor):
                self._refresh_logic_readiness()
            elif _is_studiopro_processor(worker._processor):
                self._refresh_studiopro_readiness()
            elif _is_cubase_processor(worker._processor):
                self._refresh_cubase_readiness()
            else:
                self.page.daw_check_label.setText(message)
                self.page.daw_check_label.setStyleSheet(f"color: {COLORS['clean']};")
            cb = self.pending_after_check
            self.pending_after_check = None
            if cb:
                cb()
        else:
            self.pending_after_check = None
            if _is_offline_ptx_processor(worker._processor):
                self._refresh_offline_ptx_readiness()
                self._shell.show_status(f"Offline .ptx not ready: {message}")
            elif _is_dawproject_processor(worker._processor):
                self._refresh_dawproject_readiness()
                self._shell.show_status(f"DAWproject template not ready: {message}")
            elif _is_reaper_processor(worker._processor):
                self._refresh_reaper_readiness()
                self._shell.show_status(f"REAPER template not ready: {message}")
            elif _is_logic_processor(worker._processor):
                self._refresh_logic_readiness()
                self._shell.show_status(f"Logic Pro template not ready: {message}")
            elif _is_studiopro_processor(worker._processor):
                self._refresh_studiopro_readiness()
                self._shell.show_status(f"Fender Studio Pro template not ready: {message}")
            elif _is_cubase_processor(worker._processor):
                self._refresh_cubase_readiness()
                self._shell.show_status(f"Cubase / Nuendo template not ready: {message}")
            else:
                self.page.daw_check_label.setText("Connection failed")
                self.page.daw_check_label.setStyleSheet(f"color: {COLORS['problems']};")
                QMessageBox.warning(
                    self._shell.dialog_parent(),
                    "Connection Failed",
                    f"{worker._processor.name} connection could not be established.\n\n{message}",
                )
        self.update_lifecycle_buttons()

    @Slot()
    def fetch(self, ignore_cache: bool = False) -> None:
        if (
            not self._state.active_daw_processor
            or not self._state.session
            or self.daw_operation_running()
        ):
            return
        log.info("DAW fetch: %s ignore_cache=%s", self._state.active_daw_processor.name, ignore_cache)
        self.page.fetch_action.setEnabled(False)
        self.page.fetch_menu_button.setEnabled(False)
        self._start_fetch(ignore_cache=ignore_cache)

    def _start_fetch(self, ignore_cache: bool = False) -> None:
        message = (
            "Fetching folder structure without cache..."
            if ignore_cache
            else "Fetching folder structure..."
        )
        self.page.right_stack.setCurrentIndex(_SETUP_RIGHT_TREE)
        self.page.folder_tree.clear()
        self._shell.progress_start(message)

        worker = DawFetchWorker(
            self._state.active_daw_processor,
            self._state.session,
            ignore_cache=ignore_cache,
            parent=self,
        )
        self.fetch_worker = worker
        worker.progress.connect(self._on_transfer_progress)
        worker.progress_value.connect(self._on_transfer_progress_value)
        worker.result.connect(self._on_daw_fetch_result)
        worker.finished.connect(self._shell.resume_close_after_daw)
        worker.finished.connect(worker.deleteLater)
        self.update_lifecycle_buttons()
        worker.start()

    @Slot(bool, str, object)
    def _on_daw_fetch_result(self, ok: bool, message: str, session: Any) -> None:
        worker = self.fetch_worker
        if worker is None:
            return
        self.fetch_worker = None
        if self._shell.is_closing_after_daw():
            return
        if worker._session is not self._state.session:
            self.update_lifecycle_buttons()
            return
        processor = worker._processor
        if self._state.daw_template_bindings.get(processor.id) != processor.template_identity:
            self._shell.progress_fail("DAW template changed. Fetch again.")
            self.update_lifecycle_buttons()
            return

        self.page.fetch_action.setEnabled(True)
        self.page.fetch_menu_button.setEnabled(True)
        if "PRO_TOOLS_SESSION_OPEN" in message:
            self._shell.progress_fail("Fetch aborted: Pro Tools session is open.")
            QMessageBox.warning(
                self._shell.dialog_parent(),
                "Pro Tools Session Open",
                "A Pro Tools session is currently open.\n\n"
                "Please save and close the open session in Pro Tools, then try again.",
            )
            self._shell.show_status("Fetch aborted: Pro Tools session is open.")
            self.update_lifecycle_buttons()
            return

        if ok and session is not None:
            assert self._state.session is not None
            if processor.id in session.daw_state:
                self._state.session.daw_state[processor.id] = session.daw_state[processor.id]
            self.sync_protools_ui_mode()
            self._refresh_offline_ptx_readiness()
            self.populate_folder_tree()
            self.page.right_stack.setCurrentIndex(_SETUP_RIGHT_TREE)
            self.setup_table_refresh_requested.emit()
            self._shell.progress_finish(message)
            if _is_offline_ptx_processor(processor):
                ptxt = processor.resolve_template_ptxt_path() if hasattr(processor, "resolve_template_ptxt_path") else None
                tname = ptxt.name if ptxt is not None else processor.name
                self._shell.show_status(f"Offline .ptx Writer \u00b7 {tname} (parsed offline)")
            else:
                self._shell.show_status(message)
        else:
            self._refresh_offline_ptx_readiness()
            self._refresh_dawproject_readiness()
            self._shell.progress_fail(message)
            if not _is_offline_ptx_processor(processor):
                QMessageBox.critical(
                    self._shell.dialog_parent(),
                    "Fetch Failed",
                    f"Could not fetch folder structure from {processor.name}.\n\n{message}",
                )
            self._shell.show_status(f"Fetch failed: {message}")
        self.update_lifecycle_buttons()

    def _on_project_name_changed(self, text: str) -> None:
        sanitized = "".join(c for c in text if c not in '<>:"/\\|?*').strip()
        if sanitized != text:
            edit = self.page.project_name_edit
            edit.blockSignals(True)
            pos = edit.cursorPosition()
            edit.setText(sanitized)
            edit.setCursorPosition(max(0, pos - 1))
            edit.blockSignals(False)
        if self._state.session:
            self._state.session.project_name = sanitized
        self._update_create_action_tooltip()

    def _prompt_start_dir(self) -> str:
        app_default = str(
            self._state.config.get("app", {}).get("default_project_dir", "") or ""
        ).strip()
        if app_default and os.path.isdir(app_default):
            return app_default
        source_dir = (self._state.source_dir or "").strip()
        if source_dir and os.path.isdir(source_dir):
            return source_dir
        return ""

    @staticmethod
    def _resolve_in_dir(processor: Any, parent_dir: str, snapshot: SessionContext) -> str:
        if hasattr(processor, "output_path_in_dir"):
            return str(processor.output_path_in_dir(parent_dir, snapshot))
        default_path = str(processor.default_output_path(snapshot) or "")
        if default_path and parent_dir:
            return os.path.join(parent_dir, os.path.basename(default_path))
        return default_path or parent_dir

    @staticmethod
    def _processor_output_kind(processor: Any) -> str:
        kind = getattr(processor, "output_kind", None)
        if kind in ("folder", "file"):
            return str(kind)
        return "file" if getattr(processor, "output_file_filter", "") else "folder"

    def _update_create_action_tooltip(self) -> None:
        proc = self._state.active_daw_processor
        if proc is None:
            self.page.transfer_action.setToolTip("")
            return
        project_name = self.page.project_name_edit.text().strip() or "<ProjectName>"
        configured_dir = (getattr(proc, "project_dir", "") or "").strip()
        preview_session = (
            replace(self._state.session, project_name=project_name)
            if self._state.session is not None
            else SessionContext(tracks=[], config={}, project_name=project_name)
        )
        batch_mode = self._shell.is_batch_mode()
        if configured_dir:
            dest = (
                str(proc.preview_destination_path(configured_dir, preview_session))
                if hasattr(proc, "preview_destination_path")
                else self._resolve_in_dir(proc, configured_dir, preview_session)
            )
            verb = "Enqueue project into batch queue" if batch_mode else "Create project directly in configured folder"
            self.page.transfer_action.setToolTip(f"{verb}\nDestination: {dest}")
            return
        kind = self._processor_output_kind(proc)
        noun = "parent folder" if kind == "folder" else "file location"
        start = self._prompt_start_dir()
        hint = f"\nStarts in: {start}" if start else ""
        if batch_mode:
            self.page.transfer_action.setToolTip(
                f"Prompts once for {noun} when enqueueing '{project_name}' (Project directory is empty){hint}"
            )
            return
        self.page.transfer_action.setToolTip(
            f"Prompts for {noun} to save '{project_name}' (Project directory is empty){hint}"
        )

    # ── Transfer & validation ────────────────────────────────────────────

    def _validate_transfer_target(self, processor: Any, project_name: str) -> bool:
        parent = self._shell.dialog_parent()
        if not project_name:
            QMessageBox.warning(
                parent, "Project Name Required", "Please enter a Project Name before clicking Create."
            )
            return False
        if not hasattr(processor, "project_dir"):
            return True
        project_dir = (processor.project_dir or "").strip()
        if not project_dir:
            return True
        if not os.path.isdir(project_dir):
            QMessageBox.critical(
                parent,
                "Project Directory Not Found",
                f"The configured project directory does not exist:\n\n{project_dir}\n\n"
                "Please create it or specify a different directory in Preferences.",
            )
            return False
        if str(getattr(processor, "id", "")).startswith("protools") and os.path.lexists(
            os.path.join(project_dir, project_name)
        ):
            QMessageBox.warning(
                parent,
                "Project Already Exists",
                f"A folder named '{project_name}' already exists in the project directory.\n\n"
                "Please choose a different project name.",
            )
            return False
        return True

    @Slot()
    def transfer(self) -> None:
        processor, source = self._state.active_daw_processor, self._state.session
        if (
            not processor
            or not source
            or self.daw_operation_running()
            or self._on_is_prepare_running()
        ):
            return
        log.info("Session assembly: %s (%d tracks)", processor.name, len(source.transfer_manifest))
        self.signal_flow_ctrl.cancel_preview(wait=False)
        self.page.clear_rollback_notice()
        project_name = self.page.project_name_edit.text().strip()
        if not self._validate_transfer_target(processor, project_name):
            return

        snapshot = replace(
            source,
            config=self._transfer_config(source),
            project_name=project_name,
            daw_state=deepcopy(source.daw_state),
            transfer_manifest=deepcopy(source.transfer_manifest),
            output_tracks=list(source.output_tracks),
        )
        if self._shell.is_batch_mode():
            self._enqueue_batch_transfer(processor, snapshot, project_name)
            return

        self.run_daw_check_then(processor, lambda: self._do_transfer(processor, source, snapshot))

    def _enqueue_batch_transfer(self, processor: Any, snapshot: SessionContext, project_name: str) -> None:
        from ..batch import BatchItem

        output_path = self.resolve_output_path(processor, snapshot, batch_mode=True)
        if output_path is None:
            return
        item = BatchItem(
            id=uuid.uuid4().hex,
            project_name=project_name,
            daw_processor_id=processor.id,
            daw_processor_name=processor.name,
            output_path=output_path,
            session_state=self._on_capture_session_state(),
        )
        if self._on_enqueue_batch_item(item):
            self.clear_workspace_requested.emit()
            self._shell.show_status("Session added to batch queue.")

    def _transfer_config(self, session: SessionContext) -> dict[str, Any]:
        config = {**session.config, **self._state.flat_config()}
        config["gui"] = {
            **config.get("gui", {}),
            "groups": normalize_session_groups(self._state.config, self._state.session_groups),
            "colors": deepcopy(self._state.config.get("colors", PT_DEFAULT_COLORS)),
        }
        config["_source_dir"] = self._state.source_dir
        config.pop("_use_processed", None)
        config["_output_folder"] = self._state.config.get("app", {}).get(
            "phase2_output_folder", "sp_02_prepared"
        )
        return config

    @staticmethod
    def _confirm_folder_collision(parent: Any, target_path: str, *, allow_overwrite: bool) -> bool:
        project_folder = os.path.dirname(target_path)
        if project_folder and os.path.isfile(project_folder):
            QMessageBox.warning(
                parent,
                "Project Already Exists",
                f"A file already exists at the project folder path:\n\n{project_folder}\n\n"
                "Please choose a different project name or parent folder.",
            )
            return False
        folder_non_empty = False
        if project_folder and os.path.isdir(project_folder):
            try:
                with os.scandir(project_folder) as entries:
                    folder_non_empty = next(entries, None) is not None
            except OSError:
                folder_non_empty = True
        if (target_path and os.path.lexists(target_path)) or folder_non_empty:
            if not allow_overwrite:
                QMessageBox.warning(
                    parent,
                    "Project Already Exists",
                    f"A project already exists at:\n\n{target_path}\n\n"
                    "Batch Mode does not overwrite existing projects. Please choose a different project name or parent folder.",
                )
                return False
            answer = QMessageBox.question(
                parent,
                "Overwrite Existing Project?",
                f"A project already exists at:\n\n{target_path}\n\nOverwrite the existing project files?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            return answer == QMessageBox.StandardButton.Yes
        return True

    def _confirm_destination_collision(
        self,
        processor: Any,
        parent_dir: str,
        target_path: str,
        project_name: str,
        *,
        allow_overwrite: bool = True,
    ) -> bool:
        """Guard against silently overwriting an existing project folder or file."""
        parent = self._shell.dialog_parent()
        if str(getattr(processor, "id", "")).startswith("protools"):
            if project_name and os.path.lexists(os.path.join(parent_dir, project_name)):
                QMessageBox.warning(
                    parent,
                    "Project Already Exists",
                    f"A folder named '{project_name}' already exists in:\n\n{parent_dir}\n\n"
                    "Please choose a different project name or parent folder.",
                )
                return False
            return True

        if self._processor_output_kind(processor) == "folder":
            return self._confirm_folder_collision(parent, target_path, allow_overwrite=allow_overwrite)

        if target_path and os.path.lexists(target_path):
            if not allow_overwrite:
                QMessageBox.warning(
                    parent,
                    "Project Already Exists",
                    f"A file already exists at:\n\n{target_path}\n\n"
                    "Batch Mode does not overwrite existing files. Please choose a different project name.",
                )
                return False
            answer = QMessageBox.question(
                parent,
                "Overwrite Existing File?",
                f"A file already exists at:\n\n{target_path}\n\nOverwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            return answer == QMessageBox.StandardButton.Yes
        return True

    def _prompt_for_output_path(
        self,
        processor: Any,
        snapshot: SessionContext,
        project_name: str,
        *,
        allow_overwrite: bool = True,
    ) -> str | None:
        parent = self._shell.dialog_parent()
        start_dir = self._prompt_start_dir()
        file_filter = str(getattr(processor, "output_file_filter", "") or "")
        if self._processor_output_kind(processor) == "file" and file_filter:
            initial_path = self._resolve_in_dir(processor, start_dir, snapshot)
            path, _ = QFileDialog.getSaveFileName(
                parent,
                processor.output_dialog_title or "Save Output",
                initial_path,
                file_filter,
            )
            if not path:
                return None
            if not allow_overwrite and os.path.lexists(path):
                QMessageBox.warning(
                    parent,
                    "Project Already Exists",
                    f"A file already exists at:\n\n{path}\n\n"
                    "Batch Mode does not overwrite existing files. Please choose a different location or name.",
                )
                return None
            return path

        base_title = processor.output_dialog_title or "Select Parent Folder"
        title = f"{base_title} \u2014 '{project_name}'" if project_name else base_title
        chosen_dir = QFileDialog.getExistingDirectory(parent, title, start_dir)
        if not chosen_dir:
            return None
        target_path = self._resolve_in_dir(processor, chosen_dir, snapshot)
        if not self._confirm_destination_collision(
            processor, chosen_dir, target_path, project_name, allow_overwrite=allow_overwrite,
        ):
            return None
        return target_path

    def resolve_output_path(
        self, processor: Any, snapshot: SessionContext, *, batch_mode: bool
    ) -> str | None:
        """Compute a processor's output path for interactive Create or Batch enqueue.

        When ``project_dir`` is configured, saves directly without a file/folder dialog.
        When empty, prompts once (even on Batch enqueue) so all DAWs behave identically
        while keeping batch execution itself 100% unattended.
        """
        allow_overwrite = not batch_mode
        configured_dir = (getattr(processor, "project_dir", "") or "").strip()
        project_name = (snapshot.project_name or "").strip()
        if configured_dir:
            target_path = self._resolve_in_dir(processor, configured_dir, snapshot)
            if not self._confirm_destination_collision(
                processor, configured_dir, target_path, project_name, allow_overwrite=allow_overwrite,
            ):
                return None
            return target_path

        return self._prompt_for_output_path(
            processor, snapshot, project_name, allow_overwrite=allow_overwrite,
        )

    def _do_transfer(self, processor: Any, source: SessionContext, snapshot: SessionContext) -> None:
        if self._state.session is not source:
            return
        output_path = self.resolve_output_path(processor, snapshot, batch_mode=False)
        if output_path is None:
            self.update_lifecycle_buttons()
            return

        self._shell.progress_start(f"Assembling session for {processor.name}\u2026")
        worker = SessionAssemblyWorker(
            processor, snapshot, output_path, parent=self, close_session=False
        )
        worker._origin_session = source  # type: ignore[attr-defined]
        self.transfer_worker = worker
        worker.progress.connect(self._on_transfer_progress)
        worker.progress_value.connect(self._on_transfer_progress_value)
        worker.result.connect(self._on_daw_transfer_result)
        worker.finished.connect(self._shell.resume_close_after_daw)
        worker.finished.connect(worker.deleteLater)
        self.update_lifecycle_buttons()
        worker.start()

    @Slot(str)
    def _on_transfer_progress(self, message: str) -> None:
        self._shell.progress_message(message)

    @Slot(int, int)
    def _on_transfer_progress_value(self, current: int, total: int) -> None:
        self._shell.progress_value(current, total)

    @Slot(bool, str, object)
    def _on_daw_transfer_result(self, ok: bool, message: str, results: Any) -> None:
        worker = self.transfer_worker
        if worker is None:
            return
        set_action_busy(self.page.transfer_action, False)
        self.transfer_worker = None
        if self._shell.is_closing_after_daw():
            return
        self._sync_transfer_signal_flow_and_rollback(worker, results)
        self.update_lifecycle_buttons()
        if ok:
            log.info("Session assembly complete")
            self._shell.progress_finish(message)
        else:
            log.error("Session assembly failed: %s", message)
            self._shell.progress_fail(message)
        self._shell.show_status(message)
        self.transfer_finished.emit(ok, message)

    def _sync_transfer_signal_flow_and_rollback(self, worker: Any, results: Any) -> None:
        session = self._state.session
        origin = getattr(worker, "_origin_session", session)
        if session is None or session is not origin:
            return
        dp = getattr(worker, "_processor", None)
        snap = getattr(worker, "_session", None)
        is_active_dp = dp is not None and self._state.active_daw_processor is dp
        if dp is not None and snap is not None:
            sf = (snap.daw_state or {}).get(dp.id, {}).get("signal_flow")
            if isinstance(sf, dict):
                session.daw_state.setdefault(dp.id, {})["signal_flow"] = sf
                if is_active_dp:
                    self.signal_flow_ctrl.apply_authoritative_graph(sf)
        if is_active_dp and isinstance(results, list):
            rollback_errs = [
                r.error for r in results
                if not r.success and r.command.command_type in ("patch_ptx", "reopen_session") and r.error
            ]
            if rollback_errs:
                self.page.show_rollback_notice(
                    f"Session assembly partially completed — .ptx post-close patch rolled back safely: {rollback_errs[0]}"
                )

    # ── Folder tree & assignments ────────────────────────────────────────

    def populate_folder_tree(self) -> None:
        """Build the folder tree from the active DAW processor's daw_state."""
        tree = self.page.folder_tree
        tree.clear()
        session, processor = self._state.session, self._state.active_daw_processor
        if not session or not processor:
            return
        dp_state = session.daw_state.get(processor.id, {})
        folders = dp_state.get("folders", [])
        self.page.right_stack.setCurrentIndex(_SETUP_RIGHT_TREE if folders else _SETUP_RIGHT_PLACEHOLDER)
        children_map = _build_folder_children_map(folders)
        folder_tracks = _build_folder_tracks_map(
            dp_state.get("assignments", {}), dp_state.get("track_order", {})
        )
        gcm = group_color_map(self._state)
        track_map = {t.filename: t for t in session.output_tracks}
        entry_map = {e.entry_id: e for e in session.transfer_manifest}
        routing_icon = _folder_icon(COLORS["information"])
        basic_icon = _folder_icon(COLORS["dim"])

        for folder in children_map.get(None, []):
            self._add_folder_node(
                tree, folder, children_map, folder_tracks, track_map, entry_map,
                gcm, routing_icon, basic_icon,
            )
        tree.expandAll()

    def _add_folder_node(
        self,
        parent_widget: Any,
        folder: dict[str, Any],
        children_map: dict[str | None, list[dict[str, Any]]],
        folder_tracks: dict[str, list[str]],
        track_map: dict[str, Any],
        entry_map: dict[str, TransferEntry],
        gcm: dict[str, str],
        routing_icon: QIcon,
        basic_icon: QIcon,
    ) -> None:
        item = QTreeWidgetItem(parent_widget)
        item.setText(0, folder["name"])
        item.setData(0, Qt.ItemDataRole.UserRole, folder["id"])
        item.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")
        item.setIcon(0, routing_icon if folder.get("folder_type") == "routing" else basic_icon)
        item.setFlags(
            (item.flags() | Qt.ItemFlag.ItemIsDropEnabled) & ~Qt.ItemFlag.ItemIsDragEnabled
        )
        folder_member_fnames = folder_tracks.get(folder["id"], [])
        has_subtree = _has_subtree_tracks(folder["id"], children_map, folder_tracks)
        self._decorate_folder_columns(item, folder, len(folder_member_fnames), has_subtree_tracks=has_subtree)
        for fname in folder_member_fnames:
            self._add_folder_track_node(item, folder, fname, track_map, entry_map, gcm)
        for child in children_map.get(folder["id"], []):
            self._add_folder_node(
                item, child, children_map, folder_tracks, track_map, entry_map,
                gcm, routing_icon, basic_icon,
            )
        item.setExpanded(True)

    def _decorate_dawproject_folder_columns(
        self, item: QTreeWidgetItem, folder: dict[str, Any], member_count: int, *, has_subtree_tracks: bool,
    ) -> None:
        topo = self.signal_flow_ctrl.current_topology
        meta = topo.lookup(str(folder.get("id", "")), str(folder.get("name", ""))) if topo else None
        opts = self._dawproject_options()
        donor = getattr(topo, "donor_plugin_name", None) if topo is not None else None
        has_cal = bool(getattr(topo, "has_calibrated_donor", False))
        is_routing = folder.get("folder_type") == "routing"
        bus_name = (
            (getattr(meta, "bus_channel_name", None) if meta is not None else None)
            or (str(folder.get("bus_name") or folder.get("name") or "") if folder.get("is_blank_auto") else None)
        )
        ch_txt = f"Submix: {bus_name}" if (folder.get("is_blank_auto") and bus_name) else (
            f"Ch: {bus_name}" if bus_name else ("None (Basic)" if not is_routing else "\u2014")
        )
        item.setText(1, ch_txt)
        item.setForeground(1, QColor(COLORS["text"] if bus_name else COLORS["metadata"]))

        is_clip_mode = opts["gain_mode"] in CLIP_GAIN_DAWPROJECT_MODES
        is_trim_mode = opts["gain_mode"] in ("trim_and_fader", "trim_unity")
        if not opts["insert_track_trim"]:
            trim_txt = "Insert off (Clip Gain)" if (is_clip_mode and member_count > 0) else "Insert off"
            trim_col = COLORS["dim"]
        elif topo is None or member_count == 0:
            trim_txt = (
                "Skipped (Clip Gain)"
                if (folder.get("is_blank_auto") and not donor and is_clip_mode)
                else ("Fader fallback" if (folder.get("is_blank_auto") and not donor) else "\u2014")
            )
            trim_col = COLORS["dim"]
        elif donor:
            tag = "calibrated" if (opts["apply_trim_gain"] and has_cal and is_trim_mode) else "0.0 dB"
            trim_txt, trim_col = f"Children: {donor} (VST3, {tag})", COLORS["clean"]
        else:
            if folder.get("is_blank_auto") and is_clip_mode:
                trim_txt, trim_col = "Skipped (Clip Gain)", COLORS["dim"]
            else:
                trim_txt = "Fader fallback (No donor)" if folder.get("is_blank_auto") else "No VST3 donor"
                trim_col = COLORS["attention"]
        item.setText(2, trim_txt)
        item.setForeground(2, QColor(trim_col))

        chain = (
            (getattr(meta, "output_chain", "") if meta is not None else "")
            or (str(folder.get("output_bus_name") or "Master") if folder.get("is_blank_auto") else "")
        )
        prefix = "Walks up \u2192 " if (not is_routing and chain) else ("\u2192 " if chain else "")
        prune_note = ""
        if not has_subtree_tracks:
            prune_note = " (empty, pruned + orphan buses)" if (is_routing and opts["remove_unused_buses"]) else " (empty, pruned)"
        item.setText(3, f"{prefix}{chain}{prune_note}" if (chain or prune_note) else "\u2014")
        item.setForeground(3, QColor(COLORS["metadata"] if has_subtree_tracks else COLORS["dim"]))

    def _decorate_reaper_folder_columns(
        self, item: QTreeWidgetItem, folder: dict[str, Any], member_count: int, *, has_subtree_tracks: bool,
    ) -> None:
        opts = self._reaper_options()
        is_blank = opts["is_blank_project"]
        item.setText(1, "ISBUS Folder" if is_blank else "Folder Bus")
        item.setForeground(1, QColor(COLORS["text"] if has_subtree_tracks else COLORS["metadata"]))
        if not has_subtree_tracks:
            item.setText(2, "\u2014")
            item.setForeground(2, QColor(COLORS["dim"]))
            route_txt = (
                "No assigned tracks (omitted from blank .rpp)"
                if is_blank
                else ("Empty folder (pruned)" if opts["remove_empty_folders"] else "Empty folder")
            )
            item.setText(3, route_txt)
            item.setForeground(3, QColor(COLORS["dim"]))
            return
        trim_txt = "Bus: JSFX utility/volume" if (is_blank and member_count > 1 and opts["stage_bus_faders"]) else "Unity folder"
        trim_col = COLORS["clean"] if (is_blank and member_count > 1 and opts["stage_bus_faders"]) else COLORS["metadata"]
        item.setText(2, trim_txt)
        item.setForeground(2, QColor(trim_col))
        route_txt = "Parent Send \u2192 Master \u00b7 Group Color" if is_blank else "ISBUS Folder \u2192 Template Routing"
        item.setText(3, route_txt)
        item.setForeground(3, QColor(COLORS["metadata"]))

    def _decorate_logic_folder_columns(
        self, item: QTreeWidgetItem, folder: dict[str, Any], member_count: int, *, has_subtree_tracks: bool,
    ) -> None:
        opts = self._logic_options()
        is_blank = opts["is_blank_project"]
        ftype = str(folder.get("folder_type", "RoutingFolder"))
        kind_lbl = "Summing Stack" if ftype == "RoutingFolder" else ("Aux Bus" if ftype == "Aux" else "Folder Stack")
        item.setText(1, kind_lbl if has_subtree_tracks else "Stack (empty)")
        item.setForeground(1, QColor(COLORS["text"] if has_subtree_tracks else COLORS["metadata"]))
        if not has_subtree_tracks:
            item.setText(2, "\u2014")
            item.setForeground(2, QColor(COLORS["dim"]))
            route_txt = (
                "No assigned tracks (omitted from blank .logicx)"
                if is_blank
                else ("Empty stack (hidden & powered off)" if opts["hide_unused_stacks"] else "Empty stack")
            )
            item.setText(3, route_txt)
            item.setForeground(3, QColor(COLORS["dim"]))
            return
        trim_txt = (
            "Bus: Utility \u2192 Gain"
            if (is_blank and member_count > 1 and opts["stage_bus_faders"])
            else "Summing Stack (Utility \u2192 Gain)"
        )
        trim_col = COLORS["clean"] if (is_blank and member_count > 1 and opts["stage_bus_faders"]) else COLORS["metadata"]
        item.setText(2, trim_txt)
        item.setForeground(2, QColor(trim_col))
        route_txt = "Output \u2192 Stereo Out \u00b7 Group Color" if is_blank else "Summing Stack \u2192 Template Routing"
        item.setText(3, route_txt)
        item.setForeground(3, QColor(COLORS["metadata"]))

    def _decorate_studiopro_folder_columns(
        self, item: QTreeWidgetItem, folder: dict[str, Any], member_count: int, *, has_subtree_tracks: bool,
    ) -> None:
        opts = self._studiopro_options()
        is_blank = opts["is_blank_project"]
        ftype = str(folder.get("folder_type", "routing"))
        kind_lbl = "Bus Folder" if ftype == "routing" else ("Group Bus" if ftype == "aux" else "Folder")
        item.setText(1, kind_lbl if has_subtree_tracks else f"{kind_lbl} (empty)")
        item.setForeground(1, QColor(COLORS["text"] if has_subtree_tracks else COLORS["metadata"]))
        if not has_subtree_tracks:
            item.setText(2, "\u2014")
            item.setForeground(2, QColor(COLORS["dim"]))
            route_txt = (
                "No assigned tracks (omitted from blank .song)"
                if is_blank
                else ("Empty folder (pruned on export)" if opts["remove_empty_folders"] else "Empty folder")
            )
            item.setText(3, route_txt)
            item.setForeground(3, QColor(COLORS["dim"]))
            return
        trim_lbl = "InputFX Trim" if opts["trim_plugin"] == TRIM_PLUGIN_INPUT_FX else "Slot 1 Mixtool"
        bus_name = str(folder.get("bus_name") or "").strip()
        trim_txt = (
            f"Bus: {trim_lbl}"
            if ((is_blank or bus_name) and opts["stage_bus_faders"])
            else ("Bus Folder" if bus_name else "Plain Folder")
        )
        trim_col = COLORS["clean"] if ((is_blank or bus_name) and opts["stage_bus_faders"]) else COLORS["metadata"]
        item.setText(2, trim_txt)
        item.setForeground(2, QColor(trim_col))
        route_txt = (
            "Output \u2192 Main \u00b7 Group Color"
            if is_blank
            else (f"Bus: {bus_name} \u2192 Template Routing" if bus_name else "Folder \u2192 Main")
        )
        item.setText(3, route_txt)
        item.setForeground(3, QColor(COLORS["metadata"]))

    def _decorate_cubase_folder_columns(
        self, item: QTreeWidgetItem, folder: dict[str, Any], member_count: int, *, has_subtree_tracks: bool,
    ) -> None:
        del member_count
        opts = self._cubase_options()
        is_blank = opts["is_blank_project"]
        ftype = str(folder.get("folder_type", "routing"))
        bus_name = str(folder.get("bus_name") or "").strip()
        out_name = str(folder.get("output_bus_name") or "").strip()
        if ftype == "routing":
            kind_lbl = "Folder + Group (tGgF)"
            empty_kind = "Folder + Group (empty)"
        elif ftype == "aux":
            kind_lbl = "Group Bus"
            empty_kind = "Group Bus (empty)"
        else:
            kind_lbl = "Folder"
            empty_kind = "Folder (empty)"
        item.setText(1, kind_lbl if has_subtree_tracks else empty_kind)
        item.setForeground(1, QColor(COLORS["text"] if has_subtree_tracks else COLORS["metadata"]))
        if not has_subtree_tracks:
            item.setText(2, "\u2014")
            item.setForeground(2, QColor(COLORS["dim"]))
            if is_blank:
                route_txt = "No assigned tracks (omitted from blank .cpr)"
            elif folder.get("id") == "top_level":
                route_txt = "Top-level tracks (no folder)"
            elif opts["remove_empty_folders"]:
                if ftype == "aux":
                    route_txt = f"\u2192 {out_name} (pruned if unreferenced)" if out_name else "Group bus (pruned if unreferenced)"
                else:
                    route_txt = "Empty folder (pruned on export)"
            elif out_name:
                route_txt = f"\u2192 {out_name} (template kept)"
            else:
                route_txt = "Template folder (kept untouched)"
            item.setText(3, route_txt)
            item.setForeground(3, QColor(COLORS["dim"]))
            return
        if is_blank:
            trim_txt = "Bus: Pre-Gain" if opts["stage_bus_faders"] else "Folder + Group"
            trim_col = COLORS["clean"] if opts["stage_bus_faders"] else COLORS["metadata"]
            route_txt = "Output \u2192 Stereo Out \u00b7 UColorSet RGB"
        else:
            if bus_name and opts["stage_bus_faders"]:
                trim_txt = (
                    f"Bus: {bus_name} (Pre-Gain)"
                    if bus_name != str(folder.get("name") or "")
                    else "Folder Bus (Pre-Gain)"
                )
                trim_col = COLORS["clean"]
            elif bus_name:
                trim_txt, trim_col = f"Bus: {bus_name}", COLORS["metadata"]
            else:
                trim_txt, trim_col = "Plain Folder", COLORS["metadata"]
            if bus_name and out_name:
                route_txt = (
                    f"{bus_name} \u2192 {out_name}"
                    if bus_name != str(folder.get("name") or "")
                    else f"\u2192 {out_name}"
                )
            elif bus_name:
                route_txt = f"Group: {bus_name} \u2192 Stereo Out"
            else:
                route_txt = "Folder \u2192 Stereo Out"
        item.setText(2, trim_txt)
        item.setForeground(2, QColor(trim_col))
        item.setText(3, route_txt)
        item.setForeground(3, QColor(COLORS["metadata"]))

    def _decorate_folder_columns(
        self, item: QTreeWidgetItem, folder: dict[str, Any], member_count: int, *, has_subtree_tracks: bool | None = None,
    ) -> None:
        if self.page.folder_tree.columnCount() < 4:
            return
        populated = (member_count > 0) if has_subtree_tracks is None else has_subtree_tracks
        mode = self.signal_flow_ctrl.active_daw_mode()
        if mode == "dawproject":
            self._decorate_dawproject_folder_columns(item, folder, member_count, has_subtree_tracks=populated)
            return
        if mode == "reaper":
            self._decorate_reaper_folder_columns(item, folder, member_count, has_subtree_tracks=populated)
            return
        if mode == "logic":
            self._decorate_logic_folder_columns(item, folder, member_count, has_subtree_tracks=populated)
            return
        if mode == "studiopro":
            self._decorate_studiopro_folder_columns(item, folder, member_count, has_subtree_tracks=populated)
            return
        if mode == "cubase":
            self._decorate_cubase_folder_columns(item, folder, member_count, has_subtree_tracks=populated)
            return
        topo = self.signal_flow_ctrl.current_topology
        meta = topo.lookup(str(folder.get("id", "")), str(folder.get("name", ""))) if topo else None
        opts = self._protools_ptx_options()
        is_routing = folder.get("folder_type") == "routing"
        in_bus_val = (
            (getattr(meta, "input_bus", None) if meta is not None else None)
            or (str(folder.get("input_bus_name") or folder.get("name") or "") if folder.get("is_blank_auto") else None)
        )
        in_bus = f"Bus: {in_bus_val}" if in_bus_val else ("None (Basic)" if not is_routing else "\u2014")
        item.setText(1, in_bus)
        item.setForeground(1, QColor(COLORS["text"] if in_bus_val else COLORS["metadata"]))

        vca_val = getattr(meta, "vca_track", None) if meta is not None else None
        vca = vca_val if (vca_val and opts["link_template_vcas"] and opts["group_type"].lower() != "edit") else None
        if not opts["auto_group_folders"]:
            grp_txt, grp_col = "Auto-grouping off", COLORS["dim"]
        elif member_count > 0:
            if vca:
                grp_txt, grp_col = f"Group: {folder['name']} \u2192 {vca}", COLORS["clean"]
            elif folder.get("is_blank_auto"):
                grp_txt, grp_col = f"Group: {folder['name']} ({opts['group_type']})", COLORS["metadata"]
            else:
                grp_txt, grp_col = f"Group: {folder['name']} (no VCA)", COLORS["metadata"]
        elif vca:
            grp_txt, grp_col = f"VCA: {vca} (0 tracks)", COLORS["dim"]
        else:
            grp_txt, grp_col = "No tracks (no group)", COLORS["dim"]
        item.setText(2, grp_txt)
        item.setForeground(2, QColor(grp_col))

        route_txt = (
            (getattr(meta, "output_chain", "") if meta is not None else "")
            or (f"\u2192 {folder.get('output_bus_name') or 'Out 1-2'}" if folder.get("is_blank_auto") else "")
        )
        item.setText(3, route_txt)
        item.setForeground(3, QColor(COLORS["metadata"] if populated else COLORS["dim"]))

    def _dawproject_track_trim_tag(
        self, track: Any, topo: Any, opts: dict[str, Any], *, has_cal: bool,
    ) -> str:
        is_clip_mode = opts["gain_mode"] in CLIP_GAIN_DAWPROJECT_MODES
        if is_clip_mode or not (opts["apply_trim_gain"] and has_cal):
            return "0.0 dB"
        session = self._state.session
        if track is None or session is None:
            return "calibrated"
        try:
            plan = resolve_dawproject_track_staging(
                session,
                track,
                gain_mode=opts["gain_mode"],
                apply_trim_gain=True,
                fader_ceiling_db=float(opts["fader_ceiling_db"]),
                leaf_trim_min_db=getattr(topo, "donor_min_db", None),
                leaf_trim_max_db=getattr(topo, "donor_max_db", None),
            )
            return "0.0 dB" if abs(plan.trim_gain_db) < 0.05 else f"{plan.trim_gain_db:+.1f} dB"
        except ValueError:
            return "calibrated"

    def _decorate_logic_track_columns(
        self, track_item: QTreeWidgetItem, folder: dict[str, Any], track: Any,
    ) -> None:
        opts = self._logic_options()
        session = self._state.session
        gain_txt = "\u2014"
        if track is not None and session is not None:
            try:
                plan = resolve_logic_track_staging(
                    session, track,
                    gain_mode=opts["gain_mode"],
                    apply_trim_gain=opts["insert_track_trim"] and opts["apply_trim_gain"],
                    fader_ceiling_db=float(opts["fader_ceiling_db"]),
                )
                if opts["gain_mode"] in REGION_GAIN_LOGIC_MODES:
                    gain_txt = f"Region Gain ({int(round(plan.clip_gain_db)):+d} dB)"
                elif opts["insert_track_trim"]:
                    gain_txt = f"Utility \u2192 Gain ({plan.trim_gain_db:+.1f} dB)"
            except ValueError:
                gain_txt = "Region Gain"
        track_item.setText(2, gain_txt)
        track_item.setForeground(2, QColor(COLORS["metadata"]))
        track_item.setText(3, f"Stack Member \u2192 {folder.get('name', '')}")
        track_item.setForeground(3, QColor(COLORS["text"]))

    def _decorate_studiopro_track_columns(
        self, track_item: QTreeWidgetItem, folder: dict[str, Any], track: Any,
    ) -> None:
        opts = self._studiopro_options()
        session = self._state.session
        gain_txt = "\u2014"
        if track is not None and session is not None:
            try:
                plan = resolve_studiopro_track_staging(
                    session, track,
                    gain_mode=opts["gain_mode"],
                    apply_trim_gain=opts["insert_track_trim"] and opts["apply_trim_gain"],
                    fader_ceiling_db=float(opts["fader_ceiling_db"]),
                )
                if opts["gain_mode"] in CLIP_GAIN_STUDIOPRO_MODES:
                    gain_txt = f"Clip Gain ({plan.clip_gain_db:+.1f} dB)"
                elif opts["insert_track_trim"]:
                    tlbl = "InputFX" if opts["trim_plugin"] == TRIM_PLUGIN_INPUT_FX else "Mixtool"
                    gain_txt = f"{tlbl} ({plan.trim_gain_db:+.1f} dB)"
            except ValueError:
                gain_txt = "Clip Gain"
        track_item.setText(2, gain_txt)
        track_item.setForeground(2, QColor(COLORS["metadata"]))
        bus_name = str(folder.get("bus_name") or "").strip()
        if opts["auto_route_folders"] and bus_name:
            route_txt = f"Auto-route \u2192 Bus: {bus_name}"
        elif not opts["auto_route_folders"]:
            route_txt = "Route \u2192 Main (auto-route off)"
        else:
            route_txt = "Route \u2192 Main"
        track_item.setText(3, route_txt)
        track_item.setForeground(3, QColor(COLORS["text"]))

    def _decorate_cubase_track_columns(
        self, track_item: QTreeWidgetItem, folder: dict[str, Any], track: Any,
    ) -> None:
        opts = self._cubase_options()
        session = self._state.session
        gain_txt = "\u2014"
        if track is not None and session is not None:
            try:
                plan = resolve_cubase_track_staging(
                    session, track,
                    gain_mode=opts["gain_mode"],
                    apply_trim_gain=opts["insert_track_trim"] and opts["apply_trim_gain"],
                    fader_ceiling_db=float(opts["fader_ceiling_db"]),
                )
                if opts["gain_mode"] in CLIP_GAIN_CUBASE_MODES:
                    gain_txt = f"Clip Gain ({plan.clip_gain_db:+.1f} dB)"
                elif opts["insert_track_trim"]:
                    gain_txt = f"Pre-Gain ({plan.trim_gain_db:+.1f} dB)"
            except ValueError:
                gain_txt = "Clip Gain"
        track_item.setText(2, gain_txt)
        track_item.setForeground(2, QColor(COLORS["metadata"]))
        bus_name = str(folder.get("bus_name") or "").strip()
        if opts["auto_route_folders"] and bus_name:
            route_txt = f"Auto-route \u2192 Group: {bus_name}"
        elif not opts["auto_route_folders"]:
            route_txt = "Route \u2192 Stereo Out (auto-route off)"
        else:
            route_txt = "Route \u2192 Stereo Out"
        track_item.setText(3, route_txt)
        track_item.setForeground(3, QColor(COLORS["text"]))

    def _decorate_track_columns(
        self, track_item: QTreeWidgetItem, folder: dict[str, Any], *, track: Any = None,
    ) -> None:
        topo = self.signal_flow_ctrl.current_topology
        meta = topo.lookup(str(folder.get("id", "")), str(folder.get("name", ""))) if topo else None
        track_item.setText(1, "\u2014")
        track_item.setForeground(1, QColor(COLORS["metadata"]))
        if self.signal_flow_ctrl.active_daw_mode() == "studiopro":
            self._decorate_studiopro_track_columns(track_item, folder, track)
            return
        if self.signal_flow_ctrl.active_daw_mode() == "cubase":
            self._decorate_cubase_track_columns(track_item, folder, track)
            return
        if self.signal_flow_ctrl.active_daw_mode() == "dawproject":
            opts = self._dawproject_options()
            donor = getattr(topo, "donor_plugin_name", None) if topo is not None else None
            has_cal = bool(getattr(topo, "has_calibrated_donor", False))
            if opts["insert_track_trim"] and donor:
                tag = self._dawproject_track_trim_tag(track, topo, opts, has_cal=has_cal)
                track_item.setText(2, f"{donor} (VST3, {tag})")
                track_item.setForeground(2, QColor(COLORS["metadata"]))
            else:
                track_item.setText(2, "\u2014")
                track_item.setForeground(2, QColor(COLORS["dim"]))
            rbus = (
                getattr(meta, "resolved_routing_channel_name", None)
                or getattr(meta, "bus_channel_name", None)
            ) if meta is not None else (
                str(folder.get("bus_name") or folder.get("name") or "") if folder.get("is_blank_auto") else None
            )
            track_item.setText(3, f"Route \u2192 Ch: {rbus}" if rbus else "\u2014")
            track_item.setForeground(3, QColor(COLORS["text"] if rbus else COLORS["metadata"]))
            return
        if self.signal_flow_ctrl.active_daw_mode() == "logic":
            self._decorate_logic_track_columns(track_item, folder, track)
            return
        if self.signal_flow_ctrl.active_daw_mode() == "reaper":
            opts = self._reaper_options()
            session = self._state.session
            gain_txt = "\u2014"
            if track is not None and session is not None:
                try:
                    plan = resolve_reaper_track_staging(
                        session, track,
                        gain_mode=opts["gain_mode"],
                        apply_trim_gain=opts["insert_track_trim"] and opts["apply_trim_gain"],
                        fader_ceiling_db=float(opts["fader_ceiling_db"]),
                    )
                    if opts["gain_mode"] in ITEM_GAIN_REAPER_MODES:
                        gain_txt = f"Item Gain ({plan.clip_gain_db:+.1f} dB)"
                    elif opts["insert_track_trim"]:
                        gain_txt = f"Slot 1 Trim ({plan.trim_gain_db:+.1f} dB)"
                except ValueError:
                    gain_txt = "Item Gain"
            track_item.setText(2, gain_txt)
            track_item.setForeground(2, QColor(COLORS["metadata"]))
            track_item.setText(3, f"Parent Send \u2192 {folder.get('name', '')}")
            track_item.setForeground(3, QColor(COLORS["text"]))
            return
        opts = self._protools_ptx_options()
        grp_lbl = f"member of {folder['name']}" if opts["auto_group_folders"] else "\u2014"
        track_item.setText(2, grp_lbl)
        track_item.setForeground(2, QColor(COLORS["metadata"] if opts["auto_group_folders"] else COLORS["dim"]))
        rbus = (
            (getattr(meta, "resolved_routing_bus", None) if meta is not None else None)
            or (str(folder.get("input_bus_name") or folder.get("name") or "") if folder.get("is_blank_auto") else None)
        )
        if opts["auto_route"] and rbus:
            track_item.setText(3, f"Auto-route \u2192 Bus: {rbus}")
            track_item.setForeground(3, QColor(COLORS["text"]))
        elif not opts["auto_route"]:
            track_item.setText(3, "Auto-route off")
            track_item.setForeground(3, QColor(COLORS["dim"]))
        else:
            track_item.setText(3, "\u2014")
            track_item.setForeground(3, QColor(COLORS["metadata"]))

    def _add_folder_track_node(
        self,
        parent_item: QTreeWidgetItem,
        folder: dict[str, Any],
        fname: str,
        track_map: dict[str, Any],
        entry_map: dict[str, TransferEntry],
        gcm: dict[str, str],
    ) -> None:
        track_item = QTreeWidgetItem(parent_item)
        te = entry_map.get(fname)
        out_fn = te.output_filename if te else fname
        tc = track_map.get(out_fn)
        repaired_tag = (
            "  (repaired WAV)"
            if (tc is not None and self._state.session is not None and is_repaired_transfer_track(self._state.session, tc))
            else ""
        )
        if te:
            default_stem = os.path.splitext(te.output_filename)[0]
            label = (
                f"{te.daw_track_name}  \u2190 {te.output_filename}{repaired_tag}"
                if te.daw_track_name != default_stem
                else f"{fname}{repaired_tag}"
            )
            track_item.setText(0, label)
        else:
            track_item.setText(0, f"{fname}{repaired_tag}")
        track_item.setData(0, Qt.ItemDataRole.UserRole, fname)
        track_item.setData(0, Qt.ItemDataRole.UserRole + 1, "track")
        track_item.setFlags(
            (track_item.flags() | Qt.ItemFlag.ItemIsDragEnabled) & ~Qt.ItemFlag.ItemIsDropEnabled
        )
        if self.page.folder_tree.columnCount() >= 4:
            self._decorate_track_columns(track_item, folder, track=tc)
        if tc and tc.group:
            tint = tint_group_color(self._state, tc.group, gcm)
            if tint:
                for col in range(self.page.folder_tree.columnCount()):
                    track_item.setBackground(col, tint)

    def _assign_tracks_to_folder_impl(
        self, filenames: list[str], folder_id: str, insert_index: int = -1, *, refresh: bool = True
    ) -> None:
        session, processor = self._state.session, self._state.active_daw_processor
        if not session or not processor:
            return
        dp_state = session.daw_state.setdefault(processor.id, {})
        assignments = dp_state.setdefault("assignments", {})
        track_order = dp_state.setdefault("track_order", {})

        for fname in filenames:
            old_fid = assignments.get(fname)
            if old_fid and old_fid in track_order:
                try:
                    track_order[old_fid].remove(fname)
                except ValueError:
                    pass
            assignments[fname] = folder_id

        order = track_order.setdefault(folder_id, [])
        for fname in filenames:
            try:
                order.remove(fname)
            except ValueError:
                pass
        if insert_index < 0 or insert_index >= len(order):
            order.extend(filenames)
        else:
            for i, fname in enumerate(filenames):
                order.insert(insert_index + i, fname)

        if refresh:
            self.populate_folder_tree()
            self._refresh_dawproject_readiness()
            self.setup_table_refresh_requested.emit()
            self.signal_flow_ctrl.mark_stale()
            self.update_lifecycle_buttons()

    @Slot(list, str, int)
    def assign_tracks_to_folder(
        self, filenames: list[str], folder_id: str, insert_index: int = -1
    ) -> None:
        self._assign_tracks_to_folder_impl(filenames, folder_id, insert_index, refresh=True)

    @Slot(list)
    def unassign_tracks(self, filenames: list[str]) -> None:
        session, processor = self._state.session, self._state.active_daw_processor
        if not session or not processor:
            return
        dp_state = session.daw_state.get(processor.id)
        if not dp_state:
            return
        assignments = dp_state.get("assignments", {})
        track_order = dp_state.get("track_order", {})
        for fname in filenames:
            fid = assignments.pop(fname, None)
            if fid and fid in track_order:
                try:
                    track_order[fid].remove(fname)
                except ValueError:
                    pass
        self.populate_folder_tree()
        self._refresh_dawproject_readiness()
        self.setup_table_refresh_requested.emit()
        self.signal_flow_ctrl.mark_stale()
        self.update_lifecycle_buttons()

    @Slot()
    def unassign_all(self) -> None:
        session, processor = self._state.session, self._state.active_daw_processor
        if not session or not processor:
            return
        dp_state = session.daw_state.get(processor.id)
        if not dp_state:
            return
        assignments = dp_state.get("assignments", {})
        track_order = dp_state.get("track_order", {})
        if not assignments and not track_order:
            return

        reply = QMessageBox.question(
            self._shell.dialog_parent(),
            "Unassign All",
            "Clear all DAW folder assignments?\n\n"
            "This only changes SessionPrep's local assignment state. "
            "It does not change the DAW project until you create again.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        assignments.clear()
        track_order.clear()
        self.populate_folder_tree()
        self._refresh_dawproject_readiness()
        self.setup_table_refresh_requested.emit()
        self.signal_flow_ctrl.mark_stale()
        self.update_lifecycle_buttons()
        self._shell.show_status("All DAW folder assignments cleared.")

    @Slot()
    def auto_assign(self) -> None:
        session, processor = self._state.session, self._state.active_daw_processor
        if not session or not processor:
            return
        dp_state = session.daw_state.get(processor.id, {})
        folders = dp_state.get("folders", [])
        if not folders:
            return

        group_target = {
            g["name"]: g["daw_target"].strip().lower()
            for g in self._state.session_groups
            if g.get("daw_target", "").strip()
        }
        if not group_target:
            QMessageBox.information(
                self._shell.dialog_parent(),
                "Auto-Assign",
                "No DAW targets are configured.\n\n"
                "Open the Groups tab and set a DAW Target for each "
                "group that should be mapped to a DAW folder.",
            )
            return

        batch, reasons = _compute_auto_assign_batch(
            session.transfer_manifest, folders, dp_state.get("assignments", {}), group_target
        )
        if not batch:
            detail = "\n".join(reasons) if reasons else "No unassigned tracks found."
            QMessageBox.information(
                self._shell.dialog_parent(), "Auto-Assign", f"Nothing to assign.\n\n{detail}"
            )
            return

        total = 0
        for folder_id, fnames in batch.items():
            self._assign_tracks_to_folder_impl(fnames, folder_id, refresh=False)
            total += len(fnames)
        self.populate_folder_tree()
        self._refresh_dawproject_readiness()
        self.setup_table_refresh_requested.emit()
        self.signal_flow_ctrl.mark_stale()
        self.update_lifecycle_buttons()
        self._shell.show_status(
            f"Auto-Assign: assigned {total} track(s) to {len(batch)} folder(s)."
        )

    # ── Setup table context menu & manifest edits ────────────────────────

    @Slot(object)
    def _on_setup_table_context_menu(self, pos: Any) -> None:
        session = self._state.session
        if not session:
            return
        row = self.page.setup_table.rowAt(pos.y())
        if row < 0:
            return
        fname_item = self.page.setup_table.item(row, 0)
        entry_id = fname_item.data(Qt.ItemDataRole.UserRole) if fname_item else None
        if not entry_id:
            return
        entry = next((e for e in session.transfer_manifest if e.entry_id == entry_id), None)
        if entry is None:
            return

        menu = QMenu(self._shell.dialog_parent())
        dup_act = menu.addAction("Duplicate")
        dup_act.triggered.connect(lambda _c=False, eid=entry_id: self.duplicate_transfer_entry(eid))
        if entry.entry_id != entry.output_filename:
            menu.addSeparator()
            remove_act = menu.addAction("Remove Duplicate")
            remove_act.triggered.connect(
                lambda _c=False, eid=entry_id: self.remove_transfer_entry(eid)
            )
        selected_ids = self.strip_ctrl._selected_entry_ids()
        target_ids = selected_ids if entry_id in selected_ids else [entry_id]
        self.strip_ctrl.append_context_menu_actions(menu, target_ids, entry_id)
        menu.exec(self.page.setup_table.viewport().mapToGlobal(pos))

    def duplicate_transfer_entry(self, source_entry_id: str) -> None:
        session = self._state.session
        if not session:
            return
        manifest = session.transfer_manifest
        source_pair = next(
            ((i, e) for i, e in enumerate(manifest) if e.entry_id == source_entry_id), None
        )
        if source_pair is None:
            return
        source_idx, source = source_pair
        siblings = [e for e in manifest if e.output_filename == source.output_filename]
        suffix_re = re.compile(r"-\[(\d+)\]$")
        max_n = max(
            (int(m.group(1)) for sib in siblings if (m := suffix_re.search(sib.daw_track_name))),
            default=0,
        )
        stem = source.daw_track_name
        if stem == source.output_filename:
            stem = os.path.splitext(stem)[0]
        stem = suffix_re.sub("", stem)
        if max_n == 0:
            source.daw_track_name = f"{stem}-[1]"
            new_n = 2
        else:
            new_n = max_n + 1

        new_entry = TransferEntry(
            entry_id=f"{source.output_filename}:{uuid.uuid4().hex[:8]}",
            output_filename=source.output_filename,
            daw_track_name=f"{stem}-[{new_n}]",
            group=source.group,
        )
        manifest.insert(source_idx + 1, new_entry)
        self.setup_table_refresh_requested.emit()
        self.populate_folder_tree()
        self._shell.show_status(f"Duplicated → '{new_entry.daw_track_name}'")

    def _on_setup_table_item_changed(self, item: Any) -> None:
        if self.setup_table_populating or item.column() != 0 or not self._state.session:
            return
        entry_id = item.data(Qt.ItemDataRole.UserRole)
        if not entry_id:
            return
        new_name = item.text().strip()
        entry = next(
            (e for e in self._state.session.transfer_manifest if e.entry_id == entry_id), None
        )
        if entry is None:
            return
        if not new_name:
            self.page.setup_table.blockSignals(True)
            item.setText(entry.daw_track_name)
            self.page.setup_table.blockSignals(False)
            return
        if entry.daw_track_name != new_name:
            entry.daw_track_name = new_name
            self.populate_folder_tree()
            self.signal_flow_ctrl.mark_stale()

    def reset_manifest(self) -> None:
        session = self._state.session
        if not session:
            return
        if session.base_transfer_manifest:
            session.transfer_manifest = deepcopy(session.base_transfer_manifest)
        elif session.topology:
            from sessionpreplib.topology import build_transfer_manifest

            session.transfer_manifest = build_transfer_manifest(
                session.topology, session.tracks, existing_manifest=None
            )
        else:
            return
        self.prune_assignments_to_manifest()
        self._refresh_dawproject_readiness()
        self.setup_table_refresh_requested.emit()
        self.populate_folder_tree()
        self.signal_flow_ctrl.mark_stale()
        self.update_lifecycle_buttons()
        self._shell.show_status("DAW track list reset.")

    def prune_assignments_to_manifest(self) -> None:
        session, processor = self._state.session, self._state.active_daw_processor
        if not session or not processor:
            return
        dp_state = session.daw_state.get(processor.id)
        if not dp_state:
            return
        valid_ids = {entry.entry_id for entry in session.transfer_manifest}
        assignments = dp_state.get("assignments", {})
        for entry_id in list(assignments):
            if entry_id not in valid_ids:
                assignments.pop(entry_id, None)
        track_order = dp_state.get("track_order", {})
        for folder_id in list(track_order):
            kept = [eid for eid in track_order[folder_id] if eid in valid_ids]
            if kept:
                track_order[folder_id] = kept
            else:
                track_order.pop(folder_id, None)
        strip_overrides = dp_state.get("strip_overrides")
        if isinstance(strip_overrides, dict):
            for entry_id in list(strip_overrides):
                if entry_id not in valid_ids:
                    strip_overrides.pop(entry_id, None)

    def remove_transfer_entry(self, entry_id: str) -> None:
        if not self._state.session:
            return
        manifest = self._state.session.transfer_manifest
        for i, entry in enumerate(manifest):
            if entry.entry_id == entry_id:
                if entry.entry_id != entry.output_filename:
                    del manifest[i]
                    self.prune_assignments_to_manifest()
                    self._refresh_dawproject_readiness()
                    self.setup_table_refresh_requested.emit()
                    self.populate_folder_tree()
                    self.signal_flow_ctrl.mark_stale()
                    self.update_lifecycle_buttons()
                    self._shell.show_status(f"Removed duplicate '{entry.daw_track_name}'")
                break

    @Slot()
    def _on_open_active_project_folder(self) -> None:
        processor = self._state.active_daw_processor
        if not processor:
            return
        project_name = self.page.project_name_edit.text().strip()
        project_dir = getattr(processor, "project_dir", "").strip()
        parent = self._shell.dialog_parent()
        if not project_dir:
            QMessageBox.information(
                parent, "Open Project Folder", f"No project directory configured for {processor.name}."
            )
            return
        target_path = os.path.join(project_dir, project_name) if project_name else project_dir
        if os.path.isdir(target_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(target_path))
        elif os.path.isdir(project_dir):
            QDesktopServices.openUrl(QUrl.fromLocalFile(project_dir))
        else:
            QMessageBox.warning(
                parent, "Open Project Folder", f"The directory does not exist:\n\n{project_dir}"
            )


def _is_offline_ptx_processor(processor: Any) -> bool:
    return (
        processor is not None
        and str(getattr(processor, "id", "")).startswith("protools")
        and (
            bool(getattr(processor, "is_blank_project", False))
            or getattr(processor, "transfer_backend", "offline_ptx") == "offline_ptx"
        )
    )


def _is_dawproject_processor(processor: Any) -> bool:
    return processor is not None and str(getattr(processor, "id", "")).startswith("dawproject")


def _is_reaper_processor(processor: Any) -> bool:
    return processor is not None and str(getattr(processor, "id", "")).startswith("reaper")


def _is_logic_processor(processor: Any) -> bool:
    return processor is not None and str(getattr(processor, "id", "")).startswith("logic")


def _is_studiopro_processor(processor: Any) -> bool:
    return processor is not None and str(getattr(processor, "id", "")).startswith("studiopro")


def _is_cubase_processor(processor: Any) -> bool:
    return processor is not None and str(getattr(processor, "id", "")).startswith("cubase")


def _folder_icon(color_hex: str) -> QIcon:
    sz = 14
    pix = QPixmap(sz, sz)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color_hex))
    p.setPen(QPen(QColor(color_hex).darker(130), 1))
    p.drawRoundedRect(1, 1, sz - 2, sz - 2, 3, 3)
    p.end()
    return QIcon(pix)


def _build_folder_children_map(folders: list[dict[str, Any]]) -> dict[str | None, list[dict[str, Any]]]:
    children_map: dict[str | None, list[dict[str, Any]]] = {}
    for folder in folders:
        children_map.setdefault(folder.get("parent_id"), []).append(folder)
    for children in children_map.values():
        children.sort(key=lambda f: f.get("index", 0))
    return children_map


def _has_subtree_tracks(
    folder_id: str,
    children_map: dict[str | None, list[dict[str, Any]]],
    folder_tracks: dict[str, list[str]],
) -> bool:
    if folder_tracks.get(folder_id):
        return True
    return any(
        _has_subtree_tracks(child["id"], children_map, folder_tracks)
        for child in children_map.get(folder_id, [])
    )


def _build_folder_tracks_map(
    assignments: dict[str, str], track_order: dict[str, list[str]]
) -> dict[str, list[str]]:
    folder_tracks: dict[str, list[str]] = {}
    for fname, fid in assignments.items():
        folder_tracks.setdefault(fid, []).append(fname)
    for fid, fnames in folder_tracks.items():
        order = track_order.get(fid, [])
        order_map = {name: i for i, name in enumerate(order)}
        length = len(order)
        fnames.sort(key=lambda name: (order_map.get(name, length), name))
    return folder_tracks


def _compute_auto_assign_batch(
    manifest: list[TransferEntry],
    folders: list[dict[str, Any]],
    assignments: dict[str, str],
    group_target: dict[str, str],
) -> tuple[dict[str, list[str]], list[str]]:
    folder_by_name: dict[str, str] = {}
    for folder in folders:
        key = folder["name"].strip().lower()
        if key and key not in folder_by_name:
            folder_by_name[key] = folder["id"]

    batch: dict[str, list[str]] = {}
    no_group = no_target = no_folder = already_assigned = 0
    for entry in manifest:
        if entry.entry_id in assignments:
            already_assigned += 1
        elif not entry.group:
            no_group += 1
        elif (target_key := group_target.get(entry.group)) is None:
            no_target += 1
        elif (folder_id := folder_by_name.get(target_key)) is None:
            no_folder += 1
        else:
            batch.setdefault(folder_id, []).append(entry.entry_id)

    reasons: list[str] = []
    if no_group:
        reasons.append(f"\u2022 {no_group} track(s) have no group assigned.")
    if no_target:
        reasons.append(f"\u2022 {no_target} track(s) belong to groups without a DAW target.")
    if no_folder:
        reasons.append(f"\u2022 {no_folder} track(s) have DAW targets that don\u2019t match any fetched folder name.")
    if already_assigned:
        reasons.append(f"\u2022 {already_assigned} track(s) are already assigned.")
    return batch, reasons
