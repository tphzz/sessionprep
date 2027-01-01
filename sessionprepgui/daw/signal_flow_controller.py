"""Controller and background QThread worker for Phase 3 Pro Tools and DAWproject Signal Flow preview."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import replace
import logging
import math
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from shiboken6 import isValid

from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
from sessionpreplib.daw_processors.ardour_signal_flow import normalize_ardour_gain_mode
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.cubase_signal_flow import normalize_cubase_gain_mode
from sessionpreplib.daw_processors.daw_topology_extractors import (
    get_cached_daw_template_snapshot,
    load_daw_template_snapshot,
)
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    preview_dawproject_signal_flow,
)
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.protools_ptx import GAIN_MODE_CLIP_AND_FADER
from sessionpreplib.daw_processors.protools_ptx_preview import (
    preview_protools_signal_flow,
)
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.logic_signal_flow import normalize_logic_gain_mode
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.daw_processors.reaper_signal_flow import normalize_reaper_gain_mode
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.daw_processors.studiopro_signal_flow import (
    TRIM_PLUGIN_INPUT_FX,
    normalize_studiopro_gain_mode,
)
from sessionpreplib.daw_processors.template_audit_cache import (
    ASYNC_AUDIT_SIZE_THRESHOLD_BYTES,
    file_stat_signature,
    has_cached_template_snapshot,
    logic_bundle_stat_signature,
    template_payload_size_bytes,
)
from sessionpreplib.daw_processors.template_topology import (
    DawTemplateSnapshot,
    DawTemplateTopology,
    evaluate_template_topology,
)
from sessionpreplib.config import FADER_REBALANCE_P95
from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, SessionContext, TrackContext
from sessionpreplib.signal_flow import GAIN_MODE_TRIM_AND_FADER

from ..change_marker import set_tab_marker
from ..state import WorkspaceState
from ..theme import COLORS
from .capabilities import (
    build_overrides_fingerprint,
    build_routing_fingerprint,
    build_tracks_fingerprints,
    coerce_gui_daw_config,
    format_stale_reasons_short,
    graph_has_full_fingerprints,
    hash_canonical_json,
    signal_flow_mode_mismatch_reason,
    signal_flow_staleness_reasons,
)
from .signal_flow_leaf import build_leaf_track_metadata
from .signal_flow_panel import SignalFlowPanel, _STACK_CONTENT, _STACK_ERROR

log = logging.getLogger(__name__)
_AUTO_REFRESH_DEBOUNCE_MS = 350


def _snapshot_track(track: TrackContext) -> TrackContext:
    return replace(
        track,
        processor_results=deepcopy(track.processor_results),
        processor_skip=set(track.processor_skip),
        detector_results={},
    )


def _snapshot_session_for_preview(session: SessionContext, flat_cfg: dict[str, Any]) -> SessionContext:
    merged_cfg = coerce_gui_daw_config(dict(flat_cfg))
    for key in ("_use_processed",):
        if key in session.config:
            merged_cfg[key] = session.config[key]
    if "_gain_linked_groups" in session.config:
        raw_lg = session.config["_gain_linked_groups"]
        merged_cfg["_gain_linked_groups"] = None if raw_lg is None else set(raw_lg)
    tracks = [_snapshot_track(t) for t in session.tracks]
    out_tracks = [_snapshot_track(t) for t in session.output_tracks]
    return replace(
        session,
        tracks=tracks,
        output_tracks=out_tracks,
        config=merged_cfg,
        transfer_manifest=[replace(e) for e in session.transfer_manifest],
        daw_state={},
    )


def _disconnect_worker(worker: SignalFlowWorker) -> None:
    for sig in (worker.progress, worker.completed, worker.failed, worker.cancelled):
        try:
            sig.disconnect()
        except (RuntimeError, TypeError):
            pass


def _reconcile_overrides(
    overrides: dict[str, float],
    graph_dict: dict[str, Any] | None,
) -> dict[str, float]:
    """Keep only active overrides that differ from each staged bus's auto_fader_db."""
    if not overrides:
        return {}
    if not isinstance(graph_dict, dict):
        return dict(overrides)
    nodes = graph_dict.get("nodes") or {}
    nodes_lc = {k.lower(): n for k, n in nodes.items() if isinstance(n, dict)}
    cleaned: dict[str, float] = {}
    for bus_name, val in overrides.items():
        node = nodes_lc.get(bus_name.lower())
        if node is None or not node.get("staged"):
            continue
        auto_db = float(node.get("auto_fader_db", 0.0))
        fval = round(float(val), 1)
        if math.isfinite(fval) and abs(fval - auto_db) >= 0.05:
            cleaned[bus_name] = fval
    return cleaned


def _format_preview_progress(cur: int, tot: int, nm: str) -> str:
    """Format human-readable progress copy for v13 block streaming vs. legacy node evaluation."""
    pct = max(0, min(99, int((cur * 100) // tot))) if tot > 0 else 0
    if nm.startswith("Block "):
        return f"Summing signal flow \u2014 streaming block {cur} / {tot} ({pct}%)\u2026"
    return f"Summing signal flow \u2014 evaluating {tot} nodes ({cur} / {tot}) \u00b7 {nm}\u2026"


class SignalFlowWorker(QThread):
    """Runs offline Pro Tools (``.ptxt``) or DAWproject (``.dawproject``) signal-flow summing off the GUI thread."""

    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(
        self,
        template_path: Path,
        session_snapshot: SessionContext,
        assignments: dict[str, str],
        folders: list[dict[str, Any]],
        options: dict[str, Any],
        bus_overrides: dict[str, float],
        *,
        bus_outlier_overrides: dict[str, bool] | None = None,
        session_ref: Any,
        processor_id: str,
        daw_kind: str = "protools",
        silent_refresh: bool = False,
        track_order: dict[str, list[str]] | None = None,
        preview_context: dict[str, Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.session_ref = session_ref
        self.processor_id = processor_id
        self.daw_kind = daw_kind
        self.silent_refresh = silent_refresh
        self.preview_context = dict(preview_context) if preview_context is not None else None
        self._template_path = template_path
        self._session = session_snapshot
        self._assignments = dict(assignments)
        self._folders = deepcopy(folders)
        self._options = dict(options)
        self._bus_overrides = dict(bus_overrides)
        self._bus_outlier_overrides = dict(bus_outlier_overrides) if bus_outlier_overrides else {}
        self._track_order = deepcopy(track_order) if track_order else {}

    def _apply_preview_config_overrides(self, opt_map: tuple[tuple[str, str], ...]) -> None:
        for opt_key, cfg_key in opt_map:
            if opt_key in self._options:
                self._session.config[cfg_key] = self._options[opt_key]

    def _run_logic_preview(self, cb: Callable[[int, int, str], None]) -> Any:
        is_blank = bool(self._options.get("is_blank_project", False))
        proc = LogicDawProcessor(
            template_path="" if is_blank else str(self._template_path),
            fader_ceiling_db=float(self._options.get("fader_ceiling_db", 6.0)),
            is_blank_project=is_blank,
        )
        proc.id = self.processor_id
        self._apply_preview_config_overrides((
            ("track_gain_method", "logic_track_gain_method"),
            ("apply_trim_gain", "logic_apply_trim_gain"),
            ("stage_bus_faders", "logic_stage_bus_faders"),
            ("hide_unused_stacks", "logic_hide_unused_stacks"),
        ))
        logic_state: dict[str, Any] = {
            "folders": self._folders,
            "assignments": self._assignments,
            "bus_fader_overrides": self._bus_overrides,
            "bus_outlier_overrides": self._bus_outlier_overrides,
        }
        if self._track_order:
            logic_state["track_order"] = self._track_order
        self._session.daw_state[self.processor_id] = logic_state
        graph = proc.preview_signal_flow(
            self._session,
            progress_cb=cb,
            cancel_cb=self.isInterruptionRequested,
        )
        if graph is None:
            raise RuntimeError("No assigned tracks to simulate in Logic Pro Signal Flow.")
        return graph

    def _run_studiopro_preview(self, cb: Callable[[int, int, str], None]) -> Any:
        is_blank = bool(self._options.get("is_blank_project", False))
        proc = StudioProDawProcessor(
            instance_id=self.processor_id,
            template_path="" if is_blank else str(self._template_path),
            fader_ceiling_db=float(self._options.get("fader_ceiling_db", 10.0)),
            is_blank_project=is_blank,
        )
        self._apply_preview_config_overrides((
            ("track_gain_method", "studiopro_track_gain_method"),
            ("trim_plugin", "studiopro_trim_plugin"),
            ("apply_trim_gain", "studiopro_apply_trim_gain"),
            ("stage_bus_faders", "studiopro_stage_bus_faders"),
            ("auto_route_folders", "studiopro_auto_route_folders"),
            ("remove_empty_folders", "studiopro_remove_empty_folders"),
            ("link_template_vcas", "studiopro_link_template_vcas"),
        ))
        sp_state: dict[str, Any] = {
            "folders": self._folders,
            "assignments": self._assignments,
            "bus_fader_overrides": self._bus_overrides,
            "bus_outlier_overrides": self._bus_outlier_overrides,
        }
        if self._track_order:
            sp_state["track_order"] = self._track_order
        self._session.daw_state[self.processor_id] = sp_state
        graph = proc.preview_signal_flow(
            self._session,
            progress_cb=cb,
            cancel_cb=self.isInterruptionRequested,
        )
        if graph is None:
            raise RuntimeError("No assigned tracks to simulate in Fender Studio Pro Signal Flow.")
        return graph

    def _run_reaper_preview(self, cb: Callable[[int, int, str], None]) -> Any:
        is_blank = bool(self._options.get("is_blank_project", False))
        proc = ReaperDawProcessor(
            instance_id=self.processor_id,
            template_path="" if is_blank else str(self._template_path),
            fader_ceiling_db=float(self._options.get("fader_ceiling_db", 12.0)),
            is_blank_project=is_blank,
        )
        self._apply_preview_config_overrides((
            ("track_gain_method", "reaper_track_gain_method"),
            ("trim_plugin", "reaper_trim_plugin"),
            ("apply_trim_gain", "reaper_apply_trim_gain"),
            ("stage_bus_faders", "reaper_stage_bus_faders"),
            ("remove_empty_folders", "reaper_remove_empty_folders"),
            ("link_template_vcas", "reaper_link_template_vcas"),
        ))
        reaper_state: dict[str, Any] = {
            "folders": self._folders,
            "assignments": self._assignments,
            "bus_fader_overrides": self._bus_overrides,
            "bus_outlier_overrides": self._bus_outlier_overrides,
        }
        if self._track_order:
            reaper_state["track_order"] = self._track_order
        self._session.daw_state[self.processor_id] = reaper_state
        graph = proc.preview_signal_flow(
            self._session,
            progress_cb=cb,
            cancel_cb=self.isInterruptionRequested,
        )
        if graph is None:
            raise RuntimeError("No assigned tracks to simulate in REAPER Signal Flow.")
        return graph

    def _run_cubase_preview(self, cb: Callable[[int, int, str], None]) -> Any:
        is_blank = bool(self._options.get("is_blank_project", False))
        proc = CubaseDawProcessor(
            instance_id=self.processor_id,
            template_path="" if is_blank else str(self._template_path),
            fader_ceiling_db=float(self._options.get("fader_ceiling_db", 6.0)),
            is_blank_project=is_blank,
        )
        opt_map = (
            ("track_gain_method", "cubase_track_gain_method"),
            ("apply_trim_gain", "cubase_apply_trim_gain"),
            ("stage_bus_faders", "cubase_stage_bus_faders"),
            ("auto_route_folders", "cubase_auto_route_folders"),
            ("remove_empty_folders", "cubase_remove_empty_folders"),
            ("apply_track_colors", "cubase_apply_track_colors"),
            ("link_template_vcas", "cubase_link_template_vcas"),
        )
        for opt_key, cfg_key in opt_map:
            if opt_key in self._options:
                self._session.config[cfg_key] = self._options[opt_key]
        if "track_gain_method" not in self._options and "gain_mode" in self._options:
            self._session.config["cubase_track_gain_method"] = self._options["gain_mode"]
        cb_state: dict[str, Any] = {
            "folders": self._folders,
            "assignments": self._assignments,
            "bus_fader_overrides": self._bus_overrides,
            "bus_outlier_overrides": self._bus_outlier_overrides,
        }
        if self._track_order:
            cb_state["track_order"] = self._track_order
        self._session.daw_state[self.processor_id] = cb_state
        graph = proc.preview_signal_flow(
            self._session,
            progress_cb=cb,
            cancel_cb=self.isInterruptionRequested,
        )
        if graph is None:
            raise RuntimeError("No assigned tracks to simulate in Cubase / Nuendo Signal Flow.")
        return graph

    def _run_ardour_preview(self, cb: Callable[[int, int, str], None]) -> Any:
        is_blank = bool(self._options.get("is_blank_project", False))
        proc = ArdourDawProcessor(
            instance_id=self.processor_id,
            template_path="" if is_blank else str(self._template_path),
            fader_ceiling_db=float(self._options.get("fader_ceiling_db", 6.0)),
            is_blank_project=is_blank,
        )
        self._apply_preview_config_overrides((
            ("track_gain_method", "ardour_track_gain_method"),
            ("stage_bus_faders", "ardour_stage_bus_faders"),
            ("auto_route_folders", "ardour_auto_route_folders"),
            ("remove_empty_folders", "ardour_remove_empty_folders"),
            ("apply_track_colors", "ardour_apply_track_colors"),
            ("link_template_vcas", "ardour_link_template_vcas"),
        ))
        if "track_gain_method" not in self._options and "gain_mode" in self._options:
            self._session.config["ardour_track_gain_method"] = self._options["gain_mode"]
        ar_state: dict[str, Any] = {
            "folders": self._folders,
            "assignments": self._assignments,
            "bus_fader_overrides": self._bus_overrides,
            "bus_outlier_overrides": self._bus_outlier_overrides,
        }
        if self._track_order:
            ar_state["track_order"] = self._track_order
        self._session.daw_state[self.processor_id] = ar_state
        graph = proc.preview_signal_flow(
            self._session,
            progress_cb=cb,
            cancel_cb=self.isInterruptionRequested,
        )
        if graph is None:
            raise RuntimeError("No assigned tracks to simulate in Ardour Signal Flow.")
        return graph

    def _run_preview(self) -> Any:
        cb = lambda cur, tot, nm: self.progress.emit(  # noqa: E731
            cur, tot, _format_preview_progress(cur, tot, nm),
        )
        if self.daw_kind == "ardour":
            return self._run_ardour_preview(cb)
        if self.daw_kind == "cubase":
            return self._run_cubase_preview(cb)
        if self.daw_kind == "studiopro":
            return self._run_studiopro_preview(cb)
        if self.daw_kind == "logic":
            return self._run_logic_preview(cb)
        if self.daw_kind == "reaper":
            return self._run_reaper_preview(cb)
        if self.daw_kind == "dawproject":
            is_blank = bool(self._options.get("is_blank_project", False))
            return preview_dawproject_signal_flow(
                None if is_blank else self._template_path,
                self._session,
                self._assignments,
                self._folders,
                gain_mode=str(self._options.get("gain_mode", GAIN_MODE_TRIM_AND_FADER)),
                insert_track_trim=bool(self._options.get("insert_track_trim", True)),
                trim_plugin=str(self._options.get("trim_plugin", "auto") or "auto"),
                apply_trim_gain=bool(self._options.get("apply_trim_gain", True)),
                stage_bus_faders=bool(self._options.get("stage_bus_faders", True)),
                pan_law_db=float(self._options.get("pan_law_db", -3.0)),
                fader_ceiling_db=float(self._options.get("fader_ceiling_db", 6.0)),
                is_blank_project=is_blank,
                remove_unused_buses=bool(self._options.get("remove_unused_buses", True)),
                bus_fader_overrides=self._bus_overrides or None,
                bus_outlier_overrides=self._bus_outlier_overrides or None,
                progress_cb=cb,
                cancel_cb=self.isInterruptionRequested,
            )
        is_blank_pt = bool(self._options.get("is_blank_project", False))
        return preview_protools_signal_flow(
            None if is_blank_pt else self._template_path,
            self._session,
            self._assignments,
            self._folders,
            auto_route=bool(self._options.get("auto_route", True)),
            gain_mode=str(self._options.get("gain_mode", GAIN_MODE_CLIP_AND_FADER)),
            trim_plugin=str(self._options.get("trim_plugin", "auto") or "auto"),
            auto_group_folders=bool(self._options.get("auto_group_folders", True)),
            link_template_vcas=bool(self._options.get("link_template_vcas", True)),
            group_type=str(self._options.get("group_type", "Mix/Edit")),
            stage_bus_faders=bool(self._options.get("stage_bus_faders", True)),
            pan_law_db=float(self._options.get("pan_law_db", -3.0)),
            fader_ceiling_db=float(self._options.get("fader_ceiling_db", 12.0)),
            is_blank_project=is_blank_pt,
            remove_unused_aux_tracks=bool(self._options.get("remove_unused_aux_tracks", True)),
            bus_fader_overrides=self._bus_overrides or None,
            bus_outlier_overrides=self._bus_outlier_overrides or None,
            progress_cb=cb,
            cancel_cb=self.isInterruptionRequested,
        )

    def run(self) -> None:
        try:
            graph = self._run_preview()
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return
            self.completed.emit(graph.to_dict())
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit("Offline Signal Flow preview failed", str(exc))


class _TopologySnapshotWorker(QThread):
    """Background worker warming an uncached ``DawTemplateSnapshot`` off the GUI thread."""

    snapshot_ready = Signal(int, object)

    def __init__(
        self,
        generation: int,
        daw_mode: str,
        template_path: Path,
        template_identity: Any,
        trim_plugin: str = "auto",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.generation = generation
        self._daw_mode = daw_mode
        self._template_path = template_path
        self._template_identity = template_identity
        self._trim_plugin = trim_plugin

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            load_daw_template_snapshot(
                self._daw_mode,
                self._template_path,
                is_blank_project=False,
                trim_plugin=self._trim_plugin,
            )
        except Exception as exc:
            log.warning("Background template topology parse failed for %s: %s", self._template_path, exc)
        if not self.isInterruptionRequested():
            self.snapshot_ready.emit(self.generation, self._template_identity)


class SignalFlowController(QObject):
    """Owns offline template topology inspection, SignalFlowWorker, and bus fader overrides."""

    topology_updated = Signal(object)
    topology_warmed = Signal()
    signal_flow_updated = Signal(object)
    rebalance_mode_changed = Signal(str)
    outlier_override_toggled = Signal(str, object)
    reset_all_outlier_overrides_requested = Signal()

    def __init__(
        self,
        state: WorkspaceState,
        panel: SignalFlowPanel,
        right_tabs: Any,
        *,
        get_pt_options: Callable[[], dict[str, Any]],
        get_dp_options: Callable[[], dict[str, Any]] | None = None,
        get_rp_options: Callable[[], dict[str, Any]] | None = None,
        get_lp_options: Callable[[], dict[str, Any]] | None = None,
        get_sp_options: Callable[[], dict[str, Any]] | None = None,
        get_cb_options: Callable[[], dict[str, Any]] | None = None,
        get_ar_options: Callable[[], dict[str, Any]] | None = None,
        is_busy_blocker: Callable[[], bool] | None = None,
        get_strip_text: Callable[[str], str] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._panel = panel
        self._right_tabs = right_tabs
        self._get_pt_options = get_pt_options
        self._get_dp_options = get_dp_options
        self._get_rp_options = get_rp_options
        self._get_lp_options = get_lp_options
        self._get_sp_options = get_sp_options
        self._get_cb_options = get_cb_options
        self._get_ar_options = get_ar_options
        self._is_busy_blocker = is_busy_blocker
        self._get_strip_text = get_strip_text

        self._worker: SignalFlowWorker | None = None
        self._pending_start_worker: SignalFlowWorker | None = None
        self._current_snapshot: DawTemplateSnapshot | None = None
        self._current_topology: DawTemplateTopology | None = None
        self._stale_ids: dict[str, set[str]] = {}
        self._cancelled_ids: set[str] = set()
        self._failed_auto_fingerprint: dict[str, str] = {}
        self._error_dp_id: str | None = None
        self._phase_active: bool = False
        self._pending_focus_bus: str | None = None
        self._last_shown_graph_key: tuple[Any, ...] | None = None
        self._last_shown_graph_ref: dict[str, Any] | None = None
        self._tier0_collapsed: dict[tuple[int, str], bool] = {}
        self._panel_render_dirty: bool = False
        self._leaf_metadata_dirty: bool = False
        self._allow_sync_topology_parse: bool = True
        self._topo_warm_generation: int = 0
        self._topo_warm_worker: _TopologySnapshotWorker | None = None
        self._retired_topo_workers: list[_TopologySnapshotWorker] = []

        self._override_timer = QTimer(self)
        self._override_timer.setSingleShot(True)
        self._override_timer.setInterval(220)
        self._override_timer.timeout.connect(self._flush_override_recompute)

        self._auto_refresh_timer = QTimer(self)
        self._auto_refresh_timer.setSingleShot(True)
        self._auto_refresh_timer.setInterval(_AUTO_REFRESH_DEBOUNCE_MS)
        self._auto_refresh_timer.timeout.connect(self._flush_auto_refresh)

        self._deferred_start_timer = QTimer(self)
        self._deferred_start_timer.setSingleShot(True)
        self._deferred_start_timer.setInterval(0)
        self._deferred_start_timer.timeout.connect(self._launch_pending_worker)

        panel.compute_requested.connect(self._on_manual_compute_requested)
        panel.cancel_requested.connect(self._on_user_cancel_requested)
        panel.reset_all_overrides_requested.connect(self.reset_all_overrides)
        panel.bus_override_changed.connect(self.set_bus_override)
        panel.bus_override_reset.connect(self.reset_bus_override)
        panel.rebalance_mode_changed.connect(self.rebalance_mode_changed.emit)
        panel.outlier_override_toggled.connect(self.outlier_override_toggled.emit)
        panel.bus_outlier_override_toggled.connect(self.set_bus_outlier_override)
        panel.reset_all_outlier_overrides_requested.connect(self._on_reset_all_outlier_overrides)
        panel.tier0_collapsed_changed.connect(self._on_tier0_collapsed_changed)
        panel.back_to_routing_requested.connect(lambda: self._right_tabs.setCurrentIndex(0))
        right_tabs.currentChanged.connect(self._on_right_tab_changed)

    @property
    def current_snapshot(self) -> DawTemplateSnapshot | None:
        return self._current_snapshot

    @property
    def current_topology(self) -> DawTemplateTopology | None:
        return self._current_topology

    def is_running(self) -> bool:
        """Return True while a preview worker is running or awaiting GUI-thread delivery."""
        return self._worker is not None and isValid(self._worker)

    def is_auto_refresh_pending(self) -> bool:
        """Return True while the Phase 3 auto-refresh debounce timer is waiting to fire."""
        return self._auto_refresh_timer.isActive()

    def set_phase_active(self, active: bool, *, trigger: bool = True) -> None:
        """Track whether Phase 3 is the active tab; flush stale graphs on entry and suppress off-phase summing."""
        was_active = self._phase_active
        self._phase_active = bool(active)
        if not self._phase_active:
            had_pending_start = self._pending_start_worker is not None
            if had_pending_start:
                self._cancel_pending_start()
            if self._auto_refresh_timer.isActive() or had_pending_start:
                self._auto_refresh_timer.stop()
                if not self.is_running() and self._panel.is_updating():
                    self.recheck_staleness()
            return
        if not was_active:
            self.flush_deferred_render()
        if trigger and not was_active:
            self.flush_pending_auto_refresh()

    def mark_leaf_metadata_dirty(self) -> None:
        """Mark TIER 0 leaf annotations dirty for deferred refresh on next Phase 3 activation."""
        self._leaf_metadata_dirty = True

    def _stale_auto_refresh_imminent(self) -> bool:
        dp = self.active_signal_flow_processor()
        if dp is None or not self._phase_active or self.is_running():
            return False
        graph_dict = self._dp_state().get("signal_flow")
        if not isinstance(graph_dict, dict):
            return False
        opts = self._active_options()
        if self._is_graph_mode_mismatched(graph_dict, opts) and dp.id not in self._failed_auto_fingerprint:
            return (
                self._assignment_counts()[0] > 0
                and dp.id not in self._cancelled_ids
                and not self._is_busy_blocked()
                and self._template_is_available(dp)
            )
        ctx = self._preview_context(opts)
        reasons = self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
        return self._can_auto_refresh(dp, graph_dict, opts, reasons, preview_ctx=ctx)

    def flush_deferred_render(self) -> None:
        """Render any Signal Flow table/graph or leaf metadata deferred while Phase 3 was hidden."""
        if self._state.session is None:
            self._panel_render_dirty = False
            self._leaf_metadata_dirty = False
            return
        if self._panel_render_dirty:
            self._panel_render_dirty = False
            self._leaf_metadata_dirty = False
            self.sync_from_session(
                suppress_auto_refresh=True,
                defer_panel_render=False,
                allow_sync_topology_parse=False,
            )
        elif self._leaf_metadata_dirty:
            self._leaf_metadata_dirty = False
            if not self._stale_auto_refresh_imminent():
                self.refresh_leaf_metadata()

    def _cancel_topology_warm_worker(self, *, wait: bool = False) -> None:
        self._topo_warm_generation += 1
        worker = self._topo_warm_worker
        self._topo_warm_worker = None
        if worker is not None and isValid(worker):
            try:
                worker.snapshot_ready.disconnect()
            except (RuntimeError, TypeError):
                pass
            if worker.isRunning():
                worker.requestInterruption()
                if wait:
                    worker.wait()
                    if worker in self._retired_topo_workers:
                        self._retired_topo_workers.remove(worker)
                    worker.deleteLater()
                else:
                    self._retired_topo_workers.append(worker)
            else:
                worker.deleteLater()

    def dispose(self) -> None:
        self._override_timer.stop()
        self._auto_refresh_timer.stop()
        self._cancel_topology_warm_worker(wait=True)
        for w in list(self._retired_topo_workers):
            if isValid(w) and w.isRunning():
                w.requestInterruption()
                w.wait()
        self._retired_topo_workers.clear()
        for w in self.findChildren(_TopologySnapshotWorker):
            if isValid(w) and w.isRunning():
                w.requestInterruption()
                w.wait()
        self.cancel_preview(wait=True, restore_ui=False)
        for worker in self.findChildren(SignalFlowWorker):
            if isValid(worker) and worker.isRunning():
                _disconnect_worker(worker)
                worker.requestInterruption()
                worker.wait()

    def _clear_shown_graph_cache(self) -> None:
        self._last_shown_graph_key = None
        self._last_shown_graph_ref = None

    def _shown_graph_key(self, dp_id: str, opts: dict[str, Any], staging_on: bool) -> tuple[Any, ...]:
        has_cal = bool(getattr(self._current_topology, "has_calibrated_donor", False))
        return (
            dp_id,
            staging_on,
            opts.get("fader_ceiling_db"),
            opts.get("apply_trim_gain"),
            opts.get("gain_mode"),
            opts.get("trim_plugin"),
            has_cal,
        )

    def clear_workspace(self) -> None:
        self._override_timer.stop()
        self._auto_refresh_timer.stop()
        self._cancel_topology_warm_worker(wait=False)
        self.cancel_preview(wait=False, restore_ui=False)
        self._stale_ids.clear()
        self._cancelled_ids.clear()
        self._failed_auto_fingerprint.clear()
        self._error_dp_id = None
        self._pending_focus_bus = None
        self._current_snapshot = None
        self._current_topology = None
        self._panel_render_dirty = False
        self._leaf_metadata_dirty = False
        self._tier0_collapsed.clear()
        self._clear_shown_graph_cache()
        self._update_tab_chrome(None, {})
        self._panel.show_empty(assigned_count=0, folder_count=0)
        self.signal_flow_updated.emit(None)

    def on_daw_processor_changed(self) -> None:
        self._override_timer.stop()
        self._auto_refresh_timer.stop()
        self._cancel_topology_warm_worker(wait=False)
        self._error_dp_id = None
        self._pending_focus_bus = None
        self._current_snapshot = None
        self._current_topology = None
        self._panel_render_dirty = False
        self._leaf_metadata_dirty = False
        self._clear_shown_graph_cache()
        self.cancel_preview(wait=False, restore_ui=False)

    def active_protools_processor(self) -> ProToolsDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, ProToolsDawProcessor) else None

    def active_dawproject_processor(self) -> DawProjectDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, DawProjectDawProcessor) else None

    def active_reaper_processor(self) -> ReaperDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, ReaperDawProcessor) else None

    def active_logic_processor(self) -> LogicDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, LogicDawProcessor) else None

    def active_studiopro_processor(self) -> StudioProDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, StudioProDawProcessor) else None

    def active_cubase_processor(self) -> CubaseDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, CubaseDawProcessor) else None

    def active_ardour_processor(self) -> ArdourDawProcessor | None:
        dp = self._state.active_daw_processor
        return dp if isinstance(dp, ArdourDawProcessor) else None

    def active_signal_flow_processor(
        self,
    ) -> (
        ProToolsDawProcessor
        | DawProjectDawProcessor
        | ReaperDawProcessor
        | LogicDawProcessor
        | StudioProDawProcessor
        | CubaseDawProcessor
        | ArdourDawProcessor
        | None
    ):
        dp = self._state.active_daw_processor
        return (
            dp
            if isinstance(
                dp,
                (
                    ProToolsDawProcessor,
                    DawProjectDawProcessor,
                    ReaperDawProcessor,
                    LogicDawProcessor,
                    StudioProDawProcessor,
                    CubaseDawProcessor,
                    ArdourDawProcessor,
                ),
            )
            else None
        )

    def active_daw_mode(self) -> str:
        dp = self._state.active_daw_processor
        if isinstance(dp, ProToolsDawProcessor):
            return "protools"
        if isinstance(dp, DawProjectDawProcessor):
            return "dawproject"
        if isinstance(dp, ReaperDawProcessor):
            return "reaper"
        if isinstance(dp, LogicDawProcessor):
            return "logic"
        if isinstance(dp, StudioProDawProcessor):
            return "studiopro"
        if isinstance(dp, CubaseDawProcessor):
            return "cubase"
        if isinstance(dp, ArdourDawProcessor):
            return "ardour"
        return "basic"

    def _default_ardour_options(self) -> dict[str, Any]:
        ar = self.active_ardour_processor()
        return {
            "gain_mode": normalize_ardour_gain_mode(None),
            "insert_track_trim": False,
            "apply_trim_gain": True,
            "stage_bus_faders": True,
            "auto_route_folders": True,
            "remove_empty_folders": True,
            "link_template_vcas": True,
            "fader_ceiling_db": float(ar.fader_ceiling_db) if ar else 6.0,
            "is_blank_project": bool(ar.is_blank_project) if ar else False,
        }

    def _default_cubase_options(self) -> dict[str, Any]:
        cb = self.active_cubase_processor()
        return {
            "gain_mode": normalize_cubase_gain_mode(None),
            "insert_track_trim": False,
            "apply_trim_gain": True,
            "stage_bus_faders": True,
            "auto_route_folders": True,
            "remove_empty_folders": True,
            "link_template_vcas": True,
            "fader_ceiling_db": float(cb.fader_ceiling_db) if cb else 6.0,
            "is_blank_project": bool(cb.is_blank_project) if cb else False,
        }

    def _active_options(self) -> dict[str, Any]:
        mode = self.active_daw_mode()
        if mode == "ardour":
            return self._get_ar_options() if self._get_ar_options is not None else self._default_ardour_options()
        if mode == "cubase":
            return self._get_cb_options() if self._get_cb_options is not None else self._default_cubase_options()
        if mode == "studiopro":
            if self._get_sp_options is not None:
                return self._get_sp_options()
            sp = self.active_studiopro_processor()
            return {
                "gain_mode": normalize_studiopro_gain_mode(None),
                "insert_track_trim": False,
                "trim_plugin": TRIM_PLUGIN_INPUT_FX,
                "apply_trim_gain": True,
                "stage_bus_faders": True,
                "auto_route_folders": True,
                "remove_empty_folders": True,
                "link_template_vcas": True,
                "fader_ceiling_db": float(sp.fader_ceiling_db) if sp else 10.0,
                "is_blank_project": bool(sp.is_blank_project) if sp else False,
            }
        if mode == "logic":
            if self._get_lp_options is not None:
                return self._get_lp_options()
            lp = self.active_logic_processor()
            return {
                "gain_mode": normalize_logic_gain_mode(None),
                "insert_track_trim": False,
                "apply_trim_gain": True,
                "stage_bus_faders": True,
                "pan_law_db": -3.0,
                "hide_unused_stacks": True,
                "fader_ceiling_db": float(lp.fader_ceiling_db) if lp else 6.0,
                "is_blank_project": bool(lp.is_blank_project) if lp else False,
            }
        if mode == "reaper":
            if self._get_rp_options is not None:
                return self._get_rp_options()
            rp = self.active_reaper_processor()
            return {
                "gain_mode": normalize_reaper_gain_mode(None),
                "insert_track_trim": False,
                "trim_plugin": "jsfx_volume",
                "apply_trim_gain": True,
                "stage_bus_faders": True,
                "pan_law_db": 0.0,
                "remove_empty_folders": True,
                "link_template_vcas": True,
                "fader_ceiling_db": float(rp.fader_ceiling_db) if rp else 12.0,
                "is_blank_project": bool(rp.is_blank_project) if rp else False,
            }
        if mode == "dawproject":
            if self._get_dp_options is not None:
                return self._get_dp_options()
            dp = self.active_dawproject_processor()
            return {
                "gain_mode": GAIN_MODE_TRIM_AND_FADER,
                "insert_track_trim": True,
                "trim_plugin": "auto",
                "apply_trim_gain": True,
                "stage_bus_faders": True,
                "pan_law_db": -3.0,
                "remove_unused_buses": True,
                "fader_ceiling_db": float(dp.fader_ceiling_db) if dp else 6.0,
                "is_blank_project": bool(dp.is_blank_project) if dp else False,
            }
        return self._get_pt_options()

    def _sync_panel_daw_context(self) -> dict[str, Any]:
        mode = self.active_daw_mode()
        opts = self._active_options()
        default_ceil = 6.0 if mode in ("dawproject", "logic", "cubase", "ardour") else (10.0 if mode == "studiopro" else 12.0)
        ceil = float(opts.get("fader_ceiling_db", default_ceil))
        topo = self._current_topology
        has_cal = bool(getattr(topo, "has_calibrated_donor", False))
        if mode in ("reaper", "logic", "studiopro", "cubase", "ardour"):
            eff_apply = bool(opts.get("apply_trim_gain", True))
        elif mode == "dawproject":
            eff_apply = bool(opts.get("apply_trim_gain", True)) and has_cal
        else:
            eff_apply = False
        self._panel.set_daw_context(
            mode,
            fader_ceiling_db=ceil,
            apply_trim_gain=eff_apply,
            gain_mode=str(opts.get("gain_mode", "")),
            trim_plugin=str(opts.get("trim_plugin", "")),
        )
        flat = self._state.flat_config()
        baseline_mode = str(
            self._state.session_baseline_preset()
            .get("analysis", {})
            .get("fader_rebalance_mode", FADER_REBALANCE_P95)
        )
        self._panel.set_rebalance_context(
            str(flat.get("fader_rebalance_mode", FADER_REBALANCE_P95)),
            baseline_mode=baseline_mode,
            enabled=self._state.gain_staging_mode == GAIN_STAGING_PRESERVE_MIX,
        )
        return opts

    def _active_template_path(self) -> Path | None:
        dp = self.active_signal_flow_processor()
        if isinstance(dp, ProToolsDawProcessor):
            return None if dp.is_blank_project else dp.resolve_template_ptxt_path()
        if isinstance(dp, DawProjectDawProcessor):
            if dp.is_blank_project:
                return None
            raw = (dp.template_path or "").strip()
            return Path(raw) if raw else None
        if isinstance(dp, (ReaperDawProcessor, LogicDawProcessor, StudioProDawProcessor, CubaseDawProcessor, ArdourDawProcessor)):
            if dp.is_blank_project:
                return None
            raw = (dp.template_path or "").strip()
            return Path(raw) if raw else None
        return None

    def _current_template_name(self) -> str:
        topo = self._current_topology
        if topo is not None and topo.template_path:
            return Path(topo.template_path).name
        tpl_path = self._active_template_path()
        return tpl_path.name if tpl_path is not None else ""

    @staticmethod
    def _cleanup_and_auto_route_flags(mode: str, opts: dict[str, Any]) -> tuple[bool, bool]:
        if mode == "protools":
            return bool(opts.get("remove_unused_aux_tracks", True)), bool(opts.get("auto_route", True))
        if mode == "dawproject":
            return bool(opts.get("remove_unused_buses", True)), True
        if mode == "logic":
            return bool(opts.get("hide_unused_stacks", True)), True
        if mode in ("studiopro", "cubase", "ardour"):
            return bool(opts.get("remove_empty_folders", True)), bool(opts.get("auto_route_folders", True))
        return bool(opts.get("remove_empty_folders", True)), True

    def _start_topology_prewarm(
        self,
        mode: str,
        dp: Any,
        tpl_path: Path,
        trim_plugin: str,
    ) -> None:
        identity = getattr(dp, "template_identity", None)
        existing = self._topo_warm_worker
        if (
            existing is not None
            and isValid(existing)
            and existing.isRunning()
            and existing._template_identity == identity
        ):
            return
        self._cancel_topology_warm_worker(wait=False)
        worker = _TopologySnapshotWorker(
            self._topo_warm_generation, mode, tpl_path, identity, trim_plugin=trim_plugin, parent=self,
        )
        worker.snapshot_ready.connect(self._on_topology_warm_completed)
        worker.finished.connect(self._on_topology_warm_finished)
        self._topo_warm_worker = worker
        worker.start(QThread.Priority.LowPriority)

    @Slot()
    def _on_topology_warm_finished(self) -> None:
        sender = self.sender()
        if not isinstance(sender, _TopologySnapshotWorker):
            return
        if self._topo_warm_worker is sender:
            self._topo_warm_worker = None
        if sender in self._retired_topo_workers:
            self._retired_topo_workers.remove(sender)
        if isValid(sender):
            sender.deleteLater()

    @Slot(int, object)
    def _on_topology_warm_completed(self, generation: int, template_identity: Any) -> None:
        if generation != self._topo_warm_generation:
            return
        dp = self.active_signal_flow_processor()
        if dp is None or getattr(dp, "template_identity", None) != template_identity:
            return
        if self.on_template_snapshot_warmed():
            self.topology_warmed.emit()

    def on_template_snapshot_warmed(self) -> bool:
        """Hydrate live topology from a newly warmed shared snapshot cache without disk parsing."""
        dp = self.active_signal_flow_processor()
        if dp is None or self._state.session is None:
            return False
        if self._current_topology is not None and self._current_snapshot is not None:
            return False
        topo = self.recompute_topology_plan(reload_snapshot=True, allow_sync_parse=False)
        if topo is not None and self._phase_active:
            self._sync_panel_daw_context()
        return topo is not None

    @staticmethod
    def _has_cached_audit_snapshot(mode: str, tpl_path: Path, dp_trim: str) -> bool:
        if mode == "logic":
            sig_l = logic_bundle_stat_signature(tpl_path)
            return sig_l is not None and has_cached_template_snapshot("logic", (False, sig_l))
        sig_f = file_stat_signature(tpl_path)
        if sig_f is None:
            return False
        if mode == "dawproject":
            from sessionpreplib.daw_processors.dawproject_signal_flow import normalize_dawproject_trim_plugin

            return has_cached_template_snapshot("dawproject", (sig_f, normalize_dawproject_trim_plugin(dp_trim)))
        return has_cached_template_snapshot(mode, sig_f)

    def _load_nonblocking_template_snapshot(
        self,
        mode: str,
        dp: Any,
        tpl_path: Path,
        dp_trim: str,
    ) -> tuple[bool, DawTemplateSnapshot | None]:
        """Return ``(handled, snapshot)`` without parsing heavy uncached files on the GUI thread."""
        cached = get_cached_daw_template_snapshot(
            mode, tpl_path, is_blank_project=False, trim_plugin=dp_trim,
        )
        if cached is not None:
            return True, cached
        payload_size = template_payload_size_bytes(mode, str(tpl_path))
        if payload_size is not None and payload_size < ASYNC_AUDIT_SIZE_THRESHOLD_BYTES:
            return False, None
        if mode == "protools" or self._has_cached_audit_snapshot(mode, tpl_path, dp_trim):
            self._start_topology_prewarm(mode, dp, tpl_path, dp_trim)
        return True, None

    def _load_active_snapshot(
        self,
        *,
        opts: dict[str, Any] | None = None,
        allow_sync_parse: bool = True,
    ) -> DawTemplateSnapshot | None:
        dp = self.active_signal_flow_processor()
        if dp is None:
            return None
        mode = self.active_daw_mode()
        is_blank = bool(getattr(dp, "is_blank_project", False))
        session = self._state.session
        folders = list((session.daw_state.get(dp.id) or {}).get("folders") or ()) if session is not None else []
        if mode == "dawproject":
            raw_trim = opts.get("trim_plugin") if opts is not None else self._state.flat_config().get("dawproject_trim_plugin")
            dp_trim = str(raw_trim or "auto")
        else:
            dp_trim = "auto"
        if is_blank:
            if session is None:
                return None
            return load_daw_template_snapshot(
                mode, None, is_blank_project=True, folders=folders, trim_plugin=dp_trim,
            )
        tpl_path = self._active_template_path()
        if tpl_path is None:
            return None
        exists = tpl_path.is_dir() if mode == "logic" else tpl_path.is_file()
        if not exists:
            return None
        if not allow_sync_parse:
            handled, cached = self._load_nonblocking_template_snapshot(mode, dp, tpl_path, dp_trim)
            if handled:
                return cached
        try:
            return load_daw_template_snapshot(
                mode, tpl_path, is_blank_project=False, trim_plugin=dp_trim,
            )
        except Exception as exc:
            log.warning("Offline template topology parse failed for %s: %s", tpl_path, exc)
            return None

    def recompute_topology_plan(
        self,
        *,
        reload_snapshot: bool = False,
        opts: dict[str, Any] | None = None,
        allow_sync_parse: bool = True,
    ) -> DawTemplateTopology | None:
        """Evaluate ``DawTemplateTopology`` from the cached snapshot and live assignments (< 1 ms)."""
        dp = self.active_signal_flow_processor()
        if dp is None:
            self._current_snapshot = None
            self._current_topology = None
            self.topology_updated.emit(None)
            return None
        is_blank = bool(getattr(dp, "is_blank_project", False))
        if not reload_snapshot and self._current_snapshot is None:
            if isinstance(self._current_topology, DawTemplateTopology):
                self._current_snapshot = self._current_topology.snapshot
            elif self._current_topology is not None and not is_blank:
                return self._current_topology
        if reload_snapshot or self._current_snapshot is None or is_blank:
            self._current_snapshot = self._load_active_snapshot(
                opts=opts, allow_sync_parse=allow_sync_parse,
            )
        snap = self._current_snapshot
        if snap is None:
            if reload_snapshot or self._current_topology is None or isinstance(self._current_topology, DawTemplateTopology):
                self._current_topology = None
                self.topology_updated.emit(None)
            return self._current_topology
        session = self._state.session
        dp_state = (session.daw_state.get(dp.id) or {}) if session is not None else {}
        assignments = dp_state.get("assignments") or {}
        folders = dp_state.get("folders") or ()
        folder_name_by_id = {str(f.get("id", "")): str(f.get("name", "")) for f in folders if isinstance(f, dict)}
        mode = self.active_daw_mode()
        eff_opts = opts if opts is not None else self._active_options()
        cleanup_on, auto_route_on = self._cleanup_and_auto_route_flags(mode, eff_opts)
        link_vcas_on = bool(eff_opts.get("link_template_vcas", True)) if mode in ("protools", "reaper", "studiopro", "cubase", "ardour") else True
        self._current_topology = evaluate_template_topology(
            snap,
            assignments,
            cleanup_enabled=cleanup_on,
            auto_route_enabled=auto_route_on,
            link_template_vcas=link_vcas_on,
            folder_name_by_id=folder_name_by_id,
        )
        self.topology_updated.emit(self._current_topology)
        return self._current_topology

    def refresh_template_topology(self) -> DawTemplateTopology | None:
        """Load/refresh cached ``DawTemplateSnapshot`` for any of the 6 DAWs and evaluate live topology."""
        return self.recompute_topology_plan(
            reload_snapshot=True, allow_sync_parse=self._allow_sync_topology_parse,
        )

    def _dp_state(self) -> dict[str, Any]:
        session = self._state.session
        dp = self.active_signal_flow_processor()
        if session is None or dp is None:
            return {}
        return session.daw_state.setdefault(dp.id, {})

    def _assignment_counts(self) -> tuple[int, int]:
        assignments = self._dp_state().get("assignments") or {}
        if not assignments:
            return 0, 0
        return len(assignments), len(set(assignments.values()))

    def _current_template_signature(self) -> str:
        dp = self.active_signal_flow_processor()
        if dp is None or bool(getattr(dp, "is_blank_project", False)):
            return ""
        tpl_path = self._active_template_path()
        if tpl_path is None:
            return ""
        sig = (
            logic_bundle_stat_signature(tpl_path)
            if isinstance(dp, LogicDawProcessor)
            else file_stat_signature(tpl_path)
        )
        return hash_canonical_json(sig) if sig is not None else ""

    @staticmethod
    def _manifest_display_map(session: SessionContext | None) -> dict[str, str]:
        if session is None:
            return {}
        out: dict[str, str] = {}
        topo = getattr(session, "topology", None)
        srcs_by_out: dict[str, list[str]] = {}
        for te in (getattr(topo, "entries", None) or ()):
            if te.sources:
                srcs_by_out[str(te.output_filename)] = [str(s.input_filename) for s in te.sources]
        for entry in session.transfer_manifest:
            disp = (entry.daw_track_name or "").strip() or entry.output_filename
            out[entry.output_filename] = disp
            for src_fn in srcs_by_out.get(entry.output_filename, ()):
                out.setdefault(src_fn, disp)
        return out

    def _stamp_phase2_provenance(
        self,
        ctx: dict[str, Any],
        flat: dict[str, Any],
        gs_mode: str,
    ) -> None:
        session = self._state.session
        gs = session.gain_staging.get("bimodal_normalize") if session is not None else None
        is_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
        default_mode = str(flat.get("fader_rebalance_mode", FADER_REBALANCE_P95))
        if gs is None or not is_preserve:
            ctx["phase2_rebalance_shift_db"] = 0.0
            ctx["phase2_anchor_offset_db"] = 0.0
            ctx["phase2_rebalance_mode"] = default_mode
            ctx["phase2_driver_tracks"] = []
            ctx["phase2_outlier_tracks"] = []
            ctx["phase2_relaxed_outlier_tracks"] = []
            ctx["phase2_anchor_track"] = ""
            ctx["phase2_rebalance_unit_count"] = 0
            return
        disp_map = self._manifest_display_map(session)
        rebal_shift = float(gs.fader_rebalance_shift)
        anchor_off = -float(gs.anchor_offset)
        ctx["phase2_rebalance_shift_db"] = 0.0 if abs(rebal_shift) < 1e-9 else round(rebal_shift, 2)
        ctx["phase2_anchor_offset_db"] = 0.0 if abs(anchor_off) < 1e-9 else round(anchor_off, 2)
        ctx["phase2_rebalance_mode"] = gs.rebalance_mode or default_mode
        ctx["phase2_driver_tracks"] = list(dict.fromkeys(disp_map.get(fn, fn) for fn in gs.rebalance_driver_tracks))
        ctx["phase2_outlier_tracks"] = list(dict.fromkeys(disp_map.get(fn, fn) for fn in gs.rebalance_outlier_tracks))
        ctx["phase2_relaxed_outlier_tracks"] = list(dict.fromkeys(disp_map.get(fn, fn) for fn in gs.relaxed_outlier_tracks))
        anc = gs.anchor_track or ""
        ctx["phase2_anchor_track"] = disp_map.get(anc, anc) if anc else ""
        ctx["phase2_target_max_fader_db"] = round(float(gs.target_max_fader_db), 2)
        ctx["phase2_outlier_fader_cap_db"] = round(float(gs.outlier_fader_cap_db), 2)
        ctx["phase2_rebalance_unit_count"] = int(gs.rebalance_unit_count)

    def _preview_context(self, opts: dict[str, Any]) -> dict[str, Any]:
        mode = self.active_daw_mode()
        cleanup_on, auto_route_on = self._cleanup_and_auto_route_flags(mode, opts)
        flat = self._state.flat_config()
        dp_state = self._dp_state()
        assignments = dp_state.get("assignments") or {}
        folders = dp_state.get("folders") or ()
        overrides = dp_state.get("bus_fader_overrides") or {}
        stage_buses = bool(opts.get("stage_bus_faders", True))
        gs_mode = str(opts.get("gain_staging_mode", self._state.gain_staging_mode))
        eff_hashes, src_hashes = build_tracks_fingerprints(self._state.session, assignments)
        ctx: dict[str, Any] = {
            "daw_mode": mode,
            "gain_staging_mode": gs_mode,
            "track_gain_method": str(opts.get("track_gain_method", "")),
            "gain_mode": str(opts.get("gain_mode", "")),
            "trim_plugin": str(opts.get("trim_plugin", "")),
            "stage_bus_faders": stage_buses,
            "apply_trim_gain": bool(opts.get("apply_trim_gain", True)),
            "fader_ceiling_db": round(float(opts.get("fader_ceiling_db", 0.0)), 2),
            "auto_route": auto_route_on,
            "cleanup_enabled": cleanup_on,
            "is_blank_project": bool(opts.get("is_blank_project", False)),
            "target_peak": round(float(flat.get("target_peak", -6.0)), 2),
            "target_rms": round(float(flat.get("target_rms", -18.0)), 2),
            "max_gain_db": round(float(flat.get("max_gain_db", 24.0)), 2),
            "fader_headroom_mode": str(flat.get("fader_headroom_mode", "auto_balanced")),
            "fader_headroom_db": round(float(flat.get("fader_headroom_db", 8.0)), 2),
            "fader_post_headroom_enabled": bool(flat.get("fader_post_headroom_enabled", True)),
            "fader_post_max_peak_db": round(float(flat.get("fader_post_max_peak_db", -1.0)), 2),
            "fader_rebalance_mode": str(flat.get("fader_rebalance_mode", FADER_REBALANCE_P95)),
            "fader_outlier_headroom_db": round(float(flat.get("fader_outlier_headroom_db", 2.0)), 2),
            "fader_rebalance_outlier_relax": bool(flat.get("fader_rebalance_outlier_relax", True)),
            "fader_strict_bus_relaxation": bool(flat.get("fader_strict_bus_relaxation", False)),
            "_rebalance_solver_mode": str(flat.get("_rebalance_solver_mode", "v13")),
            "anchor": str(flat.get("anchor") or ""),
            "phase3_specs_fingerprint": hash_canonical_json({
                "strict_phase_groups": list(getattr(self._state.session, "strict_phase_groups", ()) or ()),
                "dry_null_config": getattr(self._state.session, "dry_null_config", None),
                "stem_print_taps": list(getattr(self._state.session, "stem_print_taps", ()) or ()),
            }),
            "dbfs_convention": str(flat.get("dbfs_convention", "aes17")),
            "window": int(flat.get("window", 400)),
            "stereo_mode": str(flat.get("stereo_mode", "sum_avg")),
            "gate_relative_db": round(float(flat.get("gate_relative_db", 40.0)), 2),
            "rms_anchor": str(flat.get("rms_anchor", "percentile")),
            "rms_percentile": round(float(flat.get("rms_percentile", 95.0)), 2),
            "routing_fingerprint": build_routing_fingerprint(assignments, folders),
            "tracks_fingerprint": eff_hashes,
            "tracks_source_hashes": src_hashes,
            "overrides_fingerprint": build_overrides_fingerprint(overrides, stage_bus_faders=stage_buses),
            "bus_outlier_overrides_fingerprint": hash_canonical_json(
                sorted((str(k).lower(), bool(v)) for k, v in (dp_state.get("bus_outlier_overrides") or {}).items() if isinstance(v, bool))
            ) if stage_buses else hash_canonical_json([]),
            "template_signature": self._current_template_signature(),
        }
        self._stamp_phase2_provenance(ctx, flat, gs_mode)
        if "pan_law_db" in opts and opts["pan_law_db"] is not None:
            ctx["pan_law_db"] = round(float(opts["pan_law_db"]), 2)
        if mode == "protools":
            ctx["auto_group_folders"] = bool(opts.get("auto_group_folders", True))
            ctx["link_template_vcas"] = bool(opts.get("link_template_vcas", True))
            ctx["group_type"] = str(opts.get("group_type", "Mix/Edit"))
        elif mode in ("reaper", "studiopro", "cubase", "ardour"):
            ctx["link_template_vcas"] = bool(opts.get("link_template_vcas", True))
        return ctx

    def current_preview_context(self) -> dict[str, Any]:
        """Return a snapshot of the active DAW's Signal Flow preview context for stamping workers."""
        return self._preview_context(self._active_options())

    def _mode_mismatch_reason(self, graph_dict: dict[str, Any], opts: dict[str, Any]) -> str | None:
        return signal_flow_mode_mismatch_reason(
            graph_dict,
            gain_staging_mode=str(opts.get("gain_staging_mode", self._state.gain_staging_mode)),
            gain_mode=str(opts.get("gain_mode", "")),
            stage_bus_faders=bool(opts.get("stage_bus_faders", True)),
        )

    def _is_graph_mode_mismatched(self, graph_dict: dict[str, Any], opts: dict[str, Any]) -> bool:
        return self._mode_mismatch_reason(graph_dict, opts) is not None

    def _graph_context_reasons(
        self,
        graph_dict: dict[str, Any],
        opts: dict[str, Any],
        *,
        preview_ctx: dict[str, Any] | None = None,
    ) -> list[str]:
        ctx = self._preview_context(opts) if preview_ctx is None else preview_ctx
        return signal_flow_staleness_reasons(graph_dict, ctx)

    def _is_graph_context_stale(self, graph_dict: dict[str, Any], opts: dict[str, Any]) -> bool:
        return bool(self._graph_context_reasons(graph_dict, opts))

    def active_graph_stale_reasons(
        self,
        graph_dict: dict[str, Any] | None = None,
        *,
        opts: dict[str, Any] | None = None,
        preview_ctx: dict[str, Any] | None = None,
    ) -> list[str]:
        """Return ordered stale reason keys for the active DAW's cached Signal Flow graph."""
        dp = self.active_signal_flow_processor()
        if dp is None:
            return []
        active_graph = self._dp_state().get("signal_flow")
        graph = active_graph if graph_dict is None else graph_dict
        if not isinstance(graph, dict):
            return []
        eff_opts = self._active_options() if opts is None else opts
        reasons = self._graph_context_reasons(graph, eff_opts, preview_ctx=preview_ctx)
        if graph is active_graph:
            manual = self._stale_ids.get(dp.id)
            if manual:
                has_fp = graph_has_full_fingerprints(graph)
                for key in sorted(manual):
                    if key == "external":
                        if not any(r != "overrides" for r in reasons):
                            reasons.append(key)
                    elif not has_fp and key not in reasons:
                        reasons.append(key)
        return reasons

    def is_active_graph_stale(self) -> bool:
        """Return True when the active DAW's cached Signal Flow graph is stale or context-mismatched."""
        return bool(self.active_graph_stale_reasons())

    def active_graph_mode_mismatch_reason(self) -> str | None:
        """Return ``'gain_staging_mode'``, ``'gain_mode'``, or ``None`` for the active DAW's cached graph."""
        dp = self.active_signal_flow_processor()
        if dp is None:
            return None
        graph_dict = self._dp_state().get("signal_flow")
        if not isinstance(graph_dict, dict):
            return None
        return self._mode_mismatch_reason(graph_dict, self._active_options())

    def is_active_graph_mode_mismatched(self) -> bool:
        """Return True when the active DAW's cached Signal Flow graph came from another gain setting."""
        return self.active_graph_mode_mismatch_reason() is not None

    def _is_busy_blocked(self) -> bool:
        return bool(self._is_busy_blocker is not None and self._is_busy_blocker())

    def _template_is_available(self, dp: Any) -> bool:
        if bool(getattr(dp, "is_blank_project", False)):
            return True
        tpl_path = self._active_template_path()
        if tpl_path is None:
            return False
        return tpl_path.is_dir() if isinstance(dp, LogicDawProcessor) else tpl_path.is_file()

    def _context_hash(
        self,
        opts: dict[str, Any],
        *,
        preview_ctx: dict[str, Any] | None = None,
    ) -> str:
        ctx = self._preview_context(opts) if preview_ctx is None else preview_ctx
        return hash_canonical_json(ctx)

    def _running_context_matches(
        self,
        dp: Any,
        opts: dict[str, Any],
        *,
        preview_ctx: dict[str, Any] | None = None,
    ) -> bool:
        worker = self._worker
        if not self.is_running() or worker is None or worker.processor_id != dp.id:
            return False
        if worker.session_ref is not self._state.session or worker.preview_context is None:
            return False
        return hash_canonical_json(worker.preview_context) == self._context_hash(opts, preview_ctx=preview_ctx)

    def _can_auto_refresh(
        self,
        dp: Any,
        graph_dict: Any,
        opts: dict[str, Any],
        reasons: Sequence[str],
        *,
        preview_ctx: dict[str, Any] | None = None,
    ) -> bool:
        if not self._phase_active or not isinstance(graph_dict, dict) or not reasons:
            return False
        if self._assignment_counts()[0] <= 0 or dp.id in self._cancelled_ids:
            return False
        if self._is_busy_blocked() or not self._template_is_available(dp):
            return False
        return self._failed_auto_fingerprint.get(dp.id) != self._context_hash(opts, preview_ctx=preview_ctx)

    def _is_showing_same_failed_context(
        self,
        dp: Any,
        opts: dict[str, Any],
        *,
        preview_ctx: dict[str, Any] | None = None,
    ) -> bool:
        return (
            self._error_dp_id == dp.id
            and self._panel.stack.currentIndex() == _STACK_ERROR
            and self._failed_auto_fingerprint.get(dp.id) == self._context_hash(opts, preview_ctx=preview_ctx)
        )

    def _tier0_state_key(self, dp_id: str) -> tuple[int, str] | None:
        session = self._state.session
        if session is None or not dp_id:
            return None
        return (id(session), dp_id)

    @Slot(bool)
    def _on_tier0_collapsed_changed(self, collapsed: bool) -> None:
        dp = self.active_signal_flow_processor()
        if dp is None:
            return
        key = self._tier0_state_key(dp.id)
        if key is not None:
            self._tier0_collapsed[key] = bool(collapsed)

    def _show_panel_graph(
        self,
        dp_id: str,
        graph_dict: dict[str, Any],
        opts: dict[str, Any],
        *,
        staging_enabled: bool,
        focus_bus: str | None = None,
    ) -> None:
        leaf_meta, unassigned = build_leaf_track_metadata(
            self._state.session, dp_id, opts, self._get_strip_text,
        )
        key = self._tier0_state_key(dp_id)
        collapsed = self._tier0_collapsed.get(key, False) if key is not None else False
        self._panel.show_graph(
            graph_dict,
            staging_enabled=staging_enabled,
            focus_bus=focus_bus,
            leaf_meta=leaf_meta,
            unassigned_leaves=unassigned,
            tier0_collapsed=collapsed,
        )

    def refresh_leaf_metadata(self) -> None:
        """Refresh TIER 0 / Graph leaf annotations and cached Phase 2 provenance in place."""
        dp = self.active_signal_flow_processor()
        if dp is None or self._state.session is None:
            return
        if not self._phase_active:
            self._leaf_metadata_dirty = True
            return
        if self._panel.stack.currentIndex() != _STACK_CONTENT:
            return
        opts = self._active_options()
        provenance_changed = False
        graph_dict = self._dp_state().get("signal_flow")
        if isinstance(graph_dict, dict):
            ctx = graph_dict.get("preview_context")
            if isinstance(ctx, dict):
                before = (
                    ctx.get("phase2_rebalance_shift_db"),
                    ctx.get("phase2_rebalance_mode"),
                    tuple(ctx.get("phase2_driver_tracks") or ()),
                    tuple(ctx.get("phase2_outlier_tracks") or ()),
                    tuple(ctx.get("phase2_relaxed_outlier_tracks") or ()),
                )
                flat = self._state.flat_config()
                gs_mode = str(opts.get("gain_staging_mode", self._state.session.effective_gain_staging_mode()))
                self._stamp_phase2_provenance(ctx, flat, gs_mode)
                after = (
                    ctx.get("phase2_rebalance_shift_db"),
                    ctx.get("phase2_rebalance_mode"),
                    tuple(ctx.get("phase2_driver_tracks") or ()),
                    tuple(ctx.get("phase2_outlier_tracks") or ()),
                    tuple(ctx.get("phase2_relaxed_outlier_tracks") or ()),
                )
                provenance_changed = after != before
        leaf_meta, unassigned = build_leaf_track_metadata(
            self._state.session, dp.id, opts, self._get_strip_text,
        )
        self._panel.update_leaf_metadata(leaf_meta, unassigned, force_render=provenance_changed)

    def _ensure_graph_displayed(
        self,
        dp_id: str,
        graph_dict: dict[str, Any],
        opts: dict[str, Any],
        *,
        skip_metadata_rerender: bool = False,
        keep_stale_rendered: bool = False,
    ) -> None:
        staging_on = bool(opts.get("stage_bus_faders", True))
        if (
            keep_stale_rendered
            and self._panel.stack.currentIndex() == _STACK_CONTENT
            and self._last_shown_graph_ref is graph_dict
            and self._panel._last_graph is graph_dict
        ):
            return
        shown_key = self._shown_graph_key(dp_id, opts, staging_on)
        if (
            self._panel.stack.currentIndex() != _STACK_CONTENT
            or self._last_shown_graph_ref is not graph_dict
            or shown_key != self._last_shown_graph_key
        ):
            self._error_dp_id = None
            self._show_panel_graph(dp_id, graph_dict, opts, staging_enabled=staging_on)
            self._last_shown_graph_ref = graph_dict
            self._last_shown_graph_key = shown_key
        elif not skip_metadata_rerender:
            leaf_meta, unassigned = build_leaf_track_metadata(
                self._state.session, dp_id, opts, self._get_strip_text,
            )
            self._panel.update_leaf_metadata(leaf_meta, unassigned)

    def _enter_updating_chrome(
        self,
        dp_id: str,
        graph_dict: dict[str, Any],
        opts: dict[str, Any],
        reasons: Sequence[str],
        *,
        lock_editors: bool,
        emit_update: bool,
    ) -> None:
        self._ensure_graph_displayed(
            dp_id, graph_dict, opts, skip_metadata_rerender=True, keep_stale_rendered=True,
        )
        self._panel.set_updating(True, reasons=reasons, lock_editors=lock_editors)
        staging_on = bool(opts.get("stage_bus_faders", True))
        overrides = (self._dp_state().get("bus_fader_overrides") or {}) if staging_on else {}
        self._update_tab_chrome(
            graph_dict, overrides, staging_enabled=staging_on, stale_reasons=reasons, updating=True,
        )
        if emit_update:
            self.signal_flow_updated.emit(graph_dict)

    def _cancel_pending_start(self) -> None:
        self._deferred_start_timer.stop()
        pending = self._pending_start_worker
        self._pending_start_worker = None
        if pending is not None and isValid(pending):
            _disconnect_worker(pending)
            if pending is self._worker:
                self._worker = None
            pending.deleteLater()

    def _stop_running_worker_only(self) -> None:
        self._cancel_pending_start()
        worker = self._worker
        self._worker = None
        if worker is not None and isValid(worker):
            _disconnect_worker(worker)
            if worker.isRunning():
                worker.requestInterruption()

    def _schedule_auto_refresh(
        self,
        dp: Any,
        graph_dict: dict[str, Any],
        opts: dict[str, Any],
        reasons: Sequence[str],
        *,
        immediate: bool,
        preview_ctx: dict[str, Any] | None = None,
        defer_start: bool = False,
    ) -> None:
        self._override_timer.stop()
        self._stop_running_worker_only()
        if immediate:
            self._auto_refresh_timer.stop()
            session = self._state.session
            if session is not None:
                self._start_preview_worker(
                    dp,
                    session,
                    opts,
                    in_place=True,
                    lock_editors=True,
                    reasons=reasons,
                    preview_ctx=preview_ctx,
                    defer_start=defer_start,
                )
                self.signal_flow_updated.emit(graph_dict)
                return
        self._enter_updating_chrome(
            dp.id, graph_dict, opts, reasons, lock_editors=True, emit_update=True,
        )
        self._auto_refresh_timer.start()

    @Slot()
    def _flush_auto_refresh(self) -> None:
        dp = self.active_signal_flow_processor()
        session = self._state.session
        if dp is None or session is None:
            return
        graph_dict = self._dp_state().get("signal_flow")
        if not isinstance(graph_dict, dict):
            return
        opts = self._sync_panel_daw_context()
        ctx = self._preview_context(opts)
        reasons = self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
        if not reasons or not self._can_auto_refresh(dp, graph_dict, opts, reasons, preview_ctx=ctx):
            self._panel.set_updating(False)
            self._apply_stale_chrome(graph_dict, opts, emit_update=True, preview_ctx=ctx)
            return
        self._start_preview_worker(
            dp, session, opts, in_place=True, lock_editors=True, reasons=reasons, preview_ctx=ctx,
        )

    def flush_pending_auto_refresh(self, *, defer_start: bool = False) -> None:
        """Immediately refresh an eligible stale graph when entering Phase 3 or the Signal Flow tab."""
        dp = self.active_signal_flow_processor()
        if dp is None or self.is_running():
            return
        graph_dict = self._dp_state().get("signal_flow")
        if not isinstance(graph_dict, dict):
            return
        opts = self._sync_panel_daw_context()
        ctx = self._preview_context(opts)
        reasons = self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
        if self._can_auto_refresh(dp, graph_dict, opts, reasons, preview_ctx=ctx):
            self._schedule_auto_refresh(
                dp, graph_dict, opts, reasons, immediate=True, preview_ctx=ctx, defer_start=defer_start,
            )

    def _apply_stale_chrome(
        self,
        graph_dict: dict[str, Any],
        opts: dict[str, Any],
        *,
        emit_update: bool = True,
        preview_ctx: dict[str, Any] | None = None,
    ) -> list[str]:
        staging_on = bool(opts.get("stage_bus_faders", True))
        overrides = (self._dp_state().get("bus_fader_overrides") or {}) if staging_on else {}
        reasons = self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=preview_ctx)
        self._panel.set_stale(bool(reasons), reasons=reasons, has_overrides=bool(overrides))
        self._update_tab_chrome(
            graph_dict, overrides, staging_enabled=staging_on, stale_reasons=reasons,
        )
        if emit_update:
            self.signal_flow_updated.emit(graph_dict)
        return reasons

    def mark_legacy_stale(self, processor_id: str, reason: str) -> None:
        """Record an explicit stale *reason* for a legacy graph missing modern fingerprints."""
        self._stale_ids.setdefault(processor_id, set()).add(reason)

    def recheck_staleness(self, *, defer_start: bool = False) -> None:
        """Re-evaluate fingerprint staleness and trigger immediate auto-refresh if Phase 3 is active."""
        dp = self.active_signal_flow_processor()
        if dp is None or self.is_running():
            return
        graph_dict = self._dp_state().get("signal_flow")
        if not isinstance(graph_dict, dict):
            return
        opts = self._sync_panel_daw_context()
        ctx = self._preview_context(opts)
        reasons = self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
        if self._can_auto_refresh(dp, graph_dict, opts, reasons, preview_ctx=ctx):
            self._schedule_auto_refresh(
                dp, graph_dict, opts, reasons, immediate=True, preview_ctx=ctx, defer_start=defer_start,
            )
            return
        self._auto_refresh_timer.stop()
        self._panel.set_updating(False)
        if reasons and self._is_showing_same_failed_context(dp, opts, preview_ctx=ctx):
            self._update_tab_chrome(None, {}, error_state=True)
            self.signal_flow_updated.emit(graph_dict)
            return
        if not reasons:
            self._failed_auto_fingerprint.pop(dp.id, None)
            if self._panel.stack.currentIndex() != _STACK_CONTENT:
                self.sync_from_session(suppress_auto_refresh=True)
                return
        self._apply_stale_chrome(graph_dict, opts, emit_update=True, preview_ctx=ctx)

    def _stamp_all_daws_stale(self, reason: str | None) -> None:
        if self._state.session is None:
            return
        for dp_id, state in self._state.session.daw_state.items():
            if not isinstance(state, dict):
                continue
            sf = state.get("signal_flow")
            if not isinstance(sf, dict):
                continue
            if reason is None or not graph_has_full_fingerprints(sf):
                self._stale_ids.setdefault(dp_id, set()).add(reason or "external")

    def mark_stale(self, *, all_daws: bool = False, reason: str | None = None) -> None:
        if all_daws:
            self._stamp_all_daws_stale(reason)
        dp = self.active_signal_flow_processor()
        if dp is None:
            return
        opts = self._sync_panel_daw_context()
        dp_state = self._dp_state()
        cur_graph = dp_state.get("signal_flow")
        ctx = self._preview_context(opts) if isinstance(cur_graph, dict) else None
        if (
            reason is not None
            and isinstance(cur_graph, dict)
            and graph_has_full_fingerprints(cur_graph)
            and self._running_context_matches(dp, opts, preview_ctx=ctx)
        ):
            return
        self._override_timer.stop()
        self._auto_refresh_timer.stop()
        was_running = self.is_running()
        if was_running:
            self._stop_running_worker_only()
        assigned, folders = self._assignment_counts()
        if assigned == 0:
            dp_state.pop("signal_flow", None)
            self._stale_ids.pop(dp.id, None)
            self._cancelled_ids.discard(dp.id)
            self._failed_auto_fingerprint.pop(dp.id, None)
            if self._error_dp_id == dp.id:
                self._error_dp_id = None
            self._clear_shown_graph_cache()
            self._panel.show_empty(assigned_count=0, folder_count=0)
            self._update_tab_chrome(None, {})
            self.signal_flow_updated.emit(None)
            return
        graph_dict = dp_state.get("signal_flow")
        if isinstance(graph_dict, dict):
            if reason is None:
                if not self._graph_context_reasons(graph_dict, opts, preview_ctx=ctx):
                    self._stale_ids.setdefault(dp.id, set()).add("external")
            elif not graph_has_full_fingerprints(graph_dict):
                self._stale_ids.setdefault(dp.id, set()).add(reason)
            reasons = self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
            if self._can_auto_refresh(dp, graph_dict, opts, reasons, preview_ctx=ctx):
                self._schedule_auto_refresh(dp, graph_dict, opts, reasons, immediate=False, preview_ctx=ctx)
                return
            self._panel.set_updating(False)
            if reasons and self._is_showing_same_failed_context(dp, opts, preview_ctx=ctx):
                self._update_tab_chrome(None, {}, error_state=True)
                self.signal_flow_updated.emit(graph_dict)
                return
            if not reasons:
                self._failed_auto_fingerprint.pop(dp.id, None)
            if was_running or self._panel.stack.currentIndex() != _STACK_CONTENT:
                self.sync_from_session(suppress_auto_refresh=True)
            else:
                self._apply_stale_chrome(graph_dict, opts, emit_update=True, preview_ctx=ctx)
        else:
            self._cancelled_ids.discard(dp.id)
            self._failed_auto_fingerprint.pop(dp.id, None)
            if self._error_dp_id == dp.id:
                self._error_dp_id = None
            self._clear_shown_graph_cache()
            if was_running and self._phase_active and not self._is_busy_blocked() and self._template_is_available(dp):
                self.compute_preview(user_initiated=False)
                return
            self._panel.show_empty(
                assigned_count=assigned, folder_count=folders, template_name=self._current_template_name(),
            )
            self._update_tab_chrome(None, {}, staging_enabled=bool(opts.get("stage_bus_faders", True)))

    def sync_from_session(
        self,
        *,
        suppress_auto_refresh: bool = False,
        defer_panel_render: bool = False,
        allow_sync_topology_parse: bool = True,
        defer_start: bool = False,
    ) -> None:
        dp = self.active_signal_flow_processor()
        if dp is None:
            self._clear_shown_graph_cache()
            self._update_tab_chrome(None, {})
            return
        if self._state.session is not None:
            prev_allow = self._allow_sync_topology_parse
            self._allow_sync_topology_parse = allow_sync_topology_parse
            try:
                self.refresh_template_topology()
            finally:
                self._allow_sync_topology_parse = prev_allow
        else:
            self._current_topology = None
        dp_state = self._dp_state()
        graph_dict = dp_state.get("signal_flow")
        overrides = dp_state.get("bus_fader_overrides") or {}
        opts = self._sync_panel_daw_context()
        staging_on = bool(opts.get("stage_bus_faders", True))
        if defer_panel_render and not self._phase_active:
            self._sync_deferred_chrome(dp, graph_dict, overrides, opts, staging_on)
            return
        self._panel_render_dirty = False
        self._leaf_metadata_dirty = False
        self._sync_rendered_panel(
            dp,
            graph_dict,
            overrides,
            opts,
            staging_on,
            suppress_auto_refresh=suppress_auto_refresh,
            defer_start=defer_start,
        )

    def _sync_rendered_panel(
        self,
        dp: Any,
        graph_dict: Any,
        overrides: dict[str, Any],
        opts: dict[str, Any],
        staging_on: bool,
        *,
        suppress_auto_refresh: bool,
        defer_start: bool = False,
    ) -> None:
        ctx = self._preview_context(opts) if isinstance(graph_dict, dict) else None
        reasons: list[str] = (
            self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
            if isinstance(graph_dict, dict)
            else []
        )
        if self.is_running() and self._worker is not None and self._worker.processor_id == dp.id:
            if isinstance(graph_dict, dict) and self._worker.silent_refresh:
                self._ensure_graph_displayed(
                    dp.id, graph_dict, opts, skip_metadata_rerender=True, keep_stale_rendered=True,
                )
            self._update_tab_chrome(
                graph_dict if isinstance(graph_dict, dict) else None,
                overrides if staging_on else {},
                staging_enabled=staging_on,
                stale_reasons=reasons,
                updating=True,
            )
            self.signal_flow_updated.emit(graph_dict if isinstance(graph_dict, dict) else None)
            return
        if isinstance(graph_dict, dict):
            if reasons and self._is_showing_same_failed_context(dp, opts, preview_ctx=ctx):
                self._update_tab_chrome(None, {}, error_state=True)
                self.signal_flow_updated.emit(graph_dict)
                return
            if not reasons:
                self._failed_auto_fingerprint.pop(dp.id, None)
            will_refresh = (
                not suppress_auto_refresh
                and self._can_auto_refresh(dp, graph_dict, opts, reasons, preview_ctx=ctx)
            )
            self._ensure_graph_displayed(dp.id, graph_dict, opts, keep_stale_rendered=will_refresh)
            if will_refresh:
                self._schedule_auto_refresh(
                    dp, graph_dict, opts, reasons, immediate=True, preview_ctx=ctx, defer_start=defer_start,
                )
                return
            eff_ov = overrides if staging_on else {}
            self._panel.set_stale(bool(reasons), reasons=reasons, has_overrides=bool(eff_ov))
        else:
            if self._is_showing_same_failed_context(dp, opts):
                self._update_tab_chrome(None, {}, error_state=True)
                self.signal_flow_updated.emit(None)
                return
            self._error_dp_id = None
            self._clear_shown_graph_cache()
            assigned, folders = self._assignment_counts()
            self._panel.show_empty(
                assigned_count=assigned, folder_count=folders, template_name=self._current_template_name(),
            )
        self._update_tab_chrome(
            graph_dict if isinstance(graph_dict, dict) else None,
            overrides if staging_on else {},
            staging_enabled=staging_on,
            stale_reasons=reasons,
        )
        self.signal_flow_updated.emit(graph_dict if isinstance(graph_dict, dict) else None)

    def _sync_deferred_chrome(
        self,
        dp: Any,
        graph_dict: Any,
        overrides: dict[str, Any],
        opts: dict[str, Any],
        staging_on: bool,
    ) -> None:
        """Update tab chrome while Phase 3 is hidden and defer heavy SignalFlowPanel rendering."""
        self._panel_render_dirty = True
        reasons: list[str] = []
        if isinstance(graph_dict, dict):
            reasons = self.active_graph_stale_reasons(graph_dict, opts=opts)
            if reasons and self._is_showing_same_failed_context(dp, opts):
                self._update_tab_chrome(None, {}, error_state=True)
                self.signal_flow_updated.emit(graph_dict)
                return
            if not reasons:
                self._failed_auto_fingerprint.pop(dp.id, None)
        elif self._is_showing_same_failed_context(dp, opts):
            self._update_tab_chrome(None, {}, error_state=True)
            self.signal_flow_updated.emit(None)
            return
        self._update_tab_chrome(
            graph_dict if isinstance(graph_dict, dict) else None,
            overrides if staging_on else {},
            staging_enabled=staging_on,
            stale_reasons=reasons,
        )
        self.signal_flow_updated.emit(graph_dict if isinstance(graph_dict, dict) else None)

    def apply_authoritative_graph(
        self,
        graph_dict: dict[str, Any] | None,
        *,
        preview_context: dict[str, Any] | None = None,
    ) -> None:
        self._auto_refresh_timer.stop()
        dp = self.active_signal_flow_processor()
        dp_state = self._dp_state()
        raw_overrides = dict(dp_state.get("bus_fader_overrides") or {})
        overrides = _reconcile_overrides(raw_overrides, graph_dict)
        if dp_state:
            dp_state["bus_fader_overrides"] = overrides
        opts = self._sync_panel_daw_context()
        staging_on = bool(opts.get("stage_bus_faders", True))
        reasons: list[str] = []
        if dp is not None:
            self._cancelled_ids.discard(dp.id)
            self._failed_auto_fingerprint.pop(dp.id, None)
            if self._error_dp_id == dp.id:
                self._error_dp_id = None
        if isinstance(graph_dict, dict):
            if preview_context is not None:
                ctx_stamp = dict(preview_context)
                if overrides != raw_overrides:
                    ctx_stamp["overrides_fingerprint"] = build_overrides_fingerprint(
                        overrides, stage_bus_faders=staging_on,
                    )
                graph_dict["preview_context"] = ctx_stamp
            elif not isinstance(graph_dict.get("preview_context"), dict):
                graph_dict["preview_context"] = self._preview_context(opts)
            if dp is not None:
                self._stale_ids.pop(dp.id, None)
            self._show_panel_graph(dp.id if dp is not None else "", graph_dict, opts, staging_enabled=staging_on)
            if dp is not None:
                self._last_shown_graph_ref = graph_dict
                self._last_shown_graph_key = self._shown_graph_key(dp.id, opts, staging_on)
            else:
                self._clear_shown_graph_cache()
            reasons = self.active_graph_stale_reasons(graph_dict, opts=opts)
            eff_ov = overrides if staging_on else {}
            self._panel.set_stale(bool(reasons), reasons=reasons, has_overrides=bool(eff_ov))
        else:
            if dp is not None:
                self._stale_ids.pop(dp.id, None)
            self._clear_shown_graph_cache()
        self._update_tab_chrome(
            graph_dict, overrides if staging_on else {}, staging_enabled=staging_on, stale_reasons=reasons,
        )
        self.signal_flow_updated.emit(graph_dict if isinstance(graph_dict, dict) else None)

    @Slot(int)
    def _on_right_tab_changed(self, index: int) -> None:
        dp = self.active_signal_flow_processor()
        if index != 1 or dp is None:
            return
        dp_state = self._dp_state()
        assigned, _ = self._assignment_counts()
        graph_dict = dp_state.get("signal_flow")
        if not graph_dict:
            if (
                assigned > 0
                and dp.id not in self._cancelled_ids
                and not self.is_running()
                and not self._is_busy_blocked()
                and self._failed_auto_fingerprint.get(dp.id) != self._context_hash(self._active_options())
            ):
                self.compute_preview(user_initiated=False)
            return
        if self._auto_refresh_timer.isActive():
            self._auto_refresh_timer.stop()
            self._flush_auto_refresh()
        elif not self.is_running():
            self.flush_pending_auto_refresh()

    @Slot()
    def _on_manual_compute_requested(self) -> None:
        self.compute_preview(user_initiated=True)

    @Slot()
    def _on_user_cancel_requested(self) -> None:
        self.cancel_preview(wait=False, restore_ui=True, user_initiated=True)

    @Slot()
    def _flush_override_recompute(self) -> None:
        self.compute_preview(silent=True, user_initiated=False, lock_editors=False)

    def _missing_template_error_detail(self, dp: Any, tpl_path: Path | None) -> str:
        if isinstance(dp, ArdourDawProcessor):
            return f"Could not locate .ardour / .template file '{tpl_path or dp.name}'. Check the template path in Ardour preferences."
        if isinstance(dp, CubaseDawProcessor):
            return f"Could not locate .cpr template '{tpl_path or dp.name}'. Check the template path in Cubase / Nuendo preferences."
        if isinstance(dp, StudioProDawProcessor):
            return f"Could not locate .song template '{tpl_path or dp.name}'. Check the template path in Fender Studio Pro preferences."
        if isinstance(dp, LogicDawProcessor):
            return f"Could not locate .logicx template '{tpl_path or dp.name}'. Check the template path in Logic Pro preferences."
        if isinstance(dp, ReaperDawProcessor):
            return f"Could not locate .rpp template '{tpl_path or dp.name}'. Check the template path in REAPER preferences."
        if isinstance(dp, DawProjectDawProcessor):
            return f"Could not locate .dawproject template '{tpl_path or dp.name}'. Check the template path in DAWproject preferences."
        return (
            f"Could not locate '{tpl_path or dp.name}'. Routing & Folders remains usable via PTSL cache, "
            "and Create will still inspect the saved .ptx during session assembly."
        )

    def _launch_worker_now(self, worker: SignalFlowWorker) -> None:
        try:
            worker.start()
        except Exception:
            if self._worker is worker:
                self._worker = None
            _disconnect_worker(worker)
            worker.deleteLater()
            self._panel.set_updating(False)
            self.sync_from_session(suppress_auto_refresh=True)
            raise

    @Slot()
    def _launch_pending_worker(self) -> None:
        worker = self._pending_start_worker
        self._pending_start_worker = None
        if worker is None or not isValid(worker) or worker is not self._worker:
            return
        self._launch_worker_now(worker)

    def _start_preview_worker(
        self,
        dp: Any,
        session: SessionContext,
        opts: dict[str, Any],
        *,
        in_place: bool,
        lock_editors: bool,
        reasons: Sequence[str],
        preview_ctx: dict[str, Any] | None = None,
        defer_start: bool = False,
    ) -> None:
        tpl_path = self._active_template_path()
        self._override_timer.stop()
        self._auto_refresh_timer.stop()
        self._stop_running_worker_only()
        dp_state = self._dp_state()
        snapshot = _snapshot_session_for_preview(session, self._state.flat_config())
        snapshot.set_gain_staging_mode(self._state.gain_staging_mode)
        eff_ctx = self._preview_context(opts) if preview_ctx is None else preview_ctx
        worker = SignalFlowWorker(
            tpl_path if tpl_path is not None else Path(),
            snapshot,
            dp_state.get("assignments") or {},
            dp_state.get("folders") or [],
            opts,
            dp_state.get("bus_fader_overrides") or {},
            bus_outlier_overrides=dp_state.get("bus_outlier_overrides") or None,
            session_ref=session,
            processor_id=dp.id,
            daw_kind=self.active_daw_mode(),
            silent_refresh=in_place,
            track_order=dp_state.get("track_order") or None,
            preview_context=eff_ctx,
            parent=self,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.completed.connect(self._on_worker_completed)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        graph_dict = dp_state.get("signal_flow")
        if in_place and isinstance(graph_dict, dict):
            self._enter_updating_chrome(
                dp.id, graph_dict, opts, reasons, lock_editors=lock_editors, emit_update=False,
            )
        else:
            self._clear_shown_graph_cache()
            self._panel.show_busy(0, 0, "Summing template signal flow\u2026")
            self._update_tab_chrome(
                None,
                {},
                staging_enabled=bool(opts.get("stage_bus_faders", True)),
                stale_reasons=reasons,
                updating=True,
            )
        self._worker = worker
        if defer_start:
            self._pending_start_worker = worker
            self._deferred_start_timer.start()
        else:
            self._launch_worker_now(worker)

    @Slot()
    def compute_preview(
        self,
        *,
        silent: bool = False,
        user_initiated: bool = True,
        lock_editors: bool | None = None,
    ) -> None:
        dp = self.active_signal_flow_processor()
        session = self._state.session
        if dp is None or session is None:
            return
        opts = self._sync_panel_daw_context()
        if user_initiated:
            self._cancelled_ids.discard(dp.id)
            self._failed_auto_fingerprint.pop(dp.id, None)
            if self._error_dp_id == dp.id:
                self._error_dp_id = None
        assigned, _ = self._assignment_counts()
        if assigned == 0:
            self._clear_shown_graph_cache()
            self._panel.show_empty(assigned_count=0, folder_count=0)
            return
        ctx = self._preview_context(opts)
        if not self._template_is_available(dp):
            self._failed_auto_fingerprint[dp.id] = self._context_hash(opts, preview_ctx=ctx)
            self._error_dp_id = dp.id
            self._clear_shown_graph_cache()
            self._panel.show_error(
                "Offline Signal Flow preview unavailable \u2014 template file not found",
                self._missing_template_error_detail(dp, self._active_template_path()),
            )
            self._update_tab_chrome(None, {}, error_state=True)
            return
        graph_dict = self._dp_state().get("signal_flow")
        has_visible_graph = (
            isinstance(graph_dict, dict)
            and self._panel.stack.currentIndex() == _STACK_CONTENT
            and self._panel._last_graph is not None
        )
        in_place = bool(silent or has_visible_graph)
        eff_lock = (not silent) if lock_editors is None else bool(lock_editors)
        reasons = (
            self.active_graph_stale_reasons(graph_dict, opts=opts, preview_ctx=ctx)
            if isinstance(graph_dict, dict)
            else ()
        )
        self._start_preview_worker(
            dp, session, opts, in_place=in_place, lock_editors=eff_lock, reasons=reasons, preview_ctx=ctx,
        )

    @Slot()
    def cancel_preview(
        self, *, wait: bool = False, restore_ui: bool = True, user_initiated: bool = False,
    ) -> None:
        self._override_timer.stop()
        self._auto_refresh_timer.stop()
        self._cancel_pending_start()
        worker = self._worker
        self._worker = None
        if worker is not None and isValid(worker):
            _disconnect_worker(worker)
            if worker.isRunning():
                worker.requestInterruption()
                if wait:
                    worker.wait()
        if user_initiated:
            dp = self.active_signal_flow_processor()
            if dp is not None:
                self._cancelled_ids.add(dp.id)
        self._panel.set_updating(False)
        if restore_ui:
            self.sync_from_session(suppress_auto_refresh=True)
            if user_initiated:
                self._panel.restore_focus_after_cancel()

    def _matches_active_worker(self, sender: Any) -> SignalFlowWorker | None:
        if sender is not self._worker or not isinstance(sender, SignalFlowWorker):
            return None
        dp = self.active_signal_flow_processor()
        if dp is None or dp.id != sender.processor_id or self._state.session is not sender.session_ref:
            return None
        return sender

    def _consume_active_worker(self, sender: Any) -> SignalFlowWorker | None:
        if sender is not self._worker or not isinstance(sender, SignalFlowWorker):
            return None
        self._worker = None
        dp = self.active_signal_flow_processor()
        if dp is None or dp.id != sender.processor_id or self._state.session is not sender.session_ref:
            self._panel.set_updating(False)
            self.sync_from_session(suppress_auto_refresh=True)
            return None
        return sender

    @Slot(int, int, str)
    def _on_worker_progress(self, current: int, total: int, message: str) -> None:
        worker = self._matches_active_worker(self.sender())
        if worker is None:
            return
        if worker.silent_refresh:
            self._panel.set_updating_progress(current, total, message)
            return
        self._clear_shown_graph_cache()
        self._panel.show_busy(current, total, message)

    @Slot(object)
    def _on_worker_completed(self, graph_dict: dict[str, Any]) -> None:
        worker = self._consume_active_worker(self.sender())
        if worker is None:
            return
        self._stale_ids.pop(worker.processor_id, None)
        self._failed_auto_fingerprint.pop(worker.processor_id, None)
        if self._error_dp_id == worker.processor_id:
            self._error_dp_id = None
        opts = self._sync_panel_daw_context()
        dp_state = self._dp_state()
        dp_state["signal_flow"] = graph_dict
        pruned = _reconcile_overrides(dp_state.get("bus_fader_overrides") or {}, graph_dict)
        dp_state["bus_fader_overrides"] = pruned
        staging_on = bool(opts.get("stage_bus_faders", True))
        if worker.preview_context is not None:
            ctx_stamp = dict(worker.preview_context)
            ctx_stamp["overrides_fingerprint"] = build_overrides_fingerprint(
                pruned, stage_bus_faders=staging_on,
            )
            graph_dict["preview_context"] = ctx_stamp
        else:
            graph_dict["preview_context"] = self._preview_context(opts)
        focus_bus = self._pending_focus_bus
        self._pending_focus_bus = None
        self._show_panel_graph(
            worker.processor_id, graph_dict, opts, staging_enabled=staging_on, focus_bus=focus_bus,
        )
        self._last_shown_graph_ref = graph_dict
        self._last_shown_graph_key = self._shown_graph_key(worker.processor_id, opts, staging_on)
        reasons = self.active_graph_stale_reasons(graph_dict, opts=opts)
        dp = self.active_signal_flow_processor()
        if (
            dp is not None
            and reasons
            and self._can_auto_refresh(dp, graph_dict, opts, reasons)
            and (
                worker.preview_context is None
                or self._context_hash(opts) != hash_canonical_json(worker.preview_context)
            )
        ):
            self._schedule_auto_refresh(dp, graph_dict, opts, reasons, immediate=False)
            return
        eff_ov = pruned if staging_on else {}
        self._panel.set_stale(bool(reasons), reasons=reasons, has_overrides=bool(eff_ov))
        self._update_tab_chrome(
            graph_dict, eff_ov, staging_enabled=staging_on, stale_reasons=reasons,
        )
        self.signal_flow_updated.emit(graph_dict)

    @Slot(str, str)
    def _on_worker_failed(self, title: str, detail: str) -> None:
        worker = self._consume_active_worker(self.sender())
        if worker is None:
            return
        self._pending_focus_bus = None
        if worker.preview_context is not None:
            self._failed_auto_fingerprint[worker.processor_id] = hash_canonical_json(worker.preview_context)
        self._error_dp_id = worker.processor_id
        self._clear_shown_graph_cache()
        self._panel.show_error(title, detail)
        self._update_tab_chrome(None, {}, error_state=True)

    @Slot()
    def _on_worker_cancelled(self) -> None:
        if self._consume_active_worker(self.sender()) is None:
            return
        self._panel.set_updating(False)
        self.sync_from_session(suppress_auto_refresh=True)

    @Slot()
    def _on_worker_finished(self) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._panel.set_updating(False)
        self.sync_from_session(suppress_auto_refresh=True)

    def _sync_override_mutation(
        self,
        graph: Any,
        overrides: dict[str, float],
        *,
        debounced: bool,
    ) -> None:
        dp = self.active_signal_flow_processor()
        reasons = self.active_graph_stale_reasons()
        non_ov = [r for r in reasons if r != "overrides"]
        opts = self._active_options()
        staging_on = bool(opts.get("stage_bus_faders", True))
        eff_ov = overrides if staging_on else {}
        if non_ov:
            self._override_timer.stop()
            if (
                dp is not None
                and isinstance(graph, dict)
                and (self.is_auto_refresh_pending() or self.is_running())
                and self._can_auto_refresh(dp, graph, opts, reasons)
            ):
                self._schedule_auto_refresh(dp, graph, opts, reasons, immediate=False)
                return
            self._panel.reset_all_btn.setEnabled(bool(eff_ov))
            if isinstance(graph, dict):
                self._panel.set_stale(True, reasons=non_ov, has_overrides=bool(eff_ov))
            self._update_tab_chrome(
                graph if isinstance(graph, dict) else None,
                eff_ov,
                staging_enabled=staging_on,
                stale_reasons=non_ov,
            )
            return
        updating_live = self.is_running() or self._panel.is_updating()
        self._update_tab_chrome(
            graph if isinstance(graph, dict) else None,
            eff_ov,
            staging_enabled=staging_on,
            stale_reasons=(),
            updating=updating_live,
        )
        if debounced:
            self._override_timer.start()
        else:
            self._override_timer.stop()
            self.compute_preview(silent=True, user_initiated=False, lock_editors=False)

    @Slot(str, float)
    def set_bus_override(self, bus_name: str, value_db: float) -> None:
        try:
            fval = float(value_db)
        except (TypeError, ValueError):
            return
        if not math.isfinite(fval):
            return
        dp_state = self._dp_state()
        overrides = dp_state.setdefault("bus_fader_overrides", {})
        val = round(fval, 1)
        graph = dp_state.get("signal_flow")
        node = ((graph or {}).get("nodes") or {}).get(bus_name) if isinstance(graph, dict) else None
        if isinstance(node, dict) and abs(val - float(node.get("auto_fader_db", 0.0))) < 0.05:
            overrides.pop(bus_name, None)
        else:
            overrides[bus_name] = val
        self._pending_focus_bus = bus_name
        self._sync_override_mutation(graph, overrides, debounced=True)

    @Slot(str)
    def reset_bus_override(self, bus_name: str) -> None:
        dp_state = self._dp_state()
        overrides = dp_state.get("bus_fader_overrides") or {}
        overrides.pop(bus_name, None)
        self._pending_focus_bus = bus_name
        self._sync_override_mutation(dp_state.get("signal_flow"), overrides, debounced=False)

    @Slot(str, object)
    def set_bus_outlier_override(self, bus_name: str, state: Any) -> None:
        """Persist a per-bus manual outlier override in active DAW state and trigger refresh."""
        key = str(bus_name or "").strip()
        if not key:
            return
        dp_state = self._dp_state()
        overrides = dp_state.setdefault("bus_outlier_overrides", {})
        for existing in list(overrides):
            if str(existing).lower() == key.lower():
                overrides.pop(existing, None)
        if isinstance(state, bool):
            overrides[key] = state
        dp = self._state.active_daw_processor
        if dp is not None:
            self._cancelled_ids.discard(dp.id)
        self.recheck_staleness()

    @Slot()
    def _on_reset_all_outlier_overrides(self) -> None:
        dp_state = self._dp_state()
        had_bus = bool(dp_state.get("bus_outlier_overrides"))
        if had_bus:
            dp_state["bus_outlier_overrides"] = {}
        dp = self._state.active_daw_processor
        if dp is not None:
            self._cancelled_ids.discard(dp.id)
        self.reset_all_outlier_overrides_requested.emit()
        if had_bus:
            self.recheck_staleness()

    @Slot()
    def reset_all_overrides(self) -> None:
        dp_state = self._dp_state()
        if not dp_state.get("bus_fader_overrides"):
            return
        dp_state["bus_fader_overrides"] = {}
        self._pending_focus_bus = None
        self._sync_override_mutation(dp_state.get("signal_flow"), {}, debounced=False)

    def _update_tab_chrome(
        self,
        graph_dict: dict[str, Any] | None,
        overrides: dict[str, float],
        *,
        staging_enabled: bool = True,
        stale_reasons: Sequence[str] = (),
        updating: bool = False,
        error_state: bool = False,
    ) -> None:
        del graph_dict
        if self._right_tabs.count() < 2:
            return
        self._right_tabs.setTabText(1, "Signal Flow")
        if updating:
            short = format_stale_reasons_short(stale_reasons)
            tip = f"Updating Signal Flow ({short})\u2026" if short else "Updating Signal Flow\u2026"
            set_tab_marker(self._right_tabs, 1, True, tip, color=COLORS["information"])
            return
        if error_state:
            set_tab_marker(
                self._right_tabs,
                1,
                True,
                "Signal Flow preview failed \u2014 click Refresh or Retry",
                color=COLORS["problems"],
            )
            return
        if stale_reasons:
            short = format_stale_reasons_short(stale_reasons)
            tip = (
                f"Signal Flow is out of date ({short}) \u2014 click Refresh"
                if short
                else "Signal Flow is out of date \u2014 click Refresh"
            )
            set_tab_marker(self._right_tabs, 1, True, tip, color=COLORS["problems"])
            return
        set_tab_marker(
            self._right_tabs,
            1,
            bool(staging_enabled and overrides),
            "Manual bus fader overrides active",
            color=COLORS["information"],
        )
