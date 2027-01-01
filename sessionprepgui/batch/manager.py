from __future__ import annotations

import logging
import os
from typing import Any
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal, Slot
from sessionpreplib.config import FADER_REBALANCE_P100, HEADROOM_MODE_CUSTOM
from sessionpreplib.gain_staging import apply_group_gains, sync_output_track_gain_state
from sessionpreplib.models import SessionContext
from sessionpreplib.daw_processor import DawProcessor
from sessionpreplib.daw_processors import create_runtime_daw_processors

from ..daw.capabilities import coerce_gui_daw_config
from sessionprepgui.analysis.worker import DawCheckWorker, SessionAssemblyWorker
from sessionprepgui.export_sum_controller import build_companion_sum_config
from sessionprepgui.session.io import (
    LEGACY_P100_REBALANCE_BASELINE,
    LEGACY_V12_REBALANCE_BASELINE,
    LEGACY_V13_NO_POST_CAP_BASELINE,
    restore_layout_sources,
)

from .panel import BatchItem

log = logging.getLogger(__name__)

class BatchManager(QObject):
    """Orchestrates DAW check and sequential session assembly workers for batch processing."""

    # Emitted when all jobs are complete (or single job finishes)
    finished = Signal()
    # Emitted when a single item finishes (item_id, status, result_text)
    item_finished = Signal(str, str, str)
    # Emitted when a batch (or single item) starts
    started = Signal()
    # Emitted to update overall progress (current, total)
    batch_progress_value = Signal(int, int)
    # Emitted to update status bar message
    batch_progress_message = Signal(str)

    def __init__(self, main_window: Any):
        super().__init__(main_window if isinstance(main_window, QObject) else None)
        self._main_window = main_window
        self._queue: list[BatchItem] = []
        self._current_index: int = 0
        self._running: bool = False

        self._worker: DawCheckWorker | SessionAssemblyWorker | None = None
        self._worker_result: tuple[bool, str] | None = None
        self._current_dp: DawProcessor | None = None
        self._current_session: SessionContext | None = None
        self._is_single_job: bool = False
        self._stop_requested = False

    @property
    def is_running(self) -> bool:
        return self._running

    def stop_after_current(self) -> None:
        """Finish the active transfer before yielding the queue to shutdown."""
        if self._running:
            self._stop_requested = True

    def start_batch(self, items: list[BatchItem]):
        if self._running or not items:
            return
        log.info("Batch start: %d items", len(items))

        self._queue = items
        self._current_index = 0
        self._running = True
        self._is_single_job = False

        self.started.emit()
        self._process_next()

    def start_single(self, item: BatchItem):
        if self._running:
            return

        self._queue = [item]
        self._current_index = 0
        self._running = True
        self._is_single_job = True

        self.started.emit()
        self._process_next()

    def _process_next(self):
        while not self._stop_requested and self._current_index < len(self._queue):
            self._on_transfer_progress_value(0, 1)

            item = self._queue[self._current_index]
            item.status = "Running"
            item.result_text = "Checking DAW..."
            self.item_finished.emit(item.id, item.status, item.result_text)
            self.batch_progress_message.emit(f"[{item.project_name}] Checking DAW...")

            try:
                source_dir = item.session_state.get("source_dir")
                if source_dir and not os.path.isdir(source_dir):
                    raise ValueError(f"Source directory is unavailable: {source_dir}")
                self._current_session = self._rehydrate_session(item.session_state)
                self._current_session.config["_batch_transfer"] = True
                self._current_dp = self._get_daw_processor(
                    item.daw_processor_id, self._current_session.config)
                effective_out = item.output_path or (
                    self._current_dp.default_output_path(self._current_session)
                    if self._current_dp is not None
                    else ""
                )
                if effective_out:
                    proj_root = (
                        self._current_dp.project_root_for_output_path(effective_out)
                        if (self._current_dp is not None and hasattr(self._current_dp, "project_root_for_output_path"))
                        else ""
                    )
                    if os.path.lexists(effective_out) or (proj_root and os.path.lexists(proj_root)):
                        existing = proj_root if (proj_root and os.path.lexists(proj_root)) else effective_out
                        raise ValueError(
                            f"Project already exists: {existing}. Choose a new destination before retrying."
                        )
                    if self._current_dp is not None and hasattr(self._current_dp, "validate_output_destination"):
                        dest_err = self._current_dp.validate_output_destination(
                            self._current_session, effective_out, replace_existing=False,
                        )
                        if dest_err:
                            raise ValueError(dest_err)
                if self._current_dp is not None:
                    self._rebalance_session_for_processor(
                        self._current_session, self._current_dp, item.session_state,
                    )
            except Exception as exc:
                self._complete_item("Failed", f"Failed to prepare job: {exc}")
                continue

            if not self._current_dp:
                self._complete_item("Failed", f"DAW Processor '{item.daw_processor_id}' not found.")
                continue

            worker = DawCheckWorker(self._current_dp, parent=self)
            self._start_worker(worker, self._on_check_finished)
            return

        self._finish_batch()

    def _start_worker(self, worker: DawCheckWorker | SessionAssemblyWorker, on_finished: Callable[[], None]):
        self._worker = worker
        worker.result.connect(self._record_worker_result)
        worker.finished.connect(on_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @Slot(bool, str)
    def _record_worker_result(self, ok: bool, message: str):
        self._worker_result = (ok, message)

    def _take_worker_result(self) -> tuple[bool, str]:
        # A worker can emit its result before run() unwinds.
        result = self._worker_result
        self._worker_result = None
        self._worker = None
        return result if result is not None else (False, "DAW worker finished without a result.")

    @Slot()
    def _on_check_finished(self):
        ok, message = self._take_worker_result()
        if not ok:
            self._complete_item("Failed", f"DAW Check Failed: {message}")
            self._process_next()
            return

        item = self._queue[self._current_index]
        item.result_text = "Assembling..."
        self.item_finished.emit(item.id, item.status, item.result_text)
        self.batch_progress_message.emit(f"[{item.project_name}] Assembling...")

        app_prefs = self._main_config().get("app", {})
        flat_cfg = self._current_session.config if self._current_session is not None else {}
        dp_id = str(getattr(self._current_dp, "id", "") or "")
        cached_sf = (
            (self._current_session.daw_state or {}).get(dp_id, {}).get("signal_flow")
            if self._current_session is not None and dp_id
            else None
        )
        effective_out = item.output_path
        if not effective_out and self._current_dp is not None and self._current_session is not None:
            default_fn = getattr(self._current_dp, "default_output_path", None)
            if callable(default_fn):
                effective_out = str(default_fn(self._current_session) or "")
        companion = (
            build_companion_sum_config(
                self._current_dp,
                self._current_session,
                effective_out,
                app_prefs,
                flat_cfg,
                cached_signal_flow=cached_sf,
            )
            if self._current_dp is not None and self._current_session is not None and effective_out
            else None
        )
        worker = SessionAssemblyWorker(
            self._current_dp,
            self._current_session,
            item.output_path,
            parent=self,
            companion_sum=companion,
        )
        worker.progress.connect(self._on_transfer_progress)
        worker.progress_value.connect(self._on_transfer_progress_value)
        self._start_worker(worker, self._on_transfer_finished)

    @Slot(str)
    def _on_transfer_progress(self, message: str):
        if self._current_index < len(self._queue):
            item = self._queue[self._current_index]
            self.batch_progress_message.emit(f"[{item.project_name}] {message}")

    @Slot(int, int)
    def _on_transfer_progress_value(self, current: int, total: int):
        fraction = current / total if total > 0 else 0
        if not self._is_single_job:
            overall_total = len(self._queue) * 100
            overall_current = int((self._current_index * 100) + (fraction * 100))
        else:
            overall_total = 100
            overall_current = int(fraction * 100)

        self.batch_progress_value.emit(overall_current, overall_total)

    @Slot()
    def _on_transfer_finished(self):
        ok, message = self._take_worker_result()
        self._complete_item("Success" if ok else "Failed", message)
        self._process_next()

    def _complete_item(self, status: str, message: str):
        item = self._queue[self._current_index]
        item.status = status
        item.result_text = message
        self.item_finished.emit(item.id, item.status, item.result_text)
        self._current_index += 1

    def _finish_batch(self):
        completed = self._queue[:self._current_index]
        if completed:
            failures = sum(item.status == "Failed" for item in completed)
            if self._is_single_job:
                message = completed[0].result_text
            elif failures:
                message = f"Batch finished with {failures} failed item(s)."
            else:
                message = "Batch processing complete."
            self.batch_progress_message.emit(message)

        self._running = False
        self._stop_requested = False
        self._current_index = 0
        self._queue = []
        self._current_dp = None
        self._current_session = None
        self.finished.emit()

    def _main_config(self) -> dict[str, Any]:
        mw = self._main_window
        if mw is None:
            return {}
        state = getattr(mw, "state", None)
        if state is not None and isinstance(getattr(state, "config", None), dict):
            return state.config
        cfg = getattr(mw, "_config", None)
        return cfg if isinstance(cfg, dict) else {}

    def _build_rehydrated_flat_config(
        self, state_dict: dict[str, Any], main_config: dict[str, Any]
    ) -> dict[str, Any]:
        from sessionpreplib.config import (
            default_config,
            flatten_structured_config,
            resolve_session_config,
        )
        from sessionpreplib.daw_processors import default_daw_processors
        from sessionpreplib.detectors import default_detectors
        from sessionpreplib.processors import default_processors
        from sessionprepgui.theme import PT_DEFAULT_COLORS

        flat_config: dict[str, Any] = dict(default_config())
        for component in (*default_detectors(), *default_processors(), *default_daw_processors()):
            for param in getattr(component.__class__, "config_params", lambda: [])():
                flat_config[param.key] = param.default
        rebal_token = state_dict.get("rebalance_baseline")
        if rebal_token == LEGACY_P100_REBALANCE_BASELINE:
            flat_config["fader_headroom_mode"] = HEADROOM_MODE_CUSTOM
            flat_config["fader_post_headroom_enabled"] = False
            flat_config["fader_rebalance_mode"] = FADER_REBALANCE_P100
            flat_config["fader_outlier_headroom_db"] = 2.0
            flat_config["fader_rebalance_outlier_relax"] = False
            flat_config["fader_strict_bus_relaxation"] = False
            flat_config["_rebalance_solver_mode"] = LEGACY_P100_REBALANCE_BASELINE
        elif rebal_token == LEGACY_V12_REBALANCE_BASELINE:
            flat_config["fader_headroom_mode"] = HEADROOM_MODE_CUSTOM
            flat_config["fader_post_headroom_enabled"] = False
            flat_config["fader_strict_bus_relaxation"] = False
            flat_config["_rebalance_solver_mode"] = LEGACY_V12_REBALANCE_BASELINE
        elif rebal_token == LEGACY_V13_NO_POST_CAP_BASELINE:
            flat_config["fader_post_headroom_enabled"] = False
            flat_config["_rebalance_solver_mode"] = "v13"
        else:
            flat_config["_rebalance_solver_mode"] = "v13"
        if state_dict.get("session_config"):
            flat_config.update(flatten_structured_config(state_dict["session_config"]))
        elif isinstance(state_dict.get("session_config_overrides"), dict) and state_dict["session_config_overrides"]:
            resolved_ov = resolve_session_config({}, state_dict["session_config_overrides"])
            flat_config.update(flatten_structured_config(resolved_ov))
        flat_config.setdefault("gui", {})["groups"] = state_dict.get("session_groups", [])
        flat_config["gui"]["colors"] = main_config.get("colors", PT_DEFAULT_COLORS)
        flat_config["_source_dir"] = state_dict.get("source_dir", "")
        if "use_processed" in state_dict and state_dict["use_processed"] is not None:
            flat_config["_use_processed"] = bool(state_dict["use_processed"])
        flat_config["_prepare_errors"] = state_dict.get("prepare_errors", [])
        return flat_config

    def _rehydrate_session(self, state_dict: dict[str, Any]) -> SessionContext:
        """Create a SessionContext instance from the captured dictionary state."""
        from sessionpreplib.detectors import default_detectors
        from sessionpreplib.models import (
            GAIN_STAGING_PRESERVE_MIX,
            GAIN_STAGING_UNITY,
            VALID_GAIN_STAGING_MODES,
            SessionContext,
        )
        from sessionpreplib.processors import default_processors
        from ..daw.capabilities import coerce_gui_daw_config

        main_config = self._main_config()
        app_config = main_config.get("app", {})
        restore_layout_sources(state_dict, app_config.get("phase1_output_folder", "sp_01_tracklayout"))
        flat_config = coerce_gui_daw_config(self._build_rehydrated_flat_config(state_dict, main_config))

        all_detectors = default_detectors()
        for d in all_detectors:
            d.configure(flat_config)

        all_processors = []
        for proc in default_processors():
            proc.configure(flat_config)
            if proc.enabled:
                all_processors.append(proc)
        all_processors.sort(key=lambda p: p.priority)

        gs_mode = state_dict.get("gain_staging_mode")
        if gs_mode not in VALID_GAIN_STAGING_MODES:
            gs_mode = (
                GAIN_STAGING_PRESERVE_MIX
                if bool(state_dict.get("preserve_incoming_balance", True))
                else GAIN_STAGING_UNITY
            )
        session = SessionContext(
            tracks=state_dict.get("tracks", []),
            config=flat_config,
            groups={},
            detectors=all_detectors,
            processors=all_processors,
            topology=state_dict.get("topology"),
            daw_state=state_dict.get("daw_state", {}),
            prepare_state=state_dict.get("prepare_state", "none"),
            transfer_manifest=state_dict.get("transfer_manifest", []),
            base_transfer_manifest=state_dict.get("base_transfer_manifest", []),
            project_name=state_dict.get("project_name", ""),
            gain_staging_mode=gs_mode,
            strict_phase_groups=list(state_dict.get("strict_phase_groups") or []),
            dry_null_config=(
                dict(state_dict["dry_null_config"])
                if isinstance(state_dict.get("dry_null_config"), dict)
                else {}
            ),
            stem_print_taps=list(state_dict.get("stem_print_taps") or []),
        )
        session.output_tracks = state_dict.get("output_tracks", [])
        return session

    @staticmethod
    def _rebalance_session_for_processor(
        session: SessionContext,
        dp: DawProcessor,
        state_dict: dict[str, Any],
    ) -> None:
        ceiling = getattr(dp, "fader_ceiling_db", None)
        if ceiling is None or isinstance(ceiling, bool):
            return
        daw_id = str(getattr(dp, "id", "") or "")
        session.config["_active_daw_id"] = daw_id
        session.config["_fader_ceiling_db"] = float(ceiling)
        margin_fn = getattr(dp, "clip_gain_quant_margin_db", None)
        if callable(margin_fn):
            session.config["_clip_gain_quant_margin_db"] = float(margin_fn(session.config))
        else:
            from sessionpreplib.daw_processors.config_specs import daw_clip_gain_quant_margin_db

            session.config["_clip_gain_quant_margin_db"] = daw_clip_gain_quant_margin_db(daw_id, session.config)
        if not session.processors:
            return
        raw_groups = state_dict.get("session_groups") or ()
        linked = {
            str(g["name"])
            for g in raw_groups
            if isinstance(g, dict) and g.get("name") and g.get("gain_linked")
        }
        apply_group_gains(
            session,
            linked_groups=linked,
            headroom_db=session.config.get("fader_headroom_db", 8.0),
            anchor=session.config.get("anchor"),
            headroom_mode=session.config.get("fader_headroom_mode"),
            rebalance_mode=session.config.get("fader_rebalance_mode"),
            outlier_headroom_db=session.config.get("fader_outlier_headroom_db"),
            allow_outlier_relax=session.config.get("fader_rebalance_outlier_relax"),
            strict_bus_relaxation=session.config.get("fader_strict_bus_relaxation"),
            post_headroom_enabled=session.config.get("fader_post_headroom_enabled"),
            post_max_peak_db=session.config.get("fader_post_max_peak_db"),
            solver_mode=session.config.get("_rebalance_solver_mode"),
            allow_disk_reload=False,
        )
        if sync_output_track_gain_state(session) and session.prepare_state == "ready":
            session.prepare_state = "stale"

    def _get_daw_processor(self, dp_id: str, flat_config: dict[str, Any]) -> DawProcessor | None:
        processors = create_runtime_daw_processors(coerce_gui_daw_config(flat_config))
        for dp in processors:
            if dp.id == dp_id:
                return dp
        return None
