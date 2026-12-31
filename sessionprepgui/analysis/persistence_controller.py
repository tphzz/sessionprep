"""Session persistence controller: open/save/load .spsession, workspace clear, peak cache."""

from __future__ import annotations

from collections.abc import Callable
import copy
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox
from shiboken6 import isValid

from sessionpreplib.audio import discover_audio_files, discover_track
from sessionpreplib.config import (
    REPAIR_PARAMS,
    classify_structured_config_change,
    default_config,
    infer_session_overrides,
    resolve_session_config,
)
from sessionpreplib.detectors import default_detectors
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    VALID_GAIN_STAGING_MODES,
    LifecyclePhase,
    SessionContext,
    TrackContext,
)
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors import default_processors
from sessionpreplib.rendering import build_diagnostic_summary
from sessionpreplib.triage import collect_active_triage_keys, prune_stale_triage_entries

from ..prefs.config_pages import _config_section_values
from ..session.io import (
    VALID_REBALANCE_BASELINES,
    capture_phase1_sources,
    load_session as _load_session_file,
    restore_layout_sources,
    restore_phase1_source,
    save_session as _save_session_file,
)
from ..shell import MainWindowShell
from ..state import WorkspaceState
from ..tracks.table_widgets import (
    _PAGE_TABS,
    _PHASE_ANALYSIS,
    _PHASE_SETUP,
    _PHASE_TOPOLOGY,
    _SETUP_RIGHT_TREE,
    _TAB_FILE,
    _TAB_GROUPS,
    _TAB_SESSION,
    _TAB_SUMMARY,
)
from ..waveform.compute import PeakBuildWorker
from ..waveform.peakcache import get_source_mtime, load_peaks, peak_source_key, peaks_path_for
from .analysis_controller import repair_settings_can_apply
from .session_load_worker import (
    PreloadedSessionInputs,
    SessionLoadResult,
    SessionLoadWorker,
)

if TYPE_CHECKING:
    from ..daw.controller import SessionAssemblyController
    from ..detail.controller import TrackDetailController
    from ..topology.controller import TopologyController
    from ..tracks.groups_controller import GroupsController
    from ..tracks.phase2_page import Phase2Page
    from ..tracks.table_controller import TrackTableController
    from .config_controller import SessionConfigController

log = logging.getLogger(__name__)


def _default_project_name(directory: str) -> str:
    """Derive a sanitized default Phase 3 project name from a working directory path."""
    cleaned = directory.strip()
    if not cleaned:
        return ""
    raw_name = Path(cleaned).name
    if raw_name in ("", ".", ".."):
        raw_name = Path(os.path.abspath(cleaned)).name
    sanitized = "".join(c for c in raw_name if c not in '<>:"/\\|?*').strip()
    if not sanitized or not sanitized.strip("."):
        return ""
    return sanitized


class SessionPersistenceController(QObject):
    """Owns folder opening, .spsession save/load/restore, workspace reset, and peak cache builds."""

    workspace_clearing = Signal()
    workspace_cleared = Signal(bool)                # keep_session_config
    workspace_opened = Signal(str)                  # source_dir
    phase1_analysis_requested = Signal()
    peak_file_ready = Signal(str, object)           # (source_key, peak_data)
    repair_plan_requested = Signal(object, bool)    # (tracks, verification_only)
    prepare_button_refresh_requested = Signal()
    tools_menu_refresh_requested = Signal()
    session_load_busy_changed = Signal(bool)

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        phase2_page: Phase2Page,
        topology_ctrl: TopologyController,
        daw_ctrl: SessionAssemblyController | None = None,
        get_daw_ctrl: Callable[[], SessionAssemblyController] | None = None,
        detail_ctrl: TrackDetailController,
        table_ctrl: TrackTableController,
        groups_ctrl: GroupsController,
        config_ctrl: SessionConfigController,
        save_session_action: QAction,
        on_progress_owner: Callable[[], Any] | None = None,
        on_is_save_blocked: Callable[[], bool] | None = None,
        on_is_load_blocked: Callable[[], bool] | None = None,
        on_rebalance_for_active_daw: Callable[[], Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._phase2 = phase2_page
        self._topology_ctrl = topology_ctrl
        self._daw_ctrl = daw_ctrl
        self._get_daw_ctrl = get_daw_ctrl
        self._detail_ctrl = detail_ctrl
        self._table_ctrl = table_ctrl
        self._groups_ctrl = groups_ctrl
        self._config_ctrl = config_ctrl
        self._save_session_action = save_session_action
        self._on_progress_owner = on_progress_owner
        self._on_is_save_blocked = on_is_save_blocked
        self._on_is_load_blocked = on_is_load_blocked
        self._on_rebalance_for_active_daw = on_rebalance_for_active_daw
        self._pending_project_name: str = ""

        self.peak_build_worker: PeakBuildWorker | None = None
        self.session_load_worker: SessionLoadWorker | None = None
        self._retired_load_workers: list[SessionLoadWorker] = []
        self._load_generation: int = 0

    def bind_daw_ctrl(self, daw_ctrl: SessionAssemblyController) -> None:
        """Attach Phase 3's controller after lazy Phase 3 materialization."""
        pending_name = self.current_project_name()
        self._daw_ctrl = daw_ctrl
        if pending_name and not daw_ctrl.page.project_name_edit.text().strip():
            edit = daw_ctrl.page.project_name_edit
            edit.blockSignals(True)
            edit.setText(pending_name)
            edit.blockSignals(False)

    def _require_daw_ctrl(self) -> SessionAssemblyController:
        if self._daw_ctrl is None and self._get_daw_ctrl is not None:
            self._daw_ctrl = self._get_daw_ctrl()
        assert self._daw_ctrl is not None, "SessionAssemblyController is not attached"
        return self._daw_ctrl

    def current_project_name(self) -> str:
        """Return the current project name from Phase 3 if built, else pending/session state."""
        if self._daw_ctrl is not None:
            return self._daw_ctrl.page.project_name_edit.text().strip()
        if self._state.session is not None and self._state.session.project_name:
            return self._state.session.project_name.strip()
        return self._pending_project_name

    # ── Worker lifecycle & shutdown ──────────────────────────────────────

    def cancel_peak_worker(self) -> None:
        worker = self.peak_build_worker
        self.peak_build_worker = None
        if worker is None or not isValid(worker):
            return
        try:
            worker.disconnect(self)
        except RuntimeError:
            pass
        worker.cancel()
        if not worker.isRunning():
            worker.deleteLater()

    def is_loading_session(self) -> bool:
        """Return True while an asynchronous ``.spsession`` load worker is in flight."""
        return self.session_load_worker is not None and isValid(self.session_load_worker)

    def _is_load_blocked(self) -> bool:
        if self.is_loading_session():
            return True
        if self._on_is_load_blocked is not None:
            return bool(self._on_is_load_blocked())
        return False

    @staticmethod
    def _disconnect_load_worker_payload(worker: SessionLoadWorker) -> None:
        for sig in (
            worker.progress_message,
            worker.progress_value,
            worker.completed,
            worker.missing_source_dir,
            worker.failed,
        ):
            try:
                sig.disconnect()
            except (RuntimeError, TypeError):
                pass

    def cancel_session_load_worker(self, *, wait: bool = False) -> None:
        self._load_generation += 1
        worker = self.session_load_worker
        self.session_load_worker = None
        if worker is not None and isValid(worker):
            self._disconnect_load_worker_payload(worker)
            worker.cancel()
            if worker.isRunning():
                if wait:
                    worker.wait()
                    if worker in self._retired_load_workers:
                        self._retired_load_workers.remove(worker)
                    worker.deleteLater()
                else:
                    self._retired_load_workers.append(worker)
            else:
                worker.deleteLater()
            self.session_load_busy_changed.emit(False)

    def dispose(self) -> None:
        """Stop all session-load and peak-cache worker threads cleanly before window close."""
        self.cancel_session_load_worker(wait=True)
        for lw in list(self._retired_load_workers):
            if isValid(lw) and lw.isRunning():
                lw.cancel()
                lw.wait()
        self._retired_load_workers.clear()
        for child_lw in self.findChildren(SessionLoadWorker):
            if isValid(child_lw) and child_lw.isRunning():
                child_lw.cancel()
                child_lw.wait()
        for child in self.findChildren(PeakBuildWorker):
            if isValid(child) and child.isRunning():
                child.cancel()
                child.wait()
        w = self.peak_build_worker
        if isinstance(w, QThread) and isValid(w) and w.isRunning():
            w.cancel()
            w.wait()
        self.peak_build_worker = None

    # ── Clear workspace ──────────────────────────────────────────────────

    @Slot()
    def clear_workspace(
        self,
        *,
        keep_session_config: bool = False,
        clear_progress: bool = True,
    ) -> None:
        """Clear all UI state and cancel in-flight workers."""
        if self.session_load_worker is not None:
            self.cancel_session_load_worker()
        self.workspace_clearing.emit()
        self.cancel_peak_worker()
        self._table_ctrl.batch_filenames = set()
        if hasattr(self._table_ctrl, "clear_setup_table_dirty"):
            self._table_ctrl.clear_setup_table_dirty()
        self._phase2.track_table.setSortingEnabled(True)

        if clear_progress:
            self._shell.clear_progress()
        self._pending_project_name = ""
        self._state.reset_workspace(keep_session_config=keep_session_config)
        self.workspace_cleared.emit(keep_session_config)

        self._phase2.analyze_action.setEnabled(False)
        self._save_session_action.setEnabled(False)
        self._shell.switch_to_phase(_PHASE_TOPOLOGY)
        self._shell.set_phase_enabled(_PHASE_ANALYSIS, False)
        self._shell.set_phase_enabled(_PHASE_SETUP, False)
        self._phase2.track_table.setRowCount(0)
        self._phase2.track_table.set_source_dir(None)
        self._phase2.detail_tabs.setTabEnabled(_TAB_FILE, False)
        self._phase2.detail_tabs.setTabEnabled(_TAB_GROUPS, False)
        self._phase2.detail_tabs.setTabEnabled(_TAB_SESSION, False)
        self._phase2.detail_tabs.setCurrentIndex(_TAB_SUMMARY)
        self._config_ctrl.refresh_phase2_dirty_indicators()
        self._phase2.right_stack.setCurrentIndex(_PAGE_TABS)
        self._shell.set_window_title("SessionPrep")

    # ── Open folder & discovery ──────────────────────────────────────────

    @Slot()
    def open_directory_dialog(self) -> None:
        start_dir = self._state.config.get("app", {}).get("default_project_dir", "") or ""
        path = QFileDialog.getExistingDirectory(
            self._shell.dialog_parent(),
            "Select Session Directory",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if path:
            self.load_directory(path)

    @Slot()
    def reanalyze_topology(self) -> None:
        if self._state.source_dir:
            self.load_directory(self._state.source_dir, keep_session_config=True)

    def load_directory(self, path: str, *, keep_session_config: bool = False) -> None:
        log.info("Open folder: %s", path)
        previous_name = self.current_project_name() if keep_session_config else ""
        self.clear_workspace(keep_session_config=keep_session_config)
        self._state.source_dir = path
        self._phase2.track_table.set_source_dir(path)
        self._topology_ctrl.page.input_tree.set_source_dir(path)
        self._config_ctrl.populate_config_preset_combo()
        self._config_ctrl.load_session_widgets(self._state.effective_session_config())
        if self._daw_ctrl is not None:
            self._daw_ctrl.refresh_from_config()
        self.tools_menu_refresh_requested.emit()

        tracks = self.discover_source_tracks(path, recursive=self._state.recursive_scan)
        if not tracks:
            self._shell.show_status(f"No readable audio files in {path}")
            self._phase2.analyze_action.setEnabled(False)
            return

        project_name = previous_name or _default_project_name(path)
        self._pending_project_name = project_name
        if self._daw_ctrl is not None:
            edit = self._daw_ctrl.page.project_name_edit
            edit.blockSignals(True)
            edit.setText(project_name)
            edit.blockSignals(False)

        self._state.topo_source_tracks = list(tracks)
        self._state.topo_topology = None
        self._state.session = SessionContext(
            tracks=tracks,
            config={},
            project_name=project_name,
            gain_staging_mode=self._state.gain_staging_mode,
        )
        self.workspace_opened.emit(path)
        self.phase1_analysis_requested.emit()

    def discover_source_tracks(self, directory: str, *, recursive: bool) -> list[TrackContext]:
        app_cfg = self._state.config.get("app", {})
        skip_folders = {
            app_cfg.get("phase1_output_folder", "sp_01_tracklayout"),
            app_cfg.get("phase2_output_folder", "sp_02_prepared"),
            app_cfg.get("peak_cache_folder", "sp_peaks"),
        }
        tracks: list[TrackContext] = []
        for rel in discover_audio_files(directory, recursive=recursive, skip_folders=skip_folders):
            try:
                tc = discover_track(os.path.join(directory, rel))
                tc.filename = rel
                tracks.append(tc)
            except Exception:
                pass
        return tracks

    # ── Save & load session ──────────────────────────────────────────────

    def _can_save_session(self) -> bool:
        return bool(
            self._state.session
            and self._state.source_dir
            and not self.is_loading_session()
            and not (self._on_is_save_blocked is not None and self._on_is_save_blocked())
        )

    def _usable_session_file_path(self) -> str | None:
        existing = self._state.session_file_path
        if not existing:
            return None
        abs_existing = os.path.abspath(existing)
        parent_dir = os.path.dirname(abs_existing)
        if parent_dir and os.path.isdir(parent_dir) and not os.path.isdir(abs_existing):
            return abs_existing
        return None

    def _write_session_to_path(self, path: str) -> bool:
        abs_path = os.path.abspath(path)
        try:
            _save_session_file(abs_path, self.capture_session_state())
        except Exception as exc:
            QMessageBox.critical(
                self._shell.dialog_parent(), "Save Session Failed", f"Could not save session:\n\n{exc}"
            )
            return False
        self._state.session_file_path = abs_path
        self._shell.show_status(f"Session saved to {abs_path}")
        return True

    @Slot()
    def save_session(self) -> None:
        """Overwrite the active ``.spsession`` file in place, or prompt on first save."""
        if not self._can_save_session():
            return
        existing = self._usable_session_file_path()
        if existing is not None:
            log.info("Save session: %s", existing)
            self._write_session_to_path(existing)
            return
        self.save_session_as_dialog(prompt_title="Save Session")

    @Slot()
    def save_session_dialog(self) -> None:
        """Save to the active ``.spsession`` path in place, or prompt when unsaved."""
        self.save_session()

    @Slot()
    def save_session_as_dialog(self, *, prompt_title: str = "Save Session As") -> None:
        """Prompt for a target ``.spsession`` path and save the current workspace there."""
        if not self._can_save_session():
            return
        assert self._state.source_dir is not None
        log.info("%s", prompt_title)
        default_path = (
            self._usable_session_file_path()
            or os.path.join(self._state.source_dir, "session.spsession")
        )
        path, _ = QFileDialog.getSaveFileName(
            self._shell.dialog_parent(),
            prompt_title,
            default_path,
            "SessionPrep Session (*.spsession);;All Files (*)",
        )
        if not path:
            return
        self._write_session_to_path(path)

    def capture_session_state(self) -> dict[str, Any]:
        session = self._state.session
        if session:
            session.project_name = self.current_project_name()
        active_dp = self._state.active_daw_processor
        triage_to_save = (
            prune_stale_triage_entries(
                session.detection_triage,
                collect_active_triage_keys(session, self._state.summary),
            )
            if session and session.detection_triage
            else {}
        )
        return {
            "source_dir": self._state.source_dir,
            "active_config_preset": self._state.active_config_preset_name,
            "session_config": self._state.effective_session_config(),
            "session_config_overrides": copy.deepcopy(self._state.session_overrides),
            "session_groups": self._state.session_groups,
            "daw_state": session.daw_state if session else {},
            "active_daw_processor_id": active_dp.id if active_dp else None,
            "tracks": session.tracks if session else [],
            "phase1_sources": capture_phase1_sources(self._state.topo_source_tracks),
            "output_tracks": session.output_tracks if session else [],
            "topology": self._state.topo_topology,
            "transfer_manifest": session.transfer_manifest if session else [],
            "topology_applied": self._state.topology_dir is not None,
            "topology_dir": self._state.topology_dir,
            "prepare_state": session.prepare_state if session else "none",
            "prepare_errors": session.config.get("_prepare_errors", []) if session else [],
            "output_gain_adjustments": session.config.get("_output_gain_adjustments", {}) if session else {},
            "base_transfer_manifest": session.base_transfer_manifest if session else [],
            "recursive_scan": self._state.recursive_scan,
            "preserve_incoming_balance": self._state.preserve_incoming_balance,
            "gain_staging_mode": self._state.gain_staging_mode,
            "project_name": session.project_name if session else "",
            "detection_triage": triage_to_save,
            "rebalance_baseline": (
                self._state.rebalance_baseline_token
                if self._state.rebalance_baseline_token in VALID_REBALANCE_BASELINES
                else None
            ),
            "strict_phase_groups": copy.deepcopy(
                session.strict_phase_groups
                if session is not None and session.strict_phase_groups
                else self._state.strict_phase_groups
            ),
            "dry_null_config": copy.deepcopy(
                session.dry_null_config
                if session is not None and session.dry_null_config is not None
                else self._state.dry_null_config
            ),
            "stem_print_taps": copy.deepcopy(
                session.stem_print_taps
                if session is not None and session.stem_print_taps
                else self._state.stem_print_taps
            ),
        }

    @Slot()
    def load_session_dialog(self, *, async_load: bool = False) -> None:
        if self._is_load_blocked():
            self._shell.show_status("Cannot load session while another operation is running.")
            return
        start_dir = (
            self._state.source_dir
            or self._state.config.get("app", {}).get("default_project_dir", "")
            or ""
        )
        path, _ = QFileDialog.getOpenFileName(
            self._shell.dialog_parent(),
            "Load Session",
            start_dir,
            "SessionPrep Session (*.spsession);;All Files (*)",
        )
        if not path:
            return
        log.info("Load session: %s", path)
        if async_load:
            self.load_session_async(path)
            return
        try:
            data = _load_session_file(path)
        except Exception as exc:
            QMessageBox.critical(
                self._shell.dialog_parent(), "Load Session Failed", f"Could not load session:\n\n{exc}"
            )
            return
        self.restore_session_state(data, session_path=path)

    def load_session_async(self, path: str) -> bool:
        """Load *path* on a background thread while reporting determinate progress."""
        if self._is_load_blocked():
            self._shell.show_status("Cannot load session while another operation is running.")
            return False
        self._load_generation += 1
        gen = self._load_generation
        app_cfg = copy.deepcopy(self._state.config.get("app", {}))
        worker = SessionLoadWorker(gen, path, app_cfg, parent=self)
        self.session_load_worker = worker
        worker.progress_message.connect(self._on_load_progress_message, Qt.ConnectionType.QueuedConnection)
        worker.progress_value.connect(self._on_load_progress_value, Qt.ConnectionType.QueuedConnection)
        worker.completed.connect(self._on_load_completed, Qt.ConnectionType.QueuedConnection)
        worker.missing_source_dir.connect(self._on_load_missing_source_dir, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_load_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_load_worker_finished)
        self._shell.progress_start("Loading session\u2026", owner=worker)
        self.session_load_busy_changed.emit(True)
        worker.start()
        return True

    def _is_active_load_owner(self, generation: int) -> bool:
        worker = self.session_load_worker
        if worker is None or not isValid(worker) or generation != self._load_generation:
            return False
        owner = self._on_progress_owner() if self._on_progress_owner else None
        return owner is worker

    @Slot(int, str)
    def _on_load_progress_message(self, generation: int, message: str) -> None:
        if self._is_active_load_owner(generation):
            self._shell.progress_message(message)

    @Slot(int, int, int)
    def _on_load_progress_value(self, generation: int, current: int, total: int) -> None:
        if self._is_active_load_owner(generation):
            self._shell.progress_value(current, total)

    @Slot(object)
    def _on_load_completed(self, result: Any) -> None:
        if not isinstance(result, SessionLoadResult) or result.generation != self._load_generation:
            return
        worker = self.session_load_worker
        self.session_load_worker = None
        if worker is not None:
            self._retired_load_workers.append(worker)
        owner_matches = (
            worker is not None
            and (self._on_progress_owner() if self._on_progress_owner else None) is worker
        )
        if owner_matches:
            self._shell.progress_message("Restoring workspace\u2026")
        try:
            ok = self.restore_session_state(
                result.data,
                preloaded=result.preloaded,
                preserve_progress=owner_matches,
                session_path=result.path,
            )
        except Exception as exc:
            log.exception("Failed to restore session %s", result.path)
            if owner_matches:
                self._shell.progress_fail("Load session failed")
            QMessageBox.critical(
                self._shell.dialog_parent(), "Load Session Failed", f"Could not load session:\n\n{exc}"
            )
            self.session_load_busy_changed.emit(False)
            return
        self.session_load_busy_changed.emit(False)
        still_owner = (
            owner_matches
            and (self._on_progress_owner() if self._on_progress_owner else None) is worker
        )
        if not still_owner:
            return
        if not ok:
            self._shell.clear_progress()
        elif self.peak_build_worker is None:
            tracks = self._state.session.tracks if self._state.session is not None else []
            ok_count = sum(1 for t in tracks if t.status == "OK")
            self._shell.progress_finish(f"Session loaded: {ok_count}/{len(tracks)} tracks OK")

    @Slot(int, str)
    def _on_load_missing_source_dir(self, generation: int, source_dir: str) -> None:
        if generation != self._load_generation:
            return
        worker = self.session_load_worker
        self.session_load_worker = None
        if worker is not None:
            self._retired_load_workers.append(worker)
        self._shell.clear_progress()
        self.session_load_busy_changed.emit(False)
        QMessageBox.warning(
            self._shell.dialog_parent(),
            "Load Session",
            f"The session's audio directory no longer exists:\n\n{source_dir}\n\n"
            "Please move the files back or open the directory manually.",
        )

    @Slot(int, str)
    def _on_load_failed(self, generation: int, error_message: str) -> None:
        if generation != self._load_generation:
            return
        worker = self.session_load_worker
        self.session_load_worker = None
        if worker is not None:
            self._retired_load_workers.append(worker)
        self._shell.progress_fail("Load session failed")
        self.session_load_busy_changed.emit(False)
        QMessageBox.critical(
            self._shell.dialog_parent(),
            "Load Session Failed",
            f"Could not load session:\n\n{error_message}",
        )

    @Slot()
    def _on_load_worker_finished(self) -> None:
        sender = self.sender()
        if not isinstance(sender, SessionLoadWorker):
            return
        if self.session_load_worker is sender:
            self.session_load_worker = None
            self.session_load_busy_changed.emit(False)
        if sender in self._retired_load_workers:
            self._retired_load_workers.remove(sender)
        if isValid(sender):
            sender.deleteLater()

    def restore_session_state(
        self,
        data: dict[str, Any],
        *,
        preloaded: PreloadedSessionInputs | None = None,
        preserve_progress: bool = False,
        session_path: str | None = None,
    ) -> bool:
        source_dir = data["source_dir"]
        if not os.path.isdir(source_dir):
            QMessageBox.warning(
                self._shell.dialog_parent(),
                "Load Session",
                f"The session's audio directory no longer exists:\n\n{source_dir}\n\n"
                "Please move the files back or open the directory manually.",
            )
            return False

        source_tracks = self._restore_workspace_inputs(
            data, source_dir, preloaded=preloaded, clear_progress=not preserve_progress,
        )
        effective, daw_state = self._restore_config_and_daw(data)
        flat = self._state.flat_config()
        pipeline = Pipeline(default_detectors(), default_processors(), flat)
        self._restore_phase1_source_records(data, source_tracks, pipeline)

        session, analysis_changed, repair_defaults_changed = self._build_restored_session(
            data, source_dir, effective, flat, daw_state, pipeline
        )
        self._state.session = session
        self._finish_restore_ui(
            data, session, source_dir, source_tracks, pipeline,
            analysis_changed, repair_defaults_changed, flat, preloaded=preloaded,
        )
        self._state.session_file_path = os.path.abspath(session_path) if session_path else None
        return True

    def _restore_workspace_inputs(
        self,
        data: dict[str, Any],
        source_dir: str,
        *,
        preloaded: PreloadedSessionInputs | None = None,
        clear_progress: bool = True,
    ) -> list[TrackContext]:
        self.clear_workspace(clear_progress=clear_progress)
        self._state.source_dir = source_dir
        self._phase2.track_table.set_source_dir(source_dir)
        self._topology_ctrl.page.input_tree.set_source_dir(source_dir)
        was_recursive = data.get("recursive_scan", False)
        self._state.recursive_scan = was_recursive
        self._topology_ctrl.page.recursive_cb.setChecked(was_recursive)
        source_tracks = (
            list(preloaded.source_tracks)
            if preloaded is not None
            else self.discover_source_tracks(source_dir, recursive=was_recursive)
        )
        self._state.topo_source_tracks = source_tracks
        self._state.topo_topology = data.get("topology")
        return source_tracks

    def _restore_config_and_daw(self, data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        preset_name = data.get("active_config_preset", "Default")
        self._state.active_config_preset_name = self._state.existing_config_preset_name(preset_name)
        token = data.get("rebalance_baseline")
        self._state.set_legacy_rebalance_baseline(
            token if token in VALID_REBALANCE_BASELINES else None
        )
        baseline = self._state.session_baseline_preset()
        overrides = data.get("session_config_overrides")
        if isinstance(overrides, dict):
            cleaned = copy.deepcopy(overrides)
            if token in VALID_REBALANCE_BASELINES:
                base_analysis = baseline.get("analysis", {})
                for key in (
                    "fader_rebalance_mode",
                    "fader_rebalance_outlier_relax",
                    "fader_headroom_mode",
                    "fader_post_headroom_enabled",
                    "fader_post_max_peak_db",
                    "fader_strict_bus_relaxation",
                ):
                    path = f"analysis.{key}"
                    if path in cleaned and cleaned[path] == base_analysis.get(key):
                        cleaned.pop(path, None)
            self._state.session_overrides = cleaned
        else:
            self._state.session_overrides = infer_session_overrides(baseline, data.get("session_config"))
        self._state.session_groups = data.get("session_groups", [])
        self._state.strict_phase_groups = copy.deepcopy(data.get("strict_phase_groups") or [])
        self._state.dry_null_config = copy.deepcopy(data.get("dry_null_config"))
        self._state.stem_print_taps = copy.deepcopy(data.get("stem_print_taps") or [])
        self._config_ctrl.populate_config_preset_combo()
        effective = self._state.effective_session_config()
        self._config_ctrl.load_session_widgets(effective)
        daw_ctrl = self._require_daw_ctrl()
        daw_ctrl.configure_daw_processors()
        daw_state, active_daw_id = daw_ctrl.restore_daw_bindings(data)
        daw_ctrl.populate_daw_combo(active_daw_id, defer_ui_sync=True)
        return effective, daw_state

    def _restore_phase1_source_records(
        self, data: dict[str, Any], source_tracks: list[TrackContext], pipeline: Pipeline
    ) -> None:
        records = data.get("phase1_sources")
        records = records if isinstance(records, dict) else {}
        self._topology_ctrl.pending_sources = [
            t for t in source_tracks
            if not restore_phase1_source(t, records.get(t.filename), pipeline.repair_verification)
        ]
        pipeline.analyze_session_detectors(SessionContext(source_tracks, {}), LifecyclePhase.PHASE1)
        self._topology_ctrl.page.reset_action.setEnabled(
            bool(source_tracks) and not self._topology_ctrl.pending_sources
        )
        self._topology_ctrl.page.reanalyze_action.setEnabled(bool(source_tracks))

    def _build_restored_session(
        self,
        data: dict[str, Any],
        source_dir: str,
        effective: dict[str, Any],
        flat: dict[str, Any],
        daw_state: dict[str, Any],
        pipeline: Pipeline,
    ) -> tuple[SessionContext, bool, bool]:
        session_config_flat = dict(default_config())
        session_config_flat.update(flat)
        session_config_flat["_source_dir"] = source_dir
        session_config_flat["_prepare_errors"] = data.get("prepare_errors", [])
        session_config_flat["_output_gain_adjustments"] = data.get("output_gain_adjustments", {})

        prepare_state = data.get("prepare_state", "none")
        saved_repairs = _config_section_values(data.get("session_config") or {}, "processors.corrective")
        current_repairs = _config_section_values(effective, "processors.corrective")
        repair_defaults_changed = any(
            saved_repairs.get(p.key, p.default) != current_repairs.get(p.key, p.default)
            for p in REPAIR_PARAMS
        )
        since_saved = infer_session_overrides(effective, data.get("session_config"))
        impact = classify_structured_config_change(resolve_session_config(effective, since_saved), effective)
        analysis_changed = impact.requires_phase1 or impact.requires_phase2 or bool(data.get("migrated_from_v7"))
        if prepare_state == "ready" and (analysis_changed or repair_defaults_changed):
            prepare_state = "stale"

        gs_mode = data.get("gain_staging_mode")
        if gs_mode not in VALID_GAIN_STAGING_MODES:
            gs_mode = (
                GAIN_STAGING_PRESERVE_MIX
                if bool(data.get("preserve_incoming_balance", True))
                else GAIN_STAGING_UNITY
            )
        self._state.gain_staging_mode = gs_mode
        session = SessionContext(
            tracks=data["tracks"],
            config=session_config_flat,
            groups={},
            detectors=pipeline.repair_verification.detectors + pipeline.session_detectors,
            processors=pipeline.audio_processors,
            topology=data.get("topology"),
            daw_state=daw_state,
            prepare_state=prepare_state,
            transfer_manifest=data.get("transfer_manifest", []),
            base_transfer_manifest=data.get("base_transfer_manifest", []),
            project_name=data.get("project_name", ""),
            gain_staging_mode=gs_mode,
            detection_triage=dict(data.get("detection_triage") or {}),
            strict_phase_groups=copy.deepcopy(data.get("strict_phase_groups") or []),
            dry_null_config=(
                copy.deepcopy(data["dry_null_config"])
                if isinstance(data.get("dry_null_config"), dict)
                else {}
            ),
            stem_print_taps=copy.deepcopy(data.get("stem_print_taps") or []),
        )
        return session, analysis_changed, repair_defaults_changed

    def _finish_restore_ui(
        self,
        data: dict[str, Any],
        session: SessionContext,
        source_dir: str,
        source_tracks: list[TrackContext],
        pipeline: Pipeline,
        analysis_changed: bool,
        repair_defaults_changed: bool,
        flat: dict[str, Any],
        *,
        preloaded: PreloadedSessionInputs | None = None,
    ) -> None:
        daw_ctrl = self._require_daw_ctrl()
        self._pending_project_name = session.project_name
        edit = daw_ctrl.page.project_name_edit
        edit.blockSignals(True)
        edit.setText(session.project_name)
        edit.blockSignals(False)

        self._state.summary = build_diagnostic_summary(session, remaining=True)
        self._table_ctrl.rebuild_track_table_rows(session.tracks)
        self._groups_ctrl.populate_groups_tab()
        self._groups_ctrl.populate_group_preset_combo()

        app_cfg = self._state.config.get("app", {})
        layout_dir = restore_layout_sources(data, app_cfg.get("phase1_output_folder", "sp_01_tracklayout"))
        if layout_dir and os.path.isdir(layout_dir):
            self._state.topology_dir = layout_dir
        if data.get("output_tracks"):
            session.output_tracks = data["output_tracks"]
        elif preloaded is not None and preloaded.output_tracks is not None:
            session.output_tracks = list(preloaded.output_tracks)
        else:
            session.output_tracks = self._rebuild_output_tracks_from_layout(session, source_dir)
        if self._on_rebalance_for_active_daw is not None:
            self._on_rebalance_for_active_daw()
        self._table_ctrl.populate_table(session, auto_fit=False)
        self._detail_ctrl.render_summary()

        self._restore_phase_tabs_and_daw(data, session)
        self._table_ctrl.auto_fit_track_table()

        ok_count = sum(1 for t in session.tracks if t.status == "OK")
        if data.get("migrated_from_v7"):
            hint = " — migrated to Peak-Capped RMS (Reanalyze recommended)"
        elif not session.transfer_manifest:
            hint = " — run Prepare to enable Session Setup"
        else:
            hint = ""
        self._shell.show_status(f"Session loaded: {ok_count}/{len(session.tracks)} tracks OK{hint}")
        self._shell.set_window_title("SessionPrep")
        if preloaded is not None:
            self.start_peak_build(
                source_tracks, source_dir, (session.tracks, self._state.topology_dir), preloaded=preloaded,
            )
        else:
            self.start_peak_build(source_tracks, source_dir, (session.tracks, self._state.topology_dir))

        if repair_defaults_changed:
            self.repair_plan_requested.emit(session.tracks, False)
        else:
            unverified = [
                t for t in session.tracks
                if (t.repair_recipe.active and not pipeline.repair_verification.has_current_evidence(t))
                or (analysis_changed and repair_settings_can_apply(t, flat))
            ]
            if unverified:
                self.repair_plan_requested.emit(unverified, True)

    def _restore_phase_tabs_and_daw(self, data: dict[str, Any], session: SessionContext) -> None:
        self._phase2.right_stack.setCurrentIndex(_PAGE_TABS)
        self._phase2.detail_tabs.setCurrentIndex(_TAB_SUMMARY)
        self._phase2.detail_tabs.setTabEnabled(_TAB_GROUPS, True)
        self._phase2.detail_tabs.setTabEnabled(_TAB_SESSION, True)
        self._config_ctrl.refresh_phase2_dirty_indicators()
        self._topology_ctrl.populate()
        self._shell.set_phase_enabled(_PHASE_ANALYSIS, True)
        self._shell.switch_to_phase(_PHASE_ANALYSIS)

        has_manifest = bool(session.transfer_manifest)
        self._shell.set_phase_enabled(_PHASE_SETUP, has_manifest)
        if has_manifest:
            self._table_ctrl.populate_setup_table()
        self._phase2.analyze_action.setEnabled(True)
        self._save_session_action.setEnabled(True)
        self.prepare_button_refresh_requested.emit()

        daw_ctrl = self._require_daw_ctrl()
        daw_ctrl.signal_flow_ctrl.on_daw_processor_changed()
        daw_ctrl.sync_protools_ui_mode()
        daw_ctrl._refresh_offline_ptx_readiness()
        daw_ctrl.update_lifecycle_buttons()
        if has_manifest and self._state.active_daw_processor:
            dp_state = session.daw_state.get(self._state.active_daw_processor.id, {})
            if dp_state.get("folders"):
                daw_ctrl.populate_folder_tree()
                daw_ctrl.page.right_stack.setCurrentIndex(_SETUP_RIGHT_TREE)
            else:
                daw_ctrl.populate_folder_tree()
        else:
            daw_ctrl.populate_folder_tree()

    def _rebuild_output_tracks_from_layout(self, session: SessionContext, source_dir: str) -> list[TrackContext]:
        if not self._state.topology_dir or not self._state.topo_topology:
            return []
        import soundfile as sf

        prep_folder = self._state.config.get("app", {}).get("phase2_output_folder", "sp_02_prepared")
        prep_dir = os.path.join(source_dir, prep_folder)
        manifest_group = {e.output_filename: e.group for e in session.transfer_manifest}
        rebuilt: list[TrackContext] = []
        for entry in self._state.topo_topology.entries:
            topo_path = os.path.join(self._state.topology_dir, entry.output_filename)
            if not os.path.isfile(topo_path):
                continue
            try:
                info = sf.info(topo_path)
            except Exception:
                continue
            proc_path = os.path.join(prep_dir, entry.output_filename)
            out_tc = TrackContext(
                filename=entry.output_filename,
                filepath=topo_path,
                audio_data=None,
                samplerate=info.samplerate,
                channels=info.channels,
                total_samples=info.frames,
                bitdepth=str(info.subtype_info) if hasattr(info, "subtype_info") else "",
                subtype=info.subtype,
                duration_sec=info.duration,
                processed_filepath=proc_path if os.path.isfile(proc_path) else None,
            )
            out_tc.group = manifest_group.get(entry.output_filename)
            rebuilt.append(out_tc)
        return rebuilt

    # ── Peak cache ───────────────────────────────────────────────────────

    @Slot(object, object, object)
    def on_peak_build_requested(self, tracks: Any, base_dir: Any, additional_groups: Any) -> None:
        self.start_peak_build(tracks, base_dir, *additional_groups)

    def _collect_sync_peak_items(
        self,
        tracks: list[Any],
        base_dir: str | None,
        additional_groups: tuple[Any, ...],
    ) -> tuple[list[tuple[str, str, str]], set[str]]:
        peaks_folder = self._state.config.get("app", {}).get("peak_cache_folder", "sp_peaks")
        items: list[tuple[str, str, str]] = []
        seen: set[str] = set()
        for group, directory in ((tracks, base_dir), *additional_groups):
            if not directory:
                continue
            peaks_dir = os.path.join(directory, peaks_folder)
            for track in group:
                filepath = track.filepath or os.path.join(directory, track.filename)
                key = peak_source_key(filepath)
                if not key or key in seen:
                    continue
                seen.add(key)
                if not os.path.isfile(filepath):
                    self._state.peak_cache.pop(key, None)
                    continue
                pp = peaks_path_for(peaks_dir, os.path.abspath(filepath))
                existing = load_peaks(pp, expected_mtime=get_source_mtime(filepath))
                if existing is not None:
                    self._state.peak_cache[key] = existing
                else:
                    self._state.peak_cache.pop(key, None)
                    items.append((filepath, track.filename, pp))
        return items, seen

    def start_peak_build(
        self,
        tracks: list[Any],
        base_dir: str | None,
        *additional_groups: Any,
        preloaded: PreloadedSessionInputs | None = None,
    ) -> None:
        if preloaded is not None:
            self._state.peak_cache.update(preloaded.peak_cache)
            items = list(preloaded.missing_peak_items)
            seen = set(preloaded.seen_peak_keys)
        else:
            items, seen = self._collect_sync_peak_items(tracks, base_dir, additional_groups)
        if not seen:
            return

        previous = self.peak_build_worker
        self.cancel_peak_worker()
        if not items:
            owner = self._on_progress_owner() if self._on_progress_owner else None
            if previous is not None and previous is owner:
                count = sum(key in self._state.peak_cache for key in seen)
                self._shell.progress_finish(f"Peak cache built for {count} file(s)")
            return

        worker = PeakBuildWorker(items, parent=self)
        worker.finished.connect(worker.deleteLater)
        self._shell.progress_start(f"Building peak cache: 0/{len(items)}", owner=worker)
        worker.file_done.connect(self._on_peak_file_done, Qt.ConnectionType.QueuedConnection)
        worker.progress.connect(self._on_peak_progress, Qt.ConnectionType.QueuedConnection)
        worker.progress_value.connect(self._on_peak_progress_value, Qt.ConnectionType.QueuedConnection)
        worker.all_done.connect(self._on_peak_build_done, Qt.ConnectionType.QueuedConnection)
        self.peak_build_worker = worker
        worker.start()

    def _is_active_peak_owner(self, worker: Any) -> bool:
        owner = self._on_progress_owner() if self._on_progress_owner else None
        return worker is self.peak_build_worker and worker is owner

    @Slot(object, str)
    def _on_peak_progress(self, worker: Any, message: str) -> None:
        if self._is_active_peak_owner(worker):
            self._shell.progress_message(message)

    @Slot(object, int, int)
    def _on_peak_progress_value(self, worker: Any, current: int, total: int) -> None:
        if self._is_active_peak_owner(worker):
            self._shell.progress_value(current, total)

    @Slot(object, int)
    def _on_peak_build_done(self, worker: Any, count: int) -> None:
        active_owner = self._is_active_peak_owner(worker)
        if worker is self.peak_build_worker:
            self.peak_build_worker = None
        if active_owner:
            log.info("Peak cache build complete (%d files)", count)
            self._shell.progress_finish(f"Peak cache built for {count} file(s)")

    @Slot(object, str, object)
    def _on_peak_file_done(self, worker: Any, filepath: str, peak_data: Any) -> None:
        if worker is not self.peak_build_worker:
            return
        key = peak_source_key(filepath)
        if not key:
            return
        self._state.peak_cache[key] = peak_data
        self.peak_file_ready.emit(key, peak_data)

    @Slot(str)
    def prioritize_peak(self, source_key: str) -> None:
        worker = self.peak_build_worker
        if worker is not None and isValid(worker) and worker.isRunning():
            worker.prioritize(source_key)
