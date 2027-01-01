"""Track Layout (Phase 1) controller: trees, waveform preview, and Apply worker."""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Callable
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QDesktopServices
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QAbstractItemView,
    QMenu,
    QMessageBox,
    QTreeWidget,
    QTreeWidgetItem,
)

from sessionpreplib.audio_utils import DEFAULT_MONITOR_PAN_LAW, parse_monitor_pan_law_db
from sessionpreplib.topology import build_default_topology

from ..controls import set_action_busy
from ..settings import save_config
from ..shell import MainWindowShell
from ..state import WorkspaceState
from ..theme import COLORS
from ..tracks.table_widgets import _PHASE_ANALYSIS, _PHASE_SETUP, _PHASE_TOPOLOGY
from ..waveform.detach import WaveformDetachController
from ..waveform.panel import WaveformPanel
from ..waveform.peakcache import compose_entry_peaks, compose_multi_peaks, peak_source_key
from . import operations as ops
from .dialogs import add_output_tracks_dialog
from .page import TopologyPage

if TYPE_CHECKING:
    from ..analysis.worker import DecodedAudioCacheEntry
    from ..detail.playback import PlaybackController

log = logging.getLogger(__name__)
_MULTI_FILE_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB bounded float32 LRU cache


class TopologyController(QObject):
    """Owns Phase 1 (Track Layout) page, workers, preview audio, and routing actions."""

    open_folder_requested = Signal()
    reanalyze_requested = Signal()
    topology_edited = Signal()
    layout_applied = Signal(str)  # output_dir
    peak_prioritize_requested = Signal(str)  # source_key
    preserve_balance_toggled = Signal(bool)  # True=Preserve Mix, False=Unity/Off
    gain_staging_mode_changed = Signal(str)  # "preserve_mix" | "unity" | "off"

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        playback: PlaybackController,
        *,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._playback = playback

        self.page = TopologyPage(recursive_scan=state.recursive_scan)
        self._shell.register_phase_progress_layout(_PHASE_TOPOLOGY, self.page.main_layout)

        # Selection & scroll state
        self._sel_side: str | None = None
        self._selected_side: str | None = None
        self._syncing_scroll = False
        self._wf_expanded = True
        self._sel_timer = QTimer(self.page)
        self._sel_timer.setSingleShot(True)
        self._sel_timer.setInterval(150)
        self._sel_timer.timeout.connect(self._do_selection_changed)

        # Owned worker handles & preview cache
        self.apply_worker: Any = None
        self._pending_overwrite: tuple[str, dict[str, str]] | None = None
        self._overwrite_prompt_gen: int = 0
        self._apply_worker_gen: int = 0
        self.pending_sources: list[Any] = []
        self.audio_worker: Any = None
        self.wf_worker: Any = None
        self.resolve_worker: Any = None
        self.multi_worker: Any = None
        self.cached_audio: tuple[str, Any, Any, int] | None = None
        self._multi_file_cache: OrderedDict[str, DecodedAudioCacheEntry] = OrderedDict()
        self._multi_file_cache_bytes: int = 0
        self._multi_cache_epoch: int = 0
        self.cached_labels: list[str] | None = None
        self.cached_lane_sides: list[int | None] | None = None
        self.pending_labels: list[str] | None = None
        self.wf_request_id: int = 0
        self.wf_request_kind: str | None = None
        self.wf_peak_path: str | None = None
        self.wf_request_description: str = ""
        self._wf_preview_ready: bool = False
        self._wf_composed_peaks: Any = None
        self._wf_pending_output_entry: Any = None
        self._wf_pending_output_keys: frozenset[str] = frozenset()
        self._wf_pending_multi: tuple[str, list[tuple[Any, str, list[int] | None]]] | None = None
        self._wf_pending_multi_keys: frozenset[str] = frozenset()
        self.pending_play: bool = False
        self.detach_ctrl = WaveformDetachController(
            self.page.wf_panel,
            self.page.v_splitter,
            phase_title="Track Layout",
            on_toggle_playback=self.toggle_playback,
            parent=self,
        )

        self._connect_page_signals()

    def _connect_page_signals(self) -> None:
        p = self.page
        p.open_action.triggered.connect(self.open_folder_requested.emit)
        p.recursive_cb.toggled.connect(self._on_recursive_toggled)
        p.reanalyze_action.triggered.connect(self.reanalyze_requested.emit)
        p.reset_action.triggered.connect(self.reset_topology)
        p.add_output_action.triggered.connect(self.add_output_tracks)
        p.remove_empty_action.triggered.connect(self.remove_empty_outputs)
        p.collapse_action.triggered.connect(lambda *_: p.output_tree.collapseAll())
        p.expand_action.triggered.connect(lambda *_: p.output_tree.expandAll())
        p.balance_selector.set_mode(self._state.gain_staging_mode)
        p.balance_selector.mode_changed.connect(self.gain_staging_mode_changed.emit)
        p.balance_selector.preserve_balance_changed.connect(self.preserve_balance_toggled.emit)
        self._state.gain_staging_mode_changed.connect(p.balance_selector.set_mode)
        p.apply_action.triggered.connect(self.apply_topology)

        p.input_tree.context_menu_requested.connect(self._on_input_context_menu)
        p.output_tree.topology_modified.connect(self.notify_topology_changed)
        p.input_tree.selectionModel().selectionChanged.connect(
            lambda _sel, _desel: self._on_selection_changed("input")
        )
        p.output_tree.selectionModel().selectionChanged.connect(
            lambda _sel, _desel: self._on_selection_changed("output")
        )
        p.input_tree.verticalScrollBar().valueChanged.connect(self._on_input_scroll)

        p.wf_toggle.toggled.connect(self._on_wf_toggle)
        p.wf_panel.play_clicked.connect(self.play_preview)
        p.wf_panel.stop_clicked.connect(self.stop_preview)
        p.wf_panel.position_clicked.connect(self._on_wf_seek)
        p.wf_panel.display_mode_changed.connect(self._on_display_mode_changed)
        p.wf_panel.fft_group.triggered.connect(self._on_spec_fft_changed)
        p.wf_panel.win_group.triggered.connect(self._on_spec_window_changed)
        p.wf_panel.cmap_group.triggered.connect(self._on_spec_cmap_changed)
        p.wf_panel.floor_group.triggered.connect(self._on_spec_floor_changed)
        p.wf_panel.ceil_group.triggered.connect(self._on_spec_ceil_changed)
        p.wf_panel.spec_freq_scale_changed.connect(self._on_spec_freq_scale_changed)
        p.wf_panel.mono_fold_changed.connect(self._on_mono_fold_changed)
        p.wf_panel.mix_bands_changed.connect(self._on_mix_bands_changed)
        p.wf_panel.loop_changed.connect(self._on_loop_changed)
        p.wf_panel.loop_region_committed.connect(self._on_loop_region_committed)

    # ── Lifecycle & workspace clearing ───────────────────────────────────

    def dismiss_overwrite_prompt(
        self, *, status_message: str | None = None, restore_focus: bool = False
    ) -> None:
        """Clear any pending unverified-layout overwrite prompt and invalidate in-flight checks."""
        self._overwrite_prompt_gen += 1
        self._pending_overwrite = None
        self._shell.dismiss_status_prompt(
            status_message=status_message,
            restore_focus=restore_focus,
        )

    def clear_workspace(self) -> None:
        """Stop in-flight layout/preview workers and reset Phase 1 UI."""
        self.dismiss_overwrite_prompt()
        if self.apply_worker is not None:
            worker: Any = self.apply_worker
            self.apply_worker = None
            if isinstance(worker, QObject) and isValid(worker):
                try:
                    worker.disconnect(self)
                except RuntimeError:
                    pass
                w_any: Any = worker
                w_any.cancel()
                w_any.finished.connect(w_any.deleteLater)
                if not w_any.isRunning():
                    w_any.deleteLater()
            elif hasattr(worker, "cancel"):
                worker.cancel()
        set_action_busy(self.page.apply_action, False)
        self.begin_waveform_request("none")
        self.cancel_preview_workers()
        self.cached_audio = None
        self._multi_cache_epoch += 1
        self._multi_file_cache.clear()
        self._multi_file_cache_bytes = 0
        self.stop_preview(return_to_start=False)
        self.pending_sources = []
        self.page.wf_panel.clear_loop(emit=False)
        self.page.wf_panel.waveform.set_audio(None, 44100)
        self.page.wf_panel.play_btn.setEnabled(False)
        self.page.input_tree.clear()
        self.page.input_tree.set_source_dir(None)
        self.page.output_tree.clear()
        self.page.status_label.clear()
        self.page.apply_action.setEnabled(False)
        self.page.reanalyze_action.setEnabled(False)
        self.page.reset_action.setEnabled(False)

    def dispose(self) -> None:
        """Stop all Phase 1 background threads cleanly before window close."""
        self.cancel_preview_workers()
        self._multi_cache_epoch += 1
        self._multi_file_cache.clear()
        self._multi_file_cache_bytes = 0
        if isinstance(self.apply_worker, QThread) and isValid(self.apply_worker) and self.apply_worker.isRunning():
            cancel_apply = getattr(self.apply_worker, "cancel", None)
            if callable(cancel_apply):
                cancel_apply()
            else:
                self.apply_worker.requestInterruption()
            self.apply_worker.wait()
        self.apply_worker = None
        self.detach_ctrl.dispose()
        for worker in self.findChildren(QThread):
            if isValid(worker) and worker.isRunning():
                cancel_fn = getattr(worker, "cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
                else:
                    worker.requestInterruption()
                worker.wait()

    def set_phase_active(self, active: bool) -> None:
        """Show/hide a detached Phase 1 waveform window to follow the active phase tab."""
        if not active and self.pending_play:
            self.stop_preview(return_to_start=False)
        self.detach_ctrl.set_owner_active(active)

    def _has_pending_audio_load(self) -> bool:
        return any(w is not None for w in (self.audio_worker, self.resolve_worker, self.multi_worker))

    def _can_start_preview_play(self) -> bool:
        return self.cached_audio is not None or (self._wf_preview_ready and self._has_pending_audio_load())

    def toggle_playback(self) -> None:
        """Toggle Phase 1 preview playback, queueing playback while audio is still decoding."""
        if self._sel_timer.isActive():
            self._sel_timer.stop()
            self._do_selection_changed()
        if self._playback.is_playing or self.pending_play:
            self.stop_preview()
        elif self.cached_audio is not None or self._has_pending_audio_load():
            self.play_preview()

    @Slot(bool)
    def _on_recursive_toggled(self, checked: bool) -> None:
        self._state.recursive_scan = checked
        self._state.config.setdefault("app", {})["recursive_scan"] = checked
        save_config(self._state.config)

    # ── Populate & topology mutations ────────────────────────────────────

    def track_map(self) -> dict[str, Any]:
        """Return {filename: TrackContext} for OK original source tracks."""
        return {t.filename: t for t in self._state.topo_source_tracks if t.status == "OK"}

    def populate(self) -> None:
        """Refresh both trees from source tracks and topology."""
        if not self._state.session:
            return
        if self._state.topo_topology is None and not self.pending_sources:
            ok = [t for t in self._state.topo_source_tracks if t.status == "OK"]
            if ok:
                self._state.topo_topology = build_default_topology(self._state.topo_source_tracks)

        tmap = self.track_map()
        self.page.input_tree.populate(self._state.topo_source_tracks, self._state.topo_topology)
        self.page.output_tree.populate(self._state.topo_topology, tmap)

        n_in = sum(1 for t in self._state.topo_source_tracks if t.status == "OK")
        n_out = len(self._state.topo_topology.entries) if self._state.topo_topology else 0
        self.page.status_label.setText(f"{n_in} input \u2192 {n_out} output tracks")
        self.page.apply_action.setEnabled(n_out > 0 and self.apply_worker is None)

    def notify_topology_changed(self) -> None:
        """Refresh UI and invalidate downstream phases after a topology edit."""
        self.dismiss_overwrite_prompt()
        if self.cached_audio is not None and self.cached_audio[0].startswith("__"):
            self.cached_audio = None
        self.populate()
        if self._state.topology_dir is not None:
            self._state.topology_dir = None
            self._shell.set_phase_enabled(_PHASE_ANALYSIS, False)
            self._shell.set_phase_enabled(_PHASE_SETUP, False)
        self.topology_edited.emit()

        if self._selected_side == "input":
            file_items, channel_items = _split_tree_items(self.page.input_tree.selectedItems())
            self._update_output_highlights(file_items, channel_items)
        elif self._selected_side == "output":
            file_items, channel_items = _split_tree_items(self.page.output_tree.selectedItems())
            if file_items or channel_items:
                self._load_output_from_items(file_items, channel_items)
            else:
                self.begin_waveform_request("none")
                self.cancel_preview_workers()
                self.cached_audio = None
                self.stop_preview(return_to_start=False)
                self.page.wf_panel.waveform.set_audio(None, 44100)
                self.page.wf_panel.play_btn.setEnabled(False)
                self._selected_side = None

    # ── Apply topology ───────────────────────────────────────────────────

    def _layout_output_dir(self) -> tuple[str, str]:
        assert self._state.source_dir is not None
        app_cfg = self._state.config.get("app", {})
        output_folder = app_cfg.get("phase1_output_folder", "sp_01_tracklayout")
        output_dir = os.path.join(self._state.source_dir, output_folder)
        peaks_dir = os.path.join(output_dir, app_cfg.get("peak_cache_folder", "sp_peaks"))
        return output_dir, peaks_dir

    @Slot()
    def apply_topology(self) -> None:
        """Write channel-rerouted files to the track layout output folder."""
        if not self._state.session or not self._state.source_dir or self.apply_worker is not None:
            return
        self.dismiss_overwrite_prompt()
        self._start_apply_worker(allowed_unverified=None)

    def _start_apply_worker(self, *, allowed_unverified: dict[str, str] | None) -> None:
        assert self._state.session is not None and self._state.source_dir is not None
        self.stop_preview()
        n_entries = len(self._state.topo_topology.entries) if self._state.topo_topology else 0
        log.info("Apply topology: %d entries", n_entries)

        from ..analysis.worker import TopologyApplyWorker

        output_dir, peaks_dir = self._layout_output_dir()
        set_action_busy(self.page.apply_action, True, "Applying…")
        self.page.apply_action.setEnabled(False)
        self.page.reset_action.setEnabled(False)
        self._shell.progress_start("Applying topology\u2026")
        self._apply_worker_gen = self._overwrite_prompt_gen

        self._state.session.topology = self._state.topo_topology
        worker = TopologyApplyWorker(
            self._state.session,
            output_dir,
            source_dir=self._state.source_dir,
            peaks_dir=peaks_dir,
            source_tracks=self._state.topo_source_tracks,
            allowed_unverified=allowed_unverified,
            prompt_on_unverified=allowed_unverified is None,
        )
        worker.setParent(self)
        worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_apply_progress)
        worker.progress_value.connect(self._on_apply_progress_value)
        worker.overwrite_confirmation_required.connect(self._on_overwrite_confirmation_required)
        worker.apply_finished.connect(self._on_apply_done)
        worker.error.connect(self._on_apply_error)
        self.apply_worker = worker
        worker.start()

    @Slot(object, str, object)
    def _on_overwrite_confirmation_required(
        self, worker: Any, output_dir: str, unverified: Any
    ) -> None:
        if worker is not self.apply_worker:
            return
        worker.wait()
        self.apply_worker = None
        set_action_busy(self.page.apply_action, False)
        self.page.apply_action.setEnabled(True)
        self.page.reset_action.setEnabled(not self.pending_sources)
        self._shell.clear_progress()

        unverified_map = dict(unverified)
        if (
            not unverified_map
            or self._apply_worker_gen != self._overwrite_prompt_gen
            or self._shell.current_phase() != _PHASE_TOPOLOGY
            or not self._state.source_dir
        ):
            return
        current_dir, _peaks_dir = self._layout_output_dir()
        if os.path.realpath(current_dir) != os.path.realpath(output_dir):
            return
        self._pending_overwrite = (output_dir, unverified_map)
        prefix, highlight, suffix, tooltip, accept_desc = _format_unverified_prompt(
            output_dir, unverified_map
        )
        apply_btn = self.page.toolbar.widgetForAction(self.page.apply_action)
        self._shell.show_status_prompt(
            prefix,
            highlight,
            suffix,
            tooltip=tooltip,
            on_accept=self._confirm_overwrite_apply,
            on_cancel=self._cancel_overwrite_apply,
            accept_label="Overwrite",
            cancel_label="Cancel",
            accept_description=accept_desc,
            cancel_description="Cancel Apply and leave existing layout files untouched",
            return_focus_widget=apply_btn,
        )

    def _confirm_overwrite_apply(self) -> None:
        pending = self._pending_overwrite
        self._pending_overwrite = None
        if (
            pending is None
            or not self._state.session
            or not self._state.source_dir
            or self.apply_worker is not None
        ):
            return
        output_dir, _peaks_dir = self._layout_output_dir()
        if os.path.realpath(output_dir) != os.path.realpath(pending[0]):
            self._shell.show_status("Layout output directory changed — click Apply to re-check.")
            return
        self._start_apply_worker(allowed_unverified=pending[1])

    def _cancel_overwrite_apply(self) -> None:
        self._pending_overwrite = None
        self._shell.show_status("Apply cancelled — existing layout files were left untouched.")

    @Slot(object, str)
    def _on_apply_progress(self, worker: Any, message: str) -> None:
        if worker is not self.apply_worker:
            return
        log.debug("Apply topology: %s", message)
        self._shell.progress_message(message)

    @Slot(object, int, int)
    def _on_apply_progress_value(self, worker: Any, current: int, total: int) -> None:
        if worker is not self.apply_worker:
            return
        self._shell.progress_value(current, total)

    @Slot(object)
    def _on_apply_done(self, worker: Any) -> None:
        if worker is not self.apply_worker:
            return
        worker.wait()
        log.info("Apply topology complete")
        self.apply_worker = None
        set_action_busy(self.page.apply_action, False)
        self.page.apply_action.setEnabled(True)
        self.page.reset_action.setEnabled(not self.pending_sources)

        session = self._state.session
        assert session is not None
        errors = session.config.get("_topology_apply_errors", [])
        n_out = len(session.output_tracks)
        if errors:
            msg = f"Topology applied: {n_out} file(s) written, {len(errors)} error(s)"
            self._shell.progress_finish(msg)
            detail = "\n".join(f"\u2022 {fn}: {err}" for fn, err in errors)
            QMessageBox.warning(
                self._shell.dialog_parent(), "Apply Topology \u2014 errors", f"{msg}\n\n{detail}"
            )
        else:
            msg = f"Topology applied: {n_out} file(s) written"
            self._shell.progress_finish(msg)
        self._shell.show_status(msg)

        output_folder = self._state.config.get("app", {}).get(
            "phase1_output_folder", "sp_01_tracklayout"
        )
        assert self._state.source_dir is not None
        output_dir = os.path.join(self._state.source_dir, output_folder)
        self._state.topology_dir = output_dir

        self._shell.set_phase_enabled(_PHASE_ANALYSIS, True)
        self._shell.switch_to_phase(_PHASE_ANALYSIS)
        self.layout_applied.emit(output_dir)

    @Slot(object, str)
    def _on_apply_error(self, worker: Any, message: str) -> None:
        if worker is not self.apply_worker:
            return
        worker.wait()
        log.error("Apply topology failed: %s", message)
        self.apply_worker = None
        set_action_busy(self.page.apply_action, False)
        self.page.apply_action.setEnabled(True)
        self.page.reset_action.setEnabled(not self.pending_sources)
        self._shell.progress_fail(message)
        self._shell.show_status(f"Apply topology error: {message}")

    # ── Toolbar actions & context menu ───────────────────────────────────

    @Slot()
    def reset_topology(self) -> None:
        """Rebuild the recommended layout from the original source findings."""
        if not self._state.session or self.pending_sources:
            return
        self._state.topo_topology = build_default_topology(self._state.topo_source_tracks)
        self.notify_topology_changed()

    @Slot()
    def remove_empty_outputs(self) -> None:
        """Remove output entries that have no wired source channels."""
        if not self._state.topo_topology:
            return
        removed = ops.remove_empty_outputs(self._state.topo_topology)
        if removed:
            self.notify_topology_changed()
            self._shell.show_status(f"Removed {removed} empty output track(s)")
        else:
            self._shell.show_status("No empty output tracks to remove")

    @Slot()
    def add_output_tracks(self) -> None:
        """Create one or more empty output tracks via dialog."""
        topo = self._state.topo_topology
        if not topo:
            return
        tracks = add_output_tracks_dialog(self._shell.dialog_parent(), topo, COLORS)
        if not tracks:
            return
        for name_hint, n_channels in tracks:
            parts = name_hint.rpartition(".")
            stem = parts[0] or parts[2]
            ext = f".{parts[2]}" if parts[0] else ".wav"
            fname = ops.unique_output_name(topo, stem, ext)
            ops.new_output_file(topo, fname, n_channels)
        self.notify_topology_changed()

    @Slot(str, list, object)
    def _on_input_context_menu(self, filename: str, selected: list[str], global_pos: Any = None) -> None:
        topo = self._state.topo_topology
        if not self._state.session or not topo:
            return
        tmap = self.track_map()
        track = tmap.get(filename)
        if not track:
            return

        is_excluded = not any(
            src.input_filename == filename for entry in topo.entries for src in entry.sources
        )
        menu = QMenu(self._shell.dialog_parent())
        act_open = menu.addAction("Open Folder")
        act_open.triggered.connect(lambda _c=False, fn=filename: self._open_folder_for_file(fn))
        menu.addSeparator()

        if is_excluded:
            act = menu.addAction("Include in Session")
            act.triggered.connect(lambda _c=False, fn=filename: self._input_action(ops.include_input, fn))
        else:
            self._populate_included_input_menu(menu, filename, track, selected, tmap)

        if menu.actions() and global_pos is not None:
            menu.exec(global_pos)

    def _populate_included_input_menu(
        self, menu: QMenu, filename: str, track: Any, selected: list[str], tmap: dict[str, Any]
    ) -> None:
        act_reset = menu.addAction("Reset to Passthrough")
        act_reset.triggered.connect(
            lambda _c=False, fn=filename: self._input_action(ops.reset_to_passthrough, fn)
        )
        if track.channels >= 2:
            act_split = menu.addAction("Split to L/R Mono")
            act_split.triggered.connect(
                lambda _c=False, fn=filename: self._input_action(ops.split_stereo, fn)
            )
            dm_menu = menu.addMenu("Downmix to Mono")
            for ch in range(track.channels):
                label = {0: "Keep Left", 1: "Keep Right"}.get(ch, f"Keep Ch {ch}")
                act = dm_menu.addAction(label)
                act.triggered.connect(
                    lambda _c=False, fn=filename, c=ch: self._input_action_ch(ops.extract_channel, fn, c)
                )
            sum_act = dm_menu.addAction("Sum All Channels")
            sum_act.triggered.connect(
                lambda _c=False, fn=filename: self._input_action(ops.sum_to_mono, fn)
            )
        if len(selected) == 2:
            t_a, t_b = tmap.get(selected[0]), tmap.get(selected[1])
            if t_a and t_b and t_a.channels == 1 and t_b.channels == 1:
                menu.addSeparator()
                act_merge = menu.addAction("Merge to Stereo")
                act_merge.triggered.connect(
                    lambda _c=False, a=selected[0], b=selected[1]: self._input_action_merge(a, b)
                )
        menu.addSeparator()
        act_excl = menu.addAction("Exclude from Session")
        act_excl.triggered.connect(lambda _c=False, fn=filename: self._input_action_exclude(fn))

    def _open_folder_for_file(self, filename: str) -> None:
        if not self._state.source_dir:
            return
        filepath = os.path.join(self._state.source_dir, filename)
        if not os.path.exists(filepath):
            return
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(filepath)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", filepath])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(filepath)))

    def _input_action(self, op_fn: Callable[..., Any], filename: str) -> None:
        if not self._state.topo_topology:
            return
        op_fn(self._state.topo_topology, self.track_map(), filename)
        self.notify_topology_changed()

    def _input_action_ch(self, op_fn: Callable[..., Any], filename: str, channel: int) -> None:
        if not self._state.topo_topology:
            return
        op_fn(self._state.topo_topology, self.track_map(), filename, channel)
        self.notify_topology_changed()

    def _input_action_merge(self, left: str, right: str) -> None:
        if not self._state.topo_topology:
            return
        ops.merge_stereo(self._state.topo_topology, self.track_map(), left, right)
        self.notify_topology_changed()

    def _input_action_exclude(self, filename: str) -> None:
        if not self._state.topo_topology:
            return
        ops.exclude_input(self._state.topo_topology, filename)
        self.notify_topology_changed()

    # ── Synchronized scrolling & cross-tree selection ────────────────────

    @staticmethod
    def _get_item_at_center(tree: QTreeWidget) -> QTreeWidgetItem | None:
        viewport = tree.viewport()
        return tree.itemAt(viewport.width() // 2, viewport.height() // 2)

    @Slot()
    def _on_input_scroll(self) -> None:
        if self._syncing_scroll or not self._state.topo_topology:
            return
        item = self._get_item_at_center(self.page.input_tree)
        if not item:
            return
        data = item.data(0, Qt.ItemDataRole.UserRole)
        input_filename = data[1] if data and data[0] in ("file", "channel") else None
        if not input_filename:
            return
        target_item = self.page.output_tree.find_item_for_source(input_filename)
        if target_item:
            self._syncing_scroll = True
            self.page.output_tree.scrollToItem(target_item, QAbstractItemView.ScrollHint.PositionAtCenter)
            self._syncing_scroll = False

    def _on_selection_changed(self, side: str) -> None:
        other = self.page.output_tree if side == "input" else self.page.input_tree
        if self._selected_side != side:
            other.blockSignals(True)
            other.clearSelection()
            other.blockSignals(False)
        self._selected_side = side
        self._sel_side = side
        self._sel_timer.start()

    def _do_selection_changed(self) -> None:
        side = self._sel_side
        if not side:
            return
        tree = self.page.input_tree if side == "input" else self.page.output_tree
        items = tree.selectedItems()
        if not items:
            return
        file_items, channel_items = _split_tree_items(items)
        if side == "input":
            self._update_output_highlights(file_items, channel_items)
            self._load_input_from_items(file_items, channel_items)
        else:
            self.page.output_tree.clear_highlights()
            self._load_output_from_items(file_items, channel_items)

    def _on_wf_toggle(self, checked: bool) -> None:
        self._wf_expanded = checked
        self.page.wf_panel.set_expanded(checked)

    def _update_output_highlights(self, file_items: list[Any], channel_items: list[Any]) -> None:
        if channel_items:
            data = channel_items[0].data(0, Qt.ItemDataRole.UserRole)
            if data and data[0] == "channel":
                self.page.output_tree.highlight_usages(data[1], data[2])
                return
        if file_items:
            data = file_items[0].data(0, Qt.ItemDataRole.UserRole)
            if data and data[0] == "file":
                self.page.output_tree.highlight_usages(data[1])
                return
        self.page.output_tree.clear_highlights()

    # ── Waveform preview workers & request guards ────────────────────────

    def cancel_preview_workers(self) -> None:
        """Cancel all in-flight Phase 1 topology preview workers."""
        for attr in ("audio_worker", "wf_worker", "resolve_worker", "multi_worker"):
            worker = getattr(self, attr, None)
            setattr(self, attr, None)
            if worker is None or (isinstance(worker, QObject) and not isValid(worker)):
                continue
            cancel_fn = getattr(worker, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            for sig_name in ("completed", "error", "failed"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except RuntimeError:
                        pass

    def begin_waveform_request(
        self,
        kind: str,
        *,
        peak_path: str | None = None,
        file_count: int = 0,
        channel_count: int = 0,
        labels_count: int = 0,
        description: str = "",
    ) -> int:
        """Start a new Phase 1 waveform request and return its generation id."""
        self.wf_request_id += 1
        self.page.wf_panel.reset_mix_bands()
        self.wf_request_kind = kind
        self.wf_peak_path = peak_source_key(peak_path)
        self.wf_request_description = description
        self._wf_file_count = int(file_count)
        self.pending_color_indices: list[int] | None = None
        self._wf_preview_ready = False
        self._set_multi_badge("")
        self._wf_composed_peaks = None
        self._wf_pending_output_entry = None
        self._wf_pending_output_keys = frozenset()
        self._wf_pending_multi = None
        self._wf_pending_multi_keys = frozenset()
        self.pending_play = False
        log.debug(
            "Phase 1 waveform request #%d: kind=%s peak=%r files=%d channels=%d labels=%d %s",
            self.wf_request_id, kind, peak_path, file_count, channel_count, labels_count, description,
        )
        return self.wf_request_id

    def is_current_waveform_request(self, request_id: int | None) -> bool:
        """Return True if *request_id* still matches the active preview."""
        return request_id is None or request_id == self.wf_request_id

    def on_peak_file_done(self, source_key: str, peak_data: Any) -> None:
        """Push newly built peak data into the Phase 1 waveform preview if matching."""
        wf = self.page.wf_panel.waveform
        if self.wf_peak_path == source_key:
            wf.set_peak_data(peak_data)
            if getattr(wf, "_loading", False) and wf._display_mode != "spectrogram":
                self._wf_preview_ready = wf.set_preview_mode(
                    peak_data.channels, peak_data.total_samples, peak_data.samplerate, peak_data
                )
                if self._wf_preview_ready and not self._playback.is_playing and not self.pending_play:
                    self.page.wf_panel.play_btn.setEnabled(self._can_start_preview_play())
            return
        entry = self._wf_pending_output_entry
        if entry is not None and source_key in self._wf_pending_output_keys:
            if not all(k in self._state.peak_cache for k in self._wf_pending_output_keys):
                return
            self._wf_pending_output_entry = None
            self._wf_pending_output_keys = frozenset()
            composed = self._compose_output_peaks(entry, self.track_map())
            if composed is None:
                return
            self._wf_composed_peaks = composed
            if getattr(wf, "_loading", False):
                if wf._display_mode != "spectrogram":
                    self._wf_preview_ready = wf.set_preview_mode(
                        composed.channels, composed.total_samples, composed.samplerate, composed
                    )
                    if self._wf_preview_ready and not self._playback.is_playing and not self.pending_play:
                        self.page.wf_panel.play_btn.setEnabled(self._can_start_preview_play())
            else:
                wf.set_peak_data(composed)
            return
        pending_multi = self._wf_pending_multi
        if pending_multi is None or source_key not in self._wf_pending_multi_keys:
            return
        if not all(k in self._state.peak_cache for k in self._wf_pending_multi_keys):
            return
        self._wf_pending_multi = None
        self._wf_pending_multi_keys = frozenset()
        composed_multi = self._compose_multi_peaks(pending_multi[0], pending_multi[1])
        if composed_multi is None:
            return
        composed, preview_labels, preview_colors = composed_multi
        self._wf_composed_peaks = composed
        if getattr(wf, "_loading", False):
            if wf._display_mode != "spectrogram":
                self._wf_preview_ready = wf.set_preview_mode(
                    composed.channels, composed.total_samples, composed.samplerate, composed
                )
                if self._wf_preview_ready:
                    self.page.wf_panel.update_play_mode_channels(
                        composed.channels, labels=preview_labels, color_indices=preview_colors,
                    )
                    if len(pending_multi[1]) >= 2:
                        self._set_multi_badge(
                            f"{len(pending_multi[1])} tracks ({len(preview_labels)} ch) \u00b7 Summed monitor"
                        )
                    self.update_time_label(0)
                    if not self._playback.is_playing and not self.pending_play:
                        self.page.wf_panel.play_btn.setEnabled(self._can_start_preview_play())
        else:
            wf.set_peak_data(composed)

    def _load_input_from_items(self, file_items: list[Any], channel_items: list[Any] | None = None) -> None:
        if not file_items and not channel_items:
            return
        if channel_items and not file_items:
            self.load_multi_input(None, channel_items)
            return
        if len(file_items) == 1 and not channel_items:
            self.load_input_waveform(file_items[0].data(0, Qt.ItemDataRole.UserRole)[1])
        else:
            self.load_multi_input(file_items, channel_items)

    def load_input_waveform(self, filename: str) -> None:
        """Load waveform preview for a single input file."""
        t0 = time.perf_counter()
        self.cancel_preview_workers()
        self.stop_preview()

        track = self.track_map().get(filename)
        if not track:
            return

        request_id = self.begin_waveform_request(
            "input-file",
            peak_path=track.filepath,
            file_count=1,
            channel_count=track.channels,
            description=filename,
        )
        if self._wf_expanded:
            self.page.wf_panel.setVisible(True)
        wf = self.page.wf_panel.waveform
        key = self.wf_peak_path
        if key in self._state.peak_cache and wf._display_mode != "spectrogram":
            self._wf_preview_ready = wf.set_preview_mode(
                track.channels, track.total_samples, track.samplerate, self._state.peak_cache[key]
            )
        else:
            wf.set_loading(True)
            if key and key not in self._state.peak_cache:
                self.peak_prioritize_requested.emit(key)

        if self.cached_audio and self.cached_audio[0] == track.filepath:
            self.show_waveform(self.cached_audio[1], self.cached_audio[3], request_id=request_id)
            return

        self.cached_audio = None
        self.pending_labels = None
        self.cached_labels = None
        log.debug("[Trace] load_input_waveform setup for '%s': %.2f ms", filename, (time.perf_counter() - t0) * 1000)

        from ..analysis.worker import AudioLoadWorker

        worker = AudioLoadWorker(track, parent=self)
        self.audio_worker = worker
        self.page.wf_panel.play_btn.setEnabled(self._wf_preview_ready)
        worker.completed.connect(lambda t, fp=track.filepath, rid=request_id: self._on_audio_loaded(t, fp, rid))
        worker.error.connect(lambda msg, rid=request_id: self._on_audio_error(msg, rid))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_cached_audio_ready(self) -> None:
        if self.pending_play:
            self.pending_play = False
            self.play_preview()
        elif not self._playback.is_playing:
            self.page.wf_panel.play_btn.setEnabled(True)

    def _on_audio_loaded(self, track: Any, filepath: str, request_id: int | None = None) -> None:
        if not self.is_current_waveform_request(request_id):
            log.debug("Discarding stale phase 1 audio load for request #%s", request_id)
            return
        self.audio_worker = None
        if track.audio_data is None:
            self.stop_preview(return_to_start=False)
            self.page.wf_panel.waveform.set_loading(False)
            return
        self.cached_audio = (filepath, track.audio_data, track.audio_data, track.samplerate)
        self._on_cached_audio_ready()
        self.show_waveform(track.audio_data, track.samplerate, request_id=request_id)

    def _on_audio_error(self, message: str, request_id: int) -> None:
        if not self.is_current_waveform_request(request_id):
            return
        self.audio_worker = None
        self.pending_play = False
        self.page.wf_panel.stop_btn.setEnabled(False)
        self.page.wf_panel.play_btn.setEnabled(False)
        self.page.wf_panel.waveform.set_loading(False)
        self._shell.show_status(f"Audio load error: {message}")

    def load_multi_input(self, file_items: list[Any] | None, channel_items: list[Any] | None = None) -> None:
        """Load and stack waveforms for multiple input files or channels."""
        self.cancel_preview_workers()
        self.stop_preview()

        tmap = self.track_map()
        items = _collect_multi_input_specs(tmap, file_items, channel_items)
        if not items:
            return
        self._start_multi_worker("input", items)

    def _load_output_from_items(self, file_items: list[Any], channel_items: list[Any] | None = None) -> None:
        if not file_items and not channel_items:
            return
        if channel_items and not file_items:
            self.load_multi_output(None, channel_items)
            return
        if len(file_items) == 1 and not channel_items:
            self.load_output_waveform(file_items[0].data(0, Qt.ItemDataRole.UserRole)[1])
        else:
            self.load_multi_output(file_items, channel_items)

    def _compose_output_peaks(self, entry: Any, tmap: dict[str, Any]) -> Any:
        """Compose instant ``PeakData`` for *entry* from cached input peaks if possible."""
        source_peaks: dict[str, Any] = {}
        for src in entry.sources:
            track = tmap.get(src.input_filename)
            if track is None:
                return None
            key = peak_source_key(track.filepath)
            peaks = self._state.peak_cache.get(key) if key else None
            if peaks is None:
                return None
            source_peaks[src.input_filename] = peaks
        return compose_entry_peaks(entry, source_peaks)

    def _setup_output_preview(self, entry: Any, src_track: Any, tmap: dict[str, Any]) -> None:
        wf = self.page.wf_panel.waveform
        spec_mode = wf._display_mode == "spectrogram"
        key = self.wf_peak_path
        if src_track is not None:
            if key in self._state.peak_cache:
                if spec_mode:
                    wf.set_loading(True)
                else:
                    self._wf_preview_ready = wf.set_preview_mode(
                        src_track.channels, src_track.total_samples, src_track.samplerate, self._state.peak_cache[key]
                    )
                return
            wf.set_loading(True)
            if key:
                self.peak_prioritize_requested.emit(key)
            return

        composed = self._compose_output_peaks(entry, tmap)
        if composed is not None:
            self._wf_composed_peaks = composed
            if spec_mode:
                wf.set_loading(True)
            else:
                self._wf_preview_ready = wf.set_preview_mode(
                    composed.channels, composed.total_samples, composed.samplerate, composed
                )
            return

        wf.set_loading(True)
        if not _entry_has_unique_targets(entry):
            return
        missing: list[str] = []
        for src in entry.sources:
            track = tmap.get(src.input_filename)
            src_key = peak_source_key(track.filepath) if track is not None else None
            if not src_key:
                return
            if src_key not in self._state.peak_cache:
                missing.append(src_key)
        if missing:
            self._wf_pending_output_entry = entry
            self._wf_pending_output_keys = frozenset(missing)
            for src_key in self._wf_pending_output_keys:
                self.peak_prioritize_requested.emit(src_key)

    def load_output_waveform(self, output_filename: str) -> None:
        """Resolve and display waveform for an output entry."""
        self.cancel_preview_workers()
        self.stop_preview()

        topo = self._state.topo_topology
        if not topo or not self._state.source_dir:
            return
        entry = next((e for e in topo.entries if e.output_filename == output_filename), None)
        if entry is None:
            return

        tmap = self.track_map()
        src_track = _passthrough_source_track(entry, tmap)
        request_id = self.begin_waveform_request(
            "output-file",
            peak_path=src_track.filepath if src_track is not None else None,
            file_count=1,
            channel_count=entry.output_channels,
            description=output_filename,
        )
        if self._wf_expanded:
            self.page.wf_panel.setVisible(True)
        self._setup_output_preview(entry, src_track, tmap)

        cache_key = src_track.filepath if src_track is not None else f"__output__:{output_filename}"
        if self.cached_audio and self.cached_audio[0] == cache_key:
            self.show_waveform(self.cached_audio[1], self.cached_audio[3], request_id=request_id)
            return

        self.cached_audio = None
        self.pending_labels = None
        self.cached_labels = None

        from ..analysis.worker import TopoAudioResolveWorker

        worker = TopoAudioResolveWorker(entry, self._state.source_dir, parent=self)
        self.resolve_worker = worker
        self.page.wf_panel.play_btn.setEnabled(self._wf_preview_ready)
        worker.completed.connect(
            lambda audio, sr, ck=cache_key, rid=request_id: self._on_resolve_done(audio, sr, rid, ck)
        )
        worker.error.connect(lambda msg, rid=request_id: self._on_resolve_error(msg, rid))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_resolve_done(
        self,
        audio_data: Any,
        samplerate: int,
        request_id: int | None = None,
        cache_key: str = "__output__",
    ) -> None:
        if not self.is_current_waveform_request(request_id):
            log.debug("Discarding stale phase 1 output resolve for request #%s", request_id)
            return
        self.resolve_worker = None
        self.cached_audio = (cache_key, audio_data, audio_data, samplerate)
        self._on_cached_audio_ready()
        self.show_waveform(audio_data, samplerate, request_id=request_id)

    def _on_resolve_error(self, message: str, request_id: int) -> None:
        if not self.is_current_waveform_request(request_id):
            return
        self.resolve_worker = None
        self.pending_play = False
        self._wf_pending_output_entry = None
        self._wf_pending_output_keys = frozenset()
        self.page.wf_panel.stop_btn.setEnabled(False)
        self.page.wf_panel.play_btn.setEnabled(False)
        self.page.wf_panel.waveform.set_loading(False)
        self._shell.show_status(f"Preview error: {message}")

    def load_multi_output(self, file_items: list[Any] | None, channel_items: list[Any] | None = None) -> None:
        """Load and stack waveforms for multiple output entries."""
        self.cancel_preview_workers()
        self.stop_preview()

        topo = self._state.topo_topology
        if not topo or not self._state.source_dir:
            return
        items = _collect_multi_output_specs(topo, file_items, channel_items)
        if not items:
            return
        self._start_multi_worker("output", items)

    def _compose_multi_peaks(
        self,
        side: str,
        items: list[tuple[Any, str, list[int] | None]],
    ) -> tuple[Any, list[str], list[int]] | None:
        """Compose instant stacked ``PeakData`` + lane labels & hue indices from cached peaks."""
        tmap = self.track_map() if side == "output" else {}
        sources: list[tuple[Any, list[int] | None]] = []
        labels: list[str] = []
        color_indices: list[int] = []
        for trk_idx, (target, name, ch_keep) in enumerate(items):
            if side == "input":
                key = peak_source_key(target)
                peaks = self._state.peak_cache.get(key) if key else None
            else:
                peaks = self._compose_output_peaks(target, tmap)
            if peaks is None:
                return None
            sources.append((peaks, ch_keep))
            ch_labels = WaveformPanel.format_track_channel_labels(name, peaks.channels, ch_keep)
            labels.extend(ch_labels)
            color_indices.extend([trk_idx] * len(ch_labels))
        composed = compose_multi_peaks(sources)
        return (composed, labels, color_indices) if composed is not None else None

    def _collect_missing_multi_peak_keys(
        self,
        side: str,
        items: list[tuple[Any, str, list[int] | None]],
    ) -> list[str] | None:
        """Return missing peak cache keys when all selected items are peak-composable."""
        tmap = self.track_map() if side == "output" else {}
        missing: list[str] = []
        seen: set[str] = set()
        for target, _name, _ch_keep in items:
            if side == "input":
                key = peak_source_key(target)
                if not key:
                    return None
                if key not in self._state.peak_cache and key not in seen:
                    seen.add(key)
                    missing.append(key)
                continue
            if not _entry_has_unique_targets(target):
                return None
            for src in target.sources:
                track = tmap.get(src.input_filename)
                src_key = peak_source_key(track.filepath) if track is not None else None
                if not src_key:
                    return None
                if src_key not in self._state.peak_cache and src_key not in seen:
                    seen.add(src_key)
                    missing.append(src_key)
        return missing

    def _setup_multi_preview(
        self,
        side: str,
        items: list[tuple[Any, str, list[int] | None]],
    ) -> None:
        wf = self.page.wf_panel.waveform
        spec_mode = wf._display_mode == "spectrogram"
        composed_multi = self._compose_multi_peaks(side, items)
        if composed_multi is not None:
            composed, preview_labels, preview_colors = composed_multi
            self._wf_composed_peaks = composed
            if spec_mode:
                wf.set_loading(True)
            else:
                self._wf_preview_ready = wf.set_preview_mode(
                    composed.channels, composed.total_samples, composed.samplerate, composed
                )
                if self._wf_preview_ready:
                    self.page.wf_panel.update_play_mode_channels(
                        composed.channels, labels=preview_labels, color_indices=preview_colors,
                    )
                    if len(items) >= 2:
                        self._set_multi_badge(
                            f"{len(items)} tracks ({len(preview_labels)} ch) \u00b7 Summed monitor"
                        )
                    self.update_time_label(0)
            return
        wf.set_loading(True)
        missing = self._collect_missing_multi_peak_keys(side, items)
        if missing:
            self._wf_pending_multi = (side, list(items))
            self._wf_pending_multi_keys = frozenset(missing)
            for src_key in missing:
                self.peak_prioritize_requested.emit(src_key)

    def _start_multi_worker(self, side: str, items: list[tuple[Any, str, list[int] | None]]) -> None:
        request_id = self.begin_waveform_request(
            f"{side}-multi",
            file_count=len(items),
            channel_count=sum(len(item[2]) if item[2] is not None else 0 for item in items),
            description=", ".join(item[1] for item in items[:4]),
        )
        if self._wf_expanded:
            self.page.wf_panel.setVisible(True)
        self.cached_audio = None
        self.pending_labels = None
        self.cached_labels = None
        self.cached_lane_sides = None
        self._setup_multi_preview(side, items)

        from ..analysis.worker import TopoMultiAudioWorker

        pan_law_db = parse_monitor_pan_law_db(
            self._state.config.get("app", {}).get("monitor_pan_law_db", DEFAULT_MONITOR_PAN_LAW)
        )
        cache_epoch = self._multi_cache_epoch
        worker = TopoMultiAudioWorker(
            items,
            side,
            self._state.source_dir or "",
            parent=self,
            pan_law_db=pan_law_db,
            file_cache=dict(self._multi_file_cache),
        )
        self.multi_worker = worker
        self.page.wf_panel.play_btn.setEnabled(self._wf_preview_ready)
        def _handle_multi_done(
            display: Any,
            playback: Any,
            sr: int,
            labels: list[str],
            rid: int = request_id,
            w: Any = worker,
            ep: int = cache_epoch,
        ) -> None:
            if self.is_current_waveform_request(rid):
                self.pending_color_indices = list(w.lane_color_indices)
            self.on_multi_done(
                display,
                playback,
                sr,
                labels,
                rid,
                lane_sides=list(w.lane_sides),
                applied_gain_db=w.applied_gain_db,
                newly_decoded=dict(w.newly_decoded),
                cache_hits=list(w.cache_hits),
                cache_epoch=ep,
            )

        worker.completed.connect(_handle_multi_done)
        worker.error.connect(lambda msg, rid=request_id: self._on_multi_error(msg, rid))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _update_multi_file_cache(
        self,
        newly_decoded: dict[str, DecodedAudioCacheEntry] | None,
        *,
        cache_hits: list[str] | None = None,
        cache_epoch: int | None = None,
    ) -> None:
        if cache_epoch is not None and cache_epoch != self._multi_cache_epoch:
            return
        for key in cache_hits or ():
            if key in self._multi_file_cache:
                self._multi_file_cache.move_to_end(key)
        for key, entry in (newly_decoded or {}).items():
            nbytes = int(entry.data.nbytes)
            if nbytes > _MULTI_FILE_CACHE_MAX_BYTES:
                continue
            prev = self._multi_file_cache.pop(key, None)
            if prev is not None:
                self._multi_file_cache_bytes -= int(prev.data.nbytes)
            self._multi_file_cache[key] = entry
            self._multi_file_cache_bytes += nbytes
        while self._multi_file_cache_bytes > _MULTI_FILE_CACHE_MAX_BYTES and self._multi_file_cache:
            _old_key, old_entry = self._multi_file_cache.popitem(last=False)
            self._multi_file_cache_bytes -= int(old_entry.data.nbytes)

    def on_multi_done(
        self,
        display_audio: Any,
        playback_audio: Any,
        samplerate: int,
        labels: list[str],
        request_id: int | None = None,
        *,
        lane_sides: list[int | None] | None = None,
        applied_gain_db: float | None = None,
        newly_decoded: dict[str, DecodedAudioCacheEntry] | None = None,
        cache_hits: list[str] | None = None,
        cache_epoch: int | None = None,
    ) -> None:
        self._update_multi_file_cache(newly_decoded, cache_hits=cache_hits, cache_epoch=cache_epoch)
        if not self.is_current_waveform_request(request_id):
            log.debug("Discarding stale phase 1 multi-load for request #%s", request_id)
            return
        self.multi_worker = None
        self.cached_audio = ("__multi__", display_audio, playback_audio, samplerate)
        self.cached_labels = labels
        self.cached_lane_sides = lane_sides
        n_tracks = getattr(self, "_wf_file_count", 0)
        if n_tracks >= 2:
            self._set_multi_badge(f"{n_tracks} tracks ({len(labels)} ch) \u00b7 Summed monitor")
        else:
            self._set_multi_badge("")
        if applied_gain_db is not None and abs(applied_gain_db) >= 0.05:
            pan_law = parse_monitor_pan_law_db(
                self._state.config.get("app", {}).get("monitor_pan_law_db", DEFAULT_MONITOR_PAN_LAW)
            )
            self._shell.show_status(
                f"Multi-track preview: {len(labels)} ch "
                f"({pan_law:g} dB pan law, {applied_gain_db:+.1f} dB monitor trim)"
            )
        self._on_cached_audio_ready()
        self.show_waveform(display_audio, samplerate, labels=labels, request_id=request_id)

    def _set_multi_badge(self, text: str) -> None:
        badge = getattr(self.page, "multi_badge_label", None)
        if badge is None:
            return
        wanted = bool(text)
        badge.setText(text)
        badge.setProperty("wantedVisible", wanted)
        badge.setVisible(wanted and self.page.wf_panel.is_expanded())

    def _on_multi_error(self, message: str, request_id: int) -> None:
        if not self.is_current_waveform_request(request_id):
            return
        self.multi_worker = None
        self.pending_play = False
        self._wf_pending_multi = None
        self._wf_pending_multi_keys = frozenset()
        self.page.wf_panel.stop_btn.setEnabled(False)
        self.page.wf_panel.play_btn.setEnabled(False)
        self.page.wf_panel.waveform.set_loading(False)
        self._shell.show_status(f"Multi-track load error: {message}")

    def show_waveform(
        self,
        audio_data: Any,
        samplerate: int,
        labels: list[str] | None = None,
        request_id: int | None = None,
    ) -> None:
        """Run WaveformLoadWorker and display result."""
        if not self.is_current_waveform_request(request_id):
            log.debug("Skipping stale phase 1 waveform setup for request #%s", request_id)
            return
        if (
            audio_data is None
            or getattr(audio_data, "size", None) == 0
            or (isinstance(audio_data, list) and not audio_data)
        ):
            self.page.wf_panel.waveform.set_loading(False)
            return

        if self._wf_expanded:
            self.page.wf_panel.setVisible(True)
        wf = self.page.wf_panel.waveform
        need_spec = wf._display_mode == "spectrogram"
        if need_spec or not self._wf_preview_ready:
            wf.set_loading(True)
        self.pending_labels = labels
        self._cancel_wf_worker()

        rid = self.wf_request_id if request_id is None else request_id
        from ..waveform.compute import WaveformLoadWorker

        worker = WaveformLoadWorker(
            audio_data,
            samplerate,
            0,
            spec_n_fft=wf.spec_n_fft,
            spec_window=wf.spec_window,
            spec_freq_scale=wf.spec_freq_scale,
            compute_spectrogram=need_spec,
            parent=self,
        )
        self.wf_worker = worker
        worker.completed.connect(lambda result, r=rid: self._on_wf_loaded(result, r))
        worker.failed.connect(lambda msg, r=rid: self._on_wf_error(msg, r))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _cancel_wf_worker(self) -> None:
        worker = self.wf_worker
        self.wf_worker = None
        if worker is None or (isinstance(worker, QObject) and not isValid(worker)):
            return
        cancel_fn = getattr(worker, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
        for sig_name in ("completed", "failed"):
            sig = getattr(worker, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect()
                except RuntimeError:
                    pass

    def _on_wf_error(self, message: str, request_id: int | None = None) -> None:
        if not self.is_current_waveform_request(request_id):
            return
        self.wf_worker = None
        self.cached_audio = None
        if self._playback.is_playing or self.pending_play:
            self.stop_preview(return_to_start=False)
        self.page.wf_panel.play_btn.setEnabled(False)
        self.page.wf_panel.waveform.set_loading(False)
        self._shell.show_status(f"Waveform error: {message}")

    def _on_wf_loaded(self, result: dict[str, Any], request_id: int | None = None) -> None:
        if not self.is_current_waveform_request(request_id):
            log.debug("Discarding stale phase 1 waveform result for request #%s", request_id)
            return
        self.wf_worker = None
        wf = self.page.wf_panel.waveform
        preserve_view = (
            self._wf_preview_ready
            and wf._num_channels == len(result["channels"])
            and wf._total_samples == result["total_samples"]
            and wf._samplerate == result["samplerate"]
        )
        self._wf_preview_ready = False
        wf.set_precomputed(result, preserve_view=preserve_view)
        key = self.wf_peak_path
        if self._wf_composed_peaks is not None:
            wf.set_peak_data(self._wf_composed_peaks)
        elif key in self._state.peak_cache:
            wf.set_peak_data(self._state.peak_cache[key])
        elif key:
            self.peak_prioritize_requested.emit(key)
        self.page.wf_panel.update_play_mode_channels(
            len(result["channels"]),
            labels=self.pending_labels,
            color_indices=getattr(self, "pending_color_indices", None),
        )
        self.page.wf_panel.play_btn.setEnabled(not self._playback.is_playing and not self.pending_play)
        self.update_time_label(wf._cursor_sample if (preserve_view or self._playback.is_playing) else 0)

    # ── Spectrogram & playback slots ─────────────────────────────────────

    @Slot(str)
    def _on_display_mode_changed(self, mode: str) -> None:
        if mode != "spectrogram":
            return
        if any(w is not None for w in (self.audio_worker, self.resolve_worker, self.multi_worker)):
            self._wf_preview_ready = False
            self.page.wf_panel.waveform.set_loading(True)
            return
        if self.cached_audio and self.page.wf_panel.waveform._spec_renderer._spec_db is None:
            self.show_waveform(self.cached_audio[1], self.cached_audio[3], labels=self.pending_labels)

    @Slot(QAction)
    def _on_spec_fft_changed(self, action: QAction) -> None:
        self.page.wf_panel.waveform.set_spec_fft(int(action.data()))

    @Slot(QAction)
    def _on_spec_window_changed(self, action: QAction) -> None:
        self.page.wf_panel.waveform.set_spec_window(action.data())

    @Slot(QAction)
    def _on_spec_cmap_changed(self, action: QAction) -> None:
        self.page.wf_panel.waveform.set_colormap(action.data())

    @Slot(QAction)
    def _on_spec_floor_changed(self, action: QAction) -> None:
        self.page.wf_panel.waveform.set_spec_db_floor(float(action.data()))

    @Slot(QAction)
    def _on_spec_ceil_changed(self, action: QAction) -> None:
        self.page.wf_panel.waveform.set_spec_db_ceil(float(action.data()))

    @Slot(str)
    def _on_spec_freq_scale_changed(self, scale: str) -> None:
        wf = self.page.wf_panel.waveform
        wf.set_spec_freq_scale(scale, recompute=(wf._display_mode == "spectrogram"))

    @Slot(bool)
    def _on_mono_fold_changed(self, enabled: bool) -> None:
        if self._shell.current_phase() == 0 and self._playback is not None:
            setter = getattr(self._playback, "set_mono_fold", None)
            if callable(setter):
                setter(enabled)

    @Slot(object)
    def _on_mix_bands_changed(self, state: Any) -> None:
        if self._shell.current_phase() == 0 and self._playback is not None:
            setter = getattr(self._playback, "set_mix_bands", None)
            if callable(setter):
                setter(state)

    @Slot(object)
    def _on_loop_changed(self, _state: Any) -> None:
        if self._shell.current_phase() == 0 and self._playback is not None:
            setter = getattr(self._playback, "set_loop_range", None)
            if callable(setter):
                setter(self.page.wf_panel.effective_loop_samples())

    @Slot(int)
    def _on_loop_region_committed(self, loop_start: int) -> None:
        self.update_time_label(loop_start)
        if self._shell.current_phase() == 0 and self._playback.is_playing and self.cached_audio is not None:
            self.stop_preview(return_to_start=False)
            self.page.wf_panel.waveform.set_cursor(loop_start)
            self.play_preview()

    def on_monitor_pan_law_changed(self) -> None:
        """Refresh active or in-flight multi-track preview audio when pan law changes."""
        has_active_multi = (
            self.cached_audio is not None and self.cached_audio[0] == "__multi__"
        ) or self.multi_worker is not None
        if has_active_multi and self._selected_side in ("input", "output"):
            self.cached_audio = None
            self.cached_lane_sides = None
            self._sel_side = self._selected_side
            self._do_selection_changed()

    @Slot()
    def play_preview(self) -> None:
        if self._sel_timer.isActive():
            self._sel_timer.stop()
            self._do_selection_changed()
        if not self.cached_audio:
            if self._has_pending_audio_load():
                self.pending_play = True
                self.page.wf_panel.play_btn.setEnabled(False)
                self.page.wf_panel.stop_btn.setEnabled(True)
                self._shell.show_status("Preparing playback\u2026")
            return
        self.pending_play = False
        _, display_audio, playback_audio, samplerate = self.cached_audio
        self.stop_preview(return_to_start=False)
        cursor = self.page.wf_panel.waveform._cursor_sample
        start = self.page.wf_panel.resolve_play_start(cursor)
        if start != cursor:
            self.page.wf_panel.waveform.set_cursor(start)
            self.update_time_label(start)
        mode, channel = self.page.wf_panel.play_route
        mono_fold = self.page.wf_panel.mono_fold
        mix_bands = self.page.wf_panel.mix_band_state
        loop_range = self.page.wf_panel.effective_loop_samples()
        if (
            isinstance(display_audio, list)
            and mode == "channel_as_is"
            and channel is not None
            and 0 <= channel < len(display_audio)
        ):
            import numpy as np

            lane = np.asarray(display_audio[channel], dtype=np.float64)
            side = (
                self.cached_lane_sides[channel]
                if self.cached_lane_sides is not None and channel < len(self.cached_lane_sides)
                else None
            )
            if side in (0, 1):
                stereo = np.zeros((lane.shape[0], 2), dtype=np.float64)
                stereo[:, side] = lane
                self._playback.play(
                    stereo,
                    samplerate,
                    start,
                    mode="channel_as_is",
                    channel=side,
                    mono_fold=mono_fold,
                    mix_bands=mix_bands,
                    loop_range=loop_range,
                )
            else:
                self._playback.play(
                    lane,
                    samplerate,
                    start,
                    mode="mono",
                    channel=None,
                    mix_bands=mix_bands,
                    loop_range=loop_range,
                )
        else:
            self._playback.play(
                playback_audio,
                samplerate,
                start,
                mode=mode,
                channel=channel,
                mono_fold=mono_fold,
                mix_bands=mix_bands,
                loop_range=loop_range,
            )
        if self._playback.is_playing:
            self.page.wf_panel.play_btn.setEnabled(False)
            self.page.wf_panel.stop_btn.setEnabled(True)

    @Slot()
    def stop_preview(self, *, return_to_start: bool = True) -> None:
        self.pending_play = False
        was_playing = self._playback.is_playing
        start_sample = self._playback.play_start_sample
        self._playback.stop()
        self.page.wf_panel.stop_btn.setEnabled(False)
        self.page.wf_panel.play_btn.setEnabled(self._can_start_preview_play())
        if was_playing and return_to_start:
            self.page.wf_panel.waveform.set_cursor(start_sample)
            self.update_time_label(start_sample)

    @Slot(int)
    def _on_wf_seek(self, sample: int) -> None:
        if self._playback.is_playing:
            self.stop_preview(return_to_start=False)
        self.update_time_label(sample)

    def update_time_label(self, current_sample: int) -> None:
        if self.cached_audio:
            _, display_audio, _playback, sr = self.cached_audio
            if display_audio is None:
                total = 0
            elif isinstance(display_audio, list):
                total = display_audio[0].shape[0] if display_audio else 0
            else:
                total = display_audio.shape[0]
        else:
            wf = self.page.wf_panel.waveform
            total = wf._total_samples
            sr = wf._samplerate
            if total <= 0 or sr <= 0:
                return
        self.page.wf_panel.set_time_readout(current_sample, total, sr, show_samples=False)


def _entry_has_unique_targets(entry: Any) -> bool:
    """Return True when *entry* routes at most one source channel to each output channel."""
    out_ch = entry.output_channels
    if out_ch <= 0 or not entry.sources:
        return False
    seen: set[int] = set()
    for src in entry.sources:
        for route in src.routes:
            if not 0 <= route.target_channel < out_ch or route.target_channel in seen:
                return False
            seen.add(route.target_channel)
    return True


def _passthrough_source_track(entry: Any, track_map: dict[str, Any]) -> Any | None:
    """Return the single source ``TrackContext`` when *entry* is an exact 1:1 unity passthrough."""
    if len(entry.sources) != 1 or entry.output_channels <= 0:
        return None
    src = entry.sources[0]
    track = track_map.get(src.input_filename)
    if track is None or track.channels != entry.output_channels or len(src.routes) != entry.output_channels:
        return None
    targets = {
        r.target_channel
        for r in src.routes
        if r.source_channel == r.target_channel and r.gain == 1.0
    }
    return track if targets == set(range(entry.output_channels)) else None


def _split_tree_items(items: list[QTreeWidgetItem]) -> tuple[list[QTreeWidgetItem], list[QTreeWidgetItem]]:
    file_items: list[QTreeWidgetItem] = []
    channel_items: list[QTreeWidgetItem] = []
    for it in items:
        data = it.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            continue
        if data[0] == "file":
            file_items.append(it)
        elif data[0] == "channel":
            channel_items.append(it)
    return file_items, channel_items


def _collect_multi_input_specs(
    track_map: dict[str, Any],
    file_items: list[Any] | None,
    channel_items: list[Any] | None,
) -> list[tuple[Any, str, list[int] | None]]:
    items: list[tuple[Any, str, list[int] | None]] = []
    for fi in file_items or []:
        data = fi.data(0, Qt.ItemDataRole.UserRole)
        if not data or data[0] != "file":
            continue
        track = track_map.get(data[1])
        if track:
            items.append((track.filepath, os.path.splitext(data[1])[0], None))
    ch_map: dict[str, list[int]] = {}
    for ci in channel_items or []:
        data = ci.data(0, Qt.ItemDataRole.UserRole)
        if data and data[0] == "channel":
            ch_map.setdefault(data[1], []).append(data[2])
    for filename, channels in ch_map.items():
        track = track_map.get(filename)
        if track:
            items.append((track.filepath, os.path.splitext(filename)[0], sorted(channels)))
    return items


def _collect_multi_output_specs(
    topo: Any,
    file_items: list[Any] | None,
    channel_items: list[Any] | None,
) -> list[tuple[Any, str, list[int] | None]]:
    entry_map = {e.output_filename: e for e in topo.entries}
    items: list[tuple[Any, str, list[int] | None]] = []
    for fi in file_items or []:
        data = fi.data(0, Qt.ItemDataRole.UserRole)
        if not data or data[0] != "file":
            continue
        entry = entry_map.get(data[1])
        if entry:
            items.append((entry, os.path.splitext(data[1])[0], None))
    ch_map: dict[str, list[int]] = {}
    for ci in channel_items or []:
        data = ci.data(0, Qt.ItemDataRole.UserRole)
        if data and data[0] == "channel":
            ch_map.setdefault(data[1], []).append(data[2])
    for out_fn, channels in ch_map.items():
        entry = entry_map.get(out_fn)
        if entry:
            items.append((entry, os.path.splitext(out_fn)[0], sorted(channels)))
    return items


def _format_unverified_prompt(
    output_dir: str, unverified: dict[str, str]
) -> tuple[str, str, str, str, str]:
    """Build unified status-bar prompt parts, tooltip, and accessible description."""
    folder = os.path.basename(os.path.normpath(output_dir)) or output_dir
    names = sorted(unverified.keys())
    first = names[0]
    count = len(names)
    if count == 1:
        prefix = f"1 existing file in {folder}/ could not be verified ("
        suffix = "). Overwrite it?"
        accept_desc = f"Overwrite 1 unverified file ({first}) in {folder}/"
    else:
        prefix = f"{count} existing files in {folder}/ could not be verified (first: "
        suffix = "). Overwrite them?"
        accept_desc = f"Overwrite {count} unverified files in {folder}/"

    shown = names[:20]
    lines = [
        f"Folder: {output_dir}",
        (
            "These target files were not recorded in .sessionprep-layout.json or changed on disk. "
            "Only the listed target files will be overwritten; unrelated files in that folder "
            "will not be touched."
        ),
        *(f"\u2022 {name}" for name in shown),
    ]
    if count > len(shown):
        lines.append(f"\u2026 and {count - len(shown)} more")
    return prefix, first, suffix, "\n".join(lines), accept_desc
