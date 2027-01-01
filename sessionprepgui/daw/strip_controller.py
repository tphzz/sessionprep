"""Phase 3 Strip Silence live waveform preview, table cell, and playback controller."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import threading
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMenu
from shiboken6 import isValid
import soundfile as sf

from sessionpreplib.monitor import DEFAULT_MONITOR_PAN_LAW, parse_monitor_pan_law_db
from sessionpreplib.daw_processors.ardour_signal_flow import resolve_ardour_track_staging
from sessionpreplib.daw_processors.cubase_signal_flow import resolve_cubase_track_staging
from sessionpreplib.daw_processors.dawproject_signal_flow import resolve_dawproject_track_staging
from sessionpreplib.daw_processors.protools_ptx import resolve_protools_track_staging
from sessionpreplib.daw_processors.logic_signal_flow import resolve_logic_track_staging
from sessionpreplib.daw_processors.reaper_signal_flow import resolve_reaper_track_staging
from sessionpreplib.daw_processors.studiopro_signal_flow import resolve_studiopro_track_staging
from sessionpreplib.signal_flow import (
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    TRACK_GAIN_METHOD_CLIP,
    TRACK_GAIN_METHOD_TRIM,
    resolve_effective_gain_mode,
)
from sessionpreplib.strip_silence import (
    STRIP_OVERRIDE_CUSTOM,
    STRIP_OVERRIDE_FOLLOW,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_FORCE_ON,
    STRIP_REF_POST_GAIN,
    STRIP_SCOPE_GROUP_OPT_IN,
    STRIP_SCOPE_OFF,
    ResolvedTrackStrip,
    StripPeakEnvelope,
    StripRegion,
    StripSilenceParams,
    StripSilenceResult,
    compute_peak_envelope,
    compute_peak_envelope_for_file,
    compute_strip_regions_from_envelope,
    default_group_strip_silence,
    merge_kept_regions,
    resolve_track_strip_decision,
)

from ..theme import COLORS
from ..tracks.table_widgets import _PHASE_SETUP, _SortableItem
from ..waveform.compute import WaveformLoadWorker
from ..waveform.detach import WaveformDetachController
from ..waveform.panel import WaveformPanel
from ..waveform.peakcache import compose_multi_peaks, peak_source_key
from .capabilities import coerce_gui_daw_config
from .gap_mode_selector import GAP_MODE_PLAY, GAP_MODE_SKIP, GAP_MODE_STOP
from .strip_multi import (
    Phase3MultiAudioWorker,
    Phase3MultiBundle,
    build_multi_monitor_mix,
    build_solo_lane_audio,
    synthetic_merged_result,
)

if TYPE_CHECKING:
    from ..detail.playback import PlaybackController
    from ..shell import MainWindowShell
    from ..state import WorkspaceState
    from .page import SessionAssemblyPage

log = logging.getLogger(__name__)

_MAX_ENVELOPE_CACHE = 128
_MAX_AUDIO_CACHE_BYTES = 128 * 1024 * 1024
_STRIP_COL = 5


def next_kept_playback_sample(sample: int, regions: tuple[StripRegion, ...]) -> int | None:
    """Return jump sample if *sample* falls in a stripped gap, ``-1`` past end, else ``None``."""
    if not regions:
        return None
    for reg in regions:
        if reg.start_sample <= sample < reg.end_sample:
            return None
        if reg.start_sample > sample:
            return reg.start_sample
    return -1


def active_clip_end_sample(sample: int, regions: tuple[StripRegion, ...]) -> int | None:
    """Return ``end_sample`` of the kept region containing *sample*, or ``None`` if in a gap."""
    for reg in regions:
        if reg.start_sample <= sample < reg.end_sample:
            return reg.end_sample
        if reg.start_sample > sample:
            return None
    return None


def resolve_playback_start(
    sample: int, regions: tuple[StripRegion, ...], gap_mode: str
) -> tuple[int, int | None]:
    """Return ``(start_sample, stop_boundary_or_None)`` for Play under *gap_mode*."""
    if gap_mode == GAP_MODE_PLAY or not regions:
        return sample, None
    jump = next_kept_playback_sample(sample, regions)
    if jump == -1:
        start = regions[0].start_sample
    elif jump is not None:
        start = jump
    else:
        start = sample
    clip_end = active_clip_end_sample(start, regions) if gap_mode == GAP_MODE_STOP else None
    return start, clip_end


def first_kept_sample_in_loop(
    regions: tuple[StripRegion, ...], loop_bounds: tuple[int, int]
) -> int | None:
    """Return the earliest kept sample overlapping ``[loop_start, loop_end)``, or ``None``."""
    ls, le = loop_bounds
    for reg in regions:
        if reg.end_sample <= ls:
            continue
        if reg.start_sample >= le:
            return None
        return max(ls, reg.start_sample)
    return None


def next_kept_sample_in_loop(
    sample: int, regions: tuple[StripRegion, ...], loop_bounds: tuple[int, int]
) -> int | None:
    """Return skip destination inside ``[loop_start, loop_end)``, ``-1`` if none, or ``None`` if kept."""
    ls, le = loop_bounds
    first = first_kept_sample_in_loop(regions, loop_bounds)
    if first is None:
        return -1
    if sample >= le:
        return first
    jump = next_kept_playback_sample(sample, regions)
    if jump is None:
        return None
    if jump == -1 or jump >= le:
        return first
    return jump


def resolve_looped_playback_start(
    sample: int,
    regions: tuple[StripRegion, ...],
    gap_mode: str,
    loop_bounds: tuple[int, int] | None,
) -> tuple[int | None, int | None]:
    """Resolve ``(start_or_None, clip_end_or_None)`` combining Strip Silence gap mode and loop bounds."""
    if loop_bounds is None:
        return resolve_playback_start(sample, regions, gap_mode)
    ls, le = loop_bounds
    candidate = ls if sample >= le else sample
    if gap_mode == GAP_MODE_PLAY or not regions:
        return candidate, None
    if gap_mode == GAP_MODE_SKIP:
        jump = next_kept_sample_in_loop(candidate, regions, loop_bounds)
        if jump == -1:
            return None, None
        return (candidate if jump is None else jump), None
    # GAP_MODE_STOP: honor pre-roll/in-loop clip end when <= loop_end; never jump backward outside loop.
    jump = next_kept_playback_sample(candidate, regions)
    if jump == -1 or (jump is not None and jump >= le):
        first = first_kept_sample_in_loop(regions, loop_bounds)
        if first is None:
            return None, None
        start = first
    else:
        start = candidate if jump is None else jump
    clip_end = active_clip_end_sample(start, regions)
    return start, (clip_end if (clip_end is not None and clip_end <= le) else None)


def _safe_mtime_ns(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def _build_fast_waveform_result(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Build WaveformWidget precomputed payload without computing a 2-second mel spectrogram."""
    channels = [audio[:, c] for c in range(audio.shape[1])] if audio.ndim == 2 else [audio]
    total = int(audio.shape[0])
    peak_sample, peak_channel, peak_db, peak_amp = 0, 0, float("-inf"), 0.0
    if total > 0 and channels:
        best_abs = -1.0
        for ch_idx, ch in enumerate(channels):
            p_max = int(np.argmax(ch))
            p_min = int(np.argmin(ch))
            v_max, v_min = float(ch[p_max]), float(ch[p_min])
            pos, val = (p_min, v_min) if abs(v_min) > abs(v_max) else (p_max, v_max)
            if abs(val) > best_abs:
                best_abs = abs(val)
                peak_sample, peak_channel, peak_amp = pos, ch_idx, val
        if best_abs > 0.0:
            peak_db = float(20.0 * np.log10(best_abs))
    return {
        "channels": channels,
        "total_samples": total,
        "samplerate": sr,
        "rms_window_samples": 0,
        "peak_sample": peak_sample,
        "peak_channel": peak_channel,
        "peak_db": peak_db,
        "peak_amplitude": peak_amp,
        "rms_cumsums": [],
        "rms_max_sample": -1,
        "rms_max_db": float("-inf"),
        "rms_max_amplitude": 0.0,
        "spec_db": None,
    }


class _StripEnvelopeWorker(QThread):
    """Background worker computing compact 1 ms peak envelopes concurrently for Phase 3 tracks."""

    envelope_ready = Signal(int, str, object, object)

    def __init__(self, generation: int, jobs: list[tuple[str, int]], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._generation = generation
        self._jobs = list(jobs)
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Request thread-safe cancellation across the worker pool."""
        self._cancelled.set()
        self.requestInterruption()

    def _compute_one(self, filepath: str, mtime_ns: int) -> tuple[str, int, StripPeakEnvelope | None]:
        if self._cancelled.is_set():
            return filepath, mtime_ns, None
        try:
            return filepath, mtime_ns, compute_peak_envelope_for_file(filepath)
        except Exception as exc:
            log.debug("Strip Silence envelope skipped for %s: %s", filepath, exc)
            return filepath, mtime_ns, None

    def run(self) -> None:
        if not self._jobs or self._cancelled.is_set():
            return
        if len(self._jobs) == 1:
            fp, mt, env = self._compute_one(*self._jobs[0])
            if env is not None and not self._cancelled.is_set():
                self.envelope_ready.emit(self._generation, fp, mt, env)
            return
        workers = min(6, max(2, os.cpu_count() or 4), len(self._jobs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._compute_one, fp, mt) for fp, mt in self._jobs]
            for fut in as_completed(futures):
                if self._cancelled.is_set():
                    for pending in futures:
                        pending.cancel()
                    return
                fp, mt, env = fut.result()
                if env is not None and not self._cancelled.is_set():
                    self.envelope_ready.emit(self._generation, fp, mt, env)


class _Phase3AudioWorker(QThread):
    """Background audio reader + fast waveform prep for Phase 3 expandable waveform preview."""

    loaded = Signal(int, str, object, object, int, object, object)
    failed = Signal(int, str)

    def __init__(
        self, request_id: int, filepath: str, mtime_ns: int, *, need_envelope: bool, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._request_id = request_id
        self._filepath = filepath
        self._mtime_ns = mtime_ns
        self._need_envelope = need_envelope

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            audio, sr = sf.read(self._filepath, dtype="float32", always_2d=True)
            if self.isInterruptionRequested():
                return
            env = compute_peak_envelope(audio, int(sr)) if self._need_envelope else None
            if self.isInterruptionRequested():
                return
            wf_result = _build_fast_waveform_result(audio, int(sr))
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(self._request_id, str(exc))
            return
        if not self.isInterruptionRequested():
            self.loaded.emit(self._request_id, self._filepath, self._mtime_ns, audio, int(sr), env, wf_result)


class StripSilencePreviewController(QObject):
    """Owns Phase 3 Strip Silence live preview, Column 7 cells, overrides, and playback."""

    strip_summary_changed = Signal()
    session_config_overrides_changed = Signal()

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        page: SessionAssemblyPage,
        playback: PlaybackController | None = None,
        *,
        get_dawproject_topology: Callable[[], Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._page = page
        self._playback = playback
        self._get_dawproject_topology = get_dawproject_topology

        self._envelopes: OrderedDict[tuple[str, int], StripPeakEnvelope] = OrderedDict()
        self._audio_cache: OrderedDict[tuple[str, int], tuple[np.ndarray, int, dict[str, Any]]] = OrderedDict()
        self._audio_cache_bytes: int = 0
        self._entry_summary: dict[str, tuple[bool, int | None]] = {}
        self._active_entry_id: str | None = None
        self._selected_ids: list[str] = []
        self._loaded_source_key: tuple[str, int] | None = None
        self._loading_source_key: tuple[str, int] | None = None
        self._cached_audio: tuple[str, np.ndarray, int] | None = None
        self._multi_bundle: Phase3MultiBundle | None = None
        self._multi_loaded_key: tuple[tuple[str, int], ...] | None = None
        self._multi_strip_results: dict[str, StripSilenceResult | None] = {}
        self._multi_mix_raw: np.ndarray | None = None
        self._multi_mix_masked: np.ndarray | None = None
        self._current_result: StripSilenceResult | None = None
        self._cells_dirty: bool = False
        self._audio_request_id: int = 0
        self._env_generation: int = 0
        self._playing: bool = False
        self._restarting_stream: bool = False
        self._active_clip_end: int | None = None
        self._auto_expanded_this_session: bool = False
        self._user_manually_collapsed: bool = False
        self._programmatic_wf_toggle: bool = False
        self._audio_worker: _Phase3AudioWorker | None = None
        self._multi_worker: Phase3MultiAudioWorker | None = None
        self._wf_worker: WaveformLoadWorker | None = None
        self._env_worker: _StripEnvelopeWorker | None = None
        self.detach_ctrl = WaveformDetachController(
            self._page.wf_panel,
            self._page.v_splitter,
            phase_title="Session Assembly",
            on_toggle_playback=self.toggle_play,
            parent=self,
        )

        self._connect_signals()

    def _connect_signals(self) -> None:
        p = self._page
        p.setup_table.selectionModel().selectionChanged.connect(self._on_table_selection_changed)
        p.wf_toggle.toggled.connect(self._on_wf_toggled)
        p.strip_toggle_btn.toggled.connect(self._on_strip_toggle)
        p.strip_bar.params_changed.connect(self._on_params_changed)
        p.strip_bar.override_mode_changed.connect(self._on_override_mode_changed)
        p.strip_bar.reset_to_group_clicked.connect(self._on_reset_to_group)
        p.strip_bar.apply_to_group_clicked.connect(self._on_apply_to_group)
        p.strip_bar.save_session_default_clicked.connect(self._on_save_session_default)
        p.strip_bar.lower_threshold_clicked.connect(self._on_lower_threshold)
        p.strip_bar.force_off_clicked.connect(self._on_force_off)
        p.wf_panel.play_clicked.connect(self.play_preview)
        p.wf_panel.stop_clicked.connect(self.stop_preview)
        p.wf_panel.position_clicked.connect(self._on_wf_seek)
        p.gap_mode_selector.mode_changed.connect(self._on_gap_mode_changed)
        p.wf_panel.display_mode_changed.connect(self._on_display_mode_changed)
        p.wf_panel.fft_group.triggered.connect(lambda a: p.wf_panel.waveform.set_spec_fft(int(a.data())))
        p.wf_panel.win_group.triggered.connect(lambda a: p.wf_panel.waveform.set_spec_window(a.data()))
        p.wf_panel.cmap_group.triggered.connect(lambda a: p.wf_panel.waveform.set_colormap(a.data()))
        p.wf_panel.floor_group.triggered.connect(lambda a: p.wf_panel.waveform.set_spec_db_floor(float(a.data())))
        p.wf_panel.ceil_group.triggered.connect(lambda a: p.wf_panel.waveform.set_spec_db_ceil(float(a.data())))
        p.wf_panel.spec_freq_scale_changed.connect(self._on_spec_freq_scale_changed)
        p.wf_panel.mono_fold_changed.connect(self._on_mono_fold_changed)
        p.wf_panel.mix_bands_changed.connect(self._on_mix_bands_changed)
        p.wf_panel.loop_changed.connect(self._on_loop_changed)
        p.wf_panel.loop_region_committed.connect(self._on_loop_region_committed)
        if self._playback is not None:
            self._playback.cursor_updated.connect(self._on_cursor_updated)
            self._playback.playback_finished.connect(self._on_playback_finished)

    # ── Lifecycle & cache management ─────────────────────────────────────

    def clear_workspace(self) -> None:
        """Cancel workers, stop preview audio, clear envelope cache, and reset waveform."""
        self.stop_preview(return_to_start=False)
        self._cancel_workers(wait=False)
        self._envelopes.clear()
        self._audio_cache.clear()
        self._audio_cache_bytes = 0
        self._entry_summary.clear()
        self._active_entry_id = None
        self._selected_ids = []
        self._loaded_source_key = None
        self._loading_source_key = None
        self._cached_audio = None
        self._clear_multi_state()
        self._current_result = None
        self._cells_dirty = False
        self._active_clip_end = None
        self._auto_expanded_this_session = False
        self._user_manually_collapsed = False
        self._set_wf_expanded_programmatic(False)
        self._page.wf_panel.reset_mix_bands()
        self._page.wf_panel.clear_loop(emit=False)
        self._page.wf_panel.waveform.clear_strip_silence_overlay()
        self._page.wf_panel.waveform.set_audio(None, 44100)
        self._page.wf_panel.play_btn.setEnabled(False)
        self._page.wf_panel.stop_btn.setEnabled(False)
        self._page.strip_bar.set_all_silent_warning("", -60.0, False)
        self._set_badge("")

    def invalidate_audio_cache(self) -> None:
        """Reload audio and re-scan envelopes after Prepare or config changes."""
        self.stop_preview(return_to_start=False)
        self._cancel_workers(wait=False)
        self._envelopes.clear()
        self._audio_cache.clear()
        self._audio_cache_bytes = 0
        self._entry_summary.clear()
        self._loaded_source_key = None
        self._loading_source_key = None
        self._cached_audio = None
        self._clear_multi_state()
        self._active_clip_end = None
        self.refresh_setup_table_cells()
        if self._page.wf_panel.is_expanded():
            if len(self._selected_ids) >= 2:
                self._load_multi_entries_audio(force=True)
            elif self._active_entry_id:
                self._load_active_entry_audio(force=True)

    def _clear_multi_state(self) -> None:
        self._multi_bundle = None
        self._multi_loaded_key = None
        self._multi_strip_results.clear()
        self._multi_mix_raw = None
        self._multi_mix_masked = None

    def on_monitor_pan_law_changed(self) -> None:
        """Invalidate cached Phase 3 multi-track monitor mixes when pan law changes."""
        self._multi_mix_raw = None
        self._multi_mix_masked = None
        if self._playing and self._multi_bundle is not None:
            self._restart_playback_at(self._page.wf_panel.waveform._cursor_sample)

    def set_phase_active(self, active: bool) -> None:
        """Show/hide a detached Phase 3 waveform window to follow the active phase tab."""
        self.detach_ctrl.set_owner_active(active)

    def dispose(self) -> None:
        """Stop playback and wait for all background preview threads cleanly."""
        self.stop_preview(return_to_start=False)
        self.detach_ctrl.dispose()
        self._cancel_workers(wait=True)

    def _cancel_workers(self, *, wait: bool) -> None:
        self._audio_request_id += 1
        self._env_generation += 1
        seen: set[int] = set()
        workers: list[QThread] = []
        for attr in ("_audio_worker", "_multi_worker", "_wf_worker", "_env_worker"):
            w = getattr(self, attr, None)
            setattr(self, attr, None)
            if isinstance(w, QThread) and isValid(w) and id(w) not in seen:
                seen.add(id(w))
                workers.append(w)
        for child in self.findChildren(QThread):
            if isValid(child) and id(child) not in seen:
                seen.add(id(child))
                workers.append(child)
        for worker in workers:
            if worker.isRunning():
                cancel_fn = getattr(worker, "cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
                else:
                    worker.requestInterruption()
                if wait:
                    worker.wait()

    # ── Resolution helpers ───────────────────────────────────────────────

    def is_protools_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("protools")

    def is_dawproject_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("dawproject")

    def is_reaper_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("reaper")

    def is_logic_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("logic")

    def is_studiopro_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("studiopro")

    def is_cubase_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("cubase")

    def is_ardour_active(self) -> bool:
        dp = self._state.active_daw_processor
        return dp is not None and str(getattr(dp, "id", "")).startswith("ardour")

    def is_strip_silence_supported(self) -> bool:
        return (
            self.is_protools_active()
            or self.is_dawproject_active()
            or self.is_reaper_active()
            or self.is_logic_active()
            or self.is_studiopro_active()
            or self.is_cubase_active()
            or self.is_ardour_active()
        )

    def _active_strip_key_prefix(self) -> str:
        if self.is_dawproject_active():
            return "dawproject_strip_"
        if self.is_reaper_active():
            return "reaper_strip_"
        if self.is_logic_active():
            return "logic_strip_"
        if self.is_studiopro_active():
            return "studiopro_strip_"
        if self.is_cubase_active():
            return "cubase_strip_"
        if self.is_ardour_active():
            return "ardour_strip_"
        return "protools_strip_"

    def _strip_scope(self, *, flat: dict[str, Any] | None = None) -> str:
        key = f"{self._active_strip_key_prefix()}scope"
        cfg = self._state.flat_config() if flat is None else flat
        return str(cfg.get(key, STRIP_SCOPE_GROUP_OPT_IN))

    def _base_params(self, *, flat: dict[str, Any] | None = None) -> StripSilenceParams:
        cfg = self._state.flat_config() if flat is None else flat
        return StripSilenceParams.from_mapping(cfg, prefix=self._active_strip_key_prefix())

    def _strip_overrides(self, *, create: bool = False) -> dict[str, dict[str, Any]]:
        session, dp = self._state.session, self._state.active_daw_processor
        if session is None or dp is None:
            return {}
        if create:
            dp_state = session.daw_state.setdefault(dp.id, {})
            overrides = dp_state.setdefault("strip_overrides", {})
            return overrides if isinstance(overrides, dict) else {}
        dp_state = session.daw_state.get(dp.id, {})
        overrides = dp_state.get("strip_overrides", {}) if isinstance(dp_state, dict) else {}
        return overrides if isinstance(overrides, dict) else {}

    def _group_opt_in(self, group_name: str | None) -> bool:
        if not group_name:
            return False
        target = group_name.strip().lower()
        for grp in self._state.session_groups:
            if isinstance(grp, dict) and str(grp.get("name", "")).strip().lower() == target:
                if "strip_silence" in grp:
                    return bool(grp["strip_silence"])
                return default_group_strip_silence(group_name, is_new_group=False)
        return default_group_strip_silence(group_name, is_new_group=False)

    def resolve_entry(self, entry: Any, *, flat: dict[str, Any] | None = None) -> ResolvedTrackStrip:
        cfg = self._state.flat_config() if flat is None else flat
        overrides = self._strip_overrides(create=False)
        raw_ov = overrides.get(entry.entry_id)
        return resolve_track_strip_decision(
            scope=self._strip_scope(flat=cfg),
            group_opt_in=self._group_opt_in(entry.group),
            base_params=self._base_params(flat=cfg),
            override=raw_ov if isinstance(raw_ov, dict) else None,
        )

    def _find_entry(self, entry_id: str | None) -> Any | None:
        session = self._state.session
        if not session or not entry_id:
            return None
        return next((e for e in session.transfer_manifest if e.entry_id == entry_id), None)

    def _resolve_audio_path(self, entry: Any) -> str | None:
        from sessionpreplib.daw_processor import track_has_baked_gain

        session = self._state.session
        if session is None:
            return None
        use_prepared = session.prepare_state == "ready"
        gs_enabled = session.gain_staging_enabled
        for trk in session.output_tracks:
            if trk.filename == entry.output_filename:
                allow_baked = gs_enabled or not track_has_baked_gain(trk)
                if use_prepared and allow_baked and trk.processed_filepath and os.path.isfile(trk.processed_filepath):
                    return str(trk.processed_filepath)
                if trk.filepath:
                    return str(trk.filepath)
        for trk in session.tracks:
            if trk.filename == entry.output_filename:
                allow_baked = gs_enabled or not track_has_baked_gain(trk)
                if use_prepared and allow_baked and trk.processed_filepath and os.path.isfile(trk.processed_filepath):
                    return str(trk.processed_filepath)
                if trk.filepath:
                    return str(trk.filepath)
        return None

    def _resolve_clip_trim_gain_db(
        self,
        session: Any,
        trk: Any,
        flat: dict[str, Any],
        *,
        prefix: str,
        default_ceiling: float,
        resolver: Any,
    ) -> float:
        dp = self._state.active_daw_processor
        raw_method = flat.get(f"{prefix}_track_gain_method")
        if raw_method is None:
            raw_method = flat.get(f"{prefix}_gain_mode")
        eff_mode = resolve_effective_gain_mode(
            raw_method, gain_staging_mode=session.effective_gain_staging_mode(),
        )
        insert_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
        apply_trim = bool(flat.get(f"{prefix}_apply_trim_gain", True))
        ceiling = float(getattr(dp, "fader_ceiling_db", default_ceiling)) if dp is not None else default_ceiling
        try:
            staging = resolver(
                session, trk, gain_mode=eff_mode,
                apply_trim_gain=insert_trim and apply_trim, fader_ceiling_db=ceiling,
            )
            return float(staging.trim_gain_db + staging.clip_gain_db)
        except Exception:
            return 0.0

    def _entry_clip_gain_db(self, entry: Any, params: StripSilenceParams) -> float:
        if params.detection_ref != STRIP_REF_POST_GAIN or self._state.session is None:
            return 0.0
        session = self._state.session
        if not session.gain_staging_enabled:
            return 0.0
        trk = next((t for t in session.output_tracks if t.filename == entry.output_filename), None)
        if trk is None:
            return 0.0
        flat = coerce_gui_daw_config(self._state.flat_config())
        if self.is_dawproject_active():
            dp = self._state.active_daw_processor
            raw_method = flat.get("dawproject_track_gain_method")
            if raw_method is None:
                raw_method = flat.get("dawproject_gain_mode")
            eff_mode = resolve_effective_gain_mode(
                raw_method,
                gain_staging_mode=session.effective_gain_staging_mode(),
                default_method=TRACK_GAIN_METHOD_TRIM,
            )
            insert_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
            apply_trim = bool(flat.get("dawproject_apply_trim_gain", True))
            ceiling = float(getattr(dp, "fader_ceiling_db", 6.0)) if dp is not None else 6.0
            topo = self._get_dawproject_topology() if self._get_dawproject_topology is not None else None
            fmt = "Stereo" if (trk.channels and trk.channels >= 2) else "Mono"
            fmt_bounds = getattr(topo, "calibrated_bounds_by_format", {}).get(fmt) if topo is not None else None
            if fmt_bounds is None and topo is not None and bool(getattr(topo, "has_calibrated_donor", False)):
                dmin, dmax = getattr(topo, "donor_min_db", None), getattr(topo, "donor_max_db", None)
                if dmin is not None and dmax is not None:
                    fmt_bounds = (float(dmin), float(dmax))
            eff_apply = apply_trim and insert_trim and (fmt_bounds is not None)
            try:
                dp_staging = resolve_dawproject_track_staging(
                    session, trk, gain_mode=eff_mode, apply_trim_gain=eff_apply,
                    fader_ceiling_db=ceiling,
                    leaf_trim_min_db=fmt_bounds[0] if fmt_bounds is not None else None,
                    leaf_trim_max_db=fmt_bounds[1] if fmt_bounds is not None else None,
                )
                return float(dp_staging.trim_gain_db + dp_staging.clip_gain_db)
            except Exception:
                return 0.0
        if self.is_logic_active():
            return self._resolve_clip_trim_gain_db(
                session, trk, flat, prefix="logic", default_ceiling=6.0, resolver=resolve_logic_track_staging
            )
        if self.is_reaper_active():
            return self._resolve_clip_trim_gain_db(
                session, trk, flat, prefix="reaper", default_ceiling=12.0, resolver=resolve_reaper_track_staging
            )
        if self.is_studiopro_active():
            return self._resolve_clip_trim_gain_db(
                session, trk, flat, prefix="studiopro", default_ceiling=10.0, resolver=resolve_studiopro_track_staging
            )
        if self.is_cubase_active():
            return self._resolve_clip_trim_gain_db(
                session, trk, flat, prefix="cubase", default_ceiling=6.0, resolver=resolve_cubase_track_staging
            )
        if self.is_ardour_active():
            return self._resolve_clip_trim_gain_db(
                session, trk, flat, prefix="ardour", default_ceiling=6.0, resolver=resolve_ardour_track_staging
            )
        eff_pt_mode = resolve_effective_gain_mode(
            TRACK_GAIN_METHOD_CLIP, gain_staging_mode=session.effective_gain_staging_mode(),
        )
        pt_ceiling = float(getattr(self._state.active_daw_processor, "fader_ceiling_db", 12.0))
        try:
            pt_staging = resolve_protools_track_staging(
                session, trk, gain_mode=eff_pt_mode, fader_ceiling_db=pt_ceiling,
            )
            return float(pt_staging.clip_gain_db)
        except Exception:
            if eff_pt_mode == "none":
                return 0.0
            pr = next(iter(trk.processor_results.values()), None) if trk.processor_results else None
            return float(pr.gain_db) if pr is not None else 0.0

    def _put_envelope(self, filepath: str, mtime_ns: int, env: StripPeakEnvelope) -> None:
        key = (filepath, mtime_ns)
        self._envelopes[key] = env
        self._envelopes.move_to_end(key)
        while len(self._envelopes) > _MAX_ENVELOPE_CACHE:
            self._envelopes.popitem(last=False)

    def _get_envelope(self, filepath: str | None) -> tuple[StripPeakEnvelope | None, int]:
        if not filepath:
            return None, 0
        mtime = _safe_mtime_ns(filepath)
        env = self._envelopes.get((filepath, mtime))
        if env is not None:
            self._envelopes.move_to_end((filepath, mtime))
        return env, mtime

    def _compute_result(self, entry: Any, decision: ResolvedTrackStrip) -> StripSilenceResult | None:
        if not decision.enabled:
            return None
        path = self._resolve_audio_path(entry)
        env, _ = self._get_envelope(path)
        if env is None:
            return None
        gain_db = self._entry_clip_gain_db(entry, decision.params)
        return compute_strip_regions_from_envelope(env, decision.params, gain_db=gain_db)

    # ── Setup table Column 7 cells & summary bar ─────────────────────────

    def on_daw_mode_deactivated(self) -> None:
        """Clear Strip Silence playback/overlay state when switching to a DAW without Strip Silence."""
        self._current_result = None
        self._cells_dirty = False
        self._active_clip_end = None

    def request_setup_table_cells_refresh(self) -> None:
        """Refresh Column 5 (Strip) and waveform overlay now if on Phase 3, else defer to Phase 3 entry."""
        current_phase = getattr(self._shell, "current_phase", None)
        if callable(current_phase) and current_phase() == _PHASE_SETUP:
            self.refresh_setup_table_cells()
        else:
            self._cells_dirty = True

    def flush_setup_table_cells_if_dirty(self) -> None:
        """Flush a deferred Strip Silence Column 5 / overlay refresh on Phase 3 entry."""
        if self._cells_dirty:
            self._cells_dirty = False
            self.refresh_setup_table_cells()

    def refresh_setup_table_cells(self) -> None:
        """Populate Column 5 (Strip) for all rows and schedule missing envelopes."""
        self._cells_dirty = False
        table = self._page.setup_table
        session = self._state.session
        if session is None or not self.is_strip_silence_supported():
            self._current_result = None
            self._active_clip_end = None
            self.strip_summary_changed.emit()
            return

        entry_map = {e.entry_id: e for e in session.transfer_manifest}
        missing_jobs: list[tuple[str, int]] = []
        seen_paths: set[str] = set()
        self._entry_summary.clear()

        was_sorting = table.isSortingEnabled()
        table.setSortingEnabled(False)
        try:
            for row in range(table.rowCount()):
                item0 = table.item(row, 0)
                eid = item0.data(Qt.ItemDataRole.UserRole) if item0 else None
                entry = entry_map.get(eid) if isinstance(eid, str) else None
                if entry is None:
                    continue
                decision = self.resolve_entry(entry)
                result = self._compute_result(entry, decision)
                self._entry_summary[entry.entry_id] = (
                    decision.enabled,
                    len(result.regions) if (decision.enabled and result is not None) else None,
                )
                self._set_strip_cell(row, entry, decision, result)
                if decision.enabled and result is None:
                    path = self._resolve_audio_path(entry)
                    if path and path not in seen_paths and os.path.isfile(path):
                        seen_paths.add(path)
                        job = (path, _safe_mtime_ns(path))
                        if entry.entry_id == self._active_entry_id:
                            missing_jobs.insert(0, job)
                        else:
                            missing_jobs.append(job)
        finally:
            table.setSortingEnabled(was_sorting)

        if missing_jobs:
            self._start_envelope_worker(missing_jobs)
        self._sync_active_entry_ui()
        self.strip_summary_changed.emit()
        current_phase = getattr(self._shell, "current_phase", None)
        if callable(current_phase) and current_phase() == _PHASE_SETUP:
            self.maybe_auto_expand_for_strip_silence()

    def entry_strip_text(self, entry_id: str) -> str:
        """Return the current formatted Strip Silence label for *entry_id*, or ``""``."""
        if not self.is_strip_silence_supported():
            return ""
        entry = self._find_entry(entry_id)
        if entry is None:
            return ""
        dec = self.resolve_entry(entry)
        res = self._compute_result(entry, dec)
        text, _sort, _col, _tip = _format_strip_cell(entry, dec, res)
        return text

    def _set_strip_cell(
        self, row: int, entry: Any, decision: ResolvedTrackStrip, result: StripSilenceResult | None
    ) -> None:
        text, sort_val, color, tip = _format_strip_cell(entry, decision, result)
        existing = self._page.setup_table.item(row, _STRIP_COL)
        if isinstance(existing, _SortableItem):
            existing._sort_key = sort_val
            existing.setText(text)
            existing.setForeground(QColor(color))
            existing.setToolTip(tip)
            return
        item = _SortableItem(text, sort_val)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        item.setForeground(QColor(color))
        item.setToolTip(tip)
        self._page.setup_table.setItem(row, _STRIP_COL, item)

    def _update_row_cell_for_entry(
        self,
        entry_id: str,
        *,
        decision: ResolvedTrackStrip | None = None,
        result: StripSilenceResult | None = None,
        precomputed: bool = False,
    ) -> None:
        entry = self._find_entry(entry_id)
        if entry is None:
            return
        dec = decision if decision is not None else self.resolve_entry(entry)
        res = result if precomputed else self._compute_result(entry, dec)
        self._entry_summary[entry_id] = (dec.enabled, len(res.regions) if (dec.enabled and res is not None) else None)
        table = self._page.setup_table
        sorting_strip_col = table.isSortingEnabled() and table.horizontalHeader().sortIndicatorSection() == _STRIP_COL
        if sorting_strip_col:
            table.setSortingEnabled(False)
        try:
            for row in range(table.rowCount()):
                it0 = table.item(row, 0)
                if it0 is not None and it0.data(Qt.ItemDataRole.UserRole) == entry_id:
                    self._set_strip_cell(row, entry, dec, res)
                    return
        finally:
            if sorting_strip_col:
                table.setSortingEnabled(True)

    def _start_envelope_worker(self, jobs: list[tuple[str, int]]) -> None:
        if self._env_worker is not None and isValid(self._env_worker) and self._env_worker.isRunning():
            self._env_worker.cancel()
        self._env_generation += 1
        worker = _StripEnvelopeWorker(self._env_generation, jobs, parent=self)
        self._env_worker = worker
        worker.envelope_ready.connect(self._on_envelope_ready)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @Slot(int, str, object, object)
    def _on_envelope_ready(self, generation: int, filepath: str, mtime_ns: Any, env: Any) -> None:
        if generation != self._env_generation or not isinstance(env, StripPeakEnvelope):
            return
        self._put_envelope(filepath, int(mtime_ns), env)
        if self._state.session is None or not self.is_strip_silence_supported():
            return
        for entry in self._state.session.transfer_manifest:
            if self._resolve_audio_path(entry) == filepath:
                self._update_row_cell_for_entry(entry.entry_id)
        if self._multi_bundle is not None:
            if any(s.filepath == filepath for s in self._multi_bundle.slots):
                self._recompute_active_overlay()
        elif self._active_entry_id:
            active = self._find_entry(self._active_entry_id)
            if active is not None and self._resolve_audio_path(active) == filepath:
                self._recompute_active_overlay()
        self.strip_summary_changed.emit()

    def _strip_summary_counts(self, *, flat: dict[str, Any] | None = None) -> tuple[bool, str, int, int, int, bool]:
        """Return ``(supported, scope, active_n, total_n, total_clips, pending)`` (O(N) cached)."""
        if not self.is_strip_silence_supported():
            return False, STRIP_SCOPE_OFF, 0, 0, 0, False
        cfg = self._state.flat_config() if flat is None else flat
        scope = self._strip_scope(flat=cfg)
        session = self._state.session
        if session is None or not session.transfer_manifest:
            return True, scope, 0, 0, 0, False
        active_n = 0
        total_clips = 0
        pending = False
        for entry in session.transfer_manifest:
            cached = self._entry_summary.get(entry.entry_id)
            if cached is None:
                dec = self.resolve_entry(entry, flat=cfg)
                res = self._compute_result(entry, dec) if dec.enabled else None
                cached = (dec.enabled, len(res.regions) if (dec.enabled and res is not None) else None)
                self._entry_summary[entry.entry_id] = cached
            enabled, clip_count = cached
            if enabled:
                active_n += 1
                if clip_count is None:
                    pending = True
                else:
                    total_clips += clip_count
        return True, scope, active_n, len(session.transfer_manifest), total_clips, pending

    @staticmethod
    def _format_summary_from_counts(
        counts: tuple[bool, str, int, int, int, bool],
    ) -> tuple[str, str]:
        supported, scope, active_n, total_n, total_clips, pending = counts
        if not supported:
            return "", ""
        if total_n == 0:
            if scope == STRIP_SCOPE_OFF:
                return "Strip Off", "Strip Silence: Off"
            return "Strip On", "Strip Silence: On"
        if scope == STRIP_SCOPE_OFF and active_n == 0:
            return "Strip Off", "Strip Silence: Off"
        if pending and total_clips == 0:
            return f"Strip {active_n}/{total_n}\u2026", f"Strip Silence: {active_n}/{total_n} tracks (scanning\u2026)"
        clip_word = "subclip" if total_clips == 1 else "subclips"
        return f"Strip {active_n}/{total_n}", f"Strip Silence: {active_n}/{total_n} tracks ({total_clips} {clip_word})"

    def format_summary_pair(self, *, flat: dict[str, Any] | None = None) -> tuple[str, str]:
        """Return ``(compact_token, full_tooltip_fragment)`` in a single cached pass."""
        return self._format_summary_from_counts(self._strip_summary_counts(flat=flat))

    def format_summary_fragment(self) -> str:
        """Return full Strip Silence summary fragment for hover tooltips (O(N) cached)."""
        return self.format_summary_pair()[1]

    def format_compact_summary_fragment(self) -> str:
        """Return concise single-line Strip Silence token (e.g. ``Strip 7/12`` or ``Strip Off``)."""
        return self.format_summary_pair()[0]

    # ── Selection, expansion & live slider handlers ──────────────────────

    @Slot()
    def _on_table_selection_changed(self) -> None:
        prev_active = self._active_entry_id
        prev_selected = list(self._selected_ids)
        rows = self._selected_entry_ids()
        self._selected_ids = list(rows)
        if not rows:
            self._active_entry_id = None
            self._page.wf_panel.reset_mix_bands()
            self.stop_preview(return_to_start=False)
            self._cancel_active_audio_workers()
            self._audio_request_id += 1
            self._loaded_source_key = None
            self._cached_audio = None
            self._clear_multi_state()
            self._page.wf_panel.waveform.set_audio(None, 44100)
            self._page.wf_panel.play_btn.setEnabled(False)
            self._update_time_label(0)
            self._sync_active_entry_ui()
            return
        cur_eid = self._current_row_entry_id()
        if cur_eid and cur_eid in rows:
            self._active_entry_id = cur_eid
        else:
            self._active_entry_id = rows[0]
        if self._active_entry_id != prev_active or rows != prev_selected:
            self._page.wf_panel.reset_mix_bands()
        if len(rows) < 2 and self._multi_bundle is not None:
            self._clear_multi_state()
        self._sync_active_entry_ui()
        if self._page.wf_panel.is_expanded():
            if len(rows) >= 2:
                self._load_multi_entries_audio(force=False)
            elif self._active_entry_id:
                self._load_active_entry_audio(force=False)

    def _current_row_entry_id(self) -> str | None:
        table = self._page.setup_table
        row = table.currentRow()
        if row < 0:
            return None
        it0 = table.item(row, 0)
        eid = it0.data(Qt.ItemDataRole.UserRole) if it0 else None
        return eid if isinstance(eid, str) else None

    def _selected_entry_ids(self) -> list[str]:
        table = self._page.setup_table
        ids: list[str] = []
        seen: set[str] = set()
        for idx in sorted(table.selectionModel().selectedRows(), key=lambda i: i.row()):
            it0 = table.item(idx.row(), 0)
            eid = it0.data(Qt.ItemDataRole.UserRole) if it0 else None
            if eid and eid not in seen:
                seen.add(eid)
                ids.append(eid)
        return ids

    def _set_wf_expanded_programmatic(self, expanded: bool) -> None:
        self._programmatic_wf_toggle = True
        try:
            self._page.wf_panel.set_expanded(expanded)
        finally:
            self._programmatic_wf_toggle = False

    def _first_strip_enabled_row(self) -> int | None:
        table = self._page.setup_table
        session = self._state.session
        if session is None or not self.is_strip_silence_supported():
            return None
        entry_map = {e.entry_id: e for e in session.transfer_manifest}
        for row in range(table.rowCount()):
            it0 = table.item(row, 0)
            eid = it0.data(Qt.ItemDataRole.UserRole) if it0 else None
            entry = entry_map.get(eid) if isinstance(eid, str) else None
            if entry is not None and self.resolve_entry(entry).enabled:
                return row
        return None

    def maybe_auto_expand_for_strip_silence(self) -> bool:
        """Auto-expand Phase 3 waveform preview once per session when >= 1 track has Strip Silence = On."""
        if (
            self._auto_expanded_this_session
            or self._user_manually_collapsed
            or not self.is_strip_silence_supported()
            or self._state.session is None
            or self._page.setup_table.rowCount() <= 0
        ):
            return False
        first_strip_row = self._first_strip_enabled_row()
        if first_strip_row is None:
            return False
        self._auto_expanded_this_session = True
        if not self._page.wf_panel.is_expanded():
            if not self._selected_entry_ids():
                self._page.setup_table.selectRow(first_strip_row)
            self._set_wf_expanded_programmatic(True)
        return True

    @Slot(bool)
    def _on_wf_toggled(self, expanded: bool) -> None:
        if not self._programmatic_wf_toggle:
            self._user_manually_collapsed = not expanded
        self._page.wf_panel.set_expanded(expanded)
        if not expanded:
            self.stop_preview(return_to_start=False)
            return
        if not self._active_entry_id and self._page.setup_table.rowCount() > 0:
            target_row = self._first_strip_enabled_row()
            self._page.setup_table.selectRow(target_row if target_row is not None else 0)
        self._sync_active_entry_ui()
        if len(self._selected_ids) >= 2:
            self._load_multi_entries_audio(force=False)
        else:
            self._load_active_entry_audio(force=False)

    @Slot(bool)
    def _on_strip_toggle(self, checked: bool) -> None:
        supported = self.is_strip_silence_supported()
        self._page.strip_bar.setVisible(checked and supported)
        self._recompute_active_overlay()

    def _sync_active_entry_ui(self) -> None:
        entry = self._find_entry(self._active_entry_id)
        if entry is None or not self.is_strip_silence_supported():
            self._current_result = None
            self._active_clip_end = None
            self._page.strip_bar.set_all_silent_warning("", -60.0, False)
            self._set_badge("")
            self._page.wf_panel.waveform.clear_strip_silence_overlay()
            return
        decision = self.resolve_entry(entry)
        trk = next((t for t in self._state.session.output_tracks if t.filename == entry.output_filename), None) if self._state.session else None
        ch_n = trk.channels if trk else 1
        ch_txt = "Stereo" if ch_n == 2 else ("Mono" if ch_n == 1 else f"{ch_n}ch")
        sliders_enabled = decision.mode != STRIP_OVERRIDE_FORCE_OFF and (
            decision.enabled or decision.mode == STRIP_OVERRIDE_CUSTOM
        )
        self._page.strip_bar.set_track_context(
            track_name=entry.daw_track_name,
            channel_text=ch_txt,
            group_name=entry.group or "",
            group_opt_in=decision.group_opt_in,
            override_mode=decision.mode,
            params=decision.params,
            sliders_enabled=sliders_enabled,
        )
        self._recompute_active_overlay()

    def _recompute_active_overlay(self) -> tuple[ResolvedTrackStrip | None, StripSilenceResult | None]:
        if self._multi_bundle is not None and len(self._selected_ids) >= 2:
            return self._recompute_multi_overlay()
        entry = self._find_entry(self._active_entry_id)
        if entry is None or not self.is_strip_silence_supported() or not self._page.strip_toggle_btn.isChecked():
            self._current_result = None
            self._active_clip_end = None
            self._page.wf_panel.waveform.clear_strip_silence_overlay()
            self._page.strip_bar.set_all_silent_warning("", -60.0, False)
            self._set_badge("")
            return None, None
        decision = self.resolve_entry(entry)
        result = self._compute_result(entry, decision)
        self._current_result = result
        if self._playing:
            if self._effective_gap_mode() == GAP_MODE_STOP and result is not None and result.regions:
                self._active_clip_end = active_clip_end_sample(
                    self._page.wf_panel.waveform._cursor_sample, result.regions
                )
            else:
                self._active_clip_end = None
        if not decision.enabled or result is None:
            self._page.wf_panel.waveform.clear_strip_silence_overlay()
            self._page.strip_bar.set_all_silent_warning("", -60.0, False)
            self._set_badge("Off" if not decision.enabled else "Scanning\u2026")
            return decision, result
        gain_db = self._entry_clip_gain_db(entry, decision.params)
        eff_thr_db = decision.params.threshold_db - gain_db
        self._page.wf_panel.waveform.set_strip_silence_overlay(
            result,
            threshold_db=eff_thr_db,
            start_pad_ms=decision.params.start_pad_ms,
            end_pad_ms=decision.params.end_pad_ms,
            clip_base_name=entry.daw_track_name,
        )
        self._page.strip_bar.set_all_silent_warning(
            entry.daw_track_name, decision.params.threshold_db, result.all_below_threshold
        )
        if result.all_below_threshold:
            self._set_badge("All below threshold")
        else:
            pct = result.stripped_ratio * 100.0
            n = len(result.regions)
            lbl = "subclip" if n == 1 else "subclips"
            self._set_badge(f"{n} {lbl} \u00b7 {pct:.1f}% stripped")
        return decision, result

    def _recompute_multi_overlay(self) -> tuple[ResolvedTrackStrip | None, StripSilenceResult | None]:
        bundle = self._multi_bundle
        assert bundle is not None
        supported = self.is_strip_silence_supported() and self._page.strip_toggle_btn.isChecked()
        self._multi_strip_results.clear()
        self._multi_mix_masked = None
        lane_overlays: list[tuple[int, int, Any, float, float, float, str]] = []
        region_lists: list[tuple[StripRegion, ...]] = []
        total_clips = 0
        any_stripped = False
        active_dec: ResolvedTrackStrip | None = None
        active_res: StripSilenceResult | None = None
        for slot in bundle.slots:
            ent = self._find_entry(slot.entry_id)
            if ent is None:
                continue
            dec = self.resolve_entry(ent) if supported else None
            res = self._compute_result(ent, dec) if (dec is not None and dec.enabled) else None
            if slot.entry_id == self._active_entry_id:
                active_dec, active_res = dec, res
            if dec is not None and dec.enabled and res is not None:
                any_stripped = True
                self._multi_strip_results[slot.entry_id] = res
                total_clips += len(res.regions)
                region_lists.append(res.regions)
                eff_thr = dec.params.threshold_db - self._entry_clip_gain_db(ent, dec.params)
                lane_overlays.append((
                    slot.ch_start, slot.ch_end, res, eff_thr,
                    dec.params.start_pad_ms, dec.params.end_pad_ms, ent.daw_track_name,
                ))
            else:
                self._multi_strip_results[slot.entry_id] = None
                slot_samples = int(slot.audio.shape[0])
                if slot_samples > 0:
                    region_lists.append((StripRegion(0, slot_samples),))
        self._apply_multi_overlay_ui(bundle, lane_overlays, region_lists, total_clips, any_stripped, active_dec, active_res)
        return active_dec, active_res

    def _apply_multi_overlay_ui(
        self,
        bundle: Phase3MultiBundle,
        lane_overlays: list[tuple[int, int, Any, float, float, float, str]],
        region_lists: list[tuple[StripRegion, ...]],
        total_clips: int,
        any_stripped: bool,
        active_dec: ResolvedTrackStrip | None,
        active_res: StripSilenceResult | None,
    ) -> None:
        wf = self._page.wf_panel.waveform
        if lane_overlays:
            wf.set_multi_strip_silence_overlays(lane_overlays)
        else:
            wf.clear_strip_silence_overlay()
        merged = merge_kept_regions(region_lists) if any_stripped else ()
        self._current_result = synthetic_merged_result(merged, bundle.total_samples) if any_stripped else None
        active_entry = self._find_entry(self._active_entry_id)
        if active_entry is not None and active_dec is not None and active_res is not None:
            self._page.strip_bar.set_all_silent_warning(
                active_entry.daw_track_name, active_dec.params.threshold_db, active_res.all_below_threshold,
            )
        else:
            self._page.strip_bar.set_all_silent_warning("", -60.0, False)
        n_tracks = len(bundle.slots)
        n_ch = len(bundle.display_channels)
        if any_stripped:
            lbl = "subclip" if total_clips == 1 else "subclips"
            self._set_badge(f"{n_tracks} tracks ({n_ch} ch) \u00b7 {total_clips} {lbl} \u00b7 Summed monitor", multi=True)
        else:
            self._set_badge(f"{n_tracks} tracks ({n_ch} ch) \u00b7 Summed monitor", multi=True)
        self._sync_multi_stream_if_playing(merged)

    def _sync_multi_stream_if_playing(self, merged: tuple[StripRegion, ...]) -> None:
        """Keep active Phase 3 multi-track playback synced when Strip Silence masking changes."""
        if not self._playing or self._multi_bundle is None or self._restarting_stream:
            return
        cur = self._page.wf_panel.waveform._cursor_sample
        gap_mode = self._effective_gap_mode()
        self._restarting_stream = True
        try:
            if gap_mode == GAP_MODE_STOP and merged:
                clip_end = active_clip_end_sample(cur, merged)
                if clip_end is None:
                    self._stop_at_sample(cur)
                    return
                self._active_clip_end = clip_end
                self._restart_playback_at(cur)
            elif gap_mode == GAP_MODE_SKIP and merged:
                self._active_clip_end = None
                jump = next_kept_playback_sample(cur, merged)
                if jump == -1:
                    self._stop_at_sample(cur)
                    return
                self._restart_playback_at(jump if jump is not None else cur)
            else:
                self._active_clip_end = None
                self._restart_playback_at(cur)
        finally:
            self._restarting_stream = False

    def _set_badge(self, text: str, *, multi: bool = False) -> None:
        badge = self._page.strip_badge_label
        wanted = bool(text) and (multi or (self.is_strip_silence_supported() and self._page.strip_toggle_btn.isChecked()))
        badge.setText(text)
        badge.setProperty("wantedVisible", wanted)
        badge.setVisible(wanted and self._page.wf_panel.is_expanded())

    @Slot()
    def _on_params_changed(self) -> None:
        entry = self._find_entry(self._active_entry_id)
        if entry is None or not self.is_strip_silence_supported():
            return
        params = self._page.strip_bar.read_params(self._base_params())
        overrides = self._strip_overrides(create=True)
        overrides[entry.entry_id] = {"mode": STRIP_OVERRIDE_CUSTOM, "params": params.to_dict()}
        self._page.strip_bar.set_override_mode(STRIP_OVERRIDE_CUSTOM, reset_enabled=True)
        decision, result = self._recompute_active_overlay()
        if decision is not None:
            self._update_row_cell_for_entry(
                entry.entry_id, decision=decision, result=result, precomputed=True,
            )
        else:
            self._update_row_cell_for_entry(entry.entry_id)
        self.strip_summary_changed.emit()

    @Slot(str)
    def _on_override_mode_changed(self, mode: str) -> None:
        if not self._active_entry_id:
            return
        self.set_entries_override([self._active_entry_id], mode)

    def set_entries_override(self, entry_ids: list[str], mode: str) -> None:
        """Apply a Strip Silence override mode to one or more Phase 3 manifest entries."""
        if not entry_ids or not self.is_strip_silence_supported():
            return
        overrides = self._strip_overrides(create=True)
        cur_params = self._page.strip_bar.read_params(self._base_params())
        for eid in entry_ids:
            if mode == STRIP_OVERRIDE_FOLLOW:
                overrides.pop(eid, None)
            elif mode == STRIP_OVERRIDE_CUSTOM:
                overrides[eid] = {"mode": STRIP_OVERRIDE_CUSTOM, "params": cur_params.to_dict()}
            else:
                overrides[eid] = {"mode": mode}
        self.refresh_setup_table_cells()

    @Slot()
    def _on_reset_to_group(self) -> None:
        if self._active_entry_id:
            self.set_entries_override([self._active_entry_id], STRIP_OVERRIDE_FOLLOW)

    @Slot()
    def _on_apply_to_group(self) -> None:
        entry = self._find_entry(self._active_entry_id)
        session = self._state.session
        if entry is None or session is None or not entry.group:
            return
        params = self._page.strip_bar.read_params(self._base_params())
        overrides = self._strip_overrides(create=True)
        applied = 0
        for other in session.transfer_manifest:
            if other.group != entry.group:
                continue
            existing = overrides.get(other.entry_id)
            if isinstance(existing, dict) and existing.get("mode") == STRIP_OVERRIDE_FORCE_OFF:
                continue
            overrides[other.entry_id] = {"mode": STRIP_OVERRIDE_CUSTOM, "params": params.to_dict()}
            applied += 1
        self.refresh_setup_table_cells()
        self._shell.show_status(f"Applied Strip Silence settings to {applied} track(s) in '{entry.group}'.")

    @Slot()
    def _on_save_session_default(self) -> None:
        params = self._page.strip_bar.read_params(self._base_params())
        ov = self._state.session_overrides
        if self.is_dawproject_active():
            section, key_prefix, label = "daw_processors.dawproject.", "dawproject_strip_", "DAWproject"
        elif self.is_reaper_active():
            section, key_prefix, label = "daw_processors.reaper.", "reaper_strip_", "REAPER"
        elif self.is_logic_active():
            section, key_prefix, label = "daw_processors.logic.", "logic_strip_", "Logic Pro"
        elif self.is_studiopro_active():
            section, key_prefix, label = "daw_processors.studiopro.", "studiopro_strip_", "Fender Studio Pro"
        elif self.is_cubase_active():
            section, key_prefix, label = "daw_processors.cubase.", "cubase_strip_", "Cubase / Nuendo"
        elif self.is_ardour_active():
            section, key_prefix, label = "daw_processors.ardour.", "ardour_strip_", "Ardour"
        else:
            section, key_prefix, label = "daw_processors.protools.", "protools_strip_", "Pro Tools"
        ov[f"{section}{key_prefix}threshold_db"] = params.threshold_db
        ov[f"{section}{key_prefix}min_duration_ms"] = int(round(params.min_strip_duration_ms))
        ov[f"{section}{key_prefix}start_pad_ms"] = int(round(params.start_pad_ms))
        ov[f"{section}{key_prefix}end_pad_ms"] = int(round(params.end_pad_ms))
        ov[f"{section}{key_prefix}micro_fade_ms"] = params.micro_fade_ms
        self.session_config_overrides_changed.emit()
        self.refresh_setup_table_cells()
        self._shell.show_status(f"Saved Strip Silence parameters as session-local {label} defaults.")

    @Slot()
    def _on_lower_threshold(self) -> None:
        cur = self._page.strip_bar.threshold_ctrl.value()
        self._page.strip_bar.threshold_ctrl.set_value(max(-96.0, cur - 6.0))
        self._on_params_changed()

    @Slot()
    def _on_force_off(self) -> None:
        if self._active_entry_id:
            self.set_entries_override([self._active_entry_id], STRIP_OVERRIDE_FORCE_OFF)

    # ── Context menu integration ─────────────────────────────────────────

    def append_context_menu_actions(self, menu: QMenu, entry_ids: list[str], clicked_entry_id: str) -> None:
        """Append Strip Silence override and preview actions to the setup-table menu."""
        if not self.is_strip_silence_supported() or not entry_ids:
            return
        menu.addSeparator()
        sub = menu.addMenu("Strip Silence")
        for label, mode in (
            ("Follow Group", STRIP_OVERRIDE_FOLLOW),
            ("Force On", STRIP_OVERRIDE_FORCE_ON),
            ("Force Off", STRIP_OVERRIDE_FORCE_OFF),
        ):
            act = sub.addAction(label)
            act.triggered.connect(lambda _c=False, ids=list(entry_ids), m=mode: self.set_entries_override(ids, m))
        custom_act = sub.addAction("Custom Parameters\u2026")
        custom_act.triggered.connect(
            lambda _c=False, ids=list(entry_ids), cid=clicked_entry_id: self._open_custom_preview(ids, cid)
        )
        preview_act = menu.addAction("Preview Strip Silence in Waveform")
        preview_act.triggered.connect(lambda _c=False, cid=clicked_entry_id: self.preview_entry(cid))

    def _open_custom_preview(self, entry_ids: list[str], clicked_entry_id: str) -> None:
        self.set_entries_override(entry_ids, STRIP_OVERRIDE_CUSTOM)
        self.preview_entry(clicked_entry_id)

    def preview_entry(self, entry_id: str) -> None:
        """Select *entry_id*, expand the waveform drawer, and enable the Strip Silence overlay."""
        table = self._page.setup_table
        for row in range(table.rowCount()):
            it0 = table.item(row, 0)
            if it0 is not None and it0.data(Qt.ItemDataRole.UserRole) == entry_id:
                table.selectRow(row)
                break
        self._active_entry_id = entry_id
        self._user_manually_collapsed = False
        self._page.strip_toggle_btn.setChecked(True)
        self._set_wf_expanded_programmatic(True)
        self._sync_active_entry_ui()
        self._load_active_entry_audio(force=False)

    # ── Audio & waveform loading ─────────────────────────────────────────

    def _put_audio_cache(self, filepath: str, mtime_ns: int, audio: np.ndarray, sr: int, wf_res: dict[str, Any]) -> None:
        nbytes = int(audio.nbytes)
        if nbytes > _MAX_AUDIO_CACHE_BYTES:
            return
        key = (filepath, mtime_ns)
        old = self._audio_cache.pop(key, None)
        if old is not None:
            self._audio_cache_bytes -= int(old[0].nbytes)
        self._audio_cache[key] = (audio, sr, wf_res)
        self._audio_cache_bytes += nbytes
        while self._audio_cache_bytes > _MAX_AUDIO_CACHE_BYTES and len(self._audio_cache) > 1:
            _k, (evicted, _sr, _wf) = self._audio_cache.popitem(last=False)
            self._audio_cache_bytes -= int(evicted.nbytes)

    def _apply_waveform_result(
        self, filepath: str, mtime_ns: int, audio: np.ndarray, sr: int, wf_res: dict[str, Any], *, preserve_view: bool = False
    ) -> None:
        wf = self._page.wf_panel.waveform
        self._loaded_source_key = (filepath, mtime_ns)
        self._cached_audio = (filepath, audio, sr)
        wf.set_precomputed(wf_res, preserve_view=preserve_view)
        pk = peak_source_key(filepath)
        peak_data = self._state.peak_cache.get(pk) if pk else None
        if peak_data is not None:
            wf.set_peak_data(peak_data)
        self._page.wf_panel.update_play_mode_channels(len(wf_res["channels"]))
        self._page.wf_panel.play_btn.setEnabled(True)
        self._update_time_label(wf._cursor_sample if preserve_view else 0)
        self._recompute_active_overlay()

    def _start_spectrogram_worker(
        self, filepath: str, mtime_ns: int, audio: np.ndarray, sr: int, request_id: int, *, preserve_view: bool = False
    ) -> None:
        if self._wf_worker is not None and isValid(self._wf_worker) and self._wf_worker.isRunning():
            cancel_fn = getattr(self._wf_worker, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            else:
                self._wf_worker.requestInterruption()
        wf = self._page.wf_panel.waveform
        worker = WaveformLoadWorker(
            audio, sr, 0, spec_n_fft=wf.spec_n_fft, spec_window=wf.spec_window,
            spec_freq_scale=wf.spec_freq_scale,
            compute_spectrogram=True, parent=self,
        )
        self._wf_worker = worker
        worker.completed.connect(
            lambda res, r=request_id, fp=filepath, mt=mtime_ns, pv=preserve_view: self._on_wf_loaded(res, r, fp, mt, pv)
        )
        worker.failed.connect(lambda msg, r=request_id: self._on_audio_failed(r, msg))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _cancel_active_audio_workers(self) -> None:
        self._loading_source_key = None
        if self._audio_worker is not None and isValid(self._audio_worker) and self._audio_worker.isRunning():
            self._audio_worker.requestInterruption()
        if self._multi_worker is not None and isValid(self._multi_worker) and self._multi_worker.isRunning():
            self._multi_worker.cancel()
        if self._wf_worker is not None and isValid(self._wf_worker) and self._wf_worker.isRunning():
            cancel_fn = getattr(self._wf_worker, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            else:
                self._wf_worker.requestInterruption()

    def _load_multi_entries_audio(self, *, force: bool) -> None:
        specs: list[tuple[str, str, int, str, bool]] = []
        key_parts: list[tuple[str, int]] = []
        for eid in self._selected_ids:
            ent = self._find_entry(eid)
            if ent is None:
                continue
            path = self._resolve_audio_path(ent)
            if not path or not os.path.isfile(path):
                continue
            env, mt = self._get_envelope(path)
            specs.append((eid, path, mt, ent.output_filename, env is None))
            key_parts.append((path, mt))
        if len(specs) < 2:
            self._clear_multi_state()
            if self._active_entry_id:
                self._load_active_entry_audio(force=force)
            return
        multi_key = tuple(key_parts)
        if not force and multi_key == self._multi_loaded_key and self._multi_bundle is not None:
            self._recompute_active_overlay()
            return
        self.stop_preview(return_to_start=False)
        self._cancel_active_audio_workers()
        self._audio_request_id += 1
        rid = self._audio_request_id
        self._loaded_source_key = None
        self._cached_audio = None
        self._clear_multi_state()
        self._setup_multi_peak_preview(specs)
        self._page.wf_panel.play_btn.setEnabled(False)
        cached_snap = {k: (v[0], v[1]) for k, v in self._audio_cache.items()}
        worker = Phase3MultiAudioWorker(rid, specs, cached_snap, parent=self)
        self._multi_worker = worker
        worker.loaded.connect(self._on_multi_audio_loaded)
        worker.failed.connect(self._on_audio_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _setup_multi_peak_preview(self, specs: list[tuple[str, str, int, str, bool]]) -> None:
        wf = self._page.wf_panel.waveform
        sources: list[tuple[Any, list[int] | None]] = []
        labels: list[str] = []
        color_indices: list[int] = []
        for trk_idx, (_eid, path, _mt, disp_name, _ne) in enumerate(specs):
            pk = peak_source_key(path)
            peaks = self._state.peak_cache.get(pk) if pk else None
            if peaks is None:
                wf.set_loading(True)
                return
            sources.append((peaks, None))
            labels.extend(WaveformPanel.format_track_channel_labels(disp_name, peaks.channels))
            color_indices.extend([trk_idx] * peaks.channels)
        composed = compose_multi_peaks(sources)
        if composed is not None and wf._display_mode != "spectrogram":
            wf.set_preview_mode(composed.channels, composed.total_samples, composed.samplerate, composed)
            self._page.wf_panel.update_play_mode_channels(
                composed.channels, labels=labels, color_indices=color_indices,
            )
        else:
            wf.set_loading(True)

    @Slot(int, object, object)
    def _on_multi_audio_loaded(self, request_id: int, bundle: Any, envelopes: Any) -> None:
        if request_id != self._audio_request_id or not isinstance(bundle, Phase3MultiBundle):
            return
        self._multi_worker = None
        if isinstance(envelopes, dict):
            for (fp, mt), env in envelopes.items():
                if isinstance(env, StripPeakEnvelope):
                    self._put_envelope(fp, int(mt), env)
            if envelopes and self._state.session is not None:
                for slot in bundle.slots:
                    self._update_row_cell_for_entry(slot.entry_id)
                self.strip_summary_changed.emit()
        self._multi_bundle = bundle
        self._multi_loaded_key = tuple((s.filepath, s.mtime_ns) for s in bundle.slots)
        self._multi_mix_raw = None
        self._multi_mix_masked = None
        wf = self._page.wf_panel.waveform
        if wf._display_mode == "spectrogram":
            self._start_multi_spectrogram_worker(bundle, request_id, preserve_view=False)
            return
        wf.set_precomputed(bundle.wf_result, preserve_view=False)
        self._page.wf_panel.update_play_mode_channels(
            len(bundle.display_channels), labels=bundle.labels, color_indices=bundle.lane_color_indices,
        )
        self._page.wf_panel.play_btn.setEnabled(True)
        self._update_time_label(0)
        self._recompute_active_overlay()

    def _load_active_entry_audio(self, *, force: bool) -> None:
        entry = self._find_entry(self._active_entry_id)
        if entry is None:
            return
        path = self._resolve_audio_path(entry)
        if not path or not os.path.isfile(path):
            self.stop_preview(return_to_start=False)
            self._cancel_active_audio_workers()
            self._audio_request_id += 1
            self._loaded_source_key = None
            self._cached_audio = None
            self._page.wf_panel.waveform.set_audio(None, 44100)
            self._page.wf_panel.play_btn.setEnabled(False)
            self._update_time_label(0)
            return
        env, mtime = self._get_envelope(path)
        source_key = (path, mtime)
        if not force and source_key == self._loaded_source_key and self._cached_audio is not None:
            self._recompute_active_overlay()
            return
        if (
            not force
            and source_key == self._loading_source_key
            and self._audio_worker is not None
            and isValid(self._audio_worker)
            and self._audio_worker.isRunning()
        ):
            return

        self.stop_preview(return_to_start=False)
        self._cancel_active_audio_workers()
        self._audio_request_id += 1
        rid = self._audio_request_id
        wf = self._page.wf_panel.waveform
        cached = None if force else self._audio_cache.get(source_key)
        if cached is not None:
            self._audio_cache.move_to_end(source_key)
            audio, sr, wf_res = cached
            self._apply_waveform_result(path, mtime, audio, sr, wf_res)
            if wf._display_mode == "spectrogram" and wf_res.get("spec_db") is None:
                self._start_spectrogram_worker(path, mtime, audio, sr, rid, preserve_view=True)
            return

        self._loaded_source_key = None
        self._loading_source_key = None
        self._cached_audio = None
        self._active_clip_end = None
        pk = peak_source_key(path)
        peak_data = self._state.peak_cache.get(pk) if pk else None
        if peak_data is not None and wf._display_mode != "spectrogram":
            wf.set_preview_mode(peak_data.channels, peak_data.total_samples, peak_data.samplerate, peak_data)
            self._recompute_active_overlay()
        else:
            wf.set_loading(True)
        self._page.wf_panel.play_btn.setEnabled(False)

        worker = _Phase3AudioWorker(rid, path, mtime, need_envelope=(env is None), parent=self)
        self._audio_worker = worker
        self._loading_source_key = source_key
        worker.loaded.connect(self._on_audio_loaded)
        worker.failed.connect(self._on_audio_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @Slot(int, str, object, object, int, object, object)
    def _on_audio_loaded(
        self, request_id: int, filepath: str, mtime_ns: Any, audio: Any, sr: int, env: Any, wf_res: Any
    ) -> None:
        if request_id != self._audio_request_id:
            return
        self._audio_worker = None
        self._loading_source_key = None
        mt = int(mtime_ns)
        if isinstance(env, StripPeakEnvelope):
            self._put_envelope(filepath, mt, env)
            if self._state.session is not None:
                for entry in self._state.session.transfer_manifest:
                    if self._resolve_audio_path(entry) == filepath:
                        self._update_row_cell_for_entry(entry.entry_id)
            elif self._active_entry_id:
                self._update_row_cell_for_entry(self._active_entry_id)
            self.strip_summary_changed.emit()

        self._put_audio_cache(filepath, mt, audio, sr, wf_res)
        wf = self._page.wf_panel.waveform
        if wf._display_mode == "spectrogram":
            self._loaded_source_key = (filepath, mt)
            self._cached_audio = (filepath, audio, sr)
            self._start_spectrogram_worker(filepath, mt, audio, sr, request_id, preserve_view=False)
        else:
            self._apply_waveform_result(filepath, mt, audio, sr, wf_res, preserve_view=False)

    @Slot(int, str)
    def _on_audio_failed(self, request_id: int, message: str) -> None:
        if request_id != self._audio_request_id:
            return
        self._audio_worker = None
        self._multi_worker = None
        self._wf_worker = None
        self._loaded_source_key = None
        self._loading_source_key = None
        self._cached_audio = None
        self._clear_multi_state()
        self._active_clip_end = None
        self._page.wf_panel.waveform.set_loading(False)
        self._shell.show_status(f"Phase 3 preview error: {message}")

    def _on_wf_loaded(
        self, result: dict[str, Any], request_id: int, filepath: str, mtime_ns: int, preserve_view: bool
    ) -> None:
        if request_id != self._audio_request_id:
            return
        self._wf_worker = None
        cached = self._audio_cache.get((filepath, mtime_ns))
        if cached is not None and result.get("spec_db") is not None:
            cached[2]["spec_db"] = result["spec_db"]
        wf = self._page.wf_panel.waveform
        wf.set_precomputed(result, preserve_view=preserve_view)
        pk = peak_source_key(filepath)
        peak_data = self._state.peak_cache.get(pk) if pk else None
        if peak_data is not None:
            wf.set_peak_data(peak_data)
        self._page.wf_panel.update_play_mode_channels(len(result["channels"]))
        self._page.wf_panel.play_btn.setEnabled(True)
        self._update_time_label(wf._cursor_sample if preserve_view else 0)
        self._recompute_active_overlay()

    @Slot(str)
    def _on_display_mode_changed(self, mode: str) -> None:
        if mode != "spectrogram":
            return
        if self._page.wf_panel.waveform._spec_renderer._spec_db is not None:
            return
        if self._multi_bundle is not None:
            self._audio_request_id += 1
            self._start_multi_spectrogram_worker(self._multi_bundle, self._audio_request_id, preserve_view=True)
        elif self._cached_audio is not None and self._loaded_source_key is not None:
            fp, audio, sr = self._cached_audio
            self._audio_request_id += 1
            self._start_spectrogram_worker(
                fp, self._loaded_source_key[1], audio, sr, self._audio_request_id, preserve_view=True,
            )

    def _start_multi_spectrogram_worker(
        self, bundle: Phase3MultiBundle, request_id: int, *, preserve_view: bool = True,
    ) -> None:
        if self._wf_worker is not None and isValid(self._wf_worker) and self._wf_worker.isRunning():
            cancel_fn = getattr(self._wf_worker, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            else:
                self._wf_worker.requestInterruption()
        wf = self._page.wf_panel.waveform
        worker = WaveformLoadWorker(
            bundle.display_channels, bundle.samplerate, 0,
            spec_n_fft=wf.spec_n_fft, spec_window=wf.spec_window,
            spec_freq_scale=wf.spec_freq_scale,
            compute_spectrogram=True, parent=self,
        )
        self._wf_worker = worker
        worker.completed.connect(lambda res, r=request_id, pv=preserve_view: self._on_multi_spec_loaded(res, r, pv))
        worker.failed.connect(lambda msg, r=request_id: self._on_audio_failed(r, msg))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_multi_spec_loaded(self, result: dict[str, Any], request_id: int, preserve_view: bool = True) -> None:
        if request_id != self._audio_request_id or self._multi_bundle is None:
            return
        self._wf_worker = None
        wf = self._page.wf_panel.waveform
        wf.set_precomputed(result, preserve_view=preserve_view)
        self._page.wf_panel.update_play_mode_channels(
            len(result["channels"]),
            labels=self._multi_bundle.labels,
            color_indices=self._multi_bundle.lane_color_indices,
        )
        self._page.wf_panel.play_btn.setEnabled(True)
        self._update_time_label(wf._cursor_sample if preserve_view else 0)
        self._recompute_active_overlay()

    @Slot(str)
    def _on_spec_freq_scale_changed(self, scale: str) -> None:
        wf = self._page.wf_panel.waveform
        wf.set_spec_freq_scale(scale, recompute=(wf._display_mode == "spectrogram"))

    @Slot(bool)
    def _on_mono_fold_changed(self, enabled: bool) -> None:
        if self._playing and self._playback is not None:
            setter = getattr(self._playback, "set_mono_fold", None)
            if callable(setter):
                setter(enabled)

    @Slot(object)
    def _on_mix_bands_changed(self, state: Any) -> None:
        if self._playing and self._playback is not None:
            setter = getattr(self._playback, "set_mix_bands", None)
            if callable(setter):
                setter(state)

    @Slot(object)
    def _on_loop_changed(self, _state: Any) -> None:
        if self._playing and self._playback is not None:
            self._active_clip_end = None
            setter = getattr(self._playback, "set_loop_range", None)
            if callable(setter):
                setter(self._page.wf_panel.effective_loop_samples())

    @Slot(int)
    def _on_loop_region_committed(self, loop_start: int) -> None:
        self._update_time_label(loop_start)
        if self._playing:
            self._on_wf_seek(loop_start)

    # ── Playback & 3-way stripped-gap handling ───────────────────────────

    def _has_playable_audio(self) -> bool:
        return self._cached_audio is not None or self._multi_bundle is not None

    def _resolve_playback_stream(
        self, gap_mode: str,
    ) -> tuple[np.ndarray, int, str, int | None] | None:
        mode, channel = self._page.wf_panel.play_route
        if self._multi_bundle is not None:
            bundle = self._multi_bundle
            apply_mute = (
                gap_mode != GAP_MODE_PLAY
                and self.is_strip_silence_supported()
                and self._page.strip_toggle_btn.isChecked()
            )
            if (
                mode == "channel_as_is"
                and channel is not None
                and 0 <= channel < len(bundle.display_channels)
            ):
                solo_audio, solo_mode = build_solo_lane_audio(
                    bundle, channel, mode, self._multi_strip_results, apply_strip_mute=apply_mute,
                )
                side = bundle.lane_sides[channel] if channel < len(bundle.lane_sides) else None
                if solo_mode == "as_is" and side in (0, 1):
                    return solo_audio, bundle.samplerate, "channel_as_is", side
                return solo_audio, bundle.samplerate, solo_mode, None
            pan_law = parse_monitor_pan_law_db(
                self._state.config.get("app", {}).get("monitor_pan_law_db", DEFAULT_MONITOR_PAN_LAW)
            )
            try:
                if apply_mute:
                    if self._multi_mix_masked is None:
                        self._multi_mix_masked = build_multi_monitor_mix(
                            bundle, self._multi_strip_results, apply_strip_mute=True, pan_law_db=pan_law,
                        ).audio
                    return self._multi_mix_masked, bundle.samplerate, mode, channel
                if self._multi_mix_raw is None:
                    self._multi_mix_raw = build_multi_monitor_mix(
                        bundle, self._multi_strip_results, apply_strip_mute=False, pan_law_db=pan_law,
                    ).audio
                return self._multi_mix_raw, bundle.samplerate, mode, channel
            except ValueError as exc:
                self._shell.show_status(f"Multi-track preview error: {exc}")
                return None
        if self._cached_audio is None:
            return None
        _, audio, sr = self._cached_audio
        return audio, sr, mode, channel

    @Slot()
    def toggle_play(self) -> None:
        if self._playing:
            self.stop_preview()
        elif self._has_playable_audio():
            self.play_preview()

    def _effective_gap_mode(self) -> str:
        if (
            not self.is_strip_silence_supported()
            or self._current_result is None
            or not self._current_result.regions
        ):
            return GAP_MODE_PLAY
        return self._page.gap_mode_selector.mode()

    def _stop_at_sample(self, sample: int) -> None:
        """Stop playback without returning to play start and snap cursor/time to *sample*."""
        self.stop_preview(return_to_start=False)
        self._page.wf_panel.waveform.set_cursor(sample)
        self._update_time_label(sample)

    def _restart_playback_at(self, sample: int) -> bool:
        if self._playback is None or not self._has_playable_audio():
            return False
        stream = self._resolve_playback_stream(self._effective_gap_mode())
        if stream is None:
            return False
        audio, sr, mode, channel = stream
        panel = self._page.wf_panel
        self._playback.play(
            audio,
            sr,
            sample,
            mode=mode,
            channel=channel,
            mono_fold=panel.mono_fold,
            mix_bands=panel.mix_band_state,
            loop_range=panel.effective_loop_samples(),
        )
        if not self._playback.is_playing:
            self._playing = False
            self._active_clip_end = None
            self._page.wf_panel.stop_btn.setEnabled(False)
            self._page.wf_panel.play_btn.setEnabled(True)
            return False
        self._page.wf_panel.waveform.set_cursor(sample)
        self._update_time_label(sample)
        return True

    @Slot()
    def play_preview(self) -> None:
        if self._playback is None or not self._has_playable_audio():
            return
        panel = self._page.wf_panel
        cursor = panel.waveform._cursor_sample
        gap_mode = self._effective_gap_mode()
        regions = self._current_result.regions if self._current_result is not None else ()
        loop_bounds = panel.effective_loop_samples()
        start, clip_end = resolve_looped_playback_start(cursor, regions, gap_mode, loop_bounds)
        if start is None:
            self._shell.show_status("No kept audio inside loop region")
            return
        if start != cursor:
            panel.waveform.set_cursor(start)
            self._update_time_label(start)
        stream = self._resolve_playback_stream(gap_mode)
        if stream is None:
            return
        audio, sr, mode, channel = stream
        self._playing = True
        self._active_clip_end = clip_end
        self._playback.play(
            audio,
            sr,
            start,
            mode=mode,
            channel=channel,
            mono_fold=panel.mono_fold,
            mix_bands=panel.mix_band_state,
            loop_range=loop_bounds,
        )
        if self._playback.is_playing:
            self._page.wf_panel.play_btn.setEnabled(False)
            self._page.wf_panel.stop_btn.setEnabled(True)
        else:
            self._playing = False
            self._active_clip_end = None

    @Slot()
    def stop_preview(self, *, return_to_start: bool = True) -> None:
        was_playing = self._playing
        start_sample = self._playback.play_start_sample if self._playback is not None else 0
        self._playing = False
        self._active_clip_end = None
        if self._playback is not None and was_playing:
            self._playback.stop()
        self._page.wf_panel.stop_btn.setEnabled(False)
        self._page.wf_panel.play_btn.setEnabled(self._has_playable_audio())
        if was_playing and return_to_start:
            self._page.wf_panel.waveform.set_cursor(start_sample)
            self._update_time_label(start_sample)

    @Slot(str)
    def _on_gap_mode_changed(self, new_mode: str) -> None:
        if new_mode != GAP_MODE_STOP:
            self._active_clip_end = None
        if not self._playing:
            return
        cur = self._page.wf_panel.waveform._cursor_sample
        if self._effective_gap_mode() == GAP_MODE_PLAY:
            if self._multi_bundle is not None:
                self._restart_playback_at(cur)
            return
        assert self._current_result is not None
        regions = self._current_result.regions
        loop_bounds = self._page.wf_panel.effective_loop_samples()
        if new_mode == GAP_MODE_STOP:
            clip_end = active_clip_end_sample(cur, regions)
            if clip_end is not None:
                if loop_bounds is not None and cur < loop_bounds[1] and clip_end > loop_bounds[1]:
                    self._active_clip_end = None
                else:
                    self._active_clip_end = clip_end
                if self._multi_bundle is not None:
                    self._restart_playback_at(cur)
            else:
                self._stop_at_sample(cur)
        elif new_mode == GAP_MODE_SKIP:
            if loop_bounds is not None and cur < loop_bounds[1]:
                jump = next_kept_sample_in_loop(cur, regions, loop_bounds)
                if jump == -1:
                    self._shell.show_status("No kept audio inside loop region")
                    self._stop_at_sample(cur)
                elif jump is not None:
                    self._restart_playback_at(jump)
                elif self._multi_bundle is not None:
                    self._restart_playback_at(cur)
            else:
                jump = next_kept_playback_sample(cur, regions)
                if jump == -1:
                    self._stop_at_sample(cur)
                elif jump is not None:
                    self._restart_playback_at(jump)
                elif self._multi_bundle is not None:
                    self._restart_playback_at(cur)

    @Slot(int)
    def _on_wf_seek(self, sample: int) -> None:
        if not (self._playing and self._has_playable_audio() and self._playback is not None):
            self._update_time_label(sample)
            return
        gap_mode = self._effective_gap_mode()
        regions = self._current_result.regions if self._current_result is not None else ()
        loop_bounds = self._page.wf_panel.effective_loop_samples()
        if gap_mode == GAP_MODE_STOP and regions:
            clip_end = active_clip_end_sample(sample, regions)
            if clip_end is None:
                self._stop_at_sample(sample)
                return
            if loop_bounds is not None and sample < loop_bounds[1] and clip_end > loop_bounds[1]:
                self._active_clip_end = None
            else:
                self._active_clip_end = clip_end
        elif gap_mode == GAP_MODE_SKIP and regions:
            if loop_bounds is not None and sample < loop_bounds[1]:
                jump = next_kept_sample_in_loop(sample, regions, loop_bounds)
                if jump == -1:
                    self._shell.show_status("No kept audio inside loop region")
                    self._stop_at_sample(sample)
                    return
                if jump is not None:
                    sample = jump
            else:
                jump = next_kept_playback_sample(sample, regions)
                if jump == -1:
                    self._stop_at_sample(sample)
                    return
                if jump is not None:
                    sample = jump
        self._restart_playback_at(sample)

    @Slot(int)
    def _on_cursor_updated(self, sample: int) -> None:
        if not self._playing or self._shell.current_phase() != _PHASE_SETUP:
            return
        gap_mode = self._effective_gap_mode()
        loop_bounds = self._page.wf_panel.effective_loop_samples()
        if gap_mode == GAP_MODE_STOP and self._current_result is not None:
            regions = self._current_result.regions
            end_boundary = self._active_clip_end
            if end_boundary is None:
                clip_end = active_clip_end_sample(sample, regions)
                if clip_end is None:
                    self._stop_at_sample(sample)
                    return
                if loop_bounds is None or sample >= loop_bounds[1] or clip_end <= loop_bounds[1]:
                    end_boundary = clip_end
                    self._active_clip_end = end_boundary
            if end_boundary is not None and sample >= end_boundary:
                self._stop_at_sample(end_boundary)
                return
        elif gap_mode == GAP_MODE_SKIP and self._current_result is not None:
            regions = self._current_result.regions
            if loop_bounds is not None and sample < loop_bounds[1]:
                jump = next_kept_sample_in_loop(sample, regions, loop_bounds)
                if jump == -1:
                    self._shell.show_status("No kept audio inside loop region")
                    self._stop_at_sample(sample)
                    return
                if jump is not None:
                    self._restart_playback_at(jump)
                    return
            else:
                jump = next_kept_playback_sample(sample, regions)
                if jump == -1:
                    self._stop_at_sample(regions[-1].end_sample)
                    return
                if jump is not None:
                    self._restart_playback_at(jump)
                    return
        self._page.wf_panel.waveform.set_cursor(sample)
        self._update_time_label(sample)

    @Slot()
    def _on_playback_finished(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._active_clip_end = None
        self._page.wf_panel.stop_btn.setEnabled(False)
        self._page.wf_panel.play_btn.setEnabled(self._has_playable_audio())
        self._page.wf_panel.waveform.set_cursor(0)
        self._update_time_label(0)

    def _update_time_label(self, sample: int) -> None:
        if self._multi_bundle is not None:
            sr = self._multi_bundle.samplerate
            total = self._multi_bundle.total_samples
            self._page.wf_panel.set_time_readout(sample, total, sr, show_samples=False)
            return
        if self._cached_audio is None:
            self._page.wf_panel.set_time_readout(0, 0, 0, show_samples=False)
            return
        _, audio, sr = self._cached_audio
        total = int(audio.shape[0])
        self._page.wf_panel.set_time_readout(sample, total, sr, show_samples=False)


def _format_strip_cell(
    entry: Any, decision: ResolvedTrackStrip, result: StripSilenceResult | None
) -> tuple[str, tuple[int, int, str], str, str]:
    """Return ``(label, sort_key, color_hex, tooltip)`` for Column 7 (Strip)."""
    p = decision.params
    if decision.mode == STRIP_OVERRIDE_FORCE_OFF:
        return ("Force Off", (2, 0, entry.daw_track_name), COLORS["attention"], "Per-track override: Force Off")
    if not decision.enabled:
        lbl = "Off (Global)" if decision.scope == STRIP_SCOPE_OFF else "Auto (Off)"
        tip = "Strip Silence globally disabled" if decision.scope == STRIP_SCOPE_OFF else (
            f"Following group '{entry.group or '(None)'}' (Strip Silence off)"
        )
        return (lbl, (3, 0, entry.daw_track_name), COLORS["dim"], tip)

    if decision.mode == STRIP_OVERRIDE_CUSTOM:
        prefix = f"Custom ({p.threshold_db:g})"
        active_color = COLORS["information"]
    elif decision.mode == STRIP_OVERRIDE_FORCE_ON:
        prefix = "Force On"
        active_color = COLORS["information"]
    else:
        prefix = "Auto (On)"
        active_color = COLORS["clean"]

    if result is None:
        return (f"{prefix} \u00b7 \u2026", (1, 0, entry.daw_track_name), COLORS["information"], "Computing peak envelope\u2026")
    if result.all_below_threshold:
        tip = (
            f"{entry.daw_track_name} is entirely below {p.threshold_db:.1f} dB.\n"
            f"Policy: {p.all_silent_policy}."
        )
        return ("\u26a0 All below thr", (0, 0, entry.daw_track_name), COLORS["attention"], tip)
    n = len(result.regions)
    pct = result.stripped_ratio * 100.0
    tip = (
        f"{prefix}: {n} subclip(s), {pct:.1f}% stripped\n"
        f"Threshold {p.threshold_db:.1f} dB \u00b7 Min {p.min_strip_duration_ms:.0f} ms \u00b7 "
        f"Pads {p.start_pad_ms:.0f}/{p.end_pad_ms:.0f} ms \u00b7 Micro-fade {p.micro_fade_ms:.1f} ms"
    )
    return (f"{prefix} \u00b7 {n}", (1, -n, entry.daw_track_name), active_color, tip)
