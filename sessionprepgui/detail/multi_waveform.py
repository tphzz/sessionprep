"""Composed Phase 2 multi-track waveform stacking and calibrated summed monitoring."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import logging
import os
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import QLabel
from shiboken6 import isValid

from sessionpreplib.monitor import DEFAULT_MONITOR_PAN_LAW, parse_monitor_pan_law_db

from ..analysis.worker import DecodedAudioCacheEntry, TopoMultiAudioWorker
from ..waveform.compute import WaveformLoadWorker
from ..waveform.peakcache import compose_multi_peaks, peak_source_key
from ..waveform.panel import WaveformPanel

if TYPE_CHECKING:
    from ..shell import MainWindowShell
    from ..state import WorkspaceState
    from .playback import PlaybackController

log = logging.getLogger(__name__)

_MULTI_CACHE_MAX_BYTES = 256 * 1024 * 1024


def format_phase2_multi_badge(tracks: list[Any], n_channels: int) -> str:
    """Format the right-aligned blue multi-track summary pill for Phase 2."""
    n_tracks = len(tracks)
    groups = {str(getattr(t, "group", "") or "").strip() for t in tracks}
    groups.discard("")
    if len(groups) == 1 and all(bool(getattr(t, "group", None)) for t in tracks):
        grp = next(iter(groups))
        return f"{n_tracks} tracks ({n_channels} ch) \u00b7 Linked Group: {grp} \u00b7 Summed monitor"
    return f"{n_tracks} tracks ({n_channels} ch) \u00b7 Summed monitor"


class Phase2MultiWaveformCoordinator(QObject):
    """Owns Phase 2 multi-track stacked waveform preview, LRU cache, and summed playback."""

    peak_prioritize_requested = Signal(str)

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        wf_panel: WaveformPanel,
        playback: PlaybackController,
        *,
        on_stop_single: Callable[[], None],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._wf_panel = wf_panel
        self._playback = playback
        self._on_stop_single = on_stop_single

        self.active: bool = False
        self.tracks: list[Any] = []
        self._request_id: int = 0
        self._cache_epoch: int = 0
        self._file_cache: OrderedDict[str, DecodedAudioCacheEntry] = OrderedDict()
        self._cache_bytes: int = 0
        self._multi_worker: TopoMultiAudioWorker | None = None
        self._wf_worker: WaveformLoadWorker | None = None
        self._cached_display: list[np.ndarray] | None = None
        self._cached_playback: np.ndarray | None = None
        self._cached_sr: int = 44100
        self._cached_labels: list[str] = []
        self._cached_lane_sides: list[int | None] = []
        self._cached_color_indices: list[int] = []
        self._composed_peaks: Any = None
        self._preview_ready: bool = False

    def clear(self, *, clear_cache: bool = False) -> None:
        """Exit multi-track mode, cancel workers, and optionally drop the decoded file cache."""
        was_active = self.active
        self.cancel_workers()
        self.active = False
        self.tracks = []
        self._cached_display = None
        self._cached_playback = None
        self._cached_labels = []
        self._cached_lane_sides = []
        self._cached_color_indices = []
        self._composed_peaks = None
        self._preview_ready = False
        if was_active and self._playback.is_playing:
            self._on_stop_single()
        if self._wf_panel is not None:
            self._wf_panel.set_multi_track_mode(False)
        self._set_badge("")
        if clear_cache:
            self._cache_epoch += 1
            self._file_cache.clear()
            self._cache_bytes = 0

    def dispose(self) -> None:
        """Wait for any running multi-track worker threads during shutdown."""
        self.cancel_workers(wait=True)
        self._file_cache.clear()
        self._cache_bytes = 0

    def cancel_workers(self, *, wait: bool = False) -> None:
        self._request_id += 1
        for attr in ("_multi_worker", "_wf_worker"):
            worker = getattr(self, attr, None)
            setattr(self, attr, None)
            if not (isinstance(worker, QThread) and isValid(worker)):
                continue
            cancel_fn = getattr(worker, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            else:
                worker.requestInterruption()
            for sig_name in ("completed", "error", "failed"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except RuntimeError:
                        pass
            if wait and worker.isRunning():
                worker.wait()

    def load_tracks(self, tracks: list[Any], *, force: bool = False) -> None:
        """Load 2+ Phase 2 tracks into the stacked full-width waveform and calibrated sum."""
        valid = [t for t in tracks if t is not None and getattr(t, "status", None) == "OK" and os.path.isfile(t.filepath)]
        if len(valid) < 2:
            self.clear(clear_cache=False)
            return
        if not force and self.active and [t.filepath for t in self.tracks] == [t.filepath for t in valid]:
            return
        self._on_stop_single()
        self.cancel_workers()
        self.active = True
        self.tracks = list(valid)
        self._cached_display = None
        self._cached_playback = None
        self._cached_labels = []
        self._cached_lane_sides = []
        self._composed_peaks = None
        self._preview_ready = False

        self._wf_panel.reset_mix_bands()
        self._wf_panel.set_multi_track_mode(True)
        self._wf_panel.set_content_available(True)
        self._wf_panel.waveform.set_issues([])
        self._wf_panel.waveform.set_governing_peak(-1, None)
        self._wf_panel.set_preview_notice()

        items = [(t.filepath, t.filename, None) for t in valid]
        self._setup_peak_preview(valid)
        self._start_worker(items)

    def _setup_peak_preview(self, tracks: list[Any]) -> None:
        wf = self._wf_panel.waveform
        sources: list[tuple[Any, list[int] | None]] = []
        labels: list[str] = []
        color_indices: list[int] = []
        missing: list[str] = []
        for trk_idx, trk in enumerate(tracks):
            key = peak_source_key(trk.filepath)
            peaks = self._state.peak_cache.get(key) if key else None
            if peaks is None:
                if key:
                    missing.append(key)
            else:
                sources.append((peaks, None))
                labels.extend(WaveformPanel.format_track_channel_labels(trk.filename, peaks.channels))
                color_indices.extend([trk_idx] * peaks.channels)
        if not missing and len(sources) == len(tracks) and wf._display_mode != "spectrogram":
            composed = compose_multi_peaks(sources)
            if composed is not None:
                self._composed_peaks = composed
                self._preview_ready = wf.set_preview_mode(
                    composed.channels, composed.total_samples, composed.samplerate, composed
                )
                if self._preview_ready:
                    self._wf_panel.update_play_mode_channels(
                        composed.channels, labels=labels, color_indices=color_indices,
                    )
                    self._set_badge(format_phase2_multi_badge(tracks, composed.channels))
                    self.update_time_label(0)
                    return
        wf.set_loading(True)
        for key in missing:
            self.peak_prioritize_requested.emit(key)
        est_ch = sum(max(1, int(getattr(t, "channels", 1))) for t in tracks)
        self._set_badge(format_phase2_multi_badge(tracks, est_ch))

    def _start_worker(self, items: list[tuple[str, str, None]]) -> None:
        self._request_id += 1
        rid = self._request_id
        epoch = self._cache_epoch
        pan_law_db = parse_monitor_pan_law_db(
            self._state.config.get("app", {}).get("monitor_pan_law_db", DEFAULT_MONITOR_PAN_LAW)
        )
        worker = TopoMultiAudioWorker(
            items,
            "input",
            self._state.source_dir or "",
            parent=self,
            pan_law_db=pan_law_db,
            file_cache=dict(self._file_cache),
        )
        self._multi_worker = worker
        self._wf_panel.play_btn.setEnabled(False)
        worker.completed.connect(
            lambda disp, pb, sr, lbls, r=rid, w=worker, ep=epoch: self._on_multi_done(
                disp, pb, sr, lbls, r, w, ep,
            )
        )
        worker.error.connect(lambda msg, r=rid: self._on_error(msg, r))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _update_cache(
        self,
        newly_decoded: dict[str, DecodedAudioCacheEntry],
        cache_hits: list[str],
        cache_epoch: int,
    ) -> None:
        if cache_epoch != self._cache_epoch:
            return
        for key in cache_hits:
            if key in self._file_cache:
                self._file_cache.move_to_end(key)
        for key, entry in newly_decoded.items():
            nbytes = int(entry.data.nbytes)
            if nbytes > _MULTI_CACHE_MAX_BYTES:
                continue
            prev = self._file_cache.pop(key, None)
            if prev is not None:
                self._cache_bytes -= int(prev.data.nbytes)
            self._file_cache[key] = entry
            self._cache_bytes += nbytes
        while self._cache_bytes > _MULTI_CACHE_MAX_BYTES and self._file_cache:
            _k, old = self._file_cache.popitem(last=False)
            self._cache_bytes -= int(old.data.nbytes)

    def _on_multi_done(
        self,
        display_audio: list[np.ndarray],
        playback_audio: np.ndarray,
        samplerate: int,
        labels: list[str],
        request_id: int,
        worker: TopoMultiAudioWorker,
        cache_epoch: int,
    ) -> None:
        self._update_cache(dict(worker.newly_decoded), list(worker.cache_hits), cache_epoch)
        if request_id != self._request_id or not self.active:
            return
        self._multi_worker = None
        self._cached_display = display_audio
        self._cached_playback = playback_audio
        self._cached_sr = int(samplerate)
        self._cached_labels = list(labels)
        self._cached_lane_sides = list(worker.lane_sides)
        self._cached_color_indices = list(worker.lane_color_indices)
        self._set_badge(format_phase2_multi_badge(self.tracks, len(labels)))
        if abs(worker.applied_gain_db) >= 0.05:
            pan_law = parse_monitor_pan_law_db(
                self._state.config.get("app", {}).get("monitor_pan_law_db", DEFAULT_MONITOR_PAN_LAW)
            )
            self._shell.show_status(
                f"Multi-track preview: {len(self.tracks)} tracks ({len(labels)} ch, "
                f"{pan_law:g} dB pan law, {worker.applied_gain_db:+.1f} dB monitor trim)"
            )
        self._start_wf_render(display_audio, int(samplerate), request_id)

    def _start_wf_render(self, display_audio: list[np.ndarray], sr: int, request_id: int) -> None:
        wf = self._wf_panel.waveform
        need_spec = wf._display_mode == "spectrogram"
        worker = WaveformLoadWorker(
            display_audio,
            sr,
            0,
            spec_n_fft=wf.spec_n_fft,
            spec_window=wf.spec_window,
            spec_freq_scale=wf.spec_freq_scale,
            compute_spectrogram=need_spec,
            parent=self,
        )
        self._wf_worker = worker
        worker.completed.connect(lambda res, r=request_id: self._on_wf_loaded(res, r))
        worker.failed.connect(lambda msg, r=request_id: self._on_error(msg, r))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_wf_loaded(self, result: dict[str, Any], request_id: int) -> None:
        if request_id != self._request_id or not self.active:
            return
        self._wf_worker = None
        wf = self._wf_panel.waveform
        preserve_view = (
            self._preview_ready
            and wf._num_channels == len(result["channels"])
            and wf._total_samples == result["total_samples"]
            and wf._samplerate == result["samplerate"]
        )
        self._preview_ready = False
        wf.set_precomputed(result, preserve_view=preserve_view)
        if self._composed_peaks is not None:
            wf.set_peak_data(self._composed_peaks)
        self._wf_panel.update_play_mode_channels(
            len(result["channels"]),
            labels=self._cached_labels,
            color_indices=self._cached_color_indices,
        )
        self._wf_panel.play_btn.setEnabled(not self._playback.is_playing)
        self.update_time_label(wf._cursor_sample if preserve_view else 0)

    def _on_error(self, message: str, request_id: int) -> None:
        if request_id != self._request_id:
            return
        self._multi_worker = None
        self._wf_worker = None
        self._wf_panel.waveform.set_loading(False)
        self._wf_panel.play_btn.setEnabled(False)
        self._shell.show_status(f"Multi-track preview error: {message}")

    def on_display_mode_changed(self, mode: str) -> None:
        if self.active and mode == "spectrogram" and self._cached_display is not None:
            if self._wf_panel.waveform._spec_renderer._spec_db is None:
                self.recompute_spectrogram()

    def recompute_spectrogram(self) -> None:
        """Recompute the multi-track spectrogram after display-mode, FFT, or window changes."""
        if not self.active or self._cached_display is None:
            return
        if self._wf_panel.waveform._display_mode != "spectrogram":
            return
        self.cancel_workers()
        self._start_wf_render(self._cached_display, self._cached_sr, self._request_id)

    def on_monitor_pan_law_changed(self) -> None:
        if self.active and len(self.tracks) >= 2:
            self.load_tracks(list(self.tracks), force=True)

    @property
    def can_play(self) -> bool:
        return self.active and self._cached_playback is not None

    def play(self, *, preserve_cursor: bool = False) -> None:
        if not self.can_play or self._cached_playback is None:
            return
        cursor = self._wf_panel.waveform._cursor_sample
        start = cursor if preserve_cursor else self._wf_panel.resolve_play_start(cursor)
        if start != cursor:
            self._wf_panel.waveform.set_cursor(start)
            self.update_time_label(start)
        mode, channel = self._wf_panel.play_route
        mono_fold = self._wf_panel.mono_fold
        mix_bands = self._wf_panel.mix_band_state
        loop_range = self._wf_panel.effective_loop_samples()
        if (
            self._cached_display is not None
            and mode == "channel_as_is"
            and channel is not None
            and 0 <= channel < len(self._cached_display)
        ):
            lane = np.asarray(self._cached_display[channel], dtype=np.float64)
            side = self._cached_lane_sides[channel] if channel < len(self._cached_lane_sides) else None
            if side in (0, 1):
                stereo = np.zeros((lane.shape[0], 2), dtype=np.float64)
                stereo[:, side] = lane
                self._playback.play(
                    stereo,
                    self._cached_sr,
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
                    self._cached_sr,
                    start,
                    mode="mono",
                    channel=None,
                    mix_bands=mix_bands,
                    loop_range=loop_range,
                )
        else:
            self._playback.play(
                self._cached_playback,
                self._cached_sr,
                start,
                mode=mode,
                channel=channel,
                mono_fold=mono_fold,
                mix_bands=mix_bands,
                loop_range=loop_range,
            )
        if self._playback.is_playing:
            self._wf_panel.play_btn.setEnabled(False)
            self._wf_panel.stop_btn.setEnabled(True)

    def update_time_label(self, sample_pos: int = 0) -> None:
        wf = self._wf_panel.waveform
        total = wf._total_samples
        sr = self._cached_sr if self._cached_display is not None else wf._samplerate
        if total <= 0 or sr <= 0:
            self._wf_panel.set_time_readout(0, 0, 0, show_samples=True)
            return
        self._wf_panel.set_time_readout(sample_pos, total, sr, show_samples=True)

    def _set_badge(self, text: str) -> None:
        if self._wf_panel is None:
            return
        badge = self._wf_panel._header_badge
        if not isinstance(badge, QLabel):
            return
        wanted = bool(text)
        badge.setText(text)
        badge.setProperty("wantedVisible", wanted)
        badge.setVisible(wanted and self._wf_panel.is_expanded())
