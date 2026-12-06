"""Phase 3 multi-track Strip Silence parallel loader, lane overlays, and calibrated sum."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import logging
import os
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal
import soundfile as sf

from sessionpreplib.monitor import (
    MonitorSumResult,
    mask_audio_to_regions,
    sum_tracks_for_monitoring,
)
from sessionpreplib.strip_silence import (
    StripPeakEnvelope,
    StripRegion,
    StripSilenceResult,
    compute_peak_envelope,
)

from ..analysis.worker import TopoMultiAudioWorker
from ..waveform.panel import WaveformPanel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Phase3MultiTrackSlot:
    """One loaded track inside a Phase 3 multi-track stacked preview."""

    entry_id: str
    filepath: str
    mtime_ns: int
    display_name: str
    ch_start: int
    ch_end: int
    audio: np.ndarray
    samplerate: int


@dataclass(frozen=True)
class Phase3MultiBundle:
    """Loaded stacked display channels, per-track slots, and channel metadata."""

    slots: tuple[Phase3MultiTrackSlot, ...]
    display_channels: list[np.ndarray]
    labels: list[str]
    lane_sides: list[int | None]
    lane_color_indices: list[int]
    samplerate: int
    total_samples: int
    wf_result: dict[str, Any]


def build_fast_multi_waveform_result(
    channels: list[np.ndarray], sr: int,
) -> dict[str, Any]:
    """Build a WaveformWidget precomputed payload for stacked channels without spectrogram."""
    total = int(channels[0].shape[0]) if channels else 0
    peak_sample, peak_channel, peak_db, peak_amp = 0, 0, float("-inf"), 0.0
    if total > 0 and channels:
        best_abs = -1.0
        for ch_idx, ch in enumerate(channels):
            finite_mask = np.isfinite(ch)
            if not np.any(finite_mask):
                continue
            vals = ch if np.all(finite_mask) else np.where(finite_mask, ch, 0.0)
            p_max = int(np.argmax(vals))
            p_min = int(np.argmin(vals))
            v_max, v_min = float(vals[p_max]), float(vals[p_min])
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


def assemble_multi_bundle(
    loaded_tracks: Sequence[tuple[str, str, int, str, np.ndarray, int]],
) -> Phase3MultiBundle:
    """Assemble per-track audio arrays into equal-length stacked lanes + metadata."""
    rates = {int(t[5]) for t in loaded_tracks}
    if len(rates) > 1:
        ordered_rates = ", ".join(f"{r} Hz" for r in sorted(rates))
        raise ValueError(f"Cannot stack tracks with mixed sample rates ({ordered_rates}).")
    max_len = max((int(a.shape[0]) for *_rest, a, _sr in loaded_tracks), default=0)
    sr = int(loaded_tracks[0][5]) if loaded_tracks else 44100
    slots: list[Phase3MultiTrackSlot] = []
    display_channels: list[np.ndarray] = []
    labels: list[str] = []
    lane_sides: list[int | None] = []
    lane_color_indices: list[int] = []
    ch_cursor = 0
    for trk_idx, (entry_id, fp, mt, disp_name, raw_audio, track_sr) in enumerate(loaded_tracks):
        arr = raw_audio if raw_audio.ndim == 2 else raw_audio.reshape(-1, 1)
        n_ch = int(arr.shape[1])
        slots.append(Phase3MultiTrackSlot(entry_id, fp, mt, disp_name, ch_cursor, ch_cursor + n_ch, arr, int(track_sr)))
        labels.extend(WaveformPanel.format_track_channel_labels(disp_name, n_ch))
        for c in range(n_ch):
            lane = arr[:, c]
            if lane.shape[0] < max_len:
                padded = np.zeros(max_len, dtype=np.float32)
                padded[: lane.shape[0]] = lane
                display_channels.append(padded)
            else:
                display_channels.append(lane)
            lane_sides.append(TopoMultiAudioWorker._channel_stereo_side(n_ch, c))
            lane_color_indices.append(trk_idx)
        ch_cursor += n_ch
    wf_res = build_fast_multi_waveform_result(display_channels, sr)
    return Phase3MultiBundle(
        slots=tuple(slots),
        display_channels=display_channels,
        labels=labels,
        lane_sides=lane_sides,
        lane_color_indices=lane_color_indices,
        samplerate=sr,
        total_samples=max_len,
        wf_result=wf_res,
    )


def build_multi_monitor_mix(
    bundle: Phase3MultiBundle,
    strip_results: dict[str, StripSilenceResult | None],
    *,
    apply_strip_mute: bool,
    pan_law_db: float,
) -> MonitorSumResult:
    """Sum multi-track Phase 3 audio with optional per-track Strip Silence gap muting."""
    arrays: list[np.ndarray] = []
    for slot in bundle.slots:
        res = strip_results.get(slot.entry_id) if apply_strip_mute else None
        if res is not None:
            tuples = [
                (r.start_sample, r.end_sample, r.fade_in_samples, r.fade_out_samples)
                for r in res.regions
            ]
            arrays.append(mask_audio_to_regions(slot.audio, tuples))
        else:
            arrays.append(slot.audio)
    return sum_tracks_for_monitoring(arrays, pan_law_db=pan_law_db)


def build_solo_lane_audio(
    bundle: Phase3MultiBundle,
    channel: int,
    mode: str,
    strip_results: dict[str, StripSilenceResult | None],
    *,
    apply_strip_mute: bool,
) -> tuple[np.ndarray, str]:
    """Extract a soloed lane preserving stereo placement and optional per-track strip mute."""
    lane = np.asarray(bundle.display_channels[channel], dtype=np.float32)
    if apply_strip_mute:
        owner = next((s for s in bundle.slots if s.ch_start <= channel < s.ch_end), None)
        res = strip_results.get(owner.entry_id) if owner is not None else None
        if res is not None:
            tuples = [
                (r.start_sample, r.end_sample, r.fade_in_samples, r.fade_out_samples)
                for r in res.regions
            ]
            lane = mask_audio_to_regions(lane, tuples)
    lane64 = np.asarray(lane, dtype=np.float64)
    side = bundle.lane_sides[channel] if channel < len(bundle.lane_sides) else None
    if mode == "channel_as_is" and side in (0, 1):
        stereo = np.zeros((lane64.shape[0], 2), dtype=np.float64)
        stereo[:, side] = lane64
        return stereo, "as_is"
    return lane64, "mono"


def synthetic_merged_result(
    regions: tuple[StripRegion, ...], total_samples: int,
) -> StripSilenceResult:
    """Wrap merged kept intervals across selected tracks into a StripSilenceResult."""
    kept = sum(r.length_samples for r in regions)
    ratio = max(0.0, min(1.0, 1.0 - (kept / float(total_samples)))) if total_samples > 0 else 0.0
    return StripSilenceResult(regions, total_samples, kept, ratio, False, False)


class Phase3MultiAudioWorker(QThread):
    """Parallel reader + peak envelope builder for Phase 3 multi-track waveform preview."""

    loaded = Signal(int, object, object)  # request_id, Phase3MultiBundle, dict[(fp, mt), StripPeakEnvelope]
    failed = Signal(int, str)

    def __init__(
        self,
        request_id: int,
        specs: list[tuple[str, str, int, str, bool]],  # (entry_id, fp, mtime, disp_name, need_env)
        cached_audio: dict[tuple[str, int], tuple[np.ndarray, int]],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._request_id = request_id
        self._specs = list(specs)
        self._cached = dict(cached_audio)
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()
        self.requestInterruption()

    def _read_one(
        self, fp: str, mt: int, need_env: bool,
    ) -> tuple[str, int, np.ndarray, int, StripPeakEnvelope | None]:
        cached = self._cached.get((fp, mt))
        if cached is not None:
            audio, sr = cached
        else:
            audio, sr = sf.read(fp, dtype="float32", always_2d=True)
            audio.setflags(write=False)
        env = compute_peak_envelope(audio, int(sr)) if (need_env and not self._cancelled.is_set()) else None
        return fp, mt, audio, int(sr), env

    def run(self) -> None:
        if self._cancelled.is_set() or not self._specs:
            return
        try:
            unique_jobs: dict[tuple[str, int], bool] = {}
            for _eid, fp, mt, _name, need_env in self._specs:
                unique_jobs[(fp, mt)] = unique_jobs.get((fp, mt), False) or need_env
            decoded: dict[tuple[str, int], tuple[np.ndarray, int]] = {}
            envelopes: dict[tuple[str, int], StripPeakEnvelope] = {}
            workers = min(8, max(2, os.cpu_count() or 4), len(unique_jobs))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(self._read_one, fp, mt, need_env)
                    for (fp, mt), need_env in unique_jobs.items()
                ]
                for fut in as_completed(futs):
                    if self._cancelled.is_set():
                        pool.shutdown(wait=False, cancel_futures=True)
                        return
                    fp, mt, audio, sr, env = fut.result()
                    decoded[(fp, mt)] = (audio, sr)
                    if env is not None:
                        envelopes[(fp, mt)] = env
            if self._cancelled.is_set():
                return
            ordered = [
                (eid, fp, mt, name, decoded[(fp, mt)][0], decoded[(fp, mt)][1])
                for eid, fp, mt, name, _ne in self._specs
            ]
            bundle = assemble_multi_bundle(ordered)
        except Exception as exc:
            if not self._cancelled.is_set():
                self.failed.emit(self._request_id, str(exc))
            return
        if not self._cancelled.is_set():
            self.loaded.emit(self._request_id, bundle, envelopes)
