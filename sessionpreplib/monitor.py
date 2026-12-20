"""Sample-aligned file monitoring with bounded storage for device callbacks."""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
import os

import numpy as np

from .mix_bands import NEUTRAL_MIX_BANDS, MixBandFilterbank, MixBandState


_DEVICE_MIN_NORMAL = float(np.finfo(np.float32).tiny)

VALID_MONITOR_PAN_LAWS: tuple[str, ...] = ("-3", "0", "-6")
DEFAULT_MONITOR_PAN_LAW: str = "-3"
DEFAULT_MONITOR_TARGET_PEAK_DB: float = -1.0
DEFAULT_MONITOR_MAX_BOOST_DB: float = 12.0
DEFAULT_MONITOR_BOOST_FLOOR_DB: float = -60.0
_MIN_MONITOR_PAN_LAW_DB: float = -60.0
_MIN_MONITOR_TARGET_PEAK_DB: float = -120.0
_MAX_MONITOR_BOOST_DB: float = 60.0
_ITU_FOLD_GAIN: float = 10.0 ** (-3.0 / 20.0)
MIN_LOOP_SECONDS: float = 0.050


def min_loop_samples(sample_rate: float) -> int:
    """Return the minimum valid loop region length in samples (>= 50 ms, >= 64 samples)."""
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    return max(64, math.ceil(MIN_LOOP_SECONDS * sample_rate))


def _parse_loop_bound(value: object) -> int | None:
    """Convert one integer or finite float sample bound without raising."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return int(fv) if math.isfinite(fv) else None
    return None


def _same_raw_loop_range(a: object, b: object) -> bool:
    """Allocation-free, non-raising equality fast-path for raw UI ``loop_range`` values."""
    if a is b:
        return True
    if not (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == 2 and len(b) == 2):
        return False
    a0, a1 = a
    b0, b1 = b
    return (
        type(a0) is int
        and type(a1) is int
        and type(b0) is int
        and type(b1) is int
        and a0 == b0
        and a1 == b1
    )


def _normalize_loop_range(
    loop_range: object,
    total_samples: int,
    min_samples: int,
) -> tuple[int, int] | None:
    """Defensively validate and clamp a sample loop range ``(start, end)`` without raising."""
    if loop_range is None or total_samples < min_samples:
        return None
    if not isinstance(loop_range, (tuple, list)) or len(loop_range) != 2:
        return None
    start = _parse_loop_bound(loop_range[0])
    end = _parse_loop_bound(loop_range[1])
    if start is None or end is None:
        return None
    if start > end:
        start, end = end, start
    start = max(0, min(start, total_samples))
    end = max(0, min(end, total_samples))
    if end - start < min_samples:
        return None
    return (start, end)


@dataclass(frozen=True)
class MonitorSumResult:
    """Calibrated multi-track monitoring sum and its uniform leveling telemetry."""

    audio: np.ndarray
    raw_peak: float
    applied_gain_db: float
    pan_law_db: float


def parse_monitor_pan_law_db(value: object) -> float:
    """Resolve a persisted or numeric pan-law preference to ``-3.0``, ``0.0``, or ``-6.0`` dB."""
    text = str(value).strip() if value is not None else ""
    if text in VALID_MONITOR_PAN_LAWS:
        return float(text)
    try:
        numeric = float(text)
    except ValueError:
        return float(DEFAULT_MONITOR_PAN_LAW)
    for valid in VALID_MONITOR_PAN_LAWS:
        if math.isclose(numeric, float(valid), abs_tol=1e-6):
            return float(valid)
    return float(DEFAULT_MONITOR_PAN_LAW)


def format_monitor_pan_law_choice(value: object) -> str:
    """Normalize a persisted or numeric pan-law value to its canonical choice token."""
    return str(int(round(parse_monitor_pan_law_db(value))))


_PARALLEL_SUM_MIN_SAMPLES: int = 262_144
_SUBNORMAL_FLUSH_CHUNK: int = 262_144


def _normalize_monitor_tracks(
    track_arrays: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], int, int]:
    """Validate and normalize monitoring inputs to 2-D floating arrays."""
    if not track_arrays:
        raise ValueError("At least one track array is required for monitoring sum.")
    normalized: list[np.ndarray] = []
    max_samples = 0
    max_ch = 0
    for arr in track_arrays:
        raw = np.asarray(arr)
        a = raw if raw.dtype in (np.float32, np.float64) else np.asarray(raw, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, np.newaxis]
        elif a.ndim != 2 or a.shape[1] < 1:
            raise ValueError(f"Track audio must be 1-D or 2-D with >= 1 channel, got shape {a.shape}.")
        normalized.append(a)
        max_samples = max(max_samples, a.shape[0])
        max_ch = max(max_ch, a.shape[1])
    return normalized, max_samples, max_ch


def _assert_inputs_finite(normalized: Sequence[np.ndarray]) -> None:
    """Distinguish non-finite input samples from summation overflow on the rare non-finite path."""
    for a in normalized:
        if a.shape[0] == 0:
            continue
        low = float(np.min(a))
        high = float(np.max(a))
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("Preview contains non-finite samples.")


def _accumulate_monitor_slice(
    normalized: Sequence[np.ndarray],
    out: np.ndarray,
    out_ch: int,
    pan_gain: float,
    start: int,
    end: int,
) -> None:
    """Accumulate all tracks into disjoint output slice ``out[start:end]``."""
    target = out[start:end]
    with np.errstate(over="ignore", invalid="ignore"):
        for a in normalized:
            if a.shape[0] <= start:
                continue
            seg = a[start:min(end, a.shape[0])]
            if out_ch == 1:
                target[:seg.shape[0], 0] += seg[:, 0]
            else:
                _fold_track_to_stereo(seg, pan_gain, target)


def _fold_track_to_stereo(arr: np.ndarray, pan_gain: float, out: np.ndarray) -> None:
    """Accumulate one 2-D track symmetrically into stereo L/R monitoring buffer."""
    n, ch = arr.shape
    if n == 0:
        return
    if ch == 1:
        mono = arr[:, 0] if pan_gain == 1.0 else arr[:, 0] * pan_gain
        out[:n, 0] += mono
        out[:n, 1] += mono
    elif ch == 2:
        out[:n] += arr
    else:
        arr64 = np.asarray(arr, dtype=np.float64)
        if ch == 3:
            # LCR: Left, Right, centered Center
            center = arr64[:, 2] if pan_gain == 1.0 else arr64[:, 2] * pan_gain
            out[:n, 0] += arr64[:, 0] + center
            out[:n, 1] += arr64[:, 1] + center
        elif ch == 5:
            # 5.0 (SMPTE L, R, C, Ls, Rs): ITU-R BS.775 -3 dB Center and Surround
            center = arr64[:, 2] * _ITU_FOLD_GAIN
            out[:n, 0] += arr64[:, 0] + center + arr64[:, 3] * _ITU_FOLD_GAIN
            out[:n, 1] += arr64[:, 1] + center + arr64[:, 4] * _ITU_FOLD_GAIN
        elif ch == 6:
            # 5.1 (SMPTE L, R, C, LFE, Ls, Rs): BS.775-style symmetric fold (centered C & LFE)
            center_lfe = (arr64[:, 2] + arr64[:, 3]) * _ITU_FOLD_GAIN
            out[:n, 0] += arr64[:, 0] + center_lfe + arr64[:, 4] * _ITU_FOLD_GAIN
            out[:n, 1] += arr64[:, 1] + center_lfe + arr64[:, 5] * _ITU_FOLD_GAIN
        elif ch == 8:
            # 7.1 (SMPTE L, R, C, LFE, BL, BR, SL, SR): symmetric centered C/LFE + -3 dB surrounds
            center_lfe = (arr64[:, 2] + arr64[:, 3]) * _ITU_FOLD_GAIN
            out[:n, 0] += arr64[:, 0] + center_lfe + (arr64[:, 4] + arr64[:, 6]) * _ITU_FOLD_GAIN
            out[:n, 1] += arr64[:, 1] + center_lfe + (arr64[:, 5] + arr64[:, 7]) * _ITU_FOLD_GAIN
        else:
            pair_count = (ch // 2) * 2
            out[:n, 0] += np.sum(arr64[:, 0:pair_count:2], axis=1, dtype=np.float64)
            out[:n, 1] += np.sum(arr64[:, 1:pair_count:2], axis=1, dtype=np.float64)
            if ch % 2 == 1:
                tail = arr64[:, -1] if pan_gain == 1.0 else arr64[:, -1] * pan_gain
                out[:n, 0] += tail
                out[:n, 1] += tail


def _apply_uniform_leveling(
    out: np.ndarray,
    raw_peak: float,
    *,
    target_peak_db: float,
    max_boost_db: float,
    boost_floor_db: float,
) -> float:
    """Apply two-stage FTZ-safe uniform sample-peak leveling and flush subnormals."""
    if raw_peak <= _DEVICE_MIN_NORMAL:
        out.fill(0.0)
        return 0.0
    raw_peak_db = 20.0 * math.log10(raw_peak)
    if raw_peak_db > target_peak_db:
        applied_gain_db = target_peak_db - raw_peak_db
    elif raw_peak_db >= boost_floor_db and max_boost_db > 0.0:
        applied_gain_db = min(target_peak_db - raw_peak_db, max_boost_db)
    else:
        applied_gain_db = 0.0
    if applied_gain_db != 0.0:
        # Two-stage sqrt gain keeps multipliers normal even at max-finite float64 peaks.
        half_gain = 10.0 ** (applied_gain_db / 40.0)
        out *= half_gain
        out *= half_gain
    for s in range(0, out.shape[0], _SUBNORMAL_FLUSH_CHUNK):
        chunk = out[s : s + _SUBNORMAL_FLUSH_CHUNK]
        chunk[np.abs(chunk) < _DEVICE_MIN_NORMAL] = 0.0
    return applied_gain_db


def sum_tracks_for_monitoring(
    track_arrays: Sequence[np.ndarray],
    *,
    pan_law_db: float = -3.0,
    target_peak_db: float = DEFAULT_MONITOR_TARGET_PEAK_DB,
    max_boost_db: float = DEFAULT_MONITOR_MAX_BOOST_DB,
    boost_floor_db: float = DEFAULT_MONITOR_BOOST_FLOOR_DB,
) -> MonitorSumResult:
    """Sum multiple tracks for offline listening-aid monitoring with uniform leveling.

    Latency: 0 samples (purely linear, stateless offline sum; never printed to output).
    Channel folding: All-mono inputs return 1-D mono; mixed or stereo/multichannel inputs
    fold symmetrically to 2-ch stereo (mono centered by ``10 ** (pan_law_db / 20)``,
    LCR/5.0/5.1 folded with symmetric L/R & centered C/LFE) so L/R balance is preserved.
    Ceiling & worst-case output: Uniform sample-peak leveling bounds output sample peak
    to ``<= 10 ** (target_peak_db / 20)`` (default ``-1.0 dBFS`` sample peak; inter-sample
    peaks on bright/hot stems may exceed sample peak). Upward boost is capped at
    ``max_boost_db`` and gated off below ``boost_floor_db`` (default ``-60.0 dBFS``) so
    silent noise floors never wind up. Subnormal samples are flushed to exact ``0.0``.
    """
    if not (math.isfinite(pan_law_db) and _MIN_MONITOR_PAN_LAW_DB <= pan_law_db <= 0.0):
        raise ValueError(f"pan_law_db must be in [{_MIN_MONITOR_PAN_LAW_DB}, 0.0], got {pan_law_db!r}.")
    if not (math.isfinite(target_peak_db) and _MIN_MONITOR_TARGET_PEAK_DB <= target_peak_db <= 0.0):
        raise ValueError(f"target_peak_db must be in [{_MIN_MONITOR_TARGET_PEAK_DB}, 0.0], got {target_peak_db!r}.")
    if not (math.isfinite(max_boost_db) and 0.0 <= max_boost_db <= _MAX_MONITOR_BOOST_DB):
        raise ValueError(f"max_boost_db must be in [0.0, {_MAX_MONITOR_BOOST_DB}], got {max_boost_db!r}.")
    if not (math.isfinite(boost_floor_db) and _MIN_MONITOR_TARGET_PEAK_DB <= boost_floor_db <= 0.0):
        raise ValueError(f"boost_floor_db must be in [{_MIN_MONITOR_TARGET_PEAK_DB}, 0.0], got {boost_floor_db!r}.")

    normalized, max_samples, max_ch = _normalize_monitor_tracks(track_arrays)
    out_ch = 1 if max_ch == 1 else 2
    out = np.zeros((max_samples, out_ch), dtype=np.float64)
    pan_gain = 10.0 ** (pan_law_db / 20.0)

    if max_samples == 0:
        audio = out[:, 0] if out_ch == 1 else out
        return MonitorSumResult(audio=audio, raw_peak=0.0, applied_gain_db=0.0, pan_law_db=pan_law_db)

    n_workers = min(4, os.cpu_count() or 1)
    if max_samples >= _PARALLEL_SUM_MIN_SAMPLES and len(normalized) >= 2 and n_workers > 1:
        slices = [(i * max_samples // n_workers, (i + 1) * max_samples // n_workers) for i in range(n_workers)]
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(lambda sl: _accumulate_monitor_slice(normalized, out, out_ch, pan_gain, sl[0], sl[1]), slices))
    else:
        _accumulate_monitor_slice(normalized, out, out_ch, pan_gain, 0, max_samples)

    low = float(np.min(out))
    high = float(np.max(out))
    if not (math.isfinite(low) and math.isfinite(high)):
        _assert_inputs_finite(normalized)
        raise ValueError("Monitoring sum overflowed to non-finite samples.")
    raw_peak = max(-low, high)
    applied_gain_db = _apply_uniform_leveling(
        out,
        raw_peak,
        target_peak_db=target_peak_db,
        max_boost_db=max_boost_db,
        boost_floor_db=boost_floor_db,
    )
    audio = np.ascontiguousarray(out[:, 0]) if out_ch == 1 else out
    return MonitorSumResult(
        audio=audio,
        raw_peak=raw_peak,
        applied_gain_db=applied_gain_db,
        pan_law_db=pan_law_db,
    )


def mask_audio_to_regions(
    audio: np.ndarray,
    regions: Sequence[tuple[int, int, int, int]],
) -> np.ndarray:
    """Return a float32 copy of *audio* muted outside kept ``(start, end, fade_in, fade_out)`` regions.

    Applies half-Hann cosine ramps at interior kept-region edges so muting individual
    stripped tracks inside a calibrated multi-track monitoring sum avoids boundary clicks.
    """
    raw = np.asarray(audio, dtype=np.float32)
    out = np.zeros_like(raw, dtype=np.float32)
    n_samples = int(raw.shape[0]) if raw.ndim >= 1 else 0
    if n_samples == 0 or not regions:
        return out
    is_2d = raw.ndim == 2
    for start, end, fade_in, fade_out in regions:
        s = max(0, min(n_samples, int(start)))
        e = max(s, min(n_samples, int(end)))
        seg_len = e - s
        if seg_len <= 0:
            continue
        seg = raw[s:e].copy()
        fi = min(max(0, int(fade_in)), seg_len // 2) if s > 0 else 0
        fo = min(max(0, int(fade_out)), seg_len - fi) if e < n_samples else 0
        if fi > 0:
            angles = np.linspace(0.0, np.pi, fi + 2, dtype=np.float32)[1:-1]
            ramp = 0.5 - 0.5 * np.cos(angles)
            seg[:fi] *= ramp[:, np.newaxis] if is_2d else ramp
        if fo > 0:
            angles = np.linspace(0.0, np.pi, fo + 2, dtype=np.float32)[1:-1]
            ramp = 0.5 + 0.5 * np.cos(angles)
            seg[seg_len - fo :] *= ramp[:, np.newaxis] if is_2d else ramp
        out[s:e] = seg
    return out


class MonitorPad:
    """Common peak-based attenuation for both sources before device conversion."""

    def __init__(self, *sources):
        peak = 0.
        for source in sources:
            low = float(np.min(source, initial=0.))
            high = float(np.max(source, initial=0.))
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError("Preview contains non-finite samples.")
            peak = max(peak, -low, high)
        self.peak = peak
        self.decibels = -math.ceil(200 * math.log10(peak)) / 10 if peak > 1. else 0.
        # Half the dB attenuation applied twice stays normal even for a
        # maximum-finite DOUBLE source on a device that flushes denormals.
        self.half_gain = 10 ** (self.decibels / 40)

    def apply(self, samples, out=None):
        if out is None:
            out = np.array(samples, dtype=np.float64, copy=True)
        else:
            np.copyto(out, samples)
        if self.half_gain != 1.:
            out *= self.half_gain
            out *= self.half_gain
        return out


@lru_cache(maxsize=16)
def monitor_fade(sample_rate):
    """Unit step of a 10 ms Blackman-windowed smoothing kernel."""
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    t = np.linspace(0., 1., max(2, round(.01 * sample_rate)))
    phase = (2 * np.pi) * t
    curve = t - (.5 * np.sin(phase) - .04 * np.sin(2 * phase)) / (.42 * 2 * np.pi)
    curve[0], curve[-1] = 0., 1.
    curve.setflags(write=False)
    return curve


def _routes(channels, mode, channel):
    """Input lanes and mixing divisor for each device output."""
    if channel is not None and 0 <= channel < channels:
        if mode == "channel_mono":
            return [((channel,), 1)]
        if mode == "channel_as_is":
            return [((channel,) if side == channel % 2 else (), len(range(side, channels, 2)))
                    for side in range(min(2, channels))]
    if mode == "mono":
        return [(range(channels), channels)]
    return [(range(side, channels, 2), len(range(side, channels, 2)))
            for side in range(min(2, channels))]


@dataclass(slots=True)
class _ChunkFade:
    elapsed: int = 0
    head: int = 0
    remaining: int = 0
    tail: int = 0
    stopping: bool = False


@dataclass(slots=True)
class _RenderFlags:
    target: bool = False
    mono_target: bool = False
    stopping: bool = False
    blending: bool = False
    mono_blending: bool = False
    weights: np.ndarray | None = None
    mono_weights: np.ndarray | None = None


class MonitorPlayback:
    """One stream's audio state. Only render() advances the playhead.

    The UI sets selected, mono_fold, mix_bands, loop_range and stopping. The
    device thread reads them at block boundaries. All audio scratch is
    allocated before the device opens.
    """

    _CHUNK = 256

    def __init__(
        self,
        original,
        rate,
        start=0,
        mode="as_is",
        channel=None,
        *,
        audition=None,
        corrected=False,
        mono_fold: bool = False,
        mix_bands: MixBandState = NEUTRAL_MIX_BANDS,
        loop_range: tuple[int, int] | None = None,
    ):
        source = audition.original if audition is not None else original
        n_frames = len(source)
        if n_frames == 0:
            n_ch = source.shape[1] if (getattr(source, "ndim", 1) == 2 and source.shape[1] > 0) else 1
            self.original = np.zeros((0, n_ch), dtype=np.float64)
            self.corrected = self.original
        else:
            self.original = source.reshape(n_frames, -1)
            self.corrected = (audition.corrected.reshape(self.original.shape)
                              if audition is not None else self.original)
        self.sample_rate = rate
        self.start = start if 0 <= start < n_frames else 0
        self.position = self.start
        self.selected = self._target = corrected
        self.mono_fold = self._mono_target = bool(mono_fold)
        self.mix_bands: MixBandState = mix_bands
        self.stopping = False
        self._stop_offset = 0
        self._rendered_samples = 0
        self._routes = _routes(self.original.shape[1], mode, channel)
        self.channels = len(self._routes)
        self._solo_side: int | None = (
            channel % 2
            if (mode == "channel_as_is" and channel is not None and 0 <= channel < self.original.shape[1])
            else None
        )
        src_ch = self.original.shape[1]
        if self._solo_side is None and self.channels == 2 and src_ch > 2:
            self._mono_w0 = ((src_ch + 1) // 2) / float(src_ch)
            self._mono_w1 = (src_ch // 2) / float(src_ch)
        else:
            self._mono_w0 = 0.5
            self._mono_w1 = 0.5
        self.monitor_pad = audition.monitor_pad if audition is not None else MonitorPad(self.original)
        self._curve = monitor_fade(rate)
        self._release = self._curve[::-1]
        self._init_loop_state(rate, loop_range)
        self._init_scratch_buffers(rate, mix_bands)
        self._prime_mix_bank_if_needed()

    def _init_loop_state(self, rate: float, loop_range: tuple[int, int] | None) -> None:
        self._min_loop_samples = max(2 * len(self._curve), min_loop_samples(rate))
        self.loop_range: tuple[int, int] | None = loop_range
        self._last_loop_range: object = loop_range
        self._loop_update_pending = False
        self._active_loop: tuple[int, int] | None = _normalize_loop_range(
            loop_range, len(self.original), self._min_loop_samples
        )
        self._loop_engaged: bool = bool(
            self._active_loop is not None and self.position < self._active_loop[1]
        )
        self._xfade_src_pos = -1
        self._xfade_offset = 0
        self._xfade_len = 0
        self._pre_fade_active = False
        self._pre_fade_start = 0
        self._pre_fade_end = 0
        self._pre_fade_in_pos = -1

    def _init_scratch_buffers(self, rate: float, mix_bands: MixBandState) -> None:
        self._blend = np.empty_like(self._curve)
        self._next_blend = np.empty_like(self._curve)
        self._blend_offset = len(self._curve)
        self._mono_blend = np.empty_like(self._curve)
        self._mono_next = np.empty_like(self._curve)
        self._mono_offset = len(self._curve)
        self._lane, self._other, self._addend, self._mono_mid = np.empty((4, self._CHUNK))
        self._stereo = np.empty((self._CHUNK, self.channels), dtype=np.float64)
        self._xfade_stereo = np.empty((self._CHUNK, self.channels), dtype=np.float64)
        self._xfade_inv = np.empty(self._CHUNK, dtype=np.float64)
        self._invalid = np.empty(self._CHUNK, dtype=bool)
        self._render_flags = _RenderFlags()
        self._chunk_fade = _ChunkFade()
        self._mix_bank = MixBandFilterbank(rate, self.channels, mix_bands, max_chunk=self._CHUNK)

    def prepare_start(self) -> None:
        """Apply any pre-start loop_range updates off the audio thread before opening the stream."""
        if self._rendered_samples == 0:
            self._sync_loop_state()

    def _is_transition_busy(self) -> bool:
        if self._xfade_offset < self._xfade_len or self._pre_fade_active:
            return True
        if not self._loop_engaged:
            rem = len(self.original) - self.position
            if 0 < rem < len(self._curve):
                return True
        return False

    def _sync_loop_state(self) -> None:
        """Apply live UI loop_range updates cleanly, deferring during any active 10 ms fade."""
        raw = self.loop_range
        if _same_raw_loop_range(raw, self._last_loop_range) and not self._loop_update_pending:
            return
        if self._rendered_samples > 0 and self._is_transition_busy():
            self._loop_update_pending = True
            return
        self._last_loop_range = raw
        self._loop_update_pending = False
        new_loop = _normalize_loop_range(raw, len(self.original), self._min_loop_samples)
        if new_loop == self._active_loop:
            return
        if new_loop is None:
            self._active_loop = None
            self._loop_engaged = False
            return
        new_start, new_end = new_loop
        if self._rendered_samples == 0:
            self._active_loop = new_loop
            if self.position >= new_end:
                self.start = new_start
                self.position = new_start
                if not self.mix_bands.is_neutral:
                    self._mix_bank.reset_states()
                    self._prime_mix_bank_if_needed()
            self._loop_engaged = True
            return
        fade_len = len(self._curve)
        wrap_start = (new_end - fade_len) if (new_end + fade_len > len(self.original)) else new_end
        if self.position < wrap_start:
            self._active_loop = new_loop
            self._loop_engaged = True
            return
        if 0 < len(self.original) - self.position < fade_len:
            self._loop_update_pending = True
            return
        self._active_loop = new_loop
        # Clean seamless transition: fade from 0 if we just finished EOF fade-out, else crossfade from position.
        self._xfade_src_pos = -1 if self.position >= len(self.original) else self.position
        self._xfade_offset = 0
        self._xfade_len = fade_len
        self.position = new_start
        self._loop_engaged = True

    def _maybe_latch_pre_fade(self) -> None:
        """Latch EOF-adjacent pre-fade state on entry so live edits never disturb an in-flight fade."""
        if self._pre_fade_active or not self._loop_engaged or self._active_loop is None:
            return
        loop_start, loop_end = self._active_loop
        fade_len = len(self._curve)
        if loop_end + fade_len <= len(self.original):
            return
        if loop_end - fade_len <= self.position < loop_end:
            self._pre_fade_active = True
            self._pre_fade_start = loop_start
            self._pre_fade_end = loop_end
            self._pre_fade_in_pos = (loop_start - fade_len) if loop_start >= fade_len else -1

    def _prime_mix_bank_if_needed(self) -> None:
        warmup = self._mix_bank.warmup_samples
        if self.start <= 0 or warmup <= 0 or self.mix_bands.is_neutral:
            return
        pre_start = max(0, self.start - warmup)
        src = self.corrected if self._target else self.original
        pos = pre_start
        while pos < self.start:
            count = min(self._CHUNK, self.start - pos)
            buf = self._stereo[:count]
            for side, (indices, divisor) in enumerate(self._routes):
                self._route_at(src, pos, indices, divisor, buf[:, side])
            self._apply_mono_fold(buf, count, False, None, self._mono_target)
            self._mix_bank.prime_history(buf, warmup=True)
            pos += count

    def _select_step(self, target: bool, current: bool, buf: np.ndarray, nxt: np.ndarray, offset: int):
        length = len(self._curve)
        remaining = length - offset
        nxt[:remaining] = buf[offset:]
        nxt[remaining:] = current
        if target:
            np.add(nxt, self._curve, out=nxt)
        else:
            np.subtract(nxt, self._curve, out=nxt)
        return nxt, buf, 0, target

    def _select(self, target):
        self._blend, self._next_blend, self._blend_offset, self._target = self._select_step(
            target, self._target, self._blend, self._next_blend, self._blend_offset,
        )

    def _select_mono(self, target: bool) -> None:
        self._mono_blend, self._mono_next, self._mono_offset, self._mono_target = self._select_step(
            target, self._mono_target, self._mono_blend, self._mono_next, self._mono_offset,
        )

    def _route_at(self, source, pos: int, indices, divisor: int, lane: np.ndarray) -> None:
        count = len(lane)
        if not indices or pos < 0 or pos >= len(source):
            lane.fill(0.)
            return
        avail = min(count, len(source) - pos)
        stop = pos + avail
        target_lane = lane[:avail]
        self.monitor_pad.apply(source[pos:stop, indices[0]], out=target_lane)
        for index in indices[1:]:
            addend = self._addend[:avail]
            self.monitor_pad.apply(source[pos:stop, index], out=addend)
            np.add(target_lane, addend, out=target_lane)
        if divisor > 1:
            target_lane /= divisor
        if avail < count:
            lane[avail:].fill(0.)

    def _route_chunk_at(
        self, pos: int, stereo: np.ndarray, count: int, flags: _RenderFlags,
    ) -> None:
        for side, (indices, divisor) in enumerate(self._routes):
            lane = stereo[:, side]
            if flags.blending and flags.weights is not None:
                other = self._other[:count]
                self._route_at(self.original, pos, indices, divisor, lane)
                self._route_at(self.corrected, pos, indices, divisor, other)
                np.subtract(other, lane, out=other)
                np.multiply(other, flags.weights, out=other)
                np.add(lane, other, out=lane)
            else:
                self._route_at(self.corrected if flags.target else self.original, pos, indices, divisor, lane)

    def _apply_mono_fold(self, stereo: np.ndarray, count: int, blending: bool, weights, target: bool) -> None:
        if self.channels != 2 or (not blending and not target):
            return
        if self._solo_side is not None:
            active = stereo[:, self._solo_side]
            other = stereo[:, 1 - self._solo_side]
            if blending:
                np.multiply(active, weights, out=other)
            else:
                np.copyto(other, active)
            return
        left, right = stereo[:, 0], stereo[:, 1]
        mid = self._mono_mid[:count]
        if self._mono_w0 == 0.5:
            np.add(left, right, out=mid)
            mid *= 0.5
        else:
            np.multiply(left, self._mono_w0, out=mid)
            delta = self._lane[:count]
            np.multiply(right, self._mono_w1, out=delta)
            mid += delta
        if blending:
            delta = self._lane[:count]
            np.subtract(mid, left, out=delta)
            delta *= weights
            left += delta
            np.subtract(mid, right, out=delta)
            delta *= weights
            right += delta
        else:
            np.copyto(left, mid)
            np.copyto(right, mid)

    def _blend_streams(
        self,
        primary: np.ndarray,
        secondary: np.ndarray | None,
        primary_w: np.ndarray,
        secondary_w: np.ndarray | None,
    ) -> None:
        for side in range(self.channels):
            lane = primary[:, side]
            np.multiply(lane, primary_w, out=lane)
            if secondary is not None and secondary_w is not None:
                sec = secondary[:, side]
                np.multiply(sec, secondary_w, out=sec)
                np.add(lane, sec, out=lane)

    def _apply_loop_crossfades(
        self, stereo: np.ndarray, count: int, flags: _RenderFlags,
    ) -> None:
        """Apply exact-period C2 Blackman crossfades before the LR8 filterbank."""
        if self._xfade_offset < self._xfade_len:
            w = self._curve[self._xfade_offset:self._xfade_offset + count]
            if self._xfade_src_pos >= 0:
                sec = self._xfade_stereo[:count]
                self._route_chunk_at(self._xfade_src_pos, sec, count, flags)
                self._apply_mono_fold(sec, count, flags.mono_blending, flags.mono_weights, flags.mono_target)
                inv = self._xfade_inv[:count]
                np.subtract(1.0, w, out=inv)
                self._blend_streams(stereo, sec, w, inv)
                self._xfade_src_pos += count
            else:
                self._blend_streams(stereo, None, w, None)
            self._xfade_offset += count
            return

        if not self._pre_fade_active:
            return
        fade_len = len(self._curve)
        offset = self.position - (self._pre_fade_end - fade_len)
        w = self._curve[offset:offset + count]
        inv = self._xfade_inv[:count]
        np.subtract(1.0, w, out=inv)
        if self._pre_fade_in_pos >= 0:
            sec = self._xfade_stereo[:count]
            self._route_chunk_at(self._pre_fade_in_pos + offset, sec, count, flags)
            self._apply_mono_fold(sec, count, flags.mono_blending, flags.mono_weights, flags.mono_target)
            self._blend_streams(stereo, sec, inv, w)
        else:
            self._blend_streams(stereo, None, inv, None)

    def _chunk_limit(self, max_count: int) -> int:
        """Clamp chunk size so crossfades and loop boundaries never straddle a chunk."""
        fade_len = len(self._curve)
        count = max_count
        if self._xfade_offset < self._xfade_len:
            count = min(count, self._xfade_len - self._xfade_offset)
        if self._pre_fade_active:
            return min(count, self._pre_fade_end - self.position)
        if self._loop_engaged and self._active_loop is not None:
            _, loop_end = self._active_loop
            count = min(count, loop_end - self.position)
            if loop_end + fade_len > len(self.original):
                pre_fade_start = loop_end - fade_len
                if self.position < pre_fade_start:
                    count = min(count, pre_fade_start - self.position)
        return count

    def _advance_loop_wrap(self) -> None:
        """Wrap playhead at loop_end back to loop_start with exact period L = E - S."""
        fade_len = len(self._curve)
        if self._pre_fade_active:
            if self.position < self._pre_fade_end:
                return
            self._pre_fade_active = False
            if self._pre_fade_in_pos >= 0:
                self.position = self._pre_fade_start
                return
            # Full-track fade-out just reached exact 0.0: if loop was cleared mid-fade, exit cleanly at 0.0.
            if self._loop_update_pending and _normalize_loop_range(
                self.loop_range, len(self.original), self._min_loop_samples
            ) is None:
                self._active_loop = None
                self._loop_engaged = False
                self._last_loop_range = self.loop_range
                self._loop_update_pending = False
                self.position = len(self.original)
                return
            self.position = self._pre_fade_start
            self._xfade_src_pos = -1
            self._xfade_offset = 0
            self._xfade_len = fade_len
            return

        if not self._loop_engaged or self._active_loop is None:
            return
        loop_start, loop_end = self._active_loop
        if self.position < loop_end:
            return
        self.position = loop_start
        self._xfade_src_pos = loop_end
        self._xfade_offset = 0
        self._xfade_len = fade_len

    def _available_frames(self, out_len: int, written: int, stopping: bool) -> int:
        if self._loop_engaged:
            avail = out_len
        else:
            avail = min(out_len, written + max(0, len(self.original) - self.position))
        if stopping:
            avail = min(avail, written + max(0, len(self._curve) - self._stop_offset))
        return avail

    def _finalize_chunk(
        self, stereo: np.ndarray, out: np.ndarray, written: int, count: int, fade: _ChunkFade,
    ) -> None:
        invalid = self._invalid[:count]
        magnitude = self._addend[:count]
        for side in range(self.channels):
            lane = stereo[:, side]
            if fade.head:
                lane[:fade.head] *= self._curve[fade.elapsed:fade.elapsed + fade.head]
            if fade.tail:
                lane[-fade.tail:] *= self._curve[fade.remaining:fade.remaining + fade.tail][::-1]
            if fade.stopping:
                lane *= self._release[self._stop_offset:self._stop_offset + count]
            np.isfinite(lane, out=invalid)
            np.logical_not(invalid, out=invalid)
            np.copyto(lane, 0., where=invalid)
            np.maximum(lane, -1., out=lane)
            np.minimum(lane, 1., out=lane)
            np.absolute(lane, out=magnitude)
            np.less(magnitude, _DEVICE_MIN_NORMAL, out=invalid)
            np.copyto(lane, 0., where=invalid)
            out[written:written + count, side] = lane

    def render(self, out):
        """Fill the entire device buffer, returning True after the last frame."""
        if len(self.original) == 0:
            out.fill(0.)
            return True
        target = self.selected
        if target != self._target:
            self._select(target)
        mono_target = self.mono_fold
        if self.channels == 2 and mono_target != self._mono_target:
            self._select_mono(mono_target)
        target_bands = self.mix_bands
        if target_bands != self._mix_bank.state:
            self._mix_bank.set_state(target_bands)
        self._sync_loop_state()

        stopping = self.stopping
        length = len(self._curve)
        flags = self._render_flags
        flags.target = target
        flags.mono_target = mono_target
        flags.stopping = stopping
        fade = self._chunk_fade
        fade.stopping = stopping
        written = 0
        available = self._available_frames(len(out), 0, stopping)
        while written < available:
            self._maybe_latch_pre_fade()
            count = self._chunk_limit(min(self._CHUNK, available - written))
            flags.blending = self._blend_offset < length
            if flags.blending:
                count = min(count, length - self._blend_offset)
            flags.mono_blending = self.channels == 2 and self._mono_offset < length
            if flags.mono_blending:
                count = min(count, length - self._mono_offset)
            if count <= 0:
                break
            flags.weights = self._blend[self._blend_offset:self._blend_offset + count] if flags.blending else None
            flags.mono_weights = (
                self._mono_blend[self._mono_offset:self._mono_offset + count] if flags.mono_blending else None
            )
            remaining = len(self.original) - (self.position + count)
            fade.elapsed = self._rendered_samples
            fade.head = min(count, max(0, length - self._rendered_samples))
            fade.remaining = remaining
            fade.tail = 0 if (self._loop_engaged or self._pre_fade_active) else min(count, max(0, length - remaining))
            stereo = self._stereo[:count]
            self._route_chunk_at(self.position, stereo, count, flags)
            self._apply_mono_fold(stereo, count, flags.mono_blending, flags.mono_weights, mono_target)
            self._apply_loop_crossfades(stereo, count, flags)
            self._mix_bank.process_in_place(stereo)
            self._finalize_chunk(stereo, out, written, count, fade)
            written += count
            self.position += count
            self._rendered_samples += count
            if flags.blending:
                self._blend_offset += count
            if flags.mono_blending:
                self._mono_offset += count
            if stopping:
                self._stop_offset += count
            prev_engaged = self._loop_engaged
            self._advance_loop_wrap()
            if self._loop_update_pending:
                self._sync_loop_state()
                available = self._available_frames(len(out), written, stopping)
            elif self._loop_engaged != prev_engaged:
                available = self._available_frames(len(out), written, stopping)
        out[written:] = 0.
        return (not self._loop_engaged and self.position >= len(self.original)) or (
            stopping and self._stop_offset == length
        )
