"""Block-streamed topological Signal Flow analyzer, stateful meters, and bounded memory pool (Phase 2)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from ..audio import block_window_sums, compute_peak_capped_gain, parse_rms_anchor_override
from ..fader_taper import DRY_OUTPUT_PEAK_CAP_DB, DRY_OUTPUT_TRUE_PEAK_CAP_DBTP, TRUE_PEAK_METER_L1_BOUND_DB
from .dag_placement import BaselineNodeMetrics
from .math import (
    ScaledContrib,
    accumulate_scaled_chunked,
    compute_unconstrained_bus_gain,
    db_to_lin,
    empty_like_format,
    normalize_track_buffer,
    sample_power_1d,
    select_subblock_hop,
    stereo_pan_matrix,
)
from .models import (
    HostGainLimits,
    MIN_SIGNAL_DB,
    MIN_SIGNAL_LIN,
    MixerTrack,
    PROTOOLS_GAIN_LIMITS,
    STREAM_METER_VERSION,
    SignalFlowEdge,
)

DEFAULT_STREAM_BLOCK_FRAMES = 65_536
DEFAULT_MAX_WORKING_BYTES = 256 * 1024 * 1024
_MIN_STREAM_BLOCK_FRAMES = 4_096
_TP_OVERLAP_PAD = 64
_STREAM_METER_VERSION = STREAM_METER_VERSION
_EXACT_WINDOW_CAP = 360_000
_MIN_EXACT_WINDOW_CAP = 16_384
_HIST_MIN_DB = -180.0
_HIST_STEP_DB = 0.01
_HIST_BINS = 32_768  # 128 KiB fixed O(1) histogram covering [-180.0, +147.68] dB
_DB_PER_OCTAVE = 20.0 * math.log10(2.0)
_SAFETY_EPS_DB = 1e-9


@dataclass(frozen=True, slots=True)
class StreamingAnalysisBudget:
    """Explicit working-memory, block-size, and worker budget for block-streamed analysis."""

    block_frames: int = DEFAULT_STREAM_BLOCK_FRAMES
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES
    max_workers: int = 1


@dataclass(slots=True)
class StreamingDiagnostics:
    """Measured working-set high-water mark, replay count, and runtime telemetry."""

    block_frames: int
    max_working_bytes: int
    effective_workers: int
    peak_live_blocks: int = 0
    peak_working_bytes: int = 0
    total_frames_processed: int = 0
    replay_count: int = 0
    elapsed_ms: float = 0.0
    budget_adjusted: bool = False
    budget_exceeded: bool = False
    unavailable_checks: list[str] = field(default_factory=list)
    meter_version: str = _STREAM_METER_VERSION


@dataclass(frozen=True, slots=True)
class TruePeakStreamResult:
    """Finalized stateful true-peak measurement matching full-buffer ``measure_true_peak_db``."""

    peak_linear: float
    peak_db: float | None
    verified: bool
    has_non_finite: bool = False


@dataclass(frozen=True, slots=True)
class RmsStreamResult:
    """Finalized stateful sample peak, linear RMS, and gated windowed RMS metrics."""

    peak_linear: float
    peak_db: float | None
    overall_rms_linear: float
    overall_rms_db: float | None
    rms_anchor_linear: float
    rms_anchor_db: float | None
    classification: str
    governing: str | None
    total_frames: int
    has_non_finite: bool = False
    error: str | None = None
    channel_peaks: tuple[float, ...] = ()


def is_pan_output_silent(
    trk: MixerTrack,
    channel_peaks: Sequence[float],
    pan_law_db: float,
    pan_law_comp: bool,
    scale: float,
) -> bool:
    """Return True when *trk*'s stereo pan/balance zeroes every active channel of *channel_peaks*."""
    if scale <= 0.0:
        return True
    if trk.format == "Mono" or len(channel_peaks) < 2:
        return (max(channel_peaks, default=0.0) * scale) <= MIN_SIGNAL_LIN
    law = float(trk.pan_law_db) if trk.pan_law_db is not None else pan_law_db
    comp = bool(trk.pan_law_compensated) if trk.pan_law_compensated is not None else pan_law_comp
    ll, lr, rl, rr = stereo_pan_matrix(trk, law, compensated=comp)
    pk_l, pk_r = float(channel_peaks[0]), float(channel_peaks[1])
    out_l = (abs(ll) * pk_l + abs(rl) * pk_r) * scale
    out_r = (abs(lr) * pk_l + abs(rr) * pk_r) * scale
    return max(out_l, out_r) <= MIN_SIGNAL_LIN


@dataclass(frozen=True, slots=True)
class StreamedNodeMeasurement:
    """Finalized block-streamed measurement for one node (baseline or realized replay)."""

    node_name: str
    rms: RmsStreamResult
    true_peak: TruePeakStreamResult | None
    any_audible_incoming: bool = False
    is_cancellation_silent: bool = False
    upstream_sources: tuple[str, ...] = ()


class BlockStreamSource:
    """Bounded-memory audio block reader over an ndarray, callable generator, or soundfile path."""

    def __init__(
        self,
        *,
        total_frames: int,
        channels: int,
        samplerate: int,
        reader: Callable[[int, int], np.ndarray],
        closer: Callable[[], None] | None = None,
    ) -> None:
        self.total_frames = max(0, int(total_frames))
        self.channels = max(1, int(channels))
        self.samplerate = int(samplerate)
        self._reader = reader
        self._closer = closer

    @classmethod
    def from_array(cls, samples: np.ndarray, samplerate: int) -> BlockStreamSource:
        arr = np.asarray(samples, dtype=np.float64)
        frames = int(arr.shape[0]) if arr.size else 0
        ch = 1 if arr.ndim <= 1 else int(arr.shape[1])

        def _read(start: int, count: int) -> np.ndarray:
            if start >= frames or count <= 0:
                return np.zeros((0,) if arr.ndim <= 1 else (0, ch), dtype=np.float64)
            return arr[start : min(frames, start + count)]

        return cls(total_frames=frames, channels=ch, samplerate=samplerate, reader=_read)

    @classmethod
    def from_generator(
        cls,
        total_frames: int,
        channels: int,
        samplerate: int,
        reader: Callable[[int, int], np.ndarray],
    ) -> BlockStreamSource:
        return cls(total_frames=total_frames, channels=channels, samplerate=samplerate, reader=reader)

    @classmethod
    def from_file(cls, filepath: str | Path, *, target_sr: int | None = None) -> BlockStreamSource:
        import soundfile as sf

        sf_obj = sf.SoundFile(str(filepath))
        try:
            src_sr = int(sf_obj.samplerate)
            dst_sr = int(target_sr) if (target_sr is not None and target_sr > 0) else src_sr
            if src_sr == dst_sr or src_sr <= 0:
                def _read(start: int, count: int) -> np.ndarray:
                    if start >= sf_obj.frames or count <= 0:
                        return np.zeros((0, sf_obj.channels), dtype=np.float64)
                    sf_obj.seek(start)
                    return np.asarray(sf_obj.read(min(count, sf_obj.frames - start), dtype="float64"), dtype=np.float64)

                return cls(
                    total_frames=int(sf_obj.frames),
                    channels=int(sf_obj.channels),
                    samplerate=src_sr,
                    reader=_read,
                    closer=sf_obj.close,
                )
            return cls._build_resampled_file_source(sf_obj, src_sr, dst_sr)
        except Exception:
            sf_obj.close()
            raise

    @classmethod
    def _build_resampled_file_source(cls, sf_obj: Any, src_sr: int, dst_sr: int) -> BlockStreamSource:
        from scipy.signal import resample_poly

        divisor = math.gcd(dst_sr, src_sr)
        up, down = dst_sr // divisor, src_sr // divisor
        src_frames = int(sf_obj.frames)
        channels = int(sf_obj.channels)
        out_frames = (src_frames * up + down - 1) // down if src_frames > 0 else 0
        pad_src = max(64, math.ceil(12 * max(up, down) / max(1, up)))

        def _read_resampled(start: int, count: int) -> np.ndarray:
            if start >= out_frames or count <= 0:
                return np.zeros((0, channels), dtype=np.float64)
            out_end = min(out_frames, start + count)
            core_s = (start * down) // up
            core_e = min(src_frames, (out_end * down + up - 1) // up + 1)
            win_s = max(0, ((core_s - pad_src) // down) * down)
            win_e = min(src_frames, core_e + pad_src)
            sf_obj.seek(win_s)
            raw = np.asarray(sf_obj.read(win_e - win_s, dtype="float64"), dtype=np.float64)
            if raw.size == 0 or not np.all(np.isfinite(raw)):
                return raw
            res = resample_poly(raw, up, down, axis=0)
            rel_s = start - (win_s // down) * up
            rel_e = rel_s + (out_end - start)
            return np.asarray(res[rel_s:rel_e], dtype=np.float64)

        return cls(
            total_frames=out_frames,
            channels=channels,
            samplerate=dst_sr,
            reader=_read_resampled,
            closer=sf_obj.close,
        )

    def read_block(self, start: int, count: int) -> np.ndarray:
        return self._reader(start, count)

    def close(self) -> None:
        if self._closer is not None:
            self._closer()


def _safe_ldexp(mant: float, exp: int) -> float:
    if mant == 0.0:
        return 0.0
    try:
        return math.ldexp(mant, exp)
    except OverflowError:
        return math.copysign(sys.float_info.max, mant)


class StatefulTruePeakMeter:
    """Exact overlap-save streaming ITU-R BS.1770-4 / Kaiser-5 polyphase true-peak meter.

    Carries a 64-sample lookbehind/lookahead ring across block boundaries and flushes once
    on ``finalize()``, matching full-buffer ``measure_true_peak_db`` to machine precision
    (<= 1e-13 relative error), including impulses placed on block boundaries and partial
    final blocks.
    """

    def __init__(self, samplerate: int, channels: int = 2, *, pad: int = _TP_OVERLAP_PAD) -> None:
        self._sr = int(samplerate)
        self._channels = max(1, int(channels))
        self._factor = 4 if self._sr <= 48_000 else (2 if self._sr < 192_000 else 1)
        self._pad = max(16, int(pad))
        self._left_ctx = np.zeros((0, self._channels), dtype=np.float64)
        self._right_hold = np.zeros((0, self._channels), dtype=np.float64)
        self._max_tp = 0.0
        self._max_tp_db: float | None = None
        self._total_frames = 0
        self._has_non_finite = False
        self._finalized = False

    def memory_bytes(self) -> int:
        return int(self._left_ctx.nbytes + self._right_hold.nbytes)

    def mark_non_finite(self) -> None:
        self._has_non_finite = True

    def _to_2d(self, block: np.ndarray) -> np.ndarray:
        arr = np.asarray(block, dtype=np.float64)
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    def _record_peak(self, scaled_pk: float, exp: int = 0) -> None:
        if not math.isfinite(scaled_pk):
            self._has_non_finite = True
            return
        if scaled_pk <= 0.0:
            return
        pk_db = float(20.0 * math.log10(scaled_pk) + exp * _DB_PER_OCTAVE)
        if not math.isfinite(pk_db):
            self._has_non_finite = True
            return
        if self._max_tp_db is None or pk_db > self._max_tp_db:
            self._max_tp_db = pk_db
            self._max_tp = _safe_ldexp(scaled_pk, exp)

    def _eval_slice(self, combined: np.ndarray, emit_start: int, emit_stop: int) -> None:
        if emit_stop <= emit_start:
            return
        if not np.any(combined):
            return
        if self._factor == 1:
            self._record_peak(float(np.max(np.abs(combined[emit_start:emit_stop]))))
            return
        from scipy.signal import resample_poly

        n_ch = combined.shape[1]
        trim_lo = emit_start * self._factor
        trim_hi = emit_stop * self._factor
        for c in range(n_ch):
            col = combined[:, c]
            col_max = float(np.max(np.abs(col)))
            if col_max <= 0.0:
                continue
            if not math.isfinite(col_max):
                self._has_non_finite = True
                return
            if (
                self._max_tp_db is not None
                and 1e-150 <= col_max <= 1e150
                and (20.0 * math.log10(col_max) + TRUE_PEAK_METER_L1_BOUND_DB + 0.10) <= self._max_tp_db - 1e-6
            ):
                continue
            exp = 0
            if col_max > 1e150 or col_max < 1e-150:
                _, exp = math.frexp(col_max)
                col_in = np.ldexp(col, -exp)
            else:
                col_in = col
            up = resample_poly(col_in, self._factor, 1)
            pk = float(np.max(np.abs(up[trim_lo:trim_hi])))
            self._record_peak(pk, exp)

    def push(self, block: np.ndarray) -> None:
        if self._finalized or block.size == 0 or self._sr <= 0:
            return
        b2 = self._to_2d(block)
        if b2.shape[1] != self._channels:
            self._channels = b2.shape[1]
            self._left_ctx = np.zeros((0, self._channels), dtype=np.float64)
            self._right_hold = np.zeros((0, self._channels), dtype=np.float64)
        lo, hi = float(b2.min()), float(b2.max())
        if not (math.isfinite(lo) and math.isfinite(hi)):
            self._has_non_finite = True
            return
        self._total_frames += b2.shape[0]
        if self._factor == 1:
            self._record_peak(max(abs(lo), abs(hi)))
            return
        parts = [p for p in (self._left_ctx, self._right_hold, b2) if p.shape[0] > 0]
        combined = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        emit_start = self._left_ctx.shape[0]
        emit_stop = combined.shape[0] - self._pad
        if emit_stop > emit_start:
            self._eval_slice(combined, emit_start, emit_stop)
            ctx_lo = max(0, emit_stop - self._pad)
            self._left_ctx = np.array(combined[ctx_lo:emit_stop], dtype=np.float64, copy=True)
            self._right_hold = np.array(combined[emit_stop:], dtype=np.float64, copy=True)
        else:
            self._right_hold = np.array(combined[emit_start:], dtype=np.float64, copy=True)

    def finalize(self) -> TruePeakStreamResult:
        if not self._finalized:
            self._finalized = True
            if self._sr > 0 and not self._has_non_finite and self._factor > 1 and self._right_hold.shape[0] > 0:
                if self._total_frames < 2:
                    self._record_peak(float(np.max(np.abs(self._right_hold))))
                else:
                    parts = [p for p in (self._left_ctx, self._right_hold) if p.shape[0] > 0]
                    combined = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                    self._eval_slice(combined, self._left_ctx.shape[0], combined.shape[0])
            self._left_ctx = np.zeros((0, self._channels), dtype=np.float64)
            self._right_hold = np.zeros((0, self._channels), dtype=np.float64)
        if self._has_non_finite or self._sr <= 0 or (self._max_tp_db is not None and not math.isfinite(self._max_tp_db)):
            return TruePeakStreamResult(float("nan"), None, False, True)
        if self._max_tp_db is None or self._max_tp <= 0.0:
            return TruePeakStreamResult(0.0, None, True, False)
        return TruePeakStreamResult(self._max_tp, float(self._max_tp_db), True, False)


class StatefulRmsAccumulator:
    """Exact cross-block peak, overall linear RMS, and gated windowed RMS accumulator."""

    def __init__(
        self,
        samplerate: int,
        cfg: Mapping[str, Any],
        target_peak_db: float,
        target_rms_db: float,
        *,
        exact_hop: bool = False,
        exact_window_cap: int = _EXACT_WINDOW_CAP,
    ) -> None:
        self._sr = int(samplerate)
        self._target_pk = float(target_peak_db)
        self._target_rms = float(target_rms_db)
        self._window_ms = int(cfg.get("window", 400))
        self._stereo_mode = str(cfg.get("stereo_mode", "avg"))
        self._gate_db = float(cfg.get("gate_relative_db", 40.0))
        self._anchor_mode, self._percentile = parse_rms_anchor_override(
            None, str(cfg.get("rms_anchor", "percentile")), float(cfg.get("rms_percentile", 95.0)),
        )
        self._window_samples = max(1, round(self._window_ms * self._sr / 1000)) if self._sr > 0 else 1
        self._hop = 1 if exact_hop else select_subblock_hop(self._window_samples, self._sr)
        self._win_hops = max(1, self._window_samples // self._hop)
        self._exact_cap = max(_MIN_EXACT_WINDOW_CAP, int(exact_window_cap))
        self._scale_exp = 0
        self._peak_lin = 0.0
        self._ch_peaks: list[float] = []
        self._total_frames = 0
        self._n_channels = 1
        self._sum_sq_all_ch = 0.0
        self._has_non_finite = False
        self._hop_carry = np.zeros(0, dtype=np.float64)
        self._tail_pow = np.zeros(0, dtype=np.float64)
        self._win_hop_carry = np.zeros(0, dtype=np.float64)
        self._max_win_mean = 0.0
        self._exact_wmeans: list[np.ndarray] = []
        self._exact_count = 0
        self._hist: np.ndarray | None = None
        self._hist_underflow = 0
        self._hist_overflow = 0

    def _rescale_state(self, new_exp: int) -> None:
        delta = new_exp - self._scale_exp
        if delta == 0:
            return
        if self._peak_lin == 0.0:
            self._scale_exp = new_exp
            return
        shift = -2 * delta
        factor_sq = 0.0 if shift < -1074 else math.ldexp(1.0, shift)
        self._sum_sq_all_ch *= factor_sq
        self._max_win_mean *= factor_sq
        if self._hop_carry.size:
            self._hop_carry *= factor_sq
        if self._tail_pow.size:
            self._tail_pow *= factor_sq
        if self._win_hop_carry.size:
            self._win_hop_carry *= factor_sq
        for chunk in self._exact_wmeans:
            chunk *= factor_sq
        self._scale_exp = new_exp

    def memory_bytes(self) -> int:
        exact_b = sum(c.nbytes for c in self._exact_wmeans)
        hist_b = int(self._hist.nbytes) if self._hist is not None else 0
        return int(self._hop_carry.nbytes + self._tail_pow.nbytes + self._win_hop_carry.nbytes + exact_b + hist_b)

    def mark_non_finite(self) -> None:
        self._has_non_finite = True

    def _bin_wmeans_into_hist(self, wmeans: np.ndarray) -> None:
        if wmeans.size == 0:
            return
        if self._hist is None:
            self._hist = np.zeros(_HIST_BINS, dtype=np.uint32)
        pos = wmeans[(wmeans > 0.0) & np.isfinite(wmeans)]
        if pos.size == 0:
            return
        db = 10.0 * np.log10(pos) + (self._scale_exp * _DB_PER_OCTAVE)
        raw_idx = np.floor((db - _HIST_MIN_DB) / _HIST_STEP_DB)
        clipped = np.clip(raw_idx, -1.0, float(_HIST_BINS))
        idx = clipped.astype(np.int64)
        under = idx < 0
        over = idx >= _HIST_BINS
        self._hist_underflow += int(np.count_nonzero(under))
        self._hist_overflow += int(np.count_nonzero(over))
        valid = idx[~under & ~over]
        if valid.size > 0:
            counts = np.bincount(valid, minlength=_HIST_BINS)
            self._hist += counts[:_HIST_BINS].astype(np.uint32)

    def _record_window_means(self, wmeans: np.ndarray) -> None:
        if wmeans.size == 0:
            return
        blk_max = float(wmeans.max())
        if blk_max > self._max_win_mean:
            self._max_win_mean = blk_max
        if self._anchor_mode == "max":
            return
        if self._hist is not None:
            self._bin_wmeans_into_hist(wmeans)
            return
        if self._exact_count + int(wmeans.size) <= self._exact_cap:
            self._exact_wmeans.append(wmeans)
            self._exact_count += int(wmeans.size)
            return
        for prev in self._exact_wmeans:
            self._bin_wmeans_into_hist(prev)
        self._exact_wmeans.clear()
        self._exact_count = 0
        self._bin_wmeans_into_hist(wmeans)

    def _consume_hop_energies(self, hop_e: np.ndarray) -> None:
        if hop_e.size == 0:
            return
        comb = np.concatenate((self._win_hop_carry, hop_e)) if self._win_hop_carry.size else hop_e
        if comb.shape[0] >= self._win_hops:
            wmeans = block_window_sums(comb, self._win_hops) / self._window_samples
            self._record_window_means(wmeans)
        keep = self._win_hops - 1
        if keep > 0:
            self._win_hop_carry = np.array(comb[-keep:], dtype=np.float64, copy=True)
        else:
            self._win_hop_carry = np.zeros(0, dtype=np.float64)

    def push(self, block: np.ndarray) -> None:
        if block.size == 0 or self._sr <= 0:
            return
        arr = np.asarray(block, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        if not (math.isfinite(lo) and math.isfinite(hi)):
            self._has_non_finite = True
            return
        self._n_channels = 1 if arr.ndim == 1 else int(arr.shape[1])
        self._total_frames += int(arr.shape[0])
        pk = max(abs(lo), abs(hi))
        if pk > 1e100 or (self._peak_lin == 0.0 and 0.0 < pk < 1e-100):
            cand_exp = math.frexp(pk)[1]
            if self._peak_lin == 0.0 or cand_exp > self._scale_exp:
                self._rescale_state(cand_exp)
        elif self._scale_exp < 0 and pk > 0.0:
            cand_exp = min(0, math.frexp(pk)[1])
            if cand_exp > self._scale_exp:
                self._rescale_state(cand_exp)
        if pk > self._peak_lin:
            self._peak_lin = pk
        if arr.ndim == 1:
            if not self._ch_peaks:
                self._ch_peaks = [pk]
            elif pk > self._ch_peaks[0]:
                self._ch_peaks[0] = pk
        else:
            c_pks = np.max(np.abs(arr), axis=0)
            if len(self._ch_peaks) < c_pks.shape[0]:
                self._ch_peaks.extend([0.0] * (int(c_pks.shape[0]) - len(self._ch_peaks)))
            for ci in range(int(c_pks.shape[0])):
                cv = float(c_pks[ci])
                if cv > self._ch_peaks[ci]:
                    self._ch_peaks[ci] = cv
        work_arr = arr if self._scale_exp == 0 else (arr * math.ldexp(1.0, -self._scale_exp))
        self._sum_sq_all_ch += float(np.sum(np.square(work_arr, dtype=np.float64), dtype=np.float64))

        sq = sample_power_1d(work_arr, self._stereo_mode, 1.0)
        if sq.shape[0] >= self._window_samples:
            self._tail_pow = np.array(sq[-self._window_samples :], dtype=np.float64, copy=True)
        else:
            comb_tail = np.concatenate((self._tail_pow, sq)) if self._tail_pow.size else sq
            self._tail_pow = np.array(comb_tail[-self._window_samples :], dtype=np.float64, copy=True)

        work = np.concatenate((self._hop_carry, sq)) if self._hop_carry.size else sq
        n_full = work.shape[0] // self._hop
        rem = work.shape[0] - n_full * self._hop
        if n_full > 0:
            full_part = work[: n_full * self._hop]
            hop_e = full_part.reshape(n_full, self._hop).sum(axis=1, dtype=np.float64) if self._hop > 1 else full_part.copy()
            self._consume_hop_energies(hop_e)
        self._hop_carry = np.array(work[n_full * self._hop :], dtype=np.float64, copy=True) if rem > 0 else np.zeros(0, dtype=np.float64)

    def _percentile_db_from_hist(self, max_m: float) -> float | None:
        assert self._hist is not None
        if max_m <= 0.0:
            return None
        max_db = 10.0 * math.log10(max_m) + (self._scale_exp * _DB_PER_OCTAVE)
        max_hist_db = _HIST_MIN_DB + _HIST_BINS * _HIST_STEP_DB
        if not math.isfinite(self._gate_db):
            start_bin = 0 if self._gate_db > 0.0 else _HIST_BINS
        else:
            gate_db_abs = max_db - self._gate_db
            if gate_db_abs <= _HIST_MIN_DB:
                start_bin = 0
            elif gate_db_abs >= max_hist_db:
                start_bin = _HIST_BINS
            else:
                start_bin = max(0, min(_HIST_BINS, math.ceil((gate_db_abs - _HIST_MIN_DB) / _HIST_STEP_DB)))
        sl = self._hist[start_bin:]
        total = int(sl.sum(dtype=np.int64)) + self._hist_overflow
        if total <= 0:
            sl = self._hist
            start_bin = 0
            total = int(sl.sum(dtype=np.int64)) + self._hist_overflow
        if total <= 0:
            return max_db
        rank = (self._percentile / 100.0) * max(0, total - 1)
        cdf = np.cumsum(sl, dtype=np.int64)
        pos_idx = int(np.searchsorted(cdf, rank + 1e-9, side="left"))
        if pos_idx >= sl.size:
            return max_db
        db_val = _HIST_MIN_DB + (start_bin + pos_idx + 0.5) * _HIST_STEP_DB
        return min(max_db, db_val)

    def _compute_anchor_db_and_lin(self) -> tuple[float | None, float]:
        if self._total_frames <= self._window_samples:
            m_val = float(np.mean(self._tail_pow, dtype=np.float64)) if self._tail_pow.size else 0.0
            if m_val <= 0.0:
                return None, 0.0
            s_lin = math.sqrt(m_val)
            return float(20.0 * math.log10(s_lin) + self._scale_exp * _DB_PER_OCTAVE), _safe_ldexp(s_lin, self._scale_exp)
        if self._total_frames % self._hop != 0 and self._tail_pow.size == self._window_samples:
            tail_m = float(np.sum(self._tail_pow, dtype=np.float64)) / self._window_samples
            self._record_window_means(np.array([tail_m], dtype=np.float64))
        if self._anchor_mode == "max":
            if self._max_win_mean <= 0.0:
                return None, 0.0
            s_lin = math.sqrt(self._max_win_mean)
            return float(20.0 * math.log10(s_lin) + self._scale_exp * _DB_PER_OCTAVE), _safe_ldexp(s_lin, self._scale_exp)
        if self._hist is not None:
            db_v = self._percentile_db_from_hist(self._max_win_mean)
            if db_v is None:
                return None, 0.0
            s_rel_db = db_v - (self._scale_exp * _DB_PER_OCTAVE)
            return db_v, _safe_ldexp(10.0 ** (s_rel_db / 20.0), self._scale_exp)
        wmeans = (
            np.concatenate(self._exact_wmeans)
            if len(self._exact_wmeans) > 1
            else (self._exact_wmeans[0] if self._exact_wmeans else np.zeros(0, dtype=np.float64))
        )
        if wmeans.size == 0 or self._max_win_mean <= 0.0:
            return None, 0.0
        positive = wmeans > 0.0
        if not math.isfinite(self._gate_db):
            active = wmeans[positive] if self._gate_db > 0.0 else np.zeros(0, dtype=np.float64)
        else:
            gate_lin = self._max_win_mean * (10.0 ** max(-300.0, min(300.0, -self._gate_db / 10.0)))
            active = wmeans[positive & (wmeans >= gate_lin)]
        if active.size == 0:
            active = wmeans[positive]
        m_val = float(np.percentile(active, self._percentile))
        if m_val <= 0.0:
            return None, 0.0
        s_lin = math.sqrt(m_val)
        return float(20.0 * math.log10(s_lin) + self._scale_exp * _DB_PER_OCTAVE), _safe_ldexp(s_lin, self._scale_exp)

    def finalize(self) -> RmsStreamResult:
        if self._sr <= 0:
            return RmsStreamResult(float("nan"), None, float("nan"), None, float("nan"), None, "Error", None, self._total_frames, True, f"Invalid sample rate: {self._sr}")
        if self._has_non_finite:
            return RmsStreamResult(float("nan"), None, float("nan"), None, float("nan"), None, "Error", None, self._total_frames, True, "Non-finite samples in signal-flow buffer")
        if self._total_frames == 0 or self._peak_lin <= 0.0:
            return RmsStreamResult(0.0, None, 0.0, None, 0.0, None, "Silent", None, self._total_frames, False, None)
        pk_db = float(20.0 * math.log10(self._peak_lin))
        ovr_scaled = math.sqrt(self._sum_sq_all_ch / float(self._total_frames * self._n_channels))
        ovr_rms_lin = _safe_ldexp(ovr_scaled, self._scale_exp) if ovr_scaled > 0.0 else 0.0
        ovr_rms_db = float(20.0 * math.log10(ovr_scaled) + self._scale_exp * _DB_PER_OCTAVE) if ovr_scaled > 0.0 else None
        anc_db_opt, anc_lin = self._compute_anchor_db_and_lin()
        anc_db = anc_db_opt if anc_db_opt is not None else float("-inf")
        if math.isfinite(anc_db):
            gov_raw, _g, _clamped = compute_peak_capped_gain(
                pk_db, anc_db, self._target_pk, self._target_rms, max_gain_db=120.0,
            )
            if gov_raw == "Peak":
                cls_lbl, gov = "Peak-Capped", "Peak"
            elif gov_raw == "RMS":
                cls_lbl, gov = "RMS-Targeted", "RMS"
            elif gov_raw == "NoiseFloor":
                cls_lbl, gov = "Noise Floor", None
            else:
                cls_lbl, gov = "Silent", None
        else:
            cls_lbl, gov = "Peak-Capped", "Peak"
        return RmsStreamResult(
            peak_linear=self._peak_lin,
            peak_db=pk_db,
            overall_rms_linear=ovr_rms_lin,
            overall_rms_db=ovr_rms_db,
            rms_anchor_linear=anc_lin,
            rms_anchor_db=anc_db if math.isfinite(anc_db) else None,
            classification=cls_lbl,
            governing=gov,
            total_frames=self._total_frames,
            has_non_finite=False,
            error=None,
            channel_peaks=tuple(self._ch_peaks),
        )


def plan_streaming_budget(
    max_simultaneous_blocks: int,
    max_channels: int,
    budget: StreamingAnalysisBudget,
    *,
    meter_overhead_bytes: int = 0,
) -> tuple[int, int, bool]:
    """Compute ``(effective_block_frames, effective_workers, adjusted)`` respecting ``max_working_bytes``."""
    slots = max(2, int(max_simultaneous_blocks) + 2)  # +2 transient scratch allowance
    ch = max(1, int(max_channels))
    blk = max(_MIN_STREAM_BLOCK_FRAMES, int(budget.block_frames))
    workers = max(1, int(budget.max_workers))
    limit = max(256 * 1024, int(budget.max_working_bytes) - max(0, int(meter_overhead_bytes)))
    adjusted = False
    while workers > 1 and (slots * workers * blk * ch * 8) > limit:
        workers -= 1
        adjusted = True
    while blk > _MIN_STREAM_BLOCK_FRAMES and (slots * workers * blk * ch * 8) > limit:
        blk = max(_MIN_STREAM_BLOCK_FRAMES, blk // 2)
        adjusted = True
    return blk, workers, adjusted


class _RefcountedBlockPool:
    """Bounded working-memory pool that releases each node's block immediately after its last consumer."""

    def __init__(self, max_working_bytes: int) -> None:
        self._max_bytes = max_working_bytes
        self._live: dict[str, tuple[np.ndarray, int]] = {}
        self._live_bytes = 0
        self._transient_bytes = 0
        self.peak_live_blocks = 0
        self.peak_working_bytes = 0
        self.budget_exceeded = False

    def _update_high_water(self, extra_meter_bytes: int = 0) -> None:
        blocks = len(self._live)
        total_b = self._live_bytes + self._transient_bytes + extra_meter_bytes
        if blocks > self.peak_live_blocks:
            self.peak_live_blocks = blocks
        if total_b > self.peak_working_bytes:
            self.peak_working_bytes = total_b
        if total_b > self._max_bytes:
            self.budget_exceeded = True

    def store(self, node_name: str, buf: np.ndarray, refcount: int, *, meter_bytes: int = 0) -> None:
        if refcount <= 0 or buf.size == 0:
            self._update_high_water(meter_bytes + buf.nbytes)
            return
        if node_name in self._live:
            self._live_bytes -= self._live[node_name][0].nbytes
        self._live[node_name] = (buf, refcount)
        self._live_bytes += buf.nbytes
        self._update_high_water(meter_bytes)

    def acquire_and_release(self, node_name: str) -> np.ndarray | None:
        entry = self._live.get(node_name)
        if entry is None:
            return None
        buf, rem = entry
        if rem <= 1:
            del self._live[node_name]
            self._live_bytes -= buf.nbytes
        else:
            self._live[node_name] = (buf, rem - 1)
        return buf

    def record_transient(self, nbytes: int, *, meter_bytes: int = 0) -> None:
        self._transient_bytes += max(0, int(nbytes))
        self._update_high_water(meter_bytes)
        self._transient_bytes -= max(0, int(nbytes))

    def clear(self) -> None:
        self._live.clear()
        self._live_bytes = 0


def _build_main_graph_maps(
    order: Sequence[str],
    edges: Sequence[SignalFlowEdge],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    main_in: dict[str, list[str]] = {n: [] for n in order}
    main_out: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        if e.kind == "main" and e.source in main_out and e.target in main_in:
            main_out[e.source].append(e.target)
            main_in[e.target].append(e.source)
    return main_in, main_out


def _max_dag_live_blocks(order: Sequence[str], main_in: Mapping[str, list[str]], main_out: Mapping[str, list[str]]) -> int:
    """Compute exact peak simultaneous live blocks for a topological block pass."""
    rem: dict[str, int] = {}
    peak = 0
    for n in order:
        if main_out.get(n):
            rem[n] = len(main_out[n])
        for src in main_in.get(n, ()):
            if src in rem:
                rem[src] -= 1
                if rem[src] <= 0:
                    del rem[src]
        peak = max(peak, len(rem) + 1)
    return max(1, peak)


def _node_pan_law(trk: MixerTrack, default_law: float, default_comp: bool) -> tuple[float, bool]:
    law = float(trk.pan_law_db) if (trk.pan_law_db is not None and math.isfinite(float(trk.pan_law_db))) else default_law
    comp = default_comp if trk.pan_law_compensated is None else bool(trk.pan_law_compensated)
    return law, comp


@dataclass
class StreamingDagBaselineResult:
    """Complete result of a single-pass block-streamed topological baseline traversal."""

    measurements: dict[str, StreamedNodeMeasurement]
    baseline_metrics: dict[str, BaselineNodeMetrics]
    diagnostics: StreamingDiagnostics


@dataclass(slots=True)
class _StreamRunState:
    """Per-pass mutable state for block-streamed DAG traversal."""

    leaf_sources: Mapping[str, BlockStreamSource]
    out_scales: Mapping[str, float]
    pre_gains_db: Mapping[str, float]
    pool: _RefcountedBlockPool
    rms_acc: Mapping[str, StatefulRmsAccumulator]
    tp_acc: Mapping[str, StatefulTruePeakMeter]
    any_aud_in: dict[str, bool]
    upstream_sources: dict[str, set[str]]
    non_finite_nodes: set[str]
    cancel_active: set[str]
    passthrough_of: Mapping[str, tuple[str, float]] = field(default_factory=dict)
    tp_wanted: set[str] = field(default_factory=set)
    leaf_cached_tp_db: Mapping[str, float] = field(default_factory=dict)


def _is_neutral_passthrough_pan(trk: MixerTrack) -> bool:
    if trk.format == "Mono":
        return True
    if trk.stereo_balance is not None and abs(float(trk.stereo_balance)) > 1e-6:
        return False
    if trk.pan_left is not None and abs(float(trk.pan_left) + 100.0) > 1e-6:
        return False
    if trk.pan_right is not None and abs(float(trk.pan_right) - 100.0) > 1e-6:
        return False
    return True


def _resolve_passthrough_source_tp_db(
    src_name: str,
    meas: Mapping[str, StreamedNodeMeasurement],
    passthrough_of: Mapping[str, tuple[str, float]],
    leaf_cached_tp_db: Mapping[str, float],
) -> float | None:
    cur = src_name
    cum_gain_db = 0.0
    while True:
        m = meas.get(cur)
        if m is not None and m.true_peak is not None and m.true_peak.verified and m.true_peak.peak_db is not None:
            return m.true_peak.peak_db + cum_gain_db
        if cur in leaf_cached_tp_db:
            return leaf_cached_tp_db[cur] + cum_gain_db
        nxt = passthrough_of.get(cur)
        if nxt is None:
            return None
        cur, sc = nxt
        if sc <= 0.0:
            return None
        cum_gain_db += float(20.0 * math.log10(sc))


def _scale_passthrough_measurement(
    name: str,
    src_name: str,
    src_meas: StreamedNodeMeasurement,
    scale: float,
    *,
    want_tp: bool,
    src_cached_tp_db: float | None,
    target_pk: float,
    target_rms: float,
    is_act: bool,
) -> StreamedNodeMeasurement:
    sr = src_meas.rms
    if sr.has_non_finite:
        r_nf = RmsStreamResult(float("nan"), None, float("nan"), None, float("nan"), None, "Error", None, sr.total_frames, True, sr.error)
        tp_nf = TruePeakStreamResult(float("nan"), None, False, True) if want_tp else None
        return StreamedNodeMeasurement(name, r_nf, tp_nf, True, False, (src_name,))
    if sr.peak_db is None or sr.peak_linear <= 0.0:
        is_can = bool(is_act and src_meas.is_cancellation_silent)
        aud_in = bool(src_meas.is_cancellation_silent)
        r_sil = RmsStreamResult(0.0, None, 0.0, None, 0.0, None, "Silent", None, sr.total_frames, False, None)
        tp_sil = TruePeakStreamResult(0.0, None, True, False) if want_tp else None
        return StreamedNodeMeasurement(name, r_sil, tp_sil, aud_in, is_can, (src_name,) if aud_in else ())
    gain_db = float(20.0 * math.log10(scale))
    pk_lin = sr.peak_linear * scale
    if pk_lin <= MIN_SIGNAL_LIN:
        r_sil = RmsStreamResult(0.0, None, 0.0, None, 0.0, None, "Silent", None, sr.total_frames, False, None)
        tp_sil = TruePeakStreamResult(0.0, None, True, False) if want_tp else None
        return StreamedNodeMeasurement(name, r_sil, tp_sil, False, False, ())
    pk_db = sr.peak_db + gain_db
    ovr_lin = sr.overall_rms_linear * scale
    ovr_db = (sr.overall_rms_db + gain_db) if sr.overall_rms_db is not None else None
    anc_lin = sr.rms_anchor_linear * scale
    anc_db = (sr.rms_anchor_db + gain_db) if sr.rms_anchor_db is not None else None
    ch_pks = tuple(p * scale for p in sr.channel_peaks)
    if anc_db is not None and math.isfinite(anc_db):
        gov_raw, _g, _cl = compute_peak_capped_gain(pk_db, anc_db, target_pk, target_rms, max_gain_db=120.0)
        cls_map = {"Peak": ("Peak-Capped", "Peak"), "RMS": ("RMS-Targeted", "RMS"), "NoiseFloor": ("Noise Floor", None)}
        cls_lbl, gov = cls_map.get(gov_raw, ("Silent", None))
    else:
        cls_lbl, gov = "Peak-Capped", "Peak"
    r_out = RmsStreamResult(
        pk_lin, pk_db, ovr_lin, ovr_db, anc_lin, anc_db, cls_lbl, gov, sr.total_frames, False, None, ch_pks,
    )
    tp_out: TruePeakStreamResult | None = None
    if want_tp:
        src_tp_db = (
            src_meas.true_peak.peak_db
            if (src_meas.true_peak is not None and src_meas.true_peak.verified and src_meas.true_peak.peak_db is not None)
            else src_cached_tp_db
        )
        if src_tp_db is not None:
            tp_db = src_tp_db + gain_db
            tp_out = TruePeakStreamResult(float(10.0 ** (tp_db / 20.0)), tp_db, True, False)
        elif src_meas.true_peak is not None:
            tp_out = src_meas.true_peak
    return StreamedNodeMeasurement(name, r_out, tp_out, True, False, (src_name,))


def _build_send_graph_maps(
    order: Sequence[str],
    edges: Sequence[SignalFlowEdge],
) -> tuple[dict[str, list[SignalFlowEdge]], dict[str, int]]:
    send_in: dict[str, list[SignalFlowEdge]] = {n: [] for n in order}
    send_out_cnt: dict[str, int] = {n: 0 for n in order}
    for e in edges:
        if e.kind == "send" and e.source in send_out_cnt and e.target in send_in:
            send_in[e.target].append(e)
            send_out_cnt[e.source] += 1
    return send_in, send_out_cnt


class StreamingDagAnalyzer:
    """Single-pass topological block-streamed analyzer with bounded working-memory accounting."""

    def __init__(
        self,
        order: Sequence[str],
        edges: Sequence[SignalFlowEdge],
        audio_tracks: Mapping[str, MixerTrack],
        *,
        session_sr: int,
        pan_law_db: float = -3.0,
        pan_law_comp: bool = False,
        limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
        cfg: Mapping[str, Any] | None = None,
        target_peak_db: float = -6.0,
        target_rms_db: float = -18.0,
        max_gain_db: float = 24.0,
        budget: StreamingAnalysisBudget | None = None,
        exact_hop: bool = False,
        vca_offsets_db: Mapping[str, float] | None = None,
        inactive_nodes: set[str] | None = None,
        include_sends: bool = False,
    ) -> None:
        self.order = list(order)
        self.edges = list(edges)
        self.audio_tracks = audio_tracks
        self.session_sr = int(session_sr)
        self.pan_law_db = float(pan_law_db)
        self.pan_law_comp = bool(pan_law_comp)
        self.limits = limits
        self.cfg = dict(cfg or {})
        self.target_peak_db = float(target_peak_db)
        self.target_rms_db = float(target_rms_db)
        self.max_gain_db = float(max_gain_db)
        self.budget = budget or StreamingAnalysisBudget()
        self.exact_hop = bool(exact_hop)
        self.include_sends = bool(include_sends)
        self._vca_overrides = dict(vca_offsets_db or {})
        self._inactive_nodes = set(inactive_nodes or ())
        self._main_in, self._main_out = _build_main_graph_maps(self.order, self.edges)
        self._send_in, self._send_out_cnt = (
            _build_send_graph_maps(self.order, self.edges)
            if self.include_sends
            else ({n: [] for n in self.order}, {n: 0 for n in self.order})
        )

    def _node_vca_db(self, name: str) -> float:
        if name in self._vca_overrides:
            return float(self._vca_overrides[name])
        raw = getattr(self.audio_tracks[name], "vca_offset_db", 0.0)
        return float(raw) if (raw is not None and math.isfinite(float(raw))) else 0.0

    def _is_node_active(self, name: str) -> bool:
        trk = self.audio_tracks[name]
        return not (trk.is_muted or trk.is_inactive or name in self._inactive_nodes)

    def _compute_out_scales(self, ref_gains: Mapping[str, tuple[float, float]]) -> dict[str, float]:
        scales: dict[str, float] = {}
        for n in self.order:
            trk = self.audio_tracks[n]
            if not self._is_node_active(n):
                scales[n] = 0.0
                continue
            pre_g, fdr_g = ref_gains.get(n, (0.0, float(trk.volume_db or 0.0)))
            vca_g = self._node_vca_db(n)
            if fdr_g <= self.limits.parallel_inf_db or vca_g <= self.limits.parallel_inf_db:
                scales[n] = 0.0
            else:
                scales[n] = db_to_lin(pre_g + fdr_g + vca_g, self.limits)
        return scales

    def _meter_bytes_total(
        self,
        rms_map: Mapping[str, StatefulRmsAccumulator],
        tp_map: Mapping[str, StatefulTruePeakMeter],
    ) -> int:
        return sum(r.memory_bytes() for r in rms_map.values()) + sum(t.memory_bytes() for t in tp_map.values())

    def _sum_bus_block(
        self,
        name: str,
        contribs: list[tuple[str, np.ndarray, float]],
        dst_trk: MixerTrack,
    ) -> tuple[np.ndarray, bool, list[str], bool]:
        if not contribs:
            return empty_like_format(dst_trk.format == "Mono"), False, [], False
        sc_list: list[ScaledContrib] = []
        aud_srcs: list[str] = []
        any_aud = False
        for src_name, buf, scale in contribs:
            if buf.size == 0 or scale <= 0.0:
                continue
            lo, hi = float(buf.min()), float(buf.max())
            if not (math.isfinite(lo) and math.isfinite(hi)):
                return empty_like_format(dst_trk.format == "Mono"), True, aud_srcs, True
            src_trk = self.audio_tracks[src_name]
            law, comp = _node_pan_law(src_trk, self.pan_law_db, self.pan_law_comp)
            ch_pks = [max(abs(lo), abs(hi))] if buf.ndim == 1 else [float(x) for x in np.max(np.abs(buf), axis=0)]
            if not is_pan_output_silent(src_trk, ch_pks, law, comp, scale):
                any_aud = True
                aud_srcs.append(src_name)
                sc_list.append(ScaledContrib(buf, scale, src_trk, law, comp))
        if not sc_list:
            return empty_like_format(dst_trk.format == "Mono"), False, [], False
        return accumulate_scaled_chunked(sc_list, dst_trk), any_aud, aud_srcs, False

    def _mark_node_non_finite(self, name: str, st: _StreamRunState) -> None:
        st.non_finite_nodes.add(name)
        st.rms_acc[name].mark_non_finite()
        if name in st.tp_acc:
            st.tp_acc[name].mark_non_finite()

    def _send_scale(self, edge: SignalFlowEdge, st: _StreamRunState) -> float:
        if not self._is_node_active(edge.source):
            return 0.0
        sv = float(edge.send_volume_db or 0.0)
        if sv <= self.limits.parallel_inf_db:
            return 0.0
        s_lin = db_to_lin(sv, self.limits)
        if edge.is_pre_fader:
            return db_to_lin(st.pre_gains_db.get(edge.source, 0.0), self.limits) * s_lin
        return st.out_scales.get(edge.source, 0.0) * s_lin

    def _find_uniform_passthroughs(self, out_scales: Mapping[str, float]) -> dict[str, tuple[str, float]]:
        pt: dict[str, tuple[str, float]] = {}
        for name in self.order:
            trk = self.audio_tracks[name]
            if trk.track_type in ("Audio", "Instrument"):
                continue
            if len(self._main_in[name]) != 1 or self._send_in.get(name):
                continue
            src_nm = self._main_in[name][0]
            sc = out_scales.get(src_nm, 0.0)
            src_trk = self.audio_tracks[src_nm]
            if (
                1e-120 <= sc <= 1e120
                and src_trk.format == trk.format
                and _is_neutral_passthrough_pan(src_trk)
            ):
                pt[name] = (src_nm, sc)
        return pt

    def _step_passthrough_node(self, name: str, n_consumers: int, m_bytes: int, st: _StreamRunState) -> None:
        src_nm, sc = st.passthrough_of[name]
        buf = st.pool.acquire_and_release(src_nm)
        if src_nm in st.non_finite_nodes:
            st.non_finite_nodes.add(name)
            return
        if src_nm in st.cancel_active:
            st.cancel_active.add(name)
        if buf is not None and n_consumers > 0:
            out_buf = buf if abs(sc - 1.0) <= 1e-12 else (buf * sc)
            st.pool.store(name, out_buf, n_consumers, meter_bytes=m_bytes)

    def _step_block(self, pos: int, blk_frames: int, st: _StreamRunState) -> None:
        m_bytes = self._meter_bytes_total(st.rms_acc, st.tp_acc)
        for name in self.order:
            trk = self.audio_tracks[name]
            is_mono = trk.format == "Mono"
            n_consumers = len(self._main_out[name]) + self._send_out_cnt.get(name, 0)
            if name in st.passthrough_of:
                self._step_passthrough_node(name, n_consumers, m_bytes, st)
                continue
            if trk.track_type in ("Audio", "Instrument"):
                src = st.leaf_sources.get(name)
                if src is None:
                    continue
                raw = src.read_block(pos, blk_frames)
                if raw.size == 0:
                    continue
                norm = normalize_track_buffer(raw, is_mono)
                if norm is None:
                    self._mark_node_non_finite(name, st)
                    continue
                st.rms_acc[name].push(norm)
                if name in st.tp_acc:
                    st.tp_acc[name].push(norm)
                st.pool.store(name, norm, n_consumers, meter_bytes=m_bytes)
                continue
            contribs: list[tuple[str, np.ndarray, float]] = []
            pred_nf = False
            for src_nm in self._main_in[name]:
                buf = st.pool.acquire_and_release(src_nm)
                if src_nm in st.non_finite_nodes and st.out_scales.get(src_nm, 0.0) > 0.0:
                    pred_nf = True
                if src_nm in st.cancel_active and st.out_scales.get(src_nm, 0.0) > 0.0:
                    st.any_aud_in[name] = True
                    st.upstream_sources[name].add(src_nm)
                    st.cancel_active.add(name)
                if buf is not None:
                    contribs.append((src_nm, buf, st.out_scales.get(src_nm, 1.0)))
            for s_edge in self._send_in.get(name, ()):
                buf = st.pool.acquire_and_release(s_edge.source)
                sc = self._send_scale(s_edge, st)
                if s_edge.source in st.non_finite_nodes and sc > 0.0:
                    pred_nf = True
                if buf is not None and sc > 0.0:
                    contribs.append((s_edge.source, buf, sc))
            if pred_nf:
                self._mark_node_non_finite(name, st)
                continue
            acc, has_aud, aud_srcs, bad_fin = self._sum_bus_block(name, contribs, trk)
            if bad_fin:
                self._mark_node_non_finite(name, st)
                continue
            if has_aud:
                st.any_aud_in[name] = True
                st.upstream_sources[name].update(aud_srcs)
            if acc.size > 0:
                if has_aud and float(np.max(np.abs(acc))) <= MIN_SIGNAL_LIN:
                    st.cancel_active.add(name)
                st.pool.record_transient(acc.nbytes, meter_bytes=m_bytes)
                st.rms_acc[name].push(acc)
                if name in st.tp_acc:
                    st.tp_acc[name].push(acc)
                st.pool.store(name, acc, n_consumers, meter_bytes=m_bytes)

    def _finalize_baseline_metrics(
        self,
        st: _StreamRunState,
        node_ref_gains: Mapping[str, tuple[float, float]],
    ) -> tuple[dict[str, StreamedNodeMeasurement], dict[str, BaselineNodeMetrics]]:
        meas: dict[str, StreamedNodeMeasurement] = {}
        metrics: dict[str, BaselineNodeMetrics] = {}
        for name in self.order:
            trk = self.audio_tracks[name]
            is_leaf = trk.track_type in ("Audio", "Instrument")
            is_act = self._is_node_active(name)
            if name in st.passthrough_of:
                src_nm, sc = st.passthrough_of[name]
                want_tp = name in st.tp_wanted
                src_tp_db = (
                    _resolve_passthrough_source_tp_db(src_nm, meas, st.passthrough_of, st.leaf_cached_tp_db)
                    if want_tp
                    else None
                )
                sm = _scale_passthrough_measurement(
                    name, src_nm, meas[src_nm], sc,
                    want_tp=want_tp,
                    src_cached_tp_db=src_tp_db,
                    target_pk=self.target_peak_db, target_rms=self.target_rms_db, is_act=is_act,
                )
                meas[name] = sm
                r_res, tp_res, is_cancel = sm.rms, sm.true_peak, sm.is_cancellation_silent
            else:
                r_res = st.rms_acc[name].finalize()
                tp_res = st.tp_acc[name].finalize() if name in st.tp_acc else None
                aud_in = bool(st.any_aud_in.get(name, False))
                is_cancel = is_act and (not is_leaf) and aud_in and (not r_res.has_non_finite) and (r_res.peak_db is None or r_res.peak_db <= MIN_SIGNAL_DB)
                up_srcs = tuple(sorted(st.upstream_sources.get(name, ())))
                meas[name] = StreamedNodeMeasurement(name, r_res, tp_res, aud_in, is_cancel, up_srcs)
            ref_pre, ref_fdr = node_ref_gains.get(name, (0.0, float(trk.volume_db or 0.0)))
            vca_db = self._node_vca_db(name)
            is_aud = is_act and (not r_res.has_non_finite) and (r_res.peak_db is not None and r_res.peak_db > MIN_SIGNAL_DB)
            intrinsic = (
                ref_pre if (is_leaf or is_cancel or not is_aud or r_res.peak_db is None)
                else compute_unconstrained_bus_gain(r_res.peak_db, r_res.rms_anchor_db, self.target_peak_db, self.target_rms_db, max_gain_db=self.max_gain_db)
            )
            pan_silent = is_pan_output_silent(
                trk, r_res.channel_peaks, self.pan_law_db, self.pan_law_comp, 1.0,
            )
            out_shift = ref_pre + ref_fdr + vca_db
            out_lin = db_to_lin(out_shift, self.limits) if is_aud else 0.0
            out_live = is_aud and (not pan_silent) and out_lin > 0.0
            out_pk = (r_res.peak_db + out_shift) if (out_live and r_res.peak_db is not None) else None
            out_rms = (r_res.rms_anchor_db + out_shift) if (out_live and r_res.rms_anchor_db is not None) else None
            tp_db = tp_res.peak_db if (tp_res is not None and tp_res.verified) else None
            out_tp = (tp_db + out_shift) if (out_live and tp_db is not None) else None
            metrics[name] = BaselineNodeMetrics(
                node_name=name, is_leaf=is_leaf, is_active=is_act, is_audible=is_aud,
                is_cancellation_silent=is_cancel, is_pan_silent=pan_silent,
                ref_pre_gain_db=ref_pre, ref_fader_db=ref_fdr,
                in_peak_db=r_res.peak_db, in_rms_db=r_res.rms_anchor_db, in_true_peak_db=tp_db,
                out_peak_db=out_pk, out_rms_db=out_rms, out_true_peak_db=out_tp,
                tp_verified=bool(tp_res is not None and tp_res.verified),
                intrinsic_gain_db=intrinsic, governing=r_res.governing, classification=r_res.classification,
                vca_offset_db=vca_db,
            )
        return meas, metrics

    @staticmethod
    def _resolve_tp_eval_set(
        tp_set: set[str],
        passthrough_of: Mapping[str, tuple[str, float]],
        cached_tp: Mapping[str, float],
    ) -> set[str]:
        tp_eval = set(tp_set)
        for n in list(tp_eval):
            cur = n
            while cur in passthrough_of:
                cur = passthrough_of[cur][0]
                if cur in cached_tp:
                    break
                tp_eval.add(cur)
        return tp_eval - set(passthrough_of)

    def run_baseline(
        self,
        leaf_sources: Mapping[str, BlockStreamSource],
        *,
        node_ref_gains: Mapping[str, tuple[float, float]] | None = None,
        measure_tp_nodes: set[str] | None = None,
        leaf_cached_tp_db: Mapping[str, float] | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> StreamingDagBaselineResult:
        """Stream the full DAG in one topological pass with refcounted block reuse."""
        t0 = time.perf_counter()
        ref_gains = dict(node_ref_gains or {})
        out_scales = self._compute_out_scales(ref_gains)
        passthrough_of = self._find_uniform_passthroughs(out_scales)
        cached_tp = dict(leaf_cached_tp_db or {})
        max_frames = max((s.total_frames for s in leaf_sources.values()), default=0)
        max_ch = max((1 if t.format == "Mono" else 2 for t in self.audio_tracks.values()), default=2)
        max_live = _max_dag_live_blocks(self.order, self._main_in, self._main_out)
        if self.include_sends:
            eff_in = {n: [*self._main_in[n], *(e.source for e in self._send_in[n])] for n in self.order}
            eff_out = {n: [*self._main_out[n], *(["_s"] * self._send_out_cnt[n])] for n in self.order}
            max_live = max(max_live, _max_dag_live_blocks(self.order, eff_in, eff_out))
        per_node_meter_b = (_HIST_BINS * 4) if str(self.cfg.get("rms_anchor", "percentile")).lower() != "max" else 8192
        blk_frames, eff_workers, adjusted = plan_streaming_budget(
            max_live, max_ch, self.budget, meter_overhead_bytes=len(self.order) * per_node_meter_b,
        )
        tp_set = set(measure_tp_nodes) if measure_tp_nodes is not None else {
            n for n in self.order if not self._main_out[n] or self.audio_tracks[n].track_type == "Master"
        }
        tp_eval = self._resolve_tp_eval_set(tp_set, passthrough_of, cached_tp)
        pool_est = (max_live + 2) * blk_frames * max_ch * 8 + len(tp_eval) * 2 * _TP_OVERLAP_PAD * max_ch * 8
        avail_exact = max(0, int(self.budget.max_working_bytes * 0.80) - pool_est)
        n_active_rms = max(1, len(self.order) - len(passthrough_of))
        per_node_exact_cap = min(_EXACT_WINDOW_CAP, max(_MIN_EXACT_WINDOW_CAP, (avail_exact // n_active_rms) // 8))
        pool = _RefcountedBlockPool(self.budget.max_working_bytes)
        rms_acc = {
            n: StatefulRmsAccumulator(
                self.session_sr, self.cfg, self.target_peak_db, self.target_rms_db,
                exact_hop=self.exact_hop, exact_window_cap=per_node_exact_cap,
            )
            for n in self.order if n not in passthrough_of
        }
        tp_acc = {
            n: StatefulTruePeakMeter(self.session_sr, 1 if self.audio_tracks[n].format == "Mono" else 2)
            for n in self.order if n in tp_eval
        }
        st = _StreamRunState(
            leaf_sources=leaf_sources, out_scales=out_scales,
            pre_gains_db={n: ref_gains.get(n, (0.0, 0.0))[0] for n in self.order},
            pool=pool, rms_acc=rms_acc, tp_acc=tp_acc,
            any_aud_in={n: False for n in self.order},
            upstream_sources={n: set() for n in self.order},
            non_finite_nodes=set(), cancel_active=set(),
            passthrough_of=passthrough_of, tp_wanted=tp_set, leaf_cached_tp_db=cached_tp,
        )
        n_blocks = max(1, (max_frames + blk_frames - 1) // blk_frames) if max_frames > 0 else 0
        for b_idx, pos in enumerate(range(0, max_frames, blk_frames), start=1):
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Signal-flow computation cancelled.")
            self._step_block(pos, blk_frames, st)
            if progress_cb is not None:
                progress_cb(b_idx, n_blocks, f"Block {b_idx}/{n_blocks}")
        pool.clear()
        meas, metrics = self._finalize_baseline_metrics(st, ref_gains)
        diag = StreamingDiagnostics(
            block_frames=blk_frames, max_working_bytes=self.budget.max_working_bytes,
            effective_workers=eff_workers, peak_live_blocks=pool.peak_live_blocks,
            peak_working_bytes=pool.peak_working_bytes, total_frames_processed=max_frames,
            replay_count=0, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            budget_adjusted=adjusted, budget_exceeded=pool.budget_exceeded,
        )
        return StreamingDagBaselineResult(meas, metrics, diag)

    def stream_coherent_leaf_peaks(
        self,
        leaf_sources: Mapping[str, BlockStreamSource],
        selected_leaves: Sequence[str],
        target_buses: set[str],
        *,
        node_ref_gains: Mapping[str, tuple[float, float]] | None = None,
        diagnostics: StreamingDiagnostics | None = None,
    ) -> dict[str, dict[str, float]]:
        """Stream coherent single-leaf contributions (summing parallel paths from the same leaf per block)."""
        out_scales = self._compute_out_scales(dict(node_ref_gains or {}))
        max_live = _max_dag_live_blocks(self.order, self._main_in, self._main_out)
        blk_frames, _, _ = plan_streaming_budget(max_live, 2, self.budget)
        peaks_by_bus: dict[str, dict[str, float]] = {b: {} for b in target_buses}

        for lf in sorted(set(selected_leaves)):
            src = leaf_sources.get(lf)
            if src is None or src.total_frames <= 0:
                continue
            if diagnostics is not None:
                diagnostics.replay_count += 1
            bus_lin: dict[str, float] = {b: 0.0 for b in target_buses}
            pool = _RefcountedBlockPool(self.budget.max_working_bytes)
            for pos in range(0, src.total_frames, blk_frames):
                raw = src.read_block(pos, blk_frames)
                if raw.size == 0:
                    continue
                norm = normalize_track_buffer(raw, self.audio_tracks[lf].format == "Mono")
                if norm is None:
                    break
                pool.store(lf, norm, len(self._main_out[lf]))
                for nm in self.order:
                    if nm == lf or self.audio_tracks[nm].track_type in ("Audio", "Instrument"):
                        continue
                    contribs = []
                    for p in self._main_in[nm]:
                        b = pool.acquire_and_release(p)
                        if b is not None:
                            contribs.append((p, b, out_scales.get(p, 1.0)))
                    if not contribs:
                        continue
                    acc, _, _, bad_fin = self._sum_bus_block(nm, contribs, self.audio_tracks[nm])
                    if bad_fin:
                        break
                    if nm in bus_lin and acc.size > 0:
                        pk = float(np.max(np.abs(acc)))
                        if pk > bus_lin[nm]:
                            bus_lin[nm] = pk
                    pool.store(nm, acc, len(self._main_out[nm]))
            pool.clear()
            for bus_nm, pk_l in bus_lin.items():
                if pk_l > 0.0:
                    peaks_by_bus[bus_nm][lf] = float(20.0 * math.log10(pk_l))
        return peaks_by_bus

    def _is_live_output(
        self,
        name: str,
        m: StreamedNodeMeasurement,
        fdr_g: float,
        out_shift: float,
    ) -> bool:
        trk = self.audio_tracks.get(name)
        if trk is None or not self._is_node_active(name):
            return False
        if fdr_g <= self.limits.parallel_inf_db or self._node_vca_db(name) <= self.limits.parallel_inf_db:
            return False
        out_lin = db_to_lin(out_shift, self.limits)
        if out_lin <= 0.0:
            return False
        return not is_pan_output_silent(
            trk, m.rms.channel_peaks, self.pan_law_db, self.pan_law_comp, out_lin,
        )

    def stream_realized_verification(
        self,
        leaf_sources: Mapping[str, BlockStreamSource],
        realized_node_gains: Mapping[str, tuple[float, float]],
        target_nodes: set[str],
        *,
        measure_tp_nodes: set[str] | None = None,
        diagnostics: StreamingDiagnostics | None = None,
        non_finite_out: set[str] | None = None,
    ) -> tuple[dict[str, StreamedNodeMeasurement], bool]:
        """Re-stream realized pre-gain + fader controls for nonuniform/cancelled paths and dry outputs."""
        if diagnostics is not None:
            diagnostics.replay_count += 1
        res = self.run_baseline(
            leaf_sources,
            node_ref_gains=realized_node_gains,
            measure_tp_nodes=measure_tp_nodes if measure_tp_nodes is not None else target_nodes,
        )
        if diagnostics is not None:
            diagnostics.peak_live_blocks = max(diagnostics.peak_live_blocks, res.diagnostics.peak_live_blocks)
            diagnostics.peak_working_bytes = max(diagnostics.peak_working_bytes, res.diagnostics.peak_working_bytes)
            diagnostics.budget_exceeded = diagnostics.budget_exceeded or res.diagnostics.budget_exceeded
        filtered = {n: m for n, m in res.measurements.items() if n in target_nodes}
        nf_nodes = {
            n for n, m in res.measurements.items()
            if m.rms.has_non_finite or (m.true_peak is not None and m.true_peak.has_non_finite)
        }
        if non_finite_out is not None:
            non_finite_out.update(nf_nodes)
        safe = not nf_nodes
        if safe:
            for n, m in filtered.items():
                trk = self.audio_tracks.get(n)
                is_sink = (
                    trk is not None
                    and not self._main_out.get(n)
                    and (trk.track_type == "Master" or bool(trk.output_bus))
                )
                if not is_sink:
                    continue
                pre_g, fdr_g = realized_node_gains.get(n, (0.0, 0.0))
                out_shift = pre_g + fdr_g + self._node_vca_db(n)
                if not self._is_live_output(n, m, fdr_g, out_shift):
                    continue
                if m.rms.peak_db is not None and (m.rms.peak_db + out_shift) > DRY_OUTPUT_PEAK_CAP_DB + _SAFETY_EPS_DB:
                    safe = False
                if m.true_peak is not None and m.true_peak.verified and m.true_peak.peak_db is not None:
                    if (m.true_peak.peak_db + out_shift) > DRY_OUTPUT_TRUE_PEAK_CAP_DBTP + _SAFETY_EPS_DB:
                        safe = False
        return filtered, safe

    def _upstream_leaves_of(self, node: str) -> set[str]:
        if node not in self.audio_tracks:
            return set()
        if self.audio_tracks[node].track_type in ("Audio", "Instrument"):
            return {node}
        seen: set[str] = set()
        stack = [node]
        leaves: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if self.audio_tracks[cur].track_type in ("Audio", "Instrument"):
                leaves.add(cur)
            else:
                stack.extend(self._main_in.get(cur, ()))
        return leaves

    def _enumerate_paths_to_tap(self, start: str, tap: str) -> list[tuple[str, ...]]:
        if start not in self.audio_tracks or tap not in self.audio_tracks:
            return []
        if start == tap:
            return [(start,)]
        paths: list[tuple[str, ...]] = []
        stack: list[tuple[str, tuple[str, ...]]] = [(start, (start,))]
        while stack:
            cur, path = stack.pop()
            for nxt in self._main_out.get(cur, ()):
                if nxt in path:
                    continue
                npth = (*path, nxt)
                if nxt == tap:
                    paths.append(npth)
                else:
                    stack.append((nxt, npth))
        return paths

    def _member_route_edges(self, member: str, tap: str) -> list[tuple[set[str], set[tuple[str, str]]]]:
        up_leaves = self._upstream_leaves_of(member)
        up_edges: set[tuple[str, str]] = set()
        if member not in up_leaves:
            seen: set[str] = set()
            stack = [member]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                for p in self._main_in.get(cur, ()):
                    up_edges.add((p, cur))
                    stack.append(p)
        routes: list[tuple[set[str], set[tuple[str, str]]]] = []
        for path in self._enumerate_paths_to_tap(member, tap):
            down_edges = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
            routes.append((up_leaves, up_edges | down_edges))
        return routes

    def _stream_tap_blocks(
        self,
        leaf_sources: Mapping[str, BlockStreamSource],
        active_leaf_subset: set[str],
        out_scales: Mapping[str, float],
        tap_node: str,
        pos: int,
        blk_frames: int,
        *,
        allowed_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[np.ndarray | None, bool]:
        pool = _RefcountedBlockPool(self.budget.max_working_bytes)
        out_blk: np.ndarray | None = None
        for nm in self.order:
            trk = self.audio_tracks[nm]
            outs = self._main_out[nm] if allowed_edges is None else [t for t in self._main_out[nm] if (nm, t) in allowed_edges]
            n_cons = len(outs)
            if trk.track_type in ("Audio", "Instrument"):
                if nm not in active_leaf_subset:
                    continue
                src = leaf_sources.get(nm)
                if src is None:
                    continue
                raw = src.read_block(pos, blk_frames)
                if raw.size == 0:
                    continue
                norm = normalize_track_buffer(raw, trk.format == "Mono")
                if norm is None:
                    pool.clear()
                    return None, True
                if nm == tap_node:
                    out_blk = norm * out_scales.get(nm, 1.0)
                    break
                pool.store(nm, norm, n_cons)
            else:
                preds = self._main_in[nm] if allowed_edges is None else [p for p in self._main_in[nm] if (p, nm) in allowed_edges]
                contribs = []
                for p in preds:
                    b = pool.acquire_and_release(p)
                    if b is not None:
                        contribs.append((p, b, out_scales.get(p, 1.0)))
                if not contribs:
                    continue
                acc, _, _, bad_fin = self._sum_bus_block(nm, contribs, trk)
                if bad_fin:
                    pool.clear()
                    return None, True
                if nm == tap_node:
                    out_blk = acc * out_scales.get(nm, 1.0)
                    break
                pool.store(nm, acc, n_cons)
        pool.clear()
        return out_blk, False

    def _pad_tap_block(self, blk: np.ndarray | None, zeros: np.ndarray) -> np.ndarray:
        if blk is None or blk.size == 0:
            return zeros
        if blk.shape[0] < zeros.shape[0]:
            pad = zeros.copy()
            pad[: blk.shape[0]] = blk
            return pad
        return blk

    def _collect_dry_null_routes(
        self,
        spec: Any,
        leaf_sources: Mapping[str, BlockStreamSource],
    ) -> tuple[list[tuple[set[str], set[tuple[str, str]]]], set[str], set[tuple[str, str]], list[str]]:
        tap = spec.comparison_tap
        missing_reasons: list[str] = []
        if tap not in self.audio_tracks:
            return [], set(), set(), [f"Comparison tap '{tap}' not found in active graph"]
        all_routes: list[tuple[set[str], set[tuple[str, str]]]] = []
        all_leaves: set[str] = set()
        all_edges: set[tuple[str, str]] = set()
        for m in spec.members:
            if m not in self.audio_tracks:
                missing_reasons.append(f"Strict group member '{m}' missing from active graph")
                continue
            routes = self._member_route_edges(m, tap)
            if not routes:
                missing_reasons.append(f"Strict group member '{m}' does not route to tap '{tap}'")
                continue
            m_leaves = routes[0][0]
            if not any(lf in leaf_sources and leaf_sources[lf].total_frames > 0 for lf in m_leaves):
                missing_reasons.append(f"Strict group member '{m}' has no active audio source")
                continue
            all_routes.extend(routes)
            all_leaves.update(m_leaves)
            for _lf_s, edge_s in routes:
                all_edges.update(edge_s)
        return all_routes, all_leaves, all_edges, missing_reasons

    def stream_dry_null(
        self,
        leaf_sources: Mapping[str, BlockStreamSource],
        spec: Any,
        *,
        ref_node_gains: Mapping[str, tuple[float, float]],
        realized_node_gains: Mapping[str, tuple[float, float]],
        compensation_db: float,
        exact_path_alignment: bool,
        actual_shift_db: float | None = None,
        path_spread_db: float | None = None,
        diagnostics: StreamingDiagnostics | None = None,
    ) -> Any:
        """Stream gain-compensated Dry Null residual at ``spec.comparison_tap`` in bounded memory."""
        from .dry_null import DryNullResult, StatefulDryNullAccumulator

        if diagnostics is not None:
            diagnostics.replay_count += 1
        routes, all_leaves, all_edges, missing_reasons = self._collect_dry_null_routes(spec, leaf_sources)
        if missing_reasons:
            return DryNullResult(
                group_id=spec.group_id, comparison_tap=spec.comparison_tap, members=tuple(sorted(spec.members)),
                compensation_db=round(float(compensation_db), 4),
                actual_shift_db=round(actual_shift_db, 4) if actual_shift_db is not None else None,
                path_spread_db=round(path_spread_db, 6) if path_spread_db is not None else None,
                exact_path_alignment=False, aligned_frames=0, channels=0,
                contribution_convention=spec.contribution_convention,
                residual_peak_linear=0.0, residual_peak_db=None, residual_rms_linear=0.0, residual_rms_db=None,
                reference_contrib_energy=0.0, relative_energy_db=None, relative_energy_available=False,
                exact_null=False, limits=spec.limits, status="incomplete", failure_reasons=tuple(missing_reasons),
            )
        ref_scales = self._compute_out_scales(ref_node_gains)
        act_scales = self._compute_out_scales(realized_node_gains)
        max_frames = max((leaf_sources[lf].total_frames for lf in all_leaves if lf in leaf_sources), default=0)
        max_live = _max_dag_live_blocks(self.order, self._main_in, self._main_out)
        blk_frames, _, _ = plan_streaming_budget(max_live, 2, self.budget)
        acc = StatefulDryNullAccumulator(compensation_db)
        tap = spec.comparison_tap
        if max_frames > 0:
            is_mono = self.audio_tracks[tap].format == "Mono"
            for pos in range(0, max_frames, blk_frames):
                n_cur = min(blk_frames, max_frames - pos)
                zeros = np.zeros((n_cur,) if is_mono else (n_cur, 2), dtype=np.float64)
                act_raw, bad_act = self._stream_tap_blocks(
                    leaf_sources, all_leaves, act_scales, tap, pos, blk_frames, allowed_edges=all_edges,
                )
                if bad_act:
                    acc.mark_non_finite()
                    break
                act_blk = self._pad_tap_block(act_raw, zeros)
                ref_contribs: list[np.ndarray] = []
                bad_ref = False
                for r_leaves, r_edges in routes:
                    mb_raw, bad_m = self._stream_tap_blocks(
                        leaf_sources, r_leaves, ref_scales, tap, pos, blk_frames, allowed_edges=r_edges,
                    )
                    if bad_m:
                        bad_ref = True
                        break
                    ref_contribs.append(self._pad_tap_block(mb_raw, zeros))
                if bad_ref:
                    acc.mark_non_finite()
                    break
                acc.push(act_blk, ref_contribs)
        return acc.finalize(
            spec, exact_path_alignment=exact_path_alignment,
            actual_shift_db=actual_shift_db, path_spread_db=path_spread_db,
        )
