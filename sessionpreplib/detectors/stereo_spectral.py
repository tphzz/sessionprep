"""Frequency-localized IEC 61260-1 base-2 1/3-octave stereo phase correlation and mono loss."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os

import numpy as np

_ABS_FLOOR_DBFS = -60.0
_REL_FRAME_DB = -24.0
_REL_TRACK_DB = -36.0
_MAX_CHANNEL_IMBALANCE_DB = 20.0
_DEFAULT_LOW_END_HZ = 150.0
_MIN_THIRD_OCT_INDEX = -17  # ~19.7 Hz center (17.5–22.1 Hz)
_MAX_THIRD_OCT_INDEX = 13   # ~20.2 kHz center
_BLOCK_FRAMES = 32
_MAX_ADJACENT_BAND_DRIFT = 2
_MAX_ANCHOR_BAND_DRIFT = 3
_HANN_ENBW_BINS = 1.5
_MIN_RUN_REAL_DOF = 9.0
_FISHER_Z_ASYMPTOTIC = 4.6
_FISHER_Z_FINITE_SCALE = 6.0
_SCALE_GUARD_THRESHOLD = 1e100
_SUBNORMAL_TINY = float(np.finfo(np.float64).tiny)


@dataclass(frozen=True, slots=True)
class SpectralStereoOptions:
    """Configuration for 1/3-octave spectral stereo compatibility analysis."""

    window_ms: int = 250
    corr_warn: float = -0.3
    mono_loss_warn_db: float = 6.0
    low_end_enabled: bool = True
    low_end_hz: float = _DEFAULT_LOW_END_HZ
    low_end_corr_warn: float = 0.0
    low_end_mono_loss_db: float = 4.0
    abs_floor_dbfs: float = _ABS_FLOOR_DBFS
    rel_frame_db: float = _REL_FRAME_DB
    rel_track_db: float = _REL_TRACK_DB
    max_channel_imbalance_db: float = _MAX_CHANNEL_IMBALANCE_DB


@dataclass(frozen=True, slots=True)
class SpectralStereoBand:
    """One contiguous IEC 61260-1 base-2 1/3-octave band mapped onto an rFFT bin slice."""

    index: int
    center_hz: float
    low_hz: float
    high_hz: float
    bin_start: int
    bin_end: int


@dataclass(frozen=True, slots=True)
class SpectralStereoRegion:
    """A 2D time × frequency region with poor stereo compatibility."""

    sample_start: int
    sample_end: int
    freq_min_hz: float
    freq_max_hz: float
    min_corr: float | None
    max_mono_loss_db: float
    is_low_end: bool
    has_upper: bool = False


@dataclass(frozen=True, slots=True)
class SpectralStereoReport:
    """Complete spectral stereo compatibility analysis output."""

    regions: tuple[SpectralStereoRegion, ...]
    min_corr: float | None
    max_mono_loss_db: float
    low_end_min_corr: float | None
    low_end_max_mono_loss_db: float | None
    has_low_end: bool
    has_upper: bool
    skipped_reason: str | None = None


@dataclass
class _BandFrameMetrics:
    starts: list[int]
    ends: list[int]
    centers: list[int]
    frame_counts: np.ndarray
    frame_total_ms: np.ndarray
    e_l: np.ndarray
    e_r: np.ndarray
    c_lr: np.ndarray
    e_sum: np.ndarray
    parseval_scale: float
    pooled: bool
    scale_factor: float


@dataclass
class _ActiveRegion:
    sample_start: int
    sample_end: int
    b_lo: int
    b_hi: int
    last_lo: int
    last_hi: int
    anchor_lo: int
    anchor_hi: int
    min_corr: float | None
    max_mono_loss_db: float
    is_low_end: bool
    has_upper: bool
    extended: bool = False


def choose_spectral_fft_size(samplerate: int) -> int:
    """Choose a power-of-two FFT size giving ~2.7–3.0 Hz bin spacing across sample rates."""
    if samplerate <= 0:
        return 2048
    exp = max(11, int(round(math.log2(max(1.0, samplerate / 3.0)))))
    return 1 << exp


def build_third_octave_bands(samplerate: int, n_fft: int) -> tuple[SpectralStereoBand, ...]:
    """Build contiguous non-overlapping base-2 1/3-octave bands inside ``[20 Hz, 20 kHz]``."""
    if samplerate <= 0 or n_fft < 16:
        return ()
    max_hz = min(20000.0, 0.45 * samplerate)
    nyquist_bin = n_fft // 2
    bands: list[SpectralStereoBand] = []
    prev_end = 1
    for n in range(_MIN_THIRD_OCT_INDEX, _MAX_THIRD_OCT_INDEX + 1):
        center = 1000.0 * (2.0 ** (n / 3.0))
        low_hz = center * (2.0 ** (-1.0 / 6.0))
        high_hz = center * (2.0 ** (1.0 / 6.0))
        if low_hz >= max_hz:
            break
        capped_high = min(high_hz, max_hz)
        b_start = max(1, int(math.ceil(low_hz * n_fft / samplerate))) if not bands else prev_end
        b_end = min(nyquist_bin, int(math.ceil(capped_high * n_fft / samplerate)))
        if b_end <= b_start:
            continue
        bands.append(SpectralStereoBand(
            index=len(bands),
            center_hz=center,
            low_hz=low_hz,
            high_hz=capped_high,
            bin_start=b_start,
            bin_end=b_end,
        ))
        prev_end = b_end
    return tuple(bands)


def format_freq_hz(hz: float) -> str:
    """Format a single frequency concisely (e.g. ``45 Hz``, ``1.4 kHz``)."""
    if hz >= 1000.0:
        val = hz / 1000.0
        return f"{val:.1f} kHz" if val < 10.0 else f"{val:.0f} kHz"
    return f"{hz:.0f} Hz"


def format_freq_range(low_hz: float, high_hz: float) -> str:
    """Format a frequency interval compactly (e.g. ``28–141 Hz`` or ``1.1–4.5 kHz``)."""
    if low_hz >= 1000.0 and high_hz >= 1000.0:
        lo_k = f"{low_hz / 1000.0:.1f}" if low_hz < 10000.0 else f"{low_hz / 1000.0:.0f}"
        hi_k = f"{high_hz / 1000.0:.1f}" if high_hz < 10000.0 else f"{high_hz / 1000.0:.0f}"
        return f"{lo_k}\u2013{hi_k} kHz"
    if high_hz < 1000.0:
        return f"{low_hz:.0f}\u2013{high_hz:.0f} Hz"
    return f"{format_freq_hz(low_hz)}\u2013{format_freq_hz(high_hz)}"


def format_optional_freq_range(value: object) -> str | None:
    """Validate and format a persisted ``[low_hz, high_hz]`` pair, or return ``None``."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    low, high = value
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, (int, float))
        or not isinstance(high, (int, float))
    ):
        return None
    lo_f, hi_f = float(low), float(high)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f) and 0.0 <= lo_f <= hi_f):
        return None
    return format_freq_range(lo_f, hi_f)


def _side_energy_threshold(w2: float, options: SpectralStereoOptions) -> float:
    max_corr = max(
        float(options.corr_warn),
        float(options.low_end_corr_warn) if options.low_end_enabled else float(options.corr_warn),
    )
    min_loss_db = min(
        float(options.mono_loss_warn_db),
        float(options.low_end_mono_loss_db) if options.low_end_enabled else float(options.mono_loss_warn_db),
    )
    abs_floor_lin = 10.0 ** (options.abs_floor_dbfs / 10.0)
    corr_factor = max(0.0, 1.0 - max(0.0, max_corr))
    loss_factor = max(0.0, 2.0 * (1.0 - 10.0 ** (-max(0.0, min_loss_db) / 10.0)))
    # Factor 0.25 stays strictly below the exact Parseval lower bound (2/3) even with 3x tail overlap.
    return 0.25 * w2 * abs_floor_lin * min(corr_factor, loss_factor)


def _scan_input_and_side_floor(
    left: np.ndarray,
    right: np.ndarray,
    w2: float,
    options: SpectralStereoOptions,
) -> tuple[str | None, float]:
    """Validate finiteness, capture peak scale for overflow safety, and apply Parseval skip."""
    threshold_sq = _side_energy_threshold(w2, options)
    side_sq = 0.0
    above_floor = False
    peak_abs = 0.0
    for start in range(0, left.size, 65536):
        sl = slice(start, start + 65536)
        l_chunk = left[sl]
        r_chunk = right[sl]
        if not (np.all(np.isfinite(l_chunk)) and np.all(np.isfinite(r_chunk))):
            return "non_finite", 1.0
        chunk_peak = max(
            float(np.max(np.abs(l_chunk))),
            float(np.max(np.abs(r_chunk))),
        )
        if chunk_peak > peak_abs:
            peak_abs = chunk_peak
        if not above_floor:
            if chunk_peak > _SCALE_GUARD_THRESHOLD:
                scale = 1.0 / chunk_peak
                diff = np.subtract(l_chunk * scale, r_chunk * scale, dtype=np.float64)
                if float(np.dot(diff, diff)) > 0.0:
                    above_floor = True
            else:
                diff = np.subtract(l_chunk, r_chunk, dtype=np.float64)
                diff[np.abs(diff) < _SUBNORMAL_TINY] = 0.0
                side_sq += float(np.dot(diff, diff))
                if side_sq > threshold_sq and side_sq > 0.0:
                    above_floor = True
    scale_factor = peak_abs if peak_abs > _SCALE_GUARD_THRESHOLD else 1.0
    return (None if above_floor else "side_below_floor"), scale_factor


def _frame_layout(n_samples: int, n_fft: int) -> tuple[list[int], list[int], list[int], list[int]]:
    """Return ``(raw_starts, owned_starts, owned_ends, centers)`` partitioning ``[0, n_samples - 1]``."""
    hop = n_fft // 2
    raw_starts = list(range(0, n_samples - n_fft + 1, hop))
    if not raw_starts or raw_starts[-1] + n_fft < n_samples:
        raw_starts.append(n_samples - n_fft)
    centers = [s + n_fft // 2 for s in raw_starts]
    if len(raw_starts) == 1:
        return raw_starts, [0], [n_samples - 1], centers
    owned_starts = [0] + [(centers[i - 1] + centers[i]) // 2 for i in range(1, len(centers))]
    owned_ends = [owned_starts[i + 1] - 1 for i in range(len(centers) - 1)] + [n_samples - 1]
    return raw_starts, owned_starts, owned_ends, centers


def _prepare_windowed_block(
    left: np.ndarray,
    right: np.ndarray,
    blk_starts: list[int],
    n_fft: int,
    window: np.ndarray,
    inv_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    count = len(blk_starts)
    l_blk = np.empty((count, n_fft), dtype=np.float64)
    r_blk = np.empty((count, n_fft), dtype=np.float64)
    for i, s in enumerate(blk_starts):
        l_blk[i] = left[s:s + n_fft]
        r_blk[i] = right[s:s + n_fft]
    if inv_scale != 1.0:
        l_blk *= inv_scale
        r_blk *= inv_scale
    l_blk[np.abs(l_blk) < _SUBNORMAL_TINY] = 0.0
    r_blk[np.abs(r_blk) < _SUBNORMAL_TINY] = 0.0
    # Remove per-frame DC before windowing so large DC offsets cannot leak into 20 Hz.
    l_blk -= l_blk.mean(axis=1, keepdims=True)
    r_blk -= r_blk.mean(axis=1, keepdims=True)
    l_blk *= window
    r_blk *= window
    l_blk[np.abs(l_blk) < _SUBNORMAL_TINY] = 0.0
    r_blk[np.abs(r_blk) < _SUBNORMAL_TINY] = 0.0
    return l_blk, r_blk


@dataclass(frozen=True, slots=True)
class _BandFrameWorkspace:
    left: np.ndarray
    right: np.ndarray
    raw_starts: list[int]
    n_fft: int
    window: np.ndarray
    inv_scale: float
    w2: float
    first_bin: int
    last_bin: int
    reduce_offsets: np.ndarray
    frame_total_ms: np.ndarray
    e_l: np.ndarray
    e_r: np.ndarray
    c_lr: np.ndarray
    e_sum: np.ndarray


def _process_band_block(ws: _BandFrameWorkspace, blk_start: int, blk_end: int) -> None:
    from scipy import fft

    blk_starts = ws.raw_starts[blk_start:blk_end]
    l_blk, r_blk = _prepare_windowed_block(
        ws.left, ws.right, blk_starts, ws.n_fft, ws.window, ws.inv_scale
    )
    sl = slice(blk_start, blk_end)
    ws.frame_total_ms[sl] = (
        np.einsum("ij,ij->i", l_blk, l_blk) + np.einsum("ij,ij->i", r_blk, r_blk)
    ) / (2.0 * ws.w2)
    fl = fft.rfft(l_blk, axis=1)[:, ws.first_bin:ws.last_bin]
    fr = fft.rfft(r_blk, axis=1)[:, ws.first_bin:ws.last_bin]
    s_re, s_im = fl.real + fr.real, fl.imag + fr.imag
    ws.e_l[sl] = np.add.reduceat(fl.real * fl.real + fl.imag * fl.imag, ws.reduce_offsets, axis=1)
    ws.e_r[sl] = np.add.reduceat(fr.real * fr.real + fr.imag * fr.imag, ws.reduce_offsets, axis=1)
    ws.c_lr[sl] = np.add.reduceat(fl.real * fr.real + fl.imag * fr.imag, ws.reduce_offsets, axis=1)
    ws.e_sum[sl] = np.add.reduceat(s_re * s_re + s_im * s_im, ws.reduce_offsets, axis=1)


def _compute_band_frames(
    left: np.ndarray,
    right: np.ndarray,
    n_fft: int,
    bands: tuple[SpectralStereoBand, ...],
    window: np.ndarray,
    scale_factor: float = 1.0,
) -> _BandFrameMetrics:
    """Compute periodic-Hann-windowed per-frame, per-band stereo power and cross-spectra."""
    raw_starts, owned_starts, owned_ends, centers = _frame_layout(left.size, n_fft)
    n_frames, n_bands = len(raw_starts), len(bands)
    first_bin, last_bin = bands[0].bin_start, bands[-1].bin_end
    reduce_offsets = np.array([b.bin_start - first_bin for b in bands], dtype=np.intp)
    w2 = float(np.dot(window, window))
    parseval_scale = 1.0 / (n_fft * w2)
    inv_scale = 1.0 / scale_factor if scale_factor != 1.0 else 1.0

    ws = _BandFrameWorkspace(
        left=left, right=right, raw_starts=raw_starts, n_fft=n_fft,
        window=window, inv_scale=inv_scale, w2=w2,
        first_bin=first_bin, last_bin=last_bin, reduce_offsets=reduce_offsets,
        frame_total_ms=np.empty(n_frames, dtype=np.float64),
        e_l=np.empty((n_frames, n_bands), dtype=np.float64),
        e_r=np.empty((n_frames, n_bands), dtype=np.float64),
        c_lr=np.empty((n_frames, n_bands), dtype=np.float64),
        e_sum=np.empty((n_frames, n_bands), dtype=np.float64),
    )
    ranges = [(s, min(n_frames, s + _BLOCK_FRAMES)) for s in range(0, n_frames, _BLOCK_FRAMES)]
    workers = min(4, os.cpu_count() or 1, len(ranges))
    if workers > 1 and len(ranges) >= 4:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda r: _process_band_block(ws, r[0], r[1]), ranges))
    else:
        for blk_start, blk_end in ranges:
            _process_band_block(ws, blk_start, blk_end)

    return _BandFrameMetrics(
        starts=owned_starts, ends=owned_ends, centers=centers,
        frame_counts=np.ones(n_frames, dtype=np.float64),
        frame_total_ms=ws.frame_total_ms,
        e_l=ws.e_l, e_r=ws.e_r, c_lr=ws.c_lr, e_sum=ws.e_sum,
        parseval_scale=parseval_scale, pooled=False, scale_factor=scale_factor,
    )


def _pool_band_frames(
    metrics: _BandFrameMetrics,
    n_samples: int,
    n_fft: int,
    window_samples: int,
) -> _BandFrameMetrics:
    """Pool STFT frames into wider contiguous buckets covering ``[0, n_samples - 1]``."""
    if window_samples <= n_fft or len(metrics.starts) <= 1:
        return metrics
    n_buckets = (n_samples + window_samples - 1) // window_samples
    n_bands = metrics.e_l.shape[1]
    frame_total_ms = np.zeros(n_buckets, dtype=np.float64)
    e_l = np.zeros((n_buckets, n_bands), dtype=np.float64)
    e_r = np.zeros((n_buckets, n_bands), dtype=np.float64)
    c_lr = np.zeros((n_buckets, n_bands), dtype=np.float64)
    e_sum = np.zeros((n_buckets, n_bands), dtype=np.float64)
    counts = np.zeros(n_buckets, dtype=np.float64)
    bkt_starts = [n_samples] * n_buckets
    bkt_ends = [-1] * n_buckets

    for idx, center in enumerate(metrics.centers):
        bkt = min(n_buckets - 1, center // window_samples)
        frame_total_ms[bkt] += metrics.frame_total_ms[idx]
        e_l[bkt] += metrics.e_l[idx]
        e_r[bkt] += metrics.e_r[idx]
        c_lr[bkt] += metrics.c_lr[idx]
        e_sum[bkt] += metrics.e_sum[idx]
        counts[bkt] += 1.0
        bkt_starts[bkt] = min(bkt_starts[bkt], metrics.starts[idx])
        bkt_ends[bkt] = max(bkt_ends[bkt], metrics.ends[idx])

    keep = counts > 0
    kept_idx = np.flatnonzero(keep)
    starts = [bkt_starts[int(i)] for i in kept_idx]
    ends = [bkt_ends[int(i)] for i in kept_idx]
    centers = [(s + e) // 2 for s, e in zip(starts, ends)]
    return _BandFrameMetrics(
        starts=starts, ends=ends, centers=centers, frame_counts=counts[keep],
        frame_total_ms=frame_total_ms[keep] / counts[keep],
        e_l=e_l[keep], e_r=e_r[keep], c_lr=c_lr[keep], e_sum=e_sum[keep],
        parseval_scale=metrics.parseval_scale, pooled=True, scale_factor=metrics.scale_factor,
    )


def _corr_loss_balance(
    e_l: np.ndarray,
    e_r: np.ndarray,
    c_lr: np.ndarray,
    e_sum: np.ndarray,
    balance_ratio_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_lr = e_l + e_r
    denom = np.sqrt(e_l) * np.sqrt(e_r)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0.0, np.clip(c_lr / denom, -1.0, 1.0), np.nan)
        ratio = np.where(
            total_lr <= 0.0,
            1.0,
            np.where(e_sum > 0.0, (2.0 * total_lr) / e_sum, np.inf),
        )
        loss_db = np.where(np.isinf(ratio), np.inf, np.maximum(0.0, 10.0 * np.log10(ratio)))
    max_ch = np.maximum(e_l, e_r)
    min_ch = np.minimum(e_l, e_r)
    balance_ok = (max_ch > 0.0) & (min_ch >= max_ch * balance_ratio_min)
    return corr, loss_db, balance_ok


def _run_is_significant(
    r_run: float,
    loss_run: float,
    bal_run: bool,
    n_real_dof: float,
    thresh_params: tuple[float, float, float],
) -> bool:
    """Confirm a contiguous local-hit run via finite-sample Fisher-z separation from healthy stereo."""
    if n_real_dof < _MIN_RUN_REAL_DOF:
        return False
    corr_thresh, loss_thresh, z_safe = thresh_params
    if not math.isfinite(r_run):
        return loss_run > loss_thresh
    df = max(1.0, n_real_dof - 3.0)
    z_crit = _FISHER_Z_ASYMPTOTIC * math.sqrt(1.0 + _FISHER_Z_FINITE_SCALE / df)
    z_obs = math.atanh(max(-0.999999, min(0.999999, r_run)))
    z_stat = (z_safe - z_obs) * math.sqrt(df)
    if bal_run and r_run < corr_thresh and z_stat >= z_crit:
        return True
    return loss_run > loss_thresh and (z_stat >= z_crit or not bal_run)


def _confirm_band_runs(
    metrics: _BandFrameMetrics,
    bands: tuple[SpectralStereoBand, ...],
    local_hit: np.ndarray,
    corr_local: np.ndarray,
    loss_local: np.ndarray,
    thresholds: tuple[np.ndarray, np.ndarray, np.ndarray, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Confirm contiguous local-hit runs per band via cancellation-free direct slice sums."""
    corr_thresh, loss_thresh, use_low, balance_ratio_min = thresholds
    n_frames = local_hit.shape[0]
    confirmed = np.zeros_like(local_hit)
    out_corr = corr_local.copy()
    out_loss = loss_local.copy()

    for b_idx, band in enumerate(bands):
        col = local_hit[:, b_idx]
        if not np.any(col):
            continue
        dof_per_frame = (band.bin_end - band.bin_start) / _HANN_ENBW_BINS
        ct_b, lt_b = float(corr_thresh[b_idx]), float(loss_thresh[b_idx])
        r_from_loss = max(-1.0, min(1.0, 2.0 * (10.0 ** (-lt_b / 10.0)) - 1.0))
        r_safe = min(0.95, max(ct_b, r_from_loss) + (0.50 if bool(use_low[b_idx]) else 0.30))
        thresh_params = (ct_b, lt_b, math.atanh(r_safe))

        t = 0
        while t < n_frames:
            if not col[t]:
                t += 1
                continue
            t0 = t
            while t < n_frames and col[t]:
                t += 1
            el_s = float(np.sum(metrics.e_l[t0:t, b_idx]))
            er_s = float(np.sum(metrics.e_r[t0:t, b_idx]))
            cl_s = float(np.sum(metrics.c_lr[t0:t, b_idx]))
            es_s = float(np.sum(metrics.e_sum[t0:t, b_idx]))
            tot = el_s + er_s
            den = math.sqrt(el_s) * math.sqrt(er_s)
            r_run = max(-1.0, min(1.0, cl_s / den)) if den > 0.0 else math.nan
            loss_run = (
                math.inf if (tot > 0.0 and es_s <= 0.0)
                else (0.0 if tot <= 0.0 else max(0.0, 10.0 * math.log10((2.0 * tot) / es_s)))
            )
            bal_run = max(el_s, er_s) > 0.0 and min(el_s, er_s) >= max(el_s, er_s) * balance_ratio_min
            raw_f = float(np.sum(metrics.frame_counts[t0:t]))
            eff_f = raw_f / (1.0 + 2.0 * (1.0 - 1.0 / max(1.0, raw_f)) / 18.0)
            if _run_is_significant(r_run, loss_run, bal_run, 2.0 * dof_per_frame * eff_f, thresh_params):
                confirmed[t0:t, b_idx] = True
                out_corr[t0:t, b_idx] = r_run
                out_loss[t0:t, b_idx] = loss_run
    return confirmed, out_corr, out_loss


def _evaluate_band_grid(
    metrics: _BandFrameMetrics,
    bands: tuple[SpectralStereoBand, ...],
    options: SpectralStereoOptions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute gated, run-confirmed ``(flagged, corr, loss_db, is_low_end_band)`` arrays."""
    ms_stereo = ((metrics.e_l + metrics.e_r) * metrics.parseval_scale) / metrics.frame_counts[:, None]
    frame_ms_total = np.maximum(metrics.frame_total_ms, ms_stereo.sum(axis=1))
    max_frame_ms = float(frame_ms_total.max()) if frame_ms_total.size else 0.0

    log_scale = 2.0 * math.log10(metrics.scale_factor) if metrics.scale_factor > 1.0 else 0.0
    abs_exp = options.abs_floor_dbfs / 10.0 - log_scale
    abs_floor_lin = 10.0 ** abs_exp if abs_exp > -300.0 else 0.0
    rel_frame_lin = 10.0 ** (options.rel_frame_db / 10.0)
    rel_track_lin = 10.0 ** (options.rel_track_db / 10.0)
    balance_ratio_min = 10.0 ** (-abs(options.max_channel_imbalance_db) / 10.0)

    active_frame = frame_ms_total >= max(abs_floor_lin, max_frame_ms * rel_track_lin)
    energy_ok = (
        active_frame[:, None]
        & (ms_stereo >= abs_floor_lin)
        & (ms_stereo >= frame_ms_total[:, None] * rel_frame_lin)
    )

    corr_local, loss_local, balance_ok = _corr_loss_balance(
        metrics.e_l, metrics.e_r, metrics.c_lr, metrics.e_sum, balance_ratio_min
    )
    centers = np.array([b.center_hz for b in bands], dtype=np.float64)
    cutoff_hz = float(options.low_end_hz) if options.low_end_enabled else _DEFAULT_LOW_END_HZ
    is_low_end_band = centers < cutoff_hz
    use_low = is_low_end_band if options.low_end_enabled else np.zeros(len(bands), dtype=bool)
    corr_thresh = np.where(use_low, float(options.low_end_corr_warn), float(options.corr_warn))
    loss_thresh = np.where(
        use_low, float(options.low_end_mono_loss_db), float(options.mono_loss_warn_db)
    )

    local_hit = energy_ok & (
        (np.isfinite(corr_local) & balance_ok & (corr_local < corr_thresh[None, :]))
        | (loss_local > loss_thresh[None, :])
    )
    if not np.any(local_hit):
        return local_hit, corr_local, loss_local, is_low_end_band

    confirmed, out_corr, out_loss = _confirm_band_runs(
        metrics, bands, local_hit, corr_local, loss_local,
        (corr_thresh, loss_thresh, use_low, balance_ratio_min),
    )
    return confirmed, out_corr, out_loss, is_low_end_band


def _vertical_intervals(
    row_flags: np.ndarray,
    row_corr: np.ndarray,
    row_loss: np.ndarray,
    is_low_end_band: np.ndarray,
) -> list[tuple[int, int, float | None, float, bool, bool]]:
    """Merge contiguous flagged 1/3-octave bands in a single time step."""
    intervals: list[tuple[int, int, float | None, float, bool, bool]] = []
    n_bands = row_flags.size
    b = 0
    while b < n_bands:
        if not row_flags[b]:
            b += 1
            continue
        b_lo = b
        min_c: float | None = None
        max_l = 0.0
        low_end = False
        upper = False
        while b < n_bands and row_flags[b]:
            c_val = float(row_corr[b])
            if math.isfinite(c_val) and (min_c is None or c_val < min_c):
                min_c = c_val
            l_val = float(row_loss[b])
            if l_val > max_l:
                max_l = l_val
            if bool(is_low_end_band[b]):
                low_end = True
            else:
                upper = True
            b += 1
        intervals.append((b_lo, b - 1, min_c, max_l, low_end, upper))
    return intervals


def _find_merge_target(
    active: list[_ActiveRegion], b_lo: int, b_hi: int
) -> _ActiveRegion | None:
    """Pick the best overlapping active region from the previous time step."""
    best: _ActiveRegion | None = None
    best_key: tuple[int, int] | None = None
    for reg in active:
        if reg.extended:
            continue
        overlap = min(b_hi, reg.last_hi) - max(b_lo, reg.last_lo) + 1
        if overlap <= 0:
            continue
        adj_drift = max(abs(b_lo - reg.last_lo), abs(b_hi - reg.last_hi))
        anc_drift = max(abs(b_lo - reg.anchor_lo), abs(b_hi - reg.anchor_hi))
        if adj_drift > _MAX_ADJACENT_BAND_DRIFT or anc_drift > _MAX_ANCHOR_BAND_DRIFT:
            continue
        key = (overlap, -adj_drift)
        if best_key is None or key > best_key:
            best_key = key
            best = reg
    return best


def _extend_region(
    match: _ActiveRegion,
    s_end: int,
    interval: tuple[int, int, float | None, float, bool, bool],
) -> _ActiveRegion:
    b_lo, b_hi, min_c, max_l, low_end, upper = interval
    match.sample_end = max(match.sample_end, s_end)
    match.b_lo = min(match.b_lo, b_lo)
    match.b_hi = max(match.b_hi, b_hi)
    match.last_lo, match.last_hi = b_lo, b_hi
    if min_c is not None and (match.min_corr is None or min_c < match.min_corr):
        match.min_corr = min_c
    match.max_mono_loss_db = max(match.max_mono_loss_db, max_l)
    match.is_low_end = match.is_low_end or low_end
    match.has_upper = match.has_upper or upper
    match.extended = True
    return match


def _merge_2d_regions(
    metrics: _BandFrameMetrics,
    bands: tuple[SpectralStereoBand, ...],
    flagged: np.ndarray,
    corr: np.ndarray,
    loss_db: np.ndarray,
    is_low_end_band: np.ndarray,
) -> tuple[SpectralStereoRegion, ...]:
    """Merge flagged ``(time, band)`` cells vertically then horizontally."""
    completed: list[_ActiveRegion] = []
    active: list[_ActiveRegion] = []

    for t in range(flagged.shape[0]):
        for reg in active:
            reg.extended = False
        next_active: list[_ActiveRegion] = []
        s_start, s_end = metrics.starts[t], metrics.ends[t]
        for iv in _vertical_intervals(flagged[t], corr[t], loss_db[t], is_low_end_band):
            b_lo, b_hi, min_c, max_l, low_end, upper = iv
            match = _find_merge_target(active, b_lo, b_hi)
            if match is not None:
                next_active.append(_extend_region(match, s_end, iv))
            else:
                next_active.append(_ActiveRegion(
                    sample_start=s_start, sample_end=s_end,
                    b_lo=b_lo, b_hi=b_hi, last_lo=b_lo, last_hi=b_hi,
                    anchor_lo=b_lo, anchor_hi=b_hi,
                    min_corr=min_c, max_mono_loss_db=max_l,
                    is_low_end=low_end, has_upper=upper, extended=True,
                ))
        completed.extend(reg for reg in active if not reg.extended)
        active = next_active

    completed.extend(active)
    return tuple(
        SpectralStereoRegion(
            sample_start=reg.sample_start,
            sample_end=reg.sample_end,
            freq_min_hz=bands[reg.b_lo].low_hz,
            freq_max_hz=bands[reg.b_hi].high_hz,
            min_corr=reg.min_corr,
            max_mono_loss_db=reg.max_mono_loss_db,
            is_low_end=reg.is_low_end,
            has_upper=reg.has_upper,
        )
        for reg in completed
    )


def _empty_report(skipped_reason: str | None = None) -> SpectralStereoReport:
    return SpectralStereoReport(
        regions=(),
        min_corr=None,
        max_mono_loss_db=0.0,
        low_end_min_corr=None,
        low_end_max_mono_loss_db=None,
        has_low_end=False,
        has_upper=False,
        skipped_reason=skipped_reason,
    )


def _build_report(
    regions: tuple[SpectralStereoRegion, ...],
    flagged: np.ndarray,
    corr: np.ndarray,
    loss_db: np.ndarray,
    is_low_end_band: np.ndarray,
) -> SpectralStereoReport:
    valid_corr = corr[flagged & np.isfinite(corr)]
    min_corr = float(valid_corr.min()) if valid_corr.size else None
    max_loss = float(loss_db[flagged].max())
    low_mask = flagged & is_low_end_band[None, :]
    has_low_end = bool(np.any(low_mask))
    has_upper = bool(np.any(flagged & (~is_low_end_band)[None, :]))
    low_corr = corr[low_mask & np.isfinite(corr)]
    return SpectralStereoReport(
        regions=regions,
        min_corr=min_corr,
        max_mono_loss_db=max_loss,
        low_end_min_corr=float(low_corr.min()) if low_corr.size else None,
        low_end_max_mono_loss_db=float(loss_db[low_mask].max()) if has_low_end else None,
        has_low_end=has_low_end,
        has_upper=has_upper,
        skipped_reason=None,
    )


def spectral_stereo_correlation(
    left: np.ndarray,
    right: np.ndarray,
    samplerate: int,
    options: SpectralStereoOptions | None = None,
) -> SpectralStereoReport:
    """Run frequency-localized 1/3-octave stereo phase correlation on *left* and *right*."""
    opts = options or SpectralStereoOptions()
    if (
        left.ndim != 1
        or right.ndim != 1
        or left.size == 0
        or left.size != right.size
        or samplerate <= 0
    ):
        return _empty_report("invalid_input")

    n_fft = choose_spectral_fft_size(samplerate)
    if left.size < n_fft:
        return _empty_report("too_short")
    bands = build_third_octave_bands(samplerate, n_fft)
    if not bands:
        return _empty_report("no_bands")

    # Periodic Hann window (exact COLA at 50% overlap, zero scipy.signal startup import).
    window = 0.5 - 0.5 * np.cos((2.0 * np.pi / n_fft) * np.arange(n_fft, dtype=np.float64))
    skip_reason, scale_factor = _scan_input_and_side_floor(
        left, right, float(np.dot(window, window)), opts
    )
    if skip_reason is not None:
        return _empty_report(skip_reason)

    metrics = _compute_band_frames(left, right, n_fft, bands, window, scale_factor)
    window_samples = max(8, int(round(samplerate * max(1, opts.window_ms) / 1000.0)))
    metrics = _pool_band_frames(metrics, left.size, n_fft, window_samples)
    flagged, corr, loss_db, is_low_end_band = _evaluate_band_grid(metrics, bands, opts)
    if not np.any(flagged):
        return _empty_report(None)

    regions = _merge_2d_regions(metrics, bands, flagged, corr, loss_db, is_low_end_band)
    return _build_report(regions, flagged, corr, loss_db, is_low_end_band)
