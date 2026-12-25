"""DAW-agnostic gain-staging math, pan law, buffer normalization, measurement, and track staging resolver."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
from typing import Any

import numpy as np

from ..audio import (
    INACTIVE_NORMALIZATION_CLASSIFICATIONS,
    NOISE_FLOOR_PEAK_DB,
    block_window_sums,
    compute_peak_capped_gain,
    parse_rms_anchor_override,
)
from ..daw_processor import is_legacy_baked_prepared_track, resolve_transfer_audio
from ..models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    SessionContext,
    TrackContext,
)
from .models import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    MIN_SIGNAL_DB,
    MIN_SIGNAL_LIN,
    PROTOOLS_GAIN_LIMITS,
    TRACK_GAIN_METHOD_CLIP,
    TRACK_GAIN_METHOD_TRIM,
    HostGainLimits,
    MixerTrack,
    TrackStagingPlan,
)


def pan_gains(
    pan: float | None,
    pan_law_db: float = -3.0,
    *,
    compensated: bool = False,
) -> tuple[float, float]:
    """Compute ``(left_gain, right_gain)`` for a pan value in ``-100..+100``.

    Uses a 0 dB balance law at ``pan_law_db >= 0.0`` and a continuous raised-trigonometric
    law for negative pan depths (exact center gain ``10**(pan_law_db/20)`` at ``pan=0``,
    constant power at ``-3.01 dB``, constant voltage at ``-6.02 dB``, zero opposite bleed
    at ``-100`` / ``+100``). When ``compensated=True`` (e.g., Logic Pro ``-3 dB compensated``),
    both channels are boosted by ``10**(-pan_law_db/20)`` so center sits at ``0.0 dB`` and
    hard L/R boost by ``+abs(pan_law_db)``.
    """
    p = 0.0 if pan is None else max(-100.0, min(100.0, float(pan)))
    u = (p + 100.0) / 200.0
    depth = float(pan_law_db)
    if not math.isfinite(depth):
        depth = 0.0
    scale = (10.0 ** (-depth / 20.0)) if (compensated and depth < 0.0) else 1.0
    if u <= 0.0:
        return scale, 0.0
    if u >= 1.0:
        return 0.0, scale
    if depth >= 0.0:
        return min(1.0, 2.0 * (1.0 - u)), min(1.0, 2.0 * u)
    exponent = -depth / (10.0 * math.log10(2.0))
    angle = 0.5 * math.pi * u
    return (math.cos(angle) ** exponent) * scale, (math.sin(angle) ** exponent) * scale


def _clamp_finite(db: float, lo: float, hi: float) -> float:
    try:
        val = float(db)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val):
        return 0.0
    return max(lo, min(hi, val))


def clamp_clip_gain(db: float, limits: HostGainLimits = PROTOOLS_GAIN_LIMITS) -> float:
    return _clamp_finite(db, limits.clip_gain_min_db, limits.clip_gain_max_db)


def clamp_baked_gain(db: float) -> float:
    return _clamp_finite(db, -144.0, 144.0)


def clamp_leaf_trim_gain(db: float, limits: HostGainLimits = PROTOOLS_GAIN_LIMITS) -> float:
    return _clamp_finite(db, limits.leaf_trim_min_db, limits.leaf_trim_max_db)


def clamp_fader_db(db: float, limits: HostGainLimits = PROTOOLS_GAIN_LIMITS) -> float:
    return round(_clamp_finite(db, limits.fader_min_db, limits.fader_max_db), 1)


def db_to_lin(db: float, limits: HostGainLimits = PROTOOLS_GAIN_LIMITS) -> float:
    try:
        val = float(db)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= limits.fader_min_db:
        return 0.0
    return float(10.0 ** (min(200.0, val) / 20.0))


def round_opt(val: float | None) -> float | None:
    return round(float(val), 2) if (val is not None and math.isfinite(float(val))) else None


def empty_like_format(is_mono: bool) -> np.ndarray:
    return np.zeros(0, dtype=np.float64) if is_mono else np.zeros((0, 2), dtype=np.float64)


def has_audible_energy(buf: np.ndarray) -> bool:
    if buf.size == 0:
        return False
    lo = float(buf.min())
    hi = float(buf.max())
    if math.isnan(lo) or math.isnan(hi):
        return False
    return max(abs(lo), abs(hi)) > MIN_SIGNAL_LIN


def normalize_track_buffer(samples: np.ndarray, is_mono: bool) -> np.ndarray | None:
    """Validate finite samples and shape to 1-D mono ``(N,)`` or 2-D stereo ``(N, 2)``."""
    arr = np.asarray(samples, dtype=np.float64)
    fresh = arr is not samples
    if arr.size == 0:
        return empty_like_format(is_mono)
    lo = float(arr.min())
    hi = float(arr.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    if is_mono:
        if arr.ndim == 1:
            return arr if fresh else arr.copy()
        if arr.shape[1] == 1:
            return arr[:, 0].copy()
        return 0.5 * (arr[:, 0] + arr[:, 1])
    if arr.ndim == 1:
        return np.column_stack((arr, arr))
    if arr.shape[1] == 1:
        col = arr[:, 0]
        return np.column_stack((col, col))
    if arr.shape[1] == 2:
        if fresh and arr.flags.c_contiguous:
            return arr
        return np.array(arr[:, :2], dtype=np.float64, copy=True, order="C")
    return np.ascontiguousarray(arr[:, :2])


def balance_stereo(stereo: np.ndarray, balance: float | None) -> np.ndarray:
    """Apply stereo balance pan (-100..+100: 0 dB center unity, linear attenuation of opposite side)."""
    if balance is None or not math.isfinite(float(balance)):
        return stereo
    b = max(-100.0, min(100.0, float(balance)))
    if abs(b) < 1e-6:
        return stereo
    g_l, g_r = pan_gains(b, 0.0, compensated=False)
    out = np.empty_like(stereo)
    out[:, 0] = stereo[:, 0] * g_l
    out[:, 1] = stereo[:, 1] * g_r
    return out


def pan_stereo(
    stereo: np.ndarray,
    pan_left: float | None,
    pan_right: float | None,
    pan_law_db: float,
    *,
    compensated: bool = False,
) -> np.ndarray:
    pl = -100.0 if pan_left is None else float(pan_left)
    pr = 100.0 if pan_right is None else float(pan_right)
    if pl == -100.0 and pr == 100.0:
        return stereo
    ll, lr = pan_gains(pl, pan_law_db, compensated=compensated)
    rl, rr = pan_gains(pr, pan_law_db, compensated=compensated)
    out = np.empty_like(stereo)
    out[:, 0] = stereo[:, 0] * ll + stereo[:, 1] * rl
    out[:, 1] = stereo[:, 0] * lr + stereo[:, 1] * rr
    return out


def adapt_for_target(
    buf: np.ndarray,
    src_trk: MixerTrack,
    dst_trk: MixerTrack,
    pan_law_db: float,
    *,
    compensated: bool = False,
) -> np.ndarray:
    """Apply output panning and channel adaptation from *src_trk* into *dst_trk*."""
    src_mono = buf.ndim == 1
    dst_mono = dst_trk.format == "Mono"
    if src_mono and dst_mono:
        return buf
    if src_mono and not dst_mono:
        g_l, g_r = pan_gains(src_trk.pan_left, pan_law_db, compensated=compensated)
        out = np.empty((buf.shape[0], 2), dtype=np.float64)
        out[:, 0] = buf * g_l
        out[:, 1] = buf * g_r
        return out
    if src_trk.stereo_balance is not None and math.isfinite(src_trk.stereo_balance) and abs(src_trk.stereo_balance) >= 1e-6:
        panned = balance_stereo(buf, src_trk.stereo_balance)
    else:
        panned = pan_stereo(buf, src_trk.pan_left, src_trk.pan_right, pan_law_db, compensated=compensated)
    if dst_mono:
        return 0.5 * (panned[:, 0] + panned[:, 1])
    return panned


def resample_if_needed(buf: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr or buf.shape[0] == 0:
        return buf
    from scipy.signal import resample_poly

    gcd = math.gcd(src_sr, dst_sr)
    return np.asarray(resample_poly(buf, dst_sr // gcd, src_sr // gcd, axis=0), dtype=np.float64)


def accumulate_into(acc: np.ndarray | None, contrib: np.ndarray) -> np.ndarray:
    if contrib.shape[0] == 0:
        return acc if acc is not None else contrib
    if acc is None or acc.shape[0] == 0:
        return contrib.copy()
    if contrib.shape[0] == acc.shape[0]:
        acc += contrib
        return acc
    target_len = max(acc.shape[0], contrib.shape[0])
    if acc.shape[0] < target_len:
        shape = (target_len,) if acc.ndim == 1 else (target_len, acc.shape[1])
        grown = np.zeros(shape, dtype=np.float64)
        grown[: acc.shape[0]] = acc
        acc = grown
    acc[: contrib.shape[0]] += contrib
    return acc


_SUM_CHUNK_SAMPLES = 65_536
_RMS_HOP_CHUNK_COUNT = 4_096
MAX_FLOAT64_DB = 20.0 * math.log10(1.7976931348623157e308)


@dataclass(frozen=True, slots=True)
class ScaledContrib:
    """One deferred-gain incoming audio contribution for fused chunked accumulation."""

    buf: np.ndarray
    scale: float
    src_trk: MixerTrack
    pan_law_db: float
    pan_law_compensated: bool = False
    mono_pan: tuple[float, float] | None = None


def _stereo_pan_matrix(
    trk: MixerTrack,
    pan_law_db: float,
    *,
    compensated: bool,
) -> tuple[float, float, float, float]:
    """Return 2×2 stereo pan matrix ``(ll, lr, rl, rr)`` for *trk*."""
    if trk.stereo_balance is not None and math.isfinite(trk.stereo_balance) and abs(trk.stereo_balance) >= 1e-6:
        b = max(-100.0, min(100.0, float(trk.stereo_balance)))
        gl, gr = pan_gains(b, 0.0, compensated=False)
        return gl, 0.0, 0.0, gr
    pl = -100.0 if trk.pan_left is None else float(trk.pan_left)
    pr = 100.0 if trk.pan_right is None else float(trk.pan_right)
    if pl == -100.0 and pr == 100.0:
        return 1.0, 0.0, 0.0, 1.0
    ll, lr = pan_gains(pl, pan_law_db, compensated=compensated)
    rl, rr = pan_gains(pr, pan_law_db, compensated=compensated)
    return ll, lr, rl, rr


def _accumulate_one_contrib(acc: np.ndarray, c: ScaledContrib, dst_mono: bool) -> None:
    n = c.buf.shape[0]
    if n == 0 or c.scale <= 0.0:
        return
    src_mono = c.buf.ndim == 1
    if src_mono and c.mono_pan is None:
        if dst_mono:
            for s in range(0, n, _SUM_CHUNK_SAMPLES):
                e = min(s + _SUM_CHUNK_SAMPLES, n)
                acc[s:e] += c.buf[s:e] * c.scale
            return
        gl, gr = pan_gains(c.src_trk.pan_left, c.pan_law_db, compensated=c.pan_law_compensated)
        sl, sr = c.scale * gl, c.scale * gr
        for s in range(0, n, _SUM_CHUNK_SAMPLES):
            e = min(s + _SUM_CHUNK_SAMPLES, n)
            blk = c.buf[s:e]
            if sl:
                acc[s:e, 0] += blk * sl
            if sr:
                acc[s:e, 1] += blk * sr
        return
    ll, lr, rl, rr = _stereo_pan_matrix(c.src_trk, c.pan_law_db, compensated=c.pan_law_compensated)
    if src_mono and c.mono_pan is not None:
        gl0, gr0 = c.mono_pan
        fl = c.scale * (gl0 * ll + gr0 * rl)
        fr = c.scale * (gl0 * lr + gr0 * rr)
        if dst_mono:
            fsum = 0.5 * (fl + fr)
            if fsum:
                for s in range(0, n, _SUM_CHUNK_SAMPLES):
                    e = min(s + _SUM_CHUNK_SAMPLES, n)
                    acc[s:e] += c.buf[s:e] * fsum
            return
        for s in range(0, n, _SUM_CHUNK_SAMPLES):
            e = min(s + _SUM_CHUNK_SAMPLES, n)
            blk = c.buf[s:e]
            if fl:
                acc[s:e, 0] += blk * fl
            if fr:
                acc[s:e, 1] += blk * fr
        return
    sll, slr, srl, srr = c.scale * ll, c.scale * lr, c.scale * rl, c.scale * rr
    if dst_mono:
        w0, w1 = 0.5 * (sll + slr), 0.5 * (srl + srr)
        for s in range(0, n, _SUM_CHUNK_SAMPLES):
            e = min(s + _SUM_CHUNK_SAMPLES, n)
            blk = c.buf[s:e]
            if w0:
                acc[s:e] += blk[:, 0] * w0
            if w1:
                acc[s:e] += blk[:, 1] * w1
        return
    identity = (ll == 1.0 and lr == 0.0 and rl == 0.0 and rr == 1.0)
    for s in range(0, n, _SUM_CHUNK_SAMPLES):
        e = min(s + _SUM_CHUNK_SAMPLES, n)
        blk = c.buf[s:e]
        if identity:
            acc[s:e] += blk if c.scale == 1.0 else (blk * c.scale)
        else:
            if sll:
                acc[s:e, 0] += blk[:, 0] * sll
            if srl:
                acc[s:e, 0] += blk[:, 1] * srl
            if slr:
                acc[s:e, 1] += blk[:, 0] * slr
            if srr:
                acc[s:e, 1] += blk[:, 1] * srr


def _mono_contrib_audibility(
    c: ScaledContrib,
    dst_mono: bool,
    src_peak_db: float | None,
) -> tuple[bool, bool]:
    if c.mono_pan is None:
        if dst_mono:
            pf = abs(c.scale)
        else:
            gl, gr = pan_gains(c.src_trk.pan_left, c.pan_law_db, compensated=c.pan_law_compensated)
            pf = abs(c.scale) * max(abs(gl), abs(gr))
    else:
        ll, lr, rl, rr = _stereo_pan_matrix(c.src_trk, c.pan_law_db, compensated=c.pan_law_compensated)
        gl0, gr0 = c.mono_pan
        fl = c.scale * (gl0 * ll + gr0 * rl)
        fr = c.scale * (gl0 * lr + gr0 * rr)
        pf = abs(0.5 * (fl + fr)) if dst_mono else max(abs(fl), abs(fr))
    if not math.isfinite(pf):
        return False, False
    if pf <= 0.0:
        return False, True
    if src_peak_db is not None:
        eff_db = src_peak_db + 20.0 * math.log10(pf)
        if not math.isfinite(eff_db) or eff_db > MAX_FLOAT64_DB:
            return False, False
        return eff_db > MIN_SIGNAL_DB, True
    lo, hi = float(c.buf.min()), float(c.buf.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return False, False
    eff_pk = max(abs(lo), abs(hi)) * pf
    return (False, False) if not math.isfinite(eff_pk) else (eff_pk > MIN_SIGNAL_LIN, True)


def _chunk_max_abs_and_finite(arr: np.ndarray) -> tuple[float, bool]:
    lo, hi = float(arr.min()), float(arr.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return 0.0, False
    return max(abs(lo), abs(hi)), True


def _stereo_contrib_chunked_audibility(
    c: ScaledContrib,
    dst_mono: bool,
    mat: tuple[float, float, float, float],
) -> tuple[bool, bool]:
    ll, lr, rl, rr = mat
    sll, slr, srl, srr = c.scale * ll, c.scale * lr, c.scale * rl, c.scale * rr
    if not all(math.isfinite(v) for v in (sll, slr, srl, srr)):
        return False, False
    n = c.buf.shape[0]
    w0, w1 = 0.5 * (sll + slr), 0.5 * (srl + srr)
    audible = False
    with np.errstate(over="ignore", invalid="ignore"):
        for s in range(0, n, _SUM_CHUNK_SAMPLES):
            blk = c.buf[s : min(s + _SUM_CHUNK_SAMPLES, n)]
            if dst_mono:
                ch = blk[:, 0] * w0 + blk[:, 1] * w1
                pk, ok = _chunk_max_abs_and_finite(ch)
                if not ok:
                    return False, False
                if pk > MIN_SIGNAL_LIN:
                    audible = True
            else:
                ch_l = blk[:, 0] * sll + blk[:, 1] * srl
                ch_r = blk[:, 0] * slr + blk[:, 1] * srr
                pk_l, ok_l = _chunk_max_abs_and_finite(ch_l)
                pk_r, ok_r = _chunk_max_abs_and_finite(ch_r)
                if not (ok_l and ok_r):
                    return False, False
                if max(pk_l, pk_r) > MIN_SIGNAL_LIN:
                    audible = True
    return audible, True


def contrib_adapted_status(
    c: ScaledContrib,
    dst_trk: MixerTrack,
    *,
    src_peak_db: float | None = None,
) -> tuple[bool, bool]:
    """Return ``(is_audible, is_finite)`` for *c* after panning/folding into *dst_trk*."""
    if c.buf.shape[0] == 0 or c.scale <= 0.0:
        return False, True
    if not math.isfinite(c.scale):
        return False, False
    dst_mono = dst_trk.format == "Mono"
    if c.buf.ndim == 1:
        return _mono_contrib_audibility(c, dst_mono, src_peak_db)
    mat = _stereo_pan_matrix(c.src_trk, c.pan_law_db, compensated=c.pan_law_compensated)
    identity = (mat == (1.0, 0.0, 0.0, 1.0))
    if not dst_mono and identity and src_peak_db is not None:
        eff_db = src_peak_db + 20.0 * math.log10(c.scale)
        if not math.isfinite(eff_db) or eff_db > MAX_FLOAT64_DB:
            return False, False
        return eff_db > MIN_SIGNAL_DB, True
    return _stereo_contrib_chunked_audibility(c, dst_mono, mat)


def accumulate_scaled_chunked(
    contribs: Sequence[ScaledContrib],
    dst_trk: MixerTrack,
) -> np.ndarray:
    """Fuse scaling, panning, channel adaptation, and summing in cache-sized chunks."""
    dst_mono = dst_trk.format == "Mono"
    max_len = max((c.buf.shape[0] for c in contribs if c.scale > 0.0), default=0)
    if max_len == 0:
        return empty_like_format(dst_mono)
    shape: tuple[int, ...] = (max_len,) if dst_mono else (max_len, 2)
    acc = np.zeros(shape, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for c in contribs:
            _accumulate_one_contrib(acc, c, dst_mono)
    return acc


def _select_subblock_hop(window_samples: int, samplerate: int) -> int:
    """Return an exact divisor of *window_samples* closest to 1 ms while keeping >= 220 hops/window."""
    max_hop = window_samples // 220
    if max_hop < 2:
        return 1
    target_hop = min(max(1, round(samplerate / 1000.0)), max_hop)
    if target_hop < 2:
        return 1
    lo = max(2, target_hop // 2)
    hi = min(max_hop, target_hop * 2)
    best = 1
    best_dist = window_samples + 1
    for d in range(lo, hi + 1):
        if window_samples % d == 0:
            dist = abs(d - target_hop)
            if dist < best_dist:
                best_dist = dist
                best = d
    return best


def _sample_power_1d(blk: np.ndarray, stereo_mode: str, inv_scale: float) -> np.ndarray:
    """Compute per-sample squared power for a float64 block with optional pre-scaling."""
    if inv_scale != 1.0:
        blk = blk * inv_scale
    if blk.ndim > 1 and blk.shape[1] > 1:
        if blk.shape[1] == 2:
            c0 = blk[:, 0]
            c1 = blk[:, 1]
            sq = c0 * c0
            sq += c1 * c1
            if stereo_mode != "sum":
                sq *= 0.5
            return sq
        sq = np.einsum("ij,ij->i", blk, blk)
        if stereo_mode != "sum":
            sq /= blk.shape[1]
        return sq
    return np.square(blk.reshape(-1))


def _hop_power_sums(buf: np.ndarray, hop: int, stereo_mode: str, inv_scale: float) -> np.ndarray:
    """Compute exact float64 energy per *hop*-sample sub-block in bounded cache chunks."""
    n_hops = buf.shape[0] // hop
    out = np.empty(n_hops, dtype=np.float64)
    is_multi = buf.ndim > 1 and buf.shape[1] > 1
    n_ch = buf.shape[1] if is_multi else 1
    mult = (1.0 / n_ch) if (is_multi and stereo_mode != "sum") else 1.0
    for h0 in range(0, n_hops, _RMS_HOP_CHUNK_COUNT):
        h1 = min(h0 + _RMS_HOP_CHUNK_COUNT, n_hops)
        blk = np.ascontiguousarray(buf[h0 * hop : h1 * hop], dtype=np.float64)
        if inv_scale != 1.0:
            blk = blk * inv_scale
        if is_multi:
            b3 = blk.reshape(h1 - h0, hop, n_ch)
            hp = np.einsum("ijk,ijk->i", b3, b3)
            if mult != 1.0:
                hp *= mult
            out[h0:h1] = hp
        else:
            b2 = blk.reshape(h1 - h0, hop)
            out[h0:h1] = np.einsum("ij,ij->i", b2, b2)
    return out


def _compute_rms_window_means(
    buf: np.ndarray,
    samplerate: int,
    window_ms: int,
    stereo_mode: str,
    peak: float,
    *,
    exact_hop: bool = False,
) -> tuple[np.ndarray, float]:
    """Return ``(window_means, scale_db)`` via cancellation-free sub-block or 1-sample sums."""
    if samplerate <= 0 or buf.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    if peak > 1e100 or peak < 1e-100:
        shift = max(-1022, min(1022, -math.floor(math.log2(peak))))
        inv_scale = math.ldexp(1.0, shift)
        scale_db = -20.0 * math.log10(inv_scale)
    else:
        inv_scale = 1.0
        scale_db = 0.0
    window_samples = max(1, round(window_ms * samplerate / 1000))
    n = buf.shape[0]
    if n <= window_samples:
        sq = _sample_power_1d(buf, stereo_mode, inv_scale)
        mean_val = float(np.mean(sq)) if sq.size else 0.0
        return np.array([mean_val], dtype=np.float64), scale_db
    hop = 1 if exact_hop else _select_subblock_hop(window_samples, samplerate)
    if hop <= 1:
        sq = _sample_power_1d(buf, stereo_mode, inv_scale)
        return block_window_sums(sq, window_samples) / window_samples, scale_db
    win_hops = window_samples // hop
    hop_power = _hop_power_sums(buf, hop, stereo_mode, inv_scale)
    wmeans = block_window_sums(hop_power, win_hops) / window_samples
    if n % hop != 0:
        tail_sq = _sample_power_1d(buf[-window_samples:], stereo_mode, inv_scale)
        tail_mean = float(np.sum(tail_sq, dtype=np.float64)) / window_samples
        wmeans = np.append(wmeans, tail_mean)
    return wmeans, scale_db


def measure_buffer(
    buf: np.ndarray,
    samplerate: int,
    silence_det: Any,
    cfg: Mapping[str, Any],
    target_peak_db: float,
    target_rms_db: float,
    *,
    exact_hop: bool = False,
) -> tuple[float | None, float | None, str, str | None, str | None]:
    """Measure unrounded float64 peak/RMS and governing constraint without masking NaN/Inf."""
    del silence_det  # Zero-alloc min/max finite+peak check subsumes SilenceDetector.
    if samplerate <= 0:
        return None, None, "Error", None, f"Invalid sample rate in signal-flow buffer: {samplerate}"
    if buf.size == 0:
        return None, None, "Silent", None, None
    lo = float(buf.min())
    hi = float(buf.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None, None, "Error", None, "Non-finite samples in signal-flow buffer"
    peak = max(abs(lo), abs(hi))
    if peak <= 0.0:
        return None, None, "Silent", None, None
    peak_db = float(20.0 * math.log10(peak))
    window_ms = int(cfg.get("window", 400))
    stereo_mode = str(cfg.get("stereo_mode", "avg"))
    gate_db = float(cfg.get("gate_relative_db", 40.0))
    anchor_mode, percentile = parse_rms_anchor_override(
        None, str(cfg.get("rms_anchor", "percentile")), float(cfg.get("rms_percentile", 95.0)),
    )
    wmeans, scale_db = _compute_rms_window_means(
        buf, samplerate, window_ms, stereo_mode, peak, exact_hop=exact_hop,
    )
    max_mean = float(wmeans.max()) if wmeans.size else 0.0
    if not math.isfinite(max_mean):
        return None, None, "Error", None, "Non-finite samples in signal-flow buffer"
    if max_mean <= 0.0:
        rms_db = float("-inf")
    else:
        positive = wmeans > 0.0
        if not math.isfinite(gate_db):
            active = wmeans[positive] if gate_db > 0.0 else np.zeros(0, dtype=np.float64)
        else:
            gate_lin = max_mean * (10.0 ** max(-300.0, min(300.0, -gate_db / 10.0)))
            active = wmeans[positive & (wmeans >= gate_lin)]
        if active.size == 0:
            active = wmeans[positive]
        anchor_mean = max_mean if anchor_mode == "max" else float(np.percentile(active, percentile))
        rms_db = (10.0 * math.log10(anchor_mean) + scale_db) if anchor_mean > 0.0 else float("-inf")
    governing, _gain, _clamped = compute_peak_capped_gain(
        peak_db, rms_db, target_peak_db, target_rms_db,
    )
    if governing == "Silent":
        return None, None, "Silent", None, None
    if governing == "NoiseFloor":
        return peak_db, (rms_db if math.isfinite(rms_db) else None), "Noise Floor", None, None
    return peak_db, rms_db, governing, governing, None


def compute_unconstrained_bus_gain(
    pre_peak_db: float | None,
    pre_rms_db: float | None,
    target_peak_db: float,
    target_rms_db: float,
    *,
    max_gain_db: float = 24.0,
) -> float:
    if pre_peak_db is None or not math.isfinite(pre_peak_db) or pre_peak_db <= NOISE_FLOOR_PEAK_DB:
        return 0.0
    mode = "Peak" if (pre_rms_db is None or not math.isfinite(pre_rms_db)) else "Auto"
    _gov, gain, _clamped = compute_peak_capped_gain(
        pre_peak_db,
        pre_rms_db if pre_rms_db is not None else float("-inf"),
        target_peak_db,
        target_rms_db,
        max_gain_db=max_gain_db,
        mode=mode,
    )
    return float(gain) if math.isfinite(gain) else 0.0


def compute_bus_target_fader(
    pre_peak_db: float | None,
    pre_rms_db: float | None,
    target_peak_db: float,
    target_rms_db: float,
    *,
    attenuate_only: bool,
    max_fader_db: float,
    base_fader_db: float = 0.0,
    max_gain_db: float = 24.0,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> float:
    raw = compute_unconstrained_bus_gain(
        pre_peak_db, pre_rms_db, target_peak_db, target_rms_db, max_gain_db=max_gain_db,
    )
    upper = base_fader_db if attenuate_only else max(base_fader_db, min(limits.fader_max_db, max_fader_db))
    return round(max(limits.fader_min_db, min(upper, raw)), 1)


_CLIP_METHOD_ALIASES: frozenset[str] = frozenset({
    TRACK_GAIN_METHOD_CLIP,
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    "item_gain_and_fader",
    "item_gain_only",
    "item_gain_unity",
    "region_gain_and_fader",
    "region_gain_only",
    "region_gain_unity",
    "event_gain_and_fader",
    "event_gain_only",
    "event_gain_unity",
})

_TRIM_METHOD_ALIASES: frozenset[str] = frozenset({
    TRACK_GAIN_METHOD_TRIM,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
})


def normalize_track_gain_method(
    value: Any,
    *,
    default: str = TRACK_GAIN_METHOD_CLIP,
) -> str:
    """Normalize a per-DAW track gain method (or legacy gain-mode slug) to ``clip_gain`` or ``trim``."""
    raw = str(value or "").strip().lower()
    if raw in _TRIM_METHOD_ALIASES:
        return TRACK_GAIN_METHOD_TRIM
    if raw in _CLIP_METHOD_ALIASES:
        return TRACK_GAIN_METHOD_CLIP
    return default


def resolve_effective_gain_mode(
    gain_mode: str | None,
    *,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
    default_method: str = TRACK_GAIN_METHOD_CLIP,
) -> str:
    """Resolve effective DAW gain mode from per-DAW track gain method and session policy.

    Session gain staging (``preserve_mix`` | ``unity`` | ``off``) strictly governs fader
    and bypass behavior:
      - ``"off"`` -> ``GAIN_MODE_NONE`` (0.0 dB pre-insert and faders).
      - ``"preserve_mix"`` -> ``clip_gain_and_fader`` or ``trim_and_fader``.
      - ``"unity"`` -> ``clip_gain_unity`` or ``trim_unity``.
    """
    if gain_staging_mode == GAIN_STAGING_OFF:
        return GAIN_MODE_NONE
    preserve = (
        gain_staging_mode == GAIN_STAGING_PRESERVE_MIX
        if gain_staging_mode is not None
        else preserve_balance
    )
    method = normalize_track_gain_method(gain_mode, default=default_method)
    if method == TRACK_GAIN_METHOD_TRIM:
        return GAIN_MODE_TRIM_AND_FADER if preserve else GAIN_MODE_TRIM_UNITY
    return GAIN_MODE_CLIP_AND_FADER if preserve else GAIN_MODE_CLIP_UNITY


def signal_flow_attenuate_only(
    eff_mode: str = "",
    *,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> bool:
    """Return whether Signal Flow bus staging should preserve rough-mix balance (attenuate-only)."""
    if gain_staging_mode is not None:
        return gain_staging_mode == GAIN_STAGING_PRESERVE_MIX
    if not preserve_balance:
        return False
    return eff_mode not in (GAIN_MODE_CLIP_UNITY, GAIN_MODE_TRIM_UNITY, GAIN_MODE_NONE)


def planned_normalization_gains(session: SessionContext, track: TrackContext) -> tuple[float, float]:
    """Return ``(forward_gain_db, inverse_fader_db)`` planned for *track*."""
    gs_mode = session.effective_gain_staging_mode()
    if gs_mode == GAIN_STAGING_OFF:
        return 0.0, 0.0
    proc_id = "bimodal_normalize"
    source = next((t for t in session.tracks if t.filename == track.filename), track)
    enabled = bool(session.config.get(f"{proc_id}_enabled", True))
    skipped = proc_id in track.processor_skip or proc_id in source.processor_skip
    result = track.processor_results.get(proc_id) or source.processor_results.get(proc_id)
    preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    if result is not None:
        if enabled and not skipped and not result.error and result.classification not in INACTIVE_NORMALIZATION_CLASSIFICATIONS:
            gain = float(result.gain_db)
            fader = float(result.data.get("fader_offset", -gain)) if preserve else 0.0
            if math.isfinite(gain) and math.isfinite(fader):
                return gain + 0.0, fader + 0.0
        return 0.0, 0.0
    manual = track.manual_gain_db if track.manual_gain_db is not None else source.manual_gain_db
    if manual is not None and math.isfinite(float(manual)):
        gain_val = float(manual)
        return gain_val + 0.0, ((-gain_val if preserve else 0.0) + 0.0)
    return 0.0, 0.0


def resolve_track_staging(
    session: SessionContext,
    track: TrackContext,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    *,
    limits: HostGainLimits | None = None,
    default_method: str = TRACK_GAIN_METHOD_CLIP,
) -> TrackStagingPlan:
    """Resolve transfer media plus pre-insert (Clip Gain or Trim) and Track Fader staging.

    Guarantees normalization gain is never double-applied or cancelled pre-insert:
      - Un-normalized audio (including unity-gain repaired WAVs):
        * ``clip_gain_and_fader`` / ``clip_gain_unity``: Clip Gain ``+gain_db`` (+ optional inverse fader).
        * ``trim_and_fader`` / ``trim_unity``: Leaf Trim ``+gain_db`` (+ optional inverse fader).
        * ``none`` (Session Gain Staging: Off): ``0.0 dB`` pre-insert and ``0.0 dB`` fader.
      - Legacy gain-baked WAV (``"bimodal_normalize"`` in ``applied_processors``):
        * Clip Gain and Leaf Trim stay ``0.0 dB``; Track Fader carries ``prepared_fader_db``
          in Preserve Mix mode and ``0.0 dB`` in Unity / Off modes.
    """
    gs_mode = session.effective_gain_staging_mode()
    preserve_session = gs_mode == GAIN_STAGING_PRESERVE_MIX
    mode = resolve_effective_gain_mode(
        gain_mode,
        gain_staging_mode=gs_mode,
        default_method=default_method,
    )
    forward_gain, planned_fader = planned_normalization_gains(session, track)
    media = resolve_transfer_audio(session, track)
    proc_path = track.processed_filepath
    is_prepared = proc_path is not None and bool(proc_path) and (
        os.path.normcase(os.path.realpath(media.filepath))
        == os.path.normcase(os.path.realpath(proc_path))
    )
    # Unity-gain repaired/rerouted WAVs have prepared_fader_db == 0.0 and do not
    # carry "bimodal_normalize" in applied_processors; only gain-baked outputs
    # (or legacy fixtures with _use_processed=True and non-zero/unset prepared_fader_db)
    # suppress pre-insert gain.
    is_gain_baked = is_prepared and is_legacy_baked_prepared_track(session, track)
    baked = forward_gain if is_gain_baked else 0.0
    use_trim = mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    preserve_balance = preserve_session and mode in (
        GAIN_MODE_CLIP_AND_FADER,
        GAIN_MODE_TRIM_AND_FADER,
        GAIN_MODE_FADER_ONLY,
    )
    eff_prepared_fader = (media.fader_db + 0.0) if (preserve_balance and is_gain_baked) else 0.0
    if mode == GAIN_MODE_NONE:
        return TrackStagingPlan(media.filepath, baked_gain_db=baked, prepared_fader_db=eff_prepared_fader)
    pre_db = 0.0 if is_gain_baked else forward_gain
    eff_planned_fader = planned_fader
    if not is_gain_baked and limits is not None:
        clamped_pre = clamp_leaf_trim_gain(pre_db, limits) if use_trim else clamp_clip_gain(pre_db, limits)
        if abs(clamped_pre - pre_db) > 1e-9:
            eff_planned_fader = eff_planned_fader + (pre_db - clamped_pre)
            pre_db = clamped_pre
    fader_db = (eff_prepared_fader if is_gain_baked else (eff_planned_fader + 0.0)) if preserve_balance else 0.0
    return TrackStagingPlan(
        filepath=media.filepath,
        clip_gain_db=0.0 if use_trim else pre_db,
        trim_gain_db=pre_db if use_trim else 0.0,
        fader_db=fader_db,
        baked_gain_db=baked,
        prepared_fader_db=eff_prepared_fader,
    )
