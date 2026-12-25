"""Windowed peak-amplitude spectra for the offline waveform preview."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import os
import threading
import time
from typing import Any

import numpy as np

from .audio_utils import (
    DEFAULT_FREQ_SCALE as DEFAULT_FREQ_SCALE,
    FREQ_SCALE_LOG as FREQ_SCALE_LOG,
    FREQ_SCALE_MEL as FREQ_SCALE_MEL,
    VALID_FREQ_SCALES as VALID_FREQ_SCALES,
    validate_analysis_level,
)


_INTERIOR_CHUNK_FRAMES = 256
_MAX_CHUNK_FFT_SAMPLES = 2_097_152
_SCAN_CHUNK_ROWS = 4096
_PARALLEL_BAND_MIN_SAMPLES = 131_072
_POLY_CANDIDATE_DEGREE = 6
_POLY_REL_THRESHOLD = 0.15
_INNOVATION_CANDIDATE_THRESHOLD = 0.10
_EXACT_INNOVATION_THRESHOLD = 0.03
_BIAS_REF_TOLERANCE = 0.016
_BIAS_FLAT_TOLERANCE = 0.0055


def _interior_chunk_size(n_fft: int) -> int:
    """Cap batched STFT / local-bias chunk frames to a bounded working set."""
    return max(1, min(_INTERIOR_CHUNK_FRAMES, _MAX_CHUNK_FFT_SAMPLES // max(1, n_fft)))


def hz_to_mel(frequency):
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def hz_to_log(frequency):
    return np.log2(np.maximum(np.asarray(frequency, dtype=np.float64), 1e-6))


def log_to_hz(log_val):
    return np.power(2.0, np.asarray(log_val, dtype=np.float64))


def _edge_frequency(samples):
    """Angular frequency of a coherent real oscillator, in radians per sample."""
    crossings = np.count_nonzero(np.diff(np.signbit(samples)))
    lag = max(1, (len(samples) - 1) // max(3, crossings + 2))
    middle = samples[lag:-lag]
    curvature = 2 * middle - samples[:-2 * lag] - samples[2 * lag:]
    denominator = middle @ middle
    coefficient = (curvature @ middle) / denominator if denominator else 0.
    # 2y(t)-y(t-L)-y(t+L) = 4 sin²(omega L/2) y(t). Zero crossings
    # keep L below half a period. A long lag reduces quantization bias.
    if not 1e-14 < coefficient <= 4.:
        return None
    # A stationary line satisfies this recurrence throughout the interval.
    # Reject a poor initial model before iterating on ordinary program audio.
    innovation = curvature - coefficient * middle
    if np.var(innovation) > .025 * np.mean(samples ** 2):
        return None
    return 2 * np.arcsin(.5 * np.sqrt(coefficient)) / lag


def _pcm_step(channel):
    """Measure integer sample spacing, including after a floating-point gain."""
    distributed = channel[np.linspace(0, len(channel) - 1, min(len(channel), 513), dtype=int)]
    # Adjacent samples help reveal a single code step in short, quiet material.
    observations = np.r_[distributed, channel[len(channel) // 2:len(channel) // 2 + 256]]
    peak = np.max(np.abs(observations))
    if not peak or np.all(np.abs(observations) == abs(observations[0])):
        return 0.
    if peak <= 1.:
        for bits in (7, 15, 23):
            codes = np.ldexp(observations, bits)
            if np.array_equal(codes, np.rint(codes)):
                return 2. ** -bits
    values = np.unique(np.abs(observations / peak))
    if len(values) < 8:
        return 0.
    spacing = min(np.diff(values))
    # The smallest observed difference can span several actual codes. Accept
    # a candidate only when every observed value fits the same lattice.
    for divisor in range(1, 9):
        step = spacing / divisor
        if step < 2. ** -24:
            break
        codes = values / step
        if np.max(np.abs(codes - np.rint(codes))) <= 1e-5:
            return step * peak
    return 0.


def source_sample_steps(audio, subtype=None):
    """Per-channel rounding steps inherited by a floating-point repair render.

    A linear PCM header gives the exact digital step. For floating-point or
    in-memory originals, recognize an existing sample grid when available.
    The spectrum still measures frequency, phase and level on the selected audio.
    """
    data = np.asarray(audio)
    count = 1 if data.ndim == 1 else data.shape[1]
    bits = {"PCM_U8": 8, "PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}.get(subtype)
    if bits is not None:
        return (2. ** (1 - bits),) * count
    if not data.size:
        return (0.,) * count
    return tuple(_pcm_step(channel) for channel in data.reshape(len(data), count).T)


class _EndpointBand:
    """A decimated baseband measurement at DC or Nyquist, with a known FIR support."""

    def __init__(self, channel, width, high):
        from scipy import signal

        self.channel = channel
        self.high = high
        self.width = width
        self.step = max(1, min(width, len(channel)) // 64)
        self.radius = 8 * self.step
        # Keep the first several native FFT bins flat. The strong stopband
        # rejects unrelated program audio before the endpoint is decimated.
        self.taps = signal.firwin(2 * self.radius + 1, .55 / self.step,
                                  window=("kaiser", 14.))
        kernel = self.taps.copy()
        if high:
            kernel[1::2] *= -1
        filtered = signal.upfirdn(kernel, channel, down=self.step)
        self.samples = filtered[8:8 + (len(channel) + self.step - 1) // self.step]
        if high and self.step % 2:
            self.samples[1::2] *= -1

    def observations(self, start, stop, max_count=None):
        # Use only FIR observations supported wholly by the requested samples.
        # An edit outside this window cannot supply evidence inside it.
        lo = (start + self.radius + self.step - 1) // self.step
        hi = max(lo, (stop - 1 - self.radius) // self.step + 1)
        count = hi - lo
        step = max(1, count // max_count) if max_count else 1
        return self.samples[lo:hi:step], lo * self.step, step * self.step

    def response(self, omega):
        phase = omega * (np.arange(len(self.taps)) - self.radius)
        return np.einsum("i,i->", self.taps, np.cos(phase))

    def local_bias(self, frame, start):
        # Use the whole local support: the FIR observations lose one radius
        # on each side, widening their taper enough to admit a resolved line.
        level = _bias_level(frame, alternating=self.high)
        return -level if self.high and start % 2 else level


@dataclass
class _EdgeLine:
    """A fitted line whose actual band-limited samples agree with the current window."""

    start: int
    end: int
    origin: float
    omega: float
    a: float
    b: float
    dc: float
    band: _EndpointBand
    response: float
    residual_limit: float
    rms_limit: float

    def local_components(self, frame, start):
        """Return the real line and its quadrature as a single complex signal."""
        samples, first, step = self.band.observations(start, start + len(frame))
        if len(samples) < 6:
            return None
        phase = self.omega * (np.arange(len(samples)) * step + (first - self.origin))
        expected = self.response * (self.a * np.cos(phase) + self.b * np.sin(phase))
        residual = samples - expected - self.dc
        # Never supply a remote quadrature peak to a locally empty band.
        if (np.max(np.abs(samples)) < .1 * np.max(np.abs(expected)) or
                np.max(np.abs(residual)) > self.residual_limit or
                np.einsum("i,i->", residual, residual) > len(residual) * self.rms_limit ** 2):
            return None
        phase = self.omega * (np.arange(len(frame)) + (start - self.origin))
        cs, sn = np.cos(phase), np.sin(phase)
        real = self.a * cs + self.b * sn
        quadrature = self.a * sn - self.b * cs
        if self.band.high:
            real[1 - start % 2::2] *= -1
            quadrature[start % 2::2] *= -1
        return real + 1j * quadrature


@lru_cache(maxsize=32)
def _bias_weights(count, alternating):
    """Unit response at DC or Nyquist, evaluated at the observation rate."""
    from scipy import signal

    taper = signal.windows.blackmanharris(count)
    taper /= taper.sum()
    if alternating:
        taper[1::2] *= -1
    return taper


def _bias_level(samples, *, alternating=False):
    # Decimating a block average here folds unrelated program into the
    # endpoint. Project every sample onto the tapered DC or alternating basis.
    return np.einsum("i,i->", samples, _bias_weights(len(samples), alternating))


def _consistent_bias(samples, level):
    # A 0.5% amplitude difference is about 0.043 dB: only a small part
    # of the display's 0.3 dB calibration allowance. Independent means test
    # the endpoint itself without requiring all other frequencies to be quiet.
    if len(samples) < 12 or level == 0.:
        return False
    half = len(samples) // 2
    return all(abs(_bias_level(part) - level) <= .005 * abs(level)
               for part in (samples[:half], samples[half:]))


def _context_starts(start, stop, span, length):
    origins = ((start + stop - span) // 2, start, stop - span)
    return dict.fromkeys(max(0, min(length - span, lo)) for lo in origins)


@dataclass
class _EndpointBias:
    start: int
    end: int
    level: float
    band: _EndpointBand

    def local_components(self, frame, start):
        local = self.band.local_bias(frame, start)
        # One short window is noisier than the supporting interval. Require
        # its measured level within 0.13 dB and leave the rest in the real FFT.
        if abs(local - self.level) > .015 * abs(self.level):
            return None
        # Report the signed endpoint present in this window. Its DC or
        # alternating component has no separate negative-frequency image.
        real = np.full(len(frame), local)
        if self.band.high:
            real[1 - start % 2::2] *= -1
        return real


def _stationary_bias(band, start, stop, limit):
    frame = band.channel[start:stop]
    samples, _, _ = band.observations(start, stop)
    level = band.local_bias(frame, start)
    if level == 0.:
        return None, None
    # Prefer evidence on both sides, then allow a steady section next to an
    # edit. Never import its amplitude into a window that fails the local test.
    n = stop - start
    span = min(2 * n, limit)
    # Start with neighboring evidence. A stationary endpoint must survive
    # the improved resolution here before testing much longer intervals.
    while span > n:
        agrees = False
        for lo in _context_starts(start, stop, span, len(band.channel)):
            context, _, _ = band.observations(lo, lo + span)
            reference = _bias_level(context)
            if abs(level - reference) > .015 * abs(reference):
                continue
            agrees = True
            if all(_consistent_bias(part, reference) for part in np.array_split(context, 2)):
                bias = _EndpointBias(lo, lo + span, reference, band)
                return bias.local_components(frame, start), bias
        if not agrees or span == limit:
            break
        span = min(span * 2, limit)
    # An isolated section can be shorter than two windows. Its samples must
    # themselves be flat to the same tolerance before it qualifies locally.
    if np.max(np.abs(samples - level)) <= .005 * abs(level):
        bias = _EndpointBias(start, stop, level, band)
        return bias.local_components(frame, start), bias
    return None, None


def _measure_edge_line(band, start, stop, quantum):
    """Resolve a coherent oscillator's swing and complex phase in the selected band."""
    samples, first, step = band.observations(start, stop, max_count=192)
    if len(samples) < 8:
        return None
    scale = np.max(np.abs(samples))
    if scale <= 1e-15:
        return None
    y = samples / scale
    angular = _edge_frequency(y)
    if angular is None:
        return None
    angle = angular * (len(y) - 1)
    # Select precision against the measured band. In a filter stopband a
    # coherent floating-point residual can be far below one input PCM code.
    tolerance = min(quantum, .04 * scale) / scale
    required_angle = np.pi if tolerance > .005 else np.pi / 2
    if angle < required_angle:
        return None
    t = np.linspace(-.5, .5, len(y))
    for _ in range(5):
        cs, sn = np.cos(angle * t), np.sin(angle * t)
        basis = np.column_stack((cs, sn, np.ones(len(y))))
        a, b, dc = np.linalg.lstsq(basis, y, rcond=None)[0]
        residual = y - (a * cs + b * sn + dc)
        derivative = (b * cs - a * sn) * t
        delta = np.linalg.lstsq(np.column_stack((basis, derivative)), residual, rcond=None)[0][-1]
        if abs(delta) < 1e-9:
            break
        if abs(delta) > angle / 3:
            return None
        angle += delta
    else:
        return None
    amplitude = np.hypot(a, b)
    omega = angle / ((len(y) - 1) * step)
    if (angle < required_angle or amplitude > 1.45 or amplitude < .1 or
            omega * band.width > 8 * np.pi):
        return None
    rms_error = np.sqrt(np.mean(residual ** 2))
    peak_error = np.max(np.abs(residual))
    if (abs(dc) > tolerance + .001 * amplitude or rms_error > .75 * tolerance + .0005 * amplitude or
            peak_error > 2 * tolerance + .002 * amplitude):
        # For a noisier fit, independently verify its amplitude and phase in
        # both halves of a complete oscillation. A fade alone cannot satisfy it.
        if (angle < 2 * np.pi or rms_error > .012 * amplitude or
                peak_error > 6 * rms_error or abs(dc) > 4 * rms_error):
            return None
        for part in (slice(None, len(y) // 2), slice(len(y) // 2, None)):
            aa, bb, _ = np.linalg.lstsq(basis[part], y[part], rcond=None)[0]
            if np.hypot(aa - a, bb - b) > .02 * amplitude:
                return None
    # Reference and local validation use the same band and FIR response.
    # Neither comparisons against raw noise peaks nor a source code step
    # larger than the entire residual determines the displayed level.
    rms_limit = scale * max(1.5 * tolerance, .0001 * amplitude, 3 * rms_error)
    peak_limit = scale * max(2.5 * tolerance, .0005 * amplitude, 8 * rms_error)
    response = band.response(omega)
    origin = first + (len(y) - 1) * step / 2
    return _EdgeLine(start, stop, origin, omega, a * scale / response, b * scale / response,
                     dc * scale, band, response, peak_limit, rms_limit)


@lru_cache(maxsize=32)
def _poly_candidate_basis(count: int) -> np.ndarray:
    """Orthonormal degree-6 polynomial basis for slow-sinusoid pre-screening."""
    u = np.linspace(-1.0, 1.0, count)
    basis, _ = np.linalg.qr(np.vander(u, _POLY_CANDIDATE_DEGREE + 1))
    basis.setflags(write=False)
    return basis


def _classify_exact_rows(matrix: np.ndarray) -> np.ndarray:
    """Vectorized _edge_frequency + minimum-angle gate for exact full windows."""
    n_rows, cols = matrix.shape
    peak = np.max(np.abs(matrix), axis=1)
    valid = peak > 1e-15
    out = np.zeros(n_rows, dtype=bool)
    if not np.any(valid):
        return out
    valid_idx = np.flatnonzero(valid)
    ym = matrix[valid_idx] / peak[valid_idx, None]
    crossings = np.count_nonzero(np.diff(np.signbit(ym), axis=1), axis=1)
    lags = np.maximum(1, (cols - 1) // np.maximum(3, crossings + 2))
    for lag in np.unique(lags):
        mask = lags == lag
        rows = valid_idx[mask]
        yf = ym[mask]
        mid = yf[:, lag:-lag]
        curv = 2.0 * mid - yf[:, :-2 * lag] - yf[:, 2 * lag:]
        denom = np.einsum("ij,ij->i", mid, mid)
        coeff = np.where(
            denom > 0.0,
            np.einsum("ij,ij->i", curv, mid) / np.where(denom > 0.0, denom, 1.0),
            0.0,
        )
        ok_c = (coeff > 1e-14) & (coeff <= 4.0)
        innov = curv - coeff[:, None] * mid
        ok_var = np.var(innov, axis=1) <= _EXACT_INNOVATION_THRESHOLD * np.mean(yf * yf, axis=1)
        safe_c = np.clip(coeff, 0.0, 4.0)
        angle = (2.0 * np.arcsin(0.5 * np.sqrt(safe_c)) / lag) * (cols - 1)
        out[rows] = ok_c & ok_var & (angle >= 0.45 * np.pi)
    return out


def _classify_candidate_rows(matrix: np.ndarray, quantum: float) -> np.ndarray:
    """Vectorized necessary-condition filter for strict-subset half-windows."""
    n_rows, cols = matrix.shape
    peak = np.max(np.abs(matrix), axis=1)
    valid = peak > 1e-15
    out = np.zeros(n_rows, dtype=bool)
    if not np.any(valid):
        return out
    valid_idx = np.flatnonzero(valid)
    yp = peak[valid_idx]
    ym = matrix[valid_idx] / yp[:, None]
    crossings = np.count_nonzero(np.diff(np.signbit(ym), axis=1), axis=1)
    slow_sub = crossings <= 2
    if np.any(slow_sub):
        ys = ym[slow_sub]
        q_basis = _poly_candidate_basis(cols)
        diff = ys - (ys @ q_basis) @ q_basis.T
        rms_r = np.sqrt(np.mean(diff * diff, axis=1))
        rms_y = np.sqrt(np.mean(ys * ys, axis=1))
        out[valid_idx[slow_sub]] = (
            (rms_r <= _POLY_REL_THRESHOLD * rms_y)
            | (rms_r <= 0.5 * (quantum / yp[slow_sub]))
        )
    fast_sub = ~slow_sub
    if np.any(fast_sub):
        fast_local = np.flatnonzero(fast_sub)
        lags = np.maximum(1, (cols - 1) // np.maximum(3, crossings[fast_local] + 2))
        for lag in np.unique(lags):
            sel = fast_local[lags == lag]
            rows = valid_idx[sel]
            yf = ym[sel]
            mid = yf[:, lag:-lag]
            curv = 2.0 * mid - yf[:, :-2 * lag] - yf[:, 2 * lag:]
            denom = np.einsum("ij,ij->i", mid, mid)
            coeff = np.where(
                denom > 0.0,
                np.einsum("ij,ij->i", curv, mid) / np.where(denom > 0.0, denom, 1.0),
                0.0,
            )
            innov = curv - coeff[:, None] * mid
            out[rows] = (
                (coeff > 1e-14)
                & (coeff <= 4.0)
                & (np.var(innov, axis=1) <= _INNOVATION_CANDIDATE_THRESHOLD * np.mean(yf * yf, axis=1))
            )
    return out


def _classify_obs_windows(
    band: _EndpointBand,
    starts: np.ndarray,
    span: int,
    max_count: int | None,
    classifier: Any,
    cancelled: Any,
) -> np.ndarray | None:
    """Group *starts* by exact observation count and classify in bounded chunks."""
    step, rad = band.step, band.radius
    lo_d = (starts + rad + step - 1) // step
    hi_d = np.maximum(lo_d, (starts + span - 1 - rad) // step + 1)
    counts = hi_d - lo_d
    if int(counts.min()) < 8:
        return None
    out = np.zeros(len(starts), dtype=bool)
    for count_val in np.unique(counts):
        count = int(count_val)
        dec_stride = max(1, count // max_count) if max_count else 1
        cols = (count + dec_stride - 1) // dec_stride
        col_offsets = np.arange(cols, dtype=np.int64) * dec_stride
        group = np.flatnonzero(counts == count)
        for c0 in range(0, len(group), _SCAN_CHUNK_ROWS):
            if cancelled is not None and cancelled():
                raise CancelledError()
            idx = group[c0:c0 + _SCAN_CHUNK_ROWS]
            mat = band.samples[lo_d[idx, None] + col_offsets[None, :]]
            out[idx] = classifier(mat)
    return out


def _vectorized_edge_candidates(
    band: _EndpointBand, span: int, quantum: float, cancelled: Any
) -> tuple[np.ndarray, int] | None:
    """Pre-screen aligned strict-subset windows [k*g, k*g + h] contained in every [lo, lo + span]."""
    if span < 4 * band.step:
        return None
    g = span // 4
    h = span // 2
    n_grid = (len(band.channel) - h) // g + 1
    if n_grid <= 0:
        return None
    starts = np.arange(n_grid, dtype=np.int64) * g
    mask = _classify_obs_windows(
        band, starts, h, 192, lambda m: _classify_candidate_rows(m, quantum), cancelled
    )
    return None if mask is None else (mask, g)


def _vectorized_full_grid_candidates(
    band: _EndpointBand, span: int, g: int, cancelled: Any
) -> tuple[np.ndarray, int] | None:
    """Pre-screen exact aligned full windows [k*g, k*g + span] when lo aligns to g."""
    n_grid = (len(band.channel) - span) // g + 1
    if n_grid <= 0:
        return None
    starts = np.arange(n_grid, dtype=np.int64) * g
    mask = _classify_obs_windows(band, starts, span, 192, _classify_exact_rows, cancelled)
    return None if mask is None else (mask, g)


def _screen_interior_span_n(
    band: _EndpointBand,
    starts: np.ndarray,
    width: int,
    local_biases: np.ndarray | None,
    cancelled: Any,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Pre-screen span=width edge lines and isolated-flatness in bounded chunks."""
    if len(starts) == 0:
        return None, None
    step, rad = band.step, band.radius
    lo_d = (starts + rad + step - 1) // step
    hi_d = np.maximum(lo_d, (starts + width - 1 - rad) // step + 1)
    counts = hi_d - lo_d
    if int(counts.min()) < 6:
        return None, None
    edge_ok = np.zeros(len(starts), dtype=bool)
    flat_ok: np.ndarray | None = (
        np.zeros(len(starts), dtype=bool) if local_biases is not None else None
    )
    for count_val in np.unique(counts):
        count = int(count_val)
        dec_stride = max(1, count // 192)
        cols = (count + dec_stride - 1) // dec_stride
        col_offsets = np.arange(cols, dtype=np.int64) * dec_stride
        if dec_stride != 1:
            flat_ok = None
        group = np.flatnonzero(counts == count)
        for c0 in range(0, len(group), _SCAN_CHUNK_ROWS):
            if cancelled is not None and cancelled():
                raise CancelledError()
            idx = group[c0:c0 + _SCAN_CHUNK_ROWS]
            mat = band.samples[lo_d[idx, None] + col_offsets[None, :]]
            if count >= 8:
                edge_ok[idx] = _classify_exact_rows(mat)
            if flat_ok is not None and local_biases is not None:
                lb = local_biases[idx]
                flat_ok[idx] = (
                    np.max(np.abs(mat - lb[:, None]), axis=1) <= _BIAS_FLAT_TOLERANCE * np.abs(lb)
                )
    return edge_ok, flat_ok


def _compute_interior_local_biases(
    frames_view: np.ndarray, starts: np.ndarray, width: int, high: bool, cancelled: Any
) -> np.ndarray:
    """Batch-compute local DC/Nyquist bias for all interior full-width frames."""
    weights = _bias_weights(width, high)
    n_frames = len(starts)
    biases = np.empty(n_frames, dtype=np.float64)
    chunk_frames = _interior_chunk_size(4 * width)
    for i0 in range(0, n_frames, chunk_frames):
        if cancelled is not None and cancelled():
            raise CancelledError()
        i1 = min(n_frames, i0 + chunk_frames)
        biases[i0:i1] = frames_view[i0:i1] @ weights
    if high:
        biases[(starts & 1) == 1] *= -1.0
    return biases


def _compute_bias_context_refs(
    band: _EndpointBand, uniq_los: np.ndarray, span_2: int, cancelled: Any
) -> np.ndarray:
    """Compute exact _bias_level(context) for unique span=min(2*width, limit) starts."""
    step, rad = band.step, band.radius
    lo_d = (uniq_los + rad + step - 1) // step
    hi_d = np.maximum(lo_d, (uniq_los + span_2 - 1 - rad) // step + 1)
    counts = hi_d - lo_d
    refs = np.zeros(len(uniq_los), dtype=np.float64)
    for count_val in np.unique(counts):
        count = int(count_val)
        if count <= 0:
            continue
        weights = _bias_weights(count, False)
        col_offsets = np.arange(count, dtype=np.int64)
        group = np.flatnonzero(counts == count)
        for c0 in range(0, len(group), _SCAN_CHUNK_ROWS):
            if cancelled is not None and cancelled():
                raise CancelledError()
            idx = group[c0:c0 + _SCAN_CHUNK_ROWS]
            mat = band.samples[lo_d[idx, None] + col_offsets[None, :]]
            refs[idx] = mat @ weights
    return refs


def _compute_bias_active_mask(
    band: _EndpointBand,
    starts: np.ndarray,
    local_biases: np.ndarray | None,
    flat_mask: np.ndarray | None,
    spec: _ScanCacheSpec,
    limit: int,
) -> np.ndarray | None:
    """Vectorized exact first-iteration necessary gate for _stationary_bias."""
    n_int = len(starts)
    if local_biases is None or flat_mask is None or n_int == 0:
        return None
    nonzero = local_biases != 0.0
    span_2 = min(2 * spec.width, limit)
    if span_2 <= spec.width:
        return nonzero & flat_mask
    max_lo = max(0, len(band.channel) - span_2)
    lo0 = np.clip(starts + (spec.width - span_2) // 2, 0, max_lo)
    lo1 = np.clip(starts, 0, max_lo)
    lo2 = np.clip(starts + spec.width - span_2, 0, max_lo)
    uniq_los, inv = np.unique(np.concatenate((lo0, lo1, lo2)), return_inverse=True)
    refs = _compute_bias_context_refs(band, uniq_los, span_2, spec.cancelled)
    ref0 = refs[inv[:n_int]]
    ref1 = refs[inv[n_int:2 * n_int]]
    ref2 = refs[inv[2 * n_int:]]
    agrees = (
        (np.abs(local_biases - ref0) <= _BIAS_REF_TOLERANCE * np.abs(ref0))
        | (np.abs(local_biases - ref1) <= _BIAS_REF_TOLERANCE * np.abs(ref1))
        | (np.abs(local_biases - ref2) <= _BIAS_REF_TOLERANCE * np.abs(ref2))
    )
    return nonzero & (agrees | flat_mask)


def _compute_edge_active_frames(
    starts: np.ndarray,
    n_ch: int,
    width: int,
    interior_span_n: np.ndarray | None,
    exact_masks: dict[int, tuple[np.ndarray, int]],
    subset_masks: dict[int, tuple[np.ndarray, int]],
) -> np.ndarray:
    """Return bool mask of interior frames that could possibly match any sinusoidal edge line."""
    n_int = len(starts)
    if n_int == 0:
        return np.zeros(0, dtype=bool)
    if interior_span_n is None:
        return np.ones(n_int, dtype=bool)
    active = interior_span_n.copy()
    for span, (mask, g) in exact_masks.items():
        max_lo = max(0, n_ch - span)
        for lo_raw in (starts + (width - span) // 2, starts, starts + width - span):
            lo = np.clip(lo_raw, 0, max_lo)
            aligned = (lo % g) == 0
            k = lo // g
            in_bounds = aligned & (k < len(mask))
            hit = np.ones(n_int, dtype=bool)
            hit[in_bounds] = mask[k[in_bounds]]
            active |= hit
    for span, (mask, g) in subset_masks.items():
        max_lo = max(0, n_ch - span)
        for lo_raw in (starts + (width - span) // 2, starts, starts + width - span):
            lo = np.clip(lo_raw, 0, max_lo)
            k = (lo + g - 1) // g
            in_bounds = k < len(mask)
            hit = np.ones(n_int, dtype=bool)
            hit[in_bounds] = mask[k[in_bounds]]
            active |= hit
    return active


@dataclass(frozen=True, slots=True)
class _EndpointScanCache:
    """Pre-screened candidate masks and interior local biases for one _EndpointBand."""

    width: int
    exact_masks: dict[int, tuple[np.ndarray, int]]
    subset_masks: dict[int, tuple[np.ndarray, int]]
    interior_span_n: np.ndarray | None
    edge_active: np.ndarray | None
    bias_active: np.ndarray | None
    active_frames: np.ndarray | None
    measured: dict[tuple[int, int], _EdgeLine | None]

    def may_have_any_edge_line(self, interior_idx: int) -> bool:
        if self.edge_active is None or interior_idx < 0:
            return True
        return bool(self.edge_active[interior_idx])

    def may_have_edge_line(self, span: int, lo: int, interior_idx: int) -> bool:
        if span == self.width and interior_idx >= 0 and self.interior_span_n is not None:
            return bool(self.interior_span_n[interior_idx])
        exact = self.exact_masks.get(span)
        if exact is not None:
            mask, g = exact
            if lo % g == 0:
                k = lo // g
                return True if k >= len(mask) else bool(mask[k])
            return True
        entry = self.subset_masks.get(span)
        if entry is None:
            return True
        mask, g = entry
        k = (lo + g - 1) // g
        return True if k >= len(mask) else bool(mask[k])

    def may_have_stationary_bias(self, interior_idx: int) -> bool:
        if self.bias_active is None or interior_idx < 0:
            return True
        return bool(self.bias_active[interior_idx])

    def measure_edge_line(self, band: _EndpointBand, lo: int, span: int, quantum: float) -> _EdgeLine | None:
        key = (lo, span)
        if key in self.measured:
            return self.measured[key]
        line = _measure_edge_line(band, lo, lo + span, quantum)
        self.measured[key] = line
        return line


def _build_dyadic_span_masks(
    band: _EndpointBand, spec: _ScanCacheSpec, limit: int
) -> tuple[dict[int, tuple[np.ndarray, int]], dict[int, tuple[np.ndarray, int]], bool]:
    """Pre-screen every dyadic span > spec.width visited by _endpoint_model."""
    n_ch = len(band.channel)
    exact_masks: dict[int, tuple[np.ndarray, int]] = {}
    subset_masks: dict[int, tuple[np.ndarray, int]] = {}
    has_unscreened = False
    span = min(spec.width * 2, limit)
    exact_g = max(1, spec.width // 2)
    while span > spec.width:
        if spec.cancelled is not None and spec.cancelled():
            raise CancelledError()
        if (span in (spec.width * 2, spec.width * 4) and spec.hop == exact_g) or span == n_ch:
            entry = _vectorized_full_grid_candidates(band, span, exact_g, spec.cancelled)
            if entry is not None:
                exact_masks[span] = entry
            else:
                has_unscreened = True
        else:
            entry = _vectorized_edge_candidates(band, span, spec.quantum, spec.cancelled)
            if entry is not None:
                subset_masks[span] = entry
            else:
                has_unscreened = True
        if span == limit:
            break
        span = min(span * 2, limit)
    return exact_masks, subset_masks, has_unscreened


def _build_endpoint_scan_cache(
    band: _EndpointBand,
    frames_view: np.ndarray | None,
    starts: np.ndarray,
    spec: _ScanCacheSpec,
) -> _EndpointScanCache:
    """Build all dyadic candidate masks and interior local biases for *band*."""
    n_ch = len(band.channel)
    limit = min(n_ch, max(spec.width * 4, int(spec.rate * 8)))
    exact_masks, subset_masks, has_unscreened_span = _build_dyadic_span_masks(band, spec, limit)
    local_biases = (
        _compute_interior_local_biases(frames_view, starts, spec.width, band.high, spec.cancelled)
        if frames_view is not None and len(starts) > 0
        else None
    )
    interior_n, flat_mask = _screen_interior_span_n(
        band, starts, spec.width, local_biases, spec.cancelled
    )
    if interior_n is None:
        has_unscreened_span = True
    bias_active = (
        _compute_bias_active_mask(band, starts, local_biases, flat_mask, spec, limit)
        if len(starts) > 0
        else None
    )
    edge_active = (
        _compute_edge_active_frames(starts, n_ch, spec.width, interior_n, exact_masks, subset_masks)
        if len(starts) > 0 and not has_unscreened_span
        else None
    )
    active_frames = (
        (edge_active | bias_active) if (edge_active is not None and bias_active is not None) else None
    )
    return _EndpointScanCache(
        width=spec.width,
        exact_masks=exact_masks,
        subset_masks=subset_masks,
        interior_span_n=interior_n,
        edge_active=edge_active,
        bias_active=bias_active,
        active_frames=active_frames,
        measured={},
    )


@dataclass(frozen=True, slots=True)
class _ScanCacheSpec:
    width: int
    hop: int
    rate: float
    quantum: float
    cancelled: Any


def _endpoint_model(
    band,
    start,
    stop,
    rate,
    quantum,
    previous,
    *,
    scan_cache: _EndpointScanCache | None = None,
    interior_idx: int = -1,
):
    frame = band.channel[start:stop]
    n = len(frame)
    if previous is not None and previous.start <= start and stop <= previous.end:
        components = previous.local_components(frame, start)
        if components is not None:
            return components, previous
    samples, _, _ = band.observations(start, stop)
    if len(samples) < 6:
        # Even a very short exact DC or Nyquist record has a known peak.
        values = frame
        if band.high:
            values = frame.copy()
            values[1 - start % 2::2] *= -1
        if np.all(values == values[0]):
            return frame, None
        return None, None
    peak = np.max(np.abs(samples))
    if peak < 1e-15:
        return None, None
    x = samples / peak
    # Only positive/negative lobes overlapping at a real-spectrum endpoint
    # need a quadrature estimate. Resolved frequencies use the ordinary STFT.
    span = n
    limit = min(len(band.channel), max(n * 4, int(rate * 8)))
    if (
        (scan_cache is not None and not scan_cache.may_have_any_edge_line(interior_idx))
        or np.mean(np.diff(x) ** 2) > np.mean(x ** 2) * (8 * np.pi / len(x)) ** 2 + .01
    ):
        if scan_cache is not None and not scan_cache.may_have_stationary_bias(interior_idx):
            return None, None
        return _stationary_bias(band, start, stop, limit)
    while True:
        for lo in _context_starts(start, stop, span, len(band.channel)):
            if scan_cache is not None and not scan_cache.may_have_edge_line(span, lo, interior_idx):
                continue
            line = (
                scan_cache.measure_edge_line(band, lo, span, quantum)
                if scan_cache is not None
                else _measure_edge_line(band, lo, lo + span, quantum)
            )
            if line is not None:
                components = line.local_components(frame, start)
                if components is not None:
                    return components, line
        if span == limit:
            if scan_cache is not None and not scan_cache.may_have_stationary_bias(interior_idx):
                return None, None
            return _stationary_bias(band, start, stop, limit)
        span = min(span * 2, limit)


@dataclass(frozen=True, slots=True)
class _WindowAmplitudeSpec:
    start: int
    stop: int
    rate: float
    weights: np.ndarray
    n_fft: int
    cutoffs: list[np.ndarray]
    quantum: float
    bands: list[_EndpointBand]
    previous: list[Any]


def _window_amplitudes(channel: np.ndarray, spec: _WindowAmplitudeSpec):
    from scipy import fft

    start, stop = spec.start, spec.stop
    rate, weights, n_fft, cutoffs = spec.rate, spec.weights, spec.n_fft, spec.cutoffs
    quantum, bands, previous = spec.quantum, spec.bands, spec.previous
    residual = channel[start:stop]
    if len(residual) == 1:
        level = abs(residual[0] * weights[0])
        return np.full(n_fft // 2 + 1, level), [level] * len(cutoffs)
    lines = []
    for i, band in enumerate(bands):
        carrier, previous[i] = _endpoint_model(band, start, stop, rate, quantum, previous[i])
        if carrier is not None:
            residual = residual - carrier.real
            lines.append(carrier)
    # Preserve everything other than the fitted lines in the ordinary, real
    # local STFT. Hold the strongest actual component in each frequency cell.
    weighted = residual * weights
    amplitudes = np.abs(fft.rfft(weighted, n=n_fft))
    amplitudes[1:-1] *= 2
    edge_levels = [2 * abs(np.einsum("i,i->", kernel[:len(weights)], weighted)) for kernel in cutoffs]
    for line in lines:
        weighted_line = line * weights
        carrier = fft.fft(weighted_line, n=n_fft)[:len(amplitudes)]
        np.maximum(amplitudes, np.abs(carrier), out=amplitudes)
        for i, kernel in enumerate(cutoffs):
            edge_levels[i] = max(edge_levels[i], abs(np.einsum("i,i->", kernel[:len(weights)], weighted_line)))
    return amplitudes, edge_levels


@dataclass(frozen=True, slots=True)
class _SpecGrid:
    centers: np.ndarray
    ncols: int
    column: np.ndarray
    times: np.ndarray
    n_fft: int
    first: int
    last: int
    lower_count: int
    cutoffs: list[np.ndarray]
    cutoff_matrix: np.ndarray | None
    edges: np.ndarray
    empty_rows: np.ndarray
    nearest_empty: np.ndarray


def _build_spectrogram_grid(frames, rate, width, hop, frequencies, max_columns) -> _SpecGrid:
    centers = np.arange(0, frames, hop)
    if centers[-1] != frames - 1:
        centers = np.append(centers, frames - 1)
    if len(centers) <= max_columns:
        ncols = len(centers)
        column = np.arange(ncols)
        times = centers / rate
    else:
        ncols = min(max_columns, max(1, frames // hop))
        column = centers * ncols // frames
        times = (np.arange(ncols) + 0.5) * (frames / (ncols * rate))

    n_fft = 4 * width
    limits = frequencies[[0, -1]] * n_fft / rate
    nearest = np.rint(limits)
    off_grid = np.abs(limits - nearest) > 8 * np.spacing(np.maximum(1.0, limits))
    lower, upper = np.where(off_grid, limits, nearest)
    first, last = int(np.ceil(lower)), int(np.floor(upper))
    extra_bins = limits[off_grid]
    lower_count = int(off_grid[0])
    sample_bins = np.concatenate((
        extra_bins[:lower_count], np.arange(first, last + 1), extra_bins[lower_count:]
    ))
    cutoffs = [np.exp(-2j * np.pi * pos * np.arange(width) / n_fft) for pos in extra_bins]
    cutoff_matrix = np.column_stack(cutoffs) if cutoffs else None
    row_bins = frequencies * n_fft / rate
    midpoints = (row_bins[:-1] + row_bins[1:]) / 2
    edges = np.r_[0, np.searchsorted(sample_bins, midpoints), len(sample_bins)]
    empty_rows = np.flatnonzero(np.diff(edges) == 0)
    right = np.clip(edges[empty_rows], 1, len(sample_bins) - 1)
    nearest_empty = np.where(
        row_bins[empty_rows] * 2 <= sample_bins[right - 1] + sample_bins[right],
        right - 1,
        right,
    )
    return _SpecGrid(
        centers, ncols, column, times, n_fft, first, last,
        lower_count, cutoffs, cutoff_matrix, edges, empty_rows, nearest_empty,
    )


def _build_endpoint_bands(channels, rate, width, frequencies, cancelled):
    orientations = []
    if frequencies[0] < 4 * rate / width:
        orientations.append(False)
    if frequencies[-1] > rate / 2 - 4 * rate / width:
        orientations.append(True)
    if not orientations:
        return orientations, [[] for _ in channels]
    tasks = [(ch_idx, high) for ch_idx in range(len(channels)) for high in orientations]
    if len(tasks) >= 2 and len(channels[0]) >= _PARALLEL_BAND_MIN_SAMPLES:
        def _make(task: tuple[int, bool]) -> _EndpointBand:
            if cancelled is not None and cancelled():
                raise CancelledError()
            return _EndpointBand(channels[task[0]], width, task[1])

        with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
            built = list(pool.map(_make, tasks))
        if cancelled is not None and cancelled():
            raise CancelledError()
        stride = len(orientations)
        return orientations, [built[i * stride:(i + 1) * stride] for i in range(len(channels))]
    bands = []
    for ch in channels:
        channel_bands = []
        for high in orientations:
            if cancelled is not None and cancelled():
                raise CancelledError()
            channel_bands.append(_EndpointBand(ch, width, high))
        bands.append(channel_bands)
    return orientations, bands


def _interior_center_bounds(centers: np.ndarray, width: int, frames: int) -> tuple[int, int]:
    """Return half-open slice [lo, hi) of *centers* that fit wholly inside [0, frames)."""
    half = width // 2
    starts = centers - half
    valid = (starts >= 0) & (starts + width <= frames)
    if not np.any(valid):
        return 0, 0
    idx = np.flatnonzero(valid)
    return int(idx[0]), int(idx[-1]) + 1


@dataclass(frozen=True, slots=True)
class _ChannelRunCtx:
    channel: np.ndarray
    rate: float
    width: int
    hop: int
    taper: np.ndarray
    taper_sum: float
    quantum: float
    bands: list[_EndpointBand]
    grid: _SpecGrid
    cancelled: Any
    fft_workers: int = -1
    chunk_divisor: int = 1


def _accumulate_boundary_frame(
    ctx: _ChannelRunCtx,
    frame_idx: int,
    previous: list[Any],
    peak_levels_t: np.ndarray,
) -> None:
    if ctx.cancelled is not None and ctx.cancelled():
        raise CancelledError()
    grid = ctx.grid
    center = int(grid.centers[frame_idx])
    start = center - ctx.width // 2
    lo, hi = max(start, 0), min(start + ctx.width, len(ctx.channel))
    frame = ctx.channel[lo:hi]
    if not np.any(frame):
        return
    weights = ctx.taper[lo - start:hi - start]
    spec, boundaries = _window_amplitudes(
        ctx.channel,
        _WindowAmplitudeSpec(lo, hi, ctx.rate, weights, grid.n_fft, grid.cutoffs, ctx.quantum, ctx.bands, previous),
    )
    amplitude = spec[grid.first:grid.last + 1]
    if grid.cutoffs:
        amplitude = np.concatenate((boundaries[:grid.lower_count], amplitude, boundaries[grid.lower_count:]))
    cells = np.maximum.reduceat(amplitude, grid.edges[:-1])
    cells[grid.empty_rows] = amplitude[grid.nearest_empty]
    cells /= float(weights.sum())
    dest = peak_levels_t[grid.column[frame_idx]]
    np.maximum(dest, cells, out=dest)


def _apply_chunk_endpoints(
    ctx: _ChannelRunCtx,
    active_mat: np.ndarray,
    active_starts: np.ndarray,
    active_int_idx: np.ndarray,
    scan_caches: list[_EndpointScanCache],
    previous: list[Any],
) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """Run _endpoint_model dynamically for screened rows and live prev coverage."""
    residual_mat: np.ndarray | None = None
    row_lines: list[tuple[int, np.ndarray]] = []
    n_rows = len(active_starts)
    for bi, band in enumerate(ctx.bands):
        sc = scan_caches[bi]
        af = sc.active_frames
        prev = previous[bi]
        active_rows = None if af is None else np.flatnonzero(af[active_int_idx])
        pos = 0
        n_act = 0 if active_rows is None else len(active_rows)
        r_idx = 0
        while r_idx < n_rows:
            st = int(active_starts[r_idx])
            if active_rows is not None and (prev is None or st + ctx.width > prev.end):
                while pos < n_act and int(active_rows[pos]) < r_idx:
                    pos += 1
                if pos >= n_act:
                    break
                r_idx = int(active_rows[pos])
                pos += 1
                st = int(active_starts[r_idx])
            carrier, prev = _endpoint_model(
                band, st, st + ctx.width, ctx.rate, ctx.quantum, prev,
                scan_cache=sc, interior_idx=int(active_int_idx[r_idx]),
            )
            if carrier is not None:
                if residual_mat is None:
                    residual_mat = active_mat.copy()
                residual_mat[r_idx] -= carrier.real
                row_lines.append((r_idx, carrier))
            r_idx += 1
        previous[bi] = prev
    return (active_mat if residual_mat is None else residual_mat), row_lines


def _process_interior_chunk(
    ctx: _ChannelRunCtx,
    frames_mat: np.ndarray,
    starts: np.ndarray,
    cols: np.ndarray,
    int_offset: int,
    scan_caches: list[_EndpointScanCache],
    previous: list[Any],
    peak_levels_t: np.ndarray,
) -> None:
    from scipy import fft

    nonzero = np.flatnonzero(np.any(frames_mat, axis=1))
    if len(nonzero) == 0:
        return
    active_mat = frames_mat[nonzero]
    active_starts = starts[nonzero]
    active_cols = cols[nonzero]
    if ctx.bands:
        source_mat, row_lines = _apply_chunk_endpoints(
            ctx, active_mat, active_starts, int_offset + nonzero, scan_caches, previous,
        )
    else:
        source_mat, row_lines = active_mat, []
    weighted = source_mat * ctx.taper
    grid = ctx.grid
    spec = np.abs(fft.rfft(weighted, n=grid.n_fft, axis=1, workers=ctx.fft_workers))
    spec[:, 1:-1] *= 2.0
    edge_levels = (
        2.0 * np.abs(weighted @ grid.cutoff_matrix) if grid.cutoff_matrix is not None else None
    )
    for r_idx, line in row_lines:
        w_line = line * ctx.taper
        carrier_spec = np.abs(fft.fft(w_line, n=grid.n_fft)[:spec.shape[1]])
        np.maximum(spec[r_idx], carrier_spec, out=spec[r_idx])
        if edge_levels is not None and grid.cutoff_matrix is not None:
            np.maximum(edge_levels[r_idx], np.abs(w_line @ grid.cutoff_matrix), out=edge_levels[r_idx])
    amplitude = spec[:, grid.first:grid.last + 1]
    if edge_levels is not None:
        amplitude = np.concatenate(
            (edge_levels[:, :grid.lower_count], amplitude, edge_levels[:, grid.lower_count:]),
            axis=1,
        )
    cells = np.maximum.reduceat(amplitude, grid.edges[:-1], axis=1)
    cells[:, grid.empty_rows] = amplitude[:, grid.nearest_empty]
    cells /= ctx.taper_sum
    np.maximum.at(peak_levels_t, active_cols, cells)


class _StreamingProgressTracker:
    """Thread-safe, serialized, strictly monotonic multi-channel spectrogram emitter."""

    _MIN_INTERVAL_SEC = 0.12

    def __init__(
        self,
        ch_buffers: list[np.ndarray],
        grid: _SpecGrid,
        frequencies: np.ndarray,
        on_progress: Callable[[float, np.ndarray, np.ndarray, np.ndarray], None],
    ) -> None:
        self._ch_buffers = ch_buffers
        self._times = grid.times
        self._frequencies = frequencies
        self._ncols = grid.ncols
        self._on_progress = on_progress
        self._completed = [0] * len(ch_buffers)
        self._emitted_col = 0
        self._last_emit = 0.0
        self._lock = threading.Lock()
        self._emitting = False
        self._pending: tuple[float, np.ndarray] | None = None
        self._partial_db = np.full((len(frequencies), grid.ncols), np.nan, dtype=np.float32)

    def advance(self, ch: int, finalized_col: int, *, force: bool = False) -> None:
        if self._ncols <= 0:
            return
        clamped = max(0, min(int(finalized_col), self._ncols))
        with self._lock:
            if clamped > self._completed[ch]:
                self._completed[ch] = clamped
            min_done = min(self._completed)
            if min_done <= self._emitted_col:
                return
            now = time.perf_counter()
            if not force and min_done < self._ncols and (now - self._last_emit) < self._MIN_INTERVAL_SEC:
                return
            sl = slice(self._emitted_col, min_done)
            merged = self._ch_buffers[0][sl].copy()
            for buf in self._ch_buffers[1:]:
                np.maximum(merged, buf[sl], out=merged)
            np.maximum(merged, 1e-10, out=merged)
            np.log10(merged, out=merged)
            merged *= 20.0
            self._partial_db[:, sl] = merged.T.astype(np.float32)
            self._emitted_col = min_done
            self._last_emit = now
            self._pending = (min_done / self._ncols, self._partial_db.copy())
            if self._emitting:
                return
            self._emitting = True
        self._drain_pending()

    def _drain_pending(self) -> None:
        try:
            while True:
                with self._lock:
                    item = self._pending
                    if item is None:
                        self._emitting = False
                        return
                    self._pending = None
                self._on_progress(item[0], item[1], self._times, self._frequencies)
        except BaseException:
            with self._lock:
                self._emitting = False
            raise


def _process_channel(
    ctx: _ChannelRunCtx,
    peak_levels_t: np.ndarray,
    *,
    ch_index: int = 0,
    tracker: _StreamingProgressTracker | None = None,
) -> None:
    grid = ctx.grid
    previous: list[Any] = [None] * len(ctx.bands)
    int_lo, int_hi = _interior_center_bounds(grid.centers, ctx.width, len(ctx.channel))
    for i in range(int_lo):
        _accumulate_boundary_frame(ctx, i, previous, peak_levels_t)
    if int_hi > int_lo:
        half = ctx.width // 2
        int_starts = grid.centers[int_lo:int_hi] - half
        swv = np.lib.stride_tricks.sliding_window_view(ctx.channel, ctx.width)
        first_st = int(int_starts[0])
        last_st = int(int_starts[-1])
        frames_view = swv[first_st:last_st + 1:ctx.hop]
        scan_spec = _ScanCacheSpec(ctx.width, ctx.hop, ctx.rate, ctx.quantum, ctx.cancelled)
        scan_caches = [
            _build_endpoint_scan_cache(band, frames_view, int_starts, scan_spec)
            for band in ctx.bands
        ]
        n_int = int_hi - int_lo
        chunk_frames = max(1, _interior_chunk_size(grid.n_fft) // max(1, ctx.chunk_divisor))
        for i0 in range(0, n_int, chunk_frames):
            if ctx.cancelled is not None and ctx.cancelled():
                raise CancelledError()
            i1 = min(n_int, i0 + chunk_frames)
            _process_interior_chunk(
                ctx,
                frames_view[i0:i1],
                int_starts[i0:i1],
                grid.column[int_lo + i0:int_lo + i1],
                i0,
                scan_caches,
                previous,
                peak_levels_t,
            )
            if tracker is not None:
                if ctx.cancelled is not None and ctx.cancelled():
                    raise CancelledError()
                next_idx = int_lo + i1
                safe_col = int(grid.column[next_idx]) if next_idx < len(grid.column) else grid.ncols
                tracker.advance(ch_index, safe_col)
    for i in range(int_hi, len(grid.centers)):
        _accumulate_boundary_frame(ctx, i, previous, peak_levels_t)
    if tracker is not None:
        if ctx.cancelled is not None and ctx.cancelled():
            raise CancelledError()
        tracker.advance(ch_index, grid.ncols, force=True)


@dataclass(frozen=True, slots=True)
class _PeakSpec:
    rate: float
    width: int
    hop: int
    window: str
    frequencies: np.ndarray
    max_columns: int
    cancelled: Any
    source_steps: Any
    on_progress: Callable[[float, np.ndarray, np.ndarray, np.ndarray], None] | None = None


def _run_channels_to_levels(
    ch_arrays: list[np.ndarray],
    spec: _PeakSpec,
    taper: np.ndarray,
    taper_sum: float,
    quanta: list[float],
    bands: list[Any],
    grid: _SpecGrid,
) -> np.ndarray:
    n_ch = len(ch_arrays)
    ch_workers = min(n_ch, 4) if n_ch > 1 else 1
    fft_workers = -1 if ch_workers <= 1 else max(1, (os.cpu_count() or 1) // ch_workers)
    ctxs = [
        _ChannelRunCtx(
            channel, spec.rate, spec.width, spec.hop, taper, taper_sum,
            quanta[ch], bands[ch], grid, spec.cancelled,
            fft_workers=fft_workers, chunk_divisor=ch_workers,
        )
        for ch, channel in enumerate(ch_arrays)
    ]
    shape = (grid.ncols, len(spec.frequencies))
    if spec.on_progress is None:
        peak_levels_t = np.zeros(shape, dtype=np.float64)
        if n_ch == 1:
            _process_channel(ctxs[0], peak_levels_t, ch_index=0, tracker=None)
            return peak_levels_t
        merge_lock = threading.Lock()

        def _run_and_merge(ch: int) -> None:
            local_buf = np.zeros(shape, dtype=np.float64)
            _process_channel(ctxs[ch], local_buf, ch_index=ch, tracker=None)
            with merge_lock:
                np.maximum(peak_levels_t, local_buf, out=peak_levels_t)

        with ThreadPoolExecutor(max_workers=ch_workers) as pool:
            for fut in [pool.submit(_run_and_merge, ch) for ch in range(n_ch)]:
                fut.result()
        return peak_levels_t

    ch_buffers = [np.zeros(shape, dtype=np.float64) for _ in range(n_ch)]
    tracker = _StreamingProgressTracker(ch_buffers, grid, spec.frequencies, spec.on_progress)
    if n_ch > 1:
        with ThreadPoolExecutor(max_workers=ch_workers) as pool:
            futs = [
                pool.submit(_process_channel, ctxs[ch], ch_buffers[ch], ch_index=ch, tracker=tracker)
                for ch in range(n_ch)
            ]
            for fut in futs:
                fut.result()
    else:
        _process_channel(ctxs[0], ch_buffers[0], ch_index=0, tracker=tracker)

    peak_levels_t = ch_buffers[0]
    for buf in ch_buffers[1:]:
        np.maximum(peak_levels_t, buf, out=peak_levels_t)
    return peak_levels_t


def _peak_spectrogram(channels: Any, spec: _PeakSpec):
    """Measure each window, holding channel, frequency-cell and time-column maxima."""
    frames = len(channels[0])
    if not frames:
        return np.empty(0), spec.frequencies, np.empty((len(spec.frequencies), 0))
    ch_arrays = [np.ascontiguousarray(channel, dtype=np.float64) for channel in channels]
    for channel in ch_arrays:
        validate_analysis_level(max(-float(channel.min()), float(channel.max())), frames)

    grid = _build_spectrogram_grid(
        frames, spec.rate, spec.width, spec.hop, spec.frequencies, spec.max_columns,
    )
    from scipy import signal

    taper = np.asarray(signal.get_window(spec.window, spec.width), dtype=np.float64)
    taper_sum = float(taper.sum())
    quanta = [_pcm_step(channel) for channel in ch_arrays] if spec.source_steps is None else spec.source_steps
    if len(quanta) != len(ch_arrays) or not all(np.isfinite(q) and q >= 0 for q in quanta):
        raise ValueError("Expected one finite, nonnegative sample step per channel")

    _, bands = _build_endpoint_bands(ch_arrays, spec.rate, spec.width, spec.frequencies, spec.cancelled)
    peak_levels_t = _run_channels_to_levels(ch_arrays, spec, taper, taper_sum, quanta, bands, grid)
    np.maximum(peak_levels_t, 1e-10, out=peak_levels_t)
    np.log10(peak_levels_t, out=peak_levels_t)
    peak_levels_t *= 20.0
    levels = peak_levels_t.T.astype(np.float32)
    return grid.times, spec.frequencies, levels


def full_spectrogram(channels, rate, *, width, window, frequency_max, rows,
                     hop=None, cancelled=None, source_steps=None,
                     freq_scale: str = FREQ_SCALE_MEL, on_progress=None):
    """Full overview on the log or mel axis, in the same peak dBFS as focused inspection."""
    if rate <= 0 or width < 4 or rows < 2 or (hop is not None and hop < 1):
        raise ValueError("Invalid full spectrogram dimensions")
    if freq_scale not in VALID_FREQ_SCALES:
        raise ValueError(f"Unsupported frequency scale: {freq_scale!r}")
    if freq_scale == FREQ_SCALE_LOG:
        frequencies = log_to_hz(np.linspace(hz_to_log(20.), hz_to_log(frequency_max), rows))
    else:
        frequencies = mel_to_hz(np.linspace(hz_to_mel(20.), hz_to_mel(frequency_max), rows))
    frequencies[0], frequencies[-1] = 20., frequency_max
    # Include both edges and overlap the windows even at the coarsest request.
    # Hold their peaks in the original overview's time-column budget.
    requested_hop = width if hop is None else hop
    max_columns = 1 + (len(channels[0]) + requested_hop - 1) // requested_hop
    return _peak_spectrogram(
        channels,
        _PeakSpec(
            rate, width, min(requested_hop, width // 2), window, frequencies,
            max_columns, cancelled, source_steps, on_progress=on_progress,
        ),
    )


def inspection_spectrogram(audio: np.ndarray, sample_rate: int, band: str, *,
                           max_columns: int = 512, cancelled=None, source_steps=None,
                           on_progress=None):
    """Time, native frequency labels and maximum per-channel sine-peak dBFS.

    Low windows span one second (1 Hz bins). High windows span 20 ms
    (50 Hz bins). Every window contributes, including the file boundaries.
    """
    data = np.asarray(audio)
    if sample_rate <= 0 or max_columns < 1 or band not in ("low", "high"):
        raise ValueError("Invalid inspection band, sample rate or column count")
    if band == "high" and sample_rate <= 40000:
        raise ValueError("High-band inspection needs a Nyquist frequency above 20 kHz")
    if data.ndim not in (1, 2) or (data.ndim == 2 and not data.shape[1]):
        raise ValueError("Expected finite mono or multichannel audio")
    width = max(4, round(sample_rate * (1 if band == "low" else .02)))
    bins = np.arange(width // 2 + 1) * float(sample_rate) / width
    lower, upper = (0., min(100., sample_rate / 2)) if band == "low" else (20000., sample_rate / 2)
    freq = np.r_[lower, bins[(bins > lower) & (bins < upper)], upper]
    channels = [data] if data.ndim == 1 else data.T
    return _peak_spectrogram(
        channels,
        _PeakSpec(
            sample_rate, width, width // 2, "hann", freq, max_columns,
            cancelled, source_steps, on_progress=on_progress,
        ),
    )
