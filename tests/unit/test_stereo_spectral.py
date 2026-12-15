"""Unit and GUI integration tests for frequency-localized spectral stereo compatibility."""

from __future__ import annotations

import json
import math
import time
import warnings

import numpy as np
import pytest
import soundfile as sf
from scipy import fft, signal

from sessionpreplib.config import build_structured_defaults, validate_structured_config
from sessionpreplib.detector import TrackDetector
from sessionpreplib.detectors import DualMonoDetector, StereoCompatDetector, default_detectors
from sessionpreplib.detectors.stereo_spectral import (
    SpectralStereoOptions,
    _compute_band_frames,
    build_third_octave_bands,
    choose_spectral_fft_size,
    format_freq_range,
    format_optional_freq_range,
    spectral_stereo_correlation,
)
from sessionpreplib.models import DetectorResult, IssueLocation, SessionContext, Severity, TrackContext
from sessionpreplib.repair_verification import CheckOutcome, DetectorCheck, RepairVerification
from sessionpreplib.reports import save_json
from sessionpreplib.summary import build_diagnostic_summary


def _make_track(stereo: np.ndarray, samplerate: int = 48000, filename: str = "bass.wav") -> TrackContext:
    arr = np.asarray(stereo, dtype=np.float64)
    return TrackContext(
        filename=filename,
        filepath="",
        audio_data=arr,
        samplerate=samplerate,
        channels=1 if arr.ndim == 1 else arr.shape[1],
        total_samples=len(arr),
        bitdepth="64-bit float",
        subtype="DOUBLE",
        duration_sec=len(arr) / samplerate,
    )


def _analyze(stereo: np.ndarray, samplerate: int = 48000, **config) -> DetectorResult:
    det = StereoCompatDetector()
    det.configure(config)
    return det.analyze(_make_track(stereo, samplerate))


def _make_pink(rng: np.random.Generator, n: int) -> np.ndarray:
    spec = fft.rfft(rng.standard_normal(n))
    spec /= np.sqrt(np.maximum(1.0, np.arange(spec.size)))
    spec[0] = 0.0
    x = fft.irfft(spec, n=n)
    return x / np.sqrt(np.mean(x * x))


def _make_correlated_noise(
    rng: np.random.Generator,
    n: int,
    corr: float,
    *,
    kind: str = "pink",
    rms_db: float = -20.0,
    hpf_hz: float | None = None,
    sr: int = 48000,
) -> np.ndarray:
    a = _make_pink(rng, n) if kind == "pink" else rng.standard_normal(n)
    b = _make_pink(rng, n) if kind == "pink" else rng.standard_normal(n)
    right = corr * a + math.sqrt(max(0.0, 1.0 - corr * corr)) * b
    left = a
    if hpf_hz is not None:
        sos = signal.butter(4, hpf_hz, btype="highpass", fs=sr, output="sos")
        left = signal.sosfilt(sos, left)
        right = signal.sosfilt(sos, right)
    scale = (10.0 ** (rms_db / 20.0)) / math.sqrt(0.5 * (float(np.mean(left**2)) + float(np.mean(right**2))))
    return np.column_stack((left * scale, right * scale))


def test_third_octave_bands_partition_interior_bins_contiguously_across_rates():
    for sr in (8000, 22050, 44100, 48000, 96000, 192000, 384000):
        n_fft = choose_spectral_fft_size(sr)
        bands = build_third_octave_bands(sr, n_fft)
        assert len(bands) >= 20
        assert bands[0].bin_start >= 1
        assert bands[-1].bin_end <= n_fft // 2
        for prev, nxt in zip(bands, bands[1:]):
            assert prev.bin_end == nxt.bin_start
            assert prev.bin_end > prev.bin_start
            assert prev.high_hz == pytest.approx(nxt.low_hz, rel=1e-9)


def test_hidden_sub_bass_cancellation_caught_for_tones_and_broadband_music():
    sr = 48000
    t = np.arange(3 * sr) / sr
    in_phase = 0.25 * np.sin(2 * np.pi * 500 * t) + 0.25 * np.sin(2 * np.pi * 2000 * t)
    sub = 0.20 * np.sin(2 * np.pi * 50 * t)
    stereo = np.column_stack((in_phase + sub, in_phase - sub))

    result = _analyze(stereo, sr)
    assert result.data["lr_corr"] > 0.35
    assert not result.data["corr_warn"] and not result.data["mono_warn"]
    assert result.severity == Severity.ATTENTION
    issue, = result.issues
    assert issue.freq_min_hz is not None and issue.freq_max_hz is not None
    assert 35.0 <= issue.freq_min_hz <= 50.0 <= issue.freq_max_hz <= 70.0
    assert result.data["min_window_corr"] == pytest.approx(-1.0, abs=1e-3)
    assert result.data["max_window_mono_loss_db"] > 60.0
    assert result.data["has_low_end"] is True and result.data["has_upper"] is False
    assert "Low end" in issue.description
    assert result.hint is not None and "crossover" in result.hint.lower()

    # Broadband musical case: 70% in-phase mids (+0.85, 200-8000 Hz) + 30% out-of-phase sub (-0.75, 35-110 Hz).
    rng = np.random.default_rng(77)
    mids = _make_correlated_noise(rng, 8 * sr, 0.85, sr=sr)
    sos_m = signal.butter(4, [200, 8000], btype="bandpass", fs=sr, output="sos")
    mids = signal.sosfilt(sos_m, mids, axis=0)
    mids *= math.sqrt(0.70) / math.sqrt(float(np.mean(mids**2)))
    subs = _make_correlated_noise(rng, 8 * sr, -0.75, sr=sr)
    sos_s = signal.butter(4, [35, 110], btype="bandpass", fs=sr, output="sos")
    subs = signal.sosfilt(sos_s, subs, axis=0)
    subs *= math.sqrt(0.30) / math.sqrt(float(np.mean(subs**2)))
    bb_res = _analyze(0.1 * (mids + subs), sr)
    assert bb_res.data["lr_corr"] > 0.25
    assert bb_res.severity == Severity.ATTENTION
    assert bb_res.data["has_low_end"] is True and bb_res.data["has_upper"] is False
    assert any(i.freq_min_hz is not None and i.freq_max_hz is not None and i.freq_max_hz < 180.0 for i in bb_res.issues)


@pytest.mark.parametrize("sr", [44100, 48000, 96000, 192000])
def test_healthy_correlated_and_uncorrelated_broadband_noise_has_zero_false_alarms(sr):
    rng = np.random.default_rng(123)
    duration_s = 12 if sr >= 96000 else 30
    n = duration_s * sr
    for corr_val, hpf in ((0.80, None), (0.70, 40.0), (0.50, None)):
        stereo = _make_correlated_noise(rng, n, corr_val, hpf_hz=hpf, sr=sr)
        res = _analyze(stereo, sr)
        assert res.severity == Severity.CLEAN, f"False alarm on r={corr_val} hpf={hpf} sr={sr}: {res.issues}"

    # Independent uncorrelated stereo pink & white noise (r=0.0) under uniform -0.3 / 6 dB thresholds.
    for kind in ("pink", "white"):
        uncorr = _make_correlated_noise(rng, n, 0.0, kind=kind, sr=sr)
        rep_uni = spectral_stereo_correlation(
            uncorr[:, 0], uncorr[:, 1], sr, SpectralStereoOptions(low_end_enabled=False)
        )
        assert rep_uni.regions == (), f"Spectral false alarm on {kind} r=0 sr={sr}: {rep_uni.regions}"


def test_mono_bass_with_stereo_room_ambience_stays_clean():
    sr = 48000
    t = np.arange(15 * sr) / sr
    bass = (10.0 ** (-12.0 / 20.0)) * math.sqrt(2.0) * np.sin(2 * np.pi * 55 * t)
    room = _make_correlated_noise(np.random.default_rng(91), t.size, 0.50, rms_db=-24.0, sr=sr)
    stereo = np.column_stack((bass + room[:, 0], bass + room[:, 1]))
    res = _analyze(stereo, sr)
    assert res.severity == Severity.CLEAN and res.issues == []


@pytest.mark.parametrize("sr", [44100, 48000, 96000, 192000])
def test_parseval_calibration_within_0_1_db_across_frequencies_and_tight_floor(sr):
    n_fft = choose_spectral_fft_size(sr)
    bands = build_third_octave_bands(sr, n_fft)
    window = 0.5 - 0.5 * np.cos((2.0 * np.pi / n_fft) * np.arange(n_fft, dtype=np.float64))
    df = sr / n_fft
    n_samples = int(1.5 * sr)
    t = np.arange(n_samples) / sr
    # 6 frequencies spread low/mid/high, mixing exact on-bin and half-bin off-bin frequencies.
    test_freqs = [
        round(50.0 / df) * df,
        (round(100.0 / df) + 0.5) * df,
        round(440.0 / df) * df,
        (round(1000.0 / df) + 0.5) * df,
        round(4000.0 / df) * df,
        (round(12000.0 / df) + 0.5) * df,
    ]
    target_db = -18.0
    amp = math.sqrt(2.0) * (10.0 ** (target_db / 20.0))
    for freq in test_freqs:
        tone = amp * np.sin(2 * np.pi * freq * t)
        metrics = _compute_band_frames(tone, -tone, n_fft, bands, window)
        band_ms = (metrics.e_l + metrics.e_r) * metrics.parseval_scale
        measured_db = 10.0 * math.log10(float(band_ms.sum(axis=1).mean()))
        assert measured_db == pytest.approx(target_db, abs=0.1)

    # Tight absolute floor discrimination (-59.5 dBFS triggers; -60.5 dBFS is gated out).
    amp_in = math.sqrt(2.0) * (10.0 ** (-59.5 / 20.0))
    amp_out = math.sqrt(2.0) * (10.0 ** (-60.5 / 20.0))
    tone_in = amp_in * np.sin(2 * np.pi * 50.0 * t)
    tone_out = amp_out * np.sin(2 * np.pi * 50.0 * t)
    assert len(spectral_stereo_correlation(tone_in, -tone_in, sr).regions) == 1
    assert spectral_stereo_correlation(tone_out, -tone_out, sr).regions == ()


def test_low_end_threshold_tier_and_corr_windowed_bypass():
    sr = 48000
    t = np.arange(2 * sr) / sr
    theta = math.acos(-0.15)
    for freq_hz, expect_low_flag in ((60.0, True), (2000.0, False)):
        left = 0.2 * np.sin(2 * np.pi * freq_hz * t)
        right = 0.2 * np.sin(2 * np.pi * freq_hz * t + theta)
        stereo = np.column_stack((left, right))

        res_strict = _analyze(stereo, sr, corr_low_end_enabled=True, corr_low_end_hz=150.0)
        assert (res_strict.severity == Severity.ATTENTION) is expect_low_flag
        assert _analyze(stereo, sr, corr_low_end_enabled=False).severity == Severity.CLEAN
        # Disabling corr_windowed skips spectral localization completely.
        res_nowin = _analyze(stereo, sr, corr_windowed=False)
        assert res_nowin.severity == Severity.CLEAN and not res_nowin.issues


def test_hard_panned_and_extreme_imbalance_low_end_signals_do_not_false_trigger():
    sr = 48000
    t = np.arange(2 * sr) / sr
    bass = 0.25 * np.sin(2 * np.pi * 80 * t)

    res_hard = _analyze(np.column_stack((bass, np.zeros_like(bass))), sr)
    assert res_hard.severity == Severity.CLEAN and res_hard.issues == []

    assert spectral_stereo_correlation(bass, -0.01 * bass, sr).regions == ()
    mids = 0.25 * np.sin(2 * np.pi * 500 * t)
    res_xtalk = _analyze(np.column_stack((mids + bass, mids - 0.01 * bass)), sr)
    assert res_xtalk.severity == Severity.CLEAN and res_xtalk.issues == []


def test_noise_floor_dc_offset_and_hann_sidelobe_immunity():
    sr = 48000
    t = np.arange(2 * sr) / sr

    hi_l = 0.25 * np.sin(2 * np.pi * 8000 * t) + 1.8e-4 * np.sin(2 * np.pi * 40 * t)
    hi_r = 0.25 * np.sin(2 * np.pi * 8000 * t) - 1.8e-4 * np.sin(2 * np.pi * 40 * t)
    assert _analyze(np.column_stack((hi_l, hi_r)), sr).severity == Severity.CLEAN

    s50 = 0.5 * np.sin(2 * np.pi * 50 * t)
    for dc_l, dc_r in ((0.5, -0.5), (0.5, 0.5)):
        res_50 = _analyze(np.column_stack((s50 + dc_l, -s50 + dc_r)), sr)
        assert res_50.severity == Severity.ATTENTION
        issue, = res_50.issues
        assert issue.freq_min_hz is not None and issue.freq_max_hz is not None
        assert 38.0 < issue.freq_min_hz <= 50.0 <= issue.freq_max_hz < 60.0


def test_2d_merging_burst_inversion_labels_and_quadrature_formatting():
    sr = 48000
    seg = int(0.8 * sr)
    t_seg = np.arange(seg) / sr
    bass = np.concatenate([
        0.25 * np.sin(2 * np.pi * 40 * t_seg),
        0.25 * np.sin(2 * np.pi * 50 * t_seg),
        0.25 * np.sin(2 * np.pi * 63 * t_seg),
    ])
    t_all = np.arange(bass.size) / sr
    mid = 0.15 * np.sin(2 * np.pi * 600 * t_all)
    high = 0.20 * np.sin(2 * np.pi * 4000 * t_all)

    result = _analyze(np.column_stack((mid + bass + high, mid - bass - high)), sr)
    assert result.data["has_low_end"] is True and result.data["has_upper"] is True
    assert result.hint is not None and "alignment above" in result.hint
    low_issues = [i for i in result.issues if i.freq_max_hz is not None and i.freq_max_hz < 200.0]
    high_issues = [i for i in result.issues if i.freq_min_hz is not None and i.freq_min_hz > 2000.0]
    assert len(low_issues) == 1 and len(high_issues) == 1
    assert "Low end" in low_issues[0].description and "Low end" not in high_issues[0].description

    # Brief 1.0 s deep inversion embedded inside continuous 6 s in-phase 50 Hz bass is caught by burst pass.
    t6 = np.arange(6 * sr) / sr
    l_fl = 0.2 * np.sin(2 * np.pi * 50 * t6)
    r_fl = l_fl.copy()
    r_fl[int(2.5 * sr):int(3.5 * sr)] *= -1.0
    res_flip = _analyze(np.column_stack((l_fl, r_fl)), sr)
    assert res_flip.severity == Severity.ATTENTION
    assert any(i.freq_min_hz is not None and i.freq_min_hz <= 50.0 <= (i.freq_max_hz or 0.0) for i in res_flip.issues)

    # Full-spectrum anti-phase pink noise spanning low + upper must NOT be tagged "(Low end)".
    pink = 0.1 * _make_pink(np.random.default_rng(5), 3 * sr)
    res_full = _analyze(np.column_stack((pink, -pink)), sr)
    broad_issues = [i for i in res_full.issues if (i.freq_max_hz or 0.0) >= 200.0]
    assert broad_issues
    assert all("(Low end)" not in i.description for i in broad_issues)

    # Exact 90 deg quadrature normalizes "-0.00" to "0.00".
    t2 = np.arange(2 * sr) / sr
    res_quad = _analyze(np.column_stack((0.2 * np.sin(2 * np.pi * 50 * t2), 0.2 * np.cos(2 * np.pi * 50 * t2))), sr, corr_low_end_warn=0.1)
    assert res_quad.issues and "corr -0.00" not in res_quad.issues[0].description
    assert "corr 0.00" in res_quad.issues[0].description


@pytest.mark.parametrize("window_ms", [500, 1000, 5000])
def test_pooled_windows_cover_full_tail_without_truncation_or_misattribution(window_ms):
    sr = 48000
    n_fft = choose_spectral_fft_size(sr)
    window_samples = int(round(sr * window_ms / 1000.0))
    n_samples = 2 * window_samples + n_fft // 2 - 192
    t = np.arange(n_samples) / sr

    # Continuous full-file anti-phase 50 Hz must reach exact n_samples - 1.
    s50 = 0.25 * np.sin(2 * np.pi * 50 * t)
    rep = spectral_stereo_correlation(s50, -s50, sr, SpectralStereoOptions(window_ms=window_ms))
    assert len(rep.regions) == 1
    assert rep.regions[0].sample_start == 0
    assert rep.regions[0].sample_end == n_samples - 1

    # Tail-only hidden 50 Hz cancellation in the final partial bucket must overlap that tail.
    tail_start = 2 * window_samples
    mid = 0.5 * np.sin(2 * np.pi * 1000 * t)
    sub = np.zeros(n_samples, dtype=np.float64)
    sub[tail_start:] = 0.5 * np.sin(2 * np.pi * 50 * t[tail_start:])
    res_tail = _analyze(np.column_stack((mid + sub, mid - sub)), sr, corr_window_ms=window_ms)
    assert res_tail.severity == Severity.ATTENTION
    assert any(i.sample_end >= tail_start for i in res_tail.issues)


def test_reconciliation_preserves_uncovered_broadband_spans_and_low_end_wings():
    sr = 48000
    t = np.arange(10 * sr) / sr
    # 10 s anti-phase 10 Hz (broadband only) + 0.4 s anti-phase 1 kHz burst at 5.0-5.4 s.
    low10 = 0.3 * np.sin(2 * np.pi * 10 * t)
    burst = np.zeros_like(t)
    b0, b1 = int(5.0 * sr), int(5.4 * sr)
    burst[b0:b1] = 0.3 * np.sin(2 * np.pi * 1000 * t[b0:b1])
    res = _analyze(np.column_stack((low10 + burst, -low10 - burst)), sr)
    assert res.severity == Severity.ATTENTION
    spec_issues = [i for i in res.issues if i.freq_min_hz is not None]
    bb_issues = [i for i in res.issues if i.freq_min_hz is None]
    assert len(spec_issues) == 1
    # Uncovered broadband spans before AND after the 5.0-5.4 s burst must remain intact.
    assert any(i.sample_start == 0 and i.sample_end >= int(4.5 * sr) for i in bb_issues)
    assert any(i.sample_start <= int(5.6 * sr) and i.sample_end == t.size - 1 for i in bb_issues)

    # Low-end -0.15 wings around a -1.0 broadband core must NOT shrink inward to the narrower core.
    t4 = np.arange(4 * sr) / sr
    theta = math.acos(-0.15)
    left = 0.2 * np.sin(2 * np.pi * 60 * t4)
    right = 0.2 * np.sin(2 * np.pi * 60 * t4 + theta)
    c0, c1 = int(1.5 * sr), int(2.5 * sr)
    right[c0:c1] = -left[c0:c1]
    res_wings = _analyze(np.column_stack((left, right)), sr)
    assert any(i.sample_start < c0 and i.sample_end > c1 for i in res_wings.issues)

    # Split broadband fallback sub-spans recompute their own local extrema (not burst extrema).
    t10 = np.arange(10 * sr) / sr
    low_l = 0.3 * np.sin(2 * np.pi * 10 * t10)
    low_r = 0.3 * np.sin(2 * np.pi * 10 * t10 + math.acos(-0.45))
    burst_hi = np.zeros_like(t10)
    burst_hi[b0:b1] = 0.3 * np.sin(2 * np.pi * 1000 * t10[b0:b1])
    res_split = _analyze(np.column_stack((low_l + burst_hi, low_r - burst_hi)), sr)
    bb_split = [r for r in res_split.data["windowed_regions"] if r["freq_min_hz"] is None]
    assert len(bb_split) == 2
    assert all(r["min_corr"] == pytest.approx(-0.45, abs=0.05) for r in bb_split)


def test_cross_silence_non_smearing_bounded_localization_and_embedded_low_end_events():
    sr = 48000
    # 1. Cross-silence: 1 s anti-phase 50 Hz + 2 s silence + 1 s identical mono 50 Hz.
    t12 = np.arange(12 * sr) / sr
    l_cs, r_cs = np.zeros_like(t12), np.zeros_like(t12)
    s5, e5, s8, e8 = int(5 * sr), int(6 * sr), int(8 * sr), int(9 * sr)
    l_cs[s5:e5] = 0.25 * np.sin(2 * np.pi * 50 * t12[s5:e5])
    r_cs[s5:e5] = -l_cs[s5:e5]
    l_cs[s8:e8] = 0.10 * np.sin(2 * np.pi * 50 * t12[s8:e8])
    r_cs[s8:e8] = l_cs[s8:e8]
    rep_cs = spectral_stereo_correlation(l_cs, r_cs, sr)
    assert rep_cs.regions
    assert all(r.sample_end < s8 for r in rep_cs.regions)
    assert rep_cs.max_mono_loss_db == math.inf

    # 2. Bounded time margin (<= +/-0.5 s) inside 12 s / 20 s of clean mono bass.
    l_12 = 0.063 * np.sin(2 * np.pi * 50 * t12)
    r_12 = l_12.copy()
    l_12[s5:e5] = 0.5 * np.sin(2 * np.pi * 50 * t12[s5:e5])
    r_12[s5:e5] = -l_12[s5:e5]
    rep_12 = spectral_stereo_correlation(l_12, r_12, sr)
    assert rep_12.regions
    assert min(r.sample_start for r in rep_12.regions) >= int(4.5 * sr)
    assert max(r.sample_end for r in rep_12.regions) <= int(6.5 * sr)

    t20 = np.arange(20 * sr) / sr
    l_20 = 0.10 * np.sin(2 * np.pi * 25 * t20)
    r_20 = l_20.copy()
    s9, e9 = int(9.5 * sr), int(10.5 * sr)
    l_20[s9:e9] = 0.5 * np.sin(2 * np.pi * 25 * t20[s9:e9])
    r_20[s9:e9] = -l_20[s9:e9]
    rep_20 = spectral_stereo_correlation(l_20, r_20, sr)
    assert rep_20.regions
    assert min(r.sample_start for r in rep_20.regions) >= int(9.0 * sr)
    assert max(r.sample_end for r in rep_20.regions) <= int(11.0 * sr)

    # 3. Embedded 1.0 s R=-L nulls across 4 hop-phase offsets and 2.0 s -0.75 cancellations masked by mids.
    t15 = np.arange(15 * sr) / sr
    mids = 0.4 * np.sin(2 * np.pi * 1000 * t15)
    for freq_hz in (25.0, 31.5, 50.0, 80.0):
        bass = 0.25 * np.sin(2 * np.pi * freq_hz * t15)
        for t0 in (5.5, 5.7, 6.0, 6.3):
            br = bass.copy()
            br[int(t0 * sr):int((t0 + 1.0) * sr)] *= -1.0
            res = _analyze(np.column_stack((mids + bass, mids + br)), sr)
            assert res.severity == Severity.ATTENTION, f"Missed 1s null f={freq_hz} t0={t0}"
            assert any(
                i.freq_min_hz is not None and i.freq_min_hz <= freq_hz <= (i.freq_max_hz or 0.0)
                for i in res.issues
            )
    for freq_hz in (31.5, 40.0, 50.0, 80.0):
        bass = 0.25 * np.sin(2 * np.pi * freq_hz * t15)
        br = bass.copy()
        br[int(6 * sr):int(8 * sr)] = 0.25 * np.sin(2 * np.pi * freq_hz * t15[int(6 * sr):int(8 * sr)] + math.acos(-0.75))
        res_2s = _analyze(np.column_stack((mids + bass, mids + br)), sr)
        assert res_2s.severity == Severity.ATTENTION, f"Missed 2s -0.75 f={freq_hz}"


def test_quiet_near_cancellation_after_loud_prefix_preserves_finite_loss():
    sr = 48000
    t = np.arange(15 * sr) / sr
    left, right = np.zeros_like(t), np.zeros_like(t)
    # 0-3 s 0 dBFS in-phase 50 Hz, 3-5 s silence, 5-15 s -30 dBFS near-null (true loss 146.0206 dB).
    left[:3 * sr] = 1.0 * np.sin(2 * np.pi * 50 * t[:3 * sr])
    right[:3 * sr] = left[:3 * sr]
    left[5 * sr:] = 0.0447 * np.sin(2 * np.pi * 50 * t[5 * sr:])
    right[5 * sr:] = -(1.0 - 1e-7) * left[5 * sr:]
    rep = spectral_stereo_correlation(left, right, sr)
    assert rep.regions
    assert math.isfinite(rep.max_mono_loss_db)
    assert rep.max_mono_loss_db == pytest.approx(146.0206, abs=0.01)


def test_dual_mono_eps_override_does_not_blind_hidden_low_end_detection():
    sr = 48000
    t = np.arange(2 * sr) / sr
    mid = 0.05 * np.sin(2 * np.pi * 1000 * t)
    sub = 0.015 * np.sin(2 * np.pi * 50 * t)
    stereo = np.column_stack((mid + sub, mid - sub))

    track_plain = _make_track(stereo, sr)
    track_with_dm = _make_track(stereo, sr)
    dm = DualMonoDetector()
    dm.configure({"dual_mono_eps": 0.05})
    track_with_dm.detector_results["dual_mono"] = dm.analyze(track_with_dm)
    assert track_with_dm.detector_results["dual_mono"].data["dual_mono"] is True

    sc = StereoCompatDetector()
    sc.configure({})
    r_plain = sc.analyze(track_plain)
    r_with_dm = sc.analyze(track_with_dm)
    assert r_plain.severity == r_with_dm.severity == Severity.ATTENTION
    assert len(r_plain.issues) == len(r_with_dm.issues) == 1


def test_numerical_hygiene_float32_extreme_scale_subnormals_symmetry_and_edge_rates():
    sr = 48000
    t = np.arange(2 * sr) / sr
    s50 = 0.25 * np.sin(2 * np.pi * 50 * t)

    # Identical L/R fast skip, short clip fallback, NaN and +/-Inf rejection.
    assert spectral_stereo_correlation(s50, s50, sr).skipped_reason == "side_below_floor"
    assert spectral_stereo_correlation(s50[:1024], -s50[:1024], sr).skipped_reason == "too_short"
    for bad_val in (np.nan, np.inf, -np.inf):
        bad = s50.copy()
        bad[500] = bad_val
        assert spectral_stereo_correlation(bad, -s50, sr).skipped_reason == "non_finite"

    # float32 exact inversion yields inf mono loss.
    s50_f32 = s50.astype(np.float32)
    rep_f32 = spectral_stereo_correlation(s50_f32, -s50_f32, sr)
    assert len(rep_f32.regions) == 1 and rep_f32.max_mono_loss_db == math.inf

    # Extreme 1e160 float64 scale produces zero overflow warnings and accurate 50 Hz localization.
    big_l = 1e160 * np.sin(2 * np.pi * 50 * t)
    big_r = 1e160 * np.sin(2 * np.pi * 50 * t + 2.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_big = spectral_stereo_correlation(big_l, big_r, sr)
    assert not caught
    assert len(rep_big.regions) == 1
    assert 38.0 <= rep_big.regions[0].freq_min_hz <= 50.0 <= rep_big.regions[0].freq_max_hz <= 60.0

    # Float64 subnormal tail gives identical results and avoids 10x+ denormal stall.
    sub_tail = np.full(3 * sr, 1e-315, dtype=np.float64)
    zero_tail = np.zeros(3 * sr, dtype=np.float64)
    sig_l = np.concatenate((s50[:sr], zero_tail))
    sig_r = np.concatenate((-s50[:sr], zero_tail))
    sub_l = np.concatenate((s50[:sr], sub_tail))
    sub_r = np.concatenate((-s50[:sr], -sub_tail))
    t0 = time.perf_counter()
    rep_zero = spectral_stereo_correlation(sig_l, sig_r, sr)
    dt_zero = time.perf_counter() - t0
    t1 = time.perf_counter()
    rep_sub = spectral_stereo_correlation(sub_l, sub_r, sr)
    dt_sub = time.perf_counter() - t1
    assert rep_sub == rep_zero
    assert dt_sub < max(0.25, dt_zero * 5.0)

    # Bit-identical L <-> R swap symmetry.
    asym_l = 0.3 * np.sin(2 * np.pi * 70 * t) + 0.1 * np.sin(2 * np.pi * 500 * t)
    asym_r = -0.2 * np.sin(2 * np.pi * 70 * t + 0.3) + 0.15 * np.sin(2 * np.pi * 500 * t)
    assert spectral_stereo_correlation(asym_l, asym_r, sr) == spectral_stereo_correlation(asym_r, asym_l, sr)

    # Edge sample rates (8 kHz, 22.05 kHz, 384 kHz) localize 100 Hz cleanly.
    for edge_sr in (8000, 22050, 384000):
        t_e = np.arange(edge_sr) / edge_sr
        tone = 0.25 * np.sin(2 * np.pi * 100 * t_e)
        res_e = _analyze(np.column_stack((tone, -tone)), edge_sr)
        assert res_e.severity == Severity.ATTENTION
        assert any(i.freq_min_hz is not None and i.freq_min_hz <= 100.0 <= (i.freq_max_hz or 0.0) for i in res_e.issues)


def test_max_regions_cap_and_strict_json_roundtrip_with_infinite_loss(tmp_path):
    pytest.importorskip("PySide6")
    from sessionprepgui.session.io import load_session, save_session
    from sessionpreplib.audio import load_track

    sr = 48000
    seg = int(2.0 * sr)
    t_seg = np.arange(seg) / sr
    # Taper upper bursts cleanly; short 0.5 s gap suffices with zero cross-silence smearing.
    taper = np.ones(seg, dtype=np.float64)
    fade = int(0.05 * sr)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    taper[:fade] = ramp
    taper[-fade:] = ramp[::-1]
    gap = np.zeros(int(0.5 * sr), dtype=np.float64)
    s50 = 0.20 * np.sin(2 * np.pi * 50 * t_seg)
    s500_l = 0.20 * np.sin(2 * np.pi * 500 * t_seg) * taper
    s500_r = 0.20 * np.sin(2 * np.pi * 500 * t_seg + math.acos(-0.6)) * taper
    s4k_l = 0.20 * np.sin(2 * np.pi * 4000 * t_seg) * taper
    s4k_r = 0.20 * np.sin(2 * np.pi * 4000 * t_seg + math.acos(-0.5)) * taper
    left = np.concatenate((s50, gap, s500_l, s4k_l))
    right = np.concatenate((-s50, gap, s500_r, s4k_r))

    wav_path = tmp_path / "multi_band.wav"
    sf.write(wav_path, np.column_stack((left, right)), sr, subtype="DOUBLE")
    track = load_track(str(wav_path))
    det = StereoCompatDetector()
    det.configure({"corr_max_regions": 1})
    res = det.analyze(track)
    track.detector_results[det.id] = res

    assert len(res.issues) == 1
    assert res.issues[0].freq_max_hz is not None and res.issues[0].freq_max_hz < 100.0
    assert res.data["max_window_mono_loss_db"] == math.inf
    assert res.data["low_end_max_mono_loss_db"] == math.inf
    # Full-set spectral_freq_range_hz spans 50 Hz..4 kHz even when capped to 1 displayed issue.
    assert res.data["spectral_freq_range_hz"][0] < 55.0
    assert res.data["spectral_freq_range_hz"][1] > 3500.0

    def _forbid_nonstandard(constant):
        pytest.fail(f"Non-RFC8259 JSON constant emitted: {constant}")

    session_path = tmp_path / "inf_spectral.spsession"
    save_session(str(session_path), {"source_dir": str(tmp_path), "tracks": [track]})
    json.loads(session_path.read_text(encoding="utf-8"), parse_constant=_forbid_nonstandard)
    reloaded = load_session(str(session_path))["tracks"][0].detector_results[det.id]
    assert reloaded.issues[0].freq_min_hz == pytest.approx(res.issues[0].freq_min_hz)
    assert reloaded.issues[0].freq_max_hz == pytest.approx(res.issues[0].freq_max_hz)

    report_path = tmp_path / "report.json"
    save_json(SessionContext([track], {}), {}, str(report_path), [])
    json.loads(report_path.read_text(encoding="utf-8"), parse_constant=_forbid_nonstandard)


def test_malformed_freq_range_validation_and_verification_non_happy_states():
    pytest.importorskip("PySide6")
    from sessionprepgui.detail.verification import comparison_readings

    assert format_freq_range(28.0, 141.0) == "28\u2013141 Hz"
    assert format_freq_range(355.0, 1414.0) == "355 Hz\u20131.4 kHz"
    assert format_freq_range(2245.0, 6350.0) == "2.2\u20136.3 kHz"
    for bad in (None, [], [100.0], [None, 100.0], ["bad", 100.0], [True, False], [math.nan, 100.0], [-5.0, 50.0], [500.0, 50.0]):
        assert format_optional_freq_range(bad) is None

    det = StereoCompatDetector()
    det.configure({})
    track = _make_track(np.zeros((100, 2)), 48000)
    malformed = DetectorResult(
        det.id, Severity.ATTENTION, "regions",
        {"lr_corr": 0.4, "mono_loss_db": 1.0, "windowed_regions": [{}], "spectral_freq_range_hz": [None, 100.0]},
        issues=[IssueLocation(0, 99, None, Severity.ATTENTION, det.id, "test")],
    )
    assert det.render_html(malformed, track)
    track.detector_results[det.id] = malformed
    assert build_diagnostic_summary(SessionContext([track], {}))["attention"]

    spectral_before = DetectorResult(
        det.id, Severity.ATTENTION, "regions",
        {"lr_corr": 0.4, "mono_loss_db": 1.0, "spectral_freq_range_hz": [44.2, 55.7]},
        issues=[IssueLocation(0, 99, None, Severity.ATTENTION, det.id, "low", freq_min_hz=44.2, freq_max_hz=55.7)],
    )
    bb_after = DetectorResult(
        det.id, Severity.ATTENTION, "mono loss 9.0 dB",
        {"lr_corr": -0.5, "mono_loss_db": 9.0, "spectral_freq_range_hz": None},
        issues=[IssueLocation(0, 99, None, Severity.ATTENTION, det.id, "bb")],
    )
    rows_bb, _, _, _ = comparison_readings(DetectorCheck(spectral_before, bb_after, CheckOutcome.REMAINING), track, {})
    assert ("Affected frequencies", "44\u201356 Hz", "Broadband") in rows_bb

    rows_pend, _, _, _ = comparison_readings(DetectorCheck(spectral_before, None, CheckOutcome.PENDING), track, {})
    assert ("Affected frequencies", "44\u201356 Hz", "Pending") in rows_pend

    err_res = DetectorResult(det.id, Severity.CLEAN, "err", {"spectral_freq_range_hz": [44.2, 55.7]}, error="boom")
    rows_err, _, _, _ = comparison_readings(DetectorCheck(err_res, None, CheckOutcome.FAILED), track, {})
    assert all(r[0] != "Affected frequencies" for r in rows_err)

    inapp = DetectorResult(det.id, Severity.CLEAN, "not stereo", {"spectral_freq_range_hz": [44.2, 55.7]}, applicable=False)
    rows_inapp, _, _, _ = comparison_readings(DetectorCheck(inapp, inapp, CheckOutcome.INAPPLICABLE), track, {})
    assert all(r[0] != "Affected frequencies" for r in rows_inapp)


def test_gui_overlay_bounds_spinbox_step_preset_switch_and_verification_schema():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox, QTreeWidget
    from sessionprepgui.prefs.config_pages import build_config_pages, load_config_widgets
    from sessionprepgui.waveform.overlay import issue_y_bounds
    from sessionprepgui.waveform.spectrogram import _hz_to_mel

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # Spectrogram overlay bounds on Full (Mel) and Low (Linear) modes.
    issue = IssueLocation(0, 48000, None, Severity.ATTENTION, "stereo_compat", "low", freq_min_hz=44.2, freq_max_hz=55.7)
    top_mel, bot_mel = issue_y_bounds(issue, 400, "spectrogram", 2, _hz_to_mel(20.0), _hz_to_mel(20000.0), False)
    assert 0 < top_mel < bot_mel < 400
    top_low, bot_low = issue_y_bounds(issue, 400, "spectrogram", 2, 0.0, 100.0, True)
    assert 0 < top_low < bot_low < 400

    # Preferences conditional wiring, spinbox stepDown validity, and preset reload via load_config_widgets.
    tree = QTreeWidget()
    widgets_dict: dict = {}
    pages: list = []
    defaults = build_structured_defaults()
    build_config_pages(tree, defaults, widgets_dict, lambda _item, page, _key: pages.append(page))
    by_key = dict(widgets_dict["detectors.stereo_compat"])
    win_cb, low_cb = by_key["corr_windowed"], by_key["corr_low_end_enabled"]
    loss_spin = by_key["corr_low_end_mono_loss_db"]
    assert isinstance(win_cb, QCheckBox) and isinstance(low_cb, QCheckBox) and isinstance(loss_spin, QDoubleSpinBox)

    loss_spin.stepDown()
    assert loss_spin.value() == pytest.approx(3.5)
    stepped_cfg = build_structured_defaults()
    stepped_cfg["detectors"]["stereo_compat"]["corr_low_end_mono_loss_db"] = loss_spin.value()
    assert validate_structured_config(stepped_cfg) == []

    # Switching presets via load_config_widgets updates dependent enabled states cleanly.
    alt_preset = build_structured_defaults()
    alt_preset["detectors"]["stereo_compat"]["corr_low_end_enabled"] = False
    load_config_widgets(widgets_dict, alt_preset, reference_preset=alt_preset)
    assert not loss_spin.isEnabled()
    alt_preset["detectors"]["stereo_compat"]["corr_windowed"] = False
    load_config_widgets(widgets_dict, alt_preset, reference_preset=alt_preset)
    assert not low_cb.isEnabled() and not by_key["corr_window_ms"].isEnabled()

    # RepairVerification schema version 8 invalidates legacy v7 keys under {} and 0.4.0 configs.
    track_dets = [d for d in default_detectors() if isinstance(d, TrackDetector)]
    rv_empty = RepairVerification(track_dets, {})
    legacy_040_cfg = {"corr_warn": -0.3, "mono_loss_warn_db": 6.0, "corr_windowed": True, "corr_window_ms": 250}
    rv_legacy = RepairVerification(track_dets, legacy_040_cfg)
    assert rv_empty.settings_key != rv_legacy.settings_key
    from sessionpreplib.repair_verification import _digest
    impls = [(d.id, type(d).__module__, type(d).__qualname__, d.depends_on) for d in rv_empty.detectors]
    assert rv_empty.settings_key != _digest([7, impls, {}])
    legacy_settings = {k: legacy_040_cfg[k] for k in ("corr_warn", "mono_loss_warn_db", "corr_windowed", "corr_window_ms")}
    assert rv_legacy.settings_key != _digest([7, impls, legacy_settings])
