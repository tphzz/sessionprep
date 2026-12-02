"""Unit tests for calibrated multi-track monitoring summation and leveling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sessionpreplib.monitor import (
    DEFAULT_MONITOR_BOOST_FLOOR_DB,
    DEFAULT_MONITOR_PAN_LAW,
    MonitorPlayback,
    format_monitor_pan_law_choice,
    parse_monitor_pan_law_db,
    sum_tracks_for_monitoring,
)


def _sine(freq_hz: float, sr: int, n: int, amp: float = 0.5, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    return amp * np.sin(2.0 * math.pi * freq_hz * t + phase)


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n)
    return pink / max(float(np.max(np.abs(pink))), 1e-12)


@pytest.mark.parametrize(
    ("pan_law_db", "expected_ratio"),
    [
        (0.0, 1.0),
        (-3.0, 10.0 ** (-3.0 / 20.0)),
        (-6.0, 10.0 ** (-6.0 / 20.0)),
    ],
)
def test_mono_in_stereo_centers_equally_with_exact_pan_law_on_ac_signals(pan_law_db: float, expected_ratio: float):
    sr, n = 48000, 4800
    stereo = np.zeros((n, 2), dtype=np.float64)
    stereo[: n // 2, 1] = _sine(1000.0, sr, n // 2, amp=0.5)
    mono = np.zeros(n, dtype=np.float64)
    mono[n // 2 :] = _sine(1000.0, sr, n // 2, amp=0.5)

    res = sum_tracks_for_monitoring([mono, stereo], pan_law_db=pan_law_db, target_peak_db=-1.0, max_boost_db=0.0)
    assert res.audio.shape == (n, 2)
    # Mono portion must be centered identically in Left and Right with zero added DC
    np.testing.assert_allclose(res.audio[n // 2 :, 0], res.audio[n // 2 :, 1], rtol=0.0, atol=1e-12)
    assert abs(float(np.mean(res.audio[n // 2 :, 0]))) < 1e-6
    # Stereo-only portion stays purely on Right (zero bleed into Left)
    np.testing.assert_allclose(res.audio[: n // 2, 0], 0.0, atol=1e-12)
    mono_rms = float(np.sqrt(np.mean(res.audio[n // 2 :, 0] ** 2)))
    stereo_rms = float(np.sqrt(np.mean(res.audio[: n // 2, 1] ** 2)))
    assert math.isclose(mono_rms / stereo_rms, expected_ratio, rel_tol=1e-9)


def test_stereo_channel_swap_symmetry_and_multichannel_fold_through_monitor_playback():
    sr, n = 48000, 4800
    left_sig = _sine(440.0, sr, n, amp=0.4)
    right_sig = _sine(880.0, sr, n, amp=0.25)
    mono_sig = _sine(1000.0, sr, n, amp=0.5)

    # Test 10: L<->R channel swap symmetry (< -120 dBFS)
    ab = sum_tracks_for_monitoring([mono_sig, np.column_stack([left_sig, right_sig])], pan_law_db=-3.0)
    ba = sum_tracks_for_monitoring([mono_sig, np.column_stack([right_sig, left_sig])], pan_law_db=-3.0)
    assert float(np.max(np.abs(ab.audio[:, 0] - ba.audio[:, 1]))) < 1e-6
    assert float(np.max(np.abs(ab.audio[:, 1] - ba.audio[:, 0]))) < 1e-6

    # Active multichannel folding: 3ch LCR, 4ch, 5ch (5.0), 6ch (5.1), 7ch, 8ch (7.1 SMPTE)
    target_lin = 10.0 ** (-1.0 / 20.0)
    itu = 10.0 ** (-3.0 / 20.0)
    for nch, center_chs, l_chs, r_chs in (
        (3, (2,), (0,), (1,)),
        (4, (), (0, 2), (1, 3)),
        (5, (2,), (0, 3), (1, 4)),
        (6, (2, 3), (0, 4), (1, 5)),
        (7, (6,), (0, 2, 4), (1, 3, 5)),
        (8, (2, 3), (0, 4, 6), (1, 5, 7)),
    ):
        # Centered channels + mono render strictly symmetric through MonitorPlayback
        arr = np.zeros((n, nch), dtype=np.float64)
        for ch in center_chs:
            arr[:, ch] = mono_sig * 0.5
        res = sum_tracks_for_monitoring([mono_sig, arr], pan_law_db=-3.0, target_peak_db=-1.0)
        assert res.audio.shape == (n, 2)
        pb = MonitorPlayback(res.audio, sr, 0, mode="as_is")
        assert pb.monitor_pad.decibels == 0.0
        rendered = np.zeros((n, 2), dtype=np.float32)
        pb.render(rendered)
        steady = rendered[1000:-1000]
        assert float(np.max(np.abs(steady[:, 0] - steady[:, 1]))) < 1e-6
        assert math.isclose(float(np.max(np.abs(steady))), target_lin, rel_tol=1e-3)

        # Active left-only vs right-only swap symmetry (< -120 dBFS)
        left_arr = np.zeros((n, nch), dtype=np.float64)
        right_arr = np.zeros((n, nch), dtype=np.float64)
        for lc, rc in zip(l_chs, r_chs, strict=True):
            left_arr[:, lc] = left_sig
            right_arr[:, rc] = left_sig
        res_l = sum_tracks_for_monitoring([left_arr], pan_law_db=-3.0, max_boost_db=0.0)
        res_r = sum_tracks_for_monitoring([right_arr], pan_law_db=-3.0, max_boost_db=0.0)
        assert float(np.max(np.abs(res_l.audio[:, 1]))) == 0.0
        assert float(np.max(np.abs(res_r.audio[:, 0]))) == 0.0
        assert float(np.max(np.abs(res_l.audio[:, 0] - res_r.audio[:, 1]))) < 1e-12

    # 8ch (7.1) explicit C/LFE centering & BL/SL/BR/SR -3 dB surround weights
    s71 = np.zeros((n, 8), dtype=np.float64)
    s71[: n // 2, 2] = mono_sig[: n // 2]
    s71[n // 2 :, 3] = mono_sig[n // 2 :]
    res_71 = sum_tracks_for_monitoring([s71], target_peak_db=-1.0, max_boost_db=0.0)
    np.testing.assert_allclose(res_71.audio[:, 0], res_71.audio[:, 1], atol=1e-12)
    assert math.isclose(float(np.max(np.abs(res_71.audio[:, 0]))), 0.5 * itu, rel_tol=1e-9)


def test_musical_signals_51_track_mix_correlated_transients_and_multi_rate_playback():
    rng = np.random.default_rng(123)
    n = 4800
    # Realistic 51-track mix: 35 mono pink-noise/sine tracks + 16 stereo tracks + impulse transient
    tracks: list[np.ndarray] = [_pink_noise(rng, n) * 0.2 for _ in range(34)]
    imp = np.zeros(n, dtype=np.float64)
    imp[1200] = 0.9
    tracks.append(imp)
    tracks.extend(np.column_stack([_pink_noise(rng, n) * 0.2, _pink_noise(rng, n) * 0.15]) for _ in range(16))

    res = sum_tracks_for_monitoring(tracks, pan_law_db=-3.0, target_peak_db=-1.0, max_boost_db=12.0)
    target_lin = 10.0 ** (-1.0 / 20.0)
    peak = float(np.max(np.abs(res.audio)))
    assert res.audio.shape == (n, 2)
    assert res.raw_peak > 1.0 and res.applied_gain_db < 0.0
    assert math.isclose(peak, target_lin, rel_tol=1e-9) and peak < 1.0
    assert res.applied_gain_db > -25.0

    # Multi-rate MonitorPlayback integration (44.1 / 48 / 96 / 192 kHz)
    for sr in (44100, 48000, 96000, 192000):
        pb = MonitorPlayback(res.audio, sr, 0, mode="as_is")
        buf = np.zeros((256, 2), dtype=np.float32)
        pb.render(buf)
        assert np.all(np.isfinite(buf)) and float(np.max(np.abs(buf))) <= target_lin + 1e-5


def test_quiet_boost_cap_and_noise_floor_gate_prevent_windup():
    sr, n = 48000, 2048
    # Quiet stereo track above boost floor (-30 dBFS L, -36 dBFS R -> 2:1 ratio) gets +12 dB cap
    quiet = np.column_stack([_sine(500.0, sr, n, amp=0.03), _sine(500.0, sr, n, amp=0.015)])
    res_capped = sum_tracks_for_monitoring([quiet], target_peak_db=-1.0, max_boost_db=12.0)
    assert math.isclose(res_capped.applied_gain_db, 12.0, abs_tol=1e-9)
    assert math.isclose(
        float(np.max(np.abs(res_capped.audio[:, 0])) / np.max(np.abs(res_capped.audio[:, 1]))),
        2.0,
        rel_tol=1e-9,
    )

    # Moderately quiet track (-9.1 dBFS) boosts cleanly to -1.0 dBFS
    mod = np.column_stack([_sine(500.0, sr, n, amp=0.35), _sine(500.0, sr, n, amp=0.175)])
    res_mod = sum_tracks_for_monitoring([mod], target_peak_db=-1.0, max_boost_db=12.0)
    assert math.isclose(float(np.max(np.abs(res_mod.audio))), 10.0 ** (-1.0 / 20.0), rel_tol=1e-9)

    # Noise floor below boost_floor_db (-60 dBFS default) holds at 0 dB (no wind-up)
    rng = np.random.default_rng(7)
    for level_db in (-120.0, -96.0, -70.0, DEFAULT_MONITOR_BOOST_FLOOR_DB - 1.0):
        noise = rng.standard_normal((1024, 2))
        noise *= (10.0 ** (level_db / 20.0)) / float(np.max(np.abs(noise)))
        res_floor = sum_tracks_for_monitoring([noise], target_peak_db=-1.0, max_boost_db=12.0)
        assert res_floor.applied_gain_db == 0.0
        np.testing.assert_allclose(res_floor.audio, noise, rtol=0.0, atol=1e-15)


def test_denormals_extreme_finite_amplitudes_all_mono_and_validation():
    # Single 1e308 track levels cleanly via two-stage FTZ-safe gain with normal output
    huge = sum_tracks_for_monitoring([np.full(64, 1e308, dtype=np.float64)], target_peak_db=-1.0)
    assert np.all(np.isfinite(huge.audio))
    assert math.isclose(float(np.max(np.abs(huge.audio))), 10.0 ** (-1.0 / 20.0), rel_tol=1e-6)

    # Subnormal inputs (uniform and mixed normal + subnormal) flush to exact zero
    for tiny in (1e-320, 1e-40):
        res_tiny = sum_tracks_for_monitoring([np.full(64, tiny, dtype=np.float64)])
        assert res_tiny.applied_gain_db == 0.0
        assert float(np.max(np.abs(res_tiny.audio))) == 0.0
    mixed_sub = sum_tracks_for_monitoring([np.array([0.5, 1e-40, -1e-40], dtype=np.float64)], max_boost_db=0.0)
    assert mixed_sub.audio[0] == 0.5 and mixed_sub.audio[1] == 0.0 and mixed_sub.audio[2] == 0.0

    # Test 13 (0-sample latency) & Test 9 (bit-exact neutral passthrough when max_boost_db=0.0)
    imp = np.zeros((512, 2), dtype=np.float64)
    imp[137, 0] = 0.5
    imp[137, 1] = -0.25
    res_imp = sum_tracks_for_monitoring([imp], max_boost_db=0.0)
    assert int(np.argmax(np.abs(res_imp.audio[:, 0]))) == 137
    assert float(np.max(np.abs(res_imp.audio - imp))) == 0.0
    rng = np.random.default_rng(42)
    white = rng.standard_normal((1024, 2)) * 0.1
    white *= 0.5 / float(np.max(np.abs(white)))
    res_neutral = sum_tracks_for_monitoring([white], target_peak_db=-1.0, max_boost_db=0.0)
    assert res_neutral.applied_gain_db == 0.0
    assert float(np.max(np.abs(res_neutral.audio - white))) == 0.0

    # All-mono mismatched lengths and zero-length arrays
    res_mono = sum_tracks_for_monitoring([np.full(50, 0.2), np.full(100, 0.2)], max_boost_db=0.0)
    assert res_mono.audio.ndim == 1 and res_mono.audio.shape == (100,) and res_mono.audio.flags.c_contiguous
    empty = sum_tracks_for_monitoring([np.zeros((0, 2), dtype=np.float64)])
    assert empty.audio.shape == (0, 2) and empty.raw_peak == 0.0 and empty.applied_gain_db == 0.0

    # Guard rejections for bad shapes, non-finite inputs, overflow, and out-of-range dB args
    with pytest.raises(ValueError, match="At least one"):
        sum_tracks_for_monitoring([])
    with pytest.raises(ValueError, match="1-D or 2-D"):
        sum_tracks_for_monitoring([np.zeros((4, 2, 2))])
    with pytest.raises(ValueError, match="non-finite"):
        sum_tracks_for_monitoring([np.array([0.0, float("nan")])])
    with pytest.raises(ValueError, match="non-finite"):
        sum_tracks_for_monitoring([np.array([0.0, float("inf")])])
    with pytest.raises(ValueError, match="overflowed"):
        sum_tracks_for_monitoring([np.full(8, 1e308), np.full(8, 1e308)])
    for kwargs in (
        {"pan_law_db": 3.0},
        {"pan_law_db": -90.0},
        {"target_peak_db": 1.0},
        {"target_peak_db": -320.0},
        {"max_boost_db": -1.0},
        {"max_boost_db": 7000.0},
        {"boost_floor_db": 1.0},
    ):
        with pytest.raises(ValueError):
            sum_tracks_for_monitoring([np.zeros(8)], **kwargs)

    assert parse_monitor_pan_law_db("0") == 0.0
    assert parse_monitor_pan_law_db("-3") == -3.0
    assert parse_monitor_pan_law_db(-6.0) == -6.0
    assert parse_monitor_pan_law_db("invalid") == float(DEFAULT_MONITOR_PAN_LAW)
    assert format_monitor_pan_law_choice(-6.0) == "-6"
    assert format_monitor_pan_law_choice(0.0) == "0"
    assert format_monitor_pan_law_choice("bad") == DEFAULT_MONITOR_PAN_LAW
