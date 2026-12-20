"""Mix-grade DSP tests for ClippingDetector and analyze_clipping_and_overs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import analyze_clipping_and_overs, load_track
from sessionpreplib.detectors import default_detectors
from sessionpreplib.detectors.clipping import ClippingDetector
from sessionpreplib.models import SessionContext, Severity, TrackContext
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors import default_processors
from sessionpreplib.repair_verification import CheckOutcome, RepairVerification, detector_check


def _run_detector(
    samples: np.ndarray,
    *,
    subtype: str | None = "FLOAT",
    sr: int = 48000,
    consecutive: int = 3,
    max_ranges: int = 10,
):
    channels = samples.shape[1] if samples.ndim == 2 else 1
    track = TrackContext(
        filename="test.wav",
        filepath="test.wav",
        audio_data=samples,
        samplerate=sr,
        channels=channels,
        bitdepth="32-bit float",
        duration_sec=samples.shape[0] / sr,
        total_samples=samples.shape[0],
        subtype=subtype or "",
    )
    det = ClippingDetector()
    det.configure({"clip_consecutive": consecutive, "clip_report_max_ranges": max_ranges})
    return det.analyze(track)


_SMOOTH_SUBTYPE_FREQS = [
    (sub, f)
    for sub in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")
    for f in ((20.0, 40.0, 80.0) if sub == "PCM_16" else (5.0, 10.0, 20.0, 40.0, 80.0))
]


@pytest.mark.parametrize("sr", [44100, 48000, 96000, 192000])
@pytest.mark.parametrize(("subtype", "freq_hz"), _SMOOTH_SUBTYPE_FREQS)
def test_smooth_full_scale_low_frequency_sine_has_no_false_clipping(tmp_path, sr, subtype, freq_hz):
    """Normalized 0 dBFS (and PCM_16 sub-rail) smooth low-frequency sines must not false-trigger."""
    n = max(4096, sr // 4)
    t = np.arange(n, dtype=np.float64) / sr
    amps = (32765.0 / 32768.0, 32767.0 / 32768.0) if subtype == "PCM_16" else (
        (8388607.0 / 8388608.0,) if subtype == "PCM_24" else (1.0,)
    )
    det = ClippingDetector()
    det.configure({})
    for amp in amps:
        sine = amp * np.sin(2.0 * np.pi * freq_hz * t + 0.123)
        path = tmp_path / f"sine_{subtype}_{sr}_{int(freq_hz)}_{int(amp * 1e6)}.wav"
        sf.write(path, sine, sr, subtype=subtype)
        res = det.analyze(load_track(str(path)))
        assert res.severity == Severity.CLEAN, (subtype, sr, freq_hz, amp, res.summary)
        assert res.data["is_clipped"] is False
        assert res.data["runs"] == 0
        assert res.data["float_over_0dbfs"] is False
        assert res.issues == []


@pytest.mark.parametrize("sr", [48000, 96000, 192000])
@pytest.mark.parametrize("freq_hz", [10.0, 20.0, 65.0])
@pytest.mark.parametrize("over_db", [0.01, 1.5])
def test_smooth_float_peak_above_zero_dbfs_reports_info_not_clipping(tmp_path, sr, freq_hz, over_db):
    """Smooth unclipped 32-bit float waves above 0 dBFS must report Severity.INFO, not PROBLEM."""
    t = np.arange(sr // 2, dtype=np.float64) / sr
    gain = 10.0 ** (over_db / 20.0)
    wave = -gain * np.sin(2.0 * np.pi * freq_hz * t + 0.123)
    path = tmp_path / f"float_over_{sr}_{int(freq_hz)}_{int(over_db * 100)}.wav"
    sf.write(path, wave.astype(np.float32), sr, subtype="FLOAT")
    det = ClippingDetector()
    det.configure({})
    res = det.analyze(load_track(str(path)))
    assert res.severity == Severity.INFO
    assert res.data["is_clipped"] is False
    assert res.data["runs"] == 0
    assert res.data["float_over_0dbfs"] is True
    assert res.data["float_over_runs"] > 0
    assert res.data["float_over_peak_db"] == pytest.approx(over_db, abs=0.05)
    assert all(i.severity == Severity.INFO and i.label == "float > 0 dBFS" for i in res.issues)


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "PCM_32", "FLOAT"])
@pytest.mark.parametrize("over_db", [0.05, 0.5, 4.0])
def test_hard_clipped_sine_reports_exact_problem_runs_across_subtypes(tmp_path, subtype, over_db):
    """Genuine flat-topped hard clipping from +0.05 dB to +4.0 dB flags PROBLEM with exact half-cycle count."""
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    clipped = np.clip((10.0 ** (over_db / 20.0)) * np.sin(2.0 * np.pi * 100.0 * t), -1.0, 1.0)
    path = tmp_path / f"clipped_{subtype}_{int(over_db * 100)}.wav"
    sf.write(path, clipped, sr, subtype=subtype)
    det = ClippingDetector()
    det.configure({})
    res = det.analyze(load_track(str(path)))
    assert res.severity == Severity.PROBLEM
    assert res.data["is_clipped"] is True
    assert res.data["runs"] == 50
    assert all(i.severity == Severity.PROBLEM and i.label == "clipping" for i in res.issues)


@pytest.mark.parametrize("consecutive", [3, 2, 1])
@pytest.mark.parametrize("subtype", ["FLOAT", "DOUBLE"])
def test_clip_consecutive_is_monotonic_on_boosted_float_plateaus(consecutive, subtype):
    """Lowering clip_consecutive (3 -> 2 -> 1) must never miss boosted >0 dBFS flat-topped plateaus."""
    x = np.zeros(200, dtype=np.float64)
    plateau = 10.0 ** (2.0 / 20.0)
    x[40:50] = np.linspace(0.5, plateau, 10, endpoint=False)
    x[50:56] = plateau
    x[56:66] = np.linspace(plateau, 0.5, 10, endpoint=False)[1:].tolist() + [0.5]
    res = _run_detector(x, subtype=subtype, consecutive=consecutive)
    assert res.severity == Severity.PROBLEM
    assert res.data["is_clipped"] is True
    assert res.data["runs"] == 1
    assert [(i.sample_start, i.sample_end) for i in res.issues] == [(50, 55)]
    assert res.data["float_over_runs"] == 0


@pytest.mark.parametrize("consecutive", [3, 2, 1])
@pytest.mark.parametrize("subtype", ["PCM_24", "PCM_32"])
def test_clip_consecutive_is_monotonic_on_upconverted_16bit_clipping(consecutive, subtype):
    """16-bit clipped tracks upconverted to 24/32-bit remain PROBLEM across consecutive=3, 2, and 1."""
    x = np.zeros(200, dtype=np.float64)
    x[50:56] = 32767.0 / 32768.0
    res = _run_detector(x, subtype=subtype, consecutive=consecutive)
    assert res.severity == Severity.PROBLEM
    assert res.data["is_clipped"] is True
    assert [(i.sample_start, i.sample_end) for i in res.issues] == [(50, 55)]


@pytest.mark.parametrize("sr", [48000, 96000, 192000])
@pytest.mark.parametrize("freq_hz", [20.0, 40.0, 60.0])
@pytest.mark.parametrize("over_db", [0.005, 0.01, 0.1, 1.5])
def test_single_sample_threshold_never_false_triggers_on_smooth_float_crossings(sr, freq_hz, over_db):
    """With clip_consecutive=1, smooth low-frequency float crossings stay INFO; isolated 1.0 pin flags PROBLEM."""
    t = np.arange(sr // 2, dtype=np.float64) / sr
    y = ((10.0 ** (over_db / 20.0)) * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32).astype(np.float64)
    res = _run_detector(y, subtype="FLOAT", sr=sr, consecutive=1)
    assert res.severity == Severity.INFO
    assert res.data["runs"] == 0
    assert res.data["float_over_runs"] > 0


def test_single_sample_threshold_catches_isolated_rail_pin():
    """With clip_consecutive=1, an isolated 1.0 touch (not crossing into >0 dBFS) flags PROBLEM."""
    isolated = np.array([0.0, 0.8, 1.0, 0.8, 0.0], dtype=np.float64)
    res_pin = _run_detector(isolated, subtype="FLOAT", consecutive=1)
    assert res_pin.severity == Severity.PROBLEM
    assert res_pin.data["runs"] == 1
    assert [(i.sample_start, i.sample_end) for i in res_pin.issues] == [(2, 2)]


def test_tpdf_dithered_jittered_and_bus_noisy_hard_clips_are_detected_without_fragmentation():
    """TPDF/HP-TPDF dithered PCM_24/PCM_16 clips, 0.5-ULP float jitter, and -144 dBFS noisy flats all flag PROBLEM."""
    rng = np.random.default_rng(12345)
    for sub, bits in (("PCM_24", 24), ("PCM_16", 16)):
        lsb = 1.0 / (1 << (bits - 1))
        # Continuous 100 Hz +4 dB clipped sine with ±1 LSB TPDF dither -> exact 50 non-fragmented runs
        t = np.arange(12000, dtype=np.float64) / 48000.0
        raw = np.clip((10.0 ** (4.0 / 20.0)) * np.sin(2.0 * np.pi * 100.0 * t), -1.0, 1.0 - lsb)
        tpdf = (rng.random(raw.size) - rng.random(raw.size)) * lsb
        q = np.clip(np.round((raw + tpdf) / lsb), -(1 << (bits - 1)), (1 << (bits - 1)) - 1) * lsb
        res_sine = _run_detector(q, subtype=sub)
        assert res_sine.severity == Severity.PROBLEM
        assert res_sine.data["runs"] == 50

        # Short 4-sample HP-TPDF (±2 LSB) hard clip at rail -> detected consistently
        hp_hits = 0
        for _ in range(50):
            x = np.zeros(100, dtype=np.float64)
            hp = 2.0 * (rng.random(4) - rng.random(4)) * lsb
            x[40:44] = np.clip(np.round((1.0 + hp) / lsb), -(1 << (bits - 1)), (1 << (bits - 1)) - 1) * lsb
            if _run_detector(x, subtype=sub).severity == Severity.PROBLEM:
                hp_hits += 1
        assert hp_hits == 50

    # Alternating 0.5-ULP float32 jitter + -144 dBFS Gaussian bus noise on a 10-sample flat plateau
    jitter = np.zeros(200, dtype=np.float64)
    jitter[50:60] = [1.0 if i % 2 == 0 else float(np.float32(1.0) - np.float32(5.96e-8)) for i in range(10)]
    assert _run_detector(jitter, subtype="FLOAT").severity == Severity.PROBLEM

    noisy = np.zeros(200, dtype=np.float64)
    noisy[50:60] = 1.0 + rng.normal(0.0, 10.0 ** (-144.0 / 20.0), 10)
    assert _run_detector(noisy, subtype="FLOAT").severity == Severity.PROBLEM


def test_ramp_polarity_and_slow_monotonic_drift_behavior():
    """Ramp-in/out bounds are exact; Nyquist polarity alternation and ultra-slow monotonic drifts stay CLEAN."""
    ramp_rail = np.zeros(100, dtype=np.float64)
    ramp_rail[20:27] = [0.99992, 0.99996, 1.0, 1.0, 1.0, 0.99996, 0.99992]
    res_rail = _run_detector(ramp_rail, subtype="PCM_24")
    assert res_rail.severity == Severity.PROBLEM
    assert [(i.sample_start, i.sample_end) for i in res_rail.issues] == [(22, 24)]

    # Slow ramp (2e-6/sample) into a 10-sample -144 dBFS noisy plateau must isolate cleanly.
    rng = np.random.default_rng(19)
    slow_in = np.linspace(0.9999, 1.0, 51)[:-1]
    slow_out = np.linspace(1.0, 0.9999, 51)[1:]
    noisy_flat = 1.0 + rng.normal(0.0, 10.0 ** (-144.0 / 20.0), 10)
    slow_clipped = np.concatenate([np.zeros(50), slow_in, noisy_flat, slow_out, np.zeros(50)])
    res_slow = _run_detector(slow_clipped, subtype="FLOAT")
    assert res_slow.severity == Severity.PROBLEM
    assert [(i.sample_start, i.sample_end) for i in res_slow.issues] == [(100, 109)]

    # FLOAT k=2 linear-ramp 2-sample rail clip must be caught at exact (22, 23).
    ramp2 = np.zeros(100, dtype=np.float64)
    ramp2[20:26] = [0.99992, 0.99996, 1.0, 1.0, 0.99996, 0.99992]
    res_r2 = _run_detector(ramp2, subtype="FLOAT", consecutive=2)
    assert res_r2.severity == Severity.PROBLEM
    assert [(i.sample_start, i.sample_end) for i in res_r2.issues] == [(22, 23)]

    alt = np.array([0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0], dtype=np.float64)
    assert _run_detector(alt, subtype="PCM_24").severity == Severity.CLEAN

    for count, step in ((500, 5.0e-11), (200, 1.0e-7), (200_000, 5.0e-11)):
        drift = np.zeros(count + 100, dtype=np.float64)
        drift[50 : 50 + count] = 0.99991 + np.arange(count, dtype=np.float64) * step
        assert _run_detector(drift, subtype="FLOAT").severity == Severity.CLEAN


def test_realistic_noisy_smooth_bass_stems_never_false_trigger_clipping():
    """Realistic 808 bass stems with pink noise (-96..-72 dBFS) and smooth sines with white noise stay unclipped."""
    rng = np.random.default_rng(42)

    def _pink(n: int) -> np.ndarray:
        w = rng.standard_normal(n)
        spec = np.fft.rfft(w)
        freqs = np.fft.rfftfreq(n)
        freqs[0] = 1.0
        spec /= np.sqrt(freqs)
        out = np.fft.irfft(spec, n)
        return out / np.sqrt(np.mean(out * out))

    for sr in (48000, 96000):
        t = np.arange(sr, dtype=np.float64) / sr
        env = np.exp(-3.0 * t) * (1.0 - np.exp(-200.0 * t))
        for freq_hz in (30.0, 45.0, 60.0):
            for ndb in (-96, -84, -72):
                pn = _pink(sr) * (10.0 ** (ndb / 20.0))
                for pk_db in (0.0, 1.5, 3.0):
                    raw = env * np.sin(2.0 * np.pi * freq_hz * t)
                    raw = raw / np.max(np.abs(raw)) + pn
                    sig = (raw / np.max(np.abs(raw)) * (10.0 ** (pk_db / 20.0))).astype(np.float32)
                    res = _run_detector(sig, subtype="FLOAT", sr=sr)
                    assert res.data["is_clipped"] is False, (sr, freq_hz, ndb, pk_db)
                    assert res.severity == (Severity.INFO if pk_db > 0.0 else Severity.CLEAN)

    for sub in ("FLOAT", "DOUBLE", "PCM_24", "PCM_32", "PCM_16"):
        for sr in (44100, 48000, 96000, 192000):
            n = sr // 2
            t = np.arange(n, dtype=np.float64) / sr
            for freq_hz in (20.0, 40.0, 80.0):
                for ndb in (-110, -100, -90, -80, -70):
                    raw = np.sin(2.0 * np.pi * freq_hz * t + 0.123) + rng.normal(0.0, 10.0 ** (ndb / 20.0), n)
                    raw /= np.max(np.abs(raw))
                    if sub == "PCM_16":
                        x = np.round(raw * 32767.0) / 32768.0
                    elif sub == "PCM_24":
                        x = np.round(raw * 8388607.0) / 8388608.0
                    elif sub == "PCM_32":
                        x = np.round(raw * 2147483647.0) / 2147483648.0
                    elif sub == "FLOAT":
                        x = (raw * (10.0 ** (1.5 / 20.0))).astype(np.float32)
                    else:
                        x = raw * (10.0 ** (1.5 / 20.0))
                    res = _run_detector(x, subtype=sub, sr=sr)
                    assert res.data["is_clipped"] is False, (sub, sr, freq_hz, ndb)


def test_long_pcm16_hard_clips_pinned_tanh_boundary_cos_and_sub_1hz_float():
    """Long 75-209-sample PCM_16 clips, pinned tanh(10..20), t=0 cos, 0.5 Hz float, and NaN shoulders behave accurately."""
    for sr, freq_hz, db, expected in (
        (192000, 20.0, 0.01, 10),
        (192000, 20.0, 0.02, 10),
        (96000, 20.0, 0.01, 10),
        (192000, 40.0, 0.01, 20),
    ):
        t = np.arange(sr // 4, dtype=np.float64) / sr
        xc = np.clip(np.round((10.0 ** (db / 20.0)) * np.sin(2.0 * np.pi * freq_hz * t) * 32768.0), -32768, 32767) / 32768.0
        res = _run_detector(xc, subtype="PCM_16", sr=sr)
        assert res.severity == Severity.PROBLEM and res.data["runs"] == expected

    t48 = np.arange(48000, dtype=np.float64) / 48000.0
    assert _run_detector(np.tanh(4.0 * np.sin(2.0 * np.pi * 100.0 * t48)), subtype="FLOAT").severity == Severity.CLEAN
    for drive in (6.0, 8.0, 10.0, 12.0, 20.0):
        xt = np.tanh(drive * np.sin(2.0 * np.pi * 100.0 * t48))
        r_f64 = _run_detector(xt, subtype="FLOAT")
        r_f32 = _run_detector(xt.astype(np.float32), subtype="FLOAT")
        r_dbl = _run_detector(xt, subtype="DOUBLE")
        r_24 = _run_detector(np.clip(np.round(xt * 8388608.0), -8388608, 8388607) / 8388608.0, subtype="PCM_24")
        r_16 = _run_detector(np.clip(np.round(xt * 32768.0), -32768, 32767) / 32768.0, subtype="PCM_16")
        for res_t in (r_f64, r_f32, r_dbl, r_24, r_16):
            assert res_t.severity == Severity.PROBLEM and res_t.data["runs"] == 200, drive

    for sr in (48000, 192000):
        tc = np.arange(sr // 2, dtype=np.float64) / sr
        cos16 = np.round((32767.0 / 32768.0) * np.cos(2.0 * np.pi * 20.0 * tc) * 32768.0) / 32768.0
        assert _run_detector(cos16, subtype="PCM_16", sr=sr).severity == Severity.CLEAN

    t05 = np.arange(48000 * 2, dtype=np.float64) / 48000.0
    assert _run_detector(np.sin(2.0 * np.pi * 0.5 * t05).astype(np.float32), subtype="FLOAT").severity == Severity.CLEAN
    res05 = _run_detector(((10.0 ** (1.5 / 20.0)) * np.sin(2.0 * np.pi * 0.5 * t05)).astype(np.float32), subtype="FLOAT")
    assert res05.severity == Severity.INFO and res05.data["is_clipped"] is False

    # NaN outer shoulder must never falsely classify an adjacent clip as smooth.
    nan_sh = np.zeros(40, dtype=np.float64)
    nan_sh[18:24] = [1.0 - 2.0e-5, np.nan, 1.0, 1.0, 1.0 - 1.0e-5, 1.0 - 2.0e-5]
    dsp_nan = analyze_clipping_and_overs(nan_sh, 2, subtype="FLOAT")
    assert (20, 21, None) in dsp_nan.clip_ranges


def test_broadband_clipped_mixes_2nd_harmonic_pcm16_and_extreme_scale_overflow():
    """Broadband mixes clipped +0.05..+1.0 dB flag accurately; 2nd-harmonic PCM_16 stays CLEAN; 1e160 has zero overflow."""
    import warnings

    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    rng = np.random.default_rng(12345)

    spec_hh = np.fft.rfft(rng.standard_normal(sr))
    spec_hh[np.fft.rfftfreq(sr, 1.0 / sr) < 4000.0] = 0.0
    hihat = np.fft.irfft(spec_hh, sr)
    hihat /= np.max(np.abs(hihat))

    spec_pk = np.fft.rfft(rng.standard_normal(sr))
    freqs = np.fft.rfftfreq(sr)
    freqs[0] = 1.0
    spec_pk /= np.sqrt(freqs)
    pink = np.fft.irfft(spec_pk, sr)
    pink /= np.max(np.abs(pink))

    for tex, tdb, cdb in ((hihat, -30.0, 0.20), (hihat, -40.0, 0.05), (pink, -40.0, 0.05), (hihat, -24.0, 1.00)):
        base = np.sin(2.0 * np.pi * 60.0 * t + 0.123) + (10.0 ** (tdb / 20.0)) * tex
        base /= np.max(np.abs(base))
        for sub, den, pl in (("PCM_24", 8388608.0, 8388607.0 / 8388608.0), ("PCM_16", 32768.0, 32767.0 / 32768.0), ("FLOAT", 0.0, 1.0)):
            clipped = np.clip((10.0 ** (cdb / 20.0)) * base, -1.0, pl)
            xc = (
                np.clip(np.round(clipped * den), -den, den - 1.0) / den
                if den > 0.0
                else clipped.astype(np.float32).astype(np.float64)
            )
            res = _run_detector(xc, subtype=sub, sr=sr)
            assert res.severity == Severity.PROBLEM and res.data["runs"] > 0, (sub, tdb, cdb)

    # Smooth asymmetric 2nd-harmonic PCM_16 bass must remain CLEAN (cubic crest term models even-harmonic skew).
    for h2 in (0.15, 0.25, 0.35):
        w2 = np.sin(2.0 * np.pi * 40.0 * t) + h2 * np.sin(2.0 * np.pi * 80.0 * t)
        x16 = np.round((w2 / np.max(np.abs(w2))) * 32767.0) / 32768.0
        assert _run_detector(x16, subtype="PCM_16", sr=sr).severity == Severity.CLEAN

    # Extreme finite float64 scale (1e160..1e305) passed directly must detect all clips with zero overflow warnings.
    t_short = np.arange(4096, dtype=np.float64) / sr
    for amp in (1e160, 1e200, 1e305):
        w_clip = np.clip(1.5 * amp * np.sin(2.0 * np.pi * 100.0 * t_short), -amp, amp)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dsp_ext = analyze_clipping_and_overs(w_clip, 3, subtype="FLOAT")
        assert dsp_ext.clip_runs == 17 and not caught


def test_reconcile_repaired_clipping_reflects_post_repair_float_overs_strictly(tmp_path):
    """Reconciliation keeps permanent clipping from orig while taking float_over_* strictly from corr."""
    from sessionpreplib.models import DetectorResult, IssueLocation

    orig = DetectorResult(
        detector_id="clipping", severity=Severity.PROBLEM, summary="clipping detected (1 clipped range)",
        data={
            "is_clipped": True, "runs": 1, "ranges": [(10, 15, None)], "affected_channels": [0],
            "float_over_0dbfs": True, "float_over_runs": 12, "float_over_ranges": [(50, 60, None)],
            "float_over_peak_db": 3.25,
        },
        issues=[IssueLocation(sample_start=10, sample_end=15, channel=None, severity=Severity.PROBLEM, label="clipping", description="clipping")],
    )
    corr_cleared = DetectorResult(
        detector_id="clipping", severity=Severity.CLEAN, summary="no clipping",
        data={"is_clipped": False, "runs": 0, "ranges": [], "float_over_0dbfs": False, "float_over_runs": 0},
    )
    rec_cleared = RepairVerification._reconcile_repaired_clipping(orig, corr_cleared)
    assert rec_cleared is not None and rec_cleared.severity == Severity.PROBLEM
    assert rec_cleared.data["is_clipped"] is True and rec_cleared.data["runs"] == 1
    assert rec_cleared.data["float_over_0dbfs"] is False
    assert rec_cleared.data["float_over_runs"] == 0
    assert "float_over_peak_db" not in rec_cleared.data

    corr_reduced = DetectorResult(
        detector_id="clipping", severity=Severity.INFO, summary="peaks above 0 dBFS",
        data={
            "is_clipped": False, "runs": 0, "ranges": [], "float_over_0dbfs": True,
            "float_over_runs": 2, "float_over_ranges": [(80, 85, None)], "float_over_peak_db": 0.8,
        },
    )
    rec_reduced = RepairVerification._reconcile_repaired_clipping(orig, corr_reduced)
    assert rec_reduced is not None and rec_reduced.severity == Severity.PROBLEM
    assert rec_reduced.data["is_clipped"] is True and rec_reduced.data["runs"] == 1
    assert rec_reduced.data["float_over_0dbfs"] is True
    assert rec_reduced.data["float_over_runs"] == 2
    assert rec_reduced.data["float_over_peak_db"] == pytest.approx(0.8)

    # End-to-end Pipeline + dc_remove on a float track with both hard clip and DC-biased >0 dBFS peaks:
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    mixed = 0.5 + 0.7 * np.sin(2.0 * np.pi * 100.0 * t)
    mixed[10000:10010] = -1.0
    path = tmp_path / "mixed_clip_and_over.wav"
    sf.write(path, mixed.astype(np.float32), sr, subtype="FLOAT")
    track = load_track(str(path))
    track.repair_overrides["dc_remove"] = True
    pipeline = Pipeline(default_detectors(), default_processors(), {}, max_workers=1)
    session = SessionContext([track], {})
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    chk = detector_check(track, "clipping")
    assert chk.original is not None and chk.corrected is not None
    assert chk.original.data["float_over_runs"] > 20
    assert chk.corrected.severity == Severity.PROBLEM and chk.corrected.data["is_clipped"] is True
    assert chk.corrected.data["float_over_runs"] < chk.original.data["float_over_runs"]


def test_musical_non_clipping_signals_and_adjacent_opposite_polarity_overs():
    """Soft-clip tanh, brickwall ceilings below 0 dBFS, white noise, ISP, and opposite-polarity overs behave cleanly."""
    rng = np.random.default_rng(7)
    t = np.arange(48000, dtype=np.float64) / 48000.0
    assert _run_detector(np.tanh(4.0 * np.sin(2.0 * np.pi * 100.0 * t)), subtype="FLOAT").severity == Severity.CLEAN
    for ceil_db in (-0.3, -0.1, -0.01):
        c = 10.0 ** (ceil_db / 20.0)
        assert _run_detector(np.clip(2.0 * np.sin(2.0 * np.pi * 100.0 * t), -c, c), subtype="FLOAT").severity == Severity.CLEAN
    isp = np.sin(2.0 * np.pi * 0.25 * np.arange(1000) + math.pi / 4.0)
    assert _run_detector(isp, subtype="PCM_24").severity == Severity.CLEAN

    noise_over = rng.normal(0.0, 0.35, 48000)
    noise_over = noise_over / np.max(np.abs(noise_over)) * (10.0 ** (3.0 / 20.0))
    res_noise = _run_detector(noise_over, subtype="FLOAT")
    assert res_noise.severity == Severity.INFO and res_noise.data["is_clipped"] is False

    # Adjacent opposite-polarity flat clip (+1.5) and smooth float over (-2.0, -1.2) must both register.
    opp = np.zeros(100, dtype=np.float64)
    opp[20:23] = 1.5
    opp[23:25] = [-2.0, -1.2]
    dsp_opp = analyze_clipping_and_overs(opp, 3, subtype="FLOAT")
    assert dsp_opp.clip_runs == 1 and dsp_opp.clip_ranges == [(20, 22, None)]
    assert dsp_opp.float_over_runs == 1
    assert dsp_opp.float_over_peak_linear == pytest.approx(2.0)


@pytest.mark.parametrize("repair_key", ["dc_remove", "low_cut", "ultrasonic"])
def test_linear_repair_filters_never_clear_or_downgrade_permanent_source_clipping(tmp_path, repair_key):
    """DC removal, Subsonic HPF, and Ultrasonic LPF must never mark permanent clipping RESOLVED or unclipped INFO."""
    sr = 96000 if repair_key == "ultrasonic" else 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    if repair_key == "dc_remove":
        sig = np.clip(0.8 * np.sin(2.0 * np.pi * 100.0 * t) + 0.35, -1.0, 1.0)
    else:
        sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        sig[10000:10020] = 1.0
    path = tmp_path / f"clipped_{repair_key}.wav"
    sf.write(path, sig, sr, subtype="PCM_24")
    track = load_track(str(path))
    track.repair_overrides[repair_key] = True
    pipeline = Pipeline(default_detectors(), default_processors(), {}, max_workers=1)
    session = SessionContext([track], {})
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)

    chk = detector_check(track, "clipping")
    assert chk.original is not None and chk.original.severity == Severity.PROBLEM
    assert chk.corrected is not None and chk.corrected.severity == Severity.PROBLEM
    assert chk.corrected.data["is_clipped"] is True
    assert chk.corrected.data["runs"] == chk.original.data["runs"]
    assert chk.outcome == CheckOutcome.REMAINING


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_samples_flagged_by_dsp_helper_and_rejected_by_detector(bad_value):
    """Stateless analyze_clipping_and_overs flags NaN/Inf safely; ClippingDetector rejects non-finite tracks."""
    x = np.full(100, 0.1, dtype=np.float64)
    x[42] = bad_value
    dsp_res = analyze_clipping_and_overs(x, 3, subtype="FLOAT")
    assert dsp_res.clip_runs == 1 and dsp_res.clip_ranges == [(42, 42, None)]
    assert dsp_res.float_over_runs == 0
    with pytest.raises(ValueError, match="non-finite"):
        _run_detector(x, subtype="FLOAT")


def test_stereo_symmetry_float32_parity_and_cache_version_invalidation(tmp_path):
    """L<->R swap symmetry, float32 vs float64 parity, empty input, and settings_key v9 invalidation."""
    from sessionpreplib.detector import TrackDetector
    from sessionpreplib.models import DetectorResult
    from sessionpreplib.repair_verification import _digest

    empty = analyze_clipping_and_overs(np.empty((0, 2), dtype=np.float64), 3, subtype="FLOAT")
    assert empty.clip_runs == 0 and empty.float_over_runs == 0

    stereo = np.zeros((200, 2), dtype=np.float64)
    stereo[30:35, 1] = -1.0
    stereo[100:111, 0] = (10.0 ** (2.5 / 20.0)) * np.sin(np.linspace(0.0, math.pi, 11))
    r_lr = analyze_clipping_and_overs(stereo, 3, subtype="FLOAT")
    r_rl = analyze_clipping_and_overs(stereo[:, ::-1], 3, subtype="FLOAT")
    r_f32 = analyze_clipping_and_overs(stereo.astype(np.float32), 3, subtype="FLOAT")
    assert r_lr.clip_channels == [1] and r_rl.clip_channels == [0]
    assert r_lr.float_over_channels == [0] and r_rl.float_over_channels == [1]
    assert r_lr.clip_runs == r_rl.clip_runs == r_f32.clip_runs == 1
    assert r_lr.float_over_runs == r_rl.float_over_runs == r_f32.float_over_runs == 1

    track_detectors = [d for d in default_detectors() if isinstance(d, TrackDetector)]
    for det in track_detectors:
        det.configure({})
    verif = RepairVerification(track_detectors, {})
    old_v8 = _digest([8, [(d.id, type(d).__module__, type(d).__qualname__, d.depends_on) for d in verif.detectors], {}])
    assert verif.settings_key != old_v8

    # Stale v8 cached PROBLEM verdict on an unclipped float > 0 dBFS track must invalidate and refresh to INFO.
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    smooth_over = (10.0 ** (1.4 / 20.0)) * np.sin(2.0 * np.pi * 60.0 * t)
    # Known-bad magnitude-only reference (|x| >= 0.9999 for >= 3 samples) false-triggers on this smooth wave.
    naive_runs = np.sum(np.abs(smooth_over) >= 0.9999)
    assert naive_runs > 100
    wav_path = tmp_path / "float_over_v8.wav"
    sf.write(wav_path, smooth_over, sr, subtype="FLOAT")
    track = load_track(str(wav_path))
    track.detector_analysis_key = old_v8
    track.detector_results["clipping"] = DetectorResult(
        detector_id="clipping", severity=Severity.PROBLEM, summary="stale v8 clipping",
        data={"is_clipped": True, "runs": 10, "ranges": []},
    )
    verif.complete_original(track)
    assert track.detector_analysis_key != old_v8
    refreshed = track.detector_results["clipping"]
    assert refreshed.severity == Severity.INFO
    assert refreshed.data["is_clipped"] is False
    assert refreshed.data["float_over_0dbfs"] is True


def test_summary_and_report_cards_separate_float_overs_from_digital_clipping():
    """Float > 0 dBFS uses its own summary title and headroom hint even under clipping_report_as='problem'."""
    from sessionprepgui.detail.report_cards import build_card_metrics_line, build_card_scope_pill
    from sessionpreplib.summary import build_diagnostic_summary

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    wave = (10.0 ** (1.4 / 20.0)) * np.sin(2.0 * np.pi * 60.0 * t)
    res = _run_detector(wave, subtype="FLOAT", sr=sr)
    track = TrackContext(
        filename="Key Bass.wav", filepath="Key Bass.wav", audio_data=wave,
        samplerate=sr, channels=1, bitdepth="32-bit float",
        duration_sec=len(wave) / sr, total_samples=len(wave),
        subtype="FLOAT", status="OK", detector_results={"clipping": res},
    )
    det_default = ClippingDetector()
    det_default.configure({})
    summary = build_diagnostic_summary(SessionContext(tracks=[track], config={}, detectors=[det_default]))
    assert summary["problems"] == []
    info_groups = [g for g in summary["information"] if g.get("detector_id") == "clipping"]
    assert len(info_groups) == 1
    assert info_groups[0]["title"] == "Float peaks above 0 dBFS"
    assert "reprint" not in (info_groups[0].get("hint") or "").lower()
    assert "Clip Gain" in (info_groups[0].get("hint") or "")
    assert any(g.get("title") == "No digital clipping detected" for g in summary["clean"])

    det_escalated = ClippingDetector()
    det_escalated.configure({"clipping_report_as": "problem"})
    summary_prob = build_diagnostic_summary(SessionContext(tracks=[track], config={}, detectors=[det_escalated]))
    prob_groups = [g for g in summary_prob["problems"] if g.get("detector_id") == "clipping"]
    assert len(prob_groups) == 1
    assert prob_groups[0]["title"] == "Float peaks above 0 dBFS"
    assert "reprint" not in (prob_groups[0].get("hint") or "").lower()
    assert "Clip Gain" in (prob_groups[0].get("hint") or "")

    assert "ranges" in build_card_scope_pill("clipping", res, track)
    assert "Unclipped float peaks up to +1.4 dBFS" in build_card_metrics_line("clipping", res, track, {}, res.summary)
