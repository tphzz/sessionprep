"""Unit tests for pure-DSP Strip Silence engine (sessionpreplib.strip_silence)."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.strip_silence import (
    STRIP_ALL_SILENT_KEEP_WHOLE,
    STRIP_ALL_SILENT_SKIP_EMPTY,
    STRIP_OVERRIDE_CUSTOM,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_FORCE_ON,
    STRIP_REF_POST_GAIN,
    STRIP_REF_RAW,
    STRIP_SCOPE_ALL_TRACKS,
    STRIP_SCOPE_GROUP_OPT_IN,
    STRIP_SCOPE_OFF,
    StripPeakEnvelope,
    StripSilenceParams,
    compute_peak_envelope,
    compute_peak_envelope_for_file,
    compute_strip_regions_for_file,
    compute_strip_regions_from_envelope,
    default_group_strip_silence,
    resolve_track_strip_decision,
)


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _make_burst_signal(
    sr: int,
    total_sec: float,
    bursts_sec: list[tuple[float, float, float]],
    *,
    channels: int = 1,
) -> np.ndarray:
    n = int(round(sr * total_sec))
    out = np.zeros((n, channels), dtype=np.float32) if channels > 1 else np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    tone = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    for start_s, end_s, level_db in bursts_sec:
        i0, i1 = int(round(start_s * sr)), int(round(end_s * sr))
        amp = _db_to_lin(level_db)
        if channels == 1:
            out[i0:i1] = tone[i0:i1] * amp
        else:
            out[i0:i1, :] = (tone[i0:i1] * amp)[:, None]
    return out


def test_strip_silence_cuts_long_gaps_and_bridges_short_gaps():
    sr = 48000
    # 3 bursts: gap1 = 0.5 s (< 1.5 s min -> bridged!), gap2 = 2.0 s (>= 1.5 s min -> cut!)
    audio = _make_burst_signal(
        sr, 6.0,
        [(0.5, 1.0, -12.0), (1.5, 2.0, -12.0), (4.0, 5.0, -12.0)],
    )
    env = compute_peak_envelope(audio, sr, block_ms=1.0)
    params = StripSilenceParams(
        threshold_db=-60.0,
        min_strip_duration_ms=1500.0,
        start_pad_ms=25.0,
        end_pad_ms=100.0,
        micro_fade_ms=3.0,
    )
    res = compute_strip_regions_from_envelope(env, params)
    assert not res.all_below_threshold
    assert not res.kept_whole_fallback
    assert len(res.regions) == 2

    # Region 1 bridges [0.5..1.0] and [1.5..2.0] with 25 ms start pad & 100 ms end pad -> [0.475..2.100]
    r0, r1 = res.regions
    assert abs(r0.start_sample - int(0.475 * sr)) <= 48
    assert abs(r0.end_sample - int(2.100 * sr)) <= 48
    assert r0.fade_in_samples == int(round(0.003 * sr))
    assert r0.fade_out_samples == int(round(0.003 * sr))

    # Region 2: [4.0..5.0] padded -> [3.975..5.100]
    assert abs(r1.start_sample - int(3.975 * sr)) <= 48
    assert abs(r1.end_sample - int(5.100 * sr)) <= 48
    assert 0.45 < res.stripped_ratio < 0.60


def test_pad_overlap_merges_into_single_non_overlapping_region_and_clamps_edges():
    sr = 48000
    # Two bursts separated by 0.2 s (min_strip=100 ms would cut, but 150 ms start + 150 ms end pads overlap -> merge!)
    audio = _make_burst_signal(sr, 2.0, [(0.01, 0.4, -10.0), (0.6, 1.99, -10.0)])
    env = compute_peak_envelope(audio, sr, block_ms=1.0)
    params = StripSilenceParams(
        threshold_db=-50.0,
        min_strip_duration_ms=100.0,
        start_pad_ms=150.0,
        end_pad_ms=150.0,
        micro_fade_ms=5.0,
    )
    res = compute_strip_regions_from_envelope(env, params)
    assert len(res.regions) == 1
    r = res.regions[0]
    # Clamped to exact file edges [0, total] -> zero unnecessary edge fades!
    assert r.start_sample == 0
    assert r.end_sample == env.total_samples
    assert r.fade_in_samples == 0
    assert r.fade_out_samples == 0


def test_stereo_channel_linking_uses_max_across_channels():
    sr = 48000
    n = sr * 4
    stereo = np.zeros((n, 2), dtype=np.float32)
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (np.sin(2.0 * np.pi * 440.0 * t) * _db_to_lin(-18.0)).astype(np.float32)
    # Signal ONLY on Left in [0.5..1.5], ONLY on Right in [2.5..3.5]
    stereo[int(0.5 * sr) : int(1.5 * sr), 0] = tone
    stereo[int(2.5 * sr) : int(3.5 * sr), 1] = tone
    env = compute_peak_envelope(stereo, sr)
    res = compute_strip_regions_from_envelope(
        env,
        StripSilenceParams(threshold_db=-50.0, min_strip_duration_ms=500.0, start_pad_ms=0.0, end_pad_ms=0.0, micro_fade_ms=0.0),
    )
    assert len(res.regions) == 2
    assert abs(res.regions[0].start_sample - int(0.5 * sr)) <= 48
    assert abs(res.regions[1].start_sample - int(2.5 * sr)) <= 48


def test_all_silent_policies_keep_whole_vs_skip_empty():
    sr = 48000
    quiet = np.full(sr * 2, _db_to_lin(-75.0), dtype=np.float32)
    env = compute_peak_envelope(quiet, sr)

    res_keep = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-60.0, all_silent_policy=STRIP_ALL_SILENT_KEEP_WHOLE)
    )
    assert res_keep.all_below_threshold is True
    assert res_keep.kept_whole_fallback is True
    assert len(res_keep.regions) == 1
    assert res_keep.regions[0].start_sample == 0 and res_keep.regions[0].end_sample == sr * 2
    assert res_keep.stripped_ratio == 0.0

    res_skip = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-60.0, all_silent_policy=STRIP_ALL_SILENT_SKIP_EMPTY)
    )
    assert res_skip.all_below_threshold is True
    assert res_skip.kept_whole_fallback is False
    assert res_skip.regions == ()
    assert res_skip.stripped_ratio == 1.0


def test_detection_reference_raw_vs_post_gain():
    sr = 48000
    # Burst at -64 dB: below -60 dB raw, above -60 dB after +10 dB normalization gain!
    audio = _make_burst_signal(sr, 3.0, [(1.0, 2.0, -64.0)])
    env = compute_peak_envelope(audio, sr)

    raw_res = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-60.0, detection_ref=STRIP_REF_RAW), gain_db=+10.0
    )
    assert raw_res.all_below_threshold is True

    post_res = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-60.0, detection_ref=STRIP_REF_POST_GAIN, start_pad_ms=0.0, end_pad_ms=0.0),
        gain_db=+10.0,
    )
    assert post_res.all_below_threshold is False
    assert len(post_res.regions) == 1


def test_short_region_fade_clamping_and_nan_safety():
    sr = 48000
    audio = np.zeros(sr * 2, dtype=np.float32)
    audio[sr : sr + 96] = 0.5  # 2 ms active sliver
    audio[100] = np.nan
    audio[200] = np.inf
    env = compute_peak_envelope(audio, sr, block_ms=1.0)
    # 50 ms fade on a 2 ms sliver must clamp to <= length // 2 so fade_in + fade_out <= length
    res = compute_strip_regions_from_envelope(
        env,
        StripSilenceParams(threshold_db=-30.0, min_strip_duration_ms=50.0, start_pad_ms=0.0, end_pad_ms=0.0, micro_fade_ms=50.0),
    )
    assert res.regions
    for r in res.regions:
        assert r.fade_in_samples + r.fade_out_samples <= r.length_samples


def test_streaming_file_envelope_matches_in_memory_bit_identically(tmp_path: Path):
    sr = 48000
    audio = _make_burst_signal(sr, 3.5, [(0.2, 0.8, -14.0), (2.4, 3.1, -20.0)], channels=2)
    wav_path = tmp_path / "stereo_burst.wav"
    sf.write(wav_path, audio, sr, subtype="PCM_24")

    env_mem = compute_peak_envelope(sf.read(wav_path, dtype="float32", always_2d=True)[0], sr, block_ms=1.0)
    env_stream = compute_peak_envelope_for_file(wav_path, block_ms=1.0, chunk_blocks=17)
    assert env_stream.total_samples == env_mem.total_samples
    assert env_stream.block_samples == env_mem.block_samples
    assert np.allclose(env_stream.block_peaks_linear, env_mem.block_peaks_linear, atol=1e-7)

    direct = compute_strip_regions_for_file(wav_path, StripSilenceParams())
    from_env = compute_strip_regions_from_envelope(env_stream, StripSilenceParams())
    assert direct == from_env


def test_five_minute_envelope_recomputes_fast_enough_for_live_slider_drag():
    sr = 48000
    # 5 minutes = 300,000 1-ms blocks
    rng = np.random.default_rng(42)
    peaks = (rng.random(300_000, dtype=np.float32) * 0.0005)
    for sec in range(0, 300, 10):
        peaks[sec * 1000 : sec * 1000 + 2000] = 0.25
    from sessionpreplib.strip_silence import StripPeakEnvelope
    env = StripPeakEnvelope(block_samples=48, sample_rate=sr, total_samples=300 * sr, block_peaks_linear=peaks)
    params = StripSilenceParams(threshold_db=-51.0, min_strip_duration_ms=1000.0)
    t0 = time.perf_counter()
    res = compute_strip_regions_from_envelope(env, params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(res.regions) == 30
    assert elapsed_ms < 25.0, f"Live slider recompute too slow: {elapsed_ms:.2f} ms"


def test_group_defaults_and_track_override_resolution():
    # Built-in conservative defaults
    assert default_group_strip_silence("Kick") is True
    assert default_group_strip_silence("Snare") is True
    assert default_group_strip_silence("Toms") is True
    assert default_group_strip_silence("VOX") is True
    assert default_group_strip_silence("BGs") is True
    assert default_group_strip_silence("FX") is True
    assert default_group_strip_silence("OH") is False
    assert default_group_strip_silence("Room") is False
    assert default_group_strip_silence("Pads") is False
    assert default_group_strip_silence("CustomLegacyGroup") is False
    # Newly created user groups ALWAYS default to True!
    assert default_group_strip_silence("Perc 2", is_new_group=True) is True
    assert default_group_strip_silence("Room", is_new_group=True) is True

    base = StripSilenceParams()
    assert resolve_track_strip_decision(scope=STRIP_SCOPE_OFF, group_opt_in=True, base_params=base).enabled is False
    assert resolve_track_strip_decision(scope=STRIP_SCOPE_GROUP_OPT_IN, group_opt_in=True, base_params=base).enabled is True
    assert resolve_track_strip_decision(scope=STRIP_SCOPE_GROUP_OPT_IN, group_opt_in=False, base_params=base).enabled is False
    assert resolve_track_strip_decision(scope=STRIP_SCOPE_ALL_TRACKS, group_opt_in=False, base_params=base).enabled is True

    # Per-track overrides beat scope & group
    assert resolve_track_strip_decision(
        scope=STRIP_SCOPE_OFF, group_opt_in=False, base_params=base, override={"mode": STRIP_OVERRIDE_FORCE_ON}
    ).enabled is True
    assert resolve_track_strip_decision(
        scope=STRIP_SCOPE_ALL_TRACKS, group_opt_in=True, base_params=base, override={"mode": STRIP_OVERRIDE_FORCE_OFF}
    ).enabled is False
    cust = resolve_track_strip_decision(
        scope=STRIP_SCOPE_GROUP_OPT_IN,
        group_opt_in=False,
        base_params=base,
        override={"mode": STRIP_OVERRIDE_CUSTOM, "params": {"threshold_db": -48.0, "start_pad_ms": 10.0}},
    )
    assert cust.enabled is True
    assert cust.mode == STRIP_OVERRIDE_CUSTOM
    assert cust.params.threshold_db == -48.0
    assert cust.params.start_pad_ms == 10.0
    assert cust.params.end_pad_ms == 100.0  # inherited from base


def test_streaming_short_reads_match_in_memory_bit_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sr = 48000
    rng = np.random.default_rng(7)
    # Prime total sample count that is not a multiple of 48
    audio = (rng.standard_normal((48000 + 37, 2)) * 0.05).astype(np.float32)
    audio[5000:5200, 1] = 0.8
    audio[-19:, 0] = 0.6
    wav_path = tmp_path / "short_reads.wav"
    sf.write(str(wav_path), audio, sr, subtype="FLOAT")

    real_sf = sf.SoundFile

    class _ShortReadSoundFile:
        def __init__(self, path: str, mode: str = "r") -> None:
            self._inner = real_sf(path, mode=mode)
            self._step_cycle = (13, 31, 47, 53, 19, 101)
            self._idx = 0

        @property
        def samplerate(self) -> int:
            return int(self._inner.samplerate)

        def read(self, frames: int, **kwargs):
            step = min(frames, self._step_cycle[self._idx % len(self._step_cycle)])
            self._idx += 1
            return self._inner.read(step, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._inner.close()

    monkeypatch.setattr(sf, "SoundFile", _ShortReadSoundFile)
    env_stream = compute_peak_envelope_for_file(wav_path, block_ms=1.0, chunk_blocks=8)
    env_mem = compute_peak_envelope(audio, sr, block_ms=1.0, chunk_blocks=8)
    assert env_stream.total_samples == env_mem.total_samples == audio.shape[0]
    assert env_stream.block_peaks_linear.shape == env_mem.block_peaks_linear.shape
    assert np.array_equal(env_stream.block_peaks_linear, env_mem.block_peaks_linear)


def test_surround_5_1_channel_linking():
    sr = 48000
    audio = np.zeros((4 * sr, 6), dtype=np.float32)
    # Signal ONLY in LFE (channel 3) and Ls (channel 4)
    audio[int(1.0 * sr) : int(1.2 * sr), 3] = 0.4
    audio[int(3.0 * sr) : int(3.2 * sr), 4] = 0.3
    env = compute_peak_envelope(audio, sr)
    res = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-40.0, min_strip_duration_ms=1000.0, start_pad_ms=0.0, end_pad_ms=0.0)
    )
    assert len(res.regions) == 2
    assert res.regions[0].start_sample == sr
    assert res.regions[1].start_sample == 3 * sr


def test_all_loud_and_dc_only_tracks():
    sr = 48000
    loud = np.full(2 * sr, 0.25, dtype=np.float32)
    res_loud = compute_strip_regions_from_envelope(compute_peak_envelope(loud, sr), StripSilenceParams())
    assert len(res_loud.regions) == 1
    assert res_loud.regions[0].start_sample == 0
    assert res_loud.regions[0].end_sample == 2 * sr
    assert res_loud.regions[0].fade_in_samples == 0
    assert res_loud.regions[0].fade_out_samples == 0
    assert res_loud.stripped_ratio == 0.0

    # DC bias below threshold (-80 dBFS) follows all_silent_policy
    dc_low = np.full(2 * sr, _db_to_lin(-80.0), dtype=np.float32)
    res_dc_low = compute_strip_regions_from_envelope(
        compute_peak_envelope(dc_low, sr),
        StripSilenceParams(threshold_db=-60.0, all_silent_policy=STRIP_ALL_SILENT_SKIP_EMPTY),
    )
    assert res_dc_low.all_below_threshold is True
    assert res_dc_low.regions == ()


def test_zero_one_and_sliver_sample_edge_cases():
    sr = 48000
    # 0-sample audio & 0-channel 2D array
    res_empty = compute_strip_regions_from_envelope(
        compute_peak_envelope(np.empty(0, dtype=np.float32), sr), StripSilenceParams()
    )
    assert res_empty.regions == ()
    assert res_empty.total_samples == 0

    env_zero_ch = compute_peak_envelope(np.empty((1000, 0), dtype=np.float32), sr)
    assert env_zero_ch.total_samples == 0

    # 1-sample active file
    res_one = compute_strip_regions_from_envelope(
        compute_peak_envelope(np.array([0.5], dtype=np.float32), sr), StripSilenceParams()
    )
    assert len(res_one.regions) == 1
    assert res_one.regions[0].length_samples == 1
    assert res_one.regions[0].fade_in_samples == 0
    assert res_one.regions[0].fade_out_samples == 0

    # Non-block-aligned trailing 3-sample active sliver
    sliver = np.zeros(48003, dtype=np.float32)
    sliver[48000:48003] = 0.5
    res_sliver = compute_strip_regions_from_envelope(
        compute_peak_envelope(sliver, sr),
        StripSilenceParams(threshold_db=-20.0, start_pad_ms=0.0, end_pad_ms=0.0, micro_fade_ms=5.0),
    )
    assert len(res_sliver.regions) == 1
    r = res_sliver.regions[0]
    assert r.start_sample == 48000 and r.end_sample == 48003
    assert r.fade_in_samples <= r.length_samples // 2
    assert r.fade_out_samples == 0  # at file end


def test_multi_sample_rate_zero_drift_and_impulse_containment():
    for sr in (44100, 96000, 192000):
        # Single-sample impulse at an arbitrary non-aligned sample index
        total = int(sr * 1.2) + 17
        audio = np.zeros(total, dtype=np.float32)
        impulse_idx = int(sr * 0.731) + 5
        audio[impulse_idx] = 0.5
        env = compute_peak_envelope(audio, sr, block_ms=1.0)
        res = compute_strip_regions_from_envelope(
            env, StripSilenceParams(threshold_db=-20.0, start_pad_ms=0.0, end_pad_ms=0.0)
        )
        assert len(res.regions) == 1
        r = res.regions[0]
        assert r.start_sample <= impulse_idx < r.end_sample
        assert r.length_samples <= env.block_samples

    # 44.1 kHz 5-minute envelope zero drift check
    sr = 44100
    bs = 44
    total = 300 * sr
    n_blocks = (total + bs - 1) // bs
    peaks = np.zeros(n_blocks, dtype=np.float32)
    target_smp = 295 * sr + 123
    peaks[target_smp // bs] = 0.8
    env = StripPeakEnvelope(block_samples=bs, sample_rate=sr, total_samples=total, block_peaks_linear=peaks)
    res = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-20.0, start_pad_ms=0.0, end_pad_ms=0.0)
    )
    assert len(res.regions) == 1
    assert res.regions[0].start_sample <= target_smp < res.regions[0].end_sample


def test_exact_min_gap_boundary_and_touching_pad_merge():
    sr = 48000
    bs = 48  # 1 ms exact
    peaks = np.zeros(3000, dtype=np.float32)
    peaks[100:200] = 0.5
    # Exact 1000 ms gap: blocks 200..1199 silent (1000 ms), active resumes at 1200
    peaks[1200:1300] = 0.5
    env = StripPeakEnvelope(block_samples=bs, sample_rate=sr, total_samples=3000 * bs, block_peaks_linear=peaks)

    # min_strip_duration_ms == 1000.0 -> >= splits into 2
    res_split = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-20.0, min_strip_duration_ms=1000.0, start_pad_ms=0.0, end_pad_ms=0.0)
    )
    assert len(res_split.regions) == 2

    # min_strip_duration_ms == 1001.0 -> < bridges into 1
    res_bridge = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-20.0, min_strip_duration_ms=1001.0, start_pad_ms=0.0, end_pad_ms=0.0)
    )
    assert len(res_bridge.regions) == 1

    # Touching pads (500 + 500 == 1000 ms gap) merge cleanly into 1
    res_touch = compute_strip_regions_from_envelope(
        env, StripSilenceParams(threshold_db=-20.0, min_strip_duration_ms=1000.0, start_pad_ms=500.0, end_pad_ms=500.0)
    )
    assert len(res_touch.regions) == 1


def test_extreme_post_gain_over_0dbfs_inf_nan_and_invalid_envelope():
    sr = 48000
    # Digital silence stays inactive even with +1000 dB post_gain (no float32 threshold underflow!)
    silent = np.zeros(sr, dtype=np.float32)
    res_huge_boost = compute_strip_regions_from_envelope(
        compute_peak_envelope(silent, sr),
        StripSilenceParams(threshold_db=-60.0, detection_ref=STRIP_REF_POST_GAIN, all_silent_policy=STRIP_ALL_SILENT_SKIP_EMPTY),
        gain_db=1000.0,
    )
    assert res_huge_boost.all_below_threshold is True
    assert res_huge_boost.regions == ()

    # Extreme negative post_gain (-7000 dB) and -inf never overflow/warn and classify audio as silent
    loud = np.full(sr, 2.0, dtype=np.float32)  # +6 dBFS 32-bit float headroom
    env_loud = compute_peak_envelope(loud, sr)
    for g in (-7000.0, float("-inf")):
        res_neg = compute_strip_regions_from_envelope(
            env_loud,
            StripSilenceParams(threshold_db=-6.0, detection_ref=STRIP_REF_POST_GAIN, all_silent_policy=STRIP_ALL_SILENT_SKIP_EMPTY),
            gain_db=g,
        )
        assert res_neg.all_below_threshold is True
        assert res_neg.regions == ()

    # ±Inf sample stays active even under negative post_gain (-12 dB at -6 dB threshold), while NaN-only block stays silent
    weird = np.zeros(2 * sr, dtype=np.float32)
    weird[100:200] = np.nan
    weird[sr : sr + 100] = np.inf
    env_weird = compute_peak_envelope(weird, sr)
    res_weird = compute_strip_regions_from_envelope(
        env_weird,
        StripSilenceParams(threshold_db=-6.0, detection_ref=STRIP_REF_POST_GAIN, start_pad_ms=0.0, end_pad_ms=0.0),
        gain_db=-12.0,
    )
    assert len(res_weird.regions) == 1
    assert res_weird.regions[0].start_sample >= sr - 48

    # Invalid envelope invariants raise ValueError
    with pytest.raises(ValueError):
        compute_strip_regions_from_envelope(
            StripPeakEnvelope(block_samples=0, sample_rate=48000, total_samples=48000, block_peaks_linear=np.ones(10, dtype=np.float32)),
            StripSilenceParams(),
        )


def test_worst_case_noise_floor_chatter_stays_fast():
    sr = 48000
    # 5 minutes = 300,000 1-ms blocks alternating above/below threshold (~150k runs!)
    peaks = np.empty(300_000, dtype=np.float32)
    peaks[0::2] = 0.002
    peaks[1::2] = 0.0002
    env = StripPeakEnvelope(block_samples=48, sample_rate=sr, total_samples=300 * sr, block_peaks_linear=peaks)
    params = StripSilenceParams(threshold_db=-60.0, min_strip_duration_ms=1000.0)
    # Warm-up once, then measure
    compute_strip_regions_from_envelope(env, params)
    t0 = time.perf_counter()
    res = compute_strip_regions_from_envelope(env, params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(res.regions) == 1
    assert elapsed_ms < 10.0, f"Worst-case chatter recompute too slow: {elapsed_ms:.2f} ms"
