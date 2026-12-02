from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sessionprepgui.waveform.renderer import WaveformRenderer, WaveformRenderCtx
from sessionprepgui.waveform.peakcache import (
    build_peaks,
    compose_multi_peaks,
    load_peaks,
    MipLevel,
    peaks_path_for,
    PeakData,
    query_peaks,
    query_peaks_fast,
    save_peaks,
)


def test_peakcache_round_trip(tmp_path):
    samples = np.linspace(-1.0, 1.0, 4096, dtype=np.float64)
    audio = np.column_stack([samples, -samples])
    peak_data = build_peaks(audio, 48_000, source_mtime=123)
    path = tmp_path / "track.peaks"

    save_peaks(peak_data, str(path))
    loaded = load_peaks(str(path), expected_mtime=123)

    assert loaded is not None
    assert loaded.channels == 2
    assert loaded.samplerate == 48_000
    assert loaded.total_samples == 4096
    assert loaded.source_mtime == 123
    assert [level.samples_per_bin for level in loaded.levels] == [256, 1024, 4096]


@pytest.mark.parametrize("samples", [1, 255, 257, 4097, 16385, 32897])
def test_all_waveform_cache_levels_retain_the_final_sample(tmp_path, samples):
    audio = np.zeros((samples, 2))
    audio[-1] = [.75, -.625]
    path = str(tmp_path / "track.peaks")
    save_peaks(build_peaks(audio, 48000), path)
    cached = load_peaks(path)
    assert cached.levels
    for level in cached.levels:
        assert len(level.data) == (samples + level.samples_per_bin - 1) // level.samples_per_bin
        assert level.data[-1, 0, 1] == .75
        assert level.data[-1, 1, 0] == -.625
    for query in (query_peaks, query_peaks_fast):
        left, right = query(cached, 0, samples, min(64, samples))
        assert left[1][-1] == .75
        assert right[0][-1] == -.625


def test_peakcache_stale_mtime_returns_none(tmp_path):
    audio = np.zeros((4096, 1), dtype=np.float64)
    peak_data = build_peaks(audio, 44_100, source_mtime=123)
    path = tmp_path / "track.peaks"

    save_peaks(peak_data, str(path))

    assert load_peaks(str(path), expected_mtime=456) is None


def test_peakcache_corrupt_file_returns_none(tmp_path):
    path = tmp_path / "track.peaks"
    path.write_bytes(b"not a valid peaks file")

    assert load_peaks(str(path)) is None


def test_query_peaks_fast_returns_channel_min_max_arrays():
    samples = np.sin(np.linspace(0.0, 8.0 * np.pi, 8192, dtype=np.float64))
    audio = np.column_stack([samples, samples * 0.5])
    peak_data = build_peaks(audio, 48_000, source_mtime=123)

    result = query_peaks_fast(peak_data, 0, 8192, 64)

    assert len(result) == 2
    for mins, maxs in result:
        assert mins.shape == (64,)
        assert maxs.shape == (64,)
        assert np.all(mins <= maxs)


def _peak_data_with_identifiable_levels() -> PeakData:
    total_samples = 1_048_576
    levels = []
    for spb in (256, 1024, 4096, 16384):
        n_bins = total_samples // spb
        marker = float(spb)
        data = np.full((n_bins, 1, 2), marker, dtype=np.float32)
        levels.append(MipLevel(samples_per_bin=spb, data=data))
    return PeakData(
        channels=1,
        samplerate=48_000,
        total_samples=total_samples,
        source_mtime=123,
        levels=levels,
    )


def test_query_peaks_uses_finest_level_when_view_is_more_detailed_than_cache():
    peak_data = _peak_data_with_identifiable_levels()

    result = query_peaks(peak_data, 0, peak_data.total_samples, 8192)

    mins, maxs = result[0]
    assert np.all(mins == 256.0)
    assert np.all(maxs == 256.0)


def test_query_peaks_fast_uses_finest_level_when_view_is_more_detailed_than_cache():
    peak_data = _peak_data_with_identifiable_levels()

    result = query_peaks_fast(peak_data, 0, peak_data.total_samples, 8192)

    mins, maxs = result[0]
    assert np.all(mins == 256.0)
    assert np.all(maxs == 256.0)


def test_query_peaks_fast_selects_expected_cache_resolution_by_view_density():
    peak_data = _peak_data_with_identifiable_levels()
    cases = [
        (4096, 256.0),    # 256 samples/pixel
        (2048, 256.0),    # 512 samples/pixel
        (768, 1024.0),    # 1365 samples/pixel
        (192, 4096.0),    # 5461 samples/pixel
        (32, 16384.0),    # 32768 samples/pixel
    ]

    for width, expected_marker in cases:
        result = query_peaks_fast(peak_data, 0, peak_data.total_samples, width)
        mins, maxs = result[0]
        assert np.all(mins == expected_marker)
        assert np.all(maxs == expected_marker)


def test_waveform_renderer_prefers_raw_audio_when_view_is_finer_than_peak_cache():
    peak_data = _peak_data_with_identifiable_levels()
    raw = np.linspace(-1.0, 1.0, peak_data.total_samples, dtype=np.float64)
    renderer = WaveformRenderer()
    renderer.set_track_data([raw])
    renderer.set_peak_data(peak_data)
    ctx = WaveformRenderCtx(
        x0=0,
        draw_w=8192,
        draw_h=100,
        margin_right=0,
        view_start=0,
        view_end=peak_data.total_samples,
        vscale=1.0,
        channels=[raw],
        num_channels=1,
        show_rms_lr=False,
        show_rms_avg=False,
        show_markers=False,
        wf_antialias=False,
        wf_line_width=1,
    )

    renderer._build_peaks(ctx)

    mins, maxs = renderer._peaks_cache[0]
    assert np.all(mins < 2.0)
    assert np.all(maxs < 2.0)


def test_disk_cache_distinguishes_source_folders_and_extensions(tmp_path):
    names = ["source.wav", "source.aiff", "left/source.wav", "right/source.wav"]
    paths = {Path(peaks_path_for(str(tmp_path), name)) for name in names}
    assert len(paths) == len(names)
    assert all(path.is_relative_to(tmp_path) for path in paths)
    assert Path(peaks_path_for(str(tmp_path), "../outside.wav")).is_relative_to(tmp_path)


def test_physical_disk_cache_identity_supports_shared_cache_and_project_moves(tmp_path):
    source = tmp_path / "project"
    common = str(tmp_path / "common" / "peaks")
    assert peaks_path_for(common, str(source / "Bass.wav")) != peaks_path_for(
        common, str(source / "layout" / "Bass.wav"))
    moved = tmp_path / "moved"
    first = peaks_path_for(str(source / "peaks"), str(source / "Bass.wav"))
    assert Path(first).name == Path(peaks_path_for(str(moved / "peaks"), str(moved / "Bass.wav"))).name
    assert first == peaks_path_for(str(source / "peaks"), "Bass.wav")


def test_waveform_renderer_ignores_stale_peak_cache_channel_count(caplog):
    peak_data = _peak_data_with_identifiable_levels()
    raw_channels = [
        np.linspace(-1.0, 1.0, peak_data.total_samples, dtype=np.float64)
        for _ in range(4)
    ]
    renderer = WaveformRenderer()
    renderer.set_track_data(raw_channels)
    renderer.set_peak_data(peak_data)
    ctx = WaveformRenderCtx(
        x0=0,
        draw_w=128,
        draw_h=100,
        margin_right=0,
        view_start=0,
        view_end=peak_data.total_samples,
        vscale=1.0,
        channels=raw_channels,
        num_channels=4,
        show_rms_lr=False,
        show_rms_avg=False,
        show_markers=False,
        wf_antialias=False,
        wf_line_width=1,
    )

    renderer._build_peaks(ctx)

    assert len(renderer._peaks_cache) == 4
    assert "Ignoring waveform peak cache with 1 channels for 4-channel view" in caplog.text


def test_query_peaks_fast_matches_reference_query_peaks_across_view_windows():
    rng = np.random.default_rng(42)
    for total_samples, n_ch in ((257, 1), (4099, 2), (45_000, 11)):
        audio = (rng.standard_normal((total_samples, n_ch)) * 0.35).astype(np.float64)
        peak_data = build_peaks(audio, 48_000)
        windows = [
            (0, total_samples, 1),
            (0, total_samples, 13),
            (0, total_samples, 64),
            (0, total_samples, min(317, total_samples)),
            (total_samples // 7, (total_samples * 5) // 6, min(129, max(1, (total_samples * 5) // 6 - total_samples // 7))),
            (max(0, total_samples - 300), total_samples, min(40, total_samples)),
        ]
        for vs, ve, width in windows:
            if ve <= vs or width <= 0:
                continue
            ref = query_peaks(peak_data, vs, ve, width)
            fast = query_peaks_fast(peak_data, vs, ve, width)
            assert len(fast) == len(ref) == n_ch
            for (r_min, r_max), (f_min, f_max) in zip(ref, fast, strict=True):
                assert f_min.dtype == np.float64 and f_min.flags.c_contiguous
                assert f_max.dtype == np.float64 and f_max.flags.c_contiguous
                np.testing.assert_array_equal(f_min, r_min)
                np.testing.assert_array_equal(f_max, r_max)

    # Oversampled view (width > view_len) and negative/1-bin/0-bin boundary cases
    short_peak = build_peaks(np.full((257, 2), -0.5, dtype=np.float64), 48_000)
    fast_over = query_peaks_fast(short_peak, 0, 257, 317)
    for mins, maxs in fast_over:
        assert np.all(mins == -0.5) and np.all(maxs == -0.5)
    for mins, maxs in query_peaks_fast(short_peak, -100, 257, 32):
        assert mins.shape == (32,) and np.all(mins == -0.5) and np.all(maxs == -0.5)
    one_bin = build_peaks(np.full((128, 1), 0.25, dtype=np.float64), 48_000)
    assert np.all(query_peaks_fast(one_bin, 0, 128, 16)[0][0] == 0.25)
    empty_lvl = PeakData(1, 48_000, 0, 0, [MipLevel(256, np.zeros((0, 1, 2), dtype=np.float32))])
    e_min, e_max = query_peaks_fast(empty_lvl, 0, 256, 8)[0]
    assert np.all(e_min == 0.0) and np.all(e_max == 0.0)


def test_compose_multi_peaks_stacks_subsets_and_mixed_durations_bit_exact():
    rng = np.random.default_rng(99)
    long_stereo = (rng.standard_normal((40_000, 2)) * 0.4).astype(np.float64)
    # Short all-positive file (500 samples -> only 256-bin mip level, fewer levels than 40k)
    short_mono = np.full((500, 1), 0.6, dtype=np.float64)
    med_quad = (rng.standard_normal((5_000, 4)) * 0.3).astype(np.float64)

    p_long = build_peaks(long_stereo, 48_000)
    p_short = build_peaks(short_mono, 48_000)
    p_med = build_peaks(med_quad, 48_000)
    assert len(p_short.levels) < len(p_long.levels)

    # Single full source returns same object (zero-copy); reordered/duplicate subset allocates new
    assert compose_multi_peaks([(p_long, None)]) is p_long
    reordered = compose_multi_peaks([(p_long, [1, 0, 1])])
    assert reordered is not None and reordered is not p_long and reordered.channels == 3
    np.testing.assert_array_equal(reordered.levels[0].data[:, 0, :], p_long.levels[0].data[:, 1, :])
    np.testing.assert_array_equal(reordered.levels[0].data[:, 1, :], p_long.levels[0].data[:, 0, :])
    np.testing.assert_array_equal(reordered.levels[0].data[:, 2, :], p_long.levels[0].data[:, 1, :])

    # Exact-multiple shorter track (total_samples == 256) must NOT zero-clamp bin 0
    exact_short = build_peaks(np.full((256, 1), 0.75, dtype=np.float64), 48_000)
    exact_comp = compose_multi_peaks([(p_long, None), (exact_short, None)])
    assert exact_comp is not None
    assert float(exact_comp.levels[0].data[0, 2, 0]) == 0.75
    assert float(exact_comp.levels[1].data[0, 2, 0]) == 0.0  # spb=1024 > 256 -> padded with 0.0

    # Mixed durations + channel subset [1, 3]
    composed = compose_multi_peaks([(p_long, None), (p_short, None), (p_med, [1, 3])])
    assert composed is not None
    padded = np.zeros((40_000, 5), dtype=np.float64)
    padded[:, 0:2] = long_stereo
    padded[:500, 2:3] = short_mono
    padded[:5_000, 3] = med_quad[:, 1]
    padded[:5_000, 4] = med_quad[:, 3]
    expected = build_peaks(padded, 48_000)

    assert (composed.channels, composed.total_samples, composed.samplerate) == (
        expected.channels, expected.total_samples, expected.samplerate,
    )
    assert len(composed.levels) == len(expected.levels)
    for got_lvl, exp_lvl in zip(composed.levels, expected.levels, strict=True):
        assert got_lvl.samples_per_bin == exp_lvl.samples_per_bin
        np.testing.assert_array_equal(got_lvl.data, exp_lvl.data)

    # Rejects empty, SR mismatch, out-of-range channel, and incompatible mip bins
    assert compose_multi_peaks([]) is None
    assert compose_multi_peaks([(p_long, None), (build_peaks(short_mono, 44_100), None)]) is None
    assert compose_multi_peaks([(p_long, [2])]) is None
    bad_spb = PeakData(
        channels=1,
        samplerate=48_000,
        total_samples=500,
        source_mtime=0,
        levels=[MipLevel(samples_per_bin=512, data=np.zeros((1, 1, 2), dtype=np.float32))],
    )
    assert compose_multi_peaks([(p_long, None), (bad_spb, None)]) is None
