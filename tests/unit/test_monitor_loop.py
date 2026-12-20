"""Pro-Audio DSP and real-time audio-thread tests for click-free MonitorPlayback looping."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from sessionpreplib.mix_bands import MixBandState, prepare_mix_band_coeffs
from sessionpreplib.monitor import (
    MIN_LOOP_SECONDS,
    MonitorPlayback,
    min_loop_samples,
    monitor_fade,
)


def _render_blocks(
    mon: MonitorPlayback, total_frames: int, block_size: int
) -> tuple[np.ndarray, bool]:
    out = np.zeros((total_frames, mon.channels), dtype=np.float32)
    pos = 0
    finished = False
    while pos < total_frames:
        n = min(block_size, total_frames - pos)
        buf = np.empty((n, mon.channels), dtype=np.float32)
        done = mon.render(buf)
        out[pos : pos + n] = buf
        pos += n
        if done:
            finished = True
            break
    return out[:pos], finished


def _blackman_harris(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64)
    w = (
        0.35875
        - 0.48829 * np.cos(2.0 * np.pi * idx / n)
        + 0.14128 * np.cos(4.0 * np.pi * idx / n)
        - 0.01168 * np.cos(6.0 * np.pi * idx / n)
    )
    return w


def _spectral_click_dbfs(signal: np.ndarray, sr: int, tone_hz: float = 100.0) -> float:
    """Measure spectral click artifacts: peak STFT bin outside +/-500 Hz of *tone_hz* (dBFS)."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    n_fft = 4096
    hop = 128
    win = _blackman_harris(n_fft)
    win_norm = float(np.sum(win)) * 0.5
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = np.abs(freqs - tone_hz) > 500.0
    peak_mag = 1e-15
    for start in range(0, max(1, len(x) - n_fft + 1), hop):
        seg = x[start : start + n_fft]
        if len(seg) < n_fft:
            padded = np.zeros((n_fft, x.shape[1]), dtype=np.float64)
            padded[: len(seg)] = seg
            seg = padded
        for ch in range(seg.shape[1]):
            spec = np.abs(np.fft.rfft(seg[:, ch] * win)) / win_norm
            peak_mag = max(peak_mag, float(np.max(spec[mask])))
    return 20.0 * float(np.log10(peak_mag))


def _tone_100hz(n: int, sr: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    amp = 10.0 ** (-6.0 / 20.0)
    return np.column_stack(
        [amp * np.cos(2.0 * np.pi * 100.0 * t + phase), amp * np.sin(2.0 * np.pi * 100.0 * t + phase)]
    )


def test_spectral_click_metric_rejects_known_bad_hard_wrap():
    sr = 48000
    sig = _tone_100hz(sr, sr)
    # Construct a known-bad 180-degree hard splice (240 samples = half cycle of 100 Hz)
    hard = np.vstack([sig[10000:12240], sig[10000:12240], sig[10000:12240]])
    click_db = _spectral_click_dbfs(hard, sr)
    assert click_db > -45.0


def test_exact_period_length_zero_drift_across_twenty_five_cycles():
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.column_stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t), 0.2 * np.cos(2.0 * np.pi * 220.0 * t)])
    loop_start, loop_end = 10000, 14813  # prime loop period
    period = loop_end - loop_start
    sig[loop_start + 1500] = [0.95, -0.95]

    mon = MonitorPlayback(sig, sr, start=loop_start, loop_range=(loop_start, loop_end))
    rendered, finished = _render_blocks(mon, period * 25, block_size=257)
    assert not finished
    peaks = np.where(rendered[:, 0] > 0.8)[0]
    assert len(peaks) == 25
    assert np.all(np.diff(peaks) == period)


@pytest.mark.parametrize(
    "case_name,loop_start,loop_end",
    [
        ("interior_post_end", 12240, 24000),
        ("eof_adjacent_pre_start", 12240, 48000),
        ("near_eof_partial_tail", 12240, 47900),
        ("full_track_bounds", 0, 48000),
    ],
)
def test_steady_state_loop_seams_pass_spectral_click_mark_across_8_phases(
    case_name: str, loop_start: int, loop_end: int
):
    sr = 48000
    period = loop_end - loop_start
    for k in range(8):
        phase = k * np.pi / 4.0
        sig = _tone_100hz(sr, sr, phase=phase)
        mon = MonitorPlayback(sig, sr, start=loop_start, loop_range=(loop_start, loop_end))
        rendered, finished = _render_blocks(mon, period * 2 + 4096, block_size=64)
        assert not finished
        # Inspect steady-state wrap after initial 10 ms stream attack
        seam_slice = rendered[period - 2048 : period + 4096]
        click_db = _spectral_click_dbfs(seam_slice, sr)
        assert click_db <= -80.0, f"{case_name} phase {k}: {click_db:.2f} dBFS > -80 dBFS"
        assert float(np.max(np.abs(rendered))) <= 1.0 + 1e-6


@pytest.mark.parametrize(
    "init_loop,mut_pos,new_loop",
    [
        ((12240, 48000), 47760, None),
        ((12240, 47900), 47660, None),
        ((0, 47900), 47660, None),
        ((12000, 48000), 47760, (18000, 48000)),
        ((12240, 48000), 47760, (0, 48000)),
        ((12240, 48000), 47760, (12240, 47800)),
        ((12240, 47800), 47560, (12240, 48000)),
        ((12240, 48000), 47760, (12240, 24000)),
    ],
)
def test_live_mutations_during_prefade_pass_spectral_click_mark(init_loop, mut_pos, new_loop):
    sr = 48000
    for k in range(4):
        sig = _tone_100hz(sr, sr, phase=k * np.pi / 2.0)
        start = 40000
        mon = MonitorPlayback(sig, sr, start=start, loop_range=init_loop)
        pre, _ = _render_blocks(mon, mut_pos - start, block_size=64)
        mon.loop_range = new_loop
        post, done = _render_blocks(mon, 8192, block_size=64)
        parts = [pre[1024:], post]
        if done:
            parts.append(np.zeros((4096, 2), dtype=np.float32))
        combined = np.vstack(parts)
        click_db = _spectral_click_dbfs(combined, sr)
        assert click_db <= -80.0, f"{init_loop}->{new_loop} @ {mut_pos}: {click_db:.2f} dBFS"


@pytest.mark.parametrize("new_loop", [(5000, 12300), (5000, 12540)])
def test_live_mutations_mid_xfade_and_rapid_drag_pass_spectral_click_mark(new_loop):
    sr = 48000
    sig = _tone_100hz(sr, sr, phase=0.3)
    mon = MonitorPlayback(sig, sr, start=18000, loop_range=(12240, 24000))
    # Advance across wrap (24000 -> 12240) to mid-xfade (pos=12480, offset=240)
    pre, _ = _render_blocks(mon, 6240, block_size=64)
    mon.loop_range = new_loop
    post, _ = _render_blocks(mon, 8192, block_size=64)
    combined = np.vstack([pre[1024:], post])
    assert _spectral_click_dbfs(combined, sr) <= -80.0

    # Rapid consecutive mouse-drag loop updates every 64 samples (faster than 10 ms)
    mon2 = MonitorPlayback(sig, sr, start=12000, loop_range=(10000, 24000))
    chunks: list[np.ndarray] = []
    for step in range(160):
        if 20 <= step < 80:
            shrink_end = max(13000, 24000 - (step - 20) * 200)
            mon2.loop_range = (5000, shrink_end)
        buf = np.empty((64, 2), dtype=np.float32)
        assert not mon2.render(buf)
        chunks.append(buf)
    rapid = np.vstack(chunks)[1024:]
    assert _spectral_click_dbfs(rapid, sr) <= -80.0


@pytest.mark.parametrize("mut_pos", [47600, 47760, 47936, 47999])
def test_live_loop_enable_within_eof_tail_fade_passes_spectral_click_mark(mut_pos: int):
    sr = 48000
    sig = _tone_100hz(sr, sr, phase=0.5)
    start = 40000
    mon = MonitorPlayback(sig, sr, start=start, loop_range=None)
    pre, done = _render_blocks(mon, mut_pos - start, block_size=1 if mut_pos == 47999 else 64)
    assert not done
    mon.loop_range = (10000, 20000)
    post, done2 = _render_blocks(mon, 8192, block_size=64)
    assert not done2
    combined = np.vstack([pre[1024:], post])
    assert _spectral_click_dbfs(combined, sr) <= -80.0


def test_pre_first_render_loop_update_matches_fresh_instance_bit_identically():
    sr = 48000
    prepare_mix_band_coeffs(sr)
    sig = _tone_100hz(sr, sr)
    bands = MixBandState(solo_mask=0b00000011)
    for use_bands in (MixBandState(), bands):
        mon = MonitorPlayback(sig, sr, start=15000, mix_bands=use_bands, loop_range=(10000, 20000))
        mon.loop_range = (5000, 12000)
        mon.prepare_start()
        ref = MonitorPlayback(sig, sr, start=5000, mix_bands=use_bands, loop_range=(5000, 12000))
        out_a, _ = _render_blocks(mon, 4800, block_size=256)
        out_b, _ = _render_blocks(ref, 4800, block_size=256)
        max_diff = float(np.max(np.abs(out_a - out_b)))
        assert max_diff < 1e-6


def test_block_size_invariance_matches_single_sample_reference():
    sr = 48000
    prepare_mix_band_coeffs(sr)
    sig = _tone_100hz(sr, sr)
    total = 12000
    for bands in (MixBandState(), MixBandState(solo_mask=0b00000110)):
        ref_mon = MonitorPlayback(sig, sr, start=10000, mix_bands=bands, loop_range=(10000, 13000))
        ref_out, _ = _render_blocks(ref_mon, total, block_size=1)

        for bs in (7, 37, 64, 256, 480, 4096, 8192):
            mon = MonitorPlayback(sig, sr, start=10000, mix_bands=bands, loop_range=(10000, 13000))
            out, _ = _render_blocks(mon, total, block_size=bs)
            diff = float(np.max(np.abs(out - ref_out)))
            assert diff < 1e-6

        # Random block sizes including 0-length host callbacks
        rng = np.random.default_rng(42)
        mon_r = MonitorPlayback(sig, sr, start=10000, mix_bands=bands, loop_range=(10000, 13000))
        parts: list[np.ndarray] = []
        written = 0
        while written < total:
            n = int(rng.choice([0, 1, 13, 64, 513, 2048]))
            n = min(n, total - written)
            buf = np.empty((n, 2), dtype=np.float32)
            assert not mon_r.render(buf)
            parts.append(buf)
            written += n
        assert float(np.max(np.abs(np.vstack(parts) - ref_out))) < 1e-6


def test_preroll_linear_outro_and_stop_across_wrap():
    sr = 48000
    n = 48000
    sig = np.full((n, 2), 0.25, dtype=np.float64)
    ls, le = 10000, 15000

    pre_mon = MonitorPlayback(sig, sr, start=8000, loop_range=(ls, le))
    _, finished = _render_blocks(pre_mon, 2000 + 5000 * 3 + 100, block_size=256)
    assert not finished and ls <= pre_mon.position < le

    outro_mon = MonitorPlayback(sig, sr, start=20000, loop_range=(ls, le))
    rendered, finished = _render_blocks(outro_mon, 40000, block_size=256)
    expected_len = 28000 + (256 - (28000 % 256)) % 256
    assert finished and outro_mon.position == n and len(rendered) == expected_len

    stop_mon = MonitorPlayback(sig, sr, start=le - 100, loop_range=(ls, le))
    stop_mon.stopping = True
    out = np.empty((2048, 2), dtype=np.float32)
    assert stop_mon.render(out)
    fade_len = len(monitor_fade(sr))
    assert float(np.max(np.abs(out[fade_len:]))) == 0.0
    assert abs(float(out[fade_len - 1, 0])) < 1e-4


@pytest.mark.parametrize("sr", [8000, 11025, 22050, 44100, 48000, 96000, 192000, 384000])
def test_loop_sample_rates_and_min_loop_bounds(sr: int):
    min_smp = min_loop_samples(sr)
    assert min_smp >= 64 and min_smp / sr >= MIN_LOOP_SECONDS
    n = max(min_smp * 4, sr // 2)
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 113.0 * t)[:, np.newaxis]
    ls = min_smp
    le = ls + min_smp
    mon = MonitorPlayback(sig, sr, start=ls, loop_range=(ls, le))
    rendered, finished = _render_blocks(mon, min_smp * 3, block_size=128)
    assert not finished and np.all(np.isfinite(rendered)) and float(np.max(np.abs(rendered))) <= 1.0 + 1e-6


def test_musical_signals_headroom_multichannel_symmetry_and_hostile_inputs():
    sr = 48000
    prepare_mix_band_coeffs(sr)
    n = sr
    t = np.arange(n, dtype=np.float64) / sr

    # Constant DC stays flat across interior wrap (linear w + (1 - w) == 1)
    dc = np.full((n, 2), 0.5, dtype=np.float64)
    mon_dc = MonitorPlayback(dc, sr, start=10000, loop_range=(10000, 15000))
    out_dc, _ = _render_blocks(mon_dc, 12000, block_size=256)
    assert np.allclose(out_dc[600:], 0.5, atol=1e-6)

    # 0 dBFS square wave + active LR8 stays finite and bounded <= 1.0
    sq = np.sign(np.sin(2.0 * np.pi * 1000.0 * t))[:, np.newaxis]
    sq_st = np.column_stack([sq, sq])
    mon_sq = MonitorPlayback(
        sq_st, sr, start=8000, mix_bands=MixBandState(solo_mask=0b00010000), loop_range=(8000, 13000)
    )
    out_sq, _ = _render_blocks(mon_sq, 12000, block_size=256)
    assert np.all(np.isfinite(out_sq)) and float(np.max(np.abs(out_sq))) <= 1.0

    # +24 dBFS headroom & stereo L/R swap symmetry
    hot = _tone_100hz(n, sr) * (10.0 ** (30.0 / 20.0))
    m_lr = MonitorPlayback(hot, sr, start=8000, loop_range=(8000, 14000))
    m_rl = MonitorPlayback(hot[:, ::-1], sr, start=8000, loop_range=(8000, 14000))
    o_lr, _ = _render_blocks(m_lr, 14000, block_size=256)
    o_rl, _ = _render_blocks(m_rl, 14000, block_size=256)
    assert float(np.max(np.abs(o_lr))) <= 1.0 + 1e-6
    assert float(np.max(np.abs(o_lr - o_rl[:, ::-1]))) == 0.0

    # 6-ch and 8-ch layouts + post-init NaN/Inf in crossfade tail + hostile loop_range values + zero-length audio
    for ch in (1, 2, 6, 8):
        mc = np.full((sr, ch), 0.2, dtype=np.float64)
        mon_mc = MonitorPlayback(mc, sr, start=8000, loop_range=(8000, 14000))
        out_mc, _ = _render_blocks(mon_mc, 8000, block_size=256)
        assert np.all(np.isfinite(out_mc))

    corrupt = _tone_100hz(sr, sr).copy()
    mon_bad = MonitorPlayback(corrupt, sr, start=8000, loop_range=(8000, 12000))
    corrupt[12010:12020] = np.nan
    corrupt[9000:9010] = np.inf
    for hostile in (
        (float("nan"), 10000),
        (0, float("inf")),
        (),
        (True, 10000),
        ("a", "b"),
        (-50, 999999),
        np.array([1000, 5000]),
        (10**400, 10**401),
    ):
        mon_bad.loop_range = hostile  # type: ignore[assignment]
        buf = np.empty((256, 2), dtype=np.float32)
        mon_bad.render(buf)
        assert np.all(np.isfinite(buf)) and float(np.max(np.abs(buf))) <= 1.0

    # White noise + looped silence decay under active LR8: finite, bounded, zero float32 subnormals
    rng = np.random.default_rng(7)
    noise_decay = np.zeros((sr, 2), dtype=np.float64)
    noise_decay[8000:8512] = rng.uniform(-0.8, 0.8, (512, 2))
    mon_nd = MonitorPlayback(
        noise_decay, sr, start=8000, mix_bands=MixBandState(solo_mask=0b00000011), loop_range=(8000, 20000)
    )
    out_nd, _ = _render_blocks(mon_nd, 24000, block_size=256)
    f32_tiny = float(np.finfo(np.float32).tiny)
    assert np.all(np.isfinite(out_nd)) and float(np.max(np.abs(out_nd))) <= 1.0
    assert not np.any((np.abs(out_nd) > 0.0) & (np.abs(out_nd) < f32_tiny))

    empty_mon = MonitorPlayback(np.zeros((0, 2), dtype=np.float64), sr, loop_range=(0, 0))
    ebuf = np.ones((128, 2), dtype=np.float32)
    assert empty_mon.render(ebuf) and float(np.max(np.abs(ebuf))) == 0.0


def test_loop_peak_allocations_do_not_scale_with_callback_frame_count():
    sr = 48000
    prepare_mix_band_coeffs(sr)
    sig = _tone_100hz(sr, sr)
    peaks: dict[int, int] = {}
    for frames in (64, 8192):
        mon = MonitorPlayback(
            sig, sr, start=10000, mix_bands=MixBandState(solo_mask=0b00000011), loop_range=(10000, 14000)
        )
        buf = np.empty((frames, 2), dtype=np.float32)
        mon.render(buf)
        tracemalloc.start()
        tracemalloc.reset_peak()
        for step in range(4):
            if step == 2:
                mon.loop_range = (10000, 15000)
            mon.render(buf)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks[frames] = peak
    # Scratch storage must remain bounded and independent of callback frame count (no per-block NumPy arrays)
    assert peaks[8192] < peaks[64] + 8192
    assert peaks[8192] < 32768


def test_live_edit_into_prefade_zone_passes_spectral_click_mark():
    sr = 48000
    sig = _tone_100hz(sr, sr, phase=0.25)
    # Playing unlooped at pos=47400 (600 samples before EOF, not yet in EOF tail), then enabling loop
    # ending at 47800 whose pre-fade begins at 47320 (< pos) must cleanly crossfade rather than jump offset.
    mon = MonitorPlayback(sig, sr, start=40000, loop_range=None)
    pre, done = _render_blocks(mon, 7400, block_size=64)
    assert not done
    mon.loop_range = (10000, 47800)
    post, done2 = _render_blocks(mon, 8192, block_size=64)
    assert not done2
    combined = np.vstack([pre[1024:], post])
    assert _spectral_click_dbfs(combined, sr) <= -80.0
