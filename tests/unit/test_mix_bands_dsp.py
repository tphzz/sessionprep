"""Mastering DSP verification tests for LR8 MixBandFilterbank and live Mono fold."""

from __future__ import annotations

import gc
import math
import tracemalloc

import numpy as np
import pytest
from scipy.signal.windows import blackmanharris

from sessionpreplib.mix_bands import (
    ALL_BANDS_MASK,
    NEUTRAL_MIX_BANDS,
    MixBandFilterbank,
    MixBandState,
    overlapping_mix_bands,
)
from sessionpreplib.monitor import MonitorPlayback


def _click_db(samples: np.ndarray, frequency: float = 100.0, rate: int = 48000) -> float:
    window = blackmanharris(4096, sym=False)
    outside = np.abs(np.fft.rfftfreq(len(window), 1.0 / rate) - frequency) > 500.0
    frames = np.lib.stride_tricks.sliding_window_view(samples, len(window))[::128]
    amplitude = np.max(np.abs(np.fft.rfft(frames * window)[:, outside])) * 2.0 / window.sum()
    return float(20.0 * np.log10(max(amplitude, 1e-12)))


def test_mix_band_state_solo_mute_algebra_and_overlap() -> None:
    st = NEUTRAL_MIX_BANDS
    assert st.is_neutral and not st.has_override and st.audible_mask == ALL_BANDS_MASK

    # Solo SUB + BASS
    st = st.toggle_solo(0).toggle_solo(1)
    assert st.audible_mask == 0b00000011
    assert not st.is_neutral and st.has_override
    assert st.summary_text() == "Solo: SUB, BASS"
    assert st.compact_badge() == "2S"

    # Mute overrides Solo
    st_m = st.toggle_mute(0)
    assert st_m.audible_mask == 0b00000010
    assert not st_m.is_audible(0) and st_m.is_audible(1)
    assert st_m.compact_badge() == "2S\u00b71M"

    # Mute all soloed bands -> silence
    st_silent = st_m.toggle_mute(1)
    assert st_silent.audible_mask == 0
    assert st_silent.summary_text() == "All bands muted"

    # Reset restores neutral
    assert st_silent.reset() == NEUTRAL_MIX_BANDS

    # Overlap helper matches frequency bounds
    overlaps = overlapping_mix_bands(28.0, 140.0)
    assert [b.name for b in overlaps] == ["SUB", "BASS", "UPPER BASS"]


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000, 192000])
def test_lr8_all_bands_sum_is_flat_within_0_05_db_across_sample_rates(sample_rate: int) -> None:
    fb = MixBandFilterbank(sample_rate, 1, MixBandState(solo_mask=ALL_BANDS_MASK))
    # Force active ladder evaluation even with all bands unity gain
    fb._filter_active = True
    fb._wet.snap(1.0)
    n = 131072 if sample_rate >= 96000 else 65536
    imp = np.zeros(n, dtype=np.float64)
    imp[0] = 1.0
    out = fb.process(imp)
    spec = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    mask = (freqs >= 20.0) & (freqs <= 0.45 * sample_rate)
    max_err_db = float(np.max(np.abs(20.0 * np.log10(np.maximum(spec[mask], 1e-15)))))
    assert max_err_db < 0.05


def test_single_band_solo_passband_and_48_db_per_octave_rejection() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Test band 1 (BASS: 60-125 Hz): center ~86.6 Hz passband, 250 Hz (+1 octave above 125) rejected ~48 dB
    fb = MixBandFilterbank(sr, 1, MixBandState(solo_mask=1 << 1))
    pass_sig = np.sin(2.0 * np.pi * 87.0 * t)
    stop_hi = np.sin(2.0 * np.pi * 250.0 * t)
    stop_lo = np.sin(2.0 * np.pi * 30.0 * t)

    y_pass = fb.process(pass_sig)[sr // 4 :]
    fb.reset_states()
    y_hi = fb.process(stop_hi)[sr // 4 :]
    fb.reset_states()
    y_lo = fb.process(stop_lo)[sr // 4 :]

    pass_db = 20.0 * np.log10(np.sqrt(np.mean(y_pass**2)) / np.sqrt(np.mean(pass_sig[sr // 4 :] ** 2)))
    hi_db = 20.0 * np.log10(np.sqrt(np.mean(y_hi**2)) / np.sqrt(np.mean(stop_hi[sr // 4 :] ** 2)))
    lo_db = 20.0 * np.log10(np.sqrt(np.mean(y_lo**2)) / np.sqrt(np.mean(stop_lo[sr // 4 :] ** 2)))

    # Analytical 1-octave LR8 bandpass at geometric center (0.5 oct from each edge):
    # |H| = (1 / (1 + 2^-4))^2 = -0.90 dB; 2-octave MIDS band at 1 kHz is -0.07 dB.
    assert abs(pass_db - (-0.90)) < 0.08
    assert hi_db < -42.0  # LR8: -6 dB at 125 Hz, -48 dB/oct -> ~ -48 dB at 250 Hz
    assert lo_db < -42.0  # LR8: -6 dB at 60 Hz, -48 dB/oct -> ~ -48 dB at 30 Hz

    fb_mids = MixBandFilterbank(sr, 1, MixBandState(solo_mask=1 << 4))
    mid_sig = np.sin(2.0 * np.pi * 1000.0 * t)
    y_mid = fb_mids.process(mid_sig)[sr // 4 :]
    mid_db = 20.0 * np.log10(np.sqrt(np.mean(y_mid**2)) / np.sqrt(np.mean(mid_sig[sr // 4 :] ** 2)))
    assert abs(mid_db) < 0.15


def test_single_band_mute_and_complementary_half_spectrum_sum() -> None:
    sr = 48000
    rng = np.random.default_rng(42)
    # Pink-ish noise via simple 1/f spectral shaping
    white = rng.standard_normal(sr)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(sr, 1.0 / sr)
    spec[1:] /= np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec, n=sr)
    pink /= np.max(np.abs(pink))

    low_half = MixBandFilterbank(sr, 1, MixBandState(solo_mask=0x0F)).process(pink)
    high_half = MixBandFilterbank(sr, 1, MixBandState(solo_mask=0xF0)).process(pink)
    full_active = MixBandFilterbank(sr, 1, MixBandState(solo_mask=0xFF))
    full_active._filter_active = True
    full_active._wet.snap(1.0)
    ref = full_active.process(pink)

    # Complementary halves sum identically to full all-pass-compensated output
    assert np.allclose(low_half + high_half, ref, atol=1e-11)

    # Muting MIDS (500-2000 Hz) puts 1 kHz 1 octave past both LR8 skirts:
    # analytical dual-skirt sum = 2/257 = -42.2 dB attenuation (RMS ~0.0055).
    t = np.arange(sr, dtype=np.float64) / sr
    fb_mute = MixBandFilterbank(sr, 1, MixBandState(mute_mask=1 << 4))
    y_1k = fb_mute.process(np.sin(2.0 * np.pi * 1000.0 * t))[sr // 4 :]
    fb_mute.reset_states()
    y_100 = fb_mute.process(np.sin(2.0 * np.pi * 100.0 * t))[sr // 4 :]
    notch_db = 20.0 * np.log10(np.sqrt(np.mean(y_1k**2)) / (1.0 / np.sqrt(2.0)))
    assert notch_db < -40.0
    assert abs(20.0 * np.log10(np.sqrt(np.mean(y_100**2)) / (1.0 / np.sqrt(2.0)))) < 0.05


def test_neutral_passthrough_is_bit_exact_and_block_size_invariant() -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    stereo = rng.standard_normal((12000, 2)) * 0.25

    fb_neutral = MixBandFilterbank(sr, 2, NEUTRAL_MIX_BANDS)
    assert np.array_equal(fb_neutral.process(stereo), stereo)

    # Block-size invariance across irregular chunk patterns during active filtering + state switch
    state_a = MixBandState(solo_mask=0b00000011)
    state_b = MixBandState(solo_mask=0b00011000)

    def _run_pattern(chunks: tuple[int, ...], switch_at: int) -> np.ndarray:
        fb = MixBandFilterbank(sr, 2, state_a)
        out = np.empty_like(stereo)
        pos, idx, switched = 0, 0, False
        while pos < len(stereo):
            n = min(chunks[idx % len(chunks)], len(stereo) - pos)
            if not switched and pos < switch_at < pos + n:
                n = switch_at - pos
            if not switched and pos == switch_at:
                fb.set_state(state_b)
                switched = True
            buf = stereo[pos : pos + n].copy()
            fb.process_in_place(buf)
            out[pos : pos + n] = buf
            pos += n
            idx += 1
        return out

    out_irregular = _run_pattern((29, 319, 1, 61), switch_at=4096)
    out_large = _run_pattern((4096, 17), switch_at=4096)
    assert np.allclose(out_irregular, out_large, atol=1e-11)


def test_non_finite_extreme_amplitude_silence_decay_and_low_sample_rates() -> None:
    # Non-finite and +60 dBFS spike never poison filter state
    fb = MixBandFilterbank(48000, 2, MixBandState(solo_mask=0b00000101))
    hostile = np.zeros((4096, 2), dtype=np.float64)
    hostile[10, 0] = np.nan
    hostile[11, 1] = np.inf
    hostile[12, 0] = -np.inf
    hostile[13, 1] = 1e6
    out = fb.process(hostile)
    assert np.isfinite(out).all()

    # Extended silence decays and flushes coupled zi to exact 0.0
    silence = np.zeros((48000 * 4, 2), dtype=np.float64)
    tail = fb.process(silence)
    assert np.all(tail[-256:] == 0.0)
    assert all(np.all(zi == 0.0) for zi in fb._lp_zi + fb._hp_zi + fb._ap_zi)

    # Low sample rates (8 kHz, 16 kHz) gracefully drop crossovers >= 0.45*fs
    for low_sr in (8000, 16000):
        fb_low = MixBandFilterbank(low_sr, 1, MixBandState(solo_mask=1 << 2))
        sig = np.sin(2.0 * np.pi * 180.0 * np.arange(low_sr) / low_sr)
        y = fb_low.process(sig)
        assert np.isfinite(y).all() and float(np.max(np.abs(y))) > 0.5


def test_live_mono_and_mix_band_toggles_meet_click_limit_and_bounded_memory() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Opposite-phase 100 Hz stereo tone: worst-case discontinuity on Mono toggle!
    left = 0.5 * np.cos(2.0 * np.pi * 100.0 * t)
    right = -0.5 * np.cos(2.0 * np.pi * 100.0 * t)
    stereo = np.column_stack((left, right))

    mon = MonitorPlayback(stereo, sr, mode="as_is", mono_fold=False)
    out1 = np.empty((6000, 2), dtype=np.float32)
    mon.render(out1)
    mon.mono_fold = True
    out2 = np.empty((6000, 2), dtype=np.float32)
    mon.render(out2)
    # After 10 ms fold, L+R == 0 (full phase cancellation audible!)
    assert float(np.max(np.abs(out2[1000:]))) < 1e-6
    assert _click_db(np.r_[out1[1000:, 0], out2[:, 0]], 100.0, sr) <= -80.0

    # Mix-band live toggle from neutral -> Solo BASS -> Solo MIDS -> Reset
    sig_mono = 0.5 * np.cos(2.0 * np.pi * 100.0 * t)
    stereo_inphase = np.column_stack((sig_mono, sig_mono))
    mon2 = MonitorPlayback(stereo_inphase, sr, mode="as_is")
    a = np.empty((8000, 2), dtype=np.float32)
    mon2.render(a)
    mon2.mix_bands = MixBandState(solo_mask=1 << 1)  # BASS (contains 100 Hz)
    b = np.empty((8000, 2), dtype=np.float32)
    mon2.render(b)
    mon2.mix_bands = MixBandState(solo_mask=1 << 4)  # MIDS (rejects 100 Hz)
    c = np.empty((8000, 2), dtype=np.float32)
    mon2.render(c)
    mon2.mix_bands = NEUTRAL_MIX_BANDS
    d = np.empty((8000, 2), dtype=np.float32)
    mon2.render(d)
    assert _click_db(np.r_[a[1000:, 0], b[:, 0], c[:, 0], d[:, 0]], 100.0, sr) <= -80.0

    # Soloed channel + Mono fold centers channel at unity gain (not -6 dB!)
    mon_ch = MonitorPlayback(stereo, sr, mode="channel_as_is", channel=0, mono_fold=True)
    ch_out = np.empty((2000, 2), dtype=np.float32)
    mon_ch.render(ch_out)
    assert np.allclose(ch_out[1000:, 0], ch_out[1000:, 1], atol=1e-6)
    assert float(np.max(np.abs(ch_out[1000:, 0]))) == pytest.approx(0.5, abs=1e-3)

    # Active filterbank memory stays bounded independent of device frame count
    peaks: list[int] = []
    for frames in (64, 8192):
        m = MonitorPlayback(stereo_inphase, sr, mode="as_is", mix_bands=MixBandState(solo_mask=0b11))
        warm = np.empty((512, 2), dtype=np.float32)
        m.render(warm)
        dest = np.empty((frames, 2), dtype=np.float32)
        gc.collect()
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        try:
            m.render(dest)
            peaks.append(tracemalloc.get_traced_memory()[1] - base)
        finally:
            tracemalloc.stop()
    assert max(peaks) < 8192, peaks
    assert peaks[1] <= peaks[0] + 4096, peaks


def test_asymmetric_stereo_silent_channel_has_zero_subnormals_in_output_and_state() -> None:
    sr = 48000
    n_total = int(sr * 6.0)
    n_burst = int(sr * 0.2)
    t = np.arange(n_total, dtype=np.float64) / sr
    left = 0.5 * np.sin(2.0 * np.pi * 100.0 * t)
    right = np.zeros(n_total, dtype=np.float64)
    right[:n_burst] = 0.5 * np.sin(2.0 * np.pi * 100.0 * t[:n_burst])
    stereo = np.column_stack((left, right))

    fb = MixBandFilterbank(sr, 2, MixBandState(solo_mask=0b00001111))
    out = fb.process(stereo)
    tiny = float(np.finfo(np.float64).tiny)
    right_subnormals = int(np.sum((out[:, 1] != 0.0) & (np.abs(out[:, 1]) < tiny)))
    assert right_subnormals == 0, f"Found {right_subnormals} subnormals in silent Right output"
    assert np.all(out[-256:, 1] == 0.0)
    for zi in fb._lp_zi + fb._hp_zi + fb._ap_zi:
        zi_sub = int(np.sum((zi != 0.0) & (np.abs(zi) < tiny)))
        assert zi_sub == 0, f"Found {zi_sub} subnormal zi state entries"


def test_neutral_to_active_toggle_has_bounded_1x_callback_and_no_audio_thread_design(monkeypatch) -> None:
    import time

    from sessionpreplib import mix_bands as mb_mod

    # Unprepared sample rate (88.2 kHz): MonitorPlayback.__init__ designs coefficients off-thread.
    sr = 88200
    rng = np.random.default_rng(19)
    stereo = rng.standard_normal((sr, 2)) * 0.25
    mon = MonitorPlayback(stereo, sr, mode="as_is", mix_bands=NEUTRAL_MIX_BANDS)

    def _forbid_audio_thread_design(*_args, **_kwargs):
        raise AssertionError("Filter coefficient design must never execute on the audio thread")

    monkeypatch.setattr(mb_mod, "_design_lr8_ladder", _forbid_audio_thread_design)
    monkeypatch.setattr(mb_mod, "_get_sosfilt_inplace", _forbid_audio_thread_design)

    block = np.empty((256, 2), dtype=np.float32)
    for _ in range(4):
        mon.render(block)

    # Toggle Neutral -> Active and verify zero SciPy redesign and bounded 1x callback work.
    mon.mix_bands = MixBandState(solo_mask=0b01010101)
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    try:
        mon.render(block)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_bytes = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert peak_bytes < 16384, f"Audio-thread allocation spike on Neutral->Active: {peak_bytes} B"
    assert elapsed_ms < 2.5, f"Audio-thread Neutral->Active spike too large: {elapsed_ms:.3f} ms"


def test_mid_file_active_start_neutral_exit_invariance_symmetry_and_odd_channel_mono() -> None:
    # 1. Mid-file active start primed off-thread meets < -100 dBFS residual against steady-state
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    tone = 0.5 * np.sin(2.0 * np.pi * 60.0 * t)
    stereo = np.column_stack((tone, tone))
    solo_sub = MixBandState(solo_mask=1 << 0)
    ref_mon = MonitorPlayback(stereo, sr, start=0, mode="as_is", mix_bands=solo_sub)
    ref_out = np.empty((sr, 2), dtype=np.float32)
    ref_mon.render(ref_out)

    mid = 24000
    mid_mon = MonitorPlayback(stereo, sr, start=mid, mode="as_is", mix_bands=solo_sub)
    mid_out = np.empty((12000, 2), dtype=np.float32)
    mid_mon.render(mid_out)
    # After 10 ms head fade (480 samples), residual vs steady-state must be < -100 dBFS
    diff_db = 20.0 * math.log10(max(1e-12, float(np.max(np.abs(mid_out[600:4000] - ref_out[mid + 600 : mid + 4000])))))
    assert diff_db < -100.0, f"Mid-file start residual {diff_db:.2f} dBFS"

    # 2. Neutral-exit exact-sample invariance even on +42 dBFS sample immediately after fade
    hot = np.zeros((4000, 2), dtype=np.float64)
    hot[:1000] = 0.2
    hot[1970:] = 125.0  # +42 dBFS 10 samples after 960-sample neutral fade completes
    outs = []
    for bs in (1, 256, 480):
        fb = MixBandFilterbank(sr, 2, solo_sub)
        buf = hot.copy()
        pos, toggled = 0, False
        while pos < len(buf):
            n = min(bs, len(buf) - pos)
            if not toggled and pos < 1000 < pos + n:
                n = 1000 - pos
            if not toggled and pos == 1000:
                fb.set_state(NEUTRAL_MIX_BANDS)
                toggled = True
            fb.process_in_place(buf[pos : pos + n])
            pos += n
        outs.append(buf)
    assert np.allclose(outs[0], outs[1], atol=1e-11) and np.allclose(outs[0], outs[2], atol=1e-11)

    # 3. L/R swap symmetry + 3-channel odd-count equal-weight live Mono fold + boundary overlap
    asym = np.column_stack((0.4 * np.sin(2.0 * np.pi * 100.0 * t[:2000]), 0.3 * np.sin(2.0 * np.pi * 1000.0 * t[:2000])))
    y_lr = MixBandFilterbank(sr, 2, MixBandState(solo_mask=0b00010010)).process(asym)
    y_rl = MixBandFilterbank(sr, 2, MixBandState(solo_mask=0b00010010)).process(asym[:, ::-1])
    assert np.array_equal(y_lr, y_rl[:, ::-1])

    lcr = np.zeros((2000, 3), dtype=np.float64)
    lcr[:, 0], lcr[:, 1], lcr[:, 2] = 0.3, 0.6, 0.9  # exact average = 0.6
    mon3 = MonitorPlayback(lcr, sr, mode="as_is", mono_fold=True)
    out3 = np.empty((2000, 2), dtype=np.float32)
    mon3.render(out3)
    # Sample 1000 is safely after the 10 ms head fade and before the 10 ms tail fade.
    assert float(out3[1000, 0]) == pytest.approx(0.6, abs=1e-5)
    assert float(out3[1000, 1]) == pytest.approx(0.6, abs=1e-5)
    assert [b.name for b in overlapping_mix_bands(60.0, 125.0)] == ["BASS"]
