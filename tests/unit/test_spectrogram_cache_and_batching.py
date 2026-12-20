"""Regression tests for batched spectrogram equivalence, cancellation, and preview caching."""

from __future__ import annotations

from concurrent.futures import CancelledError
import tracemalloc

import numpy as np
import pytest

from sessionpreplib import spectrum


def _reference_peak_spectrogram(
    channels: list[np.ndarray],
    rate: int,
    width: int,
    window: str,
    frequencies: np.ndarray,
    hop: int,
    max_columns: int,
) -> np.ndarray:
    """Differential oracle: unscreened frame-by-frame _window_amplitudes path.

    Tests exact equivalence between the batched/pre-screened implementation and
    the unscreened per-frame path; independent analytical calibration is tested
    in ``test_spectral_locality.py`` and ``test_preview_meters.py``.
    """
    from scipy import signal

    frames = len(channels[0])
    grid = spectrum._build_spectrogram_grid(frames, rate, width, hop, frequencies, max_columns)
    taper = np.asarray(signal.get_window(window, width), dtype=np.float64)
    quanta = [spectrum._pcm_step(ch) for ch in channels]
    orientations, bands = spectrum._build_endpoint_bands(channels, rate, width, frequencies, None)
    previous = [[None] * len(orientations) for _ in channels]
    levels = np.full((len(frequencies), grid.ncols), -200.0, dtype=np.float32)
    for i, center in enumerate(grid.centers):
        start = int(center) - width // 2
        lo, hi = max(start, 0), min(start + width, frames)
        weights = taper[lo - start:hi - start]
        for ci, ch in enumerate(channels):
            frame = np.asarray(ch[lo:hi], dtype=np.float64)
            if not frame.any():
                continue
            spec, bnd = spectrum._window_amplitudes(
                ch,
                spectrum._WindowAmplitudeSpec(
                    lo, hi, rate, weights, grid.n_fft, grid.cutoffs, quanta[ci], bands[ci], previous[ci],
                ),
            )
            amp = spec[grid.first:grid.last + 1]
            if grid.cutoffs:
                amp = np.concatenate((bnd[:grid.lower_count], amp, bnd[grid.lower_count:]))
            cells = np.maximum.reduceat(amp, grid.edges[:-1])
            cells[grid.empty_rows] = amp[grid.nearest_empty]
            db = 20.0 * np.log10(np.maximum(cells / weights.sum(), 1e-10))
            np.maximum(levels[:, grid.column[i]], db, out=levels[:, grid.column[i]])
    return levels


def _assert_inspection_matches_reference(
    audio: np.ndarray, rate: int, band: str, *, max_columns: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    _, freqs, fast_db = spectrum.inspection_spectrogram(audio, rate, band, max_columns=max_columns)
    width = max(4, round(rate * (1 if band == "low" else 0.02)))
    channels = [audio] if audio.ndim == 1 else list(audio.T)
    ref_db = _reference_peak_spectrogram(channels, rate, width, "hann", freqs, width // 2, max_columns)
    np.testing.assert_allclose(fast_db, ref_db, atol=1e-4, rtol=0.0)
    return freqs, fast_db


@pytest.mark.parametrize(
    ("width", "window", "hop"),
    [
        (512, "hann", None),
        (1024, "hamming", None),
        (2048, "blackmanharris", None),
        (4096, "hann", None),
        (1024, "hann", 333),
    ],
)
def test_batched_full_spectrogram_matches_unscreened_reference(
    width: int, window: str, hop: int | None
) -> None:
    rate = 44100
    n = 3 * rate + 317
    t = np.arange(n, dtype=np.float64) / rate
    rng = np.random.default_rng(7)
    left = (
        0.35 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.15 * np.cos(2.0 * np.pi * 440.0 * t + 0.4)
        + 0.02 * rng.standard_normal(n)
    )
    right = (
        0.25 * np.cos(2.0 * np.pi * 82.5 * t + 0.9)
        + 0.05 * np.cos(2.0 * np.pi * 12000.0 * t)
        + 0.02 * rng.standard_normal(n)
    )
    left[rate : rate + 8192] = 0.0
    right[rate : rate + 8192] = 0.0
    channels = [left, right]

    _, freqs, fast_db = spectrum.full_spectrogram(
        channels, rate, width=width, window=window, frequency_max=rate / 2, rows=128, hop=hop,
    )
    req_hop = width if hop is None else hop
    max_cols = 1 + (n + req_hop - 1) // req_hop
    ref_db = _reference_peak_spectrogram(
        channels, rate, width, window, freqs, min(req_hop, width // 2), max_cols,
    )
    np.testing.assert_allclose(fast_db, ref_db, atol=1e-4, rtol=0.0)


def test_stationary_dc_and_nyquist_bias_with_interfering_tones_and_noise() -> None:
    rate = 48000
    expected_db = 20.0 * np.log10(0.05)

    # Low inspection: DC + 2.5-bin companion tone
    t10 = np.arange(10 * rate, dtype=np.float64) / rate
    _, low_db = _assert_inspection_matches_reference(
        0.05 + 0.10 * np.sin(2.0 * np.pi * 2.5 * t10), rate, "low"
    )
    settled_cols = [4, 6, 8, 10, 12, 14, 16]
    assert np.max(np.abs(low_db[0, settled_cols] - expected_db)) <= 0.3

    # High inspection: Nyquist bias + 2.5-bin companion tone and broadband white noise
    t1 = np.arange(rate, dtype=np.float64) / rate
    alt1 = np.where((np.arange(rate) & 1) == 0, 1.0, -1.0)
    _, high_tone_db = _assert_inspection_matches_reference(
        0.05 * alt1 + 0.10 * np.sin(2.0 * np.pi * 23875.0 * t1), rate, "high"
    )
    assert np.max(np.abs(high_tone_db[-1, 10:-10:2] - expected_db)) <= 0.3

    n8 = 8 * rate
    alt8 = np.where((np.arange(n8) & 1) == 0, 1.0, -1.0)
    noise_nyq = 0.05 * alt8 + np.random.default_rng(12345).normal(0.0, 0.05, n8)
    _assert_inspection_matches_reference(noise_nyq, rate, "high")

    # Full spectrogram: DC + nearby 160 Hz tone
    t4 = np.arange(4 * rate, dtype=np.float64) / rate
    dc_full = [0.05 + 0.8 * np.sin(2.0 * np.pi * 160.0 * t4)]
    _, freqs, fast_db = spectrum.full_spectrogram(
        dc_full, rate, width=1024, window="hann", frequency_max=rate / 2, rows=128
    )
    max_cols = 1 + (len(t4) + 1024 - 1) // 1024
    ref_db = _reference_peak_spectrogram(dc_full, rate, 1024, "hann", freqs, 512, max_cols)
    np.testing.assert_allclose(fast_db, ref_db, atol=1e-4, rtol=0.0)


def test_short_clips_between_one_and_two_windows_match_unscreened_reference() -> None:
    rate = 48000
    expected_db = 20.0 * np.log10(0.5)

    # Low inspection: 1.9 s clip with silent head and slow 0.24 Hz tone
    t_low = np.arange(91200, dtype=np.float64) / rate
    x_low = 0.5 * np.cos(2.0 * np.pi * 0.24 * t_low)
    x_low[:2500] = 0.0
    _, low_db = _assert_inspection_matches_reference(x_low, rate, "low")
    assert abs(float(low_db[:, 2].max()) - expected_db) <= 0.3

    # High inspection: 38 ms clip with silent head and 23,987 Hz tone
    t_high = np.arange(1824, dtype=np.float64) / rate
    x_high = 0.5 * np.cos(2.0 * np.pi * 23987.0 * t_high + 0.4)
    x_high[:50] = 0.0
    _, high_db = _assert_inspection_matches_reference(x_high, rate, "high")
    assert abs(float(high_db[:, 2].max()) - expected_db) <= 0.3

    # Full spectrogram: short clips with width < frames < 2 * width
    for n, width, freq_hz, phase in ((58, 32, 300.0, 0.0), (75, 40, 336.0, 0.4)):
        t = np.arange(n, dtype=np.float64) / rate
        chs = [0.5 * np.cos(2.0 * np.pi * freq_hz * t + phase)]
        _, freqs, fast_db = spectrum.full_spectrogram(
            chs, rate, width=width, window="hann", frequency_max=rate / 2, rows=16
        )
        max_cols = 1 + (n + width - 1) // width
        ref_db = _reference_peak_spectrogram(chs, rate, width, "hann", freqs, width // 2, max_cols)
        np.testing.assert_allclose(fast_db, ref_db, atol=1e-4, rtol=0.0)


def test_mid_chunk_tone_island_and_intro_delayed_edge_tone_invariance(monkeypatch) -> None:
    rate = 48000
    rng = np.random.default_rng(42)
    island = rng.normal(0.0, 0.1, 3 * rate)
    ti = np.arange(4096, dtype=np.float64) / rate
    island[49152:49152 + 4096] = 0.5 * np.sin(2.0 * np.pi * 5.5 * ti)

    _, freqs, fast_256 = spectrum.full_spectrogram(
        [island], rate, width=1024, window="hann", frequency_max=rate / 2, rows=64
    )
    max_cols = 1 + (len(island) + 1024 - 1) // 1024
    ref_db = _reference_peak_spectrogram([island], rate, 1024, "hann", freqs, 512, max_cols)
    np.testing.assert_allclose(fast_256, ref_db, atol=1e-4, rtol=0.0)

    # Chunk-size invariance: chunk=1 must match chunk=256 bit-for-bit
    monkeypatch.setattr(spectrum, "_INTERIOR_CHUNK_FRAMES", 1)
    _, _, fast_1 = spectrum.full_spectrogram(
        [island], rate, width=1024, window="hann", frequency_max=rate / 2, rows=64
    )
    np.testing.assert_array_equal(fast_256, fast_1)
    monkeypatch.undo()

    # Intro-delayed dithered near-Nyquist tone at 44.1 kHz (non-power-of-two width=882, prev=None at onset)
    sr44 = 44100
    n44 = int(0.4 * sr44)
    rng2 = np.random.default_rng(99)
    sig = rng2.normal(0.0, 0.08, n44)
    onset = int(0.12 * sr44)
    t_tail = np.arange(n44 - onset, dtype=np.float64) / sr44
    dither = rng2.uniform(-2.0 ** -16, 2.0 ** -16, len(t_tail))
    sig[onset:] = 0.4 * np.cos(2.0 * np.pi * 22045.0 * t_tail + 0.3) + dither
    _assert_inspection_matches_reference(sig, sr44, "high")


def test_low_inspection_peak_memory_is_bounded() -> None:
    rate = 48000
    sig = np.random.default_rng(5).normal(0.0, 0.05, 30 * rate).astype(np.float32)
    tracemalloc.start()
    try:
        spectrum.inspection_spectrogram(sig, rate, "low")
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < 120 * 1024 * 1024


def test_full_spectrogram_cancellation_aborts_cleanly_including_parallel_bands() -> None:
    rate = 44100
    # Exceed _PARALLEL_BAND_MIN_SAMPLES (131_072) so ThreadPoolExecutor path is exercised
    n_samples = max(4 * rate, spectrum._PARALLEL_BAND_MIN_SAMPLES + 4096)
    audio = np.random.default_rng(11).normal(0.0, 0.1, (2, n_samples))

    # Immediate cancellation during parallel _build_endpoint_bands
    with pytest.raises(CancelledError):
        spectrum.full_spectrogram(
            [audio[0], audio[1]],
            rate,
            width=1024,
            window="hann",
            frequency_max=rate / 2,
            rows=64,
            cancelled=lambda: True,
        )

    # Mid-flight cancellation during scan-cache / interior chunks
    calls = 0

    def cancel_after_six() -> bool:
        nonlocal calls
        calls += 1
        return calls > 6

    with pytest.raises(CancelledError):
        spectrum.full_spectrogram(
            [audio[0], audio[1]],
            rate,
            width=1024,
            window="hann",
            frequency_max=rate / 2,
            rows=64,
            cancelled=cancel_after_six,
        )


def test_spectrogram_recompute_worker_honors_cancellation(monkeypatch) -> None:
    pytest.importorskip("PySide6")
    from sessionprepgui.waveform import compute as compute_mod

    seen_cancelled = []

    def fake_mel(channels, sr, *, n_fft, window, cancelled=None, **kwargs):
        seen_cancelled.append(cancelled)
        assert callable(cancelled)
        if cancelled():
            raise CancelledError()
        return np.zeros((16, 4), dtype=np.float32)

    monkeypatch.setattr(compute_mod, "compute_mel_spectrogram", fake_mel)
    worker = compute_mod.SpectrogramRecomputeWorker([np.zeros(4096)], 44100)
    emitted: list[object] = []
    worker.completed.connect(emitted.append)
    worker.cancel()
    worker.run()
    assert len(seen_cancelled) == 1
    assert emitted == []


def test_repair_preview_shares_rms_cumsums_and_evicts_lru_entries(tmp_path, monkeypatch) -> None:
    pytest.importorskip("PySide6")
    import time

    import soundfile as sf
    from PySide6.QtWidgets import QApplication
    from qt_helpers import dispose_window

    from sessionprepgui import mainwindow, settings
    from sessionprepgui.daw import SessionAssemblyController
    from sessionprepgui.waveform import compute as compute_mod
    from sessionpreplib.models import SessionContext, TrackContext

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(mainwindow, "load_config", settings.build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *args: None)
    monkeypatch.setattr(
        SessionAssemblyController,
        "configure_daw_processors",
        lambda self: setattr(self._state, "daw_processors", []),
    )
    rate = 44100
    t = np.arange(rate, dtype=np.float64) / rate
    audio = np.column_stack([0.3 * np.sin(2.0 * np.pi * 110.0 * t), 0.3 * np.cos(2.0 * np.pi * 110.0 * t)])
    wav_path = tmp_path / "bass.wav"
    sf.write(wav_path, audio, rate, subtype="PCM_24")

    full_calls = 0
    prefix_calls = 0
    real_full = compute_mod.full_spectrogram
    real_prefix = compute_mod.squared_sample_prefix

    def counting_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return real_full(*args, **kwargs)

    def counting_prefix(*args, **kwargs):
        nonlocal prefix_calls
        prefix_calls += 1
        return real_prefix(*args, **kwargs)

    monkeypatch.setattr(compute_mod, "full_spectrogram", counting_full)
    monkeypatch.setattr(compute_mod, "squared_sample_prefix", counting_prefix)
    win = mainwindow.SessionPrepWindow()

    def _wait_preview() -> None:
        deadline = time.monotonic() + 10.0
        app.processEvents()
        while (win.repair_preview.worker is not None or win.repair_preview.pending) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        app.processEvents()

    try:
        track = TrackContext(
            "bass.wav", str(wav_path), audio, rate, 2, len(audio), "24-bit", "PCM_24", 1.0,
        )
        win.state.session = SessionContext(tracks=[track], config={})
        win.detail_controller.show_track_detail(track)
        _wait_preview()
        assert full_calls == 0
        assert prefix_calls == 2  # 2 channels computed once for Original base

        # Toggle Waveform -> Spectrogram -> Waveform -> Spectrogram
        panel = win.phase2_page.wf_panel
        panel.spec_action.trigger()
        _wait_preview()
        assert full_calls == 1
        assert prefix_calls == 2  # Reused base rms_cumsums without recomputing!

        panel.wf_action.trigger()
        _wait_preview()
        assert full_calls == 1

        panel.spec_action.trigger()
        _wait_preview()
        assert full_calls == 1
        assert panel.waveform._spec_renderer._spec_db is not None

        # Verify rms_cumsums arrays are shared across cached entries
        entries = list(win.repair_preview.cache.values())
        assert len(entries) == 2
        assert np.shares_memory(entries[0]["rms_cumsums"][0], entries[1]["rms_cumsums"][0])
        assert entries[0]["rms_cumsums"][0] is entries[1]["rms_cumsums"][0]

        # Exceed _CACHE_MAX_ENTRIES (8) across FFT sizes and windows; verify LRU cap and shared base
        for n_fft in (512, 1024, 2048, 4096):
            for win_name in ("hann", "hamming", "blackmanharris"):
                panel.waveform._spec_renderer.set_n_fft(n_fft)
                panel.waveform._spec_renderer.set_window(win_name)
                win.repair_preview.request()
                _wait_preview()
        assert len(win.repair_preview.cache) == win.repair_preview._CACHE_MAX_ENTRIES
        assert len(win.repair_preview._base_cache) == 1
        assert prefix_calls == 2
        cached_vals = list(win.repair_preview.cache.values())
        assert all(v["rms_cumsums"][0] is cached_vals[0]["rms_cumsums"][0] for v in cached_vals)

        # Play-during-mode-toggle interleaving must not deadlock or leave plot loading
        played = []
        monkeypatch.setattr(win.repair_preview._playback, "play", lambda *a, **kw: played.append(a))
        panel.wf_action.trigger()
        win.repair_preview.play(1024, "as_is", None)
        _wait_preview()
        assert len(played) == 1
        assert not panel.waveform.is_loading
    finally:
        dispose_window(win)
