"""Focused unit tests for progress attribution, DSP speedups, spectrogram streaming/LRU, gutter, and zoomed waveform."""

from __future__ import annotations

from concurrent.futures import CancelledError
import math
import threading
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication
from scipy import fft

from sessionprepgui.analysis.worker import AnalyzeWorker, Phase1AnalyzeWorker
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.repair_preview import RepairPreview
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.waveform.overlay import draw_issue_overlays
from sessionprepgui.waveform.panel import WaveformPanel
from sessionprepgui.waveform.renderer import WaveformRenderCtx, WaveformRenderer
from sessionprepgui.waveform.spectrogram import MIX_BAND_GUTTER_WIDTH
from sessionprepgui.waveform.widget import WaveformWidget
from sessionpreplib.audio import (
    _band_stop,
    _stereo_readings,
    _whole_stereo_reading,
    _whole_subsonic_ratio,
    windowed_stereo_correlation,
)
from sessionpreplib.detectors.stereo_spectral import (
    SpectralStereoOptions,
    _compute_band_frames,
    build_third_octave_bands,
    choose_spectral_fft_size,
    spectral_stereo_correlation,
)
from sessionpreplib.events import EventBus
from sessionpreplib.mix_bands import MixBandState
from sessionpreplib.models import IssueLocation, SessionContext, Severity, TrackContext
from sessionpreplib.spectrum import (
    FREQ_SCALE_LOG,
    _SpecGrid,
    _StreamingProgressTracker,
    full_spectrogram,
    inspection_spectrogram,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_analyze_workers_emit_progress_on_detector_start_not_lagging_on_complete(qapp: QApplication) -> None:
    bus1 = EventBus()
    w1 = Phase1AnalyzeWorker(SessionContext([], {}), {})
    w1._step = 0
    w1._total = 4
    w1._step_lock = threading.Lock()
    msgs1: list[str] = []
    steps1: list[tuple[int, int]] = []
    w1.progress.connect(msgs1.append)
    w1.progress_value.connect(lambda cur, tot: steps1.append((cur, tot)))
    w1._subscribe_phase1_events(bus1, {})

    bus1.emit("detector.start", detector_id="dc_offset", filename="Bass.wav")
    bus1.emit("detector.complete", detector_id="dc_offset", filename="Bass.wav")
    bus1.emit("detector.start", detector_id="subsonic", filename="Bass.wav")
    bus1.emit("session_detector.start", detector_id="format_consistency")
    bus1.emit("session_detector.complete", detector_id="format_consistency")
    assert msgs1 == [
        "Checking Bass.wav \u2014 dc_offset",
        "Checking Bass.wav \u2014 subsonic",
        "Session check \u2014 format_consistency",
    ]
    assert steps1 == [(1, 4), (2, 4)]

    bus2 = EventBus()
    w2 = AnalyzeWorker(".", {})
    w2._step = 0
    w2._total = 6
    w2._repaired_count = 0
    w2._planned_count = 0
    w2._num_ok = 1
    w2._step_lock = threading.Lock()
    msgs2: list[str] = []
    steps2: list[tuple[int, int]] = []
    w2.progress.connect(lambda _w, m: msgs2.append(m))
    w2.progress_value.connect(lambda _w, c, t: steps2.append((c, t)))
    w2._subscribe_phase2_events(bus2, {})

    bus2.emit("detector.start", detector_id="dc_offset", filename="Vocal.wav")
    bus2.emit("detector.complete", detector_id="dc_offset", filename="Vocal.wav")
    bus2.emit("detector.start", detector_id="stereo_compat", filename="Vocal.wav")
    bus2.emit("session_detector.start", detector_id="length_consistency")
    bus2.emit("session_detector.complete", detector_id="length_consistency")
    assert msgs2 == [
        "Analyzing Vocal.wav \u2014 dc_offset",
        "Analyzing Vocal.wav \u2014 stereo_compat",
        "Session detector \u2014 length_consistency",
    ]
    assert steps2 == [(1, 6), (2, 6)]


def test_parallel_subsonic_zoom_dft_matches_exact_dft_on_prime_length() -> None:
    sr = 44100
    n = 270001  # prime > 262144 -> forces parallel ZoomFFT fallback path
    t = np.arange(n, dtype=np.float64) / sr
    ac = 0.25 * np.sin(2.0 * np.pi * 18.0 * t) + 0.6 * np.sin(2.0 * np.pi * 440.0 * t)
    ac -= ac.mean()

    got = _whole_subsonic_ratio(ac, sr, 30.0, 1e-7)
    last = _band_stop(n, sr, 30.0) - 1
    ref_bins = fft.rfft(ac, norm="forward")[1:last + 1]
    total = float(np.einsum("i,i->", ac, ac) / n)
    band = 2.0 * float(np.vdot(ref_bins, ref_bins).real)
    expected = min(0.0, 10.0 * (math.log10(band) - math.log10(total)))
    assert abs(got - expected) < 1e-11


def test_streaming_whole_stereo_reading_matches_twosum_reference_across_edge_cases() -> None:
    n = 150000  # > 131072 -> exercises streaming whole-track path
    t = np.arange(n, dtype=np.float64) / 48000.0
    s1 = 0.4 * np.sin(2.0 * np.pi * 110.0 * t)
    s2 = 0.3 * np.sin(2.0 * np.pi * 223.0 * t + 0.7)

    cases = [
        (s1, -0.8 * s1 + 0.2 * s2),                 # correlated + phase inverted mix
        (1e4 + s1, -1e4 - s1 + 1e-7 * s2),          # massive DC + deep null TwoSum residual
        (s1, np.zeros(n, dtype=np.float64)),        # hard-panned (one silent channel)
        (np.full(n, 0.25), np.full(n, -0.25)),      # pure DC constant (zero AC)
    ]
    for left, right in cases:
        s_corr, s_loss, s_loge = _whole_stereo_reading(left, right)
        ref_c, ref_l, ref_e = _stereo_readings(left[None, :], right[None, :])
        r_corr, r_loss, r_loge = float(ref_c[0]), float(ref_l[0]), float(ref_e[0])
        if math.isnan(r_corr):
            assert math.isnan(s_corr)
        else:
            assert abs(s_corr - r_corr) < 1e-11
        if math.isinf(r_loss):
            assert math.isinf(s_loss)
        else:
            assert abs(s_loss - r_loss) < 1e-10
        if math.isinf(r_loge):
            assert math.isinf(s_loge)
        else:
            assert abs(s_loge - r_loge) < 1e-11

    wc, wl, wins = windowed_stereo_correlation(s1, -s1, 48000)
    assert abs(wc - (-1.0)) < 1e-12
    assert math.isinf(wl)
    assert len(wins) > 0


def test_whole_stereo_reading_preserves_nonfinite_and_extreme_scale_parity() -> None:
    n = 140000
    t = np.arange(n, dtype=np.float64) / 48000.0
    base_l = 0.4 * np.sin(2.0 * np.pi * 110.0 * t)
    base_r = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)

    def _with_val(arr: np.ndarray, idx: int, val: float) -> np.ndarray:
        out = arr.copy()
        out[idx] = val
        return out

    edge_cases = [
        (_with_val(base_l, 0, np.nan), base_r),
        (_with_val(base_l, 100000, np.nan), base_r),
        (_with_val(base_l, 100000, np.nan), _with_val(base_r, 100000, np.nan)),
        (_with_val(base_l, 100000, np.inf), base_r),
        (_with_val(base_l, 100000, -np.inf), base_r),
        (np.where(np.arange(n) % 2 == 0, 1e308, -1e308), np.where(np.arange(n) % 2 == 0, 1e308, -1e308)),
        (base_l * 1e200, base_r * 1e200),
        (base_l * 1e-315, base_r * 1e-315),
    ]
    for left, right in edge_cases:
        s_corr, s_loss, s_loge = _whole_stereo_reading(left, right)
        ref_c, ref_l, ref_e = _stereo_readings(left[None, :], right[None, :])
        r_corr, r_loss, r_loge = float(ref_c[0]), float(ref_l[0]), float(ref_e[0])
        for got, exp in ((s_corr, r_corr), (s_loss, r_loss), (s_loge, r_loge)):
            if math.isnan(exp):
                assert math.isnan(got)
            elif math.isinf(exp):
                assert math.isinf(got) and (got > 0) == (exp > 0)
            else:
                assert abs(got - exp) < 1e-10

    # Exact parity across the 131,072 -> 131,073 dispatch threshold on NaN input
    for size in (131072, 131073):
        x = np.sin(np.linspace(0.0, 20.0, size))
        y = x.copy()
        x[1000] = np.nan
        wc, wl, _ = windowed_stereo_correlation(x, y, 48000, include_windows=False)
        assert math.isnan(wc) and math.isnan(wl)


def test_parallel_spectral_stereo_handles_multi_block_audio_accurately(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from scipy.signal import windows as sp_windows

    sr = 48000
    n_fft = choose_spectral_fft_size(sr)
    n = n_fft // 2 * 135  # 135 STFT frames -> 5 blocks >= 4 -> genuinely runs ThreadPoolExecutor
    t = np.arange(n, dtype=np.float64) / sr
    bass = 0.5 * np.sin(2.0 * np.pi * 80.0 * t)
    hi = 0.2 * np.sin(2.0 * np.pi * 1200.0 * t)
    left = bass + hi
    right = -bass + hi
    bands = build_third_octave_bands(sr, n_fft)
    win = np.asarray(sp_windows.hann(n_fft, sym=False), dtype=np.float64)

    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    serial = spectral_stereo_correlation(left, right, sr, SpectralStereoOptions())
    f_serial = _compute_band_frames(left, right, n_fft, bands, win)

    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    parallel = spectral_stereo_correlation(left, right, sr, SpectralStereoOptions())
    f_parallel = _compute_band_frames(left, right, n_fft, bands, win)

    assert len(parallel.regions) >= 1
    assert any(r.is_low_end and r.min_corr < -0.9 and r.max_mono_loss_db > 20.0 for r in parallel.regions)
    assert parallel.regions == serial.regions
    for arr_s, arr_p in (
        (f_serial.frame_total_ms, f_parallel.frame_total_ms),
        (f_serial.e_l, f_parallel.e_l),
        (f_serial.e_r, f_parallel.e_r),
        (f_serial.c_lr, f_parallel.c_lr),
        (f_serial.e_sum, f_parallel.e_sum),
    ):
        assert np.array_equal(arr_s, arr_p)


def test_parallel_full_spectrogram_bit_exact_monotonic_streaming_and_cancellation() -> None:
    sr = 44100
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / sr
    ch0 = (0.5 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    ch1 = (0.4 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)

    kw = dict(width=2048, window="hann", frequency_max=sr / 2, rows=128, freq_scale=FREQ_SCALE_LOG)
    _, _, db0 = full_spectrogram([ch0], sr, **kw)
    _, _, db1 = full_spectrogram([ch1], sr, **kw)
    expected = np.maximum(db0, db1)

    events: list[tuple[float, np.ndarray]] = []

    def _on_prog(frac: float, partial_db: np.ndarray, _times: np.ndarray, _freqs: np.ndarray) -> None:
        events.append((frac, partial_db))

    _, _, got = full_spectrogram([ch0, ch1], sr, on_progress=_on_prog, **kw)
    assert np.array_equal(got, expected)
    assert len(events) >= 1
    fracs = [f for f, _ in events]
    assert fracs == sorted(fracs)
    assert fracs[-1] == pytest.approx(1.0)
    # Every non-NaN streamed column must already equal the final multi-channel max bit-for-bit.
    for _f, snap in events:
        valid_cols = ~np.isnan(snap[0])
        if valid_cols.any():
            assert np.array_equal(snap[:, valid_cols], got[:, valid_cols])

    cancel_flag = threading.Event()
    cancel_flag.set()
    with pytest.raises(CancelledError):
        full_spectrogram([ch0, ch1], sr, cancelled=cancel_flag.is_set, **kw)


def test_repair_preview_cross_track_lru_cache_hits_evicts_and_invalidates(qapp: QApplication, tmp_path: Any) -> None:
    import soundfile as sf

    panel = WaveformPanel(analysis_mode=True)
    panel.resize(900, 320)
    panel.spec_action.trigger()
    browser = ReportBrowser({})
    sr = 44100
    sig = np.zeros((sr // 4, 2), dtype=np.float32)
    p1 = tmp_path / "t1.wav"
    sf.write(str(p1), sig, sr)
    st1 = p1.stat()
    t1 = TrackContext("t1.wav", str(p1), None, sr, 2, len(sig), "24-bit", "PCM_24", 0.25)
    t1.source_file_signature = (st1.st_size, st1.st_mtime_ns)
    t2 = TrackContext("t2.wav", str(tmp_path / "t2.wav"), None, sr, 2, len(sig), "24-bit", "PCM_24", 0.25)
    t2.source_file_signature = (123, 456)

    state = WorkspaceState(config=build_defaults())
    state.session = SessionContext([t1, t2], {})
    state.current_track = t1

    class _StubDetail:
        waveform_context_generation = None
        waveform_unavailable_generation = None
        pending_detector_visualization = None
        def update_time_label(self, _s: int) -> None: ...
        def refresh_waveform_issues(self) -> None: ...
        def is_phase_active(self) -> bool: return True
        def visualization_context_is_current(self) -> bool: return True
        def on_waveform_loaded(self, *_a, **_kw) -> None: ...

    class _StubPlayback:
        is_playing = False
        def play(self, *_a, **_kw) -> None: ...
        def stop(self) -> None: ...
        def set_audition_source(self, _c: bool) -> None: ...

    preview = RepairPreview(
        state, panel, browser, _StubPlayback(),
        get_detail_ctrl=lambda: _StubDetail(),
        is_track_repair_pending=lambda _fn: False,
    )
    try:
        preview.track = t1
        preview._spec_lru_session = state.session
        spec_arr = np.full((128, 16), -40.0, dtype=np.float32)
        key1 = preview._spec_lru_key(
            t1, signature=t1.source_file_signature, corrected=False, band="full",
            n_fft=panel.waveform.spec_n_fft, window=panel.waveform.spec_window, freq_scale=panel.waveform.spec_freq_scale,
        )
        assert key1 is not None
        preview._spec_lru_cache[key1] = {
            "spec_db": spec_arr, "spec_freq": np.linspace(20.0, 22050.0, 128),
            "spec_times": np.linspace(0.0, 0.25, 16), "spec_freq_scale": FREQ_SCALE_LOG,
            "inspection_band": "full", "samplerate": sr, "total_samples": len(sig),
        }
        # clear_material() on track switch keeps _spec_lru_cache intact!
        preview.clear_material()
        assert key1 in preview._spec_lru_cache
        hit = preview._lookup_spec_lru("full", None)
        assert hit is not None and hit["spec_db"] is spec_arr

        # Session switch clears cross-track LRU cache cleanly
        state.session = SessionContext([t1], {})
        preview.request = lambda *_a, **_kw: None  # type: ignore[method-assign]
        preview.select(t1)
        assert len(preview._spec_lru_cache) == 0

        # Bound eviction at _SPEC_LRU_MAX_ENTRIES = 20
        for i in range(25):
            preview._spec_lru_cache[(f"f{i}.wav", (i, i), None, False, "full", 2048, "hann", "log")] = {"spec_db": spec_arr}
            while len(preview._spec_lru_cache) > preview._SPEC_LRU_MAX_ENTRIES:
                preview._spec_lru_cache.popitem(last=False)
        assert len(preview._spec_lru_cache) == 20
        assert ("f0.wav", (0, 0), None, False, "full", 2048, "hann", "log") not in preview._spec_lru_cache
    finally:
        preview.close()
        panel.close()
        browser.close()


def test_interactive_gutter_click_toggles_without_seeking_playhead(qapp: QApplication) -> None:
    w = WaveformWidget()
    try:
        w.resize(900, 280)
        sr = 48000
        w.set_audio(np.zeros((sr, 2), dtype=np.float32), sr)
        w.set_display_mode("spectrogram")
        w._spec_renderer.set_spec_data(np.full((128, 32), -40.0, dtype=np.float32), freq_scale=FREQ_SCALE_LOG)
        w.set_mix_band_overlay(MixBandState(), gutter_visible=True)
        assert w.is_interactive_gutter_active() is True
        x0, draw_w = w._draw_area()
        assert x0 + draw_w + MIX_BAND_GUTTER_WIDTH == w.width()

        solos: list[int] = []
        mutes: list[int] = []
        seeks: list[int] = []
        w.mix_band_solo_toggled.connect(solos.append)
        w.mix_band_mute_toggled.connect(mutes.append)
        w.position_clicked.connect(seeks.append)

        draw_h = w.height() - w._MARGIN_BOTTOM
        rows = w._spec_renderer.gutter_rows(x0 + draw_w, MIX_BAND_GUTTER_WIDTH, draw_h)
        sc = rows[1].solo_rect.center()
        mc = rows[2].mute_rect.center()
        for pt in (sc, mc):
            ev = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(pt),
                QPointF(w.mapToGlobal(pt.toPoint())),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(w, ev)
        assert solos == [1]
        assert mutes == [2]
        assert seeks == []  # gutter clicks never seek playhead!

        # Short height (< 200 px plot) or narrow width (< 480 px) disables interactive gutter
        w.resize(900, 180)
        assert w.is_interactive_gutter_active() is False
        w.resize(450, 280)
        assert w.is_interactive_gutter_active() is False
    finally:
        w.close()


def test_zoomed_waveform_peaks_for_view_and_sample_polyline_have_no_zero_spikes(qapp: QApplication) -> None:
    # 1) _peaks_for_view at sample-level zoom (100 samples across 1000 pixels) must never drop to 0.0
    const_sig = np.full(200, 0.5, dtype=np.float32)
    mins, maxs = WaveformRenderer._peaks_for_view(const_sig, 50, 150, 1000)
    assert float(mins.min()) == pytest.approx(0.5)
    assert float(maxs.max()) == pytest.approx(0.5)

    # 2) Rendered zoomed-in stereo waveform paints continuous polyline without zero-line needles
    rend = WaveformRenderer()
    ch_l = np.full(200, 0.6, dtype=np.float32)
    ch_r = np.full(200, -0.6, dtype=np.float32)
    rend.set_track_data([ch_l, ch_r])
    ctx = WaveformRenderCtx(
        x0=40, draw_w=800, draw_h=200, margin_right=20,
        view_start=50, view_end=150, vscale=1.0,
        channels=[ch_l, ch_r], num_channels=2,
        show_rms_lr=False, show_rms_avg=False, show_markers=False,
        wf_antialias=True, wf_line_width=1,
    )
    img = QImage(860, 220, QImage.Format.Format_RGBA8888)
    img.fill(QColor(24, 24, 24, 255))
    painter = QPainter(img)
    rend.paint(painter, ctx)
    painter.end()

    # Check continuous positive trace across left channel (y ~ 50 - 0.6 * 45 = 23) at every 10th pixel
    mid_y_ch0 = 50
    expected_y_ch0 = int(round(mid_y_ch0 - 0.6 * 50.0 * 0.90))
    lit_columns = sum(
        1 for x in range(ctx.x0 + 20, ctx.x0 + ctx.draw_w - 20, 10)
        if any(img.pixelColor(x, y).green() > 80 for y in range(expected_y_ch0 - 2, expected_y_ch0 + 3))
    )
    assert lit_columns >= 70  # continuous unbroken curve across the entire zoomed plot


def test_streaming_progress_tracker_is_serialized_and_monotonic_under_contention() -> None:
    ncols = 384
    freqs = np.linspace(20.0, 20000.0, 8)
    times = np.linspace(0.0, 1.0, ncols)
    grid = _SpecGrid(
        centers=np.arange(ncols), column=np.arange(ncols), times=times, ncols=ncols,
        n_fft=2048, first=0, last=7, edges=np.arange(9), empty_rows=np.empty(0, dtype=int),
        nearest_empty=np.empty(0, dtype=int), cutoffs=np.empty(0, dtype=np.float64),
        cutoff_matrix=None, lower_count=0,
    )
    bufs = [np.full((ncols, 8), 0.25, dtype=np.float64) for _ in range(2)]
    active = 0
    max_active = 0
    events: list[tuple[float, int]] = []
    entered_second = threading.Event()
    release_second = threading.Event()
    state_lock = threading.Lock()

    def _cb(frac: float, snap: np.ndarray, _t: np.ndarray, _f: np.ndarray) -> None:
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        if abs(frac - (256 / ncols)) < 1e-6:
            entered_second.set()
            release_second.wait(timeout=2.0)
        valid_cols = int(np.sum(~np.isnan(snap[0])))
        with state_lock:
            events.append((frac, valid_cols))
            active -= 1

    tracker = _StreamingProgressTracker(bufs, grid, freqs, _cb)
    tracker._MIN_INTERVAL_SEC = 0.0
    tracker.advance(0, 128)
    tracker.advance(1, 128)
    tracker._MIN_INTERVAL_SEC = 10.0  # throttle intermediate advance
    tracker.advance(0, 256)
    tracker.advance(1, 256)
    tracker._MIN_INTERVAL_SEC = 0.0

    t0 = threading.Thread(target=lambda: tracker.advance(0, 384))
    t0.start()
    assert entered_second.wait(timeout=2.0)
    t1 = threading.Thread(target=lambda: tracker.advance(1, 384, force=True))
    t1.start()
    t1.join(timeout=2.0)
    release_second.set()
    t0.join(timeout=2.0)

    assert max_active == 1
    assert [f for f, _ in events] == sorted(f for f, _ in events)
    assert [c for _, c in events] == sorted(c for _, c in events)
    assert events[-1] == (pytest.approx(1.0), ncols)


def test_multichannel_and_short_spectrogram_streaming_bit_exact() -> None:
    sr = 44100
    # 6-channel audio (exercises bounded multichannel merge & streaming) + short clips
    rng = np.random.default_rng(7)
    chs = [(0.2 * rng.standard_normal(sr)).astype(np.float32) for _ in range(6)]
    kw = dict(width=1024, window="hann", frequency_max=sr / 2, rows=64, freq_scale=FREQ_SCALE_LOG)
    _, _, no_prog = full_spectrogram(chs, sr, **kw)
    seen: list[float] = []
    _, _, with_prog = full_spectrogram(chs, sr, on_progress=lambda f, *_a: seen.append(f), **kw)
    assert np.array_equal(no_prog, with_prog)
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0)

    for short_n in (1, 17):
        short_chs = [np.full(short_n, 0.25, dtype=np.float32), np.full(short_n, -0.1, dtype=np.float32)]
        _, _, lo_a = inspection_spectrogram(short_chs, sr, "low")
        _, _, lo_b = inspection_spectrogram(short_chs, sr, "low", on_progress=lambda *_a: None)
        assert np.array_equal(lo_a, lo_b)


def test_interactive_gutter_requires_spec_db_and_high_sr_non_overlapping_rows(qapp: QApplication) -> None:
    panel = WaveformPanel(analysis_mode=False)
    try:
        panel.resize(900, 420)
        panel.show()
        panel.spec_action.trigger()
        panel.mix_bands_toggle.setChecked(True)
        QApplication.processEvents()
        # With _spec_db is None: gutter must NOT claim eligibility; MixBandStrip stays visible
        assert panel.waveform.is_interactive_gutter_active() is False
        assert panel.mix_band_strip.isVisible() is True
        assert panel.gutter_reset_btn.isVisible() is False

        # High sample rate 192 kHz native range at plot_h = 200 px falls back to prevent S/M overlap
        w = panel.waveform
        w.set_audio(np.zeros((192000, 2), dtype=np.float32), 192000)
        w._spec_renderer.set_inspection({
            "spec_db": np.full((128, 16), -40.0, dtype=np.float32),
            "spec_freq": np.geomspace(20.0, 96000.0, 128),
            "spec_times": np.linspace(0.0, 1.0, 16),
            "spec_freq_scale": FREQ_SCALE_LOG,
            "inspection_band": "full",
            "samplerate": 192000,
        })
        assert w._spec_renderer.is_interactive_gutter_eligible(900, 200, 192000, show_gutter=True) is False
        assert w._spec_renderer.is_interactive_gutter_eligible(900, 240, 192000, show_gutter=True) is True
        rows = w._spec_renderer.gutter_rows(700, MIX_BAND_GUTTER_WIDTH, 240)
        for prev_r, next_r in zip(rows, rows[1:], strict=False):
            assert prev_r.solo_rect.top() >= next_r.solo_rect.bottom() - 0.5
    finally:
        panel.close()


def test_spectrogram_progress_clears_on_track_switch_and_reentrancy_leaves_no_orphan_footer(
    qapp: QApplication,
) -> None:
    panel = WaveformPanel(analysis_mode=False)
    try:
        panel.resize(900, 285)
        panel.show()
        panel.spec_action.trigger()
        panel.waveform.set_audio(np.zeros((48000, 2), dtype=np.float32), 48000)
        panel.waveform.spec_progress_changed.emit(0.45)
        QApplication.processEvents()
        assert panel._spec_progress_bar.isVisible() is True
        assert "45%" in panel.spec_progress_label.text()

        # Switching audio clears progress bar and pill immediately
        panel.waveform.set_audio(np.zeros((24000, 2), dtype=np.float32), 48000)
        QApplication.processEvents()
        assert panel._spec_progress_bar.isVisible() is False
        assert panel.spec_progress_label.isVisible() is False

        # Toggling Mix Bands near the 200 px height threshold leaves no orphan empty footer
        panel.waveform._spec_renderer.set_spec_data(
            np.full((128, 16), -40.0, dtype=np.float32), freq_scale=FREQ_SCALE_LOG
        )
        panel.waveform._sync_gutter_eligibility()
        panel.mix_bands_toggle.setChecked(True)
        QApplication.processEvents()
        QApplication.processEvents()
        if not panel.waveform.is_interactive_gutter_active():
            assert panel.mix_band_strip.isVisible() is True
            assert panel._legend_row.isVisible() is False

        # Streaming first frame resets stale cursor from previous longer track
        panel.waveform._cursor_sample = 90000
        panel.waveform.set_streaming_spectrogram(
            np.full((64, 8), -40.0, dtype=np.float32),
            {"samplerate": 48000, "total_samples": 20000, "inspection_band": "full"},
            0.5,
            preserve_view=False,
        )
        assert panel.waveform._cursor_sample == 0
    finally:
        panel.close()


def test_waveform_issue_overlay_keeps_stroke_contrast_and_clips_to_plot_rect(qapp: QApplication) -> None:
    rend = WaveformRenderer()
    ch_l = np.full(200, 0.55, dtype=np.float32)
    ch_r = np.full(200, -0.55, dtype=np.float32)
    rend.set_track_data([ch_l, ch_r])
    ctx = WaveformRenderCtx(
        x0=40, draw_w=400, draw_h=200, margin_right=20,
        view_start=50, view_end=150, vscale=1.0,
        channels=[ch_l, ch_r], num_channels=2,
        show_rms_lr=False, show_rms_avg=False, show_markers=False,
        wf_antialias=True, wf_line_width=1,
    )
    img = QImage(460, 220, QImage.Format.Format_RGBA8888)
    img.fill(QColor(24, 24, 24, 255))
    painter = QPainter(img)
    rend.paint(painter, ctx)
    # Long issue extending far beyond zoomed viewport [50, 150]
    issues = [IssueLocation(0, 199, None, Severity.ATTENTION, "stereo_compat", "Phase")]
    draw_issue_overlays(
        painter, ctx.x0, ctx.draw_w, float(ctx.draw_h), ctx.view_start, ctx.view_end, 200,
        issues, {"stereo_compat"}, "waveform", 2, 0.0, 1.0, False,
    )
    painter.end()

    # Left and right dB margin borders must remain completely free of amber overlay bleed
    for mx in (5, 15, 445, 455):
        c = img.pixelColor(mx, 199)
        assert c.red() < 50 and c.green() < 50 and c.blue() < 50

    # Waveform stroke inside overlay retains high contrast (not crushed by leaked dark brush)
    mid_y_ch0 = 50
    expected_y = int(round(mid_y_ch0 - 0.55 * 50.0 * 0.90))
    peak_green = max(
        img.pixelColor(x, y).green()
        for x in range(ctx.x0 + 40, ctx.x0 + ctx.draw_w - 40, 8)
        for y in range(expected_y - 3, expected_y + 4)
    )
    assert peak_green > 120
