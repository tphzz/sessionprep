"""Unit tests for Logarithmic spectrogram scaling, generic 2D overlay labels, and mix-band overlays."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from sessionpreplib.detectors.stereo_compat import StereoCompatDetector
from sessionpreplib.mix_bands import MixBandState
from sessionpreplib.models import IssueLocation, Severity, TrackContext
from sessionpreplib.spectrum import FREQ_SCALE_LOG, FREQ_SCALE_MEL, full_spectrogram, hz_to_log
from sessionprepgui.waveform.overlay import draw_issue_overlays, issue_y_bounds
from sessionprepgui.waveform.spectrogram import SpecRenderCtx, SpectrogramRenderer


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_full_spectrogram_log_scale_gives_high_low_end_resolution() -> None:
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 80.0 * t)
    _, freqs_log, db_log = full_spectrogram(
        [sig], sr, width=2048, window="hann", frequency_max=sr / 2, rows=256, freq_scale=FREQ_SCALE_LOG
    )
    _, freqs_mel, db_mel = full_spectrogram(
        [sig], sr, width=2048, window="hann", frequency_max=sr / 2, rows=256, freq_scale=FREQ_SCALE_MEL
    )
    assert db_log.shape == (256, db_mel.shape[1])
    log_low_rows = int(np.sum((freqs_log >= 20.0) & (freqs_log <= 125.0)))
    mel_low_rows = int(np.sum((freqs_mel >= 20.0) & (freqs_mel <= 125.0)))
    assert log_low_rows >= 60 and mel_low_rows <= 15
    assert freqs_log[0] == pytest.approx(20.0) and freqs_log[-1] == pytest.approx(sr / 2)

    with pytest.raises(ValueError, match="Unsupported frequency scale"):
        full_spectrogram([sig], sr, width=2048, window="hann", frequency_max=sr / 2, rows=64, freq_scale="bark")


def test_stereo_compat_detector_populates_generic_2d_overlay_metadata() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Out-of-phase 80 Hz bass + in-phase 1 kHz mid so low-end 2D cancellation triggers cleanly
    mid = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    bass = 0.4 * np.sin(2.0 * np.pi * 80.0 * t)
    audio = np.column_stack((mid + bass, mid - bass))
    track = TrackContext("Bass.wav", "Bass.wav", audio, sr, 2, len(t), "24-bit", "PCM_24", 2.0)

    det = StereoCompatDetector()
    det.configure({})
    res = det.analyze(track)
    assert res.issues, "Expected localized 2D stereo compatibility issues"
    issue = res.issues[0]
    assert issue.badge_text is not None and "dB" in issue.badge_text
    assert issue.intensity is not None and 0.0 <= issue.intensity <= 1.0
    assert issue.tooltip_title is not None and "Low End" in issue.tooltip_title
    assert issue.tooltip_detail is not None and "BASS" in issue.tooltip_detail


def test_log_scale_zoom_and_overlay_hit_test_parity(qapp: QApplication) -> None:
    rend = SpectrogramRenderer()
    assert rend.freq_scale == FREQ_SCALE_LOG
    rend.reset(48000)
    full_span = rend.mel_view_max - rend.mel_view_min
    assert full_span == pytest.approx(float(hz_to_log(22050.0) - hz_to_log(20.0)), abs=1e-3)

    # Zooming in on log scale works down to < 1 octave (not clamped by 50-mel minimum!)
    for _ in range(10):
        rend.freq_zoom(0.5, float(hz_to_log(100.0)), 48000)
    zoomed_span = rend.mel_view_max - rend.mel_view_min
    assert 0.24 <= zoomed_span <= 0.5

    # Paint/hit-test bounds match exact log positions
    rend.reset(48000)
    issue = IssueLocation(0, 48000, None, Severity.ATTENTION, "stereo_compat", "Phase", 60.0, 250.0)
    top_log, bot_log = issue_y_bounds(
        issue, 400, "spectrogram", 2, rend.mel_view_min, rend.mel_view_max, False, freq_scale=FREQ_SCALE_LOG
    )
    rend.set_freq_scale(FREQ_SCALE_MEL, 48000)
    top_mel, bot_mel = issue_y_bounds(
        issue, 400, "spectrogram", 2, rend.mel_view_min, rend.mel_view_max, False, freq_scale=FREQ_SCALE_MEL
    )
    # 60-250 Hz occupies a significantly larger vertical span on Log than on Mel!
    assert (bot_log - top_log) > (bot_mel - top_mel) * 2


def test_inline_and_floating_2d_overlay_pills_collision_and_top_edge_flip(qapp: QApplication) -> None:
    def _render_issues(issues: list[IssueLocation]) -> QImage:
        img = QImage(300, 200, QImage.Format.Format_RGBA8888)
        img.fill(QColor(250, 220, 140, 255))  # bright magma backdrop
        p = QPainter(img)
        draw_issue_overlays(
            p, 0, 300, 200.0, 0, 10000, 10000, issues, {"stereo_compat"},
            "spectrogram", 2, float(hz_to_log(20.0)), float(hz_to_log(20000.0)),
            False, freq_scale=FREQ_SCALE_LOG,
        )
        p.end()
        return img

    # Large box (w ~ 90 px, h ~ 40 px): interior pill renders inside box center
    large_with = _render_issues([
        IssueLocation(1000, 4000, None, Severity.ATTENTION, "stereo_compat", "Phase", 60.0, 250.0, badge_text="\u221226 dB", intensity=0.9)
    ])
    large_without = _render_issues([
        IssueLocation(1000, 4000, None, Severity.ATTENTION, "stereo_compat", "Phase", 60.0, 250.0, badge_text=None, intensity=0.9)
    ])
    assert large_with != large_without

    # Narrow box (w ~ 18 px < 44 px): renders floating pill ABOVE box (not inside)
    narrow_with = _render_issues([
        IssueLocation(3000, 3600, None, Severity.ATTENTION, "stereo_compat", "Phase", 60.0, 125.0, badge_text="\u221231 dB", intensity=1.0)
    ])
    narrow_without = _render_issues([
        IssueLocation(3000, 3600, None, Severity.ATTENTION, "stereo_compat", "Phase", 60.0, 125.0, badge_text=None, intensity=1.0)
    ])
    assert narrow_with != narrow_without
    top_y, _bot_y = issue_y_bounds(
        IssueLocation(3000, 3600, None, Severity.ATTENTION, "stereo_compat", "Phase", 60.0, 125.0),
        200.0, "spectrogram", 2, float(hz_to_log(20.0)), float(hz_to_log(20000.0)), False, freq_scale=FREQ_SCALE_LOG,
    )
    # Pixels ~10 px above narrow box top include dark pill background pixels (not bright magma backdrop)
    above_dark = [
        narrow_with.pixelColor(px, py).lightness()
        for px in range(92, 108)
        for py in range(max(2, top_y - 14), max(3, top_y - 4))
    ]
    assert min(above_dark) < 60

    # Top-edge narrow box (16-20 kHz, top_y near 0): floating pill flips BELOW box bottom
    top_issue = IssueLocation(
        4000, 4500, None, Severity.ATTENTION, "stereo_compat", "High", 16000.0, 20000.0, badge_text="\u221218 dB", intensity=0.8
    )
    top_with = _render_issues([top_issue])
    top_without = _render_issues([
        IssueLocation(4000, 4500, None, Severity.ATTENTION, "stereo_compat", "High", 16000.0, 20000.0, badge_text=None, intensity=0.8)
    ])
    assert top_with != top_without
    _, top_box_bot = issue_y_bounds(
        top_issue, 200.0, "spectrogram", 2, float(hz_to_log(20.0)), float(hz_to_log(20000.0)), False, freq_scale=FREQ_SCALE_LOG,
    )
    below_dark = [
        top_with.pixelColor(px, py).lightness()
        for px in range(118, 136)
        for py in range(min(190, top_box_bot + 3), min(199, top_box_bot + 16))
    ]
    assert min(below_dark) < 60


def test_mix_band_veil_and_gutter_render_in_full_and_linear_low_modes(qapp: QApplication) -> None:
    from sessionprepgui.waveform.spectrogram import MIX_BAND_GUTTER_WIDTH

    rend = SpectrogramRenderer()
    rend.reset(48000)
    spec = np.full((256, 64), -40.0, dtype=np.float32)
    rend.set_spec_data(spec, freq_scale=FREQ_SCALE_LOG)
    ctx_off = SpecRenderCtx(x0=40, draw_w=400, draw_h=220, view_start=0, view_end=48000, total_samples=48000, samplerate=48000, gutter_width=0)
    ctx_on = SpecRenderCtx(x0=40, draw_w=400, draw_h=220, view_start=0, view_end=48000, total_samples=48000, samplerate=48000, gutter_width=MIX_BAND_GUTTER_WIDTH)

    img_neutral = QImage(580, 240, QImage.Format.Format_RGBA8888)
    img_neutral.fill(QColor(20, 20, 20, 255))
    p = QPainter(img_neutral)
    rend.paint(p, ctx_off)
    rend.paint_mix_band_overlays(p, ctx_off, MixBandState(), show_gutter=False)
    p.end()

    img_active = QImage(580, 240, QImage.Format.Format_RGBA8888)
    img_active.fill(QColor(20, 20, 20, 255))
    p = QPainter(img_active)
    rend.paint(p, ctx_on)
    rend.paint_mix_band_overlays(p, ctx_on, MixBandState(solo_mask=0b00000011, mute_mask=0b00000001), show_gutter=True)
    p.end()
    assert img_active != img_neutral
    assert rend._gutter_active is True

    # Hit-test every interactive gutter row's Solo & Mute button rects
    rows = rend.gutter_rows(ctx_on.x0 + ctx_on.draw_w, ctx_on.gutter_width, ctx_on.draw_h)
    assert len(rows) == 8
    for row in rows:
        sc = row.solo_rect.center()
        mc = row.mute_rect.center()
        assert rend.hit_test_gutter(sc.x(), sc.y(), ctx_on) == (row.band_index, "solo")
        assert rend.hit_test_gutter(mc.x(), mc.y(), ctx_on) == (row.band_index, "mute")

    # Linear 0-100 Hz mode hides right gutter but still dims unheard >60 Hz BASS region when Solo SUB
    rend.set_inspection({
        "inspection_band": "low",
        "samplerate": 48000,
        "spec_freq": np.linspace(0.0, 100.0, 101),
        "spec_times": np.linspace(0.0, 1.0, 32),
        "spec_db": np.full((101, 32), -20.0, dtype=np.float32),
    })
    assert rend.is_interactive_gutter_eligible(600, 240, 48000, show_gutter=True) is False
    img_low = QImage(480, 240, QImage.Format.Format_RGBA8888)
    img_low.fill(QColor(20, 20, 20, 255))
    p = QPainter(img_low)
    rend.paint(p, ctx_off)
    rend.paint_mix_band_overlays(p, ctx_off, MixBandState(solo_mask=1 << 0), show_gutter=True)
    p.end()
    assert rend._gutter_active is False
    # Top pixel (90 Hz, unheard BASS) is darker than bottom pixel (30 Hz, audible SUB)
    top_luma = img_low.pixelColor(200, 20).lightness()
    bot_luma = img_low.pixelColor(200, 180).lightness()
    assert top_luma < bot_luma
    assert QRect(0, 0, 1, 1).isValid()


def test_waveform_widget_reserves_dedicated_width_for_mix_band_gutter(qapp: QApplication) -> None:
    from sessionprepgui.waveform.spectrogram import MIX_BAND_GUTTER_WIDTH
    from sessionprepgui.waveform.widget import WaveformWidget

    w = WaveformWidget()
    try:
        w.resize(1000, 300)
        w.set_display_mode("spectrogram")
        w._spec_renderer.set_spec_data(np.full((128, 16), -40.0, dtype=np.float32), freq_scale=FREQ_SCALE_LOG)
        w.set_mix_band_overlay(MixBandState(), gutter_visible=False)
        x0_off, draw_w_off = w._draw_area()
        w.set_mix_band_overlay(MixBandState(), gutter_visible=True)
        x0_on, draw_w_on = w._draw_area()
        assert x0_on == x0_off
        assert draw_w_off - draw_w_on == MIX_BAND_GUTTER_WIDTH - w._MARGIN_RIGHT
        assert x0_on + draw_w_on + MIX_BAND_GUTTER_WIDTH == w.width()
    finally:
        w.close()


def test_log_scale_spectrogram_sine_calibration_within_0_3_db() -> None:
    sr = 48000
    n = sr // 2
    t = np.arange(n, dtype=np.float64) / sr
    for freq_hz in (40.0, 100.0, 1000.0, 8000.0, 18000.0):
        sig = np.sin(2.0 * np.pi * freq_hz * t)
        _, freqs, spec_db = full_spectrogram(
            [sig], sr, width=2048, window="hann", frequency_max=sr / 2, rows=256, freq_scale=FREQ_SCALE_LOG
        )
        mid_col = spec_db[:, spec_db.shape[1] // 2]
        peak_db = float(np.max(mid_col))
        # Coherent full-scale (peak=1.0) sine peak bin on Hann window must be within +/-0.3 dB of 0 dBFS
        assert abs(peak_db - 0.0) <= 0.3, f"{freq_hz} Hz peak {peak_db:.3f} dBFS"
        peak_freq = float(freqs[int(np.argmax(mid_col))])
        assert abs(np.log2(peak_freq / freq_hz)) < 0.25


def test_stale_spectrogram_recompute_worker_result_is_discarded_after_scale_change(qapp: QApplication) -> None:
    class _FakeWorker:
        def __init__(self, scale: str) -> None:
            self._freq_scale = scale
            self.cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

    rend = SpectrogramRenderer()
    rend.reset(48000)
    orig = np.full((64, 16), -40.0, dtype=np.float32)
    rend.set_spec_data(orig, freq_scale=FREQ_SCALE_LOG)
    fake_mel = _FakeWorker(FREQ_SCALE_MEL)
    rend._spec_recompute_worker = fake_mel  # type: ignore[assignment]
    # Simulate stale late completion arriving after scale switched back to Log
    stale_db = np.full((64, 16), -12.0, dtype=np.float32)
    rend._on_spec_recomputed(stale_db, fake_mel)  # type: ignore[arg-type]
    assert rend._spec_db is orig
    assert rend._data_freq_scale == FREQ_SCALE_LOG

    # Accepted compute_mel_spectrogram completion clears stale inspection _native_range/_column_times
    rend._native_range = True
    rend._column_times = np.linspace(0.0, 1.0, 16)
    fake_log = _FakeWorker(FREQ_SCALE_LOG)
    rend._spec_recompute_worker = fake_log  # type: ignore[assignment]
    rend._on_spec_recomputed(stale_db, fake_log)  # type: ignore[arg-type]
    assert rend._native_range is False
    assert rend._column_times is None


def test_cross_phase_freq_scale_sync_uses_phase2_repair_preview_and_updates_pill(qapp: QApplication, monkeypatch) -> None:
    from sessionprepgui import settings as gui_settings
    from sessionprepgui.detail.controller import TrackDetailController
    from sessionprepgui.state import WorkspaceState
    from sessionprepgui.waveform.panel import WaveformPanel

    monkeypatch.setattr(gui_settings, "save_config", lambda _cfg: None)
    p1 = WaveformPanel(analysis_mode=False)
    p2 = WaveformPanel(analysis_mode=True)
    try:
        # Phase 1 low sample rate updates pill automatically on set_audio()
        p1.waveform.set_audio(np.zeros((22050, 1), dtype=np.float32), 22050)
        assert p1.freq_scale_pill.text() == "Log \u00b7 20 Hz\u201311.025 kHz"

        # Phase 2 high sample rate updates pill on set_inspection_rate() and preserves native path on sync
        p2.set_inspection_rate(96000)
        assert p2.freq_scale_pill.text() == "Log \u00b7 20 Hz\u201348 kHz"
        p2.waveform.set_display_mode("spectrogram")
        p2.waveform._spec_renderer._native_range = True
        p2.waveform._channels = [np.zeros(1024, dtype=np.float32)]

        preview_requests: list[str] = []
        recompute_calls: list[bool] = []
        p2.waveform._recompute_spectrogram = lambda **kw: recompute_calls.append(True)  # type: ignore[method-assign]

        class _StubPreview:
            track = object()
            def request(self) -> None:
                preview_requests.append(p2.waveform.spec_freq_scale)

        class _StubMulti:
            active = False

        ctrl = TrackDetailController.__new__(TrackDetailController)
        ctrl._state = WorkspaceState(config={"app": {"spectrogram_freq_scale": "log"}})
        ctrl._wf_panel = p2
        ctrl._repair_preview = _StubPreview()
        ctrl.multi_wf = _StubMulti()

        ctrl.sync_spec_freq_scale("mel", p1, (p1, p2))
        assert preview_requests == ["mel"]
        assert recompute_calls == []
        assert p2.waveform._spec_renderer._native_range is True
        assert p2.freq_scale_pill.text() == "Mel \u00b7 20 Hz\u201348 kHz"
    finally:
        p1.close()
        p2.close()
