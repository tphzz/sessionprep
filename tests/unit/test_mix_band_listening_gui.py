"""GUI tests for MixBandStrip, orthogonal live Mono, Log scale persistence, and auto-reset on track switch."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from sessionpreplib.mix_bands import NEUTRAL_MIX_BANDS, MixBandState
from sessionpreplib.models import SessionContext, TrackContext
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.repair_preview import RepairPreview
from sessionprepgui.settings import _merge_structured, build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.waveform.detach import DetachedWaveformWindow
from sessionprepgui.waveform.mix_band_strip import MixBandStrip
from sessionprepgui.waveform.panel import WaveformPanel


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_mix_band_strip_responsive_breakpoints_and_solo_mute_signals(qapp: QApplication) -> None:
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QResizeEvent

    strip = MixBandStrip()
    try:
        emitted: list[MixBandState] = []
        strip.state_changed.connect(emitted.append)
        strip.show()

        for width, expected_mode in ((1280, "wide"), (960, "short"), (680, "compact"), (420, "two_row")):
            strip.setFixedWidth(width)
            strip.resize(width, 90)
            QApplication.sendEvent(strip, QResizeEvent(QSize(width, 90), strip.size()))
            qapp.processEvents()
            assert strip.layout_mode == expected_mode
            assert strip.reset_btn.isVisible()

        assert not strip.reset_btn.isEnabled()
        strip.cells[0].solo_btn.click()
        strip.cells[1].solo_btn.click()
        assert strip.state == MixBandState(solo_mask=0b00000011)
        assert strip.reset_btn.isEnabled()
        assert len(emitted) == 2

        strip.cells[0].mute_btn.click()
        assert strip.state.audible_mask == 0b00000010

        strip.reset_btn.click()
        assert strip.state == NEUTRAL_MIX_BANDS
        assert not strip.reset_btn.isEnabled()
    finally:
        strip.close()


def test_waveform_panel_orthogonal_mono_mix_bands_and_log_scale_controls(qapp: QApplication) -> None:
    panel = WaveformPanel(analysis_mode=True)
    try:
        panel.resize(1100, 360)
        panel.show()
        qapp.processEvents()

        # Default full-range spectrogram scale is Logarithmic
        assert panel.waveform.spec_freq_scale == "log"
        assert "Log" in panel.freq_scale_pill.text()

        # Switch to Spectrogram -> Frequency Scale submenu & pill active; 0-100 Hz disables submenu
        panel.spec_action.trigger()
        qapp.processEvents()
        assert panel._view_toolbar.is_wanted(panel.freq_scale_pill)
        assert panel._spec_transform_menus[0].isEnabled()

        panel._choose_band("low")
        assert not panel._spec_transform_menus[0].isEnabled()
        assert not panel._view_toolbar.is_wanted(panel.freq_scale_pill)

        panel._choose_band("full")
        assert panel._spec_transform_menus[0].isEnabled()
        assert panel._view_toolbar.is_wanted(panel.freq_scale_pill)

        # Orthogonal Mono toggle disabled on 1-ch track, enabled on 2-ch track
        panel.update_play_mode_channels(1)
        assert not panel.mono_toggle.isEnabled()
        assert panel.mono_toggle.toolTip() == "Track is already mono"
        assert panel._play_mode_combo.count() == 1
        assert panel._play_mode_combo.itemText(0) == "All channels"
        assert panel.play_route == ("as_is", None) and panel.play_mode == ("as_is", None)

        panel.update_play_mode_channels(2)
        assert panel.mono_toggle.isEnabled()
        assert panel._play_mode_combo.count() == 4  # All channels, ---, Ch 0 (L), Ch 1 (R)
        assert panel._play_mode_combo.itemText(2) == "Ch 0 (L)"

        mono_events: list[bool] = []
        panel.mono_fold_changed.connect(mono_events.append)
        panel.mono_toggle.click()
        assert mono_events == [True]
        assert panel.mono_fold is True
        assert panel.play_route == ("as_is", None)
        assert panel.play_mode == ("mono", None)

        panel._play_mode_combo.setCurrentIndex(2)
        assert panel.play_route == ("channel_as_is", 0)
        assert panel.play_mode == ("channel_mono", 0)

        # In unzoomed Log Spectrogram (>= 480x200 plot) with loaded spectrogram: Mix Bands activates 124 px right gutter
        panel.waveform._spec_renderer.set_spec_data(
            np.full((128, 16), -40.0, dtype=np.float32), freq_scale="log"
        )
        panel.waveform._sync_gutter_eligibility()
        assert not panel.mix_band_strip.isVisible()
        panel.mix_bands_toggle.click()
        qapp.processEvents()
        assert panel.waveform.is_interactive_gutter_active() is True
        assert not panel.mix_band_strip.isVisible()
        assert panel.gutter_reset_btn.isVisible()
        assert not panel.gutter_reset_btn.isEnabled()

        # Interactive right gutter signals toggle Solo cleanly and enable Reset bands
        panel.waveform.mix_band_solo_toggled.emit(0)
        panel.waveform.mix_band_solo_toggled.emit(1)
        qapp.processEvents()
        assert panel.mix_band_status_pill.isVisible()
        assert "Solo: SUB, BASS \u00b7 Mono" in panel.mix_band_status_pill.text()
        assert panel.gutter_reset_btn.isEnabled()

        # Mel scale, linear low band, and Waveform mode cleanly fall back to bottom MixBandStrip (zero duplication)
        panel.set_spec_freq_scale("mel")
        qapp.processEvents()
        assert panel.waveform.is_interactive_gutter_active() is False
        assert panel.mix_band_strip.isVisible()
        assert not panel.gutter_reset_btn.isVisible()

        panel.set_spec_freq_scale("log")
        qapp.processEvents()
        assert panel.waveform.is_interactive_gutter_active() is True
        assert not panel.mix_band_strip.isVisible()

        panel.wf_action.trigger()
        qapp.processEvents()
        assert panel.mix_band_strip.isVisible()
        assert panel.mix_band_strip.sizeHint().height() <= 44

        # Collapsing keeps compact badge visible on Mix Bands toggle button
        panel.mix_bands_toggle.click()
        qapp.processEvents()
        assert not panel.mix_band_strip.isVisible()
        assert panel.mix_bands_toggle.text() == "Mix Bands (2S)"

        # Neutral mix bands with Mono still active keeps ● Mono pill visible
        panel.mix_band_strip.reset()
        qapp.processEvents()
        assert panel.mix_band_status_pill.isVisible()
        assert panel.mix_band_status_pill.text() == "\u25cf Mono"
    finally:
        panel.close()


def test_mix_bands_auto_reset_on_track_switch_and_freq_scale_settings_default(qapp: QApplication) -> None:
    defaults = build_defaults()
    assert defaults["app"]["spectrogram_freq_scale"] == "log"
    merged_bad = _merge_structured(defaults, {"app": {"spectrogram_freq_scale": "invalid"}})
    assert merged_bad["app"]["spectrogram_freq_scale"] == "log"
    merged_mel = _merge_structured(defaults, {"app": {"spectrogram_freq_scale": "mel"}})
    assert merged_mel["app"]["spectrogram_freq_scale"] == "mel"

    # Auto-reset on Phase 2 track switch via RepairPreview.select()
    panel = WaveformPanel(analysis_mode=True)
    browser = ReportBrowser({})
    t1 = TrackContext("Bass.wav", "missing1.wav", None, 48000, 2, 48000, "24-bit", "PCM_24", 1.0)
    t2 = TrackContext("Kick.wav", "missing2.wav", None, 48000, 2, 48000, "24-bit", "PCM_24", 1.0)
    state = WorkspaceState(config=defaults)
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
    preview.request = lambda *_a, **_kw: None  # type: ignore[method-assign]
    try:
        preview.select(t1)
        panel.mix_band_strip.cells[0].solo_btn.click()
        assert panel.mix_band_state == MixBandState(solo_mask=1)
        # Re-selecting the same track preserves active Mix Bands
        preview.select(t1)
        assert panel.mix_band_state == MixBandState(solo_mask=1)
        # Switching to a different track auto-resets Mix Bands to neutral bypass
        state.current_track = t2
        preview.select(t2)
        assert panel.mix_band_state == NEUTRAL_MIX_BANDS
    finally:
        preview.clear_material()
        if preview.worker is not None:
            preview.worker.wait(5000)
        qapp.processEvents()
        panel.close()
        browser.close()


def test_clicking_mono_and_mix_band_buttons_keeps_spacebar_controlling_playback(qapp: QApplication) -> None:
    """Mouse-clicking Mono / Mix Bands / strip controls never steals focus or Spacebar playback."""
    win = DetachedWaveformWindow("SessionPrep — Waveform Preview")
    panel = WaveformPanel(analysis_mode=True)
    win.set_panel(panel)
    panel.mono_toggle.setEnabled(True)
    panel.play_btn.setEnabled(True)
    panel.stop_btn.setEnabled(True)
    play_hits: list[int] = []
    win.play_toggle_requested.connect(lambda: play_hits.append(1))
    try:
        win.resize(1000, 320)
        win.show()
        win.activateWindow()
        for _ in range(4):
            qapp.processEvents()

        for btn in (
            panel.mono_toggle,
            panel.mix_bands_toggle,
            panel.play_btn,
            panel.stop_btn,
            panel.gutter_reset_btn,
            panel.mix_band_strip.cells[0].solo_btn,
            panel.mix_band_strip.cells[0].mute_btn,
            panel.mix_band_strip.reset_btn,
        ):
            assert btn.focusPolicy() == Qt.FocusPolicy.TabFocus

        panel.waveform.setFocus()
        qapp.processEvents()

        # Clicking Mono toggles Mono without taking focus; Spacebar still toggles playback
        QTest.mouseClick(panel.mono_toggle, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert panel.mono_toggle.isChecked() is True
        assert not panel.mono_toggle.hasFocus()

        QTest.keyClick(win.windowHandle(), Qt.Key.Key_Space)
        qapp.processEvents()
        assert play_hits == [1]
        assert panel.mono_toggle.isChecked() is True

        # Clicking Mix Bands and band Solo button likewise leaves Spacebar on playback
        QTest.mouseClick(panel.mix_bands_toggle, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert panel.mix_band_strip.isVisible()
        assert not panel.mix_bands_toggle.hasFocus()

        QTest.mouseClick(panel.mix_band_strip.cells[0].solo_btn, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert panel.mix_band_state == MixBandState(solo_mask=1)
        assert not panel.mix_band_strip.cells[0].solo_btn.hasFocus()

        QTest.keyClick(win.windowHandle(), Qt.Key.Key_Space)
        qapp.processEvents()
        assert play_hits == [1, 1]
        assert panel.mix_band_state == MixBandState(solo_mask=1)

        # Even if a user previously Tabbed onto Mono, a subsequent mouse click releases its focus
        panel.mono_toggle.setFocus(Qt.FocusReason.TabFocusReason)
        qapp.processEvents()
        QTest.mouseClick(panel.mono_toggle, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert panel.mono_toggle.isChecked() is False
        assert not panel.mono_toggle.hasFocus()

        QTest.keyClick(win.windowHandle(), Qt.Key.Key_Space)
        qapp.processEvents()
        assert play_hits == [1, 1, 1]
        assert panel.mono_toggle.isChecked() is False
    finally:
        win.close_for_teardown()
        qapp.processEvents()
