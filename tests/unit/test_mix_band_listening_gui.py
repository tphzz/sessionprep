"""GUI tests for MixBandStrip, orthogonal live Mono, Log scale persistence, and auto-reset on track switch."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from sessionpreplib.mix_bands import NEUTRAL_MIX_BANDS, MixBandState
from sessionpreplib.models import SessionContext, TrackContext
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.repair_preview import RepairPreview
from sessionprepgui.settings import _merge_structured, build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.waveform.mix_band_strip import MixBandStrip
from sessionprepgui.waveform.panel import WaveformPanel


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_mix_band_strip_responsive_breakpoints_and_solo_mute_signals(qapp: QApplication) -> None:
    strip = MixBandStrip()
    try:
        emitted: list[MixBandState] = []
        strip.state_changed.connect(emitted.append)
        strip.show()

        for width, expected_mode in ((1280, "wide"), (960, "short"), (680, "compact"), (420, "two_row")):
            strip.resize(width, 90)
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
        panel.resize(1100, 320)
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

        # Mix Bands toggle expands strip and shows active status pill / collapsed compact badge
        assert not panel.mix_band_strip.isVisible()
        panel.mix_bands_toggle.click()
        qapp.processEvents()
        assert panel.mix_band_strip.isVisible()

        panel.mix_band_strip.cells[0].solo_btn.click()
        panel.mix_band_strip.cells[1].solo_btn.click()
        qapp.processEvents()
        assert panel.mix_band_status_pill.isVisible()
        assert "Solo: SUB, BASS \u00b7 Mono" in panel.mix_band_status_pill.text()
        assert panel.mix_band_strip.sizeHint().height() <= 44

        # Collapsing strip keeps compact badge visible on Mix Bands toggle button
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
