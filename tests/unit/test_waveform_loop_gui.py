"""GUI interaction, focus/Spacebar, compaction, and Strip Silence tests for waveform loop region."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QSpinBox, QSplitter, QWidget

from sessionpreplib.models import IssueLocation, Severity
from sessionpreplib.strip_silence import StripRegion
from sessionprepgui.daw.gap_mode_selector import (
    GAP_MODE_PLAY,
    GAP_MODE_SKIP,
    GAP_MODE_STOP,
    StrippedGapsModeSelector,
)
from sessionprepgui.daw.strip_controller import (
    next_kept_sample_in_loop,
    resolve_looped_playback_start,
)
from sessionprepgui.waveform.detach import WaveformDetachController
from sessionprepgui.waveform.loop_state import NEUTRAL_LOOP_STATE, WaveformLoopState
from sessionprepgui.waveform.panel import WaveformPanel


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    return app


def _mouse_event(ev_type: QEvent.Type, x: float, y: float, btn=Qt.MouseButton.LeftButton) -> QMouseEvent:
    buttons = btn if ev_type != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton
    pt = QPointF(x, y)
    return QMouseEvent(ev_type, pt, pt, btn, buttons, Qt.KeyboardModifier.NoModifier)


def _drag_waveform(wf, x1: float, x2: float, y: float = 60.0) -> None:
    wf.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, x1, y))
    wf.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, (x1 + x2) / 2.0, y))
    wf.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, x2, y))
    wf.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, x2, y))


def _make_loaded_panel(qapp, *, seconds: float = 10.0, sr: int = 48000, channels: int = 2, width: int = 1180):
    panel = WaveformPanel(analysis_mode=True)
    panel.resize(width, 260)
    panel.show()
    qapp.processEvents()
    audio = np.zeros((int(round(seconds * sr)), channels), dtype=np.float32)
    panel.waveform.set_audio(audio, sr)
    panel.set_content_available(True)
    panel.play_btn.setEnabled(True)
    panel.update_play_mode_channels(channels)
    qapp.processEvents()
    return panel


def test_loop_state_time_projection_and_play_start_rules():
    sr = 48000
    total = sr * 10
    # Reject loops shorter than 50 ms
    assert not WaveformLoopState.from_samples(1000, 1500, sr).has_region
    state = WaveformLoopState.from_samples(sr * 2, sr * 5, sr, enabled=True)
    assert state.is_active
    assert state.to_sample_range(total, sr) == (sr * 2, sr * 5)

    # Pre-roll (< loop_start) preserved; in-loop preserved; >= loop_end jumps to loop_start
    assert state.resolve_play_start(sr * 1, total, sr) == sr * 1
    assert state.resolve_play_start(sr * 3, total, sr) == sr * 3
    assert state.resolve_play_start(sr * 5, total, sr) == sr * 2
    assert state.resolve_play_start(sr * 8, total, sr) == sr * 2

    # Bypassed loop preserves bounds but returns None for effective playback and never jumps start
    bypassed = state.with_enabled(False)
    assert bypassed.has_region and not bypassed.is_active
    assert bypassed.effective_loop_samples(total, sr) is None
    assert bypassed.resolve_play_start(sr * 8, total, sr) == sr * 8

    # Cross-track persistence: slightly shorter track (4s) clamps end; too-short track (1.5s) auto-clears
    assert state.to_sample_range(sr * 4, sr) == (sr * 2, sr * 4)
    assert state.reproject_for_track(sr * 4, sr) == state
    assert state.reproject_for_track(int(sr * 1.5), sr) == NEUTRAL_LOOP_STATE


def test_drag_creates_loop_and_single_click_seeks_without_clearing(qapp):
    panel = _make_loaded_panel(qapp)
    try:
        wf = panel.waveform
        x0, draw_w = wf._draw_area()
        seeks: list[int] = []
        committed: list[int] = []
        panel.position_clicked.connect(seeks.append)
        panel.loop_region_committed.connect(committed.append)

        # Drag 20% -> 50% creates active loop and snaps playhead to loop_start
        _drag_waveform(wf, x0 + draw_w * 0.2, x0 + draw_w * 0.5)
        assert panel.loop_state.is_active
        assert panel.loop_btn.isChecked()
        assert panel.loop_span_chip.isVisible()
        assert len(committed) == 1 and len(seeks) == 0
        s0, e0 = panel.effective_loop_samples() or (0, 0)
        assert abs(s0 - 96000) < 3000 and abs(e0 - 240000) < 3000
        assert wf._cursor_sample == s0

        # Single-click (< 4 px) seeks playhead WITHOUT clearing loop
        click_x = x0 + draw_w * 0.1
        wf.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, click_x, 60.0))
        wf.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, click_x, 60.0))
        assert len(seeks) == 1
        assert panel.loop_state.is_active
        assert panel.effective_loop_samples() == (s0, e0)
    finally:
        panel.close()


def test_edge_resize_top_bar_slide_and_esc_drag_cancel(qapp):
    panel = _make_loaded_panel(qapp)
    try:
        wf = panel.waveform
        sr = 48000
        panel.set_loop_state(WaveformLoopState((2.0, 4.0), enabled=True))
        x0, draw_w = wf._draw_area()
        end_x = x0 + wf._sample_to_x(sr * 4, draw_w)

        # Resize right edge from 4.0s -> 6.0s
        _drag_waveform(wf, end_x, x0 + draw_w * 0.6, y=60.0)
        ns, ne = panel.effective_loop_samples() or (0, 0)
        assert abs(ns - sr * 2) < 1000 and abs(ne - sr * 6) < 4000

        # Slide top 10 px cycle bar rightward preserving duration
        orig_dur = ne - ns
        mid_bar_x = x0 + (wf._sample_to_x(ns, draw_w) + wf._sample_to_x(ne, draw_w)) / 2.0
        _drag_waveform(wf, mid_bar_x, mid_bar_x + draw_w * 0.1, y=5.0)
        ms, me = panel.effective_loop_samples() or (0, 0)
        assert ms > ns
        assert abs((me - ms) - orig_dur) <= 2

        # Mid-drag Esc cancels and restores pre-drag loop bounds
        pre_state = panel.loop_state
        wf.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, x0 + draw_w * 0.1, 60.0))
        wf.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, x0 + draw_w * 0.25, 60.0))
        assert wf._loop_drag_mode == "creating"
        esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        wf.keyPressEvent(esc)
        assert esc.isAccepted()
        assert wf._loop_drag_mode is None
        assert panel.loop_state == pre_state
    finally:
        panel.close()


def test_scoped_esc_and_l_shortcut_and_spacebar_protection(qapp):
    splitter = QSplitter(Qt.Orientation.Vertical)
    top_pane = QWidget()
    panel = WaveformPanel(analysis_mode=True)
    splitter.addWidget(top_pane)
    splitter.addWidget(panel)
    splitter.resize(1180, 420)
    splitter.setSizes([140, 280])
    splitter.show()
    qapp.processEvents()
    audio = np.zeros((48000 * 10, 2), dtype=np.float32)
    panel.waveform.set_audio(audio, 48000)
    panel.set_content_available(True)
    panel.play_btn.setEnabled(True)
    panel.update_play_mode_channels(2)
    qapp.processEvents()
    play_toggles: list[bool] = []
    detach = WaveformDetachController(
        panel, splitter, phase_title="Analysis", on_toggle_playback=lambda: play_toggles.append(True)
    )
    try:
        wf = panel.waveform
        # Esc when no loop exists is ignored so Help dock / popovers keep Esc ownership
        esc_empty = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        wf.keyPressEvent(esc_empty)
        assert not esc_empty.isAccepted()

        # L with no loop creates full-track/viewport loop and enables Loop
        l_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier)
        wf.keyPressEvent(l_ev)
        assert l_ev.isAccepted()
        assert panel.loop_state.is_active and panel.loop_btn.isChecked()

        # Clicking Loop, span chip, and clear keeps TabFocus (never captures focus to steal Space!)
        for btn in (panel.loop_btn, panel.loop_span_btn, panel.loop_clear_btn):
            assert btn.focusPolicy() == Qt.FocusPolicy.TabFocus
        QTest.mouseClick(panel.loop_btn, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert not panel.loop_state.is_active and panel.loop_state.has_region
        assert not panel.loop_btn.hasFocus()

        # Detach window: L toggles loop ON; L ignored inside QLineEdit; Space still triggers playback toggle
        detach.detach()
        qapp.processEvents()
        win = detach.window
        assert win is not None
        QTest.mouseClick(panel.loop_btn, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert panel.loop_state.is_active and not panel.loop_btn.hasFocus()
        win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
        assert len(play_toggles) == 1
        win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier))
        assert not panel.loop_state.is_active

        edit = QLineEdit(win)
        edit.show()
        edit.setFocus()
        qapp.processEvents()
        QTest.keyClick(edit, Qt.Key.Key_L)
        assert not panel.loop_state.is_active
        edit.hide()

        # Esc on focused WaveformWidget clears the loop
        wf.setFocus()
        esc_clear = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        wf.keyPressEvent(esc_clear)
        assert esc_clear.isAccepted() and not panel.loop_state.has_region
        detach.reattach()
        qapp.processEvents()
    finally:
        detach.dispose()
        splitter.close()
        splitter.deleteLater()
        qapp.processEvents()


def test_double_click_detector_overlay_quick_loops_with_250ms_padding(qapp):
    panel = _make_loaded_panel(qapp, seconds=10.0, sr=48000)
    try:
        wf = panel.waveform
        sr = 48000
        issue = IssueLocation(
            sample_start=sr * 4,
            sample_end=sr * 5,
            channel=None,
            severity=Severity.ATTENTION,
            label="stereo_compat",
            description="Phase cancellation",
        )
        wf.set_issues([issue])
        wf.set_enabled_overlays({"stereo_compat"})
        x0, draw_w = wf._draw_area()
        cx = x0 + wf._sample_to_x(int(sr * 4.5), draw_w)
        seeks: list[int] = []
        committed: list[int] = []
        panel.position_clicked.connect(seeks.append)
        panel.loop_region_committed.connect(committed.append)

        # Simulate Qt double-click sequence: DoubleClick followed by Release
        wf.mouseDoubleClickEvent(_mouse_event(QEvent.Type.MouseButtonDblClick, cx, 60.0))
        wf.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, cx, 60.0))
        assert panel.loop_state.is_active
        assert len(committed) == 1 and len(seeks) == 0
        ls, le = panel.effective_loop_samples() or (0, 0)
        assert ls == int(sr * 3.75) and le == int(sr * 5.25)
        assert wf._cursor_sample == ls
    finally:
        panel.close()


def test_cross_track_persistence_and_short_track_auto_clear(qapp):
    panel = _make_loaded_panel(qapp, seconds=10.0, sr=48000)
    try:
        panel.set_loop_state(WaveformLoopState((3.0, 6.0), enabled=True))
        # Step to a 10s track at 44.1 kHz -> loop seconds preserved cleanly!
        panel.waveform.set_audio(np.zeros((44100 * 10, 2), dtype=np.float32), 44100)
        assert panel.loop_state == WaveformLoopState((3.0, 6.0), enabled=True)
        assert panel.effective_loop_samples() == (44100 * 3, 44100 * 6)

        # Step to a shorter 2s track (< loop_start 3.0s) -> auto-clears!
        panel.waveform.set_audio(np.zeros((48000 * 2, 2), dtype=np.float32), 48000)
        assert panel.loop_state == NEUTRAL_LOOP_STATE
        assert not panel.loop_span_chip.isVisible()
    finally:
        panel.close()


def test_transport_three_tier_compaction_keeps_no_overlap(qapp):
    panel = _make_loaded_panel(qapp, seconds=162.8, sr=44100, width=1180)
    try:
        panel.set_time_readout(1_217_160, 7_179_480, 44100, show_samples=True)
        panel.set_loop_state(WaveformLoopState((22.4, 34.8), enabled=True))
        qapp.processEvents()

        # Tier 0 Wide (1180 px): labelled buttons + full sample readout + full loop span chip
        assert panel._transport_tier == 0
        assert panel.loop_btn.text() == "Loop"
        assert panel.loop_span_chip.isVisible()
        assert "1,217,160" in panel.time_label.text()
        assert "22.4" in panel.loop_span_btn.text()

        # Tier 1 Medium (with Phase 3 Strip Silence gap selector & show_samples=False): icon-only + compact 12.4s chip
        gaps = StrippedGapsModeSelector(panel)
        panel.add_transport_control(gaps)
        panel.set_time_readout(1_217_160, 7_179_480, 44100, show_samples=False)
        qapp.processEvents()
        tier0_need = panel._transport_needed_width(icon_only=False, extra_tier=0)
        tier1_need = panel._transport_needed_width(icon_only=True, extra_tier=1)
        tier1_w = max(800, tier1_need + 12)
        assert tier1_need <= 860 and tier1_w < tier0_need
        panel.resize(tier1_w, 260)
        qapp.processEvents()
        assert panel._transport_tier == 1
        assert panel.play_btn.width() == 32 and panel.stop_btn.width() == 32 and panel.loop_btn.width() == 32
        assert panel.loop_span_chip.isVisible() and panel.loop_span_btn.text() == "12.4s"
        assert panel.time_label.text() == "00:27 / 02:42"
        assert panel._play_mode_combo.geometry().right() < panel.time_label.geometry().left()
        assert panel.loop_span_chip.geometry().right() < panel.mix_bands_toggle.geometry().left()

        # Tier 2 Narrow (480 px without Strip Silence, fits 560 px detached window min): chip hides, tooltip keeps span
        panel.set_transport_control_visible(gaps, False)
        panel.setMinimumSize(1, 1)
        qapp.processEvents()
        assert panel._transport.minimumSizeHint().width() <= 465
        panel.resize(480, 260)
        qapp.processEvents()
        assert panel._transport_tier == 2
        assert not panel.loop_span_chip.isVisible()
        assert "00:22.4" in panel.loop_btn.toolTip()
        assert panel._play_mode_combo.minimumWidth() == 120
        assert panel.time_label.geometry().right() < panel.mix_bands_toggle.geometry().left()
    finally:
        panel.close()


def test_strip_silence_loop_interaction_play_skip_and_stop():
    regions = (
        StripRegion(start_sample=1000, end_sample=3000, fade_in_samples=0, fade_out_samples=0),
        StripRegion(start_sample=6000, end_sample=9000, fade_in_samples=0, fade_out_samples=0),
    )
    # GAP_MODE_PLAY loops raw range
    assert resolve_looped_playback_start(500, regions, GAP_MODE_PLAY, (2000, 8000)) == (500, None)
    assert resolve_looped_playback_start(9500, regions, GAP_MODE_PLAY, (2000, 8000)) == (2000, None)

    # GAP_MODE_SKIP skips interior gap (3000..6000) and wraps back to max(ls, r.start)=2000 after 8000
    assert next_kept_sample_in_loop(4000, regions, (2000, 8000)) == 6000
    assert next_kept_sample_in_loop(7000, regions, (2000, 8000)) is None
    assert next_kept_sample_in_loop(8000, regions, (2000, 8000)) == 2000
    # Loop entirely inside a stripped gap (3500..5500) -> clean -1 / None (no infinite spin!)
    assert next_kept_sample_in_loop(4000, regions, (3500, 5500)) == -1
    assert resolve_looped_playback_start(4000, regions, GAP_MODE_SKIP, (3500, 5500)) == (None, None)

    # GAP_MODE_STOP stops at clip_end if <= loop_end, wraps (clip_end=None) if clip extends past loop_end
    assert resolve_looped_playback_start(2200, regions, GAP_MODE_STOP, (2000, 8000)) == (2200, 3000)
    assert resolve_looped_playback_start(6500, regions, GAP_MODE_STOP, (2000, 8000)) == (6500, None)
    # GAP_MODE_STOP on empty loop or trailing gap must never jump backward to regions[0] outside the loop
    assert resolve_looped_playback_start(4000, regions, GAP_MODE_STOP, (3500, 5500)) == (None, None)
    single_early = (StripRegion(start_sample=1000, end_sample=2000, fade_in_samples=0, fade_out_samples=0),)
    assert resolve_looped_playback_start(6000, single_early, GAP_MODE_STOP, (5000, 8000)) == (None, None)
    two_clips = (
        StripRegion(start_sample=1000, end_sample=2000, fade_in_samples=0, fade_out_samples=0),
        StripRegion(start_sample=5500, end_sample=6500, fade_in_samples=0, fade_out_samples=0),
    )
    assert resolve_looped_playback_start(7000, two_clips, GAP_MODE_STOP, (5000, 8000)) == (5500, 6500)


def test_22050hz_min_loop_and_48_to_441_exact_50ms_reprojection():
    from sessionpreplib.monitor import min_loop_samples

    min_22k = min_loop_samples(22050)
    st_22k = WaveformLoopState.from_samples(0, min_22k, 22050, enabled=True)
    assert st_22k.is_active and st_22k.to_sample_range(22050, 22050) == (0, min_22k)

    # Exact 50 ms 48 kHz loop reprojected across 44.1 kHz offsets must never falsely auto-clear
    for offset in range(100, 120):
        st_48 = WaveformLoopState.from_samples(offset, offset + 2400, 48000, enabled=True)
        assert st_48.is_active
        assert st_48.to_sample_range(44100 * 5, 44100) is not None


def test_streaming_spectrogram_shorter_track_auto_clears_loop_and_unchecks_button(qapp):
    panel = _make_loaded_panel(qapp, seconds=10.0, sr=48000)
    try:
        wf = panel.waveform
        panel.spec_action.trigger()
        panel.set_loop_state(WaveformLoopState((5.0, 8.0), enabled=True))
        assert panel.loop_btn.isChecked() and panel.loop_state.is_active

        # Simulate RepairPreview streaming-spectrogram + preserve_view=True completion on a shorter 2 s track
        short_sr = 48000
        short_n = short_sr * 2
        spec = np.full((32, 32), -60.0, dtype=np.float32)
        wf.set_streaming_spectrogram(
            spec, {"samplerate": short_sr, "total_samples": short_n, "spec_freq_scale": "log"}, 0.5, preserve_view=False
        )
        qapp.processEvents()
        assert panel.loop_state == NEUTRAL_LOOP_STATE
        assert not panel.loop_btn.isChecked()
        assert panel.effective_loop_samples() is None
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_panel_l_suppression_in_inputs_zoomed_viewport_loop_and_2d_overlay_quick_loop(qapp):
    panel = _make_loaded_panel(qapp, seconds=10.0, sr=48000, width=1180)
    try:
        wf = panel.waveform
        # Embedded spinbox / line edit inside WaveformPanel suppresses L
        spin = QSpinBox(panel)
        panel.insert_body_banner(spin)
        spin.show()
        spin.setFocus()
        qapp.processEvents()
        panel.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier))
        assert not panel.loop_state.has_region
        spin.hide()

        # L when zoomed in creates loop over visible viewport [2s, 4s]
        wf._view_start = 48000 * 2
        wf._view_end = 48000 * 4
        wf.setFocus()
        wf.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier))
        assert panel.effective_loop_samples() == (48000 * 2, 48000 * 4)

        # 2D spectrogram overlay double-click quick-loop (+/-250 ms)
        panel.resize(1180, 400)
        panel.spec_action.trigger()
        wf._view_start = 0
        wf._view_end = 48000 * 10
        wf._spec_renderer.set_spec_data(np.full((64, 64), -60.0, dtype=np.float32), freq_scale="log")
        issue_2d = IssueLocation(
            sample_start=48000 * 5,
            sample_end=48000 * 6,
            channel=None,
            severity=Severity.ATTENTION,
            label="stereo_compat",
            description="Low-end phase",
            freq_min_hz=40.0,
            freq_max_hz=120.0,
        )
        wf.set_issues([issue_2d])
        wf.set_enabled_overlays({"stereo_compat"})
        qapp.processEvents()
        x0, draw_w = wf._draw_area()
        cx = x0 + wf._sample_to_x(int(48000 * 5.5), draw_w)
        draw_h = wf.height() - wf._MARGIN_BOTTOM
        wf.mouseDoubleClickEvent(_mouse_event(QEvent.Type.MouseButtonDblClick, cx, draw_h * 0.85))
        ls, le = panel.effective_loop_samples() or (0, 0)
        assert ls == int(48000 * 4.75) and le == int(48000 * 6.25)

        # Left-edge resize crossover past right endpoint clamps cleanly to [total - min_smp, total]
        panel.set_loop_state(WaveformLoopState((8.0, 10.0), enabled=True))
        x_start = x0 + wf._sample_to_x(48000 * 8, draw_w)
        _drag_waveform(wf, x_start, x0 + draw_w + 20, y=60.0)
        rs, re = panel.effective_loop_samples() or (0, 0)
        assert re == 48000 * 10 and re - rs >= 2400

        # Lost mouse release cancels drag cleanly on move without LeftButton
        pre_state = panel.loop_state
        wf.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, x0 + draw_w * 0.1, 60.0))
        wf.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, x0 + draw_w * 0.3, 60.0))
        assert wf._loop_drag_mode == "creating"
        no_btn = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(x0 + draw_w * 0.4, 60.0),
            QPointF(x0 + draw_w * 0.4, 60.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        wf.mouseMoveEvent(no_btn)
        assert wf._loop_drag_mode is None and panel.loop_state == pre_state
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_phase1_and_phase3_controller_live_loop_callbacks(qapp):
    from sessionprepgui.daw.page import SessionAssemblyPage
    from sessionprepgui.daw.strip_controller import StripSilencePreviewController
    from sessionprepgui.state import WorkspaceState
    from sessionprepgui.topology.controller import TopologyController

    class _Sig:
        def connect(self, _fn) -> None:
            pass

    class _FakePlayback:
        def __init__(self) -> None:
            self.is_playing = True
            self.play_start_sample = 0
            self.cursor_updated = _Sig()
            self.playback_finished = _Sig()
            self.calls: list[tuple[int, tuple[int, int] | None]] = []
            self.live_loops: list[tuple[int, int] | None] = []

        def stop(self) -> None:
            self.is_playing = False

        def play(self, _audio, _sr, start_sample=0, *_a, loop_range=None, **_kw) -> None:
            self.is_playing = True
            self.play_start_sample = start_sample
            self.calls.append((start_sample, loop_range))

        def set_loop_range(self, loop_range) -> None:
            self.live_loops.append(loop_range)

    class _FakeShell:
        def __init__(self, phase: int) -> None:
            self._phase = phase
            self.statuses: list[str] = []

        def current_phase(self) -> int:
            return self._phase

        def register_phase_progress_layout(self, _phase: int, _layout) -> None:
            pass

        def show_status(self, msg: str) -> None:
            self.statuses.append(msg)

    pb = _FakePlayback()
    topo = TopologyController(WorkspaceState(), _FakeShell(0), pb)  # type: ignore[arg-type]
    daw_page = SessionAssemblyPage()
    strip = StripSilencePreviewController(
        WorkspaceState(), _FakeShell(2), daw_page, pb  # type: ignore[arg-type]
    )
    try:
        # Phase 1: loop commit during active playback restarts at loop_start (never clobbered by stop_preview!)
        audio = np.zeros((48000 * 10, 2), dtype=np.float32)
        topo.page.wf_panel.waveform.set_audio(audio, 48000)
        topo.cached_audio = ("a.wav", audio, audio, 48000)
        topo.page.wf_panel.set_loop_state(WaveformLoopState((2.0, 5.0), enabled=True))
        topo._on_loop_region_committed(96000)
        assert pb.calls and pb.calls[-1] == (96000, (96000, 240000))

        # Phase 3: live _on_loop_changed resets stale _active_clip_end in GAP_MODE_STOP
        daw_page.wf_panel.waveform.set_audio(audio, 48000)
        daw_page.wf_panel.set_loop_state(WaveformLoopState((2.0, 5.0), enabled=True))
        strip._playing = True
        strip._active_clip_end = 8000
        strip._on_loop_changed(daw_page.wf_panel.loop_state)
        assert strip._active_clip_end is None
        assert pb.live_loops[-1] == (96000, 240000)
    finally:
        topo.detach_ctrl.dispose()
        strip.detach_ctrl.dispose()
        topo.page.close()
        topo.page.deleteLater()
        daw_page.close()
        daw_page.deleteLater()
        qapp.processEvents()


def test_playback_controller_pending_loop_update_matches_fresh_start(qapp, monkeypatch):
    from sessionprepgui.detail import playback as pb_mod
    from sessionprepgui.detail.playback import PlaybackController
    from sessionpreplib.mix_bands import MixBandState
    from sessionpreplib.monitor import MonitorPlayback

    class _FakeStream:
        def __init__(self, *, callback, **_kw) -> None:
            self.active = True
            self.callback = callback

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.active = False

        def close(self) -> None:
            self.active = False

    class _FakeSd:
        class CallbackStop(Exception):
            pass

        OutputStream = _FakeStream

    monkeypatch.setattr(pb_mod, "sd", _FakeSd)
    ctrl = PlaybackController()
    t = np.arange(48000, dtype=np.float64) / 48000.0
    tone = 0.5 * np.column_stack([np.cos(2 * np.pi * 100 * t), np.sin(2 * np.pi * 100 * t)])
    ctrl.play(tone, 48000, start_sample=15000, loop_range=(10000, 20000))
    # Second play while active stream drains -> creates _pending
    bands = MixBandState(solo_mask=0b00000011)
    ctrl.play(tone, 48000, start_sample=15000, mix_bands=bands, loop_range=(10000, 20000))
    assert ctrl._pending is not None
    ctrl.set_loop_range((5000, 12000))
    pending_mon = ctrl._pending
    ctrl._open(pending_mon)
    assert ctrl.play_start_sample == 5000 and pending_mon.position == 5000
    out_pending = np.empty((2048, 2), dtype=np.float32)
    pending_mon.render(out_pending)
    ref = MonitorPlayback(tone, 48000, start=5000, mix_bands=bands, loop_range=(5000, 12000))
    out_ref = np.empty((2048, 2), dtype=np.float32)
    ref.render(out_ref)
    assert float(np.max(np.abs(out_pending - out_ref))) < 1e-6
    ctrl.stop()


def test_zoom_to_loop_and_interactive_mix_band_gutter_click_priority(qapp):
    panel = _make_loaded_panel(qapp, seconds=20.0, sr=48000, width=1180)
    try:
        wf = panel.waveform
        panel.set_loop_state(WaveformLoopState((4.0, 6.0), enabled=True))
        QTest.mouseClick(panel.loop_span_btn, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        # 10% context margin on 2s loop -> viewport around [3.8s, 6.2s]
        assert 48000 * 3 <= wf._view_start < 48000 * 4
        assert 48000 * 6 < wf._view_end <= 48000 * 7

        # Switch to Logarithmic Spectrogram with 124 px right Mix-Band Gutter active
        panel.resize(1180, 400)
        panel.spec_action.trigger()
        wf._spec_renderer.set_spec_data(np.full((64, 64), -60.0, dtype=np.float32), freq_scale="log")
        wf._sync_gutter_eligibility()
        panel.mix_bands_toggle.setChecked(True)
        qapp.processEvents()
        assert wf.is_interactive_gutter_active()
        x0, draw_w = wf._draw_area()
        # Click inside the flush-right 124 px gutter must NOT initiate a loop drag
        gx = x0 + draw_w + 40
        wf.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, gx, 60.0))
        assert wf._loop_drag_mode is None
        wf.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, gx, 60.0))
        assert panel.loop_state == WaveformLoopState((4.0, 6.0), enabled=True)
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_transport_checked_hover_stays_active_blue_and_chips_stay_centered(qapp):
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QStyle, QStyleOptionButton

    panel = _make_loaded_panel(qapp, seconds=12.0, sr=48000, width=1100)
    try:
        panel.set_loop_state(WaveformLoopState((2.4, 6.1), enabled=True))
        panel.mono_toggle.setChecked(True)
        panel.mix_bands_toggle.setChecked(True)
        qapp.processEvents()

        # 1. Checked + hovered transport toggles must remain active blue (not neutral hover grey)
        for btn, expected_hex in (
            (panel.mono_toggle, "#357cc7"),
            (panel.loop_btn, "#357cc7"),
            (panel.mix_bands_toggle, "#2c4c70"),
        ):
            img = QImage(80, 24, QImage.Format.Format_ARGB32)
            img.fill(0)
            opt = QStyleOptionButton()
            btn.initStyleOption(opt)
            opt.rect = img.rect()
            opt.state |= QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_On | QStyle.StateFlag.State_MouseOver
            painter = QPainter(img)
            btn.style().drawControl(QStyle.ControlElement.CE_PushButton, opt, painter, btn)
            painter.end()
            c = img.pixelColor(6, 6)
            assert f"#{c.red():02x}{c.green():02x}{c.blue():02x}" == expected_hex

        # 2. Both transport chips match 22 px height and exact vertical center of 24 px transport buttons
        btn_center = panel.mono_toggle.geometry().y() + panel.mono_toggle.geometry().height() / 2.0
        for chip in (panel.loop_span_chip, panel.mix_band_status_pill):
            assert chip.isVisible()
            g = chip.geometry()
            assert g.height() == 22
            assert g.y() + g.height() / 2.0 == btn_center
        assert panel.loop_span_btn.height() == 20
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()
