"""Unit tests for generic scrollable multi-channel WaveformWidget & WaveformPanel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QPixmap, QWheelEvent

from sessionprepgui.waveform import WaveformPanel, WaveformWidget
from sessionprepgui.waveform.overlay import issue_y_bounds
from sessionprepgui.waveform.renderer import (
    COMPACT_DB_SCALE_MIN_LANE_PX,
    WAVEFORM_AMPLITUDE_FILL,
    WaveformRenderer,
    _visible_lane_range,
)


@dataclass
class _StubIssue:
    channel: int | None
    freq_min_hz: float | None = None
    freq_max_hz: float | None = None


def test_min_lane_height_enforces_40px_and_toggles_vertical_scrollbar(_font_app):
    panel = WaveformPanel(analysis_mode=False)
    try:
        panel.resize(900, 488)
        panel.show()
        _font_app.processEvents()
        wf = panel.waveform
        wf.resize(860, 420)  # draw_h = 400 px

        # 2 channels fit easily (lane_h = 200 px >= 40 px) -> scrollbar hidden
        stereo = np.zeros((4096, 2), dtype=np.float64)
        wf.set_audio(stereo, 48000)
        _font_app.processEvents()
        lane_h, content_h = wf._lane_layout(400)
        assert lane_h == 200.0 and content_h == 400
        assert wf.vertical_scroll_state[2] == 0
        assert not panel._vscroll_container.isVisible()

        # 20 channels overflow draw_h -> 40 px min lane height, content_h = 800
        multi = np.zeros((2048, 20), dtype=np.float64)
        wf.set_audio(multi, 48000)
        _font_app.processEvents()
        draw_h = wf.height() - wf._MARGIN_BOTTOM
        lane_h, content_h = wf._lane_layout(draw_h)
        assert lane_h == float(WaveformWidget._MIN_LANE_HEIGHT) == 40.0
        assert content_h == 800
        val, page_step, max_scroll = wf.vertical_scroll_state
        assert val == 0 and page_step == draw_h and max_scroll == 800 - draw_h
        assert panel._vscroll_container.isVisible()
        assert panel._vscroll_bar.maximum() == max_scroll

        # Switching to Spectrogram mode hides scrollbar; switching back restores it
        wf.set_display_mode("spectrogram")
        _font_app.processEvents()
        assert wf.vertical_scroll_state[2] == 0
        assert not panel._vscroll_container.isVisible()

        wf.set_display_mode("waveform")
        _font_app.processEvents()
        assert wf.vertical_scroll_state[2] == max_scroll
        assert panel._vscroll_container.isVisible()
    finally:
        panel.close()
        panel.deleteLater()
        _font_app.processEvents()


def test_vertical_scroll_wheel_coordinate_mapping_overlays_and_db_ticks(_font_app):
    wf = WaveformWidget()
    try:
        wf.resize(800, 420)  # draw_h = 400 px
        wf.set_audio(np.zeros((2048, 20), dtype=np.float64), 48000)  # 20 * 40 = 800 px -> max_scroll = 400

        # Unmodified wheel down scrolls downward; invert_v reverses direction
        def _wheel(delta_y: int) -> QWheelEvent:
            return QWheelEvent(
                QPointF(200.0, 150.0),
                QPointF(200.0, 150.0),
                QPoint(0, 0),
                QPoint(0, delta_y),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )

        ev_down = _wheel(-120)
        wf.wheelEvent(ev_down)
        assert ev_down.isAccepted() and wf.vertical_scroll_state[0] == 60

        wf.set_invert_scroll("vertical")
        ev_inv = _wheel(-120)
        wf.wheelEvent(ev_inv)
        assert wf.vertical_scroll_state[0] == 0

        # Scroll to lane 5 (y = 200 px) and verify click-to-seek maps y=60 -> ch = (60+200)//40 = 6
        wf.set_vertical_scroll(200)
        assert wf.vertical_scroll_state[0] == 200
        click = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(200.0, 60.0),
            QPointF(200.0, 60.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        wf.mousePressEvent(click)
        assert wf._cursor_y_channel == 6

        # Issue overlay Y bounds track vertical scroll and clip off-screen lanes cleanly
        assert issue_y_bounds(_StubIssue(channel=2), 400, "waveform", 20, 0, 1, False, vscroll_px=200, lane_height=40.0) == (0, 0)
        assert issue_y_bounds(_StubIssue(channel=6), 400, "waveform", 20, 0, 1, False, vscroll_px=200, lane_height=40.0) == (40, 80)

        # Non-colliding dB ticks reject center-colliding -24/-24 at 56 px lane height (>= 48 px)
        scale_56 = (56.0 / 2.0) * WAVEFORM_AMPLITUDE_FILL
        ticks = WaveformRenderer._collect_visible_db_ticks(0, 56, 28.0, 56.0, scale_56, 10)
        for db_val, y_top, y_bot in ticks:
            if db_val != 0:
                assert (y_bot - y_top) >= 18.0
        assert COMPACT_DB_SCALE_MIN_LANE_PX == 48.0

        # Loading a new track resets vertical scroll to 0
        wf.set_audio(np.zeros((1024, 2), dtype=np.float64), 48000)
        assert wf.vertical_scroll_state[0] == 0
    finally:
        wf.deleteLater()
        _font_app.processEvents()


def test_visible_lane_culling_renders_65_channels_with_labels_and_pinned_axis(_font_app):
    # Pure culling check: only visible subset of 65 lanes is visited
    assert _visible_lane_range(65, 40.0, 400, 0) == (0, 10)
    assert _visible_lane_range(65, 40.0, 400, 20) == (0, 11)
    assert _visible_lane_range(65, 40.0, 400, 2200) == (55, 65)

    panel = WaveformPanel(analysis_mode=False)
    try:
        panel.resize(900, 488)
        rng = np.random.default_rng(9)
        audio_65 = rng.standard_normal((1024, 65)) * 0.3
        labels = [f"Track_{i:02d} M" for i in range(65)]
        panel.waveform.set_audio(audio_65, 48000)
        panel.update_play_mode_channels(65, labels=labels)
        assert panel.waveform._channel_labels == tuple(labels)

        # Scroll partway down and paint cleanly onto an offscreen QPixmap
        panel.waveform.set_vertical_scroll(420)
        pixmap = QPixmap(panel.waveform.size())
        panel.waveform.render(pixmap)
        assert not pixmap.isNull()
    finally:
        panel.close()
        panel.deleteLater()
        _font_app.processEvents()
