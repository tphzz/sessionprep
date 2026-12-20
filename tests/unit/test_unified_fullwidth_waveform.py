"""Regression & contract tests for unified full-width multi-waveform across Phases 1–3."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QWidget

from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionpreplib.monitor import mask_audio_to_regions
from sessionpreplib.strip_silence import (
    STRIP_OVERRIDE_FORCE_ON,
    StripRegion,
    merge_kept_regions,
)
from sessionprepgui.daw.gap_mode_selector import GAP_MODE_PLAY, GAP_MODE_SKIP, GAP_MODE_STOP
from sessionprepgui.daw.page import SessionAssemblyPage
from sessionprepgui.daw.strip_controller import StripSilencePreviewController
from sessionprepgui.daw.strip_multi import assemble_multi_bundle, build_multi_monitor_mix
from sessionprepgui.detail.controller import TrackDetailController
from sessionprepgui.detail.multi_waveform import format_phase2_multi_badge
from sessionprepgui.detail.playback import PlaybackController
from sessionprepgui.state import WorkspaceState
from sessionprepgui.tracks.phase2_page import Phase2Page
from sessionprepgui.tracks.table_controller import TrackTableController
from sessionprepgui.tracks.table_widgets import _PHASE_SETUP, _TAB_SUMMARY
from sessionprepgui.waveform.panel import WaveformPanel


class _DummyShell:
    def __init__(self, parent_widget: QWidget, phase: int = 1) -> None:
        self.parent_widget = parent_widget
        self._phase = phase
        self.status_messages: list[str] = []

    def show_status(self, message: str) -> None:
        self.status_messages.append(message)

    def current_phase(self) -> int:
        return self._phase

    def set_phase(self, idx: int) -> None:
        self._phase = idx


@pytest.fixture
def qapp(_font_app):
    return _font_app


def _spin_until(app: QApplication, predicate: Any, *, timeout_ms: int = 4000) -> bool:
    import time

    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _write_wav(path: Path, data: np.ndarray, sr: int = 48000) -> str:
    sf.write(str(path), data.astype(np.float32), sr, subtype="PCM_24")
    return str(path)


def test_merge_kept_regions_computes_shared_gaps_across_staggered_tracks():
    a = (StripRegion(100, 400), StripRegion(700, 900))
    b = (StripRegion(250, 550), StripRegion(850, 1000))
    merged = merge_kept_regions([a, b])
    assert [(r.start_sample, r.end_sample) for r in merged] == [(100, 550), (700, 1000)]

    # Adding an unstripped full-length track removes all shared gaps
    full = (StripRegion(0, 1200),)
    merged_full = merge_kept_regions([a, full])
    assert [(r.start_sample, r.end_sample) for r in merged_full] == [(0, 1200)]
    assert merge_kept_regions([]) == ()


def test_mask_audio_to_regions_mutes_gaps_with_click_free_fades():
    audio = np.ones((1000, 2), dtype=np.float32) * 0.5
    masked = mask_audio_to_regions(audio, [(200, 600, 10, 10)])
    assert float(np.max(np.abs(masked[:200]))) == 0.0
    assert float(np.max(np.abs(masked[600:]))) == 0.0
    # Interior kept region holds exact amplitude 0.5
    assert np.allclose(masked[210:590], 0.5, atol=1e-6)
    # Interior ramp smoothly rises and falls (no step discontinuity)
    assert 0.0 < float(masked[200, 0]) < float(masked[205, 0]) < 0.5
    assert 0.5 > float(masked[594, 0]) > float(masked[599, 0]) > 0.0

    # File-edge kept region stays unity at sample 0
    edge = mask_audio_to_regions(audio, [(0, 400, 10, 10)])
    assert float(edge[0, 0]) == pytest.approx(0.5)


def test_waveform_panel_multi_track_labels_and_single_track_control_autohide(qapp):
    assert WaveformPanel.format_track_channel_labels("Kick.wav", 1) == ["Kick.wav (M)"]
    assert WaveformPanel.format_track_channel_labels("Room.wav", 2) == ["Room.wav (L)", "Room.wav (R)"]

    panel = WaveformPanel(analysis_mode=True)
    panel.resize(1200, 320)
    panel.set_audition_available(True, show=True)
    panel.show()
    qapp.processEvents()

    assert panel._view_toolbar._wanted[panel.overlay_btn] is True
    assert panel._view_toolbar._wanted[panel.source_selector] is True
    assert panel._view_toolbar._wanted[panel.markers_toggle] is True

    panel.set_multi_track_mode(True)
    qapp.processEvents()
    assert panel._view_toolbar._wanted[panel.overlay_btn] is False
    assert panel._view_toolbar._wanted[panel.source_selector] is False
    assert panel._view_toolbar._wanted[panel.markers_toggle] is False
    assert panel._view_toolbar._wanted[panel.rms_lr_toggle] is False
    assert panel._view_toolbar._wanted[panel.rms_avg_toggle] is False

    panel.set_multi_track_mode(False)
    qapp.processEvents()
    assert panel._view_toolbar._wanted[panel.overlay_btn] is True
    assert panel._view_toolbar._wanted[panel.source_selector] is True
    assert panel._view_toolbar._wanted[panel.markers_toggle] is True
    panel.deleteLater()


def _make_track(filename: str, filepath: str, channels: int, sr: int, n: int, group: str) -> TrackContext:
    return TrackContext(
        filename=filename,
        filepath=filepath,
        audio_data=None,
        samplerate=sr,
        channels=channels,
        bitdepth="24-bit",
        subtype="PCM_24",
        total_samples=n,
        duration_sec=n / float(sr),
        group=group,
    )


def test_phase2_fullwidth_waveform_persists_across_tabs_and_stacks_linked_group(qapp, tmp_path):
    sr = 48000
    t = np.linspace(0, 0.25, sr // 4, endpoint=False, dtype=np.float32)
    f1 = _write_wav(tmp_path / "Kick.wav", 0.4 * np.sin(2 * np.pi * 80 * t), sr)
    f2 = _write_wav(tmp_path / "Snare.wav", 0.3 * np.sin(2 * np.pi * 220 * t), sr)
    f3 = _write_wav(
        tmp_path / "Room.wav",
        np.column_stack([0.2 * np.sin(2 * np.pi * 330 * t), 0.2 * np.cos(2 * np.pi * 330 * t)]),
        sr,
    )

    trks = [
        _make_track("Kick.wav", f1, 1, sr, len(t), "Drums"),
        _make_track("Snare.wav", f2, 1, sr, len(t), "Drums"),
        _make_track("Room.wav", f3, 2, sr, len(t), "Drums"),
    ]
    assert format_phase2_multi_badge(trks, 4) == "3 tracks (4 ch) · Linked Group: Drums · Summed monitor"

    host = QWidget()
    shell: Any = _DummyShell(host, phase=1)
    state = WorkspaceState()
    state.source_dir = str(tmp_path)
    state.session = SessionContext(tracks=trks, output_tracks=trks, config={})
    page = Phase2Page({})
    pb = PlaybackController()
    table_ctrl = TrackTableController(
        state, shell, track_table=page.track_table, main_splitter=page.main_splitter,
        right_stack=page.right_stack, detail_tabs=page.detail_tabs,
    )
    detail = TrackDetailController(
        state, shell, summary_view=page.summary_view, file_report=page.file_report,
        file_review=page.file_review, repair_editor=page.repair_editor,
        detail_tabs=page.detail_tabs, track_table=page.track_table,
        wf_panel=page.wf_panel, playback=pb, on_find_table_row=table_ctrl.find_table_row,
    )
    try:
        # Waveform panel lives in full-width v_splitter (outside File sub-tab)
        assert page.wf_panel.parentWidget() is page.v_splitter
        assert page.v_splitter.indexOf(page.main_splitter) == 0
        assert page.v_splitter.indexOf(page.wf_panel) == 1

        # Persists across Summary, File, Groups, Config
        page.show()
        page.detail_tabs.setCurrentIndex(_TAB_SUMMARY)
        qapp.processEvents()
        assert page.wf_panel.isVisibleTo(page)

        # Multi-track selection stacks 4 channels & shows Linked Group blue pill
        detail.on_tracks_selection_changed(trks)
        ok = _spin_until(qapp, lambda: detail.multi_wf.can_play and page.wf_panel.waveform._num_channels == 4)
        assert ok
        assert page.multi_badge_label.text() == "3 tracks (4 ch) · Linked Group: Drums · Summed monitor"
        assert page.wf_panel.waveform._channel_labels == (
            "Kick.wav (M)", "Snare.wav (M)", "Room.wav (L)", "Room.wav (R)",
        )
        assert page.wf_panel._multi_track_mode is True
    finally:
        detail.dispose()
        page.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_phase3_multi_track_strip_silence_staggered_overlays_and_shared_gap_sum(qapp, tmp_path):
    sr = 48000
    n = sr * 4  # 4 seconds
    # Track A active at [0.5s..1.5s]; Track B active at [2.5s..3.5s]
    # Shared gaps: [0..0.5s], [1.5s..2.5s], [3.5s..4.0s] (with default 25ms/100ms pads)
    a = np.zeros((n, 1), dtype=np.float32)
    a[int(0.5 * sr) : int(1.5 * sr), 0] = 0.5 * np.sin(2 * np.pi * 120 * np.arange(sr) / sr)
    b = np.zeros((n, 2), dtype=np.float32)
    tone = 0.5 * np.sin(2 * np.pi * 240 * np.arange(sr) / sr)
    b[int(2.5 * sr) : int(3.5 * sr), 0] = tone
    b[int(2.5 * sr) : int(3.5 * sr), 1] = tone

    fa = _write_wav(tmp_path / "Kick.wav", a, sr)
    fb = _write_wav(tmp_path / "Snare.wav", b, sr)

    ta = _make_track("Kick.wav", fa, 1, sr, n, "Kick")
    tb = _make_track("Snare.wav", fb, 2, sr, n, "Snare")
    ea = TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="Kick")
    eb = TransferEntry(entry_id="e2", output_filename="Snare.wav", daw_track_name="Snare", group="Snare")

    dp = MagicMock()
    dp.id = "protools"
    state = WorkspaceState()
    state.source_dir = str(tmp_path)
    state.active_daw_processor = dp
    state.session = SessionContext(
        tracks=[ta, tb],
        output_tracks=[ta, tb],
        config={},
        transfer_manifest=[ea, eb],
        daw_state={
            "protools": {
                "strip_overrides": {
                    "e1": {"mode": STRIP_OVERRIDE_FORCE_ON},
                    "e2": {"mode": STRIP_OVERRIDE_FORCE_ON},
                }
            }
        },
    )
    host = QWidget()
    shell: Any = _DummyShell(host, phase=_PHASE_SETUP)
    page = SessionAssemblyPage()
    page.setup_table.setRowCount(2)
    from PySide6.QtWidgets import QTableWidgetItem

    for r, ent in enumerate((ea, eb)):
        it = QTableWidgetItem(ent.daw_track_name)
        it.setData(Qt.ItemDataRole.UserRole, ent.entry_id)
        page.setup_table.setItem(r, 0, it)

    pb = PlaybackController()
    ctrl = StripSilencePreviewController(state, shell, page, playback=pb)
    try:
        page.wf_panel.set_expanded(True)
        page.setup_table.selectAll()
        ok = _spin_until(
            qapp,
            lambda: ctrl._multi_bundle is not None and len(page.wf_panel.waveform._lane_strip_overlays) == 2,
        )
        assert ok
        assert page.wf_panel.waveform._num_channels == 3
        assert "2 tracks (3 ch)" in page.strip_badge_label.text()
        assert "Summed monitor" in page.strip_badge_label.text()
        assert ctrl._current_result is not None
        # Merged union has 2 distinct kept intervals (one around 0.5..1.5s, one around 2.5..3.5s)
        assert len(ctrl._current_result.regions) == 2

        # Verify multi-lane Strip Silence overlay renders cleanly into a QImage without exceptions
        page.wf_panel.waveform.resize(900, 180)
        img = QImage(900, 180, QImage.Format.Format_ARGB32)
        page.wf_panel.waveform.render(img)

        # Masked mix mutes each track outside its own kept regions, while raw mix leaves them intact
        assert ctrl._multi_bundle is not None
        masked_mix = build_multi_monitor_mix(
            ctrl._multi_bundle, ctrl._multi_strip_results, apply_strip_mute=True, pan_law_db=-3.0,
        ).audio
        # Mid-gap around 2.0s is silent in masked sum
        assert float(np.max(np.abs(masked_mix[int(1.8 * sr) : int(2.2 * sr)]))) == 0.0
        # Active Kick region around 1.0s and Snare region around 3.0s both carry audio
        assert float(np.max(np.abs(masked_mix[int(0.8 * sr) : int(1.2 * sr)]))) > 0.1
        assert float(np.max(np.abs(masked_mix[int(2.8 * sr) : int(3.2 * sr)]))) > 0.1

        # Verify stream resolver switches between masked (Skip/Stop) and raw (Play)
        raw_stream = ctrl._resolve_playback_stream(GAP_MODE_PLAY)
        skip_stream = ctrl._resolve_playback_stream(GAP_MODE_SKIP)
        stop_stream = ctrl._resolve_playback_stream(GAP_MODE_STOP)
        assert raw_stream is not None and skip_stream is not None and stop_stream is not None
        assert skip_stream[0] is stop_stream[0]
        assert skip_stream[0] is not raw_stream[0]
    finally:
        ctrl.dispose()
        page.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_assemble_multi_bundle_pads_unequal_lengths_and_tracks_stereo_sides():
    a = np.ones((100, 1), dtype=np.float32) * 0.25
    b = np.ones((200, 2), dtype=np.float32) * 0.5
    bundle = assemble_multi_bundle([
        ("e1", "a.wav", 1, "a.wav", a, 48000),
        ("e2", "b.wav", 1, "b.wav", b, 48000),
    ])
    assert bundle.total_samples == 200
    assert len(bundle.display_channels) == 3
    assert bundle.display_channels[0].shape == (200,)
    assert float(np.max(np.abs(bundle.display_channels[0][100:]))) == 0.0
    assert bundle.labels == ["a.wav (M)", "b.wav (L)", "b.wav (R)"]
    assert bundle.lane_sides == [None, 0, 1]
    assert bundle.lane_color_indices == [0, 1, 1]

    # Mixed sample rates must fail loudly rather than stacking onto one timeline
    with pytest.raises(ValueError, match="mixed sample rates"):
        assemble_multi_bundle([
            ("e1", "a.wav", 1, "a.wav", a, 44100),
            ("e2", "b.wav", 1, "b.wav", b, 48000),
        ])


def test_mask_audio_file_leading_short_region_preserves_full_fade_out():
    audio = np.ones((100, 1), dtype=np.float32)
    masked = mask_audio_to_regions(audio, [(0, 20, 10, 15)])
    assert float(masked[0, 0]) == pytest.approx(1.0)
    assert float(masked[4, 0]) == pytest.approx(1.0)
    # All 15 fade-out samples at [5..20) should ramp smoothly without being clamped by skipped fade-in
    assert 1.0 > float(masked[5, 0]) > float(masked[12, 0]) > float(masked[19, 0]) > 0.0


def test_phase2_multi_exit_stops_ghost_playback_handles_mixed_error_and_protects_repair_preview(qapp, tmp_path):
    from PySide6.QtGui import QAction
    from sessionprepgui.detail.repair_preview import RepairPreview

    sr = 48000
    t = np.linspace(0, 0.2, sr // 5, endpoint=False, dtype=np.float32)
    f1 = _write_wav(tmp_path / "A.wav", 0.3 * np.sin(2 * np.pi * 100 * t), sr)
    f2 = _write_wav(tmp_path / "B.wav", np.column_stack([0.3 * np.sin(2 * np.pi * 200 * t)] * 2), sr)

    t1 = _make_track("A.wav", f1, 1, sr, len(t), "Drums")
    t2 = _make_track("B.wav", f2, 2, sr, len(t), "Drums")
    t_err = TrackContext(
        filename="Bad.wav", filepath=str(tmp_path / "missing.wav"), audio_data=None,
        samplerate=sr, channels=1, bitdepth="24-bit", subtype="PCM_24",
        total_samples=0, duration_sec=0.0, status="Error",
    )

    host = QWidget()
    shell: Any = _DummyShell(host, phase=1)
    state = WorkspaceState()
    state.source_dir = str(tmp_path)
    state.session = SessionContext(tracks=[t1, t2, t_err], output_tracks=[t1, t2], config={})
    page = Phase2Page({})
    pb = MagicMock()
    pb.is_playing = False
    pb.play_start_sample = 0
    pb.stop = MagicMock(side_effect=lambda: setattr(pb, "is_playing", False))
    pb.play = MagicMock(side_effect=lambda *a, **kw: setattr(pb, "is_playing", True))

    detail: Any = None
    rp = RepairPreview(
        state, page.wf_panel, page.file_report, pb,
        get_detail_ctrl=lambda: detail, is_track_repair_pending=lambda _f: False,
    )
    detail = TrackDetailController(
        state, shell, summary_view=page.summary_view, file_report=page.file_report,
        file_review=page.file_review, repair_editor=page.repair_editor,
        detail_tabs=page.detail_tabs, track_table=page.track_table,
        wf_panel=page.wf_panel, playback=pb, repair_preview=rp,
    )
    try:
        # 1. Mixed [OK, Error] does not enter broken multi-track state
        detail.on_tracks_selection_changed([t1, t_err])
        assert not detail.multi_wf.active
        assert detail._selected_tracks == [t1]

        # 2. Enter multi-track [t1, t2]: RepairPreview cleared, stereo pair shares hue index
        rp.track = t2
        rp.displayed = True
        detail.on_tracks_selection_changed([t1, t2])
        assert rp.track is None and rp.displayed is False
        assert _spin_until(qapp, lambda: detail.multi_wf.can_play and page.wf_panel.waveform._num_channels == 3)
        assert page.wf_panel.waveform._channel_color_indices == (0, 1, 1)

        # 3. FFT change while multi-track active must NOT invoke RepairPreview
        fft_act = QAction("4096")
        fft_act.setData(4096)
        detail.on_spec_fft_changed(fft_act)
        assert rp.track is None

        # 4. Returning to single track stops active multi-track playback (no ghost playback)
        detail.play()
        assert pb.is_playing is True
        detail.on_tracks_selection_changed([t2])
        assert not detail.multi_wf.active
        assert pb.is_playing is False
    finally:
        detail.dispose()
        page.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_phase3_multi_mid_playback_toggle_empty_selection_and_nonfinite_guard(qapp, tmp_path):
    from PySide6.QtWidgets import QTableWidgetItem

    sr = 48000
    n = sr * 2
    a = np.zeros((n, 1), dtype=np.float32)
    a[int(0.2 * sr) : int(0.8 * sr), 0] = 0.4
    b = np.zeros((n, 1), dtype=np.float32)
    b[int(1.2 * sr) : int(1.8 * sr), 0] = 0.4
    fa = _write_wav(tmp_path / "A.wav", a, sr)
    fb = _write_wav(tmp_path / "B.wav", b, sr)

    ta = _make_track("A.wav", fa, 1, sr, n, "Kick")
    tb = _make_track("B.wav", fb, 1, sr, n, "Snare")
    ea = TransferEntry(entry_id="e1", output_filename="A.wav", daw_track_name="A", group="Kick")
    eb = TransferEntry(entry_id="e2", output_filename="B.wav", daw_track_name="B", group="Snare")

    dp = MagicMock()
    dp.id = "protools"
    state = WorkspaceState()
    state.source_dir = str(tmp_path)
    state.active_daw_processor = dp
    state.session = SessionContext(
        tracks=[ta, tb], output_tracks=[ta, tb], config={}, transfer_manifest=[ea, eb],
        daw_state={"protools": {"strip_overrides": {
            "e1": {"mode": STRIP_OVERRIDE_FORCE_ON}, "e2": {"mode": STRIP_OVERRIDE_FORCE_ON},
        }}},
    )
    host = QWidget()
    shell: Any = _DummyShell(host, phase=_PHASE_SETUP)
    page = SessionAssemblyPage()
    page.setup_table.setRowCount(2)
    for r, ent in enumerate((ea, eb)):
        it = QTableWidgetItem(ent.daw_track_name)
        it.setData(Qt.ItemDataRole.UserRole, ent.entry_id)
        page.setup_table.setItem(r, 0, it)

    pb = MagicMock()
    pb.is_playing = False
    pb.play_start_sample = 0
    pb.stop = MagicMock(side_effect=lambda: setattr(pb, "is_playing", False))
    pb.play = MagicMock(side_effect=lambda *args, **kw: setattr(pb, "is_playing", True))
    ctrl = StripSilencePreviewController(state, shell, page, playback=pb)
    try:
        page.wf_panel.set_expanded(True)
        page.setup_table.selectAll()
        assert _spin_until(qapp, lambda: ctrl._multi_bundle is not None and len(page.wf_panel.waveform._lane_strip_overlays) == 2)

        # 1. Mid-playback strip toggle updates active audio stream immediately
        page.wf_panel.waveform.set_cursor(int(0.5 * sr))
        ctrl.play_preview()
        assert pb.play.call_count == 1
        page.strip_toggle_btn.setChecked(False)
        assert pb.play.call_count == 2  # restarted with unmasked raw stream!

        # 2. Non-finite audio inside bundle fails cleanly via status message instead of unhandled ValueError
        bad_slot = ctrl._multi_bundle.slots[0]
        bad_audio = bad_slot.audio.copy()
        bad_audio[0, 0] = np.nan
        ctrl._multi_bundle = assemble_multi_bundle([
            ("e1", fa, 1, "A.wav", bad_audio, sr),
            ("e2", fb, 1, "B.wav", b, sr),
        ])
        ctrl._multi_mix_raw = None
        assert ctrl._resolve_playback_stream(GAP_MODE_PLAY) is None
        assert any("Multi-track preview error" in m for m in shell.status_messages)

        # 3. Clearing selection stops playback, cancels workers, and resets waveform cleanly
        page.setup_table.clearSelection()
        assert ctrl._multi_bundle is None
        assert not pb.is_playing
        assert not page.wf_panel.play_btn.isEnabled()
    finally:
        ctrl.dispose()
        page.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_waveform_header_status_chips_keep_vertical_breathing_room(qapp: QApplication) -> None:
    """Header status chips stay vertically centered with clear top/bottom clearance inside the 32 px bar."""
    panel = WaveformPanel(analysis_mode=True)
    badge = WaveformPanel.make_multi_track_badge(panel)
    panel.set_header_status_badge(badge)
    daw_page = SessionAssemblyPage()
    try:
        panel.resize(1100, 120)
        panel.show()
        panel.spec_action.trigger()
        panel.set_spectrogram_progress(0.5)
        badge.setText("12 tracks (21 ch) \u00b7 Summed monitor")
        badge.setProperty("wantedVisible", True)
        badge.show()

        daw_page.resize(1100, 300)
        daw_page.show()
        daw_page.wf_panel.set_expanded(True)
        daw_page.strip_badge_label.setText("2 tracks (3 ch) \u00b7 Summed monitor")
        daw_page.strip_badge_label.setProperty("wantedVisible", True)
        daw_page.strip_badge_label.show()
        for _ in range(3):
            qapp.processEvents()

        header_h = panel.preview_header.height()
        for chip in (badge, panel.spec_progress_label, panel.freq_scale_pill):
            geo = chip.geometry()
            assert geo.height() < header_h - 6
            assert geo.top() >= 3
            assert geo.bottom() <= header_h - 3

        daw_header_h = daw_page.wf_panel.preview_header.height()
        strip_geo = daw_page.strip_badge_label.geometry()
        assert strip_geo.height() < daw_header_h - 6
        assert strip_geo.top() >= 3
        assert strip_geo.bottom() <= daw_header_h - 3
    finally:
        daw_page.close()
        daw_page.deleteLater()
        panel.close()
        panel.deleteLater()
        qapp.processEvents()
