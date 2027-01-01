"""Focused unit tests for UI polish, focus tracking, default Phase 1 preview, and fast multi-track audio."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QEvent, QPointF, Qt, QUrl
from PySide6.QtGui import QFocusEvent, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QToolTip

from sessionpreplib.models import DetectorResult, SessionContext, Severity, TrackContext
from sessionpreplib.monitor import (
    _PARALLEL_SUM_MIN_SAMPLES,
    _SUBNORMAL_FLUSH_CHUNK,
    sum_tracks_for_monitoring,
)
from sessionprepgui.analysis.worker import (
    DecodedAudioCacheEntry,
    TopoMultiAudioWorker,
    normalize_audio_cache_key,
)
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.playback import PlaybackController
from sessionprepgui.state import WorkspaceState
from sessionprepgui.theme import (
    _TOOLTIP_MAX_WIDTH,
    _TOOLTIP_RICH_MAX_WIDTH,
    _format_tooltip_label,
    apply_dark_app_style,
)
from sessionprepgui.topology.controller import TopologyController
from sessionprepgui.topology.page import TopologyPage


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    apply_dark_app_style()
    return app


class _FakeShell:
    def register_phase_progress_layout(self, phase: int, layout) -> None:
        del phase, layout

    def dismiss_status_prompt(self, *, status_message: str | None = None, restore_focus: bool = False) -> None:
        del status_message, restore_focus

    def show_status(self, message: str) -> None:
        del message

    def set_phase_enabled(self, phase: int, enabled: bool) -> None:
        del phase, enabled


def test_long_plain_and_mixed_html_tooltips_wrap_and_reuse_cleanly() -> None:
    app = _ensure_app()
    btn = QPushButton("Target")
    btn.show()
    long_text = (
        "Ignore incoming mix balance: apply technical Peak-Capped RMS pre-insert gain "
        "only, and leave track & bus faders at 0.0 dB unity."
    )
    QToolTip.showText(btn.mapToGlobal(btn.rect().center()), long_text, btn)
    app.processEvents()
    tips = [w for w in app.topLevelWidgets() if isinstance(w, QLabel) and w.inherits("QTipLabel")]
    assert tips, "Expected Qt QTipLabel to be created"
    tip = tips[-1]
    assert tip.wordWrap() is True
    assert tip.maximumWidth() == _TOOLTIP_MAX_WIDTH
    assert tip.width() <= _TOOLTIP_MAX_WIDTH

    # Leading '<=' must be treated as plain text, not HTML.
    reused = QLabel("<= -6.0 dBFS peak ceiling applies across all tracks in the current session layout.")
    _format_tooltip_label(reused)
    assert reused.wordWrap() is True
    assert "&lt;=" in reused.text()

    # Short tooltip resets wrap and width; subsequent mixed plain+HTML tooltip restores rich wrap & 400 px cap.
    reused.setText("Play preview")
    _format_tooltip_label(reused)
    assert reused.wordWrap() is False
    assert reused.maximumWidth() == 16777215

    mixed_html = "Default Pro Tools mode.<br/><br/><i>Run Fetch to load template busses.</i>"
    reused.setText(mixed_html)
    _format_tooltip_label(reused)
    assert reused.wordWrap() is True
    assert reused.maximumWidth() == _TOOLTIP_RICH_MAX_WIDTH
    assert "&lt;br" not in reused.text()

    # Bottom-edge screen clamping prevents vertical overflow after wrapping.
    screen = QApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        reused.setText(long_text)
        reused.move(avail.left() + 10, avail.bottom() - 5)
        _format_tooltip_label(reused)
        assert reused.frameGeometry().bottom() <= avail.bottom()
    QToolTip.hideText()
    btn.close()


def test_phase1_waveform_panel_starts_expanded_by_default() -> None:
    _ensure_app()
    page = TopologyPage()
    assert page.wf_panel.is_expanded() is True

    state = WorkspaceState()
    playback = PlaybackController()
    ctrl = TopologyController(state, _FakeShell(), playback)  # type: ignore[arg-type]
    assert ctrl._wf_expanded is True
    assert ctrl.page.wf_panel.is_expanded() is True
    ctrl.dispose()


def test_topo_multi_audio_worker_decodes_float32_and_reuses_stat_validated_cache(tmp_path) -> None:
    _ensure_app()
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    mono = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float64)
    stereo = np.column_stack(
        [0.25 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.cos(2.0 * np.pi * 330.0 * t)]
    )
    p_mono = tmp_path / "01_kick.wav"
    p_stereo = tmp_path / "02_oh.wav"
    sf.write(str(p_mono), mono, sr, subtype="PCM_24")
    sf.write(str(p_stereo), stereo, sr, subtype="PCM_24")

    k_mono = normalize_audio_cache_key(str(p_mono))
    k_stereo = normalize_audio_cache_key(str(p_stereo))
    items = [(str(p_mono), "01_kick.wav", None), (str(p_stereo), "02_oh.wav", None)]
    cold_results: list[tuple] = []
    worker = TopoMultiAudioWorker(items, "input", str(tmp_path), pan_law_db=-3.0)
    worker.completed.connect(lambda d, p, s, lbls: cold_results.append((d, p, s, lbls)))
    worker.run()
    assert len(cold_results) == 1
    display, playback, out_sr, labels = cold_results[0]
    assert out_sr == sr and len(labels) == 3
    assert all(ch.dtype == np.float32 and not ch.flags.writeable for ch in display)
    assert set(worker.newly_decoded.keys()) == {k_mono, k_stereo}

    ref = sum_tracks_for_monitoring(
        [sf.read(str(p_mono), dtype="float64")[0], sf.read(str(p_stereo), dtype="float64")[0]],
        pan_law_db=-3.0,
    )
    assert np.allclose(playback, ref.audio, atol=1e-6)

    # Warm hit: sf.read must NOT be invoked; cache_hits records both normalized keys
    warm_results: list[tuple] = []
    cache = dict(worker.newly_decoded)
    worker2 = TopoMultiAudioWorker(items, "input", str(tmp_path), pan_law_db=-3.0, file_cache=cache)
    worker2.completed.connect(lambda d, p, s, lbls: warm_results.append((d, p, s, lbls)))
    with patch("soundfile.read", side_effect=AssertionError("unexpected disk read on warm cache")):
        worker2.run()
    assert len(warm_results) == 1
    assert worker2.newly_decoded == {}
    assert set(worker2.cache_hits) == {k_mono, k_stereo}

    # Invalidate when file size/mtime changes on disk
    sf.write(str(p_mono), np.concatenate([mono, mono]), sr, subtype="PCM_24")
    os.utime(str(p_mono), None)
    stale_results: list[tuple] = []
    worker3 = TopoMultiAudioWorker(items, "input", str(tmp_path), pan_law_db=-3.0, file_cache=cache)
    worker3.completed.connect(lambda d, p, s, lbls: stale_results.append((d, p, s, lbls)))
    worker3.run()
    assert len(stale_results) == 1
    assert set(worker3.newly_decoded.keys()) == {k_mono}


def test_topology_controller_multi_file_cache_lru_eviction_and_epoch_guard() -> None:
    _ensure_app()
    state = WorkspaceState()
    playback = PlaybackController()
    ctrl = TopologyController(state, _FakeShell(), playback)  # type: ignore[arg-type]
    with patch("sessionprepgui.topology.controller._MULTI_FILE_CACHE_MAX_BYTES", 1280):
        arr = np.zeros(160, dtype=np.float32)  # 640 bytes each -> fits 2
        e_a = DecodedAudioCacheEntry(sig=(1, 640), data=arr, samplerate=44100)
        e_b = DecodedAudioCacheEntry(sig=(2, 640), data=arr, samplerate=44100)
        e_c = DecodedAudioCacheEntry(sig=(3, 640), data=arr, samplerate=44100)
        ctrl._update_multi_file_cache({"a": e_a, "b": e_b}, cache_epoch=ctrl._multi_cache_epoch)
        # Touching 'a' makes 'b' the least-recently-used entry, so adding 'c' evicts 'b'.
        ctrl._update_multi_file_cache(
            {"c": e_c}, cache_hits=["a"], cache_epoch=ctrl._multi_cache_epoch
        )
        assert list(ctrl._multi_file_cache.keys()) == ["a", "c"]
        assert ctrl._multi_file_cache_bytes == 1280

    old_epoch = ctrl._multi_cache_epoch
    ctrl.clear_workspace()
    assert ctrl._multi_file_cache == {}
    assert ctrl._multi_file_cache_bytes == 0
    # Stale completion from before clear_workspace must NOT repopulate cache.
    ctrl._update_multi_file_cache({"stale": e_a}, cache_epoch=old_epoch)
    assert ctrl._multi_file_cache == {}
    ctrl.dispose()


def test_monitor_parallel_sum_multichunk_subnormals_and_multichannel_float32_safety() -> None:
    n_long = max(_PARALLEL_SUM_MIN_SAMPLES, _SUBNORMAL_FLUSH_CHUNK) + 1024
    n_short = _PARALLEL_SUM_MIN_SAMPLES // 2 + 37
    a = np.full((n_long, 2), 0.25, dtype=np.float32)
    b = np.full(n_short, 0.2, dtype=np.float32)
    # Place subnormals in both first and second flush chunks
    a[10, 0] = 0.0
    a[n_long - 10, 0] = 1e-40  # flushes to 0.0 (float32 subnormal)
    b_sub = np.zeros((n_long, 2), dtype=np.float64)
    b_sub[5, 0] = 1e-320
    b_sub[n_long - 5, 1] = -1e-40

    res = sum_tracks_for_monitoring([a, b], pan_law_db=-3.0, max_boost_db=0.0)
    assert res.audio.shape == (n_long, 2)
    pan = 10.0 ** (-3.0 / 20.0)
    assert np.isclose(res.audio[0, 0], 0.25 + 0.2 * pan, atol=1e-6)
    assert np.isclose(res.audio[n_short + 100, 0], 0.25, atol=1e-6)

    # Multi-chunk subnormal flush clears subnormals past chunk boundary
    res_sub = sum_tracks_for_monitoring([b_sub, np.zeros((n_long, 2), dtype=np.float64)], max_boost_db=0.0)
    assert res_sub.audio[5, 0] == 0.0 and res_sub.audio[n_long - 5, 1] == 0.0

    # Non-finite value in final parallel slice still reports "Preview contains non-finite samples."
    bad = np.zeros((n_long, 2), dtype=np.float32)
    bad[-1, 1] = np.nan
    with pytest.raises(ValueError, match="Preview contains non-finite samples"):
        sum_tracks_for_monitoring([a, bad])

    # Float32 5.1 track near float32 max (3e38) must NOT overflow intermediate intra-track sums
    f32_51 = np.zeros((16, 6), dtype=np.float32)
    f32_51[:, 2] = np.float32(3e38)
    f32_51[:, 3] = np.float32(3e38)
    res_51 = sum_tracks_for_monitoring([f32_51], target_peak_db=-1.0)
    assert np.all(np.isfinite(res_51.audio))

    # Float16 inputs widen to float64 safely
    f16 = np.full((16, 2), np.float16(60000.0), dtype=np.float16)
    res_16 = sum_tracks_for_monitoring([f16, f16], target_peak_db=-1.0)
    assert np.all(np.isfinite(res_16.audio))


def test_report_browser_mouse_click_does_not_select_finding_text_while_keyboard_does() -> None:
    _ensure_app()
    browser = ReportBrowser(help_map={})
    track = TrackContext(
        filename="01_Kick.wav",
        filepath="01_Kick.wav",
        audio_data=None,
        samplerate=44100,
        channels=1,
        total_samples=44100,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=1.0,
    )
    track.detector_results["length_consistency"] = DetectorResult(
        detector_id="length_consistency",
        severity=Severity.INFO,
        summary="Track length differs from session length",
        data={"length_diff_sec": 2.5},
    )
    from sessionpreplib.detectors.length_consistency import LengthConsistencyDetector

    det = LengthConsistencyDetector()
    det.configure({})
    browser.present_track(track, SessionContext(tracks=[track], config={}, detectors=[det]))
    hrefs = [href for href in browser._anchor_positions if href.startswith("report-help:")]
    assert hrefs, "Expected clickable finding Help link"
    href = hrefs[0]
    url = QUrl(href)
    seen: list[str] = []
    browser.helpRequested.connect(seen.append)

    browser.activate_report_link(url)
    assert seen == ["length_consistency"]
    assert not browser.textCursor().hasSelection()

    assert browser.focus_report_link("report-help", "length_consistency", select=True)
    assert browser.textCursor().hasSelection()
    browser.activate_report_link(url, from_keyboard=True)
    assert seen == ["length_consistency", "length_consistency"]


def test_signal_flow_busy_does_not_preselect_cancel_and_keyboard_focus_tracks_input_mode() -> None:
    app = _ensure_app()
    panel = SignalFlowPanel()
    panel.show()
    panel.show_busy(5, 10, "Summing signal flow...")
    app.processEvents()
    assert not panel.cancel_busy_btn.hasFocus()
    assert not bool(panel.cancel_busy_btn.property("keyboardFocus"))

    btn = panel.cancel_busy_btn
    app.sendEvent(btn, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.OtherFocusReason))
    assert not btn.property("keyboardFocus")
    # Bare modifier / Escape keys must NOT paint keyboardFocus
    app.sendEvent(btn, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier))
    assert not btn.property("keyboardFocus")
    app.sendEvent(btn, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert not btn.property("keyboardFocus")
    app.sendEvent(btn, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
    assert btn.property("keyboardFocus") is True
    app.sendEvent(
        btn,
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(4, 4),
            QPointF(4, 4),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert btn.property("keyboardFocus") is False
    app.sendEvent(btn, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.BacktabFocusReason))
    assert btn.property("keyboardFocus") is True
    app.sendEvent(btn, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.OtherFocusReason))
    assert btn.property("keyboardFocus") is False
    panel.close()


def test_signal_flow_declutter_pill_popover_wrap_per_path_check_and_busy_focus() -> None:
    app = _ensure_app()
    panel = SignalFlowPanel()
    panel.resize(960, 640)
    panel.show()
    graph = {
        "target_peak_db": -6.0, "target_rms_db": -18.0, "pan_law_db": -3.0, "dbfs_convention": "standard",
        "topological_order": ["Kick", "Bass", "KIK", "EB", "cKIK", "cBAS", "MIX 1", "Master"],
        "edges": [
            {"source": "Kick", "target": "KIK", "bus_name": "KIK", "kind": "main"},
            {"source": "Bass", "target": "EB", "bus_name": "EB", "kind": "main"},
            {"source": "KIK", "target": "cKIK", "bus_name": "cKIK", "kind": "main"},
            {"source": "EB", "target": "cBAS", "bus_name": "cBAS", "kind": "main"},
            {"source": "cKIK", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "cBAS", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "MIX 1", "target": "Master", "bus_name": "Out 1-2", "kind": "main"},
        ],
        "recommended_bus_faders": {"cKIK": 2.5, "cBAS": -3.0},
        "recommended_slot_a_trims": {"cKIK": -2.5, "cBAS": 4.5},
        "balance_validation": {
            "status": "override_drift",
            "max_balance_spread_db": 1.5,
            "overridden_busses": {"cBAS": 1.5},
            "summary": "Balance shifted by override (cBAS +1.5 dB)",
        },
        "nodes": {
            "Kick": {"track_name": "Kick", "track_type": "Audio", "classification": "Transient", "clip_gain_db": -6.0, "recommended_fader_db": 2.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -4.0, "net_gain_delta_db": -4.0},
            "Bass": {"track_name": "Bass", "track_type": "Audio", "classification": "Sustained", "clip_gain_db": -4.0, "recommended_fader_db": 0.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": -4.0},
            "KIK": {"track_name": "KIK", "track_type": "RoutingFolder", "classification": "Transient", "staged": False, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": 0.0},
            "EB": {"track_name": "EB", "track_type": "RoutingFolder", "classification": "Sustained", "staged": False, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": 0.0},
            "cKIK": {"track_name": "cKIK", "track_type": "Aux", "classification": "Transient", "staged": True, "is_overridden": False, "auto_fader_db": 2.5, "recommended_fader_db": 2.5, "slot_a_trim_plugin": "TrackControl", "recommended_trim_db": -2.5, "staging_strategy": "trim_and_fader", "pre_fader_peak_db": -6.0, "post_fader_peak_db": -3.5, "net_gain_delta_db": 0.0},
            "cBAS": {"track_name": "cBAS", "track_type": "Aux", "classification": "Sustained", "staged": True, "is_overridden": True, "auto_fader_db": -4.5, "recommended_fader_db": -3.0, "slot_a_trim_plugin": "TrackControl", "recommended_trim_db": 4.5, "staging_strategy": "trim_and_fader", "pre_fader_peak_db": -6.0, "post_fader_peak_db": -9.0, "net_gain_delta_db": 1.5},
            "MIX 1": {"track_name": "MIX 1", "track_type": "Aux", "classification": "Transient", "is_terminal": True, "staged": True, "pre_fader_peak_db": -4.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": -2.0},
            "Master": {"track_name": "Master", "track_type": "Master", "classification": "Transient", "staged": False, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": 0.0},
        },
    }
    panel.show_graph(graph, staging_enabled=True)
    assert panel.balance_banner.isVisible()
    assert "1 override" in panel.status_pill.text() and "Master -6.0 dBFS" in panel.status_pill.text()
    # Popover opens on click and stays <= 360 px
    panel.status_pill.click()
    app.processEvents()
    assert panel._status_popover.isVisible() and panel._status_popover.width() <= 360
    panel.status_pill.click()
    assert not panel._status_popover.isVisible()

    # Per-path check: clean cKIK path shows ✓ even while sibling cBAS has an override
    panel._update_path_bar("cKIK")
    assert panel.path_bar.isVisible() and panel.path_bar.text().endswith("\u2713")
    panel._update_path_bar("cBAS")
    assert panel.path_bar.text().endswith("\u26a0")
    panel.path_bar.dismiss_btn.click()
    assert not panel.path_bar.isVisible() and panel._selected_node is None

    # Responsive wrap preserves <= 360 px narrow pane AND gives pill full available row width across 360..645 px
    for test_w in (360, 400, 439, 645):
        panel.resize(test_w, 640)
        app.processEvents()
        assert panel.status_pill.width() >= min(panel.status_pill.sizeHint().width(), test_w - 16)
    assert panel._pill_wrapped is True
    assert panel.controls_bar.minimumSizeHint().width() <= 360

    # Entering busy from ANY focused trigger must not transfer focus onto Cancel
    for trigger in (panel.refresh_btn, panel.status_pill):
        panel.show_graph(graph, staging_enabled=True)
        trigger.setFocus(Qt.FocusReason.TabFocusReason)
        panel.show_busy(0, 0, "Summing...")
        app.processEvents()
        assert not panel.cancel_busy_btn.hasFocus()
        assert panel.status_pill.text() == "Calculating\u2026"
        panel.show_busy(2, 10, "Summing...")
        app.processEvents()
        assert not panel.cancel_busy_btn.hasFocus()
        assert panel.status_pill.text() == "Calculating\u2026 20%"
    panel.show_empty(assigned_count=2, folder_count=1)
    panel.compute_empty_btn.setFocus(Qt.FocusReason.TabFocusReason)
    panel.show_busy(1, 4, "Summing...")
    app.processEvents()
    assert not panel.cancel_busy_btn.hasFocus()
    panel.show_error("Err", "Details")
    panel.retry_btn.setFocus(Qt.FocusReason.TabFocusReason)
    panel.show_busy(1, 4, "Summing...")
    app.processEvents()
    assert not panel.cancel_busy_btn.hasFocus()
    panel.close()
