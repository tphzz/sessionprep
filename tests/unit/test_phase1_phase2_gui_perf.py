"""Regression and contract tests for Phase 1 & Phase 2 GUI performance optimizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
from PySide6.QtCore import QObject, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QMainWindow,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
)

from qt_helpers import dispose_window
from sessionprepgui import mainwindow, settings
from sessionprepgui.controls import FormDoubleSpinBox, FormSpinBox
from sessionprepgui.detail import report
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.repair_preview import RepairPreview
from sessionprepgui.detail.triage_widgets import SummaryTriageHeader, TriageController
from sessionprepgui.state import WorkspaceState
from sessionprepgui.theme import COLORS, REPORT_INSET, _DesktopStyle, apply_dark_theme
from sessionprepgui.topology.output_tree import OutputTree
from sessionprepgui.tracks.table_widgets import TrackCol, _PHASE_ANALYSIS, _PHASE_SETUP
from sessionprepgui.waveform.panel import WaveformPanel
from sessionprepgui.waveform.peakcache import build_peaks, peak_source_key
from sessionprepgui.waveform.renderer import WaveformRenderCtx, WaveformRenderer
from sessionpreplib.detectors.clipping import ClippingDetector
from sessionpreplib.models import (
    DetectorResult,
    ProcessorResult,
    SessionContext,
    Severity,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.processors import default_processors
from sessionpreplib.rendering import build_diagnostic_summary
from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource
from sessionpreplib.triage import TRIAGE_ACCEPTED


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    return app


def _make_track(filename: str, filepath: str = "", *, gain_db: float = -2.0) -> TrackContext:
    t = TrackContext(
        filename=filename,
        filepath=filepath or f"missing_{filename}",
        audio_data=None,
        samplerate=48000,
        channels=2,
        total_samples=48000,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=1.0,
    )
    t.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize",
        gain_db,
        "Transient",
        "peak",
        {
            "detected_peak_db": -4.0,
            "detected_rms_db": -18.0,
            "rms_anchor_label": "p95",
            "target_peak": -6.0,
            "target_rms": -18.0,
            "gain_for_peak": gain_db,
            "gain_for_rms": 0.0,
            "gain_db_individual": gain_db,
            "fader_offset": -gain_db,
        },
    )
    t.detector_results["clipping"] = DetectorResult(
        "clipping",
        Severity.PROBLEM,
        "clipping detected (1 clipped range)",
        {"is_clipped": True, "runs": 1, "ranges": [(100, 104, 0)]},
    )
    return t


def test_desktop_style_preserves_spinbox_separator_and_combo_contracts(qapp):
    assert "sizeFromContents" not in _DesktopStyle.__dict__
    assert "styleHint" not in _DesktopStyle.__dict__
    assert "pixelMetric" not in _DesktopStyle.__dict__
    assert "drawComplexControl" in _DesktopStyle.__dict__

    host = QMainWindow()
    apply_dark_theme(host)
    try:
        base_spin = QSpinBox(host)
        spin = FormSpinBox(host)
        dspin = FormDoubleSpinBox(host)
        base_spin.ensurePolished()
        spin.ensurePolished()
        dspin.ensurePolished()
        assert spin.sizeHint().height() == base_spin.sizeHint().height() + 5
        assert spin.minimumSizeHint().height() == base_spin.minimumSizeHint().height() + 5
        assert dspin.sizeHint().height() == spin.sizeHint().height()
        assert host.style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent, None, host) == 1

        dlg = QDialog(host)
        combo = QComboBox(dlg)
        combo.addItems(["One", "Two"])
        combo.setStyleSheet("QComboBox { border: 1px solid #ffaa00; }")
        opt = QStyleOptionComboBox()
        combo.initStyleOption(opt)
        assert combo.style().styleHint(QStyle.StyleHint.SH_ComboBox_Popup, opt, combo) == 0
    finally:
        host.close()


def test_output_tree_clear_highlights_resets_only_highlighted_items(qapp):
    tracks = [_make_track(f"Track_{i:02d}.wav") for i in range(6)]
    tmap = {t.filename: t for t in tracks}
    entries = [
        TopologyEntry(
            output_filename=t.filename,
            output_channels=2,
            sources=[
                TopologySource(
                    input_filename=t.filename,
                    routes=[ChannelRoute(0, 0), ChannelRoute(1, 1)],
                )
            ],
        )
        for t in tracks
    ]
    topo = TopologyMapping(entries=entries)
    tree = OutputTree()
    try:
        tree.populate(topo, tmap)
        assert tree.topLevelItemCount() == len(tracks) + 6

        tree.highlight_usages("Track_02.wav")
        assert len(tree._highlighted_items) == 2
        ch0 = tree.topLevelItem(2).child(0)
        assert ch0.background(0).style() != Qt.BrushStyle.NoBrush

        tree.highlight_usages("Track_04.wav", source_channel=1)
        assert ch0.background(0).style() == Qt.BrushStyle.NoBrush
        assert len(tree._highlighted_items) == 1
        ch4_1 = tree.topLevelItem(4).child(1)
        assert ch4_1.background(0).style() != Qt.BrushStyle.NoBrush

        tree.clear_highlights()
        assert ch4_1.background(0).style() == Qt.BrushStyle.NoBrush
        assert tree._highlighted_items == []

        # Repopulating clears stale tracked pointers safely
        tree.highlight_usages("Track_01.wav")
        tree.populate(topo, tmap)
        assert tree._highlighted_items == []
        tree.clear_highlights()
    finally:
        tree.close()


def test_waveform_opaque_envelope_matches_two_pass_grid_occlusion(qapp):
    w, h = 240, 100
    n_pts = 180
    mins = np.full(n_pts, -0.6, dtype=np.float64)
    maxs = np.full(n_pts, 0.6, dtype=np.float64)
    ctx = WaveformRenderCtx(
        x0=30,
        draw_w=n_pts,
        draw_h=h,
        margin_right=30,
        view_start=0,
        view_end=48000,
        vscale=1.0,
        channels=[],
        num_channels=1,
        show_rms_lr=False,
        show_rms_avg=False,
        show_markers=False,
        wf_antialias=False,
        wf_line_width=1,
    )
    color = QColor("#44aa44")
    bg = QColor(COLORS["bg"])
    img_new = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    img_new.fill(bg)
    p = QPainter(img_new)
    p.setPen(QPen(QColor("#888888"), 1))
    p.drawLine(0, 50, w, 50)
    WaveformRenderer._draw_envelope_channel(p, ctx, (mins, maxs), 0.0, float(h), color, 100.0)
    p.end()

    # Build a two-pass reference (solid bg occlusion + alpha gradient over gridline).
    img_ref = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    img_ref.fill(bg)
    mid_y = h / 2.0
    scale = (h / 2.0) * 0.94
    xs = (np.arange(n_pts, dtype=np.float64) + 30.0).tolist()
    top_pts = list(map(QPointF, xs, (mid_y - maxs * scale).tolist()))
    bot_pts = list(map(QPointF, xs, (mid_y - mins * scale).tolist()))
    env_poly = QPolygonF(top_pts + bot_pts[::-1])
    grad = QLinearGradient(0, 0.0, 0, float(h))
    c_edge, c_mid = QColor(color), QColor(color)
    c_edge.setAlpha(30)
    c_mid.setAlpha(140)
    grad.setColorAt(0.0, c_edge)
    grad.setColorAt(0.5, c_mid)
    grad.setColorAt(1.0, c_edge)
    pr = QPainter(img_ref)
    pr.setPen(QPen(QColor("#888888"), 1))
    pr.drawLine(0, 50, w, 50)
    pr.setPen(Qt.PenStyle.NoPen)
    pr.setBrush(bg)
    pr.drawPolygon(env_poly)
    pr.setBrush(grad)
    pr.drawPolygon(env_poly)
    pr.end()

    assert img_new.pixelColor(10, 50).name() == "#888888"
    for x in (60, 120, 180):
        c_new = img_new.pixelColor(x, 50)
        c_ref = img_ref.pixelColor(x, 50)
        assert abs(c_new.red() - c_ref.red()) <= 1
        assert abs(c_new.green() - c_ref.green()) <= 1
        assert abs(c_new.blue() - c_ref.blue()) <= 1
        # Unoccluded alpha-140 over #888888 yields red ~99; occluded over #1e1e1e yields ~51.
        assert c_new.red() < 65


def test_update_track_rows_batches_single_setup_sync_and_reuses_mode_combos(qapp, monkeypatch):
    monkeypatch.setattr(mainwindow, "load_config", settings.build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *_a: None)
    win = mainwindow.SessionPrepWindow()
    try:
        win._ensure_phase2()
        tracks = [_make_track(f"Stem_{i:02d}.wav", gain_db=-1.0 * i) for i in range(6)]
        det = ClippingDetector()
        det.configure({})
        procs = default_processors()
        for p in procs:
            p.configure({})
        session = SessionContext(tracks, {}, detectors=[det], processors=procs)
        win.state.session = session
        tc = win.track_table_controller
        tc.rebuild_track_table_rows(tracks)
        tc.populate_table(session, auto_fit=False)

        before_combos = [win.phase2_page.track_table.cellWidget(r, TrackCol.CLASSIFICATION) for r in range(6)]
        setup_calls: list[int] = []
        fit_calls: list[int] = []
        monkeypatch.setattr(tc, "request_setup_table_refresh", lambda: setup_calls.append(1))
        monkeypatch.setattr(tc, "ensure_analysis_column_fits", lambda: fit_calls.append(1))

        for t in tracks:
            t.classification_override = "Peak"
        tc.update_track_rows([t.filename for t in tracks])

        after_combos = [win.phase2_page.track_table.cellWidget(r, TrackCol.CLASSIFICATION) for r in range(6)]
        assert setup_calls == [1]
        assert fit_calls == [1]
        assert all(b is a for b, a in zip(before_combos, after_combos))
    finally:
        dispose_window(win)


def test_hidden_phase3_setup_table_defers_and_flushes_on_phase_entry(qapp, monkeypatch):
    monkeypatch.setattr(mainwindow, "load_config", settings.build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *_a: None)
    win = mainwindow.SessionPrepWindow()
    try:
        win._ensure_phase2()
        win._ensure_phase3(sync_session=False)
        tracks = [_make_track("Kick.wav", gain_db=-2.5)]
        manifest = [TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick")]
        session = SessionContext(
            tracks,
            {},
            output_tracks=list(tracks),
            transfer_manifest=manifest,
        )
        win.state.session = session
        win._phase_tabs.setTabEnabled(_PHASE_ANALYSIS, True)
        win._phase_tabs.setTabEnabled(_PHASE_SETUP, True)
        win._phase_tabs.setCurrentIndex(_PHASE_ANALYSIS)

        tc = win.track_table_controller
        populate_calls: list[int] = []
        orig_populate = tc.populate_setup_table

        def _counting_populate():
            populate_calls.append(1)
            orig_populate()

        monkeypatch.setattr(tc, "populate_setup_table", _counting_populate)
        tc.request_setup_table_refresh()
        assert populate_calls == []
        assert tc._setup_table_dirty is True

        # Entering Phase 3 flushes deferred dirty setup table once
        win._phase_tabs.setCurrentIndex(_PHASE_SETUP)
        assert populate_calls == [1]
        assert tc._setup_table_dirty is False
        assert win.daw_controller.page.setup_table.rowCount() == 1

        # Direct populate_setup_table() remains synchronous even when Phase 2 is active
        win._phase_tabs.setCurrentIndex(_PHASE_ANALYSIS)
        tc.populate_setup_table()
        assert populate_calls == [1, 1]
    finally:
        dispose_window(win)


def test_report_chunk_metadata_cached_by_signature_and_invalidated_on_change(qapp, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(report, "chunk_sizes", lambda path: (calls.append(path) or [("iXML", 512)]))
    monkeypatch.setattr(report, "detect_origin", lambda _ids, _p: "Pro Tools")

    track = _make_track("Vocal.wav", filepath="vocal.wav")
    track.source_file_signature = (1000, 2000)
    session = SessionContext([track], {})

    data1 = report.prepare_track_report(track, session)
    data2 = report.prepare_track_report(track, session)
    assert len(calls) == 1
    assert "iXML" in data1["header"] and "iXML" in data2["header"]

    # Signature change invalidates cache
    track.source_file_signature = (1000, 3000)
    report.prepare_track_report(track, session)
    assert len(calls) == 2

    # Clearing _cache invalidates cache
    track._cache.clear()
    report.prepare_track_report(track, session)
    assert len(calls) == 3

    # ReportBrowser retains exact REPORT_INSET margins without redundant layout work
    browser = ReportBrowser({})
    try:
        browser.present_track(track, session)
        fmt = browser.document().rootFrame().frameFormat()
        assert (fmt.leftMargin(), fmt.rightMargin(), fmt.topMargin(), fmt.bottomMargin()) == (
            REPORT_INSET,
            REPORT_INSET,
            REPORT_INSET,
            REPORT_INSET,
        )
    finally:
        browser.close()


class _StubPreviewWorker(QObject):
    emit_source = Signal()
    emit_ready = Signal(object)
    emit_failed = Signal(str)

    def __init__(self, trk: Any, gen: int, audio: np.ndarray, sr: int) -> None:
        from types import SimpleNamespace

        super().__init__()
        self.track = trk
        self.recipe = trk.repair_recipe
        self.generation = gen
        self.key = ("stub", gen)
        self.corrected = False
        self.band = "full"
        self._spec_n_fft = 2048
        self._spec_window = "hann"
        self._spec_freq_scale = "log"
        self.source_signature = (1, 2)
        self.invalid_source = False
        self.audition = SimpleNamespace(original=audio, sample_rate=sr, monitor_gain_db=0.0)

    def cancel(self) -> None: ...
    def wait(self) -> None: ...


def test_repair_preview_shows_cached_peaks_immediately_and_handles_failure(qapp, tmp_path: Path):
    sr = 48000
    t = np.linspace(0.0, 0.25, sr // 4, endpoint=False, dtype=np.float32)
    audio = np.column_stack([0.4 * np.sin(2.0 * np.pi * 220.0 * t), 0.4 * np.cos(2.0 * np.pi * 220.0 * t)])
    wav_path = tmp_path / "Snare.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_24")

    track = _make_track("Snare.wav", filepath=str(wav_path))
    track.total_samples = len(audio)
    track.duration_sec = len(audio) / sr
    state = WorkspaceState(config={})
    state.session = SessionContext([track], {})
    state.current_track = track
    state.peak_cache[peak_source_key(str(wav_path))] = build_peaks(audio, sr)

    panel = WaveformPanel()
    browser = ReportBrowser({})
    loaded_calls: list[bool] = []

    class _StubDetail:
        waveform_context_generation: int | None = None
        waveform_unavailable_generation: int | None = None
        pending_detector_visualization: Any = None
        def update_time_label(self, _s: int) -> None: ...
        def refresh_waveform_issues(self) -> None: ...
        def is_phase_active(self) -> bool: return True
        def visualization_context_is_current(self) -> bool: return True
        def on_waveform_loaded(self, _res: Any, _trk: Any, *, preserve_view: bool = False) -> None:
            loaded_calls.append(preserve_view)

    class _StubPlayback:
        is_playing = False
        def play(self, *_a, **_kw) -> None: ...
        def stop(self) -> None: ...
        def set_audition_source(self, _c: bool) -> None: ...

    detail = _StubDetail()
    preview = RepairPreview(
        state,
        panel,
        browser,
        _StubPlayback(),
        get_detail_ctrl=lambda: detail,  # type: ignore[arg-type, return-value]
        is_track_repair_pending=lambda _fn: False,
    )
    workers: list[_StubPreviewWorker] = []

    def _fake_start() -> None:
        w = _StubPreviewWorker(preview.track, preview.generation, audio, sr)
        preview.worker = w
        w.emit_source.connect(preview._source_ready)
        w.emit_ready.connect(preview._ready)
        w.emit_failed.connect(preview._failed)
        workers.append(w)

    preview._start = _fake_start  # type: ignore[method-assign]
    try:
        preview.select(track)
        assert preview._peak_preview_active is True
        assert panel.waveform.is_loading is False
        assert panel.play_btn.isEnabled() is False

        # Full-audio hydration enables playback, marks displayed, and passes preserve_view=False
        w1 = workers[-1]
        w1.emit_source.emit()
        assert panel.play_btn.isEnabled() is True
        w1.emit_ready.emit({"channels": [audio[:, 0], audio[:, 1]], "samplerate": sr, "total_samples": len(audio)})
        preview.worker = None
        assert preview.displayed is True
        assert preview._peak_preview_active is False
        assert loaded_calls == [False]

        # Explicit refresh=True skips cached peak preview so Retry never flashes stale peaks
        preview.select(track, refresh=True)
        assert preview._peak_preview_active is False
        assert panel.waveform.is_loading is True

        # Worker failure clears preview to unavailable and keeps play disabled
        w2 = workers[-1]
        assert w2 is not w1
        w2.emit_failed.emit("source changed")
        preview.worker = None
        assert preview._peak_preview_active is False
        assert panel.waveform._num_channels == 0
        assert panel.play_btn.isEnabled() is False

        # Switching to spectrogram while peak preview is active clears it and shows loading
        preview.track = None
        preview.select(track)
        assert preview._peak_preview_active is True
        panel.waveform.set_display_mode("spectrogram")
        preview.request()
        assert preview._peak_preview_active is False
        assert panel.waveform.is_loading is True
    finally:
        preview.worker = None
        preview.close()
        panel.close()
        browser.close()


def test_triage_apply_updates_summary_header_once_and_skips_unchanged_button_styles(qapp, monkeypatch):
    import sessionprepgui.detail.triage_widgets as tw

    track = _make_track("Lead.wav")
    det = ClippingDetector()
    det.configure({})
    session = SessionContext([track], {}, detectors=[det])
    summary = build_diagnostic_summary(session)
    state = WorkspaceState(config={})
    state.session = session
    state.summary = summary

    header = SummaryTriageHeader()
    compute_calls: list[int] = []
    orig_compute = tw.compute_session_triage_summary

    def _counting_compute(s, sess):
        compute_calls.append(1)
        return orig_compute(s, sess)

    monkeypatch.setattr(tw, "compute_session_triage_summary", _counting_compute)

    style_calls: list[str] = []
    for key, btn in header.filter_buttons.items():
        orig_ss = btn.setStyleSheet
        btn.setStyleSheet = lambda css, _k=key, _o=orig_ss: (style_calls.append(_k), _o(css))[1]  # type: ignore[method-assign]

    class _StubShell:
        def show_status(self, _msg: str) -> None: ...
        def dialog_parent(self): return None

    class _StubTableCtrl:
        def update_track_analysis_cell(self, _fn: str) -> None: ...
        def refresh_analysis_column(self) -> None: ...

    class _StubDetailCtrl:
        def __init__(self, on_rendered):
            self._on_rendered = on_rendered
        def patch_summary_triage_in_place(self, *_a) -> bool:
            self._on_rendered()
            return True
        def render_summary(self) -> None:
            self._on_rendered()
        def refresh_file_report(self, _t) -> None: ...

    ctrl_ref: list[TriageController] = []
    detail = _StubDetailCtrl(lambda: ctrl_ref[0].refresh_summary_header())
    ctrl = TriageController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        summary_header=header,
        table_ctrl=_StubTableCtrl(),  # type: ignore[arg-type]
        detail_ctrl=detail,  # type: ignore[arg-type]
    )
    ctrl_ref.append(ctrl)
    try:
        ctrl.apply_triage("Lead.wav", "clipping", status=TRIAGE_ACCEPTED)
        assert len(compute_calls) == 1
        assert style_calls == []
    finally:
        header.close()


def test_sync_gain_mode_override_updates_tail_exceedance_analysis_badge(qapp, monkeypatch):
    from sessionpreplib.detectors.tail_exceedance import TailExceedanceDetector

    monkeypatch.setattr(mainwindow, "load_config", settings.build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *_a: None)
    win = mainwindow.SessionPrepWindow()
    try:
        win._ensure_phase2()
        sr = 48000
        audio = np.full((sr, 2), 0.15, dtype=np.float32)
        track = _make_track("Pad.wav", gain_db=0.0)
        track.audio_data = audio
        track.detector_results = {
            "tail_exceedance": DetectorResult(
                "tail_exceedance",
                Severity.ATTENTION,
                "RMS tail exceeds anchor",
                {"exceedance_db": 4.2},
            ),
        }
        track.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize",
            1.5,
            "Sustained",
            "rms",
            {
                "detected_peak_db": -12.0,
                "detected_rms_db": -19.5,
                "rms_anchor_db": -19.5,
                "rms_anchor_active": True,
                "rms_anchor_label": "p95",
                "target_peak": -6.0,
                "target_rms": -18.0,
                "gain_for_peak": 6.0,
                "gain_for_rms": 1.5,
                "gain_db_individual": 1.5,
                "fader_offset": -1.5,
            },
        )
        det = TailExceedanceDetector()
        det.configure({})
        procs = default_processors()
        for p in procs:
            p.configure({})
        session = SessionContext([track], {}, detectors=[det], processors=procs)
        win.state.session = session
        tc = win.track_table_controller
        tc.rebuild_track_table_rows([track])
        tc.populate_table(session, auto_fit=False)

        analysis_before = win.phase2_page.track_table.cellWidget(0, TrackCol.ANALYSIS)
        assert analysis_before is not None and "1A" in analysis_before.text()

        combo = win.phase2_page.track_table.cellWidget(0, TrackCol.CLASSIFICATION)
        assert isinstance(combo, QComboBox)
        peak_idx = combo.findData("Peak", Qt.ItemDataRole.UserRole)
        assert peak_idx >= 0
        tc.on_classification_changed(peak_idx, combo)

        analysis_after = win.phase2_page.track_table.cellWidget(0, TrackCol.ANALYSIS)
        assert analysis_after is not None and "OK" in analysis_after.text()
    finally:
        dispose_window(win)


def test_prepare_state_change_on_phase2_refreshes_folder_tree_on_phase3_entry_protools(qapp, monkeypatch):
    from sessionpreplib.models import RepairRecipe

    def _cfg_with_pt_template():
        cfg = settings.build_defaults()
        pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
        pt_cfg["protools_templates"] = [{"name": "Mix Template", "path": "missing.ptxt"}]
        return cfg

    monkeypatch.setattr(mainwindow, "load_config", _cfg_with_pt_template)
    monkeypatch.setattr(mainwindow, "save_config", lambda *_a: None)
    win = mainwindow.SessionPrepWindow()
    try:
        win._ensure_phase2()
        daw = win._ensure_phase3(sync_session=False)
        pt_proc = next(
            (p for p in win.state.daw_processors if p.id.startswith("protools") and not getattr(p, "is_blank_project", False)),
            None,
        )
        assert pt_proc is not None
        win.state.active_daw_processor = pt_proc
        daw.signal_flow_ctrl._current_topology = None

        track = _make_track("Kick.wav", gain_db=-2.0)
        track.repair_recipe = RepairRecipe(dc_remove=True)
        out_track = _make_track("Kick.wav", gain_db=-2.0)
        out_track.repair_recipe = RepairRecipe(dc_remove=True)
        entry = TransferEntry(entry_id="Kick.wav", output_filename="Kick.wav", daw_track_name="Kick")
        session = SessionContext(
            [track],
            {},
            output_tracks=[out_track],
            transfer_manifest=[entry],
            prepare_state="ready",
            daw_state={
                pt_proc.id: {
                    "folders": [{"id": "rf_drums", "name": "Drums", "folder_type": "routing", "parent_id": None, "index": 0}],
                    "assignments": {"Kick.wav": "rf_drums"},
                }
            },
        )
        win.state.session = session
        win._phase_tabs.setTabEnabled(_PHASE_ANALYSIS, True)
        win._phase_tabs.setTabEnabled(_PHASE_SETUP, True)
        win._phase_tabs.setCurrentIndex(_PHASE_SETUP)
        daw.on_prepare_completed()

        def _tree_texts() -> list[str]:
            out: list[str] = []
            tree = daw.page.folder_tree
            for i in range(tree.topLevelItemCount()):
                top = tree.topLevelItem(i)
                if top is None:
                    continue
                for j in range(top.childCount()):
                    out.append(top.child(j).text(0))
            return out

        assert any("(repaired WAV)" in txt for txt in _tree_texts())

        # Leave Phase 3, clear repair on Phase 2, notify prepare state changed, then re-enter Phase 3
        win._phase_tabs.setCurrentIndex(_PHASE_ANALYSIS)
        track.repair_recipe = RepairRecipe()
        out_track.repair_recipe = RepairRecipe()
        session.prepare_state = "stale"
        daw.on_prepare_state_changed()

        win._phase_tabs.setCurrentIndex(_PHASE_SETUP)
        texts = _tree_texts()
        assert any("Kick" in txt for txt in texts)
        assert not any("(repaired WAV)" in txt for txt in texts)
    finally:
        dispose_window(win)
