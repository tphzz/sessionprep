"""Unit tests for .spsession loading performance, shared template caching, and async progress."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import numpy as np
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QComboBox, QMessageBox, QTableWidgetItem
import soundfile as sf

from sessionprepgui.daw.signal_flow_leaf import LeafTrackMeta
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.widgets import BatchEditTableWidget
from sessionpreplib.audio import discover_track
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.daw_topology_extractors import get_cached_daw_template_snapshot
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.reaper_audit import audit_reaper_template
from sessionpreplib.daw_processors.template_audit_cache import clear_template_audit_cache
from sessionpreplib.models import SessionContext
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _spin_until(qapp: QApplication, predicate: Any, *, timeout_s: float = 8.0) -> None:
    deadline = monotonic() + timeout_s
    while not predicate() and monotonic() < deadline:
        qapp.processEvents()
        sleep(0.01)
    qapp.processEvents()
    assert predicate()


def _write_test_wav(path: Path, value: float = 0.25, samples: int = 4800) -> None:
    sf.write(str(path), np.full(samples, value, dtype=np.float32), 48000, subtype="PCM_24")


def _write_minimal_rpp(path: Path) -> None:
    path.write_text(
        "<REAPER_PROJECT 0.1 \"7.0\" 1700000000\n"
        "  SAMPLERATE 48000 1 0\n"
        "  <TRACK {11111111-1111-1111-1111-111111111111}\n"
        "    NAME \"DRUMS\"\n"
        "    ISBUS 1 1\n"
        "  >\n"
        "  <TRACK {22222222-2222-2222-2222-222222222222}\n"
        "    NAME \"Placeholder\"\n"
        "    ISBUS 2 -1\n"
        "  >\n"
        ">\n",
        encoding="utf-8",
    )


def test_batch_edit_table_avoids_quadratic_stylesheets_and_preserves_selection_tint(
    qapp: QApplication,
) -> None:
    table = BatchEditTableWidget()
    table.setColumnCount(5)
    table.setRowCount(6)

    style_calls: list[int] = [0]

    class _CountingCombo(QComboBox):
        def setStyleSheet(self, css: str) -> None:
            style_calls[0] += 1
            super().setStyleSheet(css)

    with table.batch_update():
        assert table.updatesEnabled() is False
        for row in range(6):
            for col in range(5):
                table.setItem(row, col, QTableWidgetItem(f"r{row}c{col}"))
                combo = _CountingCombo()
                table.setCellWidget(row, col, combo)
        assert style_calls[0] == 0
        for row in range(6):
            table.apply_row_color(row, QColor(40, 50, 60))

    assert table.updatesEnabled() is True
    # At most one stylesheet write per tinted cell widget (30 widgets total, never O(N * C^2)).
    assert style_calls[0] == 30

    # Selecting row 2 applies white foreground marker; deselecting strips it cleanly.
    table.selectRow(2)
    w_sel = table.cellWidget(2, 0)
    assert w_sel is not None
    assert "/* selected-row foreground */" in w_sel.styleSheet()
    table.clearSelection()
    assert "/* selected-row foreground */" not in w_sel.styleSheet()

    # batch_update restores updatesEnabled even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with table.batch_update():
            assert table.updatesEnabled() is False
            raise RuntimeError("boom")
    assert table.updatesEnabled() is True


def test_workspace_state_flat_config_reflects_live_mutations_without_sharing_containers() -> None:
    cfg = build_defaults()
    state = WorkspaceState(config=cfg)

    flat1 = state.flat_config()
    assert flat1["target_peak"] == pytest.approx(-6.0)
    flat1["group"].append("mutated-locally")

    # Mutating returned containers never leaks into subsequent calls.
    assert state.flat_config()["group"] == []

    # In-place preset edits, in-place override edits, legacy baseline, and DAW switches take effect immediately.
    state.config["config_presets"]["Default"]["processors"]["bimodal_normalize"]["target_peak"] = -4.5
    assert state.flat_config()["target_peak"] == pytest.approx(-4.5)

    state.session_overrides["processors.bimodal_normalize.target_rms"] = -16.0
    assert state.flat_config()["target_rms"] == pytest.approx(-16.0)

    state.set_legacy_rebalance_baseline("legacy_p100")
    assert state.flat_config()["fader_rebalance_mode"] == "p100"

    state.active_daw_processor = CubaseDawProcessor(instance_id="cubase_blank", is_blank_project=True)
    assert state.flat_config()["_fader_ceiling_db"] == pytest.approx(6.0)
    state.active_daw_processor = ProToolsDawProcessor(is_blank_project=True)
    assert state.flat_config()["_fader_ceiling_db"] == pytest.approx(12.0)


def test_single_parse_template_audit_warms_shared_topology_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_template_audit_cache()
    rpp_path = tmp_path / "mix.rpp"
    _write_minimal_rpp(rpp_path)

    # Cold lookup never touches disk parsers.
    assert get_cached_daw_template_snapshot("reaper", rpp_path) is None

    rpp_audit = audit_reaper_template(str(rpp_path))
    assert rpp_audit.is_valid is True

    # Fail if any second disk parse is attempted.
    import sessionpreplib.daw_processors.reaper_rpp as reaper_rpp_mod

    monkeypatch.setattr(reaper_rpp_mod, "parse_rpp", lambda *_a, **_kw: pytest.fail("unexpected REAPER re-parse"))

    rpp_snap = get_cached_daw_template_snapshot("reaper", rpp_path)
    assert rpp_snap is not None and rpp_snap.daw_mode == "reaper"


def test_signal_flow_defers_hidden_render_and_updates_tier0_strip_text_in_place(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = SignalFlowPanel()
    graph = {
        "daw_mode": "cubase",
        "target_peak_db": -6.0,
        "target_rms_db": -18.0,
        "fader_ceiling_db": 6.0,
        "leaf_fader_shift_db": -2.0,
        "topological_order": ["Kick", "KIK", "Stereo Out"],
        "nodes": {
            "Kick": {
                "track_name": "Kick",
                "track_type": "Audio",
                "classification": "Peak",
                "governing": "Peak",
                "clip_gain_db": -3.0,
                "recommended_fader_db": 1.0,
                "net_gain_delta_db": -2.0,
                "pre_insert_peak_db": -3.0,
                "pre_fader_peak_db": -6.0,
                "post_fader_peak_db": -5.0,
                "output_bus": "KIK",
            },
            "KIK": {
                "track_name": "KIK",
                "track_type": "RoutingFolder",
                "classification": "Peak",
                "governing": "Peak",
                "staged": True,
                "has_audio": True,
                "active": True,
                "pre_insert_peak_db": -5.0,
                "trim_gain_db": -1.0,
                "pre_fader_peak_db": -6.0,
                "recommended_fader_db": 1.0,
                "post_fader_peak_db": -5.0,
                "net_gain_delta_db": 0.0,
                "feeders": ["Kick"],
                "output_bus": "Stereo Out",
            },
            "Stereo Out": {
                "track_name": "Stereo Out",
                "track_type": "Master",
                "is_terminal": True,
                "has_audio": True,
                "active": True,
                "classification": "Peak",
                "governing": "Peak",
                "pre_insert_peak_db": -5.0,
                "pre_fader_peak_db": -5.0,
                "post_fader_peak_db": -5.0,
                "feeders": ["KIK"],
            },
        },
        "edges": [
            {"source": "Kick", "target": "KIK", "kind": "main"},
            {"source": "KIK", "target": "Stereo Out", "kind": "main"},
        ],
        "balance_validation": {"status": "converged_shifted", "leaf_fader_shift_db": -2.0, "summary": "ok"},
    }
    meta_initial = {
        "Kick": LeafTrackMeta(
            daw_track_name="Kick",
            output_filename="Kick.wav",
            folder_name="",
            strip_summary="Auto (On) \u00b7 pending",
        ),
    }
    panel.show_graph(graph, staging_enabled=True, leaf_meta=meta_initial)
    bus_spin_before = panel._spin_by_bus.get("KIK")
    assert bus_spin_before is not None

    # Only strip_summary changes -> must update TIER 0 notes and graph card in place without full re-render.
    monkeypatch.setattr(
        panel,
        "_re_render_current_graph_preserving_chrome",
        lambda: pytest.fail("full SignalFlowPanel re-render should not fire for strip_summary-only change"),
    )
    meta_updated = {
        "Kick": replace(meta_initial["Kick"], strip_summary="Auto (On) \u00b7 3"),
    }
    panel.update_leaf_metadata(meta_updated)

    assert panel._spin_by_bus.get("KIK") is bus_spin_before
    kick_row = panel._row_by_node["Kick"]
    notes_item = panel.table.item(kick_row, 10)
    assert notes_item is not None
    assert "Auto (On) \u00b7 3" in notes_item.text()
    assert "To KIK" in notes_item.text()
    kick_card = panel.graph_view._card_items.get("Kick")
    assert kick_card is not None
    assert "Auto (On) \u00b7 3" in kick_card.explanation_plain_text()


def _create_saved_session_fixture(
    qapp: QApplication,
    tmp_path: Path,
    *,
    build_peaks_first: bool,
) -> tuple[Path, Path]:
    audio_dir = tmp_path / "Song Stems"
    audio_dir.mkdir()
    wav_path = audio_dir / "Bass.wav"
    _write_test_wav(wav_path, value=0.3)

    sp_path = audio_dir / "session.spsession"
    win = SessionPrepWindow()
    try:
        track = discover_track(str(wav_path))
        track.filename = "Bass.wav"
        win._ensure_phase2()
        assert win._persistence_ctrl is not None
        win.state.source_dir = str(audio_dir)
        win.state.session = SessionContext(
            tracks=[track],
            config=win.state.flat_config(),
            project_name="Async Load Mix",
        )
        if build_peaks_first:
            win._persistence_ctrl.start_peak_build([track], str(audio_dir))
            assert win._persistence_ctrl.peak_build_worker is not None
            assert win._persistence_ctrl.peak_build_worker.wait(5000)
            qapp.processEvents()
        from sessionprepgui.session.io import save_session

        save_session(str(sp_path), win._persistence_ctrl.capture_session_state())
    finally:
        dispose_window(win)
    return audio_dir, sp_path


def test_async_session_load_preloads_peaks_updates_progress_and_toggles_file_actions(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    _audio_dir, sp_path = _create_saved_session_fixture(qapp, tmp_path, build_peaks_first=True)
    win = SessionPrepWindow()
    busy_events: list[bool] = []
    try:
        win._ensure_phase2()
        assert win._persistence_ctrl is not None
        win._persistence_ctrl.session_load_busy_changed.connect(busy_events.append)

        started = win._persistence_ctrl.load_session_async(str(sp_path))
        assert started is True
        assert busy_events == [True]
        assert win._open_action.isEnabled() is False
        assert win._load_session_action.isEnabled() is False
        assert win._load_batch_action.isEnabled() is False
        assert win._save_session_action.isEnabled() is False

        _spin_until(qapp, lambda: not win._persistence_ctrl.is_loading_session() and win.state.session is not None)
        assert busy_events == [True, False]
        assert win._open_action.isEnabled() is True
        assert win._load_session_action.isEnabled() is True
        assert win._save_session_action.isEnabled() is True
        assert win.state.session is not None and win.state.session.project_name == "Async Load Mix"
        assert len(win.state.peak_cache) == 1
        assert win.progress_coordinator.running is False
        assert "Session loaded:" in win.progress_coordinator.text
    finally:
        dispose_window(win)


def test_async_session_load_hands_off_missing_peaks_to_peak_build_worker(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    _audio_dir, sp_path = _create_saved_session_fixture(qapp, tmp_path, build_peaks_first=False)
    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        assert win._persistence_ctrl is not None
        assert win._persistence_ctrl.load_session_async(str(sp_path)) is True
        _spin_until(
            qapp,
            lambda: (
                not win._persistence_ctrl.is_loading_session()
                and win._persistence_ctrl.peak_build_worker is None
                and len(win.state.peak_cache) == 1
                and not win.progress_coordinator.running
            ),
        )
        assert "Peak cache built for 1 file(s)" in win.progress_coordinator.text
    finally:
        dispose_window(win)


def test_async_session_load_handles_missing_source_dir_corrupt_file_and_cancel_dispose(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    criticals: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg: warnings.append(msg))
    monkeypatch.setattr(QMessageBox, "critical", lambda _p, _t, msg: criticals.append(msg))

    corrupt_path = tmp_path / "corrupt.spsession"
    corrupt_path.write_text("{not-valid-json", encoding="utf-8")

    audio_dir, missing_dir_path = _create_saved_session_fixture(qapp, tmp_path, build_peaks_first=False)
    moved_sp = tmp_path / "missing_dir.spsession"
    moved_sp.write_bytes(missing_dir_path.read_bytes())
    import shutil

    shutil.rmtree(audio_dir)

    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        assert win._persistence_ctrl is not None

        assert win._persistence_ctrl.load_session_async(str(corrupt_path)) is True
        _spin_until(qapp, lambda: not win._persistence_ctrl.is_loading_session() and bool(criticals))
        assert win._load_session_action.isEnabled() is True
        assert win.progress_coordinator.running is False

        assert win._persistence_ctrl.load_session_async(str(moved_sp)) is True
        _spin_until(qapp, lambda: not win._persistence_ctrl.is_loading_session() and bool(warnings))
        assert win._load_session_action.isEnabled() is True
        assert win.progress_coordinator.running is False
    finally:
        dispose_window(win)


def test_signal_flow_controller_defers_panel_render_while_phase3_hidden(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_dir = tmp_path / "Deferred"
    audio_dir.mkdir()
    wav_path = audio_dir / "Kick.wav"
    _write_test_wav(wav_path)

    win = SessionPrepWindow()
    try:
        win._ensure_phase3()
        daw_ctrl = win.daw_controller
        sf_ctrl = daw_ctrl.signal_flow_ctrl
        sf_ctrl.set_phase_active(False, trigger=False)

        cb = CubaseDawProcessor(instance_id="cubase_blank", is_blank_project=True)
        win.state.daw_processors = [cb]
        win.state.active_daw_processor = cb
        kick_tc = discover_track(str(wav_path))
        kick_tc.filename = "Kick.wav"
        win.state.session = SessionContext(
            tracks=[kick_tc],
            config=win.state.flat_config(),
            daw_state={
                cb.id: {
                    "folders": [{"id": "f1", "name": "KIK"}],
                    "assignments": {"Kick.wav": "f1"},
                    "signal_flow": {
                        "daw_mode": "cubase",
                        "topological_order": ["Kick", "KIK", "Stereo Out"],
                        "nodes": {
                            "Kick": {"track_name": "Kick", "track_type": "Audio", "classification": "Peak"},
                            "KIK": {"track_name": "KIK", "track_type": "Aux", "feeders": ["Kick"]},
                            "Stereo Out": {"track_name": "Stereo Out", "track_type": "Master", "is_terminal": True, "feeders": ["KIK"]},
                        },
                    },
                },
            },
        )

        render_calls: list[int] = [0]
        orig_show = daw_ctrl.page.signal_flow_panel.show_graph

        def _counting_show(*args: Any, **kwargs: Any) -> Any:
            render_calls[0] += 1
            return orig_show(*args, **kwargs)

        monkeypatch.setattr(daw_ctrl.page.signal_flow_panel, "show_graph", _counting_show)
        sf_ctrl.sync_from_session(defer_panel_render=True, allow_sync_topology_parse=False)
        assert render_calls[0] == 0
        assert sf_ctrl._panel_render_dirty is True

        # Entering Phase 3 flushes the deferred render once.
        sf_ctrl.set_phase_active(True, trigger=False)
        assert render_calls[0] == 1
        assert sf_ctrl._panel_render_dirty is False
    finally:
        dispose_window(win)


def test_async_session_load_cancel_and_dispose_joins_running_worker(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from sessionprepgui.analysis import session_load_worker as slw

    started = threading.Event()
    release = threading.Event()

    def _slow_load(_path: str) -> dict[str, Any]:
        started.set()
        release.wait(timeout=2.0)
        return {"source_dir": str(tmp_path), "tracks": []}

    monkeypatch.setattr(slw, "_load_session_file", _slow_load)

    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        assert win._persistence_ctrl is not None
        assert win._persistence_ctrl.load_session_async(str(tmp_path / "slow.spsession")) is True
        assert started.wait(timeout=2.0)
        assert win._persistence_ctrl.is_loading_session() is True
        release.set()
    finally:
        dispose_window(win)
    assert win.state.session is None


def test_inplace_mode_and_processing_updates_preserve_row_tint_and_selection_styling(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    from sessionprepgui.theme import COLORS
    from sessionprepgui.tracks.table_widgets import TrackCol
    from sessionpreplib.models import GAIN_STAGING_OFF, ProcessorResult

    wav_path = tmp_path / "Kick.wav"
    _write_test_wav(wav_path)
    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        assert win._table_ctrl is not None and win._groups_ctrl is not None
        win.state.session_groups = [{"name": "Drums", "color": "Red", "gain_linked": False}]
        track = discover_track(str(wav_path))
        track.filename = "Kick.wav"
        track.group = "Drums"
        track.processor_results["bimodal_normalize"] = ProcessorResult(
            processor_id="bimodal_normalize",
            classification="Peak",
            gain_db=-3.0,
            method="peak",
            data={"governing": "Peak"},
        )
        session = SessionContext(tracks=[track], config=win.state.flat_config())
        win.state.session = session
        win._table_ctrl.rebuild_track_table_rows(session.tracks)
        win._table_ctrl.populate_table(session)

        table = win._phase2_page.track_table
        table.selectRow(0)
        qapp.processEvents()
        mode_combo = table.cellWidget(0, TrackCol.CLASSIFICATION)
        proc_btn = table.cellWidget(0, TrackCol.PROCESSING)
        assert mode_combo is not None and proc_btn is not None
        assert "background-color: rgb(" in mode_combo.styleSheet()
        assert "/* selected-row foreground */" in mode_combo.styleSheet()

        # Switch Gain Staging Off -> refresh_mode_column must update _base_ss to dim color without clobbering tint/selection.
        win.state.gain_staging_mode = GAIN_STAGING_OFF
        track.processor_results["bimodal_normalize"].data["gain_staging_off"] = True
        win._table_ctrl.refresh_mode_column()
        mode_ss = mode_combo.styleSheet()
        assert COLORS["dim"] in mode_ss
        assert "background-color: rgb(" in mode_ss
        assert "/* selected-row foreground */" in mode_ss

        # Toggling a repair and updating Processing button must update style while preserving tint + selection.
        track.repair_recipe = replace(track.repair_recipe, dc_remove=True)
        win._table_ctrl.update_processing_button_label(proc_btn, track)
        proc_ss = proc_btn.styleSheet()
        assert "font-weight: 600" in proc_ss
        assert "background-color: rgb(" in proc_ss
        assert "/* selected-row foreground */" in proc_ss
    finally:
        dispose_window(win)


def test_async_load_blocked_before_dialog_and_clear_workspace_cancels_and_reaps_worker(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from PySide6.QtWidgets import QFileDialog
    from sessionprepgui.analysis import session_load_worker as slw

    win = SessionPrepWindow()
    try:
        win._ensure_phase3()
        assert win._persistence_ctrl is not None and win._daw_ctrl is not None

        # When a DAW export/fetch/check worker is running, load_session_dialog must bail BEFORE opening QFileDialog.
        monkeypatch.setattr(win._daw_ctrl, "has_running_workers", lambda: True)
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *_a, **_kw: pytest.fail("dialog should not open while busy"),
        )
        win._persistence_ctrl.load_session_dialog(async_load=True)
        monkeypatch.setattr(win._daw_ctrl, "has_running_workers", lambda: False)

        # clear_workspace() must cancel an in-flight SessionLoadWorker and reap it from _retired_load_workers.
        started = threading.Event()
        release = threading.Event()

        def _slow_load(_path: str) -> dict[str, Any]:
            started.set()
            release.wait(timeout=2.0)
            return {"source_dir": str(tmp_path), "tracks": []}

        monkeypatch.setattr(slw, "_load_session_file", _slow_load)
        assert win._persistence_ctrl.load_session_async(str(tmp_path / "slow.spsession")) is True
        assert started.wait(timeout=2.0)
        win._persistence_ctrl.clear_workspace()
        assert win._persistence_ctrl.is_loading_session() is False
        release.set()
        _spin_until(qapp, lambda: len(win._persistence_ctrl._retired_load_workers) == 0)
        assert win.state.session is None
    finally:
        dispose_window(win)
