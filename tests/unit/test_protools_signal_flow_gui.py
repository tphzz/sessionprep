"""Unit tests for Pro Tools Signal Flow GUI, offline preview, overrides, and reporting."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
import soundfile as sf
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.protools_ptx import GAIN_MODE_CLIP_AND_FADER
from sessionpreplib.daw_processors.protools_ptx_preview import (
    inspect_protools_template_topology,
    preview_protools_signal_flow,
)
from sessionpreplib.models import (
    DawCommand,
    DawCommandResult,
    ProcessorResult,
    SessionContext,
    TrackContext,
    TransferEntry,
)
from ptxlib.patches import patch_track_volumes
from sessionpreplib.ptx import PtxSession
from sessionpreplib.reports import save_json
from sessionprepgui.change_marker import MarkerTabBar
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.daw.page import SessionAssemblyPage
from sessionprepgui.daw.signal_flow_panel import BusFaderSpinBox, SignalFlowPanel
from sessionprepgui.session.io import _validate_daw_state
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.tracks.table_controller import TrackTableController
from tests.unit.test_protools_ptx_orchestration import _build_nested_folder_ptx
from tests.unit.test_ptx_signal_flow import _build_console_ptx, _sustained_tone, _transient_hit


@pytest.fixture
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _make_shell(qapp):
    return SimpleNamespace(
        current_phase=lambda: 2,
        register_phase_progress_layout=lambda *_a: None,
        is_batch_mode=lambda: False,
        is_closing_after_daw=lambda: False,
        resume_close_after_daw=lambda: None,
        dialog_parent=lambda: None,
        progress_start=lambda *_a: None,
        progress_message=lambda *_a: None,
        progress_value=lambda *_a: None,
        progress_finish=lambda *_a: None,
        progress_fail=lambda *_a: None,
        show_status=lambda *_a: None,
    )


def _pump_until_idle(qapp, ctrl: SessionAssemblyController, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while (ctrl.signal_flow_ctrl.is_running() or ctrl.signal_flow_ctrl._override_timer.isActive()) and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()


def test_offline_template_topology_preview_overrides_vca_and_json_report(tmp_path):
    # Patch KIK-VCA to -6.0 dB so offline preview proves VCA offsets apply to virtual tracks
    ptx_bytes = _build_nested_folder_ptx(folder_has_input=True)
    ptx_bytes, _ = patch_track_volumes(ptx_bytes, {"KIK-VCA": -6.0})
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(ptx_bytes)

    topo = inspect_protools_template_topology(ptxt)
    kik_meta = topo.lookup("", "KIK")
    sub_meta = topo.lookup("", "Sub")
    assert kik_meta is not None and kik_meta.input_bus == "KIK" and kik_meta.vca_track == "KIK-VCA"
    assert sub_meta is not None and sub_meta.input_bus is None and sub_meta.resolved_routing_bus == "KIK"

    sr = 48000
    k_wav = tmp_path / "Kick1.wav"
    sf.write(k_wav, _transient_hit(sr, 0.5, 10.0 ** (-6.0 / 20.0), [0.1, 0.3]), sr, subtype="PCM_24")
    t_vca = TrackContext("Kick1.wav", str(k_wav), None, sr, 1, sr // 2, "24", "PCM_24", 0.5)
    ptx_ref0 = PtxSession.from_bytes(ptx_bytes)
    rf_id = ptx_ref0.track_by_name("KIK").uuid_braced
    sess_vca = SessionContext(
        tracks=[t_vca], output_tracks=[t_vca],
        config={"target_peak": -6.0, "target_rms": -18.0},
        transfer_manifest=[TransferEntry("Kick1.wav", "Kick1.wav", "Kick1")],
    )
    g_vca = preview_protools_signal_flow(
        ptxt, sess_vca, {"Kick1.wav": rf_id},
        [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None}],
        gain_mode=GAIN_MODE_CLIP_AND_FADER,
        auto_group_folders=True, link_template_vcas=True,
    )
    assert g_vca.nodes["Kick1"].vca_offset_db == pytest.approx(-6.0, abs=0.1)

    # Disabling auto_route prevents virtual leaf tracks from routing into parent folders
    g_noroute = preview_protools_signal_flow(
        ptxt, sess_vca, {"Kick1.wav": rf_id},
        [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None}],
        auto_route=False, gain_mode=GAIN_MODE_CLIP_AND_FADER,
    )
    assert g_noroute.nodes["KIK"].upstream_tracks == []

    # Offline preview on full console template with manual override, unreadable WAV, missing WAV, and NaN override
    console_ptxt = tmp_path / "Console.ptxt"
    console_ptxt.write_bytes(_build_console_ptx())
    ptx_ref = PtxSession.from_bytes(console_ptxt.read_bytes())
    k2_wav = tmp_path / "Kick2.wav"
    sf.write(k2_wav, _transient_hit(sr, 0.5, 10.0 ** (-6.0 / 20.0), [0.1, 0.3]), sr, subtype="PCM_24")
    bad_wav = tmp_path / "Bad.wav"
    bad_wav.write_bytes(b"NOT_A_WAV")
    missing_wav = tmp_path / "Missing.wav"

    t1 = TrackContext("Kick1.wav", str(k_wav), None, sr, 1, sr // 2, "24", "PCM_24", 0.5)
    t2 = TrackContext("Kick2.wav", str(k2_wav), None, sr, 1, sr // 2, "24", "PCM_24", 0.5)
    tbad = TrackContext("Bad.wav", str(bad_wav), None, sr, 1, sr // 2, "24", "PCM_24", 0.5)
    tmiss = TrackContext("Missing.wav", str(missing_wav), None, sr, 1, sr // 2, "24", "PCM_24", 0.5)
    session = SessionContext(
        tracks=[t1, t2, tbad, tmiss],
        output_tracks=[t1, t2, tbad, tmiss],
        config={"target_peak": -6.0, "target_rms": -18.0, "_source_dir": str(tmp_path)},
        transfer_manifest=[
            TransferEntry("Kick1.wav", "Kick1.wav", "Kick1"),
            TransferEntry("Kick2.wav", "Kick2.wav", "Kick2"),
            TransferEntry("Bad.wav", "Bad.wav", "Bad"),
            TransferEntry("Missing.wav", "Missing.wav", "Missing"),
        ],
    )
    kik_id = ptx_ref.track_by_name("KIK").uuid_braced
    snr_id = ptx_ref.track_by_name("SNR").uuid_braced
    folders = [
        {"id": kik_id, "name": "KIK", "folder_type": "routing", "parent_id": None},
        {"id": snr_id, "name": "SNR", "folder_type": "routing", "parent_id": None},
    ]
    assignments = {
        "Kick1.wav": kik_id, "Kick2.wav": kik_id, "Bad.wav": snr_id, "Missing.wav": snr_id,
    }

    graph = preview_protools_signal_flow(
        console_ptxt, session, assignments, folders,
        gain_mode=GAIN_MODE_CLIP_AND_FADER,
        bus_fader_overrides={"MIX1": -2.5, "SNR": float("nan")},
    )
    assert "Bad.wav" in graph.excluded_tracks
    assert "Missing.wav" in graph.excluded_tracks
    # With donor-free Avid Trim synthesis active under auto mode, terminal bus MIX1 stages via Slot A Trim
    assert graph.nodes["MIX1"].staged is True
    assert graph.nodes["MIX1"].slot_a_trim_auto_insert is True
    assert graph.nodes["MIX1"].slot_a_trim_id == "trim"
    assert graph.nodes["MIX1"].recommended_fader_db == pytest.approx(-2.5, abs=0.05)
    assert graph.nodes["MIX1"].is_overridden is True

    # Stale prepared audio raises a clear actionable error when Use Processed is enabled
    stale_sess = SessionContext(
        tracks=[t1], output_tracks=[t1],
        config={"_use_processed": True}, prepare_state="stale",
        transfer_manifest=[TransferEntry("Kick1.wav", "Kick1.wav", "Kick1")],
    )
    with pytest.raises(ValueError, match="Prepared audio is out of date"):
        preview_protools_signal_flow(console_ptxt, stale_sess, {"Kick1.wav": kik_id}, folders)

    # JSON report exports RFC 8259 compliant daw_signal_flow (sanitizes non-finite floats)
    sf_dict = graph.to_dict()
    sf_dict["nodes"]["KIK"]["pre_fader_rms_db"] = float("nan")
    session.daw_state["protools_0"] = {"signal_flow": sf_dict}
    out_json = tmp_path / "report.json"
    save_json(session, session.config, str(out_json), [])
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "daw_signal_flow" in payload
    assert payload["daw_signal_flow"]["protools_0"]["nodes"]["MIX1"]["recommended_fader_db"] == pytest.approx(-2.5, abs=0.05)
    assert payload["daw_signal_flow"]["protools_0"]["nodes"]["KIK"]["pre_fader_rms_db"] is None


def test_protools_fetch_preserves_overrides_and_session_io_validates_daw_state():
    dp = ProToolsDawProcessor()
    session = SessionContext(tracks=[], config={})
    session.daw_state[dp.id] = {
        "folders": [{"id": "f1", "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
        "assignments": {"Kick.wav": "f1", "Gone.wav": "f_removed"},
        "bus_fader_overrides": {"KIK": -3.0},
        "track_order": {"f1": ["Kick.wav"], "f_removed": ["Gone.wav"]},
        "signal_flow": {"nodes": {}},
    }
    dp._apply_fetched_folders(
        session, [{"id": "f1", "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
    )
    new_state = session.daw_state[dp.id]
    assert new_state["bus_fader_overrides"] == {"KIK": -3.0}
    assert new_state["track_order"] == {"f1": ["Kick.wav"]}
    assert new_state["assignments"] == {"Kick.wav": "f1"}
    assert "signal_flow" not in new_state

    # Valid bus_fader_overrides & signal_flow pass validation; corrupt ones fail
    _validate_daw_state({"protools_0": {"folders": [], "assignments": {}, "bus_fader_overrides": {"KIK": -2.0}, "signal_flow": {}}})
    with pytest.raises(ValueError, match="bus fader overrides"):
        _validate_daw_state({"protools_0": {"folders": [], "assignments": {}, "bus_fader_overrides": {"KIK": float("nan")}}})
    with pytest.raises(ValueError, match="signal flow"):
        _validate_daw_state({"protools_0": {"folders": [], "assignments": {}, "signal_flow": "corrupt"}})


def _sample_signal_flow_graph() -> dict:
    return {
        "target_peak_db": -6.0, "target_rms_db": -18.0, "pan_law_db": -3.0, "dbfs_convention": "standard",
        "topological_order": ["Kick", "KIK", "cKIK", "cBAS", "MIX 1", "Master", "RYT-PA"],
        "edges": [
            {"source": "Kick", "target": "KIK", "bus_name": "KIK", "kind": "main"},
            {"source": "KIK", "target": "cKIK", "bus_name": "cKIK", "kind": "main"},
            {"source": "cKIK", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "cBAS", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "MIX 1", "target": "Master", "bus_name": "Out 1-2", "kind": "main"},
        ],
        "cycles": [["FX-A", "FX-B", "FX-A"]],
        "excluded_tracks": {"Bad.wav": "corrupt"},
        "recommended_bus_faders": {"cBAS": -4.5, "MIX 1": -1.9},
        "recommended_slot_a_trims": {"cBAS": 4.5},
        "balance_validation": {
            "status": "verified", "converged": True, "passes": 1, "leaf_fader_shift_db": 0.0,
            "global_path_delta_db": -7.9, "max_balance_spread_db": 0.0, "active_leaf_count": 1, "staged_bus_count": 2,
            "summary": "Balance invariant verified (±0.0 dB across 1 tracks) · Global path Δ: -7.9 dB · 2 staged busses",
        },
        "nodes": {
            "Kick": {"track_name": "Kick", "track_type": "Audio", "classification": "Transient", "clip_gain_db": -8.0, "recommended_fader_db": 2.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -4.0, "net_gain_delta_db": -6.0},
            "KIK": {"track_name": "KIK", "track_type": "RoutingFolder", "classification": "Transient", "staged": True, "is_overridden": False, "auto_fader_db": 0.0, "recommended_fader_db": 0.0, "pre_insert_peak_db": -8.0, "pre_insert_rms_db": -22.0, "pre_fader_peak_db": -8.0, "pre_fader_rms_db": -22.0, "post_fader_peak_db": -8.0, "post_fader_rms_db": -22.0, "net_gain_delta_db": 0.0, "upstream_tracks": ["Kick"], "active_inserts": []},
            "cKIK": {"track_name": "cKIK", "track_type": "Aux", "classification": "Transient", "staged": False, "is_overridden": False, "template_fader_db": -3.5, "recommended_fader_db": -3.5, "pre_insert_peak_db": -8.0, "pre_insert_rms_db": -22.0, "pre_fader_peak_db": -8.0, "pre_fader_rms_db": -22.0, "post_fader_peak_db": -11.5, "post_fader_rms_db": -25.5, "net_gain_delta_db": 0.0, "upstream_tracks": ["KIK"], "active_inserts": ["SSL 4K E"]},
            "cBAS": {"track_name": "cBAS", "track_type": "Aux", "classification": "Sustained", "staged": True, "is_overridden": False, "auto_fader_db": -4.5, "recommended_fader_db": -4.5, "slot_a_trim_plugin": "TrackControl", "recommended_trim_db": 4.5, "staging_strategy": "trim_and_fader", "pre_insert_peak_db": -14.5, "pre_insert_rms_db": -22.5, "pre_fader_peak_db": -10.0, "pre_fader_rms_db": -18.0, "post_fader_peak_db": -14.5, "post_fader_rms_db": -22.5, "net_gain_delta_db": 0.0, "upstream_tracks": ["EB"], "active_inserts": ["TrackControl", "SSL 4K E"]},
            "MIX 1": {"track_name": "MIX 1", "track_type": "Aux", "classification": "Transient", "is_terminal": True, "staged": True, "is_overridden": False, "auto_fader_db": -1.9, "recommended_fader_db": -1.9, "pre_insert_peak_db": -4.1, "pre_insert_rms_db": -19.5, "pre_fader_peak_db": -4.1, "pre_fader_rms_db": -19.5, "post_fader_peak_db": -6.0, "post_fader_rms_db": -21.4, "net_gain_delta_db": -1.9, "staging_strategy": "fader_only", "upstream_tracks": ["cKIK", "cBAS"], "active_inserts": ["SSL G-Master"]},
            "Master": {"track_name": "Master", "track_type": "Master", "classification": "Transient", "staged": False, "is_overridden": False, "template_fader_db": 0.0, "recommended_fader_db": 0.0, "pre_insert_peak_db": -4.0, "pre_insert_rms_db": -21.4, "pre_fader_peak_db": -4.0, "pre_fader_rms_db": -21.4, "post_fader_peak_db": 0.0, "post_fader_rms_db": -17.4, "net_gain_delta_db": 0.0, "upstream_tracks": ["MIX 1"], "active_inserts": []},
            "RYT-PA": {"track_name": "RYT-PA", "track_type": "Aux", "classification": "Silent", "staged": False, "is_overridden": False, "is_parallel_parked": True, "upstream_tracks": [], "active_inserts": []},
        },
    }


def _close_panel(panel: SignalFlowPanel, qapp) -> None:
    panel.close()
    panel.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def test_signal_flow_panel_states_and_table_formatting(qapp):
    from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

    panel = SignalFlowPanel()
    panel.resize(1100, 700)
    panel.show()
    try:
        row1_min_w = (
            panel.view_toggle.minimumSizeHint().width()
            + panel.refresh_btn.minimumSizeHint().width()
            + panel.reset_all_btn.minimumSizeHint().width()
            + 36
        )
        assert panel.controls_bar.minimumSizeHint().width() <= row1_min_w
        assert panel.controls_bar.minimumSizeHint().width() < row1_min_w + panel.active_only_cb.minimumSizeHint().width()

        panel.show_empty(assigned_count=0, folder_count=0)
        assert not panel.compute_empty_btn.isEnabled()
        panel.show_empty(assigned_count=3, folder_count=2, template_name="Mix.ptxt")
        assert panel.compute_empty_btn.isEnabled()

        cancelled: list[bool] = []
        panel.cancel_requested.connect(lambda: cancelled.append(True))
        panel.show_busy(5, 10, "Summing...")
        assert not panel.refresh_btn.isEnabled() and not panel.reset_all_btn.isEnabled()
        panel.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert cancelled == [True]

        panel.show_error("Template missing", "Cannot find Mix.ptxt")
        assert "Template missing" in panel.error_title.text()

        panel.show_graph(_sample_signal_flow_graph(), staging_enabled=True)
        assert not panel.reset_all_btn.isEnabled()
        # Healthy state hides the green banner and puts details in the compact right status pill + tooltip
        assert not panel.balance_banner.isVisible()
        assert panel.cycle_banner.isVisible() and panel.excluded_banner.isVisible()
        assert panel.status_pill.isVisible()
        assert "Balance verified" in panel.status_pill.text()
        assert "2 staged" in panel.status_pill.text()
        assert "Master 0.0 dBFS" in panel.status_pill.text()
        assert "active template inserts unsimulated" in panel.status_pill.toolTip()
        assert "cBAS (SSL 4K E)" in panel.status_pill.toolTip()
        assert "TrackControl" not in panel.status_pill.toolTip()
        assert "Atomic post-close .ptx write with rollback" in panel.status_pill.toolTip()
        # Path bar stays hidden until a row or graph node is clicked
        assert not panel.path_bar.isVisible()

        # Row 0 is the collapsible TIER 0 · AUDIO TRACKS toggle header; TIER 1 header stays non-selectable
        assert "TIER 0 \u00b7 AUDIO TRACKS" in panel.table.item(0, 0).text()
        tier1_row = next(
            r for r in range(panel.table.rowCount())
            if panel.table.item(r, 0) is not None and "TIER 1" in panel.table.item(r, 0).text()
        )
        assert not (panel.table.item(tier1_row, 0).flags() & Qt.ItemFlag.ItemIsSelectable)
        row_by_name = {
            panel.table.item(r, 0).text(): r
            for r in range(panel.table.rowCount())
            if panel.table.item(r, 0) is not None
        }
        assert "Kick" in row_by_name
        assert panel.table.item(row_by_name["cKIK"], 6).text() == "-3.5 dB (fixed)"
        assert "+4.5 dB (TC)" in panel.table.item(row_by_name["cBAS"], 4).text()
        assert panel.table.item(row_by_name["cBAS"], 8).text() == "0.0 \u2713"
        assert "Slot A TrackControl: +4.5 dB" in panel.table.item(row_by_name["cBAS"], 10).text()
        assert "RYT-PA" not in row_by_name
        # Clicking a row opens contextual Path bar; clicking x dismisses & clears selection
        panel.table.selectRow(row_by_name["cBAS"])
        assert panel.path_bar.isVisible() and "Traced path (cBAS):" in panel.path_bar.text()
        panel.path_bar.dismiss_btn.click()
        assert not panel.path_bar.isVisible() and panel._selected_node is None

        opt = QStyleOptionViewItem()
        opt.state |= QStyle.StateFlag.State_Selected
        panel.table.itemDelegate().initStyleOption(opt, panel.table.model().index(row_by_name["cBAS"], 4))
        assert opt.palette.color(opt.palette.ColorRole.Text).name().lower() == "#ffffff"
        assert opt.palette.color(opt.palette.ColorRole.HighlightedText).name().lower() == "#ffffff"
    finally:
        _close_panel(panel, qapp)


def test_signal_flow_panel_graph_view_narrow_layout_and_spinbox_wheel(qapp):
    panel = SignalFlowPanel()
    panel.resize(1100, 700)
    panel.show()
    try:
        panel.show_graph(_sample_signal_flow_graph(), staging_enabled=True)
        space_ovr = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        assert panel.view_toggle.table_btn.event(space_ovr) is True and space_ovr.isAccepted()
        panel.view_toggle.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
        assert panel.view_stack.currentIndex() == 1 and "cBAS" in panel.graph_view._card_items
        cbas_card = panel.graph_view._card_items["cBAS"]
        assert cbas_card.boundingRect().left() <= -3.5 and cbas_card.boundingRect().top() <= -3.5

        g_space = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        assert panel.graph_view.view.event(g_space) is True and g_space.isAccepted()
        panel.graph_view.select_node("MIX 1", emit=True)
        assert "MIX 1" in panel.path_bar.text()
        panel.graph_view.view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert panel._selected_node is None and not panel.path_bar.isVisible()
        panel.graph_view.zoom_in()
        assert panel.graph_view.view.zoom_percent() > 100
        panel.graph_view.zoom_reset()
        assert panel.graph_view.view.zoom_percent() == 100

        assert panel.graph_view.minimumSizeHint().width() <= 360 and panel.table.minimumSizeHint().width() <= 360
        narrow_w = max(360, panel.controls_bar.minimumSizeHint().width())
        assert panel.minimumSizeHint().width() <= narrow_w
        panel.resize(narrow_w, 640)
        qapp.processEvents()
        assert panel.width() == narrow_w
        panel.view_toggle.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
        assert panel.view_stack.currentIndex() == 0

        panel.active_only_cb.setChecked(False)
        visible_all = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount()) if panel.table.item(r, 0)]
        assert "RYT-PA" in visible_all

        spin = BusFaderSpinBox()
        assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus and spin.keyboardTracking() is False
        spin.setValue(-1.9)
        ev = QWheelEvent(
            QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, 120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        )
        spin.wheelEvent(ev)
        assert not ev.isAccepted() and spin.value() == pytest.approx(-1.9)
    finally:
        _close_panel(panel, qapp)


def test_signal_flow_panel_overrides_blocked_slot_a_and_staging_disabled(qapp):
    panel = SignalFlowPanel()
    panel.resize(1100, 700)
    panel.show()
    try:
        graph = _sample_signal_flow_graph()
        graph["nodes"]["MIX 1"]["is_overridden"] = True
        graph["nodes"]["MIX 1"]["recommended_fader_db"] = -1.0
        graph["balance_validation"]["status"] = "override_drift"
        graph["balance_validation"]["summary"] = "Balance shifted by override (MIX 1 +0.9 dB · spread 0.9 dB)"
        panel.show_graph(graph, staging_enabled=True)
        assert panel.reset_all_btn.isEnabled()
        assert panel._balance_btn is not None and panel._balance_btn.isVisible()
        mix_row = next(r for r in range(panel.table.rowCount()) if panel.table.item(r, 0) and panel.table.item(r, 0).text() == "MIX 1")
        override_cell = panel.table.cellWidget(mix_row, 6)
        assert override_cell is not None and override_cell.objectName() == "overrideCell"
        assert panel._spin_by_bus["MIX 1"].accessibleName() == "MIX 1 target fader (dB)"

        graph["nodes"]["MIX 1"]["slot_a_blocked_error"] = "Insert Slot A is occupied by non-trim plugin 'SSL G-Master'."
        graph["balance_validation"]["status"] = "blocked"
        graph["balance_validation"]["summary"] = "Slot A blocked on MIX 1 (1 bus)"
        panel.show_graph(graph, staging_enabled=True)
        blk_row = next(r for r in range(panel.table.rowCount()) if panel.table.item(r, 0) and panel.table.item(r, 0).text() == "MIX 1")
        assert panel.table.item(blk_row, 4).text() == "SLOT A BLOCKED"
        assert panel.table.item(blk_row, 8).text() == "BLOCKED"
        graph["nodes"]["MIX 1"].pop("slot_a_blocked_error")
        graph["balance_validation"]["status"] = "verified"

        panel.show_graph(graph, staging_enabled=False)
        assert panel.disabled_banner.isVisible() and not panel.reset_all_btn.isEnabled()
        assert "Staging off" in panel.status_pill.text()
        assert "Slot A Trim" not in panel.table.item(0, 0).text()
        row_by_name_off = {
            panel.table.item(r, 0).text(): r
            for r in range(panel.table.rowCount())
            if panel.table.item(r, 0) is not None
        }
        assert panel.table.item(row_by_name_off["Master"], 6).text() == "0.0 dB (fixed)"
        assert "(staging off)" in panel.table.item(row_by_name_off["KIK"], 6).text()
        assert "(staging off)" in panel.table.item(row_by_name_off["MIX 1"], 6).text()
        assert "Slot A TrackControl" not in panel.table.item(row_by_name_off["cBAS"], 10).text()
    finally:
        _close_panel(panel, qapp)


def _make_protools_daw_controller(qapp, tmp_path, monkeypatch):
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
    rf_id = ptx_ref.track_by_name("KIK").uuid_braced
    bf_id = ptx_ref.track_by_name("Sub").uuid_braced

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]
    pt_cfg["protools_gain_mode"] = "clip_gain_and_fader"
    monkeypatch.setattr(ProToolsDawProcessor, "resolve_template_ptxt_path", lambda _self: ptxt)

    sr = 48000
    wav = tmp_path / "Kick.wav"
    sf.write(wav, _sustained_tone(sr, 0.25, 0.1), sr, subtype="PCM_24")
    tc = TrackContext("Kick.wav", str(wav), None, sr, 1, sr // 4, "24", "PCM_24", 0.25)
    tc.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 6.0, "Transient", "Peak", {"fader_offset": -6.0})
    state.session = SessionContext(
        tracks=[tc], output_tracks=[tc], config={"_use_processed": False}, project_name="Song",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()
    pt = ctrl.signal_flow_ctrl.active_protools_processor()
    assert pt is not None
    state.session.daw_state[pt.id] = {
        "folders": [
            {"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0},
            {"id": bf_id, "name": "Sub", "folder_type": "basic", "parent_id": rf_id, "index": 1},
        ],
        "assignments": {"Kick.wav": rf_id},
    }
    ctrl.page.resize(1200, 700)
    ctrl.page.right_stack.setCurrentIndex(1)
    ctrl.page.show()
    ctrl.sync_protools_ui_mode()
    qapp.processEvents()
    return ctrl, state, pt_cfg, pt


def test_daw_controller_protools_tabs_and_enriched_folder_tree(qapp, tmp_path, monkeypatch):
    ctrl, _state, pt_cfg, _pt = _make_protools_daw_controller(qapp, tmp_path, monkeypatch)
    try:
        assert ctrl.page.right_tabs.documentMode() is True
        assert ctrl.page.right_tabs.tabBar().width() == ctrl.page.right_tabs.width()
        assert ctrl.page.right_tabs.isTabEnabled(1) is True
        assert ctrl.page.right_tabs.tabText(0) == "Routing && Folders"
        assert ctrl.page.signal_flow_panel.back_routing_btn.text() == "Back to Routing && Folders"
        ctrl.populate_folder_tree()

        assert ctrl.page.folder_tree.columnCount() == 4
        kik_item = ctrl.page.folder_tree.topLevelItem(0)
        assert kik_item.text(1) == "Bus: KIK" and "KIK-VCA" in kik_item.text(2)

        pt_cfg["protools_auto_route_folders"] = False
        pt_cfg["protools_auto_group_folders"] = False
        ctrl.populate_folder_tree()
        kik_off = ctrl.page.folder_tree.topLevelItem(0)
        assert kik_off.text(2) == "Auto-grouping off"
        child_off = next(kik_off.child(i) for i in range(kik_off.childCount()) if kik_off.child(i).text(0) == "Kick.wav")
        assert "(auto-route off)" in child_off.text(3)
    finally:
        ctrl.page.close()
        ctrl.dispose()


def test_daw_controller_signal_flow_tab_chrome_footer_rollback_and_mode_switch(qapp, tmp_path, monkeypatch):
    ctrl, state, pt_cfg, pt = _make_protools_daw_controller(qapp, tmp_path, monkeypatch)
    try:
        bar = ctrl.page.right_tabs.tabBar()
        assert isinstance(bar, MarkerTabBar)
        ctrl.signal_flow_ctrl._update_tab_chrome(
            {"recommended_bus_faders": {"KIK": -1.1}, "recommended_slot_a_trims": {"cKIK": 4.5}},
            {"KIK": -2.0},
        )
        assert bar.is_marked(1) is True
        assert ctrl.page.right_tabs.tabText(1) == "Signal Flow"

        # TIER 0 · AUDIO TRACKS header inside SignalFlowPanel carries the leaf-balance summary (left footer removed)
        assert not hasattr(ctrl.page, "setup_footer_label")
        panel = ctrl.page.signal_flow_panel
        sf_sample = {
            "topological_order": ["Kick"],
            "balance_validation": {"status": "converged_shifted", "leaf_fader_shift_db": -3.5, "summary": "ok"},
            "nodes": {
                "Kick": {
                    "track_name": "Kick", "track_type": "Audio", "classification": "Peak", "governing": "Peak",
                    "baked_gain_db": 0.0, "clip_gain_db": -8.0, "recommended_fader_db": 4.5,
                    "pre_insert_peak_db": 2.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -1.5,
                    "net_gain_delta_db": -3.5,
                },
            },
        }
        panel.set_daw_context("protools", gain_mode="clip_gain_and_fader")
        panel.show_graph(sf_sample, staging_enabled=True)
        assert "headroom shift" in panel.table.item(0, 0).text()
        panel.set_daw_context("protools", gain_mode="clip_gain_unity")
        panel.show_graph(sf_sample, staging_enabled=True)
        assert "0 dB Faders" in panel.table.item(0, 0).text() and "unity faders" in panel.table.item(0, 0).text()

        ctrl.signal_flow_ctrl._update_tab_chrome(
            {"recommended_bus_faders": {"KIK": -1.1}, "recommended_slot_a_trims": {"cKIK": 4.5}},
            {"KIK": -2.0},
            staging_enabled=False,
        )
        assert bar.is_marked(1) is False and ctrl.page.right_tabs.tabText(1) == "Signal Flow"

        ctrl.page.right_tabs.setCurrentIndex(1)
        err_res = [DawCommandResult(DawCommand("reopen_session", "Song", {}), False, error="Reopen failed; rolled back")]
        ctrl._sync_transfer_signal_flow_and_rollback(
            SimpleNamespace(_processor=pt, _session=state.session, _origin_session=state.session), err_res,
        )
        assert not ctrl.page.rollback_banner.isHidden()

        ctrl.page.set_protools_mode(False)
        assert ctrl.page.right_tabs.tabBar().isHidden() and ctrl.page.right_tabs.isTabEnabled(1) is False
        assert ctrl.page.right_tabs.currentIndex() == 0 and ctrl.page.ptx_summary_bar.isHidden()
        assert ctrl.page.rollback_banner.isHidden() and "border-top: none" in ctrl.page.right_tabs.styleSheet()
        assert ctrl.page._routing_tab_layout.contentsMargins().top() == 0 and ctrl.page.folder_tree.columnCount() == 1
    finally:
        ctrl.page.close()
        ctrl.dispose()


def test_setup_table_clip_gain_baked_display_and_gain_modes(qapp, tmp_path):
    sr = 48000
    raw_wav = tmp_path / "Kick.wav"
    proc_wav = tmp_path / "Kick_proc.wav"
    sf.write(raw_wav, _sustained_tone(sr, 0.2, 0.1), sr, subtype="PCM_24")
    sf.write(proc_wav, _sustained_tone(sr, 0.2, 0.2), sr, subtype="PCM_24")

    tc = TrackContext("Kick.wav", str(raw_wav), None, sr, 1, int(sr * 0.2), "24", "PCM_24", 0.2)
    tc.processed_filepath = str(proc_wav)
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", 6.0, "Transient", "Peak", {"fader_offset": -6.0},
    )

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    state.active_daw_processor = ProToolsDawProcessor()
    state.session = SessionContext(
        tracks=[tc], output_tracks=[tc], config={"_use_processed": False}, project_name="Song",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )

    page = SessionAssemblyPage()
    tbl_ctrl = TrackTableController(state, _make_shell(qapp), track_table=page.setup_table, setup_table=page.setup_table)

    # Left Setup Table is pure 6-column assignment sources (preserving File & [R] contract, zero gain columns)
    tbl_ctrl.populate_setup_table()
    assert page.setup_table.columnCount() == 6
    assert page.setup_table.item(0, 0).text() == "Kick"
    assert page.setup_table.item(0, 2).text() == "Kick.wav"

    # All track gain display modes (raw, Off, legacy baked, Unity, headroom shift) live in Signal Flow TIER 0
    sf_panel = page.signal_flow_panel
    base_graph = {
        "topological_order": ["Kick"],
        "balance_validation": {"status": "verified", "leaf_fader_shift_db": 0.0, "summary": "ok"},
        "nodes": {
            "Kick": {
                "track_name": "Kick", "track_type": "Audio", "classification": "Peak", "governing": "Peak",
                "clip_gain_db": 6.0, "baked_gain_db": 0.0, "recommended_fader_db": -6.0,
                "pre_insert_peak_db": -12.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -12.0,
                "net_gain_delta_db": 0.0,
            },
        },
    }
    sf_panel.set_daw_context("protools", gain_mode="clip_gain_and_fader")
    sf_panel.show_graph(base_graph, staging_enabled=True)
    assert sf_panel.table.item(1, 4).text() == "+6.0 dB (CG)"
    assert sf_panel.table.item(1, 6).text() == "-6.0 dB (fixed)"

    off_graph = {
        **base_graph,
        "preview_context": {"gain_staging_mode": "off"},
        "nodes": {"Kick": {**base_graph["nodes"]["Kick"], "clip_gain_db": 0.0, "recommended_fader_db": 0.0, "net_gain_delta_db": 0.0}},
    }
    sf_panel.show_graph(off_graph, staging_enabled=True)
    assert sf_panel.table.item(1, 2).text() == "\u2014"
    assert sf_panel.table.item(1, 4).text() == "0.0 dB"
    assert sf_panel.table.item(1, 6).text() == "0.0 dB (fixed)"

    baked_graph = {
        **base_graph,
        "nodes": {"Kick": {**base_graph["nodes"]["Kick"], "clip_gain_db": 0.0, "baked_gain_db": 6.0, "pre_insert_peak_db": -6.0, "recommended_fader_db": -6.0}},
    }
    sf_panel.show_graph(baked_graph, staging_enabled=True)
    assert sf_panel.table.item(1, 4).text() == "0.0 dB (baked)"
    assert sf_panel.table.item(1, 6).text() == "-6.0 dB (fixed)"

    shifted_graph = {
        **base_graph,
        "balance_validation": {"status": "converged_shifted", "leaf_fader_shift_db": -3.5, "summary": "ok"},
        "nodes": {"Kick": {**base_graph["nodes"]["Kick"], "recommended_fader_db": -9.5, "net_gain_delta_db": -3.5}},
    }
    sf_panel.show_graph(shifted_graph, staging_enabled=True)
    assert sf_panel.table.item(1, 6).text() == "-9.5 dB (fixed)"
    assert "headroom shift" in sf_panel.table.item(1, 6).toolTip()


def test_signal_flow_controller_async_compute_cancel_overrides_and_stale(qapp, tmp_path, monkeypatch):
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
    rf_id = ptx_ref.track_by_name("KIK").uuid_braced

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_templates"] = [
        {"group": "Templates", "name": "Mix"},
        {"group": "Templates", "name": "AltMix"},
    ]
    pt_cfg["protools_gain_mode"] = "clip_gain_and_fader"
    pt_cfg["protools_stage_bus_faders"] = True
    monkeypatch.setattr(ProToolsDawProcessor, "resolve_template_ptxt_path", lambda _self: ptxt)

    sr = 48000
    wav1, wav2 = tmp_path / "Kick1.wav", tmp_path / "Kick2.wav"
    sig = _sustained_tone(sr, 0.25, 0.35)
    sf.write(wav1, sig, sr, subtype="PCM_24")
    sf.write(wav2, sig, sr, subtype="PCM_24")
    tc1 = TrackContext("Kick1.wav", str(wav1), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
    tc2 = TrackContext("Kick2.wav", str(wav2), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
    for tc in (tc1, tc2):
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", 0.0, "Transient", "Peak", {"fader_offset": 0.0},
        )
    state.session = SessionContext(
        tracks=[tc1, tc2], output_tracks=[tc1, tc2], config={"_use_processed": False}, project_name="Song",
        transfer_manifest=[
            TransferEntry("Kick1.wav", "Kick1.wav", "Kick1"),
            TransferEntry("Kick2.wav", "Kick2.wav", "Kick2"),
        ],
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()
    pt = ctrl.signal_flow_ctrl.active_protools_processor()
    assert pt is not None
    state.session.daw_state[pt.id] = {
        "folders": [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
        "assignments": {"Kick1.wav": rf_id, "Kick2.wav": rf_id},
    }
    ctrl.sync_protools_ui_mode()

    # Start preview and immediately cancel -> exits busy stack cleanly, does not stay stuck
    ctrl.signal_flow_ctrl.compute_preview()
    ctrl.signal_flow_ctrl.cancel_preview(wait=True, restore_ui=True, user_initiated=True)
    assert ctrl.page.signal_flow_panel.stack.currentIndex() != 1
    assert ctrl.page.signal_flow_panel.refresh_btn.isEnabled()

    # Full compute populates table and persists graph
    ctrl.signal_flow_ctrl.compute_preview()
    _pump_until_idle(qapp, ctrl)
    dp_state = state.session.daw_state[pt.id]
    assert "signal_flow" in dp_state
    assert ctrl.page.signal_flow_panel.table.rowCount() >= 2
    auto_kik = float(dp_state["signal_flow"]["nodes"]["KIK"]["auto_fader_db"])

    # Manual override uses debounced silent refresh (never flips stack to busy) and sets MarkerTabBar dot
    ctrl.signal_flow_ctrl.set_bus_override("KIK", -4.5)
    assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
    _pump_until_idle(qapp, ctrl)
    assert dp_state["bus_fader_overrides"]["KIK"] == pytest.approx(-4.5)
    bar = ctrl.page.right_tabs.tabBar()
    assert isinstance(bar, MarkerTabBar)
    assert bar.is_marked(1) is True

    # Returning override to auto_fader_db clears ghost override & unmarks tab dot
    ctrl.signal_flow_ctrl.set_bus_override("KIK", auto_kik)
    _pump_until_idle(qapp, ctrl)
    assert not dp_state.get("bus_fader_overrides")
    assert bar.is_marked(1) is False

    # Re-apply override, manual Refresh runs in-place on visible graph; mark_stale mid-refresh restores stale banner
    ctrl.signal_flow_ctrl.set_bus_override("KIK", -5.0)
    _pump_until_idle(qapp, ctrl)
    assert bar.is_marked(1) is True
    ctrl.signal_flow_ctrl.compute_preview()
    assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
    assert ctrl.page.signal_flow_panel.is_updating() is True
    assert not ctrl.page.signal_flow_panel.cancel_inline_btn.isHidden()
    ctrl.signal_flow_ctrl.mark_stale()
    assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
    assert ctrl.page.signal_flow_panel.is_updating() is False
    assert ctrl.page.signal_flow_panel.refresh_btn.isEnabled()
    assert not ctrl.page.signal_flow_panel.stale_banner.isHidden()

    # _snapshot_session_for_preview preserves session.tracks metadata when output_tracks are distinct objects
    from sessionprepgui.daw.signal_flow_controller import _snapshot_session_for_preview
    snap = _snapshot_session_for_preview(state.session, state.flat_config())
    assert len(snap.tracks) == len(state.session.tracks)
    assert snap.tracks[0] is not state.session.tracks[0]
    assert snap.tracks[0].processor_results.keys() == state.session.tracks[0].processor_results.keys()

    # Resetting overrides while already stale clears overrides without silently auto-recomputing; Refresh clears stale
    ctrl.signal_flow_ctrl.reset_all_overrides()
    assert not dp_state.get("bus_fader_overrides")
    assert ctrl.signal_flow_ctrl.is_running() is False
    assert bar.is_marked(1) is True
    ctrl.signal_flow_ctrl.compute_preview()
    _pump_until_idle(qapp, ctrl)
    assert bar.is_marked(1) is False

    # Switching to second template cancels any running preview & isolates daw_state
    ctrl.signal_flow_ctrl.compute_preview()
    ctrl.page.daw_combo.setCurrentIndex(1)
    _pump_until_idle(qapp, ctrl)
    alt_pt = ctrl.signal_flow_ctrl.active_protools_processor()
    assert alt_pt is not None and alt_pt.id != pt.id
    assert "signal_flow" not in state.session.daw_state.get(alt_pt.id, {})
    ctrl.dispose()


def test_signal_flow_cross_daw_staleness_and_gain_staging_mode_mismatch_guard(qapp, tmp_path, monkeypatch):
    """Switching Gain Staging mode marks inactive DAWs stale and guards against stale Unity-vs-Preserve graphs."""
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, GAIN_STAGING_UNITY

    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
    rf_id = ptx_ref.track_by_name("KIK").uuid_braced

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_templates"] = [
        {"group": "Templates", "name": "MixA"},
        {"group": "Templates", "name": "MixB"},
    ]
    pt_cfg["protools_stage_bus_faders"] = True
    monkeypatch.setattr(ProToolsDawProcessor, "resolve_template_ptxt_path", lambda _self: ptxt)

    sr = 48000
    wav1 = tmp_path / "Kick1.wav"
    sig = _sustained_tone(sr, 0.25, 0.35)
    sf.write(wav1, sig, sr, subtype="PCM_24")
    tc1 = TrackContext("Kick1.wav", str(wav1), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
    tc1.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", -3.0, "Transient", "Peak", {"gain_db": -3.0, "fader_offset": -6.0},
    )
    state.gain_staging_mode = GAIN_STAGING_UNITY
    state.session = SessionContext(
        tracks=[tc1], output_tracks=[tc1], config={"_use_processed": False}, project_name="Song",
        transfer_manifest=[TransferEntry("Kick1.wav", "Kick1.wav", "Kick1")],
        gain_staging_mode=GAIN_STAGING_UNITY,
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()
    pt_a = ctrl.signal_flow_ctrl.active_protools_processor()
    assert pt_a is not None
    state.session.daw_state[pt_a.id] = {
        "folders": [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
        "assignments": {"Kick1.wav": rf_id},
    }
    ctrl.sync_protools_ui_mode()
    ctrl.signal_flow_ctrl.compute_preview()
    _pump_until_idle(qapp, ctrl)
    sf_a = state.session.daw_state[pt_a.id]["signal_flow"]
    assert sf_a["preview_context"]["gain_staging_mode"] == GAIN_STAGING_UNITY
    assert ctrl.page.signal_flow_panel.stale_banner.isHidden()

    # Switch to second DAW target, then change session Gain Staging mode from Unity -> Preserve Mix
    ctrl.page.daw_combo.setCurrentIndex(1)
    state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
    ctrl.on_balance_mode_changed()

    # Switch back to MixA: stale banner MUST appear cleanly (left footer removed permanently)
    ctrl.page.daw_combo.setCurrentIndex(0)
    assert not ctrl.page.signal_flow_panel.stale_banner.isHidden()
    assert ctrl.signal_flow_ctrl.is_active_graph_mode_mismatched() is True
    assert "gain staging mode changed" in ctrl.page.signal_flow_panel._stale_lbl.text().lower()
    assert not hasattr(ctrl.page, "setup_footer_label")

    # Even if _stale_ids is cleared (simulating .spsession reload of a legacy Unity graph without preview_context)
    sf_a.pop("preview_context", None)
    ctrl.signal_flow_ctrl._stale_ids.clear()
    ctrl.signal_flow_ctrl.sync_from_session()
    assert not ctrl.page.signal_flow_panel.stale_banner.isHidden()
    assert ctrl.signal_flow_ctrl.is_active_graph_mode_mismatched() is True
    ctrl.dispose()


def test_fetch_always_evicts_audit_cache_and_drops_stale_signal_flow(qapp, tmp_path, monkeypatch):
    """Explicit Fetch evicts template audit cache, forces ignore_cache=True, and clears old signal_flow."""
    from sessionpreplib.daw_processors.template_audit_cache import (
        file_stat_signature,
        get_cached_template_snapshot,
        store_cached_template_snapshot,
    )

    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
    rf_id = ptx_ref.track_by_name("KIK").uuid_braced

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix", "ptxt_path": str(ptxt)}]

    state.session = SessionContext(
        tracks=[], output_tracks=[], config={}, project_name="Song", transfer_manifest=[],
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()
    pt = ctrl.signal_flow_ctrl.active_protools_processor()
    assert pt is not None

    state.session.daw_state[pt.id] = {
        "folders": [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
        "assignments": {},
        "signal_flow": {"nodes": [], "preview_context": {"gain_staging_mode": "unity"}},
    }
    sig = file_stat_signature(ptxt)
    assert sig is not None
    store_cached_template_snapshot("protools_topology", sig, {"sentinel": True})
    assert get_cached_template_snapshot("protools_topology", sig) is not None

    observed_ignore_cache: list[bool] = []
    orig_start_fetch = ctrl._start_fetch

    def _spy_start_fetch(ignore_cache: bool = True) -> None:
        observed_ignore_cache.append(ignore_cache)
        orig_start_fetch(ignore_cache=ignore_cache)

    monkeypatch.setattr(ctrl, "_start_fetch", _spy_start_fetch)

    ctrl.fetch(ignore_cache=False)
    assert observed_ignore_cache == [True]
    assert get_cached_template_snapshot("protools_topology", sig) is None

    deadline = time.monotonic() + 10.0
    while ctrl.daw_operation_running() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()

    assert "signal_flow" not in state.session.daw_state[pt.id]
    ctrl.dispose()


def test_signal_flow_mode_mismatch_legacy_summaries_and_leaf_shift_guard():
    """Legacy shared summaries (blocked/caveat/override/error/unity-off) never false-flag; gain_mode mismatch zeroes leaf shift."""
    from sessionprepgui.daw.capabilities import signal_flow_mode_mismatch_reason

    # Shared status summaries in legacy .spsession files (without preview_context) must NOT false-flag under unity
    for summary in (
        "Slot 1 blocked on MIX 1: unrelated plugin",
        "Balance shifted by override on KIK",
        "Main balance verified; pre-fader send(s) shifted on FX",
        "Non-finite audio quarantined on Kick.wav",
    ):
        legacy = {"balance_validation": {"summary": summary}}
        assert signal_flow_mode_mismatch_reason(legacy, gain_staging_mode="unity") is None
        assert signal_flow_mode_mismatch_reason(legacy, gain_staging_mode="preserve_mix") is None

    # Unity + stage_bus_faders=False emits "Gain staging off (0 busses staged)" — must NOT false-flag!
    gs_off_legacy = {"balance_validation": {"summary": "Gain staging off (0 busses staged)"}}
    assert signal_flow_mode_mismatch_reason(gs_off_legacy, gain_staging_mode="unity", stage_bus_faders=False) is None
    assert signal_flow_mode_mismatch_reason(gs_off_legacy, gain_staging_mode="off", stage_bus_faders=True) is None
    assert signal_flow_mode_mismatch_reason(gs_off_legacy, gain_staging_mode="unity", stage_bus_faders=True) == "gain_staging_mode"
    assert signal_flow_mode_mismatch_reason(gs_off_legacy, gain_staging_mode="preserve_mix", stage_bus_faders=False) == "gain_staging_mode"

    # Unambiguous preserve_mix and unity legacy summaries DO detect cross-mode mismatch
    assert signal_flow_mode_mismatch_reason(
        {"balance_validation": {"summary": "Unity-fader staging: 3 staged"}}, gain_staging_mode="preserve_mix",
    ) == "gain_staging_mode"
    assert signal_flow_mode_mismatch_reason(
        {"balance_validation": {"summary": "File-level balance verified (±0.1 dB)"}}, gain_staging_mode="unity",
    ) == "gain_staging_mode"

    # Track Gain Method (gain_mode) mismatch is detected directly by signal_flow_mode_mismatch_reason
    sf_clip = {
        "leaf_fader_shift_db": -4.5,
        "preview_context": {"gain_staging_mode": "preserve_mix", "gain_mode": "clip_gain_and_fader"},
    }
    assert signal_flow_mode_mismatch_reason(
        sf_clip, gain_staging_mode="preserve_mix", gain_mode="clip_gain_and_fader", stage_bus_faders=True,
    ) is None
    assert signal_flow_mode_mismatch_reason(
        sf_clip, gain_staging_mode="preserve_mix", gain_mode="trim_and_fader", stage_bus_faders=True,
    ) == "gain_mode"


def test_authoritative_graph_keeps_launch_context_and_null_tpl_path_preserves_other_caches(qapp, tmp_path):
    """apply_authoritative_graph preserves launch preview_context staleness; null tpl_path does not wipe other DAW caches."""
    from sessionprepgui.daw.controller import SessionAssemblyController
    from sessionpreplib.daw_processors.template_audit_cache import (
        file_stat_signature,
        get_cached_template_snapshot,
        store_cached_template_snapshot,
    )
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, GAIN_STAGING_UNITY

    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    other_tpl = tmp_path / "Other.cpr"
    other_tpl.write_bytes(b"cubase-stub")
    other_sig = file_stat_signature(other_tpl)
    assert other_sig is not None
    store_cached_template_snapshot("cubase", other_sig, {"sentinel": "cubase"})

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix", "ptxt_path": str(ptxt)}]
    state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
    state.session = SessionContext(
        tracks=[], output_tracks=[], config={}, project_name="Song",
        transfer_manifest=[], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()
    pt = ctrl.signal_flow_ctrl.active_protools_processor()
    assert pt is not None

    # Applying an authoritative graph whose launch context was Unity while UI switched to Preserve Mix flags stale
    launch_ctx = {**ctrl.signal_flow_ctrl.current_preview_context(), "gain_staging_mode": GAIN_STAGING_UNITY}
    sf = {"nodes": {}, "leaf_fader_shift_db": -3.0, "balance_validation": {"status": "verified", "summary": "ok"}}
    state.session.daw_state[pt.id] = {"folders": [], "assignments": {}, "signal_flow": sf}
    ctrl.signal_flow_ctrl.apply_authoritative_graph(sf, preview_context=launch_ctx)
    assert sf["preview_context"]["gain_staging_mode"] == GAIN_STAGING_UNITY
    assert not ctrl.page.signal_flow_panel.stale_banner.isHidden()
    assert "gain staging mode changed" in ctrl.page.signal_flow_panel._stale_lbl.text().lower()
    assert not hasattr(ctrl.page, "setup_footer_label")

    # Switching Track Gain Method mismatch copy
    method_ctx = {**ctrl.signal_flow_ctrl.current_preview_context(), "gain_mode": "trim_and_fader"}
    ctrl.signal_flow_ctrl.apply_authoritative_graph(sf, preview_context=method_ctx)
    assert "track gain method changed" in ctrl.page.signal_flow_panel._stale_lbl.text().lower()

    # Invalidation when active processor resolves no local template path must NOT evict unrelated DAW caches
    pt._is_blank_project = True
    ctrl._invalidate_active_template_cache()
    assert get_cached_template_snapshot("cubase", other_sig) == {"sentinel": "cubase"}
    ctrl.dispose()


def test_plain_fetch_qaction_and_seven_daw_blank_project_disabled_parity(qapp, tmp_path):
    """Phase 3 Fetch is a plain QAction (no split menu) and disables uniformly across all 7 Blank Project targets."""
    from PySide6.QtGui import QAction
    from sessionprepgui.daw.page import FETCH_ACTION_TOOLTIP, FETCH_BLANK_MODE_TOOLTIP

    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    state = WorkspaceState()
    state.config = build_defaults()
    daws_cfg = state.config["config_presets"]["Default"]["daw_processors"]
    daws_cfg["protools"]["protools_enabled"] = True
    daws_cfg["protools"]["protools_templates"] = [{"group": "Templates", "name": "Mix", "ptxt_path": str(ptxt)}]
    for key, blank_flag in (
        ("protools", "protools_enable_blank_project"),
        ("dawproject", "dawproject_enable_blank_project"),
        ("reaper", "reaper_enable_blank_project"),
        ("logic", "logic_enable_blank_project"),
        ("studiopro", "studiopro_enable_blank_project"),
        ("cubase", "cubase_enable_blank_project"),
        ("ardour", "ardour_enable_blank_project"),
    ):
        daws_cfg[key][f"{key}_enabled"] = True
        daws_cfg[key][blank_flag] = True

    state.session = SessionContext(
        tracks=[], output_tracks=[], config={}, project_name="Song", transfer_manifest=[],
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()

    page = ctrl.page
    assert isinstance(page.fetch_action, QAction)
    assert page.fetch_action.text() == "Fetch"
    assert not hasattr(page, "fetch_menu_button")
    assert not hasattr(page, "fetch_cached_action")
    assert not hasattr(page, "fetch_ignore_cache_action")

    # Template target: plain Fetch enabled with template reload tooltip
    assert page.fetch_action.isEnabled() is True
    assert page.fetch_action.toolTip() == FETCH_ACTION_TOOLTIP

    # Every one of the 6 Blank Project targets (including REAPER) disables Fetch with Blank tooltip
    blank_seen: set[str] = set()
    for idx in range(page.daw_combo.count()):
        page.daw_combo.setCurrentIndex(idx)
        dp = state.active_daw_processor
        if dp is not None and getattr(dp, "is_blank_project", False):
            blank_seen.add(dp.id)
            assert page.fetch_action.isEnabled() is False, f"{dp.id} should disable Fetch"
            assert page.fetch_action.toolTip() == FETCH_BLANK_MODE_TOOLTIP
    assert blank_seen == {
        "protools_blank", "dawproject_blank", "reaper_blank",
        "logic_blank", "studiopro_blank", "cubase_blank", "ardour_blank",
    }
    ctrl.dispose()


def test_reaper_blank_auto_folders_preserve_signal_flow_and_missing_template_keeps_fetch_enabled(qapp, tmp_path):
    """REAPER Blank auto-folders preserve assignments/order/signal_flow across tab entry; missing template keeps Fetch enabled."""
    from sessionprepgui.daw.page import FETCH_ACTION_TOOLTIP

    missing_ptxt = tmp_path / "Missing.ptxt"
    wav = tmp_path / "Kick.wav"
    sf.write(wav, _sustained_tone(48000, 0.1, 0.25), 48000, subtype="PCM_24")
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1, group="Kick")

    state = WorkspaceState()
    state.config = build_defaults()
    daws_cfg = state.config["config_presets"]["Default"]["daw_processors"]
    daws_cfg["protools"]["protools_enabled"] = True
    daws_cfg["protools"]["protools_templates"] = [{"group": "Templates", "name": "Missing", "ptxt_path": str(missing_ptxt)}]
    daws_cfg["reaper"]["reaper_enabled"] = True
    daws_cfg["reaper"]["reaper_enable_blank_project"] = True

    state.session = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="Song",
        transfer_manifest=[TransferEntry("e_kick", "Kick.wav", "Kick", group="Kick")],
    )
    ctrl = SessionAssemblyController(
        state, _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    ctrl.configure_daw_processors()
    ctrl.populate_daw_combo()

    # Missing template target disables Create but keeps Fetch enabled for disk retry
    pt_idx = next(
        i for i in range(ctrl.page.daw_combo.count())
        if state.daw_processors[ctrl.page.daw_combo.itemData(i)].id == "protools_0"
    )
    ctrl.page.daw_combo.setCurrentIndex(pt_idx)
    state.session.daw_state["protools_0"] = {"folders": [{"id": "f1", "name": "KIK"}], "assignments": {"e_kick": "f1"}}
    ctrl.update_lifecycle_buttons()
    assert ctrl.page.fetch_action.isEnabled() is True
    assert ctrl.page.fetch_action.toolTip() == FETCH_ACTION_TOOLTIP
    assert ctrl.page.transfer_action.isEnabled() is False

    # REAPER Blank Project auto-populates folders on selection/on_phase_entered and preserves assignments, order & signal_flow
    rp_idx = next(
        i for i in range(ctrl.page.daw_combo.count())
        if state.daw_processors[ctrl.page.daw_combo.itemData(i)].id == "reaper_blank"
    )
    ctrl.page.daw_combo.setCurrentIndex(rp_idx)
    rp_state = state.session.daw_state["reaper_blank"]
    assert any(f["name"] == "Kick" for f in rp_state["folders"])
    kick_fid = next(f["id"] for f in rp_state["folders"] if f["name"] == "Kick")
    rp_state["assignments"] = {"e_kick": kick_fid}
    rp_state["track_order"] = {kick_fid: ["e_kick"]}
    sentinel_sf = {"nodes": {}, "preview_context": ctrl.signal_flow_ctrl.current_preview_context()}
    rp_state["signal_flow"] = sentinel_sf

    ctrl.on_phase_entered()
    after = state.session.daw_state["reaper_blank"]
    assert after["assignments"] == {"e_kick": kick_fid}
    assert after["track_order"] == {kick_fid: ["e_kick"]}
    assert after.get("signal_flow") is sentinel_sf
    ctrl.dispose()


def test_signal_flow_fader_spinboxes_are_unclipped_centered_and_chevron_aligned(qapp):
    """BusFaderSpinBox fits unclipped inside dark-themed table cells and spin-up/down SVGs align."""
    import re
    from sessionprepgui.icons import icon_path
    from sessionprepgui.theme import apply_dark_theme

    # 1. spin-up and spin-down SVGs share exact horizontal & vertical center in their 16x16 viewBox
    up_svg = icon_path("spin-up").read_text(encoding="utf-8")
    dn_svg = icon_path("spin-down").read_text(encoding="utf-8")
    up_m = re.search(r'd="M([\d.]+)\s+([\d.]+)L([\d.]+)\s+([\d.]+)L([\d.]+)\s+([\d.]+)"', up_svg)
    dn_m = re.search(r'd="M([\d.]+)\s+([\d.]+)L([\d.]+)\s+([\d.]+)L([\d.]+)\s+([\d.]+)"', dn_svg)
    assert up_m is not None and dn_m is not None
    up_pts = [float(v) for v in up_m.groups()]
    dn_pts = [float(v) for v in dn_m.groups()]
    assert (up_pts[0], up_pts[2], up_pts[4]) == (dn_pts[0], dn_pts[2], dn_pts[4]) == (4.0, 8.0, 12.0)
    assert (up_pts[1] + up_pts[3]) / 2.0 == (dn_pts[1] + dn_pts[3]) / 2.0 == 8.0

    # 2. Dark-themed SignalFlowPanel renders normal + overridden BusFaderSpinBox rows without vertical clipping
    panel = SignalFlowPanel()
    apply_dark_theme(panel)
    panel.resize(1100, 500)
    graph = {
        "target_peak_db": -6.0, "target_rms_db": -18.0, "pan_law_db": -3.0, "dbfs_convention": "standard",
        "topological_order": ["Kick", "cKIK", "cBAS", "Master"],
        "edges": [
            {"source": "Kick", "target": "cKIK", "bus_name": "cKIK", "kind": "main"},
            {"source": "cKIK", "target": "Master", "bus_name": "Out 1-2", "kind": "main"},
            {"source": "cBAS", "target": "Master", "bus_name": "Out 1-2", "kind": "main"},
        ],
        "recommended_bus_faders": {"cKIK": 0.0, "cBAS": -1.8},
        "recommended_slot_a_trims": {"cKIK": 0.0, "cBAS": 1.8},
        "nodes": {
            "Kick": {"track_name": "Kick", "track_type": "Audio", "classification": "Transient", "clip_gain_db": -3.0, "recommended_fader_db": 0.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": -3.0},
            "cKIK": {"track_name": "cKIK", "track_type": "Aux", "classification": "Transient", "staged": True, "is_overridden": False, "auto_fader_db": 0.0, "recommended_fader_db": 0.0, "slot_a_trim_plugin": "TrackControl", "recommended_trim_db": 0.0, "staging_strategy": "trim_and_fader", "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": 0.0},
            "cBAS": {"track_name": "cBAS", "track_type": "Aux", "classification": "Sustained", "staged": True, "is_overridden": True, "auto_fader_db": -3.0, "recommended_fader_db": -1.8, "slot_a_trim_plugin": "TrackControl", "recommended_trim_db": 3.0, "staging_strategy": "trim_and_fader", "pre_fader_peak_db": -6.0, "post_fader_peak_db": -7.8, "net_gain_delta_db": 1.2},
            "Master": {"track_name": "Master", "track_type": "Master", "classification": "Transient", "staged": False, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0, "net_gain_delta_db": 0.0},
        },
    }
    panel.show_graph(graph, staging_enabled=True)
    panel.show()
    qapp.processEvents()
    try:
        for bus_name in ("cKIK", "cBAS"):
            spin = panel._spin_by_bus[bus_name]
            cell = spin.parentWidget()
            assert cell is not None
            expected_h = max(22, spin.sizeHint().height())
            assert spin.height() == expected_h
            assert spin.y() >= 0
            assert spin.y() + spin.height() <= cell.height()
            bottom_gap = cell.height() - (spin.y() + spin.height())
            assert abs(spin.y() - bottom_gap) <= 1

            # Focusing must not change height or cause vertical clipping
            spin.setFocus()
            qapp.processEvents()
            assert spin.height() == expected_h
            assert spin.y() + spin.height() <= cell.height()

        # Overridden row fills full cell gutter with override tint; non-overridden row stays untinted
        ovr_item = panel.table.item(panel._row_by_node["cBAS"], 6)
        assert ovr_item is not None and ovr_item.background().color().name() == "#4a3b1f"
        assert panel.table.item(panel._row_by_node["cKIK"], 6) is None
    finally:
        panel.close()
        qapp.processEvents()
