"""Regression tests for fingerprint-accurate Signal Flow staleness and red stale UI across all 4 surfaces."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import soundfile as sf
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QTabWidget, QWidget

from ptxlib import PtxSession
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionprepgui.settings import build_defaults
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    RepairRecipe,
    SessionContext,
    TrackContext,
    TransferEntry,
)
from sessionprepgui.change_marker import (
    install_tab_marker,
    is_tab_marked,
    set_tab_marker,
    tab_marker_color,
    use_marker_tab_bar,
)
from sessionprepgui.daw.capabilities import (
    SIGNAL_FLOW_STALE_LABELS,
    format_stale_reasons_short,
    signal_flow_staleness_reasons,
)
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionprepgui.state import WorkspaceState
from sessionprepgui.theme import COLORS
from sessionprepgui.tracks.table_controller import TrackTableController
from tests.unit.qt_helpers import dispose_window
from tests.unit.test_protools_signal_flow_gui import _build_nested_folder_ptx, _make_shell, _sustained_tone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _pump_until_idle(qapp: QApplication, ctrl: SessionAssemblyController, timeout_ms: int = 5000) -> None:
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(20)
    elapsed = [0]

    def _tick() -> None:
        elapsed[0] += 20
        if (
            not ctrl.signal_flow_ctrl.is_running()
            and not ctrl.signal_flow_ctrl._override_timer.isActive()
        ) or elapsed[0] >= timeout_ms:
            timer.stop()
            loop.quit()

    timer.timeout.connect(_tick)
    timer.start()
    loop.exec()
    qapp.processEvents()


def _make_two_track_env(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[WorkspaceState, SessionAssemblyController, ProToolsDawProcessor, str, Path]:
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
    rf_id = ptx_ref.track_by_name("KIK").uuid_braced

    state = WorkspaceState()
    state.config = build_defaults()
    pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix", "ptxt_path": str(ptxt)}]
    pt_cfg["protools_stage_bus_faders"] = True
    monkeypatch.setattr(ProToolsDawProcessor, "resolve_template_ptxt_path", lambda _self: ptxt)

    sr = 48000
    tracks: list[TrackContext] = []
    manifest: list[TransferEntry] = []
    for fname, gain_db in (("Kick1.wav", -3.0), ("Kick2.wav", -2.0)):
        wav = tmp_path / fname
        sig = _sustained_tone(sr, 0.25, 0.35)
        sf.write(wav, sig, sr, subtype="PCM_24")
        tc = TrackContext(fname, str(wav), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize",
            gain_db,
            "Transient",
            "Peak",
            {"gain_db": gain_db, "gain_db_individual": gain_db, "fader_offset": -gain_db},
        )
        tracks.append(tc)
        manifest.append(TransferEntry(fname, fname, Path(fname).stem))

    state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
    state.session = SessionContext(
        tracks=tracks,
        output_tracks=list(tracks),
        config={"_use_processed": False},
        project_name="Song",
        transfer_manifest=manifest,
        gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    ctrl = SessionAssemblyController(
        state,
        _make_shell(qapp),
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
        "track_order": {rf_id: ["Kick1.wav", "Kick2.wav"]},
    }
    ctrl.sync_protools_ui_mode()
    ctrl.signal_flow_ctrl.compute_preview()
    _pump_until_idle(qapp, ctrl)
    return state, ctrl, pt, rf_id, ptxt


def _assert_all_four_surfaces_red_stale(ctrl: SessionAssemblyController, expected_reason: str) -> None:
    tabs = ctrl.page.right_tabs
    panel = ctrl.page.signal_flow_panel
    assert is_tab_marked(tabs, 1) is True
    assert tab_marker_color(tabs, 1) == COLORS["problems"]
    assert expected_reason.lower() in tabs.tabToolTip(1).lower()
    assert "out of date" in panel.status_pill.text().lower()
    assert "#ff8888" in panel.status_pill.styleSheet()
    assert expected_reason.lower() in panel.status_pill.toolTip().lower()
    assert not panel.stale_banner.isHidden()
    assert COLORS["problems"] in panel.stale_banner.styleSheet()
    assert expected_reason.lower() in panel._stale_lbl.text().lower()
    assert "refresh preview" not in panel._stale_lbl.text().lower()
    assert not ctrl.page.setup_footer_label.isHidden()
    assert "#ff8888" in ctrl.page.setup_footer_label.styleSheet()
    assert expected_reason.lower() in ctrl.page.setup_footer_label.text().lower()


def _assert_fresh_surfaces(ctrl: SessionAssemblyController, *, expect_blue_override: bool = False) -> None:
    tabs = ctrl.page.right_tabs
    panel = ctrl.page.signal_flow_panel
    assert panel.stale_banner.isHidden()
    assert "out of date" not in panel.status_pill.text().lower()
    assert "#ff8888" not in ctrl.page.setup_footer_label.styleSheet()
    if expect_blue_override:
        assert is_tab_marked(tabs, 1) is True
        assert tab_marker_color(tabs, 1) == COLORS["information"]
    else:
        assert is_tab_marked(tabs, 1) is False
        assert tab_marker_color(tabs, 1) is None


def test_routing_delete_marks_all_four_surfaces_red_stale_and_suppresses_leaf_shift(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a track assignment turns all 4 Phase 3 surfaces red stale and zeroes stale leaf shift."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    try:
        _assert_fresh_surfaces(ctrl)
        sf = state.session.daw_state[pt.id]["signal_flow"]  # type: ignore[union-attr]
        sf["leaf_fader_shift_db"] = -4.5
        ctrl._last_leaf_shift_db = -4.5

        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
        assert ctrl._last_leaf_shift_db == 0.0
        assert TrackTableController._read_leaf_shift_db(
            state.session.daw_state[pt.id],  # type: ignore[union-attr]
            gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
            gain_mode="clip_gain_and_fader",
            stage_bus_faders=True,
            is_stale=True,
        ) == 0.0
    finally:
        ctrl.dispose()


def test_exact_revert_clears_staleness_while_post_refresh_readd_marks_stale(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing a routing delete back to the exact computed state clears staleness; re-adding after Refresh marks stale."""
    _state, ctrl, _pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    try:
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")

        # Drag exact same track back to exact same folder without refreshing -> clears automatically
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
        _assert_fresh_surfaces(ctrl)

        # Delete again, click Refresh (computed on 1 track), then drag Kick2 back -> red stale!
        ctrl.unassign_tracks(["Kick2.wav"])
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
    finally:
        ctrl.dispose()


def test_intra_folder_track_reorder_does_not_mark_signal_flow_stale(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reordering tracks within the same folder is commutative and must not trigger false staleness."""
    _state, ctrl, _pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    try:
        _assert_fresh_surfaces(ctrl)
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id, insert_index=0)
        assert ctrl.signal_flow_ctrl.is_active_graph_stale() is False
        _assert_fresh_surfaces(ctrl)
    finally:
        ctrl.dispose()


def test_gain_staging_mode_switch_never_auto_refreshes_and_reverts_cleanly(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching Preserve Mix -> Unity/Off stays manual-refresh red stale with exact single reason and clears on revert."""
    state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        # Simulate real Phase 1 switch Preserve Mix -> Unity (including apply_group_gains fader_offset zeroing)
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()

        # Returning to Phase 3 and opening Signal Flow tab must NEVER auto-launch SignalFlowWorker
        ctrl.on_phase_entered()
        ctrl.page.right_tabs.setCurrentIndex(1)
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["gain_staging_mode"]
        _assert_all_four_surfaces_red_stale(ctrl, "Gain Staging mode changed")

        # Switching to Off must also report strictly gain_staging_mode (no spurious daw_config/gain_mode noise)
        state.gain_staging_mode = GAIN_STAGING_OFF
        state.session.set_gain_staging_mode(GAIN_STAGING_OFF)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["gain_staging_mode"]
        _assert_all_four_surfaces_red_stale(ctrl, "Gain Staging mode changed")

        # Switching back to Preserve Mix restores exact gains -> clears staleness automatically
        state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
        state.session.set_gain_staging_mode(GAIN_STAGING_PRESERVE_MIX)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()
        ctrl.on_phase_entered()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
        _assert_fresh_surfaces(ctrl)
    finally:
        ctrl.dispose()


def test_stale_red_dot_supersedes_blue_override_dot_hides_balance_banner_and_survives_active_only_and_cancel(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red stale dot overrides blue manual-override dot, hides outdated balance_banner, and survives toggles/cancel."""
    _state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    panel = ctrl.page.signal_flow_panel
    try:
        ctrl.signal_flow_ctrl.set_bus_override("KIK", -5.0)
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl, expect_blue_override=True)
        assert not panel.balance_banner.isHidden()
        assert panel.reset_all_btn.isEnabled()

        # Make stale via routing deletion: red dot supersedes blue, outdated balance_banner hides, Reset stays enabled
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
        assert panel.balance_banner.isHidden()
        assert panel.reset_all_btn.isEnabled()
        assert "manual overrides preserved" in panel._stale_lbl.text().lower()

        # Toggling Active only while stale must keep red pill, red stale banner, and hidden balance_banner
        panel.active_only_cb.setChecked(False)
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
        assert panel.balance_banner.isHidden()

        # Cancelling Refresh mid-flight must restore previous graph still marked red stale
        ctrl.signal_flow_ctrl.compute_preview()
        ctrl.signal_flow_ctrl.cancel_preview(wait=True, restore_ui=True, user_initiated=True)
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")

        # Refreshing recomputes cleanly and restores the blue manual-override dot + balance_banner
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl, expect_blue_override=True)
        assert not panel.balance_banner.isHidden()
    finally:
        ctrl.dispose()


def test_persisted_fingerprints_survive_json_reload_and_legacy_graphs_flag_stale(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON-serialized preview_context keeps routing/gain/template staleness across reload; legacy graphs stay guarded."""
    state, ctrl, pt, _rf_id, ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        dp_state = state.session.daw_state[pt.id]
        # Round-trip signal_flow through JSON (simulating .spsession save/reload)
        dp_state["signal_flow"] = json.loads(json.dumps(dp_state["signal_flow"]))
        ctrl.signal_flow_ctrl._stale_ids.clear()
        ctrl.signal_flow_ctrl.sync_from_session()
        _assert_fresh_surfaces(ctrl)

        # Mutate routing + simulate reload (empty _stale_ids) -> still detected red stale
        dp_state["assignments"].pop("Kick2.wav")
        ctrl.signal_flow_ctrl._stale_ids.clear()
        ctrl.signal_flow_ctrl.sync_from_session()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")

        # Restore routing, edit template mtime -> template staleness detected across reload
        dp_state["assignments"]["Kick2.wav"] = dp_state["folders"][0]["id"]
        st = os.stat(ptxt)
        os.utime(ptxt, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        ctrl.signal_flow_ctrl._stale_ids.clear()
        ctrl.signal_flow_ctrl.sync_from_session()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["template"]
        _assert_all_four_surfaces_red_stale(ctrl, "DAW template changed")

        # Legacy graph without routing_fingerprint / tracks_fingerprint still marks stale on unassign
        sf = dp_state["signal_flow"]
        sf["preview_context"].pop("routing_fingerprint", None)
        sf["preview_context"].pop("tracks_fingerprint", None)
        sf["preview_context"].pop("template_signature", None)
        ctrl.signal_flow_ctrl._stale_ids.clear()
        ctrl.signal_flow_ctrl.sync_from_session()
        _assert_fresh_surfaces(ctrl)
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
    finally:
        ctrl.dispose()


def test_marker_tab_bar_switches_color_in_place_without_double_widening(qapp: QApplication) -> None:
    """MarkerTabBar switches cleanly between red stale and blue override dots with identical widened geometry."""
    tabs = QTabWidget()
    use_marker_tab_bar(tabs)
    tabs.addTab(QWidget(), "Routing && Folders")
    tabs.addTab(QWidget(), "Signal Flow")
    install_tab_marker(tabs, 1)
    tabs.show()
    qapp.processEvents()
    try:
        bar = tabs.tabBar()
        base_w = bar.tabRect(1).width()
        set_tab_marker(tabs, 1, True, "Manual bus fader overrides active", color=COLORS["information"])
        qapp.processEvents()
        blue_w = bar.tabRect(1).width()
        assert blue_w > base_w
        assert tab_marker_color(tabs, 1) == COLORS["information"]

        set_tab_marker(tabs, 1, True, "Out of date", color=COLORS["problems"])
        qapp.processEvents()
        red_w = bar.tabRect(1).width()
        assert red_w == blue_w
        assert tab_marker_color(tabs, 1) == COLORS["problems"]

        set_tab_marker(tabs, 1, False, "")
        qapp.processEvents()
        assert bar.tabRect(1).width() == base_w
        assert tab_marker_color(tabs, 1) is None
    finally:
        tabs.close()
        tabs.deleteLater()


def test_format_stale_reasons_short_and_live_window_setup_table_shift_suppression(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale reason formatter handles 1/2/3+ causes, and live MainWindow suppresses Setup Table shift while stale."""
    assert format_stale_reasons_short(["routing"]) == SIGNAL_FLOW_STALE_LABELS["routing"]
    assert format_stale_reasons_short(["gain_staging_mode", "routing"]) == (
        "Gain Staging mode changed; Track routing changed"
    )
    assert format_stale_reasons_short(["gain_staging_mode", "routing", "track_gains"]) == (
        "Gain Staging mode changed (+2 more)"
    )
    assert signal_flow_staleness_reasons(None, {}) == []

    win = SessionPrepWindow()
    try:
        ptxt = tmp_path / "Mix.ptxt"
        ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
        ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
        rf_id = ptx_ref.track_by_name("KIK").uuid_braced
        monkeypatch.setattr(ProToolsDawProcessor, "resolve_template_ptxt_path", lambda _self: ptxt)

        sr = 48000
        wav = tmp_path / "Kick1.wav"
        sf.write(wav, _sustained_tone(sr, 0.25, 0.35), sr, subtype="PCM_24")
        tc = TrackContext("Kick1.wav", str(wav), None, sr, 1, int(sr * 0.25), "24", "PCM_24", 0.25)
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -3.0, "Transient", "Peak",
            {"gain_db": -3.0, "gain_db_individual": -3.0, "fader_offset": 3.0},
        )
        win.state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
        win.state.session = SessionContext(
            tracks=[tc], output_tracks=[tc], config={"_use_processed": False}, project_name="Song",
            transfer_manifest=[TransferEntry("Kick1.wav", "Kick1.wav", "Kick1")],
            gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        daw_ctrl = win.daw_controller
        pt = daw_ctrl.signal_flow_ctrl.active_protools_processor()
        assert pt is not None
        win.state.session.daw_state[pt.id] = {
            "folders": [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
            "assignments": {"Kick1.wav": rf_id},
        }
        win.state.session.daw_state[pt.id]["signal_flow"] = {
            "leaf_fader_shift_db": -5.0,
            "nodes": {},
            "balance_validation": {"status": "verified", "summary": "ok"},
            "preview_context": {**daw_ctrl.signal_flow_ctrl.current_preview_context()},
        }
        # Fresh: Setup Table shows shifted fader (+3.0 - 5.0 = -2.0 dB)
        win.track_table_controller.populate_setup_table()
        fader_item_fresh = daw_ctrl.page.setup_table.item(0, 5)
        assert fader_item_fresh is not None and fader_item_fresh.text() == "-2.0 dB"

        # Mark stale via manual gain edit -> Setup Table drops stale shift back to +4.0 dB
        tc.processor_results["bimodal_normalize"].gain_db = -4.0
        tc.processor_results["bimodal_normalize"].data["fader_offset"] = 4.0
        win.track_table_controller.populate_setup_table()
        fader_item_stale = daw_ctrl.page.setup_table.item(0, 5)
        assert fader_item_stale is not None and fader_item_stale.text() == "+4.0 dB"
    finally:
        dispose_window(win)


def test_duplicate_assigned_track_marks_all_four_surfaces_stale_while_unassigned_stays_fresh(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicating an assigned track renames it and marks all 4 surfaces red stale; unassigned duplicates stay fresh."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        # Unassign Kick2 and refresh so Kick2 is unassigned while Kick1 is assigned
        ctrl.unassign_tracks(["Kick2.wav"])
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # Duplicating unassigned Kick2 must NOT mark Signal Flow stale
        ctrl.duplicate_transfer_entry("Kick2.wav")
        assert ctrl.signal_flow_ctrl.is_active_graph_stale() is False
        _assert_fresh_surfaces(ctrl)

        # Duplicating assigned Kick1 renames Kick1 -> Kick1-[1] and must mark all 4 surfaces red stale in lockstep
        sf = state.session.daw_state[pt.id]["signal_flow"]
        sf["leaf_fader_shift_db"] = -4.0
        ctrl._last_leaf_shift_db = -4.0
        ctrl.duplicate_transfer_entry("Kick1.wav")
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
        assert ctrl._last_leaf_shift_db == 0.0
        _assert_all_four_surfaces_red_stale(ctrl, "Track gains or repairs changed")
    finally:
        ctrl.dispose()


def test_blank_project_group_change_marks_red_stale_instead_of_wiping_signal_flow(
    qapp: QApplication, tmp_path: Path,
) -> None:
    """Changing Phase 2 groups in Blank Project mode keeps signal_flow as red stale without auto-recomputing."""
    wav1 = tmp_path / "Kick.wav"
    wav2 = tmp_path / "Bass.wav"
    for wav in (wav1, wav2):
        sf.write(wav, _sustained_tone(48000, 0.2, 0.3), 48000, subtype="PCM_24")
    tc1 = TrackContext("Kick.wav", str(wav1), None, 48000, 1, 9600, "24", "PCM_24", 0.2, group="Kick")
    tc2 = TrackContext("Bass.wav", str(wav2), None, 48000, 1, 9600, "24", "PCM_24", 0.2, group="Kick")

    state = WorkspaceState()
    state.config = build_defaults()
    daws = state.config["config_presets"]["Default"]["daw_processors"]
    daws["reaper"]["reaper_enabled"] = True
    daws["reaper"]["reaper_enable_blank_project"] = True
    state.session = SessionContext(
        tracks=[tc1, tc2],
        output_tracks=[tc1, tc2],
        config={"_use_processed": False},
        project_name="BlankSong",
        transfer_manifest=[
            TransferEntry("Kick.wav", "Kick.wav", "Kick", group="Kick"),
            TransferEntry("Bass.wav", "Bass.wav", "Bass", group="Kick"),
        ],
        gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    ctrl = SessionAssemblyController(
        state,
        _make_shell(qapp),
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: True,
        on_is_prepare_running=lambda: False,
    )
    try:
        ctrl.configure_daw_processors()
        ctrl.populate_daw_combo("reaper_blank")
        rp_state = state.session.daw_state["reaper_blank"]
        kick_fid = next(f["id"] for f in rp_state["folders"] if f["name"] == "Kick")
        rp_state["assignments"] = {"Kick.wav": kick_fid}
        ctrl.sync_protools_ui_mode()
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # Add a new Phase 2 group ("Bass") and re-enter Phase 3 -> must stay red stale (NOT wiped to empty!)
        tc2.group = "Bass"
        state.session.transfer_manifest[1].group = "Bass"
        ctrl.on_phase_entered()
        assert state.session.daw_state["reaper_blank"].get("signal_flow") is not None
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")

        # Clicking Signal Flow tab must NOT auto-launch SignalFlowWorker
        ctrl.page.right_tabs.setCurrentIndex(1)
        assert ctrl.signal_flow_ctrl.is_running() is False
    finally:
        ctrl.dispose()


def test_pending_repairs_stale_prepare_and_missing_wav_mark_stale_without_crashing(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pending repairs, stale Prepare state, and missing WAVs cleanly mark track_gains stale without raising."""
    state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    tc = state.session.tracks[0]
    try:
        # 1. Pending unrendered repair recipe (resolve_transfer_audio raises ValueError)
        tc.repair_recipe = RepairRecipe(dc_remove=True)
        ctrl.on_prepare_state_changed()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
        _assert_all_four_surfaces_red_stale(ctrl, "Track gains or repairs changed")

        # Revert repair recipe -> clears cleanly
        tc.repair_recipe = RepairRecipe()
        ctrl.on_prepare_state_changed()
        _assert_fresh_surfaces(ctrl)

        # 2. Stale Prepare state with processed_filepath (resolve_transfer_audio raises ValueError)
        proc_wav = tmp_path / "Kick1_prep.wav"
        sf.write(proc_wav, _sustained_tone(48000, 0.25, 0.35), 48000, subtype="PCM_24")
        tc.processed_filepath = str(proc_wav)
        state.session.prepare_state = "stale"
        ctrl.on_prepare_state_changed()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
        _assert_all_four_surfaces_red_stale(ctrl, "Track gains or repairs changed")

        # 3. Missing WAV on disk (resolve_transfer_audio raises ValueError)
        tc.processed_filepath = None
        state.session.prepare_state = "none"
        Path(tc.filepath).unlink()
        ctrl.signal_flow_ctrl.recheck_staleness()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
        _assert_all_four_surfaces_red_stale(ctrl, "Track gains or repairs changed")
    finally:
        ctrl.dispose()


def test_distinct_output_tracks_detect_unity_gain_edit_and_low_cut_hz_change(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct output_tracks copies still detect source gain edits in Unity and RepairRecipe.low_cut_hz changes."""
    from copy import deepcopy

    state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        # Separate output_tracks instances from session.tracks (matching real Prepare / .spsession reload)
        state.session.output_tracks = [deepcopy(t) for t in state.session.tracks]
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # Switch to Unity AND edit source track's individual gain (not copied into output_tracks.gain_db_individual)
        src0 = state.session.tracks[0]
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        src0.processor_results["bimodal_normalize"].gain_db = -7.5
        src0.processor_results["bimodal_normalize"].data["gain_db_individual"] = -7.5
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["gain_staging_mode", "track_gains"]

        # Re-sync to Preserve Mix with updated gain, then test RepairRecipe.low_cut_hz & rms_anchor_override detection
        state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
        state.session.set_gain_staging_mode(GAIN_STAGING_PRESERVE_MIX)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        src0.repair_recipe = RepairRecipe(low_cut_hz=20.0)
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        src0.repair_recipe = RepairRecipe(low_cut_hz=40.0)
        assert "track_gains" in ctrl.signal_flow_ctrl.active_graph_stale_reasons()
        src0.repair_recipe = RepairRecipe(low_cut_hz=20.0)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
        src0.rms_anchor_override = "p99"
        assert "track_gains" in ctrl.signal_flow_ctrl.active_graph_stale_reasons()
    finally:
        ctrl.dispose()


def test_bus_override_edits_do_not_flash_red_dot_and_reset_while_stale_does_not_auto_recompute(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Editing a bus override on a fresh graph keeps a blue dot (no red flash); Reset while stale stays manual."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    tabs = ctrl.page.right_tabs
    try:
        # Fresh graph: editing bus override immediately paints blue dot (NEVER red stale dot during debounce)
        ctrl.signal_flow_ctrl.set_bus_override("KIK", -4.5)
        assert is_tab_marked(tabs, 1) is True
        assert tab_marker_color(tabs, 1) == COLORS["information"]
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl, expect_blue_override=True)

        # Make stale via routing deletion, then click Reset -> clears overrides without launching worker!
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
        assert ctrl.page.signal_flow_panel.reset_all_btn.isEnabled()
        ctrl.signal_flow_ctrl.reset_all_overrides()
        assert not state.session.daw_state[pt.id].get("bus_fader_overrides")
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert not ctrl.page.signal_flow_panel.reset_all_btn.isEnabled()
        _assert_all_four_surfaces_red_stale(ctrl, "Track routing changed")
        assert "manual overrides preserved" not in ctrl.page.signal_flow_panel._stale_lbl.text().lower()
    finally:
        ctrl.dispose()


def test_rms_measurement_config_keys_partial_saved_ctx_and_stage_bus_faders_toggle(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RMS config edits mark daw_config stale; older partial contexts never false-flag; bus-staging toggle drops spurious overrides."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        # Apply a manual override so overrides_fingerprint is non-empty
        ctrl.signal_flow_ctrl.set_bus_override("KIK", -4.0)
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl, expect_blue_override=True)

        # Unchecking Stage Mix Buses must emit strictly ["daw_config"] (NOT spurious ["daw_config", "overrides"])
        state.session_overrides["daw_processors.protools.protools_stage_bus_faders"] = False
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["daw_config"]
        state.session_overrides.pop("daw_processors.protools.protools_stage_bus_faders")
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []

        # Changing RMS-measurement Session Config keys marks daw_config stale
        for key, val in (
            ("analysis.window", 800),
            ("analysis.stereo_mode", "l_r_max"),
            ("analysis.gate_relative_db", 30.0),
            ("analysis.rms_anchor", "max"),
            ("analysis.rms_percentile", 90.0),
        ):
            state.session_overrides[key] = val
            assert "daw_config" in ctrl.signal_flow_ctrl.active_graph_stale_reasons()
            state.session_overrides.pop(key)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []

        # Partial older preview_context missing newly introduced config keys must NOT false-flag daw_config
        saved_ctx = state.session.daw_state[pt.id]["signal_flow"]["preview_context"]
        for new_key in ("window", "stereo_mode", "gate_relative_db", "rms_anchor", "rms_percentile"):
            saved_ctx.pop(new_key, None)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
    finally:
        ctrl.dispose()
