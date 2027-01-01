"""Regression tests for fingerprint-accurate Signal Flow staleness and red stale UI across Phase 3."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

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
from tests.unit.qt_helpers import dispose_window
from tests.unit.test_protools_signal_flow_gui import _build_nested_folder_ptx, _make_shell, _sustained_tone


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
            and not ctrl.signal_flow_ctrl.is_auto_refresh_pending()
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


def _assert_stale_surfaces_red(ctrl: SessionAssemblyController, expected_reason: str) -> None:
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
    assert not hasattr(ctrl.page, "setup_footer_label")


def _assert_fresh_surfaces(ctrl: SessionAssemblyController, *, expect_blue_override: bool = False) -> None:
    tabs = ctrl.page.right_tabs
    panel = ctrl.page.signal_flow_panel
    assert panel.stale_banner.isHidden()
    assert "out of date" not in panel.status_pill.text().lower()
    if expect_blue_override:
        assert is_tab_marked(tabs, 1) is True
        assert tab_marker_color(tabs, 1) == COLORS["information"]
    else:
        assert is_tab_marked(tabs, 1) is False
        assert tab_marker_color(tabs, 1) is None


def test_routing_delete_marks_red_stale_hides_left_footer_and_suppresses_leaf_shift(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a track assignment turns Signal Flow surfaces red stale cleanly."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    try:
        _assert_fresh_surfaces(ctrl)
        sf = state.session.daw_state[pt.id]["signal_flow"]  # type: ignore[union-attr]
        sf["leaf_fader_shift_db"] = -4.5

        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
        assert ctrl.signal_flow_ctrl.is_active_graph_stale() is True
    finally:
        ctrl.dispose()


def test_exact_revert_clears_staleness_while_post_refresh_readd_marks_stale(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing a routing delete back to the exact computed state clears staleness; re-adding after Refresh marks stale."""
    _state, ctrl, _pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    try:
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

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
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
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
        _assert_stale_surfaces_red(ctrl, "Gain Staging mode changed")

        # Switching to Off must also report strictly gain_staging_mode (no spurious daw_config/gain_mode noise)
        state.gain_staging_mode = GAIN_STAGING_OFF
        state.session.set_gain_staging_mode(GAIN_STAGING_OFF)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["gain_staging_mode"]
        _assert_stale_surfaces_red(ctrl, "Gain Staging mode changed")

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
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
        assert panel.balance_banner.isHidden()
        assert panel.reset_all_btn.isEnabled()
        assert "manual overrides preserved" in panel._stale_lbl.text().lower()

        # Toggling Active only while stale must keep red pill, red stale banner, and hidden balance_banner
        panel.active_only_cb.setChecked(False)
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
        assert panel.balance_banner.isHidden()

        # Cancelling Refresh mid-flight must restore previous graph still marked red stale
        ctrl.signal_flow_ctrl.compute_preview()
        ctrl.signal_flow_ctrl.cancel_preview(wait=True, restore_ui=True, user_initiated=True)
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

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
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

        # Restore routing, edit template mtime -> template staleness detected across reload
        dp_state["assignments"]["Kick2.wav"] = dp_state["folders"][0]["id"]
        st = os.stat(ptxt)
        os.utime(ptxt, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        ctrl.signal_flow_ctrl._stale_ids.clear()
        ctrl.signal_flow_ctrl.sync_from_session()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["template"]
        _assert_stale_surfaces_red(ctrl, "DAW template changed")

        # Legacy graph without routing_fingerprint / tracks_fingerprint still marks stale on unassign
        sf = dp_state["signal_flow"]
        sf["preview_context"].pop("routing_fingerprint", None)
        sf["preview_context"].pop("tracks_fingerprint", None)
        sf["preview_context"].pop("template_signature", None)
        ctrl.signal_flow_ctrl._stale_ids.clear()
        ctrl.signal_flow_ctrl.sync_from_session()
        _assert_fresh_surfaces(ctrl)
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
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
            "topological_order": ["Kick1"],
            "nodes": {
                "Kick1": {
                    "track_name": "Kick1", "track_type": "Audio", "classification": "Peak", "governing": "Peak",
                    "clip_gain_db": -3.0, "recommended_fader_db": -2.0, "net_gain_delta_db": -5.0,
                    "pre_insert_peak_db": -3.0, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -8.0,
                },
            },
            "balance_validation": {"status": "converged_shifted", "leaf_fader_shift_db": -5.0, "summary": "ok"},
            "preview_context": {**daw_ctrl.signal_flow_ctrl.current_preview_context()},
        }
        # Fresh: Left Setup Table is pure 6-col; TIER 0 shows shifted fader (-2.0 dB) with headroom-shift tooltip
        win.track_table_controller.populate_setup_table()
        assert daw_ctrl.page.setup_table.columnCount() == 6
        daw_ctrl.signal_flow_ctrl.sync_from_session()
        assert daw_ctrl.page.signal_flow_panel.table.item(1, 6).text() == "-2.0 dB (fixed)"
        assert "headroom shift" in daw_ctrl.page.signal_flow_panel.table.item(1, 6).toolTip()

        # Manual gain edit marks Signal Flow red stale cleanly
        tc.processor_results["bimodal_normalize"].gain_db = -4.0
        tc.processor_results["bimodal_normalize"].data["fader_offset"] = 4.0
        daw_ctrl.signal_flow_ctrl.recheck_staleness()
        assert daw_ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
    finally:
        dispose_window(win)


def test_duplicate_assigned_track_marks_stale_while_unassigned_stays_fresh(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicating an assigned track renames it and marks Signal Flow red stale; unassigned duplicates stay fresh."""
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

        # Duplicating assigned Kick1 renames Kick1 -> Kick1-[1] and must mark Signal Flow red stale in lockstep
        ctrl.duplicate_transfer_entry("Kick1.wav")
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
        _assert_stale_surfaces_red(ctrl, "Track gains or repairs changed")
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
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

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
        _assert_stale_surfaces_red(ctrl, "Track gains or repairs changed")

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
        _assert_stale_surfaces_red(ctrl, "Track gains or repairs changed")

        # 3. Missing WAV on disk (resolve_transfer_audio raises ValueError)
        tc.processed_filepath = None
        state.session.prepare_state = "none"
        Path(tc.filepath).unlink()
        ctrl.signal_flow_ctrl.recheck_staleness()
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["track_gains"]
        _assert_stale_surfaces_red(ctrl, "Track gains or repairs changed")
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
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
        assert ctrl.page.signal_flow_panel.reset_all_btn.isEnabled()
        ctrl.signal_flow_ctrl.reset_all_overrides()
        assert not state.session.daw_state[pt.id].get("bus_fader_overrides")
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert not ctrl.page.signal_flow_panel.reset_all_btn.isEnabled()
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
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


def test_daw_switch_rebalances_faders_preserves_prepare_ready_and_roundtrips_fresh(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching Pro Tools (+12 dB) -> Cubase (+6 dB) -> Pro Tools rebalances faders, keeps Prepare ready, and stays fresh."""
    from copy import deepcopy
    from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor

    win = SessionPrepWindow()
    try:
        ptxt = tmp_path / "Mix.ptxt"
        ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
        ptx_ref = PtxSession.from_bytes(ptxt.read_bytes())
        rf_id = ptx_ref.track_by_name("KIK").uuid_braced
        monkeypatch.setattr(ProToolsDawProcessor, "resolve_template_ptxt_path", lambda _self: ptxt)

        daws = win.state.config["config_presets"]["Default"]["daw_processors"]
        daws["protools"]["protools_enabled"] = True
        daws["protools"]["protools_templates"] = [{"group": "Templates", "name": "Mix", "ptxt_path": str(ptxt), "fader_ceiling_db": 12.0}]
        daws["cubase"]["cubase_enabled"] = True
        daws["cubase"]["cubase_enable_blank_project"] = True

        sr = 48000
        wav1, wav2 = tmp_path / "Vocoder.wav", tmp_path / "BassDrum.wav"
        sig = _sustained_tone(sr, 0.25, 0.35)
        sf.write(wav1, sig, sr, subtype="PCM_24")
        sf.write(wav2, sig, sr, subtype="PCM_24")
        t1 = TrackContext("Vocoder.wav", str(wav1), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
        t2 = TrackContext("BassDrum.wav", str(wav2), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
        t1.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -7.0, "Auto (Peak)", "Peak",
            {"gain_db": -7.0, "gain_db_individual": -7.0, "fader_offset": 4.0},
        )
        t2.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -3.0, "Auto (Peak)", "Peak",
            {"gain_db": -3.0, "gain_db_individual": -3.0, "fader_offset": 0.0},
        )
        proc = PeakCappedRmsProcessor()
        proc.configure({})
        win.state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
        win.state.session = SessionContext(
            tracks=[t1, t2],
            output_tracks=[deepcopy(t1), deepcopy(t2)],
            config={"_use_processed": False, "_fader_ceiling_db": 12.0, "fader_headroom_db": 8.0},
            processors=[proc],
            project_name="Song",
            prepare_state="ready",
            transfer_manifest=[
                TransferEntry("Vocoder.wav", "Vocoder.wav", "Vocoder"),
                TransferEntry("BassDrum.wav", "BassDrum.wav", "BassDrum"),
            ],
            gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        win.state.current_track = t2
        daw_ctrl = win.daw_controller
        daw_ctrl.configure_daw_processors()
        daw_ctrl.populate_daw_combo("protools_0")
        pt = daw_ctrl.signal_flow_ctrl.active_protools_processor()
        assert pt is not None
        win.state.session.daw_state[pt.id] = {
            "folders": [{"id": rf_id, "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}],
            "assignments": {"Vocoder.wav": rf_id, "BassDrum.wav": rf_id},
        }
        daw_ctrl.sync_protools_ui_mode()
        daw_ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, daw_ctrl)
        assert daw_ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
        pt_f1 = t1.processor_results["bimodal_normalize"].data["fader_offset"]
        pt_f2 = t2.processor_results["bimodal_normalize"].data["fader_offset"]
        assert pt_f1 - pt_f2 == pytest.approx(4.0, abs=1e-6)
        assert pt_f1 <= 4.8 + 1e-6

        # Switch to Cubase Blank (+6.0 dB ceiling -> tighter ceiling-aware centering)
        daw_ctrl.populate_daw_combo("cubase_blank")
        assert win.state.session.prepare_state == "ready"
        cb_f1 = t1.processor_results["bimodal_normalize"].data["fader_offset"]
        cb_f2 = t2.processor_results["bimodal_normalize"].data["fader_offset"]
        assert cb_f1 - cb_f2 == pytest.approx(4.0, abs=1e-6)
        assert cb_f1 < pt_f1 - 0.1
        assert win.state.session.output_tracks[1].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(cb_f2)
        assert daw_ctrl.page.setup_table.columnCount() == 6

        # Switch back to Pro Tools (+12.0 dB ceiling): exact faders restored & cached Signal Flow stays 100% FRESH
        daw_ctrl.populate_daw_combo("protools_0")
        assert win.state.session.prepare_state == "ready"
        assert t1.processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(pt_f1)
        assert t2.processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(pt_f2)
        assert daw_ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []

        # Editing fader_headroom_mode reports clean single reason ["daw_config"] (no duplicate "track_gains")
        saved_ctx = win.state.session.daw_state[pt.id]["signal_flow"]["preview_context"]
        win.state.session_overrides["analysis.fader_headroom_mode"] = "auto_extra_room"
        win._analysis_ctrl.rebalance_for_active_daw()  # type: ignore[union-attr]
        cur_ctx = daw_ctrl.signal_flow_ctrl.current_preview_context()
        assert signal_flow_staleness_reasons({"preview_context": saved_ctx}, cur_ctx) == ["daw_config"]
    finally:
        dispose_window(win)


def test_prefs_ceiling_edit_before_phase3_spsession_reload_and_batch_rebalance(
    qapp: QApplication, tmp_path: Path,
) -> None:
    """Rebalance fires before Phase 3 materialization, on .spsession restore, and during Batch rehydration."""
    from copy import deepcopy
    from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
    from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
    from sessionprepgui.batch.manager import BatchManager

    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        assert win._daw_ctrl is None  # Phase 3 NOT materialized yet!
        sr = 48000
        wav = tmp_path / "Hot.wav"
        sf.write(wav, _sustained_tone(sr, 0.2, 0.35), sr, subtype="PCM_24")
        tc = TrackContext("Hot.wav", str(wav), None, sr, 1, 9600, "24", "PCM_24", 0.2)
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -7.0, "Auto (Peak)", "Peak",
            {"gain_db": -7.0, "gain_db_individual": -7.0, "fader_offset": 4.0},
        )
        win.state.session = SessionContext(
            tracks=[tc],
            output_tracks=[deepcopy(tc)],
            config={"_fader_ceiling_db": 12.0, "fader_headroom_db": 8.0},
            processors=[PeakCappedRmsProcessor()],
            gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        # Disable Pro Tools / DAWproject / REAPER so first enabled DAW is Cubase Blank (+6 dB)
        daws = win.state.config["config_presets"]["Default"]["daw_processors"]
        for k in ("protools", "dawproject", "reaper", "logic", "studiopro"):
            daws[k][f"{k}_enabled"] = False
        daws["cubase"]["cubase_enabled"] = True
        daws["cubase"]["cubase_enable_blank_project"] = True
        win._refresh_daw_processors_from_config()
        assert win._daw_ctrl is None
        assert tc.processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)

        # BatchManager rehydration rebalances queued session to target DAW's ceiling (+6 dB) with linked groups
        tc_b1 = TrackContext("B1.wav", str(wav), None, sr, 1, 9600, "24", "PCM_24", 0.2, group="Kick")
        tc_b2 = TrackContext("B2.wav", str(wav), None, sr, 1, 9600, "24", "PCM_24", 0.2, group="Kick")
        tc_b1.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -7.0, "Auto (Peak)", "Peak",
            {"gain_db": -7.0, "gain_db_individual": -7.0, "fader_offset": 4.0},
        )
        tc_b2.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -2.0, "Auto (Peak)", "Peak",
            {"gain_db": -2.0, "gain_db_individual": -2.0, "fader_offset": -1.0},
        )
        batch_sess = SessionContext(
            tracks=[tc_b1, tc_b2],
            output_tracks=[deepcopy(tc_b1), deepcopy(tc_b2)],
            config={"_fader_ceiling_db": 12.0, "fader_headroom_db": 8.0},
            processors=[PeakCappedRmsProcessor()],
            gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        cb = CubaseDawProcessor(is_blank_project=True)
        BatchManager._rebalance_session_for_processor(
            batch_sess, cb, {"session_groups": [{"name": "Kick", "gain_linked": True}]},
        )
        # Linked Kick group takes -7.0 dB for both; +6 dB Cubase ceiling floors both faders at 0.0 dB
        assert tc_b1.processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)
        assert tc_b2.processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)
        assert batch_sess.output_tracks[1].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)
    finally:
        dispose_window(win)


def test_failed_transfer_does_not_stamp_stale_preview_as_authoritative(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When transfer() strips pre-existing signal_flow and fails early, stale preview is NOT stamped as fresh."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        # Make existing preview stale via routing edit
        ctrl.unassign_tracks(["Kick2.wav"])
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
        old_ctx = dict(state.session.daw_state[pt.id]["signal_flow"]["preview_context"])

        # Intercept _do_transfer (with run_daw_check_then invoking its callback) to inspect snapshot directly
        captured_snap: list[SessionContext] = []
        monkeypatch.setattr(ctrl, "run_daw_check_then", lambda _proc, cb: cb())
        monkeypatch.setattr(ctrl, "_do_transfer", lambda _p, _src, snap: captured_snap.append(snap))
        ctrl.page.project_name_edit.setText("FailSong")
        ctrl.transfer()
        assert len(captured_snap) == 1
        snap = captured_snap[0]
        assert "signal_flow" not in snap.daw_state[pt.id]

        # Simulate worker failing before writing a new signal_flow onto snap
        class _FakeWorker:
            _origin_session = state.session
            _processor = pt
            _session = snap
            _preview_context = ctrl.signal_flow_ctrl.current_preview_context()

        ctrl._sync_transfer_signal_flow_and_rollback(_FakeWorker(), [])
        # Original stale preview context must remain untouched & still flagged stale!
        assert state.session.daw_state[pt.id]["signal_flow"]["preview_context"] == old_ctx
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]
    finally:
        ctrl.dispose()


def test_spsession_restore_heals_stale_daw_ceiling_faders_and_populates_gain_staging(
    qapp: QApplication, tmp_path: Path,
) -> None:
    """Loading a .spsession saved with stale Pro Tools faders onto a +6 dB Cubase target heals faders & gain_staging."""
    from copy import deepcopy

    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        daws = win.state.config["config_presets"]["Default"]["daw_processors"]
        daws["cubase"]["cubase_enabled"] = True
        daws["cubase"]["cubase_enable_blank_project"] = True

        sr = 48000
        wav = tmp_path / "Vocoder.wav"
        sig = _sustained_tone(sr, 0.25, 0.35)
        sf.write(wav, sig, sr, subtype="PCM_24")
        tc = TrackContext("Vocoder.wav", str(wav), None, sr, 1, len(sig), "24", "PCM_24", 0.25)
        # Saved with stale Pro Tools (+12 dB ceiling -> +4.0 dB) fader offset despite active Cubase (+6 dB) target
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -7.0, "Auto (Peak)", "Peak",
            {"gain_db": -7.0, "gain_db_individual": -7.0, "fader_offset": 4.0},
        )
        saved_data = {
            "source_dir": str(tmp_path),
            "active_config_preset": "Default",
            "session_config": win.state.effective_session_config(),
            "session_config_overrides": {},
            "session_groups": [],
            "daw_state": {},
            "active_daw_processor_id": "cubase_blank",
            "tracks": [tc],
            "output_tracks": [deepcopy(tc)],
            "transfer_manifest": [TransferEntry("Vocoder.wav", "Vocoder.wav", "Vocoder")],
            "base_transfer_manifest": [TransferEntry("Vocoder.wav", "Vocoder.wav", "Vocoder")],
            "prepare_state": "ready",
            "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX,
            "project_name": "HealedSong",
        }
        assert win._persistence_ctrl is not None
        assert win._persistence_ctrl.restore_session_state(saved_data) is True
        restored = win.state.session
        assert restored is not None
        assert restored.prepare_state == "ready"
        assert "bimodal_normalize" in restored.gain_staging
        assert restored.gain_staging["bimodal_normalize"].fader_rebalance_shift == pytest.approx(-7.0)
        assert restored.tracks[0].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)
        assert restored.output_tracks[0].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)
        assert win.daw_controller.page.setup_table.columnCount() == 6
    finally:
        dispose_window(win)


def test_split_topology_output_tracks_rebalance_on_spsession_reload_and_batch_rehydrate(
    qapp: QApplication, tmp_path: Path,
) -> None:
    """Phase 1 split-stereo output_tracks (Guitar_LR -> Guitar_L/R) rebalance on both .spsession reload and Batch."""
    from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
    from sessionpreplib.topology import TopologyEntry, TopologyMapping, TopologySource, extract_channel
    from sessionprepgui.batch.manager import BatchManager

    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        daws = win.state.config["config_presets"]["Default"]["daw_processors"]
        daws["cubase"]["cubase_enabled"] = True
        daws["cubase"]["cubase_enable_blank_project"] = True

        sr = 48000
        src_wav = tmp_path / "Guitar_LR.wav"
        left_wav = tmp_path / "Guitar_L.wav"
        sig = _sustained_tone(sr, 0.2, 0.35)
        sf.write(src_wav, sig, sr, subtype="PCM_24")
        sf.write(left_wav, sig, sr, subtype="PCM_24")

        src_tc = TrackContext("Guitar_LR.wav", str(src_wav), None, sr, 2, len(sig), "24", "PCM_24", 0.2)
        src_tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -7.0, "Auto (Peak)", "Peak",
            {"gain_db": -7.0, "gain_db_individual": -7.0, "fader_offset": 4.0},
        )
        out_tc = TrackContext("Guitar_L.wav", str(left_wav), None, sr, 1, len(sig), "24", "PCM_24", 0.2)
        out_tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -7.0, "Auto (Peak)", "Peak",
            {"gain_db": -7.0, "gain_db_individual": -7.0, "fader_offset": 4.0},
        )
        topo = TopologyMapping(entries=[
            TopologyEntry(
                output_filename="Guitar_L.wav",
                output_channels=1,
                sources=[TopologySource(input_filename="Guitar_LR.wav", routes=extract_channel(0))],
            )
        ])
        saved_data = {
            "source_dir": str(tmp_path),
            "active_config_preset": "Default",
            "session_config": win.state.effective_session_config(),
            "session_config_overrides": {},
            "session_groups": [],
            "daw_state": {},
            "active_daw_processor_id": "cubase_blank",
            "topology": topo,
            "tracks": [src_tc],
            "output_tracks": [out_tc],
            "transfer_manifest": [TransferEntry("Guitar_L.wav", "Guitar_L.wav", "Guitar_L")],
            "base_transfer_manifest": [TransferEntry("Guitar_L.wav", "Guitar_L.wav", "Guitar_L")],
            "prepare_state": "ready",
            "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX,
            "project_name": "SplitSong",
        }
        assert win._persistence_ctrl is not None
        assert win._persistence_ctrl.restore_session_state(saved_data) is True
        restored = win.state.session
        assert restored is not None and restored.topology is topo
        assert restored.output_tracks[0].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)

        # Reset stale +4.0 dB fader and verify BatchManager._rehydrate_session preserves topology & rebalances split output
        src_tc.processor_results["bimodal_normalize"].data["fader_offset"] = 4.0
        out_tc.processor_results["bimodal_normalize"].data["fader_offset"] = 4.0
        mgr = BatchManager(win)
        batch_sess = mgr._rehydrate_session(saved_data)
        assert batch_sess.topology is topo
        BatchManager._rebalance_session_for_processor(batch_sess, CubaseDawProcessor(is_blank_project=True), saved_data)
        assert batch_sess.output_tracks[0].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0)
    finally:
        dispose_window(win)


def _assert_updating_in_place_chrome(ctrl: SessionAssemblyController, expected_reason: str = "") -> None:
    tabs = ctrl.page.right_tabs
    panel = ctrl.page.signal_flow_panel
    assert panel.stack.currentIndex() == 3
    assert panel.is_updating() is True
    assert panel.refresh_btn.isHidden()
    assert not panel.cancel_inline_btn.isHidden()
    assert panel.cancel_inline_btn.isEnabled()
    assert not panel.reset_all_btn.isEnabled()
    assert panel.stale_banner.isHidden()
    assert panel.balance_banner.isHidden()
    assert "updating" in panel.status_pill.text().lower()
    assert "#78b7ff" in panel.status_pill.styleSheet()
    assert panel.status_pill.isEnabled()
    assert is_tab_marked(tabs, 1) is True
    assert tab_marker_color(tabs, 1) == COLORS["information"]
    if expected_reason:
        assert expected_reason.lower() in tabs.tabToolTip(1).lower()
        assert expected_reason.lower() in panel.status_pill.toolTip().lower()


def test_phase3_debounced_auto_refresh_coalesces_burst_and_reverts_with_zero_workers(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rapid Phase 3 edits coalesce into 1 worker after 350 ms; reverting within 350 ms launches 0 workers."""
    from sessionprepgui.daw import signal_flow_controller as sf_mod

    state, ctrl, _pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    launched = [0]
    orig_start = sf_mod.SignalFlowWorker.start

    def _counting_start(self: sf_mod.SignalFlowWorker) -> None:
        launched[0] += 1
        orig_start(self)

    monkeypatch.setattr(sf_mod.SignalFlowWorker, "start", _counting_start)
    try:
        ctrl.signal_flow_ctrl.set_phase_active(True)
        # 1. Revert within 350 ms -> 0 workers launched, returns directly to Fresh
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_updating_in_place_chrome(ctrl, "Track routing changed")
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is True
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.page.signal_flow_panel.is_updating() is False
        _assert_fresh_surfaces(ctrl)
        assert launched[0] == 0

        # 2. Burst of 3 edits in Phase 3 -> coalesces into exactly 1 worker launch
        ctrl.unassign_tracks(["Kick2.wav"])
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_updating_in_place_chrome(ctrl, "Track routing changed")
        _pump_until_idle(qapp, ctrl)
        assert launched[0] == 1
        assert ctrl.page.signal_flow_panel.is_updating() is False
        _assert_fresh_surfaces(ctrl)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
    finally:
        ctrl.dispose()


def test_off_phase_deferral_flushes_immediately_on_phase3_entry_and_updates_setup_table(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off-phase edits launch 0 workers; Phase 3 entry flushes immediately via on_phase_entered and updates Setup Table."""
    from sessionprepgui.daw import signal_flow_controller as sf_mod

    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    launched = [0]
    table_refreshes = [0]
    ctrl.setup_table_refresh_requested.connect(lambda: table_refreshes.__setitem__(0, table_refreshes[0] + 1))
    orig_start = sf_mod.SignalFlowWorker.start

    def _counting_start(self: sf_mod.SignalFlowWorker) -> None:
        launched[0] += 1
        orig_start(self)

    monkeypatch.setattr(sf_mod.SignalFlowWorker, "start", _counting_start)
    try:
        # Phase 1/2 active (_phase_active=False): Gain Staging switch shows red stale with 0 workers
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()
        assert launched[0] == 0
        _assert_stale_surfaces_red(ctrl, "Gain Staging mode changed")

        # MainWindow Phase 3 entry sequence: set_phase_active(True, trigger=False) -> on_phase_entered()
        ctrl.signal_flow_ctrl.set_phase_active(True, trigger=False)
        ctrl.on_phase_entered()
        assert ctrl.signal_flow_ctrl.is_running() is True
        assert launched[0] == 0  # Paint-first 0 ms deferral keeps setCurrentIndex free of worker GIL contention
        _assert_updating_in_place_chrome(ctrl, "Gain Staging mode changed")
        qapp.processEvents()
        assert launched[0] == 1
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)
        assert "unity 0 db" in ctrl.page.signal_flow_panel.status_pill.text().lower()

        # Leaving Phase 3 mid-debounce stops timer and exits Updating into Red Stale fallback
        ctrl.unassign_tracks(["Kick2.wav"])
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is True
        ctrl.signal_flow_ctrl.set_phase_active(False)
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.page.signal_flow_panel.is_updating() is False
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
    finally:
        ctrl.dispose()


def test_cancel_button_and_escape_restore_red_stale_pause_daw_until_manual_refresh(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline Cancel and Escape stop in-place update, restore Red Stale, and pause auto-refresh until manual Refresh."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    state, ctrl, _pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    panel = ctrl.page.signal_flow_panel
    try:
        ctrl.signal_flow_ctrl.set_phase_active(True)
        # 1. Inline Cancel during debounce restores Red Stale & pauses auto-refresh for this DAW
        ctrl.unassign_tracks(["Kick2.wav"])
        _assert_updating_in_place_chrome(ctrl, "Track routing changed")
        panel.cancel_inline_btn.click()
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert panel.is_updating() is False
        assert not panel.refresh_btn.isHidden()
        assert panel.cancel_inline_btn.isHidden()
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

        # Subsequent edit while paused must NOT auto-refresh until user manually clicks Refresh
        state.gain_staging_mode = GAIN_STAGING_UNITY
        assert state.session is not None
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        ctrl.on_balance_mode_changed()
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.signal_flow_ctrl.is_running() is False
        _assert_stale_surfaces_red(ctrl, "Gain Staging mode changed")

        # Manual Refresh clears pause, runs in-place, and restores fresh state
        panel.refresh_btn.click()
        _assert_updating_in_place_chrome(ctrl)
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # 2. Escape key during in-place updating also cancels cleanly and restores Red Stale
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        _assert_updating_in_place_chrome(ctrl, "Track routing changed")
        panel.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert panel.is_updating() is False
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
    finally:
        ctrl.dispose()


def test_uncomputed_daw_never_auto_computes_until_first_signal_flow_tab_visit(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Computed-only gate: edits in Phase 3 do not compute an uncomputed DAW; first Signal Flow visit still computes."""
    state, ctrl, pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        # Clear computed signal_flow to simulate a fresh uncomputed DAW in Phase 3
        state.session.daw_state[pt.id].pop("signal_flow", None)
        ctrl.signal_flow_ctrl.sync_from_session()
        ctrl.page.right_tabs.setCurrentIndex(0)
        ctrl.signal_flow_ctrl.set_phase_active(True)

        # Routing & mode mutations must NOT launch any worker while graph is uncomputed
        ctrl.unassign_tracks(["Kick2.wav"])
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 0

        # First visit to Signal Flow tab computes via Initial Busy and populates the graph
        ctrl.page.right_tabs.setCurrentIndex(1)
        assert ctrl.signal_flow_ctrl.is_running() is True
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 1
        _pump_until_idle(qapp, ctrl)
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
        _assert_fresh_surfaces(ctrl)
    finally:
        ctrl.dispose()


def test_tab_switch_flushes_debounce_and_busy_blocker_defers_auto_refresh(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching to Signal Flow tab flushes pending debounce immediately; busy blockers suppress auto-refresh."""
    state, ctrl, _pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    try:
        ctrl.page.right_tabs.setCurrentIndex(0)
        ctrl.signal_flow_ctrl.set_phase_active(True)
        ctrl.unassign_tracks(["Kick2.wav"])
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is True
        ctrl.page.right_tabs.setCurrentIndex(1)
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.signal_flow_ctrl.is_running() is True
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # Busy blocker (Create / Fetch / Prepare running) suppresses auto-refresh cleanly
        ctrl.signal_flow_ctrl._is_busy_blocker = lambda: True
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is False
        assert ctrl.signal_flow_ctrl.is_running() is False
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
    finally:
        ctrl.dispose()


def test_multi_daw_switch_in_phase3_auto_refreshes_stale_target_immediately(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching DAW targets in Phase 3 immediately auto-refreshes a stale cached graph on the newly selected DAW."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        daws = state.config["config_presets"]["Default"]["daw_processors"]
        daws["cubase"]["cubase_enabled"] = True
        daws["cubase"]["cubase_enable_blank_project"] = True
        ctrl.configure_daw_processors()
        ctrl.populate_daw_combo("cubase_blank")
        cb_state = state.session.daw_state["cubase_blank"]
        cb_fid = cb_state["folders"][0]["id"]
        cb_state["assignments"] = {"Kick1.wav": cb_fid, "Kick2.wav": cb_fid}
        ctrl.sync_protools_ui_mode()
        ctrl.signal_flow_ctrl.compute_preview()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # Switch back to Pro Tools, activate Phase 3, change Gain Staging mode (auto-refreshes PT; Cubase becomes stale)
        ctrl.populate_daw_combo(pt.id)
        ctrl.signal_flow_ctrl.set_phase_active(True)
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.on_balance_mode_changed()
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)

        # Switch DAW combo to Cubase Blank in Phase 3 -> immediately auto-refreshes stale Cubase graph in place
        ctrl.populate_daw_combo("cubase_blank")
        assert ctrl.signal_flow_ctrl.is_running() is True
        _assert_updating_in_place_chrome(ctrl, "Gain Staging mode changed")
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)
        assert "unity 0 db" in ctrl.page.signal_flow_panel.status_pill.text().lower()
    finally:
        ctrl.dispose()


def test_first_visit_and_cached_error_non_loop_revert_on_phase_entered_and_recovery(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-visit and cached errors never loop, preserve _STACK_ERROR on Phase 3 re-entry, and recover on revert/fix/Retry."""
    from sessionprepgui.daw import signal_flow_controller as sf_mod

    state, ctrl, pt, rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    calls = [0]
    fail_flag = [True]
    orig_run = sf_mod.SignalFlowWorker._run_preview

    def _maybe_fail(self: sf_mod.SignalFlowWorker) -> Any:
        calls[0] += 1
        if fail_flag[0]:
            raise RuntimeError("Simulated corrupt template")
        return orig_run(self)

    monkeypatch.setattr(sf_mod.SignalFlowWorker, "_run_preview", _maybe_fail)
    try:
        # 1. First-visit error (no prior signal_flow): tab toggling must NOT retry in a loop
        state.session.daw_state[pt.id].pop("signal_flow", None)
        ctrl.signal_flow_ctrl.sync_from_session()
        ctrl.page.right_tabs.setCurrentIndex(0)
        ctrl.signal_flow_ctrl.set_phase_active(True)
        ctrl.page.right_tabs.setCurrentIndex(1)
        _pump_until_idle(qapp, ctrl)
        assert calls[0] == 1 and ctrl.page.signal_flow_panel.stack.currentIndex() == 2
        assert tab_marker_color(ctrl.page.right_tabs, 1) == COLORS["problems"]

        ctrl.page.right_tabs.setCurrentIndex(0)
        ctrl.page.right_tabs.setCurrentIndex(1)
        _pump_until_idle(qapp, ctrl)
        assert calls[0] == 1 and ctrl.page.signal_flow_panel.stack.currentIndex() == 2

        # Manual Retry clears failed fingerprint and populates cached graph
        fail_flag[0] = False
        ctrl.page.signal_flow_panel.retry_btn.click()
        _pump_until_idle(qapp, ctrl)
        assert calls[0] == 2 and ctrl.page.signal_flow_panel.stack.currentIndex() == 3
        _assert_fresh_surfaces(ctrl)

        # 2. Cached-graph error: on_phase_entered preserves _STACK_ERROR & error tooltip; revert restores valid cached graph
        fail_flag[0] = True
        ctrl.unassign_tracks(["Kick2.wav"])
        _pump_until_idle(qapp, ctrl)
        assert calls[0] == 3 and ctrl.page.signal_flow_panel.stack.currentIndex() == 2
        assert "failed" in ctrl.page.right_tabs.tabToolTip(1).lower()

        ctrl.signal_flow_ctrl.set_phase_active(False)
        ctrl.signal_flow_ctrl.set_phase_active(True, trigger=False)
        ctrl.on_phase_entered()
        _pump_until_idle(qapp, ctrl)
        assert calls[0] == 3 and ctrl.page.signal_flow_panel.stack.currentIndex() == 2
        assert "failed" in ctrl.page.right_tabs.tabToolTip(1).lower()

        # Reverting back to exact cached context restores _STACK_CONTENT + Fresh chrome
        ctrl.assign_tracks_to_folder(["Kick2.wav"], rf_id)
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
        _assert_fresh_surfaces(ctrl)

        # Fixing context after error recovers via auto-refresh when fingerprint changes
        ctrl.unassign_tracks(["Kick2.wav"])
        _pump_until_idle(qapp, ctrl)
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 2
        fail_flag[0] = False
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        ctrl.on_balance_mode_changed()
        _pump_until_idle(qapp, ctrl)
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
        _assert_fresh_surfaces(ctrl)
    finally:
        ctrl.dispose()


def test_set_stale_false_and_fetch_abort_never_strand_updating_state(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """set_stale(False) clears Updating chrome, and aborted/failed Fetch never strands Cancel or locked editors."""
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    panel = ctrl.page.signal_flow_panel
    try:
        ctrl.signal_flow_ctrl.set_bus_override("KIK", -5.0)
        _pump_until_idle(qapp, ctrl)
        panel.set_updating(True, reasons=("routing",), lock_editors=True)
        panel.set_stale(False)
        assert panel.is_updating() is False
        assert panel.cancel_inline_btn.isHidden()
        assert not panel.refresh_btn.isHidden()
        assert panel.reset_all_btn.isEnabled()
        assert all(s.isEnabled() for s in panel._spin_by_bus.values())
        assert all(b.isEnabled() for b in panel._row_reset_btns)

        # Simulate Fetch interrupting an in-place update then aborting with PRO_TOOLS_SESSION_OPEN
        from PySide6.QtWidgets import QMessageBox

        monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: QMessageBox.StandardButton.Ok)
        panel.set_updating(True, reasons=("routing",), lock_editors=True)
        ctrl.signal_flow_ctrl.cancel_preview(wait=False, restore_ui=False)
        assert panel.is_updating() is False

        class _FakeFetchWorker:
            _session = state.session
            _processor = pt

        ctrl.fetch_worker = _FakeFetchWorker()  # type: ignore[assignment]
        ctrl._on_daw_fetch_result(False, "PRO_TOOLS_SESSION_OPEN", None)
        assert panel.is_updating() is False
        assert panel.cancel_inline_btn.isHidden()
        assert not panel.refresh_btn.isHidden()
    finally:
        ctrl.dispose()


def test_graph_view_override_lock_live_scrub_tab_dot_and_post_cancel_focus(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Graph override dialog honors lock_editors, live scrub keeps updating dot, and Cancel restores Refresh focus."""
    from PySide6.QtWidgets import QDialog

    state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    panel = ctrl.page.signal_flow_panel
    try:
        dialog_opens = [0]
        monkeypatch.setattr(QDialog, "exec", lambda _self: (dialog_opens.__setitem__(0, dialog_opens[0] + 1), 0)[1])
        panel.set_updating(True, reasons=("routing",), lock_editors=True)
        panel._open_bus_override_dialog("KIK")
        assert dialog_opens[0] == 0
        panel.set_updating(False)

        # Override mutation during pending Phase 3 debounce keeps Updating chrome (never flashes Red Stale)
        ctrl.signal_flow_ctrl.set_phase_active(True)
        ctrl.unassign_tracks(["Kick2.wav"])
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is True
        ctrl.signal_flow_ctrl.set_bus_override("KIK", -4.0)
        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is True
        assert panel.is_updating() is True
        assert panel.stale_banner.isHidden()
        assert tab_marker_color(ctrl.page.right_tabs, 1) == COLORS["information"]
        _pump_until_idle(qapp, ctrl)

        # Live override scrub (lock_editors=False) keeps spinboxes live and preserves updating tab dot back at auto
        auto_db = float(state.session.daw_state[_pt.id]["signal_flow"]["nodes"]["KIK"]["auto_fader_db"])  # type: ignore[union-attr]
        ctrl.signal_flow_ctrl.compute_preview(silent=True, user_initiated=False, lock_editors=False)
        assert panel.is_updating() is True
        assert all(s.isEnabled() for s in panel._spin_by_bus.values())
        ctrl.signal_flow_ctrl.set_bus_override("KIK", auto_db)
        assert is_tab_marked(ctrl.page.right_tabs, 1) is True
        assert tab_marker_color(ctrl.page.right_tabs, 1) == COLORS["information"]

        # Cancel restores keyboard focus to Refresh when panel is visible
        ctrl.page.show()
        ctrl.page.right_tabs.setCurrentIndex(1)
        qapp.processEvents()
        panel.cancel_inline_btn.click()
        qapp.processEvents()
        assert panel.refresh_btn.hasFocus()
    finally:
        ctrl.page.close()
        ctrl.dispose()


def test_in_place_editor_locking_active_only_preservation_and_360px_narrow_updating_wrap(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-place Updating locks Reset + spinboxes + inline row reset, survives Active only, and wraps cleanly at 360 px."""
    state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    panel = ctrl.page.signal_flow_panel
    try:
        # Apply a manual override so both toolbar Reset and per-row inline ConfigResetButton exist
        ctrl.signal_flow_ctrl.set_bus_override("KIK", -5.0)
        _pump_until_idle(qapp, ctrl)
        assert panel.reset_all_btn.isEnabled()
        assert len(panel._row_reset_btns) >= 1
        assert all(b.isEnabled() for b in panel._row_reset_btns)
        assert all(s.isEnabled() for s in panel._spin_by_bus.values())

        # Enter Updating with lock_editors=True -> all row editors & Reset lock; Active only preserves Updating
        panel.set_updating(True, reasons=("routing",), lock_editors=True)
        assert panel.is_updating() is True
        assert not panel.reset_all_btn.isEnabled()
        assert all(not b.isEnabled() for b in panel._row_reset_btns)
        assert all(not s.isEnabled() for s in panel._spin_by_bus.values())

        panel.active_only_cb.setChecked(False)
        assert panel.is_updating() is True
        assert not panel.cancel_inline_btn.isHidden()
        assert "updating" in panel.status_pill.text().lower()
        assert all(not b.isEnabled() for b in panel._row_reset_btns)

        # Narrow 360 px controls-bar wrap in Updating mode: 3 rows, zero horizontal overflow (<= 340 px min)
        from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel

        narrow = SignalFlowPanel()
        narrow.show()
        try:
            narrow.show_graph(state.session.daw_state[_pt.id]["signal_flow"], staging_enabled=True)  # type: ignore[union-attr]
            narrow.set_updating(True, reasons=("routing",), lock_editors=True)
            narrow.resize(360, 600)
            qapp.processEvents()
            assert narrow.controls_bar.minimumSizeHint().width() <= 340
            assert narrow._cb_wrapped is True
            assert narrow._pill_wrapped is True
            assert narrow._ctrl_grid.getItemPosition(narrow._ctrl_grid.indexOf(narrow.cancel_inline_btn))[:2] == (0, 1)
            assert narrow._ctrl_grid.getItemPosition(narrow._ctrl_grid.indexOf(narrow._filter_rebal_group))[:2] == (1, 0)
            assert narrow._ctrl_grid.getItemPosition(narrow._ctrl_grid.indexOf(narrow.status_pill))[:2] == (2, 0)

            # Medium width (fits left controls on Row 0, pill wraps to Row 1); Wide width: single-row
            row0_left = (
                narrow.view_toggle.sizeHint().width()
                + narrow.cancel_inline_btn.sizeHint().width()
                + narrow.reset_all_btn.sizeHint().width()
                + narrow._filter_rebal_group.sizeHint().width()
            )
            medium_w = max(660, row0_left + 84)
            narrow.resize(medium_w, 600)
            qapp.processEvents()
            assert narrow._cb_wrapped is False
            assert narrow._pill_wrapped is True
            wide_w = max(960, medium_w + narrow.status_pill.sizeHint().width() + 80)
            narrow.resize(wide_w, 600)
            qapp.processEvents()
            assert narrow._cb_wrapped is False
            assert narrow._pill_wrapped is False
        finally:
            narrow.close()
            narrow.deleteLater()

        # Exiting Updating unlocks row editors & restores toolbar Reset
        panel.set_updating(False)
        assert panel.reset_all_btn.isEnabled()
        assert all(b.isEnabled() for b in panel._row_reset_btns)
        assert all(s.isEnabled() for s in panel._spin_by_bus.values())
    finally:
        ctrl.dispose()


def test_post_completion_drift_schedules_single_followup_auto_refresh(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If session state drifts before an in-flight worker completes in Phase 3, one follow-up refresh runs cleanly."""
    from sessionprepgui.daw.signal_flow_controller import SignalFlowWorker

    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    try:
        ctrl.signal_flow_ctrl.set_phase_active(True)
        # Simulate a completed worker whose launch preview_context was stale relative to live session
        old_ctx = {**ctrl.signal_flow_ctrl.current_preview_context(), "gain_staging_mode": GAIN_STAGING_UNITY}
        fake_graph = dict(state.session.daw_state[pt.id]["signal_flow"])

        worker = SignalFlowWorker(
            _ptxt,
            state.session,
            {},
            [],
            {},
            {},
            session_ref=state.session,
            processor_id=pt.id,
            preview_context=old_ctx,
            parent=ctrl.signal_flow_ctrl,
        )
        ctrl.signal_flow_ctrl._worker = worker
        with monkeypatch.context() as mp:
            mp.setattr(ctrl.signal_flow_ctrl, "sender", lambda: worker)
            ctrl.signal_flow_ctrl._on_worker_completed(fake_graph)

        assert ctrl.signal_flow_ctrl.is_auto_refresh_pending() is True
        _assert_updating_in_place_chrome(ctrl, "Gain Staging mode changed")
        _pump_until_idle(qapp, ctrl)
        _assert_fresh_surfaces(ctrl)
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == []
    finally:
        ctrl.dispose()


def test_fast_worker_completion_before_gui_delivery_stays_in_flight_and_blocks_duplicates_or_stale_overwrite(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that exits run() before Qt delivers its queued signal stays running, blocks duplicates, and cancels cleanly."""
    from sessionprepgui.daw import signal_flow_controller as sf_mod

    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    launched = [0]
    orig_start = sf_mod.SignalFlowWorker.start

    def _counting_start(self: sf_mod.SignalFlowWorker) -> None:
        launched[0] += 1
        orig_start(self)

    monkeypatch.setattr(sf_mod.SignalFlowWorker, "start", _counting_start)
    try:
        # 1. Force worker.run() to exit BEFORE Qt delivers its queued completed signal
        ctrl.signal_flow_ctrl.set_phase_active(True)
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.signal_flow_ctrl.compute_preview(user_initiated=False)
        worker = ctrl.signal_flow_ctrl._worker
        assert worker is not None and launched[0] == 1
        assert worker.wait(5000) is True
        assert worker.isRunning() is False

        # Still logically in-flight until GUI-thread slot runs -> no duplicate launch on flush/recheck
        assert ctrl.signal_flow_ctrl.is_running() is True
        ctrl.signal_flow_ctrl.flush_pending_auto_refresh()
        ctrl.signal_flow_ctrl.recheck_staleness()
        assert launched[0] == 1
        _pump_until_idle(qapp, ctrl)
        assert ctrl.signal_flow_ctrl.is_running() is False
        _assert_fresh_surfaces(ctrl)

        # 2. Stale mutation during post-run/pre-delivery window disconnects queued completed result
        ctrl.signal_flow_ctrl.set_phase_active(False)
        ctrl.signal_flow_ctrl.compute_preview(user_initiated=True)
        w2 = ctrl.signal_flow_ctrl._worker
        assert w2 is not None and w2.wait(5000) is True and w2.isRunning() is False
        ctrl.unassign_tracks(["Kick2.wav"])
        assert ctrl.signal_flow_ctrl.is_running() is False
        qapp.processEvents()
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
        assert ctrl.signal_flow_ctrl.active_graph_stale_reasons() == ["routing"]

        # 3. Mismatched terminal delivery, abnormal finished fallback, and start failure all clear _worker & UI
        w3 = sf_mod.SignalFlowWorker(
            _ptxt, state.session, {}, [], {}, {},
            session_ref=object(), processor_id=pt.id, parent=ctrl.signal_flow_ctrl,
        )
        ctrl.page.signal_flow_panel.set_updating(True, reasons=["routing"], lock_editors=True)
        ctrl.signal_flow_ctrl._worker = w3
        with monkeypatch.context() as mp:
            mp.setattr(ctrl.signal_flow_ctrl, "sender", lambda: w3)
            ctrl.signal_flow_ctrl._on_worker_completed({})
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert ctrl.page.signal_flow_panel.is_updating() is False
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

        ctrl.page.signal_flow_panel.set_updating(True, reasons=["routing"], lock_editors=True)
        ctrl.signal_flow_ctrl._worker = w3
        with monkeypatch.context() as mp:
            mp.setattr(ctrl.signal_flow_ctrl, "sender", lambda: w3)
            ctrl.signal_flow_ctrl._on_worker_finished()
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert ctrl.page.signal_flow_panel.is_updating() is False
        _assert_stale_surfaces_red(ctrl, "Track routing changed")

        with monkeypatch.context() as mp:
            def _boom(_self: sf_mod.SignalFlowWorker) -> None:
                raise RuntimeError("Simulated thread start error")

            mp.setattr(sf_mod.SignalFlowWorker, "start", _boom)
            with pytest.raises(RuntimeError, match="Simulated thread start error"):
                ctrl.signal_flow_ctrl.compute_preview(user_initiated=True)
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert ctrl.page.signal_flow_panel.is_updating() is False
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == 3
        _assert_stale_surfaces_red(ctrl, "Track routing changed")
    finally:
        ctrl.dispose()


def test_inline_updating_progress_bar_zero_shift_percentage_and_active_only_preservation(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flush 3 px inline progress bar adds 0 px height shift, tracks 0..99%, and survives Active only."""
    from sessionprepgui.daw.signal_flow_controller import _format_preview_progress
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel

    assert _format_preview_progress(35, 84, "Block 35/84") == "Summing signal flow \u2014 streaming block 35 / 84 (41%)\u2026"
    assert _format_preview_progress(84, 84, "Block 84/84") == "Summing signal flow \u2014 streaming block 84 / 84 (99%)\u2026"
    assert _format_preview_progress(12, 55, "DRUMS") == "Summing signal flow \u2014 evaluating 55 nodes (12 / 55) \u00b7 DRUMS\u2026"

    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    graph_dict = state.session.daw_state[pt.id]["signal_flow"]
    panel = SignalFlowPanel()
    panel.resize(960, 620)
    panel.show()
    try:
        panel.show_graph(graph_dict, staging_enabled=True)
        qapp.processEvents()
        bar = panel.updating_progress_bar
        assert bar.isVisible() is False
        wide_h_before = panel.controls_bar.height()

        panel.set_updating(True, reasons=("gain_staging_mode",), lock_editors=True)
        qapp.processEvents()
        assert bar.isVisible() is True
        assert bar.minimum() == 0 and bar.maximum() == 0  # indeterminate during debounce/init
        assert panel.controls_bar.height() == wide_h_before  # 0 px vertical shift
        assert bar.geometry().height() == 3
        assert bar.geometry().x() == 1
        assert bar.geometry().bottom() == panel.controls_bar.height() - 2
        assert panel.status_pill.text() == "\u27f3 Updating\u2026"

        msg = _format_preview_progress(35, 84, "Block 35/84")
        panel.set_updating_progress(35, 84, msg)
        qapp.processEvents()
        assert bar.maximum() == 84 and bar.value() == 35
        assert panel.status_pill.text() == "\u27f3 Updating\u2026 41%"
        assert "Gain Staging mode changed" in panel.status_pill.toolTip()
        assert "streaming block 35 / 84 (41%)" in panel.status_pill.toolTip()

        # Clamped to 99% at 84/84 until completion replaces the graph
        panel.set_updating_progress(84, 84, _format_preview_progress(84, 84, "Block 84/84"))
        assert panel.status_pill.text() == "\u27f3 Updating\u2026 99%"

        # Toggling Active only mid-refresh preserves progress bar value & % pill
        panel.active_only_cb.setChecked(False)
        qapp.processEvents()
        assert panel.is_updating() is True
        assert bar.isVisible() is True and bar.value() == 84
        assert panel.status_pill.text() == "\u27f3 Updating\u2026 99%"

        # Narrow 360 px resize keeps flush 3 px bar at bottom of wrapped controls_bar with 0 px shift
        panel.resize(360, 620)
        for _ in range(3):
            qapp.processEvents()
            if panel.layout() is not None:
                panel.layout().activate()
        narrow_h_updating = panel.controls_bar.height()
        assert narrow_h_updating > wide_h_before
        assert bar.geometry().height() == 3
        assert bar.geometry().bottom() == narrow_h_updating - 2
        panel.set_updating(False)
        for _ in range(2):
            qapp.processEvents()
        assert bar.isVisible() is False
        assert panel.controls_bar.height() == narrow_h_updating
    finally:
        panel.close()
        panel.deleteLater()
        ctrl.dispose()


def test_initial_busy_compute_shows_blue_tab_dot_and_sync_preserves_running_chrome(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initial _STACK_BUSY compute sets blue tab dot + Calculating %, and sync_from_session preserves running chrome."""
    from sessionprepgui.daw import signal_flow_controller as sf_mod

    # 1. Initial compute (_STACK_BUSY): blue tab dot must be ON and Calculating % must update
    state, ctrl, pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    panel = ctrl.page.signal_flow_panel
    try:
        with monkeypatch.context() as mp:
            mp.setattr(sf_mod.SignalFlowWorker, "start", lambda _self: None)
            state.session.daw_state[pt.id].pop("signal_flow", None)
            ctrl.signal_flow_ctrl.sync_from_session()
            ctrl.page.right_tabs.setCurrentIndex(0)
            ctrl.signal_flow_ctrl.set_phase_active(True)
            ctrl.page.right_tabs.setCurrentIndex(1)

            assert ctrl.signal_flow_ctrl.is_running() is True
            assert panel.stack.currentIndex() == 1
            assert is_tab_marked(ctrl.page.right_tabs, 1) is True
            assert tab_marker_color(ctrl.page.right_tabs, 1) == COLORS["information"]
            assert panel.status_pill.text() == "Calculating\u2026"

            w_init = ctrl.signal_flow_ctrl._worker
            assert w_init is not None
            mp.setattr(ctrl.signal_flow_ctrl, "sender", lambda: w_init)
            ctrl.signal_flow_ctrl._on_worker_progress(
                35, 84, "Summing signal flow \u2014 streaming block 35 / 84 (41%)\u2026",
            )
            assert panel.status_pill.text() == "Calculating\u2026 41%"
            assert panel.status_pill.isEnabled() is True
            assert "streaming block 35 / 84 (41%)" in panel.status_pill.toolTip()
            assert panel.busy_bar.maximum() == 84 and panel.busy_bar.value() == 35

            # Resizing during initial busy after a prior graph must NOT clobber Calculating % with stale pill text
            panel.resize(700, 500)
            qapp.processEvents()
            assert panel.status_pill.text() == "Calculating\u2026 41%"

            # Concurrent sync_from_session while initial compute is running must NOT clear blue dot
            ctrl.signal_flow_ctrl.sync_from_session()
            assert is_tab_marked(ctrl.page.right_tabs, 1) is True
            assert tab_marker_color(ctrl.page.right_tabs, 1) == COLORS["information"]
            ctrl.signal_flow_ctrl.cancel_preview(restore_ui=True)
    finally:
        ctrl.dispose()

    # 2. In-place refresh: worker.progress drives inline bar + sync_from_session never wipes updating chrome
    p2_dir = tmp_path / "p2"
    p2_dir.mkdir()
    state2, ctrl2, _pt2, _rf2, _ptxt2 = _make_two_track_env(qapp, p2_dir, monkeypatch)
    assert state2.session is not None
    panel2 = ctrl2.page.signal_flow_panel
    try:
        with monkeypatch.context() as mp:
            mp.setattr(sf_mod.SignalFlowWorker, "start", lambda _self: None)
            ctrl2.signal_flow_ctrl.set_phase_active(True)
            panel2.refresh_btn.click()
            assert ctrl2.signal_flow_ctrl.is_running() is True
            assert panel2.is_updating() is True
            assert panel2.updating_progress_bar.isHidden() is False
            assert tab_marker_color(ctrl2.page.right_tabs, 1) == COLORS["information"]

            w_ref = ctrl2.signal_flow_ctrl._worker
            assert w_ref is not None
            mp.setattr(ctrl2.signal_flow_ctrl, "sender", lambda: w_ref)
            ctrl2.signal_flow_ctrl._on_worker_progress(
                21, 84, "Summing signal flow \u2014 streaming block 21 / 84 (25%)\u2026",
            )
            assert panel2.updating_progress_bar.maximum() == 84 and panel2.updating_progress_bar.value() == 21
            assert panel2.status_pill.text() == "\u27f3 Updating\u2026 25%"

            ctrl2.signal_flow_ctrl.sync_from_session()
            assert panel2.is_updating() is True
            assert panel2.updating_progress_bar.isHidden() is False
            assert tab_marker_color(ctrl2.page.right_tabs, 1) == COLORS["information"]
            ctrl2.signal_flow_ctrl.cancel_preview(restore_ui=True)
    finally:
        ctrl2.dispose()


def test_phase3_entry_avoids_stale_rerender_dedupes_context_and_cancels_prestart_on_leave(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 3 entry performs 0 stale show_graph calls, 1 _preview_context call, and cancels unstarted workers on leave."""
    from sessionprepgui.daw import signal_flow_controller as sf_mod

    state, ctrl, _pt, _rf_id, _ptxt = _make_two_track_env(qapp, tmp_path, monkeypatch)
    assert state.session is not None
    launched = [0]
    show_calls = [0]
    ctx_calls = [0]
    orig_start = sf_mod.SignalFlowWorker.start
    orig_show = ctrl.page.signal_flow_panel.show_graph
    orig_ctx = ctrl.signal_flow_ctrl._preview_context

    monkeypatch.setattr(
        sf_mod.SignalFlowWorker,
        "start",
        lambda self: (launched.__setitem__(0, launched[0] + 1), orig_start(self))[1],
    )
    monkeypatch.setattr(
        ctrl.page.signal_flow_panel,
        "show_graph",
        lambda *a, **kw: (show_calls.__setitem__(0, show_calls[0] + 1), orig_show(*a, **kw))[1],
    )
    monkeypatch.setattr(
        ctrl.signal_flow_ctrl,
        "_preview_context",
        lambda *a, **kw: (ctx_calls.__setitem__(0, ctx_calls[0] + 1), orig_ctx(*a, **kw))[1],
    )
    try:
        # Simulate off-phase Gain Staging switch + dirty leaf metadata
        state.gain_staging_mode = GAIN_STAGING_UNITY
        state.session.set_gain_staging_mode(GAIN_STAGING_UNITY)
        apply_group_gains(state.session, linked_groups=set(), headroom_db=6.0, anchor=None, allow_disk_reload=False)
        ctrl.signal_flow_ctrl.mark_leaf_metadata_dirty()
        ctrl.on_balance_mode_changed()

        show_calls[0] = 0
        ctx_calls[0] = 0
        launched[0] = 0

        # Enter Phase 3: 0 redundant stale show_graph rebuilds, 1 _preview_context call, 0 sync thread starts
        ctrl.signal_flow_ctrl.set_phase_active(True, trigger=False)
        ctrl.on_phase_entered()
        assert show_calls[0] == 0
        assert ctx_calls[0] == 1
        assert launched[0] == 0
        assert ctrl.signal_flow_ctrl.is_running() is True
        _assert_updating_in_place_chrome(ctrl, "Gain Staging mode changed")

        # Leaving Phase 3 BEFORE the 0 ms deferred start fires cancels cleanly with 0 workers started
        ctrl.signal_flow_ctrl.set_phase_active(False)
        qapp.processEvents()
        assert launched[0] == 0
        assert ctrl.signal_flow_ctrl.is_running() is False
        assert ctrl.page.signal_flow_panel.is_updating() is False
        assert ctrl.page.signal_flow_panel.updating_progress_bar.isHidden() is True
        _assert_stale_surfaces_red(ctrl, "Gain Staging mode changed")

        # Re-entering Phase 3 and letting the event loop tick launches once and renders fresh graph once
        show_calls[0] = 0
        ctrl.signal_flow_ctrl.set_phase_active(True, trigger=False)
        ctrl.on_phase_entered()
        assert show_calls[0] == 0
        qapp.processEvents()
        assert launched[0] == 1
        _pump_until_idle(qapp, ctrl)
        assert show_calls[0] == 1
        _assert_fresh_surfaces(ctrl)
    finally:
        ctrl.dispose()


def test_phase1_gain_staging_switch_defers_phase2_reports_and_updates_setup_tooltips_in_place(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 1 Gain Staging switch skips hidden Phase 2 HTML & Setup Table rebuilds while updating [R] tooltips in place."""
    from sessionpreplib.audio import discover_track
    from sessionpreplib.models import GAIN_STAGING_OFF, RepairRecipe, TransferEntry
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        win._ensure_phase2()
        win._ensure_phase3()
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        wav = src_dir / "Bass.wav"
        sf.write(str(wav), _sustained_tone(48000, 0.25, 0.15), 48000, subtype="PCM_24")

        tc = discover_track(str(wav))
        tc.repair_recipe = RepairRecipe(dc_remove=True)
        session = SessionContext(
            tracks=[tc],
            output_tracks=[tc],
            transfer_manifest=[TransferEntry(entry_id="e1", output_filename="Bass.wav", daw_track_name="Bass")],
            config=win.state.flat_config(),
            prepare_state="ready",
        )
        win.state.session = session
        win.state.summary = {"tracks": [], "detectors": {}}
        win.state.current_track = tc
        win.track_table_controller.populate_setup_table()
        assert win.daw_controller.page.setup_table.rowCount() == 1
        assert "non-destructively" in win.daw_controller.page.setup_table.item(0, 2).toolTip()

        # Stay on Phase 1 (Phase 2 & Phase 3 inactive)
        win._phase_tabs.setCurrentIndex(0)
        qapp.processEvents()
        summary_renders = [0]
        file_renders = [0]
        setup_rebuilds = [0]
        orig_sum = win.detail_controller._summary_view.present_summary
        orig_file = win.detail_controller._file_report.present_track
        orig_pop = win.track_table_controller.populate_setup_table

        monkeypatch.setattr(
            win.detail_controller._summary_view,
            "present_summary",
            lambda *a, **kw: (summary_renders.__setitem__(0, summary_renders[0] + 1), orig_sum(*a, **kw))[1],
        )
        monkeypatch.setattr(
            win.detail_controller._file_report,
            "present_track",
            lambda *a, **kw: (file_renders.__setitem__(0, file_renders[0] + 1), orig_file(*a, **kw))[1],
        )
        monkeypatch.setattr(
            win.track_table_controller,
            "populate_setup_table",
            lambda *a, **kw: (setup_rebuilds.__setitem__(0, setup_rebuilds[0] + 1), orig_pop(*a, **kw))[1],
        )

        # Switch Gain Staging mode while on Phase 1 -> 0 hidden HTML renders, 0 Setup Table rebuilds, tooltip updated!
        strip_refreshes = [0]
        orig_strip = win.daw_controller.strip_ctrl.refresh_setup_table_cells
        monkeypatch.setattr(
            win.daw_controller.strip_ctrl,
            "refresh_setup_table_cells",
            lambda: (strip_refreshes.__setitem__(0, strip_refreshes[0] + 1), orig_strip())[1],
        )

        win.analysis_controller.set_gain_staging_mode(GAIN_STAGING_OFF)
        assert summary_renders[0] == 0
        assert file_renders[0] == 0
        assert setup_rebuilds[0] == 0
        assert strip_refreshes[0] == 0
        assert win.daw_controller.strip_ctrl._cells_dirty is True
        assert "Gain Staging is Off" in win.daw_controller.page.setup_table.item(0, 2).toolTip()

        # Switching to Phase 2 flushes deferred Summary & File report renders automatically once
        win._phase_tabs.setCurrentIndex(1)
        qapp.processEvents()
        assert summary_renders[0] == 1
        assert file_renders[0] == 1

        # Entering Phase 3 flushes deferred Strip Silence post-gain cells without rebuilding Setup Table rows
        win._phase_tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert setup_rebuilds[0] == 0
        assert strip_refreshes[0] == 1
        assert win.daw_controller.strip_ctrl._cells_dirty is False
    finally:
        dispose_window(win)


