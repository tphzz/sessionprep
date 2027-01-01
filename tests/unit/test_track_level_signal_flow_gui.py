"""Unit tests for Phase 3 pure 6-col Left Setup Table, TIER 0 · AUDIO TRACKS, and upgraded Graph View leaf cards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QTabWidget, QTableWidget, QWidget

from sessionprepgui.daw.page import SessionAssemblyPage
from sessionprepgui.daw.signal_flow_controller import SignalFlowController
from sessionprepgui.daw.signal_flow_graph_view import SignalFlowGraphView, _card_metric_lines, _role_badge
from sessionprepgui.daw.signal_flow_leaf import (
    LeafRenderContext,
    LeafTrackMeta,
    TIER0_TOGGLE_ROLE,
    UNASSIGNED_LEAF_ROLE,
    build_leaf_track_metadata,
    graph_leaf_fader_shift_db,
    is_graph_gain_staging_off,
    lookup_leaf_meta,
    resolve_col3_header,
    resolve_leaf_pre_gain,
)
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
from sessionprepgui.state import WorkspaceState
from sessionprepgui.theme import COLORS, FILE_COLOR_PEAK_CAPPED, FILE_COLOR_RMS_TARGET
from sessionprepgui.tracks.table_controller import TrackTableController
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.models import ProcessorResult, RepairRecipe, SessionContext, TrackContext, TransferEntry
from sessionpreplib.signal_flow import (
    LeafAudioInput,
    MixerSession,
    MixerTrack,
    build_signal_flow,
    compute_signal_flow_graph_layout,
)
from tests.unit.qt_helpers import dispose_window


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _sample_two_leaf_graph(*, leaf_shift_db: float = 0.0, gs_mode: str = "preserve_mix") -> dict[str, Any]:
    return {
        "target_peak_db": -6.0,
        "target_rms_db": -18.0,
        "pan_law_db": -3.0,
        "dbfs_convention": "standard",
        "topological_order": ["Kick_In", "Bass_DI", "KIK", "EB", "Master"],
        "preview_context": {"gain_staging_mode": gs_mode},
        "balance_validation": {
            "status": "converged_shifted" if abs(leaf_shift_db) >= 0.05 else "verified",
            "leaf_fader_shift_db": leaf_shift_db,
            "summary": (
                "Gain staging off (0 buses staged)"
                if gs_mode == "off"
                else ("Unity-fader staging: 1 staged" if gs_mode == "unity" else "File-level balance verified")
            ),
        },
        "edges": [
            {"source": "Kick_In", "target": "KIK", "bus_name": "KIK", "kind": "main"},
            {"source": "Bass_DI", "target": "EB", "bus_name": "EB", "kind": "main"},
            {"source": "KIK", "target": "Master", "bus_name": "Master", "kind": "main"},
            {"source": "EB", "target": "Master", "bus_name": "Master", "kind": "main"},
        ],
        "nodes": {
            "Kick_In": {
                "track_name": "Kick_In", "track_type": "Audio", "format": "Mono",
                "classification": "Peak", "governing": "Peak",
                "pre_insert_peak_db": -1.8, "pre_insert_rms_db": -16.2,
                "clip_gain_db": -4.2, "leaf_trim_db": 0.0, "baked_gain_db": 0.0,
                "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.4,
                "recommended_fader_db": 4.2 + leaf_shift_db,
                "post_fader_peak_db": -1.8 + leaf_shift_db, "post_fader_rms_db": -16.2 + leaf_shift_db,
                "net_gain_delta_db": leaf_shift_db,
            },
            "Bass_DI": {
                "track_name": "Bass_DI", "track_type": "Audio", "format": "Mono",
                "classification": "RMS", "governing": "RMS",
                "pre_insert_peak_db": -9.5, "pre_insert_rms_db": -19.5,
                "clip_gain_db": 1.5, "leaf_trim_db": 0.0, "baked_gain_db": 0.0,
                "pre_fader_peak_db": -8.0, "pre_fader_rms_db": -18.0,
                "recommended_fader_db": -1.5 + leaf_shift_db,
                "post_fader_peak_db": -9.5 + leaf_shift_db, "post_fader_rms_db": -19.5 + leaf_shift_db,
                "net_gain_delta_db": leaf_shift_db,
            },
            "KIK": {
                "track_name": "KIK", "track_type": "RoutingFolder", "format": "Stereo",
                "classification": "Peak", "governing": "Peak", "staged": False,
                "pre_insert_peak_db": -1.8, "pre_insert_rms_db": -16.2,
                "pre_fader_peak_db": -1.8, "pre_fader_rms_db": -16.2,
                "recommended_fader_db": 0.0, "post_fader_peak_db": -1.8, "post_fader_rms_db": -16.2,
                "net_gain_delta_db": 0.0, "upstream_tracks": ["Kick_In"],
            },
            "EB": {
                "track_name": "EB", "track_type": "RoutingFolder", "format": "Stereo",
                "classification": "RMS", "governing": "RMS", "staged": True,
                "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
                "recommended_trim_db": 1.5, "recommended_fader_db": -1.5, "auto_fader_db": -1.5,
                "pre_insert_peak_db": -9.5, "pre_insert_rms_db": -19.5,
                "pre_fader_peak_db": -8.0, "pre_fader_rms_db": -18.0,
                "post_fader_peak_db": -9.5, "post_fader_rms_db": -19.5,
                "net_gain_delta_db": 0.0, "upstream_tracks": ["Bass_DI"],
            },
            "Master": {
                "track_name": "Master", "track_type": "Master", "format": "Stereo",
                "classification": "Peak", "governing": None, "staged": False,
                "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.0,
                "post_fader_peak_db": -6.0, "post_fader_rms_db": -18.0,
                "net_gain_delta_db": 0.0, "upstream_tracks": ["KIK", "EB"],
            },
        },
    }


def test_setup_table_pure_six_columns_preserves_repaired_badge_and_hides_strip_only_on_basic() -> None:
    _qapp()
    page = SessionAssemblyPage()
    track_table = QTableWidget(0, 8)
    try:
        assert not hasattr(page, "setup_footer_label")
        assert page.setup_table.columnCount() == 6
        assert [page.setup_table.horizontalHeaderItem(c).text() for c in range(6)] == [
            "Track Name", "\u2713", "File", "Ch", "Group", "Strip",
        ]
        for mode in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
            page.set_daw_mode(mode)
            assert page.setup_table.isColumnHidden(5) is False
        page.set_daw_mode("basic")
        assert page.setup_table.isColumnHidden(5) is True
        page.set_daw_mode("cubase")

        tc = TrackContext(
            filename="Bass_DI.wav", filepath="D:/Bass_DI.wav", audio_data=None,
            samplerate=48000, channels=1, total_samples=48000, bitdepth="24", subtype="PCM_24", duration_sec=1.0,
            group="EB", repair_recipe=RepairRecipe(dc_remove=True),
        )
        session = SessionContext(
            tracks=[tc], output_tracks=[tc], config={},
            transfer_manifest=[TransferEntry("e1", "Bass_DI.wav", "Bass_DI", group="EB")],
            daw_state={"cb": {"assignments": {"e1": "f_eb"}}},
        )
        state = WorkspaceState()
        state.session = session
        state.active_daw_processor = SimpleNamespace(id="cb")
        ctrl = TrackTableController(state, SimpleNamespace(), track_table=track_table, setup_table=page.setup_table)
        ctrl.populate_setup_table()

        assert page.setup_table.rowCount() == 1
        assert page.setup_table.item(0, 0).text() == "Bass_DI"
        assert page.setup_table.item(0, 1).text() == "\u2713"
        assert page.setup_table.item(0, 2).text() == "Bass_DI.wav  [R]"
        assert "repaired" in page.setup_table.item(0, 2).toolTip().lower()
        assert page.setup_table.item(0, 3).text() == "1"
        assert page.setup_table.item(0, 4).text() == "EB"
    finally:
        dispose_window(track_table)
        dispose_window(page)


def test_tier0_audio_tracks_default_expanded_click_and_keyboard_collapse_with_persistence() -> None:
    _qapp()
    panel = SignalFlowPanel()
    tabs = QTabWidget()
    tabs.addTab(QWidget(), "Routing")
    tabs.addTab(panel, "Signal Flow")
    state = WorkspaceState()
    pt_a = ProToolsDawProcessor(instance_index=0, instance_group="Mix", instance_name="A")
    pt_b = ProToolsDawProcessor(instance_index=1, instance_group="Mix", instance_name="B")
    state.session = SessionContext(tracks=[], output_tracks=[], config={}, transfer_manifest=[])
    state.active_daw_processor = pt_a
    sf_ctrl = SignalFlowController(
        state, panel, tabs,
        get_pt_options=lambda: {"gain_mode": "clip_gain_and_fader", "stage_bus_faders": True, "fader_ceiling_db": 12.0},
    )
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        graph = _sample_two_leaf_graph()
        sf_ctrl._show_panel_graph(pt_a.id, graph, {"gain_mode": "clip_gain_and_fader"}, staging_enabled=True)

        assert [panel.table.horizontalHeaderItem(c).text() for c in range(11)] == [
            "Node", "Cut", "Governs", "In (Pk / RMS)", "Pre-Gain / Clip", "To Inserts",
            "Fader", "Out (Pk / RMS)", "Net \u0394 (dB)", "Outlier", "Feeders / Notes",
        ]
        assert panel.is_tier0_collapsed() is False
        t0_item = panel.table.item(0, 0)
        assert t0_item is not None and t0_item.data(Qt.ItemDataRole.UserRole) == TIER0_TOGGLE_ROLE
        assert "\u25be TIER 0 \u00b7 AUDIO TRACKS" in t0_item.text()
        assert "2 active \u00b7 each nets 0.0 dB" in t0_item.text()
        assert panel.table.isRowHidden(1) is False and panel.table.isRowHidden(2) is False
        assert panel.table.item(1, 0).text() == "Kick_In" and panel.table.item(1, 2).text() == "Peak"
        assert panel.table.item(2, 0).text() == "Bass_DI" and panel.table.item(2, 2).text() == "RMS"

        # 1-click on row 0 collapses TIER 0 with Peak/RMS summary and persists for pt_a
        panel._on_table_cell_clicked(0, 0)
        assert panel.is_tier0_collapsed() is True
        assert panel.table.isRowHidden(1) is True and panel.table.isRowHidden(2) is True
        assert "\u25b8 TIER 0 \u00b7 AUDIO TRACKS" in panel.table.item(0, 0).text()
        assert "1 Peak \u00b7 1 RMS" in panel.table.item(0, 0).text()

        # Space claims ShortcutOverride on row 0 and toggles back open; Enter collapses again
        panel.table.setCurrentCell(0, 0)
        sp_ovr = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        assert panel.table.event(sp_ovr) is True and sp_ovr.isAccepted()
        panel.table.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
        assert panel.is_tier0_collapsed() is False
        panel.table.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        assert panel.is_tier0_collapsed() is True

        # Per-(session, daw_id) persistence survives real on_daw_processor_changed() switches
        state.active_daw_processor = pt_b
        sf_ctrl.on_daw_processor_changed()
        sf_ctrl._show_panel_graph(pt_b.id, graph, {"gain_mode": "clip_gain_and_fader"}, staging_enabled=True)
        assert panel.is_tier0_collapsed() is False
        state.active_daw_processor = pt_a
        sf_ctrl.on_daw_processor_changed()
        sf_ctrl._show_panel_graph(pt_a.id, graph, {"gain_mode": "clip_gain_and_fader"}, staging_enabled=True)
        assert panel.is_tier0_collapsed() is True
        sf_ctrl.clear_workspace()
        assert sf_ctrl._tier0_collapsed == {}
    finally:
        sf_ctrl.dispose()
        dispose_window(tabs)


def test_tier0_active_only_unassigned_stage_bus_off_and_edge_case_rows() -> None:
    _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        graph = _sample_two_leaf_graph(leaf_shift_db=-2.5)
        graph["nodes"]["SkipTrk"] = {
            "track_name": "SkipTrk", "track_type": "Audio", "format": "Mono",
            "classification": "Peak", "governing": "Peak",
            "pre_insert_peak_db": -2.0, "pre_insert_rms_db": -16.0,
            "clip_gain_db": 0.0, "recommended_fader_db": 0.0,
            "pre_fader_peak_db": -2.0, "post_fader_peak_db": -2.0, "net_gain_delta_db": 0.0,
        }
        graph["nodes"]["BakedTrk"] = {
            "track_name": "BakedTrk", "track_type": "Audio", "format": "Stereo",
            "classification": "RMS", "governing": "RMS",
            "pre_insert_peak_db": -6.0, "pre_insert_rms_db": -18.0,
            "clip_gain_db": 0.0, "baked_gain_db": 4.0, "recommended_fader_db": -4.0,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.0,
            "post_fader_peak_db": -10.0, "post_fader_rms_db": -22.0, "net_gain_delta_db": 0.0,
        }
        graph["nodes"]["ErrTrk"] = {
            "track_name": "ErrTrk", "track_type": "Audio", "format": "Mono",
            "classification": "Error", "non_finite_error": "Non-finite samples",
        }
        graph["topological_order"] = ["Kick_In", "Bass_DI", "SkipTrk", "BakedTrk", "ErrTrk", "KIK", "EB", "Master"]
        meta = {
            "Kick_In": LeafTrackMeta("Kick_In", "Kick_In.wav", 1, "KIK", "KIK", True, True, "Force On \u00b7 5", governing_override="RMS"),
            "SkipTrk": LeafTrackMeta("SkipTrk", "SkipTrk.wav", 1, "FX", "KIK", True, governing_override="Skip"),
            "BakedTrk": LeafTrackMeta("BakedTrk", "BakedTrk.wav", 2, "SYN", "EB", True, legacy_baked=True, baked_gain_db=4.0),
        }
        unassigned = (
            LeafTrackMeta("Unused_Vox", "Unused_Vox.wav", 1, "VOX", "", assigned=False, raw_peak_db=-8.0, raw_rms_db=-20.0, planned_pre_db=2.0, planned_fader_db=-2.0),
        )

        # Active only checked + stage_bus_faders=False still shows TIER 0 tracks and hides unassigned
        panel.show_graph(graph, staging_enabled=False, leaf_meta=meta, unassigned_leaves=unassigned)
        assert "Kick_In" in panel._row_by_node and "Unused_Vox" not in panel._row_by_node
        kick_r = panel._row_by_node["Kick_In"]
        assert panel.table.item(kick_r, 2).text() == "RMS"  # manual Phase 2 override wins over solver Peak
        assert "[R] Repaired WAV" in panel.table.item(kick_r, 10).text()
        assert "Strip: Force On \u00b7 5" in panel.table.item(kick_r, 10).text()
        assert "headroom shift" in panel.table.item(kick_r, 6).toolTip()
        assert panel.table.item(kick_r, 6).foreground().color().name().lower() == COLORS["information"]

        skip_r = panel._row_by_node["SkipTrk"]
        assert panel.table.item(skip_r, 2).text() == "\u2014"
        assert panel.table.item(skip_r, 3).foreground().color().name().lower() != COLORS["attention"]

        baked_r = panel._row_by_node["BakedTrk"]
        assert panel.table.item(baked_r, 3).text() == "-6.0 / -18.0"
        assert panel.table.item(baked_r, 4).text() == "0.0 dB (baked)"

        err_r = panel._row_by_node["ErrTrk"]
        assert panel.table.item(err_r, 2).text() == "Error"
        assert panel.table.item(err_r, 8).text() == "Error"

        # Unchecking Active only appends dimmed unassigned row; clicking it clears prior path trace & graph selection
        panel.active_only_cb.setChecked(False)
        u_rows = [
            r for r in range(panel.table.rowCount())
            if panel.table.item(r, 0) and panel.table.item(r, 0).data(Qt.ItemDataRole.UserRole) == UNASSIGNED_LEAF_ROLE
        ]
        assert len(u_rows) == 1
        assert panel.table.item(u_rows[0], 0).text() == "Unused_Vox"
        assert "Unassigned" in panel.table.item(u_rows[0], 10).text()
        panel.table.selectRow(panel._row_by_node["Kick_In"])
        assert not panel.path_bar.isHidden() and panel._selected_node == "Kick_In"
        panel.table.selectRow(u_rows[0])
        assert panel.path_bar.isHidden() and panel._selected_node is None and panel.graph_view._selected_node is None

        # Gain Staging Off suppresses Governs and hot amber In highlights
        off_graph = _sample_two_leaf_graph(gs_mode="off")
        panel.show_graph(off_graph, staging_enabled=True)
        k_off = panel._row_by_node["Kick_In"]
        assert panel.table.item(k_off, 2).text() == "\u2014"
        assert panel.table.item(k_off, 3).foreground().color().name().lower() == COLORS["metadata"]
        assert panel.table.item(k_off, 4).text() == "0.0 dB"
        assert panel.table.item(k_off, 6).text() == "0.0 dB (fixed)"
    finally:
        dispose_window(panel)


def test_all_seven_daws_dynamic_col3_headers_and_tier0_graph_tags() -> None:
    expected_headers = [
        ("protools", "clip_gain_and_fader", "", "Slot A Trim / Clip"),
        ("cubase", "clip_gain_and_fader", "", "Pre-Gain / Clip"),
        ("cubase", "trim_and_fader", "", "Pre-Gain"),
        ("dawproject", "clip_gain_and_fader", "", "Slot 1 Trim / Clip"),
        ("dawproject", "trim_and_fader", "", "Slot 1 Trim"),
        ("reaper", "clip_gain_and_fader", "", "Slot 1 Trim / Item"),
        ("reaper", "trim_and_fader", "", "Slot 1 Trim"),
        ("logic", "clip_gain_and_fader", "", "Slot 1 Trim / Region"),
        ("logic", "trim_and_fader", "", "Slot 1 Trim"),
        ("studiopro", "clip_gain_and_fader", "input_fx", "InputFX / Clip"),
        ("studiopro", "clip_gain_and_fader", "mixtool", "Slot 1 / Clip"),
        ("studiopro", "trim_and_fader", "input_fx", "Pre-Insert Trim"),
        ("ardour", "clip_gain_and_fader", "", "Input Trim / Region"),
        ("ardour", "trim_and_fader", "", "Input Trim"),
    ]
    for mode, gm, tp, want in expected_headers:
        assert resolve_col3_header(mode, gm, tp) == want

    cases = [
        ("protools", "clip_gain_and_fader", "", {"clip_gain_db": -3.2}, "CG", "-3.2 dB (CG)"),
        ("cubase", "trim_and_fader", "", {"leaf_trim_db": -3.2}, "Pre", "-3.2 dB (Pre)"),
        ("dawproject", "trim_and_fader", "", {"leaf_trim_db": 2.4}, "S1", "+2.4 dB (S1)"),
        ("reaper", "clip_gain_and_fader", "", {"clip_gain_db": 1.8}, "IG", "+1.8 dB (IG)"),
        ("logic", "clip_gain_and_fader", "", {"clip_gain_db": -3.6}, "RG", "-3.6 dB (RG)"),
        ("studiopro", "trim_and_fader", "input_fx", {"leaf_trim_db": -2.0}, "InFX", "-2.0 dB (InFX)"),
        ("studiopro", "trim_and_fader", "mixtool", {"leaf_trim_db": -2.0}, "Mxt", "-2.0 dB (Mxt)"),
        ("ardour", "clip_gain_and_fader", "", {"clip_gain_db": -1.5}, "RG", "-1.5 dB (RG)"),
        ("ardour", "trim_and_fader", "", {"leaf_trim_db": -1.5}, "Trim", "-1.5 dB (Trim)"),
    ]
    for mode, gm, tp, node, want_tag, want_tbl in cases:
        tag, _sv, tbl_txt, _col, _bold, _tip = resolve_leaf_pre_gain(
            node, None, daw_mode=mode, gain_mode=gm, trim_plugin=tp,
        )
        assert tag == want_tag and tbl_txt == want_tbl


def test_graph_view_upgraded_leaf_cards_and_bidirectional_tier0_selection_sync() -> None:
    _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        graph = _sample_two_leaf_graph()
        meta = {
            "Kick_In": LeafTrackMeta("Kick_In", "Kick_In.wav", 1, "KIK", "KIK", True, True, "Auto (On) \u00b7 14"),
        }
        panel.show_graph(graph, staging_enabled=True, leaf_meta=meta)

        gview: SignalFlowGraphView = panel.graph_view
        kick_card = gview._card_items["Kick_In"]
        bass_card = gview._card_items["Bass_DI"]
        assert kick_card.layout_node.height == pytest.approx(92.0)
        assert kick_card._badge_txt == "Peak" and kick_card._badge_col == FILE_COLOR_PEAK_CAPPED.name()
        assert bass_card._badge_txt == "RMS" and bass_card._badge_col == FILE_COLOR_RMS_TARGET.name()
        assert [lbl for lbl, _v, _c in kick_card._lines] == ["In", "CG", "Ins", "Net"]
        assert kick_card._lines[0][1] == "-1.8 / -16.2" and kick_card._lines[0][2] == COLORS["attention"]
        assert "-4.2 \u00b7 Fdr +4.2" in kick_card._lines[1][1]
        assert kick_card._lines[2][1] == "-6.0 / -20.4" and kick_card._lines[2][2] == COLORS["clean"]
        assert kick_card._lines[3][1] == "0.0 dB \u2713" and kick_card._lines[3][2] == COLORS["clean"]
        assert kick_card.toolTip() == ""
        exp_txt = kick_card.explanation_plain_text()
        assert "[R] Repaired WAV" in exp_txt and "Strip Silence: Auto (On) \u00b7 14" in exp_txt

        # Gain Staging Off leaf badge is blank and lines stay neutral
        off_badge = _role_badge("leaf", graph["nodes"]["Kick_In"], gain_staging_off=True)
        assert off_badge[0] == ""
        off_lines = _card_metric_lines(
            "leaf", graph["nodes"]["Kick_In"], 0.0, -6.0, True,
            leaf_ctx=LeafRenderContext(daw_mode="cubase", gain_staging_off=True),
        )
        assert off_lines[0][2] == COLORS["metadata"] and off_lines[1][0] == "Off"

        # Bidirectional Table <-> Graph selection sync & bottom Path trace bar for TIER 0 tracks
        panel.table.selectRow(panel._row_by_node["Kick_In"])
        assert panel._selected_node == "Kick_In"
        assert gview._selected_node == "Kick_In"
        assert not panel.path_bar.isHidden() and "Traced path (Kick_In):" in panel.path_bar.text()

        gview.select_node("Bass_DI", emit=True)
        assert panel._selected_node == "Bass_DI"
        assert panel.table.currentRow() == panel._row_by_node["Bass_DI"]
        assert "Traced path (Bass_DI):" in panel.path_bar.text()
    finally:
        dispose_window(panel)


def test_solver_leaf_pre_insert_levels_and_silent_active_only_guard() -> None:
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)  # -6.02 dBFS peak, -9.03 dBFS RMS
    silence = np.zeros(sr // 4, dtype=np.float64)

    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Kick", "Audio", "Mono", output_bus="KIK"),
            MixerTrack("Dead", "Audio", "Mono", output_bus="KIK"),
            MixerTrack("KIK", "RoutingFolder", "Stereo", input_bus="KIK", input_is_bus=True, output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", output_bus="Master"),
        ),
    )
    leaves = {
        "Kick": LeafAudioInput(tone, sr, clip_gain_db=-3.0, fader_db=3.0),
        "Dead": LeafAudioInput(silence, sr, clip_gain_db=0.0, fader_db=0.0),
    }
    graph = build_signal_flow(mixer, leaves, {"target_peak": -6.0, "target_rms": -18.0})
    kick = graph.nodes["Kick"]
    dead = graph.nodes["Dead"]

    assert kick.pre_insert_peak_db == pytest.approx(-6.02, abs=0.1)
    assert kick.pre_insert_rms_db == pytest.approx(-9.03, abs=0.15)
    assert kick.pre_fader_peak_db == pytest.approx(kick.pre_insert_peak_db - 3.0, abs=0.1)
    assert dead.classification == "Silent"
    assert dead.pre_insert_peak_db is None and dead.pre_insert_rms_db is None

    # Active-only layout shows Kick (92 px tall) and hides silent Dead
    layout_active = compute_signal_flow_graph_layout(graph.to_dict(), active_only=True)
    assert "Kick" in layout_active.nodes and "Dead" not in layout_active.nodes
    assert layout_active.nodes["Kick"].height == pytest.approx(92.0)
    layout_all = compute_signal_flow_graph_layout(graph.to_dict(), active_only=False)
    assert "Dead" in layout_all.nodes


def test_unity_stage_bus_off_and_stale_mode_transitions_preserve_cached_graph_math() -> None:
    _qapp()
    panel = SignalFlowPanel()
    try:
        # 1. Fresh Unity + stage_bus_faders=False emits "Gain staging off (0 busses staged)" summary but real leaf gains
        unity_no_bus = _sample_two_leaf_graph(gs_mode="unity")
        unity_no_bus["balance_validation"]["summary"] = "Gain staging off (0 busses staged)"
        unity_no_bus["nodes"]["Kick_In"]["recommended_fader_db"] = 0.0
        unity_no_bus["nodes"]["Kick_In"]["net_gain_delta_db"] = -4.2
        assert is_graph_gain_staging_off(unity_no_bus) is False
        panel.set_daw_context("cubase", gain_mode="clip_gain_unity")
        panel.show_graph(unity_no_bus, staging_enabled=False)
        assert "Gain Staging Off" not in panel.table.item(0, 0).text()
        assert "0 dB Faders" in panel.table.item(0, 0).text()
        kr = panel._row_by_node["Kick_In"]
        assert panel.table.item(kr, 2).text() == "Peak"
        assert panel.table.item(kr, 4).text() == "-4.2 dB (CG)"
        assert panel.graph_view._card_items["Kick_In"]._badge_txt == "Peak"

        # Legacy graph without preview_context whose summary starts with "Gain staging off" but has active leaf gain
        legacy_unity = dict(unity_no_bus)
        legacy_unity.pop("preview_context")
        assert is_graph_gain_staging_off(legacy_unity) is False

        # 2. Stale Preserve Mix graph rendered while live opts switched to Off or Unity keeps cached graph truthful
        preserve_graph = _sample_two_leaf_graph(gs_mode="preserve_mix")
        preserve_graph["balance_validation"].pop("leaf_fader_shift_db", None)
        preserve_graph["leaf_fader_shift_db"] = -2.0  # top-level fallback
        assert graph_leaf_fader_shift_db(preserve_graph) == pytest.approx(-2.0)
        live_off_meta = {
            "Kick_In": LeafTrackMeta("Kick_In", "Kick_In.wav", 1, "KIK", "KIK", True, gain_staging_off=True),
        }
        panel.set_daw_context("cubase", gain_mode="clip_gain_unity")
        panel.show_graph(preserve_graph, staging_enabled=True, leaf_meta=live_off_meta)
        assert "Inverse Fader" in panel.table.item(0, 0).text()
        assert "headroom shift" in panel.table.item(0, 0).text()
        kr2 = panel._row_by_node["Kick_In"]
        assert panel.table.item(kr2, 2).text() == "Peak"
        assert panel.table.item(kr2, 4).text() == "-4.2 dB (CG)"
        assert panel.graph_view._card_items["Kick_In"]._badge_txt == "Peak"
    finally:
        dispose_window(panel)


def test_leaf_metadata_tracks_live_phase2_overrides_dot_names_duplicates_and_spinbox_focus() -> None:
    _qapp()
    # Distinct session.tracks (live Phase 2 edits) vs stale session.output_tracks copies
    src = TrackContext("Gtr.L.wav", "D:/Gtr.L.wav", None, 48000, 1, 48000, "24", "PCM_24", 1.0, group="GTR")
    src.classification_override = "RMS"
    src.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", 2.0, "RMS", "rms", {"governing": "RMS", "fader_offset": -2.0},
    )
    out = TrackContext("Gtr.L.wav", "D:/Gtr.L.wav", None, 48000, 1, 48000, "24", "PCM_24", 1.0, group="GTR")
    out.classification_override = "Peak"
    out.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", -4.0, "Peak", "peak", {"governing": "Peak", "fader_offset": 4.0},
    )
    dup_a = TrackContext("KickA.wav", "D:/KickA.wav", None, 48000, 1, 48000, "24", "PCM_24", 1.0, group="KIK")
    dup_b = TrackContext("KickB.wav", "D:/KickB.wav", None, 48000, 1, 48000, "24", "PCM_24", 1.0, group="KIK")
    sess = SessionContext(
        tracks=[src, dup_a, dup_b],
        output_tracks=[out, dup_a, dup_b],
        config={},
        transfer_manifest=[
            TransferEntry("e_gtr", "Gtr.L.wav", "Gtr.L", group="GTR"),
            TransferEntry("e_ka", "KickA.wav", "Kick", group="KIK"),
            TransferEntry("e_kb", "KickB.wav", "Kick", group="KIK"),
        ],
        daw_state={"pt": {"folders": [{"id": "f1", "name": "GTR"}], "assignments": {"e_gtr": "f1", "e_ka": "f1", "e_kb": "f1"}}},
    )
    meta_rms, _ = build_leaf_track_metadata(sess, "pt", {})
    assert meta_rms["Gtr.L"].governing_override == "RMS" and meta_rms["Gtr.L"].classification == "RMS"
    assert "Kick" in meta_rms and "Kick_2" in meta_rms
    assert meta_rms["Kick"].output_filename == "KickA.wav" and meta_rms["Kick_2"].output_filename == "KickB.wav"

    # Dot-separated sibling name Gtr.R must NOT inherit Gtr.L metadata, while Gtr.L.wav resolves Gtr.L
    assert lookup_leaf_meta("Gtr.R", meta_rms) is None
    assert lookup_leaf_meta("Gtr.L.wav", meta_rms) is meta_rms["Gtr.L"]

    # Resetting live override to Skip and then Auto (None) must NOT fall back to stale output_tracks Peak override
    src.classification_override = "Skip"
    meta_skip, _ = build_leaf_track_metadata(sess, "pt", {})
    assert meta_skip["Gtr.L"].governing_override == "Skip" and meta_skip["Gtr.L"].classification == "Skip"
    src.classification_override = None
    meta_auto, _ = build_leaf_track_metadata(sess, "pt", {})
    assert meta_auto["Gtr.L"].governing_override is None and meta_auto["Gtr.L"].classification == "RMS"

    # SignalFlowPanel.update_leaf_metadata short-circuits identical metadata without rebuilding spinboxes
    panel = SignalFlowPanel()
    try:
        graph = _sample_two_leaf_graph()
        m1 = {"Kick_In": LeafTrackMeta("Kick_In", "Kick_In.wav", 1, "KIK", "KIK", True, False, "Auto (On) \u00b7 4")}
        panel.show_graph(graph, staging_enabled=True, leaf_meta=m1)
        spin_before = panel._spin_by_bus["EB"]
        panel.update_leaf_metadata(dict(m1), ())
        assert panel._spin_by_bus["EB"] is spin_before
    finally:
        dispose_window(panel)
