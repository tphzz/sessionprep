"""Unit tests for TIER 0 transparency, Outlier column, Rebalance toolbar toggle, and 400 ms Graph hover popover."""

from __future__ import annotations

from typing import Any

import pytest
from PySide6.QtCore import QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QWidget

from sessionprepgui.daw.signal_flow_graph_view import SignalFlowGraphView
from sessionprepgui.daw.signal_flow_leaf import (
    LeafRenderContext,
    LeafTrackMeta,
    Tier0HeaderSpec,
    UNASSIGNED_LEAF_ROLE,
    build_graph_audio_tracks_subtitle,
    build_tier0_heading,
    resolve_tier0_shift_summary,
)
from sessionprepgui.daw.signal_flow_node_popover import POPOVER_RED, build_graph_node_explanation
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
from sessionprepgui.theme import COLORS
from tests.unit.qt_helpers import dispose_window


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _p95_leaf_nodes(phase3_shift: float, total_shift: float) -> dict[str, dict[str, Any]]:
    return {
        "Bass drum_01": {
            "track_name": "Bass drum_01", "track_type": "Audio", "format": "Stereo",
            "classification": "Peak", "governing": "Peak",
            "pre_insert_peak_db": -3.0, "pre_insert_rms_db": -15.2,
            "clip_gain_db": -3.0, "leaf_trim_db": 0.0, "baked_gain_db": 0.0,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
            "recommended_fader_db": -0.5 + phase3_shift,
            "post_fader_peak_db": -6.5 + phase3_shift, "post_fader_rms_db": -18.7 + phase3_shift,
            "net_gain_delta_db": total_shift,
        },
        "Synths_01": {
            "track_name": "Synths_01", "track_type": "Audio", "format": "Stereo",
            "classification": "Peak", "governing": "Peak",
            "pre_insert_peak_db": -2.5, "pre_insert_rms_db": -16.9,
            "clip_gain_db": -3.5, "leaf_trim_db": 0.0, "baked_gain_db": 0.0,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.4,
            "recommended_fader_db": 0.0 + phase3_shift,
            "post_fader_peak_db": -6.0 + phase3_shift, "post_fader_rms_db": -20.4 + phase3_shift,
            "net_gain_delta_db": total_shift,
        },
        "Vocoder_01": {
            "track_name": "Vocoder_01", "track_type": "Audio", "format": "Stereo",
            "classification": "Peak", "governing": "Peak",
            "pre_insert_peak_db": 1.0, "pre_insert_rms_db": -13.8,
            "clip_gain_db": -7.0, "leaf_trim_db": 0.0, "baked_gain_db": 0.0,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.8,
            "recommended_fader_db": 3.5 + phase3_shift,
            "post_fader_peak_db": -2.5 + phase3_shift, "post_fader_rms_db": -17.3 + phase3_shift,
            "net_gain_delta_db": total_shift,
        },
    }


def _p95_bus_nodes() -> dict[str, dict[str, Any]]:
    return {
        "KIK": {
            "track_name": "KIK", "track_type": "RoutingFolder", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True,
            "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
            "recommended_trim_db": 0.5, "recommended_fader_db": -0.5, "auto_fader_db": -0.5,
            "pre_insert_peak_db": -6.5, "pre_insert_rms_db": -18.7,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
            "post_fader_peak_db": -6.5, "post_fader_rms_db": -18.7,
            "net_gain_delta_db": 0.0, "upstream_tracks": ["Bass drum_01"],
        },
        "PAD": {
            "track_name": "PAD", "track_type": "RoutingFolder", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": False,
            "pre_insert_peak_db": -6.0, "pre_insert_rms_db": -20.4,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.4,
            "recommended_fader_db": 0.0, "post_fader_peak_db": -6.0, "post_fader_rms_db": -20.4,
            "net_gain_delta_db": 0.0, "upstream_tracks": ["Synths_01"],
        },
        "HIT": {
            "track_name": "HIT", "track_type": "Aux", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": False,
            "slot_a_blocked_error": "Slot 1 is occupied by Pro-Q 4; move insert to Slot 2.",
            "pre_insert_peak_db": -2.5, "pre_insert_rms_db": -17.3,
            "pre_fader_peak_db": -2.5, "pre_fader_rms_db": -17.3,
            "recommended_fader_db": 0.0, "post_fader_peak_db": -2.5, "post_fader_rms_db": -17.3,
            "net_gain_delta_db": 0.0, "upstream_tracks": ["Vocoder_01"],
        },
        "MIX 1": {
            "track_name": "MIX 1", "track_type": "Aux", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True, "is_terminal": True,
            "staging_strategy": "trim_only", "slot_a_trim_plugin": "Channel Pre-Gain",
            "recommended_trim_db": -6.1, "recommended_fader_db": 0.0, "auto_fader_db": 0.0,
            "pre_insert_peak_db": 0.1, "pre_insert_rms_db": -14.7,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.8,
            "post_fader_peak_db": -6.0, "post_fader_rms_db": -20.8,
            "net_gain_delta_db": -6.1, "upstream_tracks": ["KIK", "PAD", "HIT"],
        },
        "MIX 2": {
            "track_name": "MIX 2", "track_type": "Aux", "format": "Stereo",
            "classification": "Peak", "governing": None, "staged": False, "is_post_terminal": True,
            "pre_insert_peak_db": -6.0, "pre_insert_rms_db": -20.8,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.8,
            "recommended_fader_db": 0.0, "post_fader_peak_db": -6.0, "post_fader_rms_db": -20.8,
            "net_gain_delta_db": 0.0, "upstream_tracks": ["MIX 1"],
        },
        "Stereo Out": {
            "track_name": "Stereo Out", "track_type": "Master", "format": "Stereo",
            "classification": "Peak", "governing": None, "staged": False,
            "pre_insert_peak_db": -6.0, "pre_insert_rms_db": -20.8,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.8,
            "recommended_fader_db": 0.0, "post_fader_peak_db": -6.0, "post_fader_rms_db": -20.8,
            "net_gain_delta_db": 0.0, "upstream_tracks": ["MIX 2"],
        },
    }


def _p95_cubase_graph(*, phase3_shift: float = 0.0, dbfs_conv: str = "standard") -> dict[str, Any]:
    total_shift = -3.5 + phase3_shift
    return {
        "target_peak_db": -6.0, "target_rms_db": -18.0, "pan_law_db": -3.0, "dbfs_convention": dbfs_conv,
        "topological_order": ["Bass drum_01", "Synths_01", "Vocoder_01", "KIK", "PAD", "HIT", "MIX 1", "MIX 2", "Stereo Out"],
        "preview_context": {
            "gain_staging_mode": "preserve_mix", "fader_rebalance_mode": "p95",
            "phase2_rebalance_shift_db": -3.5, "phase2_anchor_offset_db": 0.0,
            "phase2_rebalance_mode": "p95", "phase2_driver_tracks": ["Synths_01"],
            "phase2_outlier_tracks": ["Vocoder_01"], "phase2_relaxed_outlier_tracks": [],
            "phase2_anchor_track": "", "phase2_target_max_fader_db": 0.0, "phase2_outlier_fader_cap_db": 4.0,
        },
        "balance_validation": {
            "status": "verified", "leaf_fader_shift_db": phase3_shift,
            "global_path_delta_db": -12.6, "summary": "File-level balance verified (4 buses staged)",
        },
        "edges": [
            {"source": "Bass drum_01", "target": "KIK", "bus_name": "KIK", "kind": "main"},
            {"source": "Synths_01", "target": "PAD", "bus_name": "PAD", "kind": "main"},
            {"source": "Vocoder_01", "target": "HIT", "bus_name": "HIT", "kind": "main"},
            {"source": "KIK", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "PAD", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "HIT", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "MIX 1", "target": "MIX 2", "bus_name": "MIX 2", "kind": "main"},
            {"source": "MIX 2", "target": "Stereo Out", "bus_name": "Stereo Out", "kind": "main"},
        ],
        "nodes": {**_p95_leaf_nodes(phase3_shift, total_shift), **_p95_bus_nodes()},
    }


def _p95_meta() -> dict[str, LeafTrackMeta]:
    return {
        "Bass drum_01": LeafTrackMeta(
            "Bass drum_01", "Bass drum_01.wav", 2, "Kick", "KIK", True,
            planned_pre_db=-3.0, planned_fader_db=-0.5, source_filename="Bass drum_01.wav",
        ),
        "Synths_01": LeafTrackMeta(
            "Synths_01", "Synths_01.wav", 2, "Pads", "PAD", True,
            planned_pre_db=-3.5, planned_fader_db=0.0, source_filename="Synths_01.wav",
        ),
        "Vocoder_01": LeafTrackMeta(
            "Vocoder_01", "Vocoder_01.wav", 2, "HIT", "HIT", True,
            planned_pre_db=-7.0, planned_fader_db=3.5, source_filename="Vocoder_01.wav",
            rebalance_outlier=True, rebalance_auto_outlier=True,
        ),
    }


def test_tier0_header_fader_and_net_delta_reflect_p95_rebalance_relaxed_outlier_and_drift() -> None:
    _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        graph = _p95_cubase_graph()
        meta = _p95_meta()
        panel.show_graph(graph, staging_enabled=True, leaf_meta=meta)

        hdr = panel.table.item(0, 0).text()
        assert "each nets -3.5 dB P95 rebalance \u00b7 Synths_01 \u00b7 1 outlier" in hdr
        assert "each nets 0.0 dB" not in hdr

        # Collapsed header stays concise
        panel.set_tier0_collapsed(True)
        assert "each nets -3.5 dB P95 rebalance" in panel.table.item(0, 0).text()
        panel.set_tier0_collapsed(False)

        # Shifted balanced leaves show calm #4499ff Fader + breakdown tooltip and -3.5 ✓ Net Δ (NOT amber ▲!)
        kick_r = panel._row_by_node["Bass drum_01"]
        assert panel.table.item(kick_r, 6).foreground().color().name().lower() == COLORS["information"]
        fdr_tip = panel.table.item(kick_r, 6).toolTip()
        assert "Raw inverse fader: +3.0 dB" in fdr_tip and "Phase 2 P95 rebalance shift: -3.5 dB" in fdr_tip
        assert panel.table.item(kick_r, 8).text() == "-3.5 \u2713"
        assert panel.table.item(kick_r, 8).foreground().color().name().lower() == COLORS["information"]

        # Status pill tooltip includes TIER 0 shift provenance
        assert "TIER 0 shift: -3.5 dB (P95 \u00b7 Synths_01 \u00b7 1 outlier)" in panel.status_pill.toolTip()

        # Genuine drift (> ±0.15 dB from uniform -3.5 dB) still flags amber ▲
        graph["nodes"]["Bass drum_01"]["net_gain_delta_db"] = -2.2
        panel.show_graph(graph, staging_enabled=True, leaf_meta=meta)
        kr2 = panel._row_by_node["Bass drum_01"]
        assert panel.table.item(kr2, 8).text() == "-2.2 \u25b2"
        assert panel.table.item(kr2, 8).foreground().color().name().lower() == COLORS["attention"]

        # Relaxed outlier adds explicit relaxation tooltips on Col 4 & Col 5
        meta["Vocoder_01"] = LeafTrackMeta(
            "Vocoder_01", "Vocoder_01.wav", 2, "HIT", "HIT", True,
            planned_pre_db=-7.0, planned_fader_db=3.5, source_filename="Vocoder_01.wav",
            rebalance_outlier=True, rebalance_auto_outlier=True,
            outlier_relaxed_db=2.0, gain_before_outlier_relax_db=-9.0, post_true_peak_db=-3.9,
        )
        graph["nodes"]["Vocoder_01"]["pre_fader_peak_db"] = -4.0
        panel.show_graph(graph, staging_enabled=True, leaf_meta=meta)
        vr = panel._row_by_node["Vocoder_01"]
        assert "Outlier peak relaxation: -9.0 dB" in panel.table.item(vr, 4).toolTip()
        assert "Outlier peak relaxed +2.0 dB" in panel.table.item(vr, 5).toolTip()
    finally:
        dispose_window(panel)


def test_tier0_shift_combines_phase2_anchor_phase3_and_legacy_leaf_median_fallback() -> None:
    # 1. Combined Phase 2 P95 (-3.5) + Phase 3 bus shift (-1.0) = -4.5 dB
    g_comb = _p95_cubase_graph(phase3_shift=-1.0)
    s_comb = resolve_tier0_shift_summary(g_comb)
    assert s_comb.total_uniform_shift_db == pytest.approx(-4.5)
    h_comb = build_tier0_heading(
        Tier0HeaderSpec("cubase", "clip_gain_and_fader", 3, 0, 3, 0, False, False, -4.5, 0.0, s_comb),
        collapsed=False,
    )
    assert "-4.5 dB (-3.5 dB P95 rebalance + -1.0 dB bus shift)" in h_comb

    # 2. Named anchor shift
    g_anc = _p95_cubase_graph()
    g_anc["preview_context"]["phase2_rebalance_shift_db"] = 0.0
    g_anc["preview_context"]["phase2_anchor_offset_db"] = -2.4
    g_anc["preview_context"]["phase2_anchor_track"] = "Lead_Vox"
    s_anc = resolve_tier0_shift_summary(g_anc)
    assert s_anc.total_uniform_shift_db == pytest.approx(-2.4)
    assert "Anchor \u00b7 Net -2.4 dB \u00b7 Lead_Vox" == build_graph_audio_tracks_subtitle(s_anc)

    # 3. Legacy .spsession fallback uses median of active leaf net_gain_delta_db (-3.5), NEVER global_path_delta_db (-12.6)!
    g_leg = _p95_cubase_graph()
    g_leg["preview_context"] = {"gain_staging_mode": "preserve_mix"}  # no phase2_* keys
    s_leg = resolve_tier0_shift_summary(g_leg)
    assert s_leg.inferred_from_legacy_leaves is True
    assert s_leg.total_uniform_shift_db == pytest.approx(-3.5)
    assert s_leg.total_uniform_shift_db != pytest.approx(-12.6)


def test_signal_flow_toolbar_rebalance_toggle_outlier_checkbox_unassigned_and_360px_wrap() -> None:
    _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        panel.set_rebalance_context("p95", baseline_mode="p95", enabled=True)
        emitted_modes: list[str] = []
        emitted_outliers: list[tuple[str, Any]] = []
        panel.rebalance_mode_changed.connect(emitted_modes.append)
        panel.outlier_override_toggled.connect(lambda fn, ov: emitted_outliers.append((fn, ov)))

        # Keyboard Left/Right/End/Home navigation on Rebalance toggle
        panel.rebalance_toggle.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
        panel.rebalance_toggle.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Home, Qt.KeyboardModifier.NoModifier))
        assert emitted_modes == ["p90", "p100"]

        # Override dot shows when active mode != baseline; disabled in Unity/Off
        panel.set_rebalance_context("p90", baseline_mode="p95", enabled=True)
        assert panel.rebalance_toggle.is_overridden is True
        panel.set_rebalance_context("p95", baseline_mode="p95", enabled=False)
        assert panel.rebalance_toggle._buttons["p95"].isEnabled() is False

        # Outlier checkboxes: assigned auto-outlier + unassigned eligible row when Active only unchecked!
        panel.set_rebalance_context("p95", baseline_mode="p95", enabled=True)
        graph = _p95_cubase_graph()
        unassigned = (
            LeafTrackMeta(
                "Extra_Synth", "Extra_Synth.wav", 2, "Synths", "", assigned=False,
                classification="Peak", raw_peak_db=-2.0, raw_rms_db=-16.0, planned_pre_db=-4.0, planned_fader_db=0.5,
                source_filename="Extra_Synth.wav", rebalance_outlier=False, rebalance_auto_outlier=False,
            ),
        )
        panel.show_graph(graph, staging_enabled=True, leaf_meta=_p95_meta(), unassigned_leaves=unassigned)
        panel.active_only_cb.setChecked(False)

        voc_cb = panel.table.cellWidget(panel._row_by_node["Vocoder_01"], 9).findChild(QCheckBox)
        kik_cb = panel.table.cellWidget(panel._row_by_node["Bass drum_01"], 9).findChild(QCheckBox)
        u_row = next(
            r for r in range(panel.table.rowCount())
            if panel.table.item(r, 0) and panel.table.item(r, 0).data(Qt.ItemDataRole.UserRole) == UNASSIGNED_LEAF_ROLE
        )
        un_cb = panel.table.cellWidget(u_row, 9).findChild(QCheckBox)
        assert voc_cb is not None and voc_cb.isChecked() is True and voc_cb.isEnabled() is True
        assert kik_cb is not None and kik_cb.isChecked() is False and kik_cb.isEnabled() is True
        assert un_cb is not None and un_cb.isEnabled() is True
        # Staged non-terminal bus KIK exposes interactive bus Outlier checkbox in Col 9; Terminal MIX 1 & Stereo Out do not
        assert panel.table.cellWidget(panel._row_by_node["KIK"], 9).findChild(QCheckBox) is not None
        assert panel.table.cellWidget(panel._row_by_node["MIX 1"], 9) is None
        assert panel.table.cellWidget(panel._row_by_node["Stereo Out"], 9) is None

        # Smart toggle: unchecking auto-outlier emits False; checking bulk emits True; checking unassigned emits True
        voc_cb.setChecked(False)
        kik_cb.setChecked(True)
        un_cb.setChecked(True)
        assert emitted_outliers == [
            ("Vocoder_01.wav", False),
            ("Bass drum_01.wav", True),
            ("Extra_Synth.wav", True),
        ]

        # Narrow 360 px controls bar wraps cleanly into 3 rows (Row 0 primary, Row 1 filter+rebalance, Row 2 pill)
        panel._sync_pill_wrap(360)
        assert panel._cb_wrapped is True and panel._pill_wrapped is True
        assert panel._ctrl_grid.getItemPosition(panel._ctrl_grid.indexOf(panel._filter_rebal_group))[0] == 1
        assert panel._ctrl_grid.getItemPosition(panel._ctrl_grid.indexOf(panel.status_pill))[0] == 2
    finally:
        dispose_window(panel)


def test_graph_view_audio_tracks_subtitle_and_shifted_leaf_cards() -> None:
    _qapp()
    gview = SignalFlowGraphView()
    try:
        graph = _p95_cubase_graph()
        gview.set_graph(graph, daw_mode="cubase", gain_mode="clip_gain_and_fader", leaf_meta=_p95_meta())
        assert gview.audio_tracks_subtitle_text().startswith("P95 \u00b7 Net -3.5 dB")
        assert gview._audio_subtitle_item is not None
        assert gview._audio_subtitle_item.toolTip() == "P95 \u00b7 Net -3.5 dB \u00b7 Synths_01"
        assert "Hover node for math" in gview.hint_label.text()

        kick_card = gview._card_items["Bass drum_01"]
        voc_card = gview._card_items["Vocoder_01"]
        assert kick_card.toolTip() == ""  # native tooltip suppressed in favor of rich popover
        assert kick_card._lines[3][1] == "-3.5 dB \u2713"
        assert kick_card._lines[3][2] == COLORS["information"]
        assert "Out" in voc_card._badge_txt
        assert kick_card.pos().y() == pytest.approx(kick_card.layout_node.y + 12.0)
    finally:
        dispose_window(gview)


def test_graph_node_explanation_covers_all_six_roles_relaxed_outlier_aes17_and_daw_clamp_residual() -> None:
    graph = _p95_cubase_graph(dbfs_conv="aes17")
    shift = resolve_tier0_shift_summary(graph)
    ctx = LeafRenderContext(
        daw_mode="cubase", gain_mode="clip_gain_and_fader", rms_off=3.01,
        target_pk=-6.0, staging_enabled=True, leaf_shift_db=shift.total_uniform_shift_db, shift_summary=shift,
    )
    # 1. Leaf (relaxed outlier + DAW clamp residual + AES17 RMS)
    relaxed_meta = LeafTrackMeta(
        "Vocoder_01", "Vocoder_01.wav", 2, "HIT", "HIT", True,
        planned_pre_db=-6.4, planned_fader_db=2.9, source_filename="Vocoder_01.wav",
        rebalance_outlier=True, rebalance_auto_outlier=True,
        outlier_relaxed_db=2.0, gain_before_outlier_relax_db=-8.4, post_true_peak_db=-3.8,
    )
    exp_leaf = build_graph_node_explanation("Vocoder_01", "leaf", graph["nodes"]["Vocoder_01"], graph, render_ctx=ctx, leaf_meta=relaxed_meta)
    assert "Outlier Relax:" in exp_leaf.plain_text and "-3.8 dBTP" in exp_leaf.plain_text
    assert "DAW pre-gain clamp/quant residual" in exp_leaf.plain_text
    assert "-10.8" in exp_leaf.plain_text  # -13.8 + 3.01 AES17 RMS shift applied to RMS only!

    # 2–6. Bus, Terminal, Exempt, Master, Blocked (and verify WCAG AA #ff8888 red on Blocked)
    exp_bus = build_graph_node_explanation("KIK", "bus", graph["nodes"]["KIK"], graph, render_ctx=ctx)
    assert "Channel Pre-Gain" in exp_bus.plain_text and "Double-click" in exp_bus.plain_text

    exp_term = build_graph_node_explanation("MIX 1", "terminal", graph["nodes"]["MIX 1"], graph, render_ctx=ctx)
    assert "TERMINAL" in exp_term.plain_text and "terminal mix attenuation" in exp_term.plain_text

    exp_ex = build_graph_node_explanation("MIX 2", "exempt", graph["nodes"]["MIX 2"], graph, render_ctx=ctx)
    assert "POST-TERM" in exp_ex.plain_text and "exempt" in exp_ex.plain_text.lower()

    exp_mst = build_graph_node_explanation("Stereo Out", "master", graph["nodes"]["Stereo Out"], graph, render_ctx=ctx)
    assert "STEREO OUT" in exp_mst.plain_text and "Annotated only" in exp_mst.plain_text

    exp_blk = build_graph_node_explanation("HIT", "blocked", graph["nodes"]["HIT"], graph, render_ctx=ctx)
    assert exp_blk.accent_color == POPOVER_RED and exp_blk.badge_color == POPOVER_RED
    assert "Pro-Q 4" in exp_blk.plain_text


def test_graph_hover_popover_debounce_cancel_and_dismiss_lifecycle() -> None:
    app = _qapp()
    gview = SignalFlowGraphView()
    try:
        gview.resize(900, 600)
        gview.show()
        app.processEvents()
        gview.set_graph(_p95_cubase_graph(), daw_mode="cubase", gain_mode="clip_gain_and_fader", leaf_meta=_p95_meta())

        # Instant 0 ms highlight, popover waits for 400 ms timer
        gview._on_card_hover("Bass drum_01")
        assert gview._hovered_node == "Bass drum_01"
        assert gview._hover_timer.interval() == 400 and gview._hover_timer.isActive()
        assert not gview._hover_popover.isVisible()

        # Leaving before 400 ms cancels cleanly
        gview._on_card_hover(None)
        assert not gview._hover_timer.isActive() and not gview._hover_popover.isVisible()

        # Hovering and firing debounce opens popover with Bass drum_01 math
        gview._on_card_hover("Bass drum_01")
        gview._on_hover_timer_timeout()
        assert gview._hover_popover.isVisible()
        assert gview._hover_popover.current_node == "Bass drum_01"
        assert "Phase 2 P95 rebalance shift: -3.5 dB" in gview._hover_popover.plain_text
        assert gview._hover_popover.width() <= 430

        # Click, zoom, Esc, and hideEvent all dismiss immediately
        gview._on_card_clicked("Bass drum_01")
        assert not gview._hover_popover.isVisible()
        gview._on_card_hover("KIK")
        gview._on_hover_timer_timeout()
        assert gview._hover_popover.isVisible()
        gview.zoom_in()
        assert not gview._hover_popover.isVisible()
        gview._on_card_hover("MIX 1")
        gview._on_hover_timer_timeout()
        assert gview._hover_popover.isVisible()
        gview.hide()
        assert not gview._hover_popover.isVisible()
        assert gview._hover_popover.pos() != QPoint(-99999, -99999)

        # App deactivation dismisses popover and bottom-right placement chooses Left with zero occlusion
        gview.show()
        app.processEvents()
        gview._on_card_hover("KIK")
        gview._on_hover_timer_timeout()
        assert gview._hover_popover.isVisible()
        gview._on_app_state_changed(Qt.ApplicationState.ApplicationInactive)
        assert not gview._hover_popover.isVisible()

        pop = gview._hover_popover
        pop.resize(300, 220)
        avail = QRect(0, 0, 1280, 720)
        anchor = QRect(1050, 560, 172, 92)
        pt = pop._compute_placement(anchor, avail)
        placed = QRect(pt.x(), pt.y(), pop.width(), pop.height())
        assert avail.contains(placed) and not placed.intersects(anchor)
    finally:
        dispose_window(gview)


def test_outlier_space_shortcut_safety_focus_retention_fader_only_bus_and_provenance_labels() -> None:
    app = _qapp()
    host = QWidget()
    panel = SignalFlowPanel(host)
    try:
        space_hits: list[bool] = []
        win_space = QShortcut(QKeySequence(Qt.Key.Key_Space), host)
        win_space.setContext(Qt.ShortcutContext.WindowShortcut)
        win_space.activated.connect(lambda: space_hits.append(True))

        toggled: list[tuple[str, Any]] = []
        panel.outlier_override_toggled.connect(lambda fn, ov: toggled.append((fn, ov)))
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        panel.show_graph(_p95_cubase_graph(), staging_enabled=True, leaf_meta=_p95_meta())
        host.resize(1200, 700)
        panel.resize(1200, 700)
        host.show()
        app.processEvents()

        # Space on focused _OutlierCheckBox toggles checkbox instead of firing window playback shortcut
        cb = panel._outlier_cb_by_file["Bass drum_01.wav"]
        cb.setFocus(Qt.FocusReason.TabFocusReason)
        app.processEvents()
        QTest.keyClick(cb, Qt.Key.Key_Space)
        app.processEvents()
        assert space_hits == []
        assert toggled == [("Bass drum_01.wav", True)]

        # Full 3-step async cycle (metadata refresh -> updating lock -> authoritative show_graph) retains checkbox focus
        meta2 = _p95_meta()
        meta2["Bass drum_01"] = LeafTrackMeta(
            "Bass drum_01", "Bass drum_01.wav", 2, "Kick", "KIK", True,
            planned_pre_db=-3.0, planned_fader_db=-0.5, source_filename="Bass drum_01.wav",
            rebalance_outlier=True, rebalance_outlier_override=True,
        )
        panel.update_leaf_metadata(meta2)
        app.processEvents()
        assert app.focusWidget() is panel._outlier_cb_by_file["Bass drum_01.wav"]
        panel.set_updating(True, reasons=("track_gains",), lock_editors=True)
        app.processEvents()
        panel.set_updating(False)
        panel.show_graph(_p95_cubase_graph(), staging_enabled=True, leaf_meta=meta2)
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        assert app.focusWidget() is panel._outlier_cb_by_file["Bass drum_01.wav"]

        # Panel-level Esc dismisses Graph hover popover even when focus is on Graph button
        panel.view_toggle.graph_btn.click()
        panel.view_toggle.graph_btn.setFocus(Qt.FocusReason.TabFocusReason)
        app.processEvents()
        panel.graph_view._on_card_hover("Bass drum_01")
        panel.graph_view._on_hover_timer_timeout()
        assert panel.graph_view.is_hover_popover_visible()
        panel._on_escape_pressed()
        assert not panel.graph_view.is_hover_popover_visible()

        # fader_only bus popover prints em-dash for trim (not 0.0 dB) and fader-only copy
        g_fo = _p95_cubase_graph()
        fo_node = dict(g_fo["nodes"]["KIK"], staging_strategy="fader_only", slot_a_trim_plugin="", recommended_trim_db=0.0, recommended_fader_db=-4.5)
        exp_fo = build_graph_node_explanation("KIK", "bus", fo_node, g_fo, render_ctx=LeafRenderContext(daw_mode="cubase", staging_enabled=True))
        assert "Fader-only staging" in exp_fo.plain_text
        assert "Pre-Gain: \u2014" in exp_fo.plain_text

        # Named-anchor, Phase-3-only, and small-session P95 (<8 units) provenance never misattributes
        g_anc = _p95_cubase_graph()
        g_anc["preview_context"].update({"phase2_rebalance_shift_db": 0.0, "phase2_anchor_offset_db": -2.4, "phase2_anchor_track": "Vocal_Lead", "phase2_outlier_tracks": []})
        panel.show_graph(g_anc, staging_enabled=True, leaf_meta=_p95_meta())
        assert "Anchor \u00b7 Vocal_Lead" in panel.status_pill.toolTip() and "(P95" not in panel.status_pill.toolTip()

        g_p3 = _p95_cubase_graph(phase3_shift=-1.5)
        g_p3["preview_context"].update({"phase2_rebalance_shift_db": 0.0, "phase2_outlier_tracks": [], "phase2_driver_tracks": []})
        panel.show_graph(g_p3, staging_enabled=True, leaf_meta=_p95_meta())
        assert "TIER 0 shift: -1.5 dB (Bus shift)" in panel.status_pill.toolTip()
        assert build_graph_audio_tracks_subtitle(resolve_tier0_shift_summary(g_p3)) == "Bus shift \u00b7 Net -1.5 dB"

        g_small = _p95_cubase_graph()
        g_small["preview_context"].update({"phase2_outlier_tracks": [], "phase2_rebalance_unit_count": 6})
        panel.show_graph(g_small, staging_enabled=True, leaf_meta=_p95_meta())
        assert "P95 (<8 units)" in panel.status_pill.toolTip()
    finally:
        dispose_window(host)


def test_multisource_topology_outlier_override_locks_both_sources_and_deduplicates_provenance() -> None:
    from types import SimpleNamespace
    from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource
    from sessionprepgui.analysis.analysis_controller import AnalysisPrepareController
    from sessionprepgui.daw.signal_flow_controller import SignalFlowController
    from sessionprepgui.daw.signal_flow_leaf import build_leaf_track_metadata

    def _trk(fn: str, gain: float) -> TrackContext:
        t = TrackContext(fn, f"/f/{fn}", None, 48000, 1, 48000, "24", "PCM_24", 1.0, status="OK")
        t.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", gain, "Peak", "peak", {"fader_offset": -gain})
        return t

    tl, tr = _trk("Gtr.L.wav", -8.0), _trk("Gtr.R.wav", -8.0)
    ot = _trk("Gtr_Stereo.wav", -8.0)
    ot.channels = 2
    sess = SessionContext(
        tracks=[tl, tr], output_tracks=[ot], config={},
        topology=TopologyMapping(entries=[
            TopologyEntry("Gtr_Stereo.wav", 2, [
                TopologySource("Gtr.L.wav", [ChannelRoute(0, 0)]),
                TopologySource("Gtr.R.wav", [ChannelRoute(0, 1)]),
            ]),
        ]),
        transfer_manifest=[TransferEntry("e1", "Gtr_Stereo.wav", "Gtr_Stereo", 2)],
        daw_state={"cubase": {"assignments": {"e1": "f1"}, "folders": [{"id": "f1", "name": "GTR"}]}},
    )
    assigned, _ = build_leaf_track_metadata(sess, "cubase", {})
    meta = assigned["Gtr_Stereo"]
    assert meta.source_filename == "Gtr_Stereo.wav"

    fake_ctrl = SimpleNamespace(_groups_ctrl=SimpleNamespace(gain_linked_map=lambda: {}))
    targets_from_out = AnalysisPrepareController._resolve_outlier_target_tracks(fake_ctrl, sess, meta.source_filename)  # type: ignore[arg-type]
    targets_from_left = AnalysisPrepareController._resolve_outlier_target_tracks(fake_ctrl, sess, "Gtr.L.wav")  # type: ignore[arg-type]
    assert {t.filename for t in targets_from_out} == {"Gtr.L.wav", "Gtr.R.wav"}
    assert {t.filename for t in targets_from_left} == {"Gtr.L.wav", "Gtr.R.wav"}

    disp = SignalFlowController._manifest_display_map(sess)
    assert disp["Gtr.L.wav"] == "Gtr_Stereo" and disp["Gtr.R.wav"] == "Gtr_Stereo"

    # When all_srcs[0] is Skip / Noise Floor / Silent while synced ot is active Peak, LeafTrackMeta reflects ot
    from sessionprepgui.daw.signal_flow_leaf import (
        build_unassigned_leaf_node,
        format_leaf_notes,
        resolve_leaf_governing,
        resolve_leaf_pre_gain,
    )
    for inactive_cls, inactive_pk in (("Skip", -2.0), ("Noise Floor", -75.0), ("Silent", None)):
        tl_in = _trk("Gtr.L.wav", 0.0)
        tl_in.classification_override = "Skip" if inactive_cls == "Skip" else None
        tl_in.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", 0.0, inactive_cls, "skip",
            {"fader_offset": 0.0, **({"detected_peak_db": inactive_pk} if inactive_pk is not None else {})},
        )
        tr_act = _trk("Gtr.R.wav", -9.0)
        tr_act.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -9.0, "Auto (Peak)", "peak",
            {"fader_offset": +2.0, "governing": "Peak", "detected_peak_db": +3.0, "detected_rms_db": -15.0},
        )
        ot_act = _trk("Gtr_Stereo.wav", -9.0)
        ot_act.channels = 2
        ot_act.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -9.0, "Auto (Peak)", "peak",
            {"fader_offset": +2.0, "governing": "Peak", "detected_peak_db": +3.0, "detected_rms_db": -15.0},
        )
        s_in = SessionContext(
            tracks=[tl_in, tr_act], output_tracks=[ot_act], config={},
            topology=sess.topology, transfer_manifest=sess.transfer_manifest, daw_state=sess.daw_state,
        )
        asgn, _ = build_leaf_track_metadata(s_in, "cubase", {})
        m = asgn["Gtr_Stereo"]
        assert m.classification == "Peak"
        node = {"name": "Gtr_Stereo", "pre_insert_peak_db": +3.0, "pre_insert_rms_db": -15.0, "clip_gain_db": -9.0, "recommended_fader_db": +2.0}
        assert resolve_leaf_governing(node, m)[0] == "Peak"
        assert resolve_leaf_pre_gain(node, m, daw_mode="cubase", gain_mode="clip_gain_and_fader")[2] == "-9.0 dB (CG)"
        notes = format_leaf_notes(node, m, unassigned=False)
        assert "Skipped" not in notes and "Noise floor" not in notes
        assert build_unassigned_leaf_node(m)["pre_insert_peak_db"] == pytest.approx(+3.0)


def test_pending_outlier_focus_clears_on_graph_switch_and_never_steals_external_focus() -> None:
    from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel, _VIEW_GRAPH, _VIEW_TABLE

    app = _qapp()
    host = QWidget()
    lay = QVBoxLayout(host)
    ext_edit = QLineEdit(host)
    panel = SignalFlowPanel(host)
    lay.addWidget(ext_edit)
    lay.addWidget(panel)
    host.resize(1100, 640)
    host.show()
    host.activateWindow()
    app.processEvents()
    try:
        g = _p95_cubase_graph()
        meta = _p95_meta()
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        panel.show_graph(g, staging_enabled=True, leaf_meta=meta)

        # Switching to Graph View while pending focus is queued clears _pending_focus_outlier
        panel._pending_focus_outlier = "Vocoder_01.wav"
        panel.view_stack.setCurrentIndex(_VIEW_GRAPH)
        panel.show_graph(g, staging_enabled=True, leaf_meta=meta)
        assert panel._pending_focus_outlier is None

        # External focus outside SignalFlowPanel is never stolen when Table View re-renders
        panel.view_stack.setCurrentIndex(_VIEW_TABLE)
        ext_edit.setFocus()
        app.processEvents()
        panel._pending_focus_outlier = "Vocoder_01.wav"
        panel.show_graph(g, staging_enabled=True, leaf_meta=meta)
        assert panel._pending_focus_outlier is None
        assert app.focusWidget() is ext_edit
    finally:
        dispose_window(host)


def test_single_source_non_unity_route_leaf_metadata_and_hover_popover_match_routed_wav(tmp_path) -> None:
    """Single-source 2.0x boost and 1.0+1.0 stereo-to-mono sum report routed peak and red True Peak in TIER 0 & Popover."""
    import numpy as np
    import soundfile as sf
    from sessionpreplib.audio import db_to_linear, load_track, measure_true_peak_db
    from sessionpreplib.models import SessionContext
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource
    from sessionprepgui.daw.signal_flow_leaf import build_leaf_track_metadata, build_unassigned_leaf_node

    sr = 48000
    n = sr // 2
    pulse = np.zeros(n, dtype=np.float64)
    pulse[2000] = 1.0
    isp_mono = np.zeros(n, dtype=np.float64)
    isp_mono[4000:4400] = np.sin(0.5 * np.pi * np.arange(400) + np.pi / 4.0) / np.sin(np.pi / 4.0) * db_to_linear(+3.3)

    bulks = []
    for i in range(18):
        bp = tmp_path / f"Blk_{i}.wav"
        sf.write(str(bp), (pulse * db_to_linear(-4.0)).astype(np.float32), sr, subtype="FLOAT")
        bulks.append(load_track(str(bp)))
    p_2x, p_st = tmp_path / "Src2x.wav", tmp_path / "StSrc.wav"
    sf.write(str(p_2x), isp_mono.astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_st), np.column_stack([isp_mono, isp_mono]).astype(np.float32), sr, subtype="FLOAT")
    cfg = {
        "target_peak": -6.0, "target_rms": -18.0, "fader_headroom_db": 8.0,
        "fader_rebalance_mode": "p95", "fader_outlier_headroom_db": 2.0,
        "fader_rebalance_outlier_relax": True, "_fader_ceiling_db": 6.0,
    }
    cases = (
        ("Boost2x.wav", load_track(str(p_2x)), [ChannelRoute(0, 0, 2.0)], "e_b2"),
        ("StMonoSum.wav", load_track(str(p_st)), [ChannelRoute(0, 0, 1.0), ChannelRoute(1, 0, 1.0)], "e_sm"),
    )
    for idx_c, (out_name, hot_trk, routes, _eid) in enumerate(cases):
        topo = TopologyMapping(entries=[
            TopologyEntry(out_name, 1, [TopologySource(hot_trk.filename, routes)]),
            *[TopologyEntry(b.filename, 1, [TopologySource(b.filename, [ChannelRoute(0, 0, 1.0)])]) for b in bulks],
        ])
        sess = SessionContext(tracks=[*bulks, hot_trk], config=dict(cfg), topology=topo, processors=[PeakCappedRmsProcessor()])
        pipe = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=sess.config)
        pipe.plan(sess)
        pipe.prepare(sess, str(tmp_path / f"prep_{idx_c}"), bake_gain=False)
        eid = next(e.entry_id for e in sess.transfer_manifest if e.output_filename == out_name)
        sess.daw_state["cubase"] = {"folders": [{"id": "f1", "name": "GTR"}], "assignments": {eid: "f1"}}
        ot = next(o for o in sess.output_tracks if o.filename == out_name)
        gain_db = ot.processor_results["bimodal_normalize"].gain_db
        aud, _ = sf.read(ot.processed_filepath or ot.filepath, dtype="float64")
        disk_pk = 20.0 * np.log10(float(np.max(np.abs(aud))))
        disk_tp = measure_true_peak_db(aud, sr)

        assigned, _ = build_leaf_track_metadata(sess, "cubase", {})
        stem = out_name.rsplit(".", 1)[0]
        meta = assigned[stem]
        assert meta.raw_peak_db == pytest.approx(disk_pk, abs=0.1)
        assert meta.post_true_peak_db == pytest.approx(disk_tp + gain_db, abs=0.1)
        unassigned_node = build_unassigned_leaf_node(meta)
        assert unassigned_node["pre_insert_peak_db"] == pytest.approx(disk_pk, abs=0.1)
        assert unassigned_node["pre_fader_peak_db"] == pytest.approx(disk_pk + gain_db, abs=0.1)

        node = {
            "name": stem, "role": "leaf", "clip_gain_db": gain_db,
            "recommended_fader_db": ot.processor_results["bimodal_normalize"].data["fader_offset"],
            "pre_insert_peak_db": disk_pk, "pre_insert_rms_db": meta.raw_rms_db,
            "pre_fader_peak_db": disk_pk + gain_db, "pre_fader_rms_db": (meta.raw_rms_db or -18.0) + gain_db,
            "post_fader_peak_db": disk_pk + gain_db + ot.processor_results["bimodal_normalize"].data["fader_offset"],
            "net_gain_delta_db": gain_db + ot.processor_results["bimodal_normalize"].data["fader_offset"],
        }
        ctx_pop = LeafRenderContext(
            daw_mode="cubase", gain_mode="clip_gain_and_fader", rms_off=0.0,
            target_pk=-6.0, staging_enabled=True, leaf_shift_db=0.0, shift_summary=resolve_tier0_shift_summary({}),
        )
        expl = build_graph_node_explanation(stem, "leaf", node, {}, render_ctx=ctx_pop, leaf_meta=meta)
        tp_rows = [r for r in expl.rows if r.label == "True Peak"]
        assert tp_rows and tp_rows[0].color_hex == POPOVER_RED
        assert meta.post_true_peak_db is not None
        assert f"{meta.post_true_peak_db:.1f} dBTP" in tp_rows[0].value


def test_table_fader_and_net_delta_cells_show_styled_breakdown_popover_and_dismiss() -> None:
    from PySide6.QtGui import QHelpEvent

    app = _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        panel.show_graph(_p95_cubase_graph(), staging_enabled=True, leaf_meta=_p95_meta())
        panel.resize(1200, 700)
        panel.show()
        app.processEvents()

        row = panel._row_by_node["Bass drum_01"]
        for col in (6, 8):
            vrect = panel.table.visualRect(panel.table.model().index(row, col))
            pos = vrect.center()
            gpos = panel.table.viewport().mapToGlobal(pos)
            ev = QHelpEvent(QEvent.Type.ToolTip, pos, gpos)
            handled = panel.table.viewportEvent(ev)
            app.processEvents()
            assert handled is True
            pop = panel.table.breakdown_popover
            assert pop.isVisible()
            assert bool(pop.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
            assert pop.width() <= 430
            assert "Effective fader: -0.5 dB" in pop._body.text()
            assert "uniform across TIER 0" in pop._body.text()
            assert "border-left: 3px solid" in pop.styleSheet()

        # Esc dismisses the styled table breakdown popover cleanly and disables Esc shortcut
        assert panel._esc_shortcut.isEnabled()
        panel._on_escape_pressed()
        app.processEvents()
        assert not panel.table.breakdown_popover.isVisible()
        assert not panel._esc_shortcut.isEnabled()

        # Moving onto adjacent Outlier checkbox or BusFaderSpinBox cellWidgets dismisses cleanly
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QEnterEvent

        kik_spin = panel.table.cellWidget(panel._row_by_node["KIK"], 6)
        assert kik_spin is not None
        for cell_widget in (panel._outlier_cb_by_file["Bass drum_01.wav"], kik_spin):
            vrect = panel.table.visualRect(panel.table.model().index(row, 8))
            panel.table.viewportEvent(
                QHelpEvent(QEvent.Type.ToolTip, vrect.center(), panel.table.viewport().mapToGlobal(vrect.center()))
            )
            app.processEvents()
            assert panel.table.breakdown_popover.isVisible()
            lpt = QPointF(cell_widget.rect().center())
            gpt = QPointF(cell_widget.mapToGlobal(cell_widget.rect().center()))
            QApplication.sendEvent(cell_widget, QEnterEvent(lpt, lpt, gpt))
            app.processEvents()
            assert not panel.table.breakdown_popover.isVisible()

        # Collapsing TIER 0 programmatically also dismisses any visible breakdown popover
        out_row = panel._row_by_node["Vocoder_01"]
        vrect = panel.table.visualRect(panel.table.model().index(out_row, 6))
        panel.table.viewportEvent(
            QHelpEvent(QEvent.Type.ToolTip, vrect.center(), panel.table.viewport().mapToGlobal(vrect.center()))
        )
        app.processEvents()
        assert panel.table.breakdown_popover.isVisible()
        assert "Outlier status: auto outlier" in panel.table.breakdown_popover.plain_text
        panel.set_tier0_collapsed(True)
        app.processEvents()
        assert not panel.table.breakdown_popover.isVisible()

        # 0.0 dB track inside a uniformly shifted TIER 0 session is flagged amber drift, not green balanced
        g_shift = _p95_cubase_graph()
        drifted = dict(g_shift["nodes"]["Bass drum_01"], net_gain_delta_db=0.0)
        from sessionprepgui.daw.signal_flow_node_popover import build_leaf_fader_breakdown_card
        card = build_leaf_fader_breakdown_card(
            drifted,
            _p95_meta()["Bass drum_01"],
            LeafRenderContext(
                daw_mode="cubase", gain_mode="clip_gain_and_fader",
                shift_summary=resolve_tier0_shift_summary(g_shift),
            ),
        )
        assert "differs from -3.5 dB" in card.summary_line and card.accent_color == "#ffaa00"
    finally:
        dispose_window(panel)


def test_graph_hover_popover_bridge_allows_clicking_pin_and_edit_links(monkeypatch) -> None:
    from PySide6.QtGui import QCursor

    app = _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode="clip_gain_and_fader")
        panel.show_graph(_p95_cubase_graph(), staging_enabled=True, leaf_meta=_p95_meta())
        panel.view_toggle.graph_btn.click()
        panel.resize(1200, 700)
        panel.show()
        app.processEvents()

        gview = panel.graph_view
        pinned: list[str] = []
        edited: list[str] = []
        gview.node_selected.connect(pinned.append)
        gview.node_edit_requested.connect(edited.append)
        # Prevent _open_bus_override_dialog's modal QDialog.exec() from blocking headless tests
        gview.node_edit_requested.disconnect(panel._open_bus_override_dialog)
        monkeypatch.setattr(panel, "_open_bus_override_dialog", lambda _bus: None)
        monkeypatch.setattr(QCursor, "pos", staticmethod(lambda: QPoint(-99999, -99999)))

        # Hover Bass drum_01 -> open popover -> leave card starts bridge grace timer (does NOT vanish instantly!)
        gview._on_card_hover("Bass drum_01")
        gview._on_hover_timer_timeout()
        pop = gview._hover_popover
        assert pop.isVisible() and pop.current_node == "Bass drum_01"
        assert bool(pop.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        assert "href='pin'" in pop._body.text()
        assert panel._esc_shortcut.isEnabled()

        gview._on_card_hover(None)
        assert pop.isVisible() and gview._dismiss_timer.isActive()
        assert gview._active_highlight_node() == "Bass drum_01"

        # Moving cursor into the popover cancels dismiss and keeps popover open
        gview._on_popover_hover_changed(True)
        assert not gview._dismiss_timer.isActive() and pop.isVisible()

        # Real mouse click on "Click to pin path trace" pins Bass drum_01, shows Path Bar, and clears Esc shortcut
        click_pt = QPoint(40, max(4, pop._body.height() - 8))
        QTest.mouseClick(pop._body, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, click_pt)
        app.processEvents()
        assert not pop.isVisible()
        assert not panel._esc_shortcut.isEnabled()
        assert pinned == ["Bass drum_01"]
        assert gview._selected_node == "Bass drum_01"
        assert panel.path_bar.isVisible() and "Bass drum_01" in panel.path_text()

        # Hovering staged bus KIK exposes clickable edit link and emits node_edit_requested (unstaged terminal omits edit)
        gview._on_card_hover("KIK")
        gview._on_hover_timer_timeout()
        gview._on_card_hover(None)
        gview._on_popover_hover_changed(True)
        assert pop.isVisible() and "href='edit'" in pop._body.text()
        pop._body.linkActivated.emit("edit")
        app.processEvents()
        assert not pop.isVisible()
        assert not panel._esc_shortcut.isEnabled()
        assert edited == ["KIK"]

        unstaged_term = dict(_p95_cubase_graph()["nodes"]["MIX 1"], staged=False)
        exp_ut = build_graph_node_explanation(
            "MIX 1", "terminal", unstaged_term, _p95_cubase_graph(),
            render_ctx=LeafRenderContext(daw_mode="cubase", staging_enabled=True),
        )
        assert all(href != "edit" for href, _lbl in exp_ut.footer_actions)

        # Leaving popover without clicking dismisses cleanly (and re-arms if cursor stays on frame border)
        gview._on_card_hover("KIK")
        gview._on_hover_timer_timeout()
        gview._on_card_hover(None)
        gview._on_popover_hover_changed(False)
        monkeypatch.setattr(QCursor, "pos", staticmethod(lambda: pop.frameGeometry().topLeft()))
        gview._on_dismiss_timer_timeout()
        assert pop.isVisible() and gview._dismiss_timer.isActive()
        monkeypatch.setattr(QCursor, "pos", staticmethod(lambda: QPoint(-99999, -99999)))
        gview._on_dismiss_timer_timeout()
        assert not pop.isVisible() and not panel._esc_shortcut.isEnabled()
    finally:
        dispose_window(panel)


def test_v13_table_and_graph_overlays_render_pills_cut_context_and_inset_callout() -> None:
    from sessionprepgui.daw.signal_flow_node_popover import (
        GraphNodeHoverPopover,
        TableBreakdownPopover,
        build_bus_breakdown_card,
        build_leaf_fader_breakdown_card,
    )

    app = _qapp()
    ctx = LeafRenderContext(
        daw_mode="cubase", gain_mode="clip_gain_and_fader", rms_off=0.0, target_pk=-6.0,
        staging_enabled=True, fader_ceiling_db=6.0, headroom_mode="auto_balanced",
        fader_headroom_db=8.0, max_balance_spread_db=0.0,
    )
    leaf_nd = {
        "track_name": "Bass drum_01", "track_type": "Audio", "format": "Stereo",
        "classification": "Peak", "governing": "Peak",
        "out_cut_id": "C0", "cut_display_label": "C0", "cut_potential_db": -2.0,
        "pre_insert_peak_db": -3.0, "pre_insert_rms_db": -15.2,
        "clip_gain_db": -3.0, "unrelaxed_pre_gain_db": -3.0,
        "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
        "recommended_fader_db": 1.0, "post_fader_peak_db": -5.0, "post_fader_rms_db": -17.2,
        "net_gain_delta_db": -2.0, "relaxation_db": 0.0, "quantization_attenuation_db": 0.0,
        "ride_room_shortfall_db": 0.0,
    }
    bus_nd = {
        "track_name": "ALLDRM", "track_type": "Aux", "format": "Stereo",
        "classification": "Peak", "governing": "Peak", "staged": True,
        "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
        "in_cut_id": "C1", "out_cut_id": "C1", "cut_display_label": "C1\u00b7Lock",
        "in_cut_potential_db": -3.8, "cut_potential_db": -3.8, "is_cut_locked": True,
        "pre_insert_peak_db": -4.2, "pre_insert_rms_db": -16.8,
        "recommended_trim_db": -1.8, "recommended_fader_db": 1.8, "auto_fader_db": 1.8,
        "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.6,
        "post_fader_peak_db": -4.2, "post_fader_rms_db": -16.8,
        "net_gain_delta_db": 0.0, "relaxation_db": 0.0, "quantization_attenuation_db": 0.0,
        "ride_room_shortfall_db": 0.0, "upstream_tracks": ["cKIK", "cDRM"],
    }
    meta = LeafTrackMeta(
        "Bass drum_01", "Bass drum_01.wav", 2, "KIK", "KIK", True,
        strip_summary="Force On \u00b7 1", planned_pre_db=-3.0, planned_fader_db=1.0,
        source_filename="Bass drum_01.wav",
    )

    tpop = TableBreakdownPopover()
    gpop = GraphNodeHoverPopover()
    try:
        lcard = build_leaf_fader_breakdown_card(leaf_nd, meta, ctx)
        assert lcard.title == "Effective fader: +1.0 dB \u00b7 Cut C0 (-2.0 dB)"
        assert any("+5.0 dB ride room" in ln for ln in lcard.detail_lines)
        assert any("Balanced 60% reserve" in ln and "Normal \u2264 +2.4 dB on Cubase" in ln for ln in lcard.detail_lines)
        assert lcard.summary_line == "Relax 0.0 \u00b7 QuantAtten 0.0 \u00b7 Shortfall 0.0 dB \u00b7 Spread 0.00 dB \u2713"
        tpop.show_for_cell(lcard, QRect(100, 100, 80, 24))
        app.processEvents()
        assert tpop.width() <= 430 and "border-radius: 5px" in tpop.styleSheet()

        bcard = build_bus_breakdown_card(bus_nd, ctx)
        assert bcard is not None and "ALLDRM \u00b7 Cut C1\u00b7Lock (-3.8 dB)" in bcard.title
        assert any("Mandatory summing lock" in ln for ln in bcard.detail_lines)
        assert "Relax 0.0 \u00b7 QuantAtten 0.0 \u00b7 Shortfall 0.0 dB \u00b7 Spread 0.00 dB \u2713" == bcard.summary_line

        bexp = build_graph_node_explanation("ALLDRM", "bus", bus_nd, {"target_rms_db": -18.0}, render_ctx=ctx)
        assert bexp.badge == "C1\u00b7Lock \u00b7 Peak" and bexp.badge_bg and bexp.badge_border
        assert "In: Cut C1 (-3.8 dB) \u2192 Out: Cut C1 (-3.8 dB) \u00b7 Lock" in bexp.subtitle
        assert bexp.callout_summary == "Relax 0.0 \u00b7 QuantAtten 0.0 \u00b7 Shortfall 0.0 dB \u00b7 Spread 0.00 dB \u2713"
        assert any(r.label == "Bus Out (Pk / RMS)" for r in bexp.bottom_rows)
        assert "huber" not in bexp.plain_text.lower()
        gpop.show_for_node("ALLDRM", bexp, QRect(100, 100, 120, 60))
        app.processEvents()
        assert gpop.width() <= 430 and "#15191e" in gpop._body.text()

        # Relaxed v13 outlier leaf equation uses applied inverse (-actual_pre) so terms sum cleanly to effective fader
        rel_nd = dict(
            leaf_nd, track_name="Vocoder_01", clip_gain_db=-6.0, unrelaxed_pre_gain_db=-7.0,
            recommended_fader_db=4.0, relaxation_db=1.0, is_rebalance_outlier=True,
        )
        rel_meta = LeafTrackMeta(
            "Vocoder_01", "Vocoder_01.wav", 2, "VOX", "VOX", True,
            planned_pre_db=-6.0, planned_fader_db=4.0, source_filename="Vocoder_01.wav",
            rebalance_outlier=True, rebalance_auto_outlier=True, outlier_relaxed_db=1.0,
            gain_before_outlier_relax_db=-7.0, post_true_peak_db=-3.2,
        )
        rexp = build_graph_node_explanation("Vocoder_01", "leaf", rel_nd, {"target_rms_db": -18.0}, render_ctx=ctx, leaf_meta=rel_meta)
        assert rexp.badge == "Peak +1.0"
        assert any("+6.0 dB applied inverse (cancels -6.0 dB Clip Gain; unrelaxed -7.0 dB" in ln for ln in rexp.equation_lines)
        assert any("= +4.0 dB fader" in ln for ln in rexp.equation_lines)
    finally:
        tpop.close()
        gpop.close()
