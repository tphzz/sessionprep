"""Promoted Phase 1 GUI, CLI Ride-Room validation, schema v13 recall, and 7-DAW leaf writeback tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import db_to_linear, load_track
from sessionpreplib.config import (
    FADER_REBALANCE_P95,
    FADER_REBALANCE_P100,
    HEADROOM_MODE_AUTO_BALANCED,
    HEADROOM_MODE_CUSTOM,
    default_config,
)
from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.export_readback import (
    read_daw_export_controls,
    verify_daw_export_readback,
)
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    SessionContext,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.signal_flow.analysis import DRY_OUTPUT_SCOPE_NOTE
from sessionpreplib.signal_flow.models import GAIN_MODE_CLIP_AND_FADER
from sessionprepgui.session.io import (
    CURRENT_VERSION,
    _migrate,
    deserialize_session_state,
    serialize_session_state,
)


def _qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _v13_sample_nodes() -> dict[str, dict[str, Any]]:
    return {
        "Kick": {
            "track_name": "Kick", "track_type": "Audio", "format": "Stereo",
            "classification": "Peak", "governing": "Peak",
            "in_cut_id": None, "out_cut_id": "C0", "cut_display_label": "C0", "cut_potential_db": -1.1,
            "pre_insert_peak_db": -3.0, "pre_insert_rms_db": -15.2,
            "clip_gain_db": -3.0, "recommended_fader_db": 1.9, "net_gain_delta_db": -1.1,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
            "post_fader_peak_db": -4.1, "post_fader_rms_db": -16.3, "ride_room_available_db": 4.1,
        },
        "Vocoder": {
            "track_name": "Vocoder", "track_type": "Audio", "format": "Stereo",
            "classification": "Peak", "governing": "Peak",
            "in_cut_id": None, "out_cut_id": "C0", "cut_display_label": "C0", "cut_potential_db": -1.1,
            "pre_insert_peak_db": 1.0, "pre_insert_rms_db": -13.8,
            "clip_gain_db": -5.1, "recommended_fader_db": 4.0, "net_gain_delta_db": -1.1,
            "pre_fader_peak_db": -4.1, "pre_fader_rms_db": -18.9,
            "post_fader_peak_db": -0.1, "post_fader_rms_db": -14.9,
            "is_rebalance_outlier": True, "is_auto_outlier": True, "relaxation_db": 1.9,
            "ride_room_available_db": 2.0,
        },
        "KIK": {
            "track_name": "KIK", "track_type": "RoutingFolder", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True,
            "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
            "in_cut_id": "C0", "out_cut_id": "C1", "cut_display_label": "C1",
            "in_cut_potential_db": -1.1, "cut_potential_db": -3.1,
            "pre_insert_peak_db": -4.1, "pre_insert_rms_db": -16.3,
            "recommended_trim_db": -1.9, "recommended_fader_db": -0.1, "auto_fader_db": -0.1,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
            "post_fader_peak_db": -6.1, "post_fader_rms_db": -18.3,
            "net_gain_delta_db": -2.0, "upstream_tracks": ["Kick"],
        },
        "HIT": {
            "track_name": "HIT", "track_type": "RoutingFolder", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True,
            "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
            "in_cut_id": "C0", "out_cut_id": "C1", "cut_display_label": "C1",
            "in_cut_potential_db": -1.1, "cut_potential_db": -3.1,
            "pre_insert_peak_db": -0.1, "pre_insert_rms_db": -14.9,
            "recommended_trim_db": -5.9, "recommended_fader_db": 3.9, "auto_fader_db": 3.9,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -20.8,
            "post_fader_peak_db": -2.1, "post_fader_rms_db": -16.9,
            "net_gain_delta_db": -2.0, "is_rebalance_outlier": True, "is_auto_outlier": True,
            "upstream_tracks": ["Vocoder"],
        },
        "ALLDRM": {
            "track_name": "ALLDRM", "track_type": "Aux", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True,
            "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
            "in_cut_id": "C2", "out_cut_id": "C2", "cut_display_label": "C2\u00b7Lock",
            "in_cut_potential_db": -3.3, "cut_potential_db": -3.3, "is_cut_locked": True,
            "pre_insert_peak_db": -6.1, "pre_insert_rms_db": -18.3,
            "recommended_trim_db": 0.1, "recommended_fader_db": -0.1, "auto_fader_db": -0.1,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
            "post_fader_peak_db": -6.1, "post_fader_rms_db": -18.3,
            "net_gain_delta_db": 0.0, "upstream_tracks": ["KIK"],
        },
        "cKIK": {
            "track_name": "cKIK", "track_type": "Aux", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True,
            "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
            "in_cut_id": "C1", "out_cut_id": "C2", "cut_display_label": "C2",
            "in_cut_potential_db": -3.1, "cut_potential_db": -3.3,
            "pre_insert_peak_db": -6.1, "pre_insert_rms_db": -18.3,
            "recommended_trim_db": 0.1, "recommended_fader_db": -0.3, "auto_fader_db": -0.3,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -18.2,
            "post_fader_peak_db": -6.3, "post_fader_rms_db": -18.5,
            "net_gain_delta_db": -0.2, "upstream_tracks": ["ALLDRM"],
        },
        "MIX 1": {
            "track_name": "MIX 1", "track_type": "Aux", "format": "Stereo",
            "classification": "Peak", "governing": "Peak", "staged": True,
            "is_terminal": True, "staging_strategy": "trim_only",
            "slot_a_trim_plugin": "Channel Pre-Gain",
            "in_cut_id": "C2", "out_cut_id": None, "cut_display_label": "Term",
            "in_cut_potential_db": -3.3, "cut_potential_db": -6.8,
            "pre_insert_peak_db": -2.5, "pre_insert_rms_db": -16.0,
            "recommended_trim_db": -3.5, "recommended_fader_db": 0.0, "auto_fader_db": 0.0,
            "pre_fader_peak_db": -6.0, "pre_fader_rms_db": -19.5,
            "post_fader_peak_db": -6.0, "post_fader_rms_db": -19.5,
            "net_gain_delta_db": -3.5, "upstream_tracks": ["cKIK", "HIT"],
        },
        "Stereo Out": {
            "track_name": "Stereo Out", "track_type": "Master", "format": "Stereo",
            "classification": "Peak", "cut_display_label": "\u2014",
            "pre_insert_peak_db": -6.0, "pre_insert_rms_db": -19.5,
            "post_fader_peak_db": -6.0, "post_fader_rms_db": -19.5,
            "true_peak_db": -5.8, "true_peak_verified": True, "upstream_tracks": ["MIX 1"],
        },
    }


def _v13_sample_graph() -> dict[str, Any]:
    return {
        "samplerate": 48000,
        "target_peak_db": -6.0,
        "target_rms_db": -18.0,
        "pan_law_db": -3.0,
        "dbfs_convention": "standard",
        "solver_mode": "v13",
        "headroom_mode": "auto_balanced",
        "strict_bus_relaxation": False,
        "leaf_fader_shift_db": -1.1,
        "cut_potentials": {"C0": -1.1, "C1": -3.1, "C2": -3.3},
        "cut_labels": {"C0": "C0", "C1": "C1", "C2": "C2"},
        "cut_members": {
            "C0": ["Kick", "Vocoder"],
            "C1": ["KIK", "HIT"],
            "C2": ["ALLDRM", "cKIK"],
        },
        "topological_order": ["Kick", "Vocoder", "KIK", "HIT", "ALLDRM", "cKIK", "MIX 1", "Stereo Out"],
        "edges": [
            {"source": "Kick", "target": "KIK", "bus_name": "KIK", "kind": "main"},
            {"source": "Vocoder", "target": "HIT", "bus_name": "HIT", "kind": "main"},
            {"source": "KIK", "target": "ALLDRM", "bus_name": "ALLDRM", "kind": "main"},
            {"source": "ALLDRM", "target": "cKIK", "bus_name": "cKIK", "kind": "main"},
            {"source": "cKIK", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "HIT", "target": "MIX 1", "bus_name": "MIX 1", "kind": "main"},
            {"source": "MIX 1", "target": "Stereo Out", "bus_name": "Stereo Out", "kind": "main"},
        ],
        "recommended_bus_faders": {"KIK": -2.0, "HIT": -2.0, "ALLDRM": 0.0, "cKIK": -0.2, "MIX 1": 0.0},
        "recommended_slot_a_trims": {"KIK": 0.0, "HIT": 0.0, "ALLDRM": 0.0, "cKIK": 0.0, "MIX 1": -3.5},
        "preview_context": {
            "gain_staging_mode": "preserve_mix",
            "rebalance_mode": "p95",
            "phase2_rebalance_shift_db": -1.1,
            "phase2_driver_tracks": ["Kick"],
            "phase2_outlier_tracks": ["Vocoder"],
            "phase2_rebalance_unit_count": 12,
        },
        "balance_validation": {
            "status": "converged_shifted",
            "solver_mode": "v13",
            "headroom_mode": "auto_balanced",
            "converged": True,
            "passes": 1,
            "leaf_fader_shift_db": -1.1,
            "max_balance_spread_db": 0.0,
            "dry_balance_verified": True,
            "dry_output_verified": True,
            "dry_output_peak_db": -6.0,
            "dry_output_true_peak_db": -5.8,
            "true_peak_unverified": False,
            "ride_room_reduced": False,
            "cut_potentials": {"C0": -1.1, "C1": -3.1, "C2": -3.3},
            "taper_health": {
                "unit_count": 11,
                "median_fader_db": -0.8,
                "mean_abs_fader_db": 1.6,
                "comfort_band_pct": 90.9,
                "comfort_band_low_db": -6.0,
                "comfort_band_high_db": 2.4,
                "outlier_count": 1,
                "outlier_tracks": ["Vocoder"],
            },
            "summary": "Dry Balance Verified across 3 Cuts (0.00 dB spread)",
        },
        "nodes": _v13_sample_nodes(),
    }


def test_preferences_headroom_profile_wiring_dims_custom_and_strict_bus_while_help_stays_clickable() -> None:
    from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QPushButton
    from sessionprepgui.prefs.dialog import PreferencesDialog
    from tests.unit.qt_helpers import dispose_window

    _qapp()
    dlg = PreferencesDialog(copy.deepcopy(default_config()), initial_preset_section="gain_staging")
    try:
        by_key = dict(dlg._cfg_widgets["gain_staging"])
        mode_cb = by_key["fader_headroom_mode"]
        custom_spin = by_key["fader_headroom_db"]
        post_cb = by_key["fader_post_headroom_enabled"]
        post_spin = by_key["fader_post_max_peak_db"]
        relax_cb = by_key["fader_rebalance_outlier_relax"]
        strict_cb = by_key["fader_strict_bus_relaxation"]
        assert isinstance(mode_cb, QComboBox) and isinstance(custom_spin, QDoubleSpinBox)
        assert isinstance(post_cb, QCheckBox) and isinstance(post_spin, QDoubleSpinBox)
        assert isinstance(relax_cb, QCheckBox) and isinstance(strict_cb, QCheckBox)

        assert custom_spin.isEnabled() is False
        assert post_cb.isChecked() is True and post_spin.isEnabled() is True
        assert strict_cb.isEnabled() is True
        help_btns = [b for b in custom_spin.parentWidget().findChildren(QPushButton) if b.text() == "?"]
        assert help_btns and all(b.isEnabled() for b in help_btns)

        post_cb.setChecked(False)
        assert post_spin.isEnabled() is False
        post_help_btns = [b for b in post_spin.parentWidget().findChildren(QPushButton) if b.text() == "?"]
        assert post_help_btns and all(b.isEnabled() for b in post_help_btns)
        post_cb.setChecked(True)
        assert post_spin.isEnabled() is True

        custom_idx = mode_cb.findData(HEADROOM_MODE_CUSTOM)
        assert custom_idx >= 0
        mode_cb.setCurrentIndex(custom_idx)
        assert custom_spin.isEnabled() is True
        relax_cb.setChecked(False)
        assert strict_cb.isEnabled() is False
        strict_help_btns = [b for b in strict_cb.parentWidget().findChildren(QPushButton) if b.text() == "?"]
        assert strict_help_btns and all(b.isEnabled() for b in strict_help_btns)
        relax_cb.setChecked(True)
        assert strict_cb.isEnabled() is True
    finally:
        dispose_window(dlg)


def test_signal_flow_v13_cut_badges_bus_outliers_cut_legend_and_zero_huber_jargon() -> None:
    from PySide6.QtWidgets import QCheckBox
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
    from tests.unit.qt_helpers import dispose_window

    app = _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode=GAIN_MODE_CLIP_AND_FADER)
        panel.set_rebalance_context("p95", baseline_mode="p95", enabled=True)
        bus_toggles: list[tuple[str, Any]] = []
        panel.bus_outlier_override_toggled.connect(lambda bn, ov: bus_toggles.append((bn, ov)))

        panel.show_graph(_v13_sample_graph(), staging_enabled=True)
        panel.resize(1200, 700)
        panel.show()
        app.processEvents()

        assert panel.table.columnCount() == 11
        assert panel.table.horizontalHeaderItem(1).text() == "Cut"
        assert panel.table.item(panel._row_by_node["Kick"], 1).text() == "C0"
        assert panel.table.item(panel._row_by_node["KIK"], 1).text() == "C1"
        assert panel.table.item(panel._row_by_node["ALLDRM"], 1).text() == "C2\u00b7Lock"
        assert panel.table.item(panel._row_by_node["MIX 1"], 1).text() == "Term"

        assert "Dry Balance Verified" in panel.status_pill.text()
        assert "3 Cuts" in panel.status_pill.text()
        assert DRY_OUTPUT_SCOPE_NOTE in panel.status_pill.toolTip()
        assert "huber" not in panel.status_pill.toolTip().lower()
        assert "huber" not in panel._pill_html.lower()

        hit_cb = panel.table.cellWidget(panel._row_by_node["HIT"], 9).findChild(QCheckBox)
        kik_cb = panel.table.cellWidget(panel._row_by_node["KIK"], 9).findChild(QCheckBox)
        assert hit_cb is not None and hit_cb.isChecked() is True
        assert kik_cb is not None and kik_cb.isChecked() is False
        assert panel.table.cellWidget(panel._row_by_node["ALLDRM"], 9) is None
        assert panel.table.cellWidget(panel._row_by_node["MIX 1"], 9) is None
        hit_cb.setChecked(False)
        kik_cb.setChecked(True)
        assert bus_toggles == [("HIT", False), ("KIK", True)]

        panel.view_toggle.graph_btn.click()
        app.processEvents()
        gview = panel.graph_view
        assert not gview.cut_legend_bar.isHidden()
        assert [p.cut_id for p in gview.cut_legend_bar._pills] == ["C0", "C1", "C2", "Term"]
        gview.cut_legend_bar._pills[1].click()
        assert gview._pinned_cut == "C1"
        assert gview._card_items["KIK"]._is_highlighted is True
        assert gview._card_items["Kick"]._is_highlighted is False
        for card in gview._card_items.values():
            assert "huber" not in card.explanation_plain_text().lower()
        assert DRY_OUTPUT_SCOPE_NOTE in gview._card_items["Stereo Out"].explanation_plain_text()
    finally:
        dispose_window(panel)


def test_signal_flow_dry_output_limit_pill_cut_keyboard_and_bus_focus_preservation() -> None:
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
    from tests.unit.qt_helpers import dispose_window

    app = _qapp()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("cubase", gain_mode=GAIN_MODE_CLIP_AND_FADER)
        panel.set_rebalance_context("p95", baseline_mode="p95", enabled=True)
        bad_graph = _v13_sample_graph()
        bad_graph["balance_validation"]["dry_output_verified"] = False
        bad_graph["balance_validation"]["dry_output_peak_db"] = -0.3
        panel.show_graph(bad_graph, staging_enabled=True)
        panel.resize(1200, 700)
        panel.show()
        app.processEvents()

        assert "Dry Output Limit Exceeded" in panel.status_pill.text()
        assert "Dry Balance Verified" not in panel.status_pill.text()

        # Re-render preserves focus on bus outlier checkbox
        hit_cb = panel._bus_outlier_cb_by_name["HIT"]
        hit_cb.setFocus()
        app.processEvents()
        assert hit_cb.hasFocus() is True
        panel.show_graph(_v13_sample_graph(), staging_enabled=True)
        app.processEvents()
        assert panel._bus_outlier_cb_by_name["HIT"].hasFocus() is True

        # Cut pill consumes Space/Esc via ShortcutOverride and Esc clears pinned cut
        panel.view_toggle.graph_btn.click()
        app.processEvents()
        pill = panel.graph_view.cut_legend_bar._pills[1]
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Escape):
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, key, Qt.KeyboardModifier.NoModifier)
            app.sendEvent(pill, ev)
            assert ev.isAccepted() is True
        pill.click()
        assert panel.graph_view.has_pinned_cut() is True
        assert panel._esc_shortcut.isEnabled() is True
        panel._on_escape_pressed()
        assert panel.graph_view.has_pinned_cut() is False
        assert panel._esc_shortcut.isEnabled() is False
    finally:
        dispose_window(panel)


def test_workspace_reset_phase3_persistence_and_legacy_config_migration(tmp_path: Path) -> None:
    from sessionprepgui.analysis.config_controller import SessionConfigController
    from sessionprepgui.batch.manager import BatchManager
    from sessionprepgui.daw.capabilities import SIGNAL_FLOW_STALE_LABELS
    from sessionprepgui.state import WorkspaceState

    _qapp()
    ws = WorkspaceState()
    ws.set_legacy_rebalance_baseline("legacy_v12")
    ws.strict_phase_groups = [{"group_id": "OH", "members": ["OH_L.wav", "OH_R.wav"], "comparison_tap": "MIX 1"}]
    ws.dry_null_config = {"max_residual_peak_db": -70.0}
    ws.stem_print_taps = [{"node_name": "KIK", "tap_point": "pre_fader", "peak_limit_db": -1.0, "true_peak_limit_dbtp": -1.0}]
    assert ws.flat_config()["_rebalance_solver_mode"] == "legacy_v12"

    # Lossless .spsession round-trip + BatchManager rehydration
    payload = serialize_session_state({
        "source_dir": str(tmp_path),
        "rebalance_baseline": ws.rebalance_baseline_token,
        "strict_phase_groups": ws.strict_phase_groups,
        "dry_null_config": ws.dry_null_config,
        "stem_print_taps": ws.stem_print_taps,
        "session_config": {"analysis": {"fader_headroom_db": 8.0}},
        "session_config_overrides": {},
        "tracks": [],
    })
    restored = deserialize_session_state(payload)
    assert restored["strict_phase_groups"] == ws.strict_phase_groups
    assert restored["dry_null_config"] == ws.dry_null_config
    assert restored["stem_print_taps"] == ws.stem_print_taps
    rehydrated = BatchManager(ws.config)._rehydrate_session(restored)
    assert rehydrated.strict_phase_groups == ws.strict_phase_groups
    assert rehydrated.dry_null_config == ws.dry_null_config
    assert rehydrated.stem_print_taps == ws.stem_print_taps

    # Editing a v13-only control in SessionConfigController deliberately migrates off legacy baseline
    statuses: list[str] = []

    class _StubShell:
        def show_status(self, msg: str, timeout: int = 0) -> None:
            statuses.append(msg)

        def dialog_parent(self) -> Any:
            return None

        def is_phase_enabled(self, _phase: int) -> bool:
            return False

    ws.session = SessionContext(tracks=[], output_tracks=[], config=ws.flat_config())
    ctrl = SessionConfigController(ws, _StubShell())  # type: ignore[arg-type]
    try:
        ctrl.init_session_config()
        ctrl.on_session_config_value_changed("analysis.fader_headroom_mode", "auto_extra_room")
        assert ws.rebalance_baseline_token is None
        assert ws.flat_config()["_rebalance_solver_mode"] == "v13"
        assert ws.session_overrides["analysis.fader_headroom_mode"] == "auto_extra_room"
        assert any("Migrated" in s for s in statuses)
    finally:
        ctrl.page.deleteLater()
        ctrl.deleteLater()

    # Workspace reset clears both legacy baseline and Phase 3 specs
    ws.set_legacy_rebalance_baseline("legacy_p100")
    ws.reset_workspace()
    assert ws.rebalance_baseline_token is None
    assert ws.strict_phase_groups == []
    assert ws.dry_null_config is None
    assert ws.stem_print_taps == []
    assert "bus_outliers" in SIGNAL_FLOW_STALE_LABELS


def test_cli_ride_room_flags_conflicts_and_v11_v12_v13_spsession_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = Path(__file__).resolve().parents[2]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import sessionprep as cli_mod
    from sessionprepgui.batch.manager import BatchManager
    from sessionprepgui.state import WorkspaceState

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", str(tmp_path), "--fader_headroom_db", "5.0"])
    ns_custom = cli_mod.parse_arguments()
    assert ns_custom.fader_headroom_mode == HEADROOM_MODE_CUSTOM
    assert ns_custom.fader_headroom_db == pytest.approx(5.0)

    monkeypatch.setattr(
        sys, "argv",
        ["sessionprep.py", str(tmp_path), "--fader_headroom_mode", "auto_extra_room", "--strict-bus-relaxation"],
    )
    ns_auto = cli_mod.parse_arguments()
    assert ns_auto.fader_headroom_mode == "auto_extra_room"
    assert ns_auto.strict_bus_relaxation is True

    monkeypatch.setattr(
        sys, "argv",
        ["sessionprep.py", str(tmp_path), "--fader_headroom_mode", "auto_balanced", "--fader_headroom_db", "4.0"],
    )
    with pytest.raises(SystemExit):
        cli_mod.parse_arguments()

    v11_mig = _migrate({
        "version": 11, "source_dir": str(tmp_path), "active_config_preset": "Default",
        "session_config": {"analysis": {"fader_headroom_db": 8.0}},
        "session_config_overrides": {}, "tracks": [],
    })
    assert v11_mig["version"] == CURRENT_VERSION == 14
    assert v11_mig["rebalance_baseline"] == "legacy_p100"
    assert v11_mig["session_config_overrides"] == {}

    v12_mig = _migrate({
        "version": 12, "source_dir": str(tmp_path), "active_config_preset": "Default",
        "session_config": {"analysis": {"fader_headroom_db": 8.0, "fader_rebalance_mode": FADER_REBALANCE_P95}},
        "session_config_overrides": {}, "tracks": [],
    })
    assert v12_mig["version"] == CURRENT_VERSION == 14
    assert v12_mig["rebalance_baseline"] == "legacy_v12"
    assert v12_mig["session_config_overrides"] == {}

    v13_mig = _migrate({
        "version": 13, "source_dir": str(tmp_path), "active_config_preset": "Default",
        "session_config": {"analysis": {"fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED}},
        "session_config_overrides": {}, "tracks": [],
    })
    assert v13_mig["version"] == CURRENT_VERSION == 14
    assert v13_mig["rebalance_baseline"] == "legacy_v13_no_post_cap"
    assert v13_mig["session_config"]["analysis"]["fader_post_headroom_enabled"] is False
    assert v13_mig["session_config_overrides"] == {}

    ws = WorkspaceState()
    bm = BatchManager(ws.config)
    for mig, expected_solver, expected_mode in (
        (v11_mig, "legacy_p100", FADER_REBALANCE_P100),
        (v12_mig, "legacy_v12", FADER_REBALANCE_P95),
        (v13_mig, "v13", FADER_REBALANCE_P95),
    ):
        ws.set_legacy_rebalance_baseline(mig["rebalance_baseline"])
        flat_gui = ws.flat_config()
        flat_bm = bm._build_rehydrated_flat_config(mig, ws.config)
        assert flat_gui["_rebalance_solver_mode"] == flat_bm["_rebalance_solver_mode"] == expected_solver
        assert flat_gui["fader_rebalance_mode"] == flat_bm["fader_rebalance_mode"] == expected_mode
        assert flat_gui["fader_post_headroom_enabled"] is False
        assert flat_bm["fader_post_headroom_enabled"] is False

    ser = serialize_session_state({
        "source_dir": str(tmp_path),
        "rebalance_baseline": "legacy_v12",
        "session_config": v12_mig["session_config"],
        "session_config_overrides": {},
        "tracks": [],
    })
    assert deserialize_session_state(ser)["rebalance_baseline"] == "legacy_v12"
    ws.set_legacy_rebalance_baseline(None)
    assert ws.flat_config()["_rebalance_solver_mode"] == "v13"
    assert ws.flat_config()["fader_headroom_mode"] == HEADROOM_MODE_AUTO_BALANCED


def _build_v13_writeback_session(tmp_path: Path, ceiling: float, *, gain_method: str = "clip_gain") -> SessionContext:
    """Create a < 0 dBFS session where a Phase 3 pre-fader print tap forces >= 2.5 dB leaf writeback."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    sr = 48000
    n = sr // 2
    t = np.arange(n, dtype=np.float64) / sr
    specs: list[tuple[str, str, float, bool]] = [
        ("BDR.wav", "BDR", -6.0, False),
        ("Bulk0.wav", "BDR", -4.0, False),
        ("Bulk1.wav", "BDR", -4.5, False),
        ("Bulk2.wav", "BDR", -5.0, False),
        ("Bulk3.wav", "BDR", -5.5, False),
        ("Bulk4.wav", "BDR", -6.0, False),
        ("Bulk5.wav", "BDR", -7.0, False),
        ("Bulk6.wav", "BDR", -8.0, False),
        ("Hot.wav", "HIT", -1.0, True),
    ]
    tracks: list[TrackContext] = []
    manifest: list[TransferEntry] = []
    for i, (nm, grp, pk_db, is_transient) in enumerate(specs):
        wav = tmp_path / nm
        if not wav.exists():
            sig = np.sin(2.0 * np.pi * (200.0 + 35.0 * i) * t) * db_to_linear(pk_db - (16.0 if is_transient else 0.0))
            if is_transient:
                env = np.exp(-np.arange(160) / 18.0) * np.sin(2.0 * np.pi * 1400.0 * np.arange(160) / sr)
                env = env / max(float(np.max(np.abs(env))), 1e-12) * db_to_linear(pk_db)
                sig[sr // 4:sr // 4 + 160] = env
            sf.write(wav, sig.astype(np.float32), sr, subtype="FLOAT")
        tc = load_track(str(wav))
        tc.group = grp
        tracks.append(tc)
        manifest.append(TransferEntry(f"e{i}", nm, nm[:-4], group=grp))
    cfg = {
        **default_config(),
        "_use_processed": False,
        "_fader_ceiling_db": ceiling,
        "target_peak": -6.0, "target_rms": -18.0,
        "fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED,
        "fader_rebalance_mode": FADER_REBALANCE_P95,
        "fader_rebalance_outlier_relax": True,
        "reaper_track_gain_method": gain_method, "reaper_strip_scope": "off",
        "ardour_track_gain_method": gain_method, "ardour_strip_scope": "off",
        "cubase_track_gain_method": gain_method, "cubase_strip_scope": "off",
        "studiopro_track_gain_method": gain_method, "studiopro_strip_scope": "off",
        "dawproject_track_gain_method": gain_method, "dawproject_strip_scope": "off",
        "logic_track_gain_method": gain_method, "logic_strip_scope": "off",
        "protools_strip_scope": "off",
    }
    pipe = Pipeline([], [PeakCappedRmsProcessor()], cfg, max_workers=1)
    sess = SessionContext(
        tracks=tracks, output_tracks=tracks, config=cfg,
        processors=[PeakCappedRmsProcessor()], project_name="V13Parity",
        transfer_manifest=manifest, gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        stem_print_taps=[{"node_name": "Hot", "tap_point": "pre_fader", "peak_limit_db": -9.0}],
    )
    pipe.plan(sess)
    return sess


def _assert_daw_export_readback_parity(
    daw_mode: str,
    artifact_path: Path,
    sf_dict: dict[str, Any],
    *,
    tolerance_db: float = 0.02,
    balance_tol_db: float = 0.10,
    uses_trim: bool = False,
    trim_plugin: str | None = None,
) -> None:
    """Assert serialized DAW artifact matches v13 controls and dry balance using deserialized readback."""
    nodes = sf_dict["nodes"]
    planned_faders: dict[str, float] = {}
    planned_clips: dict[str, float] = {}
    planned_trims: dict[str, float] = {}
    leaf_names: list[str] = []
    for name, nd in nodes.items():
        if nd.get("track_type") != "Audio":
            continue
        leaf_names.append(name)
        planned_faders[name] = float(nd["recommended_fader_db"])
        if uses_trim:
            planned_trims[name] = float(nd.get("leaf_trim_db") or 0.0)
        elif nd.get("clip_gain_db") is not None:
            planned_clips[name] = float(nd["clip_gain_db"])
    assert {"Hot", "Bulk0"} <= set(leaf_names)
    bdr_candidates = [nm for nm in leaf_names if nm == "BDR" or nm.startswith("BDR ") or nm.startswith("BDR_")]
    assert bdr_candidates, f"Expected BDR collision leaf in {leaf_names}"

    rep = verify_daw_export_readback(
        daw_mode, str(artifact_path), planned_faders,
        planned_trims=planned_trims or None,
        planned_clip_gains=planned_clips or None,
        trim_plugin=trim_plugin, tolerance_db=tolerance_db,
    )
    assert rep.passed is True, (
        f"{daw_mode} readback failed: max_err={rep.max_error_db:.4f} "
        f"missing={rep.missing_nodes} mismatches={rep.mismatches}"
    )
    rb_faders, rb_trims, rb_clips = read_daw_export_controls(daw_mode, str(artifact_path), trim_plugin=trim_plugin)
    bdr_name = bdr_candidates[0]
    nets = [
        (rb_trims[nm] if uses_trim else rb_clips[nm][0]) + rb_faders[nm]
        for nm in ("Hot", "Bulk0", bdr_name)
    ]
    assert (max(nets) - min(nets)) <= balance_tol_db, f"{daw_mode} serialized balance spread={max(nets) - min(nets):.4f}"


@pytest.mark.parametrize(
    ("daw_mode", "cls", "ceiling", "subpath"),
    [
        ("reaper", ReaperDawProcessor, 12.0, "rp/V13Parity.rpp"),
        ("ardour", ArdourDawProcessor, 6.0, "ar/V13Parity"),
        ("cubase", CubaseDawProcessor, 6.0, "cb/V13Parity.cpr"),
        ("protools", ProToolsDawProcessor, 12.0, "pt"),
        ("studiopro", StudioProDawProcessor, 10.0, "sp/V13Parity.song"),
        ("dawproject", DawProjectDawProcessor, 6.0, "dp/V13Parity.dawproject"),
        ("logic", LogicDawProcessor, 6.0, "lg/V13Parity.logicx"),
    ],
)
def test_v13_all_seven_daws_leaf_writeback_and_readback_parity(
    tmp_path: Path,
    daw_mode: str,
    cls: type,
    ceiling: float,
    subpath: str,
) -> None:
    """All 7 DAW exporters write >= 1 dB Phase 3 leaf deltas with <= 0.02 dB readback and <= 0.10 dB balance."""
    sess = _build_v13_writeback_session(tmp_path, ceiling)
    hot_tc = next(t for t in sess.tracks if t.filename == "Hot.wav")
    p2_hot_gain = float(hot_tc.processor_results["bimodal_normalize"].gain_db)
    proc = cls(is_blank_project=True)
    proc.configure(sess.config)
    proc.fetch(sess)
    fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {e.entry_id: fmap[e.group] for e in sess.transfer_manifest}
    out_target = tmp_path / subpath
    if daw_mode == "protools":
        out_target.mkdir(parents=True, exist_ok=True)
    results = proc.transfer(sess, str(out_target))
    assert results and all(r.success for r in results), [(r.command.command_type, r.error) for r in results if not r.success]
    sf_dict = sess.daw_state[proc.id]["signal_flow"]
    assert sf_dict["solver_mode"] == "v13"
    assert sf_dict["balance_validation"]["verification_boundary"] == "serialized"
    assert sf_dict["balance_validation"]["export_readback"]["passed"] is True
    v13_hot_cg = float(sf_dict["nodes"]["Hot"]["clip_gain_db"])
    assert abs(v13_hot_cg - p2_hot_gain) >= 1.5, f"{daw_mode}: Phase 3 did not move Hot clip gain ({p2_hot_gain} -> {v13_hot_cg})"

    if daw_mode == "ardour":
        artifact = next((tmp_path / "ar").rglob("*.ardour"))
    elif daw_mode == "protools":
        artifact = next((tmp_path / "pt").rglob("*.ptx"))
    else:
        artifact = out_target
    _assert_daw_export_readback_parity(daw_mode, artifact, sf_dict, tolerance_db=0.02, balance_tol_db=0.10)


def test_v13_trim_mode_writeback_and_readback_dawproject_and_studiopro(tmp_path: Path) -> None:
    """DAWproject VST3 trim mode (extra_blobs) and Studio Pro Mixtool trim mode serialize & read back cleanly."""
    # 1. DAWproject default trim mode with >= 2.5 dB Phase 3 leaf trim delta
    dp_sess = _build_v13_writeback_session(tmp_path / "dp_src", 6.0, gain_method="trim")
    dp_proc = DawProjectDawProcessor(is_blank_project=True)
    dp_proc.configure(dp_sess.config)
    dp_proc.fetch(dp_sess)
    fmap = {f["name"]: f["id"] for f in dp_sess.daw_state[dp_proc.id]["folders"]}
    dp_sess.daw_state[dp_proc.id]["assignments"] = {e.entry_id: fmap[e.group] for e in dp_sess.transfer_manifest}
    dp_out = tmp_path / "dp_trim.dawproject"
    res_dp = dp_proc.transfer(dp_sess, str(dp_out))
    assert res_dp and all(r.success for r in res_dp)
    sf_dp = dp_sess.daw_state[dp_proc.id]["signal_flow"]
    assert sf_dp["balance_validation"]["verification_boundary"] == "serialized"
    assert sf_dp["balance_validation"]["export_readback"]["passed"] is True
    _assert_daw_export_readback_parity("dawproject", dp_out, sf_dp, tolerance_db=0.02, balance_tol_db=0.10, uses_trim=True)

    # 2. Studio Pro trim mode + Mixtool plugin on both leaves and folder buses
    sp_sess = _build_v13_writeback_session(tmp_path / "sp_src", 10.0, gain_method="trim")
    sp_sess.config["studiopro_trim_plugin"] = "mixtool"
    sp_proc = StudioProDawProcessor(is_blank_project=True)
    sp_proc.configure(sp_sess.config)
    sp_proc.fetch(sp_sess)
    fmap_s = {f["name"]: f["id"] for f in sp_sess.daw_state[sp_proc.id]["folders"]}
    sp_sess.daw_state[sp_proc.id]["assignments"] = {e.entry_id: fmap_s[e.group] for e in sp_sess.transfer_manifest}
    sp_out = tmp_path / "sp_trim" / "V13Parity.song"
    res_sp = sp_proc.transfer(sp_sess, str(sp_out))
    assert res_sp and all(r.success for r in res_sp)
    sf_sp = sp_sess.daw_state[sp_proc.id]["signal_flow"]
    assert sf_sp["balance_validation"]["verification_boundary"] == "serialized"
    assert sf_sp["balance_validation"]["export_readback"]["passed"] is True
    _assert_daw_export_readback_parity(
        "studiopro", sp_out, sf_sp, tolerance_db=0.02, balance_tol_db=0.10, uses_trim=True, trim_plugin="mixtool",
    )


def test_v13_multi_cut_output_cap_converges_on_cubase_ardour_and_studiopro(tmp_path: Path) -> None:
    """Multi-cut C0->C1 non-grid dry-output cap converges cleanly (no false infeasible) on Cubase, Ardour, Studio Pro."""
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    tracks: list[TrackContext] = []
    manifest: list[TransferEntry] = []
    for i in range(6):
        wav = tmp_path / f"Ch{i}.wav"
        sig = np.sin(2.0 * np.pi * (180.0 + 40.0 * i) * t) * db_to_linear(-2.5)
        sf.write(wav, np.column_stack((sig, sig)).astype(np.float32), sr, subtype="FLOAT")
        tc = load_track(str(wav))
        tc.group = "DRM"
        tracks.append(tc)
        manifest.append(TransferEntry(f"e{i}", wav.name, f"Ch{i}", group="DRM"))
    for daw_mode, cls, ceil_db, sub in (
        ("cubase", CubaseDawProcessor, 6.0, "cb_mc/MC.cpr"),
        ("ardour", ArdourDawProcessor, 6.0, "ar_mc/MC"),
        ("studiopro", StudioProDawProcessor, 10.0, "sp_mc/MC.song"),
    ):
        cfg = {
            **default_config(),
            "_use_processed": False, "_fader_ceiling_db": ceil_db,
            "target_peak": -6.0, "target_rms": -18.0,
            "fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED,
            f"{daw_mode}_track_gain_method": "clip_gain",
            f"{daw_mode}_strip_scope": "off",
        }
        pipe = Pipeline([], [PeakCappedRmsProcessor()], cfg, max_workers=1)
        sess = SessionContext(
            tracks=tracks, output_tracks=tracks, config=cfg,
            processors=[PeakCappedRmsProcessor()], project_name="MC",
            transfer_manifest=manifest, gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        pipe.plan(sess)
        proc = cls(is_blank_project=True)
        proc.configure(sess.config)
        proc.fetch(sess)
        fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
        sess.daw_state[proc.id]["assignments"] = {e.entry_id: fmap["DRM"] for e in manifest}
        res = proc.transfer(sess, str(tmp_path / sub))
        assert res and all(r.success for r in res)
        sf_d = sess.daw_state[proc.id]["signal_flow"]
        bv = sf_d["balance_validation"]
        assert sf_d["cut_potentials"], f"{daw_mode}: cut_potentials collapsed to empty!"
        assert bv["dry_output_verified"] is True, f"{daw_mode}: dry_output_verified=False ({bv.get('conflict_diagnostics')})"
        assert bv["dry_output_peak_db"] is not None and bv["dry_output_peak_db"] <= -2.0 + 1e-6


def test_v13_stage_mix_buses_off_surfaces_dry_output_error_pill() -> None:
    """When Stage Mix Buses is off on a hot clipping mix, GUI pill & banner surface Dry Output Limit Exceeded."""
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel

    _app = QApplication.instance() or QApplication([])
    del _app

    panel = SignalFlowPanel()
    panel.set_daw_context("cubase")
    graph_dict = {
        "solver_mode": "v13",
        "cut_potentials": {"C0": 0.0},
        "nodes": {
            "Master": {"track_name": "Master", "track_type": "Master", "post_fader_peak_db": 1.2},
        },
        "balance_validation": {
            "solver_mode": "v13",
            "status": "unconverged",
            "summary": "Dry output peak +1.20 dBFS exceeds -2.0 dBFS safety limit",
            "dry_balance_verified": True,
            "dry_output_verified": False,
            "true_peak_unverified": False,
            "cut_count": 1,
        },
    }
    txt, _comp, _bg, _bdr, _fg, _hl = panel._pill_badge_spec(
        graph_dict, staging_enabled=False, ignore_balance=False, all_faders_unity=False,
    )
    assert "Dry Output Limit Exceeded" in txt
    panel._update_balance_strip(graph_dict, staging_enabled=False)
    assert panel._has_balance_banner is True
    panel.deleteLater()


def test_legacy_p100_recall_migrates_to_v13_on_toolbar_revert_and_prefs_and_detects_outlier() -> None:
    """Recalled v11 legacy_p100 session migrates cleanly on toolbar P95, Revert to Preset, and Preferences."""
    from sessionpreplib.config import FADER_REBALANCE_P90
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import ProcessorResult
    from sessionprepgui.analysis.config_controller import SessionConfigController
    from sessionprepgui.state import WorkspaceState

    _qapp()
    ws = WorkspaceState()
    ws.set_legacy_rebalance_baseline("legacy_p100")

    class _StubShell:
        def show_status(self, _msg: str, _timeout: int = 0) -> None:
            return None

        def dialog_parent(self) -> Any:
            return None

        def is_phase_enabled(self, _phase: int) -> bool:
            return False

    tracks: list[TrackContext] = []
    for name, gain_db, pk_db, rms_db in (
        ("Bass_01.wav", -0.2, -6.6, -17.8),
        ("Bass drum_01.wav", -3.0, -3.0, -15.2),
        ("Break Harm_01.wav", -1.1, -4.9, -19.1),
        ("Ch Harms_01.wav", 0.4, -6.4, -19.1),
        ("Ch Lead_01.wav", -0.6, -5.4, -20.6),
        ("Other Drums_01.wav", -2.1, -3.9, -20.8),
        ("Preco lead_01.wav", -1.5, -7.1, -16.5),
        ("Strings_01.wav", 0.6, -7.8, -18.6),
        ("Synths_01.wav", -3.5, -2.5, -16.9),
        ("Vocoder_01.wav", -7.0, 1.0, -13.8),
        ("Vs harms_01.wav", 2.8, -8.8, -22.4),
        ("Vs Lead copy_01.wav", 3.8, -11.4, -21.8),
    ):
        tc = TrackContext(name, f"/fake/{name}", None, 48000, 2, 48000, "24", "PCM_24", 1.0, status="OK")
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", gain_db, "Auto (Peak)", "peak",
            {"fader_offset": -gain_db, "detected_peak_db": pk_db, "detected_rms_db": rms_db, "governing": "Peak"},
        )
        tracks.append(tc)

    ws.session = SessionContext(
        tracks=tracks, output_tracks=tracks, config=ws.flat_config(),
        processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    ctrl = SessionConfigController(ws, _StubShell())  # type: ignore[arg-type]
    try:
        ctrl.init_session_config()
        # 1. Untouched legacy_p100 session stays on P100 (0 auto-outliers)
        assert ws.flat_config()["_rebalance_solver_mode"] == "legacy_p100"
        assert ws.flat_config()["fader_rebalance_mode"] == FADER_REBALANCE_P100

        # 2. Switching Phase 3 toolbar to P95 migrates legacy baseline -> v13 and detects Vocoder_01 as outlier
        ctrl.set_rebalance_mode_override(FADER_REBALANCE_P95)
        assert ws.rebalance_baseline_token is None
        assert ws.flat_config()["_rebalance_solver_mode"] == "v13"
        assert ws.flat_config()["fader_headroom_mode"] == HEADROOM_MODE_AUTO_BALANCED
        ws.session.config = {**ws.flat_config(), "_fader_ceiling_db": 6.0}
        apply_group_gains(ws.session, linked_groups=None, headroom_db=8.0, anchor=None, allow_disk_reload=False)
        assert "Vocoder_01.wav" in ws.session.gain_staging["bimodal_normalize"].rebalance_outlier_tracks

        # 3. Revert to Preset also clears legacy baseline back to active preset's v13 Ride-Room profile
        ws.set_legacy_rebalance_baseline("legacy_p100")
        ctrl.init_session_config()
        ctrl.on_session_config_reset()
        assert ws.rebalance_baseline_token is None
        assert ws.flat_config()["_rebalance_solver_mode"] == "v13"
        assert ws.flat_config()["fader_rebalance_mode"] == FADER_REBALANCE_P95

        # 4. Direct apply_group_gains with legacy_p100 solver token + explicit P90 no longer forces P100
        ws.session.config = {
            **default_config(), "_fader_ceiling_db": 6.0,
            "_rebalance_solver_mode": "legacy_p100", "fader_rebalance_mode": FADER_REBALANCE_P90,
        }
        apply_group_gains(ws.session, linked_groups=None, headroom_db=8.0, anchor=None, allow_disk_reload=False)
        assert "Vocoder_01.wav" in ws.session.gain_staging["bimodal_normalize"].rebalance_outlier_tracks
    finally:
        ctrl.page.deleteLater()
        ctrl.deleteLater()


def test_legacy_custom_headroom_edit_preserves_custom_mode_and_v12_override_toolbar_migrates() -> None:
    """Editing Custom headroom on recalled legacy keeps Custom enabled; toolbar P95 migrates v12 w/ P90 override."""
    from sessionpreplib.config import FADER_REBALANCE_P90
    from sessionprepgui.analysis.config_controller import SessionConfigController
    from sessionprepgui.state import WorkspaceState

    _qapp()
    ws = WorkspaceState()

    class _StubShell:
        def show_status(self, _msg: str, _timeout: int = 0) -> None:
            return None

        def dialog_parent(self) -> Any:
            return None

        def is_phase_enabled(self, _phase: int) -> bool:
            return False

    ws.session = SessionContext(
        tracks=[], output_tracks=[], config=ws.flat_config(),
        processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    ctrl = SessionConfigController(ws, _StubShell())  # type: ignore[arg-type]
    try:
        # 1. Editing Custom headroom (dB) on recalled legacy_p100 migrates to v13 while keeping Custom mode enabled
        ws.set_legacy_rebalance_baseline("legacy_p100")
        ctrl.init_session_config()
        ctrl.on_session_config_value_changed("analysis.fader_headroom_db", 5.5)
        assert ws.rebalance_baseline_token is None
        eff = ws.effective_session_config()["analysis"]
        assert eff["fader_headroom_mode"] == HEADROOM_MODE_CUSTOM
        assert eff["fader_headroom_db"] == pytest.approx(5.5)

        # 2. Recalled legacy_v12 with saved override P90 migrates cleanly when toolbar selects P95
        ws.session_overrides.clear()
        ws.set_legacy_rebalance_baseline("legacy_v12")
        ws.session_overrides["analysis.fader_rebalance_mode"] = FADER_REBALANCE_P90
        ctrl.init_session_config()
        ctrl.set_rebalance_mode_override(FADER_REBALANCE_P95)
        assert ws.rebalance_baseline_token is None
        assert ws.flat_config()["_rebalance_solver_mode"] == "v13"
        assert ws.flat_config()["fader_rebalance_mode"] == FADER_REBALANCE_P95
    finally:
        ctrl.page.deleteLater()
        ctrl.deleteLater()
