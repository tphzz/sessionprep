"""GUI tests for Ardour 7 / 8 / 9 Preferences, Signal Flow, Phase 3 readiness, Blank Project Mode, and Session IO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QTreeWidget, QWidget
import numpy as np
import pytest
import soundfile as sf

from sessionprepgui.daw.banners import format_audit_banner_header
from sessionprepgui.daw.capabilities import capabilities_for_processor, daw_mode_for_processor
from sessionprepgui.daw.signal_flow_graph_view import SignalFlowGraphView, _card_metric_lines
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel, _TRIM_SHORT_TAG
from sessionprepgui.prefs.ardour_prefs import (
    ArdourTemplatesWidget,
    build_ardour_trim_locked_row,
)
from sessionprepgui.prefs.config_pages import build_config_pages, read_config_widgets
from sessionprepgui.prefs.signal_chain_preview import compute_ardour_signal_chain
from sessionprepgui.session.io import _validate_daw_state
from sessionpreplib.config import build_structured_defaults, default_config
from sessionpreplib.daw_processors.ardour import BLANK_ARDOUR_INSTANCE_ID, ArdourDawProcessor
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_ardour_prefs_page_4_cards_locked_input_trim_and_signal_chain(
    qapp: Any, tmp_path: Path
) -> None:
    tree = QTreeWidget()
    preset = build_structured_defaults()
    tpl_path = str(tmp_path / "Rock_Mix_9" / "Rock_Mix_9.template")
    preset["daw_processors"]["ardour"]["ardour_templates"] = [
        {"name": "Rock_Mix_9", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]
    widgets_dict: dict[str, list[tuple[str, QWidget]]] = {}
    pages: dict[str, QWidget] = {}

    def _register(_item: Any, page: QWidget, key: str | None) -> None:
        if key:
            pages[key] = page

    custom = build_config_pages(tree, preset, widgets_dict, _register)
    assert "ardour" in custom
    ar_tpl_widget = custom["ardour"]
    assert isinstance(ar_tpl_widget, ArdourTemplatesWidget)
    assert ar_tpl_widget.get_templates() == [
        {"name": "Rock_Mix_9", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]

    ar_tpl_widget._on_add()
    spin_cell = ar_tpl_widget._table.cellWidget(1, 2)
    spin = spin_cell if isinstance(spin_cell, QDoubleSpinBox) else spin_cell.findChild(QDoubleSpinBox)
    assert isinstance(spin, QDoubleSpinBox)
    assert spin.minimum() == 0.0 and spin.maximum() == 12.0 and spin.value() == pytest.approx(6.0)
    ar_tpl_widget._table.removeRow(1)

    out_cfg = read_config_widgets(widgets_dict, custom)
    assert out_cfg["daw_processors"]["ardour"]["ardour_templates"] == [
        {"name": "Rock_Mix_9", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]

    cards = getattr(pages["daw_processors.ardour"], "_section_cards", {})
    assert list(cards.keys()) == [
        "General & Mix Templates",
        "Gain Staging & Bus Calibration",
        "Routing, Cleanup & Colors",
        "Strip Silence",
    ]

    from sessionpreplib.param_help import resolve_param_group, resolve_param_help

    spec_by_key = {s.key: s for s in ArdourDawProcessor.config_params()}
    ar_keys = [k for k, _w in widgets_dict["daw_processors.ardour"]]
    cleanup_keys = [k for k in ar_keys if resolve_param_group(spec_by_key[k]) == "Routing, Cleanup & Colors"]
    assert cleanup_keys == [
        "ardour_auto_route_folders",
        "ardour_remove_empty_folders",
        "ardour_apply_track_colors",
        "ardour_link_template_vcas",
    ]
    prune_cb = dict(widgets_dict["daw_processors.ardour"])["ardour_remove_empty_folders"]
    assert isinstance(prune_cb, QCheckBox) and prune_cb.isChecked() is True
    phelp = resolve_param_help(spec_by_key["ardour_remove_empty_folders"])
    assert phelp is not None and phelp.impact_scope == "phase3"

    locked_row, locked_editor = build_ardour_trim_locked_row()
    locked_texts = [lbl.text() for lbl in locked_row.findChildren(QLabel)]
    assert any("Pre-Insert Trim" in t for t in locked_texts)
    assert "Fixed" in locked_texts
    assert isinstance(locked_editor, QComboBox) and not locked_editor.isEnabled()
    assert locked_editor.currentText() == "Input Trim (Built-in \u00b7 \u00b120 dB)"

    stages = compute_ardour_signal_chain(gain_mode="clip_gain_and_fader", stage_bus_faders=True)
    assert [lbl for lbl, _active in stages] == [
        "Source WAV",
        "Region Gain (+g)",
        "Track Inserts",
        "Track Fader (\u2212g)",
        "Mix Bus (\u22123.0 dB Pan Law \u00b7 Input Trim \u00b7 staged)",
    ]
    trim_stages = compute_ardour_signal_chain(gain_mode="trim_and_fader", stage_bus_faders=True)
    assert [lbl for lbl, _active in trim_stages][1] == "Input Trim (+g)"


def test_ardour_capabilities_banner_summaries_and_session_io_validation() -> None:
    blank_p = ArdourDawProcessor(is_blank_project=True)
    tpl_p = ArdourDawProcessor(instance_id="ardour_0", template_name="Rock", template_path="/tmp/Rock.ardour")
    assert daw_mode_for_processor(blank_p) == "ardour"
    assert daw_mode_for_processor(tpl_p) == "ardour"
    caps = capabilities_for_processor(blank_p)
    assert caps.display_name == "Ardour"
    assert caps.slot_label == "Input Trim"
    assert caps.supports_blank_project
    assert caps.gain_column_label("clip_gain_and_fader") == "Region Gain"
    assert caps.gain_column_label("trim_and_fader") == "Input Trim"
    assert caps.folder_tree_headers(is_blank_project=True) == [
        "Group / Bus / Track", "Bus / Role", "Input Trim (Built-in)", "Routing & Color",
    ]
    assert caps.folder_tree_headers(is_blank_project=False) == [
        "Group / Bus / Track", "Bus / Role", "Input Trim (Built-in)", "Routing & Status",
    ]

    hdr = format_audit_banner_header([
        "Sample-rate mismatch: template contains existing audio at 44100 Hz while assigned tracks use 48000 Hz.",
        "Multi-channel (>2 ch) bus width detected on ALLDRM — Signal Flow simulates those buses with stereo summing.",
        "Duplicate template RouteGroup name detected ('DRUMS') — rename duplicate groups in Ardour for unambiguous routing.",
    ])
    assert "Template audit (3):" in hdr
    assert "Sample-rate mismatch (44.1 vs 48 kHz)" in hdr
    assert ">2ch bus width (stereo approx.)" in hdr
    assert "Duplicate RouteGroup name" in hdr

    _validate_daw_state({
        "ardour_0": {"folders": [{"id": "bus:100", "name": "KIK", "folder_type": "routing"}], "assignments": {}},
        "ardour_blank": {
            "folders": [{"id": "__ardour_blank_bus__:Drums", "name": "Drums", "folder_type": "routing"}],
            "assignments": {},
        },
    })


def test_ardour_phase3_blank_mode_and_blocking_legacy_v6_rejection(
    qapp: Any, tmp_path: Path
) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow

    wav = tmp_path / "Kick.wav"
    sf.write(wav, (0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000)).astype(np.float32), 48000, subtype="PCM_24")
    tc = TrackContext(
        filename="Kick.wav", filepath=str(wav), audio_data=None, samplerate=48000, channels=1,
        total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0, group="Drums",
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=4.4, method="rms",
        data={"gain_db": 4.4, "fader_offset": -4.4},
    )
    legacy_v6 = tmp_path / "Legacy_Mix_v6.ardour"
    legacy_v6.write_text('<?xml version="1.0"?><Session version="6000" sample-rate="48000" name="Legacy"/>', encoding="utf-8")

    win = SessionPrepWindow()
    try:
        cfg = default_config()
        cfg["ardour_templates"] = [
            {"name": "Legacy_Mix_v6", "template_path": str(legacy_v6), "fader_ceiling_db": 6.0}
        ]
        cfg["ardour_enable_blank_project"] = True
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="ArdourGui")
        sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="Drums")]
        win._state.session = sess
        win._state.active_daw_processor = ArdourDawProcessor(is_blank_project=True)
        win._state.active_daw_processor.configure(cfg)
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert not win.daw_controller.page.fetch_action.isEnabled()
        assert "Blank \u00b7 Region + Fader \u00b7 Input Trim" in win.daw_controller.page.ptx_summary_label.text()
        assert "Ardour (Blank)" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert win.daw_controller.page.setup_table.columnCount() == 6
        assert [win.daw_controller.page.setup_table.horizontalHeaderItem(c).text() for c in range(6)] == [
            "Track Name", "\u2713", "File", "Ch", "Group", "Strip",
        ]
        # Gain Staging Off keeps pure 6-column assignment layout and updates Signal Flow Col 3 header cleanly
        sess.gain_staging_mode = "off"
        win.daw_controller.sync_protools_ui_mode()
        assert win.daw_controller.page.setup_table.columnCount() == 6
        sess.gain_staging_mode = "preserve_mix"
        win.daw_controller.sync_protools_ui_mode()

        legacy_dp = ArdourDawProcessor(
            instance_id="ardour_0", template_name="Legacy_Mix_v6", template_path=str(legacy_v6)
        )
        legacy_dp.configure(cfg)
        win._state.active_daw_processor = legacy_dp
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert "Template not ready" in win.daw_controller.page.daw_check_label.text()
        assert win.daw_controller.page.open_pt_settings_btn.text() == "Open Ardour Settings\u2026"
        assert "Ardour 6" in win.daw_controller.page.offline_not_ready_label.text()
        assert win.daw_controller.page.fetch_action.isEnabled()
        assert not win.daw_controller.page.transfer_action.isEnabled()
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_ardour_open_settings_signal_flow_panel_and_graph_terminology(
    qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    opened: list[str | None] = []
    monkeypatch.setattr(win, "_on_preferences", lambda initial_preset_section=None: opened.append(initial_preset_section))
    try:
        win._state.session = None
        win._open_daw_session_config("Ardour")
        assert opened == ["daw_processors.ardour"]
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()

    assert _TRIM_SHORT_TAG["Input Trim"] == "Trim"

    panel = SignalFlowPanel()
    panel.set_daw_context("ardour", fader_ceiling_db=6.0, gain_mode="clip_gain_and_fader")
    panel.show_empty(assigned_count=0, folder_count=0)
    assert "an Ardour template folder" in panel.empty_title.text()
    assert panel.table.horizontalHeaderItem(4).text() == "Input Trim / Region"
    panel.set_daw_context("ardour", fader_ceiling_db=6.0, gain_mode="trim_and_fader")
    assert panel.table.horizontalHeaderItem(4).text() == "Input Trim"
    panel.set_daw_context("ardour", fader_ceiling_db=6.0, gain_mode="clip_gain_and_fader")

    graph_dict = {
        "nodes": {
            "Kick": {
                "track_name": "Kick", "track_type": "Audio", "classification": "OK", "clip_gain_db": 4.4,
                "fader_db": -4.4, "recommended_fader_db": -4.4,
                "pre_fader_peak_db": -12.0, "post_fader_peak_db": -12.0,
            },
            "KIK": {
                "track_name": "KIK", "track_type": "RoutingFolder", "classification": "OK", "staged": True,
                "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Input Trim",
                "recommended_trim_db": -2.5, "recommended_fader_db": 2.5,
                "pre_insert_peak_db": -3.5, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -3.5,
            },
            "ALLDRM": {
                "track_name": "ALLDRM", "track_type": "Aux", "classification": "OK", "staged": True,
                "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Input Trim",
                "recommended_trim_db": -1.8, "recommended_fader_db": 1.8,
                "pre_insert_peak_db": -4.2, "pre_fader_peak_db": -6.0, "post_fader_peak_db": -4.2,
            },
            "Master": {
                "track_name": "Master", "track_type": "Master", "classification": "OK",
                "fader_db": 0.0, "recommended_fader_db": 0.0,
                "pre_fader_peak_db": -6.0, "post_fader_peak_db": -6.0,
            },
        },
        "edges": [
            {"source": "Kick", "target": "KIK", "kind": "output"},
            {"source": "KIK", "target": "ALLDRM", "kind": "output"},
            {"source": "ALLDRM", "target": "Master", "kind": "output"},
        ],
        "topological_order": ["Kick", "KIK", "ALLDRM", "Master"],
        "balance_validation": {"status": "verified", "summary": "2 busses verified via Slot A trim"},
        "recommended_bus_faders": {"KIK": 2.5, "ALLDRM": 1.8},
        "recommended_slot_a_trims": {"KIK": -2.5, "ALLDRM": -1.8},
    }
    panel.show_graph(graph_dict, staging_enabled=True)
    assert "Master -6.0 dBFS" in panel.status_pill.text()
    tier_texts = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount()) if panel.table.item(r, 0)]
    assert any("TIER 1 \u00b7 GROUP & AUDIO BUSES" in t for t in tier_texts)
    assert any("TIER 2 \u00b7 SUBGROUP & STEM BUSES \u00b7 Input Trim" in t for t in tier_texts)

    bus_lines = _card_metric_lines("bus", graph_dict["nodes"]["ALLDRM"], 0.0, -6.0, True, daw_mode="ardour")
    assert any(lbl == "Trim" for lbl, _val, _col in bus_lines)
    leaf_lines = _card_metric_lines("leaf", graph_dict["nodes"]["Kick"], 0.0, -6.0, True, daw_mode="ardour")
    assert any(lbl == "RG" and "+4.4 \u00b7 Fdr -4.4" in val for lbl, val, _col in leaf_lines)

    gview = SignalFlowGraphView()
    gview.set_graph(graph_dict, active_only=True, staging_enabled=True, daw_mode="ardour")
    scene_texts = [it.text() for it in gview.scene.items() if hasattr(it, "text")]
    assert any("GROUP & AUDIO BUSES" in t for t in scene_texts)
    assert any("SUBGROUP BUSES" in t for t in scene_texts)
    assert any("MASTER" in t for t in scene_texts)


def test_ardour_strip_controller_worker_and_unified_tree_topology(
    qapp: Any, tmp_path: Path
) -> None:
    from sessionprepgui.daw.signal_flow_controller import SignalFlowWorker
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionpreplib.daw_processors.template_topology import DawTemplateNode, DawTemplateSnapshot
    from sessionpreplib.strip_silence import STRIP_REF_POST_GAIN, StripSilenceParams

    wav = tmp_path / "Kick.wav"
    sf.write(wav, (0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000)).astype(np.float32), 48000, subtype="PCM_24")
    tc = TrackContext(
        filename="Kick.wav", filepath=str(wav), audio_data=None, samplerate=48000, channels=1,
        total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0, group="Drums",
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=4.4, method="rms",
        data={"gain_db": 4.4, "fader_offset": -4.4},
    )

    win = SessionPrepWindow()
    try:
        cfg = default_config()
        cfg["ardour_auto_route_folders"] = False
        cfg["ardour_apply_track_colors"] = False
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="ArdourWorker")
        entry = TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="Drums")
        sess.transfer_manifest = [entry]
        win._state.session = sess
        win._state.session_overrides["daw_processors.ardour.ardour_auto_route_folders"] = False
        win._state.session_overrides["daw_processors.ardour.ardour_apply_track_colors"] = False

        proc = ArdourDawProcessor(instance_id=BLANK_ARDOUR_INSTANCE_ID, is_blank_project=True)
        proc.configure(cfg)
        proc.fetch(sess)
        win._state.active_daw_processor = proc

        ar_opts = win.daw_controller._ardour_options()
        assert ar_opts["auto_route_folders"] is False and ar_opts["apply_track_colors"] is False
        assert ar_opts["remove_empty_folders"] is True
        folder_dict = sess.daw_state[BLANK_ARDOUR_INSTANCE_ID]["folders"][0]
        sess.daw_state[BLANK_ARDOUR_INSTANCE_ID]["assignments"] = {"e1": folder_dict["id"]}
        win.daw_controller.page.set_daw_mode("ardour", is_blank_project=True)
        win.daw_controller.populate_folder_tree(force=True)
        f_item = win.daw_controller.page.folder_tree.topLevelItem(0)
        assert f_item is not None and f_item.childCount() == 1
        assert f_item.child(0).text(3) == "\u2192 Master (auto-route off)"

        # Verify unified template topology renders Pruned (empty) + Downstream Buses & Auxes
        tpl_proc = ArdourDawProcessor(instance_id="ardour_0", template_name="Demo", template_path=str(tmp_path / "t.ardour"))
        win._state.active_daw_processor = tpl_proc
        n_snr = DawTemplateNode(node_id="bus:10", name="SNR", node_kind="routing_folder", role_label="Group + Bus", main_output_target="bus:20")
        n_mix = DawTemplateNode(node_id="bus:20", name="MIX 1", node_kind="bus", role_label="Audio Bus", main_output_target=None)
        snap = DawTemplateSnapshot(
            daw_mode="ardour", template_path=str(tmp_path / "t.ardour"), master_name="Master",
            supports_deletion=True, is_blank_project=False,
            nodes_by_id={"bus:10": n_snr, "bus:20": n_mix},
            nodes_by_name={"snr": n_snr, "mix 1": n_mix},
            ordered_folder_ids=("bus:10",), ordered_bus_ids=("bus:20",),
        )
        win.daw_controller.signal_flow_ctrl._current_snapshot = snap
        sess.daw_state["ardour_0"] = {
            "folders": [{"id": "bus:10", "name": "SNR", "folder_type": "routing", "output_bus_name": "MIX 1"}],
            "assignments": {},
        }
        win.daw_controller.page.set_daw_mode("ardour", is_blank_project=False)
        win.daw_controller.populate_folder_tree(force=True)
        snr_item, sec_item = win.daw_controller.page.folder_tree.topLevelItem(0), win.daw_controller.page.folder_tree.topLevelItem(1)
        assert snr_item.text(0) == "SNR" and "Pruned (empty)" in snr_item.text(3)
        assert sec_item.data(0, 257) == "section" and not sec_item.isExpanded()
        assert sec_item.child(0).text(0) == "MIX 1" and "Pruned (orphan)" in sec_item.child(0).text(3)
        win._state.active_daw_processor = proc

        strip_ctrl = win.daw_controller.strip_ctrl
        assert strip_ctrl.is_ardour_active() is True
        assert strip_ctrl.is_strip_silence_supported() is True
        assert strip_ctrl._entry_clip_gain_db(entry, StripSilenceParams(detection_ref=STRIP_REF_POST_GAIN)) == pytest.approx(4.4, abs=0.05)
        strip_ctrl._on_save_session_default()
        assert "daw_processors.ardour.ardour_strip_threshold_db" in win._state.session_overrides

        worker = SignalFlowWorker(
            Path(), sess, {"e1": folder_dict["id"]}, [folder_dict],
            ar_opts, {}, session_ref=sess, processor_id=BLANK_ARDOUR_INSTANCE_ID, daw_kind="ardour",
        )
        graph = worker._run_ardour_preview(lambda *_args: None)
        assert graph is not None
        out_edges = [(e.source, e.target) for e in graph.edges if e.kind == "main"]
        assert ("Kick", "Master") in out_edges
        assert ("Kick", "Drums") not in out_edges
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
