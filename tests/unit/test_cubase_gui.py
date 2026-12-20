"""GUI tests for Cubase / Nuendo Preferences, Signal Flow, Phase 3 readiness, Blank Project Mode, and Session IO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QTreeWidget, QWidget
import numpy as np
import pytest
import soundfile as sf

from sessionprepgui.daw.capabilities import capabilities_for_processor, daw_mode_for_processor
from sessionprepgui.daw.signal_flow_graph_view import SignalFlowGraphView, _card_metric_lines
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel, _TRIM_SHORT_TAG
from sessionprepgui.prefs.config_pages import build_config_pages, read_config_widgets
from sessionprepgui.prefs.cubase_prefs import (
    CubaseTemplatesWidget,
    build_cubase_trim_info_row,
    install_cubase_trim_wiring,
)
from sessionprepgui.prefs.signal_chain_preview import compute_cubase_signal_chain
from sessionprepgui.session.io import _validate_daw_state
from sessionpreplib.config import build_structured_defaults, default_config
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_cubase_prefs_page_templates_widget_cards_info_row_trim_wiring_and_signal_chain(
    qapp: Any, tmp_path: Path
) -> None:
    tree = QTreeWidget()
    preset = build_structured_defaults()
    tpl_path = str(tmp_path / "RockMix.cpr")
    preset["daw_processors"]["cubase"]["cubase_templates"] = [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]
    widgets_dict: dict[str, list[tuple[str, QWidget]]] = {}
    pages: dict[str, QWidget] = {}

    def _register(item: Any, page: QWidget, key: str | None) -> None:
        if key:
            pages[key] = page

    custom = build_config_pages(tree, preset, widgets_dict, _register)
    assert "cubase" in custom
    cb_tpl_widget = custom["cubase"]
    assert isinstance(cb_tpl_widget, CubaseTemplatesWidget)
    assert cb_tpl_widget.get_templates() == [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]

    # Verify default +6.0 dB spinbox ceiling and 0..+12 dB range on newly added row
    cb_tpl_widget._on_add()
    spin_cell = cb_tpl_widget._table.cellWidget(1, 2)
    spin = spin_cell if isinstance(spin_cell, QDoubleSpinBox) else spin_cell.findChild(QDoubleSpinBox)
    assert isinstance(spin, QDoubleSpinBox)
    assert spin.minimum() == 0.0 and spin.maximum() == 12.0 and spin.value() == pytest.approx(6.0)
    cb_tpl_widget._table.removeRow(1)

    out_cfg = read_config_widgets(widgets_dict, custom)
    assert out_cfg["daw_processors"]["cubase"]["cubase_templates"] == [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]

    # Verify exact 4 Preferences cards in canonical order
    cards = getattr(pages["daw_processors.cubase"], "_section_cards", {})
    assert list(cards.keys()) == [
        "General & Mix Templates",
        "Gain Staging & Pre-Gain (Channel Strip)",
        "Folders, Buses & Cleanup",
        "Strip Silence (Subclip Placement)",
    ]

    # Verify Folders, Buses & Cleanup row ordering and cubase_remove_empty_folders default + ParamHelp
    from sessionpreplib.param_help import resolve_param_group, resolve_param_help

    spec_by_key = {s.key: s for s in CubaseDawProcessor.config_params()}
    cb_keys = [k for k, _w in widgets_dict["daw_processors.cubase"]]
    cleanup_keys = [k for k in cb_keys if resolve_param_group(spec_by_key[k]) == "Folders, Buses & Cleanup"]
    assert cleanup_keys == [
        "cubase_stage_bus_faders",
        "cubase_auto_route_folders",
        "cubase_remove_empty_folders",
        "cubase_apply_track_colors",
    ]
    prune_cb = dict(widgets_dict["daw_processors.cubase"])["cubase_remove_empty_folders"]
    assert isinstance(prune_cb, QCheckBox) and prune_cb.isChecked() is True
    phelp = resolve_param_help(spec_by_key["cubase_remove_empty_folders"])
    assert phelp is not None and phelp.impact_scope == "phase3"
    assert "FX return folders" in phelp.what_it_controls
    assert len(phelp.when_to_adjust) == 2 and len(phelp.interactions) == 1

    # Verify read-only Channel Strip Pre-Gain info row
    info_row = build_cubase_trim_info_row()
    info_texts = [lbl.text() for lbl in info_row.findChildren(QLabel)]
    assert "Channel Strip Pre-Gain" in info_texts
    assert any("Built-in Pre-Gain" in t and "48.0 dB" in t for t in info_texts)

    # Verify trim wiring disables apply_trim_gain when bus staging is off and method is Clip Gain
    by_key = dict(widgets_dict["daw_processors.cubase"])
    apply_cb = by_key["cubase_apply_trim_gain"]
    bus_cb = by_key["cubase_stage_bus_faders"]
    mode_combo = by_key["cubase_track_gain_method"]
    assert "cubase_insert_track_trim" not in by_key
    assert isinstance(apply_cb, QCheckBox) and isinstance(bus_cb, QCheckBox) and isinstance(mode_combo, QComboBox)
    assert apply_cb.isEnabled()
    bus_cb.setChecked(False)
    assert not apply_cb.isEnabled()
    mode_combo.setCurrentIndex(mode_combo.findData("trim"))
    assert apply_cb.isEnabled()
    mode_combo.setCurrentIndex(mode_combo.findData("clip_gain"))
    assert not apply_cb.isEnabled()
    bus_cb.setChecked(True)
    assert apply_cb.isEnabled()

    stages = compute_cubase_signal_chain(
        gain_mode="clip_gain_and_fader",
        insert_track_trim=False,
        apply_trim_gain=True,
        stage_bus_faders=True,
    )
    labels = [lbl for lbl, _active in stages]
    assert labels == [
        "Source WAV",
        "Clip Gain (+g)",
        "Inserts",
        "Track Fader (\u2212g)",
        "Group Bus (native Pan Law, Pre-Gain, staged)",
    ]


def test_cubase_capabilities_and_session_io_validation() -> None:
    blank_p = CubaseDawProcessor(is_blank_project=True)
    tpl_p = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path="/tmp/Demo.cpr")
    assert daw_mode_for_processor(blank_p) == "cubase"
    assert daw_mode_for_processor(tpl_p) == "cubase"
    caps = capabilities_for_processor(blank_p)
    assert caps.display_name == "Cubase / Nuendo"
    assert caps.slot_label == "Pre-Gain"
    assert caps.supports_blank_project
    assert caps.gain_column_label("clip_gain_and_fader") == "Clip Gain"
    assert caps.gain_column_label("trim_and_fader") == "Pre-Gain"
    assert caps.folder_tree_headers(is_blank_project=True) == [
        "Folder / Track", "Folder / Bus", "Pre-Gain (Channel Strip)", "Routing & Color"
    ]
    assert caps.folder_tree_headers(is_blank_project=False) == [
        "Folder / Track", "Folder / Bus", "Pre-Gain (Channel Strip)", "Routing & Bus"
    ]

    _validate_daw_state({
        "cubase_0": {"folders": [{"id": "folder:DRUMS", "name": "DRUMS", "folder_type": "routing"}], "assignments": {}},
        "cubase_blank": {
            "folders": [{"id": "__cubase_blank_folder__:Drums", "name": "Drums", "folder_type": "routing"}],
            "assignments": {},
        },
    })


def test_cubase_phase3_blank_mode_and_template_readiness(qapp: Any, tmp_path: Path) -> None:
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

    win = SessionPrepWindow()
    try:
        cfg = default_config()
        cfg["cubase_templates"] = [
            {"name": "Missing", "template_path": str(tmp_path / "missing.cpr"), "fader_ceiling_db": 6.0}
        ]
        cfg["cubase_enable_blank_project"] = True
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="GuiTest")
        sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="Drums")]
        win._state.session = sess
        win._state.active_daw_processor = CubaseDawProcessor(is_blank_project=True)
        win._state.active_daw_processor.configure(cfg)
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert not win.daw_controller.page.fetch_action.isEnabled()
        assert "Blank \u00b7 Clip + Fader \u00b7 Pre-Gain" in win.daw_controller.page.ptx_summary_label.text()
        assert "Cubase / Nuendo (Blank)" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert win.daw_controller.page.setup_table.horizontalHeaderItem(4).text() == "Clip Gain"

        c_txt, c_val, _f_txt, f_val = win.track_table_controller._setup_gain_display(
            tc, tc.processor_results["bimodal_normalize"], "clip_gain_and_fader"
        )
        assert c_txt == "+4.4 dB" and c_val == pytest.approx(4.4) and f_val == pytest.approx(-4.4)

        missing_dp = CubaseDawProcessor(
            instance_id="cubase_0", template_name="Missing", template_path=str(tmp_path / "missing.cpr")
        )
        missing_dp.configure(cfg)
        win._state.active_daw_processor = missing_dp
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert "Template not ready" in win.daw_controller.page.daw_check_label.text()
        assert win.daw_controller.page.open_pt_settings_btn.text() == "Open Cubase / Nuendo Settings\u2026"
        assert not win.daw_controller.page.transfer_action.isEnabled()
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_cubase_open_settings_trim_autocheck_signal_flow_panel_and_graph(
    qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    opened: list[str | None] = []
    monkeypatch.setattr(win, "_on_preferences", lambda initial_preset_section=None: opened.append(initial_preset_section))
    try:
        win._state.session = None
        win._open_daw_session_config("Cubase / Nuendo")
        assert opened == ["daw_processors.cubase"]
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()

    mode_cb = QComboBox()
    mode_cb.addItem("Clip Gain (Native)", "clip_gain")
    mode_cb.addItem("Channel Strip Pre-Gain", "trim")
    app_cb = QCheckBox()
    bus_cb = QCheckBox()
    bus_cb.setChecked(False)
    install_cubase_trim_wiring([
        ("cubase_track_gain_method", mode_cb),
        ("cubase_apply_trim_gain", app_cb),
        ("cubase_stage_bus_faders", bus_cb),
    ])
    assert not app_cb.isEnabled()
    mode_cb.setCurrentIndex(1)
    assert app_cb.isEnabled()
    mode_cb.setCurrentIndex(0)
    assert not app_cb.isEnabled()
    bus_cb.setChecked(True)
    assert app_cb.isEnabled()

    trim_stages = compute_cubase_signal_chain(
        gain_mode="trim_and_fader",
        insert_track_trim=False,
        apply_trim_gain=True,
        stage_bus_faders=True,
    )
    trim_labels = [lbl for lbl, _active in trim_stages]
    assert "Pre-Gain (+g)" in trim_labels and "Track Fader (\u2212g)" in trim_labels

    assert _TRIM_SHORT_TAG["Channel Pre-Gain"] == "Pre"

    panel = SignalFlowPanel()
    panel.set_daw_context("cubase", fader_ceiling_db=6.0, gain_mode="clip_gain_and_fader")
    assert panel.table.horizontalHeaderItem(3).text() == "Pre-Gain"

    graph_dict = {
        "nodes": {
            "Kick": {
                "track_name": "Kick", "track_type": "Audio", "classification": "OK", "clip_gain_db": 4.4,
                "fader_db": -4.4, "recommended_fader_db": -4.4,
                "pre_fader_peak_db": -12.0, "post_fader_peak_db": -12.0,
            },
            "Drums": {
                "track_name": "Drums", "track_type": "RoutingFolder", "classification": "OK", "staged": True,
                "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "Channel Pre-Gain",
                "recommended_trim_db": -3.2, "recommended_fader_db": 3.2,
                "pre_insert_peak_db": -4.0, "pre_fader_peak_db": -7.2, "post_fader_peak_db": -4.0,
            },
            "Stereo Out": {
                "track_name": "Stereo Out", "track_type": "Master", "classification": "OK",
                "fader_db": 0.0, "recommended_fader_db": 0.0,
                "pre_fader_peak_db": -6.2, "post_fader_peak_db": -6.2,
            },
        },
        "edges": [
            {"source": "Kick", "target": "Drums", "kind": "output"},
            {"source": "Drums", "target": "Stereo Out", "kind": "output"},
        ],
        "topological_order": ["Kick", "Drums", "Stereo Out"],
        "balance_validation": {"status": "verified", "summary": "1 busses verified via Slot A trim"},
        "recommended_bus_faders": {"Drums": 3.2},
        "recommended_slot_a_trims": {"Drums": -3.2},
    }
    panel.show_graph(graph_dict, staging_enabled=True)
    assert "Stereo Out -6.2 dBFS" in panel.status_pill.text()

    bus_lines = _card_metric_lines("bus", graph_dict["nodes"]["Drums"], 0.0, -6.0, True, daw_mode="cubase")
    assert any(lbl == "Pre" for lbl, _val, _col in bus_lines)

    gview = SignalFlowGraphView()
    gview.set_graph(graph_dict, active_only=True, staging_enabled=True, daw_mode="cubase")
    scene_texts = [it.text() for it in gview.scene.items() if hasattr(it, "text")]
    assert any("FOLDER BUSES" in t for t in scene_texts)
    assert any("STEREO OUT" in t for t in scene_texts)


def test_cubase_strip_controller_signal_flow_worker_and_auto_route_off_decoration(
    qapp: Any, tmp_path: Path
) -> None:
    from PySide6.QtWidgets import QTreeWidgetItem
    from sessionprepgui.daw.signal_flow_controller import SignalFlowWorker
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionpreplib.daw_processors.cubase import BLANK_CUBASE_INSTANCE_ID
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
        cfg["cubase_auto_route_folders"] = False
        cfg["cubase_apply_track_colors"] = False
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="WorkerGui")
        entry = TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="Drums")
        sess.transfer_manifest = [entry]
        win._state.session = sess
        win._state.session_overrides["daw_processors.cubase.cubase_auto_route_folders"] = False
        win._state.session_overrides["daw_processors.cubase.cubase_apply_track_colors"] = False

        proc = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
        proc.configure(cfg)
        proc.fetch(sess)
        win._state.active_daw_processor = proc

        # 1. _cubase_options & _decorate_cubase_track_columns honor cubase_auto_route_folders=False
        cb_opts = win.daw_controller._cubase_options()
        assert cb_opts["auto_route_folders"] is False and cb_opts["apply_track_colors"] is False
        assert cb_opts["remove_empty_folders"] is True
        t_item = QTreeWidgetItem(["Kick", "", "", ""])
        folder_dict = sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"][0]
        win.daw_controller._decorate_cubase_track_columns(t_item, folder_dict, tc)
        assert t_item.text(3) == "Route \u2192 Stereo Out (auto-route off)"

        # Verify empty template folder decoration flips between pruned-on-export and template-kept,
        # while standalone Group Buses (aux) and virtual top_level avoid misleading "Empty folder" labels
        tpl_proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "t.cpr"))
        win._state.active_daw_processor = tpl_proc
        empty_f_item = QTreeWidgetItem(["SNR", "", "", ""])
        empty_f_dict = {"id": "folder:SNR", "name": "SNR", "folder_type": "routing", "output_bus_name": "cSNR"}
        win.daw_controller._decorate_cubase_folder_columns(empty_f_item, empty_f_dict, 0, has_subtree_tracks=False)
        assert empty_f_item.text(3) == "Empty folder (pruned on export)"
        aux_item = QTreeWidgetItem(["MIX", "", "", ""])
        aux_dict = {"id": "group:MIX", "name": "MIX", "folder_type": "aux", "output_bus_name": "Stereo Out"}
        win.daw_controller._decorate_cubase_folder_columns(aux_item, aux_dict, 0, has_subtree_tracks=False)
        assert aux_item.text(3) == "\u2192 Stereo Out (pruned if unreferenced)"
        top_item = QTreeWidgetItem(["Top Level (No Folder)", "", "", ""])
        win.daw_controller._decorate_cubase_folder_columns(
            top_item, {"id": "top_level", "name": "Top Level (No Folder)", "folder_type": "basic"}, 0, has_subtree_tracks=False
        )
        assert top_item.text(3) == "Top-level tracks (no folder)"
        win._state.session_overrides["daw_processors.cubase.cubase_remove_empty_folders"] = False
        win.daw_controller._decorate_cubase_folder_columns(empty_f_item, empty_f_dict, 0, has_subtree_tracks=False)
        assert empty_f_item.text(3) == "\u2192 cSNR (template kept)"
        win._state.active_daw_processor = proc

        # 2. StripSilencePreviewController Cubase paths (incl. session-default save)
        strip_ctrl = win.daw_controller.strip_ctrl
        assert strip_ctrl.is_cubase_active() is True
        assert strip_ctrl.is_strip_silence_supported() is True
        post_gain_db = strip_ctrl._entry_clip_gain_db(entry, StripSilenceParams(detection_ref=STRIP_REF_POST_GAIN))
        assert post_gain_db == pytest.approx(4.4, abs=0.05)
        strip_ctrl._on_save_session_default()
        assert "daw_processors.cubase.cubase_strip_threshold_db" in win._state.session_overrides
        assert "daw_processors.cubase.cubase_strip_micro_fade_ms" in win._state.session_overrides

        # 3. SignalFlowWorker._run_cubase_preview honors explicit options dict (auto_route_folders=False)
        worker = SignalFlowWorker(
            Path(), sess, {"e1": folder_dict["id"]}, [folder_dict],
            cb_opts, {}, session_ref=sess, processor_id=BLANK_CUBASE_INSTANCE_ID, daw_kind="cubase",
        )
        graph = worker._run_cubase_preview(lambda *_args: None)
        assert graph is not None
        out_edges = [(e.source, e.target) for e in graph.edges if e.kind == "main"]
        assert ("Kick", "Stereo Out") in out_edges
        assert ("Kick", "Drums") not in out_edges
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
