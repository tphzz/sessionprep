"""GUI tests for Fender Studio Pro Preferences, Phase 3 readiness, Blank Project Mode, and Session IO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QTreeWidget, QWidget
import numpy as np
import pytest
import soundfile as sf

from sessionprepgui.daw.capabilities import capabilities_for_processor, daw_mode_for_processor
from sessionprepgui.prefs.config_pages import build_config_pages, read_config_widgets
from sessionprepgui.prefs.signal_chain_preview import compute_studiopro_signal_chain
from sessionprepgui.prefs.studiopro_prefs import StudioProTemplatesWidget, install_studiopro_trim_wiring
from sessionprepgui.session.io import _validate_daw_state
from sessionpreplib.config import build_structured_defaults, default_config
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_studiopro_prefs_page_templates_widget_trim_wiring_and_signal_chain(qapp: Any, tmp_path: Path) -> None:
    tree = QTreeWidget()
    preset = build_structured_defaults()
    tpl_path = str(tmp_path / "RockMix.song")
    preset["daw_processors"]["studiopro"]["studiopro_templates"] = [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 10.0}
    ]
    widgets_dict: dict[str, list[tuple[str, QWidget]]] = {}
    pages: dict[str, QWidget] = {}

    def _register(item: Any, page: QWidget, key: str | None) -> None:
        if key:
            pages[key] = page

    custom = build_config_pages(tree, preset, widgets_dict, _register)
    assert "studiopro" in custom
    sp_tpl_widget = custom["studiopro"]
    assert isinstance(sp_tpl_widget, StudioProTemplatesWidget)
    assert sp_tpl_widget.get_templates() == [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 10.0}
    ]

    out_cfg = read_config_widgets(widgets_dict, custom)
    assert out_cfg["daw_processors"]["studiopro"]["studiopro_templates"] == [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 10.0}
    ]

    # Verify trim wiring disables Pre-Insert Trim when bus staging is off and method is Clip Gain
    by_key = dict(widgets_dict["daw_processors.studiopro"])
    assert "studiopro_apply_trim_gain" not in by_key
    assert "studiopro_insert_track_trim" not in by_key
    trim_cb = by_key["studiopro_trim_plugin"]
    bus_cb = by_key["studiopro_stage_bus_faders"]
    mode_combo = by_key["studiopro_track_gain_method"]
    assert isinstance(bus_cb, QCheckBox)
    assert isinstance(mode_combo, QComboBox) and isinstance(trim_cb, QComboBox)
    assert trim_cb.isEnabled()
    bus_cb.setChecked(False)
    assert not trim_cb.isEnabled()
    mode_combo.setCurrentIndex(mode_combo.findData("trim"))
    assert trim_cb.isEnabled()
    mode_combo.setCurrentIndex(mode_combo.findData("clip_gain"))
    assert not trim_cb.isEnabled()
    bus_cb.setChecked(True)
    assert trim_cb.isEnabled()
    sp_page = pages["daw_processors.studiopro"]
    assert list(getattr(sp_page, "_section_cards", {}).keys()) == [
        "General & Mix Templates",
        "Gain Staging & Bus Calibration",
        "Routing, Cleanup & Colors",
        "Strip Silence",
    ]
    assert sp_page._section_cards["Strip Silence"]._badge_label.text() == "Group Opt-In"

    stages = compute_studiopro_signal_chain(
        gain_mode="clip_gain_and_fader",
        insert_track_trim=False,
        trim_plugin="input_fx",
        apply_trim_gain=True,
        stage_bus_faders=True,
    )
    labels = [lbl for lbl, _active in stages]
    assert labels == [
        "Source WAV",
        "Clip Gain (+g)",
        "Track Inserts",
        "Track Fader (\u2212g)",
        "Mix Bus (Project Pan Law \u00b7 Input Trim \u00b7 staged)",
    ]


def test_studiopro_capabilities_and_session_io_validation() -> None:
    blank_p = StudioProDawProcessor(is_blank_project=True)
    tpl_p = StudioProDawProcessor(instance_id="studiopro_0", template_name="Demo", template_path="/tmp/Demo.song")
    assert daw_mode_for_processor(blank_p) == "studiopro"
    assert daw_mode_for_processor(tpl_p) == "studiopro"
    caps = capabilities_for_processor(blank_p)
    assert caps.display_name == "Fender Studio Pro"
    assert caps.supports_blank_project
    assert caps.gain_column_label("clip_gain_and_fader") == "Clip Gain"
    assert caps.gain_column_label("trim_and_fader") == "Pre-Insert Trim"
    assert caps.folder_tree_headers(is_blank_project=True) == [
        "Folder / Track", "Bus / Role", "Pre-Insert Trim", "Routing & Color"
    ]
    assert caps.folder_tree_headers(is_blank_project=False) == [
        "Folder / Track", "Bus / Role", "Pre-Insert Trim (Input Trim / Mixtool)", "Routing & Status"
    ]

    _validate_daw_state({
        "studiopro_0": {"folders": [{"id": "folder:1", "name": "Drums", "folder_type": "routing"}], "assignments": {}},
        "studiopro_blank": {
            "folders": [{"id": "__studiopro_blank_folder__:Drums", "name": "Drums", "folder_type": "routing"}],
            "assignments": {},
        },
    })


def test_studiopro_phase3_blank_mode_and_template_readiness(qapp: Any, tmp_path: Path) -> None:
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
        cfg["studiopro_templates"] = [
            {"name": "Missing", "template_path": str(tmp_path / "missing.song"), "fader_ceiling_db": 10.0}
        ]
        cfg["studiopro_enable_blank_project"] = True
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="GuiTest")
        sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="Drums")]
        win._state.session = sess
        win._state.active_daw_processor = StudioProDawProcessor(is_blank_project=True)
        win._state.active_daw_processor.configure(cfg)
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert not win.daw_controller.page.fetch_action.isEnabled()
        assert "Blank \u00b7 Clip + Fader \u00b7 Input Trim" in win.daw_controller.page.ptx_summary_label.text()
        assert "Fender Studio Pro (Blank)" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert win.daw_controller.page.setup_table.columnCount() == 6
        assert [win.daw_controller.page.setup_table.horizontalHeaderItem(c).text() for c in range(6)] == [
            "Track Name", "\u2713", "File", "Ch", "Group", "Strip",
        ]

        missing_dp = StudioProDawProcessor(
            instance_id="studiopro_0", template_name="Missing", template_path=str(tmp_path / "missing.song")
        )
        missing_dp.configure(cfg)
        win._state.active_daw_processor = missing_dp
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert "Template not ready" in win.daw_controller.page.daw_check_label.text()
        assert win.daw_controller.page.open_pt_settings_btn.text() == "Open Studio Pro Settings\u2026"
        assert not win.daw_controller.page.transfer_action.isEnabled()
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_studiopro_open_settings_trim_autocheck_and_signal_flow_panel(
    qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    opened: list[str | None] = []
    monkeypatch.setattr(win, "_on_preferences", lambda initial_preset_section=None: opened.append(initial_preset_section))
    try:
        win._state.session = None
        win._open_daw_session_config("Fender Studio Pro")
        assert opened == ["daw_processors.studiopro"]
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()

    mode_cb = QComboBox()
    mode_cb.addItem("Clip Gain (Native)", "clip_gain")
    mode_cb.addItem("Pre-Insert Trim (InputFX / Mixtool)", "trim")
    trim_cb = QComboBox()
    trim_cb.addItem("InputFX", "input_fx")
    bus_cb = QCheckBox()
    bus_cb.setChecked(False)
    install_studiopro_trim_wiring([
        ("studiopro_track_gain_method", mode_cb),
        ("studiopro_trim_plugin", trim_cb),
        ("studiopro_stage_bus_faders", bus_cb),
    ])
    assert not trim_cb.isEnabled()
    mode_cb.setCurrentIndex(1)
    assert trim_cb.isEnabled()
    mode_cb.setCurrentIndex(0)
    assert not trim_cb.isEnabled()
    bus_cb.setChecked(True)
    assert trim_cb.isEnabled()

    # Trim mode keeps leaf trim active in preview even if raw insert_track_trim flag is False
    trim_stages = compute_studiopro_signal_chain(
        gain_mode="trim_and_fader",
        insert_track_trim=False,
        trim_plugin="input_fx",
        apply_trim_gain=True,
        stage_bus_faders=True,
    )
    trim_labels = [lbl for lbl, _active in trim_stages]
    assert "Input Trim (+g)" in trim_labels
    assert "Track Fader (\u2212g)" in trim_labels

    from sessionprepgui.daw.signal_flow_panel import _TRIM_SHORT_TAG

    assert _TRIM_SHORT_TAG["Channel Input Trim"] == "InFX"
    assert _TRIM_SHORT_TAG["Mixtool"] == "Mxt"

    panel = SignalFlowPanel()
    panel.set_daw_context("studiopro", fader_ceiling_db=10.0, gain_mode="clip_gain_and_fader", trim_plugin="input_fx")
    assert panel.table.horizontalHeaderItem(3).text() == "InputFX / Clip"
    panel.set_daw_context("studiopro", fader_ceiling_db=10.0, gain_mode="clip_gain_and_fader", trim_plugin="mixtool")
    assert panel.table.horizontalHeaderItem(3).text() == "Slot 1 / Clip"
    panel.set_daw_context("studiopro", fader_ceiling_db=10.0, gain_mode="trim_and_fader", trim_plugin="input_fx")
    assert panel.table.horizontalHeaderItem(3).text() == "Pre-Insert Trim"
    panel.set_daw_context("studiopro", fader_ceiling_db=10.0, gain_mode="clip_gain_and_fader", trim_plugin="input_fx")
    panel._last_graph = {
        "nodes": {
            "Kick": {"name": "Kick", "track_type": "Audio", "clip_gain_db": 4.4, "fader_db": -4.4, "recommended_fader_db": -4.4},
            "Main": {"name": "Main", "track_type": "Master", "fader_db": 0.0, "recommended_fader_db": 0.0},
        },
        "edges": [{"source": "Kick", "target": "Main", "kind": "output"}],
        "balance_validation": {"status": "ok", "summary": "2 busses verified via Slot A trim"},
    }
    panel._update_balance_strip(panel._last_graph, True)
    assert "buses" in panel._balance_lbl.text() and "InputFX" in panel._balance_lbl.text()
    panel.set_daw_context("studiopro", fader_ceiling_db=10.0, gain_mode="clip_gain_and_fader", trim_plugin="mixtool")
    panel._update_balance_strip(panel._last_graph, True)
    assert "buses" in panel._balance_lbl.text() and "Slot 1" in panel._balance_lbl.text()
    panel._update_path_bar("Kick")
    assert "CG" in panel.path_text()
    panel._gain_mode = "trim_and_fader"
    panel._last_graph["nodes"]["Kick"]["clip_gain_db"] = 0.0
    panel._last_graph["nodes"]["Kick"]["leaf_trim_db"] = 4.4
    panel._update_path_bar("Kick")
    assert "Trim" in panel.path_text()
