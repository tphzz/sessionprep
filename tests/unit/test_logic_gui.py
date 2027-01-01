"""GUI tests for Logic Pro Preferences, Phase 3 readiness, Blank Project Mode, and Session IO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QTreeWidget, QWidget
import numpy as np
import pytest
import soundfile as sf

from sessionprepgui.daw.capabilities import capabilities_for_processor, daw_mode_for_processor
from sessionprepgui.prefs.config_pages import build_config_pages, read_config_widgets
from sessionprepgui.prefs.logic_prefs import LogicTemplatesWidget
from sessionprepgui.prefs.signal_chain_preview import compute_logic_signal_chain
from sessionprepgui.session.io import _validate_daw_state
from sessionpreplib.config import build_structured_defaults, default_config
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_logic_prefs_page_templates_widget_trim_wiring_and_signal_chain(qapp: Any, tmp_path: Path) -> None:
    tree = QTreeWidget()
    preset = build_structured_defaults()
    tpl_path = str(tmp_path / "RockMix.logicx")
    preset["daw_processors"]["logic"]["logic_templates"] = [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]
    widgets_dict: dict[str, list[tuple[str, QWidget]]] = {}
    pages: dict[str, QWidget] = {}

    def _register(item: Any, page: QWidget, key: str | None) -> None:
        if key:
            pages[key] = page

    custom = build_config_pages(tree, preset, widgets_dict, _register)
    assert "logic" in custom
    lp_tpl_widget = custom["logic"]
    assert isinstance(lp_tpl_widget, LogicTemplatesWidget)
    assert lp_tpl_widget.get_templates() == [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]

    # Verify read_config_widgets round-trip
    out_cfg = read_config_widgets(widgets_dict, custom)
    assert out_cfg["daw_processors"]["logic"]["logic_templates"] == [
        {"name": "Rock Mix", "template_path": tpl_path, "fader_ceiling_db": 6.0}
    ]

    # Verify logic_apply_trim_gain and logic_pan_law_db are hidden from GUI; locked rows present
    by_key = dict(widgets_dict["daw_processors.logic"])
    assert "logic_apply_trim_gain" not in by_key
    assert "logic_insert_track_trim" not in by_key
    assert "logic_pan_law_db" not in by_key
    assert isinstance(by_key["logic_stage_bus_faders"], QCheckBox)
    assert isinstance(by_key["logic_track_gain_method"], QComboBox)
    lp_page = pages["daw_processors.logic"]
    assert list(getattr(lp_page, "_section_cards", {}).keys()) == [
        "General & Mix Templates",
        "Gain Staging & Bus Calibration",
        "Routing, Cleanup & Colors",
        "Strip Silence",
    ]
    assert lp_page._section_cards["Strip Silence"]._badge_label.text() == "Group Opt-In"

    # Verify live unified 5-stage signal chain
    stages = compute_logic_signal_chain(
        gain_mode="clip_gain_and_fader",
        insert_track_trim=False,
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
    )
    labels = [lbl for lbl, _active in stages]
    assert labels == [
        "Source WAV",
        "Region Gain (+g \u00b7 0.1 dB)",
        "Track Inserts",
        "Track Fader (\u2212g)",
        "Mix Bus (Project Pan Law \u00b7 Utility \u2192 Gain \u00b7 staged)",
    ]


def test_logic_capabilities_and_session_io_validation() -> None:
    blank_p = LogicDawProcessor(is_blank_project=True)
    tpl_p = LogicDawProcessor(instance_index=0, template_name="Demo", template_path="/tmp/Demo.logicx")
    assert daw_mode_for_processor(blank_p) == "logic"
    assert daw_mode_for_processor(tpl_p) == "logic"
    caps = capabilities_for_processor(blank_p)
    assert caps.display_name == "Logic Pro"
    assert caps.supports_blank_project
    assert caps.gain_column_label("clip_gain_and_fader") == "Region Gain"
    assert caps.gain_column_label("trim_and_fader") == "Slot 1 Trim"
    assert caps.folder_tree_headers(is_blank_project=True) == [
        "Stack / Track", "Bus / Role", "Slot 1 Trim (Utility \u2192 Gain)", "Routing & Color"
    ]
    assert caps.folder_tree_headers(is_blank_project=False) == [
        "Stack / Track", "Bus / Role", "Slot 1 Trim (Utility \u2192 Gain)", "Routing & Status"
    ]

    # Session IO validator must accept both logic_0 and logic_blank states
    _validate_daw_state({
        "logic_0": {"folders": [{"id": "stack:1", "name": "KIK", "folder_type": "RoutingFolder"}], "assignments": {}},
        "logic_blank": {"folders": [{"id": "blank_group:KIK", "name": "KIK", "folder_type": "RoutingFolder"}], "assignments": {}},
    })


def test_logic_phase3_blank_mode_and_template_readiness(qapp: Any, tmp_path: Path) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow

    wav = tmp_path / "Kick.wav"
    sf.write(wav, (0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000)).astype(np.float32), 48000, subtype="PCM_24")
    tc = TrackContext(
        filename="Kick.wav", filepath=str(wav), audio_data=None, samplerate=48000, channels=1,
        total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0, group="KIK",
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=4.4, method="rms",
        data={"gain_db": 4.4, "fader_offset": -4.4},
    )

    win = SessionPrepWindow()
    try:
        cfg = default_config()
        cfg["logic_templates"] = [{"name": "Missing", "template_path": str(tmp_path / "missing.logicx"), "fader_ceiling_db": 6.0}]
        cfg["logic_enable_blank_project"] = True
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="GuiTest")
        sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="KIK")]
        win._state.session = sess
        win._state.active_daw_processor = LogicDawProcessor(is_blank_project=True)
        win._state.active_daw_processor.configure(cfg)
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        # Blank Logic Pro Project disables Fetch and auto-populates virtual group folders
        assert not win.daw_controller.page.fetch_action.isEnabled()
        assert "Blank \u00b7 Region + Fader \u00b7 Utility Gain" in win.daw_controller.page.ptx_summary_label.text()
        assert "Logic Pro (Blank)" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert "&lt;Project&gt;.logicx/Media/Audio Files/" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert win.daw_controller.page.setup_table.columnCount() == 6
        assert [win.daw_controller.page.setup_table.horizontalHeaderItem(c).text() for c in range(6)] == [
            "Track Name", "\u2713", "File", "Ch", "Group", "Strip",
        ]

        # 0.1 dB Region Gain formatting lives in Signal Flow TIER 0 for Logic Pro
        from sessionprepgui.daw.signal_flow_leaf import resolve_leaf_pre_gain

        tag, sv, tbl_txt, _col, _bold, _tip = resolve_leaf_pre_gain(
            {"clip_gain_db": 4.4, "classification": "Peak"}, None, daw_mode="logic", gain_mode="clip_gain_and_fader",
        )
        assert tag == "RG" and sv == "+4.4" and tbl_txt == "+4.4 dB (RG)"

        # Missing template shows blocking "▲ Template not ready" and "Open Logic Pro Settings…"
        missing_dp = LogicDawProcessor(instance_index=0, template_name="Missing", template_path=str(tmp_path / "missing.logicx"))
        missing_dp.configure(cfg)
        win._state.active_daw_processor = missing_dp
        win.daw_controller.sync_protools_ui_mode()
        win.daw_controller.update_lifecycle_buttons()
        qapp.processEvents()

        assert "Template not ready" in win.daw_controller.page.daw_check_label.text()
        assert win.daw_controller.page.open_pt_settings_btn.text() == "Open Logic Pro Settings\u2026"
        assert not win.daw_controller.page.transfer_action.isEnabled()
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_logic_open_settings_without_session_platform_browse_and_trim_autocheck(
    qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from PySide6.QtWidgets import QFileDialog, QLineEdit

    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionprepgui.prefs.logic_prefs import build_logic_trim_locked_row

    # 1. Open Logic Pro Settings with session is None navigates to daw_processors.logic
    win = SessionPrepWindow()
    opened: list[str | None] = []
    monkeypatch.setattr(win, "_on_preferences", lambda initial_preset_section=None: opened.append(initial_preset_section))
    try:
        win._state.session = None
        win._open_daw_session_config("Logic Pro")
        assert opened == ["daw_processors.logic"]
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()

    # 2. LogicTemplatesWidget browse uses getOpenFileName on darwin and getExistingDirectory on win32
    w = LogicTemplatesWidget()
    pe = QLineEdit()
    calls: list[str] = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a: (calls.append("open") or "/Users/a/Mix.logicx", ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: (calls.append("dir") or str(tmp_path / "Mix.logicx")))
    monkeypatch.setattr(sys, "platform", "darwin")
    w._browse_for_edit(pe)
    assert calls[-1] == "open" and pe.text() == "/Users/a/Mix.logicx"
    monkeypatch.setattr(sys, "platform", "win32")
    w._browse_for_edit(pe)
    assert calls[-1] == "dir" and pe.text().endswith("Mix.logicx")

    # 3. Logic Pro Pre-Insert Trim renders as a locked Fixed row with active contextual Help
    _row, locked_ed = build_logic_trim_locked_row(session_local=True)
    assert isinstance(locked_ed, QComboBox)
    assert not locked_ed.isEnabled() and locked_ed._param_help_button.isEnabled()
    assert locked_ed.currentText() == "Apple Utility \u2192 Gain (Built-in)"

    # 4. SignalFlowPanel normalizes Logic terminology ("buses", "Slot 1", "RG" / "Trim")
    panel = SignalFlowPanel()
    panel.set_daw_context("logic", fader_ceiling_db=6.0, gain_mode="clip_gain_and_fader")
    panel._last_graph = {
        "nodes": {
            "Kick": {"name": "Kick", "track_type": "Audio", "clip_gain_db": 4.0, "fader_db": -4.0, "recommended_fader_db": -4.0},
            "Stereo Out": {"name": "Stereo Out", "track_type": "Master", "fader_db": 0.0, "recommended_fader_db": 0.0},
        },
        "edges": [{"source": "Kick", "target": "Stereo Out", "kind": "output"}],
        "balance_validation": {"status": "ok", "summary": "2 busses verified via Slot A trim"},
    }
    panel._update_balance_strip(panel._last_graph, True)
    assert "buses" in panel._balance_lbl.text() and "Slot 1" in panel._balance_lbl.text()
    panel._update_path_bar("Kick")
    assert "RG" in panel.path_text()
    panel._gain_mode = "trim_and_fader"
    panel._last_graph["nodes"]["Kick"]["clip_gain_db"] = 0.0
    panel._last_graph["nodes"]["Kick"]["leaf_trim_db"] = 4.0
    panel._update_path_bar("Kick")
    assert "Trim" in panel.path_text()
