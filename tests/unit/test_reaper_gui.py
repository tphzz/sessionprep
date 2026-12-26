"""Unit and headless Qt GUI tests for REAPER capabilities, Preferences, and Phase 3 views."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication, QTreeWidget

from sessionpreplib.config import build_structured_defaults, validate_structured_config
from sessionpreplib.daw_processors.reaper import BLANK_REAPER_INSTANCE_ID, ReaperDawProcessor
from sessionprepgui.daw.capabilities import (
    capabilities_for_mode,
    capabilities_for_processor,
    daw_mode_for_processor,
)
from sessionprepgui.daw.page import SessionAssemblyPage
from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
from sessionprepgui.prefs.config_pages import build_config_pages, read_config_widgets
from sessionprepgui.prefs.reaper_prefs import ReaperTemplatesWidget
from sessionprepgui.prefs.signal_chain_preview import compute_reaper_signal_chain
from sessionprepgui.session.io import _validate_daw_state


def test_daw_ui_capabilities_reaper_contract() -> None:
    rp_tpl = ReaperDawProcessor(instance_id="reaper_0", template_name="Rock", template_path="D:/rock.rpp")
    rp_blank = ReaperDawProcessor(instance_id=BLANK_REAPER_INSTANCE_ID, is_blank_project=True)

    assert daw_mode_for_processor(rp_tpl) == "reaper"
    assert daw_mode_for_processor(rp_blank) == "reaper"

    caps = capabilities_for_processor(rp_tpl)
    assert caps.display_name == "REAPER"
    assert caps.slot_label == "Slot 1"
    assert caps.bus_plural == "buses"
    assert caps.supports_signal_flow is True
    assert caps.supports_strip_silence is True
    assert caps.supports_blank_project is True
    assert caps.gain_column_label("clip_gain_and_fader") == "Item Gain"
    assert caps.gain_column_label("trim_and_fader") == "Slot 1 Trim"
    assert caps.folder_tree_headers(is_blank_project=False) == [
        "Folder / Track", "Bus / Role", "Slot 1 Trim (JSFX / VST3)", "Routing & Status",
    ]
    assert caps.folder_tree_headers(is_blank_project=True) == [
        "Folder / Track", "Bus / Role", "Slot 1 Trim (JSFX)", "Routing & Color",
    ]
    assert capabilities_for_mode("protools").slot_label == "Slot A"
    assert capabilities_for_mode("protools").folder_tree_headers() == [
        "Folder / Track", "Bus / Role", "Planned Group & VCA", "Routing & Status",
    ]


def test_compute_reaper_signal_chain_item_gain_and_slot1_trim_modes() -> None:
    default_stages = compute_reaper_signal_chain(
        gain_mode="clip_gain_and_fader",
        insert_track_trim=False,
        trim_plugin="jsfx_volume",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=0.0,
    )
    labels = [s[0] for s in default_stages]
    assert labels == [
        "Source WAV",
        "Item Gain (+g)",
        "Track Inserts",
        "Track Fader (\u2212g)",
        "Mix Bus (Project Pan Law \u00b7 JSFX Trim \u00b7 staged)",
    ]

    trim_stages = compute_reaper_signal_chain(
        gain_mode="trim_and_fader",
        insert_track_trim=True,
        trim_plugin="trackcontrol",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
    )
    trim_labels = [s[0] for s in trim_stages]
    assert "Slot 1 Trim (TrackControl \u00b7 +g)" in trim_labels
    assert "Item Gain (+g)" not in trim_labels


def test_reaper_preferences_page_and_templates_widget_roundtrip() -> None:
    _app = QApplication.instance() or QApplication([])
    widget = ReaperTemplatesWidget()
    widget.set_templates([{"name": "Rock Mix", "template_path": "D:/rock.rpp", "fader_ceiling_db": 12.0}])
    got = widget.get_templates()
    assert got == [{"name": "Rock Mix", "template_path": "D:/rock.rpp", "fader_ceiling_db": 12.0}]

    tree = QTreeWidget()
    widgets_dict: dict = {}
    pages: dict[str, object] = {}
    preset = {
        "daw_processors": {
            "reaper": {
                "reaper_enabled": True,
                "reaper_enable_blank_project": True,
                "reaper_templates": got,
            }
        }
    }
    custom = build_config_pages(
        tree,
        preset,
        widgets_dict,
        lambda _item, pg, key: pages.__setitem__(key or "", pg),
    )
    assert "reaper" in custom
    assert "daw_processors.reaper" in pages
    reaper_page = pages["daw_processors.reaper"]
    cards = getattr(reaper_page, "_section_cards", {})
    assert list(cards.keys()) == [
        "General & Mix Templates",
        "Gain Staging & Bus Calibration",
        "Routing, Cleanup & Colors",
        "Strip Silence",
    ]
    parsed = read_config_widgets(widgets_dict, custom)
    assert parsed["daw_processors"]["reaper"]["reaper_templates"] == got


def test_phase3_page_and_signal_flow_panel_reaper_mode() -> None:
    _app = QApplication.instance() or QApplication([])
    page = SessionAssemblyPage()
    page.set_daw_mode("reaper", is_blank_project=False)
    assert page.setup_table.columnCount() == 6
    assert page.setup_table.isColumnHidden(5) is False
    assert page.folder_tree.columnCount() == 4
    assert page.folder_tree.headerItem().text(2) == "Slot 1 Trim (JSFX / VST3)"
    assert page.right_tabs.isTabEnabled(1) is True

    page.set_daw_mode("reaper", is_blank_project=True)
    assert page.folder_tree.headerItem().text(3) == "Routing & Color"

    panel = SignalFlowPanel()
    panel.show_empty(assigned_count=0, folder_count=2)
    panel.set_daw_context("reaper", fader_ceiling_db=12.0, apply_trim_gain=True, gain_mode="clip_gain_and_fader")
    assert panel.table.horizontalHeaderItem(3).text() == "Slot 1 Trim / Item"
    panel.set_daw_context("reaper", fader_ceiling_db=12.0, apply_trim_gain=True, gain_mode="trim_and_fader")
    assert panel.table.horizontalHeaderItem(3).text() == "Slot 1 Trim"
    panel.set_daw_context("reaper", fader_ceiling_db=12.0, apply_trim_gain=True, gain_mode="clip_gain_and_fader")
    assert panel.empty_title.text() == "Assign at least one track to a REAPER folder"

    plain_comp, _ = panel._pill_detail_copy(
        {"pan_law_db": -3.0, "pan_law_compensated": True},
        "Verified", target_pk=-6.0, target_rms=-18.0, pan_law=-3.0, rms_off=0.0, conv="standard",
    )
    assert "Pan: -3.0 dB (comp)" in plain_comp
    plain_uncomp, _ = panel._pill_detail_copy(
        {"pan_law_db": -3.0, "pan_law_compensated": False},
        "Verified", target_pk=-6.0, target_rms=-18.0, pan_law=-3.0, rms_off=0.0, conv="standard",
    )
    assert "Pan: -3.0 dB" in plain_uncomp and "(comp)" not in plain_uncomp
    plain_zero, _ = panel._pill_detail_copy(
        {"pan_law_db": 0.0, "pan_law_compensated": True},
        "Verified", target_pk=-6.0, target_rms=-18.0, pan_law=0.0, rms_off=0.0, conv="standard",
    )
    assert "Pan: 0.0 dB" in plain_zero and "(comp)" not in plain_zero


def test_reaper_config_validation_and_table_gain_display() -> None:
    cfg = build_structured_defaults()
    assert cfg["daw_processors"]["reaper"]["reaper_templates"] == []
    assert validate_structured_config(cfg) == []

    bad = build_structured_defaults()
    bad["daw_processors"]["reaper"]["reaper_templates"] = [
        {"name": "Bad", "template_path": "D:/bad.rpp", "fader_ceiling_db": float("nan")},
    ]
    errs = validate_structured_config(bad)
    assert any("fader_ceiling_db" in e.key for e in errs)

    _app = QApplication.instance() or QApplication([])
    widget = ReaperTemplatesWidget()
    widget.set_templates([{"name": "NaN", "template_path": "D:/x.rpp", "fader_ceiling_db": "bad"}])
    assert widget.get_templates()[0]["fader_ceiling_db"] == 12.0

    from sessionprepgui.daw.signal_flow_leaf import resolve_leaf_pre_gain

    tag_ig, _sv, pre_t, _c, _b, _tip = resolve_leaf_pre_gain(
        {"clip_gain_db": 4.5, "classification": "Peak"}, None, daw_mode="reaper", gain_mode="clip_gain_and_fader",
    )
    assert tag_ig == "IG" and pre_t == "+4.5 dB (IG)"
    tag_s1, _sv, pre_s1, _c, _b, _tip = resolve_leaf_pre_gain(
        {"leaf_trim_db": 4.5, "classification": "Peak"}, None, daw_mode="reaper", gain_mode="trim_and_fader",
    )
    assert tag_s1 == "S1" and pre_s1 == "+4.5 dB (S1)"
    tag_off, _sv, pre_off, _c, _b, _tip = resolve_leaf_pre_gain(
        {"clip_gain_db": 4.5, "classification": "Peak"}, None, daw_mode="reaper", gain_mode="none", gain_staging_off=True,
    )
    assert tag_off == "Off" and pre_off == "0.0 dB"


def test_session_io_validates_reaper_template_and_blank_daw_state() -> None:
    _validate_daw_state({
        "reaper_0": {"folders": [{"id": "{A}", "name": "KIK", "index": 0, "parent_id": None}], "assignments": {}},
        "reaper_blank": {"folders": [{"id": "blank_group:KIK", "name": "KIK", "index": 0, "parent_id": None}], "assignments": {}},
    })
