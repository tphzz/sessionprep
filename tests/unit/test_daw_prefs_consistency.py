"""Unit tests for cross-DAW Preferences top-section & Mix Templates table consistency."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QLocale, Qt
from PySide6.QtGui import QFocusEvent
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QLineEdit,
    QPushButton,
)

from sessionpreplib.daw_processors import create_runtime_daw_processors, default_daw_processors
from sessionpreplib.daw_processors.protools import PROTOOLS_PTSL_UI_ENABLED
from sessionprepgui.daw.capabilities import coerce_gui_daw_config
from sessionprepgui.prefs.config_pages import load_config_widgets, read_config_widgets
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.protools_prefs import PTSL_ONLY_PARAM_KEYS, ProToolsTemplatesWidget
from sessionprepgui.settings import build_defaults
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_all_seven_daw_prefs_share_identical_top_section_and_regular_headers(qapp):
    assert PROTOOLS_PTSL_UI_ENABLED is False
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        expected_ids = ["protools", "dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"]
        assert [dp.id for dp in default_daw_processors()] == expected_ids

        for dp_id in expected_ids:
            sec_key = f"daw_processors.{dp_id}"
            page_scroll = dlg._preset_stack.widget(
                dlg._preset_page_index[id(dlg._preset_items[sec_key])]
            )
            page = page_scroll.widget()
            cards = list(page._section_cards.keys())
            assert cards[0] == "General & Mix Templates", f"{dp_id} first card: {cards[0]!r}"

            fields = dlg._cfg_widgets[sec_key]
            top_keys = [k for k, _w in fields[:3]]
            assert top_keys == [
                f"{dp_id}_enabled",
                f"{dp_id}_project_dir",
                f"{dp_id}_enable_blank_project",
            ], f"{dp_id} top 3 keys: {top_keys}"
            blank_widget = fields[2][1]
            assert blank_widget._param_spec.label == "Enable Blank Project Choice"
            assert blank_widget.isChecked() is True

            tpl_widget = dlg._cfg_daw_custom_widgets[dp_id]
            tbl = tpl_widget._table
            assert not tbl.horizontalHeader().highlightSections()
            expected_cols = (
                ["Name", "Template Path", "Fader Ceiling (dB)", "Template Group"]
                if dp_id == "protools"
                else ["Name", "Template Path", "Fader Ceiling (dB)"]
            )
            assert [tbl.horizontalHeaderItem(c).text() for c in range(tbl.columnCount())] == expected_cols

            # Verify added row uses C-locale '.' decimal separator and '+' prefix regardless of OS locale
            tpl_widget._on_add()
            tbl.selectRow(0)
            assert not tbl.horizontalHeader().highlightSections()
            spin = tbl.cellWidget(0, 2).findChild(QDoubleSpinBox)
            assert isinstance(spin, QDoubleSpinBox)
            assert spin.locale().decimalPoint() == QLocale.c().decimalPoint()
            assert spin.text().startswith("+") and "." in spin.text() and "," not in spin.text()
            assert tpl_widget in getattr(page, "_extra_help_widgets", [])
    finally:
        dispose_window(dlg)


def test_protools_hidden_ptsl_params_omitted_from_gui_filter_and_preserved_on_save(qapp):
    cfg = build_defaults()
    pt_sec = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_sec["protools_transfer_backend"] = "ptsl_hybrid"
    pt_sec["protools_host"] = "studio-pt.local"
    pt_sec["protools_port"] = 32419
    pt_sec["protools_temp_dir"] = "D:/Scratch/PTSL"

    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        pt_scroll = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        )
        pt_page = pt_scroll.widget()
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])

        # Transfer Mode and all 7 PTSL fields + PTSL card are completely omitted from UI
        assert "protools_transfer_backend" not in pt_fields
        assert all(k not in pt_fields for k in PTSL_ONLY_PARAM_KEYS)
        assert "PTSL Connection Settings" not in pt_page._section_cards
        assert pt_page._ptsl_section_card is None

        # Filter Settings searching for hidden PTSL keys matches zero rows on Pro Tools page
        dlg._preset_filter_edit.setText("protools_port")
        assert all(c.isHidden() for c in pt_page._section_cards.values())
        dlg._preset_filter_edit.clear()

        # Round-trip read_config_widgets preserves ALL hidden PTSL values untouched!
        saved = read_config_widgets(dlg._cfg_widgets, dlg._cfg_daw_custom_widgets)
        saved_pt = saved["daw_processors"]["protools"]
        assert saved_pt["protools_transfer_backend"] == "ptsl_hybrid"
        assert saved_pt["protools_host"] == "studio-pt.local"
        assert saved_pt["protools_port"] == 32419
        assert saved_pt["protools_temp_dir"] == "D:/Scratch/PTSL"

        # Switching preset values via load_config_widgets updates the hidden store cleanly
        alt_preset = deepcopy(cfg["config_presets"]["Default"])
        alt_preset["daw_processors"]["protools"]["protools_port"] = 33000
        load_config_widgets(dlg._cfg_widgets, alt_preset, dlg._cfg_daw_custom_widgets)
        reloaded = read_config_widgets(dlg._cfg_widgets, dlg._cfg_daw_custom_widgets)
        assert reloaded["daw_processors"]["protools"]["protools_port"] == 33000
    finally:
        dispose_window(dlg)


def test_protools_gui_runtime_coerces_saved_ptsl_hybrid_to_offline_ptx():
    raw_flat: dict[str, Any] = {
        "protools_enabled": True,
        "protools_transfer_backend": "ptsl_hybrid",
        "protools_enable_blank_project": True,
        "protools_templates": [{"name": "Rock", "group": "Mix", "ptxt_path": "C:/Mix/Rock.ptxt"}],
    }
    coerced = coerce_gui_daw_config(raw_flat)
    assert coerced["protools_transfer_backend"] == "offline_ptx"
    # Original preset mapping is never mutated
    assert raw_flat["protools_transfer_backend"] == "ptsl_hybrid"

    procs = create_runtime_daw_processors(coerced)
    pt_procs = [p for p in procs if p.id.startswith("protools")]
    assert len(pt_procs) == 2
    assert all(p.transfer_backend == "offline_ptx" for p in pt_procs)


def test_protools_template_group_auto_inferred_and_always_editable_with_ceiling(qapp, tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    tpl_file = home / "Documents" / "Pro Tools" / "Session Templates" / "RockMix" / "StudioA.ptxt"
    tpl_file.parent.mkdir(parents=True)
    tpl_file.write_bytes(b"")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(tpl_file), ""))

    w = ProToolsTemplatesWidget()
    try:
        w._on_add()
        pe = w._table.cellWidget(0, 1).findChild(QLineEdit)
        assert isinstance(pe, QLineEdit)
        w._browse_for_edit(pe)

        # Auto-filled Name & Template Group from Session Templates/<group>/<name>.ptxt, still editable!
        assert w._table.item(0, 0).text() == "StudioA"
        grp_item = w._table.item(0, 3)
        assert grp_item.text() == "RockMix"
        assert bool(grp_item.flags() & Qt.ItemFlag.ItemIsEditable)

        grp_item.setText("CustomGroup")
        spin = w._table.cellWidget(0, 2).findChild(QDoubleSpinBox)
        assert isinstance(spin, QDoubleSpinBox)
        assert spin.minimum() == 0.0 and spin.maximum() == 12.0 and spin.value() == pytest.approx(12.0)
        spin.setValue(8.5)
        assert w.get_templates() == [{
            "name": "StudioA",
            "fader_ceiling_db": 8.5,
            "ptxt_path": str(tpl_file),
            "group": "CustomGroup",
        }]
        remove_btn = next(b for b in w.findChildren(QPushButton) if b.text() == "Remove")
        w._table.setCurrentCell(0, 0)
        remove_btn.click()
        assert w.get_templates() == []
    finally:
        dispose_window(w)


def test_templates_table_cell_widget_focus_syncs_row_remove_button_and_dawproject_ceiling_range(qapp):
    from sessionprepgui.prefs.config_pages import DawProjectTemplatesWidget

    w = DawProjectTemplatesWidget()
    try:
        remove_btn = next(b for b in w.findChildren(QPushButton) if b.text() == "Remove")
        assert not remove_btn.isEnabled()

        w.set_templates([
            {"name": "First", "template_path": "E:/First.dawproject", "fader_ceiling_db": 6.0},
            {"name": "Second", "template_path": "E:/Second.dawproject", "fader_ceiling_db": 24.0},
        ])
        # High DAWproject fader ceiling (> 12 dB, up to 48 dB) is preserved without silent clamping
        assert w.get_templates()[1]["fader_ceiling_db"] == pytest.approx(24.0)

        # Select row 0, then focus row 1's inline QLineEdit -> Remove must delete row 1, NOT row 0!
        w._table.setCurrentCell(0, 0)
        assert remove_btn.isEnabled()
        pe1 = w._table.cellWidget(1, 1).findChild(QLineEdit)
        assert isinstance(pe1, QLineEdit)
        QApplication.sendEvent(pe1, QFocusEvent(QEvent.Type.FocusIn))
        assert w._table.currentRow() == 1
        remove_btn.click()
        assert [t["name"] for t in w.get_templates()] == ["First"]

        w._table.setCurrentCell(0, 0)
        remove_btn.click()
        assert w.get_templates() == []
        assert not remove_btn.isEnabled()
    finally:
        dispose_window(w)


def _card_row_labels(card: Any) -> list[str]:
    from PySide6.QtWidgets import QLabel

    labels: list[str] = []
    for row in card.row_widgets:
        lbl = row.findChild(QLabel, "paramRowName")
        if lbl is not None:
            labels.append(lbl.text().replace("<b>", "").replace("</b>", ""))
    return labels


def test_all_seven_daw_prefs_share_identical_four_cards_and_common_row_positions(qapp):
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel
    from sessionprepgui.prefs.param_form import SliderSpinWidget

    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        for dp_id in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
            sec_key = f"daw_processors.{dp_id}"
            page = dlg._preset_stack.widget(
                dlg._preset_page_index[id(dlg._preset_items[sec_key])]
            ).widget()
            cards = page._section_cards
            assert list(cards.keys()) == [
                "General & Mix Templates",
                "Gain Staging & Bus Calibration",
                "Routing, Cleanup & Colors",
                "Strip Silence",
            ], f"{dp_id} cards mismatch: {list(cards.keys())}"

            # Card 2: identical top 3 common rows across all 6 DAWs; Pan Law only on DAWproject
            gain_labels = _card_row_labels(cards["Gain Staging & Bus Calibration"])
            expected_gain = ["Track Gain Method", "Pre-Insert Trim", "Stage Mix Buses (Signal Flow)"]
            if dp_id == "dawproject":
                expected_gain.append("Signal-Flow Pan Law (dB)")
            assert gain_labels == expected_gain, f"{dp_id} Card 2 rows: {gain_labels}"
            by_key = dict(dlg._cfg_widgets[sec_key])
            assert f"{dp_id}_apply_trim_gain" not in by_key
            assert (f"{dp_id}_pan_law_db" in by_key) == (dp_id == "dawproject")

            # Card 3: identical top 3 common rows across all 7 DAWs; Row 4 VCA link on 4 direct-VCA DAWs; subsection only on Pro Tools
            routing_labels = _card_row_labels(cards["Routing, Cleanup & Colors"])
            expected_routing = [
                "Auto-route Tracks to Folder Bus",
                "Clean Up Unused Template Tracks",
                "Apply Track Colors from SessionPrep Groups",
            ]
            if dp_id == "protools":
                expected_routing.extend([
                    "Auto-group Folder Tracks",
                    "Pro Tools Group Type",
                    "Link Groups to Template VCAs",
                ])
            elif dp_id in ("reaper", "studiopro", "cubase", "ardour"):
                expected_routing.append("Link Tracks to Template VCAs")
            assert routing_labels == expected_routing, f"{dp_id} Card 3 rows: {routing_labels}"

            # Semantic micro-header dividers only where DAW-specific controls exist
            div_labels = [
                lbl.text()
                for lbl in page.findChildren(QLabel, "settingsSubsectionLabel")
            ]
            if dp_id == "dawproject":
                assert div_labels == ["DAWPROJECT PAN LAW"]
            elif dp_id == "protools":
                assert div_labels == ["PRO TOOLS GROUPS & VCAS"]
            else:
                assert div_labels == []

            # Card 4: uniform Strip Silence sliders & live scope badge on ALL 6 DAWs (incl. Logic & Studio Pro)
            strip_card = cards["Strip Silence"]
            scope_cb = by_key[f"{dp_id}_strip_scope"]
            thr = by_key[f"{dp_id}_strip_threshold_db"]
            min_dur = by_key[f"{dp_id}_strip_min_duration_ms"]
            assert isinstance(scope_cb, QComboBox)
            assert isinstance(thr, SliderSpinWidget) and isinstance(min_dur, SliderSpinWidget)
            assert (thr.spin.minimum(), thr.spin.maximum()) == (-96.0, -6.0)
            assert (min_dur.spin.minimum(), min_dur.spin.maximum()) == (10, 10000)
            assert strip_card._badge_label.text() == "Group Opt-In"
            scope_cb.setCurrentIndex(scope_cb.findData("off"))
            assert strip_card._badge_label.text() == "Off" and not thr.isEnabled()
            scope_cb.setCurrentIndex(scope_cb.findData("all_tracks"))
            assert strip_card._badge_label.text() == "All Tracks" and thr.isEnabled()

            # Locked controls carry Fixed badge, disabled editor, disabled Reset, active Help
            fixed_badges = page.findChildren(QLabel, "paramFixedBadge")
            expected_locked = {
                "protools": 1, "dawproject": 1, "reaper": 1, "logic": 2,
                "studiopro": 0, "cubase": 1, "ardour": 1,
            }[dp_id]
            assert len(fixed_badges) == expected_locked
            for locked_ed in page._extra_help_widgets[1:]:
                assert isinstance(locked_ed, (QComboBox, QCheckBox))
                assert not locked_ed.isEnabled()
                assert locked_ed._param_help_button.isEnabled()
                if isinstance(locked_ed, QComboBox):
                    assert locked_ed.property("lockedFixed") is True
    finally:
        dispose_window(dlg)


def test_protools_group_vca_and_bus_trim_dependent_gating(qapp):
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel

    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        pt_page = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        ).widget()
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])
        auto_cb = pt_fields["protools_auto_group_folders"]
        type_cb = pt_fields["protools_group_type"]
        vca_cb = pt_fields["protools_link_template_vcas"]
        bus_cb = pt_fields["protools_stage_bus_faders"]
        trim_cb = pt_fields["protools_trim_plugin"]
        assert isinstance(auto_cb, QCheckBox) and isinstance(type_cb, QComboBox)
        assert isinstance(vca_cb, QCheckBox) and isinstance(bus_cb, QCheckBox) and isinstance(trim_cb, QComboBox)

        # Unchecking Auto-group disables both Pro Tools Group Type and Link Groups to Template VCAs
        auto_cb.setChecked(False)
        assert not type_cb.isEnabled() and not vca_cb.isEnabled()
        assert type_cb._param_help_button.isEnabled() and vca_cb._param_help_button.isEnabled()

        # Re-checking Auto-group and picking Edit disables only VCA linking with explanatory tooltip
        auto_cb.setChecked(True)
        assert type_cb.isEnabled() and vca_cb.isEnabled()
        type_cb.setCurrentIndex(type_cb.findData("Edit"))
        assert type_cb.isEnabled() and not vca_cb.isEnabled()
        assert "Edit-only" in vca_cb.toolTip()
        type_cb.setCurrentIndex(type_cb.findData("Mix/Edit"))
        assert vca_cb.isEnabled()

        # Unchecking Stage Mix Buses disables Pre-Insert Trim on Pro Tools while Help stays clickable
        bus_cb.setChecked(False)
        assert not trim_cb.isEnabled() and trim_cb._param_help_button.isEnabled()
        bus_cb.setChecked(True)
        assert trim_cb.isEnabled()

        # Subsection divider hides automatically when filter hides all Pro Tools Group/VCA rows
        div = pt_page.findChild(QLabel, "settingsSubsectionLabel").parentWidget()
        assert not div.isHidden()
        dlg._preset_filter_edit.setText("protools_apply_track_colors")
        assert div.isHidden()
        dlg._preset_filter_edit.clear()
        assert not div.isHidden()
    finally:
        dispose_window(dlg)


def test_session_config_locked_rows_show_fixed_subtext_and_hidden_params_roundtrip(qapp):
    from PySide6.QtWidgets import QLabel, QStackedWidget, QTreeWidget
    from sessionprepgui.prefs.config_pages import build_config_pages

    cfg = build_defaults()
    preset = deepcopy(cfg["config_presets"]["Default"])
    preset["daw_processors"]["protools"]["protools_pan_law_db"] = -4.5
    preset["daw_processors"]["reaper"]["reaper_pan_law_db"] = -3.0
    preset["daw_processors"]["reaper"]["reaper_apply_trim_gain"] = False
    preset["daw_processors"]["logic"]["logic_pan_law_db"] = -4.5
    preset["daw_processors"]["dawproject"]["dawproject_apply_trim_gain"] = False

    tree, stack = QTreeWidget(), QStackedWidget()
    widgets_dict: dict[str, Any] = {}
    pages: dict[str, Any] = {}
    try:
        custom = build_config_pages(
            tree,
            preset,
            widgets_dict,
            lambda _item, pg, key: (stack.addWidget(pg), pages.__setitem__(key or "", pg)),
            session_local=True,
        )
        # Session Config displays "Fixed by <DAW>" subtext on every locked control
        for dp_id, expected_sub in (
            ("protools", "Fixed by Pro Tools"),
            ("dawproject", "Fixed by DAWproject"),
            ("reaper", "Fixed by REAPER"),
            ("logic", "Fixed by Logic Pro"),
            ("cubase", "Fixed by Cubase / Nuendo"),
            ("ardour", "Fixed by Ardour"),
        ):
            pg = pages[f"daw_processors.{dp_id}"]
            subs = [lbl.text() for lbl in pg.findChildren(QLabel, "paramRowSubtext") if not lbl.isHidden()]
            assert expected_sub in subs

        # HiddenParamStore preserves legacy hidden values losslessly across read/load
        saved = read_config_widgets(widgets_dict, custom)
        assert saved["daw_processors"]["protools"]["protools_pan_law_db"] == pytest.approx(-4.5)
        assert saved["daw_processors"]["reaper"]["reaper_pan_law_db"] == pytest.approx(-3.0)
        assert saved["daw_processors"]["reaper"]["reaper_apply_trim_gain"] is False
        assert saved["daw_processors"]["logic"]["logic_pan_law_db"] == pytest.approx(-4.5)
        assert saved["daw_processors"]["dawproject"]["dawproject_apply_trim_gain"] is False

        # GUI runtime coerces legacy apply_trim_gain=False & hidden pan_law_db without mutating input
        raw_flat = {
            "dawproject_apply_trim_gain": False,
            "reaper_apply_trim_gain": False,
            "protools_pan_law_db": -4.5,
            "reaper_pan_law_db": -3.0,
            "logic_pan_law_db": -4.5,
            "dawproject_pan_law_db": -4.5,
        }
        coerced = coerce_gui_daw_config(raw_flat)
        assert coerced["dawproject_apply_trim_gain"] is True
        assert coerced["reaper_apply_trim_gain"] is True
        assert coerced["protools_pan_law_db"] == pytest.approx(-3.0)
        assert coerced["reaper_pan_law_db"] == pytest.approx(0.0)
        assert coerced["logic_pan_law_db"] == pytest.approx(-3.0)
        assert coerced["dawproject_pan_law_db"] == pytest.approx(-4.5)
        assert raw_flat["dawproject_apply_trim_gain"] is False
        assert raw_flat["reaper_pan_law_db"] == pytest.approx(-3.0)
    finally:
        dispose_window(tree)
        dispose_window(stack)


def test_batch_rehydrate_coerces_hidden_gui_daw_flags_without_mutating_state() -> None:
    from sessionprepgui.batch.manager import BatchManager

    cfg = build_defaults()
    saved_cfg = deepcopy(cfg["config_presets"]["Default"])
    saved_cfg["daw_processors"]["dawproject"]["dawproject_apply_trim_gain"] = False
    saved_cfg["daw_processors"]["reaper"]["reaper_apply_trim_gain"] = False
    saved_cfg["daw_processors"]["protools"]["protools_pan_law_db"] = -4.5
    saved_cfg["daw_processors"]["reaper"]["reaper_pan_law_db"] = -3.0
    saved_cfg["daw_processors"]["logic"]["logic_pan_law_db"] = -6.0
    state_dict: dict[str, Any] = {
        "session_config": saved_cfg,
        "session_groups": [],
        "source_dir": "",
        "tracks": [],
        "daw_state": {},
        "prepare_state": "none",
        "transfer_manifest": [],
    }
    session = BatchManager(None)._rehydrate_session(state_dict)
    assert session.config["dawproject_apply_trim_gain"] is True
    assert session.config["reaper_apply_trim_gain"] is True
    assert session.config["protools_pan_law_db"] == pytest.approx(-3.0)
    assert session.config["reaper_pan_law_db"] == pytest.approx(0.0)
    assert session.config["logic_pan_law_db"] == pytest.approx(-3.0)
    assert state_dict["session_config"]["daw_processors"]["dawproject"]["dawproject_apply_trim_gain"] is False
    assert state_dict["session_config"]["daw_processors"]["reaper"]["reaper_pan_law_db"] == pytest.approx(-3.0)


def test_protools_edit_vca_tooltip_survives_preset_reference_reload_and_locked_help_caller(qapp) -> None:
    from PySide6.QtWidgets import QCheckBox, QComboBox, QWidget
    from sessionprepgui.prefs.config_pages import load_section_widgets

    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        pt_widgets = dlg._cfg_widgets["daw_processors.protools"]
        by_key = dict(pt_widgets)
        type_cb = by_key["protools_group_type"]
        vca_cb = by_key["protools_link_template_vcas"]
        assert isinstance(type_cb, QComboBox) and isinstance(vca_cb, QCheckBox)

        ref_preset = deepcopy(cfg["config_presets"]["Default"])
        ref_preset["daw_processors"]["protools"]["protools_group_type"] = "Edit"
        load_section_widgets("daw_processors.protools", pt_widgets, ref_preset, reference_preset=ref_preset)

        assert not vca_cb.isEnabled()
        name_lbl = vca_cb._param_row_widgets[0]
        row_container = vca_cb._param_row_container
        assert "Edit-only" in vca_cb.toolTip()
        assert "Edit-only" in name_lbl.toolTip()
        assert "Edit-only" in row_container.toolTip()

        type_cb.setCurrentIndex(type_cb.findData("Mix/Edit"))
        assert vca_cb.isEnabled()
        assert "Edit-only" not in vca_cb.toolTip()
        assert "Preset:" in vca_cb.toolTip()

        # F1 / open_help_for_focused on a locked disabled row uses row_container as focus-restore caller
        pt_page = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        ).widget()
        locked_ed = pt_page._extra_help_widgets[1]
        assert not locked_ed.isEnabled()
        dlg._preset_help_ctrl.select_row("daw_processors.protools", locked_ed._param_spec, locked_ed)
        dlg._preset_help_ctrl.open_help_for_focused()
        assert isinstance(dlg._preset_help_ctrl._last_caller, QWidget)
        assert dlg._preset_help_ctrl._last_caller is locked_ed._param_row_container
    finally:
        dispose_window(dlg)


def test_all_daw_prefs_comboboxes_open_downwards_regardless_of_selected_index(qapp) -> None:
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QComboBox, QStackedWidget, QStyle, QStyleOptionComboBox, QTreeWidget
    from sessionprepgui.prefs.config_pages import build_config_pages
    from sessionprepgui.theme import apply_dark_theme

    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.dawproject")
    apply_dark_theme(dlg)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    screen = qapp.primaryScreen()
    avail = screen.availableGeometry() if screen is not None else None
    if avail is not None:
        dlg.resize(min(1200, avail.width()), min(560, max(360, avail.height() - 180)))
        dlg.move(avail.left(), avail.top())
    else:
        dlg.resize(1200, 560)
        dlg.move(0, 0)
    dlg.show()
    qapp.processEvents()
    try:
        for dp_id in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
            sec_key = f"daw_processors.{dp_id}"
            item = dlg._preset_items[sec_key]
            dlg._preset_tree.setCurrentItem(item)
            qapp.processEvents()
            scroll = dlg._preset_stack.widget(dlg._preset_page_index[id(item)])
            for key, widget in dlg._cfg_widgets[sec_key]:
                if not isinstance(widget, QComboBox):
                    continue
                scroll.ensureWidgetVisible(widget, 0, 120)
                qapp.processEvents()
                opt = QStyleOptionComboBox()
                widget.initStyleOption(opt)
                assert widget.style().styleHint(QStyle.StyleHint.SH_ComboBox_Popup, opt, widget) == 0, (
                    f"{dp_id}.{key} must use downward dropdown list mode (SH_ComboBox_Popup == 0)"
                )
                for idx in sorted({0, min(1, widget.count() - 1), widget.count() - 1}):
                    widget.setCurrentIndex(idx)
                    qapp.processEvents()
                    box_bottom = widget.mapToGlobal(QPoint(0, widget.height())).y()
                    widget.showPopup()
                    qapp.processEvents()
                    popup_top = widget.view().window().y()
                    widget.hidePopup()
                    qapp.processEvents()
                    assert box_bottom - 2 <= popup_top <= box_bottom + 2, (
                        f"{dp_id}.{key} (idx={idx}) not attached below box: popup_top={popup_top}, box_bottom={box_bottom}"
                    )

        # Inline stylesheet override on a QComboBox (e.g. uncached AAX warning) still drops downwards
        pt_trim = dict(dlg._cfg_widgets["daw_processors.protools"])["protools_trim_plugin"]
        assert isinstance(pt_trim, QComboBox)
        pt_trim.setStyleSheet("QComboBox { border: 1px solid #ffaa00; color: #ffaa00; }")
        opt = QStyleOptionComboBox()
        pt_trim.initStyleOption(opt)
        assert pt_trim.style().styleHint(QStyle.StyleHint.SH_ComboBox_Popup, opt, pt_trim) == 0

        # Width-capped QComboBox widens its downward popup to fit longer items and shrinks back when refilled
        capped = QComboBox(dlg)
        capped.setMaximumWidth(140)
        capped.setGeometry(20, 20, 140, 24)
        capped.addItems(["Short", "Cubase / Nuendo — Hybrid Mix Template"])
        capped.setCurrentIndex(1)
        capped.show()
        qapp.processEvents()
        capped.showPopup()
        qapp.processEvents()
        assert capped.view().window().width() > capped.width()
        assert capped.view().viewport().width() >= capped.view().sizeHintForColumn(0)
        capped.hidePopup()
        capped.clear()
        capped.addItems(["Short", "Tiny"])
        capped.showPopup()
        qapp.processEvents()
        assert capped.view().window().width() == capped.width()
        capped.hidePopup()
    finally:
        dispose_window(dlg)

    # Phase 2 Session Config (session_local=True) comboboxes also use SH_ComboBox_Popup == 0
    tree, stack = QTreeWidget(), QStackedWidget()
    apply_dark_theme(stack)
    widgets_dict: dict[str, Any] = {}
    try:
        build_config_pages(tree, cfg["config_presets"]["Default"], widgets_dict, lambda _i, pg, _k: stack.addWidget(pg), session_local=True)
        for _key, widget in widgets_dict["daw_processors.dawproject"]:
            if isinstance(widget, QComboBox):
                opt = QStyleOptionComboBox()
                widget.initStyleOption(opt)
                assert widget.style().styleHint(QStyle.StyleHint.SH_ComboBox_Popup, opt, widget) == 0
    finally:
        dispose_window(tree)
        dispose_window(stack)


def test_combobox_popup_geometry_expands_snaps_flips_and_clamps_multi_monitor():
    """List-mode QComboBox geometry expands to screen space, snaps rows on overflow, and flips above."""
    from PySide6.QtCore import QRect
    from sessionprepgui.theme import _ComboPopupMetrics, _compute_combobox_popup_rect

    avail = QRect(0, 0, 1920, 1040)
    # 14 items easily fit below -> full height, no scrollbar, no wasted scrollbar width
    rect, vscroll = _compute_combobox_popup_rect(_ComboPopupMetrics(
        anchor=QRect(40, 80, 260, 28),
        avail=avail,
        row_heights=(26,) * 14,
        total_count=14,
        widest_item_w=290,
        scrollbar_w=14,
        chrome_w=10,
        chrome_h=6,
    ))
    assert vscroll is False
    assert rect.height() == 14 * 26 + 6
    assert rect.width() == 290 + 10
    assert rect.top() == 80 + 28 - 1

    # 60 items overflow below -> snapped to whole rows, vscroll True, scrollbar_w added, respects 12 px margin
    rect_ov, vscroll_ov = _compute_combobox_popup_rect(_ComboPopupMetrics(
        anchor=QRect(40, 80, 260, 28),
        avail=avail,
        row_heights=(26,) * 40,
        total_count=60,
        widest_item_w=290,
        scrollbar_w=14,
        chrome_w=10,
        chrome_h=6,
    ))
    assert vscroll_ov is True
    assert (rect_ov.height() - 6) % 26 == 0
    assert rect_ov.height() > 10 * 26 + 6
    assert rect_ov.bottom() <= avail.bottom() - 12
    assert rect_ov.width() == 290 + 14 + 10

    # Near bottom of screen -> flips cleanly above when space_above > space_below
    rect_up, vscroll_up = _compute_combobox_popup_rect(_ComboPopupMetrics(
        anchor=QRect(40, 920, 260, 28),
        avail=avail,
        row_heights=(26,) * 14,
        total_count=14,
        widest_item_w=240,
        scrollbar_w=14,
        chrome_w=10,
        chrome_h=6,
    ))
    assert vscroll_up is False
    assert rect_up.height() == 14 * 26 + 6
    assert rect_up.bottom() == 920

    # Negative-X secondary monitor clamps right edge inside that monitor
    neg_avail = QRect(-1920, 0, 1920, 1080)
    rect_neg, _ = _compute_combobox_popup_rect(_ComboPopupMetrics(
        anchor=QRect(-120, 80, 100, 28),
        avail=neg_avail,
        row_heights=(26,) * 6,
        total_count=6,
        widest_item_w=320,
        scrollbar_w=14,
        chrome_w=10,
        chrome_h=6,
    ))
    assert rect_neg.left() >= neg_avail.left()
    assert rect_neg.right() <= neg_avail.right()


def test_combobox_popup_restores_vertical_scrollbar_and_expands_beyond_ten_items(qapp):
    """QComboBox popups expand past Qt's 10-row cap and show a vertical scrollbar on first open when overflowing."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QComboBox, QMainWindow, QToolBar
    from sessionprepgui.theme import apply_dark_theme

    win = QMainWindow()
    apply_dark_theme(win)
    tb = QToolBar()
    win.addToolBar(tb)
    cb14 = QComboBox()
    cb14.setMaximumWidth(260)
    for i in range(14):
        cb14.addItem(f"DAW {i + 1:02d} — mixing_template_v003")
    cb80 = QComboBox()
    cb80.setMaximumWidth(260)
    for i in range(80):
        cb80.addItem(f"Template #{i + 1:02d} — long_session_template_v003")
    cb80.setCurrentIndex(79)
    tb.addWidget(cb14)
    tb.addWidget(cb80)
    win.resize(700, 400)
    win.move(80, 60)
    win.show()
    qapp.processEvents()
    try:
        # 14 items expand beyond Qt's default 10-row cap on first open
        cb14.showPopup()
        qapp.processEvents()
        v14 = cb14.view()
        row_h = max(20, v14.sizeHintForRow(0))
        assert v14.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
        assert v14.window().height() > 10 * row_h
        cb14.hidePopup()
        qapp.processEvents()

        # Even if a view starts with ScrollBarAlwaysOff (pre-polish Qt6 Fusion quirk), first open restores scrollbar
        cb80.view().setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        cb80.showPopup()
        qapp.processEvents()
        v80 = cb80.view()
        sb80 = v80.verticalScrollBar()
        assert v80.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
        assert sb80.isVisible() is True
        assert sb80.maximum() > 0
        assert v80.window().height() > 10 * row_h
        last_rect = v80.visualRect(v80.model().index(79, 0))
        assert v80.viewport().rect().intersects(last_rect)
        cb80.hidePopup()
        qapp.processEvents()
    finally:
        dispose_window(win)
