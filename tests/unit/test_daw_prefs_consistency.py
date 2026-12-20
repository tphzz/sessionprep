"""Unit tests for cross-DAW Preferences top-section & Mix Templates table consistency."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import platform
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


def test_all_six_daw_prefs_share_identical_top_section_and_regular_headers(qapp):
    assert PROTOOLS_PTSL_UI_ENABLED is False
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        expected_ids = ["protools", "dawproject", "reaper", "logic", "studiopro", "cubase"]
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
            assert getattr(page, "_extra_help_widgets", []) == [tpl_widget]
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
    monkeypatch.setattr(platform, "system", lambda: "Windows")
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
