"""GUI unit tests for grouped section cards, collapsible PTSL drawer, and live Filter settings."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel

from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.protools_prefs import PTSL_ONLY_PARAM_KEYS
from sessionprepgui.prefs.section_card import CollapsibleSectionCard
from sessionprepgui.settings import build_defaults
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_preferences_pages_render_grouped_section_cards_without_dev_metadata(qapp):
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="analysis")
    try:
        # Analysis page has 2 pure measurement/metering cards; Gain Staging holds the 3 staging cards
        analysis_scroll = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["analysis"])]
        )
        analysis_page = analysis_scroll.widget()
        assert list(analysis_page._section_cards.keys()) == [
            "Loudness & RMS Windowing",
            "Metering & Display",
        ]
        gs_scroll = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["gain_staging"])]
        )
        gs_page = gs_scroll.widget()
        assert list(gs_page._section_cards.keys()) == [
            "Pre-Fader Targets (To Inserts)",
            "Post-Fader Placement & Headroom",
            "Outlier Handling & Peak Relaxation",
        ]

        # Compact rows hide inline help text in Preferences (summary lives in hover tooltip & Help Dock)
        for _key, editor in dlg._cfg_widgets["analysis"]:
            sub = editor._param_row_widgets[1]
            assert isinstance(sub, QLabel)
            assert sub.text() == ""
            assert sub.isHidden()
            assert "Click ? or press F1" in editor.toolTip()
            assert "Type:" not in editor.toolTip()
            assert editor._param_help_button.focusPolicy() == Qt.FocusPolicy.TabFocus

        # Round header (?) toggle button is consistent across Global and Config Presets
        assert dlg._global_help_btn.text() == "?"
        assert dlg._preset_help_btn.text() == "?"
        assert dlg._global_help_btn.width() == dlg._global_help_btn.height() == 26
        assert dlg._preset_help_btn.width() == dlg._preset_help_btn.height() == 26
        assert dlg._global_help_btn.focusPolicy() == Qt.FocusPolicy.TabFocus

        # Global › General has its 4 semantic cards
        assert list(dlg._general_page.param_page._section_cards.keys()) == [
            "Folders & Output Paths",
            "Display & Scaling",
            "Waveform & Reports",
            "Reference Sum Export",
        ]
    finally:
        dispose_window(dlg)


def test_protools_ptsl_drawer_auto_collapses_in_offline_and_expands_in_hybrid(qapp, monkeypatch):
    from sessionpreplib.daw_processors import protools as _pt_mod

    # Default (PROTOOLS_PTSL_UI_ENABLED=False): Transfer Mode and PTSL Connection Settings are hidden
    cfg = build_defaults()
    dlg_default = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        pt_scroll_d = dlg_default._preset_stack.widget(
            dlg_default._preset_page_index[id(dlg_default._preset_items["daw_processors.protools"])]
        )
        pt_page_d = pt_scroll_d.widget()
        assert list(pt_page_d._section_cards.keys()) == [
            "General & Mix Templates",
            "Gain Staging & Bus Calibration",
            "Routing, Cleanup & Colors",
            "Strip Silence",
        ]
        assert pt_page_d._ptsl_section_card is None
        pt_fields_d = dict(dlg_default._cfg_widgets["daw_processors.protools"])
        assert "protools_transfer_backend" not in pt_fields_d
        assert all(k not in pt_fields_d for k in PTSL_ONLY_PARAM_KEYS)
    finally:
        dispose_window(dlg_default)

    # When PROTOOLS_PTSL_UI_ENABLED is re-enabled, Transfer Mode and collapsible PTSL drawer work cleanly
    monkeypatch.setattr(_pt_mod, "PROTOOLS_PTSL_UI_ENABLED", True)
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        pt_scroll = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        )
        pt_page = pt_scroll.widget()
        assert list(pt_page._section_cards.keys()) == [
            "General & Mix Templates",
            "Gain Staging & Bus Calibration",
            "Routing, Cleanup & Colors",
            "Strip Silence",
            "PTSL Connection Settings",
        ]

        ptsl_card = pt_page._ptsl_section_card
        assert isinstance(ptsl_card, CollapsibleSectionCard)
        # Default mode is offline_ptx -> PTSL card starts collapsed with muted badge
        assert not ptsl_card.is_expanded()
        assert ptsl_card.body.isHidden()
        assert "Inactive in Offline .ptx mode" in ptsl_card._badge_label.text()

        # User can still manually expand to inspect disabled PTSL values
        ptsl_card._toggle_btn.click()
        assert ptsl_card.is_expanded()
        assert not ptsl_card.body.isHidden()
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])
        assert all(not pt_fields[k].isEnabled() for k in PTSL_ONLY_PARAM_KEYS)

        # Switching to Live PTSL + .ptx Hybrid auto-expands and enables all 7 controls
        mode_combo = pt_fields["protools_transfer_backend"]
        assert isinstance(mode_combo, QComboBox)
        mode_combo.setCurrentIndex(mode_combo.findData("ptsl_hybrid"))
        assert ptsl_card.is_expanded()
        assert "Active in Live PTSL mode" in ptsl_card._badge_label.text()
        assert all(pt_fields[k].isEnabled() for k in PTSL_ONLY_PARAM_KEYS)

        # Switching back to Offline .ptx auto-collapses and disables all 7 controls
        mode_combo.setCurrentIndex(mode_combo.findData("offline_ptx"))
        assert not ptsl_card.is_expanded()
        assert all(not pt_fields[k].isEnabled() for k in PTSL_ONLY_PARAM_KEYS)
    finally:
        dispose_window(dlg)


def test_live_settings_filter_hides_non_matching_rows_cards_and_tree_items_and_clears(qapp, monkeypatch):
    from sessionpreplib.daw_processors import protools as _pt_mod

    monkeypatch.setattr(_pt_mod, "PROTOOLS_PTSL_UI_ENABLED", True)
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        pt_scroll = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        )
        pt_page = pt_scroll.widget()
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])
        ptsl_card = pt_page._ptsl_section_card
        assert not ptsl_card.is_expanded()

        # Filter for "31416" (or "port") -> matches protools_port, auto-expands PTSL card, hides unrelated cards & tree items!
        dlg._preset_filter_edit.setText("protools_port")
        assert not pt_fields["protools_port"]._param_row_container.isHidden()
        assert pt_fields["protools_trim_plugin"]._param_row_container.isHidden()
        assert not ptsl_card.isHidden()
        assert ptsl_card.is_expanded()
        assert pt_page._section_cards["Gain Staging & Bus Calibration"].isHidden()
        assert not dlg._preset_items["daw_processors.protools"].isHidden()
        assert dlg._preset_items["analysis"].isHidden()

        # Filter for a nonexistent query -> hides all cards and shows empty message on Pro Tools page
        dlg._preset_filter_edit.setText("zzznomatch999")
        assert all(c.isHidden() for c in pt_page._section_cards.values())
        pt_reg = dlg._preset_help_ctrl._pages["daw_processors.protools"]
        assert pt_reg.empty_label is not None and not pt_reg.empty_label.isHidden()

        # Clearing filter restores all rows, cards, tree items, AND PTSL card's pre-filter collapsed state!
        dlg._preset_filter_edit.clear()
        assert all(not c.isHidden() for c in pt_page._section_cards.values())
        assert not ptsl_card.is_expanded()
        assert not dlg._preset_items["analysis"].isHidden()
        assert not dlg._preset_items["daw_processors.protools"].isHidden()
        assert pt_reg.empty_label is not None and pt_reg.empty_label.isHidden()

        # Starting on Analysis and filtering for "protools_port" auto-selects visible Pro Tools item!
        dlg.select_preset_section("analysis")
        dlg._preset_filter_edit.setText("protools_port")
        assert dlg._preset_tree.currentItem() is dlg._preset_items["daw_processors.protools"]

        # CollapsibleSectionCard header toggles cleanly via Return key outside a dialog
        ptsl_card._toggle_btn.setFocus(Qt.FocusReason.TabFocusReason)
        before = ptsl_card.is_expanded()
        QTest.keyClick(ptsl_card._toggle_btn, Qt.Key.Key_Return)
        assert ptsl_card.is_expanded() is (not before)
    finally:
        dispose_window(dlg)


def test_help_buttons_sit_consistently_beside_labels_and_protools_templates_subtext_uses_full_width(qapp):
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        dlg.resize(1150, 700)
        dlg.show()
        qapp.processEvents()

        # Verify (?) placement beside label + right-aligned Reset across General, Pro Tools, and DAWproject
        pages_to_check = [
            ("general", dlg._general_page.param_widgets),
            ("protools", dlg._cfg_widgets["daw_processors.protools"]),
            ("dawproject", dlg._cfg_widgets["daw_processors.dawproject"]),
            ("analysis", dlg._cfg_widgets["analysis"]),
        ]
        # Expand Pro Tools PTSL card so all 7 PTSL rows (including protools_temp_dir PathPicker) have geometry
        pt_scroll = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        )
        pt_page = pt_scroll.widget()
        if pt_page._ptsl_section_card is not None:
            pt_page._ptsl_section_card.set_expanded(True)

        for name, widgets in pages_to_check:
            if name == "general":
                dlg._tabs.setCurrentIndex(dlg._global_tab_index)
            else:
                dlg._tabs.setCurrentIndex(dlg._preset_tab_index)
                sec_key = "analysis" if name == "analysis" else f"daw_processors.{name}"
                dlg.select_preset_section(sec_key)
            qapp.processEvents()
            qapp.processEvents()
            for key, editor in widgets:
                row = editor._param_row_container
                name_lbl, _sub, _reset = editor._param_row_widgets
                help_btn = editor._param_help_button
                lbl_right = name_lbl.mapTo(row, QPoint(name_lbl.width(), 0)).x()
                help_left = help_btn.mapTo(row, QPoint(0, 0)).x()
                editor_left = editor.mapTo(row, QPoint(0, 0)).x()
                assert 0 <= help_left - lbl_right <= 16, (
                    f"{name}.{key}: (?) not immediately after label ({lbl_right} vs {help_left})"
                )
                assert help_left < editor_left, (
                    f"{name}.{key}: (?) should precede editor ({help_left} vs {editor_left})"
                )

        # Open 340 px Help Dock on Pro Tools and verify ProToolsTemplatesWidget uses a compact
        # selectable header + (?) help button (no bulky inline paragraph) and opens Templates help!
        dlg.select_preset_section("daw_processors.protools")
        qapp.processEvents()
        tpl_widget = dlg._cfg_daw_custom_widgets["protools"]
        assert not any("Session Templates" in lbl.text() for lbl in tpl_widget.findChildren(QLabel))
        tpl_title = tpl_widget._param_row_widgets[0]
        tpl_row = tpl_widget._param_row_container
        tpl_help = tpl_widget._param_help_button
        tpl_lbl_right = tpl_title.mapTo(tpl_row, QPoint(tpl_title.width(), 0)).x()
        tpl_help_left = tpl_help.mapTo(tpl_row, QPoint(0, 0)).x()
        assert 0 <= tpl_help_left - tpl_lbl_right <= 16
        assert tpl_widget._table.minimumHeight() <= 96
        assert tpl_widget._table.maximumHeight() <= 160

        tpl_help.click()
        qapp.processEvents()
        assert dlg._preset_help_ctrl.dock.isVisible()
        assert dlg._preset_help_ctrl.dock.active_key == "protools_templates"
        tpl_help_text = dlg._preset_help_ctrl.dock.panel.browser.toPlainText()
        assert "Session Templates" in tpl_help_text
        assert "Applies in Phase 3" in tpl_help_text
    finally:
        dispose_window(dlg)


def test_global_filter_filters_colors_and_groups_tables_and_color_grid_hides_narrow_text(qapp):
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg)
    try:
        dlg.resize(1150, 700)
        dlg.show()
        qapp.processEvents()

        # Global › Colors: filtering hides non-matching rows without altering saved palette
        dlg._global_tree.setCurrentItem(dlg._global_items["colors"])
        qapp.processEvents()
        total_colors = dlg._colors_page._table.rowCount()
        assert total_colors > 10
        saved_before = dlg._colors_page.current_values()

        dlg._global_filter_edit.setText("Blue")
        qapp.processEvents()
        visible_colors = [
            r for r in range(total_colors) if not dlg._colors_page._table.isRowHidden(r)
        ]
        assert 0 < len(visible_colors) < total_colors
        assert not dlg._global_items["colors"].isHidden()
        assert dlg._colors_page.current_values() == saved_before

        # Narrow ColorGridPanel cells (with 340 px Help Dock open) hide clipped text but keep tooltips
        dlg._global_filter_edit.clear()
        dlg._global_help_btn.click()
        qapp.processEvents()
        qapp.processEvents()
        first_cell = dlg._colors_page._grid_preview._layout.itemAt(0).widget()
        assert first_cell.width() < 44
        assert first_cell.text() == ""
        assert first_cell.toolTip() == first_cell.color_name

        # Global › Groups: filtering hides non-matching group rows without altering saved groups
        dlg._global_tree.setCurrentItem(dlg._global_items["groups"])
        qapp.processEvents()
        grp_table = dlg._groups_page._groups_widget.table
        total_groups = grp_table.rowCount()
        assert total_groups > 2
        groups_before = dlg._groups_page.current_values()

        dlg._global_filter_edit.setText("Kick")
        qapp.processEvents()
        visible_groups = [r for r in range(total_groups) if not grp_table.isRowHidden(r)]
        assert 0 < len(visible_groups) < total_groups
        assert not dlg._global_items["groups"].isHidden()
        assert dlg._groups_page.current_values() == groups_before

        dlg._global_filter_edit.clear()
        qapp.processEvents()
        assert all(not grp_table.isRowHidden(r) for r in range(total_groups))
    finally:
        dispose_window(dlg)
