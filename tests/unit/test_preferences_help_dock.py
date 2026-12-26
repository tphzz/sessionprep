"""GUI unit tests for Preferences & Session Config Help Dock, F1/Esc, focus-follow, and <900 px Popover."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QPushButton, QSpinBox

from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.help_controller import NARROW_POPOVER_BREAKPOINT
from sessionprepgui.settings import build_defaults
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp(_font_app):
    return _font_app


def _settle(qapp) -> None:
    qapp.processEvents()
    qapp.processEvents()


def test_preferences_help_dock_open_options_numeric_focus_follow_and_esc(qapp):
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        dlg.resize(1280, 760)
        dlg.show()
        _settle(qapp)

        ctrl = dlg._preset_help_ctrl
        assert not ctrl.dock.isVisible()
        assert not ctrl.popover.isVisible()
        assert not dlg._preset_help_btn.isChecked()

        # Toggle ? Help -> opens Page Overview in 340 px Right Help Dock
        dlg._preset_help_btn.click()
        _settle(qapp)
        assert ctrl.dock.isVisible()
        assert not ctrl.popover.isVisible()
        assert dlg._preset_help_btn.isChecked()
        assert ctrl.dock.panel.title_label.text() == "Pro Tools"
        assert "Sections on this page" in ctrl.dock.panel.browser.toPlainText()

        # Clicking a row selects it; pressing F1 opens Help directly for the selected row!
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])
        trim_combo = pt_fields["protools_trim_plugin"]
        thr_ctrl = pt_fields["protools_strip_threshold_db"]
        assert isinstance(trim_combo, QComboBox) and hasattr(thr_ctrl, "spin")
        assert isinstance(thr_ctrl.spin, QDoubleSpinBox)

        # Clicking (?) does NOT leave keyboard focus stuck on (?) (TabFocus only)
        help_btn = trim_combo._param_help_button
        assert isinstance(help_btn, QPushButton)
        assert help_btn.focusPolicy() == Qt.FocusPolicy.TabFocus
        help_btn.click()
        _settle(qapp)

        assert trim_combo._param_row_container.property("selectedRow") is True
        assert ctrl.dock.active_key == "protools_trim_plugin"
        html = ctrl.dock.panel.browser.toHtml()
        text = ctrl.dock.panel.browser.toPlainText()
        assert "Applies in Phase 3" in text
        assert "Auto (Template / Avid Trim)" in text
        assert "(Active)" in text
        assert "protools_trim_plugin" in text

        # Changing combo choice live-updates the (Active) highlight in Help Dock
        trim_combo.setCurrentIndex(trim_combo.findData("trackcontrol"))
        _settle(qapp)
        assert "TrackControl" in ctrl.dock.panel.browser.toPlainText()
        assert "protools_trim_plugin" in html

        # Clicking another row (row-based selection) moves selection and switches Help Dock live!
        QTest.mouseClick(thr_ctrl._param_row_container, Qt.MouseButton.LeftButton)
        _settle(qapp)
        assert thr_ctrl._param_row_container.property("selectedRow") is True
        assert trim_combo._param_row_container.property("selectedRow") is False
        assert ctrl.dock.active_key == "protools_strip_threshold_db"
        thr_text = ctrl.dock.panel.browser.toPlainText()
        assert "Lower" in thr_text and "Higher" in thr_text
        assert "Effect of value" in thr_text

        # Up/Down arrow keys on the selected row container step rows and live-update Help Dock!
        QTest.keyClick(thr_ctrl._param_row_container, Qt.Key.Key_Up)
        _settle(qapp)
        assert ctrl.dock.active_key != "protools_strip_threshold_db"
        QTest.keyClick(dlg.focusWidget() or thr_ctrl._param_row_container, Qt.Key.Key_Down)
        _settle(qapp)
        assert ctrl.dock.active_key == "protools_strip_threshold_db"

        # Second click on the same row's (?) button toggles Help Dock closed cleanly!
        thr_ctrl._param_help_button.click()
        _settle(qapp)
        assert not ctrl.dock.isVisible()
        assert not dlg._preset_help_btn.isChecked()
        thr_ctrl._param_help_button.click()
        _settle(qapp)
        assert ctrl.dock.isVisible()
        assert ctrl.dock.active_key == "protools_strip_threshold_db"

        # Pressing Esc closes ONLY the Help Dock — NOT PreferencesDialog!
        QTest.keyClick(thr_ctrl.spin, Qt.Key.Key_Escape)
        _settle(qapp)
        assert dlg.isVisible()
        assert not ctrl.dock.isVisible()
        assert not dlg._preset_help_btn.isChecked()
        assert not help_btn.hasFocus()

        # F1 with thr_ctrl's row selected (even without editor focus) opens Help directly for thr_ctrl!
        dlg._preset_tree.setFocus(Qt.FocusReason.TabFocusReason)
        _settle(qapp)
        QTest.keyClick(dlg._preset_tree, Qt.Key.Key_F1)
        _settle(qapp)
        assert ctrl.dock.isVisible()
        assert ctrl.dock.active_key == "protools_strip_threshold_db"

        # Narrowing the host below 900 px automatically hides the open Dock so form isn't crushed
        dlg.resize(NARROW_POPOVER_BREAKPOINT - 100, 720)
        _settle(qapp)
        assert not ctrl.dock.isVisible()
        assert not dlg._preset_help_btn.isChecked()
    finally:
        dispose_window(dlg)


def test_disabled_control_keeps_row_help_button_enabled_and_global_help_works(qapp, monkeypatch):
    from sessionpreplib.daw_processors import protools as protools_mod

    monkeypatch.setattr(protools_mod, "PROTOOLS_PTSL_UI_ENABLED", True)
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
    try:
        dlg.resize(1200, 720)
        dlg.show()
        _settle(qapp)

        # In default offline_ptx mode, both protools_port AND protools_temp_dir (PathPicker)
        # are disabled, yet BOTH keep their ? help buttons enabled!
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])
        port = pt_fields["protools_port"]
        temp_dir = pt_fields["protools_temp_dir"]
        assert isinstance(port, QSpinBox)
        assert not port.isEnabled() and port._param_help_button.isEnabled()
        assert not temp_dir.isEnabled() and temp_dir._param_help_button.isEnabled()

        port._param_help_button.click()
        _settle(qapp)
        assert dlg._preset_help_ctrl.dock.isVisible()
        assert dlg._preset_help_ctrl.dock.active_key == "protools_port"
        assert "31416" in dlg._preset_help_ctrl.dock.panel.browser.toPlainText()

        # Global › General tab has its own Help Dock, and switching to Colors updates it cleanly
        dlg._tabs.setCurrentIndex(dlg._global_tab_index)
        _settle(qapp)
        gen_fields = dict(dlg._general_page.param_widgets)
        scale_widget = gen_fields["scale_factor"]
        scale_widget._param_help_button.click()
        _settle(qapp)
        assert dlg._global_help_ctrl.dock.isVisible()
        assert dlg._global_help_ctrl.dock.active_key == "scale_factor"
        assert "Requires restart" in dlg._global_help_ctrl.dock.panel.browser.toPlainText()

        dlg._global_tree.setCurrentItem(dlg._global_items["colors"])
        _settle(qapp)
        assert dlg._global_help_ctrl.dock.panel.title_label.text() == "Colors"
        assert dlg._global_help_ctrl.dock.active_key is None
    finally:
        dispose_window(dlg)


def test_narrow_pane_switches_automatically_to_floating_popover(qapp):
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="analysis")
    try:
        # Narrow width (< 900 px) -> clicking ? opens floating ParamHelpPopover, NOT Right Help Dock
        dlg.resize(NARROW_POPOVER_BREAKPOINT - 120, 680)
        dlg.show()
        _settle(qapp)

        ctrl = dlg._preset_help_ctrl
        window_spin = dict(dlg._cfg_widgets["analysis"])["window"]
        window_spin._param_help_button.click()
        _settle(qapp)

        assert ctrl.popover.isVisible()
        assert not ctrl.dock.isVisible()
        assert ctrl.popover.active_key == "window"
        assert "Re-runs Phase 2" in ctrl.popover.panel.browser.toPlainText()

        ctrl.popover.close()
        _settle(qapp)
        assert not ctrl.popover.isVisible()

        # Widening >= 900 px switches back to Right Help Dock
        dlg.resize(NARROW_POPOVER_BREAKPOINT + 260, 680)
        _settle(qapp)
        window_spin._param_help_button.click()
        _settle(qapp)
        assert ctrl.dock.isVisible()
        assert not ctrl.popover.isVisible()
    finally:
        dispose_window(dlg)


def test_phase2_session_config_help_shows_preset_reference_and_narrow_popover(qapp):
    from sessionprepgui.analysis.config_controller import SessionConfigController
    from sessionprepgui.state import WorkspaceState

    class _DummyShell:
        def dialog_parent(self) -> Any:
            return None

        def show_status(self, _msg: str) -> None:
            pass

        def is_phase_enabled(self, _phase: int) -> bool:
            return False

    cfg = build_defaults()
    custom = deepcopy(cfg["config_presets"]["Default"])
    custom["analysis"]["window"] = 600
    cfg["config_presets"]["Custom"] = custom
    state = WorkspaceState(None, config=cfg)
    state.active_config_preset_name = "Custom"

    ctrl = SessionConfigController(state, _DummyShell())  # type: ignore[arg-type]
    page = ctrl.page
    try:
        ctrl.init_session_config()
        page.resize(720, 640)  # Narrow Phase 2 right pane (< 900 px)
        page.show()
        _settle(qapp)

        win_widget = dict(ctrl.session_widgets["analysis"])["window"]
        win_widget._param_help_button.click()
        _settle(qapp)

        assert ctrl.help_controller.popover.isVisible()
        assert not ctrl.help_controller.dock.isVisible()
        pop_text = ctrl.help_controller.popover.panel.browser.toPlainText()
        assert "Preset: 600" in pop_text
        assert "Re-runs Phase 2" in pop_text
        ctrl.help_controller.close_help(restore_focus=False)

        # Phase 2 Config minimum width must remain <= 400 px so right pane can still shrink to 400 px
        assert page.minimumSizeHint().width() <= 400

        # Switching active preset while Help Dock is open updates Preset: reference live!
        page.resize(1020, 640)
        _settle(qapp)
        win_widget._param_help_button.click()
        _settle(qapp)
        assert "Preset: 600" in ctrl.help_controller.dock.panel.browser.toPlainText()
        state.active_config_preset_name = "Default"
        ctrl.load_session_widgets(state.active_preset())
        _settle(qapp)
        assert "Preset: 400" in ctrl.help_controller.dock.panel.browser.toPlainText()
    finally:
        dispose_window(page)


def test_help_dock_wraps_long_default_pills_without_horizontal_overflow(qapp):
    from sessionpreplib.config import ANALYSIS_PARAMS, PRESENTATION_PARAMS, REPAIR_PARAMS
    from sessionpreplib.daw_processors import default_daw_processors
    from sessionpreplib.detectors import default_detectors
    from sessionpreplib.processors import default_processors
    from sessionprepgui.prefs.ardour_prefs import _ARDOUR_TEMPLATES_SPEC, _ARDOUR_TRIM_LOCKED_SPEC
    from sessionprepgui.prefs.config_pages import _DAWPROJECT_TEMPLATES_SPEC
    from sessionprepgui.prefs.cubase_prefs import _CUBASE_TEMPLATES_SPEC, _CUBASE_TRIM_LOCKED_SPEC
    from sessionprepgui.prefs.logic_prefs import _LOGIC_TEMPLATES_SPEC, _LOGIC_TRIM_LOCKED_SPEC
    from sessionprepgui.prefs.page_general import _APP_PARAMS
    from sessionprepgui.prefs.protools_prefs import (
        _PROTOOLS_TEMPLATES_SPEC,
        _PROTOOLS_TRACK_GAIN_LOCKED_SPEC,
    )
    from sessionprepgui.prefs.reaper_prefs import _REAPER_TEMPLATES_SPEC
    from sessionprepgui.prefs.studiopro_prefs import _STUDIOPRO_TEMPLATES_SPEC

    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="analysis")
    try:
        dlg.resize(1280, 760)
        dlg.show()
        _settle(qapp)

        analysis_fields = dict(dlg._cfg_widgets["analysis"])
        rebalance_combo = analysis_fields["fader_rebalance_mode"]
        rebalance_combo._param_help_button.click()
        _settle(qapp)

        dock = dlg._preset_help_ctrl.dock
        assert dock.isVisible()
        assert dock.active_key == "fader_rebalance_mode"
        plain = dock.panel.browser.toPlainText()
        assert "Applies in Phase 3" in plain
        assert "Default: P95" in plain
        assert "Outliers)" in plain
        assert dock.panel.browser.horizontalScrollBar().maximum() == 0

        all_specs = (
            list(ANALYSIS_PARAMS)
            + list(PRESENTATION_PARAMS)
            + list(REPAIR_PARAMS)
            + list(_APP_PARAMS)
            + [
                _PROTOOLS_TEMPLATES_SPEC,
                _PROTOOLS_TRACK_GAIN_LOCKED_SPEC,
                _DAWPROJECT_TEMPLATES_SPEC,
                _REAPER_TEMPLATES_SPEC,
                _LOGIC_TEMPLATES_SPEC,
                _LOGIC_TRIM_LOCKED_SPEC,
                _STUDIOPRO_TEMPLATES_SPEC,
                _CUBASE_TEMPLATES_SPEC,
                _CUBASE_TRIM_LOCKED_SPEC,
                _ARDOUR_TEMPLATES_SPEC,
                _ARDOUR_TRIM_LOCKED_SPEC,
            ]
        )
        for det in default_detectors():
            all_specs.extend(det.config_params())
        for proc in default_processors():
            all_specs.extend(proc.config_params())
        for dp in default_daw_processors():
            all_specs.extend(dp.config_params())

        overflows: list[str] = []
        for spec in all_specs:
            dock.show_param(spec, current_value=spec.default)
            qapp.processEvents()
            hmax = dock.panel.browser.horizontalScrollBar().maximum()
            if hmax > 0:
                overflows.append(f"{spec.key}: horizontalScrollBar.maximum={hmax}")

        # Long Preset: path values and narrow 340x440 Popover must also wrap with zero overflow.
        dir_spec = next(s for s in all_specs if s.key == "protools_project_dir")
        long_path = "D:/Mix Sessions/2026/ClientName/LongProjectDestinationFolder"
        dock.show_param(dir_spec, current_value=long_path, ref_label="Preset", ref_value=long_path)
        qapp.processEvents()
        if (hmax := dock.panel.browser.horizontalScrollBar().maximum()) > 0:
            overflows.append(f"dock long preset path: horizontalScrollBar.maximum={hmax}")

        popover = dlg._preset_help_ctrl.popover
        rebal_spec = next(s for s in all_specs if s.key == "fader_rebalance_mode")
        popover.show_param_near(rebalance_combo, rebal_spec, current_value=rebal_spec.default, ref_label="Preset")
        _settle(qapp)
        if (hmax := popover.panel.browser.horizontalScrollBar().maximum()) > 0:
            overflows.append(f"popover fader_rebalance_mode: horizontalScrollBar.maximum={hmax}")
        popover.close()

        assert not overflows, "Help Dock / Popover horizontal overflow:\n" + "\n".join(overflows)
    finally:
        dispose_window(dlg)
