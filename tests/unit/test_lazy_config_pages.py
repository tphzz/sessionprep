"""Regression tests for lazy Config Presets & Phase 2 Session Config pages and AAX probe caching."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox
import pytest

from ptxlib import AaxTrimAvailability
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionprepgui.prefs import protools_prefs
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.settings import build_defaults


@pytest.fixture
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


def _dispose(widget: Any, qapp: QApplication) -> None:
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_preferences_dialog_defers_config_pages_and_preserves_unbuilt_sections_on_save(
    qapp: QApplication,
) -> None:
    cfg = build_defaults()
    # Customize an unvisited detector and DAW section on two presets to verify verbatim survival
    cfg["config_presets"]["Default"]["detectors"]["dc_offset"]["dc_offset_warn_db"] = -38.0
    cfg["config_presets"]["Default"]["daw_processors"]["cubase"]["cubase_templates"] = [
        {"name": "MixA", "template_path": "C:/tpl/mix_a.cpr", "fader_ceiling_db": 6.0}
    ]
    alt = copy.deepcopy(cfg["config_presets"]["Default"])
    alt["detectors"]["dc_offset"]["dc_offset_warn_db"] = -42.0
    cfg["config_presets"]["Alt"] = alt

    dlg = PreferencesDialog(cfg)
    try:
        # Opening Preferences (Global -> General) builds ZERO Config Preset pages
        assert dlg._preset_book.built_section_count == 0
        assert not dlg._save_btn.property("unsavedMarker")

        # Edit ONLY Global -> General and save without ever visiting Config Presets
        general_fields = dict(dlg._general_page.param_widgets)
        general_fields["phase1_output_folder"].setText("custom_layout_out")
        dlg._on_save()
        assert dlg.saved is True
        res = dlg.result_config()
        assert res["app"]["phase1_output_folder"] == "custom_layout_out"
        assert res["config_presets"]["Default"]["detectors"]["dc_offset"]["dc_offset_warn_db"] == -38.0
        assert res["config_presets"]["Default"]["daw_processors"]["cubase"]["cubase_templates"][0]["name"] == "MixA"
        assert res["config_presets"]["Alt"]["detectors"]["dc_offset"]["dc_offset_warn_db"] == -42.0
        assert dlg._preset_book.built_section_count == 0
    finally:
        _dispose(dlg, qapp)


def test_preferences_lazy_navigation_dirty_calibration_and_preset_switching(
    qapp: QApplication,
) -> None:
    cfg = build_defaults()
    alt = copy.deepcopy(cfg["config_presets"]["Default"])
    # Deliberately omit a key from raw Alt preset so widget default normalization is exercised
    alt["daw_processors"]["cubase"].pop("cubase_remove_empty_folders", None)
    cfg["config_presets"]["Alt"] = alt

    dlg = PreferencesDialog(cfg, initial_preset_section="daw_processors.cubase")
    try:
        # Direct jump materializes ONLY the requested single section (not Analysis or sibling DAWs)
        assert dlg._preset_book.built_section_count == 1
        assert dlg._preset_book.is_section_built("daw_processors.cubase")
        assert not dlg._preset_book.is_section_built("analysis")
        assert dlg._config_tree_dirty_keys() == set()

        # Visiting an untouched page lazily never creates false dirty indicators
        assert dlg.select_preset_section("detectors.dc_offset") is True
        assert dlg._preset_book.built_section_count == 2
        assert dlg._config_tree_dirty_keys() == set()

        # Switching to Alt calibrates the built Cubase section cleanly without false dirty markers
        dlg._cfg_panel._combo.setCurrentText("Alt")
        qapp.processEvents()
        assert dlg._config_tree_dirty_keys() == set()

        # Editing a field on a lazily built page immediately marks section + parent dirty
        dc_fields = dict(dlg._cfg_widgets["detectors.dc_offset"])
        spin = dc_fields["dc_offset_warn_db"]
        assert isinstance(spin, QDoubleSpinBox)
        orig_val = spin.value()
        spin.setValue(orig_val - 2.0)
        qapp.processEvents()
        dirty = dlg._config_tree_dirty_keys()
        assert "detectors.dc_offset" in dirty and "_presentation" in dirty

        # Reverting clears dirty markers
        spin.setValue(orig_val)
        qapp.processEvents()
        assert dlg._config_tree_dirty_keys() == set()
    finally:
        _dispose(dlg, qapp)


def test_preferences_and_session_config_filter_materializes_and_mainwindow_starts_lazy(
    qapp: QApplication,
) -> None:
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg)
    try:
        assert dlg._preset_book.built_section_count == 0
        # Live filter materializes remaining pages once and locates deep DAW trim controls
        matches = dlg._preset_help_ctrl.apply_filter("trim")
        assert matches > 0
        assert dlg._preset_book.built_section_count >= 20
    finally:
        _dispose(dlg, qapp)

    win = SessionPrepWindow()
    try:
        # MainWindow startup builds ZERO Phase 2 Config pages
        assert win.config_controller._session_book.built_section_count == 0
        # Jumping straight to Cubase builds only that 1 section
        assert win.config_controller.select_daw_processor_page("Cubase / Nuendo") is True
        assert win.config_controller._session_book.built_section_count == 1
        assert win.config_controller._session_book.is_section_built("daw_processors.cubase")
        cb_fields = dict(win.config_controller.session_widgets["daw_processors.cubase"])
        cb_enabled = cb_fields.get("cubase_enabled")
        assert isinstance(cb_enabled, QCheckBox)
    finally:
        win.daw_controller.dispose()
        _dispose(win, qapp)


def test_aax_probe_cache_reuses_result_and_invalidates_on_directory_mtime_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "AAXPlugInCache"
    plugin_dir = tmp_path / "Plug-Ins"
    cache_dir.mkdir()
    plugin_dir.mkdir()

    calls = 0
    fake_avail = AaxTrimAvailability(
        cache_available=True, available_plugins=frozenset({"trim"}), variants_by_plugin={}
    )

    def fake_probe() -> AaxTrimAvailability:
        nonlocal calls
        calls += 1
        return fake_avail

    protools_prefs.clear_aax_probe_cache()
    monkeypatch.setattr(protools_prefs, "default_aax_cache_dirs", lambda: (cache_dir,))
    monkeypatch.setattr(protools_prefs, "default_aax_plugin_dirs", lambda: (plugin_dir,))
    monkeypatch.setattr(protools_prefs, "probe_supported_trim_plugins", fake_probe)
    monkeypatch.setattr(protools_prefs, "_DEFAULT_PROBE_TRIM_PLUGINS", fake_probe)

    try:
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert calls == 1

        # Bumping directory mtime invalidates cache and re-probes
        st = os.stat(cache_dir)
        os.utime(cache_dir, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert calls == 2

        # In-place .plugincache.txt edit invalidates cache even if parent dir mtime is restored
        cache_file = cache_dir / "trackcontrol_protools.plugincache.txt"
        cache_file.write_text("v1", encoding="utf-8")
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert calls == 3
        parent_st = os.stat(cache_dir)
        cache_file.write_text("v2-updated", encoding="utf-8")
        os.utime(cache_dir, ns=(parent_st.st_atime_ns, parent_st.st_mtime_ns))
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert calls == 4

        # Adding a .aaxplugin inside a nested vendor subfolder invalidates cache even when root mtime is restored
        vendor = plugin_dir / "DMGAudio"
        vendor.mkdir()
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert calls == 5
        root_st = os.stat(plugin_dir)
        (vendor / "TrackControl.aaxplugin").mkdir()
        os.utime(plugin_dir, ns=(root_st.st_atime_ns, root_st.st_mtime_ns))
        assert protools_prefs._probe_supported_trim_plugins_cached() is fake_avail
        assert calls == 6
    finally:
        protools_prefs.clear_aax_probe_cache()


def test_lazy_maps_keys_view_and_stacked_current_widget_contract(qapp: QApplication) -> None:
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg)
    try:
        # keys() returns a set-like KeysView without eagerly materializing sections
        assert dlg._preset_book.built_section_count == 0
        assert ({"analysis", "daw_processors.cubase"} & dlg._cfg_widgets.keys()) == {
            "analysis",
            "daw_processors.cubase",
        }
        assert "cubase" in dlg._cfg_daw_custom_widgets.keys()
        assert dlg._preset_book.built_section_count == 0

        # LazyStackedWidget.currentWidget() materializes the active slot before showEvent
        active_widget = dlg._preset_stack.currentWidget()
        assert active_widget is not None
        assert dlg._preset_book.built_section_count == 1

        # dict(daw_custom_widgets) uses keys() and returns all registered DAW custom editors
        materialized = dict(dlg._cfg_daw_custom_widgets)
        assert "cubase" in materialized
        assert "protools" in materialized
        assert len(materialized) == len(dlg._cfg_daw_custom_widgets)
        assert set(dlg._cfg_widgets.built_keys()) >= {"analysis", "daw_processors.cubase", "daw_processors.protools"}
        assert len(dlg._cfg_widgets.built_items()) == len(dlg._cfg_widgets.built_values())
        assert len(dlg._cfg_daw_custom_widgets.built_items()) == len(materialized)
        assert len(dlg._cfg_daw_custom_widgets.built_values()) == len(materialized)
    finally:
        _dispose(dlg, qapp)


def test_no_zero_arg_super_inside_comprehensions_or_generators() -> None:
    """Nuitka 4.0 on Python 3.13 fails optimizing zero-arg super() inside comprehension scopes."""
    import ast

    root = Path(__file__).resolve().parents[2]
    offenders: list[str] = []
    for pkg in ("sessionpreplib", "sessionprepgui"):
        for py_file in (root / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    continue
                for child in ast.walk(node):
                    if (
                        isinstance(child, ast.Call)
                        and isinstance(child.func, ast.Name)
                        and child.func.id == "super"
                        and not child.args
                    ):
                        offenders.append(f"{py_file.relative_to(root)}:{child.lineno}")
    assert offenders == []
