"""GUI unit tests for Pro Tools AAX-gated Gain Insert preferences and DAWproject Slot 1 Trim coupling."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QStackedWidget, QTreeWidget

from sessionpreplib.config import classify_structured_config_change
from sessionpreplib.ptx import AaxTrimAvailability
from sessionprepgui.prefs import protools_prefs
from sessionprepgui.prefs.config_pages import (
    build_config_pages,
    load_config_widgets,
    read_config_widgets,
)
from sessionprepgui.settings import build_defaults
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _dispose(*widgets: Any) -> None:
    for w in widgets:
        if w is not None:
            dispose_window(w)
    QApplication.processEvents()


def test_protools_gain_insert_aax_gating_saved_preservation_and_live_recovery(qapp, monkeypatch):
    avail = AaxTrimAvailability(
        cache_available=True,
        available_plugins=frozenset({"trim", "trackcontrol"}),
        variants_by_plugin={},
    )
    monkeypatch.setattr(protools_prefs, "probe_supported_trim_plugins", lambda **_k: avail)

    cfg = build_defaults()
    preset = cfg["config_presets"]["Default"]
    # Simulate opening a preset saved on another machine with uncached Protility
    preset["daw_processors"]["protools"]["protools_trim_plugin"] = "protility"

    tree, stack = QTreeWidget(), QStackedWidget()
    widgets_dict: dict[str, Any] = {}
    try:
        daw_widgets = build_config_pages(tree, preset, widgets_dict, lambda _i, w, _k: stack.addWidget(w))
        pt_fields = dict(widgets_dict["daw_processors.protools"])
        combo = pt_fields["protools_trim_plugin"]
        assert isinstance(combo, QComboBox)
        model = combo.model()
        assert isinstance(model, QStandardItemModel)

        # Auto, Avid Trim, and cached TrackControl stay enabled; uncached Protility is disabled with suffix
        for pid, expect_enabled, expect_suffix in (
            ("auto", True, False),
            ("trim", True, False),
            ("trackcontrol", True, False),
            ("protility", False, True),
        ):
            idx = combo.findData(pid)
            assert idx >= 0
            item = model.item(idx)
            assert bool(item.flags() & Qt.ItemFlag.ItemIsEnabled) is expect_enabled
            assert ("(not installed)" in combo.itemText(idx)) is expect_suffix

        # Saved uncached choice is preserved verbatim with amber styling and visible inline banner
        assert combo.currentData() == "protility"
        assert "(not installed)" in combo.currentText()
        banner = combo._trim_warning_banner
        assert not banner.isHidden()
        assert "#ffaa00" in combo.styleSheet().lower()
        assert "#4499ff" in combo.styleSheet().lower()
        assert read_config_widgets(widgets_dict, daw_widgets)["daw_processors"]["protools"]["protools_trim_plugin"] == "protility"

        # Live recovery: switching to an installed plugin immediately clears amber style and hides banner
        combo.setCurrentIndex(combo.findData("trackcontrol"))
        assert banner.isHidden()
        assert combo.styleSheet() == ""
        assert read_config_widgets(widgets_dict, daw_widgets)["daw_processors"]["protools"]["protools_trim_plugin"] == "trackcontrol"

        # Reloading the uncached preset restores the warning; clicking Reset reverts to built-in Auto
        load_config_widgets(widgets_dict, preset, daw_widgets)
        assert combo.currentData() == "protility"
        assert not banner.isHidden()
        reset_btn = combo._param_row_widgets[2]
        reset_btn.click()
        assert combo.currentData() == "auto"
        assert banner.isHidden()
    finally:
        _dispose(tree, stack)


def test_protools_gain_insert_linux_missing_cache_fallback(qapp, monkeypatch):
    avail_no_cache = AaxTrimAvailability(
        cache_available=False,
        available_plugins=frozenset({"trim", "trackcontrol", "protility"}),
        variants_by_plugin={},
    )
    monkeypatch.setattr(protools_prefs, "probe_supported_trim_plugins", lambda **_k: avail_no_cache)

    cfg = build_defaults()
    preset = cfg["config_presets"]["Default"]
    preset["daw_processors"]["protools"]["protools_trim_plugin"] = "protility"

    tree, stack = QTreeWidget(), QStackedWidget()
    widgets_dict: dict[str, Any] = {}
    try:
        daw_widgets = build_config_pages(tree, preset, widgets_dict, lambda _i, w, _k: stack.addWidget(w))
        combo = dict(widgets_dict["daw_processors.protools"])["protools_trim_plugin"]
        assert isinstance(combo, QComboBox)
        model = combo.model()
        assert isinstance(model, QStandardItemModel)

        for idx in range(combo.count()):
            assert bool(model.item(idx).flags() & Qt.ItemFlag.ItemIsEnabled) is True
            assert "(not installed)" not in combo.itemText(idx)

        assert combo._trim_warning_banner.isHidden()
        assert combo.styleSheet() == ""
        assert "Local Pro Tools AAX plugin cache not found" in combo.toolTip()

        # Refreshing reference preset tooltips via load_config_widgets preserves the no-cache tooltip note
        load_config_widgets(widgets_dict, preset, daw_widgets, reference_preset=preset)
        assert "Local Pro Tools AAX plugin cache not found" in combo.toolTip()
    finally:
        _dispose(tree, stack)


def test_dawproject_gain_insert_or_checkbox_coupling_and_config_impact(qapp, monkeypatch):
    monkeypatch.setattr(
        protools_prefs,
        "probe_supported_trim_plugins",
        lambda **_k: AaxTrimAvailability(False, frozenset({"trim", "trackcontrol", "protility"}), {}),
    )
    cfg = build_defaults()
    preset = cfg["config_presets"]["Default"]
    tree, stack = QTreeWidget(), QStackedWidget()
    widgets_dict: dict[str, Any] = {}
    try:
        daw_widgets = build_config_pages(tree, preset, widgets_dict, lambda _i, w, _k: stack.addWidget(w))
        dp_fields = dict(widgets_dict["daw_processors.dawproject"])
        assert "dawproject_insert_track_trim" not in dp_fields
        method_combo = dp_fields["dawproject_track_gain_method"]
        bus_cb = dp_fields["dawproject_stage_bus_faders"]
        apply_cb = dp_fields["dawproject_apply_trim_gain"]
        trim_combo = dp_fields["dawproject_trim_plugin"]
        assert isinstance(method_combo, QComboBox) and isinstance(bus_cb, QCheckBox)
        assert isinstance(apply_cb, QCheckBox) and isinstance(trim_combo, QComboBox)

        # Default (method="trim", bus=True) -> enabled
        assert trim_combo.isEnabled() and apply_cb.isEnabled()
        assert all(c.isEnabled() for c in trim_combo._param_row_widgets)

        # Clip Gain + bus staging off -> trim controls disabled together
        method_combo.setCurrentIndex(method_combo.findData("clip_gain"))
        bus_cb.setChecked(False)
        assert not trim_combo.isEnabled() and not apply_cb.isEnabled()
        assert all(not c.isEnabled() for c in trim_combo._param_row_widgets)

        # Re-enabling bus staging re-enables trim controls (used for bus Slot 1 auto-insertion)
        bus_cb.setChecked(True)
        assert trim_combo.isEnabled() and apply_cb.isEnabled()
        assert all(c.isEnabled() for c in trim_combo._param_row_widgets)

        # Trim method active -> enabled; switching choice reads back cleanly
        method_combo.setCurrentIndex(method_combo.findData("trim"))
        trim_combo.setCurrentIndex(trim_combo.findData("protility"))
        out = read_config_widgets(widgets_dict, daw_widgets)
        assert out["daw_processors"]["dawproject"]["dawproject_trim_plugin"] == "protility"

        # Loading a preset with Clip Gain + bus staging off disables the trim controls automatically
        off_preset = deepcopy(preset)
        off_preset["daw_processors"]["dawproject"]["dawproject_track_gain_method"] = "clip_gain"
        off_preset["daw_processors"]["dawproject"]["dawproject_stage_bus_faders"] = False
        load_config_widgets(widgets_dict, off_preset, daw_widgets)
        assert not trim_combo.isEnabled() and not apply_cb.isEnabled()
    finally:
        _dispose(tree, stack)

    # Verify both trim plugin keys classify as DAW-only changes (no reanalysis needed)
    p_a = build_defaults()["config_presets"]["Default"]
    p_b = deepcopy(p_a)
    p_b["daw_processors"]["protools"]["protools_trim_plugin"] = "trim"
    p_b["daw_processors"]["dawproject"]["dawproject_trim_plugin"] = "trackcontrol"
    impact = classify_structured_config_change(p_a, p_b)
    assert impact.daw_only is True
    assert "daw_processors.protools.protools_trim_plugin" in impact.daw_keys
    assert "daw_processors.dawproject.dawproject_trim_plugin" in impact.daw_keys
