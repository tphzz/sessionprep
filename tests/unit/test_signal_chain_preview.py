"""Unit & GUI tests for live Pro Tools and DAWproject Signal Chain Preview strips."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QStackedWidget, QTreeWidget

from sessionprepgui.prefs.config_pages import build_config_pages, load_config_widgets
from sessionprepgui.prefs.signal_chain_preview import (
    SignalChainPreviewWidget,
    compute_dawproject_signal_chain,
    compute_protools_signal_chain,
)
from sessionprepgui.settings import build_defaults
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_compute_protools_signal_chain_across_modes_and_bus_staging():
    default = compute_protools_signal_chain(
        gain_mode="clip_gain",
        trim_plugin="auto",
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="preserve_mix",
    )
    assert ("Clip Gain (+g)", True) in default
    assert ("Track Fader (\u2212g)", True) in default
    assert ("Pan Law (-3.0 dB)", True) in default
    assert ("Bus Slot A (Auto)", True) in default

    unity = compute_protools_signal_chain(
        gain_mode="clip_gain",
        trim_plugin="trackcontrol",
        stage_bus_faders=False,
        pan_law_db=-4.5,
        gain_staging_mode="unity",
    )
    assert ("Clip Gain (+g)", True) in unity
    assert ("Track Fader (0 dB)", False) in unity
    assert ("Bus Slot A (TrackControl)", False) in unity
    assert ("Bus Fader (template)", False) in unity

    off_mode = compute_protools_signal_chain(
        gain_mode="clip_gain",
        trim_plugin="protility",
        stage_bus_faders=True,
        pan_law_db=-6.0,
        gain_staging_mode="off",
    )
    assert ("Clip Gain (off)", False) in off_mode
    assert ("Track Fader (0 dB)", False) in off_mode
    assert ("Bus Slot A (Protility)", False) in off_mode


def test_compute_dawproject_signal_chain_across_modes_and_checkboxes():
    default = compute_dawproject_signal_chain(
        gain_mode="trim",
        insert_track_trim=True,
        trim_plugin="auto",
        apply_trim_gain=False,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="preserve_mix",
    )
    assert ("Slot 1 Auto (0 dB)", True) in default
    assert ("Track Fader (0 dB)", False) in default
    assert ("Submix Bus (-3.0 dB, staged)", True) in default

    patched = compute_dawproject_signal_chain(
        gain_mode="trim",
        insert_track_trim=True,
        trim_plugin="protility",
        apply_trim_gain=True,
        stage_bus_faders=False,
        pan_law_db=-4.5,
        gain_staging_mode="preserve_mix",
    )
    assert ("Slot 1 Protility (+g)", True) in patched
    assert ("Track Fader (\u2212g)", True) in patched
    assert ("Submix Bus (template)", False) in patched

    off = compute_dawproject_signal_chain(
        gain_mode="trim",
        insert_track_trim=False,
        trim_plugin="trackcontrol",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="off",
    )
    assert ("Slot 1 Trim (off)", False) in off
    assert ("Track Fader (0 dB)", False) in off
    assert ("Submix Bus (0 dB)", False) in off

    clip_fader = compute_dawproject_signal_chain(
        gain_mode="clip_gain",
        insert_track_trim=False,
        trim_plugin="auto",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="preserve_mix",
    )
    assert clip_fader[:3] == [("Source WAV", True), ("Clip Gain (+g)", True), ("Slot 1 Trim (off)", False)]
    assert ("Track Fader (\u2212g)", True) in clip_fader

    clip_unity = compute_dawproject_signal_chain(
        gain_mode="clip_gain",
        insert_track_trim=False,
        trim_plugin="auto",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="unity",
    )
    assert clip_unity[:3] == [("Source WAV", True), ("Clip Gain (+g)", True), ("Slot 1 Trim (off)", False)]
    assert ("Track Fader (0 dB)", False) in clip_unity


def test_signal_chain_preview_escapes_html_in_unknown_plugin_labels(qapp):
    preview = SignalChainPreviewWidget()
    try:
        stages = compute_protools_signal_chain(
            gain_mode="clip_gain_and_fader",
            trim_plugin="<img src=x onerror=1>",
            stage_bus_faders=True,
            pan_law_db=-3.0,
        )
        preview.set_stages(stages)
        assert "&lt;img src=x onerror=1&gt;" in preview._flow_label.text()
        assert "<img" not in preview._flow_label.text()
    finally:
        dispose_window(preview)


def test_signal_chain_previews_update_live_in_protools_and_dawproject_pages(qapp):
    cfg = build_defaults()
    preset = cfg["config_presets"]["Default"]
    tree, stack = QTreeWidget(), QStackedWidget()
    widgets_dict: dict = {}
    pages: dict = {}

    def _reg(_item, page, key):
        stack.addWidget(page)
        if key:
            pages[key] = page

    try:
        daw_widgets = build_config_pages(tree, preset, widgets_dict, _reg)

        # Pro Tools live preview updates on Session Gain Staging, plugin, spinbox, and checkbox changes
        pt_preview = pages["daw_processors.protools"]._signal_chain_preview
        assert isinstance(pt_preview, SignalChainPreviewWidget)
        pt_fields = dict(widgets_dict["daw_processors.protools"])
        assert "protools_gain_mode" not in pt_fields
        trim_combo = pt_fields["protools_trim_plugin"]
        bus_cb = pt_fields["protools_stage_bus_faders"]
        pan_spin = pt_fields["protools_pan_law_db"]
        assert isinstance(trim_combo, QComboBox)
        assert isinstance(bus_cb, QCheckBox) and isinstance(pan_spin, QDoubleSpinBox)

        gs_mode = ["unity"]
        pt_preview.set_gain_staging_mode_provider(lambda: gs_mode[0])
        trim_combo.setCurrentIndex(trim_combo.findData("trim"))
        pan_spin.setValue(-4.5)
        bus_cb.setChecked(False)
        assert ("Clip Gain (+g)", True) in pt_preview.stages
        assert ("Track Fader (0 dB)", False) in pt_preview.stages
        assert ("Bus Slot A (Avid Trim)", False) in pt_preview.stages
        assert ("Pan Law (-4.5 dB)", False) in pt_preview.stages

        # Reloading default preset with Preserve Mix restores active stages automatically
        gs_mode[0] = "preserve_mix"
        load_config_widgets(widgets_dict, preset, daw_widgets)
        assert ("Clip Gain (+g)", True) in pt_preview.stages
        assert ("Track Fader (\u2212g)", True) in pt_preview.stages
        assert ("Bus Slot A (Auto)", True) in pt_preview.stages

        # DAWproject live preview defaults to graduated active (+g / −g) and updates on method/plugin changes
        dp_preview = pages["daw_processors.dawproject"]._signal_chain_preview
        assert isinstance(dp_preview, SignalChainPreviewWidget)
        dp_fields = dict(widgets_dict["daw_processors.dawproject"])
        dp_apply = dp_fields["dawproject_apply_trim_gain"]
        dp_trim = dp_fields["dawproject_trim_plugin"]
        dp_method = dp_fields["dawproject_track_gain_method"]
        assert isinstance(dp_apply, QCheckBox) and isinstance(dp_trim, QComboBox) and isinstance(dp_method, QComboBox)
        assert dp_apply.isChecked() is True
        assert ("Slot 1 Auto (+g)", True) in dp_preview.stages
        assert ("Track Fader (\u2212g)", True) in dp_preview.stages
        dp_trim.setCurrentIndex(dp_trim.findData("trackcontrol"))
        assert ("Slot 1 TrackControl (+g)", True) in dp_preview.stages
        dp_method.setCurrentIndex(dp_method.findData("clip_gain"))
        assert ("Clip Gain (+g)", True) in dp_preview.stages
        assert ("Slot 1 Trim (off)", False) in dp_preview.stages
    finally:
        dispose_window(tree)
        dispose_window(stack)
