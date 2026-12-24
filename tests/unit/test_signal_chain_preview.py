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
    assert default == [
        ("Source WAV", True),
        ("Clip Gain (+g)", True),
        ("Track Inserts", True),
        ("Track Fader (\u2212g)", True),
        ("Mix Bus (Project Pan Law \u00b7 Slot A Auto \u00b7 staged)", True),
    ]

    unity = compute_protools_signal_chain(
        gain_mode="clip_gain",
        trim_plugin="trackcontrol",
        stage_bus_faders=False,
        pan_law_db=-4.5,
        gain_staging_mode="unity",
    )
    assert unity == [
        ("Source WAV", True),
        ("Clip Gain (+g)", True),
        ("Track Inserts", True),
        ("Track Fader (0 dB)", False),
        ("Mix Bus (template)", False),
    ]

    off_mode = compute_protools_signal_chain(
        gain_mode="clip_gain",
        trim_plugin="protility",
        stage_bus_faders=True,
        pan_law_db=-6.0,
        gain_staging_mode="off",
    )
    assert off_mode == [
        ("Source WAV", True),
        ("Clip Gain (off)", False),
        ("Track Inserts", True),
        ("Track Fader (0 dB)", False),
        ("Mix Bus (0 dB)", False),
    ]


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
    assert default == [
        ("Source WAV", True),
        ("Slot 1 Trim (Auto \u00b7 0 dB)", True),
        ("Track Inserts", True),
        ("Track Fader (0 dB)", False),
        ("Mix Bus (\u22123.0 dB Pan Law \u00b7 faders only)", True),
    ]

    patched = compute_dawproject_signal_chain(
        gain_mode="trim",
        insert_track_trim=True,
        trim_plugin="protility",
        apply_trim_gain=True,
        stage_bus_faders=False,
        pan_law_db=-4.5,
        gain_staging_mode="preserve_mix",
    )
    assert patched == [
        ("Source WAV", True),
        ("Slot 1 Trim (Protility \u00b7 +g)", True),
        ("Track Inserts", True),
        ("Track Fader (\u2212g)", True),
        ("Mix Bus (template)", False),
    ]

    off = compute_dawproject_signal_chain(
        gain_mode="trim",
        insert_track_trim=False,
        trim_plugin="trackcontrol",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="off",
    )
    assert off == [
        ("Source WAV", True),
        ("Slot 1 Trim (off)", False),
        ("Track Inserts", True),
        ("Track Fader (0 dB)", False),
        ("Mix Bus (0 dB)", False),
    ]

    clip_fader = compute_dawproject_signal_chain(
        gain_mode="clip_gain",
        insert_track_trim=False,
        trim_plugin="auto",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="preserve_mix",
    )
    assert clip_fader[:4] == [
        ("Source WAV", True),
        ("Clip Gain (+g)", True),
        ("Track Inserts", True),
        ("Track Fader (\u2212g)", True),
    ]

    clip_unity = compute_dawproject_signal_chain(
        gain_mode="clip_gain",
        insert_track_trim=False,
        trim_plugin="auto",
        apply_trim_gain=True,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        gain_staging_mode="unity",
    )
    assert clip_unity[:4] == [
        ("Source WAV", True),
        ("Clip Gain (+g)", True),
        ("Track Inserts", True),
        ("Track Fader (0 dB)", False),
    ]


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

        # Pro Tools live preview updates on Session Gain Staging, plugin, and checkbox changes
        pt_preview = pages["daw_processors.protools"]._signal_chain_preview
        assert isinstance(pt_preview, SignalChainPreviewWidget)
        pt_fields = dict(widgets_dict["daw_processors.protools"])
        assert "protools_gain_mode" not in pt_fields
        assert "protools_pan_law_db" not in pt_fields
        trim_combo = pt_fields["protools_trim_plugin"]
        bus_cb = pt_fields["protools_stage_bus_faders"]
        assert isinstance(trim_combo, QComboBox) and isinstance(bus_cb, QCheckBox)

        gs_mode = ["unity"]
        pt_preview.set_gain_staging_mode_provider(lambda: gs_mode[0])
        trim_combo.setCurrentIndex(trim_combo.findData("trim"))
        bus_cb.setChecked(False)
        assert ("Clip Gain (+g)", True) in pt_preview.stages
        assert ("Track Fader (0 dB)", False) in pt_preview.stages
        assert ("Mix Bus (template)", False) in pt_preview.stages

        # Reloading default preset with Preserve Mix restores active stages automatically
        gs_mode[0] = "preserve_mix"
        load_config_widgets(widgets_dict, preset, daw_widgets)
        assert ("Clip Gain (+g)", True) in pt_preview.stages
        assert ("Track Fader (\u2212g)", True) in pt_preview.stages
        assert ("Mix Bus (Project Pan Law \u00b7 Slot A Auto \u00b7 staged)", True) in pt_preview.stages

        # DAWproject live preview defaults to active (+g / −g) and updates on method/plugin/pan law changes
        dp_preview = pages["daw_processors.dawproject"]._signal_chain_preview
        assert isinstance(dp_preview, SignalChainPreviewWidget)
        dp_fields = dict(widgets_dict["daw_processors.dawproject"])
        assert "dawproject_apply_trim_gain" not in dp_fields
        dp_trim = dp_fields["dawproject_trim_plugin"]
        dp_method = dp_fields["dawproject_track_gain_method"]
        dp_pan = dp_fields["dawproject_pan_law_db"]
        assert isinstance(dp_trim, QComboBox) and isinstance(dp_method, QComboBox) and isinstance(dp_pan, QDoubleSpinBox)
        assert ("Slot 1 Trim (Auto \u00b7 +g)", True) in dp_preview.stages
        assert ("Track Fader (\u2212g)", True) in dp_preview.stages
        dp_trim.setCurrentIndex(dp_trim.findData("trackcontrol"))
        assert ("Slot 1 Trim (TrackControl \u00b7 +g)", True) in dp_preview.stages
        dp_pan.setValue(-4.5)
        assert ("Mix Bus (\u22124.5 dB Pan Law \u00b7 TrackControl Trim \u00b7 staged)", True) in dp_preview.stages
        dp_method.setCurrentIndex(dp_method.findData("clip_gain"))
        assert ("Clip Gain (+g)", True) in dp_preview.stages
    finally:
        dispose_window(tree)
        dispose_window(stack)
