"""Pure-Python declarative ParamSpec schemas for all built-in DAW processors.

Zero third-party or binary DAW library imports (no ``ptxlib``, ``cprlib``,
``songlib``, ``logicxkit``, ``numpy``, or ``soundfile``) so loading and
validating configuration at startup stays instantaneous while keeping every DAW
processor's ``config_params()`` backed by a single source of truth.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import os
import sys
from typing import Any

from ..audio_utils import build_strip_silence_params
from ..models import ParamSpec

# Master UI flag hiding Transfer Mode and PTSL Connection Settings in Preferences / Phase 2 Config
# while keeping Live PTSL + .ptx Hybrid backend code and saved preset keys intact.
PROTOOLS_PTSL_UI_ENABLED: bool = False

_TRACK_GAIN_METHOD_CLIP = "clip_gain"
_TRACK_GAIN_METHOD_TRIM = "trim"

VALID_PROTOOLS_TRIM_PLUGINS = ("auto", "trim", "trackcontrol", "protility")
PROTOOLS_TRIM_PLUGIN_LABELS: dict[str, str] = {
    "auto": "Auto (Template / Avid Trim)",
    "trim": "Avid Trim",
    "trackcontrol": "DMG Audio TrackControl",
    "protility": "Process.Audio Protility",
}

VALID_DAWPROJECT_TRIM_PLUGINS = ("auto", "trackcontrol", "protility")
DAWPROJECT_TRIM_PLUGIN_LABELS: dict[str, str] = {
    "auto": "Auto (Template / TrackControl)",
    "trackcontrol": "DMG Audio TrackControl",
    "protility": "Process.Audio Protility",
}

VALID_REAPER_TRIM_PLUGINS = ("jsfx_volume", "auto", "trackcontrol", "protility")
REAPER_TRIM_PLUGIN_LABELS: dict[str, str] = {
    "jsfx_volume": "JSFX utility/volume (Built-in)",
    "auto": "Auto (Template / JSFX)",
    "trackcontrol": "DMG Audio TrackControl",
    "protility": "Process.Audio Protility",
}

TRIM_PLUGIN_INPUT_FX = "input_fx"
TRIM_PLUGIN_MIXTOOL = "mixtool"
VALID_STUDIOPRO_TRIM_PLUGINS: tuple[str, ...] = (
    TRIM_PLUGIN_INPUT_FX,
    TRIM_PLUGIN_MIXTOOL,
)
STUDIOPRO_TRIM_PLUGIN_LABELS: dict[str, str] = {
    TRIM_PLUGIN_INPUT_FX: "Channel Input Trim (Built-in)",
    TRIM_PLUGIN_MIXTOOL: "PreSonus Mixtool (Slot 1)",
}

LOGIC_DEFAULT_PAN_LAW_DB = -3.0


def effective_protools_ptsl_ui_enabled() -> bool:
    """Honor monkeypatches on ``protools.PROTOOLS_PTSL_UI_ENABLED`` without importing ``protools``."""
    pt_mod = sys.modules.get("sessionpreplib.daw_processors.protools")
    if pt_mod is not None:
        return bool(getattr(pt_mod, "PROTOOLS_PTSL_UI_ENABLED", PROTOOLS_PTSL_UI_ENABLED))
    return PROTOOLS_PTSL_UI_ENABLED


def _base_daw_params(daw_id: str, daw_name: str) -> list[ParamSpec]:
    return [
        ParamSpec(
            key=f"{daw_id}_enabled",
            type=bool,
            default=True,
            label="Enabled",
            description=(
                "Whether this DAW processor is available for selection "
                "in the toolbar. Disable if you never use this DAW."
            ),
        ),
        ParamSpec(
            key=f"{daw_id}_project_dir",
            type=str,
            default="",
            label="Project directory",
            description=(
                f"Directory where newly created {daw_name} projects are saved. "
                "Leave empty to prompt for a location each time."
            ),
            widget_hint="path_picker_folder",
        ),
    ]


_PTX_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="protools_trim_plugin", type=str, default="auto",
        choices=list(VALID_PROTOOLS_TRIM_PLUGINS),
        choice_labels=dict(PROTOOLS_TRIM_PLUGIN_LABELS),
        label="Pre-Insert Trim",
        description=(
            "Preferred Slot A AAX gain-trim plugin for Pro Tools mix buses when "
            "Stage Mix Buses (Signal Flow) is enabled. Auto keeps any supported trim "
            "already in your template and falls back to stock Avid Trim; third-party "
            "choices are checked against your installed AAX plugins."
        ),
    ),
    ParamSpec(
        key="protools_stage_bus_faders", type=bool, default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Follow your template's routing chain, sum staged audio tracks, and calibrate "
            "Routing Folder and subgroup/stem Aux buses with Slot A Trim and inverse bus faders."
        ),
    ),
    ParamSpec(
        key="protools_pan_law_db", type=float, default=-3.0, min=-6.0, max=0.0,
        label="Signal-Flow Pan Law (dB)",
        description=(
            "Fallback Pro Tools pan depth used when summing mono and panned tracks into stereo "
            "buses (offline .ptx/.ptxt templates read the session's Pan Depth automatically)."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="protools_auto_route_folders", type=bool, default=True,
        label="Auto-route Tracks to Folder Bus",
        description="Route each inserted audio track's Main Output to its parent Routing Folder's input bus.",
    ),
    ParamSpec(
        key="protools_remove_unused_aux_tracks", type=bool, default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Remove unassigned template folders, empty downstream Aux buses with no audio "
            "feeding them, and unused VCAs on export while preserving FX folders/returns and "
            "active parallel buses."
        ),
    ),
    ParamSpec(
        key="protools_apply_track_colors", type=bool, default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Map SessionPrep group colors to the nearest Pro Tools palette swatch on created "
            "audio tracks and Blank Project Routing Folders."
        ),
    ),
    ParamSpec(
        key="protools_auto_group_folders", type=bool, default=True,
        label="Auto-group Folder Tracks",
        description="Create or update a Pro Tools group for the inserted audio tracks inside each folder.",
    ),
    ParamSpec(
        key="protools_group_type", type=str, default="Mix/Edit",
        choices=["Mix/Edit", "Mix", "Edit"],
        label="Pro Tools Group Type",
        description="Group type created for populated folders.",
    ),
    ParamSpec(
        key="protools_link_template_vcas", type=bool, default=True,
        label="Link Groups to Template VCAs",
        description="Automatically wire each folder's Pro Tools group to its matching template VCA master.",
    ),
)


def protools_ptx_config_params() -> list[ParamSpec]:
    """Return Pro Tools ``.ptx`` routing, clip-gain, VCA grouping, and bus-staging parameters."""
    return list(_PTX_CONFIG_PARAMS)


def protools_ptsl_connection_params(*, ptsl_ui_enabled: bool | None = None) -> list[ParamSpec]:
    """Return PTSL connection ParamSpecs with visibility controlled by *ptsl_ui_enabled*."""
    hidden = not (effective_protools_ptsl_ui_enabled() if ptsl_ui_enabled is None else ptsl_ui_enabled)
    return [
        ParamSpec(
            key="protools_temp_dir", type=str, default="", label="Temporary project directory",
            description=(
                "Directory for temporary Pro Tools sessions during Live PTSL inspection "
                "(PTSL only; leave empty for system temp)."
            ),
            widget_hint="path_picker_folder", gui_hidden=hidden,
        ),
        ParamSpec(
            key="protools_company_name", type=str, default="github.com", label="Company Name",
            description="Company name sent during the PTSL handshake (PTSL only).", gui_hidden=hidden,
        ),
        ParamSpec(
            key="protools_application_name", type=str, default="sessionprep", label="Application Name",
            description="Application name sent during the PTSL handshake (PTSL only).", gui_hidden=hidden,
        ),
        ParamSpec(
            key="protools_host", type=str, default="localhost", label="Host",
            description="Hostname or IP address of the Pro Tools PTSL server (PTSL only).", gui_hidden=hidden,
        ),
        ParamSpec(
            key="protools_port", type=int, default=31416, label="Port",
            description="Port number of the Pro Tools PTSL server (PTSL only).", min=1, max=65535, gui_hidden=hidden,
        ),
        ParamSpec(
            key="protools_command_delay", type=float, default=0.5, label="Command Delay (s)",
            description="Seconds to wait between Pro Tools commands (folder select, import, etc.; PTSL only).",
            min=0.1, max=5.0, gui_hidden=hidden,
        ),
        ParamSpec(
            key="protools_template_create_timeout", type=float, default=60.0, label="Template Create Timeout (s)",
            description="Seconds to wait for Pro Tools to create and open a session from a template (PTSL only).",
            min=5.0, max=300.0, gui_hidden=hidden,
        ),
    ]


def protools_all_config_params(*, ptsl_ui_enabled: bool | None = None) -> list[ParamSpec]:
    """Return complete ParamSpec list for Pro Tools."""
    ui_on = effective_protools_ptsl_ui_enabled() if ptsl_ui_enabled is None else ptsl_ui_enabled
    base = _base_daw_params("protools", "Pro Tools")
    transfer_mode = ParamSpec(
        key="protools_transfer_backend",
        type=str,
        default="offline_ptx",
        label="Transfer Mode",
        description=(
            "Write .ptx sessions and Audio Files/ directly offline (no Pro Tools required), "
            "or control a running Pro Tools instance via PTSL + post-close .ptx patching."
        ),
        choices=["offline_ptx", "ptsl_hybrid"],
        choice_labels={
            "offline_ptx": "Offline .ptx Writer",
            "ptsl_hybrid": "Live PTSL + .ptx Hybrid",
        },
        gui_hidden=not ui_on,
    )
    enable_blank = ParamSpec(
        key="protools_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in zero-template 'Blank Pro Tools Project' target that creates "
            "a fresh .ptx session with Routing Folders auto-created from active SessionPrep groups."
        ),
    )
    return (
        [base[0], transfer_mode, *base[1:], enable_blank]
        + protools_ptx_config_params()
        + build_strip_silence_params("protools_strip_")
        + protools_ptsl_connection_params(ptsl_ui_enabled=ui_on)
    )


_DAWPROJECT_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="dawproject_enable_blank_project", type=bool, default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in zero-template 'Blank DAWproject' target that creates "
            "a fresh .dawproject session with Submix Folder tracks auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="dawproject_track_gain_method",
        type=str,
        default=_TRACK_GAIN_METHOD_TRIM,
        choices=[_TRACK_GAIN_METHOD_TRIM, _TRACK_GAIN_METHOD_CLIP],
        choice_labels={
            _TRACK_GAIN_METHOD_TRIM: "Pre-Insert Trim (VST3 \u00b7 Cross-DAW)",
            _TRACK_GAIN_METHOD_CLIP: "Clip Gain (Native \u00b7 Bitwig / Spec)",
        },
        label="Track Gain Method",
        description=(
            "How pre-insert track gain is applied in DAWproject when Session Gain Staging is "
            "Preserve Mix or Unity: Pre-Insert Trim (VST3 \u00b7 Cross-DAW, default) or native Clip Gain "
            "(Bitwig / Spec, zero plugins on audio tracks)."
        ),
    ),
    ParamSpec(
        key="dawproject_trim_plugin", type=str, default="auto",
        choices=list(VALID_DAWPROJECT_TRIM_PLUGINS),
        choice_labels=dict(DAWPROJECT_TRIM_PLUGIN_LABELS),
        label="Pre-Insert Trim",
        description=(
            "Preferred VST3 gain-trim plugin inserted into Slot 1. Auto keeps your template's "
            "supported trim plugin and falls back to calibrated DMG Audio TrackControl; explicit "
            "TrackControl or Protility creates calibrated presets automatically when Slot 1 is empty."
        ),
    ),
    ParamSpec(
        key="dawproject_apply_trim_gain", type=bool, default=True,
        label="Apply Gain to Inserted VST3 Trim",
        description=(
            "Write calibrated gain directly into inserted TrackControl and Protility VST3 "
            "settings (verified in Cubase 16 & Bitwig 6). Uncheck to insert plugins at unity (0.0 dB)."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="dawproject_stage_bus_faders", type=bool, default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Follow the template routing chain, sum staged audio tracks, and calibrate "
            "routing folder and submix buses within the template fader ceiling."
        ),
    ),
    ParamSpec(
        key="dawproject_pan_law_db", type=float, default=-3.0, min=-6.0, max=0.0,
        label="Signal-Flow Pan Law (dB)",
        description="Pan depth used when summing mono and panned tracks into stereo buses.",
    ),
    ParamSpec(
        key="dawproject_remove_unused_buses", type=bool, default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Remove empty template folders, empty submix buses with no audio feeding them, "
            "and unused VCAs on export while preserving FX folders/returns and active parallel buses."
        ),
    ),
    ParamSpec(
        key="dawproject_apply_track_colors", type=bool, default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Write SessionPrep group RGB colors onto created DAWproject audio tracks, clips, "
            "and Blank Project Submix Folders."
        ),
    ),
)

_REAPER_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="reaper_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in 'Blank REAPER Project' target that requires no .rpp template "
            "and automatically creates top-level REAPER Folder Tracks from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="reaper_track_gain_method",
        type=str,
        default=_TRACK_GAIN_METHOD_CLIP,
        label="Track Gain Method",
        description=(
            "How pre-insert track gain is applied to REAPER audio tracks when Session Gain Staging "
            "is Preserve Mix or Unity: native Item Gain (zero plugins on audio tracks, default) "
            "or Pre-Insert Trim (JSFX / VST3)."
        ),
        choices=[_TRACK_GAIN_METHOD_CLIP, _TRACK_GAIN_METHOD_TRIM],
        choice_labels={
            _TRACK_GAIN_METHOD_CLIP: "Item Gain (Native)",
            _TRACK_GAIN_METHOD_TRIM: "Pre-Insert Trim (JSFX / VST3)",
        },
    ),
    ParamSpec(
        key="reaper_trim_plugin",
        type=str,
        default="jsfx_volume",
        label="Pre-Insert Trim",
        description=(
            "Plugin used for Slot 1 Bus Trim (and optional Track Slot 1 Trim). "
            "Built-in JSFX utility/volume works in every REAPER installation with zero third-party plugins."
        ),
        choices=list(VALID_REAPER_TRIM_PLUGINS),
        choice_labels=dict(REAPER_TRIM_PLUGIN_LABELS),
    ),
    ParamSpec(
        key="reaper_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Inserted Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS trim gain into Slot 1 Bus Trim (and Track Trim "
            "when Pre-Insert Trim mode is active). Uncheck to insert Trim plugins at unity 0.0 dB."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="reaper_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Compute and apply Signal Flow gain staging to active REAPER folder and submix buses "
            "using Slot 1 Trim and inverse bus faders."
        ),
    ),
    ParamSpec(
        key="reaper_pan_law_db",
        type=float,
        default=0.0,
        min=-6.0,
        max=0.0,
        label="Signal-Flow Pan Law (dB)",
        description=(
            "Fallback stereo pan law for REAPER Signal Flow calculations when the .rpp template "
            "does not set a project pan law. Configured project pan laws (including gain-compensated "
            "modes) and per-track pan-law overrides are read automatically."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="reaper_remove_empty_folders",
        type=bool,
        default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Automatically remove unassigned template folder tracks, empty downstream submix buses "
            "with no audio feeding them, and unused VCA leaders while preserving folder nesting, "
            "FX folders/returns, parallel buses, and active sends."
        ),
    ),
    ParamSpec(
        key="reaper_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Apply SessionPrep group colors onto newly created REAPER audio tracks and "
            "Blank Project folder tracks."
        ),
    ),
    ParamSpec(
        key="reaper_link_template_vcas",
        type=bool,
        default=True,
        label="Link Tracks to Template VCAs",
        description=(
            "Link newly inserted REAPER audio tracks directly to their assigned folder's "
            "unlinked template leaf VCA master (automatically skipping any VCA that already "
            "controls the folder bus or a downstream bus to prevent double attenuation)."
        ),
    ),
)

_LOGIC_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="logic_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in 'Blank Logic Pro Project' target that creates a fresh .logicx "
            "project from scratch with Summing Track Stacks auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="logic_track_gain_method",
        type=str,
        default=_TRACK_GAIN_METHOD_CLIP,
        label="Track Gain Method",
        description=(
            "How pre-insert track gain is applied to Logic Pro audio tracks when Session Gain Staging "
            "is Preserve Mix or Unity: native Region Gain (0.1 dB steps, -30.0 to +30.0 dB, zero plugins on audio "
            "tracks, default) or Pre-Insert Trim (Apple Utility \u2192 Gain)."
        ),
        choices=[_TRACK_GAIN_METHOD_CLIP, _TRACK_GAIN_METHOD_TRIM],
        choice_labels={
            _TRACK_GAIN_METHOD_CLIP: "Region Gain (Native \u00b7 0.1 dB Steps)",
            _TRACK_GAIN_METHOD_TRIM: "Pre-Insert Trim (Utility \u2192 Gain)",
        },
    ),
    ParamSpec(
        key="logic_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Inserted Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into Slot 1 Utility -> Gain on Summing Stacks / Auxes "
            "(and audio tracks when Pre-Insert Trim mode is active). Uncheck to insert Utility -> Gain at unity 0.0 dB."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="logic_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Compute and apply Signal Flow gain staging to active Logic Pro Summing Track Stacks and "
            "Aux buses using built-in Slot 1 Utility -> Gain and inverse bus faders."
        ),
    ),
    ParamSpec(
        key="logic_pan_law_db",
        type=float,
        default=LOGIC_DEFAULT_PAN_LAW_DB,
        min=-6.0,
        max=0.0,
        label="Fallback Signal-Flow Pan Law (dB)",
        description=(
            "Fallback mono-to-stereo pan law used by Logic Pro Signal Flow only if the "
            ".logicx project's Pan Law cannot be read (otherwise SessionPrep reads the "
            "project's configured Pan Law automatically, including compensated modes)."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="logic_hide_unused_stacks",
        type=bool,
        default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Hide and power off unused template Track Stacks (Summing & Folder), empty member "
            "placeholders, and arrange-row Auxes from Logic's Tracks area to save CPU while keeping "
            "template routing, FX stacks, and mixer-only Auxes intact."
        ),
    ),
    ParamSpec(
        key="logic_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Map SessionPrep group colors to Logic Pro's calibrated 96-swatch palette on created "
            "audio tracks and Blank Project Summing Stacks."
        ),
    ),
)

_STUDIOPRO_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="studiopro_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in zero-template 'Blank Fender Studio Pro Project' target that creates "
            "a fresh .song project from scratch with Bus Folders auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="studiopro_track_gain_method",
        type=str,
        default=_TRACK_GAIN_METHOD_CLIP,
        label="Track Gain Method",
        description=(
            "How pre-insert track gain is applied to Fender Studio Pro audio tracks when Session "
            "Gain Staging is Preserve Mix or Unity: native Clip Gain (zero plugins on audio tracks, "
            "default) or Pre-Insert Trim (Input Trim / Mixtool)."
        ),
        choices=[_TRACK_GAIN_METHOD_CLIP, _TRACK_GAIN_METHOD_TRIM],
        choice_labels={
            _TRACK_GAIN_METHOD_CLIP: "Clip Gain (Native)",
            _TRACK_GAIN_METHOD_TRIM: "Pre-Insert Trim (Input Trim / Mixtool)",
        },
    ),
    ParamSpec(
        key="studiopro_trim_plugin",
        type=str,
        default=TRIM_PLUGIN_INPUT_FX,
        label="Pre-Insert Trim",
        description=(
            "Built-in trim stage used for Signal Flow bus calibration (and audio tracks in Pre-Insert Trim mode). "
            "Channel Input Trim uses Studio Pro's native pre-insert input gain (zero insert slots consumed); "
            "Mixtool inserts or updates stock PreSonus Mixtool in Slot 1."
        ),
        choices=list(VALID_STUDIOPRO_TRIM_PLUGINS),
        choice_labels=dict(STUDIOPRO_TRIM_PLUGIN_LABELS),
    ),
    ParamSpec(
        key="studiopro_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Pre-Insert Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into bus (and optional track) pre-insert trim. "
            "Uncheck to leave trim at unity 0.0 dB."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="studiopro_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Compute and apply Signal Flow gain staging to active Fender Studio Pro Bus Folders "
            "and Group buses in the main summing tree using pre-insert trim and inverse bus faders "
            "(FX sends are excluded from linear main summing)."
        ),
    ),
    ParamSpec(
        key="studiopro_auto_route_folders",
        type=bool,
        default=True,
        label="Auto-route Tracks to Folder Bus",
        description=(
            "Automatically route each added audio track's output to its assigned Bus Folder "
            "(or nearest enclosing Bus Folder for nested plain folders)."
        ),
    ),
    ParamSpec(
        key="studiopro_remove_empty_folders",
        type=bool,
        default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Remove unassigned template Folder Tracks, their linked Bus Channels, empty downstream "
            "Group buses with no audio feeding them, and unused VCA masters while preserving "
            "FX folders/returns and active parallel buses."
        ),
    ),
    ParamSpec(
        key="studiopro_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Apply SessionPrep group colors onto newly created Studio Pro audio tracks and "
            "Blank Project Bus Folders."
        ),
    ),
    ParamSpec(
        key="studiopro_link_template_vcas",
        type=bool,
        default=True,
        label="Link Tracks to Template VCAs",
        description=(
            "Link newly inserted Fender Studio Pro audio tracks directly to their assigned "
            "folder's unlinked template leaf VCA channel (automatically skipping any VCA that "
            "already controls the folder bus or a downstream bus to prevent double attenuation)."
        ),
    ),
)

_CUBASE_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="cubase_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in zero-template 'Blank Cubase / Nuendo Project' target that creates "
            "a fresh 64-bit .cpr project from scratch with linked Folder + Group Channel pairs "
            "auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="cubase_track_gain_method",
        type=str,
        default=_TRACK_GAIN_METHOD_CLIP,
        label="Track Gain Method",
        description=(
            "How pre-insert track gain is applied to Cubase / Nuendo audio tracks when Session "
            "Gain Staging is Preserve Mix or Unity: native Event Volume Clip Gain (zero insert "
            "slots, default) or built-in Pre-Insert Trim (Channel Strip Pre-Gain, \u00b148.0 dB, pre-Slot 1)."
        ),
        choices=[_TRACK_GAIN_METHOD_CLIP, _TRACK_GAIN_METHOD_TRIM],
        choice_labels={
            _TRACK_GAIN_METHOD_CLIP: "Clip Gain (Native)",
            _TRACK_GAIN_METHOD_TRIM: "Pre-Insert Trim (Channel Strip)",
        },
    ),
    ParamSpec(
        key="cubase_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Pre-Gain (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into Channel Strip Pre-Gain on active Group "
            "Channels (and audio tracks when enabled). Uncheck to leave Pre-Gain at unity 0.0 dB."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="cubase_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Compute and apply Signal Flow gain staging to active Cubase / Nuendo Group Channels "
            "in the main summing tree using Channel Strip Pre-Gain and inverse bus faders "
            "(FX sends and Direct Routing parallel destinations are excluded from main summing)."
        ),
    ),
    ParamSpec(
        key="cubase_auto_route_folders",
        type=bool,
        default=True,
        label="Auto-route Tracks to Folder Bus",
        description=(
            "Automatically route each added audio track's output to its assigned folder's linked "
            "Group Channel (or nearest enclosing linked Group Channel for nested plain folders)."
        ),
    ),
    ParamSpec(
        key="cubase_remove_empty_folders",
        type=bool,
        default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Remove unassigned template Folder Tracks, their linked Group Channels, empty downstream "
            "Group buses with no audio feeding them, and unused VCA faders on export while preserving "
            "FX return folders and active parallel routing."
        ),
    ),
    ParamSpec(
        key="cubase_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Map SessionPrep group colors to the nearest color in your template's project palette "
            "in Mix Template mode, or add exact SessionPrep group colors in Blank Project mode."
        ),
    ),
    ParamSpec(
        key="cubase_link_template_vcas",
        type=bool,
        default=True,
        label="Link Tracks to Template VCAs",
        description=(
            "Link newly inserted Cubase / Nuendo audio tracks directly to their assigned "
            "folder's unlinked template leaf VCA fader (automatically skipping any VCA that "
            "already controls the folder's Group Channel or a downstream bus to prevent double attenuation)."
        ),
    ),
)

_ARDOUR_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="ardour_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in zero-template 'Blank Ardour Project' target that creates "
            "a fresh Ardour 7/8/9 .ardour session from scratch with subgroup buses and track "
            "groups auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="ardour_track_gain_method",
        type=str,
        default=_TRACK_GAIN_METHOD_CLIP,
        label="Track Gain Method",
        description=(
            "How pre-insert track gain is applied to Ardour audio tracks when Session Gain Staging "
            "is Preserve Mix or Unity: native Region Gain (zero insert slots, default) or built-in "
            "Pre-Insert Trim (Input Trim, \u00b120.0 dB, pre-Slot 1)."
        ),
        choices=[_TRACK_GAIN_METHOD_CLIP, _TRACK_GAIN_METHOD_TRIM],
        choice_labels={
            _TRACK_GAIN_METHOD_CLIP: "Region Gain (Native)",
            _TRACK_GAIN_METHOD_TRIM: "Pre-Insert Trim (Built-in)",
        },
    ),
    ParamSpec(
        key="ardour_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Input Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into built-in Input Trim on active buses "
            "(and audio tracks when enabled). Uncheck to leave Input Trim at unity 0.0 dB."
        ),
        gui_hidden=True,
    ),
    ParamSpec(
        key="ardour_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Mix Buses (Signal Flow)",
        description=(
            "Compute and apply Signal Flow gain staging to active Ardour mix buses in the main "
            "summing chain using built-in Input Trim and inverse bus faders (internal FX sends are "
            "excluded from linear main summing)."
        ),
    ),
    ParamSpec(
        key="ardour_auto_route_folders",
        type=bool,
        default=True,
        label="Auto-route Tracks to Folder Bus",
        description=(
            "Automatically route each added audio track's output to its assigned subgroup bus "
            "or group bus instead of Master."
        ),
    ),
    ParamSpec(
        key="ardour_remove_empty_folders",
        type=bool,
        default=True,
        label="Clean Up Unused Template Tracks",
        description=(
            "Remove unassigned template buses, empty track groups, empty downstream buses "
            "with no audio feeding them, and unused VCAs on export while preserving Master, "
            "Monitor/Auditioner routes, FX return buses, and active parallel sends."
        ),
    ),
    ParamSpec(
        key="ardour_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Apply SessionPrep group colors onto newly created Ardour audio tracks and "
            "Blank Project buses and track groups."
        ),
    ),
    ParamSpec(
        key="ardour_link_template_vcas",
        type=bool,
        default=True,
        label="Link Tracks to Template VCAs",
        description=(
            "Link newly inserted Ardour audio tracks directly to their assigned group's "
            "unlinked template leaf VCA master (automatically skipping any VCA that already "
            "controls the subgroup bus or a downstream bus to prevent double attenuation)."
        ),
    ),
)


def dawproject_core_config_params() -> list[ParamSpec]:
    return list(_DAWPROJECT_CONFIG_PARAMS)


def reaper_core_config_params() -> list[ParamSpec]:
    return list(_REAPER_CONFIG_PARAMS)


def logic_core_config_params() -> list[ParamSpec]:
    return list(_LOGIC_CONFIG_PARAMS)


def studiopro_core_config_params() -> list[ParamSpec]:
    return list(_STUDIOPRO_CONFIG_PARAMS)


def cubase_core_config_params() -> list[ParamSpec]:
    return list(_CUBASE_CONFIG_PARAMS)


def ardour_core_config_params() -> list[ParamSpec]:
    return list(_ARDOUR_CONFIG_PARAMS)


def default_daw_config_specs() -> tuple[tuple[str, str, list[ParamSpec]], ...]:
    """Return ordered ``(daw_id, display_name, ParamSpecs)`` without importing heavy DAW backends."""
    return (
        ("protools", "Pro Tools", protools_all_config_params()),
        (
            "dawproject",
            "DAWproject",
            _base_daw_params("dawproject", "DAWproject")
            + list(_DAWPROJECT_CONFIG_PARAMS)
            + build_strip_silence_params("dawproject_strip_"),
        ),
        (
            "reaper",
            "REAPER",
            _base_daw_params("reaper", "REAPER")
            + list(_REAPER_CONFIG_PARAMS)
            + build_strip_silence_params("reaper_strip_"),
        ),
        (
            "logic",
            "Logic Pro",
            _base_daw_params("logic", "Logic Pro")
            + list(_LOGIC_CONFIG_PARAMS)
            + build_strip_silence_params("logic_strip_"),
        ),
        (
            "studiopro",
            "Fender Studio Pro",
            _base_daw_params("studiopro", "Fender Studio Pro")
            + list(_STUDIOPRO_CONFIG_PARAMS)
            + build_strip_silence_params("studiopro_strip_"),
        ),
        (
            "cubase",
            "Cubase / Nuendo",
            _base_daw_params("cubase", "Cubase / Nuendo")
            + list(_CUBASE_CONFIG_PARAMS)
            + build_strip_silence_params("cubase_strip_"),
        ),
        (
            "ardour",
            "Ardour",
            _base_daw_params("ardour", "Ardour")
            + list(_ARDOUR_CONFIG_PARAMS)
            + build_strip_silence_params("ardour_strip_"),
        ),
    )


def default_daw_config_params() -> dict[str, list[ParamSpec]]:
    """Return ``{daw_id: ParamSpecs}`` for all built-in DAWs without importing heavy DAW backends."""
    return {daw_id: params for daw_id, _name, params in default_daw_config_specs()}


def _coerce_ceiling(value: Any, *, default: float, max_db: float | None) -> float:
    if isinstance(value, bool):
        return default
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(fval):
        return default
    if max_db is None:
        return fval
    return max(0.0, min(max_db, fval))


def _first_protools_ceiling(flat_config: Mapping[str, Any]) -> float | None:
    templates = flat_config.get("protools_templates", [])
    if isinstance(templates, list):
        for tpl in templates:
            if not isinstance(tpl, dict):
                continue
            group = str(tpl.get("group", "") or "").strip()
            name = str(tpl.get("name", "") or "").strip()
            ptxt_path = str(tpl.get("ptxt_path") or tpl.get("path") or "").strip()
            if not name and ptxt_path:
                name = os.path.splitext(os.path.basename(ptxt_path))[0]
            if name and (group or ptxt_path):
                return _coerce_ceiling(tpl.get("fader_ceiling_db", 12.0), default=12.0, max_db=12.0)
    return 12.0 if flat_config.get("protools_enable_blank_project", True) else None


def _first_daw_ceiling_for_spec(
    flat_config: Mapping[str, Any],
    daw_id: str,
    *,
    default_db: float,
    max_db: float | None,
) -> float | None:
    if daw_id == "protools":
        return _first_protools_ceiling(flat_config)
    templates = flat_config.get(f"{daw_id}_templates", [])
    if isinstance(templates, list):
        for item in templates:
            if not isinstance(item, Mapping):
                continue
            if daw_id == "dawproject":
                if not str(item.get("name", "") or "").strip() or not str(item.get("template_path", "") or "").strip():
                    continue
            elif daw_id == "reaper":
                if not str(item.get("template_path", "") or "").strip():
                    continue
            elif daw_id in ("studiopro", "cubase", "ardour"):
                if not str(item.get("template_path") or item.get("path") or "").strip():
                    continue
            raw = item.get("fader_ceiling_db", default_db)
            return _coerce_ceiling(raw, default=default_db, max_db=max_db)
    blank_flag = flat_config.get(f"{daw_id}_enable_blank_project", True)
    return default_db if bool(blank_flag) else None


_DAW_CEILING_SPECS: tuple[tuple[str, float, float | None], ...] = (
    ("protools", 12.0, 12.0),
    ("dawproject", 6.0, 48.0),
    ("reaper", 12.0, None),
    ("logic", 6.0, 6.0),
    ("studiopro", 10.0, 10.0),
    ("cubase", 6.0, 12.0),
    ("ardour", 6.0, 12.0),
)


def _first_active_daw_id_and_ceiling(
    flat_config: Mapping[str, Any],
) -> tuple[str, float] | None:
    for daw_id, default_db, max_db in _DAW_CEILING_SPECS:
        if not flat_config.get(f"{daw_id}_enabled", True):
            continue
        ceiling = _first_daw_ceiling_for_spec(
            flat_config, daw_id, default_db=default_db, max_db=max_db
        )
        if ceiling is not None:
            return daw_id, ceiling
    return None


def default_active_daw_fader_ceiling_db(flat_config: Mapping[str, Any]) -> float | None:
    """Resolve the first enabled DAW processor's fader ceiling without importing DAW backends."""
    found = _first_active_daw_id_and_ceiling(flat_config)
    return found[1] if found is not None else None


def daw_clip_gain_quant_margin_db(daw_id: str, flat_config: Mapping[str, Any]) -> float:
    """Return worst-case clip-gain quantization margin (dB) for *daw_id* without loading numpy."""
    if not str(daw_id or "").startswith("logic"):
        return 0.0
    from ..signal_flow.models import TRACK_GAIN_METHOD_CLIP, normalize_track_gain_method

    method = normalize_track_gain_method(
        flat_config.get("logic_track_gain_method"),
        default=TRACK_GAIN_METHOD_CLIP,
    )
    return 0.1 if method == TRACK_GAIN_METHOD_CLIP else 0.0


def default_active_daw_clip_gain_quant_margin_db(flat_config: Mapping[str, Any]) -> float:
    """Resolve the first enabled DAW processor's clip-gain quantization margin without loading DAW backends."""
    found = _first_active_daw_id_and_ceiling(flat_config)
    return daw_clip_gain_quant_margin_db(found[0], flat_config) if found is not None else 0.0
