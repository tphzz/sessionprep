"""Declarative per-DAW UI capabilities for Phase 3 Session Assembly views and controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sessionpreplib.daw_processors import protools as _protools_mod
from sessionpreplib.signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
)


@dataclass(frozen=True)
class DawUiCapabilities:
    """UI presentation and capability descriptors for one DAW processor family."""

    mode: str  # "protools" | "dawproject" | "reaper" | "logic" | "studiopro" | "cubase" | "basic"
    display_name: str
    enriched_tree: bool
    supports_signal_flow: bool
    supports_strip_silence: bool
    slot_label: str
    bus_plural: str
    default_gain_col_label: str
    strip_prefix: str
    config_section_prefix: str
    write_safety_note: str
    supports_blank_project: bool = False

    def gain_column_label(self, gain_mode: str = "") -> str:
        """Return the Phase 3 Column 4 header label for *gain_mode*."""
        m = (gain_mode or "").strip().lower()
        if self.mode == "reaper":
            if m in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY):
                return "Slot 1 Trim"
            return "Item Gain"
        if self.mode == "logic":
            if m in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY):
                return "Slot 1 Trim"
            return "Region Gain"
        if self.mode == "studiopro":
            if m in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY):
                return "Pre-Insert Trim"
            return "Clip Gain"
        if self.mode == "cubase":
            if m in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY):
                return "Pre-Gain"
            return "Clip Gain"
        if self.mode == "dawproject":
            if m in (GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_CLIP_UNITY):
                return "Clip Gain"
            return "Slot 1 Trim"
        return self.default_gain_col_label

    def folder_tree_headers(self, *, is_blank_project: bool = False) -> list[str]:
        """Return 4-column folder tree headers matching the active DAW family."""
        if self.mode == "reaper":
            if is_blank_project:
                return ["Folder / Track", "Folder / Bus", "Slot 1 Trim (JSFX)", "Routing & Color"]
            return ["Folder / Track", "Folder / Bus", "Slot 1 Trim (JSFX / VST3)", "Routing & VCA"]
        if self.mode == "logic":
            if is_blank_project:
                return ["Stack / Track", "Stack / Bus", "Slot 1 Trim (Utility \u2192 Gain)", "Routing & Color"]
            return ["Stack / Track", "Stack / Bus", "Slot 1 Trim (Utility \u2192 Gain)", "Routing & Bus"]
        if self.mode == "studiopro":
            if is_blank_project:
                return ["Folder / Track", "Bus Folder", "Pre-Insert Trim", "Routing & Color"]
            return ["Folder / Track", "Folder / Bus", "Pre-Insert Trim (InputFX / Mixtool)", "Routing & Bus"]
        if self.mode == "cubase":
            if is_blank_project:
                return ["Folder / Track", "Folder / Bus", "Pre-Gain (Channel Strip)", "Routing & Color"]
            return ["Folder / Track", "Folder / Bus", "Pre-Gain (Channel Strip)", "Routing & Bus"]
        if self.mode == "dawproject":
            if is_blank_project:
                return ["Folder / Track", "Submix Bus", "Slot 1 Trim (VST3)", "Output & Color"]
            return ["Folder / Track", "Bus Channel", "Slot 1 Trim (VST3)", "Output Routing"]
        if self.mode == "protools":
            if is_blank_project:
                return ["Folder / Track", "Input Bus", "Planned Group", "Output & Color"]
            return ["Folder / Track", "Input Bus", "Planned Group & VCA", "Output Routing"]
        return ["Folder / Track"]


_CAPABILITIES_BY_MODE: dict[str, DawUiCapabilities] = {
    "protools": DawUiCapabilities(
        mode="protools",
        display_name="Pro Tools",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Slot A",
        bus_plural="busses",
        default_gain_col_label="Clip Gain",
        strip_prefix="protools_strip_",
        config_section_prefix="daw_processors.protools.",
        write_safety_note="Atomic post-close .ptx write with rollback.",
        supports_blank_project=True,
    ),
    "dawproject": DawUiCapabilities(
        mode="dawproject",
        display_name="DAWproject",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Slot 1",
        bus_plural="buses",
        default_gain_col_label="Slot 1 Trim",
        strip_prefix="dawproject_strip_",
        config_section_prefix="daw_processors.dawproject.",
        write_safety_note="Atomic .dawproject ZIP export (template preserved).",
        supports_blank_project=True,
    ),
    "reaper": DawUiCapabilities(
        mode="reaper",
        display_name="REAPER",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Slot 1",
        bus_plural="buses",
        default_gain_col_label="Item Gain",
        strip_prefix="reaper_strip_",
        config_section_prefix="daw_processors.reaper.",
        write_safety_note="Atomic .rpp write + Media/ WAV staging.",
        supports_blank_project=True,
    ),
    "logic": DawUiCapabilities(
        mode="logic",
        display_name="Logic Pro",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Slot 1",
        bus_plural="buses",
        default_gain_col_label="Region Gain",
        strip_prefix="logic_strip_",
        config_section_prefix="daw_processors.logic.",
        write_safety_note="Atomic .logicx write + Media/Audio Files/ staging.",
        supports_blank_project=True,
    ),
    "studiopro": DawUiCapabilities(
        mode="studiopro",
        display_name="Fender Studio Pro",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Slot 1",
        bus_plural="buses",
        default_gain_col_label="Clip Gain",
        strip_prefix="studiopro_strip_",
        config_section_prefix="daw_processors.studiopro.",
        write_safety_note="Atomic .song write + Media/ WAV staging.",
        supports_blank_project=True,
    ),
    "cubase": DawUiCapabilities(
        mode="cubase",
        display_name="Cubase / Nuendo",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Pre-Gain",
        bus_plural="buses",
        default_gain_col_label="Clip Gain",
        strip_prefix="cubase_strip_",
        config_section_prefix="daw_processors.cubase.",
        write_safety_note="Atomic .cpr write + Audio/ WAV staging.",
        supports_blank_project=True,
    ),
    "basic": DawUiCapabilities(
        mode="basic",
        display_name="DAW",
        enriched_tree=False,
        supports_signal_flow=False,
        supports_strip_silence=False,
        slot_label="Slot 1",
        bus_plural="buses",
        default_gain_col_label="Clip Gain",
        strip_prefix="protools_strip_",
        config_section_prefix="daw_processors.protools.",
        write_safety_note="",
    ),
}


def daw_mode_for_processor(processor: Any) -> str:
    """Resolve canonical UI mode string from a DAW processor instance (or None)."""
    if processor is None:
        return "basic"
    pid = str(getattr(processor, "id", "") or "").lower()
    if pid.startswith("protools"):
        return "protools"
    if pid.startswith("dawproject"):
        return "dawproject"
    if pid.startswith("reaper"):
        return "reaper"
    if pid.startswith("logic"):
        return "logic"
    if pid.startswith("studiopro"):
        return "studiopro"
    if pid.startswith("cubase"):
        return "cubase"
    return "basic"


def capabilities_for_mode(mode: str | None) -> DawUiCapabilities:
    """Return ``DawUiCapabilities`` for a mode string (defaults to ``basic``)."""
    return _CAPABILITIES_BY_MODE.get((mode or "basic").strip().lower(), _CAPABILITIES_BY_MODE["basic"])


def capabilities_for_processor(processor: Any) -> DawUiCapabilities:
    """Return ``DawUiCapabilities`` for a DAW processor instance."""
    return capabilities_for_mode(daw_mode_for_processor(processor))


def coerce_gui_daw_config(flat: dict[str, Any]) -> dict[str, Any]:
    """Coerce hidden Pro Tools PTSL backend to ``offline_ptx`` for GUI runtime without mutating *flat*."""
    if not _protools_mod.PROTOOLS_PTSL_UI_ENABLED and flat.get("protools_transfer_backend") != "offline_ptx":
        return {**flat, "protools_transfer_backend": "offline_ptx"}
    return flat
