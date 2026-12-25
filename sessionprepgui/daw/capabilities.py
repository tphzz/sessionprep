"""Declarative per-DAW UI capabilities for Phase 3 Session Assembly views and controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sessionpreplib.daw_processors.config_specs import effective_protools_ptsl_ui_enabled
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
        """Return unified 4-column folder tree headers matching the active DAW family."""
        col3 = "Routing & Color" if is_blank_project else "Routing & Status"
        if self.mode == "reaper":
            col2 = "Slot 1 Trim (JSFX)" if is_blank_project else "Slot 1 Trim (JSFX / VST3)"
            return ["Folder / Track", "Bus / Role", col2, col3]
        if self.mode == "logic":
            return ["Stack / Track", "Bus / Role", "Slot 1 Trim (Utility \u2192 Gain)", col3]
        if self.mode == "studiopro":
            col2 = "Pre-Insert Trim" if is_blank_project else "Pre-Insert Trim (Input Trim / Mixtool)"
            return ["Folder / Track", "Bus / Role", col2, col3]
        if self.mode == "cubase":
            return ["Folder / Track", "Bus / Role", "Pre-Gain (Channel Strip)", col3]
        if self.mode == "dawproject":
            return ["Folder / Track", "Bus / Role", "Slot 1 Trim (VST3)", col3]
        if self.mode == "protools":
            col2 = "Planned Group" if is_blank_project else "Planned Group & VCA"
            return ["Folder / Track", "Bus / Role", col2, col3]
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


_HIDDEN_ALWAYS_TRUE_TRIM_KEYS: tuple[str, ...] = (
    "dawproject_apply_trim_gain",
    "reaper_apply_trim_gain",
    "logic_apply_trim_gain",
    "studiopro_apply_trim_gain",
    "cubase_apply_trim_gain",
)

_HIDDEN_DEFAULT_PAN_LAW_DB: dict[str, float] = {
    "protools_pan_law_db": -3.0,
    "reaper_pan_law_db": 0.0,
    "logic_pan_law_db": -3.0,
}


def coerce_gui_daw_config(flat: dict[str, Any]) -> dict[str, Any]:
    """Coerce hidden GUI-retired DAW flags (PTSL, apply_trim_gain, auto-detected pan laws) without mutating *flat*."""
    updates: dict[str, Any] = {}
    if not effective_protools_ptsl_ui_enabled() and flat.get("protools_transfer_backend") != "offline_ptx":
        updates["protools_transfer_backend"] = "offline_ptx"
    for key in _HIDDEN_ALWAYS_TRUE_TRIM_KEYS:
        if flat.get(key) is False:
            updates[key] = True
    for key, default_db in _HIDDEN_DEFAULT_PAN_LAW_DB.items():
        if key in flat and flat.get(key) != default_db:
            updates[key] = default_db
    return {**flat, **updates} if updates else flat


_PRESERVE_MIX_SUMMARY_PREFIXES: tuple[str, ...] = (
    "File-level balance verified",
    "Balance converged via",
    "Could not converge",
    "Balance spread",
)


def signal_flow_mode_mismatch_reason(
    graph_dict: dict[str, Any] | None,
    *,
    gain_staging_mode: str,
    gain_mode: str = "",
    stage_bus_faders: bool = True,
) -> str | None:
    """Return ``'gain_staging_mode'``, ``'gain_mode'``, or ``None`` for a cached Signal Flow graph.

    Uses the stamped ``preview_context`` when available, falling back to unambiguous
    mode-specific ``balance_validation.summary`` prefixes for legacy ``.spsession`` files
    (never falsely flagging shared status summaries such as ``blocked`` or ``caveat``).
    """
    if not isinstance(graph_dict, dict):
        return None
    saved_ctx = graph_dict.get("preview_context")
    if isinstance(saved_ctx, dict):
        if saved_ctx.get("gain_staging_mode") != gain_staging_mode:
            return "gain_staging_mode"
        if gain_mode and saved_ctx.get("gain_mode") != gain_mode:
            return "gain_mode"
        return None
    val = graph_dict.get("balance_validation") or {}
    summary = str(val.get("summary") or "")
    if summary.startswith("Unity-fader staging"):
        return "gain_staging_mode" if gain_staging_mode != "unity" else None
    if summary.startswith("Gain staging off"):
        if gain_staging_mode == "preserve_mix" or (gain_staging_mode == "unity" and stage_bus_faders):
            return "gain_staging_mode"
        return None
    if summary.startswith(_PRESERVE_MIX_SUMMARY_PREFIXES):
        return "gain_staging_mode" if gain_staging_mode != "preserve_mix" else None
    return None
