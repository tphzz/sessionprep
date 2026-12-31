"""Declarative per-DAW UI capabilities for Phase 3 Session Assembly views and controllers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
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

    mode: str  # "protools" | "dawproject" | "reaper" | "logic" | "studiopro" | "cubase" | "ardour" | "basic"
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
        if self.mode == "ardour":
            if m in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY):
                return "Input Trim"
            return "Region Gain"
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
        if self.mode == "ardour":
            return ["Group / Bus / Track", "Bus / Role", "Input Trim (Built-in)", col3]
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
    "ardour": DawUiCapabilities(
        mode="ardour",
        display_name="Ardour",
        enriched_tree=True,
        supports_signal_flow=True,
        supports_strip_silence=True,
        slot_label="Input Trim",
        bus_plural="buses",
        default_gain_col_label="Region Gain",
        strip_prefix="ardour_strip_",
        config_section_prefix="daw_processors.ardour.",
        write_safety_note="Atomic .ardour write + interchange/ WAV staging.",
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
    if pid.startswith("ardour"):
        return "ardour"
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
    "ardour_apply_trim_gain",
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


SIGNAL_FLOW_STALE_LABELS: dict[str, str] = {
    "gain_staging_mode": "Gain Staging mode changed",
    "gain_mode": "Track Gain Method changed",
    "routing": "Track routing changed",
    "track_gains": "Track gains or repairs changed",
    "daw_config": "DAW or analysis settings changed",
    "template": "DAW template changed",
    "overrides": "Bus fader overrides changed",
    "bus_outliers": "Bus outlier selections changed",
    "external": "Session state changed",
}

_DAW_CONFIG_CONTEXT_KEYS: tuple[str, ...] = (
    "daw_mode",
    "trim_plugin",
    "apply_trim_gain",
    "fader_ceiling_db",
    "auto_route",
    "cleanup_enabled",
    "is_blank_project",
    "target_peak",
    "target_rms",
    "max_gain_db",
    "fader_headroom_mode",
    "fader_headroom_db",
    "fader_post_headroom_enabled",
    "fader_post_max_peak_db",
    "fader_rebalance_mode",
    "fader_outlier_headroom_db",
    "fader_rebalance_outlier_relax",
    "fader_strict_bus_relaxation",
    "_rebalance_solver_mode",
    "anchor",
    "phase3_specs_fingerprint",
    "dbfs_convention",
    "window",
    "stereo_mode",
    "gate_relative_db",
    "rms_anchor",
    "rms_percentile",
    "pan_law_db",
    "auto_group_folders",
    "link_template_vcas",
    "group_type",
)


def hash_canonical_json(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest for JSON-serializable *payload*."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_routing_fingerprint(
    assignments: Mapping[str, str] | None,
    folders: Sequence[Mapping[str, Any]] | None,
) -> str:
    """Hash folder assignments and folder topology (excluding commutative intra-folder track order)."""
    assign_pairs = sorted(
        (str(k), str(v))
        for k, v in (assignments or {}).items()
        if k is not None and v is not None
    )
    folder_rows = sorted(
        (
            str(f.get("id", "")),
            str(f.get("name", "")),
            "" if f.get("parent_id") is None else str(f.get("parent_id")),
            str(f.get("folder_type", f.get("track_type", ""))),
        )
        for f in (folders or ())
        if isinstance(f, Mapping)
    )
    return hash_canonical_json({"assignments": assign_pairs, "folders": folder_rows})


def _repair_recipe_tuple(recipe: Any) -> tuple[bool, float | None, bool]:
    if recipe is None:
        return (False, None, False)
    lc = getattr(recipe, "low_cut_hz", None)
    lc_val = round(float(lc), 2) if (lc is not None and math.isfinite(float(lc))) else None
    return (bool(getattr(recipe, "dc_remove", False)), lc_val, bool(getattr(recipe, "ultrasonic", False)))


def _resolve_live_source_tracks(
    session: Any,
    track: Any,
    src_map: Mapping[str, Any],
) -> list[Any]:
    """Return live ``session.tracks`` source instance(s) feeding *track* (including topology sources)."""
    sources: list[Any] = []
    seen: set[int] = set()
    topo = getattr(session, "topology", None)
    for topo_entry in (getattr(topo, "entries", None) or ()):
        if getattr(topo_entry, "output_filename", None) != track.filename:
            continue
        for src_spec in (getattr(topo_entry, "sources", None) or ()):
            st = src_map.get(getattr(src_spec, "input_filename", ""))
            if st is not None and id(st) not in seen:
                sources.append(st)
                seen.add(id(st))
    if sources:
        return sources
    direct = src_map.get(track.filename)
    return [direct] if direct is not None else [track]


def _raw_track_gain_state(session: Any, track: Any, primary_source: Any) -> tuple[float, float, bool]:
    """Return ``(forward_gain_db, raw_fader_offset_db, active)`` preferring live source results."""
    proc_id = "bimodal_normalize"
    cfg = getattr(session, "config", None) or {}
    enabled = bool(cfg.get(f"{proc_id}_enabled", True))
    skipped = proc_id in (getattr(track, "processor_skip", None) or ()) or proc_id in (
        getattr(primary_source, "processor_skip", None) or ()
    )
    res_map = getattr(track, "processor_results", None) or {}
    src_res = getattr(primary_source, "processor_results", None) or {}
    result = res_map.get(proc_id) or src_res.get(proc_id)
    if result is not None:
        cls = str(getattr(result, "classification", "") or "")
        if enabled and not skipped and not getattr(result, "error", None) and cls not in ("Silent", "Skip", "Error", "Noise Floor"):
            gain = float(getattr(result, "gain_db", 0.0))
            data = getattr(result, "data", None) or {}
            fader = float(data.get("fader_offset", -gain))
            if math.isfinite(gain) and math.isfinite(fader):
                return round(gain, 4), round(fader, 4), True
        return 0.0, 0.0, False
    manual = getattr(primary_source, "manual_gain_db", None)
    if manual is None:
        manual = getattr(track, "manual_gain_db", None)
    if manual is not None and math.isfinite(float(manual)):
        g = round(float(manual), 4)
        return g, round(-g, 4), True
    return 0.0, 0.0, False


def _single_source_gain_tuple(session: Any, track: Any, source: Any) -> tuple[Any, ...]:
    """Return strictly mode-independent gain/override inputs from live *source* (falling back to *track*)."""
    proc_id = "bimodal_normalize"
    cfg = getattr(session, "config", None) or {}
    enabled = bool(cfg.get(f"{proc_id}_enabled", True))
    skipped = proc_id in (getattr(track, "processor_skip", None) or ()) or proc_id in (
        getattr(source, "processor_skip", None) or ()
    )
    src_res = getattr(source, "processor_results", None) or {}
    res_map = getattr(track, "processor_results", None) or {}
    # Prefer live session.tracks source result because gain_staging does not copy
    # gain_db_individual / classification / overrides back onto output_tracks copies.
    result = src_res.get(proc_id) or res_map.get(proc_id)
    indiv_gain: float | None = None
    cls_str = ""
    if result is not None:
        cls_str = str(getattr(result, "classification", "") or "")
        data = getattr(result, "data", None) or {}
        raw_indiv = data.get("gain_db_individual", getattr(result, "gain_db", 0.0))
        try:
            fv = float(raw_indiv)
            indiv_gain = round(fv, 4) if math.isfinite(fv) else None
        except (TypeError, ValueError):
            indiv_gain = None
    manual = getattr(source, "manual_gain_db", None)
    if manual is None:
        manual = getattr(track, "manual_gain_db", None)
    manual_r = round(float(manual), 4) if (manual is not None and math.isfinite(float(manual))) else None
    cls_ov = getattr(source, "classification_override", None) or getattr(track, "classification_override", None)
    anchor_ov = getattr(source, "rms_anchor_override", None) or getattr(track, "rms_anchor_override", None)
    out_ov = getattr(source, "rebalance_outlier_override", None)
    if out_ov is None:
        out_ov = getattr(track, "rebalance_outlier_override", None)
    group = getattr(source, "group", None) or getattr(track, "group", None) or ""
    linked_groups = cfg.get("_gain_linked_groups")
    group_linked = bool(group) and (linked_groups is None or group in linked_groups)
    return (
        str(getattr(source, "filename", "")),
        enabled,
        skipped,
        cls_str,
        indiv_gain,
        manual_r,
        cls_ov,
        anchor_ov,
        out_ov,
        str(group),
        group_linked,
        _repair_recipe_tuple(getattr(source, "repair_recipe", None)),
    )


def _file_stat_pair(filepath: str) -> tuple[int, int] | None:
    if not filepath:
        return None
    try:
        st = os.stat(filepath)
    except OSError:
        return None
    return int(st.st_mtime_ns), int(st.st_size)


def _resolved_media_fingerprint(session: Any, tc: Any) -> tuple[str, tuple[int, int] | None, float, str]:
    """Safely fingerprint resolved transfer audio without raising on pending/stale repairs or missing WAVs."""
    from sessionpreplib.daw_processor import resolve_transfer_audio

    try:
        media = resolve_transfer_audio(session, tc)
    except ValueError as exc:
        fallback_path = str(getattr(tc, "processed_filepath", None) or getattr(tc, "filepath", None) or "")
        norm_fb = os.path.normcase(os.path.realpath(fallback_path)) if fallback_path else ""
        raw_fdr = getattr(tc, "prepared_fader_db", None)
        fdr_val = round(float(raw_fdr), 4) if (raw_fdr is not None and math.isfinite(float(raw_fdr))) else 0.0
        return norm_fb, _file_stat_pair(fallback_path), fdr_val, f"resolve_error:{exc}"
    norm_media = os.path.normcase(os.path.realpath(media.filepath)) if media.filepath else ""
    return norm_media, _file_stat_pair(media.filepath), round(float(media.fader_db), 4), ""


def build_tracks_fingerprints(
    session: Any, assignments: Mapping[str, str] | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return per-track ``(effective_hashes, mode_independent_source_hashes)`` for assigned tracks."""
    if session is None or not assignments:
        return {}, {}
    from sessionpreplib.daw_processor import is_legacy_baked_prepared_track

    out_map = {t.filename: t for t in (getattr(session, "output_tracks", None) or ())}
    src_map = {t.filename: t for t in (getattr(session, "tracks", None) or ())}
    manifest_map = {e.entry_id: e for e in (getattr(session, "transfer_manifest", None) or ())}
    eff_hashes: dict[str, str] = {}
    src_hashes: dict[str, str] = {}
    for entry_id in sorted(assignments):
        entry = manifest_map.get(entry_id)
        if entry is None:
            eff_hashes[entry_id] = hash_canonical_json([entry_id, None])[:16]
            src_hashes[entry_id] = eff_hashes[entry_id]
            continue
        tc = out_map.get(entry.output_filename) or src_map.get(entry.output_filename)
        if tc is None:
            eff_hashes[entry_id] = hash_canonical_json([entry_id, entry.output_filename, None])[:16]
            src_hashes[entry_id] = eff_hashes[entry_id]
            continue
        sources = _resolve_live_source_tracks(session, tc, src_map)
        primary_src = tc if len(sources) > 1 else sources[0]
        fwd, raw_fdr, active = _raw_track_gain_state(session, tc, primary_src)
        is_baked = bool(is_legacy_baked_prepared_track(session, tc))
        norm_media, stat_pair, media_fdr, resolve_err = _resolved_media_fingerprint(session, tc)
        tc_recipe = _repair_recipe_tuple(getattr(tc, "repair_recipe", None))
        src_tuples = [_single_source_gain_tuple(session, tc, s) for s in sources]
        applied = sorted(str(p) for p in (getattr(tc, "applied_processors", None) or ()))
        has_repairs = any(t[0] or t[1] is not None or t[2] for t in (tc_recipe, *(st[-1] for st in src_tuples)))
        prep_state = str(getattr(session, "prepare_state", "")) if (has_repairs or getattr(tc, "processed_filepath", None)) else ""
        daw_name = str(getattr(entry, "daw_track_name", ""))
        eff_hashes[entry_id] = hash_canonical_json([
            entry_id, entry.output_filename, daw_name, fwd, raw_fdr, active, is_baked,
            norm_media, stat_pair, media_fdr, resolve_err, tc_recipe, src_tuples, applied, prep_state,
        ])[:16]
        src_hashes[entry_id] = hash_canonical_json([
            entry_id, entry.output_filename, daw_name, src_tuples, is_baked,
            norm_media, stat_pair, resolve_err, tc_recipe, applied, prep_state,
        ])[:16]
    return eff_hashes, src_hashes


def build_tracks_fingerprint(session: Any, assignments: Mapping[str, str] | None) -> str:
    """Hash effective track gains, resolved media stats, and repair state for assigned tracks."""
    return hash_canonical_json(build_tracks_fingerprints(session, assignments)[0])


def build_overrides_fingerprint(
    overrides: Mapping[str, Any] | None,
    *,
    stage_bus_faders: bool = True,
) -> str:
    """Hash active manual bus fader overrides (empty digest when bus staging is disabled)."""
    if not stage_bus_faders or not overrides:
        return hash_canonical_json([])
    items: list[list[Any]] = []
    for name, val in overrides.items():
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            items.append([str(name).lower(), round(fv, 1)])
    items.sort(key=lambda row: row[0])
    return hash_canonical_json(items)


def graph_has_full_fingerprints(graph_dict: Mapping[str, Any] | None) -> bool:
    """Return True when *graph_dict* carries modern routing and track-gain fingerprints."""
    if not isinstance(graph_dict, Mapping):
        return False
    saved_ctx = graph_dict.get("preview_context")
    return (
        isinstance(saved_ctx, Mapping)
        and "routing_fingerprint" in saved_ctx
        and "tracks_fingerprint" in saved_ctx
    )


def _method_from_context(ctx: Mapping[str, Any]) -> str:
    explicit = str(ctx.get("track_gain_method") or "").strip().lower()
    if explicit:
        return explicit
    gm = str(ctx.get("gain_mode") or "").strip().lower()
    if gm in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY):
        return "trim"
    if gm in (GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_CLIP_UNITY):
        return "clip_gain"
    return ""


def _tracks_context_changed(
    saved_ctx: Mapping[str, Any],
    current_ctx: Mapping[str, Any],
    *,
    gs_changed: bool,
) -> bool:
    rebalance_cfg_changed = any(
        k in saved_ctx and saved_ctx.get(k) != current_ctx.get(k)
        for k in (
            "fader_ceiling_db",
            "fader_headroom_mode",
            "fader_headroom_db",
            "fader_post_headroom_enabled",
            "fader_post_max_peak_db",
            "fader_rebalance_mode",
            "fader_outlier_headroom_db",
            "fader_rebalance_outlier_relax",
            "fader_strict_bus_relaxation",
            "_rebalance_solver_mode",
        )
    )
    use_source = (gs_changed or rebalance_cfg_changed) and "tracks_source_hashes" in saved_ctx
    key = "tracks_source_hashes" if use_source else "tracks_fingerprint"
    saved_val = saved_ctx.get(key)
    cur_val = current_ctx.get(key)
    if saved_val is None:
        return False
    if isinstance(saved_val, Mapping) and isinstance(cur_val, Mapping):
        common = saved_val.keys() & cur_val.keys()
        return any(saved_val[eid] != cur_val[eid] for eid in common)
    return saved_val != cur_val


def signal_flow_staleness_reasons(
    graph_dict: dict[str, Any] | None,
    current_ctx: Mapping[str, Any],
) -> list[str]:
    """Return ordered stale reason keys comparing *graph_dict*'s ``preview_context`` against *current_ctx*."""
    if not isinstance(graph_dict, dict):
        return []
    saved_ctx = graph_dict.get("preview_context")
    if not isinstance(saved_ctx, Mapping):
        legacy = signal_flow_mode_mismatch_reason(
            graph_dict,
            gain_staging_mode=str(current_ctx.get("gain_staging_mode", "")),
            gain_mode=str(current_ctx.get("gain_mode", "")),
            stage_bus_faders=bool(current_ctx.get("stage_bus_faders", True)),
        )
        return [legacy] if legacy else []
    reasons: list[str] = []
    saved_gs = str(saved_ctx.get("gain_staging_mode", ""))
    cur_gs = str(current_ctx.get("gain_staging_mode", ""))
    gs_changed = saved_gs != cur_gs
    if gs_changed:
        reasons.append("gain_staging_mode")
    saved_method, cur_method = _method_from_context(saved_ctx), _method_from_context(current_ctx)
    if (saved_method and cur_method and saved_method != cur_method) or (
        not gs_changed and saved_ctx.get("gain_mode") != current_ctx.get("gain_mode")
    ):
        reasons.append("gain_mode")
    if "routing_fingerprint" in saved_ctx and saved_ctx.get("routing_fingerprint") != current_ctx.get("routing_fingerprint"):
        reasons.append("routing")
    if _tracks_context_changed(saved_ctx, current_ctx, gs_changed=gs_changed):
        reasons.append("track_gains")
    stage_changed = (
        saved_gs != "off"
        and cur_gs != "off"
        and "stage_bus_faders" in saved_ctx
        and saved_ctx.get("stage_bus_faders") != current_ctx.get("stage_bus_faders")
    )
    if stage_changed or any(k in saved_ctx and saved_ctx.get(k) != current_ctx.get(k) for k in _DAW_CONFIG_CONTEXT_KEYS):
        reasons.append("daw_config")
    if "template_signature" in saved_ctx and saved_ctx.get("template_signature") != current_ctx.get("template_signature"):
        reasons.append("template")
    if (
        "overrides_fingerprint" in saved_ctx
        and saved_gs != "off"
        and cur_gs != "off"
        and bool(saved_ctx.get("stage_bus_faders", True))
        and bool(current_ctx.get("stage_bus_faders", True))
        and saved_ctx.get("overrides_fingerprint") != current_ctx.get("overrides_fingerprint")
    ):
        reasons.append("overrides")
    if (
        "bus_outlier_overrides_fingerprint" in saved_ctx
        and saved_gs != "off"
        and cur_gs != "off"
        and bool(saved_ctx.get("stage_bus_faders", True))
        and bool(current_ctx.get("stage_bus_faders", True))
        and saved_ctx.get("bus_outlier_overrides_fingerprint") != current_ctx.get("bus_outlier_overrides_fingerprint")
    ):
        reasons.append("bus_outliers")
    return reasons


def format_stale_reasons_short(reasons: Sequence[str]) -> str:
    """Format canonical stale reason keys into a concise inline summary string."""
    labels: list[str] = []
    for key in reasons:
        lbl = SIGNAL_FLOW_STALE_LABELS.get(key)
        if lbl and lbl not in labels:
            labels.append(lbl)
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]}; {labels[1]}"
    return f"{labels[0]} (+{len(labels) - 1} more)"
