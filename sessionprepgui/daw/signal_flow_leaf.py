"""Pure-Python leaf-track metadata, 7-DAW label, and TIER 0 formatting helpers for Signal Flow."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any

from sessionpreplib.daw_processor import is_legacy_baked_prepared_track, is_repaired_transfer_track
from sessionpreplib.models import GAIN_STAGING_OFF, GAIN_STAGING_UNITY, SessionContext
from sessionpreplib.signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    planned_normalization_gains,
)

from ..theme import COLORS, FILE_COLOR_PEAK_CAPPED, FILE_COLOR_RMS_TARGET
from .capabilities import capabilities_for_mode

_TRIM_MODES: frozenset[str] = frozenset({GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY})
_CLIP_MODES: frozenset[str] = frozenset({GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_CLIP_UNITY})
_INACTIVE_LEAF_CLASSES: frozenset[str] = frozenset({"Skip", "Silent", "Noise Floor"})
_AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".m4a"})
TIER0_TOGGLE_ROLE = "__tier0_toggle__"
UNASSIGNED_LEAF_ROLE = "__unassigned_leaf__"


@dataclass(frozen=True, slots=True)
class LeafRenderContext:
    """Bundled display context for rendering TIER 0 table rows and Graph View leaf cards."""

    daw_mode: str = "protools"
    gain_mode: str = ""
    trim_plugin: str = ""
    rms_off: float = 0.0
    target_pk: float = -6.0
    staging_enabled: bool = True
    gain_staging_off: bool = False
    ignore_balance: bool = False
    leaf_shift_db: float = 0.0


@dataclass(frozen=True, slots=True)
class Tier0HeaderSpec:
    """Computed metrics for formatting the collapsible TIER 0 · AUDIO TRACKS header bar."""

    daw_mode: str
    gain_mode: str
    active_count: int
    unassigned_count: int
    peak_count: int
    rms_count: int
    ignore_balance: bool
    gain_staging_off: bool
    leaf_fader_shift_db: float
    max_leaf_spread_db: float


@dataclass(frozen=True, slots=True)
class LeafTrackMeta:
    """Enriched Phase 2/3 metadata for one Phase 3 manifest audio track shown in TIER 0 / Graph View."""

    daw_track_name: str
    output_filename: str
    channels: int = 2
    group: str = ""
    folder_name: str = ""
    assigned: bool = True
    is_repaired: bool = False
    strip_summary: str = ""
    governing_override: str | None = None
    classification: str = ""
    raw_peak_db: float | None = None
    raw_rms_db: float | None = None
    planned_pre_db: float = 0.0
    planned_fader_db: float = 0.0
    baked_gain_db: float = 0.0
    gain_staging_off: bool = False
    legacy_baked: bool = False


def safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def format_num(val: Any, *, signed: bool = False) -> str:
    fv = _opt_float(val)
    if fv is None:
        return "\u2014"
    if abs(fv) < 0.05:
        return "0.0"
    return f"{fv:+.1f}" if signed else f"{fv:.1f}"


def format_db(val: Any, *, signed: bool = False) -> str:
    fv = _opt_float(val)
    if fv is None:
        return "\u2014"
    if abs(fv) < 0.05:
        return "0.0 dB"
    return f"{fv:+.1f} dB" if signed else f"{fv:.1f} dB"


def _strip_audio_ext(name: str) -> str:
    low = name.lower()
    for ext in _AUDIO_EXTS:
        if low.endswith(ext):
            return low[: -len(ext)]
    return low


def lookup_leaf_meta(
    node_name: str,
    leaf_meta: Mapping[str, LeafTrackMeta] | None,
) -> LeafTrackMeta | None:
    """Resolve ``LeafTrackMeta`` for *node_name* tolerating known audio extensions and casing."""
    if not leaf_meta:
        return None
    hit = leaf_meta.get(node_name)
    if hit is not None:
        return hit
    low = node_name.lower()
    stripped = _strip_audio_ext(node_name)
    for key, meta in leaf_meta.items():
        if key.lower() == low or _strip_audio_ext(key) == stripped:
            return meta
    return None


def is_graph_gain_staging_off(graph_dict: Mapping[str, Any]) -> bool:
    """Return True when the Signal Flow graph itself was computed with Gain Staging set to Off."""
    ctx = graph_dict.get("preview_context")
    if isinstance(ctx, Mapping) and ctx.get("gain_staging_mode") is not None:
        return ctx.get("gain_staging_mode") == GAIN_STAGING_OFF
    val = graph_dict.get("balance_validation")
    if isinstance(val, Mapping) and str(val.get("summary") or "").startswith("Gain staging off"):
        nodes = graph_dict.get("nodes") or {}
        has_leaf_gain = any(
            isinstance(n, Mapping)
            and n.get("track_type") in ("Audio", "Instrument")
            and (
                abs(safe_float(n.get("clip_gain_db"))) >= 0.05
                or abs(safe_float(n.get("leaf_trim_db"))) >= 0.05
                or abs(safe_float(n.get("recommended_fader_db"))) >= 0.05
            )
            for n in nodes.values()
        )
        return not has_leaf_gain
    return False


def is_graph_unity_mode(graph_dict: Mapping[str, Any], gain_mode: str = "") -> bool:
    """Return True when the Signal Flow graph itself represents Unity-fader staging."""
    ctx = graph_dict.get("preview_context")
    if isinstance(ctx, Mapping) and ctx.get("gain_staging_mode") is not None:
        return ctx.get("gain_staging_mode") == GAIN_STAGING_UNITY
    val = graph_dict.get("balance_validation") or {}
    summary = str(val.get("summary") or "")
    return summary.startswith("Unity-fader staging") or gain_mode in ("clip_gain_unity", "trim_unity")


def graph_leaf_fader_shift_db(graph_dict: Mapping[str, Any]) -> float:
    """Return ``leaf_fader_shift_db`` from ``balance_validation`` with top-level fallback."""
    val = graph_dict.get("balance_validation")
    if isinstance(val, Mapping) and val.get("leaf_fader_shift_db") is not None:
        return safe_float(val.get("leaf_fader_shift_db"))
    return safe_float(graph_dict.get("leaf_fader_shift_db"))


def resolve_col3_header(daw_mode: str, gain_mode: str = "", trim_plugin: str = "") -> str:
    """Return the unified Col 3 header label for bus pre-insert trim and TIER 0 track gain."""
    mode = (daw_mode or "protools").strip().lower()
    gm = (gain_mode or "").strip().lower()
    tp = (trim_plugin or "").strip().lower()
    is_trim = gm in _TRIM_MODES
    is_clip = gm in _CLIP_MODES
    if mode == "cubase":
        return "Pre-Gain" if is_trim else "Pre-Gain / Clip"
    if mode == "dawproject":
        return "Slot 1 Trim / Clip" if is_clip else "Slot 1 Trim"
    if mode == "reaper":
        return "Slot 1 Trim" if is_trim else "Slot 1 Trim / Item"
    if mode == "logic":
        return "Slot 1 Trim" if is_trim else "Slot 1 Trim / Region"
    if mode == "studiopro":
        if is_trim:
            return "Pre-Insert Trim"
        return "Slot 1 / Clip" if tp == "mixtool" else "InputFX / Clip"
    if mode == "ardour":
        return "Input Trim" if is_trim else "Input Trim / Region"
    return "Slot A Trim" if is_trim else "Slot A Trim / Clip"


def is_leaf_inactive_class(node: Mapping[str, Any], meta: LeafTrackMeta | None) -> bool:
    """Return True when a leaf track is Skip, Silent, or Noise Floor (no active gain staging)."""
    cls = str(node.get("classification") or "")
    if cls in _INACTIVE_LEAF_CLASSES:
        return True
    if meta is not None:
        if meta.governing_override == "Skip" or meta.classification in _INACTIVE_LEAF_CLASSES:
            return True
    return False


def resolve_leaf_governing(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    *,
    gain_staging_off: bool = False,
) -> tuple[str, str, bool]:
    """Return ``(label, color_hex, bold)`` for a TIER 0 / Graph leaf node's Governs state."""
    cls = str(node.get("classification") or "")
    if cls == "Error" or node.get("non_finite_error") or (meta is not None and meta.classification == "Error"):
        return "Error", COLORS["problems"], True
    if gain_staging_off:
        return "\u2014", COLORS["dim"], False
    if is_leaf_inactive_class(node, meta):
        return "\u2014", COLORS["dim"], False
    gov = ""
    if meta is not None and meta.governing_override in ("Peak", "RMS"):
        gov = meta.governing_override
    elif meta is not None and meta.classification in ("Peak", "RMS"):
        gov = meta.classification
    else:
        raw_gov = str(node.get("governing") or "")
        if raw_gov in ("Peak", "RMS"):
            gov = raw_gov
    if gov == "Peak":
        return "Peak", FILE_COLOR_PEAK_CAPPED.name(), True
    if gov == "RMS":
        return "RMS", FILE_COLOR_RMS_TARGET.name(), True
    return "\u2014", COLORS["dim"], False


def resolve_leaf_in_levels(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
) -> tuple[float | None, float | None]:
    """Return ``(in_peak_db, in_rms_db)`` before clip/trim gain (post-bake for legacy baked WAVs)."""
    pk = _opt_float(node.get("pre_insert_peak_db"))
    rms = _opt_float(node.get("pre_insert_rms_db"))
    if pk is not None or rms is not None:
        return pk, rms
    pre_fdr_pk = _opt_float(node.get("pre_fader_peak_db"))
    pre_fdr_rms = _opt_float(node.get("pre_fader_rms_db"))
    if pre_fdr_pk is not None:
        pre_gain = safe_float(node.get("clip_gain_db")) + safe_float(node.get("leaf_trim_db"))
        return (
            round(pre_fdr_pk - pre_gain, 2),
            round(pre_fdr_rms - pre_gain, 2) if pre_fdr_rms is not None else None,
        )
    if meta is not None and (meta.raw_peak_db is not None or meta.raw_rms_db is not None):
        return meta.raw_peak_db, meta.raw_rms_db
    return None, None


def _trim_short_tag_for_leaf(daw_mode: str, trim_plugin: str) -> str:
    mode = (daw_mode or "protools").strip().lower()
    if mode == "cubase":
        return "Pre"
    if mode == "ardour":
        return "Trim"
    if mode == "studiopro":
        return "Mxt" if (trim_plugin or "").strip().lower() == "mixtool" else "InFX"
    return "S1"


def resolve_leaf_pre_gain(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    *,
    daw_mode: str = "protools",
    gain_mode: str = "",
    trim_plugin: str = "",
    gain_staging_off: bool = False,
) -> tuple[str, str, str, str, bool, str]:
    """Return ``(short_tag, short_val, table_text, color_hex, bold, tooltip)`` for a leaf's Col 3 / Graph pre-gain."""
    cls = str(node.get("classification") or "")
    if cls == "Error" or node.get("non_finite_error") or (meta is not None and meta.classification == "Error"):
        return "", "\u2014", "\u2014", COLORS["dim"], False, ""
    if gain_staging_off:
        return "Off", "0.0", "0.0 dB", COLORS["metadata"], False, "Gain staging is Off (0.0 dB)"
    if cls == "Silent" or (meta is not None and meta.classification == "Silent"):
        return "", "\u2014", "\u2014", COLORS["dim"], False, ""
    if is_leaf_inactive_class(node, meta):
        return "Skip", "0.0", "0.0 dB", COLORS["dim"], False, "Held at 0.0 dB"

    baked = safe_float(node.get("baked_gain_db"))
    cg = safe_float(node.get("clip_gain_db"))
    ltrim = safe_float(node.get("leaf_trim_db"))
    is_baked = (abs(baked) >= 0.05 and abs(cg) < 0.05 and abs(ltrim) < 0.05) or (
        meta is not None and meta.legacy_baked and abs(cg) < 0.05 and abs(ltrim) < 0.05
    )
    if is_baked:
        eff_baked = baked if abs(baked) >= 0.05 else (meta.baked_gain_db if meta else 0.0)
        tip = f"Gain baked into prepared WAV ({format_db(eff_baked, signed=True)}); In shows post-bake WAV level."
        return "Bk", "0.0", "0.0 dB (baked)", COLORS["metadata"], False, tip

    mode = (daw_mode or "protools").strip().lower()
    gm = (gain_mode or "").strip().lower()
    use_trim = abs(ltrim) >= 0.05 or (gm in _TRIM_MODES and abs(cg) < 0.05) or (
        mode == "dawproject" and gm not in _CLIP_MODES and abs(cg) < 0.05
    )
    if use_trim:
        tag = _trim_short_tag_for_leaf(mode, trim_plugin)
        sv = format_num(ltrim, signed=True)
        return tag, sv, f"{format_db(ltrim, signed=True)} ({tag})", FILE_COLOR_PEAK_CAPPED.name(), True, ""

    if mode == "reaper":
        tag = "IG"
    elif mode in ("logic", "ardour"):
        tag = "RG"
    else:
        tag = "CG"
    if mode == "logic":
        iv = int(round(cg))
        sv = "0" if iv == 0 else f"{iv:+d}"
        return tag, sv, f"{sv} dB ({tag})", FILE_COLOR_PEAK_CAPPED.name(), True, ""
    sv = format_num(cg, signed=True)
    return tag, sv, f"{format_db(cg, signed=True)} ({tag})", FILE_COLOR_PEAK_CAPPED.name(), True, ""


def _channel_label(channels: int | None, fmt: str = "") -> str:
    if channels == 1 or (channels is None and fmt == "Mono"):
        return "Mono"
    if channels == 2 or (channels is None and fmt == "Stereo"):
        return "Stereo"
    if channels is not None and channels > 0:
        return f"{channels}ch"
    return fmt


def format_leaf_notes(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    *,
    target_folder: str = "",
    unassigned: bool = False,
) -> str:
    """Build compact Feeders / Notes text for one TIER 0 leaf row."""
    parts: list[str] = []
    if node.get("non_finite_error"):
        parts.append(str(node["non_finite_error"]))
    if unassigned:
        parts.append("Unassigned")
    else:
        dest = (meta.folder_name if meta and meta.folder_name else target_folder) or ""
        if dest:
            parts.append(f"To {dest}")
    ch_txt = _channel_label(meta.channels if meta is not None else None, str(node.get("format") or ""))
    if ch_txt:
        parts.append(ch_txt)
    if meta is not None and meta.is_repaired:
        parts.append("[R] Repaired WAV")
    if meta is not None and meta.strip_summary:
        parts.append(f"Strip: {meta.strip_summary}")
    cls = str(node.get("classification") or "")
    if meta is not None and (meta.governing_override == "Skip" or meta.classification == "Skip"):
        parts.append("Skipped (0.0 dB)")
    elif cls == "Noise Floor" or (meta is not None and meta.classification == "Noise Floor"):
        parts.append("Noise floor (0.0 dB)")
    return " \u00b7 ".join(parts)


def build_tier0_heading(spec: Tier0HeaderSpec, *, collapsed: bool) -> str:
    """Format the collapsible TIER 0 · AUDIO TRACKS header bar text for expanded or collapsed state."""
    chevron = "\u25b8" if collapsed else "\u25be"
    track_lbl = capabilities_for_mode(spec.daw_mode).gain_column_label(spec.gain_mode)
    if spec.gain_staging_off:
        mode_part = "Gain Staging Off"
        bal_part = "0.0 dB"
    elif spec.ignore_balance:
        mode_part = f"{track_lbl} \u00b7 0 dB Faders"
        bal_part = "unity faders"
    else:
        mode_part = f"{track_lbl} + Inverse Fader"
        if abs(spec.leaf_fader_shift_db) >= 0.05:
            bal_part = f"each nets {format_db(spec.leaf_fader_shift_db, signed=True)} headroom shift"
        elif spec.max_leaf_spread_db > 0.15:
            bal_part = f"spread \u00b1{spec.max_leaf_spread_db:.1f} dB"
        else:
            bal_part = "each nets 0.0 dB"
    cnt_part = f"{spec.active_count} active"
    if spec.unassigned_count > 0:
        cnt_part += f", {spec.unassigned_count} unassigned"
    if collapsed:
        gov_bits: list[str] = []
        if spec.peak_count > 0:
            gov_bits.append(f"{spec.peak_count} Peak")
        if spec.rms_count > 0:
            gov_bits.append(f"{spec.rms_count} RMS")
        gov_bits.append(bal_part)
        inner = " \u00b7 ".join(gov_bits)
        return (
            f"{chevron} TIER 0 \u00b7 AUDIO TRACKS \u00b7 {mode_part} \u00b7 "
            f"{cnt_part} ({inner}) \u2014 click or press Space to expand"
        )
    return (
        f"{chevron} TIER 0 \u00b7 AUDIO TRACKS \u00b7 {mode_part} "
        f"({cnt_part} \u00b7 {bal_part} \u2014 click to collapse)"
    )


def _track_classification_summary(track: Any, src: Any) -> tuple[str | None, str, float | None, float | None]:
    live = src if src is not None else track
    override = getattr(live, "classification_override", None)
    if override not in ("Peak", "RMS", "Skip"):
        override = None
    src_pr = (src.processor_results or {}).get("bimodal_normalize") if src is not None else None
    pr = src_pr if src_pr is not None else (track.processor_results or {}).get("bimodal_normalize")
    data = pr.data if (pr is not None and isinstance(pr.data, Mapping)) else {}
    raw_pk = _opt_float(data.get("detected_peak_db"))
    raw_rms = _opt_float(data.get("detected_rms_db"))
    if getattr(live, "status", "OK") != "OK" or getattr(track, "status", "OK") != "OK":
        return override, "Error", raw_pk, raw_rms
    if override == "Skip" or (pr is not None and pr.classification == "Skip"):
        return override, "Skip", raw_pk, raw_rms
    if pr is not None and pr.classification in ("Silent", "Noise Floor", "Error"):
        return override, str(pr.classification), raw_pk, raw_rms
    if override in ("Peak", "RMS"):
        return override, override, raw_pk, raw_rms
    if pr is not None:
        if data.get("group_limited") and data.get("group_governing_constraint") in ("Peak", "RMS"):
            return None, str(data["group_governing_constraint"]), raw_pk, raw_rms
        gov = str(data.get("governing") or "")
        if gov in ("Peak", "RMS"):
            return None, gov, raw_pk, raw_rms
        if "Peak" in pr.classification:
            return None, "Peak", raw_pk, raw_rms
        if "RMS" in pr.classification:
            return None, "RMS", raw_pk, raw_rms
    return override, "", raw_pk, raw_rms


def build_leaf_track_metadata(
    session: SessionContext | None,
    dp_id: str,
    opts: Mapping[str, Any],
    get_strip_text: Callable[[str], str] | None = None,
) -> tuple[dict[str, LeafTrackMeta], tuple[LeafTrackMeta, ...]]:
    """Build assigned ``LeafTrackMeta`` map and ordered unassigned manifest list from *session*."""
    if session is None:
        return {}, ()
    dp_state = session.daw_state.get(dp_id) or {}
    assignments: Mapping[str, str] = dp_state.get("assignments") or {}
    folder_names = {
        str(f.get("id", "")): str(f.get("name", ""))
        for f in (dp_state.get("folders") or ())
        if isinstance(f, Mapping)
    }
    out_map = {t.filename: t for t in session.output_tracks}
    src_map = {t.filename: t for t in session.tracks}
    gs_off = str(opts.get("gain_staging_mode", session.effective_gain_staging_mode())) == GAIN_STAGING_OFF
    assigned_map: dict[str, LeafTrackMeta] = {}
    used_lc: set[str] = set()
    unassigned: list[LeafTrackMeta] = []

    for entry in session.transfer_manifest:
        out_tc = out_map.get(entry.output_filename)
        src_tc = src_map.get(entry.output_filename)
        ref_tc = out_tc if out_tc is not None else src_tc
        folder_id = assignments.get(entry.entry_id)
        is_assigned = bool(folder_id)
        folder_name = folder_names.get(str(folder_id), "") if is_assigned else ""
        strip_txt = get_strip_text(entry.entry_id) if get_strip_text is not None else ""
        override, cls_lbl, raw_pk, raw_rms = (
            _track_classification_summary(ref_tc, src_tc) if ref_tc is not None else (None, "", None, None)
        )
        repaired = bool(ref_tc is not None and is_repaired_transfer_track(session, ref_tc))
        legacy_baked = bool(ref_tc is not None and is_legacy_baked_prepared_track(session, ref_tc))
        fwd_db, fdr_db = planned_normalization_gains(session, ref_tc) if ref_tc is not None else (0.0, 0.0)
        channels = int(getattr(ref_tc, "channels", 2) or 2) if ref_tc is not None else 2
        meta = LeafTrackMeta(
            daw_track_name=(entry.daw_track_name or "").strip() or entry.output_filename,
            output_filename=entry.output_filename,
            channels=channels,
            group=str(entry.group or ""),
            folder_name=folder_name,
            assigned=is_assigned,
            is_repaired=repaired,
            strip_summary=strip_txt,
            governing_override=override,
            classification=cls_lbl,
            raw_peak_db=raw_pk,
            raw_rms_db=raw_rms,
            planned_pre_db=0.0 if (gs_off or legacy_baked) else fwd_db,
            planned_fader_db=0.0 if gs_off else fdr_db,
            baked_gain_db=fwd_db if legacy_baked else 0.0,
            gain_staging_off=gs_off,
            legacy_baked=legacy_baked,
        )
        if is_assigned:
            key = meta.daw_track_name
            if key.lower() in used_lc:
                idx = 2
                while f"{key}_{idx}".lower() in used_lc:
                    idx += 1
                key = f"{key}_{idx}"
            used_lc.add(key.lower())
            assigned_map[key] = meta
        else:
            unassigned.append(meta)
    return assigned_map, tuple(unassigned)


def build_unassigned_leaf_node(meta: LeafTrackMeta, *, use_trim: bool = False) -> dict[str, Any]:
    """Synthesize a display-only leaf node dict for an unassigned manifest track."""
    pre_db = 0.0 if (meta.gain_staging_off or meta.legacy_baked) else meta.planned_pre_db
    fdr_db = 0.0 if meta.gain_staging_off else meta.planned_fader_db
    in_pk, in_rms = meta.raw_peak_db, meta.raw_rms_db
    ins_pk = round(in_pk + pre_db, 2) if in_pk is not None else None
    ins_rms = round(in_rms + pre_db, 2) if in_rms is not None else None
    out_pk = round(ins_pk + fdr_db, 2) if ins_pk is not None else None
    out_rms = round(ins_rms + fdr_db, 2) if ins_rms is not None else None
    return {
        "track_name": meta.daw_track_name,
        "track_type": "Audio",
        "format": "Mono" if meta.channels == 1 else "Stereo",
        "classification": meta.classification or "Silent",
        "governing": meta.classification if meta.classification in ("Peak", "RMS") else None,
        "pre_insert_peak_db": in_pk,
        "pre_insert_rms_db": in_rms,
        "pre_fader_peak_db": ins_pk,
        "pre_fader_rms_db": ins_rms,
        "post_fader_peak_db": out_pk,
        "post_fader_rms_db": out_rms,
        "clip_gain_db": 0.0 if use_trim else pre_db,
        "leaf_trim_db": pre_db if use_trim else 0.0,
        "baked_gain_db": meta.baked_gain_db,
        "recommended_fader_db": fdr_db,
        "net_gain_delta_db": round(meta.baked_gain_db + pre_db + fdr_db, 2),
    }
