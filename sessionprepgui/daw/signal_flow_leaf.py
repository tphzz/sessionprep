"""Pure-Python leaf-track metadata, 7-DAW label, and TIER 0 formatting helpers for Signal Flow."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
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

_CUT_PALETTE: tuple[tuple[str, str, str], ...] = (
    ("#78b7ff", "#1c2634", "#2e5078"),  # C0: blue
    ("#44cccc", "#182b2e", "#2a5c62"),  # C1: teal
    ("#cc77ff", "#291d36", "#563578"),  # C2: violet
    ("#66cc99", "#192d24", "#2c5e48"),  # C3: mint
    ("#e5a44d", "#2f2616", "#6a4f1f"),  # C4: warm amber
)


def cut_badge_style(label: str) -> tuple[str, str, str, str]:
    """Return ``(text, fg_hex, bg_hex, border_hex)`` for a topological cut badge label."""
    raw = str(label or "").strip()
    if not raw or raw == "\u2014":
        return "\u2014", COLORS["dim"], "", ""
    if raw == "Term":
        return "Term", "#ffaa00", "#2f2616", "#6a4f1f"
    if raw == "Exempt":
        return "Exempt", "#9aa4b0", "#24272c", "#424852"
    base, sep, suffix = raw.partition("\u00b7")
    if base.startswith("C") and base[1:].isdigit():
        idx = int(base[1:])
        fg, bg, bdr = _CUT_PALETTE[idx % len(_CUT_PALETTE)]
        if sep and suffix in ("Pass", "Lock"):
            return raw, fg, "#24272c", "#48505a"
        return raw, fg, bg, bdr
    return raw, "#9aa4b0", "#24272c", "#48505a"


def resolve_node_cut_badge(node: Mapping[str, Any]) -> str:
    """Resolve the concise cut badge text for any Signal Flow node dict."""
    lbl = str(node.get("cut_display_label") or "").strip()
    if lbl:
        return lbl
    if node.get("is_terminal"):
        return "Term"
    if node.get("is_post_terminal"):
        return "Exempt"
    out_id = str(node.get("out_cut_id") or "").strip()
    if out_id:
        return f"{out_id}\u00b7Lock" if node.get("is_cut_locked") else out_id
    return "\u2014"


def build_v13_accounting_lines(node: Mapping[str, Any]) -> list[str]:
    """Build separate Relax / QuantAtten / Shortfall / Spread diagnostic lines when nonzero."""
    lines: list[str] = []
    relax = safe_float(node.get("relaxation_db"))
    if relax >= 0.01:
        unrel = _opt_float(node.get("unrelaxed_pre_gain_db"))
        extra = f" (unrelaxed {format_db(unrel, signed=True)})" if unrel is not None else ""
        lines.append(f"Relax: +{relax:.2f} dB{extra}")
    q_atten = safe_float(node.get("quantization_attenuation_db"))
    if abs(q_atten) >= 0.01:
        lines.append(f"QuantAtten: {q_atten:+.2f} dB")
    shortfall = safe_float(node.get("ride_room_shortfall_db"))
    if shortfall >= 0.01:
        lines.append(f"Shortfall: {shortfall:.2f} dB (ride room reduced)")
    lo = _opt_float(node.get("path_delta_min_db"))
    hi = _opt_float(node.get("path_delta_max_db"))
    if lo is not None and hi is not None and (hi - lo) >= 0.01:
        lines.append(f"Spread: {hi - lo:.2f} dB ({lo:+.2f}..{hi:+.2f} dB)")
    return lines


@dataclass(frozen=True, slots=True)
class Tier0ShiftSummary:
    """Resolved uniform Phase 2 + Phase 3 TIER 0 fader shift provenance from graph_dict."""

    phase2_rebalance_shift_db: float = 0.0
    phase2_anchor_offset_db: float = 0.0
    phase3_leaf_shift_db: float = 0.0
    total_uniform_shift_db: float = 0.0
    rebalance_mode: str = ""
    driver_tracks: tuple[str, ...] = ()
    outlier_tracks: tuple[str, ...] = ()
    relaxed_outlier_tracks: tuple[str, ...] = ()
    anchor_track: str = ""
    target_max_fader_db: float | None = None
    outlier_fader_cap_db: float | None = None
    rebalance_unit_count: int = 0
    inferred_from_legacy_leaves: bool = False

    @property
    def is_shifted(self) -> bool:
        return abs(self.total_uniform_shift_db) >= 0.05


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
    shift_summary: Tier0ShiftSummary = Tier0ShiftSummary()
    fader_ceiling_db: float = 12.0
    headroom_mode: str = "auto_balanced"
    fader_headroom_db: float = 8.0
    max_balance_spread_db: float | None = None
    post_headroom_enabled: bool = True
    post_max_peak_db: float = -1.0
    post_headroom_bindings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def resolve_post_headroom_context(
    graph_dict: Mapping[str, Any],
) -> tuple[bool, float, dict[str, dict[str, Any]]]:
    """Resolve ``(enabled, max_peak_db, bindings_by_cut)`` from *graph_dict*."""
    val = graph_dict.get("balance_validation") if isinstance(graph_dict, Mapping) else None
    pctx = graph_dict.get("preview_context") if isinstance(graph_dict, Mapping) else None
    raw_en = (
        graph_dict.get("post_headroom_enabled")
        if (isinstance(graph_dict, Mapping) and "post_headroom_enabled" in graph_dict)
        else (
            val.get("post_headroom_enabled")
            if (isinstance(val, Mapping) and "post_headroom_enabled" in val)
            else (pctx.get("fader_post_headroom_enabled") if isinstance(pctx, Mapping) else True)
        )
    )
    enabled = True if raw_en is None else bool(raw_en)
    raw_pk = (
        graph_dict.get("post_max_peak_db")
        if (isinstance(graph_dict, Mapping) and graph_dict.get("post_max_peak_db") is not None)
        else (
            val.get("post_max_peak_db")
            if (isinstance(val, Mapping) and val.get("post_max_peak_db") is not None)
            else (pctx.get("fader_post_max_peak_db") if isinstance(pctx, Mapping) else -1.0)
        )
    )
    pk_val = _opt_float(raw_pk)
    max_pk = -1.0 if pk_val is None else pk_val
    raw_b = (
        graph_dict.get("post_headroom_bindings")
        if (isinstance(graph_dict, Mapping) and isinstance(graph_dict.get("post_headroom_bindings"), Mapping))
        else (val.get("post_headroom_bindings") if isinstance(val, Mapping) else None)
    )
    bindings = (
        {str(k): dict(v) for k, v in raw_b.items() if isinstance(v, Mapping)}
        if isinstance(raw_b, Mapping) else {}
    )
    return enabled, max_pk, bindings


def resolve_graph_headroom_context(
    graph_dict: Mapping[str, Any],
    daw_mode: str,
    *,
    fallback_ceiling: float | None = None,
) -> tuple[float, str, float, float | None]:
    """Resolve ``(fader_ceiling_db, headroom_mode, fader_headroom_db, max_balance_spread_db)`` from *graph_dict*."""
    mode_low = (daw_mode or "protools").strip().lower()
    default_ceil = (
        fallback_ceiling
        if fallback_ceiling is not None
        else (6.0 if mode_low in ("cubase", "logic", "dawproject", "ardour") else (10.0 if mode_low == "studiopro" else 12.0))
    )
    pctx = graph_dict.get("preview_context") if isinstance(graph_dict, Mapping) else None
    val = graph_dict.get("balance_validation") if isinstance(graph_dict, Mapping) else None
    raw_ceil = pctx.get("fader_ceiling_db") if isinstance(pctx, Mapping) else None
    ceil_val = _opt_float(raw_ceil)
    eff_ceil = ceil_val if (ceil_val is not None and ceil_val > 0.0) else float(default_ceil)
    hm_raw = (
        (graph_dict.get("headroom_mode") if isinstance(graph_dict, Mapping) else None)
        or (val.get("headroom_mode") if isinstance(val, Mapping) else None)
        or (pctx.get("fader_headroom_mode") if isinstance(pctx, Mapping) else None)
        or "auto_balanced"
    )
    hr_raw = pctx.get("fader_headroom_db") if isinstance(pctx, Mapping) else None
    hr_db = _opt_float(hr_raw)
    spread = _opt_float(val.get("max_balance_spread_db")) if isinstance(val, Mapping) else None
    return eff_ceil, str(hm_raw), (8.0 if hr_db is None else hr_db), spread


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
    shift_summary: Tier0ShiftSummary = Tier0ShiftSummary()
    post_headroom_summary: str = ""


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
    source_filename: str = ""
    rebalance_outlier: bool = False
    rebalance_auto_outlier: bool = False
    rebalance_outlier_override: bool | None = None
    outlier_relaxed_db: float = 0.0
    gain_before_outlier_relax_db: float | None = None
    group_limited: bool = False
    group_governing_track: str = ""
    group_governing_constraint: str = ""
    gain_for_peak_db: float | None = None
    gain_for_rms_db: float | None = None
    source_true_peak_db: float | None = None
    post_true_peak_db: float | None = None
    manual_gain_db: float | None = None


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


def is_output_blocked_validation(val: Mapping[str, Any] | None) -> bool:
    """Return True when ``balance_validation`` reports all audible tracks blocked by muted/parked downstream buses."""
    if not isinstance(val, Mapping):
        return False
    buses = val.get("output_blocked_buses")
    return (
        isinstance(buses, list)
        and bool(buses)
        and int(val.get("active_leaf_count") or 0) == 0
        and not val.get("conflict_diagnostics")
    )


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


def _display_track_label(name: str) -> str:
    txt = str(name or "").strip()
    low = txt.lower()
    for ext in _AUDIO_EXTS:
        if low.endswith(ext):
            return txt[: -len(ext)]
    return txt


def _str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(x) for x in raw if x)


def _legacy_leaf_median_shift(graph_dict: Mapping[str, Any], p3_shift: float) -> Tier0ShiftSummary:
    nodes = graph_dict.get("nodes") or {}
    leaf_nets: list[float] = []
    for node in nodes.values():
        if not isinstance(node, Mapping) or node.get("track_type") not in ("Audio", "Instrument"):
            continue
        cls = str(node.get("classification") or "")
        if cls in _INACTIVE_LEAF_CLASSES or cls == "Error":
            continue
        if node.get("is_inactive") or node.get("non_finite_error"):
            continue
        nv = _opt_float(node.get("net_gain_delta_db"))
        if nv is not None:
            leaf_nets.append(nv)
    if leaf_nets:
        leaf_nets.sort()
        spread = leaf_nets[-1] - leaf_nets[0]
        mid = len(leaf_nets) // 2
        med = leaf_nets[mid] if len(leaf_nets) % 2 == 1 else 0.5 * (leaf_nets[mid - 1] + leaf_nets[mid])
        if spread <= 0.15 and abs(med) >= 0.05 and abs(med - p3_shift) >= 0.05:
            p2_inferred = round(med - p3_shift, 2)
            return Tier0ShiftSummary(
                phase2_rebalance_shift_db=p2_inferred,
                phase3_leaf_shift_db=p3_shift,
                total_uniform_shift_db=round(med, 2),
                inferred_from_legacy_leaves=True,
            )
    return Tier0ShiftSummary(phase3_leaf_shift_db=p3_shift, total_uniform_shift_db=p3_shift)


def resolve_tier0_shift_summary(graph_dict: Mapping[str, Any], gain_mode: str = "") -> Tier0ShiftSummary:
    """Resolve signed uniform Phase 2 + Phase 3 TIER 0 shift provenance strictly from *graph_dict*."""
    if is_graph_gain_staging_off(graph_dict) or is_graph_unity_mode(graph_dict, gain_mode):
        return Tier0ShiftSummary()
    p3_shift = graph_leaf_fader_shift_db(graph_dict)
    ctx = graph_dict.get("preview_context")
    if isinstance(ctx, Mapping) and (
        "phase2_rebalance_shift_db" in ctx or "phase2_anchor_offset_db" in ctx
    ):
        p2_rebal = safe_float(ctx.get("phase2_rebalance_shift_db"))
        p2_anchor = safe_float(ctx.get("phase2_anchor_offset_db"))
        total = round(p2_rebal + p2_anchor + p3_shift, 2)
        mode_raw = str(ctx.get("phase2_rebalance_mode") or ctx.get("fader_rebalance_mode") or "").strip().lower()
        return Tier0ShiftSummary(
            phase2_rebalance_shift_db=round(p2_rebal, 2),
            phase2_anchor_offset_db=round(p2_anchor, 2),
            phase3_leaf_shift_db=round(p3_shift, 2),
            total_uniform_shift_db=total,
            rebalance_mode=mode_raw,
            driver_tracks=_str_tuple(ctx.get("phase2_driver_tracks")),
            outlier_tracks=_str_tuple(ctx.get("phase2_outlier_tracks")),
            relaxed_outlier_tracks=_str_tuple(ctx.get("phase2_relaxed_outlier_tracks")),
            anchor_track=str(ctx.get("phase2_anchor_track") or ""),
            target_max_fader_db=_opt_float(ctx.get("phase2_target_max_fader_db")),
            outlier_fader_cap_db=_opt_float(ctx.get("phase2_outlier_fader_cap_db")),
            rebalance_unit_count=int(ctx.get("phase2_rebalance_unit_count") or 0),
            inferred_from_legacy_leaves=False,
        )
    return _legacy_leaf_median_shift(graph_dict, round(p3_shift, 2))


def format_driver_compact(tracks: tuple[str, ...]) -> str:
    """Format driver track list compactly (e.g. ``Synths_01`` or ``Synths_01 (+1)``)."""
    if not tracks:
        return ""
    first = _display_track_label(tracks[0])
    return f"{first} (+{len(tracks) - 1})" if len(tracks) > 1 else first


def build_graph_audio_tracks_subtitle(
    shift: Tier0ShiftSummary,
    post_headroom_bindings: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Format the concise blue subtitle rendered under Graph View's AUDIO TRACKS column header."""
    c0_b = (post_headroom_bindings or {}).get("C0") if post_headroom_bindings else None
    if isinstance(c0_b, Mapping) and c0_b.get("active"):
        ach = _opt_float(c0_b.get("achieved_phi_db"))
        uncon = _opt_float(c0_b.get("unconstrained_phi_db"))
        extra = _opt_float(c0_b.get("extra_shift_db"))
        if c0_b.get("clamped") and ach is not None:
            return f"C0 {format_db(ach, signed=True)} (rail-limited)"
        if ach is not None and uncon is not None and extra is not None and extra <= -0.05:
            return f"C0 {format_db(ach, signed=True)} ({format_num(uncon, signed=True)} + {format_num(extra, signed=True)} headroom)"
    if not shift.is_shifted and not shift.outlier_tracks:
        return ""
    mode_lbl = shift.rebalance_mode.upper() if shift.rebalance_mode else ""
    tot_s = format_db(shift.total_uniform_shift_db, signed=True)
    if abs(shift.phase2_anchor_offset_db) >= 0.05:
        anchor_lbl = _display_track_label(shift.anchor_track) if shift.anchor_track else "Anchor"
        return f"Anchor \u00b7 Net {tot_s} \u00b7 {anchor_lbl}"
    if abs(shift.phase3_leaf_shift_db) >= 0.05 and abs(shift.phase2_rebalance_shift_db) < 0.05 and not shift.outlier_tracks:
        return f"Bus shift \u00b7 Net {tot_s}"
    parts: list[str] = []
    if mode_lbl:
        parts.append(mode_lbl)
    if shift.is_shifted:
        parts.append(f"Net {tot_s}")
    drv = format_driver_compact(shift.driver_tracks)
    if drv:
        parts.append(drv)
    elif abs(shift.phase3_leaf_shift_db) >= 0.05 and abs(shift.phase2_rebalance_shift_db) < 0.05:
        parts.append("Bus shift")
    elif not shift.is_shifted and shift.outlier_tracks:
        n_out = len(shift.outlier_tracks)
        parts.append(f"{n_out} {'outlier' if n_out == 1 else 'outliers'}")
    return " \u00b7 ".join(parts)


def _format_tier0_balance_part(spec: Tier0HeaderSpec, *, collapsed: bool) -> str:
    shift = spec.shift_summary
    eff_shift = shift.total_uniform_shift_db if shift.is_shifted else spec.leaf_fader_shift_db
    if spec.max_leaf_spread_db > 0.15:
        return f"spread \u00b1{spec.max_leaf_spread_db:.1f} dB"
    mode_lbl = shift.rebalance_mode.upper() if shift.rebalance_mode else ""
    mode_prefix = f"{mode_lbl} " if mode_lbl else ""
    n_out = len(shift.outlier_tracks)
    out_suffix = f" \u00b7 {n_out} {'outlier' if n_out == 1 else 'outliers'}" if (n_out > 0 and not collapsed) else ""
    if abs(eff_shift) < 0.05:
        return f"each nets 0.0 dB{out_suffix}"
    tot_s = format_db(eff_shift, signed=True)
    has_p2_rebal = abs(shift.phase2_rebalance_shift_db) >= 0.05
    has_p2_anchor = abs(shift.phase2_anchor_offset_db) >= 0.05
    has_p3 = abs(shift.phase3_leaf_shift_db) >= 0.05
    if has_p2_anchor and has_p3:
        if collapsed:
            return f"each nets {tot_s} shifted"
        p2s = format_db(shift.phase2_anchor_offset_db, signed=True)
        p3s = format_db(shift.phase3_leaf_shift_db, signed=True)
        return f"each nets {tot_s} ({p2s} anchor + {p3s} bus shift)"
    if has_p2_anchor:
        if collapsed:
            return f"each nets {tot_s} anchor"
        anc = _display_track_label(shift.anchor_track)
        return f"each nets {tot_s} anchored to {anc}" if anc else f"each nets {tot_s} anchor shift"
    if has_p2_rebal and has_p3:
        if collapsed:
            return f"each nets {tot_s} {mode_prefix}shifted"
        p2s = format_db(shift.phase2_rebalance_shift_db, signed=True)
        p3s = format_db(shift.phase3_leaf_shift_db, signed=True)
        return f"each nets {tot_s} ({p2s} {mode_prefix}rebalance + {p3s} bus shift){out_suffix}"
    if has_p2_rebal:
        if collapsed:
            return f"each nets {tot_s} {mode_prefix}rebalance"
        drv = format_driver_compact(shift.driver_tracks)
        drv_part = f" \u00b7 {drv}" if drv else ""
        return f"each nets {tot_s} {mode_prefix}rebalance{drv_part}{out_suffix}"
    return f"each nets {tot_s} bus shift" if collapsed else f"each nets {tot_s} bus headroom shift"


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
        bal_part = _format_tier0_balance_part(spec, collapsed=collapsed)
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
    if not collapsed and spec.post_headroom_summary:
        return (
            f"{chevron} TIER 0 \u00b7 AUDIO TRACKS \u00b7 {mode_part} "
            f"({cnt_part} \u00b7 {bal_part} \u00b7 {spec.post_headroom_summary} \u2014 click to collapse)"
        )
    return (
        f"{chevron} TIER 0 \u00b7 AUDIO TRACKS \u00b7 {mode_part} "
        f"({cnt_part} \u00b7 {bal_part} \u2014 click to collapse)"
    )


def build_leaf_fader_breakdown_lines(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    shift: Tier0ShiftSummary,
    *,
    daw_mode: str = "protools",
    gain_mode: str = "",
) -> list[str]:
    """Build exact arithmetic breakdown lines explaining a TIER 0 track's effective fader."""
    gain_lbl = capabilities_for_mode(daw_mode).gain_column_label(gain_mode)
    actual_pre = safe_float(node.get("clip_gain_db")) + safe_float(node.get("leaf_trim_db"))
    baked = safe_float(node.get("baked_gain_db"))
    eff_fdr = safe_float(node.get("recommended_fader_db"))
    planned_pre = meta.planned_pre_db if (meta is not None and not meta.legacy_baked) else actual_pre
    unrel_v13 = _opt_float(node.get("unrelaxed_pre_gain_db"))
    v13_cut = str(node.get("out_cut_id") or "").strip()
    v13_pot = _opt_float(node.get("cut_potential_db"))
    raw_inv = -(unrel_v13 if unrel_v13 is not None else (planned_pre if (meta is not None and not meta.legacy_baked) else (actual_pre + baked)))
    lines: list[str] = []

    if meta is not None and meta.outlier_relaxed_db >= 0.05 and meta.gain_before_outlier_relax_db is not None and not v13_cut:
        lines.append(
            f"Outlier peak relaxation: {format_db(meta.gain_before_outlier_relax_db, signed=True)} "
            f"\u2192 {format_db(planned_pre, signed=True)} ({format_db(meta.outlier_relaxed_db, signed=True)})"
        )
    lines.append(
        f"Raw inverse fader: {format_db(raw_inv, signed=True)} "
        f"(compensates {format_db(-raw_inv, signed=True)} {gain_lbl})"
    )
    if v13_cut and v13_pot is not None:
        lines.append(f"Cut {v13_cut} shift: {format_db(v13_pot, signed=True)}")
        lines.extend(build_v13_accounting_lines(node))
    else:
        residual = planned_pre - actual_pre
        if meta is not None and not meta.legacy_baked and abs(residual) >= 0.05:
            lines.append(
                f"DAW pre-gain clamp/quant residual: {format_db(residual, signed=True)} "
                f"(planned {format_db(planned_pre, signed=True)} vs applied {format_db(actual_pre, signed=True)})"
            )
        if abs(shift.phase2_anchor_offset_db) >= 0.05:
            anc = _display_track_label(shift.anchor_track)
            anc_note = f" (anchored to {anc})" if anc else ""
            lines.append(f"Phase 2 anchor shift: {format_db(shift.phase2_anchor_offset_db, signed=True)}{anc_note}")
        elif abs(shift.phase2_rebalance_shift_db) >= 0.05:
            mode_lbl = shift.rebalance_mode.upper() if shift.rebalance_mode else "Headroom"
            drv = format_driver_compact(shift.driver_tracks)
            drv_note = f" (driven by {drv})" if drv else ""
            lines.append(f"Phase 2 {mode_lbl} rebalance shift: {format_db(shift.phase2_rebalance_shift_db, signed=True)}{drv_note}")
        if abs(shift.phase3_leaf_shift_db) >= 0.05:
            lines.append(f"Phase 3 bus headroom shift: {format_db(shift.phase3_leaf_shift_db, signed=True)}")

    is_out = bool(node.get("is_rebalance_outlier")) or (meta is not None and meta.rebalance_outlier)
    if is_out:
        cap_s = f", cap {format_db(shift.outlier_fader_cap_db, signed=True)}" if shift.outlier_fader_cap_db is not None else ""
        src_lbl = "manual outlier" if (meta is not None and meta.rebalance_outlier_override is True) else "auto outlier"
        lines.append(f"Outlier status: {src_lbl} (exempt from bulk shift{cap_s})")
    elif meta is not None and meta.rebalance_outlier_override is False:
        lines.append("Outlier status: manually pinned to bulk")
    lines.append(f"Effective track fader: {format_db(eff_fdr, signed=True)}")
    net_val = safe_float(node.get("net_gain_delta_db"))
    lines.append(f"Net track delta: {format_db(net_val, signed=True)}")
    return lines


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


def _unified_sources_override(sources: Sequence[Any]) -> bool | None:
    has_true = False
    for trk in sources:
        ov = getattr(trk, "rebalance_outlier_override", None)
        if ov is False:
            return False
        if ov is True:
            has_true = True
    return True if has_true else None


def _extract_rebalance_meta(
    track: Any,
    src: Any,
    *,
    all_sources: Sequence[Any] = (),
    use_output_levels: bool = False,
) -> dict[str, Any]:
    multi = len(all_sources) > 1
    live = track if multi else (src if src is not None else track)
    out_pr = (track.processor_results or {}).get("bimodal_normalize") if track is not None else None
    src_pr = (src.processor_results or {}).get("bimodal_normalize") if src is not None else None
    pr = (out_pr if out_pr is not None else src_pr) if (multi or use_output_levels) else (src_pr if src_pr is not None else out_pr)
    data = pr.data if (pr is not None and isinstance(pr.data, Mapping)) else {}
    if multi:
        ov = _unified_sources_override(all_sources)
    else:
        raw_ov = getattr(live, "rebalance_outlier_override", None)
        ov = raw_ov if isinstance(raw_ov, bool) else None
    relaxed = safe_float(data.get("outlier_relaxed_db"), 0.0)
    src_tp = _opt_float(data.get("source_true_peak_db"))
    post_tp = (
        round(src_tp + float(pr.gain_db), 2)
        if (src_tp is not None and pr is not None)
        else _opt_float(data.get("post_true_peak_db"))
    )
    return {
        "rebalance_outlier": bool(data.get("rebalance_outlier", False)),
        "rebalance_auto_outlier": bool(data.get("rebalance_auto_outlier", False)),
        "rebalance_outlier_override": ov,
        "outlier_relaxed_db": relaxed,
        "gain_before_outlier_relax_db": _opt_float(data.get("gain_db_before_outlier_relax")),
        "group_limited": bool(data.get("group_limited", False)),
        "group_governing_track": str(data.get("group_governing_track") or ""),
        "group_governing_constraint": str(data.get("group_governing_constraint") or ""),
        "gain_for_peak_db": _opt_float(data.get("gain_for_peak")),
        "gain_for_rms_db": _opt_float(data.get("gain_for_rms")),
        "source_true_peak_db": src_tp,
        "post_true_peak_db": post_tp,
        "manual_gain_db": _opt_float(getattr(live, "manual_gain_db", None)),
    }


def _resolve_entry_source_tracks(
    session: SessionContext,
    entry: Any,
    src_map: Mapping[str, Any],
) -> list[Any]:
    topo = getattr(session, "topology", None)
    for topo_entry in (getattr(topo, "entries", None) or ()):
        if topo_entry.output_filename == entry.output_filename and topo_entry.sources:
            found: list[Any] = []
            seen: set[str] = set()
            for src in topo_entry.sources:
                hit = src_map.get(src.input_filename)
                if hit is not None and hit.filename not in seen:
                    seen.add(hit.filename)
                    found.append(hit)
            if found:
                return found
    direct = src_map.get(entry.output_filename)
    return [direct] if direct is not None else []


@dataclass(frozen=True, slots=True)
class _LeafBuildContext:
    session: SessionContext
    assignments: Mapping[str, str]
    folder_names: Mapping[str, str]
    out_map: Mapping[str, Any]
    src_map: Mapping[str, Any]
    topo_by_out: Mapping[str, Any]
    gs_off: bool
    get_strip_text: Callable[[str], str] | None


def _build_single_leaf_meta(entry: Any, ctx: _LeafBuildContext) -> tuple[LeafTrackMeta, bool]:
    from sessionpreplib.gain_staging import entry_needs_routed_envelope

    out_tc = ctx.out_map.get(entry.output_filename)
    all_srcs = _resolve_entry_source_tracks(ctx.session, entry, ctx.src_map)
    src_tc = all_srcs[0] if all_srcs else None
    ref_tc = out_tc if out_tc is not None else src_tc
    folder_id = ctx.assignments.get(entry.entry_id)
    is_assigned = bool(folder_id)
    folder_name = ctx.folder_names.get(str(folder_id), "") if is_assigned else ""
    strip_txt = ctx.get_strip_text(entry.entry_id) if ctx.get_strip_text is not None else ""
    legacy_baked = bool(ref_tc is not None and is_legacy_baked_prepared_track(ctx.session, ref_tc))
    topo_entry = ctx.topo_by_out.get(entry.output_filename)
    routed_out = bool(
        out_tc is not None and not legacy_baked
        and (len(all_srcs) > 1 or (topo_entry is not None and entry_needs_routed_envelope(topo_entry)))
    )
    cls_src = None if routed_out else src_tc
    override, cls_lbl, raw_pk, raw_rms = (
        _track_classification_summary(ref_tc, cls_src) if ref_tc is not None else (None, "", None, None)
    )
    rebal_extra = (
        _extract_rebalance_meta(ref_tc, src_tc, all_sources=all_srcs, use_output_levels=routed_out)
        if ref_tc is not None else {}
    )
    repaired = bool(ref_tc is not None and is_repaired_transfer_track(ctx.session, ref_tc))
    fwd_db, fdr_db = planned_normalization_gains(ctx.session, ref_tc) if ref_tc is not None else (0.0, 0.0)
    channels = int(getattr(ref_tc, "channels", 2) or 2) if ref_tc is not None else 2
    src_fn = str(entry.output_filename) if len(all_srcs) > 1 else (
        str(src_tc.filename) if src_tc is not None else str(entry.output_filename)
    )
    meta = LeafTrackMeta(
        daw_track_name=(entry.daw_track_name or "").strip() or entry.output_filename,
        output_filename=entry.output_filename,
        source_filename=src_fn,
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
        planned_pre_db=0.0 if (ctx.gs_off or legacy_baked) else fwd_db,
        planned_fader_db=0.0 if ctx.gs_off else fdr_db,
        baked_gain_db=fwd_db if legacy_baked else 0.0,
        gain_staging_off=ctx.gs_off,
        legacy_baked=legacy_baked,
        **rebal_extra,
    )
    return meta, is_assigned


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
    folder_names = {
        str(f.get("id", "")): str(f.get("name", ""))
        for f in (dp_state.get("folders") or ())
        if isinstance(f, Mapping)
    }
    ctx = _LeafBuildContext(
        session=session,
        assignments=dp_state.get("assignments") or {},
        folder_names=folder_names,
        out_map={t.filename: t for t in session.output_tracks},
        src_map={t.filename: t for t in session.tracks},
        topo_by_out={
            e.output_filename: e
            for e in (getattr(getattr(session, "topology", None), "entries", None) or ())
        },
        gs_off=str(opts.get("gain_staging_mode", session.effective_gain_staging_mode())) == GAIN_STAGING_OFF,
        get_strip_text=get_strip_text,
    )
    assigned_map: dict[str, LeafTrackMeta] = {}
    used_lc: set[str] = set()
    unassigned: list[LeafTrackMeta] = []
    for entry in session.transfer_manifest:
        meta, is_assigned = _build_single_leaf_meta(entry, ctx)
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
        "classification": meta.classification or ("Silent" if in_pk is None else "Peak"),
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
