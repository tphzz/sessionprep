"""Pure-Python Signal Flow Graph node explanation builders and debounced hover popover widgets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import html
import math
from typing import Any

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QEnterEvent
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout, QWidget

from sessionpreplib.fader_taper import resolve_daw_headroom_band
from sessionpreplib.signal_flow.analysis import DRY_OUTPUT_SCOPE_NOTE

from ..theme import COLORS, FILE_COLOR_PEAK_CAPPED, FILE_COLOR_RMS_TARGET
from .capabilities import capabilities_for_mode
from .signal_flow_leaf import (
    LeafRenderContext,
    LeafTrackMeta,
    build_leaf_fader_breakdown_lines,
    cut_badge_style,
    format_db,
    format_num,
    is_leaf_inactive_class,
    is_output_blocked_validation,
    resolve_leaf_governing,
    resolve_leaf_in_levels,
    resolve_leaf_pre_gain,
    resolve_node_cut_badge,
    safe_float,
)

# WCAG AA (>= 4.5:1) red on #1e2228 / #2f191b popover surfaces.
POPOVER_RED = "#ff8888"
POPOVER_MAX_WIDTH = 430
TABLE_POPOVER_MAX_WIDTH = 430
_POPOVER_BG = "#1e2228"
_TABLE_POPOVER_BG = "#1b1f24"
_POPOVER_BORDER = "#3c4654"
_TABLE_POPOVER_BORDER = "#3c4654"
_CALLOUT_BG = "#15191e"
_CALLOUT_BORDER = "#2d3540"
_BLOCKED_CALLOUT_BG = "#2f191b"
_BLOCKED_CALLOUT_BORDER = "#6b2b30"

_DAW_SHORT_NAMES: Mapping[str, str] = {
    "cubase": "Cubase",
    "protools": "Pro Tools",
    "logic": "Logic",
    "reaper": "REAPER",
    "studiopro": "Studio Pro",
    "ardour": "Ardour",
    "dawproject": "DAWproject",
}

_PROFILE_LABELS: Mapping[str, str] = {
    "auto_balanced": "Balanced 60% reserve",
    "auto_extra_room": "Extra Room 70% reserve",
    "auto_max_res": "Max Resolution 50% reserve",
}


@dataclass(frozen=True, slots=True)
class TableBreakdownCard:
    """Styled rich breakdown card shown when hovering Signal Flow Cut / Fader / Net Δ cells."""

    title: str
    detail_lines: tuple[str, ...]
    summary_line: str
    summary_color: str
    accent_color: str
    plain_text: str


@dataclass(frozen=True, slots=True)
class PopoverRow:
    """One structured key/value readout inside ``GraphNodeHoverPopover``."""

    label: str
    value: str
    color_hex: str = "#dddddd"
    bold: bool = False
    subtext: str = ""


@dataclass(frozen=True, slots=True)
class GraphNodeExplanation:
    """Complete structured and plain-text math explanation for one Signal Flow DAG node."""

    title: str
    badge: str
    badge_color: str
    accent_color: str
    subtitle: str
    rows: tuple[PopoverRow, ...]
    equation_lines: tuple[str, ...]
    footer: str
    plain_text: str
    footer_actions: tuple[tuple[str, str], ...] = ()
    badge_bg: str = ""
    badge_border: str = ""
    bottom_rows: tuple[PopoverRow, ...] = ()
    callout_summary: str = ""
    callout_summary_color: str = "#78b7ff"
    footer_meta: str = ""
    callout_first: bool = False


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _fmt_pair(pk: Any, rms: Any, rms_off: float) -> str:
    if pk is None and rms is None:
        return "\u2014"
    p_s = "\u2014" if pk is None else format_num(pk)
    if rms is None:
        r_s = "\u2014"
    else:
        rv = safe_float(rms, float("nan"))
        r_s = "\u2014" if rv != rv else format_num(rv + rms_off)
    return f"{p_s} / {r_s} dBFS"


def _fmt_ceil(ceil_db: float) -> str:
    return f"+{ceil_db:.0f}\u00a0dB" if abs(ceil_db - round(ceil_db)) < 0.05 else f"+{ceil_db:.1f}\u00a0dB"


def _daw_short_name(daw_mode: str) -> str:
    return _DAW_SHORT_NAMES.get((daw_mode or "protools").strip().lower(), "DAW")


def _level_color(pk: Any, target_pk: float, *, default: str = "#cccccc") -> str:
    if pk is None:
        return default
    val = safe_float(pk, -999.0)
    if val >= -0.05:
        return POPOVER_RED
    if val > target_pk + 0.05:
        return COLORS["attention"]
    return default


def _slot_label_for_node(daw_mode: str, node: Mapping[str, Any]) -> str:
    mode = (daw_mode or "protools").strip().lower()
    plug = str(node.get("slot_a_trim_plugin") or "")
    if mode == "cubase" and (not plug or plug == "Channel Pre-Gain"):
        return "Pre-Gain"
    if mode == "ardour" and (not plug or plug == "Input Trim"):
        return "Input Trim"
    if mode == "studiopro" and plug == "Channel Input Trim":
        return "InputFX"
    return capabilities_for_mode(mode).slot_label


def _is_v13_node(node: Mapping[str, Any]) -> bool:
    return bool(
        node.get("out_cut_id")
        or node.get("in_cut_id")
        or node.get("cut_potential_db") is not None
        or node.get("ride_room_shortfall_db") is not None
    )


def _profile_context_label(ctx: LeafRenderContext) -> str:
    band = resolve_daw_headroom_band(
        ctx.fader_ceiling_db,
        mode=ctx.headroom_mode,
        custom_headroom_db=ctx.fader_headroom_db,
    )
    prof = _PROFILE_LABELS.get(band.mode)
    if prof is None:
        prof = f"Custom {band.effective_reserve_db:.1f} dB reserve" if band.enabled else "Custom (disabled)"
    daw_s = _daw_short_name(ctx.daw_mode)
    ceil_s = _fmt_ceil(ctx.fader_ceiling_db)
    if not band.enabled:
        return f"{prof} on {daw_s} {ceil_s}"
    return f"{prof} \u00b7 Normal \u2264 {format_db(band.normal_target_db, signed=True)} on {daw_s} {ceil_s}"


def _v13_accounting_summary(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    *,
    fallback_relax: float = 0.0,
) -> tuple[str, str]:
    rel = max(safe_float(node.get("relaxation_db")), fallback_relax)
    qatt = safe_float(node.get("quantization_attenuation_db"))
    sf = safe_float(node.get("ride_room_shortfall_db"))
    lo, hi = _opt_float(node.get("path_delta_min_db")), _opt_float(node.get("path_delta_max_db"))
    if lo is not None and hi is not None:
        spread = max(0.0, hi - lo)
    elif ctx.max_balance_spread_db is not None:
        spread = max(0.0, ctx.max_balance_spread_db)
    else:
        spread = 0.0
    in_p = _opt_float(node.get("in_cut_potential_db"))
    out_p = _opt_float(node.get("cut_potential_db"))
    net_db = safe_float(node.get("net_gain_delta_db"))
    exp_net = (out_p - in_p) if (in_p is not None and out_p is not None) else (out_p if out_p is not None else 0.0)
    drifted = (not node.get("is_terminal")) and abs(net_db - exp_net) > 0.15
    ok = spread <= 0.105 and not node.get("is_overridden") and not drifted
    mark = "\u2713" if ok else "\u25b2"
    text = (
        f"Relax {rel:.1f} \u00b7 QuantAtten {qatt:.1f} \u00b7 "
        f"Shortfall {sf:.1f} dB \u00b7 Spread {spread:.2f} dB {mark}"
    )
    if not ok or sf >= 0.05 or rel >= 0.05:
        return text, COLORS["attention"]
    if abs(net_db) >= 0.05:
        return text, "#78b7ff"
    return text, COLORS["clean"]


def _pill_colors_for_badge(badge: str, badge_color: str) -> tuple[str, str, str]:
    """Return ``(fg_hex, bg_hex, border_hex)`` for the rounded pill badge in the popover header."""
    raw = badge.strip()
    if not raw:
        return badge_color, "", ""
    if badge_color == POPOVER_RED or "BLOCKED" in raw or raw == "ERROR":
        return POPOVER_RED, "#3a1c1f", "#7a333a"
    if "OVERRIDE" in raw or "Outlier" in raw or "Out" in raw or "+" in raw or badge_color == COLORS["attention"]:
        return "#ffbe55", "#362916", "#7a5822"
    first_tok = raw.split(" \u00b7 ", 1)[0].strip()
    if first_tok.startswith("C") and (first_tok[1:].isdigit() or "\u00b7" in first_tok):
        _, fg, bg, bdr = cut_badge_style(first_tok)
        return fg, (bg or "#1c2634"), (bdr or "#2e5078")
    if raw == "TERMINAL" or badge_color == COLORS["information"]:
        return "#78b7ff", "#1b2c42", "#356099"
    if raw == "Peak" or badge_color == FILE_COLOR_PEAK_CAPPED.name():
        return "#cc88ff", "#2a2038", "#5c3d82"
    if raw == "RMS" or badge_color == FILE_COLOR_RMS_TARGET.name():
        return "#55dddd", "#182e31", "#2a6269"
    return "#b5bec9", "#282d35", "#4a525e"


@dataclass(frozen=True, slots=True)
class _ExplanationLayout:
    footer: str = ""
    footer_actions: tuple[tuple[str, str], ...] = ()
    bottom_rows: tuple[PopoverRow, ...] = ()
    callout_summary: str = ""
    callout_summary_color: str = "#78b7ff"
    footer_meta: str = ""
    callout_first: bool = False


def _compose_explanation(
    title: str,
    badge: str,
    badge_color: str,
    accent_color: str,
    subtitle: str,
    rows: list[PopoverRow],
    equation_lines: list[str],
    layout: _ExplanationLayout,
) -> GraphNodeExplanation:
    fg, bg, bdr = _pill_colors_for_badge(badge, badge_color)
    plain_parts = [f"{title} [{badge}]" if badge else title]
    if subtitle:
        plain_parts.append(subtitle)
    for r in rows:
        plain_parts.append(f"{r.label}: {r.value}")
    plain_parts.extend(equation_lines)
    if layout.callout_summary:
        plain_parts.append(layout.callout_summary)
    for r in layout.bottom_rows:
        plain_parts.append(f"{r.label}: {r.value}")
    if layout.footer_meta:
        plain_parts.append(layout.footer_meta)
    if layout.footer:
        plain_parts.append(layout.footer)
    return GraphNodeExplanation(
        title=title,
        badge=badge,
        badge_color=badge_color if badge_color == POPOVER_RED else fg,
        accent_color=accent_color,
        subtitle=subtitle,
        rows=tuple(rows),
        equation_lines=tuple(equation_lines),
        footer=layout.footer,
        plain_text="\n".join(plain_parts),
        footer_actions=layout.footer_actions,
        badge_bg=bg,
        badge_border=bdr,
        bottom_rows=layout.bottom_rows,
        callout_summary=layout.callout_summary,
        callout_summary_color=layout.callout_summary_color,
        footer_meta=layout.footer_meta,
        callout_first=layout.callout_first,
    )


def _leaf_net_row(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    *,
    is_err: bool,
    inactive: bool,
) -> PopoverRow:
    if is_err:
        return PopoverRow("Net \u0394", "Error", POPOVER_RED, bold=True)
    net_val = 0.0 if ctx.gain_staging_off else safe_float(node.get("net_gain_delta_db"))
    base = format_db(net_val, signed=True)
    if inactive:
        return PopoverRow("Net \u0394", base, COLORS["metadata"])
    if ctx.ignore_balance:
        return PopoverRow("Net \u0394", f"{base} (unity faders)", "#bbbbbb")
    cut_id = str(node.get("out_cut_id") or "").strip()
    cut_pot = _opt_float(node.get("cut_potential_db"))
    if cut_id and cut_pot is not None:
        if abs(net_val - cut_pot) <= 0.15:
            col = COLORS["information"] if abs(cut_pot) >= 0.05 else COLORS["clean"]
            note = f"matches Cut {cut_id} shift" if abs(cut_pot) >= 0.05 else "mix balance preserved"
            return PopoverRow("Net \u0394", f"{base} \u2713 ({note})", col, bold=True)
        return PopoverRow("Net \u0394", f"{base} \u25b2 (differs from Cut {cut_id} {format_db(cut_pot, signed=True)})", COLORS["attention"], bold=True)
    expected = ctx.shift_summary.total_uniform_shift_db if ctx.shift_summary.is_shifted else ctx.leaf_shift_db
    if abs(expected) >= 0.05 and abs(net_val - expected) <= 0.15:
        return PopoverRow("Net \u0394", f"{base} \u2713 (matches uniform TIER 0 shift)", COLORS["information"], bold=True)
    if abs(expected) < 0.05 and abs(net_val) <= 0.15:
        return PopoverRow("Net \u0394", f"{base} \u2713 (mix balance preserved)", COLORS["clean"], bold=True)
    return PopoverRow("Net \u0394", f"{base} \u25b2 (differs from {format_db(expected, signed=True)})", COLORS["attention"], bold=True)


def _append_leaf_relax_rows(
    rows: list[PopoverRow],
    meta: LeafTrackMeta,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    *,
    target_rms: float,
) -> None:
    rel = max(meta.outlier_relaxed_db, safe_float(node.get("relaxation_db")))
    if rel < 0.05:
        return
    unrel = _opt_float(node.get("unrelaxed_pre_gain_db"))
    if unrel is None:
        unrel = meta.gain_before_outlier_relax_db
    before_s = format_db(unrel, signed=True) if unrel is not None else "\u2014"
    actual_pre = safe_float(node.get("clip_gain_db")) + safe_float(node.get("leaf_trim_db"))
    after_s = format_db(actual_pre if _is_v13_node(node) else meta.planned_pre_db, signed=True)
    ins_pk = node.get("pre_fader_peak_db")
    ins_rms = node.get("pre_fader_rms_db")
    pk_over = (float(ins_pk) - ctx.target_pk) if (ins_pk is not None and math.isfinite(float(ins_pk))) else -1.0
    rms_over = (float(ins_rms) - target_rms) if (ins_rms is not None and math.isfinite(float(ins_rms))) else -1.0
    if meta.group_limited:
        if pk_over > 0.05:
            detail = f"{format_db(rel, signed=True)} with group; +{pk_over:.1f} dB above {ctx.target_pk:.1f} dBFS ceiling"
        elif rms_over > 0.05:
            detail = f"{format_db(rel, signed=True)} with group; +{rms_over:.1f} dB above {target_rms + ctx.rms_off:.1f} dBFS RMS target"
        else:
            detail = f"{format_db(rel, signed=True)} with linked group; within targets"
    elif pk_over > 0.05:
        detail = f"{format_db(rel, signed=True)}; +{pk_over:.1f} dB above {ctx.target_pk:.1f} dBFS target"
    elif rms_over > 0.05:
        detail = f"{format_db(rel, signed=True)}; +{rms_over:.1f} dB above {target_rms + ctx.rms_off:.1f} dBFS RMS target"
    else:
        detail = f"{format_db(rel, signed=True)}; within targets"
    rows.append(PopoverRow("Outlier Relax", f"{before_s} \u2192 {after_s} ({detail})", COLORS["attention"], bold=True))
    eff_tp = meta.post_true_peak_db
    if eff_tp is None and meta.source_true_peak_db is not None:
        eff_tp = meta.source_true_peak_db + (actual_pre if _is_v13_node(node) else meta.planned_pre_db)
    if eff_tp is not None:
        tp_col = POPOVER_RED if eff_tp > -0.95 else COLORS["clean"]
        rows.append(PopoverRow("True Peak", f"{eff_tp:.1f} dBTP (ceiling \u2264 -1.0 dBTP)", tp_col))
    else:
        rows.append(PopoverRow("True Peak", "Unverified (capped \u2264 -5.5 dBFS)", COLORS["metadata"]))


def _leaf_header_meta(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    meta: LeafTrackMeta | None,
    *,
    is_err: bool,
) -> tuple[str, str, str, str]:
    gov_txt, gov_col, _bold = resolve_leaf_governing(node, meta, gain_staging_off=ctx.gain_staging_off)
    rel = max(safe_float(node.get("relaxation_db")), meta.outlier_relaxed_db if meta is not None else 0.0)
    is_relaxed = rel >= 0.05
    is_outlier = bool(node.get("is_rebalance_outlier")) or (meta is not None and meta.rebalance_outlier)
    if is_err:
        badge = "ERROR"
    elif is_relaxed and gov_txt in ("Peak", "RMS"):
        badge = f"{gov_txt} +{rel:.1f}"
    elif is_outlier and gov_txt in ("Peak", "RMS"):
        badge = f"{gov_txt} \u00b7 Outlier"
    elif is_outlier:
        badge = "Outlier"
    else:
        badge = "" if gov_txt == "\u2014" else gov_txt
    badge_col = POPOVER_RED if is_err else (COLORS["attention"] if (is_relaxed or is_outlier) else gov_col)
    accent = POPOVER_RED if is_err else (COLORS["attention"] if is_relaxed else COLORS["information"])
    sub_parts = ["Audio Track"]
    ch_lbl = str(node.get("format") or ("Mono" if (meta and meta.channels == 1) else "Stereo"))
    if ch_lbl:
        sub_parts.append(ch_lbl)
    if meta is not None and meta.folder_name:
        sub_parts.append(f"To {meta.folder_name}")
    cut_id = str(node.get("out_cut_id") or "").strip()
    cut_pot = _opt_float(node.get("cut_potential_db"))
    if cut_id and cut_pot is not None:
        sub_parts.append(f"Cut {cut_id} ({format_db(cut_pot, signed=True)})")
    if meta is not None and meta.group:
        sub_parts.append(f"Group: {meta.group}")
    return badge, badge_col, accent, " \u00b7 ".join(sub_parts)


def _post_headroom_cut_lines(cut_id: str, ctx: LeafRenderContext) -> list[str]:
    """Return explicit post-fader headroom shift attribution lines for *cut_id* when active."""
    if not cut_id or not ctx.post_headroom_enabled:
        return []
    binding = ctx.post_headroom_bindings.get(cut_id)
    if not isinstance(binding, Mapping) or not binding.get("active"):
        return []
    cap_db = safe_float(binding.get("cap_db"), ctx.post_max_peak_db)
    if binding.get("clamped"):
        ach_pk = _opt_float(binding.get("achieved_peak_db"))
        pk_s = f"{ach_pk:+.1f} dBFS" if ach_pk is not None else "limit"
        reason = str(binding.get("clamped_reason") or "physical trim/fader rail")
        return [f"Post-fader headroom (\u2264 {cap_db:+.1f} dBFS): rail-limited at {pk_s} ({reason})"]
    extra = safe_float(binding.get("extra_shift_db"))
    if extra > -0.05:
        return []
    drv = str(binding.get("driver_node") or "")
    raw_pk = _opt_float(binding.get("driver_raw_peak_db"))
    drv_part = (
        f" ({drv} {raw_pk:+.1f})"
        if (drv and raw_pk is not None)
        else (f" ({drv})" if drv else "")
    )
    return [
        f"Post-fader headroom shift (\u2264 {cap_db:+.1f} dBFS): "
        f"{format_db(extra, signed=True)} extra on {cut_id}{drv_part}"
    ]


def _bus_incoming_trim_comp_lines(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    slot_lbl: str,
) -> list[str]:
    """Explain how a staged bus's Slot A Trim / Pre-Gain absorbs an incoming cut's shift (incl. headroom shift)."""
    if ctx.ignore_balance or not bool(node.get("staged")):
        return []
    strat = str(node.get("staging_strategy") or "")
    if strat not in ("trim_and_fader", "trim_only"):
        return []
    in_c = str(node.get("in_cut_id") or "").strip()
    in_p = _opt_float(node.get("in_cut_potential_db"))
    if not in_c or in_p is None or abs(in_p) < 0.05:
        return []
    trim_db = safe_float(node.get("recommended_trim_db"))
    # Attenuate-only terminal buses clamped at 0.0 dB did not boost to compensate an incoming cut.
    if strat == "trim_only" and trim_db >= -1e-4:
        return []
    relax_db = safe_float(node.get("relaxation_db"))
    base_trim = trim_db + in_p - relax_db
    comp = -in_p
    relax_s = f" {format_db(relax_db, signed=True)} relax" if abs(relax_db) >= 0.05 else ""
    lines = [
        f"{slot_lbl}: {format_db(trim_db, signed=True)} = base {format_num(base_trim, signed=True)} "
        f"{format_db(comp, signed=True)} In {in_c} comp{relax_s}"
    ]
    in_b = ctx.post_headroom_bindings.get(in_c) if ctx.post_headroom_enabled else None
    if isinstance(in_b, Mapping) and in_b.get("active"):
        extra = safe_float(in_b.get("extra_shift_db"))
        if extra <= -0.05:
            drv = str(in_b.get("driver_node") or "")
            drv_s = f" ({drv})" if drv else ""
            lines.append(
                f"\u21b3 Includes {format_db(-extra, signed=True)} compensating {in_c} headroom shift{drv_s}"
            )
    return lines


def _build_leaf_v13_callout(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    ctx: LeafRenderContext,
) -> tuple[list[str], str, str]:
    gain_lbl = capabilities_for_mode(ctx.daw_mode).gain_column_label(ctx.gain_mode)
    actual_pre = safe_float(node.get("clip_gain_db")) + safe_float(node.get("leaf_trim_db"))
    applied_inv = -actual_pre
    unrel = _opt_float(node.get("unrelaxed_pre_gain_db"))
    rel = max(safe_float(node.get("relaxation_db")), meta.outlier_relaxed_db if meta is not None else 0.0)
    qatt = safe_float(node.get("quantization_attenuation_db"))
    eff_fdr = safe_float(node.get("recommended_fader_db"))
    cut_id = str(node.get("out_cut_id") or "").strip()
    cut_pot = safe_float(node.get("cut_potential_db"))
    ride_room = ctx.fader_ceiling_db - eff_fdr
    if rel >= 0.05 and unrel is not None:
        inv_line = (
            f"{format_db(applied_inv, signed=True)} applied inverse (cancels {format_db(actual_pre, signed=True)} {gain_lbl}; "
            f"unrelaxed {format_db(unrel, signed=True)}, +{rel:.1f}\u00a0dB relax)"
        )
    elif abs(qatt) >= 0.05:
        inv_line = (
            f"{format_db(applied_inv, signed=True)} applied inverse (cancels {format_db(actual_pre, signed=True)} {gain_lbl}; "
            f"{qatt:+.1f}\u00a0dB quant)"
        )
    else:
        inv_line = f"{format_db(applied_inv, signed=True)} raw inverse (cancels {format_db(actual_pre, signed=True)} {gain_lbl})"
    lines = [
        inv_line,
        f"{format_db(cut_pot, signed=True)} Cut {cut_id} shift ({_profile_context_label(ctx)})",
        *_post_headroom_cut_lines(cut_id, ctx),
        f"= {format_db(eff_fdr, signed=True)} fader ({ride_room:+.1f}\u00a0dB ride room on {_fmt_ceil(ctx.fader_ceiling_db)})",
    ]
    is_out = bool(node.get("is_rebalance_outlier")) or (meta is not None and meta.rebalance_outlier)
    if is_out:
        src_lbl = "manual outlier" if (meta is not None and meta.rebalance_outlier_override is True) else "auto outlier"
        lines.append(f"Outlier status: {src_lbl}")
    elif meta is not None and meta.rebalance_outlier_override is False:
        lines.append("Outlier status: manually pinned to bulk")
    summary, sum_col = _v13_accounting_summary(node, ctx, fallback_relax=rel)
    return lines, summary, sum_col


def _leaf_footer_meta(meta: LeafTrackMeta | None) -> str:
    if meta is None:
        return ""
    parts: list[str] = []
    if meta.folder_name:
        parts.append(f"Routes to {meta.folder_name}")
    if meta.strip_summary:
        parts.append(f"Strip Silence: {meta.strip_summary}")
    if meta.is_repaired:
        parts.append("[R] Repaired WAV")
    return " \u00b7 ".join(parts)


def _explain_leaf_node(
    node_name: str,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    meta: LeafTrackMeta | None,
    *,
    target_rms: float = -18.0,
) -> GraphNodeExplanation:
    is_err = str(node.get("classification") or "") == "Error" or bool(node.get("non_finite_error"))
    inactive = is_err or ctx.gain_staging_off or is_leaf_inactive_class(node, meta)
    badge, badge_col, accent, subtitle = _leaf_header_meta(node, ctx, meta, is_err=is_err)
    in_pk, in_rms = resolve_leaf_in_levels(node, meta)
    _tag, _sv, pre_txt, _pre_col, _pre_bold, pre_tip = resolve_leaf_pre_gain(
        node, meta, daw_mode=ctx.daw_mode, gain_mode=ctx.gain_mode,
        trim_plugin=ctx.trim_plugin, gain_staging_off=ctx.gain_staging_off,
    )
    ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    eff_fdr = 0.0 if ctx.gain_staging_off else safe_float(node.get("recommended_fader_db"))
    fdr_col = COLORS["metadata"] if inactive else (
        COLORS["attention"] if (meta is not None and meta.rebalance_outlier) else (
            COLORS["information"] if abs(safe_float(node.get("net_gain_delta_db"))) >= 0.05 else "#dddddd"
        )
    )
    rows: list[PopoverRow] = [
        PopoverRow("In (Pk / RMS)", _fmt_pair(in_pk, in_rms, ctx.rms_off), _level_color(in_pk, ctx.target_pk)),
        PopoverRow("Pre-Gain / Clip", pre_txt, COLORS["metadata"] if inactive else FILE_COLOR_PEAK_CAPPED.name(), bold=not inactive),
    ]
    if meta is not None:
        _append_leaf_relax_rows(rows, meta, node, ctx, target_rms=target_rms)
    rows.extend((
        PopoverRow("To Inserts", _fmt_pair(ins_pk, ins_rms, ctx.rms_off), COLORS["metadata"] if inactive else _level_color(ins_pk, ctx.target_pk, default=COLORS["clean"]), bold=not inactive),
        PopoverRow("Track Fader", f"{format_db(eff_fdr, signed=True)} (fixed)", fdr_col, bold=not inactive),
    ))
    bottom_rows = [
        PopoverRow("Out (Pk / RMS)", _fmt_pair(out_pk, out_rms, ctx.rms_off), _level_color(out_pk, ctx.target_pk, default="#dddddd")),
        _leaf_net_row(node, ctx, is_err=is_err, inactive=inactive),
    ]
    eq_lines: list[str] = []
    callout_sum, callout_col = "", "#78b7ff"
    if is_err and node.get("non_finite_error"):
        eq_lines.append(str(node["non_finite_error"]))
    elif not inactive and not ctx.ignore_balance:
        if _is_v13_node(node) and node.get("out_cut_id"):
            eq_lines, callout_sum, callout_col = _build_leaf_v13_callout(node, meta, ctx)
        else:
            eq_lines = build_leaf_fader_breakdown_lines(
                node, meta, ctx.shift_summary, daw_mode=ctx.daw_mode, gain_mode=ctx.gain_mode,
            )
    elif ctx.ignore_balance and not inactive:
        eq_lines.append("Unity mode: track fader held at 0.0 dB (no inverse fader shift).")
    elif ctx.gain_staging_off:
        eq_lines.append("Gain Staging is Off: pre-gain and track fader held at 0.0 dB.")
    if pre_tip:
        eq_lines.append(pre_tip)
    if meta is not None and meta.group_limited and meta.group_governing_track:
        eq_lines.append(f"Linked group limited by {meta.group_governing_track} ({meta.group_governing_constraint}).")
    return _compose_explanation(
        node_name, badge, badge_col, accent, subtitle, rows, eq_lines,
        _ExplanationLayout(
            footer="Click to pin path trace",
            footer_actions=(("pin", "Click to pin path trace"),),
            bottom_rows=tuple(bottom_rows),
            callout_summary=callout_sum,
            callout_summary_color=callout_col,
            footer_meta=_leaf_footer_meta(meta),
        ),
    )


def _bus_feeders_line(node: Mapping[str, Any]) -> str:
    ups = [str(u) for u in (node.get("upstream_tracks") or ()) if u]
    if not ups:
        return "No active feeders"
    shown = " + ".join(ups[:4])
    return f"Feeders: {shown} (+{len(ups) - 4})" if len(ups) > 4 else f"Feeders: {shown}"


def _bus_unsimulated_inserts(node: Mapping[str, Any]) -> list[str]:
    trim_names = {nm for nm in (node.get("slot_a_trim_plugin"), node.get("slot_a_trim_replaced_plugin")) if nm}
    raw_ins = [str(p) for p in (node.get("active_inserts") or ()) if p]
    if trim_names and raw_ins and raw_ins[0] in trim_names:
        return raw_ins[1:]
    return raw_ins


def _bus_badge_and_accent(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
) -> tuple[str, str, str]:
    overridden = bool(node.get("is_overridden"))
    staged = bool(node.get("staged")) and ctx.staging_enabled
    gov = str(node.get("governing") or "")
    is_out = bool(node.get("is_rebalance_outlier"))
    cut_b = resolve_node_cut_badge(node)
    has_cut = cut_b not in ("", "\u2014", "Term", "Exempt")
    if overridden:
        diff = safe_float(node.get("recommended_fader_db")) - safe_float(node.get("auto_fader_db"))
        return f"OVERRIDE {format_num(diff, signed=True)} dB", COLORS["attention"], COLORS["attention"]
    if staged and is_out:
        parts = [p for p in (cut_b if has_cut else "", gov if gov in ("Peak", "RMS") else "", "Out") if p]
        return " \u00b7 ".join(parts), COLORS["attention"], COLORS["attention"]
    if staged and gov in ("Peak", "RMS"):
        if has_cut:
            cut_fg = cut_badge_style(cut_b)[1]
            return f"{cut_b} \u00b7 {gov}", cut_fg, cut_fg
        col = FILE_COLOR_PEAK_CAPPED.name() if gov == "Peak" else FILE_COLOR_RMS_TARGET.name()
        return gov, col, COLORS["clean"]
    return ("Read-Only" if not ctx.staging_enabled else "Unstaged"), COLORS["metadata"], (COLORS["clean"] if staged else "#7a8490")


def _bus_subtitle(node: Mapping[str, Any], *, staged: bool) -> str:
    raw_t = str(node.get("track_type") or "Bus")
    role_lbl = "Folder Bus" if raw_t == "RoutingFolder" else ("Stem Bus" if raw_t == "Aux" else raw_t)
    in_c = str(node.get("in_cut_id") or "").strip()
    out_c = str(node.get("out_cut_id") or "").strip()
    in_p = _opt_float(node.get("in_cut_potential_db"))
    out_p = _opt_float(node.get("cut_potential_db"))
    if in_c and out_c and in_p is not None and out_p is not None:
        lock_s = " \u00b7 Lock" if node.get("is_cut_locked") else ""
        return f"{role_lbl} \u00b7 In: Cut {in_c} ({format_db(in_p, signed=True)}) \u2192 Out: Cut {out_c} ({format_db(out_p, signed=True)}){lock_s}"
    if out_c and out_p is not None:
        return f"{role_lbl} \u00b7 Cut {out_c} ({format_db(out_p, signed=True)})"
    return f"{raw_t} \u00b7 Staged Bus" if staged else raw_t


def _bus_callout_content(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    *,
    slot_lbl: str,
    uses_trim: bool,
    staged: bool,
) -> tuple[list[str], str, str]:
    trim_db = safe_float(node.get("recommended_trim_db"))
    fdr_db = safe_float(node.get("recommended_fader_db"))
    net_db = safe_float(node.get("net_gain_delta_db"))
    ride_room = ctx.fader_ceiling_db - fdr_db
    lines: list[str] = []
    if node.get("is_cut_locked"):
        out_c = str(node.get("out_cut_id") or "").strip()
        lock_ctx = f" across {out_c}" if out_c else ""
        lines.append(f"Mandatory summing lock: keeps parallel paths aligned{lock_ctx}.")
    if uses_trim and not ctx.ignore_balance:
        lines.extend(_bus_incoming_trim_comp_lines(node, ctx, slot_lbl))
        short_slot = "Pre" if slot_lbl == "Pre-Gain" else slot_lbl
        lines.append(
            f"{short_slot} {format_num(trim_db, signed=True)} + Fdr {format_num(fdr_db, signed=True)} = "
            f"Net \u0394 {format_db(net_db, signed=True)} ({ride_room:+.1f}\u00a0dB ride room on {_fmt_ceil(ctx.fader_ceiling_db)})"
        )
        out_c = str(node.get("out_cut_id") or "").strip()
        if out_c and not node.get("is_overridden"):
            lines.extend(_post_headroom_cut_lines(out_c, ctx))
    elif uses_trim and ctx.ignore_balance:
        lines.append(f"Unity mode: {format_db(trim_db, signed=True)} {slot_lbl} hits insert target; bus fader held at {format_db(fdr_db, signed=True)}.")
    elif staged:
        lines.append(
            f"Fader-only staging: no {slot_lbl} trim applied; bus fader set to {format_db(fdr_db, signed=True)} (net {format_db(net_db, signed=True)})."
        )
    if node.get("is_rebalance_outlier") and node.get("outlier_driver"):
        pol = str(node.get("relaxation_policy") or "ordinary")
        lines.append(f"Outlier driver: {node['outlier_driver']} ({pol} relaxation policy)")
    if _is_v13_node(node) and staged and not ctx.ignore_balance:
        summary, sum_col = _v13_accounting_summary(node, ctx)
        return lines, summary, sum_col
    return lines, "", "#78b7ff"


def _bus_footer_meta(node: Mapping[str, Any]) -> str:
    parts = [_bus_feeders_line(node)]
    unsim = _bus_unsimulated_inserts(node)
    if unsim:
        extra = f" (+{len(unsim) - 3})" if len(unsim) > 3 else ""
        parts.append("Unsimulated: " + ", ".join(unsim[:3]) + extra)
    return " \u00b7 ".join(parts)


def _explain_bus_node(
    node_name: str,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
) -> GraphNodeExplanation:
    overridden = bool(node.get("is_overridden"))
    staged = bool(node.get("staged")) and ctx.staging_enabled
    badge, badge_col, accent = _bus_badge_and_accent(node, ctx)
    slot_lbl = _slot_label_for_node(ctx.daw_mode, node)
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    trim_db = safe_float(node.get("recommended_trim_db"))
    fdr_db = safe_float(node.get("recommended_fader_db"))
    auto_db = safe_float(node.get("auto_fader_db"))
    net_db = safe_float(node.get("net_gain_delta_db"))
    plug = str(node.get("slot_a_trim_plugin") or "")
    uses_trim = staged and str(node.get("staging_strategy") or "") in ("trim_and_fader", "trim_only")
    trim_val = (
        f"{format_db(trim_db, signed=True)} ({plug})" if (uses_trim and plug)
        else (format_db(trim_db, signed=True) if uses_trim else "\u2014")
    )
    fdr_val = (
        f"{format_db(fdr_db, signed=True)} (auto {format_db(auto_db, signed=True)})"
        if overridden
        else format_db(fdr_db, signed=True)
    )
    in_p, out_p = _opt_float(node.get("in_cut_potential_db")), _opt_float(node.get("cut_potential_db"))
    exp_net = (out_p - in_p) if (in_p is not None and out_p is not None) else 0.0
    net_ok = staged and not overridden and abs(net_db - exp_net) <= 0.15
    net_col = COLORS["attention"] if (overridden or (staged and not ctx.ignore_balance and not net_ok)) else (
        COLORS["clean"] if staged else COLORS["metadata"]
    )
    rows = [
        PopoverRow("Bus In (Pk / RMS)", _fmt_pair(in_pk, in_rms, ctx.rms_off), _level_color(in_pk, ctx.target_pk)),
        PopoverRow(slot_lbl, trim_val, FILE_COLOR_PEAK_CAPPED.name() if (uses_trim and plug) else COLORS["metadata"], bold=uses_trim and bool(plug)),
        PopoverRow("To Inserts", _fmt_pair(ins_pk, ins_rms, ctx.rms_off), _level_color(ins_pk, ctx.target_pk, default=COLORS["clean"]), bold=staged),
        PopoverRow("Bus Fader", fdr_val, COLORS["attention"] if overridden else "#dddddd", bold=overridden),
    ]
    bottom_rows = [
        PopoverRow("Bus Out (Pk / RMS)", _fmt_pair(out_pk, out_rms, ctx.rms_off), _level_color(out_pk, ctx.target_pk, default="#dddddd")),
        PopoverRow("Net \u0394", f"{format_db(net_db, signed=True)} {'\u2713' if net_ok else ''}".strip(), net_col, bold=staged),
    ]
    eq_lines, c_sum, c_col = _bus_callout_content(node, ctx, slot_lbl=slot_lbl, uses_trim=uses_trim, staged=staged)
    footer = "Double-click to edit bus fader override \u00b7 Click to trace path" if staged else "Click to trace path"
    actions: tuple[tuple[str, str], ...] = (
        (("pin", "Click to pin path trace"), ("edit", "Edit bus fader override")) if staged
        else (("pin", "Click to pin path trace"),)
    )
    return _compose_explanation(
        node_name, badge, badge_col, accent, _bus_subtitle(node, staged=staged), rows, eq_lines,
        _ExplanationLayout(
            footer=footer,
            footer_actions=actions,
            bottom_rows=tuple(bottom_rows),
            callout_summary=c_sum,
            callout_summary_color=c_col,
            footer_meta=_bus_footer_meta(node),
        ),
    )


def _explain_terminal_node(
    node_name: str,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
) -> GraphNodeExplanation:
    slot_lbl = _slot_label_for_node(ctx.daw_mode, node)
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    trim_db = safe_float(node.get("recommended_trim_db"))
    fdr_db = safe_float(node.get("recommended_fader_db"))
    net_db = safe_float(node.get("net_gain_delta_db"))
    plug = str(node.get("slot_a_trim_plugin") or "")
    rows = [
        PopoverRow("Summed In", _fmt_pair(in_pk, in_rms, ctx.rms_off), _level_color(in_pk, ctx.target_pk)),
        PopoverRow(
            slot_lbl,
            f"{format_db(trim_db, signed=True)} ({plug})" if plug else format_db(trim_db, signed=True),
            FILE_COLOR_PEAK_CAPPED.name(),
            bold=True,
            subtext=f"Attenuate-only calibration to {ctx.target_pk:.1f} dBFS target ceiling",
        ),
        PopoverRow("To Inserts", _fmt_pair(ins_pk, ins_rms, ctx.rms_off), _level_color(ins_pk, ctx.target_pk, default=COLORS["clean"]), bold=True),
        PopoverRow("Bus Fader", f"{format_db(fdr_db, signed=True)} (terminal ceiling)", "#dddddd"),
    ]
    bottom_rows = [
        PopoverRow("Mix Out", _fmt_pair(out_pk, out_rms, ctx.rms_off), _level_color(out_pk, ctx.target_pk, default="#dddddd")),
        PopoverRow("Net \u0394", f"{format_db(net_db, signed=True)} T (terminal mix attenuation)", COLORS["information"], bold=True),
    ]
    eq_lines = [
        "Terminal mix bus trims the full summed mix to target headroom before mix-bus inserts; no inverse fader compensation is needed because all stems are already combined.",
    ]
    in_c, in_p = str(node.get("in_cut_id") or "").strip(), _opt_float(node.get("in_cut_potential_db"))
    sub = f"Terminal Mix Bus \u00b7 In: Cut {in_c} ({format_db(in_p, signed=True)})" if (in_c and in_p is not None) else "Terminal Mix Bus \u00b7 Calibration Stage"
    can_edit = ctx.staging_enabled and bool(node.get("staged"))
    actions: tuple[tuple[str, str], ...] = (
        (("pin", "Click to pin path trace"), ("edit", "Override fader")) if can_edit else (("pin", "Click to pin path trace"),)
    )
    return _compose_explanation(
        node_name, "TERMINAL", COLORS["information"], COLORS["information"], sub, rows, eq_lines,
        _ExplanationLayout(
            footer="Double-click to override fader \u00b7 Click to trace path" if can_edit else "Click to trace path",
            footer_actions=actions,
            bottom_rows=tuple(bottom_rows),
            footer_meta=_bus_footer_meta(node),
        ),
    )


def _explain_exempt_or_folder_node(
    node_name: str,
    role: str,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
) -> GraphNodeExplanation:
    is_exempt = role == "exempt"
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    net_db = safe_float(node.get("net_gain_delta_db"))
    rows = [
        PopoverRow("In (Pk / RMS)", _fmt_pair(in_pk, in_rms, ctx.rms_off), _level_color(in_pk, ctx.target_pk)),
        PopoverRow("Out (Pk / RMS)", _fmt_pair(out_pk, out_rms, ctx.rms_off), _level_color(out_pk, ctx.target_pk, default="#dddddd")),
        PopoverRow("Net \u0394", format_db(net_db, signed=True), COLORS["metadata"]),
    ]
    note = (
        "Post-terminal bus sits downstream of the terminal Mix Bus and is exempt from re-staging (0.0 dB passthrough)."
        if is_exempt
        else (
            "Parked parallel aux (-144.0 dB template default) \u2014 left untouched."
            if node.get("is_parallel_parked")
            else "Passthrough folder / bus \u2014 no pre-insert trim or fader adjustment applied."
        )
    )
    return _compose_explanation(
        node_name, "POST-TERM" if is_exempt else "PASSTHROUGH", COLORS["metadata"], "#7a8490",
        "Post-Terminal Bus (Exempt)" if is_exempt else str(node.get("track_type", "Folder / Bus")),
        rows, [note],
        _ExplanationLayout(
            footer="Click to trace path",
            footer_actions=(("pin", "Click to pin path trace"),),
            footer_meta=_bus_footer_meta(node),
            callout_first=True,
        ),
    )


def _explain_master_node(
    node_name: str,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
    graph_dict: Mapping[str, Any] | None = None,
) -> GraphNodeExplanation:
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    out_col = _level_color(out_pk, ctx.target_pk, default=COLORS["clean"])
    badge = "STEREO OUT" if ctx.daw_mode in ("cubase", "logic") else ("MAIN" if ctx.daw_mode == "studiopro" else "MASTER")
    rows = [
        PopoverRow("In (Pk / RMS)", _fmt_pair(in_pk, in_rms, ctx.rms_off), _level_color(in_pk, ctx.target_pk)),
        PopoverRow("Post-Fader Out", _fmt_pair(out_pk, out_rms, ctx.rms_off), out_col, bold=True),
    ]
    val = (graph_dict or {}).get("balance_validation") if isinstance(graph_dict, Mapping) else None
    eq_lines: list[str] = []
    if is_output_blocked_validation(val):
        assert isinstance(val, Mapping)
        buses = val.get("output_blocked_buses") or []
        preview = ", ".join(str(b) for b in buses[:4]) + (f" (+{len(buses) - 4} more)" if len(buses) > 4 else "")
        rows.append(PopoverRow("Dry Output", "Output Muted / Parked (0 tracks reach output)", COLORS["attention"], bold=True))
        eq_lines.append(f"Blocked at: {preview} \u2014 unmute or raise these template buses if audio should reach this output.")
    elif isinstance(val, Mapping) and val.get("solver_mode") == "v13":
        tp = val.get("dry_output_true_peak_db")
        if val.get("dry_output_verified"):
            tp_s = f" ({float(tp):.1f} dBTP)" if tp is not None else ""
            rows.append(PopoverRow("Dry Output", f"Dry Output Verified{tp_s}", COLORS["clean"], bold=True))
        elif val.get("true_peak_unverified"):
            rows.append(PopoverRow("Dry Output", "True Peak Unverified", COLORS["attention"], bold=True))
        elif val.get("dry_output_verified") is False:
            rows.append(PopoverRow("Dry Output", "Exceeds dry limit (-2 dBFS / -1 dBTP)", POPOVER_RED, bold=True))
        else:
            rows.append(PopoverRow("Dry Output", "No dry signal", COLORS["metadata"]))
        eq_lines.append(str(val.get("dry_output_scope_note") or DRY_OUTPUT_SCOPE_NOTE))
    else:
        rows.append(PopoverRow("Staging Mode", "Annotated only (0.0 dB fader)", COLORS["metadata"]))
        eq_lines.append("Master output is measured for peak/RMS verification and never altered on Create.")
    return _compose_explanation(
        node_name, badge, COLORS["metadata"], out_col, "Master Output \u00b7 Read-Only Monitor", rows, eq_lines,
        _ExplanationLayout(
            footer="Click to trace path",
            footer_actions=(("pin", "Click to pin path trace"),),
            footer_meta=_bus_footer_meta(node),
            callout_first=True,
        ),
    )


def _explain_blocked_node(
    node_name: str,
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
) -> GraphNodeExplanation:
    slot_lbl = _slot_label_for_node(ctx.daw_mode, node)
    err_msg = str(node.get("slot_a_blocked_error") or f"{slot_lbl} is occupied by an incompatible plugin.")
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    remedy = "Move the occupied insert down one slot in your template, or adjust Pre-Insert Trim in Session Config."
    rows = [
        PopoverRow("Bus In (Pk / RMS)", _fmt_pair(in_pk, in_rms, ctx.rms_off), "#dddddd"),
        PopoverRow(slot_lbl, "Occupied / Blocked", POPOVER_RED, bold=True),
        PopoverRow("Action", remedy, COLORS["attention"]),
    ]
    return _compose_explanation(
        node_name, f"{slot_lbl.upper()} BLOCKED", POPOVER_RED, POPOVER_RED,
        "Blocked Bus \u2014 Staging Refused", rows, [err_msg],
        _ExplanationLayout(
            footer="Resolve template slot conflict before Create",
            footer_meta=_bus_footer_meta(node),
            callout_first=True,
        ),
    )


def build_graph_node_explanation(
    node_name: str,
    role: str,
    node_dict: Mapping[str, Any],
    graph_dict: Mapping[str, Any] | None,
    *,
    render_ctx: LeafRenderContext,
    leaf_meta: LeafTrackMeta | None = None,
) -> GraphNodeExplanation:
    """Build structured math explanation for any Signal Flow Graph node role."""
    if role == "blocked" or node_dict.get("slot_a_blocked_error"):
        return _explain_blocked_node(node_name, node_dict, render_ctx)
    if role == "leaf":
        target_rms = safe_float(graph_dict.get("target_rms_db"), -18.0) if graph_dict else -18.0
        return _explain_leaf_node(node_name, node_dict, render_ctx, leaf_meta, target_rms=target_rms)
    if role == "terminal":
        return _explain_terminal_node(node_name, node_dict, render_ctx)
    if role == "master":
        return _explain_master_node(node_name, node_dict, render_ctx, graph_dict)
    if role in ("exempt", "folder"):
        return _explain_exempt_or_folder_node(node_name, role, node_dict, render_ctx)
    return _explain_bus_node(node_name, node_dict, render_ctx)


def build_bus_breakdown_card(
    node: Mapping[str, Any],
    ctx: LeafRenderContext,
) -> TableBreakdownCard | None:
    """Build a styled rich breakdown card for bus Cut / Fader / Net Δ hover cells."""
    name = str(node.get("track_name") or "Bus")
    badge = resolve_node_cut_badge(node)
    in_c = str(node.get("in_cut_id") or "").strip()
    out_c = str(node.get("out_cut_id") or "").strip()
    in_p, out_p = _opt_float(node.get("in_cut_potential_db")), _opt_float(node.get("cut_potential_db"))
    staged = bool(node.get("staged")) and ctx.staging_enabled
    if not _is_v13_node(node) and not staged:
        return None
    slot_lbl = _slot_label_for_node(ctx.daw_mode, node)
    trim_db = safe_float(node.get("recommended_trim_db"))
    fdr_db = safe_float(node.get("recommended_fader_db"))
    net_db = safe_float(node.get("net_gain_delta_db"))
    ride_room = ctx.fader_ceiling_db - fdr_db
    details: list[str] = []
    if in_c and out_c and in_p is not None and out_p is not None:
        lock_s = " \u00b7 Mandatory summing lock" if node.get("is_cut_locked") else ""
        details.append(
            f"In: Cut {in_c} ({format_db(in_p, signed=True)}) \u2192 Out: Cut {out_c} ({format_db(out_p, signed=True)}){lock_s}"
        )
    elif out_c and out_p is not None:
        details.append(f"Cut {out_c} shift: {format_db(out_p, signed=True)}")
    if staged and str(node.get("staging_strategy") or "") in ("trim_and_fader", "trim_only"):
        details.extend(_bus_incoming_trim_comp_lines(node, ctx, slot_lbl))
        short_slot = "Pre" if slot_lbl == "Pre-Gain" else slot_lbl
        details.append(
            f"{short_slot} {format_num(trim_db, signed=True)} + Fdr {format_num(fdr_db, signed=True)} = "
            f"Net \u0394 {format_db(net_db, signed=True)} ({ride_room:+.1f}\u00a0dB ride room on {_fmt_ceil(ctx.fader_ceiling_db)})"
        )
    if out_c and not node.get("is_overridden"):
        details.extend(_post_headroom_cut_lines(out_c, ctx))
    if node.get("is_rebalance_outlier") and node.get("outlier_driver"):
        pol = str(node.get("relaxation_policy") or "ordinary")
        details.append(f"Outlier driver: {node['outlier_driver']} ({pol} policy)")
    is_out = bool(node.get("is_rebalance_outlier"))
    if node.get("is_terminal"):
        sum_line, sum_col, acc_col = f"Net \u0394: {format_db(net_db, signed=True)} T (terminal mix ceiling)", "#78b7ff", "#ffaa00"
    elif _is_v13_node(node):
        sum_line, sum_col = _v13_accounting_summary(node, ctx)
        acc_col = COLORS["attention"] if (is_out or node.get("is_overridden")) else cut_badge_style(badge)[1]
    else:
        exp_net = (out_p - in_p) if (in_p is not None and out_p is not None) else 0.0
        ok = abs(net_db - exp_net) <= 0.15 and not node.get("is_overridden")
        sum_line = f"Net \u0394: {format_db(net_db, signed=True)} {'\u2713 (dry balance preserved)' if ok else '\u25b2'}"
        sum_col = COLORS["clean"] if ok else COLORS["attention"]
        acc_col = COLORS["attention"] if (not ok or is_out) else COLORS["clean"]
    cut_pot_s = f" ({format_db(out_p, signed=True)})" if (out_p is not None and badge not in ("", "\u2014")) else ""
    title = f"{name} \u00b7 Cut {badge}{cut_pot_s}" if badge and badge != "\u2014" else name
    return TableBreakdownCard(
        title=title, detail_lines=tuple(details), summary_line=sum_line,
        summary_color=sum_col, accent_color=acc_col, plain_text="\n".join([title, *details, sum_line]),
    )


def _build_v13_leaf_breakdown_card(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    ctx: LeafRenderContext,
) -> TableBreakdownCard:
    gain_lbl = capabilities_for_mode(ctx.daw_mode).gain_column_label(ctx.gain_mode)
    eff_fdr = safe_float(node.get("recommended_fader_db"))
    actual_pre = safe_float(node.get("clip_gain_db")) + safe_float(node.get("leaf_trim_db"))
    applied_inv = -actual_pre
    unrel = _opt_float(node.get("unrelaxed_pre_gain_db"))
    rel = max(safe_float(node.get("relaxation_db")), meta.outlier_relaxed_db if meta is not None else 0.0)
    qatt = safe_float(node.get("quantization_attenuation_db"))
    cut_id = str(node.get("out_cut_id") or "").strip()
    cut_pot = safe_float(node.get("cut_potential_db"))
    ride_room = ctx.fader_ceiling_db - eff_fdr
    title = f"Effective fader: {format_db(eff_fdr, signed=True)} \u00b7 Cut {cut_id} ({format_db(cut_pot, signed=True)})"
    inv_hdr = "Applied inverse fader" if (rel >= 0.05 or abs(qatt) >= 0.05) else "Raw inverse fader"
    details = [
        f"{inv_hdr}: {format_db(applied_inv, signed=True)} (cancels {format_db(actual_pre, signed=True)} {gain_lbl}) \u00b7 {ride_room:+.1f} dB ride room",
        f"Cut {cut_id} shift: {format_db(cut_pot, signed=True)} ({_profile_context_label(ctx)})",
        *_post_headroom_cut_lines(cut_id, ctx),
    ]
    if rel >= 0.05 and unrel is not None:
        details.append(f"Outlier peak relaxation: {format_db(unrel, signed=True)} \u2192 {format_db(actual_pre, signed=True)} (+{rel:.1f} dB)")
    is_out = bool(node.get("is_rebalance_outlier")) or (meta is not None and meta.rebalance_outlier)
    if is_out:
        src_lbl = "manual outlier" if (meta is not None and meta.rebalance_outlier_override is True) else "auto outlier"
        details.append(f"Outlier status: {src_lbl}")
    elif meta is not None and meta.rebalance_outlier_override is False:
        details.append("Outlier status: manually pinned to bulk")
    sum_line, sum_col = _v13_accounting_summary(node, ctx, fallback_relax=rel)
    net_val = safe_float(node.get("net_gain_delta_db"))
    drifted = abs(net_val - cut_pot) > 0.15
    acc_col = COLORS["attention"] if (rel >= 0.05 or drifted) else (
        COLORS["information"] if abs(cut_pot) >= 0.05 else COLORS["clean"]
    )
    return TableBreakdownCard(
        title=title, detail_lines=tuple(details), summary_line=sum_line,
        summary_color=sum_col, accent_color=acc_col, plain_text="\n".join([title, *details, sum_line]),
    )


def build_leaf_fader_breakdown_card(
    node: Mapping[str, Any],
    meta: LeafTrackMeta | None,
    ctx: LeafRenderContext,
) -> TableBreakdownCard:
    """Build a styled rich breakdown card for Signal Flow Table Cut / Fader / Net Δ hover tooltips."""
    eff_fdr = 0.0 if ctx.gain_staging_off else safe_float(node.get("recommended_fader_db"))
    net_val = 0.0 if ctx.gain_staging_off else safe_float(node.get("net_gain_delta_db"))
    if ctx.ignore_balance:
        title = f"Effective fader: {format_db(eff_fdr, signed=True)}"
        return TableBreakdownCard(
            title=title,
            detail_lines=("Unity mode: track fader held at 0.0 dB (no inverse fader shift).",),
            summary_line=f"Net track \u0394: {format_db(net_val, signed=True)} (unity faders)",
            summary_color="#bbbbbb",
            accent_color="#7a8490",
            plain_text="Unity mode: track fader held at 0.0 dB.",
        )
    if not ctx.gain_staging_off and _is_v13_node(node) and node.get("out_cut_id"):
        return _build_v13_leaf_breakdown_card(node, meta, ctx)

    title = f"Effective fader: {format_db(eff_fdr, signed=True)}"
    raw_lines = build_leaf_fader_breakdown_lines(
        node, meta, ctx.shift_summary, daw_mode=ctx.daw_mode, gain_mode=ctx.gain_mode,
    )
    detail_lines: tuple[str, ...] = tuple(
        ln for ln in raw_lines
        if not ln.startswith("Effective track fader:") and not ln.startswith("Net track delta:")
    )
    expected = ctx.shift_summary.total_uniform_shift_db if ctx.shift_summary.is_shifted else ctx.leaf_shift_db
    is_relaxed = meta is not None and meta.outlier_relaxed_db >= 0.05
    if abs(expected) >= 0.05 and abs(net_val - expected) <= 0.15:
        summary_line = (
            f"Net track \u0394: {format_db(net_val, signed=True)} \u2713 "
            "(uniform across TIER 0 \u2014 relative balance preserved)"
        )
        summary_color = "#78b7ff"
        accent_color = COLORS["attention"] if is_relaxed else COLORS["information"]
    elif abs(expected) < 0.05 and abs(net_val) <= 0.15:
        summary_line = f"Net track \u0394: {format_db(net_val, signed=True)} \u2713 (relative balance preserved)"
        summary_color = COLORS["clean"]
        accent_color = COLORS["clean"]
    else:
        summary_line = (
            f"Net track \u0394: {format_db(net_val, signed=True)} \u25b2 "
            f"(differs from {format_db(expected, signed=True)} TIER 0 baseline)"
        )
        summary_color = COLORS["attention"]
        accent_color = COLORS["attention"]
    return TableBreakdownCard(
        title=title, detail_lines=detail_lines, summary_line=summary_line,
        summary_color=summary_color, accent_color=accent_color, plain_text="\n".join(raw_lines),
    )


def _render_table_breakdown_html(card: TableBreakdownCard) -> str:
    title_html = (
        f"<div style='color:#ffffff; font-weight:bold; font-size:8.8pt; margin-bottom:4px;'>"
        f"{html.escape(card.title)}</div>"
    )
    details_html = "".join(
        f"<div style='color:#c8d0da; font-size:7.6pt; margin-bottom:2px;'>{html.escape(line)}</div>"
        for line in card.detail_lines
    )
    summary_html = (
        f"<table width='100%' cellspacing='0' cellpadding='0' style='margin-top:5px;'>"
        f"<tr><td style='border-top:1px solid #303844; padding-top:5px; "
        f"color:{card.summary_color}; font-weight:bold; font-size:7.9pt;'>"
        f"{html.escape(card.summary_line)}</td></tr></table>"
        if card.summary_line
        else ""
    )
    return f"<div style='margin:0;'>{title_html}{details_html}{summary_html}</div>"


def _render_rows_table_html(rows: tuple[PopoverRow, ...]) -> str:
    if not rows:
        return ""
    parts: list[str] = []
    for r in rows:
        parts.append(
            f"<tr>"
            f"<td style='color:#a2acb8; padding:1px 10px 1px 0; white-space:nowrap;'>{html.escape(r.label)}</td>"
            f"<td align='right' style='color:{r.color_hex}; {'font-weight:bold;' if r.bold else ''} padding:1px 0;'>"
            f"{html.escape(r.value)}</td>"
            f"</tr>"
        )
        if r.subtext:
            parts.append(
                f"<tr><td colspan='2' style='color:#7c8694; font-size:7.4pt; padding:0 0 2px 0;'>"
                f"{html.escape(r.subtext)}</td></tr>"
            )
    return f"<table width='100%' cellspacing='0' cellpadding='0' style='font-size:8.4pt;'>{''.join(parts)}</table>"


def _render_callout_box_html(exp: GraphNodeExplanation) -> str:
    if not exp.equation_lines and not exp.callout_summary:
        return ""
    is_err = exp.accent_color == POPOVER_RED
    bg = _BLOCKED_CALLOUT_BG if is_err else _CALLOUT_BG
    bdr = _BLOCKED_CALLOUT_BORDER if is_err else _CALLOUT_BORDER
    txt_col = POPOVER_RED if is_err else "#cdd5df"
    body_parts = [
        f"<div style='color:{txt_col}; margin-bottom:2px;'>{html.escape(line)}</div>"
        for line in exp.equation_lines
    ]
    if exp.callout_summary:
        body_parts.append(
            f"<div style='color:{exp.callout_summary_color}; font-weight:bold; margin-top:3px;'>"
            f"{html.escape(exp.callout_summary)}</div>"
        )
    return (
        f"<table width='100%' cellspacing='0' cellpadding='0' style='margin-top:6px; margin-bottom:6px;'>"
        f"<tr><td style='background-color:{bg}; border:1px solid {bdr}; "
        f"border-left:2px solid {exp.accent_color}; padding:6px 8px; font-size:7.6pt;'>"
        f"{''.join(body_parts)}</td></tr></table>"
    )


def _render_footer_html(exp: GraphNodeExplanation) -> str:
    meta_html = (
        f"<div style='color:#8d97a4; font-size:7.7pt; margin-bottom:3px;'>{html.escape(exp.footer_meta)}</div>"
        if exp.footer_meta
        else ""
    )
    if exp.footer_actions:
        link_css = "color:#78b7ff; text-decoration:none; font-weight:bold;"
        parts = [
            f"<a href='{html.escape(href)}' style='{link_css}'>{html.escape(label)}</a>"
            for href, label in exp.footer_actions
        ]
        sep = " <span style='color:#5c6674;'>&middot;</span> "
        act_html = f"<div style='font-size:8pt;'>{sep.join(parts)}</div>"
    elif exp.footer:
        act_col = POPOVER_RED if exp.accent_color == POPOVER_RED else "#78b7ff"
        act_html = f"<div style='color:{act_col}; font-size:7.8pt;'>{html.escape(exp.footer)}</div>"
    else:
        act_html = ""
    if not meta_html and not act_html:
        return ""
    return (
        f"<table width='100%' cellspacing='0' cellpadding='0' style='margin-top:6px;'>"
        f"<tr><td style='border-top:1px solid #2e3540; padding-top:5px;'>"
        f"{meta_html}{act_html}</td></tr></table>"
    )


def _render_explanation_html(exp: GraphNodeExplanation) -> str:
    badge_html = ""
    if exp.badge:
        if exp.badge_bg and exp.badge_border:
            badge_html = (
                f"<table cellspacing='0' cellpadding='0' align='right'><tr>"
                f"<td style='background-color:{exp.badge_bg}; border:1px solid {exp.badge_border}; "
                f"padding:1px 7px; color:{exp.badge_color}; font-weight:bold; font-size:7.6pt; white-space:nowrap;'>"
                f"{html.escape(exp.badge)}</td></tr></table>"
            )
        else:
            badge_html = f"<span style='color:{exp.badge_color}; font-weight:bold; font-size:8pt;'>{html.escape(exp.badge)}</span>"
    header = (
        f"<table width='100%' cellspacing='0' cellpadding='0'><tr>"
        f"<td style='color:#ffffff; font-weight:bold; font-size:9.5pt; padding-right:8px;'>{html.escape(exp.title)}</td>"
        f"<td align='right'>{badge_html}</td>"
        f"</tr></table>"
    )
    sub = (
        f"<div style='color:#9aa4b0; font-size:7.9pt; margin-top:2px; margin-bottom:6px;'>{html.escape(exp.subtitle)}</div>"
        if exp.subtitle
        else ""
    )
    top_tbl = _render_rows_table_html(exp.rows)
    callout = _render_callout_box_html(exp)
    bot_tbl = _render_rows_table_html(exp.bottom_rows)
    body = f"{callout}{top_tbl}{bot_tbl}" if exp.callout_first else f"{top_tbl}{callout}{bot_tbl}"
    foot = _render_footer_html(exp)
    return f"<div style='margin:0;'>{header}{sub}{body}{foot}</div>"


class TableBreakdownPopover(QFrame):
    """Non-activating, styled dark hover card anchored to a Signal Flow Table cell."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setObjectName("sfTableBreakdownPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setMaximumWidth(TABLE_POPOVER_MAX_WIDTH)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(0)
        self._body = QLabel("")
        self._body.setWordWrap(True)
        self._body.setTextFormat(Qt.TextFormat.RichText)
        self._body.setMaximumWidth(TABLE_POPOVER_MAX_WIDTH - 28)
        self._body.setStyleSheet("border: none; background: transparent; color: #dddddd;")
        lay.addWidget(self._body)
        self._current_plain: str = ""

    @property
    def plain_text(self) -> str:
        return self._current_plain

    def _compute_placement(self, cell_rect: QRect, avail: QRect) -> QPoint:
        w, h = self.width(), self.height()
        x = max(avail.left(), min(cell_rect.left(), avail.right() - w + 1))
        below_y = cell_rect.bottom() + 4
        above_y = cell_rect.top() - h - 4
        if below_y + h <= avail.bottom() + 1:
            return QPoint(x, max(avail.top(), below_y))
        if above_y >= avail.top():
            return QPoint(x, above_y)
        return QPoint(x, max(avail.top(), min(below_y, avail.bottom() - h + 1)))

    def show_for_cell(
        self,
        card: TableBreakdownCard,
        cell_rect: QRect,
        *,
        anchor_widget: QWidget | None = None,
    ) -> None:
        """Show styled breakdown card anchored below/above *cell_rect* (global screen coords)."""
        self._current_plain = card.plain_text
        self.setStyleSheet(
            f"QFrame#sfTableBreakdownPopover {{ background-color: {_TABLE_POPOVER_BG}; "
            f"border: 1px solid {_TABLE_POPOVER_BORDER}; border-left: 3px solid {card.accent_color}; "
            f"border-radius: 5px; }}"
        )
        self._body.setText(_render_table_breakdown_html(card))
        fm = self._body.fontMetrics()
        widest = max(
            (fm.horizontalAdvance(t) for t in (card.title, *card.detail_lines, card.summary_line) if t),
            default=280,
        )
        body_w = max(280, min(TABLE_POPOVER_MAX_WIDTH - 28, widest + 20))
        self._body.setFixedWidth(body_w)
        self.adjustSize()
        screen = (
            QApplication.screenAt(cell_rect.center())
            or (anchor_widget.screen() if anchor_widget is not None else None)
            or QApplication.primaryScreen()
        )
        if screen is not None:
            pos = self._compute_placement(cell_rect, screen.availableGeometry())
        else:
            pos = QPoint(cell_rect.left(), cell_rect.bottom() + 4)
        self.move(pos)
        self.show()

    def dismiss(self) -> None:
        if self.isVisible():
            self.hide()


class GraphNodeHoverPopover(QFrame):
    """Non-activating rich math inspector popover with clickable path-trace/edit footer actions."""

    pin_requested = Signal(str)
    edit_requested = Signal(str)
    hover_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setObjectName("sfNodeHoverPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMaximumWidth(POPOVER_MAX_WIDTH)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(0)
        self._body = QLabel("")
        self._body.setWordWrap(True)
        self._body.setTextFormat(Qt.TextFormat.RichText)
        self._body.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self._body.setOpenExternalLinks(False)
        self._body.setMaximumWidth(POPOVER_MAX_WIDTH - 28)
        self._body.setStyleSheet("border: none; background: transparent; color: #dddddd;")
        self._body.linkActivated.connect(self._on_link_activated)
        self._body.linkHovered.connect(self._on_link_hovered)
        lay.addWidget(self._body)
        self._current_node: str | None = None
        self._current_plain: str = ""
        self._hovered = False

    @property
    def current_node(self) -> str | None:
        return self._current_node

    @property
    def plain_text(self) -> str:
        return self._current_plain

    @property
    def is_hovered(self) -> bool:
        return self._hovered

    def _on_link_hovered(self, href: str) -> None:
        self._body.setCursor(Qt.CursorShape.PointingHandCursor if href else Qt.CursorShape.ArrowCursor)

    def _on_link_activated(self, href: str) -> None:
        node = self._current_node
        if not node:
            return
        if href == "edit":
            self.edit_requested.emit(node)
        else:
            self.pin_requested.emit(node)
        if self.isVisible():
            self.dismiss()

    def enterEvent(self, event: QEnterEvent) -> None:
        self._hovered = True
        self.hover_changed.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._hovered = False
        self._body.setCursor(Qt.CursorShape.ArrowCursor)
        self.hover_changed.emit(False)
        super().leaveEvent(event)

    def _compute_placement(self, anchor_rect: QRect, avail: QRect) -> QPoint:
        w, h = self.width(), self.height()
        clamped_y = max(avail.top(), min(anchor_rect.top(), avail.bottom() - h + 1))
        clamped_x = max(avail.left(), min(anchor_rect.left(), avail.right() - w + 1))
        candidates = (
            QPoint(anchor_rect.right() + 10, clamped_y),
            QPoint(anchor_rect.left() - w - 10, clamped_y),
            QPoint(clamped_x, anchor_rect.bottom() + 8),
            QPoint(clamped_x, anchor_rect.top() - h - 8),
        )
        for pt in candidates:
            rect = QRect(pt.x(), pt.y(), w, h)
            if avail.contains(rect) and not rect.intersects(anchor_rect):
                return pt
        best = candidates[0]
        x = max(avail.left(), min(best.x(), avail.right() - w + 1))
        y = max(avail.top(), min(best.y(), avail.bottom() - h + 1))
        return QPoint(x, y)

    def show_for_node(
        self,
        node_name: str,
        explanation: GraphNodeExplanation,
        anchor_rect: QRect,
        *,
        anchor_widget: QWidget | None = None,
    ) -> None:
        """Render *explanation* and show it non-occluding beside *anchor_rect* (global screen coords)."""
        self._current_node = node_name
        self._current_plain = explanation.plain_text
        self.setStyleSheet(
            f"QFrame#sfNodeHoverPopover {{ background-color: {_POPOVER_BG}; "
            f"border: 1px solid {_POPOVER_BORDER}; border-left: 3px solid {explanation.accent_color}; "
            f"border-radius: 5px; }}"
        )
        self._body.setText(_render_explanation_html(explanation))
        self._body.setFixedWidth(POPOVER_MAX_WIDTH - 28)
        self.adjustSize()
        screen = (
            QApplication.screenAt(anchor_rect.center())
            or (anchor_widget.screen() if anchor_widget is not None else None)
            or QApplication.primaryScreen()
        )
        if screen is not None:
            pos = self._compute_placement(anchor_rect, screen.availableGeometry())
        else:
            pos = QPoint(anchor_rect.right() + 10, anchor_rect.top())
        self.move(pos)
        self.show()

    def dismiss(self) -> None:
        """Hide popover cleanly without disturbing focus."""
        self._current_node = None
        self._hovered = False
        self._body.setCursor(Qt.CursorShape.ArrowCursor)
        if self.isVisible():
            self.hide()
