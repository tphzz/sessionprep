"""Flat single-view Detector Finding Cards renderer for the Phase 2 File report.

Renders single-view diagnostic cards with fixed-width alignment rails across
Wide, Compact, and Narrow (400 px FileReportPane) layouts using Qt
QTextBrowser-safe HTML tables.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any
from urllib.parse import quote

from sessionpreplib.audio_utils import dbfs_offset
from sessionpreplib.detectors.stereo_spectral import format_optional_freq_range
from sessionpreplib.repair_verification import CheckOutcome

from ..helpers import esc
from ..theme import COLORS
from .report_triage import triage_buttons_html, triage_note_box_html
from .verification import channel_names, verification_status

_CARD_SURFACE = "#242424"
_CARD_BORDER = "#3a3a3a"
_CARD_ACTIVE_SURFACE = "#282e37"
_CARD_ACTIVE_BORDER = "#4499ff"
_CARD_STRIP_BG = "#1b1b1b"
_CARD_STRIP_BORDER = "#303030"
_SCOPE_PILL_BG = "#1c1c1c"
_SCOPE_PILL_BORDER = "#383838"

# WCAG AA >= 5.5:1 badge (foreground, background, border) palettes.
_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "problem": ("#ff8080", "#351818", "#732c2c"),
    "attention": ("#ffbe44", "#33260f", "#73551f"),
    "information": ("#74baff", "#172a40", "#2f5785"),
    "clean": ("#5cd66c", "#162d1b", "#2d6138"),
    "neutral": ("#cccccc", "#292929", "#4a4a4a"),
}

_STRIPE_COLORS: dict[str, str] = {
    "problem": COLORS["problems"],
    "attention": COLORS["attention"],
    "information": COLORS["information"],
    "info": COLORS["information"],
    "clean": COLORS["clean"],
    "neutral": COLORS["metadata"],
}


@dataclass(frozen=True, slots=True)
class CardColumnWidths:
    """Fixed pixel column tracks aligning badges, titles, triage, and actions."""

    badge_w: int
    triage_w: int
    repair_w: int
    vis_w: int
    help_w: int


def format_timecode(sample: int, samplerate: int) -> str:
    """Format *sample* as human-readable ``MM:SS.d`` timecode."""
    if samplerate <= 0:
        return "00:00.0"
    sec = max(0.0, float(sample) / float(samplerate))
    minutes = int(sec) // 60
    rem = sec - minutes * 60
    return f"{minutes:02d}:{rem:04.1f}"


def _fmt_db(value: Any, unit: str = " dBFS", places: int = 1) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or math.isnan(value):
        return "\u2014"
    return f"{value:.{places}f}".replace("inf", "\u221e").replace("-", "\u2212") + unit


def _single_issue_scope(issue: Any, track: Any) -> str:
    sr = getattr(track, "samplerate", 0) or 0
    total = getattr(track, "total_samples", 0) or 0
    start = int(issue.sample_start)
    end = start if issue.sample_end is None else int(issue.sample_end)
    if total > 0 and start <= 0 and end >= total - 1:
        if isinstance(issue.channel, Integral) and getattr(track, "channels", 1) == 2:
            return "Left channel" if int(issue.channel) == 0 else "Right channel"
        return "Whole track"
    tc = format_timecode(start, sr)
    if end > start and sr > 0:
        tc_end = format_timecode(end, sr)
        if tc_end != tc:
            tc = f"{tc}\u2013{tc_end}"
    if isinstance(issue.channel, Integral):
        tc += f" \u00b7 Ch {int(issue.channel) + 1}"
    return tc


def build_card_scope_pill(
    det_id: str,
    result: Any,
    track: Any,
    *,
    paired_counts: str = "",
    outcome: Any = None,
) -> str:
    """Build the compact human-readable scope pill (zero raw sample indices)."""
    freq_text = (
        format_optional_freq_range(result.data.get("spectral_freq_range_hz"))
        if det_id == "stereo_compat" and result is not None
        else None
    )
    if paired_counts:
        if det_id == "dc_offset" and outcome == CheckOutcome.RESOLVED:
            return "Whole track \u2192 Cleared"
        return f"{paired_counts} \u00b7 {freq_text}" if freq_text else paired_counts
    if result is None:
        return ""
    if det_id in ("format_consistency", "length_consistency"):
        return "Session-wide"
    if det_id == "dc_offset":
        return "Whole track" if result.data.get("dc_warn") else ""
    if det_id == "dual_mono":
        return "Whole track \u00b7 L=R" if result.data.get("dual_mono") else ""
    if det_id == "silence":
        return "Whole track" if result.data.get("is_silent") else ""
    if det_id == "clipping":
        runs = int(result.data.get("runs") or result.data.get("float_over_runs") or 0)
        if runs > 0:
            if runs == 1 and len(result.issues or ()) == 1:
                return _single_issue_scope(result.issues[0], track)
            return f"{runs} {'range' if runs == 1 else 'ranges'}"
    issues = list(result.issues or ())
    if det_id == "stereo_compat":
        n = len(issues)
        if n > 0:
            base = f"{n} {'region' if n == 1 else 'regions'}"
            return f"{base} \u00b7 {freq_text}" if freq_text else base
        return freq_text or "Whole track"
    if len(issues) == 1:
        return _single_issue_scope(issues[0], track)
    if len(issues) > 1:
        return f"{len(issues)} regions"
    return ""


def _stereo_metrics_line(data: dict[str, Any], summary_text: str) -> str:
    parts: list[str] = []
    if isinstance(data.get("min_window_corr"), (int, float)):
        parts.append(f"Min corr {_fmt_db(data['min_window_corr'], '', 2)}")
    if isinstance(data.get("lr_corr"), (int, float)):
        parts.append(f"Whole corr {_fmt_db(data['lr_corr'], '', 2)}")
    if isinstance(data.get("mono_loss_db"), (int, float)):
        parts.append(f"Mono loss {_fmt_db(data['mono_loss_db'], ' dB', 1)}")
    max_win = data.get("max_window_mono_loss_db")
    whole = data.get("mono_loss_db")
    if (
        isinstance(max_win, (int, float))
        and math.isfinite(max_win)
        and (not isinstance(whole, (int, float)) or max_win > whole + 0.5)
    ):
        prefix = "Low-end loss up to" if data.get("has_low_end") else "Region loss up to"
        parts.append(f"{prefix} {_fmt_db(max_win, ' dB', 1)}")
    return " \u00b7 ".join(parts) if parts else summary_text


def _dc_metrics_line(data: dict[str, Any], track: Any, config: dict[str, Any], summary_text: str) -> str:
    if not isinstance(data.get("dc_db"), (int, float)):
        return summary_text
    thr = config.get("dc_offset_warn_db", -40.0)
    parts = [
        f"DC offset {_fmt_db(data['dc_db'], ' dBFS', 1)}",
        f"Warning threshold {_fmt_db(thr, ' dBFS', 1)}",
    ]
    if "signed_dc" in data and getattr(track, "channels", 0) > 1:
        lin_thr = 10.0 ** (float(thr) / 20.0)
        ch = [i for i, m in enumerate(data["signed_dc"]) if abs(m) > lin_thr]
        if ch:
            parts.append(f"Affected: {channel_names(ch, track.channels)}")
    return " \u00b7 ".join(parts)


def _clipping_metrics_line(data: dict[str, Any], summary_text: str) -> str:
    if isinstance(data.get("runs"), int) and data["runs"] > 0:
        runs = int(data["runs"])
        parts = [f"{runs} clipped {'range' if runs == 1 else 'ranges'} detected"]
        if isinstance(data.get("peak_dbfs"), (int, float)):
            parts.append(f"Peak {_fmt_db(data['peak_dbfs'], ' dBFS', 1)}")
        return " \u00b7 ".join(parts)
    if data.get("float_over_0dbfs"):
        over_runs = int(data.get("float_over_runs") or 0)
        peak_db = data.get("float_over_peak_db")
        parts = []
        if isinstance(peak_db, (int, float)):
            parts.append(f"Unclipped float peaks up to {float(peak_db):+.1f} dBFS")
        if over_runs > 0:
            parts.append(f"{over_runs} {'range' if over_runs == 1 else 'ranges'}")
        return " \u00b7 ".join(parts) if parts else summary_text
    return summary_text


def build_card_metrics_line(
    det_id: str,
    result: Any,
    track: Any,
    config: dict[str, Any],
    summary_text: str,
) -> str:
    """Build concise, human-readable single-line metrics for any of the 11 detectors."""
    if result is None or result.error or not result.applicable:
        return summary_text
    data = result.data or {}
    if det_id == "clipping":
        return _clipping_metrics_line(data, summary_text)
    if det_id == "stereo_compat":
        return _stereo_metrics_line(data, summary_text)
    if det_id == "dc_offset" and data.get("dc_warn"):
        return _dc_metrics_line(data, track, config, summary_text)
    if det_id == "subsonic" and isinstance(data.get("subsonic_ratio_db"), (int, float)):
        cutoff = config.get("subsonic_hz", 30)
        thr = config.get("subsonic_warn_ratio_db", -20.0)
        return (
            f"Energy \u2264 {cutoff:g} Hz: {_fmt_db(data['subsonic_ratio_db'], ' dB', 1)} "
            f"relative to program \u00b7 Warning threshold {_fmt_db(thr, ' dB', 1)}"
        )
    if det_id == "ultrasonic" and isinstance(data.get("band_dbfs"), (int, float)):
        parts = [f"Energy > 24.1 kHz: {_fmt_db(data['band_dbfs'], ' dBFS RMS', 1)}"]
        if isinstance(data.get("ratio_db"), (int, float)):
            parts.append(f"Relative: {_fmt_db(data['ratio_db'], ' dB', 1)}")
        return " \u00b7 ".join(parts)
    if det_id == "one_sided_silence" and isinstance(data.get("l_rms_db"), (int, float)):
        off = dbfs_offset(config)
        return (
            f"Left RMS {_fmt_db(data['l_rms_db'] + off, ' dBFS', 1)} \u00b7 "
            f"Right RMS {_fmt_db(data['r_rms_db'] + off, ' dBFS', 1)}"
        )
    return summary_text


def _status_presentation(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(badge_label, style_key, stripe_hex)`` for *row*."""
    outcome = row.get("outcome")
    special = verification_status(outcome)
    if special is not None:
        label, _color = special
        if outcome == CheckOutcome.RESOLVED:
            return label, "clean", _STRIPE_COLORS["clean"]
        if outcome == CheckOutcome.FAILED:
            return label, "attention", _STRIPE_COLORS["attention"]
        return label, "neutral", _STRIPE_COLORS["neutral"]
    sev = row.get("severity", "information")
    key = "information" if sev == "info" else sev
    base_label = {
        "problem": "Problem",
        "attention": "Attention",
        "information": "Information",
        "clean": "Clean",
    }.get(key, "Information")
    if outcome == CheckOutcome.NEW:
        base_label += " \u00b7 New after repair"
    style_key = key if key in _BADGE_STYLES else "information"
    return base_label, style_key, _STRIPE_COLORS.get(key, COLORS["information"])


def _badge_pill_html(label: str, style_key: str, *, allow_wrap: bool = False) -> str:
    fg, bg, border = _BADGE_STYLES.get(style_key, _BADGE_STYLES["information"])
    if allow_wrap:
        return (
            '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
            f'<td style="background-color:{bg}; border:1px solid {border}; '
            f'padding:1px 6px; color:{fg}; font-weight:600;">'
            f"{esc(label)}</td></tr></table>"
        )
    return (
        '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td style="background-color:{bg}; border:1px solid {border}; '
        f'padding:1px 6px; color:{fg}; font-weight:600; white-space:nowrap;">'
        f"<nobr>{esc(label)}</nobr></td></tr></table>"
    )


def _scope_pill_html(text: str, *, allow_wrap: bool = False) -> str:
    if not text:
        return ""
    if allow_wrap:
        return (
            '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
            f'<td style="background-color:{_SCOPE_PILL_BG}; border:1px solid {_SCOPE_PILL_BORDER}; '
            f'padding:1px 6px; color:{COLORS["metadata"]};">'
            f"{esc(text)}</td></tr></table>"
        )
    return (
        '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td style="background-color:{_SCOPE_PILL_BG}; border:1px solid {_SCOPE_PILL_BORDER}; '
        f'padding:1px 6px; color:{COLORS["metadata"]}; white-space:nowrap;">'
        f"<nobr>{esc(text)}</nobr></td></tr></table>"
    )


def _link_html(scheme: str, key: str, label: str, title: str = "", *, active_pill: bool = False) -> str:
    target = scheme + ":" + quote(str(key), safe="")
    if active_pill:
        return (
            '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
            '<td style="background-color:#1f3552; border:1px solid #4499ff; padding:1px 6px;">'
            f'<a href="{esc(target)}" title="{esc(title)}" '
            f'style="color:#a8d4ff; text-decoration:none; font-weight:600;"><nobr>{label}</nobr></a>'
            "</td></tr></table>"
        )
    return (
        f'<a href="{esc(target)}" title="{esc(title)}" '
        f'style="color:{COLORS["information"]}; text-decoration:none;"><nobr>{label}</nobr></a>'
    )


def _measure_px(font_metrics: Any, text: str, fallback_per_char: float = 7.2) -> int:
    if font_metrics is not None and hasattr(font_metrics, "horizontalAdvance"):
        return int(font_metrics.horizontalAdvance(text))
    return int(round(len(text) * fallback_per_char))


def compute_card_columns(
    rows: list[dict[str, Any]],
    *,
    compact: bool,
    action_size: Any,
    font_metrics: Any = None,
) -> CardColumnWidths:
    """Compute consistent fixed pixel column widths across all cards in a report."""
    labels = [_status_presentation(r)[0] for r in rows] or ["Information"]
    min_badge = max(_measure_px(font_metrics, "Information") + 20, 84)
    badge_w = max(min_badge, max(_measure_px(font_metrics, lbl) + 22 for lbl in labels))
    triage_w = 110
    first_repair_id = next((r["id"] for r in rows if r.get("review_repair")), None)
    repair_size = action_size("report-repair", first_repair_id, "Review repair") if (action_size and first_repair_id) else None
    if compact and first_repair_id is None:
        repair_w = 0
    elif repair_size is not None:
        repair_w = max(126, repair_size.width())
    else:
        repair_w = max(126, _measure_px(font_metrics, "Review repair") + 32)

    vis_labels: list[str] = ["Visualize"]
    for row in rows:
        if row.get("retry"):
            vis_labels.append("Retry")
        if src := row.get("location_source"):
            vis_labels.append(f"Show {src}" if compact else f"Show {src} locations")
    vis_w = max(56, max(_measure_px(font_metrics, lbl) + 10 for lbl in vis_labels))
    help_w = max(34 if compact else 44, _measure_px(font_metrics, "Help") + 16)
    return CardColumnWidths(badge_w=badge_w, triage_w=triage_w, repair_w=repair_w, vis_w=vis_w, help_w=help_w)


def _vis_action_html(row: dict[str, Any], *, short_source: bool) -> str:
    parts: list[str] = []
    if row.get("retry"):
        parts.append(_link_html("report-retry", row["id"], "Retry", "Retry repair verification"))
    if src := row.get("location_source"):
        full_label = f"Show {src} locations"
        label = f"Show {src}" if short_source else full_label
        parts.append(_link_html(f"report-{src}", row["id"], label, full_label))
    elif row.get("visualize_labels"):
        parts.append(
            _link_html(
                "report-visualize",
                row["id"],
                "Visualize",
                "Show only this detector's locations and fit the whole file",
            )
        )
    return " &nbsp;".join(parts)


def _repair_anchor_html(key: str, action_size: Any) -> str:
    size = action_size("report-repair", key, "Review repair") if action_size else None
    dims = f' width="{size.width()}" height="{size.height()}"' if size is not None else ' width="126" height="24"'
    link = _link_html("report-repair", key, "Review repair", "Open repair settings for this finding")
    return (
        f'<table{dims} cellspacing="0" cellpadding="0"><tr>'
        f'<td{dims} align="center" valign="middle">{link}</td></tr></table>'
    )


def _paired_comparison_html(row: dict[str, Any], *, narrow: bool) -> str:
    comparison = row.get("comparison") or []
    if not comparison:
        return ""
    outcome = row.get("outcome")
    after_color = (
        "#5cd66c"
        if outcome == CheckOutcome.RESOLVED
        else ("#ffbe44" if outcome in (CheckOutcome.NEW, CheckOutcome.REMAINING) else COLORS["text"])
    )
    if narrow:
        lines: list[str] = []
        for label, before, after in comparison:
            lines.append(
                f'<div style="margin-top:3px;"><b>{esc(label)}</b><br>'
                f'<span style="color:{COLORS["metadata"]};">Original:</span> {esc(before)}<br>'
                f'<span style="color:{COLORS["metadata"]};">Corrected:</span> '
                f'<span style="color:{after_color};">{esc(after)}</span></div>'
            )
        body = "".join(lines)
    else:
        chunks = [
            f'<span style="color:{COLORS["metadata"]};">{esc(label)}:</span> '
            f"{esc(before)} "
            f'<span style="color:{after_color};">\u2192 {esc(after)}</span>'
            for label, before, after in comparison
        ]
        body = ' &nbsp;&nbsp;&middot;&nbsp;&nbsp; '.join(chunks)
    note_parts = [n for n in (row.get("comparison_note"),) if n]
    note_html = (
        f'<div style="margin-top:3px; color:{COLORS["metadata"]};">{esc(" · ".join(note_parts))}</div>'
        if note_parts
        else ""
    )
    return (
        '<table width="100%" cellpadding="0" cellspacing="0" '
        'style="margin-top:6px; border-collapse:collapse;"><tr>'
        f'<td style="background-color:{_CARD_STRIP_BG}; border:1px solid {_CARD_STRIP_BORDER}; '
        f'padding:4px 8px; color:{COLORS["text"]};">{body}{note_html}</td></tr></table>'
    )


def _card_body_rows(row: dict[str, Any], *, narrow: bool) -> list[str]:
    out: list[str] = []
    if row.get("comparison"):
        out.append(_paired_comparison_html(row, narrow=narrow))
    else:
        metrics = row.get("metrics_line") or row.get("summary") or ""
        if metrics:
            out.append(f'<div style="margin-top:5px; color:{COLORS["text"]};">{esc(metrics)}</div>')
        custom = (row.get("custom_fragment") or "").strip()
        if custom:
            if custom.lower().startswith("<tr"):
                out.append(f'<table cellpadding="0" cellspacing="0" style="margin-top:4px; border-collapse:collapse;">{custom}</table>')
            else:
                out.append(f'<div style="margin-top:4px;">{custom}</div>')
    outcome = row.get("outcome")
    attribution = row.get("repair_attribution") or ""
    hint = row.get("hint") or ""
    eff = row.get("triage")
    is_auto = eff is not None and eff.is_auto_accepted
    if outcome == CheckOutcome.RESOLVED and (attribution or is_auto):
        auto_note = "Auto-marked Accepted (click \u2713 to reopen manually)" if is_auto else ""
        parts = [p for p in (attribution, auto_note) if p]
        out.append(f'<div style="margin-top:4px; color:#5cd66c;">{esc(" \u00b7 ".join(parts))}</div>')
    else:
        if hint and hint != "\u2014":
            out.append(
                f'<div style="margin-top:4px; color:{COLORS["text"]};">'
                f'<span style="color:{COLORS["metadata"]};">Next step:</span> {esc(hint)}</div>'
            )
        if attribution:
            out.append(f'<div style="margin-top:3px; color:{COLORS["metadata"]};">{esc(attribution)}</div>')
    if eff is not None and eff.comment:
        note_box = triage_note_box_html(
            row.get("track_filename"), row["id"], eff.comment, show_edit=not narrow, full_width=True
        )
        out.append(f'<div style="margin-top:6px;">{note_box}</div>')
    return out


def _row_scope_text(row: dict[str, Any]) -> str:
    if scope := row.get("scope_pill"):
        return str(scope)
    loc = row.get("location")
    if loc and loc != "\u2014":
        return str(loc)
    return str(row.get("count") or "")


def min_wide_title_scope_width(rows: list[dict[str, Any]], font_metrics: Any = None) -> int:
    """Return the minimum middle-column pixel width so titles + scope pills never wrap in wide mode."""
    if not rows:
        return 220
    needed = 220
    for row in rows:
        title_w = _measure_px(font_metrics, str(row.get("title") or "")) + 8
        scope = _row_scope_text(row)
        scope_w = (_measure_px(font_metrics, scope) + 26) if scope else 0
        needed = max(needed, title_w + scope_w + 16)
    return needed


def min_compact_header_width(
    rows: list[dict[str, Any]],
    badge_w: int,
    font_metrics: Any = None,
) -> int:
    """Return the minimum viewport width so compact card headers fit without horizontal scroll."""
    needed = 0
    for row in rows:
        title = str(row.get("title") or "")
        scope = _row_scope_text(row)
        title_w = _measure_px(font_metrics, title) + 12
        if scope and len(title) + len(scope) <= 36:
            row_w = title_w + _measure_px(font_metrics, scope) + 30
        else:
            row_w = title_w
        needed = max(needed, badge_w + row_w + 56)
    return needed


def _title_with_scope_html(row: dict[str, Any], *, compact: bool = False) -> str:
    title_html = f'<nobr><b>{esc(row["title"])}</b></nobr>'
    scope = _row_scope_text(row)
    if not scope:
        return title_html
    if compact and len(str(row.get("title") or "")) + len(scope) > 36:
        return (
            f'<div>{title_html}</div>'
            f'<div style="margin-top:3px;">{_scope_pill_html(scope, allow_wrap=True)}</div>'
        )
    return (
        '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td valign="middle" style="white-space:nowrap;">{title_html}</td>'
        f'<td valign="middle" style="padding-left:8px;">{_scope_pill_html(scope)}</td>'
        "</tr></table>"
    )


def _render_wide_card_header(
    row: dict[str, Any],
    cols: CardColumnWidths,
    *,
    active_help: Any,
    action_size: Any,
) -> str:
    key = row["id"]
    badge_label, style_key, _stripe = _status_presentation(row)
    badge = _badge_pill_html(badge_label, style_key)
    eff = row.get("triage")
    triage_html = (
        triage_buttons_html(row.get("track_filename"), key, eff, size=24)
        if eff is not None and row.get("severity") != "clean"
        else ""
    )
    repair_html = (
        _repair_anchor_html(key, action_size)
        if row.get("review_repair")
        else (
            f'<table width="{cols.repair_w}" height="1" cellspacing="0" cellpadding="0">'
            f'<tr><td width="{cols.repair_w}" style="color:transparent; font-size:1px;"></td></tr></table>'
        )
    )
    vis_html = _vis_action_html(row, short_source=False) or ""
    help_html = (
        _link_html("report-help", key, "Help", f'Help for {row["title"]}', active_pill=(key == active_help))
        if row.get("help")
        else ""
    )
    return (
        '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td width="{cols.badge_w}" valign="middle">{badge}</td>'
        f'<td valign="middle" style="padding-right:8px;">{_title_with_scope_html(row, compact=False)}</td>'
        f'<td width="{cols.triage_w}" valign="middle" align="left">{triage_html}</td>'
        '<td width="8"></td>'
        f'<td width="{cols.repair_w}" valign="middle" align="center">{repair_html}</td>'
        '<td width="10"></td>'
        f'<td width="{cols.vis_w}" valign="middle" align="left">{vis_html}</td>'
        f'<td width="{cols.help_w}" valign="middle" align="right">{help_html}</td>'
        "</tr></table>"
    )


def _render_compact_card(
    row: dict[str, Any],
    cols: CardColumnWidths,
    *,
    active_help: Any,
    action_size: Any,
) -> str:
    key = row["id"]
    badge_label, style_key, _stripe = _status_presentation(row)
    header = (
        '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td width="{cols.badge_w}" valign="middle">{_badge_pill_html(badge_label, style_key)}</td>'
        f'<td valign="middle">{_title_with_scope_html(row, compact=True)}</td>'
        "</tr></table>"
    )
    eff = row.get("triage")
    triage_html = (
        triage_buttons_html(row.get("track_filename"), key, eff, size=24)
        if eff is not None and row.get("severity") != "clean"
        else ""
    )
    repair_html = (
        _repair_anchor_html(key, action_size)
        if row.get("review_repair")
        else (
            f'<table width="{cols.repair_w}" height="1" cellspacing="0" cellpadding="0">'
            f'<tr><td width="{cols.repair_w}" style="color:transparent; font-size:1px;"></td></tr></table>'
            if cols.repair_w > 0
            else ""
        )
    )
    vis_html = _vis_action_html(row, short_source=True) or ""
    help_html = (
        _link_html("report-help", key, "Help", f'Help for {row["title"]}', active_pill=(key == active_help))
        if row.get("help")
        else ""
    )
    repair_cell = (
        f'<td width="{cols.repair_w}" valign="middle" align="center">{repair_html}</td>'
        if cols.repair_w > 0
        else ""
    )
    footer = (
        '<table width="100%" cellpadding="0" cellspacing="0" '
        'style="margin-top:8px; border-collapse:collapse;"><tr>'
        f'<td width="{cols.triage_w}" valign="middle" align="left">{triage_html}</td>'
        "<td>&nbsp;</td>"
        f"{repair_cell}"
        f'<td width="{cols.vis_w}" valign="middle" align="left" style="padding-left:8px;">{vis_html}</td>'
        f'<td width="{cols.help_w}" valign="middle" align="right">{help_html}</td>'
        "</tr></table>"
    )
    return header + "".join(_card_body_rows(row, narrow=False)) + footer


def _render_narrow_card(row: dict[str, Any], *, active_help: Any, action_size: Any) -> str:
    key = row["id"]
    badge_label, style_key, _stripe = _status_presentation(row)
    parts = [
        f"<div>{_badge_pill_html(badge_label, style_key, allow_wrap=True)}</div>",
        f'<div style="margin-top:4px;"><b>{esc(row["title"])}</b></div>',
    ]
    if scope := _row_scope_text(row):
        parts.append(f'<div style="margin-top:3px;">{_scope_pill_html(scope, allow_wrap=True)}</div>')
    parts.extend(_card_body_rows(row, narrow=True))
    eff = row.get("triage")
    if eff is not None and row.get("severity") != "clean":
        parts.append(
            f'<div style="margin-top:6px;">{triage_buttons_html(row.get("track_filename"), key, eff, size=22)}</div>'
        )
    if row.get("review_repair"):
        parts.append(f'<div style="margin-top:6px;">{_repair_anchor_html(key, action_size)}</div>')
    links: list[str] = []
    if vis := _vis_action_html(row, short_source=True):
        links.append(vis)
    if row.get("help"):
        links.append(
            _link_html("report-help", key, "Help", f'Help for {row["title"]}', active_pill=(key == active_help))
        )
    if links:
        parts.append(
            '<table cellpadding="0" cellspacing="0" style="margin-top:6px; border-collapse:collapse;"><tr>'
            + "".join(f'<td valign="middle" style="padding-right:10px;">{lnk}</td>' for lnk in links)
            + "</tr></table>"
        )
    return "".join(parts)


def render_finding_cards_html(
    rows: list[dict[str, Any]],
    *,
    compact: bool,
    narrow: bool,
    active_help: Any,
    action_size: Any,
    font_metrics: Any = None,
) -> list[str]:
    """Render all File-tab detector findings as flat, aligned single-view cards."""
    cols = compute_card_columns(rows, compact=compact, action_size=action_size, font_metrics=font_metrics)
    cards: list[str] = []
    for row in rows:
        key = row["id"]
        token = quote(key, safe="")
        _label, _style_key, stripe_color = _status_presentation(row)
        is_active = key == active_help
        surface = _CARD_ACTIVE_SURFACE if is_active else _CARD_SURFACE
        border = _CARD_ACTIVE_BORDER if is_active else _CARD_BORDER
        pad = "6px 8px" if narrow else "8px 12px"
        if narrow:
            inner = _render_narrow_card(row, active_help=active_help, action_size=action_size)
        elif compact:
            inner = _render_compact_card(row, cols, active_help=active_help, action_size=action_size)
        else:
            inner = _render_wide_card_header(row, cols, active_help=active_help, action_size=action_size) + "".join(
                _card_body_rows(row, narrow=False)
            )
        cards.append(
            '<table width="100%" cellpadding="0" cellspacing="0" '
            'style="margin-top:8px; border-collapse:collapse;"><tr>'
            f'<td width="3" style="background-color:{stripe_color};"></td>'
            f'<td style="background-color:{surface}; border:1px solid {border}; '
            f'padding:{pad}; color:{COLORS["text"]};">'
            f'<a name="finding-{token}"></a>{inner}</td>'
            "</tr></table>"
        )
    return cards
