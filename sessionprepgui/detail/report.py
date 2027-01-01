"""HTML report rendering for the GUI."""

from __future__ import annotations

import inspect
import logging
import math
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any
from urllib.parse import quote

from sessionpreplib.chunks import chunk_sizes, STANDARD_CHUNKS, detect_origin
from sessionpreplib.detector import TrackDetector
from sessionpreplib.models import GAIN_STAGING_OFF, GAIN_STAGING_PRESERVE_MIX
from sessionpreplib.repair_verification import CheckOutcome, audition_results, detector_check, original_report_track, separate_rumble_finding
from sessionpreplib.triage import (
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_DAW_WORK,
    collect_summary_triage_items,
    compute_track_triage_summary,
    resolve_effective_triage,
    summarize_triage_items,
)
from .repair_options import track_repair_options
from ..theme import COLORS, FILE_COLOR_PEAK_CAPPED, FILE_COLOR_RMS_TARGET
from ..helpers import esc
from .report_style import REPORT_SECTION_HEADING, REPORT_SECTION_SIZE, REPORT_TITLE_SIZE
from .report_cards import (
    build_card_metrics_line,
    build_card_scope_pill,
    render_finding_cards_html,
)
from .report_normalization import build_processor_header_bundle
from .report_triage import (
    empty_filter_message_html,
    filter_summary_items,
    render_daw_work_punch_cards_html,
    track_triage_badge_html,
    triage_buttons_html,
)
from .verification import comparison_readings


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def _severity_meta(severity):
    key = "information" if severity == "info" else severity
    return {
        "problem": (COLORS["problems"], "Problem"),
        "attention": (COLORS["attention"], "Attention"),
        "information": (COLORS["information"], "Information"),
        "clean": (COLORS["clean"], "Clean"),
    }.get(key, (COLORS["information"], "Information"))


def _guidance(hint):
    if not hint:
        return "\u2014"
    if hint == "request reprint / check limiting":
        return "Request a clean reprint or check limiting."
    return hint[0].upper() + hint[1:]


def _location_text(result):
    ranges = [(i.sample_start, i.sample_end, i.channel) for i in result.issues]
    if not ranges:
        ranges = [(r[0], r[1], r[2] if len(r) > 2 else None) for r in (result.data.get("ranges") or [])
                  if isinstance(r, (tuple, list)) and len(r) >= 2]
    valid = []
    for start, end, channel in ranges:
        try:
            start = int(start)
            end = start if end is None else int(end)
        except (TypeError, ValueError, OverflowError):
            continue
        if 0 <= start <= end:
            value = f"Samples {start}\u2013{end}" if end != start else f"Sample {start}"
            if isinstance(channel, Integral):
                value += f" · Ch {channel + 1}"
            valid.append(value)
    if not valid:
        return "\u2014", ""
    return (valid[0] if len(valid) == 1 else f"{len(valid)} locations",
            "; ".join(valid))


def _link(scheme, key, label, title=""):
    target = scheme + ":" + quote(str(key), safe="")
    return (f'<a href="{esc(target)}" title="{esc(title)}" '
            f'style="color:{COLORS["information"]}; text-decoration:none;">{label}</a>')


def _table_header(labels, widths, *, table_width="100%"):
    cells = [_finding_cell(esc(label), width, header=True, index=i, columns=len(widths))
             for i, (label, width) in enumerate(zip(labels, widths))]
    # Qt drops a heading's bottom margin before a table; the table carries it.
    return (f'<table width="{table_width}" cellpadding="0" cellspacing="0" '
            'style="margin-top:8px; border-collapse:collapse;">'
            '<tr>' + "".join(cells) + '</tr>')


def _render_gain_staging_summary_line(session) -> str:
    gs_mode = session.effective_gain_staging_mode()
    link_style = f'color:{COLORS["information"]}; text-decoration:none;'
    if gs_mode == GAIN_STAGING_PRESERVE_MIX:
        bal_html = (
            f'Gain Staging: Preserve Mix (inverse faders) &middot; Switch: '
            f'<a href="gain_staging:unity" style="{link_style}">Unity</a> &middot; '
            f'<a href="gain_staging:off" style="{link_style}">Off</a>'
        )
    elif gs_mode == GAIN_STAGING_OFF:
        bal_html = (
            f'Gain Staging: Off (0.0 dB pre-insert &amp; faders &mdash; repairs still available) &middot; Switch: '
            f'<a href="gain_staging:preserve_mix" style="{link_style}">Preserve Mix</a> &middot; '
            f'<a href="gain_staging:unity" style="{link_style}">Unity</a>'
        )
    else:
        bal_html = (
            f'Gain Staging: Unity (0.0 dB faders &mdash; incoming mix balance ignored) &middot; Switch: '
            f'<a href="gain_staging:preserve_mix" style="{link_style}">Preserve Mix</a> &middot; '
            f'<a href="gain_staging:off" style="{link_style}">Off</a>'
        )
    return f'<p style="color:{COLORS["metadata"]}; margin-top:0; margin-bottom:6px;">{bal_html}</p>'


def _render_summary_triage_rows(
    items, category: str, *, color: str, label: str, compact: bool, narrow: bool, tracks: dict,
) -> list[str]:
    if narrow:
        out = ['<table width="100%" cellpadding="0" cellspacing="0" style="margin-top:8px; border-collapse:collapse;">']
        for it in items:
            buttons = triage_buttons_html(it.track_filename, it.finding_id, it.effective, size=22)
            review = _link("report-review", it.track_filename, "Review file") if it.track_filename else ""
            note_body = esc(it.effective.comment).replace("\n", "<br>")
            note = (
                f'<div style="margin-top:4px; color:{COLORS["text"]};">'
                f'<span style="color:{COLORS["metadata"]}; font-weight:600;">Note:</span> {note_body}</div>'
                if it.effective.comment
                else ""
            )
            head = (
                f'<table width="100%" cellpadding="0" cellspacing="0"><tr>'
                f'<td><b>{esc(it.title)}</b></td><td align="right">{buttons}</td></tr></table>'
            )
            who = f'<b>{esc(it.track_filename)}</b> &middot; ' if it.track_filename else ""
            body = (
                f'{head}<div style="margin-top:3px; color:{COLORS["metadata"]};">{who}{esc(it.detail)}</div>'
                f'<div style="margin-top:2px;">{esc(_guidance(it.hint))}</div>{note}'
                + (f'<div style="margin-top:4px;">{review}</div>' if review else "")
            )
            out.append("<tr>" + _finding_cell(body, None) + "</tr>")
        out.append("</table>")
        return out

    widths = ("24%", "38%", "22%", "16%") if compact else ("17%", "21%", "34%", "16%", "12%")
    labels = (
        ("Finding", "Affected file / Next step", "Triage", "Action")
        if compact
        else ("Finding", "Affected file", "Next step / Note", "Triage", "Action")
    )
    out = [_table_header(labels, widths)]
    for it in items:
        detail = it.detail
        track = tracks.get(it.track_filename) if it.track_filename else None
        if track is not None and it.detector_id == "clipping" and not it.auto_cleared:
            res = detector_check(track, "clipping", pending=bool(track._cache.get("repair_verification_pending"))).remaining_result
            if res is not None and isinstance(res.data.get("runs"), int) and res.data["runs"] > 0:
                runs = res.data["runs"]
                detail = f'{runs} clipped {"range" if runs == 1 else "ranges"}'
        finding = f'<b>{esc(it.title)}</b><br><span style="color:{color};">{label}</span>'
        file_text = (f'<b>{esc(it.track_filename)}</b><br>' if it.track_filename else "")
        file_text += f'<span style="color:{COLORS["metadata"]};">{esc(detail)}</span>'
        note_body = esc(it.effective.comment).replace("\n", "<br>")
        note_html = (
            f'<br><span style="color:{COLORS["metadata"]}; font-weight:600;">Note:</span> '
            f'<span style="color:{COLORS["text"]};">{note_body}</span>'
            if it.effective.comment
            else ""
        )
        next_html = esc(_guidance(it.hint)) + note_html
        buttons = triage_buttons_html(it.track_filename, it.finding_id, it.effective, size=22 if compact else 24)
        action = _link("report-review", it.track_filename, "Review file", f"Review {it.track_filename}") if it.track_filename else ""
        values = (
            (finding, f"{file_text}<br>{next_html}", buttons, action)
            if compact
            else (finding, file_text, next_html, buttons, action)
        )
        out.append("<tr>" + "".join(
            _finding_cell(value, width, index=i, columns=len(widths))
            for i, (value, width) in enumerate(zip(values, widths))
        ) + "</tr>")
    out.append("</table>")
    return out


def _render_summary_clean_section(summary, findings_anchor: str) -> tuple[list[str], str]:
    groups = summary.get("clean") or []
    count = sum(max(len(g.get("items") or []), int(bool(g.get("standalone")))) for g in groups)
    if not count:
        return [], findings_anchor
    color, label = _severity_meta("clean")
    widths = ("22.13%", "22.72%", "42.62%", "12.53%")
    out = [
        f'<p style="font-size:{REPORT_SECTION_SIZE}; color:{color};'
        f' font-weight:bold; margin-bottom:6px;">{findings_anchor}'
        f'{label} &middot; {count} {"finding" if count == 1 else "findings"}</p>',
        _table_header(("Finding", "Affected file", "Next step", "Action"), widths),
    ]
    for group in groups:
        items = group.get("items") or []
        refs = group.get("item_refs") or []
        if not items and not group.get("standalone"):
            continue
        for index in range(max(1, len(items))):
            ref = refs[index] if index < len(refs) else None
            filename = ref.get("filename") if ref else None
            detail = ref.get("detail", "") if ref else (items[index] if items else "\u2014")
            finding = f'<b>{esc(group.get("title", ""))}</b><br><span style="color:{color};">{label}</span>'
            file_text = (f'<b>{esc(filename)}</b><br>' if filename else "")
            file_text += f'<span style="color:{COLORS["metadata"]};">{esc(detail)}</span>'
            action = _link("report-review", filename, "Review file", f"Review {filename}") if filename else ""
            values = (finding, file_text, esc(_guidance(group.get("hint"))), action)
            out.append("<tr>" + "".join(
                _finding_cell(value, width, index=i, columns=len(widths))
                for i, (value, width) in enumerate(zip(values, widths))
            ) + "</tr>")
    out.append("</table>")
    return out, ""


def _render_summary_with_triage(
    parts: list[str],
    summary,
    session,
    all_items: list[Any],
    *,
    show_clean: bool,
    triage_filter: str,
    compact: bool,
    narrow: bool,
) -> str:
    stats = summarize_triage_items(all_items)
    tracks = {t.filename: t for t in session.tracks}
    if triage_filter == TRIAGE_FILTER_DAW_WORK:
        parts.append(render_daw_work_punch_cards_html(all_items, narrow=narrow))
        return "\n".join(parts)

    visible = filter_summary_items(all_items, triage_filter)
    findings_anchor = '<a name="report-findings"></a>'
    for category, severity in (("problems", "problem"), ("attention", "attention"), ("information", "information")):
        cat_items = [it for it in visible if it.category == category]
        if not cat_items:
            continue
        color, label = _severity_meta(severity)
        heading_label = "Problems" if category == "problems" else label
        parts.append(
            f'<p style="font-size:{REPORT_SECTION_SIZE}; color:{color};'
            f' font-weight:bold; margin-bottom:6px;">{findings_anchor}'
            f'{heading_label} &middot; {len(cat_items)} '
            f'{"finding" if len(cat_items) == 1 else "findings"}</p>'
        )
        findings_anchor = ""
        parts.extend(_render_summary_triage_rows(
            cat_items, category, color=color, label=label, compact=compact, narrow=narrow, tracks=tracks,
        ))
    if triage_filter == TRIAGE_FILTER_ALL and show_clean:
        clean_parts, findings_anchor = _render_summary_clean_section(summary, findings_anchor)
        parts.extend(clean_parts)
    if findings_anchor:
        parts.append(empty_filter_message_html(triage_filter, stats.total_trackable, stats.daw_work_count))
    return "\n".join(parts)


def _render_legacy_summary_categories(
    parts: list[str], summary, counts: dict[str, int], *, show_clean: bool,
) -> str:
    tracks: dict[str, Any] = {}
    widths = ("22.13%", "22.72%", "42.62%", "12.53%")
    findings_anchor = '<a name="report-findings"></a>'
    for category in ("problems", "attention", "information", "clean"):
        if category == "clean" and not show_clean:
            continue
        groups = summary.get(category) or []
        if not counts[category]:
            continue
        severity = {"problems": "problem", "clean": "clean"}.get(category, category)
        color, label = _severity_meta(severity)
        count = counts[category]
        parts.append(f'<p style="font-size:{REPORT_SECTION_SIZE}; color:{color};'
                     f' font-weight:bold; margin-bottom:6px;">{findings_anchor}'
                     f'{label if category != "problems" else "Problems"} &middot; '
                     f'{count} {"finding" if count == 1 else "findings"}</p>')
        findings_anchor = ""
        parts.append(_table_header(("Finding", "Affected file", "Next step", "Action"), widths))
        for group in groups:
            items = group.get("items") or []
            refs = group.get("item_refs") or []
            if not items and not group.get("standalone"):
                continue
            for index in range(max(1, len(items))):
                ref = refs[index] if index < len(refs) else None
                filename = ref.get("filename") if ref else None
                detail = ref.get("detail", "") if ref else (items[index] if items else "\u2014")
                track = tracks.get(filename) if filename else None
                result = (detector_check(track, "clipping", pending=bool(track._cache.get("repair_verification_pending"))).remaining_result
                          if track and group.get("detector_id") == "clipping" else None)
                if result is not None and group.get("detector_id") == "clipping":
                    runs = result.data.get("runs")
                    if isinstance(runs, int) and runs > 0:
                        detail = f'{runs} clipped {"range" if runs == 1 else "ranges"}'
                finding = f'<b>{esc(group.get("title", ""))}</b><br><span style="color:{color};">{label}</span>'
                file_text = (f'<b>{esc(filename)}</b><br>' if filename else "")
                file_text += f'<span style="color:{COLORS["metadata"]};">{esc(detail)}</span>'
                action = _link("report-review", filename, "Review file", f"Review {filename}") if filename else ""
                values = (finding, file_text, esc(_guidance(group.get("hint"))), action)
                parts.append("<tr>" + "".join(
                    _finding_cell(value, width, index=i, columns=len(widths))
                    for i, (value, width) in enumerate(zip(values, widths))) + "</tr>")
        parts.append("</table>")
    if findings_anchor:
        parts.append(f'<p style="color:{COLORS["metadata"]};">'
                     f'{findings_anchor}No findings to show.</p>')
    return "\n".join(parts)


def render_summary_html(
    summary, *, show_faders=True, show_clean=True, session=None,
    triage_filter: str = TRIAGE_FILTER_ALL, compact: bool = False, narrow: bool = False,
):
    """Render compact findings while keeping file and finding counts distinct."""
    categories = ("problems", "attention", "information", "clean")
    all_items = collect_summary_triage_items(summary, session) if session is not None else []
    if session is not None:
        counts = {
            "problems": sum(1 for it in all_items if it.category == "problems"),
            "attention": sum(1 for it in all_items if it.category == "attention"),
            "information": sum(1 for it in all_items if it.category == "information"),
            "clean": sum(max(len(g.get("items") or []), int(bool(g.get("standalone"))))
                         for g in summary.get("clean") or []),
        }
    else:
        counts = {key: sum(max(len(g.get("items") or []), int(bool(g.get("standalone"))))
                           for g in summary.get(key) or []) for key in categories}
    clean, total = int(summary.get("clean_count", 0)), int(summary.get("total_ok", 0))
    parts = [f'<p style="font-size:{REPORT_TITLE_SIZE}; font-weight:600;'
             f' margin-top:0; margin-bottom:8px;">Session health</p>',
             f'<p style="margin-top:0; margin-bottom:8px;"><b>{clean} of {total} files clean</b></p>']
    overview = summary.get("overview") or {}
    if overview.get("most_common_sr") is not None:
        parts.append(f'<p style="color:{COLORS["metadata"]}; margin-top:0;">'
                     f'Session format: {esc(overview["most_common_sr"])} Hz / '
                     f'{esc(overview.get("most_common_bd", "?"))}</p>')
    if session is not None:
        parts.append(_render_gain_staging_summary_line(session))
    parts.append(f'<p style="color:{COLORS["metadata"]}; margin-top:0; margin-bottom:8px;">'
                 f'Attention {counts["attention"]} &middot; Information {counts["information"]}</p>')
    for key, label in (("verification_pending", "Checking repaired audio"), ("verification_failed", "Unable to verify")):
        if names := summary.get(key):
            parts.append(f'<p style="color:{COLORS["attention"]};">{label} · {esc(", ".join(names))}</p>')
    if session is not None:
        return _render_summary_with_triage(
            parts, summary, session, all_items, show_clean=show_clean,
            triage_filter=triage_filter, compact=compact, narrow=narrow,
        )
    return _render_legacy_summary_categories(parts, summary, counts, show_clean=show_clean)


_log = logging.getLogger(__name__)


def _layout_variant(render_html, args, verbose, fallback, **layout):
    """Render an optional narrower layout, keeping ``fallback`` when unavailable.

    Only keywords the override declares (or ``**kwargs``) are passed, and a
    failing variant never takes the File report down with it.
    """
    if not all(_accepts(render_html, name) for name in layout):
        return fallback
    try:
        return render_html(*args, verbose=verbose, **layout) or fallback
    except Exception:  # noqa: BLE001 - third-party renderers must not break the report
        _log.exception("Processor layout variant %s failed; using the wider one", layout)
        return fallback


def _accepts(render_html, name):
    """Processor overrides written before a layout keyword existed keep working."""
    try:
        parameters = inspect.signature(render_html).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is p.VAR_KEYWORD for p in parameters)


def _finding_cell(body, width, *, header=False, active=False, index=0, columns=1, expanded=False, valign="top"):
    size = f' width="{width}"' if width is not None else ""
    background = COLORS["surface"] if header or active else COLORS["bg"]
    padding = 4
    left = 12 if index == 0 else 6
    right = 12 if index == columns - 1 else 6
    rule = "" if expanded else f' border-bottom:1px solid {COLORS["accent"]};'
    return (f'<td{size} valign="{valign}" style="padding:{padding}px {right}px {padding}px {left}px;{rule}'
            f' background-color:{background}; color:{COLORS["text"]};">'
            f'{body}</td>')


def visualizable_issues(result, track):
    """Return existing locations that can safely be shown in this waveform."""
    if result is None or result.error or not result.applicable or track.total_samples <= 0 or track.channels <= 0:
        return []
    valid = []
    for issue in result.issues or []:
        start, end, channel = issue.sample_start, issue.sample_end, issue.channel
        if (not isinstance(start, Integral) or isinstance(start, bool)
                or not 0 <= start < track.total_samples):
            continue
        if end is not None and (not isinstance(end, Integral) or isinstance(end, bool)
                                or not start <= end < track.total_samples):
            continue
        if channel is not None and (not isinstance(channel, Integral) or isinstance(channel, bool)
                                    or not 0 <= channel < track.channels):
            continue
        if isinstance(issue.label, str) and issue.label:
            valid.append(issue)
    return valid


def _repair_action(scheme, key, label, action_size):
    # A native form action occupies this cell in the interactive browser.
    # The link also provides the static report and keyboard reading order.
    size = action_size(scheme, key, label) if action_size else None
    dimensions = f' width="{size.width()}" height="{size.height()}"' if size else ''
    link = _link(scheme, key, f"<nobr>{label}</nobr>")
    return (f'<table{dimensions} cellspacing="0" cellpadding="0"><tr>'
            f'<td{dimensions} align="center" valign="middle">{link}</td></tr></table>')


def _render_findings_heading(data: dict, *, narrow: bool, action_size: Any) -> str:
    badge = track_triage_badge_html(data.get("triage_summary"))
    heading = (
        f'<p style="{REPORT_SECTION_HEADING} color:{COLORS["heading"]};">'
        f'<a name="report-findings"></a>Detector findings</p>'
    )
    if narrow:
        rows = [f'<tr><td valign="middle">{heading}</td></tr>']
        if badge:
            rows.append(f'<tr><td style="padding-top:4px; padding-bottom:8px;">{badge}</td></tr>')
        if data.get("can_review_repairs"):
            action = _repair_action("report-repairs", "track", "Track repairs…", action_size)
            rows.append(f'<tr><td align="left" style="padding-top:2px;">{action}</td></tr>')
        return (
            '<div><table width="100%" cellspacing="0" cellpadding="0" style="margin-top:16px;">'
            + "".join(rows)
            + "</table>"
        )
    if badge:
        heading_cell = (
            f'<table cellpadding="0" cellspacing="0"><tr>'
            f'<td valign="middle">{heading}</td>'
            f'<td valign="middle" style="padding-left:10px;">{badge}</td>'
            f'</tr></table>'
        )
    else:
        heading_cell = heading
    heading_row = f'<td valign="middle">{heading_cell}</td>'
    if data.get("can_review_repairs"):
        action = _repair_action("report-repairs", "track", "Track repairs…", action_size)
        heading_row += f'<td align="right">{action}</td>'
    return (
        '<div><table width="100%" cellspacing="0" cellpadding="0" style="margin-top:16px;"><tr>'
        + heading_row
        + "</tr></table>"
    )


def render_prepared_track_report(
    data,
    *,
    expanded=(),
    compact=False,
    narrow=False,
    active_help=None,
    action_size=None,
    font_metrics=None,
    normalization_expanded: bool | None = None,
):
    """Render cached track data with collapsible normalization card and flat Finding Cards.

    ``expanded`` is retained as a no-op parameter for API compatibility now
    that finding cards surface metrics, paired readings, and actions directly.
    When ``normalization_expanded`` is ``None``, tracks with active headroom
    warnings auto-expand while healthy tracks default to the compact collapsed card.
    """
    del expanded
    norm_open = (
        bool(data.get("normalization_has_warning"))
        if normalization_expanded is None
        else bool(normalization_expanded)
    )
    if norm_open:
        if narrow:
            header = data.get("header_narrow", data.get("header_compact", data["header"]))
        elif compact:
            header = data.get("header_compact", data["header"])
        else:
            header = data["header"]
    else:
        if narrow:
            header = data.get(
                "header_collapsed_narrow",
                data.get("header_narrow", data.get("header_compact", data["header"])),
            )
        elif compact:
            header = data.get(
                "header_collapsed_compact",
                data.get("header_compact", data["header"]),
            )
        else:
            header = data.get("header_collapsed", data["header"])
    parts = [header, _render_findings_heading(data, narrow=narrow, action_size=action_size)]
    if failure := data.get("source_failure"):
        parts.append(
            f'<p style="color:{COLORS["attention"]};">Unable to verify · {esc(failure)} &nbsp; '
            + _link("report-retry", "track", "Retry")
            + "</p>"
        )
    rows = data["rows"]
    if not rows:
        parts.append(f'<p style="color:{COLORS["metadata"]};">No findings to show.</p></div>')
        return "\n".join(parts)
    parts.extend(
        render_finding_cards_html(
            rows,
            compact=compact,
            narrow=narrow,
            active_help=active_help,
            action_size=action_size,
            font_metrics=font_metrics,
        )
    )
    parts.append("</div>")
    return "\n".join(parts)


def render_track_detail_html(track, session=None, *, show_clean=True, verbose=False):
    """Render a static compact view; interactive browsers cache prepared data."""
    return render_prepared_track_report(
        prepare_track_report(track, session, show_clean=show_clean, verbose=verbose))


def _track_findings(track, config):
    """Keep the source detector and a qualifying local repair observation distinct."""
    signals = audition_results(track, corrected=True, pending=bool(track._cache.get("repair_verification_pending")))
    for key in dict.fromkeys((*track.detector_results, *signals)):
        result = track.detector_results.get(key) or signals[key]
        yield key, key, result, None
    local = separate_rumble_finding(track, config)
    if local:
        evidence = local.corrected if local.corrected and local.corrected.issues else local.original
        yield "subsonic-local", "subsonic", evidence, local


def select_report_source(data, corrected):
    """Select cached row evidence without rereading the file or recomputing detectors."""
    for row in data["rows"]:
        if "source_labels" in row:
            original, repaired = row["source_labels"]
            row["visualize_labels"] = repaired if corrected else original
            row["location_source"] = None
            if not row["visualize_labels"]:
                if corrected and original and row.get("outcome") == CheckOutcome.RESOLVED:
                    row["location_source"] = "original"
                elif not corrected and repaired and row.get("outcome") == CheckOutcome.NEW:
                    row["location_source"] = "corrected"


# ---------------------------------------------------------------------------
# Fader table
# ---------------------------------------------------------------------------

def render_fader_table_html(session) -> str:
    """Render the fader offset table as an HTML table."""
    rows = []
    for t in session.tracks:
        if t.status != "OK":
            rows.append(
                f'<tr><td style="color:{COLORS["problems"]}">{esc(t.filename)}</td>'
                f'<td>Error</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td>'
                f'<td style="color:{COLORS["problems"]}">ERR</td></tr>'
            )
            continue

        pr = next(iter(t.processor_results.values()), None) if t.processor_results else None
        fmt_str = f"{t.samplerate/1000:.0f}k/{t.bitdepth}"

        if pr and pr.classification == "Silent":
            rows.append(
                f'<tr><td style="color:{COLORS["metadata"]}">{esc(t.filename)}</td>'
                f'<td>{fmt_str}</td><td>Silent</td><td>0.0 dB</td><td>0.0 dB</td>'
                f'<td style="color:{COLORS["attention"]}">SILENT</td></tr>'
            )
            continue

        gs_off = bool(pr and pr.data.get("gain_staging_off"))
        classification = "Off" if gs_off else (pr.classification if pr else "Unknown")
        gain_db = 0.0 if gs_off else (pr.gain_db if pr else 0.0)
        fader_offset = 0.0 if gs_off else (pr.data.get("fader_offset", 0.0) if pr else 0.0)

        is_clipped = False
        clip_r = t.detector_results.get("clipping")
        if clip_r:
            is_clipped = bool(clip_r.data.get("is_clipped"))

        if gs_off or classification == "Skip":
            type_color = COLORS["dim"]
        elif "Peak" in classification:
            type_color = FILE_COLOR_PEAK_CAPPED.name()
        elif classification == "Noise Floor":
            type_color = COLORS["attention"]
        else:
            type_color = FILE_COLOR_RMS_TARGET.name()
        status_color = COLORS["problems"] if is_clipped else COLORS["clean"]
        status_label = "CLIP" if is_clipped else "OK"

        rows.append(
            f'<tr>'
            f'<td>{esc(t.filename)}</td>'
            f'<td>{fmt_str}</td>'
            f'<td style="color:{type_color}">{esc(classification)}</td>'
            f'<td>{gain_db:+.1f} dB</td>'
            f'<td style="font-weight:bold; color:{COLORS["clean"]}">{fader_offset:+.1f} dB</td>'
            f'<td style="color:{status_color}">{status_label}</td>'
            f'</tr>'
        )

    header = (
        '<table cellpadding="4" cellspacing="0" style="border-collapse:collapse; width:100%;">'
        '<tr style="border-bottom:1px solid #555;">'
        f'<th align="left" style="color:{COLORS["heading"]}">Track</th>'
        f'<th align="left" style="color:{COLORS["heading"]}">Format</th>'
        f'<th align="center" style="color:{COLORS["heading"]}">Gain Mode</th>'
        f'<th align="right" style="color:{COLORS["heading"]}">Gain</th>'
        f'<th align="right" style="color:{COLORS["heading"]}">Fader</th>'
        f'<th align="right" style="color:{COLORS["heading"]}">Status</th>'
        '</tr>'
    )
    return header + "\n".join(rows) + "</table>"


# ---------------------------------------------------------------------------
# Per-track detail
# ---------------------------------------------------------------------------

def _fmt_chunk_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def _format_track_duration(seconds: float) -> str:
    val = float(seconds)
    if not math.isfinite(val):
        return "00:00.0"
    tenths = max(0, int(round(val * 10.0)))
    total_sec, frac = divmod(tenths, 10)
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}.{frac:d}"
    return f"{minutes:02d}:{secs:02d}.{frac:d}"


def _append_track_metadata_parts(parts: list, track, *, include_samples: bool = False) -> None:
    fmt = f"{track.samplerate:,} Hz / {esc(track.bitdepth)} / {track.channels}ch"
    dur = _format_track_duration(track.duration_sec)
    sample_suffix = (
        f" ({track.total_samples:,} samples)"
        if include_samples and track.total_samples > 0
        else ""
    )
    parts.append(
        f'<div style="color:{COLORS["metadata"]}; margin-top:4px;">'
        f"{fmt} &nbsp;&middot;&nbsp; {dur}{sample_suffix}</div>"
    )

    cache = getattr(track, "_cache", None)
    meta_key = (
        track.filepath,
        getattr(track, "source_file_signature", None),
        tuple(getattr(track, "chunk_ids", None) or ()),
        chunk_sizes,
        detect_origin,
    )
    cached = cache.get("_report_file_meta") if isinstance(cache, dict) else None
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == meta_key:
        notable, origin = cached[1]
    else:
        try:
            notable = [(name, size) for name, size in chunk_sizes(track.filepath) if name not in STANDARD_CHUNKS]
        except (ValueError, OSError):
            notable = []
        origin = detect_origin(track.chunk_ids, track.filepath)
        if isinstance(cache, dict):
            cache["_report_file_meta"] = (meta_key, (notable, origin))
    meta_parts = []
    if notable:
        chunk_parts = [f"{esc(name.strip())} ({_fmt_chunk_size(size)})" for name, size in notable]
        meta_parts.append(f'Chunks: {" &middot; ".join(chunk_parts)}')
    if origin:
        meta_parts.append(f"Origin: {esc(origin)}")
    if meta_parts:
        parts.append(f'<div style="color:{COLORS["metadata"]}; margin-top:4px;">{" / ".join(meta_parts)}</div>')


def _attach_check_details(row: dict, check, det_id: str, track, config: dict) -> None:
    row["outcome"] = check.outcome
    row["retry"] = check.outcome == CheckOutcome.FAILED and not track._cache.get("repair_error")
    row["source_labels"] = tuple(
        tuple(sorted({i.label for i in visualizable_issues(r, track)}))
        for r in (check.original, check.corrected)
    )
    readings, note, counts, partial = comparison_readings(check, track, config)
    row["comparison"] = [entry for entry in readings if not counts or entry[0] != "Locations"]
    row["comparison_note"] = note
    if counts:
        row["location"], row["count"] = counts, ""
        row["scope_pill"] = build_card_scope_pill(
            det_id, check.corrected or check.original, track, paired_counts=counts, outcome=check.outcome
        )
    elif check.outcome == CheckOutcome.RESOLVED and det_id == "dc_offset":
        row["scope_pill"] = "Whole track \u2192 Cleared"
    if check.outcome == CheckOutcome.RESOLVED:
        row["hint"] = ""
    elif partial:
        row["hint"] = partial
    elif check.outcome == CheckOutcome.FAILED:
        row["hint"] = check.corrected.error if check.corrected else ""


def _resolve_paired_check(
    det_id: str, result, *, track, original_track, detector, config: dict, pending: bool
):
    """Resolve paired before/after verification check for a track detector row."""
    if not config.get(f"{det_id}_enabled", True) or getattr(detector, "_report_as", "") == "skip":
        return None, None, True
    check = detector_check(track, det_id, pending=pending)
    is_relevant = getattr(detector, "is_relevant", None)
    if check.corrected is not None and is_relevant and not is_relevant(check.corrected, track):
        if check.original is None or not is_relevant(check.original, original_track):
            return None, None, True
        check = replace(
            check,
            outcome=CheckOutcome.INAPPLICABLE,
            corrected=replace(
                check.corrected, applicable=False, summary="Inactive for this normalization method"
            ),
        )
    if check.outcome in {CheckOutcome.NEW, CheckOutcome.REMAINING}:
        result = check.corrected
    return check, result, False


def _build_finding_row_dict(
    row_id: str, det_id: str, result, *, is_local: bool, track, detector, repairs, fragment: str, severity: str
) -> dict:
    location, locations = _location_text(result)
    repair_target = repairs.targets.get(row_id)
    if det_id == "dc_offset" and result.data.get("dc_warn"):
        location = "Whole track"
    runs = result.data.get("runs")
    count = f'{runs} {"range" if runs == 1 else "ranges"}' if isinstance(runs, int) else ""
    help_html = getattr(detector, "html_help", "") if detector else ""
    if callable(help_html):
        help_html = help_html()
    title = detector.name if detector else det_id
    summary_text = (
        detector.format_summary(result)
        if detector is not None and hasattr(detector, "format_summary")
        else result.summary
    )
    return {
        "id": row_id,
        "title": f"{title} · local energy" if is_local else title,
        "severity": severity,
        "summary": summary_text,
        "fragment": fragment,
        "location": location,
        "locations": locations,
        "count": count,
        "hint": _guidance(result.hint),
        "review_repair": bool(repair_target and not result.error),
        "repair_attribution": repairs.attribution(row_id),
        "help": help_html,
        "visualize_labels": tuple(sorted({issue.label for issue in visualizable_issues(result, track)})),
    }


@dataclass(frozen=True, slots=True)
class _FindingEntry:
    row_id: str
    det_id: str
    result: Any
    local_check: Any


@dataclass(frozen=True, slots=True)
class _FindingRowContext:
    track: Any
    original_track: Any
    repairs: Any
    config: dict[str, Any]
    pending: bool
    show_clean: bool


_BUILTIN_CARD_DETECTORS: frozenset[str] = frozenset({
    "clipping",
    "dc_offset",
    "subsonic",
    "ultrasonic",
    "stereo_compat",
    "dual_mono",
    "one_sided_silence",
    "silence",
    "tail_exceedance",
    "format_consistency",
    "length_consistency",
})


def _prepare_finding_row(
    finding: _FindingEntry,
    detector: Any,
    context: _FindingRowContext,
) -> dict | None:
    row_id, det_id, result, local_check = finding.row_id, finding.det_id, finding.result, finding.local_check
    track, original_track, repairs = context.track, context.original_track, context.repairs
    config, pending, show_clean = context.config, context.pending, context.show_clean
    is_local = local_check is not None
    check = None
    paired = track.repair_recipe.active or pending or track._cache.get("repair_error")
    if paired and not is_local and (
        isinstance(detector, TrackDetector)
        or (track.corrected_analysis and det_id in track.corrected_analysis.results)
    ):
        check, result, skip = _resolve_paired_check(
            det_id,
            result,
            track=track,
            original_track=original_track,
            detector=detector,
            config=config,
            pending=pending,
        )
        if skip:
            return None

    severity = (
        detector.effective_severity(result)
        if detector and hasattr(detector, "effective_severity")
        else result.severity
    )
    if severity is None:
        return None
    severity = getattr(severity, "value", str(severity))
    if not show_clean and severity == "clean" and not (check and check.corrected and check.corrected.error):
        return None
    if detector:
        render_track = original_track if check and result is check.original else track
        fragment = detector.render_html(result, render_track)
        if not fragment:
            return None
    else:
        fragment = f"<tr><td>{esc(result.summary)}</td></tr>"

    row = _build_finding_row_dict(
        row_id,
        det_id,
        result,
        is_local=is_local,
        track=track,
        detector=detector,
        repairs=repairs,
        fragment=fragment,
        severity=severity,
    )
    row["scope_pill"] = build_card_scope_pill(det_id, result, track)
    row["metrics_line"] = build_card_metrics_line(det_id, result, track, config, row["summary"])
    if detector is not None and det_id not in _BUILTIN_CARD_DETECTORS and fragment:
        row["custom_fragment"] = fragment
    if check:
        _attach_check_details(row, check, det_id, track, config)
    elif is_local:
        row["outcome"] = local_check.outcome
        row["source_labels"] = tuple(
            tuple(sorted({i.label for i in visualizable_issues(r, track)}))
            for r in (local_check.original, local_check.corrected)
        )
    return row


def _collect_track_finding_rows(track, session, repairs, *, show_clean: bool) -> list[dict]:
    det_map = {d.id: d for d in (session.detectors if session else [])}
    severity_order = {"problem": 0, "attention": 1, "information": 2, "info": 2, "clean": 3}
    pending = bool(track._cache.get("repair_verification_pending"))
    config = session.config if session else {}
    triage_map = session.detection_triage if session is not None else None
    finding_ctx = _FindingRowContext(track, original_report_track(track, session), repairs, config, pending, show_clean)
    rows: list[dict] = []
    for row_id, det_id, result, local_check in _track_findings(track, config):
        row = _prepare_finding_row(_FindingEntry(row_id, det_id, result, local_check), det_map.get(det_id), finding_ctx)
        if row is not None:
            row["track_filename"] = track.filename
            if row["severity"] != "clean":
                row["triage"] = resolve_effective_triage(
                    triage_map, track.filename, row["id"], auto_cleared=row.get("outcome") == CheckOutcome.RESOLVED,
                )
            rows.append(row)
    rows.sort(key=lambda r: (r.get("outcome") == CheckOutcome.RESOLVED, severity_order.get(r["severity"], 99), r["title"].lower()))
    return rows


def prepare_track_report(track, session=None, *, show_clean: bool = True,
                         verbose: bool = False) -> dict:
    """Prepare cached per-track report data."""
    rows: list[dict] = []
    repairs = track_repair_options(track, session) if track.status == "OK" else None
    base_parts: list[str] = [
        f'<div style="color:{COLORS["heading"]}; font-size:{REPORT_TITLE_SIZE}; font-weight:600;">'
        f"{esc(track.filename)}</div>"
    ]
    norm_bundle = None
    if track.status != "OK":
        base_parts.append(
            f'<div style="color:{COLORS["problems"]}; margin-top:8px;">Status: {esc(track.status)}</div>'
        )
    else:
        proc_map = {p.id: p for p in (session.processors if session else [])}
        norm_bundle = build_processor_header_bundle(
            track, proc_map, verbose=verbose, layout_variant=_layout_variant, accepts=_accepts,
        )
        _append_track_metadata_parts(base_parts, track, include_samples=not norm_bundle.owns_sample_count)
        rows = _collect_track_finding_rows(track, session, repairs, show_clean=show_clean)
    base_html = "\n".join(base_parts)

    def _join(card_html: str) -> str:
        return f"{base_html}\n{card_html}" if card_html else base_html

    triage_summary = (
        compute_track_triage_summary(
            track,
            session.detectors if session else None,
            session.detection_triage if session else None,
            config=session.config if session else None,
        )
        if track.status == "OK" and session is not None
        else None
    )
    data = {
        "header": _join(norm_bundle.expanded_wide) if norm_bundle else base_html,
        "header_compact": _join(norm_bundle.expanded_compact) if norm_bundle else base_html,
        "header_narrow": _join(norm_bundle.expanded_narrow) if norm_bundle else base_html,
        "header_collapsed": _join(norm_bundle.collapsed_wide) if norm_bundle else base_html,
        "header_collapsed_compact": _join(norm_bundle.collapsed_compact) if norm_bundle else base_html,
        "header_collapsed_narrow": _join(norm_bundle.collapsed_narrow) if norm_bundle else base_html,
        "normalization_has_warning": bool(norm_bundle and norm_bundle.has_warning),
        "normalization_collapsible": bool(norm_bundle and norm_bundle.collapsible),
        "rows": rows,
        "can_review_repairs": bool(repairs and repairs.available),
        "source_failure": track._cache.get("repair_error"),
        "triage_summary": triage_summary,
    }
    select_report_source(data, False)
    return data
