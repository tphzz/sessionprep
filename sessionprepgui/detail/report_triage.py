"""HTML rendering helpers for detection triage inside File and Summary reports."""

from __future__ import annotations

from urllib.parse import quote, unquote

from sessionpreplib.triage import (
    TRIAGE_DAW_WORK,
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_DAW_WORK,
    TRIAGE_FILTER_HANDLED,
    TRIAGE_FILTER_OPEN,
    TRIAGE_OPEN,
    EffectiveTriage,
    SummaryTriageItem,
    TrackTriageSummary,
    matches_triage_filter,
)

from ..helpers import esc
from ..theme import COLORS
from .report_style import REPORT_SECTION_SIZE
from .triage_widgets import TRIAGE_STYLES, triage_pill_text


def encode_triage_target(track_filename: str | None, finding_id: str) -> str:
    """Encode *(track_filename | None, finding_id)* safely for report-triage URLs."""
    return f"{quote(track_filename or '', safe='')}/{quote(finding_id, safe='')}"


def decode_triage_target(encoded: str) -> tuple[str, str]:
    """Decode an encoded target back into ``(track_key_or_empty, finding_id)``."""
    track_part, _, finding_part = encoded.partition("/")
    return unquote(track_part), unquote(finding_part)


def triage_pill_html(
    track_filename: str | None,
    finding_id: str,
    effective: EffectiveTriage,
    *,
    show_add_note: bool = False,
) -> str:
    """Render an interactive bordered HTML triage status pill (and optional ``+ Note`` link)."""
    st = TRIAGE_STYLES.get(effective.status, TRIAGE_STYLES[TRIAGE_OPEN])
    label = triage_pill_text(effective.status, is_auto_fixed=effective.is_auto_fixed)
    target = encode_triage_target(track_filename, finding_id)
    pill_href = f"report-triage:{target}"
    pill_title = f"Change triage status ({label})"
    pill = (
        f'<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td style="background-color:{st.bg}; border:1px solid {st.border}; padding:2px 6px;">'
        f'<a href="{esc(pill_href)}" title="{esc(pill_title)}" '
        f'style="color:{st.fg}; text-decoration:none; font-weight:600;">'
        f"<nobr>{esc(label)} &#x25be;</nobr></a></td>"
    )
    if show_add_note and not effective.comment:
        note_href = f"report-triage-note:{target}"
        pill += (
            f'<td style="padding-left:8px;">'
            f'<a href="{esc(note_href)}" title="Add triage note" '
            f'style="color:{COLORS["dim"]}; text-decoration:none;"><nobr>+ Note</nobr></a></td>'
        )
    return pill + "</tr></table>"


def triage_note_box_html(
    track_filename: str | None,
    finding_id: str,
    comment: str,
    *,
    show_edit: bool = True,
) -> str:
    """Render a neutral inline note box with optional blue ``Edit`` link."""
    if not comment:
        return ""
    target = encode_triage_target(track_filename, finding_id)
    edit_html = ""
    if show_edit:
        edit_html = (
            f' &nbsp;<a href="{esc(f"report-triage-note:{target}")}" title="Edit triage note" '
            f'style="color:{COLORS["information"]}; text-decoration:none;">Edit</a>'
        )
    body = esc(comment).replace("\n", "<br>")
    return (
        f'<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        f'<td style="background-color:{COLORS["bg_alt"]}; border:1px solid {COLORS["accent"]}; '
        f'padding:3px 8px; color:{COLORS["text"]};">'
        f'<span style="color:{COLORS["metadata"]}; font-weight:600;">Note:</span> '
        f"{body}{edit_html}</td></tr></table>"
    )


def track_triage_badge_html(summary: TrackTriageSummary | None) -> str:
    """Render compact per-track triage progress badge beside the File findings heading."""
    if summary is None or summary.total_trackable <= 0:
        return ""
    parts = [f'<b style="color:#7cc0ff;">{summary.handled_trackable} of {summary.total_trackable} triaged</b>']
    sub: list[str] = []
    if summary.open_trackable:
        sub.append(f"{summary.open_trackable} Open")
    if summary.fixed_count:
        sub.append(f"{summary.fixed_count} Fixed")
    if summary.accepted_count:
        sub.append(f"{summary.accepted_count} Accepted")
    if summary.daw_work_count:
        sub.append(f"{summary.daw_work_count} DAW Work")
    if summary.false_detection_count:
        sub.append(f"{summary.false_detection_count} False Detection")
    if sub:
        parts.append(f'<span style="color:{COLORS["metadata"]};">&middot; {" &middot; ".join(sub)}</span>')
    return (
        f'<span style="background-color:#242a32; padding:2px 6px;">'
        f'{" ".join(parts)}</span>'
    )


def render_daw_work_punch_cards_html(items: list[SummaryTriageItem], *, narrow: bool = False) -> str:
    """Render focused DAW Work punch-list cards with a ``Copy punch list`` link."""
    daw_items = [it for it in items if it.effective.status == TRIAGE_DAW_WORK]
    if not daw_items:
        return (
            f'<p style="color:{COLORS["metadata"]}; margin-top:10px;">'
            '<a name="report-findings"></a>No findings flagged for DAW Work.</p>'
        )
    tracks_set = {it.track_filename for it in daw_items if it.track_filename}
    track_count = len(tracks_set)
    hdr_left = (
        f'<span style="font-size:{REPORT_SECTION_SIZE}; color:#ffc044; font-weight:bold;">'
        f'<a name="report-findings"></a>DAW Work &middot; {len(daw_items)} '
        f'{"item" if len(daw_items) == 1 else "items"}'
        + (f' across {track_count} {"track" if track_count == 1 else "tracks"}' if track_count else "")
        + "</span>"
    )
    copy_link = (
        f'<a href="report-copy-punchlist:daw_work" title="Copy DAW Work punch list to clipboard" '
        f'style="color:{COLORS["information"]}; text-decoration:none;">Copy punch list</a>'
    )
    if narrow:
        header = f'<p style="margin-top:8px; margin-bottom:4px;">{hdr_left}<br>{copy_link}</p>'
    else:
        header = (
            f'<table width="100%" cellpadding="0" cellspacing="0" style="margin-top:8px; margin-bottom:6px;">'
            f'<tr><td valign="middle">{hdr_left}</td><td align="right" valign="middle">{copy_link}</td></tr></table>'
        )
    cards = [header]
    for it in daw_items:
        sev_color = COLORS["problems"] if it.severity == "problem" else COLORS["attention"]
        sev_label = "Problem" if it.severity == "problem" else "Attention"
        target_label = esc(it.track_filename) if it.track_filename else "Session"
        pill = triage_pill_html(it.track_filename, it.finding_id, it.effective)
        review_link = (
            f'<a href="report-review:{quote(it.track_filename, safe="")}" '
            f'style="color:{COLORS["information"]}; text-decoration:none;"><nobr>Review file</nobr></a>'
            if it.track_filename
            else ""
        )
        title_html = (
            f'<b style="color:{COLORS["heading"]};">{target_label}</b>'
            f' &middot; <b>{esc(it.title)}</b> '
            f'<span style="color:{sev_color};">({sev_label})</span>'
        )
        if narrow:
            top_row = f'<tr><td>{title_html}</td></tr><tr><td style="padding-top:4px;">{pill}</td></tr>'
            if review_link:
                top_row += f'<tr><td style="padding-top:4px;">{review_link}</td></tr>'
        else:
            right_cell = (
                f'<table cellpadding="0" cellspacing="0"><tr><td>{pill}</td>'
                + (f'<td style="padding-left:10px;">{review_link}</td>' if review_link else "")
                + "</tr></table>"
            )
            top_row = f'<tr><td valign="middle">{title_html}</td><td align="right" valign="middle">{right_cell}</td></tr>'
        meta_row = (
            f'<tr><td colspan="2" style="padding-top:4px; color:{COLORS["metadata"]};">{esc(it.detail)}</td></tr>'
            if it.detail and it.detail != "\u2014"
            else ""
        )
        note_html = triage_note_box_html(it.track_filename, it.finding_id, it.effective.comment, show_edit=True)
        note_row = f'<tr><td colspan="2" style="padding-top:6px;">{note_html}</td></tr>' if note_html else ""
        cards.append(
            f'<table width="100%" cellpadding="0" cellspacing="0" '
            f'style="margin-top:6px; border-collapse:collapse;"><tr>'
            f'<td style="background-color:#242424; border:1px solid #4a3b1e; padding:8px 12px;">'
            f'<table width="100%" cellpadding="0" cellspacing="0">{top_row}{meta_row}{note_row}</table>'
            f"</td></tr></table>"
        )
    return "\n".join(cards)


def empty_filter_message_html(
    triage_filter: str,
    total_trackable: int,
    daw_work_count: int,
) -> str:
    """Return the canonical empty-state HTML for an empty filtered Summary view."""
    if triage_filter == TRIAGE_FILTER_OPEN and total_trackable > 0:
        daw_hint = (
            f'<br><span style="color:{COLORS["text"]};">{daw_work_count} '
            f'{"item remains" if daw_work_count == 1 else "items remain"} in DAW Work for mix-stage follow-up.</span>'
            if daw_work_count > 0
            else ""
        )
        return (
            f'<table width="100%" cellpadding="0" cellspacing="0" style="margin-top:10px;"><tr>'
            f'<td style="background-color:#1d2b20; border:1px solid #35663b; padding:10px 12px;">'
            f'<a name="report-findings"></a>'
            f'<b style="color:#5ce05c;">&#x2713; All {total_trackable} Problem &amp; Attention findings triaged.</b>'
            f"{daw_hint}</td></tr></table>"
        )
    if triage_filter == TRIAGE_FILTER_DAW_WORK:
        return (
            f'<p style="color:{COLORS["metadata"]}; margin-top:10px;">'
            '<a name="report-findings"></a>No findings flagged for DAW Work.</p>'
        )
    if triage_filter == TRIAGE_FILTER_HANDLED:
        return (
            f'<p style="color:{COLORS["metadata"]}; margin-top:10px;">'
            '<a name="report-findings"></a>No findings triaged yet.</p>'
        )
    return f'<p style="color:{COLORS["metadata"]};"><a name="report-findings"></a>No findings to show.</p>'


def filter_summary_items(
    items: list[SummaryTriageItem],
    triage_filter: str,
) -> list[SummaryTriageItem]:
    """Filter Summary items for *triage_filter* (Information appears only under All)."""
    if triage_filter == TRIAGE_FILTER_ALL:
        return items
    return [
        it
        for it in items
        if it.severity != "information" and matches_triage_filter(it.effective.status, triage_filter)
    ]
