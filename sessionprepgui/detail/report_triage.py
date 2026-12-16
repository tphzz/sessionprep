"""HTML rendering helpers for inline 1-click detection triage in File and Summary reports."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote

from sessionpreplib.triage import (
    TRIAGE_ACCEPTED,
    TRIAGE_DAW_WORK,
    TRIAGE_FALSE_DETECTION,
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_DAW_WORK,
    TRIAGE_FILTER_HANDLED,
    TRIAGE_FILTER_OPEN,
    TRIAGE_FIXED,
    EffectiveTriage,
    SummaryTriageItem,
    TrackTriageSummary,
    matches_triage_filter,
)

from ..helpers import esc
from ..icons import icon_path
from ..theme import COLORS
from .report_style import REPORT_SECTION_SIZE

_INLINE_STATUS_BUTTONS: tuple[tuple[str, str, str, str], ...] = (
    (TRIAGE_FIXED, "fixed", "Fixed", "Issue resolved"),
    (TRIAGE_ACCEPTED, "accepted", "Accepted", "Intentional, keep as-is"),
    (TRIAGE_DAW_WORK, "daw", "DAW Work", "Handle in DAW punch list"),
    (TRIAGE_FALSE_DETECTION, "false", "False Detection", "Not an issue"),
)


def encode_triage_target(track_filename: str | None, finding_id: str) -> str:
    """Encode *(track_filename | None, finding_id)* safely for report-triage URLs."""
    return f"{quote(track_filename or '', safe='')}/{quote(finding_id, safe='')}"


def decode_triage_target(encoded: str) -> tuple[str, str]:
    """Decode an encoded target back into ``(track_key_or_empty, finding_id)``."""
    track_part, _, finding_part = encoded.partition("/")
    return unquote(track_part), unquote(finding_part)


def encode_triage_set_target(track_filename: str | None, finding_id: str, status: str) -> str:
    """Encode *(track_filename | None, finding_id, status)* for 1-click toggle URLs."""
    return (
        f"{quote(track_filename or '', safe='')}/"
        f"{quote(finding_id, safe='')}/"
        f"{quote(status, safe='')}"
    )


def decode_triage_set_target(encoded: str) -> tuple[str, str, str]:
    """Decode an encoded 1-click toggle target into ``(track_key, finding_id, status)``."""
    parts = encoded.split("/", 2)
    if len(parts) != 3:
        return "", "", ""
    return unquote(parts[0]), unquote(parts[1]), unquote(parts[2])


def triage_button_tooltip(status_key: str, effective: EffectiveTriage) -> str:
    """Build a concise descriptive tooltip for an inline triage status button."""
    meta = next(((lbl, desc) for k, _slug, lbl, desc in _INLINE_STATUS_BUTTONS if k == status_key), None)
    if meta is None:
        return ""
    label, desc = meta
    if status_key == TRIAGE_FIXED and effective.status == TRIAGE_FIXED and effective.is_auto_fixed:
        return "Fixed (auto): Cleared by SessionPrep repair. Click to reopen manually."
    if effective.status == status_key:
        return f"{label} (active): {desc}. Click again to reset to Open."
    return f"{label}: {desc}. Click to set."


def triage_note_tooltip(effective: EffectiveTriage) -> str:
    """Build a concise descriptive tooltip for the inline Note button."""
    if not effective.comment:
        return "Add note: open note and status editor"
    first_line = effective.comment.splitlines()[0]
    snippet = first_line if len(first_line) <= 72 else first_line[:71] + "\u2026"
    return f'Edit note: "{snippet}"'


_TRIAGE_BUTTON_ICON_NAMES: tuple[str, ...] = (
    "triage-fixed-off",
    "triage-fixed-on",
    "triage-fixed-auto",
    "triage-accepted-off",
    "triage-accepted-on",
    "triage-daw-off",
    "triage-daw-on",
    "triage-false-off",
    "triage-false-on",
    "triage-note-off",
    "triage-note-on",
)


@lru_cache(maxsize=32)
def _triage_icon_uri(icon_name: str) -> str:
    return icon_path(icon_name).as_uri()


@lru_cache(maxsize=1)
def _triage_uri_to_path_map() -> dict[str, Path]:
    return {icon_path(name).as_uri(): icon_path(name) for name in _TRIAGE_BUTTON_ICON_NAMES}


def resolve_triage_icon_path(uri: str) -> Path | None:
    """Return the local SVG path for a triage button URI, or None if not a triage button."""
    return _triage_uri_to_path_map().get(uri)


def triage_button_specs(effective: EffectiveTriage) -> tuple[tuple[str, str, str, str], ...]:
    """Return ``(status_key, icon_uri, alt, tooltip)`` for the 4 inline status toggle buttons."""
    specs: list[tuple[str, str, str, str]] = []
    for status_key, slug, label, _desc in _INLINE_STATUS_BUTTONS:
        is_active = effective.status == status_key
        if status_key == TRIAGE_FIXED and is_active and effective.is_auto_fixed:
            icon_name = "triage-fixed-auto"
            alt = "Fixed (auto)"
        elif is_active:
            icon_name = f"triage-{slug}-on"
            alt = f"{label} (active)"
        else:
            icon_name = f"triage-{slug}-off"
            alt = label
        specs.append((status_key, _triage_icon_uri(icon_name), alt, triage_button_tooltip(status_key, effective)))
    return tuple(specs)


def triage_note_spec(effective: EffectiveTriage) -> tuple[str, str, str]:
    """Return ``(icon_uri, alt, tooltip)`` for the inline Note button."""
    note_icon = "triage-note-on" if effective.comment else "triage-note-off"
    note_alt = "Edit note" if effective.comment else "Add note"
    return _triage_icon_uri(note_icon), note_alt, triage_note_tooltip(effective)


def triage_buttons_html(
    track_filename: str | None,
    finding_id: str,
    effective: EffectiveTriage,
    *,
    size: int = 24,
) -> str:
    """Render the inline 4-status + Note single-click SVG button strip."""
    cells: list[str] = []
    for idx, (status_key, icon_uri, alt, tip) in enumerate(triage_button_specs(effective)):
        href = f"report-triage-set:{encode_triage_set_target(track_filename, finding_id, status_key)}"
        pad = ' style="padding-left:3px;"' if idx > 0 else ""
        cells.append(
            f'<td{pad} valign="middle"><a href="{esc(href)}" title="{esc(tip)}" style="text-decoration:none;">'
            f'<img src="{esc(icon_uri)}" width="{size}" height="{size}" alt="{esc(alt)}">'
            "</a></td>"
        )

    note_uri, note_alt, note_tip = triage_note_spec(effective)
    note_href = f"report-triage-note:{encode_triage_target(track_filename, finding_id)}"
    cells.append(
        f'<td style="padding-left:9px;" valign="middle">'
        f'<a href="{esc(note_href)}" title="{esc(note_tip)}" style="text-decoration:none;">'
        f'<img src="{esc(note_uri)}" width="{size}" height="{size}" alt="{esc(note_alt)}">'
        "</a></td>"
    )
    return (
        '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
        + "".join(cells)
        + "</tr></table>"
    )


def triage_note_box_html(
    track_filename: str | None,
    finding_id: str,
    comment: str,
    *,
    show_edit: bool = True,
    full_width: bool = False,
) -> str:
    """Render a neutral inline note box with optional blue ``Edit`` link."""
    if not comment:
        return ""
    target = encode_triage_target(track_filename, finding_id)
    body = esc(comment).replace("\n", "<br>")
    if full_width:
        edit_cell = (
            f'<td align="right" valign="middle" style="padding-left:10px; white-space:nowrap;">'
            f'<a href="{esc(f"report-triage-note-edit:{target}")}" title="Edit triage note" '
            f'style="color:{COLORS["information"]}; text-decoration:none;"><nobr>Edit</nobr></a></td>'
            if show_edit
            else ""
        )
        return (
            '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
            f'<td style="background-color:#1c1c1c; border:1px solid {COLORS["accent"]}; '
            f'padding:4px 8px; color:{COLORS["text"]};">'
            '<table width="100%" cellpadding="0" cellspacing="0"><tr>'
            f'<td valign="middle"><span style="color:{COLORS["metadata"]}; font-weight:600;">Note:</span> {body}</td>'
            f"{edit_cell}</tr></table></td></tr></table>"
        )
    edit_html = ""
    if show_edit:
        edit_html = (
            f' &nbsp;<a href="{esc(f"report-triage-note-edit:{target}")}" title="Edit triage note" '
            f'style="color:{COLORS["information"]}; text-decoration:none;">Edit</a>'
        )
    return (
        '<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;"><tr>'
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
    return f'<span style="background-color:#242a32; padding:2px 6px;">{" ".join(parts)}</span>'


def render_daw_work_punch_cards_html(items: list[SummaryTriageItem], *, narrow: bool = False) -> str:
    """Render focused DAW Work punch-list cards with a ``Copy punch list`` link."""
    daw_items = [it for it in items if it.effective.status == TRIAGE_DAW_WORK]
    if not daw_items:
        return empty_filter_message_html(TRIAGE_FILTER_DAW_WORK, len(items), 0)
    unique_tracks = len({it.track_filename or "Session" for it in daw_items})
    item_word = "item" if len(daw_items) == 1 else "items"
    track_word = "track" if unique_tracks == 1 else "tracks"
    copy_link = (
        f'<a href="report-copy-punchlist:daw_work" title="Copy DAW Work punch list to clipboard" '
        f'style="color:{COLORS["information"]}; text-decoration:none;">Copy punch list</a>'
    )
    header = (
        '<table width="100%" cellpadding="0" cellspacing="0" style="margin-top:8px; margin-bottom:6px;"><tr>'
        f'<td valign="middle"><span style="font-size:{REPORT_SECTION_SIZE}; color:#ffc044; font-weight:bold;">'
        f'<a name="report-findings"></a>DAW Work &middot; {len(daw_items)} {item_word} '
        f"across {unique_tracks} {track_word}</span></td>"
        f'<td align="right" valign="middle">{copy_link}</td></tr></table>'
    )
    cards = [header]
    for it in daw_items:
        sev_color = COLORS["problems"] if it.severity == "problem" else COLORS["attention"]
        sev_label = "Problem" if it.severity == "problem" else "Attention"
        target_label = esc(it.track_filename or "Session")
        buttons = triage_buttons_html(it.track_filename, it.finding_id, it.effective, size=22)
        review_link = ""
        if it.track_filename:
            review_href = f"report-review:{quote(it.track_filename, safe='')}"
            review_link = (
                f'<a href="{esc(review_href)}" style="color:{COLORS["information"]}; '
                'text-decoration:none;"><nobr>Review file</nobr></a>'
            )
        title_html = (
            f'<b>{target_label}</b> &middot; <b>{esc(it.title)}</b> '
            f'<span style="color:{sev_color};">({sev_label})</span>'
        )
        if narrow:
            top_row = (
                f'<tr><td colspan="2">{title_html}</td></tr>'
                f'<tr><td style="padding-top:4px;">{buttons}</td>'
                f'<td align="right" style="padding-top:4px;">{review_link}</td></tr>'
            )
        else:
            right_cell = (
                f'<table cellpadding="0" cellspacing="0"><tr><td valign="middle">{buttons}</td>'
                + (f'<td style="padding-left:10px;" valign="middle">{review_link}</td>' if review_link else "")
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
            '<table width="100%" cellpadding="0" cellspacing="0" '
            'style="margin-top:6px; border-collapse:collapse;"><tr>'
            '<td style="background-color:#242424; border:1px solid #4a3b1e; padding:8px 12px;">'
            f'<table width="100%" cellpadding="0" cellspacing="0">{top_row}{meta_row}{note_row}</table>'
            "</td></tr></table>"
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
            '<table width="100%" cellpadding="0" cellspacing="0" style="margin-top:10px;"><tr>'
            '<td style="background-color:#1d2b20; border:1px solid #35663b; padding:10px 12px;">'
            '<a name="report-findings"></a>'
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
