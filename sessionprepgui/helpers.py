"""Pure helper functions used across the GUI — no widget dependencies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .theme import COLORS

if TYPE_CHECKING:
    from sessionpreplib.triage import DetectionTriageEntry, TriageKey


# ---------------------------------------------------------------------------
# Severity ranking
# ---------------------------------------------------------------------------

SEVERITY_RANK = {"problem": 0, "attention": 1, "information": 2, "clean": 3}
SEVERITY_LABELS = {
    "problem": ("PROBLEMS", COLORS["problems"]),
    "attention": ("ATTENTION", COLORS["attention"]),
    "information": ("OK", COLORS["information"]),
    "clean": ("OK", COLORS["clean"]),
}


def _badge_html(text: str, bg: str, fg: str) -> str:
    return (
        f'<span style="background-color:{bg}; color:{fg}; font-weight:bold;">'
        f"&nbsp;{esc(text)}&nbsp;</span>"
    )


def _format_open_analysis(
    open_p: int, open_a: int, handled: int, total: int,
) -> tuple[str, str, str, int]:
    parts_plain: list[str] = []
    parts_html: list[str] = []
    if open_p > 0:
        parts_plain.append(f"{open_p}P")
        parts_html.append(f'<span style="color:{COLORS["problems"]}; font-weight:bold;">{open_p}P</span>')
    if open_a > 0:
        parts_plain.append(f"{open_a}A")
        parts_html.append(f'<span style="color:{COLORS["attention"]}; font-weight:bold;">{open_a}A</span>')
    if handled > 0:
        frac = f"{handled}/{total}"
        parts_plain.append(frac)
        parts_html.append(_badge_html(frac, "#1f3247", "#8ac7ff"))
    base_tier = 1000 if open_p > 0 else 2000
    partial_offset = 200 if handled > 0 else 0
    sort_key = base_tier + partial_offset - open_p * 10 - open_a
    color = COLORS["problems"] if open_p > 0 else COLORS["attention"]
    return " ".join(parts_plain), "&nbsp;".join(parts_html), color, sort_key


def _format_complete_analysis(total: int, daw_work: int) -> tuple[str, str, str, int]:
    done_plain = f"\u2713 {total}/{total}"
    done_html = f'<span style="color:{COLORS["clean"]}; font-weight:bold;">&#x2713;&nbsp;{total}/{total}</span>'
    if daw_work > 0:
        daw_text = f"{daw_work} DAW"
        plain = f"{done_plain} {daw_text}"
        html = f'{done_html}&nbsp;{_badge_html(daw_text, "#362914", "#ffc044")}'
        return plain, html, COLORS["attention"], 3000 - daw_work
    return done_plain, done_html, COLORS["clean"], 3500 - total


def track_analysis_label(
    track: Any,
    detectors: Any = None,
    triage_map: Mapping[TriageKey, DetectionTriageEntry] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> tuple[str, str, str, int]:
    """Return ``(plain, html, color, sort_key)`` for a track's Analysis cell."""
    if track.status != "OK":
        err_html = f'<span style="color:{COLORS["problems"]}; font-weight:bold;">Error</span>'
        return "Error", err_html, COLORS["problems"], 0

    pending = bool(
        track._cache.get("repair_verification_pending")
        or (track.repair_recipe.active and track.corrected_analysis is None)
    )
    failed = bool(
        track._cache.get("repair_error")
        or (track.corrected_analysis and any(r.error for r in track.corrected_analysis.results.values()))
    )
    from sessionpreplib.triage import compute_track_triage_summary

    summary = compute_track_triage_summary(track, detectors, triage_map, config=config)

    if summary.open_trackable > 0:
        plain, html, color, sort_key = _format_open_analysis(
            summary.open_problems,
            summary.open_attention,
            summary.handled_trackable,
            summary.total_trackable,
        )
    elif summary.total_trackable > 0:
        plain, html, color, sort_key = _format_complete_analysis(
            summary.total_trackable, summary.daw_work_count
        )
    elif summary.total_information > 0:
        plain = f"{summary.total_information}I"
        html = f'<span style="color:{COLORS["information"]}; font-weight:bold;">{plain}</span>'
        color, sort_key = COLORS["information"], 4000 - summary.total_information
    else:
        plain = "OK"
        html = f'<span style="color:{COLORS["clean"]}; font-weight:bold;">OK</span>'
        color, sort_key = COLORS["clean"], 5000

    if pending or failed:
        status_label = "Unable to verify" if failed else "Checking\u2026"
        status_color = COLORS["attention" if failed else "metadata"]
        suffix_html = f'<span style="color:{status_color}">{status_label}</span>'
        if plain == "OK":
            return status_label, suffix_html, status_color, 4999
        return f"{plain} {status_label}", f"{html}&nbsp;{suffix_html}", color, sort_key

    return plain, html, color, sort_key


def track_analysis_tooltip(
    track: Any,
    detectors: Any = None,
    triage_map: Mapping[TriageKey, DetectionTriageEntry] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Return a concise multi-line tooltip describing per-finding triage state."""
    if track.status != "OK":
        return "Track failed to load or analyze."
    from sessionpreplib.triage import compute_track_triage_summary

    summary = compute_track_triage_summary(track, detectors, triage_map, config=config)
    if not summary.findings:
        return "Clean — no detector findings."
    lines: list[str] = []
    if summary.total_trackable > 0:
        hdr = f"Triage: {summary.handled_trackable}/{summary.total_trackable} handled"
        if summary.daw_work_count:
            hdr += f" · {summary.daw_work_count} DAW Work"
        lines.append(hdr)
    for f in summary.findings:
        line = f"• {f.title} ({f.severity.capitalize()}): {f.effective.display_label}"
        if f.effective.comment:
            first_line = f.effective.comment.splitlines()[0]
            snippet = first_line if len(first_line) <= 72 else first_line[:71] + "\u2026"
            line += f' — "{snippet}"'
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def esc(text: str) -> str:
    """Escape HTML special characters (including quotes for attribute safety)."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


def fmt_time(seconds: float) -> str:
    """Format seconds as mm:ss or hh:mm:ss."""
    seconds = max(0.0, seconds)
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"
