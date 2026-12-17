"""Collapsible normalization disclosure card renderer for the Phase 2 File report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sessionpreplib.processors.peak_capped_rms import (
    NormalizationCardSections,
    PeakCappedRmsProcessor,
)

from ..helpers import esc
from ..theme import COLORS
from .report_style import REPORT_SECTION_SIZE

_CARD_SURFACE = "#242424"
_CARD_BORDER = "#3a3a3a"
_CARD_DIVIDER = "#363636"
_TOGGLE_HREF = "report-normalization:toggle"
_TOGGLE_ACTION_HREF = "report-normalization:toggle-action"
DISCLOSURE_RIGHT_URI = "report-ui-icon:disclosure-right"
DISCLOSURE_DOWN_URI = "report-ui-icon:disclosure-down"

_DISCLOSURE_SVGS: dict[str, bytes] = {
    DISCLOSURE_RIGHT_URI: (
        b'<svg width="12" height="12" viewBox="0 0 12 12" xmlns="http://www.w3.org/2000/svg">'
        b'<path d="M3.5 2.5L9.0 6.0L3.5 9.5Z" fill="#AAAAAA"/></svg>'
    ),
    DISCLOSURE_DOWN_URI: (
        b'<svg width="12" height="12" viewBox="0 0 12 12" xmlns="http://www.w3.org/2000/svg">'
        b'<path d="M2.5 3.5L6.0 9.0L9.5 3.5Z" fill="#AAAAAA"/></svg>'
    ),
}


def resolve_disclosure_icon_svg(uri: str) -> bytes | None:
    """Return inline SVG bytes for a normalization disclosure icon URI, if recognized."""
    return _DISCLOSURE_SVGS.get(uri)


@dataclass(frozen=True, slots=True)
class NormalizationHeaderBundle:
    """Pre-rendered collapsed and expanded normalization cards across layout tiers."""

    collapsed_wide: str
    collapsed_compact: str
    collapsed_narrow: str
    expanded_wide: str
    expanded_compact: str
    expanded_narrow: str
    has_warning: bool
    collapsible: bool
    owns_sample_count: bool


def _signed_db(value: float) -> str:
    text = f"{value:+.1f}"
    return "&minus;" + text[1:] if text.startswith("-") else text


def _group_fragments(track: Any, pr: Any) -> tuple[str, str]:
    """Return ``(collapsed_suffix_html, expanded_line_html)`` for a grouped track."""
    if not getattr(track, "group", None):
        return "", ""
    raw_orig = pr.data.get("gain_db_individual")
    if raw_orig is None:
        raw_orig = pr.data.get("original_gain_db")
    original = float(pr.gain_db if raw_orig is None else raw_orig)
    delta = float(pr.gain_db) - original
    delta_badge = f" (&Delta; {_signed_db(delta)} dB)" if abs(delta) >= 0.05 else ""
    collapsed_suffix = (
        f' &nbsp;&middot;&nbsp; <span style="color:{COLORS["metadata"]};">'
        f'Group: <b>{esc(track.group)}</b>{delta_badge}</span>'
    )
    limiter = ""
    if pr.data.get("group_limited") and pr.data.get("group_governing_track"):
        gov_c = str(pr.data.get("group_governing_constraint") or "").lower()
        gov_suffix = f", {gov_c}" if gov_c else ""
        limiter = (
            f' &nbsp;&middot;&nbsp; limited by '
            f'<b>{esc(str(pr.data["group_governing_track"]))}</b>{esc(gov_suffix)}'
        )
    expanded_line = (
        f'<div style="color:{COLORS["metadata"]}; margin-top:8px;">'
        f'Group: <b>{esc(track.group)}</b>'
        f' &nbsp;&middot;&nbsp; Group level: <b>{_signed_db(float(pr.gain_db))} dB</b>'
        f' (individual: {_signed_db(original)} dB,'
        f' &Delta; {_signed_db(delta)} dB){limiter}</div>'
    )
    return collapsed_suffix, expanded_line


def _header_row_html(
    sec: NormalizationCardSections,
    group_suffix: str,
    *,
    expanded: bool,
    two_row: bool,
    first_card: bool,
) -> str:
    anchor = '<a name="report-processors"></a>' if first_card else ""
    summary = f"{sec.summary_html}{group_suffix}" if sec.collapsible else sec.summary_html
    heading_span = (
        f'<span style="font-size:{REPORT_SECTION_SIZE}; font-weight:600;'
        f' color:{COLORS["heading"]};">{esc(sec.heading)}</span>'
    )
    if not sec.collapsible:
        if two_row:
            return (
                '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">'
                f'<tr><td valign="top">{anchor}{heading_span}</td></tr>'
                f'<tr><td style="padding-top:3px; color:{COLORS["text"]};">{summary}</td></tr>'
                "</table>"
            )
        return (
            '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">'
            f'<tr><td valign="middle">{anchor}{heading_span}&nbsp;&nbsp;&nbsp;{summary}</td></tr></table>'
        )
    chevron_uri = DISCLOSURE_DOWN_URI if expanded else DISCLOSURE_RIGHT_URI
    chevron_alt = "&#9662;" if expanded else "&#9656;"
    chevron_img = (
        f'<img src="{chevron_uri}" width="12" height="12"'
        f' style="vertical-align:middle;" alt="{chevron_alt}">'
    )
    action_label = "Hide" if expanded else "Details"
    action_link = (
        f'<a href="{_TOGGLE_ACTION_HREF}" style="color:{COLORS["information"]};'
        f' text-decoration:none; white-space:nowrap;">{action_label}</a>'
    )
    if two_row:
        title_link = (
            f'{anchor}<a href="{_TOGGLE_HREF}" style="text-decoration:none; color:{COLORS["heading"]};">'
            f'{chevron_img}&nbsp;{heading_span}</a>'
        )
        return (
            '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">'
            f'<tr><td valign="top">{title_link}</td>'
            f'<td align="right" valign="top" style="padding-left:8px;">{action_link}</td></tr>'
            f'<tr><td colspan="2" style="padding-top:3px; color:{COLORS["text"]};">{summary}</td></tr>'
            "</table>"
        )
    header_link = (
        f'{anchor}<a href="{_TOGGLE_HREF}" style="text-decoration:none; color:{COLORS["text"]};">'
        f'{chevron_img}&nbsp;{heading_span}&nbsp;&nbsp;&nbsp;{summary}</a>'
    )
    return (
        '<table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">'
        f'<tr><td valign="middle">{header_link}</td>'
        f'<td align="right" valign="middle" style="padding-left:10px;">{action_link}</td></tr>'
        "</table>"
    )


def _wrap_card_html(
    sec: NormalizationCardSections,
    group_suffix: str,
    group_detail: str,
    *,
    expanded: bool,
    two_row: bool,
    narrow: bool,
    first_card: bool,
) -> str:
    stripe_color = (
        COLORS["problems"] if sec.warning_level == "red"
        else COLORS["attention"] if sec.warning_level == "amber"
        else ""
    )
    stripe_cell = (
        f'<td width="3" style="background-color:{stripe_color};"></td>'
        if stripe_color
        else ""
    )
    pad = "6px 8px" if narrow else "7px 10px"
    body_parts = [_header_row_html(sec, group_suffix, expanded=expanded, two_row=two_row, first_card=first_card)]
    if sec.warning_html:
        body_parts.append(sec.warning_html)
    if expanded and sec.collapsible:
        body_parts.append(
            '<table width="100%" cellpadding="0" cellspacing="0"'
            ' style="margin-top:7px; margin-bottom:2px; border-collapse:collapse;">'
            f'<tr><td style="border-top:1px solid {_CARD_DIVIDER}; font-size:1px; line-height:1px;">&nbsp;</td></tr>'
            "</table>"
        )
        body_parts.append(sec.details_html)
        if group_detail:
            body_parts.append(group_detail)
    inner = "".join(body_parts)
    return (
        '<table width="100%" cellpadding="0" cellspacing="0"'
        ' style="margin-top:10px; border-collapse:collapse;">'
        f'<tr>{stripe_cell}<td style="background-color:{_CARD_SURFACE};'
        f' border:1px solid {_CARD_BORDER}; padding:{pad}; color:{COLORS["text"]};">'
        f"{inner}</td></tr></table>"
    )


def _legacy_sections(
    proc_id: str,
    pr: Any,
    proc_inst: Any,
    track: Any,
    *,
    verbose: bool,
    layout_variant: Any,
    accepts: Any,
) -> tuple[NormalizationCardSections, NormalizationCardSections, NormalizationCardSections] | None:
    if proc_inst is not None:
        render = proc_inst.render_html
        extra_kw = {"show_balance_toggle": True} if accepts(render, "show_balance_toggle") else {}
        wide_frag = render(pr, track, verbose=verbose, **extra_kw)
        if not wide_frag:
            return None
        comp_frag = layout_variant(render, (pr, track), verbose, wide_frag, compact=True, **extra_kw)
        narr_frag = layout_variant(render, (pr, track), verbose, comp_frag, compact=True, narrow=True, **extra_kw)
        heading = proc_inst.name
    else:
        wide_frag = comp_frag = narr_frag = (
            f'<div>{esc(pr.classification or "")} &middot; {esc(pr.method)} &middot; {pr.gain_db:+.1f} dB</div>'
        )
        heading = proc_id
    if proc_id == "bimodal_normalize" and pr.data.get("mode") in ("Peak", "RMS", "Skip"):
        heading = "Normalization"
    cls_text = esc(pr.classification or "Active")
    summary = (
        f'<span style="color:{COLORS["text"]}; font-weight:bold;">{cls_text}</span>'
        f' &nbsp;&middot;&nbsp; <b>{_signed_db(float(pr.gain_db))} dB</b>'
    )
    warn = str(pr.data.get("peak_warning_level", "none"))
    warn_lvl = warn if warn in ("red", "amber") else ("red" if pr.error else "none")
    return (
        NormalizationCardSections(heading, summary, warn_lvl, "", wide_frag, True),
        NormalizationCardSections(heading, summary, warn_lvl, "", comp_frag, True),
        NormalizationCardSections(heading, summary, warn_lvl, "", narr_frag, True),
    )


def build_processor_header_bundle(
    track: Any,
    proc_map: dict[str, Any],
    *,
    verbose: bool,
    layout_variant: Any,
    accepts: Any,
) -> NormalizationHeaderBundle:
    """Build collapsed and expanded normalization card variants across all layout widths."""
    cw: list[str] = []
    cc: list[str] = []
    cn: list[str] = []
    ew: list[str] = []
    ec: list[str] = []
    en: list[str] = []
    has_warning = False
    any_collapsible = False
    owns_samples = False
    first_card = True

    for proc_id, pr in (track.processor_results or {}).items():
        proc_inst = proc_map.get(proc_id)
        uses_native_card = (
            isinstance(proc_inst, PeakCappedRmsProcessor)
            and type(proc_inst).render_html is PeakCappedRmsProcessor.render_html
        )
        if uses_native_card:
            assert isinstance(proc_inst, PeakCappedRmsProcessor)
            s_wide = proc_inst.render_card_sections(pr, track, verbose=verbose, show_balance_toggle=True)
            s_comp = proc_inst.render_card_sections(pr, track, verbose=verbose, compact=True, show_balance_toggle=True)
            s_narr = proc_inst.render_card_sections(
                pr, track, verbose=verbose, compact=True, narrow=True, show_balance_toggle=True,
            )
            owns_samples = owns_samples or s_wide.collapsible
        else:
            built = _legacy_sections(
                proc_id, pr, proc_inst, track,
                verbose=verbose, layout_variant=layout_variant, accepts=accepts,
            )
            if built is None:
                continue
            s_wide, s_comp, s_narr = built

        has_warning = has_warning or s_wide.warning_level in ("red", "amber")
        any_collapsible = any_collapsible or s_wide.collapsible
        grp_suffix, grp_detail = _group_fragments(track, pr)
        cw.append(_wrap_card_html(s_wide, grp_suffix, grp_detail, expanded=False, two_row=False, narrow=False, first_card=first_card))
        cc.append(_wrap_card_html(s_comp, grp_suffix, grp_detail, expanded=False, two_row=True, narrow=False, first_card=first_card))
        cn.append(_wrap_card_html(s_narr, grp_suffix, grp_detail, expanded=False, two_row=True, narrow=True, first_card=first_card))
        ew.append(_wrap_card_html(s_wide, grp_suffix, grp_detail, expanded=True, two_row=False, narrow=False, first_card=first_card))
        ec.append(_wrap_card_html(s_comp, grp_suffix, grp_detail, expanded=True, two_row=True, narrow=False, first_card=first_card))
        en.append(_wrap_card_html(s_narr, grp_suffix, grp_detail, expanded=True, two_row=True, narrow=True, first_card=first_card))
        first_card = False

    return NormalizationHeaderBundle(
        collapsed_wide="\n".join(cw),
        collapsed_compact="\n".join(cc),
        collapsed_narrow="\n".join(cn),
        expanded_wide="\n".join(ew),
        expanded_compact="\n".join(ec),
        expanded_narrow="\n".join(en),
        has_warning=has_warning,
        collapsible=any_collapsible,
        owns_sample_count=owns_samples,
    )
