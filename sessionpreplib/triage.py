"""Per-detection triage state, completion metrics, and DAW punch-list helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .models import (
    TRIAGE_ACCEPTED,
    TRIAGE_DAW_WORK,
    TRIAGE_FALSE_DETECTION,
    TRIAGE_FIXED,
    TRIAGE_OPEN,
    TRIAGE_STATUS_ORDER as TRIAGE_STATUS_ORDER,
    VALID_TRIAGE_STATUSES,
    DetectionTriageEntry,
    TriageKey,
)
from .repair_verification import CheckOutcome, detector_check, original_report_track, separate_rumble_finding

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRIAGE_STATUS_LABELS: dict[str, str] = {
    TRIAGE_OPEN: "Open",
    TRIAGE_FIXED: "Fixed",
    TRIAGE_ACCEPTED: "Accepted",
    TRIAGE_DAW_WORK: "DAW Work",
    TRIAGE_FALSE_DETECTION: "False Detection",
}

TRIAGE_FILTER_ALL = "all"
TRIAGE_FILTER_OPEN = "open"
TRIAGE_FILTER_DAW_WORK = "daw_work"
TRIAGE_FILTER_HANDLED = "handled"

TRIAGE_FILTER_ORDER: tuple[str, ...] = (
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_OPEN,
    TRIAGE_FILTER_DAW_WORK,
    TRIAGE_FILTER_HANDLED,
)
VALID_TRIAGE_FILTERS: frozenset[str] = frozenset(TRIAGE_FILTER_ORDER)

TRIAGE_COMMENT_MAX_LENGTH = 2000

_SUMMARY_TIER_RANK: dict[str, int] = {
    TRIAGE_OPEN: 0,
    TRIAGE_DAW_WORK: 1,
    TRIAGE_FIXED: 2,
    TRIAGE_ACCEPTED: 3,
    TRIAGE_FALSE_DETECTION: 4,
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EffectiveTriage:
    """Resolved triage state combining persisted user edits and auto-fixed repairs."""

    status: str
    is_auto_fixed: bool
    comment: str

    @property
    def is_handled(self) -> bool:
        return self.status != TRIAGE_OPEN

    @property
    def display_label(self) -> str:
        if self.status == TRIAGE_FIXED and self.is_auto_fixed:
            return "Fixed (auto)"
        return TRIAGE_STATUS_LABELS.get(self.status, "Open")


@dataclass(frozen=True, slots=True)
class TrackTriageFinding:
    """One visible finding on a track together with its resolved triage state."""

    finding_id: str
    detector_id: str
    title: str
    severity: str  # "problem" | "attention" | "information"
    auto_cleared: bool
    effective: EffectiveTriage
    detail: str = ""


@dataclass(frozen=True, slots=True)
class TrackTriageSummary:
    """Aggregated completion and severity counts for one track."""

    total_trackable: int
    handled_trackable: int
    open_problems: int
    open_attention: int
    open_information: int
    total_information: int
    daw_work_count: int
    fixed_count: int
    accepted_count: int
    false_detection_count: int
    findings: tuple[TrackTriageFinding, ...] = ()

    @property
    def open_trackable(self) -> int:
        return self.open_problems + self.open_attention

    @property
    def is_complete(self) -> bool:
        return self.total_trackable > 0 and self.open_trackable == 0


@dataclass(frozen=True, slots=True)
class SessionTriageSummary:
    """Aggregated triage progress across the entire session (Problem + Attention)."""

    total_trackable: int
    handled_trackable: int
    open_count: int
    fixed_count: int
    accepted_count: int
    daw_work_count: int
    false_detection_count: int
    info_count: int
    pct_handled: int


@dataclass(frozen=True, slots=True)
class SummaryTriageItem:
    """Normalized finding record for Summary rendering and DAW punch lists."""

    category: str  # "problems" | "attention" | "information"
    severity: str  # "problem" | "attention" | "information"
    finding_id: str
    detector_id: str
    title: str
    track_filename: str | None
    detail: str
    hint: str
    auto_cleared: bool
    effective: EffectiveTriage
    standalone: bool = False


# ---------------------------------------------------------------------------
# Pure state helpers
# ---------------------------------------------------------------------------


def normalize_triage_comment(comment: str | None) -> str:
    """Normalize line endings, trim outer whitespace, and cap length."""
    if not comment:
        return ""
    cleaned = str(comment).replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(cleaned) > TRIAGE_COMMENT_MAX_LENGTH:
        return cleaned[:TRIAGE_COMMENT_MAX_LENGTH].rstrip()
    return cleaned


def triage_sort_tier(status: str) -> int:
    """Return deterministic Summary sort tier: Open -> DAW Work -> Handled."""
    return _SUMMARY_TIER_RANK.get(status, 9)


def matches_triage_filter(status: str, filter_key: str) -> bool:
    """Return True when a finding with *status* belongs in *filter_key*."""
    if filter_key == TRIAGE_FILTER_OPEN:
        return status == TRIAGE_OPEN
    if filter_key == TRIAGE_FILTER_DAW_WORK:
        return status == TRIAGE_DAW_WORK
    if filter_key == TRIAGE_FILTER_HANDLED:
        return status != TRIAGE_OPEN
    return True


def resolve_effective_triage(
    triage_map: Mapping[TriageKey, DetectionTriageEntry] | None,
    track_filename: str | None,
    finding_id: str,
    *,
    auto_cleared: bool = False,
) -> EffectiveTriage:
    """Resolve effective status and comment for *(track_filename, finding_id)*."""
    entry = triage_map.get((track_filename, finding_id)) if triage_map else None
    if entry is None:
        if auto_cleared:
            return EffectiveTriage(TRIAGE_FIXED, True, "")
        return EffectiveTriage(TRIAGE_OPEN, False, "")
    if entry.status != TRIAGE_OPEN:
        return EffectiveTriage(entry.status, False, entry.comment)
    if auto_cleared and not entry.override_auto:
        return EffectiveTriage(TRIAGE_FIXED, True, entry.comment)
    return EffectiveTriage(TRIAGE_OPEN, False, entry.comment)


def set_detection_triage(
    triage_map: dict[TriageKey, DetectionTriageEntry],
    track_filename: str | None,
    finding_id: str,
    *,
    status: str | None = None,
    comment: str | None = None,
    auto_cleared: bool = False,
    preserve_auto: bool = False,
) -> DetectionTriageEntry | None:
    """Update *(track_filename, finding_id)* in *triage_map*, removing default entries."""
    key: TriageKey = (track_filename, finding_id)
    prev = triage_map.get(key)
    new_comment = prev.comment if comment is None and prev is not None else normalize_triage_comment(comment)
    if status is None:
        new_status = prev.status if prev is not None else TRIAGE_OPEN
        new_override = prev.override_auto if prev is not None else False
    else:
        if status not in VALID_TRIAGE_STATUSES:
            raise ValueError(f"Invalid triage status: {status!r}")
        if auto_cleared and status == TRIAGE_FIXED and preserve_auto:
            new_status = TRIAGE_OPEN
            new_override = False
        elif auto_cleared and status == TRIAGE_OPEN:
            new_status = TRIAGE_OPEN
            new_override = True
        else:
            new_status = status
            new_override = False

    updated = DetectionTriageEntry(
        status=new_status,
        comment=new_comment,
        override_auto=new_override,
    )
    if updated.is_default():
        triage_map.pop(key, None)
        return None
    triage_map[key] = updated
    return updated


# ---------------------------------------------------------------------------
# Finding collection & completion metrics
# ---------------------------------------------------------------------------


def _effective_severity_str(det_inst: Any, result: Any) -> str | None:
    if det_inst is not None and hasattr(det_inst, "effective_severity"):
        eff = det_inst.effective_severity(result)
        if eff is None:
            return None
        sev = eff.value if hasattr(eff, "value") else str(eff)
    else:
        sev = result.severity.value if hasattr(result.severity, "value") else str(result.severity)
    if sev == "info":
        return "information"
    if sev in ("problem", "attention", "information"):
        return sev
    return None


def _is_relevant_finding(det_inst: Any, result: Any, track: Any) -> bool:
    if result is None or getattr(result, "error", None) or not getattr(result, "applicable", True):
        return False
    if det_inst is not None and hasattr(det_inst, "is_relevant") and not det_inst.is_relevant(result, track):
        return False
    return True


def _track_pending_repair(track: Any) -> bool:
    return bool(
        track._cache.get("repair_verification_pending")
        or (track.repair_recipe.active and track.corrected_analysis is None)
    )


def _track_failed_repair(track: Any) -> bool:
    return bool(
        track._cache.get("repair_error")
        or (track.corrected_analysis and any(r.error for r in track.corrected_analysis.results.values()))
    )


def collect_track_findings(
    track: Any,
    detectors: list[Any] | None = None,
    triage_map: Mapping[TriageKey, DetectionTriageEntry] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> list[TrackTriageFinding]:
    """Collect every visible non-clean finding on *track* with resolved triage state."""
    if track.status != "OK":
        return []
    det_map = {d.id: d for d in detectors} if detectors else {}
    pending = _track_pending_repair(track)
    failed = _track_failed_repair(track)
    orig_track = original_report_track(track, None)
    corr_results = (
        track.corrected_analysis.results
        if (not pending and not failed and track.corrected_analysis is not None)
        else {}
    )
    findings: list[TrackTriageFinding] = []
    for det_id in dict.fromkeys((*track.detector_results, *corr_results)):
        det_inst = det_map.get(det_id)
        if det_inst is not None and getattr(det_inst, "_report_as", "default") == "skip":
            continue
        check = detector_check(track, det_id, pending=pending)
        auto_cleared = check.outcome == CheckOutcome.RESOLVED
        result = check.original if auto_cleared else (check.remaining_result or track.detector_results.get(det_id))
        source_track = orig_track if auto_cleared else track
        if not _is_relevant_finding(det_inst, result, source_track):
            continue
        sev = _effective_severity_str(det_inst, result)
        if sev is None:
            continue
        title = getattr(det_inst, "name", det_id) if det_inst is not None else det_id
        eff = resolve_effective_triage(triage_map, track.filename, det_id, auto_cleared=auto_cleared)
        findings.append(TrackTriageFinding(
            finding_id=det_id,
            detector_id=det_id,
            title=str(title),
            severity=sev,
            auto_cleared=auto_cleared,
            effective=eff,
            detail=str(getattr(result, "summary", "") or ""),
        ))

    if config is not None and not pending and not failed:
        local = separate_rumble_finding(track, dict(config))
        if local is not None:
            sub_det = det_map.get("subsonic")
            if sub_det is None or getattr(sub_det, "_report_as", "default") != "skip":
                local_auto_cleared = local.outcome == CheckOutcome.RESOLVED
                ev = local.original if local_auto_cleared else (
                    local.corrected if local.corrected and local.corrected.issues else local.original
                )
                sev = _effective_severity_str(sub_det, ev) if ev is not None else None
                if sev is not None:
                    eff = resolve_effective_triage(
                        triage_map, track.filename, "subsonic-local", auto_cleared=local_auto_cleared
                    )
                    findings.append(TrackTriageFinding(
                        finding_id="subsonic-local",
                        detector_id="subsonic",
                        title="Local subsonic rumble",
                        severity=sev,
                        auto_cleared=local_auto_cleared,
                        effective=eff,
                        detail=str(getattr(ev, "summary", "") or ""),
                    ))
    return findings


def compute_track_triage_summary(
    track: Any,
    detectors: list[Any] | None = None,
    triage_map: Mapping[TriageKey, DetectionTriageEntry] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> TrackTriageSummary:
    """Compute completion counts for one track (Problem + Attention count toward completion)."""
    findings = collect_track_findings(track, detectors, triage_map, config=config)
    total_trackable = 0
    handled_trackable = 0
    open_p = 0
    open_a = 0
    open_i = 0
    total_i = 0
    daw_c = 0
    fixed_c = 0
    acc_c = 0
    false_c = 0

    for f in findings:
        st = f.effective.status
        if f.severity == "information":
            total_i += 1
            if st == TRIAGE_OPEN:
                open_i += 1
            continue
        total_trackable += 1
        if st == TRIAGE_OPEN:
            if f.severity == "problem":
                open_p += 1
            else:
                open_a += 1
        else:
            handled_trackable += 1
            if st == TRIAGE_DAW_WORK:
                daw_c += 1
            elif st == TRIAGE_FIXED:
                fixed_c += 1
            elif st == TRIAGE_ACCEPTED:
                acc_c += 1
            elif st == TRIAGE_FALSE_DETECTION:
                false_c += 1

    return TrackTriageSummary(
        total_trackable=total_trackable,
        handled_trackable=handled_trackable,
        open_problems=open_p,
        open_attention=open_a,
        open_information=open_i,
        total_information=total_i,
        daw_work_count=daw_c,
        fixed_count=fixed_c,
        accepted_count=acc_c,
        false_detection_count=false_c,
        findings=tuple(findings),
    )


def _summary_group_items(
    summary: Mapping[str, Any],
    session: Any,
) -> list[SummaryTriageItem]:
    """Build normalized Summary finding rows combining remaining summary + auto-cleared repairs."""
    triage_map = getattr(session, "detection_triage", None) if session is not None else None
    detectors = list(getattr(session, "detectors", []) or []) if session is not None else []
    config = getattr(session, "config", None) if session is not None else None

    track_findings: list[tuple[str, TrackTriageFinding]] = []
    track_lookup: dict[tuple[str, str], TrackTriageFinding] = {}
    if session is not None:
        for track in session.tracks:
            if track.status != "OK":
                continue
            for tf in collect_track_findings(track, detectors, triage_map, config=config):
                track_findings.append((track.filename, tf))
                track_lookup[(track.filename, tf.finding_id)] = tf

    items: list[SummaryTriageItem] = []
    seen_keys: set[tuple[str | None, str]] = set()
    for category, severity in (("problems", "problem"), ("attention", "attention"), ("information", "information")):
        for group in summary.get(category) or []:
            raw_items = group.get("items") or []
            refs = group.get("item_refs") or []
            if not raw_items and not group.get("standalone"):
                continue
            det_id = str(group.get("detector_id") or group.get("title") or "")
            title = str(group.get("title") or det_id)
            hint = str(group.get("hint") or "")
            for idx in range(max(1, len(raw_items))):
                ref = refs[idx] if idx < len(refs) else None
                fname = ref.get("filename") if ref else None
                detail = ref.get("detail", "") if ref else (raw_items[idx] if raw_items else "\u2014")
                finding_id = f"{det_id}:{idx}" if (fname is None and len(raw_items) > 1) else det_id
                if (fname, finding_id) in seen_keys:
                    continue
                matched = track_lookup.get((fname, finding_id)) if fname is not None else None
                auto_cleared = matched.auto_cleared if matched is not None else False
                eff = (
                    matched.effective
                    if matched is not None
                    else resolve_effective_triage(triage_map, fname, finding_id, auto_cleared=False)
                )
                seen_keys.add((fname, finding_id))
                items.append(SummaryTriageItem(
                    category=category,
                    severity=severity,
                    finding_id=finding_id,
                    detector_id=det_id,
                    title=title,
                    track_filename=fname,
                    detail=str(detail),
                    hint=hint,
                    auto_cleared=auto_cleared,
                    effective=eff,
                    standalone=bool(group.get("standalone") and not raw_items),
                ))

    for fname, tf in track_findings:
        if (fname, tf.finding_id) in seen_keys:
            continue
        cat = "problems" if tf.severity == "problem" else ("attention" if tf.severity == "attention" else "information")
        hint = "Cleared by SessionPrep repair" if tf.auto_cleared else ""
        items.append(SummaryTriageItem(
            category=cat,
            severity=tf.severity,
            finding_id=tf.finding_id,
            detector_id=tf.detector_id,
            title=tf.title,
            track_filename=fname,
            detail=tf.detail or ("Cleared by repair" if tf.auto_cleared else ""),
            hint=hint,
            auto_cleared=tf.auto_cleared,
            effective=tf.effective,
        ))
        seen_keys.add((fname, tf.finding_id))
    return items


def collect_summary_triage_items(
    summary: Mapping[str, Any],
    session: Any,
) -> list[SummaryTriageItem]:
    """Return all Summary findings with resolved triage states, sorted Open -> DAW Work -> Handled."""
    items = _summary_group_items(summary, session)
    items.sort(key=lambda it: (
        {"problems": 0, "attention": 1, "information": 2}.get(it.category, 3),
        triage_sort_tier(it.effective.status),
        it.title.lower(),
        (it.track_filename or "").lower(),
    ))
    return items


def summarize_triage_items(items: Sequence[SummaryTriageItem]) -> SessionTriageSummary:
    """Compute session-wide triage totals from pre-collected *items*."""
    total = 0
    handled = 0
    open_c = 0
    fixed_c = 0
    acc_c = 0
    daw_c = 0
    false_c = 0
    info_c = 0
    for it in items:
        if it.severity == "information":
            info_c += 1
            continue
        total += 1
        st = it.effective.status
        if st == TRIAGE_OPEN:
            open_c += 1
        else:
            handled += 1
            if st == TRIAGE_FIXED:
                fixed_c += 1
            elif st == TRIAGE_ACCEPTED:
                acc_c += 1
            elif st == TRIAGE_DAW_WORK:
                daw_c += 1
            elif st == TRIAGE_FALSE_DETECTION:
                false_c += 1
    pct = round((handled / total) * 100) if total > 0 else 0
    return SessionTriageSummary(
        total_trackable=total,
        handled_trackable=handled,
        open_count=open_c,
        fixed_count=fixed_c,
        accepted_count=acc_c,
        daw_work_count=daw_c,
        false_detection_count=false_c,
        info_count=info_c,
        pct_handled=pct,
    )


def compute_session_triage_summary(
    summary: Mapping[str, Any],
    session: Any,
) -> SessionTriageSummary:
    """Compute session-wide triage totals across all Problem + Attention findings."""
    return summarize_triage_items(_summary_group_items(summary, session))


def collect_active_triage_keys(session: Any, summary: Mapping[str, Any] | None = None) -> set[TriageKey]:
    """Return all currently valid *(track_filename | None, finding_id)* keys for save-time pruning."""
    keys: set[TriageKey] = set()
    if session is None:
        return keys
    detectors = list(getattr(session, "detectors", []) or [])
    config = getattr(session, "config", None)
    triage_map = getattr(session, "detection_triage", None)
    for track in session.tracks:
        if track.status != "OK":
            continue
        for f in collect_track_findings(track, detectors, triage_map, config=config):
            keys.add((track.filename, f.finding_id))
    if summary:
        for it in _summary_group_items(summary, session):
            keys.add((it.track_filename, it.finding_id))
    return keys


def prune_stale_triage_entries(
    triage_map: Mapping[TriageKey, DetectionTriageEntry],
    active_keys: set[TriageKey],
) -> dict[TriageKey, DetectionTriageEntry]:
    """Return a copy of *triage_map* retaining only non-default entries in *active_keys*."""
    return {
        k: v
        for k, v in triage_map.items()
        if k in active_keys and not v.is_default()
    }


def format_daw_work_punch_list(
    items: list[SummaryTriageItem],
    *,
    project_name: str = "",
) -> str:
    """Format DAW Work items as a clean Markdown / plain-text checklist for clipboard copy."""
    daw_items = [it for it in items if it.effective.status == TRIAGE_DAW_WORK]
    if not daw_items:
        return ""
    header = f"# DAW Work Punch List — {project_name}" if project_name else "# DAW Work Punch List"
    lines = [header, ""]
    for it in daw_items:
        target = it.track_filename or "Session"
        sev = it.severity.capitalize()
        line = f"- [ ] **{target}** · {it.title} ({sev})"
        if it.detail and it.detail != "\u2014":
            line += f" — {it.detail}"
        lines.append(line)
        if it.effective.comment:
            for note_line in it.effective.comment.splitlines():
                lines.append(f"  - Note: {note_line}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Serialization helpers (plain JSON-safe dicts/lists)
# ---------------------------------------------------------------------------


def serialize_triage_map(
    triage_map: Mapping[TriageKey, DetectionTriageEntry] | None,
) -> list[dict[str, Any]]:
    """Serialize non-default triage entries to a deterministic JSON-safe list."""
    if not triage_map:
        return []
    out: list[dict[str, Any]] = []
    sorted_items = sorted(
        triage_map.items(),
        key=lambda kv: (kv[0][0] is not None, kv[0][0] or "", kv[0][1]),
    )
    for (track_filename, finding_id), entry in sorted_items:
        if entry.is_default():
            continue
        item: dict[str, Any] = {
            "track": track_filename,
            "finding": finding_id,
            "status": entry.status,
        }
        if entry.comment:
            item["comment"] = entry.comment
        if entry.override_auto:
            item["override_auto"] = True
        out.append(item)
    return out


def deserialize_triage_map(raw: Any) -> dict[TriageKey, DetectionTriageEntry]:
    """Validate and deserialize a persisted ``detection_triage`` JSON list."""
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise ValueError("Invalid session field 'detection_triage': expected a list.")
    result: dict[TriageKey, DetectionTriageEntry] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each detection_triage entry must be an object.")
        track = item.get("track")
        if track is not None and (not isinstance(track, str) or not track):
            raise ValueError("Invalid detection_triage 'track': expected non-empty string or null.")
        finding = item.get("finding")
        if not isinstance(finding, str) or not finding:
            raise ValueError("Invalid detection_triage 'finding': expected non-empty string.")
        status = item.get("status", TRIAGE_OPEN)
        if not isinstance(status, str) or status not in VALID_TRIAGE_STATUSES:
            raise ValueError(f"Invalid detection_triage 'status': {status!r}.")
        comment_raw = item.get("comment", "")
        if not isinstance(comment_raw, str):
            raise ValueError("Invalid detection_triage 'comment': expected string.")
        override_auto = item.get("override_auto", False)
        if not isinstance(override_auto, bool):
            raise ValueError("Invalid detection_triage 'override_auto': expected boolean.")
        entry = DetectionTriageEntry(
            status=status,
            comment=normalize_triage_comment(comment_raw),
            override_auto=override_auto,
        )
        if not entry.is_default():
            result[(track, finding)] = entry
    return result
