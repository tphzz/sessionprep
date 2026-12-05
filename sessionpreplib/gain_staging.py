"""Session-wide gain linking, DAW headroom and named fader anchors."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Collection

from .audio import INACTIVE_NORMALIZATION_CLASSIFICATIONS
from .models import GainStagingSummary, ProcessorResult, SessionContext, TrackContext
from .processors.peak_capped_rms import update_post_gain_metrics

log = logging.getLogger(__name__)


def _individual_gain_db(track: TrackContext, proc_id: str, result: ProcessorResult) -> float:
    if proc_id == "bimodal_normalize" and track.manual_gain_db is not None:
        return float(track.manual_gain_db)
    raw = result.data.get("gain_db_individual")
    if raw is not None:
        return float(raw)
    return float(result.gain_db)


def _apply_linked_group_gains(
    proc_id: str,
    groups: dict[str, list[tuple[TrackContext, ProcessorResult]]],
) -> None:
    for members in groups.values():
        if not members:
            continue
        gov_track, gov_result = min(members, key=lambda pair: pair[1].gain_db)
        group_gain = float(gov_result.gain_db)
        gov_constraint = str(gov_result.data.get("governing", "Peak"))
        for track, result in members:
            indiv = float(result.gain_db)
            limited_by_sibling = (track.filename != gov_track.filename) and (group_gain < indiv - 1e-9)
            result.gain_db = group_gain
            result.data["group_limited"] = limited_by_sibling
            result.data["group_governing_track"] = gov_track.filename if limited_by_sibling else None
            result.data["group_governing_constraint"] = gov_constraint if limited_by_sibling else None
            if proc_id == "bimodal_normalize":
                result.data["rms_anchor_active"] = (
                    (not limited_by_sibling) and str(result.data.get("governing", "")) == "RMS"
                )
                update_post_gain_metrics(result, track, group_gain)


def _rebalance_and_anchor(
    eligible: list[tuple[str, ProcessorResult]],
    *,
    proc_id: str,
    ceiling: float,
    headroom_db: float,
    anchor: str | None,
) -> tuple[float, float]:
    shift = 0.0
    if headroom_db > 0 and eligible:
        highest_fader = max(-result.gain_db for _, result in eligible)
        shift = max(0.0, highest_fader - (ceiling - headroom_db))
        if shift:
            log.debug(
                "Fader rebalance (%s): shifted %.1f dB down (ceiling %.1f dB, headroom %.1f dB)",
                proc_id, shift, ceiling, headroom_db,
            )
    for _, result in eligible:
        result.data["fader_offset"] = (-result.gain_db - shift) + 0.0
        if shift:
            result.data["fader_rebalance_shift"] = shift

    anchor_offset = 0.0
    if anchor:
        for filename, result in eligible:
            if anchor.lower() in filename.lower():
                anchor_offset = float(result.data["fader_offset"])
                break
        for _, result in eligible:
            result.data["fader_offset"] -= anchor_offset
    return shift, anchor_offset


def apply_group_gains(
    session: SessionContext,
    *,
    linked_groups: Collection[str] | None,
    headroom_db: float,
    anchor: str | None,
) -> None:
    """Recompute linked group gains, DAW headroom rebalance, and named fader anchor."""
    ceiling = float(session.config.get("_fader_ceiling_db", 12.0))
    preserve_balance = bool(session.preserve_incoming_balance)
    for proc in session.processors:
        eligible: list[tuple[str, ProcessorResult]] = []
        groups: dict[str, list[tuple[TrackContext, ProcessorResult]]] = defaultdict(list)
        for track in session.tracks:
            result = track.processor_results.get(proc.id)
            if result is None or track.status != "OK":
                continue
            result.data.pop("fader_rebalance_shift", None)
            result.data["balance_ignored"] = not preserve_balance
            result.data["group_limited"] = False
            result.data["group_governing_track"] = None
            result.data["group_governing_constraint"] = None
            if (
                result.error
                or result.classification in INACTIVE_NORMALIZATION_CLASSIFICATIONS
                or proc.id in track.processor_skip
            ):
                result.data["fader_offset"] = 0.0
                if proc.id == "bimodal_normalize":
                    result.data["rms_anchor_active"] = False
                continue
            indiv = _individual_gain_db(track, proc.id, result)
            if not math.isfinite(indiv):
                result.error = "Non-finite normalization gain quarantined"
                result.gain_db = 0.0
                result.data["fader_offset"] = 0.0
                continue
            result.gain_db = indiv
            result.data["gain_db_individual"] = indiv
            if proc.id == "bimodal_normalize":
                result.data["rms_anchor_active"] = str(result.data.get("governing", "")) == "RMS"
                update_post_gain_metrics(result, track, indiv)
            eligible.append((track.filename, result))
            if track.group is not None and (linked_groups is None or track.group in linked_groups):
                groups[track.group].append((track, result))

        _apply_linked_group_gains(proc.id, groups)
        if preserve_balance:
            shift, anchor_offset = _rebalance_and_anchor(
                eligible, proc_id=proc.id, ceiling=ceiling, headroom_db=headroom_db, anchor=anchor,
            )
        else:
            shift, anchor_offset = 0.0, 0.0
            for _, result in eligible:
                result.data["fader_offset"] = 0.0
        session.gain_staging[proc.id] = GainStagingSummary(
            fader_rebalance_shift=shift,
            anchor_offset=anchor_offset,
            balance_preserved=preserve_balance,
        )
        session.config[f"_fader_rebalance_{proc.id}"] = shift
        session.config[f"_anchor_offset_{proc.id}"] = anchor_offset


def sync_output_track_gain_state(session: SessionContext) -> bool:
    """Propagate updated gain/fader state from ``session.tracks`` to ``output_tracks`` and ``prepared_fader_db``.

    Returns ``True`` if any multi-source prepared output cannot be balance-restored by
    a single fader in Preserve Mix mode (signalling the caller to mark ``prepare_state`` stale).
    """
    preserve = bool(session.preserve_incoming_balance)
    by_name = {t.filename: t for t in session.tracks}
    for trk in session.tracks:
        pr = trk.processor_results.get("bimodal_normalize")
        if trk.prepared_fader_db is not None and pr is not None:
            trk.prepared_fader_db = float(pr.data.get("fader_offset", 0.0)) + 0.0 if preserve else 0.0

    topo_entries = {
        e.output_filename: e
        for e in (getattr(session.topology, "entries", None) or ())
    }
    multi_source_conflict = False
    for ot in session.output_tracks:
        entry = topo_entries.get(ot.filename)
        src_files = (
            list(dict.fromkeys(s.input_filename for s in getattr(entry, "sources", ())))
            if entry is not None else []
        )
        src = by_name.get(ot.filename) or (by_name.get(src_files[0]) if len(src_files) == 1 else None)
        if src is not None and src is not ot:
            for pid, spr in src.processor_results.items():
                opr = ot.processor_results.get(pid)
                if opr is None:
                    continue
                opr.gain_db = spr.gain_db
                for key in (
                    "fader_offset", "balance_ignored", "group_limited",
                    "group_governing_track", "group_governing_constraint",
                ):
                    if key in spr.data:
                        opr.data[key] = spr.data[key]
                if "fader_rebalance_shift" in spr.data:
                    opr.data["fader_rebalance_shift"] = spr.data["fader_rebalance_shift"]
                else:
                    opr.data.pop("fader_rebalance_shift", None)

        if ot.prepared_fader_db is None:
            continue
        if not preserve:
            ot.prepared_fader_db = 0.0
            continue
        if len(src_files) > 1:
            offsets: list[float] = []
            for sf_name in src_files:
                s_trk = by_name.get(sf_name)
                s_pr = s_trk.processor_results.get("bimodal_normalize") if s_trk else None
                if s_pr is None or s_pr.classification in ("Silent", "Error", "Unknown"):
                    continue
                if s_pr.classification in INACTIVE_NORMALIZATION_CLASSIFICATIONS or (
                    s_trk is not None and "bimodal_normalize" in s_trk.processor_skip
                ):
                    offsets.append(0.0)
                else:
                    offsets.append(float(s_pr.data.get("fader_offset", -s_pr.gain_db)) + 0.0)
            if len(offsets) >= 2 and (max(offsets) - min(offsets)) > 0.05:
                multi_source_conflict = True
            else:
                ot.prepared_fader_db = offsets[0] if offsets else 0.0
        else:
            ref = src or ot
            ref_pr = ref.processor_results.get("bimodal_normalize")
            ot.prepared_fader_db = float(ref_pr.data.get("fader_offset", 0.0)) + 0.0 if ref_pr is not None else 0.0
    return multi_source_conflict
