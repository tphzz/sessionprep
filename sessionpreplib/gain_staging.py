"""Session-wide gain linking, DAW headroom and named fader anchors."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Collection

from .audio_utils import INACTIVE_NORMALIZATION_CLASSIFICATIONS
from .models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GainStagingSummary,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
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
    *,
    allow_disk_reload: bool = True,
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
                update_post_gain_metrics(result, track, group_gain, allow_disk_reload=allow_disk_reload)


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
        target_max_fader = max(0.0, ceiling - headroom_db)
        shift = max(0.0, highest_fader - target_max_fader)
        if shift:
            log.debug(
                "Fader rebalance (%s): shifted %.1f dB down (ceiling %.1f dB, headroom %.1f dB, target max %.1f dB)",
                proc_id, shift, ceiling, headroom_db, target_max_fader,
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


def _apply_off_mode_for_processor(
    session: SessionContext, proc_id: str, *, allow_disk_reload: bool = True
) -> None:
    for track in session.tracks:
        result = track.processor_results.get(proc_id)
        if result is None or track.status != "OK":
            continue
        result.data.pop("fader_rebalance_shift", None)
        if "gain_db_individual" not in result.data and math.isfinite(float(result.gain_db)):
            result.data["gain_db_individual"] = float(result.gain_db)
        result.gain_db = 0.0
        result.data["balance_ignored"] = True
        result.data["fader_offset"] = 0.0
        result.data["group_limited"] = False
        result.data["group_governing_track"] = None
        result.data["group_governing_constraint"] = None
        if result.error or result.classification in ("Error", "Silent"):
            result.data.pop("gain_staging_off", None)
            if proc_id == "bimodal_normalize":
                result.data["rms_anchor_active"] = False
            continue
        result.data["gain_staging_off"] = True
        if proc_id == "bimodal_normalize":
            result.data["rms_anchor_active"] = False
            update_post_gain_metrics(result, track, 0.0, allow_disk_reload=allow_disk_reload)
    session.gain_staging[proc_id] = GainStagingSummary(
        fader_rebalance_shift=0.0,
        anchor_offset=0.0,
        balance_preserved=False,
        gain_staging_enabled=False,
    )
    session.config[f"_fader_rebalance_{proc_id}"] = 0.0
    session.config[f"_anchor_offset_{proc_id}"] = 0.0


def apply_group_gains(
    session: SessionContext,
    *,
    linked_groups: Collection[str] | None,
    headroom_db: float,
    anchor: str | None,
    allow_disk_reload: bool = True,
) -> None:
    """Recompute linked group gains, DAW headroom rebalance, and named fader anchor."""
    ceiling = float(session.config.get("_fader_ceiling_db", 12.0))
    gs_mode = session.effective_gain_staging_mode()
    if gs_mode == GAIN_STAGING_OFF:
        for proc in session.processors:
            _apply_off_mode_for_processor(session, proc.id, allow_disk_reload=allow_disk_reload)
        return

    preserve_balance = gs_mode == GAIN_STAGING_PRESERVE_MIX
    for proc in session.processors:
        eligible: list[tuple[str, ProcessorResult]] = []
        groups: dict[str, list[tuple[TrackContext, ProcessorResult]]] = defaultdict(list)
        for track in session.tracks:
            result = track.processor_results.get(proc.id)
            if result is None or track.status != "OK":
                continue
            result.data.pop("fader_rebalance_shift", None)
            result.data.pop("gain_staging_off", None)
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
                update_post_gain_metrics(result, track, indiv, allow_disk_reload=allow_disk_reload)
            eligible.append((track.filename, result))
            if track.group is not None and (linked_groups is None or track.group in linked_groups):
                groups[track.group].append((track, result))

        _apply_linked_group_gains(proc.id, groups, allow_disk_reload=allow_disk_reload)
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
            gain_staging_enabled=True,
        )
        session.config[f"_fader_rebalance_{proc.id}"] = shift
        session.config[f"_anchor_offset_{proc.id}"] = anchor_offset


def _sync_single_output_processor_results(src: TrackContext, ot: TrackContext) -> None:
    for pid, spr in src.processor_results.items():
        opr = ot.processor_results.get(pid)
        if opr is None:
            continue
        opr.gain_db = spr.gain_db
        for key in (
            "fader_offset", "balance_ignored", "group_limited",
            "group_governing_track", "group_governing_constraint",
            "rms_anchor_active", "post_peak_db", "post_rms_db",
            "post_true_peak_db", "peak_warning_level",
            "true_peak_unverified", "source_true_peak_db",
        ):
            if key in spr.data:
                opr.data[key] = spr.data[key]
        for opt_key in ("fader_rebalance_shift", "gain_staging_off"):
            if opt_key in spr.data:
                opr.data[opt_key] = spr.data[opt_key]
            else:
                opr.data.pop(opt_key, None)


def sync_output_track_gain_state(session: SessionContext) -> bool:
    """Propagate updated gain/fader state from ``session.tracks`` to ``output_tracks`` and ``prepared_fader_db``.

    Only updates ``prepared_fader_db`` (and checks multi-source fader conflicts) for
    gain-baked prepared tracks; unity-gain repaired/rerouted outputs keep ``0.0 dB``.
    """
    from .daw_processor import track_has_baked_gain

    preserve = session.effective_gain_staging_mode() == GAIN_STAGING_PRESERVE_MIX
    by_name = {t.filename: t for t in session.tracks}
    for trk in session.tracks:
        pr = trk.processor_results.get("bimodal_normalize")
        if trk.prepared_fader_db is not None and pr is not None:
            trk.prepared_fader_db = (
                float(pr.data.get("fader_offset", 0.0)) + 0.0
                if (preserve and track_has_baked_gain(trk))
                else 0.0
            )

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
            _sync_single_output_processor_results(src, ot)

        if ot.prepared_fader_db is None:
            continue
        if not preserve or not track_has_baked_gain(ot):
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
