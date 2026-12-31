"""Session-wide gain linking, robust DAW headroom rebalancing, and named fader anchors."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass
import logging
import math
import statistics
from typing import Any

from .audio_utils import INACTIVE_NORMALIZATION_CLASSIFICATIONS
from .config import (
    FADER_REBALANCE_P90,
    FADER_REBALANCE_P95,
    FADER_REBALANCE_P100,
    HEADROOM_MODE_AUTO_BALANCED,
    HEADROOM_MODE_CUSTOM,
    VALID_FADER_REBALANCE_MODES,
)
from .daw_processor import is_legacy_baked_prepared_track, track_has_baked_gain
from .fader_taper import (
    DawHeadroomBand,
    HUBER_NEG_KNEE_DB,
    ScoringUnit,
    TRUE_PEAK_METER_L1_BOUND_DB,
    compute_relaxation_budget,
    normalize_headroom_mode,
    resolve_daw_headroom_band,
    solve_cut_taper_potential,
)
from .models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GainStagingSummary,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
from .processors.peak_capped_rms import (
    TRUE_PEAK_CHECK_THRESHOLD_DB,
    compute_peak_warning_level,
    update_post_gain_metrics,
)

log = logging.getLogger(__name__)

_REBALANCE_DATA_KEYS: tuple[str, ...] = (
    "fader_rebalance_shift",
    "rebalance_mode",
    "rebalance_outlier",
    "rebalance_auto_outlier",
    "outlier_relaxed_db",
    "gain_db_before_outlier_relax",
    "post_headroom_extra_shift_db",
    "post_headroom_driver",
    "post_max_peak_db",
    "post_headroom_clamped",
)

_P95_MIN_UNITS = 8
_P90_MIN_UNITS = 5
_OUTLIER_BAND_MAX_ABOVE_BULK_DB = 4.0
_RELAX_ABS_PEAK_CEILING_DB = -2.0
_RELAX_REL_PEAK_HEADROOM_DB = 4.0
_RELAX_TRUE_PEAK_CEILING_DBTP = -1.0
_RELAX_RMS_HEADROOM_DB = 3.0
_UNVERIFIED_REL_PEAK_CAP_DB = 0.5


@dataclass(frozen=True, slots=True)
class _RebalanceOptions:
    proc_id: str
    ceiling: float
    headroom_mode: str
    headroom_db: float
    rebalance_mode: str
    outlier_headroom_db: float
    outlier_relax_enabled: bool
    strict_bus_relaxation: bool
    solver_mode: str
    anchor: str | None
    post_headroom_enabled: bool = True
    post_max_peak_db: float = -1.0


@dataclass(frozen=True, slots=True)
class _LogicalGainUnit:
    unit_id: str
    members: tuple[tuple[TrackContext, ProcessorResult], ...]
    gain_db: float
    raw_fader_db: float
    first_filename: str
    override: bool | None


@dataclass(frozen=True, slots=True)
class _TaperHealthStats:
    median_fader_db: float | None
    mean_abs_fader_db: float | None
    comfort_band_pct: float | None
    comfort_low_db: float
    comfort_high_db: float


def _finite_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def normalize_fader_rebalance_mode(raw: Any, *, default: str = FADER_REBALANCE_P95) -> str:
    """Normalize a fader rebalance mode string to ``'p100'``, ``'p95'``, or ``'p90'``."""
    val = str(raw or "").strip().lower()
    if val in VALID_FADER_REBALANCE_MODES:
        return val
    return default


def _clear_rebalance_keys(result: ProcessorResult) -> None:
    for key in _REBALANCE_DATA_KEYS:
        result.data.pop(key, None)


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


def _resolve_unit_override(members: list[tuple[TrackContext, ProcessorResult]]) -> bool | None:
    """Resolve unified outlier override across a logical unit (False > True > None)."""
    has_true = False
    for track, _ in members:
        ov = track.rebalance_outlier_override
        if ov is False:
            return False
        if ov is True:
            has_true = True
    return True if has_true else None


def _build_logical_gain_units(
    eligible: list[tuple[TrackContext, ProcessorResult]],
    linked_groups: Collection[str] | None,
) -> list[_LogicalGainUnit]:
    """Collapse active gain-linked groups into 1 logical gain unit each and sort ascending."""
    grouped: dict[str, list[tuple[TrackContext, ProcessorResult]]] = defaultdict(list)
    singles: list[tuple[TrackContext, ProcessorResult]] = []
    for track, result in eligible:
        if track.group is not None and (linked_groups is None or track.group in linked_groups):
            grouped[track.group].append((track, result))
        else:
            singles.append((track, result))

    units: list[_LogicalGainUnit] = []
    for gname, members in grouped.items():
        g_u = min(float(r.gain_db) for _, r in members)
        first_fn = min((t.filename for t, _ in members), key=str.lower)
        units.append(_LogicalGainUnit(
            unit_id=f"group:{gname}",
            members=tuple(members),
            gain_db=g_u,
            raw_fader_db=-g_u,
            first_filename=first_fn,
            override=_resolve_unit_override(members),
        ))
    for track, result in singles:
        g_u = float(result.gain_db)
        units.append(_LogicalGainUnit(
            unit_id=f"track:{track.filename}",
            members=((track, result),),
            gain_db=g_u,
            raw_fader_db=-g_u,
            first_filename=track.filename,
            override=track.rebalance_outlier_override,
        ))
    units.sort(key=lambda u: (u.raw_fader_db, u.first_filename.lower(), u.unit_id.lower()))
    return units


def _classify_auto_outliers(
    units: list[_LogicalGainUnit],
    mode: str,
    t_bulk: float,
    *,
    v13_rank: bool = True,
) -> set[str]:
    """Compute fixed-pool pure-Auto outlier unit IDs before applying per-track overrides."""
    n = len(units)
    if n == 0 or mode == FADER_REBALANCE_P100:
        return set()
    if v13_rank:
        if mode == FADER_REBALANCE_P95:
            retain = math.floor(0.95 * n) if n >= _P95_MIN_UNITS else n
        elif mode == FADER_REBALANCE_P90:
            retain = math.floor(0.90 * n) if n >= _P90_MIN_UNITS else n
        else:
            retain = n
        return {units[i].unit_id for i in range(retain, n)}
    if mode == FADER_REBALANCE_P95:
        k = math.floor(0.95 * (n - 1)) if n >= _P95_MIN_UNITS else n - 1
    elif mode == FADER_REBALANCE_P90:
        k = math.floor(0.90 * (n - 1)) if n >= _P90_MIN_UNITS else n - 1
    else:
        k = n - 1
    return {
        units[i].unit_id
        for i in range(k + 1, n)
        if units[i].raw_fader_db > t_bulk + 1e-9
    }


@dataclass(frozen=True, slots=True)
class _RebalanceBand:
    ceiling_eff: float
    headroom_eff: float
    outlier_hr_eff: float
    t_bulk: float
    t_out: float
    t_out_relax: float


def _safe_room_below(base_val: float, gain_db: float, cap_val: float) -> float:
    """Return max room >= 0.0 guaranteed by float64 arithmetic to satisfy base + (gain + room) <= cap."""
    room = max(0.0, cap_val - (base_val + gain_db))
    while room > 0.0 and (base_val + (gain_db + room)) > cap_val:
        room = math.nextafter(room, 0.0)
    return room


def _compute_track_max_relax(
    track: TrackContext,
    result: ProcessorResult,
    session: SessionContext,
    *,
    proc_id: str,
    room_downstream: float | None = None,
) -> float:
    """Return strict bounded peak-relaxation budget (dB >= 0) for one outlier track."""
    if proc_id != "bimodal_normalize":
        return 0.0
    g_m = float(result.gain_db)
    if (
        track.manual_gain_db is not None
        or str(result.data.get("mode", "")) == "RMS"
        or track.classification_override == "RMS"
        or g_m >= 0.0
        or is_legacy_baked_prepared_track(session, track)
    ):
        return 0.0
    d = result.data
    cfg_pk = _finite_float(session.config.get("target_peak"), -6.0)
    cfg_rms = _finite_float(session.config.get("target_rms"), -18.0)
    cfg_max_g = _finite_float(session.config.get("max_gain_db"), 24.0)
    target_pk = _finite_float(d.get("target_peak"), cfg_pk)
    target_rms = _finite_float(d.get("target_rms"), cfg_rms)
    max_g = _finite_float(d.get("max_gain_db"), cfg_max_g)
    det_pk = _finite_float(d.get("detected_peak_db"), float("nan"))
    det_rms = _finite_float(d.get("detected_rms_db"), float("nan"))
    post_pk = _finite_float(d.get("post_peak_db"), det_pk + g_m if math.isfinite(det_pk) else float("nan"))
    post_rms = _finite_float(d.get("post_rms_db"), det_rms + g_m if math.isfinite(det_rms) else float("nan"))
    if not math.isfinite(post_pk) or not math.isfinite(target_pk):
        return 0.0

    src_tp = _finite_float(d.get("source_true_peak_db"), float("nan"))
    post_tp = (src_tp + g_m) if math.isfinite(src_tp) else None
    budget = compute_relaxation_budget(
        baseline_gain_db=g_m,
        post_peak_db=post_pk,
        post_rms_db=post_rms if math.isfinite(post_rms) else None,
        post_true_peak_db=post_tp,
        target_peak_db=target_pk,
        target_rms_db=target_rms,
        max_gain_db=max_g,
        policy="unrestricted",
        allow_unverified_sample_fallback=(room_downstream is not None),
    )
    if room_downstream is not None:
        budget = min(budget, max(0.0, room_downstream))
    # Float64 ULP safety guard against post_pk / post_tp / post_rms overshooting cap
    tp_certified = math.isfinite(src_tp) or (post_pk + TRUE_PEAK_METER_L1_BOUND_DB < _RELAX_TRUE_PEAK_CEILING_DBTP)
    if budget > 0.0 and math.isfinite(det_pk):
        pk_cap = (
            min(_RELAX_ABS_PEAK_CEILING_DB, target_pk + _RELAX_REL_PEAK_HEADROOM_DB)
            if tp_certified
            else min(TRUE_PEAK_CHECK_THRESHOLD_DB, target_pk + _UNVERIFIED_REL_PEAK_CAP_DB)
        )
        budget = min(budget, _safe_room_below(det_pk, g_m, pk_cap))
    if budget > 0.0 and math.isfinite(src_tp):
        budget = min(budget, _safe_room_below(src_tp, g_m, _RELAX_TRUE_PEAK_CEILING_DBTP))
    elif budget > 0.0 and tp_certified and math.isfinite(det_pk):
        budget = min(budget, _safe_room_below(det_pk + TRUE_PEAK_METER_L1_BOUND_DB, g_m, _RELAX_TRUE_PEAK_CEILING_DBTP))
    if budget > 0.0 and math.isfinite(det_rms):
        budget = min(budget, _safe_room_below(det_rms, g_m, target_rms + _RELAX_RMS_HEADROOM_DB))
    return max(0.0, budget)


def _compute_taper_health(
    faders: list[float],
    *,
    comfort_high_db: float,
) -> _TaperHealthStats:
    low_db = -HUBER_NEG_KNEE_DB
    if not faders:
        return _TaperHealthStats(None, None, None, low_db, comfort_high_db)
    med = float(statistics.median(faders))
    mean_abs = sum(abs(f) for f in faders) / len(faders)
    in_band = sum(1 for f in faders if (low_db - 1e-9) <= f <= (comfort_high_db + 1e-9))
    pct = 100.0 * in_band / len(faders)
    return _TaperHealthStats(round(med, 3), round(mean_abs, 3), round(pct, 1), low_db, comfort_high_db)


def _apply_named_anchor(
    eligible: list[tuple[TrackContext, ProcessorResult]],
    opts: _RebalanceOptions,
    band: _RebalanceBand,
) -> GainStagingSummary | None:
    if not opts.anchor:
        return None
    needle = opts.anchor.lower()
    matched = next(((t, r) for t, r in eligible if needle in t.filename.lower()), None)
    if matched is None:
        return None
    anchor_track, anchor_res = matched
    anchor_offset = (-float(anchor_res.gain_db)) + 0.0
    for _, result in eligible:
        result.data["fader_offset"] = (-float(result.gain_db) - anchor_offset) + 0.0
        result.data["rebalance_mode"] = opts.rebalance_mode
        result.data["rebalance_outlier"] = False
        result.data["rebalance_auto_outlier"] = False
        result.data["outlier_relaxed_db"] = 0.0
    return GainStagingSummary(
        fader_rebalance_shift=0.0,
        anchor_offset=anchor_offset,
        balance_preserved=True,
        gain_staging_enabled=True,
        headroom_mode=opts.headroom_mode,
        rebalance_mode=opts.rebalance_mode,
        outlier_relax_enabled=opts.outlier_relax_enabled,
        strict_bus_relaxation=opts.strict_bus_relaxation,
        solver_mode=opts.solver_mode,
        outlier_headroom_db=band.outlier_hr_eff,
        rebalance_unit_count=len(eligible),
        anchor_track=anchor_track.filename,
        fader_ceiling_db=band.ceiling_eff,
        headroom_db=band.headroom_eff,
        target_max_fader_db=band.t_bulk,
        outlier_fader_cap_db=band.t_out,
        post_headroom_enabled=opts.post_headroom_enabled,
        post_max_peak_db=round(float(opts.post_max_peak_db), 2),
    )


def _select_driver_tracks(
    units: list[_LogicalGainUnit],
    bulk_units: list[_LogicalGainUnit],
    r_max_by_unit: dict[str, float],
    cap_by_unit: dict[str, float],
    *,
    signed_shift: float,
    t_bulk: float,
) -> tuple[str, ...]:
    if abs(signed_shift) <= 1e-9:
        return ()
    drivers: list[str] = []
    for u in bulk_units:
        if abs((u.raw_fader_db + signed_shift) - t_bulk) <= 0.05:
            drivers.extend(t.filename for t, _ in u.members)
    if not drivers:
        for u in units:
            if abs(((u.raw_fader_db - r_max_by_unit[u.unit_id]) + signed_shift) - cap_by_unit[u.unit_id]) <= 0.05:
                drivers.extend(t.filename for t, _ in u.members)
    return tuple(dict.fromkeys(drivers))


def _apply_unshifted_rebalance(
    eligible: list[tuple[TrackContext, ProcessorResult]],
    opts: _RebalanceOptions,
    band: _RebalanceBand,
) -> GainStagingSummary:
    faders: list[float] = []
    for _, result in eligible:
        fdr = (-float(result.gain_db)) + 0.0
        result.data["fader_offset"] = fdr
        result.data["rebalance_mode"] = opts.rebalance_mode
        result.data["rebalance_outlier"] = False
        result.data["rebalance_auto_outlier"] = False
        result.data["outlier_relaxed_db"] = 0.0
        faders.append(fdr)
    th = _compute_taper_health(faders, comfort_high_db=band.t_bulk)
    return GainStagingSummary(
        fader_rebalance_shift=0.0,
        anchor_offset=0.0,
        balance_preserved=True,
        gain_staging_enabled=True,
        headroom_mode=opts.headroom_mode,
        rebalance_mode=opts.rebalance_mode,
        outlier_relax_enabled=opts.outlier_relax_enabled,
        strict_bus_relaxation=opts.strict_bus_relaxation,
        solver_mode=opts.solver_mode,
        outlier_headroom_db=band.outlier_hr_eff,
        rebalance_unit_count=len(eligible),
        fader_ceiling_db=band.ceiling_eff,
        headroom_db=band.headroom_eff,
        target_max_fader_db=band.t_bulk,
        outlier_fader_cap_db=band.t_out,
        median_fader_db=th.median_fader_db,
        mean_abs_fader_db=th.mean_abs_fader_db,
        comfort_band_pct=th.comfort_band_pct,
        comfort_band_low_db=th.comfort_low_db,
        comfort_band_high_db=th.comfort_high_db,
        post_headroom_enabled=opts.post_headroom_enabled,
        post_max_peak_db=round(float(opts.post_max_peak_db), 2),
    )


def _apply_unit_shifts_and_relaxation(
    units: list[_LogicalGainUnit],
    is_outlier_map: dict[str, bool],
    auto_outliers: set[str],
    r_max_by_unit: dict[str, float],
    cap_by_unit: dict[str, float],
    opts: _RebalanceOptions,
    *,
    signed_shift: float,
    normal_target_db: float,
    v13_badge_rule: bool = True,
) -> tuple[tuple[str, ...], tuple[str, ...], list[float]]:
    outlier_tracks: list[str] = []
    relaxed_tracks: list[str] = []
    bulk_faders: list[float] = []
    for u in units:
        is_out = is_outlier_map[u.unit_id]
        is_auto = u.unit_id in auto_outliers
        t_cap = cap_by_unit[u.unit_id]
        r_u = (
            min(r_max_by_unit[u.unit_id], max(0.0, (u.raw_fader_db + signed_shift) - t_cap))
            if (is_out and opts.outlier_relax_enabled)
            else 0.0
        )
        eff_fdr = (u.raw_fader_db + signed_shift - r_u) + 0.0
        show_badge = (
            (u.override is True or (is_out and (eff_fdr > normal_target_db + 1e-9 or r_u > 1e-9)))
            if v13_badge_rule
            else is_out
        )
        if not is_out:
            bulk_faders.append(eff_fdr)
        for track, result in u.members:
            if r_u > 1e-9:
                result.data["gain_db_before_outlier_relax"] = float(result.gain_db)
                new_g = float(result.gain_db) + r_u
                result.gain_db = new_g
                result.data["outlier_relaxed_db"] = float(r_u)
                if opts.proc_id == "bimodal_normalize":
                    update_post_gain_metrics(result, track, new_g, allow_disk_reload=False)
                relaxed_tracks.append(track.filename)
            else:
                result.data["outlier_relaxed_db"] = 0.0
            result.data["fader_offset"] = (-float(result.gain_db) + signed_shift) + 0.0
            if abs(signed_shift) > 1e-9:
                result.data["fader_rebalance_shift"] = float(signed_shift)
            result.data["rebalance_mode"] = opts.rebalance_mode
            result.data["rebalance_outlier"] = show_badge
            result.data["rebalance_auto_outlier"] = is_auto
            if show_badge:
                outlier_tracks.append(track.filename)
    return tuple(outlier_tracks), tuple(relaxed_tracks), bulk_faders


def _resolve_quant_margin(session: SessionContext) -> float:
    raw_qm = session.config.get("_clip_gain_quant_margin_db")
    if raw_qm is None and session.config.get("_active_daw_id"):
        from .daw_processors.config_specs import daw_clip_gain_quant_margin_db

        return daw_clip_gain_quant_margin_db(str(session.config["_active_daw_id"]), session.config)
    return max(0.0, _finite_float(raw_qm, 0.0))


def _resolve_rebalance_band(
    session: SessionContext,
    opts: _RebalanceOptions,
) -> tuple[_RebalanceBand, DawHeadroomBand | None]:
    ceiling_eff = max(0.0, _finite_float(opts.ceiling, 12.0))
    headroom_eff = max(0.0, _finite_float(opts.headroom_db, 0.0))
    outlier_hr_eff = max(0.0, _finite_float(opts.outlier_headroom_db, 2.0))
    quant_margin = _resolve_quant_margin(session)
    if opts.solver_mode == "v13":
        hw_band = resolve_daw_headroom_band(
            ceiling_eff,
            mode=opts.headroom_mode,
            custom_headroom_db=headroom_eff,
            outlier_headroom_db=outlier_hr_eff,
            quant_margin_db=quant_margin,
        )
        return (
            _RebalanceBand(
                ceiling_eff=hw_band.ceiling_db,
                headroom_eff=hw_band.effective_reserve_db,
                outlier_hr_eff=hw_band.outlier_cushion_db,
                t_bulk=hw_band.normal_planning_db,
                t_out=hw_band.outlier_preference_db,
                t_out_relax=hw_band.outlier_planning_db,
            ),
            hw_band,
        )
    eff_out_hr = min(max(outlier_hr_eff, quant_margin), headroom_eff) if headroom_eff > 0.0 else 0.0
    t_bulk = max(0.0, ceiling_eff - headroom_eff)
    t_out = max(t_bulk, min(ceiling_eff - eff_out_hr, t_bulk + _OUTLIER_BAND_MAX_ABOVE_BULK_DB))
    if quant_margin > 0.0 and headroom_eff > 0.0:
        unrel_quant_cap = max(0.0, ceiling_eff - 0.5 * quant_margin)
        t_bulk = min(t_bulk, unrel_quant_cap)
        t_out = min(t_out, unrel_quant_cap)
    t_out_relax = min(t_out, max(0.0, ceiling_eff - quant_margin)) if quant_margin > 0.0 else t_out
    return _RebalanceBand(ceiling_eff, headroom_eff, outlier_hr_eff, t_bulk, t_out, t_out_relax), None


def _rebalance_legacy(
    units: list[_LogicalGainUnit],
    session: SessionContext,
    opts: _RebalanceOptions,
    band: _RebalanceBand,
) -> GainStagingSummary:
    eff_mode = opts.rebalance_mode
    relax_on = opts.outlier_relax_enabled
    eff_opts = _RebalanceOptions(
        opts.proc_id, opts.ceiling, opts.headroom_mode, opts.headroom_db,
        eff_mode, opts.outlier_headroom_db, relax_on, opts.strict_bus_relaxation,
        opts.solver_mode, opts.anchor,
    )
    auto_outliers = _classify_auto_outliers(units, eff_mode, band.t_bulk, v13_rank=False)
    is_outlier_map = {
        u.unit_id: (True if u.override is True else (False if u.override is False else u.unit_id in auto_outliers))
        for u in units
    }
    bulk_units = [u for u in units if not is_outlier_map[u.unit_id]]
    s_bulk = max(0.0, max(u.raw_fader_db for u in bulk_units) - band.t_bulk) if bulk_units else 0.0
    room_downstream = max(0.0, band.ceiling_eff - band.t_out_relax)
    relax_margin_cost = max(0.0, band.t_out - band.t_out_relax)
    r_max_by_unit: dict[str, float] = {}
    cap_by_unit: dict[str, float] = {}
    for u in units:
        r_cand = (
            min(
                _compute_track_max_relax(t, r, session, proc_id=opts.proc_id, room_downstream=room_downstream)
                for t, r in u.members
            )
            if (is_outlier_map[u.unit_id] and relax_on)
            else 0.0
        )
        use_relax = r_cand > relax_margin_cost + 1e-9 and (u.raw_fader_db - s_bulk) > band.t_out + 1e-9
        r_max_by_unit[u.unit_id] = r_cand if use_relax else 0.0
        cap_by_unit[u.unit_id] = band.t_out_relax if use_relax else band.t_out
    s_outlier_floor = max((u.raw_fader_db - r_max_by_unit[u.unit_id]) - cap_by_unit[u.unit_id] for u in units)
    signed_shift = -max(0.0, s_bulk, s_outlier_floor) + 0.0
    outlier_tracks, relaxed_tracks, bulk_faders = _apply_unit_shifts_and_relaxation(
        units, is_outlier_map, auto_outliers, r_max_by_unit, cap_by_unit, eff_opts,
        signed_shift=signed_shift, normal_target_db=band.t_bulk, v13_badge_rule=False,
    )
    drivers = _select_driver_tracks(
        units, bulk_units, r_max_by_unit, cap_by_unit, signed_shift=signed_shift, t_bulk=band.t_bulk,
    )
    th = _compute_taper_health(bulk_faders, comfort_high_db=band.t_bulk)
    return GainStagingSummary(
        fader_rebalance_shift=signed_shift, anchor_offset=0.0, balance_preserved=True,
        gain_staging_enabled=True, headroom_mode=opts.headroom_mode, rebalance_mode=eff_mode,
        outlier_relax_enabled=relax_on, strict_bus_relaxation=opts.strict_bus_relaxation,
        solver_mode=opts.solver_mode, outlier_headroom_db=band.outlier_hr_eff,
        rebalance_unit_count=len(units), rebalance_driver_tracks=drivers,
        rebalance_outlier_tracks=outlier_tracks, relaxed_outlier_tracks=relaxed_tracks,
        anchor_track=None, fader_ceiling_db=band.ceiling_eff, headroom_db=band.headroom_eff,
        target_max_fader_db=band.t_bulk, outlier_fader_cap_db=band.t_out,
        median_fader_db=th.median_fader_db, mean_abs_fader_db=th.mean_abs_fader_db,
        comfort_band_pct=th.comfort_band_pct, comfort_band_low_db=th.comfort_low_db,
        comfort_band_high_db=th.comfort_high_db,
        taper_health_unit_count=len(bulk_faders),
        post_headroom_enabled=False,
        post_max_peak_db=round(float(opts.post_max_peak_db), 2),
    )


def _compute_phase2_post_headroom_cap(
    units: list[_LogicalGainUnit],
    opts: _RebalanceOptions,
) -> tuple[float, str | None, float | None]:
    """Return ``(cap_shift_db, driver_filename, driver_raw_peak_db)`` across all active units (incl. outliers)."""
    if not opts.post_headroom_enabled or not math.isfinite(opts.post_max_peak_db):
        return math.inf, None, None
    cap_shift = math.inf
    driver_name: str | None = None
    driver_peak: float | None = None
    for u in units:
        for trk, res in u.members:
            det_pk = _finite_or_none(res.data.get("detected_peak_db"))
            if det_pk is None:
                continue
            cand = opts.post_max_peak_db - det_pk
            if (
                cand < cap_shift - 1e-12
                or (
                    abs(cand - cap_shift) <= 1e-12
                    and (driver_name is None or trk.filename.lower() < driver_name.lower())
                )
            ):
                cap_shift = cand
                driver_name = trk.filename
                driver_peak = det_pk
    return cap_shift, driver_name, driver_peak


@dataclass(frozen=True, slots=True)
class _V13ShiftSolve:
    signed_shift: float
    interval_feasible: bool
    post_active: bool
    extra_shift_db: float
    post_driver: str | None
    post_driver_peak_db: float | None
    post_clamped: bool


def _solve_v13_shift_interval(
    units: list[_LogicalGainUnit],
    scoring_units: list[ScoringUnit],
    r_max_by_unit: Mapping[str, float],
    cap_by_unit: Mapping[str, float],
    session: SessionContext,
    opts: _RebalanceOptions,
    band: _RebalanceBand,
) -> _V13ShiftSolve:
    fader_floor = _finite_float(session.config.get("_fader_floor_db"), -136.0)
    k_lower = max(fader_floor - u.raw_fader_db for u in units)
    k_output_cap = math.inf
    for u in units:
        for _trk, res in u.members:
            det_pk = _finite_or_none(res.data.get("detected_peak_db"))
            if det_pk is not None:
                k_output_cap = min(k_output_cap, max(0.0, _RELAX_ABS_PEAK_CEILING_DB - det_pk))
            src_tp = _finite_or_none(res.data.get("source_true_peak_db"))
            if src_tp is not None:
                k_output_cap = min(k_output_cap, max(0.0, _RELAX_TRUE_PEAK_CEILING_DBTP - src_tp))
    k_upper_pref = min(cap_by_unit[u.unit_id] + r_max_by_unit[u.unit_id] - u.raw_fader_db for u in units)
    k_upper_base = min(k_upper_pref, k_output_cap)
    if k_lower > k_upper_base:
        k_upper_phys = min(band.ceiling_eff + r_max_by_unit[u.unit_id] - u.raw_fader_db for u in units)
        k_upper_base = min(k_upper_phys, k_output_cap)
    k_post_cap, post_driver, post_driver_pk = _compute_phase2_post_headroom_cap(units, opts)
    post_clamped = math.isfinite(k_post_cap) and (k_post_cap < k_lower - 1e-6)
    k_upper = min(k_upper_base, max(k_lower, k_post_cap)) if math.isfinite(k_post_cap) else k_upper_base
    interval_feasible = k_lower <= k_upper + 1e-9
    extra_shift = 0.0
    if interval_feasible:
        sol = solve_cut_taper_potential(scoring_units, lower_bound=k_lower, upper_bound=max(k_lower, k_upper))
        signed_shift = sol.potential_db + 0.0
        if math.isfinite(k_post_cap) and k_post_cap < k_upper_base - 1e-6:
            uncon_sol = solve_cut_taper_potential(scoring_units, lower_bound=k_lower, upper_bound=max(k_lower, k_upper_base))
            extra_shift = round((signed_shift - uncon_sol.potential_db) + 0.0, 2)
    else:
        signed_shift = 0.0
    post_active = bool(opts.post_headroom_enabled and (extra_shift <= -0.05 or post_clamped))
    return _V13ShiftSolve(
        signed_shift=signed_shift,
        interval_feasible=interval_feasible,
        post_active=post_active,
        extra_shift_db=extra_shift,
        post_driver=post_driver if post_active else None,
        post_driver_peak_db=round(post_driver_pk, 2) if (post_active and post_driver_pk is not None) else None,
        post_clamped=post_clamped,
    )


def _rebalance_v13(
    units: list[_LogicalGainUnit],
    session: SessionContext,
    opts: _RebalanceOptions,
    band: _RebalanceBand,
    *,
    reduced_allowance_disclosed: bool = False,
) -> GainStagingSummary:
    auto_outliers = _classify_auto_outliers(units, opts.rebalance_mode, band.t_bulk, v13_rank=True)
    is_outlier_map = {
        u.unit_id: (True if u.override is True else (False if u.override is False else u.unit_id in auto_outliers))
        for u in units
    }
    bulk_units = [u for u in units if not is_outlier_map[u.unit_id]]
    scoring_pool = bulk_units if bulk_units else units
    scoring_units = [ScoringUnit(u.unit_id, u.raw_fader_db, band.ceiling_eff) for u in scoring_pool]

    r_max_by_unit: dict[str, float] = {}
    cap_by_unit: dict[str, float] = {}
    for u in units:
        is_out = is_outlier_map[u.unit_id]
        r_cand = (
            min(_compute_track_max_relax(t, r, session, proc_id=opts.proc_id) for t, r in u.members)
            if (is_out and opts.outlier_relax_enabled)
            else 0.0
        )
        r_max_by_unit[u.unit_id] = r_cand
        cap_by_unit[u.unit_id] = (band.t_out_relax if r_cand > 1e-9 else band.t_out) if is_out else band.t_bulk

    sv = _solve_v13_shift_interval(units, scoring_units, r_max_by_unit, cap_by_unit, session, opts, band)
    outlier_tracks, relaxed_tracks, bulk_faders = _apply_unit_shifts_and_relaxation(
        units, is_outlier_map, auto_outliers, r_max_by_unit, cap_by_unit, opts,
        signed_shift=sv.signed_shift, normal_target_db=band.t_bulk, v13_badge_rule=True,
    )
    if sv.post_active or sv.post_clamped:
        for u in units:
            for _, res in u.members:
                res.data["post_headroom_extra_shift_db"] = sv.extra_shift_db
                res.data["post_headroom_driver"] = sv.post_driver
                res.data["post_max_peak_db"] = round(float(opts.post_max_peak_db), 2)
                res.data["post_headroom_clamped"] = sv.post_clamped
    drivers = _select_driver_tracks(
        units, bulk_units, r_max_by_unit, cap_by_unit, signed_shift=sv.signed_shift, t_bulk=band.t_bulk,
    )
    if sv.post_active and sv.post_driver and not drivers:
        drivers = (sv.post_driver,)
    th_faders = bulk_faders if bulk_faders else [u.raw_fader_db + sv.signed_shift for u in units]
    th = _compute_taper_health(th_faders, comfort_high_db=band.t_bulk)
    return GainStagingSummary(
        fader_rebalance_shift=sv.signed_shift, anchor_offset=0.0, balance_preserved=sv.interval_feasible,
        gain_staging_enabled=True, headroom_mode=opts.headroom_mode, rebalance_mode=opts.rebalance_mode,
        outlier_relax_enabled=opts.outlier_relax_enabled, strict_bus_relaxation=opts.strict_bus_relaxation,
        solver_mode=opts.solver_mode, outlier_headroom_db=band.outlier_hr_eff,
        rebalance_unit_count=len(units), rebalance_driver_tracks=drivers,
        rebalance_outlier_tracks=outlier_tracks, relaxed_outlier_tracks=relaxed_tracks,
        anchor_track=None, fader_ceiling_db=band.ceiling_eff, headroom_db=band.headroom_eff,
        target_max_fader_db=band.t_bulk, outlier_fader_cap_db=band.t_out,
        median_fader_db=th.median_fader_db, mean_abs_fader_db=th.mean_abs_fader_db,
        comfort_band_pct=th.comfort_band_pct, comfort_band_low_db=th.comfort_low_db,
        comfort_band_high_db=th.comfort_high_db,
        taper_health_unit_count=len(th_faders),
        reduced_allowance_disclosed=reduced_allowance_disclosed,
        post_headroom_enabled=opts.post_headroom_enabled,
        post_max_peak_db=round(float(opts.post_max_peak_db), 2),
        post_headroom_active=sv.post_active,
        post_headroom_extra_shift_db=sv.extra_shift_db,
        post_headroom_driver=sv.post_driver,
        post_headroom_driver_peak_db=sv.post_driver_peak_db,
        post_headroom_clamped=sv.post_clamped,
    )


def _rebalance_and_anchor(
    eligible: list[tuple[TrackContext, ProcessorResult]],
    linked_groups: Collection[str] | None,
    session: SessionContext,
    opts: _RebalanceOptions,
) -> GainStagingSummary:
    band, hw_band = _resolve_rebalance_band(session, opts)
    anchored = _apply_named_anchor(eligible, opts, band)
    if anchored is not None:
        return anchored
    disabled = (hw_band is not None and not hw_band.enabled) or (hw_band is None and band.headroom_eff <= 0.0)
    if disabled or not eligible:
        return _apply_unshifted_rebalance(eligible, opts, band)

    units = _build_logical_gain_units(eligible, linked_groups)
    if opts.solver_mode in ("legacy_p100", "legacy_v12"):
        return _rebalance_legacy(units, session, opts, band)
    return _rebalance_v13(
        units, session, opts, band,
        reduced_allowance_disclosed=bool(hw_band.reduced_allowance_disclosed) if hw_band is not None else False,
    )


def _apply_off_mode_for_processor(
    session: SessionContext, proc_id: str, *, allow_disk_reload: bool = True
) -> None:
    for track in session.tracks:
        result = track.processor_results.get(proc_id)
        if result is None or track.status != "OK":
            continue
        _clear_rebalance_keys(result)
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
    raw_pm = _finite_float(session.config.get("fader_post_max_peak_db"), -1.0)
    session.gain_staging[proc_id] = GainStagingSummary(
        fader_rebalance_shift=0.0,
        anchor_offset=0.0,
        balance_preserved=False,
        gain_staging_enabled=False,
        post_headroom_enabled=bool(session.config.get("fader_post_headroom_enabled", True)),
        post_max_peak_db=round(max(-24.0, min(0.0, raw_pm)), 2),
    )
    session.config[f"_fader_rebalance_{proc_id}"] = 0.0
    session.config[f"_anchor_offset_{proc_id}"] = 0.0


def _collect_eligible_for_processor(
    session: SessionContext,
    proc_id: str,
    *,
    linked_groups: Collection[str] | None,
    preserve_balance: bool,
    allow_disk_reload: bool,
) -> tuple[list[tuple[TrackContext, ProcessorResult]], dict[str, list[tuple[TrackContext, ProcessorResult]]]]:
    eligible: list[tuple[TrackContext, ProcessorResult]] = []
    groups: dict[str, list[tuple[TrackContext, ProcessorResult]]] = defaultdict(list)
    for track in session.tracks:
        result = track.processor_results.get(proc_id)
        if result is None or track.status != "OK":
            continue
        _clear_rebalance_keys(result)
        result.data.pop("gain_staging_off", None)
        result.data["balance_ignored"] = not preserve_balance
        result.data["group_limited"] = False
        result.data["group_governing_track"] = None
        result.data["group_governing_constraint"] = None
        if (
            result.error
            or result.classification in INACTIVE_NORMALIZATION_CLASSIFICATIONS
            or proc_id in track.processor_skip
        ):
            result.data["fader_offset"] = 0.0
            if proc_id == "bimodal_normalize":
                result.data["rms_anchor_active"] = False
            continue
        indiv = _individual_gain_db(track, proc_id, result)
        if not math.isfinite(indiv):
            result.error = "Non-finite normalization gain quarantined"
            result.gain_db = 0.0
            result.data["fader_offset"] = 0.0
            continue
        result.gain_db = indiv
        result.data["gain_db_individual"] = indiv
        if proc_id == "bimodal_normalize":
            result.data["rms_anchor_active"] = str(result.data.get("governing", "")) == "RMS"
            update_post_gain_metrics(result, track, indiv, allow_disk_reload=allow_disk_reload)
        eligible.append((track, result))
        if track.group is not None and (linked_groups is None or track.group in linked_groups):
            groups[track.group].append((track, result))
    return eligible, groups


def _resolve_apply_options(
    session: SessionContext,
    proc_id: str,
    headroom_db: float,
    anchor: str | None,
    overrides: Mapping[str, Any],
) -> _RebalanceOptions:
    ceiling = _finite_float(session.config.get("_fader_ceiling_db"), 12.0)
    raw_solver = overrides.get("solver_mode")
    eff_solver = str(
        session.config.get("_rebalance_solver_mode", "v13") if raw_solver is None else raw_solver
    ).strip().lower()
    if eff_solver not in ("v13", "legacy_p100", "legacy_v12"):
        eff_solver = "v13"
    raw_hm = overrides.get("headroom_mode")
    if raw_hm is not None:
        eff_hm = normalize_headroom_mode(raw_hm)
    elif "fader_headroom_mode" in session.config and session.config["fader_headroom_mode"]:
        eff_hm = normalize_headroom_mode(session.config["fader_headroom_mode"])
    elif eff_solver in ("legacy_p100", "legacy_v12") or _finite_float(headroom_db, 0.0) <= 0.0:
        eff_hm = HEADROOM_MODE_CUSTOM
    else:
        eff_hm = HEADROOM_MODE_AUTO_BALANCED
    raw_mode = overrides.get("rebalance_mode")
    raw_out_hr = overrides.get("outlier_headroom_db")
    raw_relax = overrides.get("allow_outlier_relax")
    raw_strict = overrides.get("strict_bus_relaxation")
    raw_post_en = overrides.get("post_headroom_enabled")
    raw_post_pk = overrides.get("post_max_peak_db")
    return _RebalanceOptions(
        proc_id=proc_id,
        ceiling=ceiling,
        headroom_mode=eff_hm,
        headroom_db=headroom_db,
        rebalance_mode=normalize_fader_rebalance_mode(
            session.config.get("fader_rebalance_mode", FADER_REBALANCE_P95)
            if raw_mode is None else raw_mode
        ),
        outlier_headroom_db=_finite_float(
            session.config.get("fader_outlier_headroom_db", 2.0)
            if raw_out_hr is None else raw_out_hr,
            2.0,
        ),
        outlier_relax_enabled=bool(
            session.config.get("fader_rebalance_outlier_relax", True)
            if raw_relax is None else raw_relax
        ),
        strict_bus_relaxation=bool(
            session.config.get("fader_strict_bus_relaxation", False)
            if raw_strict is None else raw_strict
        ),
        solver_mode=eff_solver,
        anchor=anchor,
        post_headroom_enabled=bool(
            session.config.get("fader_post_headroom_enabled", True)
            if raw_post_en is None else raw_post_en
        ),
        post_max_peak_db=max(
            -24.0,
            min(
                0.0,
                _finite_float(
                    session.config.get("fader_post_max_peak_db", -1.0)
                    if raw_post_pk is None else raw_post_pk,
                    -1.0,
                ),
            ),
        ),
    )


def apply_group_gains(
    session: SessionContext,
    *,
    linked_groups: Collection[str] | None,
    headroom_db: float,
    anchor: str | None,
    headroom_mode: str | None = None,
    rebalance_mode: str | None = None,
    outlier_headroom_db: float | None = None,
    allow_outlier_relax: bool | None = None,
    strict_bus_relaxation: bool | None = None,
    post_headroom_enabled: bool | None = None,
    post_max_peak_db: float | None = None,
    solver_mode: str | None = None,
    allow_disk_reload: bool = True,
) -> None:
    """Recompute linked group gains, DAW-aware fader placement, and named fader anchor."""
    if linked_groups is not None:
        session.config["_gain_linked_groups"] = set(linked_groups)
    gs_mode = session.effective_gain_staging_mode()
    if gs_mode == GAIN_STAGING_OFF:
        for proc in session.processors:
            _apply_off_mode_for_processor(session, proc.id, allow_disk_reload=allow_disk_reload)
        return

    preserve_balance = gs_mode == GAIN_STAGING_PRESERVE_MIX
    ovr = {
        "headroom_mode": headroom_mode,
        "rebalance_mode": rebalance_mode,
        "outlier_headroom_db": outlier_headroom_db,
        "allow_outlier_relax": allow_outlier_relax,
        "strict_bus_relaxation": strict_bus_relaxation,
        "post_headroom_enabled": post_headroom_enabled,
        "post_max_peak_db": post_max_peak_db,
        "solver_mode": solver_mode,
    }
    for proc in session.processors:
        eligible, groups = _collect_eligible_for_processor(
            session, proc.id, linked_groups=linked_groups,
            preserve_balance=preserve_balance, allow_disk_reload=allow_disk_reload,
        )
        _apply_linked_group_gains(proc.id, groups, allow_disk_reload=allow_disk_reload)
        opts = _resolve_apply_options(session, proc.id, headroom_db, anchor, ovr)
        if preserve_balance:
            summary = _rebalance_and_anchor(eligible, linked_groups, session, opts)
        else:
            for _, result in eligible:
                result.data["fader_offset"] = 0.0
            summary = GainStagingSummary(
                fader_rebalance_shift=0.0, anchor_offset=0.0, balance_preserved=False,
                gain_staging_enabled=True, headroom_mode=opts.headroom_mode,
                rebalance_mode=opts.rebalance_mode, outlier_relax_enabled=opts.outlier_relax_enabled,
                strict_bus_relaxation=opts.strict_bus_relaxation, solver_mode=opts.solver_mode,
                outlier_headroom_db=max(0.0, opts.outlier_headroom_db),
                fader_ceiling_db=max(0.0, opts.ceiling),
                headroom_db=max(0.0, _finite_float(headroom_db, 0.0)),
                post_headroom_enabled=opts.post_headroom_enabled,
                post_max_peak_db=round(float(opts.post_max_peak_db), 2),
            )
        session.gain_staging[proc.id] = summary
        session.config[f"_fader_rebalance_{proc.id}"] = summary.fader_rebalance_shift
        session.config[f"_anchor_offset_{proc.id}"] = summary.anchor_offset


@dataclass(frozen=True, slots=True)
class RoutedChannelEnvelope:
    """Worst-case pre-gain linear-summed envelope on one output target channel."""

    peak_db: float | None
    true_peak_db: float | None
    rms_db: float | None
    true_peak_missing: bool


def entry_needs_routed_envelope(entry: Any) -> bool:
    """Return True when *entry* combines sources, sums routes into one channel, or scales gain != 1.0."""
    sources = getattr(entry, "sources", None) or ()
    if len({getattr(s, "input_filename", "") for s in sources}) > 1:
        return True
    seen_targets: set[int] = set()
    for s in sources:
        for r in (getattr(s, "routes", None) or ()):
            if abs(float(r.gain) - 1.0) > 1e-9:
                return True
            tgt = int(r.target_channel)
            if tgt in seen_targets:
                return True
            seen_targets.add(tgt)
    return False


def compute_routed_channel_envelopes(
    entry: Any,
    src_by_name: Mapping[str, TrackContext],
) -> list[RoutedChannelEnvelope]:
    """Compute conservative worst-case linear-summed envelopes per output target channel."""
    per_target: dict[int, dict[tuple[str, int], float]] = defaultdict(lambda: defaultdict(float))
    for s in (getattr(entry, "sources", None) or ()):
        fn = str(getattr(s, "input_filename", ""))
        for r in (getattr(s, "routes", None) or ()):
            per_target[int(r.target_channel)][(fn, int(r.source_channel))] += float(r.gain)

    envelopes: list[RoutedChannelEnvelope] = []
    for _tgt_ch, contributors in sorted(per_target.items()):
        pk_lin = tp_lin = rms_lin = 0.0
        has_pk = has_rms = tp_missing = False
        for (fn, _src_ch), signed_gain in contributors.items():
            net_lin = abs(signed_gain)
            if net_lin <= 0.0:
                continue
            s_trk = src_by_name.get(fn)
            if s_trk is None:
                continue
            s_pr = s_trk.processor_results.get("bimodal_normalize")
            if s_pr is None or s_pr.classification in ("Silent", "Error", "Unknown"):
                continue
            det_pk = _finite_or_none(s_pr.data.get("detected_peak_db"))
            src_tp = _finite_or_none(s_pr.data.get("source_true_peak_db"))
            det_rms = _finite_or_none(s_pr.data.get("detected_rms_db"))
            if det_pk is not None:
                has_pk = True
                pk_lin += net_lin * (10.0 ** (det_pk / 20.0))
                if src_tp is not None:
                    tp_lin += net_lin * (10.0 ** (src_tp / 20.0))
                else:
                    tp_missing = True
            elif src_tp is not None:
                tp_lin += net_lin * (10.0 ** (src_tp / 20.0))
            if det_rms is not None:
                has_rms = True
                rms_lin += net_lin * (10.0 ** (det_rms / 20.0))
        if has_pk or has_rms or tp_lin > 0.0:
            envelopes.append(RoutedChannelEnvelope(
                peak_db=(20.0 * math.log10(pk_lin)) if (has_pk and pk_lin > 0.0) else None,
                true_peak_db=(20.0 * math.log10(tp_lin)) if tp_lin > 0.0 else None,
                rms_db=(20.0 * math.log10(rms_lin)) if (has_rms and rms_lin > 0.0) else None,
                true_peak_missing=tp_missing,
            ))
    return envelopes


def _sync_single_output_processor_results(src: TrackContext, ot: TrackContext) -> None:
    ot.group = src.group
    ot.rms_anchor_override = src.rms_anchor_override
    ot.rebalance_outlier_override = src.rebalance_outlier_override
    ot.classification_override = src.classification_override
    ot.processor_skip = set(src.processor_skip)
    ot.manual_gain_db = src.manual_gain_db
    for pid, spr in src.processor_results.items():
        opr = ot.processor_results.get(pid)
        if opr is None:
            ot.processor_results[pid] = deepcopy(spr)
            continue
        out_peak = opr.data.get("out_peak")
        opr.gain_db = spr.gain_db
        opr.classification = spr.classification
        opr.method = spr.method
        opr.error = spr.error
        opr.measurement_key = spr.measurement_key
        opr.data.clear()
        opr.data.update(spr.data)
        if out_peak is not None and "out_peak" not in opr.data:
            opr.data["out_peak"] = out_peak


def _aggregate_routed_output_envelope(
    ot: TrackContext,
    src_tracks: list[TrackContext],
    active_norm: list[tuple[TrackContext, ProcessorResult]],
    entry: Any,
    *,
    preserve: bool,
) -> None:
    """Aggregate worst-case per-target-channel peak, true-peak warning, and outlier flags."""
    opr = ot.processor_results.get("bimodal_normalize")
    if opr is None:
        return
    if preserve and active_norm:
        if any("rebalance_outlier" in p.data for _, p in active_norm):
            opr.data["rebalance_outlier"] = any(bool(p.data.get("rebalance_outlier", False)) for _, p in active_norm)
        if any("rebalance_auto_outlier" in p.data for _, p in active_norm):
            opr.data["rebalance_auto_outlier"] = any(
                bool(p.data.get("rebalance_auto_outlier", False)) for _, p in active_norm
            )

    gain_db = float(opr.gain_db)
    if not math.isfinite(gain_db):
        return
    src_by_name = {t.filename: t for t in src_tracks}
    if entry is not None:
        envelopes = compute_routed_channel_envelopes(entry, src_by_name)
    else:
        envelopes = [
            RoutedChannelEnvelope(
                peak_db=_finite_or_none(p.data.get("detected_peak_db")),
                true_peak_db=_finite_or_none(p.data.get("source_true_peak_db")),
                rms_db=_finite_or_none(p.data.get("detected_rms_db")),
                true_peak_missing=(
                    _finite_or_none(p.data.get("detected_peak_db")) is not None
                    and _finite_or_none(p.data.get("source_true_peak_db")) is None
                ),
            )
            for t in src_tracks
            for p in (t.processor_results.get("bimodal_normalize"),)
            if p is not None and p.classification not in ("Silent", "Error", "Unknown")
        ]

    det_pks = [e.peak_db for e in envelopes if e.peak_db is not None]
    if not det_pks:
        return
    worst_pk = max(det_pks)
    post_pk = worst_pk + gain_db
    tp_vals = [e.true_peak_db for e in envelopes if e.true_peak_db is not None]
    any_unverified_tp = any(
        e.true_peak_missing and e.peak_db is not None and (e.peak_db + gain_db) > TRUE_PEAK_CHECK_THRESHOLD_DB
        for e in envelopes
    )
    verified_tp = max(tp_vals) if tp_vals else None
    warn_post_tp = (
        (verified_tp + gain_db)
        if (verified_tp is not None and (post_pk > TRUE_PEAK_CHECK_THRESHOLD_DB or (verified_tp + gain_db) > -1.0))
        else None
    )
    complete_tp_vals = [e.true_peak_db for e in envelopes if e.true_peak_db is not None and not e.true_peak_missing]
    complete_tp = max(complete_tp_vals) if complete_tp_vals else None
    reported_src_tp = None if (any_unverified_tp or complete_tp is None or complete_tp < worst_pk - 1e-6) else complete_tp
    reported_post_tp = (
        (reported_src_tp + gain_db)
        if (reported_src_tp is not None and (post_pk > TRUE_PEAK_CHECK_THRESHOLD_DB or (reported_src_tp + gain_db) > -1.0))
        else None
    )
    det_rms_vals = [e.rms_db for e in envelopes if e.rms_db is not None]
    if det_rms_vals:
        worst_rms = max(det_rms_vals)
        opr.data["detected_rms_db"] = worst_rms
        opr.data["post_rms_db"] = worst_rms + gain_db
    opr.data["detected_peak_db"] = worst_pk
    opr.data["post_peak_db"] = post_pk
    opr.data["source_true_peak_db"] = reported_src_tp
    opr.data["post_true_peak_db"] = reported_post_tp
    opr.data["true_peak_unverified"] = any_unverified_tp
    opr.data["peak_warning_level"] = compute_peak_warning_level(post_pk, warn_post_tp)


def _select_multi_source_rep(
    src_tracks: list[TrackContext],
    active_pairs: list[tuple[TrackContext, ProcessorResult]],
    *,
    is_baked: bool,
    sources_consistent: bool,
) -> tuple[TrackContext | None, list[tuple[TrackContext, ProcessorResult]]]:
    """Select the governing source track for a multi-source output track."""
    active_norm = [
        (t, p) for t, p in active_pairs
        if p.classification not in INACTIVE_NORMALIZATION_CLASSIFICATIONS
        and "bimodal_normalize" not in t.processor_skip
        and not p.error
    ]
    if is_baked:
        if not sources_consistent:
            return None, active_norm
        rep = (
            min(active_pairs, key=lambda p: (float(p[1].gain_db), p[0].filename))[0]
            if active_pairs
            else (src_tracks[0] if src_tracks else None)
        )
        return rep, active_norm
    if active_norm:
        rep = min(
            active_norm,
            key=lambda p: (
                float(p[1].gain_db),
                not bool(p[1].data.get("rebalance_outlier", False)),
                p[0].filename,
            ),
        )[0]
        return rep, active_norm
    if active_pairs:
        return active_pairs[0][0], active_norm
    return (src_tracks[0] if src_tracks else None), active_norm


def _sync_multi_source_output_track(
    session: SessionContext,
    ot: TrackContext,
    src_tracks: list[TrackContext],
    *,
    preserve: bool,
    entry: Any = None,
) -> bool:
    """Sync multi-source output track metadata/fader and return True on conflict or legacy baked drift."""
    is_baked = is_legacy_baked_prepared_track(session, ot)
    ot_pr = ot.processor_results.get("bimodal_normalize")
    old_gain = float(ot_pr.gain_db) if ot_pr is not None and math.isfinite(float(ot_pr.gain_db)) else None

    active_pairs: list[tuple[TrackContext, ProcessorResult]] = []
    gains: list[float] = []
    faders: list[float] = []
    for s_trk in src_tracks:
        s_pr = s_trk.processor_results.get("bimodal_normalize")
        if s_pr is None or s_pr.classification in ("Silent", "Error", "Unknown"):
            continue
        active_pairs.append((s_trk, s_pr))
        if s_pr.classification in INACTIVE_NORMALIZATION_CLASSIFICATIONS or "bimodal_normalize" in s_trk.processor_skip:
            gains.append(0.0)
            faders.append(0.0)
        else:
            gains.append(float(s_pr.gain_db) + 0.0)
            faders.append((float(s_pr.data.get("fader_offset", -s_pr.gain_db)) + 0.0) if preserve else 0.0)

    gains_diverge = len(gains) >= 2 and (max(gains) - min(gains)) > 0.05
    faders_diverge = len(faders) >= 2 and (max(faders) - min(faders)) > 0.05
    sources_consistent = not gains_diverge and not faders_diverge
    override_pairs = [
        (t, t.processor_results["bimodal_normalize"])
        for t in src_tracks
        if "bimodal_normalize" in t.processor_results
    ]
    unified_override = _resolve_unit_override(override_pairs) if override_pairs else None
    rep, active_norm = _select_multi_source_rep(
        src_tracks, active_pairs, is_baked=is_baked, sources_consistent=sources_consistent,
    )
    if rep is not None and rep is not ot:
        _sync_single_output_processor_results(rep, ot)
    elif rep is None:
        ot.group = src_tracks[0].group if src_tracks else None
    if not is_baked:
        _aggregate_routed_output_envelope(ot, src_tracks, active_norm, entry, preserve=preserve)
    ot.rebalance_outlier_override = unified_override

    new_pr = ot.processor_results.get("bimodal_normalize")
    new_gain = float(new_pr.gain_db) if new_pr is not None and math.isfinite(float(new_pr.gain_db)) else None
    baked_changed = (
        is_baked
        and old_gain is not None
        and new_gain is not None
        and abs(new_gain - old_gain) > 0.05
    )
    fader_conflict = False
    if ot.prepared_fader_db is not None:
        if not preserve or not track_has_baked_gain(ot):
            ot.prepared_fader_db = 0.0
        elif faders_diverge:
            fader_conflict = True
        else:
            ot.prepared_fader_db = faders[0] if faders else 0.0
    return fader_conflict or baked_changed


def sync_output_track_gain_state(session: SessionContext) -> bool:
    """Propagate updated gain/fader state from ``session.tracks`` to ``output_tracks`` and ``prepared_fader_db``.

    Returns True when a multi-source output has diverging active source gains/faders
    or when a legacy gain-baked prepared output requires re-preparation.
    """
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

    topo_entries = {e.output_filename: e for e in (getattr(session.topology, "entries", None) or ())}
    stale_or_conflict = False
    for ot in session.output_tracks:
        entry = topo_entries.get(ot.filename)
        src_files = (
            list(dict.fromkeys(s.input_filename for s in getattr(entry, "sources", ())))
            if entry is not None else []
        )
        if len(src_files) > 1:
            live_sources = [by_name[n] for n in src_files if n in by_name]
            if _sync_multi_source_output_track(session, ot, live_sources, preserve=preserve, entry=entry):
                stale_or_conflict = True
            continue

        src = (by_name.get(src_files[0]) if len(src_files) == 1 else None) or by_name.get(ot.filename)
        ot_pr = ot.processor_results.get("bimodal_normalize")
        old_gain = float(ot_pr.gain_db) if ot_pr is not None and math.isfinite(float(ot_pr.gain_db)) else None
        if src is not None and src is not ot:
            _sync_single_output_processor_results(src, ot)
        is_baked = is_legacy_baked_prepared_track(session, ot)
        if not is_baked and src is not None and entry is not None and entry_needs_routed_envelope(entry):
            _aggregate_routed_output_envelope(ot, [src], [], entry, preserve=preserve)
        new_pr = ot.processor_results.get("bimodal_normalize")
        new_gain = float(new_pr.gain_db) if new_pr is not None and math.isfinite(float(new_pr.gain_db)) else None
        if (
            is_baked
            and old_gain is not None
            and new_gain is not None
            and abs(new_gain - old_gain) > 0.05
        ):
            stale_or_conflict = True
        if ot.prepared_fader_db is None:
            continue
        if not preserve or not track_has_baked_gain(ot):
            ot.prepared_fader_db = 0.0
            continue
        ref = src or ot
        ref_pr = ref.processor_results.get("bimodal_normalize")
        ot.prepared_fader_db = float(ref_pr.data.get("fader_offset", 0.0)) + 0.0 if ref_pr is not None else 0.0
    return stale_or_conflict
