"""Single-pass block-streamed v13 dry-reference baseline, mixed-bus attribution, and verification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from typing import Any

from ..config import FADER_REBALANCE_P95
from .cache import get_cached_v13_baseline, store_cached_v13_baseline
from ..fader_taper import (
    BALANCE_SPREAD_LIMIT_DB,
    DRY_OUTPUT_PEAK_CAP_DB,
    DRY_OUTPUT_TRUE_PEAK_CAP_DBTP,
    HEADROOM_MODE_AUTO_BALANCED,
    RELAX_PROTECTED_PEAK_CAP_DB,
    RELAX_PROTECTED_PEAK_REL_DB,
    RELAX_PROTECTED_RMS_REL_DB,
    RELAX_UNRESTRICTED_PEAK_CAP_DB,
    RELAX_UNRESTRICTED_PEAK_REL_DB,
    RELAX_UNRESTRICTED_RMS_REL_DB,
    normalize_headroom_mode,
)
from .dag_placement import (
    BaselineNodeMetrics,
    DagPlacementConfig,
    DagPlacementOutcome,
    StemPrintTapTuple,
    evaluate_all_stem_prints,
    leaf_ancestors_map,
    rank_leaf_outliers,
    solve_dag_fader_placement,
)
from .dry_null import DryNullLimits, StrictPhaseGroupSpec
from .math import (
    clamp_baked_gain,
    clamp_clip_gain,
    clamp_leaf_trim_gain,
    compute_unconstrained_bus_gain,
    db_to_lin,
    normalize_track_buffer,
    pan_gains,
    resample_if_needed,
    round_opt,
    stereo_pan_matrix,
)
from .models import (
    MIN_SIGNAL_DB,
    MIN_SIGNAL_LIN,
    STREAM_METER_VERSION,
    HostGainLimits,
    LeafAudioInput,
    MixerTrack,
    SignalFlowEdge,
    SignalFlowNode,
    TrimPolicyConfig,
)
from .streaming import (
    BlockStreamSource,
    StreamedNodeMeasurement,
    StreamingAnalysisBudget,
    StreamingDagAnalyzer,
    StreamingDiagnostics,
    is_pan_output_silent,
)
from .trim_policy import has_active_non_trim_inserts

_SAFETY_EPS_DB = 1e-9


@dataclass(frozen=True, slots=True)
class V13RunnerInput:
    """Bundled inputs for running single-pass block-streamed v13 signal-flow placement."""

    order: list[str]
    edges: list[SignalFlowEdge]
    audio_tracks: Mapping[str, MixerTrack]
    nodes: dict[str, SignalFlowNode]
    leaf_map: Mapping[str, LeafAudioInput]
    gains_map: Mapping[str, tuple[float, ...]]
    leaf_metadata: Mapping[str, Mapping[str, Any]]
    session_sr: int
    pan_law_db: float
    pan_law_comp: bool
    limits: HostGainLimits
    trim_policy: TrimPolicyConfig
    terminal_nodes: set[str]
    post_terminal_nodes: set[str]
    has_trim_capability: bool
    placement_cfg: DagPlacementConfig
    cfg: Mapping[str, Any]
    leaf_loader: Callable[[str], LeafAudioInput | None] | None = None
    leaf_filepaths: Mapping[str, str] = field(default_factory=dict)
    leaf_file_signatures: Mapping[str, tuple[str, int, int] | None] | None = None
    dry_null_specs: tuple[StrictPhaseGroupSpec, ...] = ()
    streaming_budget: StreamingAnalysisBudget | None = None
    include_sends: bool = False
    progress_cb: Callable[[int, int, str], None] | None = None
    cancel_cb: Callable[[], bool] | None = None


@dataclass
class V13RunnerResult:
    """Outputs of a single-pass v13 solve including post-rounding verification and streaming telemetry."""

    outcome: DagPlacementOutcome
    had_missing_leaf: bool = False
    resummed_nodes: list[str] = field(default_factory=list)
    streaming_diagnostics: StreamingDiagnostics | None = None


def _safe_float(val: Any, default: float = 0.0) -> float:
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


def _resolve_leaf_reference_gains(
    gains: tuple[float, ...],
    meta: Mapping[str, Any],
    limits: HostGainLimits,
) -> tuple[bool, bool, float, float, float, float, float]:
    clip_g = _safe_float(gains[0], 0.0) if len(gains) >= 1 else 0.0
    fdr_g = _safe_float(gains[1], 0.0) if len(gains) >= 2 else 0.0
    baked = clamp_baked_gain(_safe_float(gains[2], 0.0) if len(gains) >= 3 else 0.0)
    trim_g = _safe_float(gains[3], 0.0) if len(gains) >= 4 else 0.0
    baked_locked = abs(baked) > 1e-9
    uses_trim = bool(meta.get("uses_trim", abs(trim_g) > 1e-9 and abs(clip_g) <= 1e-9))
    in_pre = clamp_leaf_trim_gain(trim_g, limits) if uses_trim else clamp_clip_gain(clip_g, limits)
    has_meta_intrinsic = bool(meta.get("has_intrinsic", "intrinsic_gain_db" in meta))
    if baked_locked:
        return baked_locked, uses_trim, 0.0, 0.0, -baked, 0.0, fdr_g
    if bool(meta.get("is_skipped", False)) or bool(meta.get("is_noise_floor", False)):
        return baked_locked, uses_trim, 0.0, 0.0, 0.0, 0.0, 0.0
    if has_meta_intrinsic and _finite_or_none(meta.get("intrinsic_gain_db")) is not None:
        return baked_locked, uses_trim, 0.0, float(meta["intrinsic_gain_db"]), 0.0, in_pre, fdr_g
    return baked_locked, uses_trim, in_pre, in_pre, fdr_g, in_pre, fdr_g


def _open_leaf_stream_sources(
    inp: V13RunnerInput,
    sources: dict[str, BlockStreamSource],
) -> tuple[dict[str, tuple[float, ...]], bool]:
    leaf_gains: dict[str, tuple[float, ...]] = {}
    had_missing = False
    for nm in inp.order:
        lk = nm.lower()
        trk = inp.audio_tracks[nm]
        is_leaf = trk.track_type in ("Audio", "Instrument") and (
            lk in inp.leaf_map or lk in inp.leaf_filepaths or (inp.leaf_loader is not None and lk in inp.gains_map)
        )
        if not is_leaf:
            continue
        fp = inp.leaf_filepaths.get(lk) or inp.leaf_filepaths.get(nm)
        leaf = inp.leaf_map.get(lk)
        if leaf is None and fp and os.path.isfile(fp):
            try:
                sources[nm] = BlockStreamSource.from_file(fp, target_sr=inp.session_sr)
                leaf_gains[nm] = inp.gains_map.get(lk, (0.0, 0.0, 0.0, 0.0))
                continue
            except Exception:
                pass
        if leaf is None and inp.leaf_loader is not None:
            leaf = inp.leaf_loader(nm)
        if leaf is None:
            had_missing = True
            continue
        leaf_gains[nm] = (leaf.clip_gain_db, leaf.fader_db, leaf.baked_gain_db, leaf.trim_gain_db)
        if leaf.filepath and os.path.isfile(leaf.filepath) and (leaf.samples is None or leaf.samples.size == 0):
            sources[nm] = BlockStreamSource.from_file(leaf.filepath, target_sr=inp.session_sr)
            continue
        norm = normalize_track_buffer(leaf.samples, trk.format == "Mono")
        if norm is None:
            sources[nm] = BlockStreamSource.from_array(leaf.samples, inp.session_sr)
            continue
        buf = resample_if_needed(norm, leaf.samplerate, inp.session_sr)
        sources[nm] = BlockStreamSource.from_array(buf, inp.session_sr)
    return leaf_gains, had_missing


def _build_node_ref_gains(
    inp: V13RunnerInput,
    leaf_gains: Mapping[str, tuple[float, ...]],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[bool, bool, float, float, float, float, float]]]:
    node_ref: dict[str, tuple[float, float]] = {}
    leaf_resolved: dict[str, tuple[bool, bool, float, float, float, float, float]] = {}
    for nm in inp.order:
        trk = inp.audio_tracks[nm]
        node = inp.nodes[nm]
        lk = nm.lower()
        if trk.track_type in ("Audio", "Instrument"):
            meta = inp.leaf_metadata.get(lk) or inp.leaf_metadata.get(nm) or {}
            gains = leaf_gains.get(nm) or inp.gains_map.get(lk) or (0.0, 0.0, 0.0, 0.0)
            res = _resolve_leaf_reference_gains(gains, meta, inp.limits)
            leaf_resolved[nm] = res
            node_ref[nm] = (res[2], res[4])
        else:
            ref_pre = node.template_trim_db if node.slot_a_trim_active else 0.0
            ref_fdr = _safe_float(trk.volume_db, 0.0)
            node_ref[nm] = (ref_pre, ref_fdr)
    return node_ref, leaf_resolved


def _baseline_leaf_metric(
    nm: str,
    inp: V13RunnerInput,
    meas: StreamedNodeMeasurement,
    ref_pair: tuple[float, float],
    resolved: tuple[bool, bool, float, float, float, float, float],
    silence_thr: float,
) -> BaselineNodeMetrics:
    trk, node = inp.audio_tracks[nm], inp.nodes[nm]
    ref_pre, ref_fdr = ref_pair
    is_act = not (node.is_muted or node.is_inactive or node.is_parallel_parked)
    pk, rms = meas.rms.peak_db, meas.rms.rms_anchor_db
    meta = inp.leaf_metadata.get(nm.lower()) or inp.leaf_metadata.get(nm) or {}
    baked_locked, uses_trim, _, intrinsic, _, locked_pre, locked_fdr = resolved
    is_skip = bool(meta.get("is_skipped", False))
    is_nf = bool(meta.get("is_noise_floor", False)) or (
        not bool(meta.get("has_intrinsic", False)) and pk is not None and pk <= silence_thr
    )
    is_aud = is_act and pk is not None and pk > MIN_SIGNAL_DB and meas.rms.classification != "Silent"
    cached_tp = _finite_or_none(meta.get("source_true_peak_db"))
    tp_db = cached_tp if cached_tp is not None else (meas.true_peak.peak_db if (meas.true_peak and meas.true_peak.verified) else None)
    tp_ver = (cached_tp is not None) or bool(meas.true_peak and meas.true_peak.verified)
    pan_silent = is_pan_output_silent(
        trk, meas.rms.channel_peaks, inp.pan_law_db, inp.pan_law_comp, 1.0,
    )
    out_shift = ref_pre + ref_fdr + node.vca_offset_db
    out_lin = db_to_lin(out_shift, inp.limits) if is_aud else 0.0
    out_live = is_aud and (not pan_silent) and out_lin > 0.0
    return BaselineNodeMetrics(
        node_name=nm, is_leaf=True, is_active=is_act, is_audible=is_aud,
        is_pan_silent=pan_silent, is_skipped=is_skip, is_noise_floor=is_nf,
        ref_pre_gain_db=ref_pre, ref_fader_db=ref_fdr,
        in_peak_db=pk, in_rms_db=rms, in_true_peak_db=tp_db,
        out_peak_db=(pk + out_shift) if (out_live and pk is not None) else None,
        out_rms_db=(rms + out_shift) if (out_live and rms is not None) else None,
        out_true_peak_db=(tp_db + out_shift) if (out_live and tp_ver and tp_db is not None) else None,
        tp_verified=tp_ver, intrinsic_gain_db=intrinsic,
        governing=meas.rms.governing, classification=meas.rms.classification,
        leaf_group_id=str(meta["group_id"]) if meta.get("group_id") else None,
        manual_gain_locked=bool(meta.get("manual_gain_locked", False)),
        rms_mode_locked=bool(meta.get("rms_mode_locked", False)),
        baked_locked=baked_locked, leaf_uses_trim=uses_trim,
        leaf_override=meta.get("outlier_override") if isinstance(meta.get("outlier_override"), bool) else None,
        vca_offset_db=node.vca_offset_db,
        locked_pre_gain_db=locked_pre if inp.placement_cfg.lock_leaves else None,
        locked_fader_db=locked_fdr if inp.placement_cfg.lock_leaves else None,
    )


def _baseline_bus_metric(
    nm: str,
    inp: V13RunnerInput,
    meas: StreamedNodeMeasurement,
    ref_pair: tuple[float, float],
) -> BaselineNodeMetrics:
    trk, node = inp.audio_tracks[nm], inp.nodes[nm]
    ref_pre, ref_fdr = ref_pair
    is_act = not (node.is_muted or node.is_inactive or node.is_parallel_parked)
    pk, rms = meas.rms.peak_db, meas.rms.rms_anchor_db
    node.upstream_tracks = list(meas.upstream_sources)
    is_cancel = is_act and meas.is_cancellation_silent
    is_aud = is_act and (not is_cancel) and pk is not None and pk > MIN_SIGNAL_DB and meas.rms.classification != "Silent"
    intrinsic = (
        ref_pre if (is_cancel or not is_aud or pk is None)
        else compute_unconstrained_bus_gain(pk, rms, inp.placement_cfg.target_peak_db, inp.placement_cfg.target_rms_db, max_gain_db=inp.placement_cfg.max_gain_db)
    )
    tp_db = meas.true_peak.peak_db if (meas.true_peak and meas.true_peak.verified) else None
    tp_ver = bool(meas.true_peak and meas.true_peak.verified)
    pan_silent = is_pan_output_silent(
        trk, meas.rms.channel_peaks, inp.pan_law_db, inp.pan_law_comp, 1.0,
    )
    out_shift = ref_pre + ref_fdr + node.vca_offset_db
    out_lin = db_to_lin(out_shift, inp.limits) if is_aud else 0.0
    out_live = is_aud and (not pan_silent) and out_lin > 0.0
    return BaselineNodeMetrics(
        node_name=nm, is_leaf=False, is_active=is_act, is_audible=is_aud,
        is_cancellation_silent=is_cancel, is_pan_silent=pan_silent, ref_pre_gain_db=ref_pre, ref_fader_db=ref_fdr,
        in_peak_db=pk, in_rms_db=rms, in_true_peak_db=tp_db,
        out_peak_db=(pk + out_shift) if (out_live and pk is not None) else None,
        out_rms_db=(rms + out_shift) if (out_live and rms is not None) else None,
        out_true_peak_db=(tp_db + out_shift) if (out_live and tp_ver and tp_db is not None) else None,
        tp_verified=tp_ver, intrinsic_gain_db=intrinsic,
        governing=meas.rms.governing, classification=("Silent" if is_cancel else meas.rms.classification),
        vca_offset_db=node.vca_offset_db,
    )


def _build_baseline_from_stream(
    inp: V13RunnerInput,
    stream_meas: Mapping[str, StreamedNodeMeasurement],
    node_ref: Mapping[str, tuple[float, float]],
    leaf_resolved: Mapping[str, tuple[bool, bool, float, float, float, float, float]],
    sources: Mapping[str, BlockStreamSource],
) -> dict[str, BaselineNodeMetrics]:
    silence_thr = _safe_float(inp.cfg.get("silence_threshold"), -70.0)
    baseline: dict[str, BaselineNodeMetrics] = {}
    for nm in inp.order:
        trk, node, meas = inp.audio_tracks[nm], inp.nodes[nm], stream_meas[nm]
        is_leaf = trk.track_type in ("Audio", "Instrument")
        ref_pre, ref_fdr = node_ref[nm]
        if meas.rms.has_non_finite:
            node.classification = "Error"
            node.non_finite_error = meas.rms.error or "Non-finite samples in signal-flow buffer"
            baseline[nm] = BaselineNodeMetrics(nm, is_leaf, False, False, ref_pre_gain_db=ref_pre, ref_fader_db=ref_fdr)
        elif is_leaf and nm not in sources:
            baseline[nm] = BaselineNodeMetrics(nm, True, False, False)
        elif is_leaf:
            baseline[nm] = _baseline_leaf_metric(nm, inp, meas, (ref_pre, ref_fdr), leaf_resolved[nm], silence_thr)
        else:
            baseline[nm] = _baseline_bus_metric(nm, inp, meas, (ref_pre, ref_fdr))
    return baseline


def _realized_gains_map(
    inp: V13RunnerInput,
    baseline: Mapping[str, BaselineNodeMetrics],
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for nm in inp.order:
        nd = inp.nodes[nm]
        bm = baseline[nm]
        if bm.is_leaf:
            pre = nd.leaf_trim_db if bm.leaf_uses_trim else nd.clip_gain_db
            out[nm] = (pre, nd.recommended_fader_db)
        else:
            strat = nd.staging_strategy
            pre = (
                nd.recommended_trim_db
                if (nd.staged and strat in ("trim_and_fader", "trim_only"))
                else bm.ref_pre_gain_db
            )
            fdr = (
                nd.recommended_fader_db
                if ((nd.staged and strat in ("trim_and_fader", "fader_only")) or nd.is_overridden)
                else bm.ref_fader_db
            )
            out[nm] = (pre, fdr)
    return out


def _bus_insert_caps(node: SignalFlowNode, cfg: DagPlacementConfig) -> tuple[float, float]:
    pol = node.relaxation_policy or "ordinary"
    if pol == "unrestricted":
        return min(RELAX_UNRESTRICTED_PEAK_CAP_DB, cfg.target_peak_db + RELAX_UNRESTRICTED_PEAK_REL_DB), cfg.target_rms_db + RELAX_UNRESTRICTED_RMS_REL_DB
    if pol == "protected":
        return min(RELAX_PROTECTED_PEAK_CAP_DB, cfg.target_peak_db + RELAX_PROTECTED_PEAK_REL_DB), cfg.target_rms_db + RELAX_PROTECTED_RMS_REL_DB
    return cfg.target_peak_db, cfg.target_rms_db


def _bus_needs_insert_protection(nm: str, inp: V13RunnerInput) -> bool:
    trk = inp.audio_tracks.get(nm)
    if trk is None:
        return False
    return bool(
        trk.slot_a_trim is not None
        or has_active_non_trim_inserts(trk, inp.trim_policy)
    )


def _check_resummed_bus_limits(
    nm: str,
    bm: BaselineNodeMetrics,
    node: SignalFlowNode,
    levels: tuple[float, float | None, float, float | None, float | None],
    is_sink: bool,
    inp: V13RunnerInput,
    outcome: DagPlacementOutcome,
) -> None:
    ins_pk, ins_rms, out_pk, pre_tp, post_tp = levels
    if is_sink:
        if outcome.dry_output_peak_db is None or out_pk > outcome.dry_output_peak_db:
            outcome.dry_output_peak_db = round(out_pk, 2)
        if post_tp is not None and (outcome.dry_output_true_peak_db is None or post_tp > outcome.dry_output_true_peak_db):
            outcome.dry_output_true_peak_db = round(post_tp, 2)
        if out_pk > DRY_OUTPUT_PEAK_CAP_DB + _SAFETY_EPS_DB or (post_tp is not None and post_tp > DRY_OUTPUT_TRUE_PEAK_CAP_DBTP + _SAFETY_EPS_DB):
            outcome.dry_output_verified = False
            outcome.feasible = False
            outcome.conflict_diagnostics.append(
                f"Post-rounding re-sum on {nm} reached {out_pk:+.2f} dBFS (exceeds dry output limit)"
            )
    check_insert = (
        bm.is_active
        and not node.is_overridden
        and (node.staged or (bm.is_cancellation_silent and _bus_needs_insert_protection(nm, inp)))
    )
    if check_insert:
        pk_cap, rms_cap = _bus_insert_caps(node, inp.placement_cfg)
        if ins_pk > pk_cap + 0.05 + _SAFETY_EPS_DB:
            outcome.feasible = False
            outcome.conflict_diagnostics.append(
                f"Post-rounding re-sum on {nm} post-trim peak {ins_pk:+.2f} dBFS exceeds insert cap {pk_cap:+.2f} dBFS"
            )
        if ins_rms is not None and ins_rms > rms_cap + 0.05 + _SAFETY_EPS_DB:
            outcome.feasible = False
            outcome.conflict_diagnostics.append(
                f"Post-rounding re-sum on {nm} post-trim RMS {ins_rms:+.2f} dBFS exceeds insert cap {rms_cap:+.2f} dBFS"
            )
        if pre_tp is not None and pre_tp > DRY_OUTPUT_TRUE_PEAK_CAP_DBTP + _SAFETY_EPS_DB:
            outcome.feasible = False
            outcome.conflict_diagnostics.append(
                f"Post-rounding re-sum on {nm} post-trim True Peak {pre_tp:+.2f} dBTP exceeds {DRY_OUTPUT_TRUE_PEAK_CAP_DBTP:+.1f} dBTP"
            )


def _physical_nonuniform_nodes(
    inp: V13RunnerInput,
    outcome: DagPlacementOutcome,
    main_in: Mapping[str, list[str]],
    baseline: Mapping[str, BaselineNodeMetrics],
    realized: Mapping[str, tuple[float, float]],
) -> set[str]:
    dirty = {
        nm for nm, iv in outcome.path_report.node_in_intervals.items()
        if (iv[1] - iv[0]) > 1e-9
    }
    held_set = set(outcome.held_audible_leaves)
    if not held_set:
        return dirty
    phys_out: dict[str, tuple[float, float]] = {}
    for nm in inp.order:
        bm = baseline[nm]
        if nm in held_set:
            phys_out[nm] = (0.0, 0.0)
            continue
        if bm.is_leaf:
            iv = outcome.path_report.node_out_intervals.get(nm)
            if iv is not None:
                phys_out[nm] = iv
            continue
        preds = [p for p in main_in.get(nm, ()) if p in phys_out]
        if not preds:
            continue
        lo_in = min(phys_out[p][0] for p in preds)
        hi_in = max(phys_out[p][1] for p in preds)
        if (hi_in - lo_in) > 1e-9:
            dirty.add(nm)
        r_pre, r_fdr = realized[nm]
        loc = (r_pre - bm.ref_pre_gain_db) + (r_fdr - bm.ref_fader_db)
        phys_out[nm] = (lo_in + loc, hi_in + loc)
    return dirty


def _is_physical_sink(
    nm: str,
    bm: BaselineNodeMetrics,
    trk: MixerTrack,
    main_out: Mapping[str, list[str]],
) -> bool:
    return (not main_out.get(nm)) and bm.is_active and (trk.track_type == "Master" or bool(trk.output_bus))


def _quarantine_resum_non_finite(
    nm: str,
    node: SignalFlowNode,
    outcome: DagPlacementOutcome,
    message: str,
) -> None:
    node.classification = "Error"
    node.non_finite_error = message
    node.pre_insert_peak_db = node.pre_insert_rms_db = None
    node.pre_fader_peak_db = node.pre_fader_rms_db = None
    node.post_fader_peak_db = node.post_fader_rms_db = None
    node.pre_fader_true_peak_db = node.post_fader_true_peak_db = node.true_peak_db = None
    node.true_peak_verified = False
    outcome.unrounded_node_peaks.pop(nm, None)
    outcome.dry_output_verified = False
    outcome.feasible = False
    if message not in outcome.conflict_diagnostics:
        outcome.conflict_diagnostics.append(message)


def _refresh_sink_dry_output_peaks(
    inp: V13RunnerInput,
    outcome: DagPlacementOutcome,
    baseline: Mapping[str, BaselineNodeMetrics],
    main_out: Mapping[str, list[str]],
) -> None:
    dry_pk: float | None = None
    dry_tp: float | None = None
    for nm in inp.order:
        bm = baseline[nm]
        if not _is_physical_sink(nm, bm, inp.audio_tracks[nm], main_out):
            continue
        raw = outcome.unrounded_node_peaks.get(nm)
        if raw is None or raw[1] is None:
            continue
        dry_pk = raw[1] if dry_pk is None else max(dry_pk, raw[1])
        if raw[3] is not None:
            dry_tp = raw[3] if dry_tp is None else max(dry_tp, raw[3])
    outcome.dry_output_peak_db = round(dry_pk, 2) if dry_pk is not None else None
    outcome.dry_output_true_peak_db = round(dry_tp, 2) if dry_tp is not None else None


def _reevaluate_stem_prints_after_resum(inp: V13RunnerInput, outcome: DagPlacementOutcome) -> None:
    if not inp.placement_cfg.stem_print_taps:
        return
    p_res, p_errs, p_ok = evaluate_all_stem_prints(
        inp.nodes, inp.placement_cfg.stem_print_taps, unrounded_peaks=outcome.unrounded_node_peaks,
    )
    outcome.stem_print_results = p_res
    if not p_ok:
        outcome.dry_output_verified = False
        outcome.feasible = False
        for err in p_errs:
            if err not in outcome.conflict_diagnostics:
                outcome.conflict_diagnostics.append(err)


def _is_resum_output_live(
    bm: BaselineNodeMetrics,
    trk: MixerTrack,
    m_res: StreamedNodeMeasurement,
    fdr_and_shift: tuple[float, float],
    inp: V13RunnerInput,
) -> bool:
    eff_fdr, out_shift = fdr_and_shift
    if trk.is_muted or trk.is_inactive:
        return False
    if eff_fdr <= inp.limits.parallel_inf_db or bm.vca_offset_db <= inp.limits.parallel_inf_db:
        return False
    out_lin = db_to_lin(out_shift, inp.limits)
    if out_lin <= 0.0:
        return False
    return not is_pan_output_silent(
        trk, m_res.rms.channel_peaks, inp.pan_law_db, inp.pan_law_comp, out_lin,
    )


def _stamp_resummed_node_levels(
    nm: str,
    bm: BaselineNodeMetrics,
    m_res: StreamedNodeMeasurement,
    eff_gains: tuple[float, float],
    main_out: Mapping[str, list[str]],
    inp: V13RunnerInput,
    outcome: DagPlacementOutcome,
) -> None:
    node = inp.nodes[nm]
    trk = inp.audio_tracks[nm]
    pk, rms = m_res.rms.peak_db, m_res.rms.rms_anchor_db
    tp_in = m_res.true_peak.peak_db if (m_res.true_peak and m_res.true_peak.verified) else None
    if pk is None:
        node.pre_insert_peak_db = node.pre_insert_rms_db = None
        node.pre_fader_peak_db = node.pre_fader_rms_db = None
        node.post_fader_peak_db = node.post_fader_rms_db = None
        node.pre_fader_true_peak_db = node.post_fader_true_peak_db = node.true_peak_db = None
        node.true_peak_verified = False
        node.classification = "Silent"
        node.is_cancellation_silent = bool(m_res.is_cancellation_silent and bm.is_active)
        node.cancellation_residual_db = None
        outcome.unrounded_node_peaks[nm] = (None, None, None, None)
        return
    if bm.is_cancellation_silent:
        node.cancellation_residual_db = round(pk, 2)
        if m_res.rms.classification and m_res.rms.classification != "Silent":
            node.classification = m_res.rms.classification
    eff_pre, eff_fdr = eff_gains
    out_shift = eff_pre + eff_fdr + node.vca_offset_db
    ins_pk = pk + eff_pre
    ins_rms = (rms + eff_pre) if rms is not None else None
    pre_tp = (tp_in + eff_pre) if tp_in is not None else None
    node.pre_insert_peak_db, node.pre_insert_rms_db = round_opt(pk), round_opt(rms)
    node.pre_fader_peak_db, node.pre_fader_rms_db = round_opt(ins_pk), round_opt(ins_rms)
    node.pre_fader_true_peak_db = round_opt(pre_tp)
    node.true_peak_verified = tp_in is not None
    out_live = _is_resum_output_live(bm, trk, m_res, (eff_fdr, out_shift), inp)
    if out_live:
        out_pk = pk + out_shift
        post_tp = (tp_in + out_shift) if tp_in is not None else None
        node.post_fader_peak_db = round_opt(out_pk)
        node.post_fader_rms_db = round_opt(rms + out_shift) if rms is not None else None
        node.post_fader_true_peak_db = round_opt(post_tp)
        node.true_peak_db = round_opt(post_tp if (node.is_terminal or node.track_type == "Master") else pre_tp)
        outcome.unrounded_node_peaks[nm] = (ins_pk, out_pk, pre_tp, post_tp)
        _check_resummed_bus_limits(
            nm, bm, node, (ins_pk, ins_rms, out_pk, pre_tp, post_tp),
            _is_physical_sink(nm, bm, trk, main_out), inp, outcome,
        )
    else:
        node.post_fader_peak_db = node.post_fader_rms_db = node.post_fader_true_peak_db = None
        node.true_peak_db = None if (node.is_terminal or node.track_type == "Master") else round_opt(pre_tp)
        outcome.unrounded_node_peaks[nm] = (ins_pk, None, pre_tp, None)
        _check_resummed_bus_limits(
            nm, bm, node, (ins_pk, ins_rms, float("-inf"), pre_tp, None),
            False, inp, outcome,
        )


def _resum_nonuniform_or_cancelled(
    analyzer: StreamingDagAnalyzer,
    sources: Mapping[str, BlockStreamSource],
    outcome: DagPlacementOutcome,
    baseline: Mapping[str, BaselineNodeMetrics],
    main_in: Mapping[str, list[str]],
    main_out: Mapping[str, list[str]],
    inp: V13RunnerInput,
    diagnostics: StreamingDiagnostics,
) -> list[str]:
    realized = _realized_gains_map(inp, baseline)
    dirty = _physical_nonuniform_nodes(inp, outcome, main_in, baseline, realized)
    if not dirty:
        return []
    affected: set[str] = set(dirty)
    for nm in inp.order:
        if any(p in affected for p in main_in.get(nm, ())):
            affected.add(nm)

    nf_nodes: set[str] = set()
    meas_map, _safe = analyzer.stream_realized_verification(
        sources, realized, affected, measure_tp_nodes=affected,
        diagnostics=diagnostics, non_finite_out=nf_nodes,
    )
    nf_msg = "Post-rounding realized re-sum encountered non-finite audio"
    for nf_nm in sorted(nf_nodes):
        if nf_nm in inp.nodes:
            _quarantine_resum_non_finite(nf_nm, inp.nodes[nf_nm], outcome, nf_msg)
    resummed: list[str] = []
    for nm in inp.order:
        if nm not in affected or nm not in meas_map:
            continue
        bm = baseline[nm]
        if bm.is_leaf or nm in nf_nodes:
            continue
        resummed.append(nm)
        _stamp_resummed_node_levels(nm, bm, meas_map[nm], realized[nm], main_out, inp, outcome)

    _refresh_sink_dry_output_peaks(inp, outcome, baseline, main_out)
    _reevaluate_stem_prints_after_resum(inp, outcome)
    return resummed


def _run_strict_dry_null_checks(
    analyzer: StreamingDagAnalyzer,
    sources: Mapping[str, BlockStreamSource],
    outcome: DagPlacementOutcome,
    node_ref: Mapping[str, tuple[float, float]],
    baseline: Mapping[str, BaselineNodeMetrics],
    inp: V13RunnerInput,
    diagnostics: StreamingDiagnostics,
) -> None:
    if not inp.dry_null_specs:
        return
    realized = _realized_gains_map(inp, baseline)
    for spec in inp.dry_null_specs:
        tap = spec.comparison_tap
        sg_st = outcome.path_report.strict_group_status.get(spec.group_id)
        if sg_st is not None:
            exact_ok, exact_shift_db, spread = sg_st
        else:
            exact_ok, exact_shift_db, spread = False, None, None
        disc_lookup = (
            outcome.decomp.mandatory_class_by_node
            if outcome.discrete.optional_split_applied
            else outcome.decomp.preferred_cut_by_node
        )
        cont_lookup = (
            outcome.decomp.mandatory_class_by_node
            if outcome.continuous.optional_split_applied
            else outcome.decomp.preferred_cut_by_node
        )
        tap_iv = outcome.path_report.node_out_intervals.get(tap)
        tap_nd = inp.nodes.get(tap)
        disc_cut = disc_lookup.get(tap)
        cont_cut = cont_lookup.get(tap)
        if tap_iv is not None:
            declared_phi = 0.5 * (tap_iv[0] + tap_iv[1])
        elif tap_nd is not None and tap_nd.cut_potential_db is not None:
            declared_phi = tap_nd.cut_potential_db
        elif disc_cut is not None and disc_cut in outcome.discrete.cut_targets_db:
            declared_phi = outcome.discrete.cut_targets_db[disc_cut]
        elif cont_cut is not None and cont_cut in outcome.continuous.cut_potentials_db:
            declared_phi = outcome.continuous.cut_potentials_db[cont_cut]
        else:
            declared_phi = 0.0
        phi = exact_shift_db if (exact_ok and exact_shift_db is not None) else declared_phi
        res = analyzer.stream_dry_null(
            sources, spec,
            ref_node_gains=node_ref, realized_node_gains=realized,
            compensation_db=phi, exact_path_alignment=exact_ok,
            actual_shift_db=exact_shift_db if exact_ok else phi,
            path_spread_db=spread, diagnostics=diagnostics,
        )
        res_d = res.to_dict()
        full_spread = (tap_iv[1] - tap_iv[0]) if tap_iv is not None else None
        full_ok = full_spread is None or full_spread <= BALANCE_SPREAD_LIMIT_DB + 1e-9
        res_d["full_bus_spread_db"] = round(full_spread, 6) if full_spread is not None else None
        res_d["full_bus_verified"] = full_ok
        outcome.dry_null_results.append(res_d)
        outcome.strict_group_results.append({
            "group_id": spec.group_id,
            "comparison_tap": tap,
            "members": list(spec.members),
            "exact_path_alignment": res.exact_path_alignment,
            "full_bus_verified": full_ok,
            "status": res.status,
            "failure_reasons": list(res.failure_reasons),
        })
        if res.status != "passed" or not full_ok:
            outcome.feasible = False
            for reason in res.failure_reasons:
                if reason not in outcome.conflict_diagnostics:
                    outcome.conflict_diagnostics.append(reason)
            if not full_ok and full_spread is not None:
                msg = f"Mixed-bus full output spread {full_spread:.3f} dB at '{tap}' exceeds {BALANCE_SPREAD_LIMIT_DB:.2f} dB"
                if msg not in outcome.conflict_diagnostics:
                    outcome.conflict_diagnostics.append(msg)


def build_placement_config(
    cfg: Mapping[str, Any],
    *,
    stage_bus_faders: bool,
    attenuate_only: bool,
    lock_leaves: bool,
    leaf_quant_step_db: float,
    fader_step_db: float,
    named_anchor_leaf: str | None,
    bus_fader_overrides: Mapping[str, float],
    bus_outlier_overrides: Mapping[str, bool],
    stem_print_taps: Sequence[StemPrintTapTuple],
    strict_groups: Sequence[tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None]],
) -> DagPlacementConfig:
    """Build immutable :class:`DagPlacementConfig` from flat session configuration."""
    return DagPlacementConfig(
        target_peak_db=_safe_float(cfg.get("target_peak"), -6.0),
        target_rms_db=_safe_float(cfg.get("target_rms"), -18.0),
        max_gain_db=_safe_float(cfg.get("max_gain_db"), 24.0),
        headroom_mode=normalize_headroom_mode(cfg.get("fader_headroom_mode", HEADROOM_MODE_AUTO_BALANCED)),
        headroom_db=max(0.0, _safe_float(cfg.get("fader_headroom_db"), 8.0)),
        post_headroom_enabled=bool(cfg.get("fader_post_headroom_enabled", True)),
        post_max_peak_db=max(-24.0, min(0.0, _safe_float(cfg.get("fader_post_max_peak_db"), -1.0))),
        rebalance_mode=str(cfg.get("fader_rebalance_mode", FADER_REBALANCE_P95)).strip().lower() or FADER_REBALANCE_P95,
        outlier_headroom_db=max(0.0, _safe_float(cfg.get("fader_outlier_headroom_db"), 2.0)),
        outlier_relax_enabled=bool(cfg.get("fader_rebalance_outlier_relax", True)),
        strict_bus_relaxation=bool(cfg.get("fader_strict_bus_relaxation", False)),
        stage_bus_faders=stage_bus_faders,
        attenuate_only=attenuate_only,
        lock_leaves=lock_leaves,
        leaf_quant_step_db=max(0.0, float(leaf_quant_step_db)),
        fader_step_db=max(0.01, float(fader_step_db)),
        named_anchor_leaf=named_anchor_leaf,
        bus_fader_overrides={
            str(k).lower(): fv
            for k, v in bus_fader_overrides.items()
            if (fv := _safe_float(v, float("nan"))) == fv and math.isfinite(fv)
        },
        bus_outlier_overrides={str(k).lower(): bool(v) for k, v in bus_outlier_overrides.items()},
        stem_print_taps=tuple(stem_print_taps),
        strict_groups=tuple(strict_groups),
    )


def build_session_leaf_metadata(
    session: Any,
    track_by_leaf_name: Mapping[str, Any],
    *,
    uses_trim: bool = False,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Extract neutral unrelaxed Phase 2 metadata and resolved named anchor leaf for v13 Phase 3."""
    linked_groups = session.config.get("_gain_linked_groups")
    anchor_raw = str(session.config.get("anchor") or "").strip().lower()
    anchor_leaf: str | None = None
    out: dict[str, dict[str, Any]] = {}
    for leaf_name, tc in track_by_leaf_name.items():
        if tc is None:
            continue
        pr = tc.processor_results.get("bimodal_normalize")
        d = pr.data if pr is not None else {}
        proc_skip = getattr(tc, "processor_skip", None) or ()
        cls_s = str(getattr(pr, "classification", "") or "") if pr is not None else ""
        is_skipped = ("bimodal_normalize" in proc_skip) or (cls_s == "Skip")
        is_noise_floor = bool(d.get("noise_floor_held", False)) or (cls_s in ("Silent", "Noise Floor") and tc.manual_gain_db is None)
        if is_skipped or is_noise_floor:
            intrinsic = 0.0
        elif pr is not None:
            raw_g = d.get("gain_db_before_outlier_relax", pr.gain_db)
            intrinsic = _safe_float(raw_g, 0.0)
        elif tc.manual_gain_db is not None:
            intrinsic = _safe_float(tc.manual_gain_db, 0.0)
        else:
            intrinsic = 0.0
        grp = tc.group if (tc.group and (linked_groups is None or tc.group in linked_groups)) else None
        has_intrinsic = (pr is not None) or (tc.manual_gain_db is not None) or is_skipped or is_noise_floor
        out[leaf_name.lower()] = {
            "has_intrinsic": has_intrinsic,
            "intrinsic_gain_db": intrinsic,
            "is_skipped": is_skipped,
            "is_noise_floor": is_noise_floor,
            "group_id": grp,
            "manual_gain_locked": tc.manual_gain_db is not None,
            "rms_mode_locked": bool(
                str(d.get("mode", "")) == "RMS" or tc.classification_override == "RMS"
            ),
            "outlier_override": tc.rebalance_outlier_override,
            "source_true_peak_db": _finite_or_none(d.get("source_true_peak_db")),
            "uses_trim": bool(uses_trim),
        }
        if anchor_raw and anchor_leaf is None:
            fn = str(getattr(tc, "filename", "") or "").lower()
            if anchor_raw in fn or anchor_raw in leaf_name.lower():
                anchor_leaf = leaf_name
    return out, anchor_leaf


def extract_session_leaf_metadata(
    session: Any,
    leaf_keys: Sequence[str] | Mapping[str, Any],
    *,
    uses_trim: bool = False,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Map DAW leaf track names back to ``SessionContext`` tracks (preferring ``output_tracks``)."""
    outputs_by_fn = {str(t.filename).lower(): t for t in getattr(session, "output_tracks", ())}
    tracks_by_fn = {str(t.filename).lower(): t for t in getattr(session, "tracks", ())}
    by_key: dict[str, Any] = {}
    for fn, ot in outputs_by_fn.items():
        by_key[fn] = ot
        by_key.setdefault(os.path.splitext(fn)[0], ot)
    for fn, tc in tracks_by_fn.items():
        by_key.setdefault(fn, tc)
        by_key.setdefault(os.path.splitext(fn)[0], tc)
    for entry in getattr(session, "transfer_manifest", ()):
        out_fn = str(getattr(entry, "output_filename", "") or "").lower()
        tc = outputs_by_fn.get(out_fn) or tracks_by_fn.get(out_fn)
        if tc is None:
            continue
        daw_nm = str(getattr(entry, "daw_track_name", "") or "").strip().lower()
        if daw_nm:
            by_key[daw_nm] = tc
        if out_fn:
            by_key.setdefault(out_fn, tc)
            by_key.setdefault(os.path.splitext(out_fn)[0], tc)
    keys = list(leaf_keys.keys()) if isinstance(leaf_keys, Mapping) else list(leaf_keys)
    matched: dict[str, Any] = {}
    for k in keys:
        kl = str(k).lower()
        tc = by_key.get(kl) or by_key.get(os.path.splitext(kl)[0])
        if tc is not None:
            matched[str(k)] = tc
    return build_session_leaf_metadata(session, matched, uses_trim=uses_trim)


def extract_session_phase3_specs(
    session: Any,
) -> tuple[
    tuple[StemPrintTapTuple, ...],
    tuple[tuple[str, tuple[str, ...], str | None], ...],
    tuple[StrictPhaseGroupSpec, ...],
]:
    """Extract persisted Phase 3 stem-print taps, strict groups, and Dry Null specs from ``SessionContext``."""
    raw_taps = getattr(session, "stem_print_taps", None) or ()
    taps: list[StemPrintTapTuple] = []
    for item in raw_taps:
        if isinstance(item, Mapping):
            nm = str(item.get("node_name", "") or "").strip()
            pt = "pre_fader" if str(item.get("tap_point", "post_fader")) == "pre_fader" else "post_fader"
            cap = _safe_float(item.get("peak_limit_db"), -1.0)
            if "true_peak_limit_dbtp" in item:
                tp_lim = _finite_or_none(item.get("true_peak_limit_dbtp"))
            else:
                tp_lim = DRY_OUTPUT_TRUE_PEAK_CAP_DBTP
            if nm:
                taps.append((nm, pt, cap, tp_lim))
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            nm = str(item[0] or "").strip()
            if nm:
                tp_lim = _finite_or_none(item[3]) if len(item) >= 4 else DRY_OUTPUT_TRUE_PEAK_CAP_DBTP
                taps.append((nm, str(item[1]), _safe_float(item[2], -1.0), tp_lim))

    raw_cfg = getattr(session, "dry_null_config", None) or {}
    def_pk = _finite_or_none(raw_cfg.get("max_residual_peak_db")) if isinstance(raw_cfg, Mapping) else None
    def_rms = _finite_or_none(raw_cfg.get("max_residual_rms_db")) if isinstance(raw_cfg, Mapping) else None
    def_rel = _finite_or_none(raw_cfg.get("max_relative_energy_db")) if isinstance(raw_cfg, Mapping) else None

    strict_pairs: list[tuple[str, tuple[str, ...], str | None]] = []
    dn_specs: list[StrictPhaseGroupSpec] = []
    for grp in (getattr(session, "strict_phase_groups", None) or ()):
        if not isinstance(grp, Mapping):
            continue
        gid = str(grp.get("group_id", "") or "").strip()
        mems = tuple(str(m).strip() for m in (grp.get("members") or ()) if str(m).strip())
        if not gid or not mems:
            continue
        tap = str(grp.get("comparison_tap", "") or "").strip()
        strict_pairs.append((gid, mems, tap or None))
        g_lim_raw = grp.get("limits")
        g_lim: Mapping[str, Any] = g_lim_raw if isinstance(g_lim_raw, Mapping) else {}
        lim = DryNullLimits(
            max_residual_peak_db=_finite_or_none(g_lim.get("max_residual_peak_db")) if "max_residual_peak_db" in g_lim else def_pk,
            max_residual_rms_db=_finite_or_none(g_lim.get("max_residual_rms_db")) if "max_residual_rms_db" in g_lim else def_rms,
            max_relative_energy_db=_finite_or_none(g_lim.get("max_relative_energy_db")) if "max_relative_energy_db" in g_lim else def_rel,
        )
        if tap:
            dn_specs.append(StrictPhaseGroupSpec(group_id=gid, members=mems, comparison_tap=tap, limits=lim))
    return tuple(taps), tuple(strict_pairs), tuple(dn_specs)


def _analytic_single_path_peak_db(
    leaf: str,
    bus: str,
    stream_meas: Mapping[str, StreamedNodeMeasurement],
    path_nodes: Sequence[str],
    out_scales: Mapping[str, float],
    inp: V13RunnerInput,
) -> float | None:
    sm = stream_meas.get(leaf)
    if sm is None or sm.rms.has_non_finite or sm.rms.peak_db is None:
        return None
    ch = list(sm.rms.channel_peaks) if sm.rms.channel_peaks else [sm.rms.peak_linear]
    for i in range(len(path_nodes) - 1):
        u, v = path_nodes[i], path_nodes[i + 1]
        sc = out_scales.get(u, 0.0)
        if sc <= 0.0:
            return None
        tu, tv = inp.audio_tracks[u], inp.audio_tracks[v]
        law = float(tu.pan_law_db) if (tu.pan_law_db is not None and math.isfinite(float(tu.pan_law_db))) else inp.pan_law_db
        comp = inp.pan_law_comp if tu.pan_law_compensated is None else bool(tu.pan_law_compensated)
        if tu.format == "Mono" and tv.format == "Mono":
            ch = [ch[0] * sc]
        elif tu.format == "Mono":
            pl, pr = pan_gains(tu.pan_left, law, compensated=comp)
            ch = [ch[0] * sc * abs(pl), ch[0] * sc * abs(pr)]
        elif tv.format == "Mono":
            return math.nan  # Stereo->Mono fold depends on L/R phase; fall back to streaming
        else:
            ll, lr, rl, rr = stereo_pan_matrix(tu, law, compensated=comp)
            if abs(lr) > 1e-9 or abs(rl) > 1e-9 or len(ch) < 2:
                return math.nan  # Cross-channel mix depends on L/R phase; fall back to streaming
            ch = [ch[0] * sc * abs(ll), ch[1] * sc * abs(rr)]
    pk_lin = max(ch, default=0.0)
    return float(20.0 * math.log10(pk_lin)) if pk_lin > MIN_SIGNAL_LIN else None


def _resolve_analytic_mixed_peaks(
    selected_leaves: Sequence[str],
    mixed_buses: set[str],
    stream_meas: Mapping[str, StreamedNodeMeasurement],
    main_in: Mapping[str, list[str]],
    out_scales: Mapping[str, float],
    inp: V13RunnerInput,
) -> tuple[dict[str, dict[str, float]], list[str], set[str]]:
    peaks: dict[str, dict[str, float]] = {b: {} for b in mixed_buses}
    stream_leaves: list[str] = []
    stream_buses: set[str] = set()
    for lf in sorted(selected_leaves):
        cnt: dict[str, int] = {lf: 1}
        parent: dict[str, str] = {}
        for nm in inp.order:
            if nm == lf:
                continue
            preds = [p for p in main_in.get(nm, ()) if cnt.get(p, 0) > 0 and out_scales.get(p, 0.0) > 0.0]
            if not preds:
                continue
            tot = sum(cnt[p] for p in preds)
            cnt[nm] = tot
            if tot == 1:
                parent[nm] = preds[0]
        need_stream = False
        for b in mixed_buses:
            c = cnt.get(b, 0)
            if c == 0:
                continue
            if c == 1 and not inp.include_sends:
                chain = [b]
                cur = b
                while cur != lf and cur in parent:
                    cur = parent[cur]
                    chain.append(cur)
                chain.reverse()
                pk = _analytic_single_path_peak_db(lf, b, stream_meas, chain, out_scales, inp)
                if pk is not None and math.isnan(pk):
                    need_stream = True
                    stream_buses.add(b)
                elif pk is not None:
                    peaks[b][lf] = pk
            else:
                need_stream = True
                stream_buses.add(b)
        if need_stream:
            stream_leaves.append(lf)
    return peaks, stream_leaves, stream_buses


def _compute_streamed_mixed_bus_peaks(
    analyzer: StreamingDagAnalyzer,
    ensure_sources: Callable[[], dict[str, BlockStreamSource]],
    stream_meas: Mapping[str, StreamedNodeMeasurement],
    baseline: dict[str, BaselineNodeMetrics],
    node_ref: Mapping[str, tuple[float, float]],
    main_in: Mapping[str, list[str]],
    inp: V13RunnerInput,
    diagnostics: StreamingDiagnostics,
) -> None:
    selected_leaves, _auto = rank_leaf_outliers(baseline, inp.placement_cfg.rebalance_mode, limits=inp.limits)
    if not selected_leaves:
        return
    anc = leaf_ancestors_map(inp.order, main_in, baseline)
    mixed_buses = {
        nm for nm, m in baseline.items()
        if not m.is_leaf and m.is_active and m.is_audible
        and (anc.get(nm, set()) & selected_leaves)
        and len(anc.get(nm, set()) & selected_leaves) < len(anc.get(nm, set()))
    }
    if not mixed_buses:
        return
    out_scales = analyzer._compute_out_scales(dict(node_ref))
    peaks_by_bus, stream_leaves, stream_buses = _resolve_analytic_mixed_peaks(
        sorted(selected_leaves), mixed_buses, stream_meas, main_in, out_scales, inp,
    )
    if stream_leaves and stream_buses:
        streamed = analyzer.stream_coherent_leaf_peaks(
            ensure_sources(), stream_leaves, stream_buses,
            node_ref_gains=node_ref, diagnostics=diagnostics,
        )
        for b, cmap in streamed.items():
            peaks_by_bus.setdefault(b, {}).update(cmap)
    for b, cmap in peaks_by_bus.items():
        if cmap:
            m = baseline[b]
            baseline[b] = BaselineNodeMetrics(
                **{f: getattr(m, f) for f in m.__dataclass_fields__ if f != "coherent_leaf_peaks"},
                coherent_leaf_peaks=cmap,
            )


def _check_leaf_reference_consistency(
    inp: V13RunnerInput,
    leaf_gains: Mapping[str, tuple[float, ...]],
    outcome: DagPlacementOutcome,
) -> bool:
    """Fail closed if neutral leaf metadata is present on some leaves while another non-unity leaf is unmatched."""
    any_meta = any(bool(m.get("has_intrinsic", "intrinsic_gain_db" in m)) for m in inp.leaf_metadata.values())
    if not any_meta:
        return False
    for nm, gains in leaf_gains.items():
        lk = nm.lower()
        meta = inp.leaf_metadata.get(lk) or inp.leaf_metadata.get(nm) or {}
        if bool(meta.get("has_intrinsic", "intrinsic_gain_db" in meta)):
            continue
        clip_g = _safe_float(gains[0], 0.0) if len(gains) >= 1 else 0.0
        fdr_g = _safe_float(gains[1], 0.0) if len(gains) >= 2 else 0.0
        baked = _safe_float(gains[2], 0.0) if len(gains) >= 3 else 0.0
        trim_g = _safe_float(gains[3], 0.0) if len(gains) >= 4 else 0.0
        if abs(baked) <= 1e-9 and abs(clip_g + trim_g + fdr_g) > 0.05:
            outcome.feasible = False
            outcome.conflict_diagnostics.append(
                f"Leaf '{nm}' lacks neutral reference metadata while sibling leaves use neutral Phase 2 metadata"
            )
    return True


def _eval_send_only_targets(
    inp: V13RunnerInput,
    baseline: Mapping[str, BaselineNodeMetrics],
) -> None:
    """Populate realized pre/post-fader peak & RMS on FX return targets fed only by send edges."""
    send_edges = [e for e in inp.edges if e.kind == "send" and e.source in inp.nodes and e.target in inp.nodes]
    if not send_edges:
        return
    by_tgt: dict[str, list[SignalFlowEdge]] = {}
    for e in send_edges:
        by_tgt.setdefault(e.target, []).append(e)
    for tgt, edges in by_tgt.items():
        tnode = inp.nodes[tgt]
        if tnode.pre_fader_peak_db is not None:
            continue
        pks: list[float] = []
        rmss: list[float] = []
        for e in edges:
            sn = inp.nodes[e.source]
            sv = float(e.send_volume_db or 0.0)
            if sv <= inp.limits.parallel_inf_db:
                continue
            sp = sn.pre_fader_peak_db if e.is_pre_fader else sn.post_fader_peak_db
            sr = sn.pre_fader_rms_db if e.is_pre_fader else sn.post_fader_rms_db
            if sp is not None:
                pks.append(sp + sv)
            if sr is not None:
                rmss.append(sr + sv)
        if pks:
            pk = max(pks)
            rms = max(rmss) if rmss else None
            bm = baseline.get(tgt)
            fdr = bm.ref_fader_db if bm is not None else 0.0
            vca = bm.vca_offset_db if bm is not None else 0.0
            is_live = (
                (bm is None or bm.is_active)
                and fdr > inp.limits.parallel_inf_db
                and vca > inp.limits.parallel_inf_db
                and db_to_lin(fdr + vca, inp.limits) > 0.0
            )
            tnode.pre_insert_peak_db = tnode.pre_fader_peak_db = round(pk, 2)
            tnode.pre_insert_rms_db = tnode.pre_fader_rms_db = round(rms, 2) if rms is not None else None
            if is_live:
                tnode.post_fader_peak_db = round(pk + fdr + vca, 2)
                tnode.post_fader_rms_db = round(rms + fdr + vca, 2) if rms is not None else None
            else:
                tnode.post_fader_peak_db = tnode.post_fader_rms_db = None


def _resum_send_targets_realized(
    analyzer: StreamingDagAnalyzer,
    sources: Mapping[str, BlockStreamSource],
    outcome: DagPlacementOutcome,
    baseline: Mapping[str, BaselineNodeMetrics],
    main_out: Mapping[str, list[str]],
    inp: V13RunnerInput,
    diagnostics: StreamingDiagnostics,
) -> None:
    """Re-stream realized levels for send targets and downstream nodes when ``include_sends=True``."""
    seeds = {e.target for e in inp.edges if e.kind == "send" and e.source in inp.nodes and e.target in inp.nodes}
    if not seeds:
        return
    affected = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in main_out.get(cur, ()):
            if nxt not in affected:
                affected.add(nxt)
                stack.append(nxt)
    realized = _realized_gains_map(inp, baseline)
    nf_nodes: set[str] = set()
    meas_map, _safe = analyzer.stream_realized_verification(
        sources, realized, affected, measure_tp_nodes=affected,
        diagnostics=diagnostics, non_finite_out=nf_nodes,
    )
    nf_msg = "Send-target realized re-sum encountered non-finite audio"
    for nf_nm in sorted(nf_nodes):
        if nf_nm in inp.nodes:
            _quarantine_resum_non_finite(nf_nm, inp.nodes[nf_nm], outcome, nf_msg)
    for nm in inp.order:
        if nm not in affected or nm not in meas_map or nm in nf_nodes:
            continue
        _stamp_resummed_node_levels(nm, baseline[nm], meas_map[nm], realized[nm], main_out, inp, outcome)
    _refresh_sink_dry_output_peaks(inp, outcome, baseline, main_out)
    _reevaluate_stem_prints_after_resum(inp, outcome)


def _build_v13_baseline_cache_key(
    inp: V13RunnerInput,
    node_ref: Mapping[str, tuple[float, float]],
    tp_nodes: set[str],
    leaf_cached_tp: Mapping[str, float],
) -> str | None:
    if inp.leaf_map or inp.streaming_budget is not None or not inp.leaf_file_signatures:
        return None
    sigs_lc = {str(k).lower(): v for k, v in inp.leaf_file_signatures.items()}
    leaf_names = [
        nm for nm in inp.order
        if inp.audio_tracks[nm].track_type in ("Audio", "Instrument")
        and (nm.lower() in inp.leaf_filepaths or nm.lower() in inp.gains_map)
    ]
    if any(sigs_lc.get(nm.lower()) is None for nm in leaf_names):
        return None
    node_rows = [
        [
            nm, inp.audio_tracks[nm].track_type, inp.audio_tracks[nm].format,
            _finite_or_none(inp.audio_tracks[nm].pan_left), _finite_or_none(inp.audio_tracks[nm].pan_right),
            _finite_or_none(inp.audio_tracks[nm].stereo_balance),
            bool(inp.nodes[nm].is_muted), bool(inp.nodes[nm].is_inactive), bool(inp.nodes[nm].is_parallel_parked),
            _finite_or_none(inp.nodes[nm].vca_offset_db),
            _finite_or_none(inp.audio_tracks[nm].pan_law_db), inp.audio_tracks[nm].pan_law_compensated,
            [_finite_or_none(node_ref[nm][0]), _finite_or_none(node_ref[nm][1])],
            nm in tp_nodes, _finite_or_none(leaf_cached_tp.get(nm)),
        ]
        for nm in inp.order
    ]
    edge_rows = sorted(
        (e.source, e.target, e.kind, e.send_slot, _finite_or_none(e.send_volume_db), bool(e.is_pre_fader))
        for e in inp.edges
    )
    cfg_keys = ("window", "stereo_mode", "gate_relative_db", "rms_anchor", "rms_percentile", "dbfs_convention", "silence_threshold")
    payload = {
        "v": 1, "meter_v": STREAM_METER_VERSION, "sr": int(inp.session_sr),
        "pan_law": _finite_or_none(inp.pan_law_db), "pan_comp": bool(inp.pan_law_comp),
        "include_sends": bool(inp.include_sends), "par_inf": _finite_or_none(inp.limits.parallel_inf_db),
        "tp_cfg": [_finite_or_none(inp.placement_cfg.target_peak_db), _finite_or_none(inp.placement_cfg.target_rms_db)],
        "cfg": {k: inp.cfg.get(k) for k in cfg_keys},
        "nodes": node_rows, "edges": edge_rows,
        "files": sorted((nm.lower(), list(sig)) for nm in leaf_names if (sig := sigs_lc[nm.lower()]) is not None),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _collect_leaf_cached_tp(inp: V13RunnerInput) -> dict[str, float]:
    out: dict[str, float] = {}
    for nm in inp.order:
        if inp.audio_tracks[nm].track_type in ("Audio", "Instrument"):
            tp = _finite_or_none((inp.leaf_metadata.get(nm.lower()) or inp.leaf_metadata.get(nm) or {}).get("source_true_peak_db"))
            if tp is not None:
                out[nm] = tp
    return out


def run_v13_signal_flow(inp: V13RunnerInput) -> V13RunnerResult:
    """Execute single-pass block-streamed baseline, DAG-cut placement, and selective verification."""
    main_in: dict[str, list[str]] = {n: [] for n in inp.order}
    main_out: dict[str, list[str]] = {n: [] for n in inp.order}
    for e in inp.edges:
        if e.kind == "main" and e.source in main_out and e.target in main_in:
            main_out[e.source].append(e.target)
            main_in[e.target].append(e.source)

    sources: dict[str, BlockStreamSource] = {}
    sources_opened = False
    leaf_gains: dict[str, tuple[float, ...]] = {}
    had_missing = False

    def _ensure_sources() -> dict[str, BlockStreamSource]:
        nonlocal sources_opened, leaf_gains, had_missing
        if not sources_opened:
            leaf_gains, had_missing = _open_leaf_stream_sources(inp, sources)
            sources_opened = True
        return sources

    try:
        leaf_cached_tp = _collect_leaf_cached_tp(inp)
        tap_nodes = {t[0] for t in inp.placement_cfg.stem_print_taps}
        tp_nodes = {
            nm for nm in inp.order
            if (not main_out.get(nm)) or nm in inp.terminal_nodes or nm in tap_nodes
            or inp.audio_tracks[nm].track_type in ("RoutingFolder", "Aux", "Master")
            or (inp.audio_tracks[nm].track_type in ("Audio", "Instrument") and nm not in leaf_cached_tp)
        }
        vca_map = {nm: inp.nodes[nm].vca_offset_db for nm in inp.order}
        inact = {nm for nm in inp.order if inp.nodes[nm].is_muted or inp.nodes[nm].is_inactive or inp.nodes[nm].is_parallel_parked}
        analyzer = StreamingDagAnalyzer(
            inp.order, inp.edges, inp.audio_tracks,
            session_sr=inp.session_sr, pan_law_db=inp.pan_law_db, pan_law_comp=inp.pan_law_comp,
            limits=inp.limits, cfg=inp.cfg, target_peak_db=inp.placement_cfg.target_peak_db,
            target_rms_db=inp.placement_cfg.target_rms_db, max_gain_db=inp.placement_cfg.max_gain_db,
            budget=inp.streaming_budget, vca_offsets_db=vca_map, inactive_nodes=inact, include_sends=inp.include_sends,
        )
        provisional_gains = {nm: inp.gains_map.get(nm.lower(), (0.0, 0.0, 0.0, 0.0)) for nm in inp.order if inp.audio_tracks[nm].track_type in ("Audio", "Instrument")}
        node_ref, leaf_resolved = _build_node_ref_gains(inp, provisional_gains)
        b_key = _build_v13_baseline_cache_key(inp, node_ref, tp_nodes, leaf_cached_tp)
        cached_bl = get_cached_v13_baseline(b_key) if b_key is not None else None
        if cached_bl is not None:
            stream_meas, s_diag = cached_bl
            leaf_gains = provisional_gains
            present_sources: Mapping[str, Any] = {nm: True for nm in inp.order if inp.audio_tracks[nm].track_type in ("Audio", "Instrument") and (nm.lower() in inp.leaf_filepaths or nm.lower() in inp.gains_map)}
        else:
            _ensure_sources()
            node_ref, leaf_resolved = _build_node_ref_gains(inp, leaf_gains)
            stream_res = analyzer.run_baseline(
                sources, node_ref_gains=node_ref, measure_tp_nodes=tp_nodes,
                leaf_cached_tp_db=leaf_cached_tp, progress_cb=inp.progress_cb, cancel_cb=inp.cancel_cb,
            )
            stream_meas, s_diag = stream_res.measurements, stream_res.diagnostics
            present_sources = sources
            if b_key is not None and not had_missing and not any(m.rms.has_non_finite for m in stream_meas.values()):
                store_cached_v13_baseline(b_key, stream_meas, s_diag)
        baseline = _build_baseline_from_stream(inp, stream_meas, node_ref, leaf_resolved, present_sources)
        _compute_streamed_mixed_bus_peaks(analyzer, _ensure_sources, stream_meas, baseline, node_ref, main_in, inp, s_diag)
        outcome = solve_dag_fader_placement(
            inp.order, inp.edges, inp.audio_tracks, inp.nodes, baseline,
            terminal_nodes=inp.terminal_nodes, post_terminal_nodes=inp.post_terminal_nodes,
            trim_policy=inp.trim_policy, has_trim_capability=inp.has_trim_capability,
            limits=inp.limits, cfg=inp.placement_cfg,
        )
        resummed = _resum_nonuniform_or_cancelled(analyzer, _ensure_sources(), outcome, baseline, main_in, main_out, inp, s_diag) if _physical_nonuniform_nodes(inp, outcome, main_in, baseline, _realized_gains_map(inp, baseline)) else []
        if inp.include_sends:
            _resum_send_targets_realized(analyzer, _ensure_sources(), outcome, baseline, main_out, inp, s_diag)
        else:
            _eval_send_only_targets(inp, baseline)
        _check_leaf_reference_consistency(inp, leaf_gains, outcome)
        if inp.dry_null_specs:
            _run_strict_dry_null_checks(analyzer, _ensure_sources(), outcome, node_ref, baseline, inp, s_diag)
        return V13RunnerResult(outcome=outcome, had_missing_leaf=had_missing, resummed_nodes=resummed, streaming_diagnostics=s_diag)
    finally:
        for src in sources.values():
            src.close()
