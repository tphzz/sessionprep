"""Single-pass v13 DAG-cut fader placement, discrete host quantization, and balance accounting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
import math
import statistics
from typing import Any, Literal

from ..config import FADER_REBALANCE_P90, FADER_REBALANCE_P95, FADER_REBALANCE_P100
from ..fader_grid import (
    DiscreteNodeSpec,
    DiscreteSolveResult,
    HostControlGrid,
    NodeRoundingAccounting,
    PathIntervalReport,
    solve_discrete_host_grid,
    validate_realized_path_intervals,
)
from ..fader_taper import (
    BALANCE_SPREAD_LIMIT_DB,
    CoupledNodeSpec,
    CoupledSolveResult,
    DRY_OUTPUT_PEAK_CAP_DB,
    DRY_OUTPUT_TRUE_PEAK_CAP_DBTP,
    DagCutDecomposition,
    DawHeadroomBand,
    HEADROOM_MODE_AUTO_BALANCED,
    HUBER_NEG_KNEE_DB,
    TRUE_PEAK_METER_L1_BOUND_DB,
    compute_relaxation_budget,
    decompose_dag_cuts,
    normalize_headroom_mode,
    resolve_daw_headroom_band,
    solve_continuous_gain_plan,
)
from .math import compute_bus_target_fader, db_to_lin
from .models import (
    MIN_SIGNAL_DB,
    HostGainLimits,
    MixerTrack,
    SignalFlowEdge,
    SignalFlowNode,
    TrimPluginInfo,
    TrimPolicyConfig,
)
from .trim_codecs import norm_zero
from .trim_policy import evaluate_bus_slot1_trim, has_non_trim_inserts, inspect_track_slot1

_P95_MIN_UNITS = 8
_P90_MIN_UNITS = 5
_MIXED_BUS_DOMINANCE_DB = 3.0
_SAFETY_EPS_DB = 1e-9


@dataclass(frozen=True, slots=True)
class BaselineNodeMetrics:
    """Reference dry measurements for one active node before adjustable pre-gain."""

    node_name: str
    is_leaf: bool
    is_active: bool
    is_audible: bool
    is_cancellation_silent: bool = False
    is_pan_silent: bool = False
    is_skipped: bool = False
    is_noise_floor: bool = False
    ref_pre_gain_db: float = 0.0
    ref_fader_db: float = 0.0
    in_peak_db: float | None = None
    in_rms_db: float | None = None
    in_true_peak_db: float | None = None
    out_peak_db: float | None = None
    out_rms_db: float | None = None
    out_true_peak_db: float | None = None
    tp_verified: bool = False
    intrinsic_gain_db: float = 0.0
    governing: str | None = None
    classification: str = "Silent"
    leaf_group_id: str | None = None
    manual_gain_locked: bool = False
    rms_mode_locked: bool = False
    baked_locked: bool = False
    leaf_uses_trim: bool = False
    leaf_override: bool | None = None
    vca_offset_db: float = 0.0
    locked_pre_gain_db: float | None = None
    locked_fader_db: float | None = None
    coherent_leaf_peaks: dict[str, float] = field(default_factory=dict)


StemPrintTapTuple = tuple[str, str, float] | tuple[str, str, float, float | None]


def _unpack_stem_print_tap(tap: StemPrintTapTuple) -> tuple[str, str, float, float | None]:
    if len(tap) >= 4:
        tp_raw = tap[3]
        tp_lim = float(tp_raw) if (tp_raw is not None and math.isfinite(float(tp_raw))) else None
        return str(tap[0]), str(tap[1]), float(tap[2]), tp_lim
    return str(tap[0]), str(tap[1]), float(tap[2]), DRY_OUTPUT_TRUE_PEAK_CAP_DBTP


@dataclass(frozen=True, slots=True)
class DagPlacementConfig:
    """Solver configuration extracted from session config & host limits."""

    target_peak_db: float = -6.0
    target_rms_db: float = -18.0
    max_gain_db: float = 24.0
    headroom_mode: str = HEADROOM_MODE_AUTO_BALANCED
    headroom_db: float = 8.0
    post_headroom_enabled: bool = True
    post_max_peak_db: float = -1.0
    rebalance_mode: str = FADER_REBALANCE_P95
    outlier_headroom_db: float = 2.0
    outlier_relax_enabled: bool = True
    strict_bus_relaxation: bool = False
    stage_bus_faders: bool = True
    attenuate_only: bool = True
    lock_leaves: bool = False
    leaf_quant_step_db: float = 0.0
    fader_step_db: float = 0.1
    named_anchor_leaf: str | None = None
    bus_fader_overrides: Mapping[str, float] = field(default_factory=dict)
    bus_outlier_overrides: Mapping[str, bool] = field(default_factory=dict)
    stem_print_taps: tuple[StemPrintTapTuple, ...] = ()
    strict_groups: tuple[tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None], ...] = ()


@dataclass(frozen=True, slots=True)
class _PlacementContext:
    """Bundled read-only context shared by internal placement helpers."""

    order: list[str]
    audio_tracks: Mapping[str, MixerTrack]
    baseline: Mapping[str, BaselineNodeMetrics]
    decomp: DagCutDecomposition
    leaf_band: DawHeadroomBand
    bus_band: DawHeadroomBand
    limits: HostGainLimits
    cfg: DagPlacementConfig
    trim_policy: TrimPolicyConfig


@dataclass(frozen=True, slots=True)
class _RoutedTrimsBundle:
    """Bundled routing maps and classified trim sets for placement helpers."""

    main_edges: list[tuple[str, str]]
    main_in: Mapping[str, list[str]]
    main_out: Mapping[str, list[str]]
    active_leaves: list[str]
    stageable_trims: Mapping[str, TrimPluginInfo]
    terminal_trims: Mapping[str, TrimPluginInfo]
    down_gains: Mapping[str, float]
    fader_only_faders: Mapping[str, float] = field(default_factory=dict)
    active_main_out_nodes: frozenset[str] = field(default_factory=frozenset)
    terminal_nodes: frozenset[str] = field(default_factory=frozenset)
    post_terminal_nodes: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class _PostHeadroomCutCap:
    """Tightest post-fader sample-peak headroom bound for one non-terminal cut."""

    cap_phi_db: float
    driver_node: str
    driver_raw_peak_db: float


@dataclass(frozen=True, slots=True)
class _SolveInputs:
    """Bundled immutable solver arguments shared across primary, rail-fallback, and attribution passes."""

    pctx: _PlacementContext
    coupled: list[CoupledNodeSpec]
    discrete: list[DiscreteNodeSpec]
    rt: _RoutedTrimsBundle
    nodes: Mapping[str, SignalFlowNode]
    mand_nodes: list[CoupledNodeSpec] | None
    mand_discrete: list[DiscreteNodeSpec] | None
    cut_anchors: dict[int, float]
    mand_anchors: dict[int, float]
    routed_strict: tuple[tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None], ...]


@dataclass
class DagPlacementOutcome:
    """Complete solved placement, cut topology, discrete grids, and diagnostics."""

    feasible: bool
    decomp: DagCutDecomposition
    continuous: CoupledSolveResult
    discrete: DiscreteSolveResult
    path_report: PathIntervalReport
    cut_potentials: dict[str, float] = field(default_factory=dict)
    cut_labels: dict[str, str] = field(default_factory=dict)
    cut_members: dict[str, list[str]] = field(default_factory=dict)
    optional_cuts_split: bool = False
    leaf_cut_shift_db: float = 0.0
    taper_health: dict[str, Any] = field(default_factory=dict)
    dry_output_peak_db: float | None = None
    dry_output_true_peak_db: float | None = None
    dry_output_verified: bool = False
    true_peak_unverified: bool = False
    ride_room_reduced: bool = False
    max_ride_room_shortfall_db: float = 0.0
    reduced_allowance_disclosed: bool = False
    conflict_diagnostics: list[str] = field(default_factory=list)
    cancellation_silent_nodes: list[str] = field(default_factory=list)
    stem_print_results: list[dict[str, Any]] = field(default_factory=list)
    strict_group_results: list[dict[str, Any]] = field(default_factory=list)
    dry_null_results: list[dict[str, Any]] = field(default_factory=list)
    unrounded_node_peaks: dict[str, tuple[float | None, float | None, float | None, float | None]] = field(default_factory=dict)
    held_audible_leaves: list[str] = field(default_factory=list)
    post_headroom_enabled: bool = True
    post_max_peak_db: float = -1.0
    post_headroom_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)


def rank_leaf_outliers(
    baseline: Mapping[str, BaselineNodeMetrics],
    rebalance_mode: str,
    *,
    limits: HostGainLimits | None = None,
    effective_gains: Mapping[str, float] | None = None,
) -> tuple[set[str], set[str]]:
    """Return ``(selected_leaf_names, auto_leaf_names)`` using §2.7 logical-unit ranking."""
    grouped: dict[str, list[BaselineNodeMetrics]] = {}
    for name, m in baseline.items():
        if not m.is_leaf or not m.is_active or not m.is_audible or m.is_skipped or m.is_noise_floor:
            continue
        uid = f"group:{m.leaf_group_id}" if m.leaf_group_id else f"track:{name}"
        grouped.setdefault(uid, []).append(m)

    def _eff_gain(m: BaselineNodeMetrics) -> float:
        if effective_gains is not None and m.node_name in effective_gains:
            return effective_gains[m.node_name]
        g = m.intrinsic_gain_db
        if limits is not None and not m.baked_locked and not m.manual_gain_locked:
            g_max = limits.leaf_trim_max_db if m.leaf_uses_trim else limits.clip_gain_max_db
            g = min(g, g_max)
        return g

    rows = [
        (
            max(m.ref_fader_db + m.ref_pre_gain_db - _eff_gain(m) for m in members),
            min(m.node_name.lower() for m in members),
            uid,
            members,
        )
        for uid, members in grouped.items()
    ]
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    n = len(rows)
    if rebalance_mode == FADER_REBALANCE_P100 or n == 0:
        retain = n
    elif rebalance_mode == FADER_REBALANCE_P95:
        retain = math.floor(0.95 * n) if n >= _P95_MIN_UNITS else n
    elif rebalance_mode == FADER_REBALANCE_P90:
        retain = math.floor(0.90 * n) if n >= _P90_MIN_UNITS else n
    else:
        retain = n

    auto_units = {rows[i][2] for i in range(retain, n)}
    selected, auto = set(), set()
    for _raw, _fn, uid, members in rows:
        is_auto = uid in auto_units
        has_false = any(m.leaf_override is False for m in members)
        has_true = any(m.leaf_override is True for m in members)
        is_sel = False if has_false else (True if has_true else is_auto)
        for m in members:
            if is_auto:
                auto.add(m.node_name)
            if is_sel:
                selected.add(m.node_name)
    return selected, auto


def leaf_ancestors_map(
    order: Sequence[str],
    main_in: Mapping[str, list[str]],
    baseline: Mapping[str, BaselineNodeMetrics],
) -> dict[str, set[str]]:
    anc: dict[str, set[str]] = {}
    for name in order:
        m = baseline.get(name)
        if m is not None and m.is_leaf and m.is_active:
            anc[name] = {name}
            continue
        cur: set[str] = set()
        for src in main_in.get(name, ()):
            cur.update(anc.get(src, ()))
        anc[name] = cur
    return anc


def _classify_bus_outlier(
    name: str,
    leaf_ancestors: set[str],
    selected_leaves: set[str],
    pctx: _PlacementContext,
) -> tuple[bool, bool, str, str | None]:
    """Return ``(is_outlier, is_auto, policy, driver_name)`` for one stageable bus."""
    m = pctx.baseline[name]
    trk = pctx.audio_tracks[name]
    if not m.is_audible or m.is_cancellation_silent or not leaf_ancestors:
        return False, False, "ordinary", None
    sel_anc = sorted(leaf_ancestors & selected_leaves)
    is_pure = bool(sel_anc) and len(sel_anc) == len(leaf_ancestors)
    driver: str | None = sel_anc[0] if sel_anc else None
    is_auto = False
    policy = "ordinary"

    if is_pure:
        is_auto, policy = True, "unrestricted"
    elif sel_anc and m.in_peak_db is not None and m.coherent_leaf_peaks:
        best = max(
            ((m.coherent_leaf_peaks[lf], lf) for lf in sel_anc if lf in m.coherent_leaf_peaks),
            default=(float("-inf"), ""),
        )
        if best[1] and best[0] >= (m.in_peak_db - _MIXED_BUS_DOMINANCE_DB - 1e-9):
            is_auto = True
            driver = best[1]
            policy = "protected" if has_non_trim_inserts(trk, pctx.trim_policy) else "unrestricted"

    ovr = pctx.cfg.bus_outlier_overrides.get(name)
    if ovr is None:
        ovr = pctx.cfg.bus_outlier_overrides.get(name.lower())
    is_sel = False if ovr is False else (True if ovr is True else is_auto)
    if not is_sel:
        return False, is_auto, "ordinary", None
    if pctx.cfg.strict_bus_relaxation:
        return True, is_auto, "strict", driver
    if policy == "ordinary":
        policy = "protected" if has_non_trim_inserts(trk, pctx.trim_policy) else "unrestricted"
    return True, is_auto, policy, driver


def _grid_from_step(min_db: float, max_db: float, step_db: float) -> HostControlGrid:
    if step_db <= 0.0:
        return HostControlGrid(min_db=min_db, max_db=max_db, step_num=1, step_den=10)
    frac = Fraction(step_db).limit_denominator(1000)
    if frac <= 0:
        frac = Fraction(1, 10)
    return HostControlGrid(min_db=min_db, max_db=max_db, step_num=frac.numerator, step_den=frac.denominator)


def _infer_quantize_step(quantize_db: Callable[[float], float] | None, precision_decimals: int) -> float:
    """Detect uniform step size of a custom ``TrimPluginInfo.quantize_db`` callable."""
    default_step = 10.0 ** (-max(1, int(precision_decimals)))
    if quantize_db is None:
        return default_step
    try:
        q0 = float(quantize_db(0.0))
        if not math.isfinite(q0) or abs(q0) > 1e-6:
            return default_step
        for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0):
            if (
                abs(float(quantize_db(step)) - step) <= 1e-6
                and abs(float(quantize_db(step * 2.0)) - step * 2.0) <= 1e-6
                and abs(float(quantize_db(step * 0.45))) <= 1e-6
            ):
                return step
    except Exception:
        pass
    return default_step


def _node_grids(
    is_leaf: bool,
    trim_spec: TrimPluginInfo | None,
    pctx: _PlacementContext,
    *,
    leaf_uses_trim: bool = False,
    fader_floor_db: float | None = None,
) -> tuple[HostControlGrid, HostControlGrid]:
    lim = pctx.limits
    if is_leaf:
        step = (
            pctx.cfg.leaf_quant_step_db
            if (not leaf_uses_trim and pctx.cfg.leaf_quant_step_db >= 0.5)
            else pctx.cfg.fader_step_db
        )
        lo = lim.leaf_trim_min_db if leaf_uses_trim else lim.clip_gain_min_db
        hi = lim.leaf_trim_max_db if leaf_uses_trim else lim.clip_gain_max_db
        pre_grid = _grid_from_step(lo, hi, step)
    elif trim_spec is not None:
        step = _infer_quantize_step(trim_spec.quantize_db, trim_spec.precision_decimals)
        pre_grid = _grid_from_step(trim_spec.min_db, trim_spec.max_db, step)
    else:
        pre_grid = _grid_from_step(-144.0, 24.0, 0.1)
    f_min = lim.fader_min_db if fader_floor_db is None else max(lim.fader_min_db, min(lim.fader_max_db, float(fader_floor_db)))
    fdr_grid = _grid_from_step(f_min, lim.fader_max_db, pctx.cfg.fader_step_db)
    return pre_grid, fdr_grid


def _active_cut_maps(
    decomp: DagCutDecomposition,
    optional_split_applied: bool,
) -> tuple[Mapping[str, int | None], Mapping[str, int]]:
    if optional_split_applied:
        return decomp.in_mandatory_class_by_node, decomp.mandatory_class_by_node
    return decomp.in_cut_by_node, decomp.preferred_cut_by_node


def _assign_cut_display_labels(
    decomp: DagCutDecomposition,
    nodes: Mapping[str, SignalFlowNode],
    stageable_buses: set[str],
    terminal_nodes: set[str],
    post_terminal_nodes: set[str],
    *,
    optional_split_applied: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    """Build stable UI labels ``C0``, ``C0·Pass``, ``C1``, ``C1·Lock``, ``C2``, ``Term``, ``Exempt``."""
    in_map, out_map = _active_cut_maps(decomp, optional_split_applied)
    cut_label_by_key: dict[str, str] = {}
    node_badge: dict[str, str] = {}
    cut_members: dict[str, list[str]] = {}

    for cid in sorted(set(out_map.values())):
        ckey = f"C{cid}"
        cut_label_by_key[ckey] = ckey

    for name, node in nodes.items():
        if name in terminal_nodes:
            node_badge[name] = "Term"
            continue
        if name in post_terminal_nodes:
            node_badge[name] = "Exempt"
            continue
        if node.track_type == "Master":
            node_badge[name] = "—"
            continue
        out_cid = out_map.get(name)
        in_cid = in_map.get(name)
        if out_cid is None:
            node_badge[name] = "—"
            continue
        ckey = f"C{out_cid}"
        cut_members.setdefault(ckey, []).append(name)
        if in_cid is not None and in_cid == out_cid:
            node_badge[name] = f"{ckey}·Lock" if name in stageable_buses else f"{ckey}·Pass"
        else:
            node_badge[name] = ckey
    return cut_label_by_key, node_badge, cut_members


def _leaf_relax_budget(m: BaselineNodeMetrics, is_sel: bool, pctx: _PlacementContext) -> float:
    if (
        not is_sel
        or not pctx.cfg.outlier_relax_enabled
        or not pctx.leaf_band.enabled
        or m.manual_gain_locked
        or m.rms_mode_locked
        or m.baked_locked
        or m.in_peak_db is None
    ):
        return 0.0
    post_pk = m.in_peak_db + m.intrinsic_gain_db
    post_rms = (m.in_rms_db + m.intrinsic_gain_db) if m.in_rms_db is not None else None
    post_tp = (m.in_true_peak_db + m.intrinsic_gain_db) if (m.tp_verified and m.in_true_peak_db is not None) else None
    return compute_relaxation_budget(
        baseline_gain_db=m.intrinsic_gain_db,
        post_peak_db=post_pk,
        post_rms_db=post_rms,
        post_true_peak_db=post_tp,
        target_peak_db=pctx.cfg.target_peak_db,
        target_rms_db=pctx.cfg.target_rms_db,
        max_gain_db=pctx.cfg.max_gain_db,
        policy="unrestricted",
        allow_unverified_sample_fallback=False,
    )


def _pre_fader_print_gain_cap(
    name: str,
    m: BaselineNodeMetrics,
    pctx: _PlacementContext,
) -> float | None:
    """Return max legal pre-fader gain (g_v + x_in) permitted by any pre-fader stem print tap."""
    cap: float | None = None
    for tap in pctx.cfg.stem_print_taps:
        tap_node, tap_pt, tap_lim, tap_tp_lim = _unpack_stem_print_tap(tap)
        if tap_node != name or tap_pt != "pre_fader":
            continue
        if m.in_peak_db is not None:
            lim_g = tap_lim - m.in_peak_db
            cap = lim_g if cap is None else min(cap, lim_g)
        if tap_tp_lim is not None and m.tp_verified and m.in_true_peak_db is not None:
            lim_tp = tap_tp_lim - m.in_true_peak_db
            cap = lim_tp if cap is None else min(cap, lim_tp)
    return cap


def _post_fader_print_caps(name: str, pctx: _PlacementContext) -> tuple[float | None, float | None]:
    """Return tightest ``(sample_peak_cap_db, true_peak_cap_dbtp)`` for post-fader stem print taps."""
    pk_cap: float | None = None
    tp_cap: float | None = None
    for tap in pctx.cfg.stem_print_taps:
        tap_node, tap_pt, tap_lim, tap_tp_lim = _unpack_stem_print_tap(tap)
        if tap_node != name or tap_pt != "post_fader":
            continue
        pk_cap = tap_lim if pk_cap is None else min(pk_cap, tap_lim)
        if tap_tp_lim is not None:
            tp_cap = tap_tp_lim if tp_cap is None else min(tp_cap, tap_tp_lim)
    return pk_cap, tp_cap


def _compute_node_fader_floor(
    m: BaselineNodeMetrics,
    eff_baseline_gain_db: float,
    raw_fdr: float,
    lim: HostGainLimits,
    *,
    enforce_audibility_floor: bool,
) -> float:
    base_floor = max(lim.fader_min_db, lim.leaf_shift_floor_db)
    vca_floor = max(base_floor, base_floor - m.vca_offset_db)
    f_floor = min(raw_fdr, vca_floor)
    if enforce_audibility_floor and m.in_peak_db is not None and m.is_audible:
        aud_floor = (MIN_SIGNAL_DB + 0.1) - (m.in_peak_db + eff_baseline_gain_db + m.vca_offset_db)
        f_floor = max(f_floor, min(raw_fdr, aud_floor))
    return min(f_floor, lim.fader_max_db)


def _effective_leaf_baseline_and_bounds(
    name: str,
    m: BaselineNodeMetrics,
    pctx: _PlacementContext,
) -> tuple[float, float, float, float | None, bool]:
    """Return ``(eff_b, g_lo, g_hi, pf_cap, can_att_print)`` respecting leaf physical pre-gain and print caps."""
    lim = pctx.limits
    pf_cap = _pre_fader_print_gain_cap(name, m, pctx)
    can_att_print = pf_cap is not None and not m.baked_locked and not m.manual_gain_locked
    g_min = lim.leaf_trim_min_db if m.leaf_uses_trim else lim.clip_gain_min_db
    g_max = lim.leaf_trim_max_db if m.leaf_uses_trim else lim.clip_gain_max_db
    g_lo = m.intrinsic_gain_db if m.baked_locked else g_min
    g_hi = m.intrinsic_gain_db if m.baked_locked else (min(g_max, pf_cap) if (can_att_print and pf_cap is not None) else g_max)
    eff_b = m.intrinsic_gain_db if (m.baked_locked or m.manual_gain_locked) else min(m.intrinsic_gain_db, g_hi)
    return eff_b, g_lo, g_hi, pf_cap, can_att_print


def _build_leaf_spec_pair(
    name: str,
    is_sel: bool,
    pctx: _PlacementContext,
    *,
    is_canonical_scorer: bool = True,
    budget_override: float | None = None,
) -> tuple[CoupledNodeSpec, DiscreteNodeSpec]:
    m = pctx.baseline[name]
    lim = pctx.limits
    band = pctx.leaf_band
    out_cut = pctx.decomp.preferred_cut_by_node.get(name, 0)
    mand_out = pctx.decomp.mandatory_class_by_node.get(name, 0)
    if pctx.cfg.lock_leaves:
        lp = m.locked_pre_gain_db if m.locked_pre_gain_db is not None else m.ref_pre_gain_db
        lf = m.locked_fader_db if m.locked_fader_db is not None else m.ref_fader_db
        is_neutral_lock = (abs(lp - m.ref_pre_gain_db) <= 1e-9 and abs(lf - m.ref_fader_db) <= 1e-9)
        ref_pre_g = HostControlGrid(lp, lp, explicit_values=(lp,))
        ref_fdr_g = HostControlGrid(lf, lf, explicit_values=(lf,))
        cs = CoupledNodeSpec(
            node_id=name, in_cut=None, out_cut=out_cut,
            baseline_gain_db=lp, raw_fader_db=lf, ceiling_db=lim.fader_max_db,
            pre_gain_min_db=lp, pre_gain_max_db=lp,
            fader_min_db=lf, fader_max_db=lf, preferred_fader_max_db=lf,
            scoring=False, is_passthrough=is_neutral_lock,
        )
        ds = DiscreteNodeSpec(
            node_id=name, in_cut=None, out_cut=out_cut, mandatory_in_class=None, mandatory_out_class=mand_out,
            reference_pre_gain_db=m.ref_pre_gain_db, reference_fader_db=m.ref_fader_db,
            baseline_gain_db=lp, raw_fader_db=lf, ceiling_db=lim.fader_max_db,
            pre_grid=ref_pre_g, fader_grid=ref_fdr_g, preferred_fader_max_db=lf,
            fixed_fader_db=lf, scoring=False, is_passthrough=is_neutral_lock,
        )
        return cs, ds

    raw_budget = _leaf_relax_budget(m, is_sel, pctx) if budget_override is None else budget_override
    eff_b, g_lo, g_hi, pf_cap, can_att_print = _effective_leaf_baseline_and_bounds(name, m, pctx)
    budget = min(raw_budget, max(0.0, g_hi - eff_b)) if not m.baked_locked else raw_budget
    pref_cont = min(
        (band.outlier_planning_db if budget > 1e-9 else band.outlier_preference_db) if is_sel else band.normal_planning_db,
        lim.fader_max_db,
    )
    pref_disc = min(band.outlier_preference_db if is_sel else band.normal_planning_db, lim.fader_max_db)
    raw_fdr = m.ref_fader_db + m.ref_pre_gain_db - eff_b
    f_floor = _compute_node_fader_floor(m, eff_b, raw_fdr, lim, enforce_audibility_floor=True)
    pre_grid, fdr_grid = _node_grids(True, None, pctx, leaf_uses_trim=m.leaf_uses_trim, fader_floor_db=f_floor)
    if m.baked_locked:
        pre_grid = HostControlGrid(0.0, 0.0, explicit_values=(0.0,))
    elif can_att_print and pf_cap is not None and g_hi < pre_grid.max_db:
        pre_grid = replace(pre_grid, max_db=max(pre_grid.min_db, g_hi))
    scored = (not is_sel) and is_canonical_scorer
    cspec = CoupledNodeSpec(
        node_id=name, in_cut=None, out_cut=out_cut,
        baseline_gain_db=eff_b, raw_fader_db=raw_fdr, ceiling_db=lim.fader_max_db,
        pre_gain_min_db=g_lo, pre_gain_max_db=g_hi,
        fader_min_db=f_floor, fader_max_db=lim.fader_max_db, preferred_fader_max_db=pref_cont,
        relaxation_budget_db=budget, scoring=scored, shared_relax_group=m.leaf_group_id,
    )
    dspec = DiscreteNodeSpec(
        node_id=name, in_cut=None, out_cut=out_cut, mandatory_in_class=None, mandatory_out_class=mand_out,
        reference_pre_gain_db=m.ref_pre_gain_db, reference_fader_db=m.ref_fader_db,
        baseline_gain_db=eff_b, raw_fader_db=raw_fdr, ceiling_db=lim.fader_max_db,
        pre_grid=pre_grid, fader_grid=fdr_grid, preferred_fader_max_db=pref_disc,
        relaxation_budget_db=budget, scoring=scored, linked_group_id=m.leaf_group_id,
    )
    return cspec, dspec


def _build_bus_spec_pair(
    name: str,
    trim_spec: TrimPluginInfo,
    is_out: bool,
    policy: str,
    pctx: _PlacementContext,
) -> tuple[CoupledNodeSpec, DiscreteNodeSpec]:
    m = pctx.baseline[name]
    lim = pctx.limits
    band = pctx.bus_band
    ovr = pctx.cfg.bus_fader_overrides.get(name.lower())
    has_ovr = ovr is not None and math.isfinite(ovr)
    budget = 0.0
    if (
        is_out and pctx.cfg.outlier_relax_enabled and band.enabled
        and policy in ("unrestricted", "protected")
        and not m.is_cancellation_silent and not has_ovr and m.in_peak_db is not None
    ):
        post_pk = m.in_peak_db + m.intrinsic_gain_db
        post_rms = (m.in_rms_db + m.intrinsic_gain_db) if m.in_rms_db is not None else None
        post_tp = (m.in_true_peak_db + m.intrinsic_gain_db) if (m.tp_verified and m.in_true_peak_db is not None) else None
        budget = compute_relaxation_budget(
            baseline_gain_db=m.intrinsic_gain_db, post_peak_db=post_pk,
            post_rms_db=post_rms, post_true_peak_db=post_tp,
            target_peak_db=pctx.cfg.target_peak_db, target_rms_db=pctx.cfg.target_rms_db,
            max_gain_db=pctx.cfg.max_gain_db, policy=policy, allow_unverified_sample_fallback=False,
        )
    pf_cap = _pre_fader_print_gain_cap(name, m, pctx)
    eff_b = min(m.intrinsic_gain_db, pf_cap) if pf_cap is not None else m.intrinsic_gain_db
    if pf_cap is not None:
        budget = min(budget, max(0.0, pf_cap - eff_b))
    raw_fdr = m.ref_fader_db + m.ref_pre_gain_db - eff_b
    f_floor = _compute_node_fader_floor(m, eff_b, raw_fdr, lim, enforce_audibility_floor=False)
    pref_hi = min(band.outlier_preference_db if is_out else band.normal_target_db, lim.fader_max_db)
    in_cut = pctx.decomp.in_cut_by_node.get(name)
    out_cut = pctx.decomp.preferred_cut_by_node.get(name, 0)
    mand_in = pctx.decomp.in_mandatory_class_by_node.get(name)
    mand_out = pctx.decomp.mandatory_class_by_node.get(name, 0)
    scored = (not is_out) and (not has_ovr) and (not m.is_cancellation_silent)
    pre_grid, fdr_grid = _node_grids(False, trim_spec, pctx, fader_floor_db=f_floor)
    eff_f_lo, eff_f_hi, eff_pref = (
        (-144.0, 144.0, 144.0) if has_ovr else (f_floor, lim.fader_max_db, pref_hi)
    )
    if has_ovr:
        fdr_grid = _grid_from_step(-144.0, 144.0, pctx.cfg.fader_step_db)

    cspec = CoupledNodeSpec(
        node_id=name, in_cut=in_cut, out_cut=out_cut,
        baseline_gain_db=eff_b, raw_fader_db=raw_fdr, ceiling_db=eff_f_hi,
        pre_gain_min_db=trim_spec.min_db, pre_gain_max_db=trim_spec.max_db,
        fader_min_db=eff_f_lo, fader_max_db=eff_f_hi, preferred_fader_max_db=eff_pref,
        relaxation_budget_db=budget, scoring=scored,
    )
    dspec = DiscreteNodeSpec(
        node_id=name, in_cut=in_cut, out_cut=out_cut,
        mandatory_in_class=mand_in, mandatory_out_class=mand_out,
        reference_pre_gain_db=m.ref_pre_gain_db, reference_fader_db=m.ref_fader_db,
        baseline_gain_db=eff_b, raw_fader_db=raw_fdr, ceiling_db=eff_f_hi,
        pre_grid=pre_grid, fader_grid=fdr_grid, preferred_fader_max_db=eff_pref,
        relaxation_budget_db=budget, scoring=scored,
    )
    return cspec, dspec


def _downstream_fixed_gains(
    order: Sequence[str],
    main_out: Mapping[str, list[str]],
    baseline: Mapping[str, BaselineNodeMetrics],
    stageable_trims: Mapping[str, TrimPluginInfo],
    terminal_trims: Mapping[str, TrimPluginInfo],
) -> dict[str, float]:
    """Return max fixed downstream gain (pre+fader+VCA) from each node to any sink."""
    down: dict[str, float] = {}
    for nm in reversed(order):
        outs = main_out.get(nm, ())
        if not outs:
            down[nm] = 0.0
            continue
        vals: list[float] = []
        for nxt in outs:
            if nxt in stageable_trims or nxt in terminal_trims:
                vals.append(0.0)
            else:
                bm = baseline[nxt]
                nxt_g = bm.ref_pre_gain_db + bm.ref_fader_db + bm.vca_offset_db
                vals.append(nxt_g + down.get(nxt, 0.0))
        down[nm] = max(vals) if vals else 0.0
    return down


def _terminal_protected_nodes(
    order: Sequence[str],
    main_in: Mapping[str, list[str]],
    terminal_trims: Mapping[str, TrimPluginInfo],
) -> set[str]:
    """Return nodes whose EVERY active incoming path passes through a staged terminal."""
    prot: set[str] = set()
    for nm in order:
        if nm in terminal_trims:
            prot.add(nm)
            continue
        preds = main_in.get(nm, ())
        if preds and all(p in prot for p in preds):
            prot.add(nm)
    return prot


def _collect_cut_caps(
    pctx: _PlacementContext,
    terminal_trims: Mapping[str, TrimPluginInfo],
    stageable_trims: Mapping[str, TrimPluginInfo],
    main_in: Mapping[str, list[str]],
    main_out: Mapping[str, list[str]],
    down_gains: Mapping[str, float],
    *,
    use_mandatory: bool = False,
) -> dict[int, float]:
    """Compute per-sink dry-output, terminal-rail, and pre-/post-fader print upper caps per cut."""
    in_map, out_map = _active_cut_maps(pctx.decomp, use_mandatory)
    caps: dict[int, float] = {}

    def _cap(cid: int | None, lim: float) -> None:
        if cid is not None and math.isfinite(lim):
            caps[cid] = min(caps.get(cid, float("inf")), lim)

    prot = _terminal_protected_nodes(pctx.order, main_in, terminal_trims)
    for tname, tspec in terminal_trims.items():
        tm = pctx.baseline[tname]
        if not tm.is_active or not tm.is_audible or tm.is_cancellation_silent or tm.out_peak_db is None:
            continue
        dg = down_gains.get(tname, 0.0)
        in_cid = in_map.get(tname)
        if tm.in_peak_db is not None:
            _cap(in_cid, DRY_OUTPUT_PEAK_CAP_DB - (tm.in_peak_db + tspec.min_db + tm.ref_fader_db + tm.vca_offset_db + dg))
        if tm.tp_verified and tm.in_true_peak_db is not None:
            _cap(in_cid, DRY_OUTPUT_TRUE_PEAK_CAP_DBTP - (tm.in_true_peak_db + tspec.min_db + tm.ref_fader_db + tm.vca_offset_db + dg))

    for name in pctx.order:
        m = pctx.baseline[name]
        if not m.is_active or not m.is_audible or m.is_cancellation_silent:
            continue
        if not main_out.get(name) and name not in prot:
            cid = out_map.get(name)
            if m.out_peak_db is not None:
                _cap(cid, DRY_OUTPUT_PEAK_CAP_DB - m.out_peak_db)
            if m.tp_verified and m.out_true_peak_db is not None:
                _cap(cid, DRY_OUTPUT_TRUE_PEAK_CAP_DBTP - m.out_true_peak_db)

    for tap in pctx.cfg.stem_print_taps:
        tap_node, tap_point, tap_cap, tap_tp_cap = _unpack_stem_print_tap(tap)
        tap_m = pctx.baseline.get(tap_node)
        if tap_m is None or not tap_m.is_active or not tap_m.is_audible or tap_m.is_cancellation_silent:
            continue
        if tap_point == "post_fader":
            if tap_m.out_peak_db is None:
                continue
            if tap_node in terminal_trims:
                tspec = terminal_trims[tap_node]
                in_cid = in_map.get(tap_node)
                post_self = tap_m.ref_fader_db + tap_m.vca_offset_db
                if tap_m.in_peak_db is not None:
                    _cap(in_cid, tap_cap - (tap_m.in_peak_db + tspec.min_db + post_self))
                if tap_tp_cap is not None and tap_m.tp_verified and tap_m.in_true_peak_db is not None:
                    _cap(in_cid, tap_tp_cap - (tap_m.in_true_peak_db + tspec.min_db + post_self))
            else:
                cid = out_map.get(tap_node)
                if tap_m.out_peak_db is not None:
                    _cap(cid, tap_cap - tap_m.out_peak_db)
                if tap_tp_cap is not None and tap_m.tp_verified and tap_m.out_true_peak_db is not None:
                    _cap(cid, tap_tp_cap - tap_m.out_true_peak_db)
        elif tap_point == "pre_fader" and (not tap_m.is_leaf):
            tspec_opt = stageable_trims.get(tap_node) or terminal_trims.get(tap_node)
            in_cid = in_map.get(tap_node)
            if in_cid is None:
                in_cid = out_map.get(tap_node)
            min_pre = tspec_opt.min_db if tspec_opt is not None else tap_m.ref_pre_gain_db
            if tap_m.in_peak_db is not None:
                _cap(in_cid, tap_cap - (tap_m.in_peak_db + min_pre))
            if tap_tp_cap is not None and tap_m.tp_verified and tap_m.in_true_peak_db is not None:
                _cap(in_cid, tap_tp_cap - (tap_m.in_true_peak_db + min_pre))
    return caps


def _classify_trims_and_fixed(
    order: Sequence[str],
    audio_tracks: Mapping[str, MixerTrack],
    nodes: Mapping[str, SignalFlowNode],
    baseline: Mapping[str, BaselineNodeMetrics],
    *,
    terminal_sets: tuple[set[str], set[str]],
    trim_policy: TrimPolicyConfig,
    has_trim_capability: bool,
    cfg: DagPlacementConfig,
) -> tuple[dict[str, TrimPluginInfo], dict[str, TrimPluginInfo], set[str]]:
    terminal_nodes, post_terminal_nodes = terminal_sets
    stageable: dict[str, TrimPluginInfo] = {}
    terminals: dict[str, TrimPluginInfo] = {}
    fixed: set[str] = set()
    for name in order:
        m = baseline[name]
        if m.is_leaf:
            continue
        trk, node = audio_tracks[name], nodes[name]
        if (
            name in post_terminal_nodes or trk.track_type == "Master"
            or not cfg.stage_bus_faders or not m.is_active
            or (not m.is_audible and not m.is_cancellation_silent)
        ):
            fixed.add(name)
            continue
        is_term = name in terminal_nodes
        eff_target = min(m.ref_pre_gain_db, m.intrinsic_gain_db) if (is_term and cfg.attenuate_only) else m.intrinsic_gain_db
        needed = norm_zero(round(eff_target - m.ref_pre_gain_db, 1))
        if abs(needed) < 0.05 and has_trim_capability and (is_term or has_non_trim_inserts(trk, trim_policy)):
            insp = inspect_track_slot1(trk, trim_policy)
            if insp.status in ("empty", "supported_trim", "native_pre_slot_a"):
                needed = -1.0
        dec = evaluate_bus_slot1_trim(
            trk, trim_policy,
            is_terminal=is_term,
            is_post_terminal=(name in post_terminal_nodes),
            needed_trim_db=needed,
            has_trim_capability=has_trim_capability,
        )
        if dec.action == "blocked":
            node.slot_a_blocked_error = dec.blocked_reason
            fixed.add(name)
            continue
        if dec.action == "skip" or dec.trim_info is None:
            fixed.add(name)
            continue
        info = dec.trim_info
        node.slot_a_trim_id = info.plugin_id
        node.slot_a_trim_plugin = info.plugin_name
        node.slot_a_trim_auto_insert = dec.auto_insert
        node.slot_a_trim_replace = dec.replace_existing
        node.slot_a_trim_replaced_plugin = dec.replaced_plugin_name or None
        node.slot_a_trim_min_db = info.min_db
        node.slot_a_trim_max_db = info.max_db
        node.slot_a_trim_precision = max(1, int(info.precision_decimals))
        if name in terminal_nodes:
            terminals[name] = info
        else:
            stageable[name] = info
    return stageable, terminals, fixed


def _floor_to_trim_grid(limit_db: float, trim_spec: TrimPluginInfo) -> float:
    prec = max(1, int(trim_spec.precision_decimals))
    step = _infer_quantize_step(trim_spec.quantize_db, prec)
    floored = math.floor((limit_db + _SAFETY_EPS_DB) / step) * step
    floored = max(trim_spec.min_db, min(trim_spec.max_db, floored))
    if trim_spec.quantize_db is not None:
        q = float(trim_spec.quantize_db(floored))
        if math.isfinite(q):
            if q > limit_db + _SAFETY_EPS_DB:
                q2 = float(trim_spec.quantize_db(max(trim_spec.min_db, floored - step)))
                if math.isfinite(q2):
                    q = q2
            return norm_zero(max(trim_spec.min_db, min(trim_spec.max_db, q)))
    return norm_zero(round(floored, max(prec, 4)))


def _evaluate_terminal_trim(
    m: BaselineNodeMetrics,
    trim_spec: TrimPluginInfo,
    in_pot: float,
    *,
    downstream_gain_db: float = 0.0,
    attenuate_only: bool = True,
    pre_fader_print_cap_db: float | None = None,
    post_fader_print_caps: tuple[float | None, float | None] = (None, None),
    post_output_live: bool = True,
) -> tuple[float, float]:
    if m.is_cancellation_silent or not m.is_audible or m.in_peak_db is None:
        return m.ref_pre_gain_db, in_pot
    desired_target = min(m.ref_pre_gain_db, m.intrinsic_gain_db - in_pot) if attenuate_only else (m.intrinsic_gain_db - in_pot)
    safety_cap = float("inf")
    if post_output_live:
        post_shift = m.ref_fader_db + m.vca_offset_db + downstream_gain_db
        safety_cap = DRY_OUTPUT_PEAK_CAP_DB - (m.in_peak_db + in_pot + post_shift)
        if m.tp_verified and m.in_true_peak_db is not None:
            safety_cap = min(safety_cap, DRY_OUTPUT_TRUE_PEAK_CAP_DBTP - (m.in_true_peak_db + in_pot + post_shift))
        post_pk_cap, post_tp_cap = post_fader_print_caps
        post_self = m.ref_fader_db + m.vca_offset_db
        if post_pk_cap is not None:
            safety_cap = min(safety_cap, post_pk_cap - (m.in_peak_db + in_pot + post_self))
        if post_tp_cap is not None and m.tp_verified and m.in_true_peak_db is not None:
            safety_cap = min(safety_cap, post_tp_cap - (m.in_true_peak_db + in_pot + post_self))
    if pre_fader_print_cap_db is not None:
        safety_cap = min(safety_cap, pre_fader_print_cap_db - in_pot)
    desired = min(desired_target, safety_cap)
    clamped = max(trim_spec.min_db, min(trim_spec.max_db, desired))
    if trim_spec.quantize_db is not None:
        q = float(trim_spec.quantize_db(clamped))
        written = norm_zero(max(trim_spec.min_db, min(trim_spec.max_db, q if math.isfinite(q) else clamped)))
    else:
        written = norm_zero(round(clamped, max(1, int(trim_spec.precision_decimals))))
    if written > safety_cap + _SAFETY_EPS_DB:
        written = _floor_to_trim_grid(safety_cap, trim_spec)
    return written, in_pot + (written - m.ref_pre_gain_db)


def _stamp_controlled_bus_fields(
    node: SignalFlowNode,
    m: BaselineNodeMetrics,
    ctrl: NodeRoundingAccounting,
    pctx: _PlacementContext,
    is_out: bool,
) -> None:
    t_written = norm_zero(round(ctrl.pre_gain_db, max(1, node.slot_a_trim_precision)))
    f_written = norm_zero(round(ctrl.fader_db, 2))
    ovr = pctx.cfg.bus_fader_overrides.get(node.track_name.lower())
    has_ovr = ovr is not None and math.isfinite(ovr)
    if (
        node.slot_a_trim_auto_insert
        and not has_ovr
        and abs(t_written - m.ref_pre_gain_db) < 1e-4
        and abs(f_written - m.ref_fader_db) < 1e-4
    ):
        node.slot_a_trim_auto_insert = False
        node.slot_a_trim_id = None
        node.slot_a_trim_plugin = None
        node.staged = False
        node.staging_strategy = "none"
        node.auto_trim_db = node.recommended_trim_db = m.ref_pre_gain_db
        node.auto_fader_db = node.recommended_fader_db = norm_zero(round(m.ref_fader_db, 2))
        node.is_overridden = False
        node.net_gain_delta_db = 0.0
    else:
        node.staged = True
        node.staging_strategy = "trim_and_fader"
        node.auto_trim_db = node.recommended_trim_db = t_written
        node.auto_fader_db = f_written
        if has_ovr and ovr is not None:
            clamped_ovr = norm_zero(round(max(pctx.limits.fader_min_db, min(pctx.limits.fader_max_db, float(ovr))), 2))
            node.recommended_fader_db = clamped_ovr
            node.is_overridden = True
        else:
            node.recommended_fader_db = node.auto_fader_db
            node.is_overridden = False
        node.net_gain_delta_db = norm_zero(
            round((node.recommended_trim_db - m.ref_pre_gain_db) + (node.recommended_fader_db - m.ref_fader_db), 2)
        )
    bus_ovr = pctx.cfg.bus_outlier_overrides.get(node.track_name.lower())
    node.is_rebalance_outlier = bool(
        bus_ovr is True
        or (is_out and (ctrl.relaxation_db > 1e-9 or node.recommended_fader_db > pctx.bus_band.normal_target_db + 1e-9))
    )


def _is_stamped_output_live(
    node: SignalFlowNode,
    m: BaselineNodeMetrics,
    eff_fdr: float,
    out_shift: float,
    limits: HostGainLimits,
) -> bool:
    if node.is_muted or node.is_inactive or m.is_pan_silent:
        return False
    if eff_fdr <= limits.parallel_inf_db or node.vca_offset_db <= limits.parallel_inf_db:
        return False
    return db_to_lin(out_shift, limits) > 0.0


def _stamp_node_levels(
    node: SignalFlowNode,
    m: BaselineNodeMetrics,
    gains: tuple[float, float, float],
    limits: HostGainLimits,
    *,
    post_tp_as_primary: bool = False,
) -> tuple[float | None, float | None, float | None, float | None]:
    if m.in_peak_db is None:
        return None, None, None, None
    in_shift, eff_pre, eff_fdr = gains
    in_pk = m.in_peak_db + in_shift
    in_rms = (m.in_rms_db + in_shift) if m.in_rms_db is not None else None
    ins_pk = in_pk + eff_pre
    ins_rms = (in_rms + eff_pre) if in_rms is not None else None
    node.pre_insert_peak_db = round(in_pk, 2)
    node.pre_insert_rms_db = round(in_rms, 2) if in_rms is not None else None
    node.pre_fader_peak_db = round(ins_pk, 2)
    node.pre_fader_rms_db = round(ins_rms, 2) if ins_rms is not None else None
    pre_tp = (m.in_true_peak_db + in_shift + eff_pre) if (m.tp_verified and m.in_true_peak_db is not None) else None
    node.pre_fader_true_peak_db = round(pre_tp, 2) if pre_tp is not None else None
    out_shift = eff_pre + eff_fdr + node.vca_offset_db
    if not _is_stamped_output_live(node, m, eff_fdr, out_shift, limits):
        node.post_fader_peak_db = node.post_fader_rms_db = node.post_fader_true_peak_db = None
        node.true_peak_db = None if post_tp_as_primary else node.pre_fader_true_peak_db
        return ins_pk, None, pre_tp, None
    out_pk = ins_pk + eff_fdr + node.vca_offset_db
    out_rms = (ins_rms + eff_fdr + node.vca_offset_db) if ins_rms is not None else None
    post_tp = (pre_tp + eff_fdr + node.vca_offset_db) if pre_tp is not None else None
    node.post_fader_peak_db = round(out_pk, 2)
    node.post_fader_rms_db = round(out_rms, 2) if out_rms is not None else None
    node.post_fader_true_peak_db = round(post_tp, 2) if post_tp is not None else None
    node.true_peak_db = node.post_fader_true_peak_db if post_tp_as_primary else node.pre_fader_true_peak_db
    return ins_pk, out_pk, pre_tp, post_tp


def _stamp_controlled_node(
    node: SignalFlowNode,
    m: BaselineNodeMetrics,
    ctrl: NodeRoundingAccounting,
    in_shift: float,
    pctx: _PlacementContext,
    meta: tuple[bool, bool, str, str | None],
) -> tuple[float | None, float | None, float | None, float | None]:
    is_out, is_auto, pol, drv = meta
    if m.is_leaf:
        if m.baked_locked:
            node.clip_gain_db = 0.0
            node.leaf_trim_db = 0.0
        elif m.leaf_uses_trim:
            node.clip_gain_db = 0.0
            node.leaf_trim_db = norm_zero(round(ctrl.pre_gain_db, 2))
        else:
            node.clip_gain_db = norm_zero(round(ctrl.pre_gain_db, 2))
            node.leaf_trim_db = 0.0
        node.recommended_fader_db = norm_zero(round(ctrl.fader_db, 2))
        node.auto_fader_db = node.recommended_fader_db
        node.net_gain_delta_db = norm_zero(
            round(node.baked_gain_db + node.clip_gain_db + node.leaf_trim_db + node.recommended_fader_db, 2)
        )
        node.is_rebalance_outlier = bool(
            is_out and (
                not is_auto
                or m.leaf_override is True
                or ctrl.relaxation_db > 1e-9
                or ctrl.fader_db > pctx.leaf_band.normal_target_db + 1e-9
            )
        )
    else:
        _stamp_controlled_bus_fields(node, m, ctrl, pctx, is_out)

    eff_pre = (
        node.recommended_trim_db
        if not m.is_leaf
        else (0.0 if m.baked_locked else (node.leaf_trim_db if m.leaf_uses_trim else node.clip_gain_db))
    )
    eff_fdr = node.recommended_fader_db if not m.is_leaf else ctrl.fader_db
    node.classification = m.classification
    node.governing = m.governing if (m.is_leaf or node.staged) else None
    node.is_transient = (m.governing == "Peak")
    node.is_auto_outlier = is_auto
    node.relaxation_policy = pol
    node.outlier_driver = drv
    node.relaxation_db = round(ctrl.relaxation_db, 3)
    node.unrelaxed_pre_gain_db = round(m.intrinsic_gain_db - in_shift, 3)
    node.quantization_attenuation_db = round(ctrl.quantization_attenuation_db, 3)
    node.ride_room_shortfall_db = round(ctrl.ride_room_shortfall_db, 3)
    node.gain_rounding_error_db = round(ctrl.gain_rounding_error_db, 3)
    node.ride_room_available_db = round(pctx.limits.fader_max_db - eff_fdr, 2)
    return _stamp_node_levels(node, m, (in_shift, eff_pre, eff_fdr), pctx.limits, post_tp_as_primary=False)


def _resolve_bus_override_fader(name: str, ref_fader: float, pctx: _PlacementContext) -> tuple[float, bool]:
    ovr = pctx.cfg.bus_fader_overrides.get(name.lower())
    if ovr is None or not math.isfinite(ovr):
        return norm_zero(float(ref_fader)), False
    return norm_zero(round(max(pctx.limits.fader_min_db, min(pctx.limits.fader_max_db, float(ovr))), 2)), True


def _stamp_terminal_node(
    node: SignalFlowNode,
    m: BaselineNodeMetrics,
    term_decision: tuple[float, float, bool, float],
    limits: HostGainLimits,
    *,
    rec_fdr: float,
    is_ovr: bool,
) -> tuple[float | None, float | None, float | None, float | None]:
    eff_written, eff_out_pot, elided, in_shift = term_decision
    fdr_delta = (rec_fdr - m.ref_fader_db) if is_ovr else 0.0
    if elided:
        node.slot_a_trim_auto_insert = False
        node.slot_a_trim_id = None
        node.slot_a_trim_plugin = None
        node.staged, node.staging_strategy = False, "none"
        node.auto_trim_db = node.recommended_trim_db = m.ref_pre_gain_db
    else:
        node.staged, node.staging_strategy = True, "trim_only"
        node.auto_trim_db = node.recommended_trim_db = eff_written
    node.governing, node.is_transient = (m.governing if node.staged else None), (m.governing == "Peak")
    node.auto_fader_db = norm_zero(float(m.ref_fader_db))
    node.recommended_fader_db, node.is_overridden = rec_fdr, is_ovr
    node.net_gain_delta_db = norm_zero(round((eff_written - m.ref_pre_gain_db) + fdr_delta, 2))
    node.cut_potential_db = round(eff_out_pot + fdr_delta, 3)
    return _stamp_node_levels(node, m, (in_shift, eff_written, rec_fdr), limits, post_tp_as_primary=True)


def _stamp_passive_or_terminal(
    node: SignalFlowNode,
    m: BaselineNodeMetrics,
    term_decision: tuple[float, float, bool, float] | None,
    in_shift: float,
    out_shift: float,
    pctx: _PlacementContext,
    *,
    fader_only_db: float | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    node.classification = m.classification
    rec_fdr, is_ovr = _resolve_bus_override_fader(node.track_name, m.ref_fader_db, pctx)
    if term_decision is not None:
        return _stamp_terminal_node(node, m, term_decision, pctx.limits, rec_fdr=rec_fdr, is_ovr=is_ovr)
    if fader_only_db is not None and not m.is_leaf:
        node.staged = True
        node.staging_strategy = "fader_only"
        node.auto_fader_db = fader_only_db
        node.recommended_fader_db = rec_fdr if is_ovr else fader_only_db
        node.is_overridden = is_ovr
        node.governing = m.governing
        node.is_transient = (m.governing == "Peak")
        fdr_delta = node.recommended_fader_db - m.ref_fader_db
        node.net_gain_delta_db = norm_zero(round(fdr_delta, 2))
    else:
        fdr_delta = (rec_fdr - m.ref_fader_db) if is_ovr else 0.0
        if is_ovr and node.track_type != "Master":
            node.auto_fader_db, node.recommended_fader_db = norm_zero(float(m.ref_fader_db)), rec_fdr
            node.is_overridden, node.net_gain_delta_db = True, norm_zero(round(fdr_delta, 2))
    if m.is_leaf and (m.is_skipped or m.is_noise_floor):
        node.clip_gain_db = norm_zero(round(m.ref_pre_gain_db, 2)) if not m.leaf_uses_trim else 0.0
        node.leaf_trim_db = norm_zero(round(m.ref_pre_gain_db, 2)) if m.leaf_uses_trim else 0.0
        node.recommended_fader_db = node.auto_fader_db = norm_zero(round(m.ref_fader_db, 2))
        node.net_gain_delta_db = 0.0
    if m.in_peak_db is None:
        return None, None, None, None
    in_pk = m.in_peak_db + in_shift
    in_rms = (m.in_rms_db + in_shift) if m.in_rms_db is not None else None
    ins_pk = in_pk + m.ref_pre_gain_db
    ins_rms = (in_rms + m.ref_pre_gain_db) if in_rms is not None else None
    eff_fdr = node.recommended_fader_db if (fader_only_db is not None and not m.is_leaf) else rec_fdr
    eff_out_shift = out_shift + fdr_delta if (is_ovr and fader_only_db is None) else out_shift
    node.pre_insert_peak_db, node.pre_insert_rms_db = round(in_pk, 2), (round(in_rms, 2) if in_rms is not None else None)
    node.pre_fader_peak_db, node.pre_fader_rms_db = round(ins_pk, 2), (round(ins_rms, 2) if ins_rms is not None else None)
    pre_tp = (m.in_true_peak_db + in_shift + m.ref_pre_gain_db) if (m.tp_verified and m.in_true_peak_db is not None) else None
    node.pre_fader_true_peak_db = round(pre_tp, 2) if pre_tp is not None else None
    out_live = _is_stamped_output_live(node, m, eff_fdr, m.ref_pre_gain_db + eff_fdr + node.vca_offset_db, pctx.limits)
    if not out_live or (m.out_peak_db is None and not is_ovr and fader_only_db is None):
        node.post_fader_peak_db = node.post_fader_rms_db = node.post_fader_true_peak_db = None
        node.true_peak_db = None if node.track_type == "Master" else node.pre_fader_true_peak_db
        return ins_pk, None, pre_tp, None
    out_pk = (m.out_peak_db + eff_out_shift) if m.out_peak_db is not None else (ins_pk + eff_fdr + node.vca_offset_db)
    out_rms = (m.out_rms_db + eff_out_shift) if m.out_rms_db is not None else ((ins_rms + eff_fdr + node.vca_offset_db) if ins_rms is not None else None)
    node.post_fader_peak_db, node.post_fader_rms_db = round(out_pk, 2), (round(out_rms, 2) if out_rms is not None else None)
    post_tp = (
        (m.out_true_peak_db + eff_out_shift)
        if (m.tp_verified and m.out_true_peak_db is not None)
        else ((pre_tp + eff_fdr + node.vca_offset_db) if pre_tp is not None else None)
    )
    node.post_fader_true_peak_db = round(post_tp, 2) if post_tp is not None else None
    node.true_peak_db = node.post_fader_true_peak_db if node.track_type == "Master" else node.pre_fader_true_peak_db
    return ins_pk, out_pk, pre_tp, post_tp


def _compute_taper_health_summary(
    nodes: Mapping[str, SignalFlowNode],
    baseline: Mapping[str, BaselineNodeMetrics],
    selected_leaves: set[str],
    active_leaf_set: set[str],
    leaf_band: DawHeadroomBand,
) -> dict[str, Any]:
    """Compute logical-unit Taper Health (§4.3) counting each linked group once."""
    unit_members: dict[str, list[str]] = {}
    for name in sorted(active_leaf_set):
        m = baseline.get(name)
        if m is None or m.is_skipped or m.is_noise_floor:
            continue
        uid = f"group:{m.leaf_group_id}" if m.leaf_group_id else f"track:{name}"
        unit_members.setdefault(uid, []).append(name)

    bulk_faders: list[float] = []
    outlier_names: list[str] = []
    for _uid, mems in sorted(unit_members.items()):
        is_out = any(nm in selected_leaves or nodes[nm].is_rebalance_outlier for nm in mems)
        if is_out:
            outlier_names.extend(mems)
        else:
            bulk_faders.append(max(float(nodes[nm].recommended_fader_db) for nm in mems))

    low_db = -HUBER_NEG_KNEE_DB
    high_db = round(leaf_band.normal_target_db, 2)
    if not bulk_faders:
        return {
            "unit_count": 0, "median_fader_db": None, "mean_abs_fader_db": None,
            "comfort_band_pct": None, "comfort_band_low_db": low_db, "comfort_band_high_db": high_db,
            "outlier_count": len(outlier_names), "outlier_tracks": outlier_names,
        }
    med = float(statistics.median(bulk_faders))
    mean_abs = sum(abs(f) for f in bulk_faders) / len(bulk_faders)
    in_band = sum(1 for f in bulk_faders if (low_db - 1e-9) <= f <= (high_db + 1e-9))
    return {
        "unit_count": len(bulk_faders),
        "median_fader_db": round(med, 2),
        "mean_abs_fader_db": round(mean_abs, 2),
        "comfort_band_pct": round(100.0 * in_band / len(bulk_faders), 1),
        "comfort_band_low_db": low_db,
        "comfort_band_high_db": high_db,
        "outlier_count": len(outlier_names),
        "outlier_tracks": outlier_names,
    }


def _apply_all_outlier_proxy_scoring(
    coupled: list[CoupledNodeSpec],
    discrete: list[DiscreteNodeSpec],
    canonical_leaf_names: set[str],
    overridden_buses: set[str],
) -> tuple[list[CoupledNodeSpec], list[DiscreteNodeSpec]]:
    """Apply §2.7 raw-fader proxy scoring on any non-terminal cut whose eligible units are all outliers."""
    scored_cuts = {c.out_cut for c in coupled if c.scoring}
    candidate_cuts = {c.out_cut for c in coupled if not c.is_passthrough and not c.is_trim_only_terminal}
    empty_cuts = candidate_cuts - scored_cuts
    if not empty_cuts:
        return coupled, discrete
    c_out: list[CoupledNodeSpec] = []
    for c in coupled:
        promote = (
            c.out_cut in empty_cuts
            and not c.is_passthrough
            and not c.is_trim_only_terminal
            and c.node_id not in overridden_buses
            and (c.shared_relax_group is None or c.node_id in canonical_leaf_names)
        )
        c_out.append(replace(c, scoring=True) if promote else c)
    d_out: list[DiscreteNodeSpec] = []
    for d in discrete:
        promote = (
            d.out_cut in empty_cuts
            and not d.is_passthrough
            and d.node_id not in overridden_buses
            and (d.linked_group_id is None or d.node_id in canonical_leaf_names)
        )
        d_out.append(replace(d, scoring=True) if promote else d)
    return c_out, d_out


def _build_terminal_coupled_spec(
    name: str,
    tspec: TrimPluginInfo,
    pctx: _PlacementContext,
    down_gain_db: float,
) -> CoupledNodeSpec | None:
    m = pctx.baseline[name]
    if not m.is_active or not m.is_audible or m.is_cancellation_silent or m.in_peak_db is None:
        return None
    in_cid = pctx.decomp.in_cut_by_node.get(name)
    out_cid = pctx.decomp.preferred_cut_by_node.get(name)
    if out_cid is None:
        return None
    pf_cap = _pre_fader_print_gain_cap(name, m, pctx)
    eff_b = min(m.intrinsic_gain_db, pf_cap) if pf_cap is not None else m.intrinsic_gain_db
    out_cap: float | None = None
    if m.out_peak_db is not None:
        out_cap = DRY_OUTPUT_PEAK_CAP_DB - (m.out_peak_db + down_gain_db)
    if m.tp_verified and m.out_true_peak_db is not None:
        tp_cap = DRY_OUTPUT_TRUE_PEAK_CAP_DBTP - (m.out_true_peak_db + down_gain_db)
        out_cap = tp_cap if out_cap is None else min(out_cap, tp_cap)
    post_pk_cap, post_tp_cap = _post_fader_print_caps(name, pctx)
    if post_pk_cap is not None and m.out_peak_db is not None:
        p_lim = post_pk_cap - m.out_peak_db
        out_cap = p_lim if out_cap is None else min(out_cap, p_lim)
    if post_tp_cap is not None and m.tp_verified and m.out_true_peak_db is not None:
        tp_lim = post_tp_cap - m.out_true_peak_db
        out_cap = tp_lim if out_cap is None else min(out_cap, tp_lim)
    return CoupledNodeSpec(
        node_id=name, in_cut=in_cid, out_cut=out_cid,
        baseline_gain_db=eff_b, raw_fader_db=m.ref_fader_db, ceiling_db=pctx.limits.fader_max_db,
        pre_gain_min_db=tspec.min_db, pre_gain_max_db=tspec.max_db,
        fader_min_db=m.ref_fader_db, fader_max_db=m.ref_fader_db, preferred_fader_max_db=m.ref_fader_db,
        scoring=False, is_trim_only_terminal=True,
        reference_trim_db=m.ref_pre_gain_db, attenuate_only=pctx.cfg.attenuate_only,
        output_delta_cap_db=out_cap,
    )


def _collect_specs_for_placement(
    pctx: _PlacementContext,
    stageable_trims: Mapping[str, TrimPluginInfo],
    terminal_trims: Mapping[str, TrimPluginInfo],
    main_in: Mapping[str, list[str]],
    down_gains: Mapping[str, float],
    selected_leaves: set[str],
    auto_leaves: set[str],
    active_leaf_set: set[str],
) -> tuple[
    list[CoupledNodeSpec],
    list[DiscreteNodeSpec],
    dict[str, tuple[bool, bool, str, str | None]],
    set[str],
    set[str],
]:
    anc_map = leaf_ancestors_map(pctx.order, main_in, pctx.baseline)
    leaf_groups: dict[str, list[str]] = {}
    for nm in pctx.order:
        if nm in active_leaf_set:
            gid = pctx.baseline[nm].leaf_group_id
            if gid:
                leaf_groups.setdefault(gid, []).append(nm)
    canonical_leaf: set[str] = set()
    grp_budget: dict[str, float] = {}
    for gid, mems in leaf_groups.items():
        canon = min(
            mems,
            key=lambda n: (
                -(
                    pctx.baseline[n].ref_fader_db
                    + pctx.baseline[n].ref_pre_gain_db
                    - _effective_leaf_baseline_and_bounds(n, pctx.baseline[n], pctx)[0]
                ),
                n.lower(),
            ),
        )
        canonical_leaf.add(canon)
        grp_budget[gid] = min(_leaf_relax_budget(pctx.baseline[n], n in selected_leaves, pctx) for n in mems)

    coupled: list[CoupledNodeSpec] = []
    discrete: list[DiscreteNodeSpec] = []
    meta_by_node: dict[str, tuple[bool, bool, str, str | None]] = {}
    for name in pctx.order:
        m = pctx.baseline[name]
        if not m.is_active:
            continue
        if m.is_leaf and m.is_audible and name in active_leaf_set:
            is_sel = name in selected_leaves
            is_canon = (m.leaf_group_id is None) or (name in canonical_leaf)
            b_ovr = grp_budget[m.leaf_group_id] if m.leaf_group_id in grp_budget else None
            meta_by_node[name] = (is_sel, name in auto_leaves, "unrestricted" if is_sel else "ordinary", None)
            cs, ds = _build_leaf_spec_pair(name, is_sel, pctx, is_canonical_scorer=is_canon, budget_override=b_ovr)
            coupled.append(cs)
            discrete.append(ds)
        elif name in stageable_trims:
            meta = _classify_bus_outlier(name, anc_map.get(name, set()), selected_leaves, pctx)
            meta_by_node[name] = meta
            cs, ds = _build_bus_spec_pair(name, stageable_trims[name], meta[0], meta[2], pctx)
            coupled.append(cs)
            discrete.append(ds)
        elif name in terminal_trims:
            tcs = _build_terminal_coupled_spec(name, terminal_trims[name], pctx, down_gains.get(name, 0.0))
            if tcs is not None:
                coupled.append(tcs)
    ovr_buses = {n for n in stageable_trims if n.lower() in pctx.cfg.bus_fader_overrides}
    coupled, discrete = _apply_all_outlier_proxy_scoring(coupled, discrete, canonical_leaf, ovr_buses)
    return coupled, discrete, meta_by_node, canonical_leaf, ovr_buses


def _stamp_all_nodes(
    nodes: dict[str, SignalFlowNode],
    pctx: _PlacementContext,
    disc: DiscreteSolveResult,
    path_rep: PathIntervalReport,
    rt: _RoutedTrimsBundle,
    meta_by_node: Mapping[str, tuple[bool, bool, str, str | None]],
    node_badges: Mapping[str, str],
    term_evals: Mapping[str, tuple[float, float, bool, float]],
) -> tuple[
    float | None,
    float | None,
    bool,
    float,
    bool,
    dict[str, tuple[float | None, float | None, float | None, float | None]],
]:
    dry_pk: float | None = None
    dry_tp: float | None = None
    dry_tp_unverified = False
    rr_red, max_sf = False, 0.0
    in_cut_map, out_cut_map = _active_cut_maps(pctx.decomp, disc.optional_split_applied)
    pots = disc.cut_targets_db
    unrounded: dict[str, tuple[float | None, float | None, float | None, float | None]] = {}

    for name, node in nodes.items():
        m = pctx.baseline.get(name)
        in_cid = in_cut_map.get(name)
        out_cid = out_cut_map.get(name)
        node.in_cut_id = f"C{in_cid}" if in_cid is not None else None
        node.out_cut_id = f"C{out_cid}" if out_cid is not None else None
        node.cut_display_label = node_badges.get(name, "—")
        node.in_cut_potential_db = round(pots[in_cid], 3) if (in_cid is not None and in_cid in pots) else None
        node.cut_potential_db = round(pots[out_cid], 3) if (out_cid is not None and out_cid in pots) else None
        node.is_cut_locked = bool(in_cid is not None and out_cid is not None and in_cid == out_cid and name in rt.stageable_trims)
        iv = path_rep.node_out_intervals.get(name)
        if iv is not None:
            node.path_delta_min_db, node.path_delta_max_db = round(iv[0], 3), round(iv[1], 3)
        if m is None:
            continue
        node.is_cancellation_silent, node.true_peak_verified = m.is_cancellation_silent, m.tp_verified
        node.is_balance_excluded = bool(m.is_leaf and (m.is_skipped or m.is_noise_floor))
        is_sink = (
            (name not in rt.active_main_out_nodes)
            and m.is_active
            and (pctx.audio_tracks[name].track_type == "Master" or bool(pctx.audio_tracks[name].output_bus))
            and (not m.is_leaf or name in disc.node_controls or (m.is_audible and (m.is_skipped or m.is_noise_floor)))
        )
        ctrl = disc.node_controls.get(name)
        in_iv, out_iv = path_rep.node_in_intervals.get(name), path_rep.node_out_intervals.get(name)
        if ctrl is not None:
            in_shift = in_iv[1] if in_iv is not None else (pots.get(in_cid, 0.0) if in_cid is not None else 0.0)
            raw_4 = _stamp_controlled_node(node, m, ctrl, in_shift, pctx, meta_by_node.get(name, (False, False, "ordinary", None)))
            if ctrl.ride_room_shortfall_db > 1e-6:
                rr_red, max_sf = True, max(max_sf, ctrl.ride_room_shortfall_db)
        else:
            in_shift = in_iv[1] if in_iv is not None else (pots.get(in_cid, 0.0) if in_cid is not None else 0.0)
            out_shift = out_iv[1] if out_iv is not None else (pots.get(out_cid, in_shift) if out_cid is not None else in_shift)
            raw_4 = _stamp_passive_or_terminal(
                node, m, term_evals.get(name), in_shift, out_shift, pctx,
                fader_only_db=rt.fader_only_faders.get(name),
            )
        unrounded[name] = raw_4
        if is_sink and raw_4[1] is not None:
            dry_pk = raw_4[1] if dry_pk is None else max(dry_pk, raw_4[1])
            if raw_4[3] is not None:
                dry_tp = raw_4[3] if dry_tp is None else max(dry_tp, raw_4[3])
            elif raw_4[1] + TRUE_PEAK_METER_L1_BOUND_DB > DRY_OUTPUT_TRUE_PEAK_CAP_DBTP:
                dry_tp_unverified = True
    return dry_pk, dry_tp, rr_red, round(max_sf, 3), dry_tp_unverified, unrounded


def _rekey_mandatory_with_proxy(
    coupled: Sequence[CoupledNodeSpec],
    discrete: Sequence[DiscreteNodeSpec],
    decomp: DagCutDecomposition,
    canonical_leaf: set[str],
    ovr_buses: set[str],
) -> tuple[list[CoupledNodeSpec], list[DiscreteNodeSpec]] | None:
    if not any(decomp.preferred_cut_by_node.get(c.node_id) != decomp.mandatory_class_by_node.get(c.node_id) for c in coupled):
        return None
    mand_c = [
        replace(
            c,
            in_cut=decomp.in_mandatory_class_by_node.get(c.node_id),
            out_cut=decomp.mandatory_class_by_node.get(c.node_id, c.out_cut),
        )
        for c in coupled
    ]
    mand_d = [
        replace(
            d,
            in_cut=d.mandatory_in_class,
            out_cut=d.mandatory_out_class,
        )
        for d in discrete
    ]
    return _apply_all_outlier_proxy_scoring(mand_c, mand_d, canonical_leaf, ovr_buses)


def _locked_leaf_clamped_fallback(
    pctx: _PlacementContext,
    discrete: Sequence[DiscreteNodeSpec],
    rt: _RoutedTrimsBundle,
    nodes: Mapping[str, SignalFlowNode],
) -> DiscreteSolveResult:
    """Best-effort clamped bus staging when leaves are locked and a bus exceeds fader ceiling."""
    controls: dict[str, NodeRoundingAccounting] = {}
    conflicts: list[str] = []
    for ds in discrete:
        m = pctx.baseline[ds.node_id]
        if m.is_leaf:
            lp = m.locked_pre_gain_db if m.locked_pre_gain_db is not None else m.ref_pre_gain_db
            lf = m.locked_fader_db if m.locked_fader_db is not None else m.ref_fader_db
            ld = (lp - m.ref_pre_gain_db) + (lf - m.ref_fader_db)
            controls[ds.node_id] = NodeRoundingAccounting(lp, lf, 0.0, 0.0, 0.0, 0.0, ld, None)
            continue
        f_max = ds.fader_grid.floor_value(ds.ceiling_db)
        f_cap = ds.ceiling_db if f_max is None else f_max
        needed_f = ds.reference_fader_db - (ds.baseline_gain_db - ds.reference_pre_gain_db)
        if needed_f > f_cap + 1e-6:
            f_act = f_cap
            raw_g = ds.reference_pre_gain_db - (f_act - ds.reference_fader_db)
            g_act = ds.pre_grid.nearest_value(raw_g) or raw_g
            excess = round(max(0.0, g_act - ds.baseline_gain_db), 2)
            nodes[ds.node_id].trim_clamped_excess_db = excess
            conflicts.append(f"Bus {ds.node_id!r} clamped at {f_act:+.1f} dB ceiling (+{excess:.2f} dB excess)")
        else:
            g_act = ds.pre_grid.floor_value(ds.baseline_gain_db) or ds.baseline_gain_db
            raw_f = ds.reference_fader_db - (g_act - ds.reference_pre_gain_db)
            f_act = ds.fader_grid.nearest_value(raw_f) or raw_f
        ld = (g_act - ds.reference_pre_gain_db) + (f_act - ds.reference_fader_db)
        controls[ds.node_id] = NodeRoundingAccounting(
            g_act, f_act, 0.0, max(0.0, ds.baseline_gain_db - g_act),
            max(0.0, f_act - ds.preferred_fader_max_db), g_act - ds.baseline_gain_db, ld, None,
        )
    return DiscreteSolveResult(
        status="infeasible",
        stage_used="locked_leaf_clamped",
        optional_split_applied=False,
        cut_targets_db={cid: 0.0 for cid in set(pctx.decomp.preferred_cut_by_node.values())},
        node_controls=controls,
        interval_report=None,
        total_ride_room_shortfall_db=sum(c.ride_room_shortfall_db for c in controls.values()),
        max_balance_spread_db=0.0,
        conflict_detail="; ".join(conflicts) or "Locked-leaf bus staging clamped at host fader ceiling",
    )


def _compute_fader_only_buses(
    pctx: _PlacementContext,
    main_in: Mapping[str, list[str]],
    nodes: Mapping[str, SignalFlowNode],
    terminal_sets: tuple[set[str], set[str]],
    has_trim_capability: bool,
) -> dict[str, float]:
    """Compute fader-only bus attenuation on trim-less templates (no trims anywhere in session)."""
    if has_trim_capability or not pctx.cfg.stage_bus_faders:
        return {}
    terminal_nodes, post_terminal_nodes = terminal_sets
    out: dict[str, float] = {}
    max_bus_fdr = max(0.0, pctx.limits.fader_max_db - max(0.0, pctx.cfg.headroom_db))
    for nm in pctx.order:
        m = pctx.baseline[nm]
        trk = pctx.audio_tracks[nm]
        nd = nodes[nm]
        if (
            m.is_leaf or nm in post_terminal_nodes or trk.track_type == "Master"
            or not m.is_active or not m.is_audible or m.is_cancellation_silent
            or nd.slot_a_blocked_error or has_non_trim_inserts(trk, pctx.trim_policy)
        ):
            continue
        feeders = len(main_in.get(nm, ()))
        is_term = nm in terminal_nodes
        eligible = (
            (is_term and feeders >= 1 and trk.track_type in ("RoutingFolder", "Aux"))
            or (trk.track_type == "RoutingFolder" and feeders >= 1)
            or (trk.track_type == "Aux" and feeders >= 2)
        )
        if not eligible or m.in_peak_db is None:
            continue
        base_fdr = norm_zero(round(m.ref_fader_db, 1))
        out[nm] = norm_zero(compute_bus_target_fader(
            m.in_peak_db + m.ref_pre_gain_db,
            (m.in_rms_db + m.ref_pre_gain_db) if m.in_rms_db is not None else None,
            pctx.cfg.target_peak_db, pctx.cfg.target_rms_db,
            attenuate_only=pctx.cfg.attenuate_only, max_fader_db=max_bus_fdr,
            base_fader_db=base_fdr, max_gain_db=pctx.cfg.max_gain_db, limits=pctx.limits,
        ))
    return out


def _build_path_deltas(
    pctx: _PlacementContext,
    disc_res: DiscreteSolveResult,
    term_evals: Mapping[str, tuple[float, float, bool, float]],
    rt: _RoutedTrimsBundle,
) -> tuple[dict[str, float], dict[str, Fraction]]:
    deltas: dict[str, float] = {}
    exact_deltas: dict[str, Fraction] = {}
    for n in pctx.order:
        bm = pctx.baseline[n]
        rec_ovr, is_ovr = _resolve_bus_override_fader(n, bm.ref_fader_db, pctx) if not bm.is_leaf else (0.0, False)
        if n in disc_res.node_controls:
            ctrl = disc_res.node_controls[n]
            deltas[n] = (
                (ctrl.pre_gain_db - bm.ref_pre_gain_db) + (rec_ovr - bm.ref_fader_db)
                if is_ovr
                else ctrl.local_delta_db
            )
            if is_ovr:
                exact_deltas[n] = (
                    Fraction(str(round(ctrl.pre_gain_db, 9))) - Fraction(str(round(bm.ref_pre_gain_db, 9)))
                    + Fraction(str(round(rec_ovr, 9))) - Fraction(str(round(bm.ref_fader_db, 9)))
                )
            elif ctrl.exact_local_delta is not None:
                exact_deltas[n] = ctrl.exact_local_delta
        elif n in term_evals:
            tw = term_evals[n][0]
            deltas[n] = (tw - bm.ref_pre_gain_db) + ((rec_ovr - bm.ref_fader_db) if is_ovr else 0.0)
            ex_t = Fraction(str(round(tw, 9))) - Fraction(str(round(bm.ref_pre_gain_db, 9)))
            if is_ovr:
                ex_t += Fraction(str(round(rec_ovr, 9))) - Fraction(str(round(bm.ref_fader_db, 9)))
            exact_deltas[n] = ex_t
        elif n in rt.fader_only_faders:
            eff_f = rec_ovr if is_ovr else rt.fader_only_faders[n]
            deltas[n] = eff_f - bm.ref_fader_db
            exact_deltas[n] = Fraction(str(round(eff_f, 9))) - Fraction(str(round(bm.ref_fader_db, 9)))
        elif is_ovr:
            deltas[n] = rec_ovr - bm.ref_fader_db
            exact_deltas[n] = Fraction(str(round(rec_ovr, 9))) - Fraction(str(round(bm.ref_fader_db, 9)))
        else:
            deltas[n] = 0.0
            exact_deltas[n] = Fraction(0)
    return deltas, exact_deltas


def _resolve_cut_anchors(
    pctx: _PlacementContext,
    rt: _RoutedTrimsBundle,
    *,
    use_mandatory: bool = False,
) -> dict[int, float]:
    _in_map, out_map = _active_cut_maps(pctx.decomp, use_mandatory)
    if not pctx.leaf_band.enabled:
        term_out_cuts = {out_map[t] for t in rt.terminal_trims if t in out_map}
        return {cid: 0.0 for cid in set(out_map.values()) if cid not in term_out_cuts}
    if pctx.cfg.lock_leaves:
        return {0: 0.0}
    if pctx.cfg.named_anchor_leaf:
        ak = pctx.cfg.named_anchor_leaf
        if ak not in pctx.baseline:
            ak_lc = ak.lower()
            ak = next((k for k in pctx.baseline if k.lower() == ak_lc), "")
        if ak in pctx.baseline:
            am = pctx.baseline[ak]
            eff_b = _effective_leaf_baseline_and_bounds(ak, am, pctx)[0] if am.is_leaf else am.intrinsic_gain_db
            return {0: -(am.ref_fader_db + am.ref_pre_gain_db - eff_b)}
    return {}


def _compute_terminal_decisions(
    pctx: _PlacementContext,
    disc_res: DiscreteSolveResult,
    rt: _RoutedTrimsBundle,
    nodes: Mapping[str, SignalFlowNode],
) -> dict[str, tuple[float, float, bool, float]]:
    if not rt.terminal_trims:
        return {}
    pre_deltas, pre_exact = _build_path_deltas(pctx, disc_res, {}, rt)
    pre_rep = validate_realized_path_intervals(
        pctx.order, rt.main_in, leaves=rt.active_leaves, node_deltas_db=pre_deltas,
        strict_groups=(), exact_node_deltas=pre_exact or None, spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
    )
    in_cut_map, _out_cut_map = _active_cut_maps(pctx.decomp, disc_res.optional_split_applied)
    term_evals: dict[str, tuple[float, float, bool, float]] = {}
    for tname, tspec in rt.terminal_trims.items():
        in_cid = in_cut_map.get(tname)
        in_iv = pre_rep.node_in_intervals.get(tname)
        in_shift = in_iv[1] if in_iv is not None else (disc_res.cut_targets_db.get(in_cid, 0.0) if in_cid is not None else 0.0)
        bm = pctx.baseline[tname]
        post_live = (
            not bm.is_pan_silent
            and bm.ref_fader_db > pctx.limits.parallel_inf_db
            and bm.vca_offset_db > pctx.limits.parallel_inf_db
        )
        raw_written, _out_pot = _evaluate_terminal_trim(
            bm, tspec, in_shift,
            downstream_gain_db=rt.down_gains.get(tname, 0.0),
            attenuate_only=pctx.cfg.attenuate_only,
            pre_fader_print_cap_db=_pre_fader_print_gain_cap(tname, bm, pctx),
            post_fader_print_caps=_post_fader_print_caps(tname, pctx),
            post_output_live=post_live,
        )
        _rec_fdr, is_ovr = _resolve_bus_override_fader(tname, bm.ref_fader_db, pctx)
        elided = bool(nodes[tname].slot_a_trim_auto_insert and not is_ovr and abs(raw_written - bm.ref_pre_gain_db) < 1e-4)
        eff_written = bm.ref_pre_gain_db if elided else raw_written
        eff_out_pot = in_shift + (eff_written - bm.ref_pre_gain_db)
        term_evals[tname] = (eff_written, eff_out_pot, elided, in_shift)
    return term_evals


def _collect_post_headroom_cut_caps(
    pctx: _PlacementContext,
    rt: _RoutedTrimsBundle,
    cut_anchors: Mapping[int, float],
    *,
    use_mandatory: bool = False,
) -> dict[int, _PostHeadroomCutCap]:
    """Compute per-cut post-fader sample-peak upper caps across all non-terminal cuts (incl. outliers)."""
    if (
        not pctx.cfg.post_headroom_enabled
        or not math.isfinite(pctx.cfg.post_max_peak_db)
        or not pctx.leaf_band.enabled
    ):
        return {}
    _in_map, out_map = _active_cut_maps(pctx.decomp, use_mandatory)
    term_out_cuts = {out_map[t] for t in rt.terminal_trims if t in out_map}
    caps: dict[int, _PostHeadroomCutCap] = {}
    for name in pctx.order:
        if (
            name in rt.terminal_nodes
            or name in rt.post_terminal_nodes
            or pctx.audio_tracks[name].track_type == "Master"
            or name in rt.fader_only_faders
        ):
            continue
        m = pctx.baseline[name]
        if (
            not m.is_active
            or not m.is_audible
            or m.is_cancellation_silent
            or m.is_pan_silent
            or m.is_skipped
            or m.is_noise_floor
            or m.out_peak_db is None
            or not math.isfinite(m.out_peak_db)
            or (
                not m.is_leaf
                and (ovr := pctx.cfg.bus_fader_overrides.get(name.lower())) is not None
                and math.isfinite(ovr)
            )
        ):
            continue
        cid = out_map.get(name)
        if cid is None or cid in cut_anchors or cid in term_out_cuts:
            continue
        cand_phi = pctx.cfg.post_max_peak_db - m.out_peak_db
        prev = caps.get(cid)
        if (
            prev is None
            or cand_phi < prev.cap_phi_db - 1e-12
            or (abs(cand_phi - prev.cap_phi_db) <= 1e-12 and name.lower() < prev.driver_node.lower())
        ):
            caps[cid] = _PostHeadroomCutCap(cand_phi, name, m.out_peak_db)
    return caps


def _merge_cut_caps(
    hard_caps: Mapping[int, float],
    post_caps: Mapping[int, _PostHeadroomCutCap],
) -> dict[int, float]:
    merged = dict(hard_caps)
    for cid, pinfo in post_caps.items():
        merged[cid] = min(merged.get(cid, float("inf")), pinfo.cap_phi_db)
    return merged


def _run_mandatory_solve_pass(
    sin: _SolveInputs,
    mand_caps: Mapping[int, float],
    *,
    allow_boost_shortfall: bool = True,
) -> tuple[CoupledSolveResult, DiscreteSolveResult]:
    """Run one continuous + discrete solve pass directly in the mandatory-split namespace."""
    assert sin.mand_nodes is not None and sin.mand_discrete is not None
    pctx, rt = sin.pctx, sin.rt
    cont_mand = solve_continuous_gain_plan(
        sin.mand_nodes, cut_anchors=sin.mand_anchors or None,
        output_caps_by_cut=dict(mand_caps) or None,
        allow_boost_shortfall=allow_boost_shortfall,
    )
    cont_out = replace(cont_mand, optional_split_applied=True)
    if cont_mand.status not in ("optimal_fast", "optimal_coupled"):
        return cont_out, DiscreteSolveResult(
            status="infeasible", stage_used="mandatory_continuous_infeasible",
            optional_split_applied=True, cut_targets_db={}, node_controls={}, interval_report=None,
        )
    m_disc = [
        replace(d, planned_relaxation_db=cont_mand.node_relaxation_db.get(d.node_id))
        for d in sin.mand_discrete
    ]
    disc_mand = solve_discrete_host_grid(
        m_disc, rt.main_edges, leaves=rt.active_leaves, topological_order=pctx.order,
        continuous_potentials=cont_mand.cut_potentials_db,
        mandatory_cut_anchors=sin.mand_anchors or None,
        mandatory_output_caps=dict(mand_caps) or None,
        already_mandatory_split=True, strict_groups=sin.routed_strict,
        spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
    )
    return cont_out, disc_mand


def _run_solve_pass(
    sin: _SolveInputs,
    cut_caps: Mapping[int, float],
    mand_caps: Mapping[int, float],
    *,
    allow_boost_shortfall: bool = True,
    force_mandatory_split: bool = False,
) -> tuple[CoupledSolveResult, DiscreteSolveResult]:
    """Run one continuous + discrete solve pass for the supplied cut cap maps."""
    if force_mandatory_split and sin.mand_nodes is not None and sin.mand_discrete is not None:
        return _run_mandatory_solve_pass(sin, mand_caps, allow_boost_shortfall=allow_boost_shortfall)
    pctx, rt = sin.pctx, sin.rt
    cont_res = solve_continuous_gain_plan(
        sin.coupled, cut_anchors=sin.cut_anchors or None, output_caps_by_cut=dict(cut_caps) or None,
        mandatory_nodes=sin.mand_nodes, mandatory_cut_anchors=sin.mand_anchors or None,
        mandatory_output_caps=dict(mand_caps) or None,
        allow_boost_shortfall=allow_boost_shortfall,
    )
    if cont_res.optional_split_applied and sin.mand_discrete is not None:
        m_disc = [replace(d, planned_relaxation_db=cont_res.node_relaxation_db.get(d.node_id)) for d in sin.mand_discrete]
        disc_res = solve_discrete_host_grid(
            m_disc, rt.main_edges, leaves=rt.active_leaves, topological_order=pctx.order,
            continuous_potentials=cont_res.cut_potentials_db,
            mandatory_cut_anchors=sin.mand_anchors or None, mandatory_output_caps=dict(mand_caps) or None,
            already_mandatory_split=True, strict_groups=sin.routed_strict, spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
        )
        return cont_res, disc_res
    pref_disc = (
        [replace(d, planned_relaxation_db=cont_res.node_relaxation_db.get(d.node_id)) for d in sin.discrete]
        if cont_res.status in ("optimal_fast", "optimal_coupled") else sin.discrete
    )
    disc_res = solve_discrete_host_grid(
        pref_disc, rt.main_edges, leaves=rt.active_leaves, topological_order=pctx.order,
        continuous_potentials=cont_res.cut_potentials_db,
        cut_anchors=sin.cut_anchors or None, output_caps_by_cut=dict(cut_caps) or None,
        allow_optional_split=(sin.mand_nodes is None),
        strict_groups=sin.routed_strict, spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
    )
    if disc_res.status != "verified" and sin.mand_nodes is not None and sin.mand_discrete is not None:
        cont_mand = solve_continuous_gain_plan(
            sin.mand_nodes, cut_anchors=sin.mand_anchors or None, output_caps_by_cut=dict(mand_caps) or None,
            allow_boost_shortfall=allow_boost_shortfall,
        )
        m_pots = (
            cont_mand.cut_potentials_db
            if cont_mand.status in ("optimal_fast", "optimal_coupled")
            else {d.mandatory_out_class: cont_res.cut_potentials_db.get(d.out_cut, 0.0) for d in sin.discrete}
        )
        m_rel = cont_mand.node_relaxation_db if cont_mand.status in ("optimal_fast", "optimal_coupled") else cont_res.node_relaxation_db
        m_disc = [replace(d, planned_relaxation_db=m_rel.get(d.node_id)) for d in sin.mand_discrete]
        disc_res = solve_discrete_host_grid(
            m_disc, rt.main_edges, leaves=rt.active_leaves, topological_order=pctx.order,
            continuous_potentials=m_pots,
            mandatory_cut_anchors=sin.mand_anchors or None, mandatory_output_caps=dict(mand_caps) or None,
            already_mandatory_split=True, strict_groups=sin.routed_strict, spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
        )
        if cont_mand.status in ("optimal_fast", "optimal_coupled"):
            cont_res = replace(cont_mand, optional_split_applied=True)
    return cont_res, disc_res


def _bus_attenuation_ceilings(
    sin: _SolveInputs,
    disc_hard: DiscreteSolveResult | None,
) -> dict[str, float]:
    """Compute per-bus pre-insert attenuation guard relative to the unconstrained baseline."""
    lim_tol = max(0.25, sin.pctx.cfg.fader_step_db + 0.15)
    if disc_hard is None:
        return {nm: lim_tol for nm in sin.rt.stageable_trims}
    return {
        nm: (
            max(lim_tol, disc_hard.node_controls[nm].quantization_attenuation_db + 0.15)
            if nm in disc_hard.node_controls else lim_tol
        )
        for nm in sin.rt.stageable_trims
    }


def _is_solve_ok(
    cont_res: CoupledSolveResult,
    disc_res: DiscreteSolveResult,
    *,
    forbid_boost_shortfall: bool = False,
    max_bus_att: Mapping[str, float] | None = None,
) -> bool:
    if cont_res.status not in ("optimal_fast", "optimal_coupled") or disc_res.status != "verified":
        return False
    if forbid_boost_shortfall and cont_res.used_boost_shortfall:
        return False
    if max_bus_att is not None:
        for nm, lim in max_bus_att.items():
            ctrl = disc_res.node_controls.get(nm)
            if ctrl is not None and ctrl.quantization_attenuation_db > lim + 1e-6:
                return False
    return True


def _lookup_cut_potential_for_node(
    decomp: DagCutDecomposition,
    disc_res: DiscreteSolveResult | None,
    driver_node: str,
    fallback_val: float,
) -> float:
    """Resolve *driver_node*'s cut potential in *disc_res*'s active preferred/mandatory namespace."""
    if disc_res is None:
        return fallback_val
    _in_map, out_map = _active_cut_maps(decomp, disc_res.optional_split_applied)
    cid = out_map.get(driver_node)
    if cid is not None and cid in disc_res.cut_targets_db:
        return float(disc_res.cut_targets_db[cid])
    return fallback_val


def _diagnose_post_headroom_rail_reason(
    sin: _SolveInputs,
    disc_res: DiscreteSolveResult,
    driver_node: str,
) -> str:
    """Identify the limiting downstream trim boost rail or fader floor causing post-fader headroom relaxation."""
    in_map, out_map = _active_cut_maps(sin.pctx.decomp, disc_res.optional_split_applied)
    cid = out_map.get(driver_node)
    if cid is None:
        return f"Physical trim/fader rail limit for '{driver_node}'"
    slot_lbl = sin.pctx.trim_policy.slot_label
    for nm, tspec in sin.rt.stageable_trims.items():
        if in_map.get(nm) != cid:
            continue
        ctrl = disc_res.node_controls.get(nm)
        if ctrl is not None and ctrl.pre_gain_db >= tspec.max_db - max(0.2, sin.pctx.cfg.fader_step_db):
            return f"Bus '{nm}' {slot_lbl} {tspec.plugin_name} rail ({tspec.max_db:+.1f} dB max)"
    for nm in sin.pctx.order:
        if out_map.get(nm) != cid:
            continue
        ctrl = disc_res.node_controls.get(nm)
        if ctrl is not None and ctrl.fader_db <= sin.pctx.limits.fader_min_db + 0.5:
            return f"'{nm}' fader floor ({sin.pctx.limits.fader_min_db:+.1f} dB min)"
    return f"Physical trim/fader rail limit on cut C{cid}"


def _sync_mand_cap_for_pref_cut(
    sin: _SolveInputs,
    pref_cid: int,
    cap_val: float,
    hard_mand: Mapping[int, float],
    mand_post_caps: Mapping[int, _PostHeadroomCutCap],
    target_mand: dict[int, float],
) -> None:
    """Mirror a preferred-cut cap onto mandatory subclasses without over-tightening looser subclasses."""
    decomp = sin.pctx.decomp
    for nm, pcid in decomp.preferred_cut_by_node.items():
        if pcid == pref_cid:
            mcid = decomp.mandatory_class_by_node.get(nm)
            if mcid is not None:
                eff_cap = max(cap_val, mand_post_caps[mcid].cap_phi_db) if mcid in mand_post_caps else cap_val
                target_mand[mcid] = min(hard_mand.get(mcid, float("inf")), eff_cap)


def _sync_pref_cap_for_mand_cut(
    sin: _SolveInputs,
    mand_cid: int,
    cap_val: float,
    hard_pref: Mapping[int, float],
    target_pref: dict[int, float],
) -> None:
    """Mirror a mandatory-class cap onto its preferred cuts without loosening prior sibling caps."""
    decomp = sin.pctx.decomp
    for nm, mcid in decomp.mandatory_class_by_node.items():
        if mcid == mand_cid:
            pcid = decomp.preferred_cut_by_node.get(nm)
            if pcid is not None:
                cur = target_pref.get(pcid, hard_pref.get(pcid, float("inf")))
                target_pref[pcid] = min(cur, cap_val)


def _trial_caps_honored(
    sin: _SolveInputs,
    disc_res: DiscreteSolveResult,
    use_mand: bool,
    cid: int,
    cap_val: float,
    mand_post_caps: Mapping[int, _PostHeadroomCutCap],
) -> bool:
    """Verify *disc_res* actually stayed within *cap_val* (or each subclass's own cap on optional split)."""
    if disc_res.optional_split_applied == use_mand:
        ach = disc_res.cut_targets_db.get(cid)
        return ach is not None and ach <= cap_val + 1e-6
    decomp = sin.pctx.decomp
    src_map = decomp.mandatory_class_by_node if use_mand else decomp.preferred_cut_by_node
    dst_map = decomp.mandatory_class_by_node if disc_res.optional_split_applied else decomp.preferred_cut_by_node
    mapped = {dst_map[nm] for nm, sc in src_map.items() if sc == cid and nm in dst_map}
    if not mapped:
        return False
    for mc in mapped:
        ach = disc_res.cut_targets_db.get(mc)
        req = (
            max(cap_val, mand_post_caps[mc].cap_phi_db)
            if (disc_res.optional_split_applied and mc in mand_post_caps)
            else cap_val
        )
        if ach is None or ach > req + 1e-6:
            return False
    return True


def _set_trial_cut_cap(
    sin: _SolveInputs,
    use_mand: bool,
    cid: int,
    cap_val: float,
    hard_pair: tuple[Mapping[int, float], Mapping[int, float]],
    cur_pair: tuple[dict[int, float], dict[int, float]],
    mand_post_caps: Mapping[int, _PostHeadroomCutCap],
) -> tuple[dict[int, float], dict[int, float]]:
    hard_pref, hard_mand = hard_pair
    trial_p, trial_m = dict(cur_pair[0]), dict(cur_pair[1])
    if use_mand:
        trial_m[cid] = cap_val
        _sync_pref_cap_for_mand_cut(sin, cid, cap_val, hard_pref, trial_p)
    else:
        trial_p[cid] = cap_val
        _sync_mand_cap_for_pref_cut(sin, cid, cap_val, hard_mand, mand_post_caps, trial_m)
    return trial_p, trial_m


@dataclass(frozen=True, slots=True)
class _PostFallbackCtx:
    """Immutable baseline context shared across per-cut post-fader headroom fallback."""

    sin: _SolveInputs
    hard_pref: Mapping[int, float]
    hard_mand: Mapping[int, float]
    mand_post_caps: Mapping[int, _PostHeadroomCutCap]
    allow_boost_shortfall: bool
    max_bus_att: Mapping[str, float]


def _mand_cap_overshoot(
    decomp: DagCutDecomposition,
    disc_res: DiscreteSolveResult,
    mand_post_caps: Mapping[int, _PostHeadroomCutCap],
) -> float:
    """Return total dB overshoot across all mandatory post-fader headroom caps."""
    total = 0.0
    for mp in mand_post_caps.values():
        ach = _lookup_cut_potential_for_node(decomp, disc_res, mp.driver_node, float("inf"))
        if math.isfinite(ach) and ach > mp.cap_phi_db + 1e-6:
            total += ach - mp.cap_phi_db
    return total


def _bisect_single_cut_cap(
    fctx: _PostFallbackCtx,
    use_mand: bool,
    cid: int,
    pinfo: _PostHeadroomCutCap,
    state: tuple[dict[int, float], dict[int, float], CoupledSolveResult, DiscreteSolveResult],
    *,
    force_mandatory_split: bool = False,
) -> tuple[dict[int, float], dict[int, float], CoupledSolveResult, DiscreteSolveResult, str | None]:
    """Enforce *pinfo* on cut *cid*, bisecting down to the tightest feasible rail bound if needed."""
    sin = fctx.sin
    hard_pair = (fctx.hard_pref, fctx.hard_mand)
    cur_p, cur_m, best_c, best_d = state
    hard_lim = (fctx.hard_mand if use_mand else fctx.hard_pref).get(cid, float("inf"))
    target = min(hard_lim, pinfo.cap_phi_db)
    hi_ref = _lookup_cut_potential_for_node(sin.pctx.decomp, best_d, pinfo.driver_node, float("inf"))
    if not math.isfinite(hi_ref) or hi_ref <= target + 1e-6:
        np_, nm_ = _set_trial_cut_cap(sin, use_mand, cid, target, hard_pair, (cur_p, cur_m), fctx.mand_post_caps)
        return np_, nm_, best_c, best_d, None
    forbid_sf = not fctx.allow_boost_shortfall
    tp, tm = _set_trial_cut_cap(sin, use_mand, cid, target, hard_pair, (cur_p, cur_m), fctx.mand_post_caps)
    tc, td = _run_solve_pass(
        sin, tp, tm, allow_boost_shortfall=fctx.allow_boost_shortfall, force_mandatory_split=force_mandatory_split,
    )
    if (
        _is_solve_ok(tc, td, forbid_boost_shortfall=forbid_sf, max_bus_att=fctx.max_bus_att)
        and _trial_caps_honored(sin, td, use_mand, cid, target, fctx.mand_post_caps)
    ):
        return tp, tm, tc, td, None
    lo_bad, hi_ok, found_tighter = target, min(hard_lim, hi_ref), False
    for _ in range(14):
        mid = 0.5 * (lo_bad + hi_ok)
        mp, mm = _set_trial_cut_cap(sin, use_mand, cid, mid, hard_pair, (cur_p, cur_m), fctx.mand_post_caps)
        mc, md = _run_solve_pass(
            sin, mp, mm, allow_boost_shortfall=fctx.allow_boost_shortfall, force_mandatory_split=force_mandatory_split,
        )
        if (
            _is_solve_ok(mc, md, forbid_boost_shortfall=forbid_sf, max_bus_att=fctx.max_bus_att)
            and _trial_caps_honored(sin, md, use_mand, cid, mid, fctx.mand_post_caps)
        ):
            hi_ok, cur_p, cur_m, best_c, best_d, found_tighter = mid, mp, mm, mc, md, True
        else:
            lo_bad = mid
    if not found_tighter and hi_ok < hard_lim - 1e-6:
        pp, pm = _set_trial_cut_cap(sin, use_mand, cid, hi_ok, hard_pair, (cur_p, cur_m), fctx.mand_post_caps)
        pc, pd = _run_solve_pass(
            sin, pp, pm, allow_boost_shortfall=fctx.allow_boost_shortfall, force_mandatory_split=force_mandatory_split,
        )
        if _is_solve_ok(pc, pd, forbid_boost_shortfall=forbid_sf, max_bus_att=fctx.max_bus_att):
            cur_p, cur_m = pp, pm
    reason = _diagnose_post_headroom_rail_reason(sin, best_d, pinfo.driver_node)
    return cur_p, cur_m, best_c, best_d, reason


def _run_cut_fallback_loop(
    fctx: _PostFallbackCtx,
    use_mand: bool,
    active_post: Mapping[int, _PostHeadroomCutCap],
    init_state: tuple[CoupledSolveResult, DiscreteSolveResult],
    *,
    force_mandatory_split: bool = False,
) -> tuple[CoupledSolveResult, DiscreteSolveResult, dict[str, str]]:
    """Sequentially enforce/bisect each cut cap in *active_post*."""
    cur_p, cur_m = dict(fctx.hard_pref), dict(fctx.hard_mand)
    best_c, best_d = init_state
    clamped_by_node: dict[str, str] = {}
    for cid in sorted(active_post):
        pinfo = active_post[cid]
        cur_p, cur_m, best_c, best_d, reason = _bisect_single_cut_cap(
            fctx, use_mand, cid, pinfo, (cur_p, cur_m, best_c, best_d),
            force_mandatory_split=force_mandatory_split,
        )
        if reason is not None:
            clamped_by_node[pinfo.driver_node] = reason
        if not force_mandatory_split and best_d.optional_split_applied:
            break
    return best_c, best_d, clamped_by_node


def _try_mandatory_split_fallback(
    fctx: _PostFallbackCtx,
    merged_m: Mapping[int, float],
) -> tuple[CoupledSolveResult, DiscreteSolveResult, dict[str, str]] | None:
    """Run independent mandatory-subclass post-fader headroom fallback on split-eligible DAGs."""
    forbid_sf = not fctx.allow_boost_shortfall
    tc_m, td_m = _run_mandatory_solve_pass(fctx.sin, merged_m, allow_boost_shortfall=fctx.allow_boost_shortfall)
    if _is_solve_ok(tc_m, td_m, forbid_boost_shortfall=forbid_sf, max_bus_att=fctx.max_bus_att):
        return tc_m, td_m, {}
    cont_mh, disc_mh = _run_mandatory_solve_pass(
        fctx.sin, fctx.hard_mand, allow_boost_shortfall=fctx.allow_boost_shortfall,
    )
    if not _is_solve_ok(cont_mh, disc_mh, forbid_boost_shortfall=forbid_sf, max_bus_att=fctx.max_bus_att):
        return None
    return _run_cut_fallback_loop(
        fctx, True, fctx.mand_post_caps, (cont_mh, disc_mh), force_mandatory_split=True,
    )


def _apply_post_headroom_rail_fallback(
    sin: _SolveInputs,
    hard_caps: Mapping[int, float],
    mand_hard_caps: Mapping[int, float],
    post_caps: Mapping[int, _PostHeadroomCutCap],
    mand_post_caps: Mapping[int, _PostHeadroomCutCap],
) -> tuple[CoupledSolveResult, DiscreteSolveResult, DiscreteSolveResult, dict[str, str]] | None:
    """Relax only conflicting post-fader headroom caps to the tightest feasible rail bound."""
    allow_sf = False
    cont_hard, disc_hard = _run_solve_pass(sin, hard_caps, mand_hard_caps, allow_boost_shortfall=False)
    if not _is_solve_ok(cont_hard, disc_hard):
        allow_sf = True
        cont_hard, disc_hard = _run_solve_pass(sin, hard_caps, mand_hard_caps, allow_boost_shortfall=True)
        if not _is_solve_ok(cont_hard, disc_hard):
            return None
    base_att = _bus_attenuation_ceilings(sin, disc_hard)
    merged_p, merged_m = _merge_cut_caps(hard_caps, post_caps), _merge_cut_caps(mand_hard_caps, mand_post_caps)
    tc_all, td_all = _run_solve_pass(sin, merged_p, merged_m, allow_boost_shortfall=allow_sf)
    if _is_solve_ok(tc_all, td_all, forbid_boost_shortfall=not allow_sf, max_bus_att=base_att):
        return tc_all, td_all, disc_hard, {}
    fctx = _PostFallbackCtx(sin, hard_caps, mand_hard_caps, mand_post_caps, allow_sf, base_att)
    can_split = sin.mand_nodes is not None and sin.mand_discrete is not None and bool(mand_post_caps)
    if disc_hard.optional_split_applied and can_split:
        best_c, best_d, clamped_by_node = _run_cut_fallback_loop(
            fctx, True, mand_post_caps, (cont_hard, disc_hard), force_mandatory_split=True,
        )
        return best_c, best_d, disc_hard, clamped_by_node
    best_c, best_d, clamped_by_node = _run_cut_fallback_loop(
        fctx, False, post_caps, (cont_hard, disc_hard), force_mandatory_split=False,
    )
    if can_split and (best_d.optional_split_applied or clamped_by_node):
        mand_res = _try_mandatory_split_fallback(fctx, merged_m)
        if mand_res is not None:
            mc, md, m_clamped = mand_res
            decomp = sin.pctx.decomp
            if (
                best_d.optional_split_applied
                or _mand_cap_overshoot(decomp, md, mand_post_caps)
                < _mand_cap_overshoot(decomp, best_d, mand_post_caps) - 0.05
            ):
                return mc, md, disc_hard, m_clamped
    return best_c, best_d, disc_hard, clamped_by_node


def _build_post_headroom_bindings(
    sin: _SolveInputs,
    disc_res: DiscreteSolveResult,
    hard_caps: Mapping[int, float],
    mand_hard_caps: Mapping[int, float],
    post_caps: Mapping[int, _PostHeadroomCutCap],
    mand_post_caps: Mapping[int, _PostHeadroomCutCap],
    *,
    unconstrained_disc: DiscreteSolveResult | None = None,
    clamped_by_node: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build per-cut post-fader headroom shift attribution for UI/popover transparency."""
    if not sin.pctx.cfg.post_headroom_enabled:
        return {}
    use_mand = disc_res.optional_split_applied and bool(mand_post_caps)
    active_post = mand_post_caps if use_mand else post_caps
    active_hard = mand_hard_caps if use_mand else hard_caps
    if not active_post:
        return {}
    clamped_nodes = clamped_by_node or {}
    _in_map, out_map = _active_cut_maps(sin.pctx.decomp, use_mand)
    clamped_by_cid: dict[int, str] = {}
    for drv_nm, rsn in clamped_nodes.items():
        if (dcid := out_map.get(drv_nm)) is not None:
            clamped_by_cid.setdefault(dcid, rsn)
    tol = max(sin.pctx.cfg.fader_step_db, 1.0) + 0.05
    may_bind = bool(clamped_by_cid) or disc_res.optional_split_applied or any(
        (ach := disc_res.cut_targets_db.get(cid)) is not None
        and pinfo.cap_phi_db < active_hard.get(cid, float("inf")) - 1e-6
        and ach >= pinfo.cap_phi_db - tol
        for cid, pinfo in active_post.items()
    )
    ref_disc = unconstrained_disc
    if ref_disc is None and may_bind:
        _rc, rd = _run_solve_pass(sin, hard_caps, mand_hard_caps)
        if rd.status == "verified":
            ref_disc = rd
    bindings: dict[str, dict[str, Any]] = {}
    for cid, pinfo in sorted(active_post.items()):
        achieved = disc_res.cut_targets_db.get(cid)
        if achieved is None:
            continue
        uncon = _lookup_cut_potential_for_node(sin.pctx.decomp, ref_disc, pinfo.driver_node, achieved)
        extra = norm_zero(round(achieved - uncon, 2))
        is_clamped = cid in clamped_by_cid
        bindings[f"C{cid}"] = {
            "cap_db": round(float(sin.pctx.cfg.post_max_peak_db), 2),
            "cap_phi_db": round(float(pinfo.cap_phi_db), 3),
            "achieved_phi_db": round(float(achieved), 3),
            "unconstrained_phi_db": round(float(uncon), 3),
            "extra_shift_db": extra,
            "driver_node": pinfo.driver_node,
            "driver_raw_peak_db": round(float(pinfo.driver_raw_peak_db), 2),
            "achieved_peak_db": round(float(pinfo.driver_raw_peak_db + achieved), 2),
            "active": bool(extra <= -0.05 or is_clamped),
            "clamped": is_clamped,
            "clamped_reason": clamped_by_cid.get(cid, ""),
        }
    return bindings


def _solve_continuous_and_discrete(
    pctx: _PlacementContext,
    coupled: list[CoupledNodeSpec],
    discrete: list[DiscreteNodeSpec],
    rt: _RoutedTrimsBundle,
    nodes: Mapping[str, SignalFlowNode],
    mand_pair: tuple[list[CoupledNodeSpec], list[DiscreteNodeSpec]] | None,
) -> tuple[
    CoupledSolveResult,
    DiscreteSolveResult,
    PathIntervalReport,
    dict[str, tuple[float, float, bool, float]],
    dict[str, dict[str, Any]],
]:
    cut_anchors = _resolve_cut_anchors(pctx, rt, use_mandatory=False)
    hard_caps = _collect_cut_caps(pctx, rt.terminal_trims, rt.stageable_trims, rt.main_in, rt.main_out, rt.down_gains, use_mandatory=False)
    mand_nodes = mand_pair[0] if mand_pair is not None else None
    mand_discrete = mand_pair[1] if mand_pair is not None else None
    mand_anchors = _resolve_cut_anchors(pctx, rt, use_mandatory=True) if mand_nodes is not None else {}
    mand_hard_caps = (
        _collect_cut_caps(pctx, rt.terminal_trims, rt.stageable_trims, rt.main_in, rt.main_out, rt.down_gains, use_mandatory=True)
        if mand_nodes is not None else {}
    )
    post_caps = _collect_post_headroom_cut_caps(pctx, rt, cut_anchors, use_mandatory=False)
    mand_post_caps = (
        _collect_post_headroom_cut_caps(pctx, rt, mand_anchors, use_mandatory=True)
        if mand_nodes is not None else {}
    )
    order_set = set(pctx.order)
    routed_strict = tuple(
        g for g in pctx.cfg.strict_groups
        if all(m in order_set for m in g[1]) and (len(g) < 3 or not g[2] or g[2] in order_set)
    )
    sin = _SolveInputs(pctx, coupled, discrete, rt, nodes, mand_nodes, mand_discrete, cut_anchors, mand_anchors, routed_strict)
    merged_p, merged_m = _merge_cut_caps(hard_caps, post_caps), _merge_cut_caps(mand_hard_caps, mand_post_caps)
    has_post = bool(post_caps or mand_post_caps)
    cont_res, disc_res = _run_solve_pass(sin, merged_p, merged_m, allow_boost_shortfall=not has_post)
    uncon_disc: DiscreteSolveResult | None = None
    clamped_by_node: dict[str, str] = {}
    if has_post and not _is_solve_ok(
        cont_res, disc_res, forbid_boost_shortfall=True, max_bus_att=_bus_attenuation_ceilings(sin, None),
    ):
        fb = _apply_post_headroom_rail_fallback(sin, hard_caps, mand_hard_caps, post_caps, mand_post_caps)
        if fb is not None:
            cont_res, disc_res, uncon_disc, clamped_by_node = fb
        else:
            cont_res, disc_res = _run_solve_pass(sin, hard_caps, mand_hard_caps, allow_boost_shortfall=True)
    if pctx.cfg.lock_leaves and disc_res.status == "infeasible" and rt.stageable_trims:
        disc_res = _locked_leaf_clamped_fallback(pctx, discrete, rt, nodes)
    bindings = _build_post_headroom_bindings(
        sin, disc_res, hard_caps, mand_hard_caps, post_caps, mand_post_caps,
        unconstrained_disc=uncon_disc, clamped_by_node=clamped_by_node,
    )
    term_evals = _compute_terminal_decisions(pctx, disc_res, rt, nodes)
    deltas, exact_deltas = _build_path_deltas(pctx, disc_res, term_evals, rt)
    path_rep = validate_realized_path_intervals(
        pctx.order, rt.main_in, leaves=rt.active_leaves, node_deltas_db=deltas,
        strict_groups=pctx.cfg.strict_groups, exact_node_deltas=exact_deltas or None,
        spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
    )
    return cont_res, disc_res, path_rep, term_evals, bindings


def _active_routed_edges_and_leaves(
    order: Sequence[str],
    edges: Sequence[SignalFlowEdge],
    audio_tracks: Mapping[str, MixerTrack],
    baseline: Mapping[str, BaselineNodeMetrics],
) -> tuple[list[str], list[tuple[str, str]], dict[str, list[str]], dict[str, list[str]], list[str]]:
    active_nodes = {n for n, m in baseline.items() if m.is_active}
    raw_main_targets: dict[str, list[str]] = {n: [] for n in order}
    all_out: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        if e.kind != "main" or e.source not in baseline or e.target not in baseline:
            continue
        raw_main_targets[e.source].append(e.target)
        if e.source in active_nodes and e.target in active_nodes:
            all_out[e.source].append(e.target)

    # Backward reachability to a live dry output (Master or external output_bus)
    live_reach: set[str] = set()
    for n in reversed(order):
        if n not in active_nodes:
            continue
        trk = audio_tracks[n]
        if trk.track_type == "Master":
            live_reach.add(n)
        elif all_out[n]:
            if any(t in live_reach for t in all_out[n]):
                live_reach.add(n)
        elif not raw_main_targets[n] and bool(trk.output_bus):
            live_reach.add(n)

    active_leaves = [
        n for n in order
        if n in live_reach
        and baseline[n].is_leaf
        and baseline[n].is_audible
        and not baseline[n].is_skipped
        and not baseline[n].is_noise_floor
    ]
    # Forward reachability from active_leaves: excludes empty FX buses, muted branches, disconnected leaves
    routed_set: set[str] = set(active_leaves)
    for n in order:
        if n in routed_set:
            for nxt in all_out[n]:
                if nxt in live_reach:
                    routed_set.add(nxt)
    routed_order = [n for n in order if n in routed_set]
    main_edges: list[tuple[str, str]] = []
    main_in: dict[str, list[str]] = {n: [] for n in routed_order}
    main_out: dict[str, list[str]] = {n: [] for n in routed_order}
    for n in routed_order:
        for nxt in all_out[n]:
            if nxt in routed_set:
                main_edges.append((n, nxt))
                main_in[nxt].append(n)
                main_out[n].append(nxt)
    return routed_order, main_edges, main_in, main_out, active_leaves


def evaluate_all_stem_prints(
    nodes: Mapping[str, SignalFlowNode],
    taps: Sequence[StemPrintTapTuple],
    *,
    unrounded_peaks: Mapping[str, tuple[float | None, float | None, float | None, float | None]] | None = None,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Evaluate all configured pre-/post-fader stem print taps on exact float64 levels."""
    from .dry_null import StemPrintTapSpec, evaluate_stem_print_tap

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    all_ok = True
    raw_map = unrounded_peaks or {}
    for tap in taps:
        node_name, tap_pt, cap_db, tp_cap_db = _unpack_stem_print_tap(tap)
        nd = nodes.get(node_name)
        pt: Literal["pre_fader", "post_fader"] = "pre_fader" if str(tap_pt) == "pre_fader" else "post_fader"
        if nd is None:
            all_ok = False
            errors.append(f"Stem print tap node '{node_name}' not found")
            results.append({"node_name": node_name, "tap_point": pt, "passed": False, "status": "unavailable"})
            continue
        raw_pre_pk, raw_post_pk, raw_pre_tp, raw_post_tp = raw_map.get(node_name, (None, None, None, None))
        res = evaluate_stem_print_tap(
            nd,
            StemPrintTapSpec(
                node_name=node_name, tap_point=pt,
                peak_limit_db=cap_db, true_peak_limit_dbtp=tp_cap_db,
            ),
            measured_pre_fader_peak_db=raw_pre_pk,
            measured_post_fader_peak_db=raw_post_pk,
            measured_pre_fader_tp_db=raw_pre_tp,
            measured_post_fader_tp_db=raw_post_tp,
        )
        results.append(res.to_dict())
        if not res.passed:
            all_ok = False
            errors.append(res.detail)
    return results, errors, all_ok


def _is_dry_output_verified(
    dry_pk: float | None,
    dry_tp: float | None,
    dry_tp_unv: bool,
    routed_order: Sequence[str],
    main_out: Mapping[str, list[str]],
    baseline: Mapping[str, BaselineNodeMetrics],
    active_leaves: Sequence[str],
) -> bool:
    has_silent_sink = any(
        (not main_out.get(n)) and (baseline[n].is_cancellation_silent or baseline[n].is_pan_silent)
        for n in routed_order
    )
    if dry_pk is None:
        return bool(has_silent_sink and not dry_tp_unv and active_leaves)
    return (
        dry_pk <= DRY_OUTPUT_PEAK_CAP_DB + _SAFETY_EPS_DB
        and not dry_tp_unv
        and (dry_tp is None or dry_tp <= DRY_OUTPUT_TRUE_PEAK_CAP_DBTP + _SAFETY_EPS_DB)
    )


def _downstream_of_overrides(
    nodes: Mapping[str, SignalFlowNode],
    main_out: Mapping[str, list[str]],
) -> set[str]:
    """Return all nodes reachable downstream of any manually overridden bus."""
    seeds = [nm for nm, nd in nodes.items() if nd.is_overridden]
    seen: set[str] = set()
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in main_out.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _record_trim_rail_clamps(
    nodes: Mapping[str, SignalFlowNode],
    baseline: Mapping[str, BaselineNodeMetrics],
    stageable_trims: Mapping[str, TrimPluginInfo],
    terminal_trims: Mapping[str, TrimPluginInfo],
    in_pots: Mapping[int, float],
    decomp: DagCutDecomposition,
    *,
    optional_split_applied: bool = False,
) -> None:
    """Stamp ``trim_clamped_excess_db`` on buses whose required trim exceeds physical trim rails."""
    in_map, _out_map = _active_cut_maps(decomp, optional_split_applied)
    for nm, tspec in (*stageable_trims.items(), *terminal_trims.items()):
        m = baseline.get(nm)
        nd = nodes.get(nm)
        if m is None or nd is None or not m.is_audible or m.is_cancellation_silent:
            continue
        in_cid = in_map.get(nm)
        in_pot = in_pots.get(in_cid, 0.0) if in_cid is not None else 0.0
        req_trim = m.intrinsic_gain_db - in_pot
        if req_trim < tspec.min_db - 1e-6:
            nd.trim_clamped_excess_db = round(tspec.min_db - req_trim, 2)
        elif req_trim > tspec.max_db + 1e-6:
            nd.trim_clamped_excess_db = round(req_trim - tspec.max_db, 2)


def _dry_output_conflict_messages(
    dry_pk: float | None,
    dry_tp: float | None,
    dry_tp_unv: bool,
    dry_ok: bool,
    has_audible_signal: bool,
) -> list[str]:
    if dry_ok or not has_audible_signal:
        return []
    msgs: list[str] = []
    if dry_pk is not None and dry_pk > DRY_OUTPUT_PEAK_CAP_DB + _SAFETY_EPS_DB:
        msgs.append(f"Dry output peak {dry_pk:+.2f} dBFS exceeds {DRY_OUTPUT_PEAK_CAP_DB:+.1f} dBFS safety limit")
    if dry_tp is not None and dry_tp > DRY_OUTPUT_TRUE_PEAK_CAP_DBTP + _SAFETY_EPS_DB:
        msgs.append(f"Dry output True Peak {dry_tp:+.2f} dBTP exceeds {DRY_OUTPUT_TRUE_PEAK_CAP_DBTP:+.1f} dBTP safety limit")
    if dry_tp_unv:
        msgs.append("Dry output True Peak could not be verified below -1.0 dBTP")
    return msgs or ["Dry output safety verification failed"]


def _resolve_headroom_bands(
    limits: HostGainLimits,
    cfg: DagPlacementConfig,
) -> tuple[DawHeadroomBand, DawHeadroomBand]:
    hm = normalize_headroom_mode(cfg.headroom_mode)
    leaf_band = resolve_daw_headroom_band(
        limits.fader_max_db, mode=hm, custom_headroom_db=cfg.headroom_db,
        outlier_headroom_db=cfg.outlier_headroom_db, quant_margin_db=cfg.leaf_quant_step_db,
    )
    bus_band = resolve_daw_headroom_band(
        limits.fader_max_db, mode=hm, custom_headroom_db=cfg.headroom_db,
        outlier_headroom_db=cfg.outlier_headroom_db, quant_margin_db=0.0,
    )
    return leaf_band, bus_band


def _finalize_placement_outcome(
    nodes: dict[str, SignalFlowNode],
    pctx: _PlacementContext,
    rt: _RoutedTrimsBundle,
    sol: tuple[CoupledSolveResult, DiscreteSolveResult, PathIntervalReport],
    stamped: tuple[float | None, float | None, bool, float, bool, dict[str, tuple[float | None, float | None, float | None, float | None]]],
    labels: tuple[dict[str, str], dict[str, list[str]], set[str], set[str]],
    *,
    held_audible_leaves: list[str] | None = None,
    post_headroom_bindings: Mapping[str, dict[str, Any]] | None = None,
) -> DagPlacementOutcome:
    cont_res, disc_res, path_rep = sol
    raw_dry_pk, raw_dry_tp, rr_red, max_sf, dry_tp_unv, unrounded_peaks = stamped
    cut_labels, cut_members, selected_leaves, active_leaf_set = labels
    held_list = list(held_audible_leaves or ())
    has_audible_signal = bool(rt.active_leaves or held_list or raw_dry_pk is not None)
    print_results, print_errs, prints_ok = evaluate_all_stem_prints(
        nodes, pctx.cfg.stem_print_taps, unrounded_peaks=unrounded_peaks,
    )
    ovr_down = _downstream_of_overrides(nodes, rt.main_out)
    path_viols = tuple(v for v in path_rep.violations if not any(v.startswith(f"{dn}:") for dn in ovr_down))
    dry_ok = _is_dry_output_verified(raw_dry_pk, raw_dry_tp, dry_tp_unv, pctx.order, rt.main_out, pctx.baseline, rt.active_leaves) and prints_ok
    dry_msgs = _dry_output_conflict_messages(raw_dry_pk, raw_dry_tp, dry_tp_unv, dry_ok, has_audible_signal)
    conflicts = [c for c in (cont_res.conflict_detail, disc_res.conflict_detail, *path_viols, *path_rep.strict_violations, *print_errs, *dry_msgs) if c]
    path_ok = (not path_viols) and (not path_rep.strict_violations)
    feasible = (
        cont_res.status in ("optimal_fast", "optimal_coupled")
        and disc_res.status == "verified"
        and path_ok
        and prints_ok
        and (dry_ok or not has_audible_signal)
    )
    return DagPlacementOutcome(
        feasible=feasible, decomp=pctx.decomp, continuous=cont_res, discrete=disc_res, path_report=path_rep,
        cut_potentials={f"C{k}": round(v, 3) for k, v in disc_res.cut_targets_db.items()},
        cut_labels=cut_labels, cut_members=cut_members,
        optional_cuts_split=disc_res.optional_split_applied,
        leaf_cut_shift_db=round(disc_res.cut_targets_db.get(0, 0.0), 2),
        taper_health=_compute_taper_health_summary(nodes, pctx.baseline, selected_leaves, active_leaf_set, pctx.leaf_band),
        dry_output_peak_db=round(raw_dry_pk, 2) if raw_dry_pk is not None else None,
        dry_output_true_peak_db=round(raw_dry_tp, 2) if raw_dry_tp is not None else None,
        dry_output_verified=dry_ok, true_peak_unverified=dry_tp_unv,
        ride_room_reduced=rr_red, max_ride_room_shortfall_db=max_sf,
        reduced_allowance_disclosed=bool(pctx.leaf_band.reduced_allowance_disclosed or pctx.bus_band.reduced_allowance_disclosed),
        conflict_diagnostics=conflicts,
        cancellation_silent_nodes=[n for n, m in pctx.baseline.items() if m.is_cancellation_silent],
        stem_print_results=print_results, unrounded_node_peaks=unrounded_peaks,
        held_audible_leaves=held_list,
        post_headroom_enabled=bool(pctx.cfg.post_headroom_enabled),
        post_max_peak_db=round(float(pctx.cfg.post_max_peak_db), 2),
        post_headroom_bindings={k: dict(v) for k, v in (post_headroom_bindings or {}).items()},
    )


def solve_dag_fader_placement(
    order: list[str],
    edges: list[SignalFlowEdge],
    audio_tracks: Mapping[str, MixerTrack],
    nodes: dict[str, SignalFlowNode],
    baseline: Mapping[str, BaselineNodeMetrics],
    *,
    terminal_nodes: set[str],
    post_terminal_nodes: set[str],
    trim_policy: TrimPolicyConfig,
    has_trim_capability: bool,
    limits: HostGainLimits,
    cfg: DagPlacementConfig,
) -> DagPlacementOutcome:
    """Solve v13 single-pass DAG-cut fader placement + discrete host grids + path validation."""
    routed_order, main_edges, main_in, main_out, active_leaves = _active_routed_edges_and_leaves(
        order, edges, audio_tracks, baseline,
    )
    active_leaf_set = set(active_leaves)
    sinks = [n for n in routed_order if not main_out.get(n)]
    stageable_trims, terminal_trims, fixed_nodes = _classify_trims_and_fixed(
        routed_order, audio_tracks, nodes, baseline,
        terminal_sets=(terminal_nodes, post_terminal_nodes),
        trim_policy=trim_policy, has_trim_capability=has_trim_capability, cfg=cfg,
    )
    decomp = decompose_dag_cuts(
        routed_order, main_edges, leaves=active_leaves, sinks=sinks,
        locked_passthrough_nodes=fixed_nodes, terminal_nodes=terminal_nodes | post_terminal_nodes,
    )
    leaf_band, bus_band = _resolve_headroom_bands(limits, cfg)
    down_gains = _downstream_fixed_gains(routed_order, main_out, baseline, stageable_trims, terminal_trims)
    pctx = _PlacementContext(routed_order, audio_tracks, baseline, decomp, leaf_band, bus_band, limits, cfg, trim_policy)
    fader_only_faders = _compute_fader_only_buses(
        pctx, main_in, nodes, (terminal_nodes, post_terminal_nodes), has_trim_capability,
    )
    active_main_out_nodes = frozenset(
        e.source for e in edges
        if e.kind == "main" and e.source in baseline and e.target in baseline
        and baseline[e.source].is_active and baseline[e.target].is_active
    )
    rt = _RoutedTrimsBundle(
        main_edges, main_in, main_out, active_leaves, stageable_trims, terminal_trims,
        down_gains, fader_only_faders, active_main_out_nodes,
        frozenset(terminal_nodes), frozenset(post_terminal_nodes),
    )
    eff_leaf_gains = {k: _effective_leaf_baseline_and_bounds(k, v, pctx)[0] for k, v in baseline.items() if v.is_leaf and k in active_leaf_set}
    selected_leaves, auto_leaves = rank_leaf_outliers(
        {k: v for k, v in baseline.items() if (not v.is_leaf) or (k in active_leaf_set)},
        cfg.rebalance_mode, effective_gains=eff_leaf_gains,
    )
    coupled, discrete, meta_by_node, canonical_leaf, ovr_buses = _collect_specs_for_placement(
        pctx, stageable_trims, terminal_trims, main_in, down_gains, selected_leaves, auto_leaves, active_leaf_set,
    )
    mand_pair = _rekey_mandatory_with_proxy(coupled, discrete, decomp, canonical_leaf, ovr_buses)
    cont_res, disc_res, path_rep, term_evals, ph_bindings = _solve_continuous_and_discrete(
        pctx, coupled, discrete, rt, nodes, mand_pair,
    )
    if cont_res.status == "infeasible" or disc_res.status != "verified":
        _record_trim_rail_clamps(
            nodes, baseline, stageable_trims, terminal_trims, disc_res.cut_targets_db, decomp,
            optional_split_applied=disc_res.optional_split_applied,
        )
    cut_labels, node_badges, cut_members = _assign_cut_display_labels(
        decomp, nodes, set(stageable_trims), terminal_nodes, post_terminal_nodes,
        optional_split_applied=disc_res.optional_split_applied,
    )
    stamped = _stamp_all_nodes(nodes, pctx, disc_res, path_rep, rt, meta_by_node, node_badges, term_evals)
    held_audible = [
        n for n in order
        if n in baseline and baseline[n].is_leaf and baseline[n].is_active
        and baseline[n].is_audible and (baseline[n].is_skipped or baseline[n].is_noise_floor)
    ]
    return _finalize_placement_outcome(
        nodes, pctx, rt, (cont_res, disc_res, path_rep), stamped,
        (cut_labels, cut_members, selected_leaves, active_leaf_set),
        held_audible_leaves=held_audible,
        post_headroom_bindings=ph_bindings,
    )
