"""Deterministic mathematical optimality certificates (KKT / SciPy HiGHS / brute-force discrete oracle)
and musical mix-ergonomics benchmarks comparing SessionPrep v13 against naive fader-balancing baselines.

Can also be executed directly to print reproducible Markdown comparison tables:
    uv run python tests/unit/test_solver_optimality_and_benchmarks.py
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog

from sessionpreplib.config import FADER_REBALANCE_P95, FADER_REBALANCE_P100, default_config
from sessionpreplib.fader_grid import (
    DiscreteNodeSpec,
    HostControlGrid,
    _realize_cut_nodes_exact,
    solve_discrete_host_grid,
)
from sessionpreplib.fader_taper import (
    HEADROOM_MODE_AUTO_BALANCED,
    CoupledNodeSpec,
    CoupledSolveResult,
    huber_derivative,
    huber_loss,
    resolve_daw_headroom_band,
    solve_continuous_gain_plan,
)
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.signal_flow.dag_placement import (
    BaselineNodeMetrics,
    DagPlacementConfig,
    solve_dag_fader_placement,
)
from sessionpreplib.signal_flow.math import compute_peak_capped_gain
from sessionpreplib.signal_flow.models import (
    HostGainLimits,
    MixerInsert,
    MixerTrack,
    SignalFlowEdge,
    SignalFlowNode,
    TrimPluginInfo,
    TrimPolicyConfig,
)

# ── Independent Polytope Builder & KKT Variational Certificate (SciPy HiGHS) ─


@dataclass(frozen=True, slots=True)
class _IndependentPolytope:
    cut_ids: tuple[int, ...]
    cut_idx: dict[int, int]
    relax_keys: tuple[str, ...]
    relax_idx: dict[str, int]
    term_ids: tuple[str, ...]
    term_idx: dict[str, int]
    excess_ids: tuple[str, ...]
    excess_idx: dict[str, int]
    excess_weights: dict[int, float]
    n_vars: int
    a_ub: np.ndarray
    b_ub: np.ndarray
    a_eq: np.ndarray
    b_eq: np.ndarray
    bounds: list[tuple[float | None, float | None]]


def _build_independent_polytope(
    nodes: Sequence[CoupledNodeSpec],
    *,
    cut_anchors: Mapping[int, float] = (),  # type: ignore[assignment]
    output_caps_by_cut: Mapping[int, float] = (),  # type: ignore[assignment]
) -> _IndependentPolytope:
    """Build exact §2.8/§2.9 linear constraints directly from CoupledNodeSpec without touching fader_taper internals."""
    anchors = dict(cut_anchors) if cut_anchors else {}
    caps = dict(output_caps_by_cut) if output_caps_by_cut else {}
    cut_set = set(anchors) | set(caps)
    min_bud: dict[str, float] = {}
    for nd in nodes:
        cut_set.add(nd.out_cut)
        if nd.in_cut is not None:
            cut_set.add(nd.in_cut)
        if not nd.is_passthrough and not nd.is_trim_only_terminal:
            rk = nd.shared_relax_group or nd.node_id
            min_bud[rk] = nd.relaxation_budget_db if rk not in min_bud else min(min_bud[rk], nd.relaxation_budget_db)

    cut_ids = tuple(sorted(cut_set))
    relax_keys = tuple(sorted(k for k, b in min_bud.items() if b > 1e-9))
    term_ids = tuple(sorted(nd.node_id for nd in nodes if nd.is_trim_only_terminal))
    excess_ids = tuple(sorted(
        nd.node_id for nd in nodes
        if not nd.is_passthrough and not nd.is_trim_only_terminal
        and nd.fixed_fader_db is None and nd.preferred_fader_max_db < nd.fader_max_db - 1e-9
    ))
    cut_idx = {c: i for i, c in enumerate(cut_ids)}
    b_r = len(cut_ids)
    relax_idx = {k: b_r + i for i, k in enumerate(relax_keys)}
    b_t = b_r + len(relax_keys)
    term_idx = {k: b_t + i for i, k in enumerate(term_ids)}
    b_e = b_t + len(term_ids)
    excess_idx = {k: b_e + i for i, k in enumerate(excess_ids)}
    n_vars = b_e + len(excess_ids)

    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_vars
    for rk, idx in relax_idx.items():
        bounds[idx] = (0.0, min_bud[rk])
    for nd in nodes:
        if nd.is_trim_only_terminal:
            hi = min(nd.pre_gain_max_db, nd.reference_trim_db) if nd.attenuate_only else nd.pre_gain_max_db
            bounds[term_idx[nd.node_id]] = (nd.pre_gain_min_db, hi)
    for idx in excess_idx.values():
        bounds[idx] = (0.0, None)

    ub_rows: list[list[float]] = []
    ub_rhs: list[float] = []
    eq_rows: list[list[float]] = []
    eq_rhs: list[float] = []
    ex_w: dict[int, float] = {}

    def _ub(terms: Sequence[tuple[int, float]], rhs: float) -> None:
        row = [0.0] * n_vars
        for col, coef in terms:
            row[col] += coef
        ub_rows.append(row)
        ub_rhs.append(rhs)

    def _eq(terms: Sequence[tuple[int, float]], rhs: float) -> None:
        row = [0.0] * n_vars
        for col, coef in terms:
            row[col] += coef
        eq_rows.append(row)
        eq_rhs.append(rhs)

    for c, v in sorted(anchors.items()):
        _eq([(cut_idx[c], 1.0)], v)
    for c, cap in sorted(caps.items()):
        _ub([(cut_idx[c], 1.0)], cap)
    for nd in nodes:
        yi = cut_idx[nd.out_cut]
        xi = cut_idx[nd.in_cut] if nd.in_cut is not None else None
        if nd.is_passthrough:
            if xi is not None and xi != yi:
                _eq([(yi, 1.0), (xi, -1.0)], 0.0)
            continue
        if nd.is_trim_only_terminal:
            ti = term_idx[nd.node_id]
            _ub([(ti, 1.0)] + ([(xi, 1.0)] if xi is not None else []), nd.baseline_gain_db)
            _eq([(yi, 1.0), (ti, -1.0)] + ([(xi, -1.0)] if xi is not None else []), -nd.reference_trim_db)
            if nd.output_delta_cap_db is not None:
                _ub([(yi, 1.0)], nd.output_delta_cap_db)
            continue
        ri = relax_idx.get(nd.shared_relax_group or nd.node_id)
        r_pos = [(ri, 1.0)] if ri is not None else []
        r_neg = [(ri, -1.0)] if ri is not None else []
        _ub(r_pos + ([(xi, -1.0)] if xi is not None else []), nd.pre_gain_max_db - nd.baseline_gain_db)
        _ub(r_neg + ([(xi, 1.0)] if xi is not None else []), nd.baseline_gain_db - nd.pre_gain_min_db)
        if nd.fixed_fader_db is not None:
            _eq([(yi, 1.0)] + r_neg, nd.fixed_fader_db - nd.raw_fader_db)
            continue
        _ub([(yi, 1.0)] + r_neg, nd.fader_max_db - nd.raw_fader_db)
        _ub([(yi, -1.0)] + r_pos, nd.raw_fader_db - nd.fader_min_db)
        if nd.node_id in excess_idx:
            ei = excess_idx[nd.node_id]
            _ub([(yi, 1.0)] + r_neg + [(ei, -1.0)], nd.preferred_fader_max_db - nd.raw_fader_db)
            ex_w[ei] = nd.weight

    a_ub = np.asarray(ub_rows, dtype=np.float64) if ub_rows else np.zeros((0, n_vars), dtype=np.float64)
    b_ub = np.asarray(ub_rhs, dtype=np.float64) if ub_rhs else np.zeros(0, dtype=np.float64)
    a_eq = np.asarray(eq_rows, dtype=np.float64) if eq_rows else np.zeros((0, n_vars), dtype=np.float64)
    b_eq = np.asarray(eq_rhs, dtype=np.float64) if eq_rhs else np.zeros(0, dtype=np.float64)
    return _IndependentPolytope(
        cut_ids, cut_idx, relax_keys, relax_idx, term_ids, term_idx, excess_ids, excess_idx,
        ex_w, n_vars, a_ub, b_ub, a_eq, b_eq, bounds,
    )


def _certify_continuous_kkt_optimality(
    tag: str,
    nodes: Sequence[CoupledNodeSpec],
    res: CoupledSolveResult,
    *,
    cut_anchors: Mapping[int, float] = (),  # type: ignore[assignment]
    output_caps_by_cut: Mapping[int, float] = (),  # type: ignore[assignment]
) -> None:
    """Independently certify via SciPy HiGHS: (1) min excess, (2) KKT variational optimality of Huber J(Phi), (3) min relaxation."""
    poly = _build_independent_polytope(nodes, cut_anchors=cut_anchors, output_caps_by_cut=output_caps_by_cut)

    # 1. Certify true minimum weighted ride-room excess
    c_ex = np.zeros(poly.n_vars, dtype=np.float64)
    for ei, w in poly.excess_weights.items():
        c_ex[ei] = w
    lp_ex = linprog(c_ex, A_ub=poly.a_ub, b_ub=poly.b_ub, A_eq=poly.a_eq, b_eq=poly.b_eq, bounds=poly.bounds, method="highs")
    assert lp_ex.success, f"{tag}: HiGHS found polytope infeasible while solver returned {res.status}"
    assert abs(res.total_ride_room_excess_db - float(lp_ex.fun)) <= 1e-4, (
        f"{tag}: excess suboptimal: solver={res.total_ride_room_excess_db:.6f} vs HiGHS={lp_ex.fun:.6f}"
    )

    # 2. Certify global KKT variational inequality: min_{z in F*, |x - x*| <= 10} grad_J(z*)^T (z - z*) >= 0
    grad = np.zeros(poly.n_vars, dtype=np.float64)
    z_star = np.zeros(poly.n_vars, dtype=np.float64)
    for c, ci in poly.cut_idx.items():
        z_star[ci] = res.cut_potentials_db[c]
    for nd in nodes:
        if nd.scoring:
            ci = poly.cut_idx[nd.out_cut]
            grad[ci] += nd.weight * huber_derivative(nd.raw_fader_db + z_star[ci], nd.ceiling_db)

    eq_a = poly.a_eq
    eq_b = poly.b_eq
    if poly.excess_weights:
        eq_a = np.vstack([eq_a, c_ex.reshape(1, -1)]) if eq_a.size else c_ex.reshape(1, -1)
        eq_b = np.append(eq_b, float(lp_ex.fun) + 1e-7)

    vi_bounds = list(poly.bounds)
    for _c, ci in poly.cut_idx.items():
        vi_bounds[ci] = (z_star[ci] - 10.0, z_star[ci] + 10.0)
    lp_vi = linprog(grad, A_ub=poly.a_ub, b_ub=poly.b_ub, A_eq=eq_a, b_eq=eq_b, bounds=vi_bounds, method="highs")
    assert lp_vi.success, f"{tag}: KKT VI LP failed: {lp_vi.message}"
    vi_gap = float(lp_vi.fun) - float(np.dot(grad, z_star))
    assert vi_gap >= -1e-4, f"{tag}: KKT OPTIMALITY VIOLATED! Feasible descent direction exists (grad^T d = {vi_gap:.6f})"

    # 3. Certify minimum total relaxation at optimal non-terminal cuts
    term_out = {nd.out_cut for nd in nodes if nd.is_trim_only_terminal}
    c_rel = np.zeros(poly.n_vars, dtype=np.float64)
    for ri in poly.relax_idx.values():
        c_rel[ri] = 1.0
    rel_eq_rows = [eq_a] if eq_a.size else []
    rel_eq_rhs = [eq_b] if eq_b.size else []
    for c, ci in poly.cut_idx.items():
        if c not in term_out:
            r = np.zeros((1, poly.n_vars), dtype=np.float64)
            r[0, ci] = 1.0
            rel_eq_rows.append(r)
            rel_eq_rhs.append(np.array([z_star[ci]]))
    a_eq_r = np.vstack(rel_eq_rows) if rel_eq_rows else np.zeros((0, poly.n_vars))
    b_eq_r = np.concatenate(rel_eq_rhs) if rel_eq_rhs else np.zeros(0)
    lp_rel = linprog(c_rel, A_ub=poly.a_ub, b_ub=poly.b_ub, A_eq=a_eq_r, b_eq=b_eq_r, bounds=poly.bounds, method="highs")
    assert lp_rel.success
    seen_r: dict[str, float] = {}
    for nd in nodes:
        if not nd.is_passthrough and not nd.is_trim_only_terminal:
            rk = nd.shared_relax_group or nd.node_id
            if rk in poly.relax_idx:
                seen_r[rk] = res.node_relaxation_db.get(nd.node_id, 0.0)
    solver_rel_sum = sum(seen_r.values())
    assert solver_rel_sum <= float(lp_rel.fun) + 1e-4, (
        f"{tag}: relaxation suboptimal: solver={solver_rel_sum:.6f} vs HiGHS={lp_rel.fun:.6f}"
    )


# ── Suite A: 48 Static Coupled Multi-Cut KKT Optimality Certificates ─────────


def test_continuous_coupled_kkt_global_optimality_certified_by_scipy_highs() -> None:
    """48 static multi-cut coupled problems prove global KKT optimality (min excess, Huber VI >= 0, min relax) via SciPy HiGHS."""
    ceilings = (6.0, 10.0, 12.0)
    checked = 0
    for idx in range(48):
        ceil = ceilings[idx % 3]
        band = resolve_daw_headroom_band(ceil, mode=HEADROOM_MODE_AUTO_BALANCED)
        p_norm, p_out = band.normal_target_db, band.outlier_target_db
        shift_bias = -4.5 + (idx % 9) * 1.15
        spread = 1.4 + ((idx // 3) % 4) * 1.8
        has_outlier = (idx % 2 == 0)
        has_return_c0 = ((idx // 4) % 2 == 1)
        has_anchor = (idx % 8 == 7)
        has_cap = (idx % 6 == 5)
        has_linked = (idx % 5 == 2)

        # 5 leaves on Cut 0 (with optional outlier & linked pair) + 2 buses on Cut 1 + 1 stem on Cut 2 (or return Cut 0) + Terminal MIX
        b_leaves = [-(shift_bias - spread), -(shift_bias - 0.5 * spread), -shift_bias, -(shift_bias + 0.5 * spread)]
        b_hot = -(shift_bias + spread + (4.2 if has_outlier else 0.0))
        b_b0 = -(-1.2 + (idx % 5) * 0.9)
        b_b1 = -(0.8 - (idx % 4) * 0.8)
        b_s0 = -(-0.5 + (idx % 3) * 1.1)
        s0_out = 0 if has_return_c0 else 2
        mix_in = s0_out
        mix_out = 3

        nodes = [
            CoupledNodeSpec("L0", None, 0, b_leaves[0], -b_leaves[0], ceil, -48.0, 36.0, -96.0, ceil, p_norm, 0.0, True, 1.0, shared_relax_group=("G0" if has_linked else None)),
            CoupledNodeSpec("L1", None, 0, b_leaves[1], -b_leaves[1], ceil, -48.0, 36.0, -96.0, ceil, p_norm, 0.0, (not has_linked), 1.0, shared_relax_group=("G0" if has_linked else None)),
            CoupledNodeSpec("L2", None, 0, b_leaves[2], -b_leaves[2], ceil, -48.0, 36.0, -96.0, ceil, p_norm),
            CoupledNodeSpec("L3", None, 0, b_leaves[3], -b_leaves[3], ceil, -48.0, 36.0, -96.0, ceil, p_norm),
            CoupledNodeSpec("L4", None, 0, b_hot, -b_hot, ceil, -48.0, 36.0, -96.0, ceil, p_out if has_outlier else p_norm, 2.5 if has_outlier else 0.0, scoring=(not has_outlier)),
            CoupledNodeSpec("B0", 0, 1, b_b0, -b_b0, ceil, -24.0, 24.0, -96.0, ceil, p_norm),
            CoupledNodeSpec("B1", 0, 1, b_b1, -b_b1, ceil, -24.0, 24.0, -96.0, ceil, p_norm),
            CoupledNodeSpec("S0", 1, s0_out, b_s0, -b_s0, ceil, -24.0, 24.0, -96.0, ceil, p_norm),
            CoupledNodeSpec("MIX", mix_in, mix_out, -3.5, 0.0, ceil, -24.0, 24.0, 0.0, 0.0, 0.0, scoring=False, is_trim_only_terminal=True, reference_trim_db=0.0, attenuate_only=True, output_delta_cap_db=(-1.0 if has_cap else None)),
        ]
        anchors = {0: round(-shift_bias, 2)} if has_anchor else {}
        out_caps = {mix_out: -1.0} if has_cap else {}
        res = solve_continuous_gain_plan(nodes, cut_anchors=anchors or None, output_caps_by_cut=out_caps or None)
        assert res.status in ("optimal_fast", "optimal_coupled"), f"K{idx:02d}: unexpected infeasible: {res.conflict_detail}"
        _certify_continuous_kkt_optimality(f"K{idx:02d}(ceil={ceil},ret={has_return_c0})", nodes, res, cut_anchors=anchors, output_caps_by_cut=out_caps)
        checked += 1
    assert checked == 48


# ── Suite B: Independent Brute-Force Discrete Oracle & Neighbor Optimality ───


def _brute_force_exact_2cut_oracle(
    nodes: Sequence[DiscreteNodeSpec],
    *,
    c0_grid: Sequence[float],
    c1_grid: Sequence[float],
    allow_excess: bool,
    anchor_c0: float | None = None,
) -> tuple[tuple[float, float, float], dict[int, float]] | None:
    """Exhaustively enumerate every (phi_0, phi_1) pair directly without touching _candidate_cut_targets."""
    best: tuple[tuple[float, float, float], dict[int, float]] | None = None
    for p0 in c0_grid:
        anc = abs(p0 - anchor_c0) if anchor_c0 is not None else 0.0
        for p1 in c1_grid:
            chosen_phi = {0: p0, 1: p1}
            loc = _realize_cut_nodes_exact(nodes, p1, chosen_phi, chosen_phi, allow_ride_room_excess=allow_excess)
            if loc is None:
                continue
            sf = sum(nd.weight * loc[nd.node_id].ride_room_shortfall_db for nd in nodes)
            loss = sum(nd.weight * huber_loss(nd.raw_fader_db + chosen_phi[nd.out_cut], nd.ceiling_db) for nd in nodes if nd.scoring)
            key = (round(anc, 6), round(sf, 6), round(loss, 6))
            if best is None or key < best[0]:
                best = (key, chosen_phi)
    return best


def test_discrete_host_grid_matches_independent_brute_force_oracle_and_neighbors() -> None:
    """24 static 2-cut problems (including Logic 1 dB RG and return-to-C0) match exhaustive grid enumeration + neighbor optimality."""
    g_int = HostControlGrid(-24.0, 24.0, 1, 1)
    g_half = HostControlGrid(-24.0, 24.0, 1, 2)
    f_6_half = HostControlGrid(-48.0, 6.0, 1, 2)
    f_12_half = HostControlGrid(-48.0, 12.0, 1, 2)
    full_ticks = [round(v * 0.5, 2) for v in range(-18, 17)]  # full [-9.0, +8.0] dB at 0.5 dB step

    checked = 0
    for idx in range(24):
        ceil = 6.0 if (idx % 2 == 0) else 12.0
        f_grid = f_6_half if ceil == 6.0 else f_12_half
        p_grid = g_int if (idx % 3 == 0) else g_half
        band = resolve_daw_headroom_band(ceil)
        pref = band.normal_target_db
        shift = -3.0 + (idx % 6) * 1.0
        return_c0 = (idx % 4 == 3)
        b_l0, b_l1, b_l2 = -(shift - 1.5), -(shift + 0.25), -(shift + 2.75)
        b_b0 = -(-1.25 + (idx % 4) * 0.75)
        b_s0 = -(0.5 - (idx % 3) * 0.75)
        specs = [
            DiscreteNodeSpec("L0", None, 0, None, 0, 0.0, 0.0, b_l0, -b_l0, ceil, p_grid, f_grid, pref, 0.0),
            DiscreteNodeSpec("L1", None, 0, None, 0, 0.0, 0.0, b_l1, -b_l1, ceil, p_grid, f_grid, pref, 0.0),
            DiscreteNodeSpec("L2", None, 0, None, 0, 0.0, 0.0, b_l2, -b_l2, ceil, p_grid, f_grid, band.outlier_target_db, 1.5, scoring=False),
            DiscreteNodeSpec("B0", 0, 1, 0, 1, 0.0, 0.0, b_b0, -b_b0, ceil, g_half, f_grid, pref, 0.0),
            DiscreteNodeSpec("S0", 1, (0 if return_c0 else 1), 1, (0 if return_c0 else 1), 0.0, 0.0, b_s0, -b_s0, ceil, g_half, f_grid, pref, 0.0),
        ]
        edges = [("L0", "B0"), ("L1", "B0"), ("B0", "S0"), ("S0", "MIX"), ("L2", "MIX")] if return_c0 else [("L0", "B0"), ("L1", "B0"), ("L2", "B0"), ("B0", "S0")]
        order = ["L0", "L1", "L2", "B0", "S0", "MIX"] if return_c0 else ["L0", "L1", "L2", "B0", "S0"]

        # Seed with continuous KKT optimum (just like real solve_dag_fader_placement does!)
        c_specs = [
            CoupledNodeSpec(
                s.node_id, s.in_cut, s.out_cut, s.baseline_gain_db, s.raw_fader_db, s.ceiling_db,
                s.pre_grid.min_db, s.pre_grid.max_db, s.fader_grid.min_db, s.fader_grid.max_db,
                s.preferred_fader_max_db, s.relaxation_budget_db, s.scoring,
            )
            for s in specs
        ]
        cont = solve_continuous_gain_plan(c_specs)
        assert cont.status in ("optimal_fast", "optimal_coupled")

        got = solve_discrete_host_grid(
            specs, edges, leaves=["L0", "L1", "L2"], topological_order=order,
            continuous_potentials=cont.cut_potentials_db, max_states=3000,
        )
        assert got.status == "verified", f"D{idx:02d}: discrete solver failed despite continuous optimum"
        allow_ex = got.stage_used.endswith("_excess")
        oracle = _brute_force_exact_2cut_oracle(specs, c0_grid=full_ticks, c1_grid=full_ticks, allow_excess=allow_ex)
        assert oracle is not None
        got_loss = sum(s.weight * huber_loss(s.raw_fader_db + got.cut_targets_db[s.out_cut], s.ceiling_db) for s in specs if s.scoring)
        assert got.total_ride_room_shortfall_db <= oracle[0][1] + 1e-5, f"D{idx:02d}: shortfall {got.total_ride_room_shortfall_db} > oracle {oracle[0][1]}"
        if abs(got.total_ride_room_shortfall_db - oracle[0][1]) <= 1e-5:
            assert got_loss <= oracle[0][2] + 1e-4, (
                f"D{idx:02d}(ret={return_c0}): Huber loss {got_loss:.5f} > brute-force oracle {oracle[0][2]:.5f} "
                f"(got={got.cut_targets_db} vs oracle={oracle[1]})"
            )
        checked += 1
    assert checked == 24


# ── Suite C: Deterministic Musical / Mix-Ergonomics Benchmark & Table ────────


@dataclass(frozen=True, slots=True)
class _MixStem:
    name: str
    peak_db: float
    rms_db: float
    tp_offset_db: float = 0.2
    group_id: str | None = None


@dataclass(frozen=True, slots=True)
class _MixScenario:
    slug: str
    title: str
    stems: tuple[_MixStem, ...]


@dataclass(frozen=True, slots=True)
class _StrategyMetrics:
    strategy: str
    median_abs_fader_db: float
    mean_abs_fader_db: float
    sweet_spot_pct: float
    buried_pct: float
    min_ride_room_db: float
    p10_ride_room_db: float
    median_ride_room_db: float
    ceiling_violations: int
    balance_spread_db: float


@dataclass(frozen=True, slots=True)
class _StabilityMetrics:
    strategy: str
    worst_min_ride_room_db: float
    avg_p10_ride_room_db: float
    avg_median_ride_room_db: float
    avg_max_sens_all: float
    max_sens_unconstrained: float


_MUSICAL_SCENARIOS: tuple[_MixScenario, ...] = (
    _MixScenario(
        "hot_outlier_pop",
        "Modern Pop/Rock (1 Hot Outlier +3.4 dBFS)",
        (
            _MixStem("Kick", -4.4, -16.4, 0.2), _MixStem("Snare", -3.6, -17.6, 0.3),
            _MixStem("Bass", -7.8, -18.6, 0.1), _MixStem("GtrL", -6.5, -19.1, 0.2),
            _MixStem("GtrR", -7.1, -16.5, 0.2), _MixStem("Keys", -8.6, -20.4, 0.15),
            _MixStem("Pad", -11.4, -21.8, 0.1), _MixStem("LeadVox", -5.1, -18.6, 0.25),
            _MixStem("Harm1", -5.8, -17.0, 0.2), _MixStem("Harm2", -9.8, -22.0, 0.15),
            _MixStem("Synth", -2.8, -16.0, 0.3), _MixStem("SlammedFX", 3.4, -13.4, 0.6),
        ),
    ),
    _MixScenario(
        "multi_outlier_dense",
        "Dense 20-Stem Mix (3 Hot Outliers +1.8..+3.9 dBFS)",
        tuple(
            _MixStem(f"Stem{i:02d}", p, p - (11.0 + (i % 5) * 1.4), 0.25)
            for i, p in enumerate((
                -12.5, -11.8, -10.9, -10.2, -9.6, -9.0, -8.4, -7.9, -7.3, -6.8,
                -6.2, -5.7, -5.1, -4.6, -4.0, -3.5, -2.9, 1.8, 2.7, 3.9,
            ))
        ),
    ),
    _MixScenario(
        "whisper_and_spike",
        "Mix + Quiet Whisper (-48 dBFS) + Hot Spike (+2.6 dBFS)",
        (
            _MixStem("Bulk0", -9.2, -20.5, 0.2), _MixStem("Bulk1", -8.1, -19.4, 0.2),
            _MixStem("Bulk2", -7.4, -18.8, 0.2), _MixStem("Bulk3", -6.3, -18.1, 0.2),
            _MixStem("Bulk4", -5.2, -17.5, 0.2), _MixStem("Bulk5", -4.3, -16.9, 0.2),
            _MixStem("Bulk6", -3.5, -16.2, 0.2), _MixStem("Bulk7", -2.9, -15.8, 0.2),
            _MixStem("Bulk8", -6.8, -19.0, 0.2), _MixStem("Bulk9", -5.9, -18.4, 0.2),
            _MixStem("WhisperRoom", -48.0, -58.0, 0.1), _MixStem("HotSpike", 2.6, -14.5, 0.5),
        ),
    ),
    _MixScenario(
        "quiet_acoustic",
        "Quiet Acoustic / Orchestral (-34..-19 dBFS)",
        tuple(
            _MixStem(f"Ac{i:02d}", p, p - (10.0 + (i % 4) * 1.5), 0.15)
            for i, p in enumerate((-34.0, -32.2, -30.5, -28.8, -27.1, -25.4, -23.7, -22.0, -20.5, -19.0))
        ),
    ),
    _MixScenario(
        "wide_dynamic",
        "Wide Dynamic Multitrack (-26..+1.4 dBFS)",
        tuple(
            _MixStem(f"Dyn{i:02d}", p, p - c, 0.25)
            for i, (p, c) in enumerate(zip(
                (-26.0, -22.5, -19.0, -16.2, -13.5, -11.0, -8.8, -6.5, -4.8, -3.1, -1.9, -0.8, 0.1, 0.8, 1.4, -14.2),
                (10.0, 14.5, 11.0, 16.0, 9.5, 13.0, 15.5, 11.5, 12.0, 14.0, 10.5, 13.5, 16.5, 11.0, 15.0, 8.5),
            ))
        ),
    ),
    _MixScenario(
        "brickwalled_stems",
        "Hot Brickwalled Commercial Stems (-1.6..+1.9 dBFS)",
        tuple(
            _MixStem(f"Hot{i:02d}", p, p - (7.5 + (i % 3) * 1.0), 0.35)
            for i, p in enumerate((-1.6, -1.2, -0.8, -0.4, 0.0, 0.3, 0.7, 1.1, 1.5, 1.9))
        ),
    ),
    _MixScenario(
        "quiet_fx_tail_clean",
        "Clean Mix + Quiet Ambient/FX Tail (No Hot Outlier)",
        (
            _MixStem("Kick", -7.2, -19.2, 0.2), _MixStem("Snare", -6.8, -19.8, 0.2),
            _MixStem("Bass", -9.5, -20.5, 0.1), _MixStem("GtrL", -8.4, -20.2, 0.2),
            _MixStem("GtrR", -8.8, -20.6, 0.2), _MixStem("Keys", -10.2, -21.8, 0.15),
            _MixStem("LeadVox", -7.6, -19.6, 0.2), _MixStem("BGVox", -9.8, -21.5, 0.15),
            _MixStem("Synth", -8.0, -20.0, 0.2), _MixStem("Perc", -7.4, -20.4, 0.2),
            _MixStem("RoomFX", -34.0, -45.0, 0.1), _MixStem("VinylNoise", -38.0, -48.0, 0.1),
        ),
    ),
)


def _summarize_faders(
    strategy: str,
    gains_db: Sequence[float],
    faders_db: Sequence[float],
    *,
    ceiling_db: float,
    sweet_hi_db: float,
) -> _StrategyMetrics:
    arr = np.asarray(faders_db, dtype=np.float64)
    abs_arr = np.abs(arr)
    rr = ceiling_db - arr
    nets = np.asarray(gains_db, dtype=np.float64) + arr
    sweet = float(np.mean((arr >= -6.0 - 1e-6) & (arr <= sweet_hi_db + 1e-6)) * 100.0)
    buried = float(np.mean(arr < -10.0 - 1e-6) * 100.0)
    return _StrategyMetrics(
        strategy=strategy,
        median_abs_fader_db=round(float(np.median(abs_arr)), 2),
        mean_abs_fader_db=round(float(np.mean(abs_arr)), 2),
        sweet_spot_pct=round(sweet, 1),
        buried_pct=round(buried, 1),
        min_ride_room_db=round(float(np.min(rr)), 2),
        p10_ride_room_db=round(float(np.percentile(rr, 10)), 2),
        median_ride_room_db=round(float(np.median(rr)), 2),
        ceiling_violations=int(np.sum(arr > ceiling_db + 1e-6)),
        balance_spread_db=round(float(np.max(nets) - np.min(nets)), 6),
    )


def evaluate_musical_strategies(
    scenario: _MixScenario,
    *,
    ceiling_db: float,
    target_peak_db: float = -6.0,
    target_rms_db: float = -18.0,
) -> tuple[_StrategyMetrics, ...]:
    """Evaluate 5 balance-preserving strategies on *scenario* for *ceiling_db* (deterministic)."""
    band = resolve_daw_headroom_band(ceiling_db, mode=HEADROOM_MODE_AUTO_BALANCED)
    t_bulk = band.normal_target_db
    raw_gains = [compute_peak_capped_gain(s.peak_db, s.rms_db, target_peak_db, target_rms_db, max_gain_db=24.0)[1] for s in scenario.stems]
    raw_faders = [-g for g in raw_gains]
    f_max = max(raw_faders)

    # 1. Unshifted 1:1 inverse faders (no rebalancing)
    m_unshifted = _summarize_faders("Unshifted 1:1", raw_gains, raw_faders, ceiling_db=ceiling_db, sweet_hi_db=t_bulk)

    # 2. SessionPrep Legacy (v1-v11): downward-only P100 clamp with literal 8.0 dB headroom -> T_bulk = max(0.0, C - 8.0)
    t_legacy = max(0.0, ceiling_db - 8.0)
    shift_legacy = min(0.0, t_legacy - f_max)
    m_legacy = _summarize_faders(
        "SessionPrep Legacy (v1-v11, P100 @ 8 dB)", raw_gains, [f + shift_legacy for f in raw_faders],
        ceiling_db=ceiling_db, sweet_hi_db=t_bulk,
    )

    # 3. Worst-case ceiling clamp (P100 top-down shift to DAW-aware T_bulk, never shifts up)
    shift_p100 = min(0.0, t_bulk - f_max)
    m_p100 = _summarize_faders("Worst-Case Clamp (P100)", raw_gains, [f + shift_p100 for f in raw_faders], ceiling_db=ceiling_db, sweet_hi_db=t_bulk)

    # 4. Mean-centered shift clamped by worst-case ceiling T_bulk
    shift_mean = min(-float(np.mean(raw_faders)), t_bulk - f_max)
    m_mean = _summarize_faders("Mean-Centered + Clamp", raw_gains, [f + shift_mean for f in raw_faders], ceiling_db=ceiling_db, sweet_hi_db=t_bulk)

    # 5. Median-centered shift clamped by worst-case ceiling T_bulk
    shift_med = min(-float(np.median(raw_faders)), t_bulk - f_max)
    m_med = _summarize_faders("Median-Centered + Clamp", raw_gains, [f + shift_med for f in raw_faders], ceiling_db=ceiling_db, sweet_hi_db=t_bulk)

    # 6. SessionPrep v13 (actual production PeakCappedRms + Huber asymmetric centering + P95 + bounded outlier relaxation)
    #    Evaluated with post_headroom_enabled=False so Huber, Median, Mean, and P100 share the exact same polytope,
    #    and on the EXACT SAME sweet-spot window [-6 dB, +T_bulk] as every naive baseline (strictly apples-to-apples).
    tracks: list[TrackContext] = []
    for s, g_db in zip(scenario.stems, raw_gains):
        tc = TrackContext(f"{s.name}.wav", f"/bench/{s.name}.wav", None, 48000, 2, 48000, "24", "PCM_24", 1.0, status="OK")
        gov = compute_peak_capped_gain(s.peak_db, s.rms_db, target_peak_db, target_rms_db, max_gain_db=24.0)[0]
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", g_db, f"Auto ({gov})", gov.lower(),
            {
                "fader_offset": -g_db, "detected_peak_db": s.peak_db, "detected_rms_db": s.rms_db,
                "source_true_peak_db": s.peak_db + s.tp_offset_db, "governing": gov,
            },
        )
        tracks.append(tc)
    cfg = {
        **default_config(),
        "_fader_ceiling_db": ceiling_db,
        "target_peak": target_peak_db, "target_rms": target_rms_db,
        "fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED,
        "fader_post_headroom_enabled": False,
        "fader_rebalance_mode": FADER_REBALANCE_P95,
        "fader_rebalance_outlier_relax": True,
    }
    sess = SessionContext(tracks=tracks, output_tracks=tracks, config=cfg, processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX)
    apply_group_gains(sess, linked_groups=set(), headroom_db=band.effective_reserve_db, anchor=None, allow_disk_reload=False)
    v13_gains = [float(tc.processor_results["bimodal_normalize"].gain_db) for tc in tracks]
    v13_faders = [float(tc.processor_results["bimodal_normalize"].data["fader_offset"]) for tc in tracks]
    m_v13 = _summarize_faders("SessionPrep v13 (Huber+P95)", v13_gains, v13_faders, ceiling_db=ceiling_db, sweet_hi_db=t_bulk)

    return (m_unshifted, m_legacy, m_p100, m_mean, m_med, m_v13)


def _run_v13_track_bank(
    scenario: _MixScenario,
    *,
    ceiling_db: float,
    rebalance_mode: str,
    relax_enabled: bool,
    target_peak_db: float = -6.0,
    target_rms_db: float = -18.0,
) -> tuple[list[float], list[float]]:
    band = resolve_daw_headroom_band(ceiling_db, mode=HEADROOM_MODE_AUTO_BALANCED)
    tracks: list[TrackContext] = []
    for s in scenario.stems:
        gov, g_db, _ = compute_peak_capped_gain(s.peak_db, s.rms_db, target_peak_db, target_rms_db, max_gain_db=24.0)
        tc = TrackContext(f"{s.name}.wav", f"/bench/{s.name}.wav", None, 48000, 2, 48000, "24", "PCM_24", 1.0, status="OK")
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", g_db, f"Auto ({gov})", gov.lower(),
            {
                "fader_offset": -g_db, "detected_peak_db": s.peak_db, "detected_rms_db": s.rms_db,
                "source_true_peak_db": s.peak_db + s.tp_offset_db, "governing": gov,
            },
        )
        tracks.append(tc)
    cfg = {
        **default_config(),
        "_fader_ceiling_db": ceiling_db,
        "target_peak": target_peak_db, "target_rms": target_rms_db,
        "fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED,
        "fader_post_headroom_enabled": False,
        "fader_rebalance_mode": rebalance_mode,
        "fader_rebalance_outlier_relax": relax_enabled,
    }
    sess = SessionContext(tracks=tracks, output_tracks=tracks, config=cfg, processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX)
    apply_group_gains(sess, linked_groups=set(), headroom_db=band.effective_reserve_db, anchor=None, allow_disk_reload=False)
    return (
        [float(tc.processor_results["bimodal_normalize"].gain_db) for tc in tracks],
        [float(tc.processor_results["bimodal_normalize"].data["fader_offset"]) for tc in tracks],
    )


def _run_center_with_v13_p95_relax(
    scenario: _MixScenario,
    *,
    ceiling_db: float,
    center_kind: str,
    target_peak_db: float = -6.0,
    target_rms_db: float = -18.0,
) -> tuple[list[float], list[float]]:
    """Run Median or Mean centering inside the EXACT same P95 outlier set, relaxation budgets, and output caps as v13."""
    from sessionpreplib.fader_taper import compute_relaxation_budget

    band = resolve_daw_headroom_band(ceiling_db, mode=HEADROOM_MODE_AUTO_BALANCED)
    raw_gains = [compute_peak_capped_gain(s.peak_db, s.rms_db, target_peak_db, target_rms_db, max_gain_db=24.0)[1] for s in scenario.stems]
    raw_faders = [-g for g in raw_gains]
    n = len(scenario.stems)
    retain = math.floor(0.95 * n) if n >= 8 else n
    order_idx = sorted(range(n), key=lambda i: (raw_faders[i], scenario.stems[i].name.lower()))
    out_set = set(order_idx[retain:])
    bulk_f = [raw_faders[i] for i in range(n) if i not in out_set] or raw_faders

    r_max: list[float] = []
    caps: list[float] = []
    for i, s in enumerate(scenario.stems):
        if i in out_set:
            b = raw_gains[i]
            rb = compute_relaxation_budget(
                baseline_gain_db=b, post_peak_db=s.peak_db + b, post_rms_db=s.rms_db + b,
                post_true_peak_db=s.peak_db + s.tp_offset_db + b,
                target_peak_db=target_peak_db, target_rms_db=target_rms_db, max_gain_db=24.0, policy="unrestricted",
            )
            r_max.append(rb)
            caps.append(band.outlier_planning_db if rb > 1e-9 else band.outlier_target_db)
        else:
            r_max.append(0.0)
            caps.append(band.normal_target_db)

    k_lower = max(-136.0 - f for f in raw_faders)
    k_out_cap = min(
        min(max(0.0, -2.0 - s.peak_db), max(0.0, -1.0 - (s.peak_db + s.tp_offset_db)))
        for s in scenario.stems
    )
    k_upper = min(min(caps[i] + r_max[i] - raw_faders[i] for i in range(n)), k_out_cap)
    if k_lower > k_upper:
        k_upper = min(min(ceiling_db + r_max[i] - raw_faders[i] for i in range(n)), k_out_cap)
    target_k = -float(np.median(bulk_f)) if center_kind == "median" else -float(np.mean(bulk_f))
    shift = min(k_upper, max(k_lower, target_k))

    gains_out: list[float] = []
    faders_out: list[float] = []
    for i in range(n):
        f_unrel = raw_faders[i] + shift
        r_used = min(r_max[i], max(0.0, f_unrel - caps[i])) if i in out_set else 0.0
        gains_out.append(raw_gains[i] + r_used)
        faders_out.append(f_unrel - r_used)
    return gains_out, faders_out


def evaluate_track_ablation(
    scenario: _MixScenario,
    *,
    ceiling_db: float,
) -> tuple[_StrategyMetrics, ...]:
    """Controlled ablation isolating Huber vs. Median vs. Mean and P100 vs. P95 vs. P95+Relax under identical constraints."""
    t_bulk = resolve_daw_headroom_band(ceiling_db, mode=HEADROOM_MODE_AUTO_BALANCED).normal_target_db
    g_hp100, f_hp100 = _run_v13_track_bank(scenario, ceiling_db=ceiling_db, rebalance_mode=FADER_REBALANCE_P100, relax_enabled=False)
    g_hp95_nr, f_hp95_nr = _run_v13_track_bank(scenario, ceiling_db=ceiling_db, rebalance_mode=FADER_REBALANCE_P95, relax_enabled=False)
    g_mp95, f_mp95 = _run_center_with_v13_p95_relax(scenario, ceiling_db=ceiling_db, center_kind="mean")
    g_med95, f_med95 = _run_center_with_v13_p95_relax(scenario, ceiling_db=ceiling_db, center_kind="median")
    g_hp95, f_hp95 = _run_v13_track_bank(scenario, ceiling_db=ceiling_db, rebalance_mode=FADER_REBALANCE_P95, relax_enabled=True)
    return (
        _summarize_faders("Huber + P100 (No Outlier Relax)", g_hp100, f_hp100, ceiling_db=ceiling_db, sweet_hi_db=t_bulk),
        _summarize_faders("Huber + P95 (No Outlier Relax)", g_hp95_nr, f_hp95_nr, ceiling_db=ceiling_db, sweet_hi_db=t_bulk),
        _summarize_faders("Mean + P95 + Identical Relax", g_mp95, f_mp95, ceiling_db=ceiling_db, sweet_hi_db=t_bulk),
        _summarize_faders("Median + P95 + Identical Relax", g_med95, f_med95, ceiling_db=ceiling_db, sweet_hi_db=t_bulk),
        _summarize_faders("Huber + P95 + Identical Relax", g_hp95, f_hp95, ceiling_db=ceiling_db, sweet_hi_db=t_bulk),
    )


def _build_multitier_fixture() -> tuple[
    _MixScenario,
    tuple[str, ...],
    list[str],
    list[SignalFlowEdge],
    dict[str, MixerTrack],
    dict[str, SignalFlowNode],
    dict[str, BaselineNodeMetrics],
    TrimPluginInfo,
]:
    """Build deterministic 12-track -> 4-folder-bus -> MIX 1 -> Master template fixture."""
    scen = _MUSICAL_SCENARIOS[0]
    fnames = ("F_DRM", "F_BAS", "F_SYN", "F_VOX")
    trim = TrimPluginInfo("trim", "Pre-Gain", 0.0, -48.0, 48.0, True, False, True, 1)
    ins = (MixerInsert(0, "Pre-Gain"), MixerInsert(1, "BusComp"))
    tracks: dict[str, MixerTrack] = {}
    edges: list[SignalFlowEdge] = []
    for j, fn in enumerate(fnames):
        tracks[fn] = MixerTrack(fn, "RoutingFolder", "Stereo", 50 + j, f"B_{fn}", True, "B_MIX1", inserts=ins, slot_a_trim=trim)
        edges.append(SignalFlowEdge(fn, "MIX 1", "B_MIX1", "main"))
    tracks["MIX 1"] = MixerTrack("MIX 1", "Aux", "Stereo", 100, "B_MIX1", True, "B_OUT", inserts=ins, slot_a_trim=trim)
    tracks["Master"] = MixerTrack("Master", "Master", "Stereo", 101, "B_OUT", True, None)
    edges.append(SignalFlowEdge("MIX 1", "Master", "B_OUT", "main"))
    for i, s in enumerate(scen.stems):
        dst = fnames[i % len(fnames)]
        tracks[s.name] = MixerTrack(s.name, "Audio", "Stereo", i, None, False, f"B_{dst}")
        edges.append(SignalFlowEdge(s.name, dst, f"B_{dst}", "main"))
    order = [s.name for s in scen.stems] + [*fnames, "MIX 1", "Master"]
    in_map: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        in_map[e.target].append(e.source)
    baseline: dict[str, BaselineNodeMetrics] = {}
    nodes: dict[str, SignalFlowNode] = {}
    for s in scen.stems:
        gov, g_db, _ = compute_peak_capped_gain(s.peak_db, s.rms_db, -6.0, -18.0, max_gain_db=24.0)
        baseline[s.name] = BaselineNodeMetrics(
            s.name, True, True, True, in_peak_db=s.peak_db, in_rms_db=s.rms_db, in_true_peak_db=s.peak_db + s.tp_offset_db,
            out_peak_db=s.peak_db, out_rms_db=s.rms_db, out_true_peak_db=s.peak_db + s.tp_offset_db,
            tp_verified=True, intrinsic_gain_db=g_db, governing=gov, classification="Peak-Capped" if gov == "Peak" else "RMS-Targeted",
            coherent_leaf_peaks={s.name: s.peak_db},
        )
        nodes[s.name] = SignalFlowNode(s.name, "Audio", "Stereo")
    for bn in (*fnames, "MIX 1", "Master"):
        pks = [10.0 ** (baseline[u].out_peak_db / 10.0) for u in in_map[bn] if baseline[u].out_peak_db is not None]
        rmss = [10.0 ** (baseline[u].out_rms_db / 10.0) for u in in_map[bn] if baseline[u].out_rms_db is not None]
        in_pk, in_rms = 10.0 * math.log10(sum(pks)), 10.0 * math.log10(sum(rmss))
        gov, g_db, _ = compute_peak_capped_gain(in_pk, in_rms, -6.0, -18.0, max_gain_db=24.0)
        coh: dict[str, float] = {}
        for u in in_map[bn]:
            for k, v in baseline[u].coherent_leaf_peaks.items():
                coh[k] = max(coh.get(k, -999.0), v)
        baseline[bn] = BaselineNodeMetrics(
            bn, False, True, True, in_peak_db=in_pk, in_rms_db=in_rms, in_true_peak_db=in_pk + 0.25,
            out_peak_db=in_pk, out_rms_db=in_rms, out_true_peak_db=in_pk + 0.25,
            tp_verified=True, intrinsic_gain_db=g_db, governing=gov, classification="Peak-Capped" if gov == "Peak" else "RMS-Targeted",
            coherent_leaf_peaks=coh,
        )
        nodes[bn] = SignalFlowNode(bn, tracks[bn].track_type, "Stereo", active_inserts=("BusComp",) if bn != "Master" else ())
    return scen, fnames, order, edges, tracks, nodes, baseline, trim


def _run_median_p95_relax_dag(*, ceiling_db: float) -> _StrategyMetrics:
    """Solve exact unweighted L1 (Median) over the IDENTICAL coupled DAG polytope and relaxation budgets as v13."""
    from sessionpreplib.fader_taper import compute_relaxation_budget

    scen, fnames, _order, _edges, _tracks, _nodes, baseline, _trim = _build_multitier_fixture()
    band = resolve_daw_headroom_band(ceiling_db, mode=HEADROOM_MODE_AUTO_BALANCED)
    out_leaf = max((s.name for s in scen.stems), key=lambda k: (-baseline[k].intrinsic_gain_db, k.lower()))
    out_caps = {
        0: min(min(max(0.0, -2.0 - float(baseline[s.name].out_peak_db or 0.0)), max(0.0, -1.0 - float(baseline[s.name].out_true_peak_db or 0.0))) for s in scen.stems),
        1: min(min(max(0.0, -2.0 - float(baseline[fn].out_peak_db or 0.0)), max(0.0, -1.0 - float(baseline[fn].out_true_peak_db or 0.0))) for fn in fnames),
    }
    specs: list[CoupledNodeSpec] = []
    for name, in_cut, out_cut, is_out, policy in (
        *((s.name, None, 0, s.name == out_leaf, "unrestricted") for s in scen.stems),
        *((fn, 0, 1, fn == "F_VOX", "protected") for fn in fnames),
    ):
        m = baseline[name]
        rb = compute_relaxation_budget(
            baseline_gain_db=m.intrinsic_gain_db, post_peak_db=float(m.in_peak_db or 0.0) + m.intrinsic_gain_db,
            post_rms_db=float(m.in_rms_db or 0.0) + m.intrinsic_gain_db,
            post_true_peak_db=float(m.in_true_peak_db or 0.0) + m.intrinsic_gain_db,
            target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, policy=policy,
        ) if is_out else 0.0
        pref = (band.outlier_planning_db if rb > 1e-9 else band.outlier_target_db) if is_out else band.normal_target_db
        specs.append(CoupledNodeSpec(
            name, in_cut, out_cut, m.intrinsic_gain_db, -m.intrinsic_gain_db, ceiling_db,
            -48.0, 48.0, -136.0, ceiling_db, pref, relaxation_budget_db=rb, scoring=not is_out,
        ))
    specs.append(CoupledNodeSpec(
        "MIX 1", 1, 2, baseline["MIX 1"].intrinsic_gain_db, 0.0, ceiling_db,
        -48.0, 48.0, -136.0, ceiling_db, 0.0, is_trim_only_terminal=True, reference_trim_db=0.0,
    ))
    poly = _build_independent_polytope(specs, output_caps_by_cut=out_caps)
    scored = [nd for nd in specs if nd.scoring and not nd.is_trim_only_terminal]
    n_base, n_tot = poly.n_vars, poly.n_vars + len(scored)
    c = np.zeros(n_tot)
    for col in poly.excess_idx.values():
        c[col] = 1e6
    for col in poly.relax_idx.values():
        c[col] = 1e-4
    c[n_base:] = 1.0
    ub_rows = [list(row) + [0.0] * len(scored) for row in poly.a_ub]
    ub_rhs = list(poly.b_ub)
    for j, nd in enumerate(scored):
        yi, ri = poly.cut_idx[nd.out_cut], poly.relax_idx.get(nd.shared_relax_group or nd.node_id)
        for sgn in (1.0, -1.0):
            row = [0.0] * n_tot
            row[yi], row[n_base + j] = sgn, -1.0
            if ri is not None:
                row[ri] = -sgn
            ub_rows.append(row)
            ub_rhs.append(-sgn * nd.raw_fader_db)
    eq_rows = [list(row) + [0.0] * len(scored) for row in poly.a_eq]
    res = linprog(
        c, A_ub=np.array(ub_rows), b_ub=np.array(ub_rhs),
        A_eq=np.array(eq_rows) if eq_rows else None, b_eq=poly.b_eq if eq_rows else None,
        bounds=list(poly.bounds) + [(0.0, None)] * len(scored), method="highs",
    )
    assert res.success, res.message
    gains = [
        nd.baseline_gain_db - (float(res.x[poly.cut_idx[nd.in_cut]]) if nd.in_cut is not None else 0.0)
        + (float(res.x[poly.relax_idx[nd.node_id]]) if nd.node_id in poly.relax_idx else 0.0)
        for nd in specs[:-1]
    ]
    faders = [
        nd.raw_fader_db + float(res.x[poly.cut_idx[nd.out_cut]])
        - (float(res.x[poly.relax_idx[nd.node_id]]) if nd.node_id in poly.relax_idx else 0.0)
        for nd in specs[:-1]
    ]
    return _summarize_faders("Median + P95 + Relax + DAG-Cuts", gains, faders, ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db)


def evaluate_multitier_ablation(*, ceiling_db: float = 6.0) -> tuple[_StrategyMetrics, ...]:
    """Controlled multi-tier ablation isolating P95+Relax, Huber vs. Median (both w/ and w/o DAG), and DAG-Cuts."""
    m_legacy, _m_p100, m_huber_p95_dag = evaluate_multitier_bus_comparison(ceiling_db=ceiling_db)
    scen, fnames, order, edges, tracks, nodes, baseline, trim = _build_multitier_fixture()
    band = resolve_daw_headroom_band(ceiling_db)
    bus_gains = [baseline[fn].intrinsic_gain_db for fn in fnames]
    bus_raw_f = [-g for g in bus_gains]

    # 1. Median + P95 + Relax on tracks, Uncentered Buses
    g_med95, f_med95 = _run_center_with_v13_p95_relax(scen, ceiling_db=ceiling_db, center_kind="median")
    m_med95_nodag = _summarize_faders(
        "Median + P95 + Relax (Uncentered Buses)", g_med95 + bus_gains, f_med95 + bus_raw_f,
        ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db,
    )

    # 2. Huber + P95 + Relax on tracks, Uncentered Buses (isolates Huber vs. Median without DAG cuts)
    g_hub95, f_hub95 = _run_v13_track_bank(scen, ceiling_db=ceiling_db, rebalance_mode=FADER_REBALANCE_P95, relax_enabled=True)
    m_hub95_nodag = _summarize_faders(
        "Huber + P95 + Relax (Uncentered Buses)", g_hub95 + bus_gains, f_hub95 + bus_raw_f,
        ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db,
    )

    # 3. Huber + P100 + DAG-Cuts (isolates Huber + multi-cut DAG without P95/relaxation)
    lim = HostGainLimits(-144.0, ceiling_db, -48.0, 48.0, -48.0, 48.0, -136.0, -140.0)
    policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": trim})
    out_hp100 = solve_dag_fader_placement(
        order, edges, tracks, nodes, baseline, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=policy, has_trim_capability=True, limits=lim,
        cfg=DagPlacementConfig(
            target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
            rebalance_mode=FADER_REBALANCE_P100, outlier_relax_enabled=False,
            post_headroom_enabled=False,
        ),
    )
    assert out_hp100.feasible
    m_hp100_dag = _summarize_faders(
        "Huber + P100 + DAG-Cuts",
        [float(nodes[s.name].clip_gain_db or 0.0) for s in scen.stems] + [float(nodes[fn].recommended_trim_db) for fn in fnames],
        [float(nodes[s.name].recommended_fader_db) for s in scen.stems] + [float(nodes[fn].recommended_fader_db) for fn in fnames],
        ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db,
    )

    # 4. Median + P95 + Relax + DAG-Cuts (isolates Huber vs. Median inside the FULL multi-cut DAG system!)
    m_med95_dag = _run_median_p95_relax_dag(ceiling_db=ceiling_db)
    return (m_legacy, m_med95_nodag, m_hub95_nodag, m_hp100_dag, m_med95_dag, m_huber_p95_dag)


def evaluate_multitier_bus_comparison(*, ceiling_db: float = 6.0) -> tuple[_StrategyMetrics, _StrategyMetrics, _StrategyMetrics]:
    """Compare Legacy v1-v11 (P100 @ 8 dB), P100-aware + uncentered buses, and SessionPrep v13 multi-cut DAG staging."""
    scen, fnames, order, edges, tracks, nodes, baseline, trim = _build_multitier_fixture()
    lim = HostGainLimits(-144.0, ceiling_db, -48.0, 48.0, -48.0, 48.0, -136.0, -140.0)
    policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": trim})
    out_v13 = solve_dag_fader_placement(
        order, edges, tracks, nodes, baseline, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=policy, has_trim_capability=True, limits=lim,
        cfg=DagPlacementConfig(
            target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
            rebalance_mode=FADER_REBALANCE_P95, post_headroom_enabled=False,
        ),
    )
    assert out_v13.feasible

    # Legacy v1-v11 multi-tier: P100 @ 8 dB reserve (T_bulk = max(0, C - 8)) on leaves + uncentered inverse bus faders
    band = resolve_daw_headroom_band(ceiling_db)
    leaf_raw_f = [-baseline[s.name].intrinsic_gain_db for s in scen.stems]
    leg_shift = min(0.0, max(0.0, ceiling_db - 8.0) - max(leaf_raw_f))
    leg_faders = [f + leg_shift for f in leaf_raw_f] + [-baseline[fn].intrinsic_gain_db for fn in fnames]
    naive_gains = [baseline[s.name].intrinsic_gain_db for s in scen.stems] + [baseline[fn].intrinsic_gain_db for fn in fnames]
    m_legacy_dag = _summarize_faders(
        "SessionPrep Legacy (v1-v11, P100 @ 8 dB)", naive_gains, leg_faders, ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db,
    )

    # Naive DAW-aware P100 on leaves + uncentered folder buses
    p100_shift = min(0.0, band.normal_target_db - max(leaf_raw_f))
    naive_faders = [f + p100_shift for f in leaf_raw_f] + [-baseline[fn].intrinsic_gain_db for fn in fnames]
    m_naive_dag = _summarize_faders("P100 Tracks + Uncentered Buses", naive_gains, naive_faders, ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db)

    v13_faders = [float(nodes[s.name].recommended_fader_db) for s in scen.stems] + [float(nodes[fn].recommended_fader_db) for fn in fnames]
    v13_gains = [float(nodes[s.name].clip_gain_db or 0.0) for s in scen.stems] + [float(nodes[fn].recommended_trim_db) for fn in fnames]
    m_v13_dag = _summarize_faders("Huber + P95 + Relax + DAG-Cuts (v13)", v13_gains, v13_faders, ceiling_db=ceiling_db, sweet_hi_db=band.normal_target_db)
    return m_legacy_dag, m_naive_dag, m_v13_dag


def render_musical_comparison_markdown(ceilings: Sequence[float] = (6.0, 10.0, 12.0)) -> str:
    """Render a deterministic Markdown comparison table across mix archetypes, DAW ceilings, and multi-tier DAGs."""
    lines: list[str] = []
    for ceil in ceilings:
        daw_lbl = {6.0: "+6 dB (Cubase / Logic / Ardour / DAWproject)", 10.0: "+10 dB (Studio Pro)", 12.0: "+12 dB (Pro Tools / REAPER)"}.get(ceil, f"+{ceil:.0f} dB")
        band = resolve_daw_headroom_band(ceil)
        lines.append(f"### DAW Ceiling: {daw_lbl} — Sweet Spot `[-6.0, +{band.normal_target_db:.1f}] dB`")
        lines.append("")
        lines.append("| Mix Scenario | Strategy | Median |Fader| | Mean |Fader| | Sweet Spot % | Buried (<-10 dB) | Min Ride Room | Overflows |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        agg: dict[str, list[_StrategyMetrics]] = {}
        for scen in _MUSICAL_SCENARIOS:
            for m in evaluate_musical_strategies(scen, ceiling_db=ceil):
                agg.setdefault(m.strategy, []).append(m)
                lines.append(
                    f"| {scen.title} | {m.strategy} | {m.median_abs_fader_db:.2f} dB | {m.mean_abs_fader_db:.2f} dB "
                    f"| {m.sweet_spot_pct:.1f}% | {m.buried_pct:.1f}% | {m.min_ride_room_db:+.2f} dB | {m.ceiling_violations} |"
                )
        lines.append("")
        lines.append(f"**Aggregate Average Across All {len(_MUSICAL_SCENARIOS)} Mix Archetypes ({daw_lbl}):**")
        lines.append("")
        lines.append("| Strategy | Avg Median |Fader| | Avg Mean |Fader| | Avg Sweet Spot % | Avg Buried % | Total Overflows | Max Balance Error |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for strat, rows in agg.items():
            lines.append(
                f"| **{strat}** | {sum(r.median_abs_fader_db for r in rows)/len(rows):.2f} dB "
                f"| {sum(r.mean_abs_fader_db for r in rows)/len(rows):.2f} dB "
                f"| {sum(r.sweet_spot_pct for r in rows)/len(rows):.1f}% "
                f"| {sum(r.buried_pct for r in rows)/len(rows):.1f}% "
                f"| {sum(r.ceiling_violations for r in rows)} "
                f"| {max(r.balance_spread_db for r in rows):.4f} dB |"
            )
        lines.append("")
    lines.append("### Full Multi-Tier DAW Session (12 Audio Tracks + 4 Folder Buses -> Mix Bus)")
    lines.append("")
    lines.append("| DAW Ceiling | Strategy | Median |Fader| | Mean |Fader| | Sweet Spot % | Buried (<-10 dB) | Min Ride Room | Overflows |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for ceil in ceilings:
        for m in evaluate_multitier_bus_comparison(ceiling_db=ceil):
            lines.append(
                f"| +{ceil:.0f} dB | {m.strategy} | {m.median_abs_fader_db:.2f} dB | {m.mean_abs_fader_db:.2f} dB "
                f"| {m.sweet_spot_pct:.1f}% | {m.buried_pct:.1f}% | {m.min_ride_room_db:+.2f} dB | {m.ceiling_violations} |"
            )
    lines.append("")
    return "\n".join(lines)


def test_musical_fader_optimality_beats_naive_baselines_across_daws_and_archetypes() -> None:
    """Verify SessionPrep v13 outperforms naive baselines on unity closeness, sweet-spot coverage, and ceiling safety."""
    for ceil in (6.0, 10.0, 12.0):
        agg: dict[str, list[_StrategyMetrics]] = {}
        for scen in _MUSICAL_SCENARIOS:
            metrics = evaluate_musical_strategies(scen, ceiling_db=ceil)
            by_name = {m.strategy: m for m in metrics}
            for m in metrics:
                assert m.balance_spread_db <= 1e-5, f"{scen.slug}/{m.strategy}: balance broken"
                agg.setdefault(m.strategy, []).append(m)

            v13 = by_name["SessionPrep v13 (Huber+P95)"]
            p100 = by_name["Worst-Case Clamp (P100)"]
            mean_m = by_name["Mean-Centered + Clamp"]
            unsh = by_name["Unshifted 1:1"]
            assert v13.ceiling_violations == 0
            assert v13.min_ride_room_db >= 1.99  # always retains >= +2 dB upward ride room even on outliers!

            # On hot-outlier & whisper-tail scenarios, v13 places faders closer to 0 dB with higher sweet-spot % than P100 & Mean
            if scen.slug in ("hot_outlier_pop", "whisper_and_spike"):
                assert v13.median_abs_fader_db < p100.median_abs_fader_db - 2.0, f"{scen.slug}@{ceil}: v13={v13} vs p100={p100}"
                assert v13.sweet_spot_pct >= p100.sweet_spot_pct
            if scen.slug == "multi_outlier_dense":
                assert v13.median_abs_fader_db < p100.median_abs_fader_db
                assert v13.sweet_spot_pct > p100.sweet_spot_pct
            # On clean mix with quiet ambient/FX tail, Huber resists quiet-tail upward pull unlike naive Mean centering
            if scen.slug == "quiet_fx_tail_clean":
                assert v13.median_abs_fader_db < mean_m.median_abs_fader_db, f"{scen.slug}@{ceil}: v13={v13} vs mean={mean_m}"
                if ceil >= 10.0:
                    assert v13.median_abs_fader_db < mean_m.median_abs_fader_db - 1.0
                assert v13.median_abs_fader_db < p100.median_abs_fader_db
                assert v13.mean_abs_fader_db < p100.mean_abs_fader_db
            # On quiet acoustic recordings, v13 lifts buried faders dramatically closer to unity than Unshifted & P100
            if scen.slug == "quiet_acoustic":
                assert v13.median_abs_fader_db < unsh.median_abs_fader_db - 10.0
                assert v13.median_abs_fader_db < p100.median_abs_fader_db - 10.0
                assert v13.buried_pct == 0.0 and p100.buried_pct == 100.0

        # Across all 7 archetypes combined (on an IDENTICAL sweet-spot ruler!), v13 strictly wins vs every naive baseline!
        v13_avg_med = sum(r.median_abs_fader_db for r in agg["SessionPrep v13 (Huber+P95)"]) / len(_MUSICAL_SCENARIOS)
        v13_avg_sweet = sum(r.sweet_spot_pct for r in agg["SessionPrep v13 (Huber+P95)"]) / len(_MUSICAL_SCENARIOS)
        for baseline_name in (
            "Unshifted 1:1",
            "SessionPrep Legacy (v1-v11, P100 @ 8 dB)",
            "Worst-Case Clamp (P100)",
            "Mean-Centered + Clamp",
            "Median-Centered + Clamp",
        ):
            b_avg_med = sum(r.median_abs_fader_db for r in agg[baseline_name]) / len(_MUSICAL_SCENARIOS)
            b_avg_sweet = sum(r.sweet_spot_pct for r in agg[baseline_name]) / len(_MUSICAL_SCENARIOS)
            assert v13_avg_med < b_avg_med, f"ceil={ceil}: v13 avg median |fader| {v13_avg_med:.2f} not < {baseline_name} {b_avg_med:.2f}"
            assert v13_avg_sweet > b_avg_sweet, f"ceil={ceil}: v13 avg sweet spot {v13_avg_sweet:.1f}% not > {baseline_name} {b_avg_sweet:.1f}%"

    # Multi-tier DAG: independent bus-cut centering outperforms Legacy v1-v11 and single-shift P100 with 0 overflows
    for ceil in (6.0, 10.0, 12.0):
        m_legacy_dag, m_naive_dag, m_v13_dag = evaluate_multitier_bus_comparison(ceiling_db=ceil)
        assert m_v13_dag.ceiling_violations == 0
        assert m_v13_dag.median_abs_fader_db < m_legacy_dag.median_abs_fader_db - 2.0
        assert m_v13_dag.median_abs_fader_db < m_naive_dag.median_abs_fader_db - 1.5
        assert m_v13_dag.sweet_spot_pct > m_legacy_dag.sweet_spot_pct
        assert m_v13_dag.sweet_spot_pct > m_naive_dag.sweet_spot_pct
    assert len(render_musical_comparison_markdown((6.0,))) > 200


def evaluate_perturbation_stability(
    *,
    ceiling_db: float,
    delta_db: float = 0.5,
) -> tuple[_StabilityMetrics, ...]:
    """Measure ride-room distribution and single-stem perturbation sensitivity |d(shift)/d(input)| under identical P95+Relax."""
    out: list[_StabilityMetrics] = []
    for label, kind in (
        ("Mean + P95 + Identical Relax", "mean"),
        ("Median + P95 + Identical Relax", "median"),
        ("Huber + P95 + Identical Relax", "huber"),
    ):
        def _solve_kf(sc: _MixScenario, k_kind: str = kind) -> tuple[float, np.ndarray]:
            if k_kind == "huber":
                g, f = _run_v13_track_bank(sc, ceiling_db=ceiling_db, rebalance_mode=FADER_REBALANCE_P95, relax_enabled=True)
            else:
                g, f = _run_center_with_v13_p95_relax(sc, ceiling_db=ceiling_db, center_kind=k_kind)
            return float(g[0] + f[0]), np.asarray(f, dtype=np.float64)

        min_rrs, p10_rrs, med_rrs, all_sens, uncon_sens = [], [], [], [], []
        for sc in _MUSICAL_SCENARIOS:
            k0, f0 = _solve_kf(sc)
            rr = ceiling_db - f0
            min_rrs.append(float(np.min(rr)))
            p10_rrs.append(float(np.percentile(rr, 10)))
            med_rrs.append(float(np.median(rr)))
            sens = []
            for idx, s in enumerate(sc.stems):
                st2 = list(sc.stems)
                st2[idx] = _MixStem(s.name, s.peak_db + delta_db, s.rms_db + delta_db, s.tp_offset_db, s.group_id)
                k1, _ = _solve_kf(_MixScenario(sc.slug, sc.title, tuple(st2)))
                sens.append(abs(k1 - k0) / delta_db)
            all_sens.append(max(sens))
            if sc.slug in ("brickwalled_stems", "quiet_fx_tail_clean"):
                uncon_sens.append(max(sens))
        out.append(_StabilityMetrics(
            strategy=label,
            worst_min_ride_room_db=round(min(min_rrs), 2),
            avg_p10_ride_room_db=round(sum(p10_rrs) / len(p10_rrs), 2),
            avg_median_ride_room_db=round(sum(med_rrs) / len(med_rrs), 2),
            avg_max_sens_all=round(sum(all_sens) / len(all_sens), 3),
            max_sens_unconstrained=round(max(uncon_sens), 3),
        ))
    return tuple(out)


def render_ablation_markdown(ceilings: Sequence[float] = (6.0, 10.0, 12.0)) -> str:
    """Render controlled ablation tables isolating Huber vs. Median vs. Mean, P100 vs. P95+Relax, DAG-Cuts, and stability."""
    lines: list[str] = ["## Controlled Ablation Study", ""]
    for ceil in ceilings:
        band = resolve_daw_headroom_band(ceil)
        lines.append(f"### Track-Bank Ablation (+{ceil:.0f} dB DAW, Sweet Spot `[-6.0, +{band.normal_target_db:.1f}] dB`, 7 Archetypes Avg)")
        lines.append("")
        lines.append("| Configuration | Avg Median |Fader| | Avg Mean |Fader| | Avg Sweet Spot % | Avg Buried % | Worst Min RR | Avg P10 RR | Overflows |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        agg: dict[str, list[_StrategyMetrics]] = {}
        for scen in _MUSICAL_SCENARIOS:
            for m in evaluate_track_ablation(scen, ceiling_db=ceil):
                agg.setdefault(m.strategy, []).append(m)
        for strat, rows in agg.items():
            lines.append(
                f"| {strat} | {sum(r.median_abs_fader_db for r in rows)/len(rows):.2f} dB "
                f"| {sum(r.mean_abs_fader_db for r in rows)/len(rows):.2f} dB "
                f"| {sum(r.sweet_spot_pct for r in rows)/len(rows):.1f}% "
                f"| {sum(r.buried_pct for r in rows)/len(rows):.1f}% "
                f"| {min(r.min_ride_room_db for r in rows):+.2f} dB "
                f"| {sum(r.p10_ride_room_db for r in rows)/len(rows):+.2f} dB "
                f"| {sum(r.ceiling_violations for r in rows)} |"
            )
        lines.append("")
    lines.append("### Multi-Tier Template Ablation (12 Audio Tracks + 4 Folder Buses -> Mix Bus)")
    lines.append("")
    lines.append("| DAW | Configuration | Median |Fader| | Mean |Fader| | Sweet Spot % | Buried % | Min RR | P10 RR | Med RR | Overflows |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ceil in ceilings:
        for m in evaluate_multitier_ablation(ceiling_db=ceil):
            lines.append(
                f"| +{ceil:.0f} dB | {m.strategy} | {m.median_abs_fader_db:.2f} dB | {m.mean_abs_fader_db:.2f} dB "
                f"| {m.sweet_spot_pct:.1f}% | {m.buried_pct:.1f}% | {m.min_ride_room_db:+.2f} dB "
                f"| {m.p10_ride_room_db:+.2f} dB | {m.median_ride_room_db:+.2f} dB | {m.ceiling_violations} |"
            )
    lines.append("")
    lines.append("### Ride-Room Distribution & Perturbation Stability (+0.5 dB Single-Stem Nudge)")
    lines.append("")
    lines.append("| DAW | Configuration | Worst Min RR | Avg P10 RR | Avg Med RR | Avg Max |dShift/dIn| (7 Arch) | Max |dShift/dIn| (Unconstrained) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for ceil in ceilings:
        for st in evaluate_perturbation_stability(ceiling_db=ceil):
            lines.append(
                f"| +{ceil:.0f} dB | {st.strategy} | {st.worst_min_ride_room_db:+.2f} dB | {st.avg_p10_ride_room_db:+.2f} dB "
                f"| {st.avg_median_ride_room_db:+.2f} dB | {st.avg_max_sens_all:.3f} | {st.max_sens_unconstrained:.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


def test_controlled_ablation_isolates_huber_p95_relax_and_dag_cuts() -> None:
    """Verify every ablation rung preserves exact balance and isolates P95, Relaxation, Huber vs. Median, and DAG-Cuts."""
    for ceil in (6.0, 10.0, 12.0):
        agg: dict[str, list[_StrategyMetrics]] = {}
        for scen in _MUSICAL_SCENARIOS:
            for m in evaluate_track_ablation(scen, ceiling_db=ceil):
                assert m.balance_spread_db <= 1e-5
                assert m.ceiling_violations == 0
                agg.setdefault(m.strategy, []).append(m)
        avg_med = {k: sum(r.median_abs_fader_db for r in v) / len(v) for k, v in agg.items()}
        avg_sweet = {k: sum(r.sweet_spot_pct for r in v) / len(v) for k, v in agg.items()}
        assert avg_med["Huber + P95 (No Outlier Relax)"] < avg_med["Huber + P100 (No Outlier Relax)"]
        assert avg_sweet["Huber + P95 (No Outlier Relax)"] > avg_sweet["Huber + P100 (No Outlier Relax)"]
        assert avg_sweet["Huber + P95 + Identical Relax"] >= avg_sweet["Huber + P95 (No Outlier Relax)"]
        assert avg_sweet["Huber + P95 + Identical Relax"] == avg_sweet["Median + P95 + Identical Relax"]
        assert avg_med["Huber + P95 + Identical Relax"] <= avg_med["Mean + P95 + Identical Relax"] + 0.05

        m_leg, m_med_nodag, m_hub_nodag, m_hp100_dag, m_med_dag, m_hp95_dag = evaluate_multitier_ablation(ceiling_db=ceil)
        assert m_hp100_dag.ceiling_violations == 0 and m_med_dag.ceiling_violations == 0 and m_hp95_dag.ceiling_violations == 0
        assert m_med_dag.sweet_spot_pct == m_hp95_dag.sweet_spot_pct
        assert m_hp95_dag.sweet_spot_pct > m_med_nodag.sweet_spot_pct
        assert m_hp95_dag.sweet_spot_pct > m_hub_nodag.sweet_spot_pct
        assert m_hp95_dag.median_abs_fader_db < m_hp100_dag.median_abs_fader_db
        assert m_hp95_dag.median_abs_fader_db < m_leg.median_abs_fader_db
    assert len(render_ablation_markdown((6.0,))) > 200


def test_ride_room_distribution_and_perturbation_stability_ablation() -> None:
    """Verify Huber provides markedly lower single-stem perturbation sensitivity than Median/Mean under identical P95+Relax."""
    for ceil in (6.0, 10.0, 12.0):
        st_mean, st_med, st_hub = evaluate_perturbation_stability(ceiling_db=ceil, delta_db=0.5)
        assert st_hub.worst_min_ride_room_db >= 2.0
        # Huber has strictly lower average worst-case sensitivity across all 7 archetypes than both Mean and Median
        assert st_hub.avg_max_sens_all < st_med.avg_max_sens_all
        assert st_hub.avg_max_sens_all < st_mean.avg_max_sens_all
        # On unconstrained mixes, Huber is >= 4x more stable to a +0.5 dB single-stem nudge than Median (1.0x pass-through)
        assert st_hub.max_sens_unconstrained < 0.25 * st_med.max_sens_unconstrained
        assert st_hub.max_sens_unconstrained < 0.25 * st_mean.max_sens_unconstrained


if __name__ == "__main__":
    print(render_musical_comparison_markdown((6.0, 10.0, 12.0)))
    print(render_ablation_markdown((6.0, 10.0, 12.0)))
