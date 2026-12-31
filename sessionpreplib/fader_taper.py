"""Pure-Python DAW-aware fader placement, Huber-derived scalar/coupled solver, and DAG cut decomposition."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import math

HEADROOM_MODE_AUTO_BALANCED = "auto_balanced"
HEADROOM_MODE_AUTO_EXTRA_ROOM = "auto_extra_room"
HEADROOM_MODE_AUTO_MAX_RES = "auto_max_res"
HEADROOM_MODE_CUSTOM = "custom"

VALID_HEADROOM_MODES: tuple[str, ...] = (
    HEADROOM_MODE_AUTO_BALANCED,
    HEADROOM_MODE_AUTO_EXTRA_ROOM,
    HEADROOM_MODE_AUTO_MAX_RES,
    HEADROOM_MODE_CUSTOM,
)

_AUTO_RESERVE_FRACTIONS: Mapping[str, float] = {
    HEADROOM_MODE_AUTO_BALANCED: 0.60,
    HEADROOM_MODE_AUTO_EXTRA_ROOM: 0.70,
    HEADROOM_MODE_AUTO_MAX_RES: 0.50,
}

HUBER_NEG_KNEE_DB = 6.0
HUBER_NEG_TAIL_EPS = 0.08
HUBER_POS_CROWD_MULT = 2.5
HUBER_POS_KNEE_MIN_DB = 0.5
HUBER_POS_KNEE_MAX_DB = 6.5

DRY_OUTPUT_PEAK_CAP_DB = -2.0
DRY_OUTPUT_TRUE_PEAK_CAP_DBTP = -1.0
STEM_PRINT_PEAK_CAP_DB = -1.0

RELAX_UNRESTRICTED_PEAK_CAP_DB = -2.0
RELAX_UNRESTRICTED_PEAK_REL_DB = 4.0
RELAX_UNRESTRICTED_RMS_REL_DB = 3.0
RELAX_UNRESTRICTED_MAX_INC_DB = 4.0

RELAX_PROTECTED_PEAK_CAP_DB = -3.0
RELAX_PROTECTED_PEAK_REL_DB = 3.0
RELAX_PROTECTED_RMS_REL_DB = 1.5
RELAX_PROTECTED_MAX_INC_DB = 1.5

RELAX_TRUE_PEAK_CAP_DBTP = -1.0
TRUE_PEAK_METER_L1_BOUND_DB = 7.02  # Proven max phase L1 gain (2.2414 = 7.0104 dB) of 4x/2x Kaiser-5 FIR
RELAX_UNVERIFIED_PEAK_CAP_DB = -5.5
RELAX_UNVERIFIED_PEAK_REL_DB = 0.5
BALANCE_SPREAD_LIMIT_DB = 0.10

_FEAS_TOL = 1e-9
_LP_TOL = 1e-11
_KKT_TOL = 1e-10


def _require_finite(val: float, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _safe_room_below(base_val: float, gain_db: float, cap_val: float) -> float:
    """Return max room >= 0.0 satisfying base_val + (gain_db + room) <= cap_val in float64."""
    room = max(0.0, cap_val - (base_val + gain_db))
    while room > 0.0 and (base_val + (gain_db + room)) > cap_val:
        room = math.nextafter(room, 0.0)
    return room


def normalize_headroom_mode(
    raw: object,
    *,
    default: str = HEADROOM_MODE_AUTO_BALANCED,
) -> str:
    """Normalize a ride-room profile mode string to a valid headroom mode constant."""
    key = str(raw or "").strip().lower()
    return key if key in VALID_HEADROOM_MODES else default


@dataclass(frozen=True, slots=True)
class DawHeadroomBand:
    """Resolved normal/outlier ride-room preferences and planning targets for a DAW ceiling."""

    mode: str
    ceiling_db: float
    enabled: bool
    normal_target_db: float
    effective_reserve_db: float
    outlier_cushion_db: float
    outlier_target_db: float
    quant_margin_db: float
    normal_planning_db: float
    outlier_preference_db: float
    outlier_planning_db: float
    reduced_allowance_disclosed: bool = False


def _resolve_custom_headroom_band(
    ceil: float,
    custom_headroom_db: float,
    h_out: float,
    q_m: float,
) -> tuple[float, DawHeadroomBand | None]:
    h_custom = _require_finite(custom_headroom_db, "custom_headroom_db")
    if h_custom < 0.0:
        raise ValueError(f"custom_headroom_db must be >= 0, got {h_custom}")
    if h_custom == 0.0:
        return ceil, DawHeadroomBand(
            mode=HEADROOM_MODE_CUSTOM,
            ceiling_db=ceil,
            enabled=False,
            normal_target_db=ceil,
            effective_reserve_db=0.0,
            outlier_cushion_db=0.0,
            outlier_target_db=ceil,
            quant_margin_db=q_m,
            normal_planning_db=ceil,
            outlier_preference_db=ceil,
            outlier_planning_db=ceil,
            reduced_allowance_disclosed=False,
        )
    return ceil - h_custom, None


def resolve_daw_headroom_band(
    ceiling_db: float,
    *,
    mode: str = HEADROOM_MODE_AUTO_BALANCED,
    custom_headroom_db: float = 8.0,
    outlier_headroom_db: float = 2.0,
    quant_margin_db: float = 0.0,
) -> DawHeadroomBand:
    """Resolve preferred normal/outlier fader targets and quantization allowances for *ceiling_db*."""
    ceil = max(0.0, _require_finite(ceiling_db, "ceiling_db"))
    h_out = _require_finite(outlier_headroom_db, "outlier_headroom_db")
    q_m = _require_finite(quant_margin_db, "quant_margin_db")
    if h_out < 0.0:
        raise ValueError(f"outlier_headroom_db must be >= 0, got {h_out}")
    if q_m < 0.0:
        raise ValueError(f"quant_margin_db must be >= 0, got {q_m}")

    norm_mode = normalize_headroom_mode(mode)
    if norm_mode == HEADROOM_MODE_CUSTOM:
        b_target, disabled_band = _resolve_custom_headroom_band(ceil, custom_headroom_db, h_out, q_m)
        if disabled_band is not None:
            return disabled_band
    else:
        reserve_frac = _AUTO_RESERVE_FRACTIONS[norm_mode]
        b_target = min((1.0 - reserve_frac) * ceil, 6.0)

    h_eff = max(0.0, ceil - b_target)
    h_cushion = min(max(h_out, 0.25 * ceil, q_m), h_eff)
    u_target = max(b_target, min(ceil - h_cushion, b_target + 4.0, 10.0))
    b_q = b_target if q_m == 0.0 else min(b_target, ceil - 0.5 * q_m)
    u_q = u_target if q_m == 0.0 else min(u_target, ceil - 0.5 * q_m)
    u_r = u_target if q_m == 0.0 else min(u_q, ceil - q_m)
    return DawHeadroomBand(
        mode=norm_mode,
        ceiling_db=ceil,
        enabled=True,
        normal_target_db=b_target,
        effective_reserve_db=h_eff,
        outlier_cushion_db=h_cushion,
        outlier_target_db=u_target,
        quant_margin_db=q_m,
        normal_planning_db=b_q,
        outlier_preference_db=u_q,
        outlier_planning_db=u_r,
        reduced_allowance_disclosed=(q_m > 0.0 and u_r < b_q - _FEAS_TOL),
    )


def huber_slopes(ceiling_db: float) -> tuple[float, float, float, float, float]:
    """Return ``(m0, m1, m2, m3, s_pos)`` segment slopes and positive knee for *ceiling_db*."""
    ceil = max(0.0, _require_finite(ceiling_db, "ceiling_db"))
    s_pos = max(HUBER_POS_KNEE_MIN_DB, min(0.5 * ceil, HUBER_POS_KNEE_MAX_DB))
    m1 = 1.0 / (HUBER_NEG_KNEE_DB * HUBER_NEG_KNEE_DB)
    m0 = HUBER_NEG_TAIL_EPS * m1
    m2 = 1.0 / (HUBER_NEG_KNEE_DB * s_pos)
    m3 = HUBER_POS_CROWD_MULT * m2
    return m0, m1, m2, m3, s_pos


def huber_loss(fader_db: float, ceiling_db: float) -> float:
    """Evaluate the C1 asymmetric piecewise-quadratic placement loss phi_C(f) with phi_C(0)=0."""
    m0, m1, m2, m3, s_pos = huber_slopes(ceiling_db)
    s_neg = HUBER_NEG_KNEE_DB
    if fader_db < -s_neg:
        u = fader_db + s_neg
        return 0.5 * m1 * s_neg * s_neg - m1 * s_neg * u + 0.5 * m0 * u * u
    if fader_db <= 0.0:
        return 0.5 * m1 * fader_db * fader_db
    if fader_db <= s_pos:
        return 0.5 * m2 * fader_db * fader_db
    v = fader_db - s_pos
    return 0.5 * m2 * s_pos * s_pos + m2 * s_pos * v + 0.5 * m3 * v * v


def huber_derivative(fader_db: float, ceiling_db: float) -> float:
    """Evaluate the strictly increasing piecewise-linear derivative psi_C(f) = phi_C'(f)."""
    m0, m1, m2, m3, s_pos = huber_slopes(ceiling_db)
    s_neg = HUBER_NEG_KNEE_DB
    if fader_db < -s_neg:
        return -m1 * s_neg + m0 * (fader_db + s_neg)
    if fader_db <= 0.0:
        return m1 * fader_db
    if fader_db <= s_pos:
        return m2 * fader_db
    return m2 * s_pos + m3 * (fader_db - s_pos)


def huber_curvature(fader_db: float, ceiling_db: float, *, direction: float = 0.0) -> float:
    """Return the active-segment second derivative at *fader_db* (biased by *direction* at knees)."""
    m0, m1, m2, m3, s_pos = huber_slopes(ceiling_db)
    s_neg = HUBER_NEG_KNEE_DB
    if fader_db < -s_neg or (fader_db == -s_neg and direction < 0.0):
        return m0
    if fader_db < 0.0 or (fader_db == 0.0 and direction < 0.0):
        return m1
    if fader_db < s_pos or (fader_db == s_pos and direction <= 0.0):
        return m2
    return m3


@dataclass(frozen=True, slots=True)
class ScoringUnit:
    """One logical scoring unit participating in a cut's placement objective."""

    unit_id: str
    raw_fader_db: float
    ceiling_db: float
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class ScalarCutSolution:
    """Exact solution of one independent cut's 1-D Huber placement problem."""

    feasible: bool
    potential_db: float
    unconstrained_root_db: float
    unconstrained_residual: float
    constrained_derivative: float
    clamped_low: bool = False
    clamped_high: bool = False


def _validate_scoring_units(units: Sequence[ScoringUnit]) -> list[ScoringUnit]:
    validated: list[ScoringUnit] = []
    for u in units:
        rf = _require_finite(u.raw_fader_db, f"unit {u.unit_id!r} raw_fader_db")
        cl = _require_finite(u.ceiling_db, f"unit {u.unit_id!r} ceiling_db")
        wt = _require_finite(u.weight, f"unit {u.unit_id!r} weight")
        if wt <= 0.0:
            raise ValueError(f"unit {u.unit_id!r} weight must be positive, got {wt}")
        validated.append(ScoringUnit(u.unit_id, rf, max(0.0, cl), wt))
    validated.sort(key=lambda item: (item.unit_id, item.raw_fader_db, item.ceiling_db))
    return validated


def _eval_cut_derivative(units: Sequence[ScoringUnit], shift_db: float) -> float:
    return sum(u.weight * huber_derivative(u.raw_fader_db + shift_db, u.ceiling_db) for u in units)


def _eval_cut_loss(units: Sequence[ScoringUnit], shift_db: float) -> float:
    return sum(u.weight * huber_loss(u.raw_fader_db + shift_db, u.ceiling_db) for u in units)


def solve_huber_root_exact(units: Sequence[ScoringUnit]) -> float:
    """Find the exact global minimizer k0 of sum_i w_i phi_{C_i}(F_i + k) in O(M log M)."""
    canonical = _validate_scoring_units(units)
    if not canonical:
        raise ValueError("solve_huber_root_exact requires at least one scoring unit")

    events: list[tuple[float, str, int, float]] = []
    base_slope = 0.0
    for u in canonical:
        m0, m1, m2, m3, s_pos = huber_slopes(u.ceiling_db)
        base_slope += u.weight * m0
        events.append((-HUBER_NEG_KNEE_DB - u.raw_fader_db, u.unit_id, 0, u.weight * (m1 - m0)))
        events.append((-u.raw_fader_db, u.unit_id, 1, u.weight * (m2 - m1)))
        events.append((s_pos - u.raw_fader_db, u.unit_id, 2, u.weight * (m3 - m2)))
    events.sort(key=lambda ev: (ev[0], ev[1], ev[2]))

    k_left = events[0][0] - 1.0
    g_left = _eval_cut_derivative(canonical, k_left)
    slope = base_slope

    idx = 0
    total = len(events)
    while idx < total:
        k_right = events[idx][0]
        delta_sum = 0.0
        while idx < total and events[idx][0] == k_right:
            delta_sum += events[idx][3]
            idx += 1
        g_right = g_left + slope * (k_right - k_left)
        if g_right >= 0.0:
            k_root = k_left - g_left / slope
            k_root = max(k_left, min(k_right, k_root - _eval_cut_derivative(canonical, k_root) / slope))
            return k_root
        k_left = k_right
        g_left = g_right
        slope += delta_sum

    k_root = k_left - g_left / slope
    return k_root - _eval_cut_derivative(canonical, k_root) / slope


def solve_cut_taper_potential(
    units: Sequence[ScoringUnit],
    *,
    lower_bound: float = -math.inf,
    upper_bound: float = math.inf,
) -> ScalarCutSolution:
    """Solve one independent cut's placement potential inside [lower_bound, upper_bound]."""
    lo = float(lower_bound)
    hi = float(upper_bound)
    if math.isnan(lo) or math.isnan(hi):
        raise ValueError("Bounds must not be NaN")
    if lo > hi + _FEAS_TOL:
        return ScalarCutSolution(False, 0.0, 0.0, 0.0, 0.0)
    if lo > hi:
        mid = 0.5 * (lo + hi)
        lo = hi = mid

    canonical = _validate_scoring_units(units)
    if not canonical:
        val = min(hi, max(lo, 0.0))
        return ScalarCutSolution(True, val, 0.0, 0.0, 0.0, val > 0.0, val < 0.0)

    k_unc = solve_huber_root_exact(canonical)
    unc_res = abs(_eval_cut_derivative(canonical, k_unc))
    k_opt = min(hi, max(lo, k_unc))
    grad_opt = _eval_cut_derivative(canonical, k_opt)
    return ScalarCutSolution(
        feasible=True,
        potential_db=k_opt,
        unconstrained_root_db=k_unc,
        unconstrained_residual=unc_res,
        constrained_derivative=grad_opt,
        clamped_low=(k_unc < lo - _FEAS_TOL),
        clamped_high=(k_unc > hi + _FEAS_TOL),
    )


def compute_relaxation_budget(
    *,
    baseline_gain_db: float,
    post_peak_db: float,
    post_rms_db: float | None,
    post_true_peak_db: float | None,
    target_peak_db: float,
    target_rms_db: float,
    max_gain_db: float,
    policy: str = "unrestricted",
    allow_unverified_sample_fallback: bool = False,
) -> float:
    """Compute bounded nonnegative outlier relaxation budget A_v for preference-driven T_P / T_R."""
    if policy == "strict":
        return 0.0
    b_v = _require_finite(baseline_gain_db, "baseline_gain_db")
    p_post = _require_finite(post_peak_db, "post_peak_db")
    t_pk = _require_finite(target_peak_db, "target_peak_db")
    t_rms = _require_finite(target_rms_db, "target_rms_db")
    g_max = _require_finite(max_gain_db, "max_gain_db")

    if policy == "protected":
        p_cap = min(RELAX_PROTECTED_PEAK_CAP_DB, t_pk + RELAX_PROTECTED_PEAK_REL_DB)
        r_cap = t_rms + RELAX_PROTECTED_RMS_REL_DB
        d_cap = RELAX_PROTECTED_MAX_INC_DB
    elif policy == "unrestricted":
        p_cap = min(RELAX_UNRESTRICTED_PEAK_CAP_DB, t_pk + RELAX_UNRESTRICTED_PEAK_REL_DB)
        r_cap = t_rms + RELAX_UNRESTRICTED_RMS_REL_DB
        d_cap = RELAX_UNRESTRICTED_MAX_INC_DB
    else:
        raise ValueError(f"Unknown relaxation policy {policy!r}")

    if post_true_peak_db is not None and math.isfinite(post_true_peak_db):
        room_pk = _safe_room_below(p_post, 0.0, p_cap)
        room_tp = _safe_room_below(float(post_true_peak_db), 0.0, RELAX_TRUE_PEAK_CAP_DBTP)
    elif allow_unverified_sample_fallback:
        p_unv = min(p_cap, RELAX_UNVERIFIED_PEAK_CAP_DB, t_pk + RELAX_UNVERIFIED_PEAK_REL_DB)
        room_pk = _safe_room_below(p_post, 0.0, p_unv)
        room_tp = room_pk
    elif p_post + TRUE_PEAK_METER_L1_BOUND_DB < RELAX_TRUE_PEAK_CAP_DBTP:
        # Mathematically certified conservative upper bound for the 4x/2x Kaiser-5 TP meter
        room_pk = _safe_room_below(p_post, 0.0, p_cap)
        room_tp = _safe_room_below(p_post + TRUE_PEAK_METER_L1_BOUND_DB, 0.0, RELAX_TRUE_PEAK_CAP_DBTP)
    else:
        return 0.0

    room_rms = (
        _safe_room_below(float(post_rms_db), 0.0, r_cap)
        if (post_rms_db is not None and math.isfinite(post_rms_db))
        else math.inf
    )
    room_neg = max(0.0, -b_v)
    room_gmax = max(0.0, g_max - b_v)
    return max(0.0, min(d_cap, room_pk, room_tp, room_rms, room_neg, room_gmax))


@dataclass(frozen=True, slots=True)
class DagCutDecomposition:
    """Mandatory summing classes and preferred depth-grouped cuts for an active main-routing DAG."""

    topological_order: tuple[str, ...]
    node_depth: Mapping[str, int]
    mandatory_class_by_node: Mapping[str, int]
    preferred_cut_by_node: Mapping[str, int]
    in_mandatory_class_by_node: Mapping[str, int | None]
    in_cut_by_node: Mapping[str, int | None]
    optional_merges: Mapping[int, tuple[int, ...]]
    mandatory_class_count: int
    preferred_cut_count: int


class _UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self._parent = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def _kahn_order_and_depths(
    node_list: Sequence[str],
    edges: Sequence[tuple[str, str]],
    leaves: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, list[str]], dict[str, list[str]], dict[str, int]]:
    node_set = set(node_list)
    preds: dict[str, list[str]] = {n: [] for n in node_list}
    succs: dict[str, list[str]] = {n: [] for n in node_list}
    in_deg: dict[str, int] = {n: 0 for n in node_list}
    seen_edges: set[tuple[str, str]] = set()
    for u, v in edges:
        if u not in node_set or v not in node_set or (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        succs[u].append(v)
        preds[v].append(u)
        in_deg[v] += 1
    for n in node_list:
        preds[n].sort()
        succs[n].sort()

    queue = deque(sorted(n for n in node_list if in_deg[n] == 0))
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in succs[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(node_list):
        raise ValueError("Active main routing graph contains a cycle")

    depths: dict[str, int] = {n: 10**9 for n in node_list}
    bfs: deque[str] = deque()
    for lf in sorted(set(leaves) & node_set):
        depths[lf] = 0
        bfs.append(lf)
    while bfs:
        cur = bfs.popleft()
        for nxt in succs[cur]:
            if depths[cur] + 1 < depths[nxt]:
                depths[nxt] = depths[cur] + 1
                bfs.append(nxt)
    for n in node_list:
        if depths[n] == 10**9:
            depths[n] = 0
    return tuple(order), preds, succs, depths


def _build_mandatory_uf(
    node_list: Sequence[str],
    preds: Mapping[str, list[str]],
    leaves: Sequence[str],
    locked_passthrough: Collection[str],
    extra_groups: Sequence[Sequence[str]],
) -> _UnionFind:
    uf = _UnionFind(node_list)
    node_set = set(node_list)
    leaf_nodes = sorted(set(leaves) & node_set)
    for lf in leaf_nodes[1:]:
        uf.union(leaf_nodes[0], lf)
    for v in node_list:
        p_list = preds[v]
        if len(p_list) >= 2:
            for other in p_list[1:]:
                uf.union(p_list[0], other)
        if v in locked_passthrough and p_list:
            uf.union(v, p_list[0])
    for grp in extra_groups:
        valid = sorted(set(grp) & node_set)
        for other in valid[1:]:
            uf.union(valid[0], other)
    return uf


def _assign_cut_indices(
    node_list: Sequence[str],
    order: Sequence[str],
    preds: Mapping[str, list[str]],
    depths: Mapping[str, int],
    uf: _UnionFind,
    *,
    leaf_root: str | None,
    excluded_from_grouping: Collection[str],
) -> tuple[dict[str, int], dict[str, int], dict[int, tuple[int, ...]]]:
    members_by_root: dict[str, list[str]] = {}
    for n in node_list:
        members_by_root.setdefault(uf.find(n), []).append(n)
    root_depth: dict[str, int] = {
        r: min(depths[n] for n in mems) for r, mems in members_by_root.items()
    }
    if leaf_root is not None:
        root_depth[leaf_root] = 0

    changed = True
    while changed:
        changed = False
        for v in reversed(order):
            if v in excluded_from_grouping:
                continue
            rv = uf.find(v)
            if rv == leaf_root:
                continue
            for u in preds[v]:
                ru = uf.find(u)
                if ru == rv or ru == leaf_root:
                    continue
                if root_depth[rv] < root_depth[ru]:
                    root_depth[ru] = root_depth[rv]
                    changed = True

    sorted_roots = sorted(
        members_by_root.keys(),
        key=lambda r: (0 if r == leaf_root else 1, root_depth[r], min(members_by_root[r])),
    )
    mand_idx_by_root = {r: idx for idx, r in enumerate(sorted_roots)}
    mand_by_node = {n: mand_idx_by_root[uf.find(n)] for n in node_list}

    depth_buckets: dict[tuple[int, int], list[int]] = {}
    for r in sorted_roots:
        m_id = mand_idx_by_root[r]
        if r == leaf_root:
            key = (0, 0)
        elif all(n in excluded_from_grouping for n in members_by_root[r]):
            key = (2, m_id)
        else:
            key = (1, root_depth[r])
        depth_buckets.setdefault(key, []).append(m_id)

    pref_by_mand: dict[int, int] = {}
    optional_merges: dict[int, tuple[int, ...]] = {}
    for pref_id, key in enumerate(sorted(depth_buckets.keys())):
        m_ids = tuple(depth_buckets[key])
        optional_merges[pref_id] = m_ids
        for m_id in m_ids:
            pref_by_mand[m_id] = pref_id
    pref_by_node = {n: pref_by_mand[mand_by_node[n]] for n in node_list}
    return mand_by_node, pref_by_node, optional_merges


def decompose_dag_cuts(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    *,
    leaves: Sequence[str],
    sinks: Collection[str] = (),
    locked_passthrough_nodes: Collection[str] = (),
    terminal_nodes: Collection[str] = (),
    extra_equality_groups: Sequence[Sequence[str]] = (),
) -> DagCutDecomposition:
    """Decompose an active main-routing DAG into mandatory summing classes and preferred depth cuts."""
    node_list = sorted(set(nodes))
    order, preds, _succs, depths = _kahn_order_and_depths(node_list, edges, leaves)
    uf = _build_mandatory_uf(node_list, preds, leaves, locked_passthrough_nodes, extra_equality_groups)
    leaf_nodes = sorted(set(leaves) & set(node_list))
    leaf_root = uf.find(leaf_nodes[0]) if leaf_nodes else None
    excluded = set(sinks) | set(terminal_nodes)
    mand_by_node, pref_by_node, opt_merges = _assign_cut_indices(
        node_list, order, preds, depths, uf, leaf_root=leaf_root, excluded_from_grouping=excluded,
    )
    in_mand: dict[str, int | None] = {
        n: (mand_by_node[preds[n][0]] if preds[n] else None) for n in node_list
    }
    in_pref: dict[str, int | None] = {
        n: (pref_by_node[preds[n][0]] if preds[n] else None) for n in node_list
    }
    return DagCutDecomposition(
        topological_order=order,
        node_depth=depths,
        mandatory_class_by_node=mand_by_node,
        preferred_cut_by_node=pref_by_node,
        in_mandatory_class_by_node=in_mand,
        in_cut_by_node=in_pref,
        optional_merges=opt_merges,
        mandatory_class_count=len(set(mand_by_node.values())),
        preferred_cut_count=len(set(pref_by_node.values())),
    )


@dataclass(frozen=True, slots=True)
class CoupledNodeSpec:
    """Continuous-solve specification for one adjustable or fixed node in a cut graph."""

    node_id: str
    in_cut: int | None
    out_cut: int
    baseline_gain_db: float
    raw_fader_db: float
    ceiling_db: float
    pre_gain_min_db: float
    pre_gain_max_db: float
    fader_min_db: float
    fader_max_db: float
    preferred_fader_max_db: float
    relaxation_budget_db: float = 0.0
    scoring: bool = True
    weight: float = 1.0
    fixed_fader_db: float | None = None
    is_passthrough: bool = False
    is_trim_only_terminal: bool = False
    reference_trim_db: float = 0.0
    attenuate_only: bool = True
    output_delta_cap_db: float | None = None
    shared_relax_group: str | None = None


@dataclass(frozen=True, slots=True)
class CoupledSolveResult:
    """Result of solving continuous cut potentials and per-node relaxations."""

    status: str  # "optimal_fast" | "optimal_coupled" | "infeasible"
    cut_potentials_db: Mapping[int, float]
    node_relaxation_db: Mapping[str, float]
    node_pre_gain_db: Mapping[str, float]
    node_fader_db: Mapping[str, float]
    terminal_trim_db: Mapping[str, float] = field(default_factory=dict)
    total_ride_room_excess_db: float = 0.0
    used_coupled_fallback: bool = False
    optional_split_applied: bool = False
    used_boost_shortfall: bool = False
    conflict_detail: str = ""


def node_relaxation_interval(
    node: CoupledNodeSpec,
    x_in: float,
    y_out: float,
    *,
    use_preferred_fader_cap: bool = True,
) -> tuple[float, float]:
    """Return exact continuous feasible relaxation interval [r_lo, r_hi] for *node* at (x_in, y_out)."""
    f_hi = min(node.fader_max_db, node.preferred_fader_max_db) if use_preferred_fader_cap else node.fader_max_db
    if node.fixed_fader_db is not None:
        r_req = node.raw_fader_db + y_out - node.fixed_fader_db
        g_val = node.baseline_gain_db - x_in + r_req
        if (
            -_FEAS_TOL <= r_req <= node.relaxation_budget_db + _FEAS_TOL
            and node.pre_gain_min_db - _FEAS_TOL <= g_val <= node.pre_gain_max_db + _FEAS_TOL
        ):
            r_clamped = max(0.0, min(node.relaxation_budget_db, r_req))
            return r_clamped, r_clamped
        return 1.0, -1.0
    r_lo = max(0.0, node.raw_fader_db + y_out - f_hi, node.pre_gain_min_db - node.baseline_gain_db + x_in)
    r_hi = min(
        node.relaxation_budget_db,
        node.raw_fader_db + y_out - node.fader_min_db,
        node.pre_gain_max_db - node.baseline_gain_db + x_in,
    )
    return r_lo, r_hi


# ── Deterministic Pure-Python Linear Program (Two-Phase Simplex, Bland's Rule) ──


def _pivot_tableau(tab: list[list[float]], row: int, col: int) -> None:
    piv = tab[row][col]
    inv = 1.0 / piv
    piv_row = tab[row]
    for j in range(len(piv_row)):
        piv_row[j] *= inv
    for i, r in enumerate(tab):
        if i == row:
            continue
        factor = r[col]
        if factor != 0.0:
            for j in range(len(r)):
                r[j] -= factor * piv_row[j]


def _simplex_phase(
    tab: list[list[float]],
    basis: list[int],
    num_cols: int,
    *,
    max_iter: int = 2000,
) -> bool:
    n_rows = len(tab) - 1
    obj = tab[n_rows]
    for _ in range(max_iter):
        enter = -1
        for j in range(num_cols):
            if obj[j] < -_LP_TOL:
                enter = j
                break
        if enter < 0:
            return True
        leave = -1
        best_ratio = math.inf
        for i in range(n_rows):
            a_ij = tab[i][enter]
            if a_ij > _LP_TOL:
                ratio = tab[i][num_cols] / a_ij
                if ratio < best_ratio - 1e-13 or (abs(ratio - best_ratio) <= 1e-13 and (leave < 0 or basis[i] < basis[leave])):
                    best_ratio = ratio
                    leave = i
        if leave < 0:
            return False
        _pivot_tableau(tab, leave, enter)
        basis[leave] = enter
    return False


def _build_lp_tableau_rows(
    n_vars: int,
    a_ub: Sequence[Sequence[float]],
    b_ub: Sequence[float],
    a_eq: Sequence[Sequence[float]],
    b_eq: Sequence[float],
) -> tuple[list[list[float]], list[int], list[int]]:
    n_ub = len(a_ub)
    rows: list[list[float]] = []
    rhs: list[float] = []
    art_rows: list[int] = []
    for i in range(n_ub):
        sign = -1.0 if b_ub[i] < 0.0 else 1.0
        row = [sign * v for v in a_ub[i]] + [0.0] * n_ub
        row[n_vars + i] = sign
        rows.append(row)
        rhs.append(sign * b_ub[i])
        if sign < 0.0:
            art_rows.append(i)
    for k in range(len(a_eq)):
        sign = -1.0 if b_eq[k] < 0.0 else 1.0
        rows.append([sign * v for v in a_eq[k]] + [0.0] * n_ub)
        rhs.append(sign * b_eq[k])
        art_rows.append(n_ub + k)

    n_art = len(art_rows)
    art_map = {r_idx: n_vars + n_ub + idx for idx, r_idx in enumerate(art_rows)}
    basis = [art_map[i] if i in art_map else (n_vars + i) for i in range(len(rows))]
    tab: list[list[float]] = []
    for i, r in enumerate(rows):
        ext = r + [0.0] * n_art + [rhs[i]]
        if i in art_map:
            ext[art_map[i]] = 1.0
        tab.append(ext)
    return tab, basis, art_rows


def _solve_lp_nonneg(
    c_obj: Sequence[float],
    a_ub: Sequence[Sequence[float]],
    b_ub: Sequence[float],
    a_eq: Sequence[Sequence[float]] = (),
    b_eq: Sequence[float] = (),
) -> tuple[bool, list[float], float]:
    """Minimize c^T x subject to A_ub x <= b_ub, A_eq x = b_eq, x >= 0 (exact Bland two-phase simplex)."""
    n_vars = len(c_obj)
    n_ub = len(a_ub)
    if n_ub + len(a_eq) == 0:
        if any(ci < -_LP_TOL for ci in c_obj):
            return False, [], -math.inf
        return True, [0.0] * n_vars, 0.0

    tab, basis, art_rows = _build_lp_tableau_rows(n_vars, a_ub, b_ub, a_eq, b_eq)
    n_art = len(art_rows)
    n_cols = n_vars + n_ub + n_art
    if n_art > 0:
        p1_obj = [0.0] * (n_cols + 1)
        for idx in range(n_art):
            p1_obj[n_vars + n_ub + idx] = 1.0
        for r_idx in art_rows:
            for j in range(n_cols + 1):
                p1_obj[j] -= tab[r_idx][j]
        tab.append(p1_obj)
        if not _simplex_phase(tab, basis, n_cols) or tab[-1][n_cols] < -1e-7:
            return False, [], math.inf
        tab.pop()
        for i in range(len(tab)):
            if basis[i] >= n_vars + n_ub:
                piv_c = next((j for j in range(n_vars + n_ub) if abs(tab[i][j]) > _LP_TOL), -1)
                if piv_c >= 0:
                    _pivot_tableau(tab, i, piv_c)
                    basis[i] = piv_c

    p2_cols = n_vars + n_ub
    tab2 = [r[:p2_cols] + [r[n_cols]] for r in tab]
    p2_obj = list(c_obj) + [0.0] * (n_ub + 1)
    for i, b_col in enumerate(basis):
        if b_col < p2_cols and p2_obj[b_col] != 0.0:
            coeff = p2_obj[b_col]
            for j in range(p2_cols + 1):
                p2_obj[j] -= coeff * tab2[i][j]
    tab2.append(p2_obj)
    if not _simplex_phase(tab2, basis, p2_cols):
        return False, [], math.inf

    sol = [0.0] * n_vars
    for i, b_col in enumerate(basis):
        if b_col < n_vars:
            sol[b_col] = max(0.0, tab2[i][p2_cols])
    return True, sol, sum(c_obj[j] * sol[j] for j in range(n_vars))


def _solve_lp_free(
    c_obj: Sequence[float],
    a_ub: Sequence[Sequence[float]],
    b_ub: Sequence[float],
    a_eq: Sequence[Sequence[float]] = (),
    b_eq: Sequence[float] = (),
    *,
    nonneg_indices: Collection[int] = (),
) -> tuple[bool, list[float], float]:
    """Solve LP with mixed free and nonnegative variables by splitting free vars into v+ - v-."""
    nn_set = set(nonneg_indices)
    col_map: list[tuple[int, int | None]] = []
    c_exp: list[float] = []
    for i, ci in enumerate(c_obj):
        if i in nn_set:
            col_map.append((len(c_exp), None))
            c_exp.append(ci)
        else:
            p_idx = len(c_exp)
            col_map.append((p_idx, p_idx + 1))
            c_exp.extend((ci, -ci))

    def _expand(mat: Sequence[Sequence[float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for row in mat:
            er = [0.0] * len(c_exp)
            for i, v in enumerate(row):
                if v == 0.0:
                    continue
                p_idx, m_idx = col_map[i]
                er[p_idx] = v
                if m_idx is not None:
                    er[m_idx] = -v
            out.append(er)
        return out

    ok, raw, val = _solve_lp_nonneg(c_exp, _expand(a_ub), b_ub, _expand(a_eq), b_eq)
    if not ok:
        return False, [], val
    sol = [raw[p] - (raw[m] if m is not None else 0.0) for p, m in col_map]
    return True, sol, val


# ── Deterministic Active-Set Piecewise-Quadratic KKT Solver ───────────────────


def _solve_linear_system(mat: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve dense square linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [list(mat[i]) + [rhs[i]] for i in range(n)]
    n1 = n + 1
    for col in range(n):
        piv_row = col
        best_abs = abs(aug[col][col])
        for r in range(col + 1, n):
            v = abs(aug[r][col])
            if v > best_abs:
                best_abs = v
                piv_row = r
        if best_abs < 1e-13:
            return None
        if piv_row != col:
            aug[col], aug[piv_row] = aug[piv_row], aug[col]
        piv_r = aug[col]
        inv_piv = 1.0 / piv_r[col]
        for r in range(col + 1, n):
            row_r = aug[r]
            col_v = row_r[col]
            if col_v != 0.0:
                factor = col_v * inv_piv
                for j in range(col + 1, n1):
                    row_r[j] -= factor * piv_r[j]
    sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        row_i = aug[i]
        s = row_i[n]
        for j in range(i + 1, n):
            s -= row_i[j] * sol[j]
        sol[i] = s / row_i[i]
    return sol


@dataclass(frozen=True, slots=True)
class _CoupledModel:
    cut_ids: tuple[int, ...]
    cut_idx: Mapping[int, int]
    relax_keys: tuple[str, ...]
    relax_idx: Mapping[str, int]
    shortfall_ids: tuple[str, ...]
    shortfall_idx: Mapping[str, int]
    term_ids: tuple[str, ...]
    term_idx: Mapping[str, int]
    excess_ids: tuple[str, ...]
    excess_idx: Mapping[str, int]
    n_vars: int
    scoring_by_cut: Mapping[int, tuple[ScoringUnit, ...]]
    a_ub: tuple[tuple[float, ...], ...]
    b_ub: tuple[float, ...]
    a_eq: tuple[tuple[float, ...], ...]
    b_eq: tuple[float, ...]
    nonneg_vars: frozenset[int]
    pref_excess_weights: Mapping[int, float]


@dataclass
class _ModelBuilder:
    cut_idx: dict[int, int]
    relax_idx: dict[str, int]
    shortfall_idx: dict[str, int]
    term_idx: dict[str, int]
    excess_idx: dict[str, int]
    n_vars: int
    use_preferred_caps: bool
    a_ub: list[tuple[float, ...]] = field(default_factory=list)
    b_ub: list[float] = field(default_factory=list)
    a_eq: list[tuple[float, ...]] = field(default_factory=list)
    b_eq: list[float] = field(default_factory=list)
    pref_w: dict[int, float] = field(default_factory=dict)
    scoring_by_cut: dict[int, list[ScoringUnit]] = field(default_factory=dict)
    infeasible_static: bool = False

    def add_ub(self, entries: Sequence[tuple[int, float]], rhs: float) -> None:
        arr = [0.0] * self.n_vars
        for col, coeff in entries:
            arr[col] += coeff
        self.a_ub.append(tuple(arr))
        self.b_ub.append(rhs)

    def add_eq(self, entries: Sequence[tuple[int, float]], rhs: float) -> None:
        arr = [0.0] * self.n_vars
        for col, coeff in entries:
            arr[col] += coeff
        self.a_eq.append(tuple(arr))
        self.b_eq.append(rhs)


def _append_node_constraints(ctx: _ModelBuilder, nd: CoupledNodeSpec) -> None:
    yi = ctx.cut_idx[nd.out_cut]
    xi = ctx.cut_idx[nd.in_cut] if nd.in_cut is not None else None
    if nd.is_passthrough:
        if xi is not None and xi != yi:
            ctx.add_eq([(yi, 1.0), (xi, -1.0)], 0.0)
        return
    if nd.is_trim_only_terminal:
        ti = ctx.term_idx[nd.node_id]
        ctx.add_ub([(ti, 1.0)], nd.pre_gain_max_db)
        ctx.add_ub([(ti, -1.0)], -nd.pre_gain_min_db)
        if nd.attenuate_only:
            ctx.add_ub([(ti, 1.0)], nd.reference_trim_db)
        ctx.add_ub([(ti, 1.0)] + ([(xi, 1.0)] if xi is not None else []), nd.baseline_gain_db)
        ctx.add_eq([(yi, 1.0), (ti, -1.0)] + ([(xi, -1.0)] if xi is not None else []), -nd.reference_trim_db)
        if nd.output_delta_cap_db is not None:
            ctx.add_ub([(yi, 1.0)], nd.output_delta_cap_db)
        return

    ri = ctx.relax_idx.get(nd.shared_relax_group or nd.node_id)
    si = ctx.shortfall_idx.get(nd.node_id)
    if ri is not None:
        ctx.add_ub([(ri, 1.0)], nd.relaxation_budget_db)
    pre_hi_terms = ([(ri, 1.0)] if ri is not None else []) + ([(si, -1.0)] if si is not None else []) + ([(xi, -1.0)] if xi is not None else [])
    pre_lo_terms = ([(ri, -1.0)] if ri is not None else []) + ([(si, 1.0)] if si is not None else []) + ([(xi, 1.0)] if xi is not None else [])
    if pre_hi_terms:
        ctx.add_ub(pre_hi_terms, nd.pre_gain_max_db - nd.baseline_gain_db)
    elif nd.baseline_gain_db > nd.pre_gain_max_db + _FEAS_TOL:
        ctx.infeasible_static = True
    if pre_lo_terms:
        ctx.add_ub(pre_lo_terms, nd.baseline_gain_db - nd.pre_gain_min_db)
    elif nd.baseline_gain_db < nd.pre_gain_min_db - _FEAS_TOL:
        ctx.infeasible_static = True
    if nd.fixed_fader_db is not None:
        ctx.add_eq([(yi, 1.0)] + ([(ri, -1.0)] if ri is not None else []), nd.fixed_fader_db - nd.raw_fader_db)
        return

    fdr_terms = [(yi, 1.0)] + ([(ri, -1.0)] if ri is not None else []) + ([(si, 1.0)] if si is not None else [])
    fdr_neg = [(yi, -1.0)] + ([(ri, 1.0)] if ri is not None else []) + ([(si, -1.0)] if si is not None else [])
    ctx.add_ub(fdr_terms, nd.fader_max_db - nd.raw_fader_db)
    ctx.add_ub(fdr_neg, nd.raw_fader_db - nd.fader_min_db)
    if ctx.use_preferred_caps and nd.preferred_fader_max_db < nd.fader_max_db - _FEAS_TOL:
        if nd.node_id in ctx.excess_idx:
            ei = ctx.excess_idx[nd.node_id]
            ctx.add_ub(fdr_terms + [(ei, -1.0)], nd.preferred_fader_max_db - nd.raw_fader_db)
            ctx.pref_w[ei] = nd.weight
        else:
            ctx.add_ub(fdr_terms, nd.preferred_fader_max_db - nd.raw_fader_db)
    if nd.scoring:
        ctx.scoring_by_cut[nd.out_cut].append(
            ScoringUnit(nd.node_id, nd.raw_fader_db, nd.ceiling_db, nd.weight)
        )


def _index_coupled_vars(
    nodes: Sequence[CoupledNodeSpec],
    cut_anchors: Mapping[int, float],
    output_caps_by_cut: Mapping[int, float],
    *,
    include_excess: bool,
    allow_boost_shortfall: bool,
) -> tuple[
    tuple[int, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    cut_set: set[int] = set(cut_anchors.keys()) | set(output_caps_by_cut.keys())
    min_relax: dict[str, float] = {}
    for nd in nodes:
        cut_set.add(nd.out_cut)
        if nd.in_cut is not None:
            cut_set.add(nd.in_cut)
        if not nd.is_passthrough and not nd.is_trim_only_terminal:
            rkey = nd.shared_relax_group or nd.node_id
            prev = min_relax.get(rkey)
            min_relax[rkey] = nd.relaxation_budget_db if prev is None else min(prev, nd.relaxation_budget_db)
    cut_ids = tuple(sorted(cut_set))
    relax_keys = tuple(sorted(k for k, bud in min_relax.items() if bud > _FEAS_TOL))
    shortfall_ids = (
        tuple(sorted(
            nd.node_id for nd in nodes
            if not nd.is_passthrough and not nd.is_trim_only_terminal
            and nd.in_cut is not None and nd.fixed_fader_db is None
        ))
        if allow_boost_shortfall
        else ()
    )
    term_ids = tuple(sorted(nd.node_id for nd in nodes if nd.is_trim_only_terminal))
    excess_ids = (
        tuple(sorted(
            nd.node_id for nd in nodes
            if not nd.is_passthrough and not nd.is_trim_only_terminal and nd.fixed_fader_db is None
            and nd.preferred_fader_max_db < nd.fader_max_db - _FEAS_TOL
        ))
        if include_excess
        else ()
    )
    return cut_ids, relax_keys, shortfall_ids, term_ids, excess_ids


def _build_coupled_model(
    nodes: Sequence[CoupledNodeSpec],
    *,
    cut_anchors: Mapping[int, float],
    output_caps_by_cut: Mapping[int, float],
    include_excess: bool,
    use_preferred_caps: bool,
    allow_boost_shortfall: bool = False,
) -> _CoupledModel | None:
    cut_ids, relax_keys, shortfall_ids, term_ids, excess_ids = _index_coupled_vars(
        nodes, cut_anchors, output_caps_by_cut,
        include_excess=include_excess, allow_boost_shortfall=allow_boost_shortfall,
    )
    cut_idx = {c: i for i, c in enumerate(cut_ids)}
    relax_idx = {k: len(cut_ids) + i for i, k in enumerate(relax_keys)}
    base_sf = len(cut_ids) + len(relax_keys)
    shortfall_idx = {k: base_sf + i for i, k in enumerate(shortfall_ids)}
    base_t = base_sf + len(shortfall_ids)
    term_idx = {k: base_t + i for i, k in enumerate(term_ids)}
    base_e = base_t + len(term_ids)
    excess_idx = {k: base_e + i for i, k in enumerate(excess_ids)}
    n_vars = base_e + len(excess_ids)
    ctx = _ModelBuilder(
        cut_idx=cut_idx, relax_idx=relax_idx, shortfall_idx=shortfall_idx,
        term_idx=term_idx, excess_idx=excess_idx, n_vars=n_vars,
        use_preferred_caps=use_preferred_caps, scoring_by_cut={c: [] for c in cut_ids},
    )
    for c, val in sorted(cut_anchors.items()):
        ctx.add_eq([(cut_idx[c], 1.0)], val)
    for c, cap in sorted(output_caps_by_cut.items()):
        ctx.add_ub([(cut_idx[c], 1.0)], cap)
    for nd in sorted(nodes, key=lambda n: n.node_id):
        _append_node_constraints(ctx, nd)
    if ctx.infeasible_static:
        return None

    return _CoupledModel(
        cut_ids=cut_ids, cut_idx=cut_idx, relax_keys=relax_keys, relax_idx=relax_idx,
        shortfall_ids=shortfall_ids, shortfall_idx=shortfall_idx,
        term_ids=term_ids, term_idx=term_idx, excess_ids=excess_ids, excess_idx=excess_idx,
        n_vars=n_vars, scoring_by_cut={c: tuple(v) for c, v in ctx.scoring_by_cut.items()},
        a_ub=tuple(ctx.a_ub), b_ub=tuple(ctx.b_ub), a_eq=tuple(ctx.a_eq), b_eq=tuple(ctx.b_eq),
        nonneg_vars=frozenset(list(relax_idx.values()) + list(shortfall_idx.values()) + list(excess_idx.values())),
        pref_excess_weights=ctx.pref_w,
    )


def _model_grad_hess(
    model: _CoupledModel,
    z: Sequence[float],
    *,
    reg: float = 1e-12,
    direction: Sequence[float] | None = None,
) -> tuple[list[float], list[float]]:
    grad = [0.0] * model.n_vars
    hess = [reg] * model.n_vars
    for c, units in model.scoring_by_cut.items():
        ci = model.cut_idx[c]
        k = z[ci]
        if not units:
            grad[ci] = reg * k
            continue
        d_sign = direction[ci] if direction is not None else 0.0
        g_val = 0.0
        h_val = 0.0
        for u in units:
            f_val = u.raw_fader_db + k
            g_val += u.weight * huber_derivative(f_val, u.ceiling_db)
            h_val += u.weight * huber_curvature(f_val, u.ceiling_db, direction=d_sign)
        grad[ci] = g_val
        hess[ci] = max(reg, h_val)
    return grad, hess


def _active_set_step(
    z: list[float],
    grad: Sequence[float],
    hess: Sequence[float],
    all_eq_rows: Sequence[Sequence[float]],
    a_ub_rows: Sequence[Sequence[float]],
    active_ub: Sequence[int],
) -> tuple[list[float], list[float]] | None:
    n = len(z)
    eq_rows = list(all_eq_rows) + [a_ub_rows[idx] for idx in active_ub]
    m = len(eq_rows)
    dim = n + m
    kkt = [[0.0] * dim for _ in range(dim)]
    rhs = [0.0] * dim
    for i in range(n):
        kkt[i][i] = hess[i]
        rhs[i] = -grad[i]
    for r_i, row in enumerate(eq_rows):
        for j in range(n):
            v = row[j]
            if v != 0.0:
                kkt[j][n + r_i] = v
                kkt[n + r_i][j] = v
    sol = _solve_linear_system(kkt, rhs)
    if sol is None:
        return None
    return sol[:n], sol[n + len(all_eq_rows):]


def _max_feasible_step(
    z: Sequence[float],
    d: Sequence[float],
    a_ub: Sequence[Sequence[float]],
    b_ub: Sequence[float],
    active_set: set[int],
) -> tuple[float, int]:
    alpha = 1.0
    blocker = -1
    for idx, (row, rhs) in enumerate(zip(a_ub, b_ub)):
        if idx in active_set:
            continue
        ad = sum(row[j] * d[j] for j in range(len(z)))
        if ad > 1e-12:
            slack = rhs - sum(row[j] * z[j] for j in range(len(z)))
            step = max(0.0, slack / ad)
            if step < alpha - 1e-13:
                alpha = step
                blocker = idx
    return alpha, blocker


def _exact_1d_line_search(
    model: _CoupledModel,
    z: Sequence[float],
    d: Sequence[float],
    alpha_max: float,
) -> float:
    """Exact golden/bisection 1-D minimizer of convex directional derivative on [0, alpha_max]."""
    def _dphi(a: float) -> float:
        total = 0.0
        for c, units in model.scoring_by_cut.items():
            ci = model.cut_idx[c]
            dc = d[ci]
            if dc == 0.0 or not units:
                continue
            k = z[ci] + a * dc
            total += dc * _eval_cut_derivative(units, k)
        return total

    if _dphi(alpha_max) <= 0.0:
        return alpha_max
    lo, hi = 0.0, alpha_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _dphi(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13:
            break
    return 0.5 * (lo + hi)


def _solve_coupled_pwq_kkt(
    model: _CoupledModel,
    z_init: Sequence[float],
    *,
    extra_eq: Sequence[tuple[Sequence[float], float]] = (),
    max_iter: int = 200,
) -> list[float]:
    """Minimize sum_c J_c(Phi_c) over linear constraints via deterministic active-set KKT."""
    a_ub = list(model.a_ub)
    b_ub = list(model.b_ub)
    for col in sorted(model.nonneg_vars):
        row = [0.0] * model.n_vars
        row[col] = -1.0
        a_ub.append(tuple(row))
        b_ub.append(0.0)
    all_eq = list(model.a_eq) + [tuple(r) for r, _ in extra_eq]

    z = list(z_init)
    active: list[int] = [
        idx for idx, (row, rhs) in enumerate(zip(a_ub, b_ub))
        if abs(sum(row[j] * z[j] for j in range(model.n_vars)) - rhs) <= 1e-8
    ]
    # Keep linearly independent active subset by greedily testing KKT solvability
    trimmed: list[int] = []
    grad0, hess0 = _model_grad_hess(model, z)
    for idx in active:
        cand = trimmed + [idx]
        if _active_set_step(z, grad0, hess0, all_eq, a_ub, cand) is not None:
            trimmed = cand
    active = trimmed

    for _ in range(max_iter):
        grad, hess = _model_grad_hess(model, z)
        res = _active_set_step(z, grad, hess, all_eq, a_ub, active)
        if res is None:
            if not active:
                break
            active.pop()
            continue
        d, mults = res
        d_norm = max((abs(v) for v in d), default=0.0)
        if d_norm <= _KKT_TOL:
            if not mults:
                break
            min_i = min(range(len(mults)), key=lambda i: (mults[i], active[i]))
            if mults[min_i] >= -1e-9:
                break
            active.pop(min_i)
            continue

        alpha_lim, blocker = _max_feasible_step(z, d, a_ub, b_ub, set(active))
        alpha = _exact_1d_line_search(model, z, d, alpha_lim)
        for j in range(model.n_vars):
            z[j] += alpha * d[j]
        if blocker >= 0 and abs(alpha - alpha_lim) <= 1e-11:
            if _active_set_step(z, grad, hess, all_eq, a_ub, active + [blocker]) is not None:
                active.append(blocker)
    return z


def _try_fast_scalar_path(
    nodes: Sequence[CoupledNodeSpec],
    *,
    cut_anchors: Mapping[int, float],
    output_caps_by_cut: Mapping[int, float],
) -> CoupledSolveResult | None:
    """Attempt the independent 1-D per-cut fast path and verify every joint constraint."""
    if any(nd.is_trim_only_terminal or nd.fixed_fader_db is not None or nd.shared_relax_group for nd in nodes):
        return None
    cut_ids = sorted({nd.out_cut for nd in nodes} | {nd.in_cut for nd in nodes if nd.in_cut is not None} | set(cut_anchors))
    lo_by_cut: dict[int, float] = {c: -math.inf for c in cut_ids}
    hi_by_cut: dict[int, float] = {c: math.inf for c in cut_ids}
    scoring_by_cut: dict[int, list[ScoringUnit]] = {c: [] for c in cut_ids}

    for c, val in cut_anchors.items():
        lo_by_cut[c] = max(lo_by_cut[c], val)
        hi_by_cut[c] = min(hi_by_cut[c], val)
    for c, cap in output_caps_by_cut.items():
        hi_by_cut[c] = min(hi_by_cut[c], cap)
    for nd in nodes:
        if nd.is_passthrough:
            if nd.in_cut is not None and nd.in_cut != nd.out_cut:
                return None
            continue
        f_hi = min(nd.fader_max_db, nd.preferred_fader_max_db)
        lo_by_cut[nd.out_cut] = max(lo_by_cut[nd.out_cut], nd.fader_min_db - nd.raw_fader_db)
        hi_by_cut[nd.out_cut] = min(hi_by_cut[nd.out_cut], f_hi + nd.relaxation_budget_db - nd.raw_fader_db)
        if nd.in_cut is not None:
            lo_by_cut[nd.in_cut] = max(lo_by_cut[nd.in_cut], nd.baseline_gain_db - nd.pre_gain_max_db)
            hi_by_cut[nd.in_cut] = min(
                hi_by_cut[nd.in_cut], nd.baseline_gain_db + nd.relaxation_budget_db - nd.pre_gain_min_db
            )
        if nd.scoring:
            scoring_by_cut[nd.out_cut].append(ScoringUnit(nd.node_id, nd.raw_fader_db, nd.ceiling_db, nd.weight))

    potentials: dict[int, float] = {}
    for c in cut_ids:
        sol = solve_cut_taper_potential(scoring_by_cut[c], lower_bound=lo_by_cut[c], upper_bound=hi_by_cut[c])
        if not sol.feasible:
            return None
        potentials[c] = sol.potential_db

    relax_map: dict[str, float] = {}
    pre_map: dict[str, float] = {}
    fdr_map: dict[str, float] = {}
    for nd in nodes:
        x_in = potentials[nd.in_cut] if nd.in_cut is not None else 0.0
        y_out = potentials[nd.out_cut]
        if nd.is_passthrough:
            relax_map[nd.node_id] = 0.0
            pre_map[nd.node_id] = nd.baseline_gain_db
            fdr_map[nd.node_id] = nd.raw_fader_db
            continue
        r_lo, r_hi = node_relaxation_interval(nd, x_in, y_out, use_preferred_fader_cap=True)
        if r_lo > r_hi + _FEAS_TOL:
            return None
        r_val = max(0.0, min(nd.relaxation_budget_db, r_lo))
        relax_map[nd.node_id] = r_val
        pre_map[nd.node_id] = nd.baseline_gain_db - x_in + r_val
        fdr_map[nd.node_id] = nd.raw_fader_db + y_out - r_val

    return CoupledSolveResult(
        status="optimal_fast",
        cut_potentials_db=potentials,
        node_relaxation_db=relax_map,
        node_pre_gain_db=pre_map,
        node_fader_db=fdr_map,
        total_ride_room_excess_db=0.0,
        used_coupled_fallback=False,
    )


def _extract_coupled_solution(
    nodes: Sequence[CoupledNodeSpec],
    model: _CoupledModel,
    z_opt: Sequence[float],
    *,
    min_excess: float,
    optional_split_applied: bool,
) -> CoupledSolveResult:
    potentials = {c: z_opt[idx] for c, idx in model.cut_idx.items()}
    relax_map: dict[str, float] = {}
    pre_map: dict[str, float] = {}
    fdr_map: dict[str, float] = {}
    term_map: dict[str, float] = {}
    for nd in nodes:
        x_in = potentials[nd.in_cut] if nd.in_cut is not None else 0.0
        y_out = potentials[nd.out_cut]
        if nd.is_passthrough:
            relax_map[nd.node_id] = 0.0
            pre_map[nd.node_id] = nd.baseline_gain_db
            fdr_map[nd.node_id] = nd.raw_fader_db
        elif nd.is_trim_only_terminal:
            g_t = z_opt[model.term_idx[nd.node_id]]
            relax_map[nd.node_id] = 0.0
            pre_map[nd.node_id] = g_t
            fdr_map[nd.node_id] = nd.raw_fader_db
            term_map[nd.node_id] = g_t
        else:
            rkey = nd.shared_relax_group or nd.node_id
            r_val = max(0.0, z_opt[model.relax_idx[rkey]]) if rkey in model.relax_idx else 0.0
            s_val = max(0.0, z_opt[model.shortfall_idx[nd.node_id]]) if nd.node_id in model.shortfall_idx else 0.0
            relax_map[nd.node_id] = r_val
            pre_map[nd.node_id] = nd.baseline_gain_db - x_in + r_val - s_val
            fdr_map[nd.node_id] = (
                nd.fixed_fader_db if nd.fixed_fader_db is not None else (nd.raw_fader_db + y_out - r_val + s_val)
            )
    used_sf = any(z_opt[idx] > _FEAS_TOL for idx in model.shortfall_idx.values())
    return CoupledSolveResult(
        status="optimal_coupled",
        cut_potentials_db=potentials,
        node_relaxation_db=relax_map,
        node_pre_gain_db=pre_map,
        node_fader_db=fdr_map,
        terminal_trim_db=term_map,
        total_ride_room_excess_db=max(0.0, min_excess),
        used_coupled_fallback=True,
        optional_split_applied=optional_split_applied,
        used_boost_shortfall=used_sf,
    )


def _solve_coupled_single_grouping(
    nodes: Sequence[CoupledNodeSpec],
    *,
    cut_anchors: Mapping[int, float],
    output_caps_by_cut: Mapping[int, float],
    optional_split_applied: bool,
    allow_boost_shortfall: bool = False,
) -> CoupledSolveResult:
    """Solve coupled continuous problem under a fixed cut grouping in strict §2.8 priority order."""
    model = _build_coupled_model(
        nodes,
        cut_anchors=cut_anchors,
        output_caps_by_cut=output_caps_by_cut,
        include_excess=True,
        use_preferred_caps=True,
        allow_boost_shortfall=allow_boost_shortfall,
    )
    if model is None:
        return CoupledSolveResult(
            status="infeasible",
            cut_potentials_db={},
            node_relaxation_db={},
            node_pre_gain_db={},
            node_fader_db={},
            used_coupled_fallback=True,
            optional_split_applied=optional_split_applied,
            conflict_detail="Hard physical, trim, fader, anchor, or output constraints are infeasible",
        )
    c_excess = [0.0] * model.n_vars
    for ei, w in model.pref_excess_weights.items():
        c_excess[ei] = w
    ok, z_lp, min_excess = _solve_lp_free(
        c_excess, model.a_ub, model.b_ub, model.a_eq, model.b_eq, nonneg_indices=model.nonneg_vars,
    )
    if not ok:
        return CoupledSolveResult(
            status="infeasible",
            cut_potentials_db={},
            node_relaxation_db={},
            node_pre_gain_db={},
            node_fader_db={},
            used_coupled_fallback=True,
            optional_split_applied=optional_split_applied,
            conflict_detail="Hard physical, trim, fader, anchor, or output constraints are infeasible",
        )

    extra_eq: list[tuple[Sequence[float], float]] = []
    if model.pref_excess_weights:
        row_e = [0.0] * model.n_vars
        for ei, w in model.pref_excess_weights.items():
            row_e[ei] = w
        extra_eq.append((row_e, min_excess))
    z_opt = _solve_coupled_pwq_kkt(model, z_lp, extra_eq=extra_eq)

    eq_a = list(model.a_eq) + [tuple(r) for r, _ in extra_eq]
    eq_b = list(model.b_eq) + [v for _, v in extra_eq]
    terminal_out_cuts = {nd.out_cut for nd in nodes if nd.is_trim_only_terminal}
    for c in model.cut_ids:
        if c not in terminal_out_cuts:
            row_c = [0.0] * model.n_vars
            row_c[model.cut_idx[c]] = 1.0
            eq_a.append(tuple(row_c))
            eq_b.append(z_opt[model.cut_idx[c]])
    c_relax = [0.0] * model.n_vars
    for ri in model.relax_idx.values():
        c_relax[ri] = 1.0
    for si in model.shortfall_idx.values():
        c_relax[si] = 2.0
    for ti in model.term_idx.values():
        c_relax[ti] = -1e-3
    ok_r, z_final, _ = _solve_lp_free(
        c_relax, model.a_ub, model.b_ub, eq_a, eq_b, nonneg_indices=model.nonneg_vars,
    )
    if ok_r:
        z_opt = z_final
    return _extract_coupled_solution(
        nodes, model, z_opt, min_excess=min_excess, optional_split_applied=optional_split_applied,
    )


def solve_continuous_gain_plan(
    nodes: Sequence[CoupledNodeSpec],
    *,
    cut_anchors: Mapping[int, float] | None = None,
    output_caps_by_cut: Mapping[int, float] | None = None,
    mandatory_nodes: Sequence[CoupledNodeSpec] | None = None,
    mandatory_cut_anchors: Mapping[int, float] | None = None,
    mandatory_output_caps: Mapping[int, float] | None = None,
    allow_boost_shortfall: bool = True,
) -> CoupledSolveResult:
    """Solve continuous cut potentials via fast scalar path, falling back to coupled KKT and optional split."""
    anchors = dict(cut_anchors) if cut_anchors else {}
    out_caps = dict(output_caps_by_cut) if output_caps_by_cut else {}

    fast = _try_fast_scalar_path(nodes, cut_anchors=anchors, output_caps_by_cut=out_caps)
    if fast is not None:
        return fast

    coupled = _solve_coupled_single_grouping(
        nodes, cut_anchors=anchors, output_caps_by_cut=out_caps, optional_split_applied=False,
    )
    if coupled.status != "infeasible":
        return coupled

    m_anchors = dict(mandatory_cut_anchors) if mandatory_cut_anchors is not None else anchors
    m_caps = dict(mandatory_output_caps) if mandatory_output_caps is not None else out_caps
    if mandatory_nodes is not None:
        mand_res = _solve_coupled_single_grouping(
            mandatory_nodes, cut_anchors=m_anchors, output_caps_by_cut=m_caps, optional_split_applied=True,
        )
        if mand_res.status != "infeasible":
            return mand_res

    if not allow_boost_shortfall:
        return coupled

    # Last-resort fallback (only after strict preferred & mandatory splits both prove hard-infeasible):
    # allow nonnegative bus pre-gain shortfall s_v >= 0 (e.g., Pro Tools +12 dB Trim boost-rail saturation or fader floor).
    sf_res = _solve_coupled_single_grouping(
        nodes, cut_anchors=anchors, output_caps_by_cut=out_caps,
        optional_split_applied=False, allow_boost_shortfall=True,
    )
    if sf_res.status != "infeasible" or mandatory_nodes is None:
        return sf_res
    return _solve_coupled_single_grouping(
        mandatory_nodes, cut_anchors=m_anchors, output_caps_by_cut=m_caps,
        optional_split_applied=True, allow_boost_shortfall=True,
    )
