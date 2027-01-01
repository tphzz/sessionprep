"""Pure-Python host control grids, O(|V|+|E|) path-interval validation, and discrete quantization search."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import math

from .fader_taper import (
    BALANCE_SPREAD_LIMIT_DB,
    huber_loss,
)

_GRID_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class HostControlGrid:
    """Exact representable dB grid for one DAW gain control (fader, clip/region gain, or trim)."""

    min_db: float
    max_db: float
    step_num: int = 1
    step_den: int = 10
    explicit_values: tuple[float, ...] | None = None
    tie_mode: str = "down"  # "down" | "nearest_even" | "up"
    _step_frac: Fraction = field(init=False, repr=False, compare=False)
    _step_f: float = field(init=False, repr=False, compare=False)
    _lo_tick: int = field(init=False, repr=False, compare=False)
    _hi_tick: int = field(init=False, repr=False, compare=False)
    _sorted_exp: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        step = Fraction(self.step_num, self.step_den)
        object.__setattr__(self, "_step_frac", step)
        object.__setattr__(self, "_step_f", self.step_num / self.step_den)
        if self.explicit_values is not None:
            exp = tuple(
                sorted(v for v in self.explicit_values if self.min_db - _GRID_EPS <= v <= self.max_db + _GRID_EPS)
            )
            object.__setattr__(self, "_sorted_exp", exp)
            object.__setattr__(self, "_lo_tick", 0)
            object.__setattr__(self, "_hi_tick", -1)
        else:
            object.__setattr__(self, "_sorted_exp", ())
            lo_t = math.ceil(Fraction(str(round(self.min_db, 9))) / step)
            hi_t = math.floor(Fraction(str(round(self.max_db, 9))) / step)
            object.__setattr__(self, "_lo_tick", lo_t)
            object.__setattr__(self, "_hi_tick", hi_t)

    @property
    def step_fraction(self) -> Fraction:
        return self._step_frac

    def _sorted_explicit(self) -> tuple[float, ...]:
        return self._sorted_exp

    def _tick_bounds(self) -> tuple[int, int]:
        return self._lo_tick, self._hi_tick

    def _from_tick(self, tick: int) -> float:
        return (tick * self.step_num) / self.step_den

    def floor_value(self, target_db: float) -> float | None:
        """Largest legal grid value <= target_db."""
        if self.explicit_values is not None:
            vals = [v for v in self._sorted_exp if v <= target_db + _GRID_EPS]
            return vals[-1] if vals else None
        lo_t, hi_t = self._lo_tick, self._hi_tick
        if lo_t > hi_t:
            return None
        t = math.floor((target_db + _GRID_EPS) / self._step_f)
        return None if t < lo_t else ((min(hi_t, t) * self.step_num) / self.step_den)

    def ceil_value(self, target_db: float) -> float | None:
        """Smallest legal grid value >= target_db."""
        if self.explicit_values is not None:
            vals = [v for v in self._sorted_exp if v >= target_db - _GRID_EPS]
            return vals[0] if vals else None
        lo_t, hi_t = self._lo_tick, self._hi_tick
        if lo_t > hi_t:
            return None
        t = math.ceil((target_db - _GRID_EPS) / self._step_f)
        return None if t > hi_t else ((max(lo_t, t) * self.step_num) / self.step_den)

    def nearest_value(self, target_db: float) -> float | None:
        """Nearest legal grid value using the grid's deterministic tie-breaking rule."""
        lo = self.floor_value(target_db)
        hi = self.ceil_value(target_db)
        if lo is None:
            return hi
        if hi is None:
            return lo
        d_lo = abs(target_db - lo)
        d_hi = abs(hi - target_db)
        if abs(d_lo - d_hi) <= 1e-11:
            if self.tie_mode == "up":
                return hi
            if self.tie_mode == "nearest_even":
                t_lo = self.exact_tick(lo)
                return lo if (t_lo is not None and t_lo.numerator % 2 == 0) else hi
            return lo
        return lo if d_lo < d_hi else hi

    def neighbors(self, target_db: float, *, radius: int = 2) -> tuple[float, ...]:
        """Return sorted legal grid values near *target_db* within *radius* ticks."""
        if self.explicit_values is not None:
            vals = self._sorted_exp
            if not vals:
                return ()
            ranked = sorted(vals, key=lambda v: (abs(v - target_db), v))
            return tuple(sorted(set(ranked[: max(2, 2 * radius + 1)])))
        lo_t, hi_t = self._lo_tick, self._hi_tick
        if lo_t > hi_t:
            return ()
        center = round(target_db / self._step_f)
        a = max(lo_t, center - radius)
        b = min(hi_t, center + radius)
        sn, sd = self.step_num, self.step_den
        if a <= b:
            return tuple((t * sn) / sd for t in range(a, b + 1))
        return ((max(lo_t, min(hi_t, center)) * sn) / sd,)

    def exact_tick(self, value_db: float) -> Fraction | None:
        """Return exact rational dB representation if *value_db* lies on this grid."""
        if value_db < self.min_db - _GRID_EPS or value_db > self.max_db + _GRID_EPS:
            return None
        if self.explicit_values is not None:
            for v in self._sorted_exp:
                if abs(v - value_db) <= _GRID_EPS:
                    return Fraction(str(round(v, 9)))
            return None
        k = round(value_db / self._step_f)
        if abs((k * self.step_num) / self.step_den - value_db) <= _GRID_EPS:
            return k * self._step_frac
        return None


@dataclass(frozen=True, slots=True)
class PathIntervalReport:
    """Independent O(|V|+|E|) min/max realized path-delta propagation report with witnesses."""

    passed: bool
    max_spread_db: float
    node_in_intervals: Mapping[str, tuple[float, float]]
    node_out_intervals: Mapping[str, tuple[float, float]]
    node_spreads_db: Mapping[str, float]
    witness_paths: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]]
    violations: tuple[str, ...] = ()
    strict_violations: tuple[str, ...] = ()
    strict_group_status: Mapping[str, tuple[bool, float | None, float]] = field(default_factory=dict)


def _combine_predecessor_intervals(
    node: str,
    preds: Sequence[str],
    out_intervals: Mapping[str, tuple[float, float]],
    out_witnesses: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]],
    edge_deltas_db: Mapping[tuple[str, str], float],
) -> tuple[float, float, tuple[str, ...], tuple[str, ...]]:
    lo_val, hi_val = math.inf, -math.inf
    lo_path: tuple[str, ...] = ()
    hi_path: tuple[str, ...] = ()
    for u in sorted(preds):
        e_d = float(edge_deltas_db.get((u, node), 0.0))
        u_lo, u_hi = out_intervals[u]
        u_lo_p, u_hi_p = out_witnesses[u]
        cand_lo, cand_hi = u_lo + e_d, u_hi + e_d
        if cand_lo < lo_val - 1e-12 or (abs(cand_lo - lo_val) <= 1e-12 and (not lo_path or u_lo_p < lo_path)):
            lo_val, lo_path = cand_lo, u_lo_p
        if cand_hi > hi_val + 1e-12 or (abs(cand_hi - hi_val) <= 1e-12 and (not hi_path or u_hi_p < hi_path)):
            hi_val, hi_path = cand_hi, u_hi_p
    return lo_val, hi_val, lo_path, hi_path


@dataclass(frozen=True, slots=True)
class _StrictGroupEvalCtx:
    """Bundled graph state for strict phase-group exact-alignment evaluation."""

    topological_order: Sequence[str]
    preds_by_node: Mapping[str, Sequence[str]]
    out_iv: Mapping[str, tuple[float, float]]
    node_deltas_db: Mapping[str, float]
    edge_deltas_db: Mapping[tuple[str, str], float]
    exact_out: Mapping[str, set[Fraction]]
    exact_node_deltas: Mapping[str, Fraction] | None


def _propagate_member_to_tap(
    sctx: _StrictGroupEvalCtx,
    member: str,
    tap: str,
) -> tuple[bool, tuple[float, float], set[Fraction] | None]:
    """Propagate realized path deltas strictly from *member* to *tap*."""
    if member not in sctx.out_iv:
        return False, (0.0, 0.0), None
    if member == tap:
        ex_m = sctx.exact_out.get(member) if sctx.exact_node_deltas is not None else None
        return True, sctx.out_iv[member], set(ex_m) if ex_m else None
    sub_iv: dict[str, tuple[float, float]] = {member: sctx.out_iv[member]}
    sub_ex: dict[str, set[Fraction]] = {}
    if sctx.exact_node_deltas is not None and member in sctx.exact_out and sctx.exact_out[member]:
        sub_ex[member] = set(sctx.exact_out[member])
    started = False
    for v in sctx.topological_order:
        if v == member:
            started = True
            continue
        if not started:
            continue
        preds = [u for u in sctx.preds_by_node.get(v, ()) if u in sub_iv]
        if not preds:
            continue
        lo = min(sub_iv[u][0] + float(sctx.edge_deltas_db.get((u, v), 0.0)) for u in preds)
        hi = max(sub_iv[u][1] + float(sctx.edge_deltas_db.get((u, v), 0.0)) for u in preds)
        dv = float(sctx.node_deltas_db.get(v, 0.0))
        sub_iv[v] = (lo + dv, hi + dv)
        if sctx.exact_node_deltas is not None and v in sctx.exact_node_deltas and all(u in sub_ex for u in preds):
            edv = sctx.exact_node_deltas[v]
            sub_ex[v] = {x + edv for u in preds for x in sub_ex[u]}
        if v == tap:
            return True, sub_iv[v], sub_ex.get(v)
    return False, (0.0, 0.0), None


def _check_strict_group_at_tap(
    sctx: _StrictGroupEvalCtx,
    label: str,
    members: Sequence[str],
    tap: str,
) -> tuple[str | None, tuple[bool, float | None, float]]:
    missing = [m for m in members if m not in sctx.out_iv]
    if missing or tap not in sctx.out_iv:
        return f"strict group {label!r}: missing active route to tap {tap!r} ({missing or [tap]})", (False, None, 0.0)
    lo_all, hi_all = math.inf, -math.inf
    ex_union: set[Fraction] = set()
    ex_valid = sctx.exact_node_deltas is not None
    unrouted: list[str] = []
    for m in members:
        ok_r, m_iv, m_ex = _propagate_member_to_tap(sctx, m, tap)
        if not ok_r:
            unrouted.append(m)
            continue
        lo_all, hi_all = min(lo_all, m_iv[0]), max(hi_all, m_iv[1])
        if not m_ex:
            ex_valid = False
        else:
            ex_union.update(m_ex)
    if unrouted:
        return f"strict group {label!r}: member(s) {unrouted} do not route to tap {tap!r}", (False, None, 0.0)
    spread = max(0.0, hi_all - lo_all)
    if not ex_valid:
        return f"strict group {label!r}: exact host-grid alignment evidence unavailable at tap {tap!r}", (False, None, spread)
    if len(ex_union) > 1:
        return (
            f"strict group {label!r}: realized path changes at {tap!r} differ ({sorted(float(x) for x in ex_union)})",
            (False, None, spread),
        )
    return None, (True, float(next(iter(ex_union))), spread)


def _check_strict_groups(
    strict_groups: Sequence[tuple[str, Sequence[str]] | tuple[str, Sequence[str], str | None]],
    sctx: _StrictGroupEvalCtx,
) -> tuple[list[str], dict[str, tuple[bool, float | None, float]]]:
    viols: list[str] = []
    status: dict[str, tuple[bool, float | None, float]] = {}
    has_exact = sctx.exact_node_deltas is not None
    for entry in strict_groups:
        label = entry[0]
        members = entry[1]
        tap = entry[2] if len(entry) >= 3 else None
        if not members:
            continue
        if tap:
            err, st = _check_strict_group_at_tap(sctx, label, members, tap)
            if err:
                viols.append(err)
            status[label] = st
            continue
        missing = [m for m in members if m not in sctx.out_iv]
        if missing:
            viols.append(f"strict group {label!r}: missing active member(s) {missing}")
            status[label] = (False, None, 0.0)
            continue
        spread = max(0.0, max(sctx.out_iv[m][1] for m in members) - min(sctx.out_iv[m][0] for m in members))
        if not has_exact or any(m not in sctx.exact_out or len(sctx.exact_out[m]) != 1 for m in members):
            viols.append(f"strict group {label!r}: exact host-grid alignment evidence unavailable")
            status[label] = (False, None, spread)
            continue
        vals = {next(iter(sctx.exact_out[m])) for m in members}
        if len(vals) > 1:
            viols.append(f"strict group {label!r}: realized path changes differ ({sorted(float(x) for x in vals)})")
            status[label] = (False, None, spread)
        else:
            status[label] = (True, float(next(iter(vals))), spread)
    return viols, status


def _collect_spread_violations(
    prot_set: set[str],
    spreads: Mapping[str, float],
    in_wit: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]],
    out_iv: Mapping[str, tuple[float, float]],
    linked_output_groups: Sequence[Sequence[str]],
    spread_limit_db: float,
) -> tuple[float, list[str]]:
    violations: list[str] = []
    max_spread = 0.0
    for v in sorted(prot_set):
        sp = spreads.get(v, 0.0)
        max_spread = max(max_spread, sp)
        if sp > spread_limit_db + _GRID_EPS:
            w_lo, w_hi = in_wit[v]
            violations.append(
                f"{v}: realized spread {sp:.3f} dB exceeds {spread_limit_db:.2f} dB "
                f"(min={' -> '.join(w_lo)}, max={' -> '.join(w_hi)})"
            )
    for grp in linked_output_groups:
        valid = [v for v in grp if v in out_iv]
        if len(valid) >= 2:
            sp = max(0.0, max(out_iv[v][1] for v in valid) - min(out_iv[v][0] for v in valid))
            max_spread = max(max_spread, sp)
            if sp > spread_limit_db + _GRID_EPS:
                violations.append(f"linked outputs {valid}: spread {sp:.3f} dB exceeds {spread_limit_db:.2f} dB")
    return max_spread, violations


def validate_realized_path_intervals(
    topological_order: Sequence[str],
    preds_by_node: Mapping[str, Sequence[str]],
    *,
    leaves: Collection[str],
    node_deltas_db: Mapping[str, float],
    edge_deltas_db: Mapping[tuple[str, str], float] | None = None,
    protected_nodes: Collection[str] | None = None,
    linked_output_groups: Sequence[Sequence[str]] = (),
    strict_groups: Sequence[tuple[str, Sequence[str]] | tuple[str, Sequence[str], str | None]] = (),
    exact_node_deltas: Mapping[str, Fraction] | None = None,
    spread_limit_db: float = BALANCE_SPREAD_LIMIT_DB,
) -> PathIntervalReport:
    """Propagate exact min/max realized path deltas in O(|V|+|E|) and verify spread <= spread_limit_db."""
    leaf_set = set(leaves)
    e_deltas = edge_deltas_db or {}
    in_iv: dict[str, tuple[float, float]] = {}
    out_iv: dict[str, tuple[float, float]] = {}
    in_wit: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    out_wit: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    spreads: dict[str, float] = {}
    exact_out: dict[str, set[Fraction]] = {}

    for v in topological_order:
        preds = [u for u in preds_by_node.get(v, ()) if u in out_iv]
        if v in leaf_set or not preds:
            lo_in, hi_in = 0.0, 0.0
            w_lo: tuple[str, ...] = (v,)
            w_hi: tuple[str, ...] = (v,)
            ex_in: set[Fraction] = {Fraction(0)}
        else:
            lo_in, hi_in, w_lo, w_hi = _combine_predecessor_intervals(v, preds, out_iv, out_wit, e_deltas)
            ex_in = set()
            if exact_node_deltas is not None:
                for u in preds:
                    ex_in.update(exact_out.get(u, ()))
        in_iv[v] = (lo_in, hi_in)
        in_wit[v] = (w_lo, w_hi)
        spreads[v] = max(0.0, hi_in - lo_in)
        dv = float(node_deltas_db.get(v, 0.0))
        out_iv[v] = (lo_in + dv, hi_in + dv)
        out_wit[v] = (w_lo if v in leaf_set else (*w_lo, v), w_hi if v in leaf_set else (*w_hi, v))
        if exact_node_deltas is not None and v in exact_node_deltas:
            edv = exact_node_deltas[v]
            exact_out[v] = {x + edv for x in ex_in}

    prot_set = (
        set(protected_nodes)
        if protected_nodes is not None
        else {v for v in topological_order if len(preds_by_node.get(v, ())) >= 2}
    )
    max_spread, violations = _collect_spread_violations(
        prot_set, spreads, in_wit, out_iv, linked_output_groups, spread_limit_db,
    )
    strict_viols, strict_stat = _check_strict_groups(
        strict_groups,
        _StrictGroupEvalCtx(
            topological_order=topological_order,
            preds_by_node=preds_by_node,
            out_iv=out_iv,
            node_deltas_db=node_deltas_db,
            edge_deltas_db=e_deltas,
            exact_out=exact_out,
            exact_node_deltas=exact_node_deltas,
        ),
    )
    return PathIntervalReport(
        passed=(not violations and not strict_viols),
        max_spread_db=max_spread,
        node_in_intervals=in_iv,
        node_out_intervals=out_iv,
        node_spreads_db=spreads,
        witness_paths=in_wit,
        violations=tuple(violations),
        strict_violations=tuple(strict_viols),
        strict_group_status=strict_stat,
    )


@dataclass(frozen=True, slots=True)
class DiscreteNodeSpec:
    """Host-grid quantization specification for one node in a cut graph."""

    node_id: str
    in_cut: int | None
    out_cut: int
    mandatory_in_class: int | None
    mandatory_out_class: int
    reference_pre_gain_db: float
    reference_fader_db: float
    baseline_gain_db: float
    raw_fader_db: float
    ceiling_db: float
    pre_grid: HostControlGrid
    fader_grid: HostControlGrid
    preferred_fader_max_db: float
    relaxation_budget_db: float = 0.0
    scoring: bool = True
    weight: float = 1.0
    fixed_fader_db: float | None = None
    is_passthrough: bool = False
    output_delta_cap_db: float | None = None
    linked_group_id: str | None = None
    planned_relaxation_db: float | None = None


@dataclass(frozen=True, slots=True)
class NodeRoundingAccounting:
    """Realized host-grid controls and separate rounding/relaxation/ride-room accounting."""

    pre_gain_db: float
    fader_db: float
    relaxation_db: float
    quantization_attenuation_db: float
    ride_room_shortfall_db: float
    gain_rounding_error_db: float
    local_delta_db: float
    exact_local_delta: Fraction | None


@dataclass(frozen=True, slots=True)
class DiscreteSolveResult:
    """Result of priority discrete host-grid search and independent interval validation."""

    status: str  # "verified" | "infeasible" | "unresolved"
    stage_used: str
    optional_split_applied: bool
    cut_targets_db: Mapping[int, float]
    node_controls: Mapping[str, NodeRoundingAccounting]
    interval_report: PathIntervalReport | None
    total_ride_room_shortfall_db: float = 0.0
    max_balance_spread_db: float = 0.0
    conflict_detail: str = ""
    explored_states: int = 0


def _evaluate_pair_for_node(
    nd: DiscreteNodeSpec,
    g_act: float,
    f_act: float,
    p_in: float,
    *,
    allow_ride_room_excess: bool,
) -> NodeRoundingAccounting | None:
    if nd.fixed_fader_db is not None and abs(f_act - nd.fixed_fader_db) > _GRID_EPS:
        return None
    if not allow_ride_room_excess and f_act > nd.preferred_fader_max_db + _GRID_EPS:
        return None
    g_tick = nd.pre_grid.exact_tick(g_act)
    f_tick = nd.fader_grid.exact_tick(f_act)
    if g_tick is None or f_tick is None:
        return None

    g_neutral = nd.baseline_gain_db - p_in
    delta_above = g_act - g_neutral
    if delta_above > nd.relaxation_budget_db + _GRID_EPS:
        return None
    if nd.planned_relaxation_db is not None and nd.relaxation_budget_db > 0.0:
        r_plan = max(0.0, min(nd.relaxation_budget_db, nd.planned_relaxation_db))
        r_intent = r_plan if delta_above < r_plan - _GRID_EPS else max(0.0, min(nd.relaxation_budget_db, delta_above))
    else:
        r_intent = max(0.0, min(nd.relaxation_budget_db, delta_above))
    e_g = g_act - (g_neutral + r_intent)
    if r_intent + e_g > nd.relaxation_budget_db + _GRID_EPS:
        return None

    local_delta = (g_act - nd.reference_pre_gain_db) + (f_act - nd.reference_fader_db)
    ref_g = Fraction(str(round(nd.reference_pre_gain_db, 9)))
    ref_f = Fraction(str(round(nd.reference_fader_db, 9)))
    return NodeRoundingAccounting(
        pre_gain_db=g_act,
        fader_db=f_act,
        relaxation_db=r_intent,
        quantization_attenuation_db=max(0.0, -e_g),
        ride_room_shortfall_db=max(0.0, f_act - nd.preferred_fader_max_db),
        gain_rounding_error_db=e_g,
        local_delta_db=local_delta,
        exact_local_delta=(g_tick - ref_g) + (f_tick - ref_f),
    )


def _candidate_pre_gains(
    nd: DiscreteNodeSpec,
    p_in: float,
    target_delta: float,
    max_relax: float,
) -> list[float]:
    g_ideal = nd.baseline_gain_db - p_in
    candidates = set(nd.pre_grid.neighbors(g_ideal, radius=3))
    fl = nd.pre_grid.floor_value(g_ideal)
    if fl is not None:
        candidates.add(fl)
    if g_ideal > nd.pre_grid.max_db + _GRID_EPS:
        candidates.update(nd.pre_grid.neighbors(nd.pre_grid.max_db, radius=2))
    # Project fader-grid ticks back onto pre_grid using clamped g_proj so coarse faders align cleanly when saturated.
    g_proj = min(nd.pre_grid.max_db, max(nd.pre_grid.min_db, g_ideal))
    f_ideal = nd.reference_fader_db + target_delta - (g_proj - nd.reference_pre_gain_db)
    f_cands = set(nd.fader_grid.neighbors(f_ideal, radius=4))
    for fn in (nd.fader_grid.floor_value, nd.fader_grid.ceil_value):
        fv = fn(f_ideal)
        if fv is not None:
            f_cands.add(fv)
    for f_cand in f_cands:
        g_from_f = nd.reference_pre_gain_db + target_delta - (f_cand - nd.reference_fader_db)
        for gn in (nd.pre_grid.nearest_value, nd.pre_grid.floor_value):
            gv = gn(g_from_f)
            if gv is not None:
                candidates.add(gv)
    if max_relax > 0.0:
        candidates.update(nd.pre_grid.neighbors(g_ideal + max_relax, radius=2))
        for f_cap in (nd.preferred_fader_max_db, nd.ceiling_db):
            g_need = nd.reference_pre_gain_db + target_delta - (f_cap - nd.reference_fader_db)
            if g_ideal - _GRID_EPS <= g_need <= g_ideal + max_relax + _GRID_EPS:
                candidates.update(nd.pre_grid.neighbors(g_need, radius=3))
    return sorted(candidates)


def _node_exact_realization_for_delta(
    nd: DiscreteNodeSpec,
    p_in: float,
    target_delta: float,
    *,
    allow_ride_room_excess: bool,
    max_relax_override: float | None = None,
) -> NodeRoundingAccounting | None:
    if nd.is_passthrough:
        if abs(target_delta) > _GRID_EPS:
            return None
        return NodeRoundingAccounting(
            nd.reference_pre_gain_db, nd.reference_fader_db, 0.0, 0.0, 0.0, 0.0, 0.0, Fraction(0),
        )

    eff_max_relax = nd.relaxation_budget_db if max_relax_override is None else min(nd.relaxation_budget_db, max_relax_override)
    g_ideal = nd.baseline_gain_db - p_in
    best: tuple[tuple[float, float, float, float], NodeRoundingAccounting] | None = None
    for g_act in _candidate_pre_gains(nd, p_in, target_delta, eff_max_relax):
        f_req = nd.reference_fader_db + target_delta - (g_act - nd.reference_pre_gain_db)
        f_near = nd.fader_grid.nearest_value(f_req)
        if f_near is None or abs(f_near - f_req) > _GRID_EPS:
            continue
        acc = _evaluate_pair_for_node(nd, g_act, f_near, p_in, allow_ride_room_excess=allow_ride_room_excess)
        if acc is None or acc.relaxation_db > eff_max_relax + _GRID_EPS:
            continue
        score = (
            round(acc.ride_room_shortfall_db, 9),
            round(acc.relaxation_db, 9),
            round(acc.quantization_attenuation_db, 9),
            abs(g_act - g_ideal),
        )
        if best is None or score < best[0]:
            best = (score, acc)
    return best[1] if best is not None else None


def _linked_group_exact_realization(
    group_nodes: Sequence[DiscreteNodeSpec],
    p_in_by_node: Mapping[str, float],
    phi_out_by_node: Mapping[str, float],
    *,
    allow_ride_room_excess: bool,
) -> dict[str, NodeRoundingAccounting] | None:
    """Solve linked members jointly with shared min budget and identical pre-gain delta."""
    grp_budget = min(nd.relaxation_budget_db for nd in group_nodes)
    per_member: list[tuple[DiscreteNodeSpec, dict[float, NodeRoundingAccounting]]] = []
    for nd in group_nodes:
        p_in = p_in_by_node[nd.node_id]
        target_delta = phi_out_by_node[nd.node_id] - p_in
        g_ideal = nd.baseline_gain_db - p_in
        by_dg: dict[float, NodeRoundingAccounting] = {}
        for g_act in _candidate_pre_gains(nd, p_in, target_delta, grp_budget):
            f_req = nd.reference_fader_db + target_delta - (g_act - nd.reference_pre_gain_db)
            f_near = nd.fader_grid.nearest_value(f_req)
            if f_near is None or abs(f_near - f_req) > _GRID_EPS:
                continue
            acc = _evaluate_pair_for_node(nd, g_act, f_near, p_in, allow_ride_room_excess=allow_ride_room_excess)
            if acc is None or acc.relaxation_db > grp_budget + _GRID_EPS:
                continue
            dg = round(g_act - g_ideal, 6)
            if dg not in by_dg:
                by_dg[dg] = acc
        if not by_dg:
            return None
        per_member.append((nd, by_dg))

    common_dgs = set(per_member[0][1].keys())
    for _nd, m_map in per_member[1:]:
        common_dgs &= m_map.keys()
    if not common_dgs:
        return None
    best: tuple[tuple[float, float, float, float], dict[str, NodeRoundingAccounting]] | None = None
    for dg in sorted(common_dgs):
        accs = {nd.node_id: m_map[dg] for nd, m_map in per_member}
        score = (
            round(sum(a.ride_room_shortfall_db for a in accs.values()), 9),
            round(max(a.relaxation_db for a in accs.values()), 9),
            round(sum(a.quantization_attenuation_db for a in accs.values()), 9),
            abs(dg),
        )
        if best is None or score < best[0]:
            best = (score, accs)
    return best[1] if best is not None else None


def _candidate_cut_targets(
    cut_nodes: Sequence[DiscreteNodeSpec],
    continuous_val: float,
    upstream_pots: Mapping[int, float],
    *,
    anchor_val: float | None,
    output_cap: float | None,
) -> tuple[tuple[float, ...], bool]:
    if anchor_val is not None:
        max_fdr_step = max(
            (float(nd.fader_grid.step_fraction) for nd in cut_nodes if not nd.is_passthrough),
            default=0.1,
        )
        anchor_band = max_fdr_step + _GRID_EPS
        cands_a: set[float] = {round(anchor_val, 6)}
        for step_off in (-1, 0, 1):
            cands_a.add(round(round(anchor_val / max_fdr_step) * max_fdr_step + step_off * max_fdr_step, 6))
            cands_a.add(round(anchor_val + step_off * max_fdr_step, 6))
        for nd in cut_nodes:
            p_in = 0.0 if nd.in_cut is None else upstream_pots.get(nd.in_cut, 0.0)
            for g_v in nd.pre_grid.neighbors(nd.baseline_gain_db - p_in, radius=1):
                f_center = nd.reference_fader_db + (anchor_val - p_in) - (g_v - nd.reference_pre_gain_db)
                for f_v in nd.fader_grid.neighbors(f_center, radius=2):
                    val = round(p_in + (g_v - nd.reference_pre_gain_db) + (f_v - nd.reference_fader_db), 6)
                    if abs(val - anchor_val) <= anchor_band:
                        cands_a.add(val)
        filt_a = [
            v for v in sorted(cands_a, key=lambda x: (abs(x - anchor_val), x))
            if abs(v - anchor_val) <= anchor_band and (output_cap is None or v <= output_cap + _GRID_EPS)
        ]
        return tuple(filt_a[:12]), (len(filt_a) > 12)
    center = min(continuous_val, output_cap) if output_cap is not None else continuous_val
    realizable: set[float] = set()
    for nd in cut_nodes:
        p_in = 0.0 if nd.in_cut is None else upstream_pots.get(nd.in_cut, 0.0)
        for g_v in nd.pre_grid.neighbors(nd.baseline_gain_db - p_in, radius=2):
            f_center = nd.reference_fader_db + (center - p_in) - (g_v - nd.reference_pre_gain_db)
            for f_v in nd.fader_grid.neighbors(f_center, radius=4):
                realizable.add(round(p_in + (g_v - nd.reference_pre_gain_db) + (f_v - nd.reference_fader_db), 6))
    min_step = min(
        (
            min(float(nd.fader_grid.step_fraction), float(nd.pre_grid.step_fraction))
            for nd in cut_nodes
            if not nd.is_passthrough
        ),
        default=0.1,
    )
    probe_step = max(0.1, min_step)
    synthetic: set[float] = {round(continuous_val, 6)}
    for step_off in range(-4, 5):
        synthetic.add(round(round(center / probe_step) * probe_step + step_off * probe_step, 6))
        synthetic.add(round(center + step_off * probe_step, 6))
    real_filt = [
        v for v in sorted(realizable, key=lambda x: (abs(x - center), x))
        if output_cap is None or v <= output_cap + _GRID_EPS
    ]
    syn_filt = [
        v for v in sorted(synthetic - realizable, key=lambda x: (abs(x - center), x))
        if output_cap is None or v <= output_cap + _GRID_EPS
    ]
    picked = real_filt[:16]
    if len(picked) < 20:
        picked.extend(syn_filt[: 20 - len(picked)])
    picked.sort(key=lambda x: (abs(x - center), x))
    return tuple(picked), (len(real_filt) > 16)


def _rekey_nodes_mandatory(nodes: Sequence[DiscreteNodeSpec]) -> list[DiscreteNodeSpec]:
    return [
        DiscreteNodeSpec(
            node_id=nd.node_id,
            in_cut=nd.mandatory_in_class,
            out_cut=nd.mandatory_out_class,
            mandatory_in_class=nd.mandatory_in_class,
            mandatory_out_class=nd.mandatory_out_class,
            reference_pre_gain_db=nd.reference_pre_gain_db,
            reference_fader_db=nd.reference_fader_db,
            baseline_gain_db=nd.baseline_gain_db,
            raw_fader_db=nd.raw_fader_db,
            ceiling_db=nd.ceiling_db,
            pre_grid=nd.pre_grid,
            fader_grid=nd.fader_grid,
            preferred_fader_max_db=nd.preferred_fader_max_db,
            relaxation_budget_db=nd.relaxation_budget_db,
            scoring=nd.scoring,
            weight=nd.weight,
            fixed_fader_db=nd.fixed_fader_db,
            is_passthrough=nd.is_passthrough,
            output_delta_cap_db=nd.output_delta_cap_db,
            linked_group_id=nd.linked_group_id,
            planned_relaxation_db=nd.planned_relaxation_db,
        )
        for nd in nodes
    ]


@dataclass
class _DiscreteSearchCtx:
    nodes: Sequence[DiscreteNodeSpec]
    topological_order: tuple[str, ...]
    preds_by_node: Mapping[str, list[str]]
    leaves: frozenset[str]
    continuous_potentials: Mapping[int, float]
    cut_anchors: Mapping[int, float]
    output_caps_by_cut: Mapping[int, float]
    linked_output_groups: Sequence[Sequence[str]]
    strict_groups: Sequence[tuple[str, Sequence[str]] | tuple[str, Sequence[str], str | None]]
    spread_limit_db: float
    max_states: int
    explored: int = 0
    truncated: bool = False


def _validate_and_score_assignment(
    ctx: _DiscreteSearchCtx,
    chosen: Mapping[str, NodeRoundingAccounting],
    cut_targets: Mapping[int, float],
    *,
    stage: str,
    optional_split_applied: bool,
    extra_linked_groups: Sequence[Sequence[str]] = (),
) -> tuple[tuple[float, float, float, float, float, float], DiscreteSolveResult] | None:
    deltas = {nid: acc.local_delta_db for nid, acc in chosen.items()}
    exact_d: dict[str, Fraction] = {nid: Fraction(0) for nid in ctx.topological_order if nid not in chosen}
    all_exact = True
    for nid, acc in chosen.items():
        if acc.exact_local_delta is None:
            all_exact = False
        else:
            exact_d[nid] = acc.exact_local_delta
    all_linked = tuple(ctx.linked_output_groups) + tuple(extra_linked_groups)
    rep = validate_realized_path_intervals(
        ctx.topological_order,
        ctx.preds_by_node,
        leaves=ctx.leaves,
        node_deltas_db=deltas,
        linked_output_groups=all_linked,
        strict_groups=ctx.strict_groups,
        exact_node_deltas=exact_d if all_exact else None,
        spread_limit_db=ctx.spread_limit_db,
    )
    if not rep.passed:
        return None
    node_map = {nd.node_id: nd for nd in ctx.nodes}
    shortfall = sum(node_map[nid].weight * acc.ride_room_shortfall_db for nid, acc in chosen.items())
    loss = sum(
        node_map[nid].weight
        * huber_loss(
            node_map[nid].raw_fader_db + cut_targets.get(node_map[nid].out_cut, 0.0),
            node_map[nid].ceiling_db,
        )
        for nid in chosen if node_map[nid].scoring
    )
    anchor_dev = sum(abs(cut_targets[c] - a) for c, a in ctx.cut_anchors.items() if c in cut_targets)
    relax_tot = sum(acc.relaxation_db for acc in chosen.values())
    qatt_tot = sum(acc.quantization_attenuation_db for acc in chosen.values())
    key = (
        round(anchor_dev, 9),
        round(shortfall, 9),
        round(rep.max_spread_db, 9),
        round(loss, 9),
        round(relax_tot, 9),
        round(qatt_tot, 9),
    )
    return key, DiscreteSolveResult(
        status="verified",
        stage_used=stage,
        optional_split_applied=optional_split_applied,
        cut_targets_db=dict(cut_targets),
        node_controls=dict(chosen),
        interval_report=rep,
        total_ride_room_shortfall_db=shortfall,
        max_balance_spread_db=rep.max_spread_db,
        explored_states=ctx.explored,
    )


def _realize_cut_nodes_exact(
    cut_nodes: Sequence[DiscreteNodeSpec],
    phi_c: float,
    chosen_phi: Mapping[int, float],
    continuous_potentials: Mapping[int, float],
    *,
    allow_ride_room_excess: bool,
) -> dict[str, NodeRoundingAccounting] | None:
    local_map: dict[str, NodeRoundingAccounting] = {}
    linked_buckets: dict[str, list[DiscreteNodeSpec]] = {}
    singles: list[DiscreteNodeSpec] = []
    for nd in cut_nodes:
        phi_out = chosen_phi.get(nd.out_cut, phi_c)
        if nd.output_delta_cap_db is not None and phi_out > nd.output_delta_cap_db + _GRID_EPS:
            return None
        if nd.linked_group_id:
            linked_buckets.setdefault(nd.linked_group_id, []).append(nd)
        else:
            singles.append(nd)
    for nd in singles:
        phi_out = chosen_phi.get(nd.out_cut, phi_c)
        p_in = 0.0 if nd.in_cut is None else chosen_phi.get(nd.in_cut, continuous_potentials.get(nd.in_cut, 0.0))
        acc = _node_exact_realization_for_delta(
            nd, p_in, phi_out - p_in, allow_ride_room_excess=allow_ride_room_excess,
        )
        if acc is None:
            return None
        local_map[nd.node_id] = acc
    for _gid, grp in sorted(linked_buckets.items()):
        p_map = {
            nd.node_id: (0.0 if nd.in_cut is None else chosen_phi.get(nd.in_cut, continuous_potentials.get(nd.in_cut, 0.0)))
            for nd in grp
        }
        phi_out_map = {nd.node_id: chosen_phi.get(nd.out_cut, phi_c) for nd in grp}
        if len(grp) == 1:
            nd = grp[0]
            acc = _node_exact_realization_for_delta(
                nd, p_map[nd.node_id], phi_out_map[nd.node_id] - p_map[nd.node_id], allow_ride_room_excess=allow_ride_room_excess,
            )
            if acc is None:
                return None
            local_map[nd.node_id] = acc
        else:
            res = _linked_group_exact_realization(grp, p_map, phi_out_map, allow_ride_room_excess=allow_ride_room_excess)
            if res is None:
                return None
            local_map.update(res)
    return local_map


def _is_partial_cut_pruned(
    best_key: tuple[float, float, float, float, float, float] | None,
    p_anc: float,
    p_sf: float,
    p_loss: float,
) -> bool:
    if best_key is None:
        return False
    b_anc, b_sf, b_spr, b_loss, _, _ = best_key
    if p_anc > b_anc + 1e-7:
        return True
    anc_ge = b_anc == 0.0 or p_anc >= b_anc + 1e-9
    if anc_ge and p_sf > b_sf + 1e-7:
        return True
    sf_ge = b_sf == 0.0 or p_sf >= b_sf + 1e-9
    return anc_ge and sf_ge and b_spr <= 1e-9 and p_loss > b_loss + 1e-7


def _realize_cut_with_shortfall(
    cut_nodes: Sequence[DiscreteNodeSpec],
    phi_c: float,
    chosen_phi: Mapping[int, float],
    continuous_potentials: Mapping[int, float],
    *,
    allow_ride_room_excess: bool,
) -> tuple[dict[str, NodeRoundingAccounting], float] | None:
    local_map = _realize_cut_nodes_exact(
        cut_nodes, phi_c, chosen_phi, continuous_potentials,
        allow_ride_room_excess=allow_ride_room_excess,
    )
    if local_map is None:
        return None
    d_sf = sum(nd.weight * local_map[nd.node_id].ride_room_shortfall_db for nd in cut_nodes)
    return local_map, d_sf


@dataclass(frozen=True, slots=True)
class _ExactStagePlan:
    cut_ids: tuple[int, ...]
    cand_nodes_by_stage: tuple[tuple[DiscreteNodeSpec, ...], ...]
    cand_up_cuts_by_stage: tuple[tuple[int, ...], ...]
    ready_nodes_by_stage: tuple[tuple[DiscreteNodeSpec, ...], ...]
    ready_dep_cuts_by_stage: tuple[tuple[int, ...], ...]
    scoring_by_cut: Mapping[int, tuple[DiscreteNodeSpec, ...]]


def _build_exact_stage_plan(nodes: Sequence[DiscreteNodeSpec]) -> _ExactStagePlan:
    """Schedule every node once BOTH its in_cut and out_cut are assigned (handles return-to-earlier-cut buses)."""
    nodes_by_cut: dict[int, list[DiscreteNodeSpec]] = {}
    for nd in nodes:
        nodes_by_cut.setdefault(nd.out_cut, []).append(nd)
    cut_ids = tuple(sorted(nodes_by_cut.keys()))
    cut_pos = {c: idx for idx, c in enumerate(cut_ids)}
    raw_pos: dict[str, int] = {}
    grp_pos: dict[str, int] = {}
    for nd in nodes:
        pos = cut_pos[nd.out_cut]
        if nd.in_cut is not None and nd.in_cut in cut_pos:
            pos = max(pos, cut_pos[nd.in_cut])
        raw_pos[nd.node_id] = pos
        if nd.linked_group_id:
            gid = nd.linked_group_id
            grp_pos[gid] = max(grp_pos.get(gid, 0), pos)
    ready_lists: list[list[DiscreteNodeSpec]] = [[] for _ in cut_ids]
    for nd in nodes:
        stage_i = grp_pos[nd.linked_group_id] if nd.linked_group_id else raw_pos[nd.node_id]
        ready_lists[stage_i].append(nd)
    cand_nodes: list[tuple[DiscreteNodeSpec, ...]] = []
    cand_up: list[tuple[int, ...]] = []
    ready_dep: list[tuple[int, ...]] = []
    for idx, c in enumerate(cut_ids):
        direct = tuple(
            nd for nd in nodes_by_cut[c]
            if nd.in_cut is None or nd.in_cut not in cut_pos or cut_pos[nd.in_cut] < idx
        )
        cn = direct if direct else tuple(nodes_by_cut[c])
        cand_nodes.append(cn)
        cand_up.append(tuple(sorted({nd.in_cut for nd in cn if nd.in_cut is not None})))
        rdeps = {nd.out_cut for nd in ready_lists[idx]} | {nd.in_cut for nd in ready_lists[idx] if nd.in_cut is not None}
        ready_dep.append(tuple(sorted(rdeps)))
    return _ExactStagePlan(
        cut_ids=cut_ids,
        cand_nodes_by_stage=tuple(cand_nodes),
        cand_up_cuts_by_stage=tuple(cand_up),
        ready_nodes_by_stage=tuple(tuple(r) for r in ready_lists),
        ready_dep_cuts_by_stage=tuple(ready_dep),
        scoring_by_cut={c: tuple(nd for nd in nodes_by_cut[c] if nd.scoring) for c in cut_ids},
    )


def _try_exact_common_potentials(
    ctx: _DiscreteSearchCtx,
    *,
    allow_ride_room_excess: bool,
    optional_split_applied: bool,
) -> DiscreteSolveResult | None:
    plan = _build_exact_stage_plan(ctx.nodes)
    cut_ids = plan.cut_ids
    stage = "exact_common_excess" if allow_ride_room_excess else "exact_common_preferred"
    best: tuple[tuple[float, float, float, float, float, float], DiscreteSolveResult] | None = None
    chosen_phi: dict[int, float] = {}
    chosen_acc: dict[str, NodeRoundingAccounting] = {}
    cands_memo: dict[tuple[int, tuple[float, ...]], tuple[tuple[float, ...], bool]] = {}
    real_memo: dict[tuple[int, tuple[float, ...]], tuple[dict[str, NodeRoundingAccounting], float] | None] = {}
    loss_memo: dict[tuple[int, float], float] = {}

    def _dfs(c_idx: int, p_anc: float, p_sf: float, p_loss: float) -> None:
        nonlocal best
        if ctx.explored >= ctx.max_states:
            ctx.truncated = True
            return
        ctx.explored += 1
        if c_idx == len(cut_ids):
            scored = _validate_and_score_assignment(
                ctx, chosen_acc, chosen_phi, stage=stage, optional_split_applied=optional_split_applied,
            )
            if scored is not None and (best is None or scored[0] < best[0]):
                best = scored
            return
        c = cut_ids[c_idx]
        up_key = tuple(chosen_phi.get(ic, ctx.continuous_potentials.get(ic, 0.0)) for ic in plan.cand_up_cuts_by_stage[c_idx])
        cached_cands = cands_memo.get((c_idx, up_key))
        if cached_cands is None:
            cached_cands = _candidate_cut_targets(
                plan.cand_nodes_by_stage[c_idx], ctx.continuous_potentials.get(c, 0.0),
                {**ctx.continuous_potentials, **chosen_phi},
                anchor_val=ctx.cut_anchors.get(c), output_cap=ctx.output_caps_by_cut.get(c),
            )
            cands_memo[(c_idx, up_key)] = cached_cands
        cands, was_trunc = cached_cands
        if was_trunc:
            ctx.truncated = True
        anc_c = ctx.cut_anchors.get(c)
        ready_nodes = plan.ready_nodes_by_stage[c_idx]
        dep_cuts = plan.ready_dep_cuts_by_stage[c_idx]
        for phi_c in cands:
            n_anc = p_anc + (abs(phi_c - anc_c) if anc_c is not None else 0.0)
            d_loss = loss_memo.get((c, phi_c))
            if d_loss is None:
                d_loss = sum(nd.weight * huber_loss(nd.raw_fader_db + phi_c, nd.ceiling_db) for nd in plan.scoring_by_cut[c])
                loss_memo[(c, phi_c)] = d_loss
            n_loss = p_loss + d_loss
            if _is_partial_cut_pruned(best[0] if best is not None else None, n_anc, p_sf, n_loss):
                continue
            chosen_phi[c] = phi_c
            rkey = (c_idx, tuple(chosen_phi.get(k, ctx.continuous_potentials.get(k, 0.0)) for k in dep_cuts))
            if rkey not in real_memo:
                real_memo[rkey] = _realize_cut_with_shortfall(
                    ready_nodes, phi_c, chosen_phi, ctx.continuous_potentials,
                    allow_ride_room_excess=allow_ride_room_excess,
                )
            real_entry = real_memo[rkey]
            if real_entry is not None:
                local_map, d_sf = real_entry
                n_sf = p_sf + d_sf
                if not _is_partial_cut_pruned(best[0] if best is not None else None, n_anc, n_sf, n_loss):
                    chosen_acc.update(local_map)
                    _dfs(c_idx + 1, n_anc, n_sf, n_loss)
                    for nid in local_map:
                        chosen_acc.pop(nid, None)
            chosen_phi.pop(c, None)

    _dfs(0, 0.0, 0.0, 0.0)
    return best[1] if best is not None else None


def _node_constrained_candidates(
    nd: DiscreteNodeSpec,
    p_in: float,
    y_target: float,
    *,
    allow_ride_room_excess: bool,
    max_relax_override: float | None = None,
    required_delta_g: float | None = None,
    output_cap: float | None = None,
) -> tuple[list[NodeRoundingAccounting], bool]:
    if nd.is_passthrough:
        return [
            NodeRoundingAccounting(
                nd.reference_pre_gain_db, nd.reference_fader_db, 0.0, 0.0, 0.0, 0.0, 0.0, Fraction(0),
            )
        ], False
    eff_max_relax = nd.relaxation_budget_db if max_relax_override is None else min(nd.relaxation_budget_db, max_relax_override)
    g_ideal = nd.baseline_gain_db - p_in
    eff_y = min(y_target, output_cap) if output_cap is not None else y_target
    if required_delta_g is not None:
        raw_g = g_ideal + required_delta_g
        snapped_g = nd.pre_grid.nearest_value(raw_g)
        g_cands = [snapped_g] if (snapped_g is not None and abs(snapped_g - raw_g) <= 1e-4) else []
    else:
        g_cands = _candidate_pre_gains(nd, p_in, eff_y - p_in, eff_max_relax)
    max_err = max(0.35, float(nd.fader_grid.step_fraction), float(nd.pre_grid.step_fraction)) + _GRID_EPS
    best_by_bucket: dict[
        tuple[float, float],
        tuple[tuple[float, float, float, float, float], NodeRoundingAccounting],
    ] = {}
    for g_act in g_cands:
        f_ideal = nd.reference_fader_db + (eff_y - p_in) - (g_act - nd.reference_pre_gain_db)
        for f_act in nd.fader_grid.neighbors(f_ideal, radius=3):
            acc = _evaluate_pair_for_node(nd, g_act, f_act, p_in, allow_ride_room_excess=allow_ride_room_excess)
            if acc is None or acc.relaxation_db > eff_max_relax + _GRID_EPS:
                continue
            hi_out = p_in + acc.local_delta_db
            if nd.output_delta_cap_db is not None and hi_out > nd.output_delta_cap_db + _GRID_EPS:
                continue
            if output_cap is not None and hi_out > output_cap + _GRID_EPS:
                continue
            err = abs(hi_out - eff_y)
            if err <= max_err:
                bkey = (round(acc.local_delta_db, 6), round(g_act - g_ideal, 6) if nd.linked_group_id else 0.0)
                key = (
                    round(err, 9),
                    round(acc.ride_room_shortfall_db, 9),
                    round(acc.relaxation_db, 9),
                    round(acc.quantization_attenuation_db, 9),
                    round(abs(g_act - g_ideal), 9),
                )
                prev = best_by_bucket.get(bkey)
                if prev is None or key < prev[0]:
                    best_by_bucket[bkey] = (key, acc)
    ranked = sorted(best_by_bucket.values(), key=lambda item: item[0])
    return [acc for _, acc in ranked[:8]], (len(ranked) > 8)


def _realized_potentials_from_intervals(
    base_potentials: Mapping[int, float],
    cut_groups_map: Mapping[int, list[str]],
    out_iv: Mapping[str, tuple[float, float]],
) -> dict[int, float]:
    realized = dict(base_potentials)
    for c_id, nids in cut_groups_map.items():
        mids = [0.5 * (out_iv[n][0] + out_iv[n][1]) for n in nids if n in out_iv]
        if mids:
            realized[c_id] = round(sum(mids) / len(mids), 4)
    return realized


def _group_metadata(nodes: Sequence[DiscreteNodeSpec]) -> tuple[dict[int, list[str]], dict[str, float]]:
    cut_groups: dict[int, list[str]] = {}
    grp_budget: dict[str, float] = {}
    for nd in nodes:
        cut_groups.setdefault(nd.out_cut, []).append(nd.node_id)
        if nd.linked_group_id:
            gid = nd.linked_group_id
            grp_budget[gid] = min(grp_budget.get(gid, math.inf), nd.relaxation_budget_db)
    return cut_groups, grp_budget


def _violates_early_spread(
    nid: str,
    iv: tuple[float, float],
    out_iv: Mapping[str, tuple[float, float]],
    peer_sets: Mapping[str, tuple[str, ...]],
    spread_limit_db: float,
) -> bool:
    for peer in peer_sets.get(nid, ()):
        piv = out_iv.get(peer)
        if piv is not None and (max(iv[1], piv[1]) - min(iv[0], piv[0])) > spread_limit_db + _GRID_EPS:
            return True
    return False


def _build_spread_peer_map(
    preds_by_node: Mapping[str, list[str]],
    cut_groups_map: Mapping[int, list[str]],
) -> dict[str, tuple[str, ...]]:
    peers: dict[str, set[str]] = {}
    for plist in preds_by_node.values():
        if len(plist) >= 2:
            for u in plist:
                peers.setdefault(u, set()).update(v for v in plist if v != u)
    for clist in cut_groups_map.values():
        if len(clist) >= 2:
            for u in clist:
                peers.setdefault(u, set()).update(v for v in clist if v != u)
    return {k: tuple(sorted(v)) for k, v in peers.items()}


def _compute_constrained_leaf_bounds(
    ctx: _DiscreteSearchCtx,
    *,
    allow_ride_room_excess: bool,
) -> tuple[bool, dict[int, float]]:
    """Compute provable per-node physical bounds; return ``(infeasible, min_leaf_y_max_by_cut)``."""
    min_leaf_y_max: dict[int, float] = {}
    for nd in ctx.nodes:
        if nd.is_passthrough:
            continue
        f_hi = nd.fader_grid.max_db if allow_ride_room_excess else min(nd.fader_grid.max_db, nd.preferred_fader_max_db)
        if nd.fixed_fader_db is not None:
            f_hi = min(f_hi, nd.fixed_fader_db)
        y_max_phys = (nd.baseline_gain_db + nd.relaxation_budget_db - nd.reference_pre_gain_db) + (f_hi - nd.reference_fader_db)
        if nd.in_cut is None:
            g_hi_tick = nd.pre_grid.floor_value(nd.baseline_gain_db + nd.relaxation_budget_db)
            if g_hi_tick is None:
                return True, {}
            y_max_phys = min(y_max_phys, (g_hi_tick - nd.reference_pre_gain_db) + (f_hi - nd.reference_fader_db))
            prev = min_leaf_y_max.get(nd.out_cut)
            min_leaf_y_max[nd.out_cut] = y_max_phys if prev is None else min(prev, y_max_phys)
        max_err = max(0.35, float(nd.fader_grid.step_fraction), float(nd.pre_grid.step_fraction)) + _GRID_EPS
        if nd.out_cut in ctx.cut_anchors:
            y_tgt = ctx.cut_anchors[nd.out_cut]
            cap_c = ctx.output_caps_by_cut.get(nd.out_cut)
            eff_y = min(y_tgt, cap_c) if cap_c is not None else y_tgt
            if eff_y - max_err > y_max_phys + _GRID_EPS:
                return True, {}
        if nd.in_cut is None and nd.out_cut in ctx.output_caps_by_cut:
            cap = ctx.output_caps_by_cut[nd.out_cut]
            f_lo = nd.fixed_fader_db if nd.fixed_fader_db is not None else nd.fader_grid.min_db
            min_delta = (nd.pre_grid.min_db - nd.reference_pre_gain_db) + (f_lo - nd.reference_fader_db)
            if min_delta > cap + _GRID_EPS:
                return True, {}
    return False, min_leaf_y_max


def _try_constrained_rounding(
    ctx: _DiscreteSearchCtx,
    *,
    allow_ride_room_excess: bool,
    optional_split_applied: bool,
) -> DiscreteSolveResult | None:
    is_infeas, min_leaf_y_max = _compute_constrained_leaf_bounds(ctx, allow_ride_room_excess=allow_ride_room_excess)
    if is_infeas:
        return None
    node_map = {nd.node_id: nd for nd in ctx.nodes}
    order = ctx.topological_order
    cut_groups_map, grp_min_budget = _group_metadata(ctx.nodes)
    intact_groups = tuple(tuple(v) for v in cut_groups_map.values() if len(v) >= 2)
    peer_map = _build_spread_peer_map(ctx.preds_by_node, cut_groups_map)
    stage = "constrained_rounding_excess" if allow_ride_room_excess else "constrained_rounding_preferred"
    chosen: dict[str, NodeRoundingAccounting] = {}
    out_iv: dict[str, tuple[float, float]] = {}
    chosen_grp_dg: dict[str, tuple[float, int]] = {}
    best: tuple[tuple[float, float, float, float, float, float], DiscreteSolveResult] | None = None

    def _dfs(idx: int) -> None:
        nonlocal best
        if ctx.explored >= ctx.max_states:
            ctx.truncated = True
            return
        ctx.explored += 1
        if idx == len(order):
            realized_pots = _realized_potentials_from_intervals(ctx.continuous_potentials, cut_groups_map, out_iv)
            scored = _validate_and_score_assignment(
                ctx, chosen, realized_pots, stage=stage, optional_split_applied=optional_split_applied, extra_linked_groups=intact_groups,
            )
            if scored is not None and (best is None or scored[0] < best[0]):
                best = scored
            return
        nid = order[idx]
        preds = [u for u in ctx.preds_by_node.get(nid, ()) if u in out_iv]
        lo_in = 0.0 if (nid in ctx.leaves or not preds) else min(out_iv[u][0] for u in preds)
        hi_in = 0.0 if (nid in ctx.leaves or not preds) else max(out_iv[u][1] for u in preds)
        if hi_in - lo_in > ctx.spread_limit_db + _GRID_EPS:
            return
        if nid not in node_map:
            if nid in ctx.leaves or preds:
                if _violates_early_spread(nid, (lo_in, hi_in), out_iv, peer_map, ctx.spread_limit_db):
                    return
                out_iv[nid] = (lo_in, hi_in)
            _dfs(idx + 1)
            out_iv.pop(nid, None)
            return
        nd = node_map[nid]
        y_tgt = ctx.cut_anchors.get(nd.out_cut, ctx.continuous_potentials.get(nd.out_cut, 0.0))
        gid = nd.linked_group_id
        req_dg = chosen_grp_dg[gid][0] if (gid and gid in chosen_grp_dg) else None
        cands, was_trunc = _node_constrained_candidates(
            nd, hi_in, y_tgt, allow_ride_room_excess=allow_ride_room_excess,
            max_relax_override=(grp_min_budget[gid] if gid else None), required_delta_g=req_dg,
            output_cap=ctx.output_caps_by_cut.get(nd.out_cut),
        )
        if was_trunc:
            ctx.truncated = True
        cut_hi_lim = min_leaf_y_max.get(nd.out_cut)
        for acc in cands:
            cand_iv = (lo_in + acc.local_delta_db, hi_in + acc.local_delta_db)
            if cut_hi_lim is not None and cand_iv[1] > cut_hi_lim + ctx.spread_limit_db + _GRID_EPS:
                continue
            if _violates_early_spread(nid, cand_iv, out_iv, peer_map, ctx.spread_limit_db):
                continue
            chosen[nid], out_iv[nid] = acc, cand_iv
            if gid:
                prev = chosen_grp_dg.get(gid)
                chosen_grp_dg[gid] = (prev[0], prev[1] + 1) if prev else (acc.pre_gain_db - (nd.baseline_gain_db - hi_in), 1)
            _dfs(idx + 1)
            if gid:
                prev_dg, cnt = chosen_grp_dg[gid]
                chosen_grp_dg.pop(gid, None) if cnt <= 1 else chosen_grp_dg.__setitem__(gid, (prev_dg, cnt - 1))
            chosen.pop(nid, None)
            out_iv.pop(nid, None)

    _dfs(0)
    return best[1] if best is not None else None


def _run_discrete_stages(
    ctx: _DiscreteSearchCtx,
    *,
    optional_split_applied: bool,
) -> DiscreteSolveResult | None:
    for allow_excess in (False, True):
        exact_res = _try_exact_common_potentials(
            ctx, allow_ride_room_excess=allow_excess, optional_split_applied=optional_split_applied,
        )
        if exact_res is not None:
            return exact_res
    for allow_excess in (False, True):
        approx_res = _try_constrained_rounding(
            ctx, allow_ride_room_excess=allow_excess, optional_split_applied=optional_split_applied,
        )
        if approx_res is not None:
            return approx_res
    return None


def _build_mandatory_search_ctx(
    ctx: _DiscreteSearchCtx,
    *,
    mandatory_cut_anchors: Mapping[int, float] | None = None,
    mandatory_output_caps: Mapping[int, float] | None = None,
) -> _DiscreteSearchCtx:
    mand_nodes = _rekey_nodes_mandatory(ctx.nodes)
    mand_pots = {nd.mandatory_out_class: ctx.continuous_potentials.get(nd.out_cut, 0.0) for nd in ctx.nodes}
    mand_anchors = (
        dict(mandatory_cut_anchors)
        if mandatory_cut_anchors is not None
        else {
            nd.mandatory_out_class: ctx.cut_anchors[nd.out_cut]
            for nd in ctx.nodes if nd.out_cut in ctx.cut_anchors
        }
    )
    mand_caps = (
        dict(mandatory_output_caps)
        if mandatory_output_caps is not None
        else {
            nd.mandatory_out_class: ctx.output_caps_by_cut[nd.out_cut]
            for nd in ctx.nodes if nd.out_cut in ctx.output_caps_by_cut
        }
    )
    return _DiscreteSearchCtx(
        nodes=mand_nodes,
        topological_order=ctx.topological_order,
        preds_by_node=ctx.preds_by_node,
        leaves=ctx.leaves,
        continuous_potentials=mand_pots,
        cut_anchors=mand_anchors,
        output_caps_by_cut=mand_caps,
        linked_output_groups=ctx.linked_output_groups,
        strict_groups=ctx.strict_groups,
        spread_limit_db=ctx.spread_limit_db,
        max_states=ctx.max_states,
    )


def _build_preds_and_linked(
    nodes: Sequence[DiscreteNodeSpec],
    edges: Sequence[tuple[str, str]],
    topological_order: Sequence[str],
    linked_output_groups: Sequence[Sequence[str]],
) -> tuple[dict[str, list[str]], tuple[tuple[str, ...], ...]]:
    topo_set = set(topological_order)
    preds: dict[str, list[str]] = {nid: [] for nid in topological_order}
    for u, v in edges:
        if u in topo_set and v in topo_set:
            preds.setdefault(v, []).append(u)
    for k in preds:
        preds[k].sort()
    lg_map: dict[str, list[str]] = {}
    for nd in nodes:
        if nd.linked_group_id:
            lg_map.setdefault(nd.linked_group_id, []).append(nd.node_id)
    merged_linked = tuple(tuple(g) for g in linked_output_groups) + tuple(
        tuple(sorted(v)) for v in lg_map.values() if len(v) >= 2
    )
    return preds, merged_linked


def _discrete_failure_result(
    *,
    exhausted: bool,
    optional_split_applied: bool,
    total_exp: int,
) -> DiscreteSolveResult:
    return DiscreteSolveResult(
        status="unresolved" if exhausted else "infeasible",
        stage_used="exhausted" if exhausted else "infeasible",
        optional_split_applied=optional_split_applied,
        cut_targets_db={},
        node_controls={},
        interval_report=None,
        conflict_detail=(
            f"Discrete host-grid search unresolved after exploring {total_exp} state(s)"
            if exhausted
            else "No legal host-grid combination satisfies hard caps and balance limits"
        ),
        explored_states=total_exp,
    )


def solve_discrete_host_grid(
    nodes: Sequence[DiscreteNodeSpec],
    edges: Sequence[tuple[str, str]],
    *,
    leaves: Collection[str],
    topological_order: Sequence[str],
    continuous_potentials: Mapping[int, float],
    cut_anchors: Mapping[int, float] | None = None,
    output_caps_by_cut: Mapping[int, float] | None = None,
    mandatory_cut_anchors: Mapping[int, float] | None = None,
    mandatory_output_caps: Mapping[int, float] | None = None,
    already_mandatory_split: bool = False,
    allow_optional_split: bool = True,
    linked_output_groups: Sequence[Sequence[str]] = (),
    strict_groups: Sequence[tuple[str, Sequence[str]] | tuple[str, Sequence[str], str | None]] = (),
    spread_limit_db: float = BALANCE_SPREAD_LIMIT_DB,
    max_states: int = 4000,
) -> DiscreteSolveResult:
    """Solve host-grid controls in priority order, splitting optional depth groups only when needed."""
    preds, merged_linked = _build_preds_and_linked(nodes, edges, topological_order, linked_output_groups)
    init_nodes = _rekey_nodes_mandatory(nodes) if already_mandatory_split else list(nodes)
    init_anchors = (mandatory_cut_anchors if already_mandatory_split else cut_anchors) or {}
    init_caps = (mandatory_output_caps if already_mandatory_split else output_caps_by_cut) or {}
    ctx = _DiscreteSearchCtx(
        nodes=init_nodes,
        topological_order=tuple(topological_order),
        preds_by_node=preds,
        leaves=frozenset(leaves),
        continuous_potentials=dict(continuous_potentials),
        cut_anchors=dict(init_anchors),
        output_caps_by_cut=dict(init_caps),
        linked_output_groups=merged_linked,
        strict_groups=strict_groups,
        spread_limit_db=spread_limit_db,
        max_states=max_states,
    )
    res = _run_discrete_stages(ctx, optional_split_applied=already_mandatory_split)
    if res is not None:
        return res

    has_optional_merge = (
        not already_mandatory_split
        and allow_optional_split
        and any(nd.out_cut != nd.mandatory_out_class for nd in nodes)
    )
    total_exp = ctx.explored
    exhausted = ctx.explored >= max_states or ctx.truncated
    if has_optional_merge:
        ctx_m = _build_mandatory_search_ctx(
            ctx, mandatory_cut_anchors=mandatory_cut_anchors, mandatory_output_caps=mandatory_output_caps,
        )
        res_m = _run_discrete_stages(ctx_m, optional_split_applied=True)
        if res_m is not None:
            return res_m
        exhausted = exhausted or ctx_m.explored >= max_states or ctx_m.truncated
        total_exp += ctx_m.explored

    return _discrete_failure_result(
        exhausted=exhausted,
        optional_split_applied=(already_mandatory_split or has_optional_merge),
        total_exp=total_exp,
    )
