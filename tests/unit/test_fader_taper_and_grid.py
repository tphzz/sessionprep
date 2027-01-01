"""Executable mathematical fixtures and property tests for pure-Python fader placement, DAG cuts, and host grids."""

from __future__ import annotations

from fractions import Fraction
import math
import random

import pytest

from sessionpreplib.fader_grid import (
    DiscreteNodeSpec,
    HostControlGrid,
    solve_discrete_host_grid,
    validate_realized_path_intervals,
)
from sessionpreplib.fader_taper import (
    HEADROOM_MODE_AUTO_BALANCED,
    HEADROOM_MODE_AUTO_EXTRA_ROOM,
    HEADROOM_MODE_AUTO_MAX_RES,
    HEADROOM_MODE_CUSTOM,
    CoupledNodeSpec,
    ScoringUnit,
    compute_relaxation_budget,
    decompose_dag_cuts,
    huber_derivative,
    node_relaxation_interval,
    resolve_daw_headroom_band,
    solve_continuous_gain_plan,
    solve_cut_taper_potential,
    solve_huber_root_exact,
)


def _evenly_spaced(lo: float, hi: float, count: int) -> list[float]:
    if count <= 1:
        return [lo]
    step = (hi - lo) / (count - 1)
    return [lo + i * step for i in range(count)]


def _bisect_huber_root(units: list[ScoringUnit], tol: float = 1e-13) -> float:
    lo = min(-u.raw_fader_db for u in units) - 200.0
    hi = max(-u.raw_fader_db for u in units) + 200.0
    while sum(u.weight * huber_derivative(u.raw_fader_db + lo, u.ceiling_db) for u in units) > 0.0:
        lo -= 200.0
    while sum(u.weight * huber_derivative(u.raw_fader_db + hi, u.ceiling_db) for u in units) < 0.0:
        hi += 200.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        g = sum(u.weight * huber_derivative(u.raw_fader_db + mid, u.ceiling_db) for u in units)
        if g < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


def test_ride_room_profiles_quantization_margins_and_validation() -> None:
    """Verify Balanced/Extra Room/Max Res/Custom profiles across 0..48 dB ceilings and quantization allowances."""
    expected_balanced = [
        (0.0, 0.0, 0.0, 0.0),
        (6.0, 2.4, 3.6, 4.0),
        (10.0, 4.0, 6.0, 7.5),
        (12.0, 4.8, 7.2, 8.8),
        (24.0, 6.0, 18.0, 10.0),
        (48.0, 6.0, 42.0, 10.0),
    ]
    for ceil, exp_b, exp_he, exp_u in expected_balanced:
        band = resolve_daw_headroom_band(ceil, mode=HEADROOM_MODE_AUTO_BALANCED)
        assert band.enabled is True
        assert band.normal_target_db == pytest.approx(exp_b, abs=1e-9)
        assert band.effective_reserve_db == pytest.approx(exp_he, abs=1e-9)
        assert band.outlier_target_db == pytest.approx(exp_u, abs=1e-9)
        assert band.normal_planning_db == pytest.approx(exp_b, abs=1e-9)
        assert band.outlier_planning_db == pytest.approx(exp_u, abs=1e-9)

    extra = resolve_daw_headroom_band(6.0, mode=HEADROOM_MODE_AUTO_EXTRA_ROOM)
    max_res = resolve_daw_headroom_band(6.0, mode=HEADROOM_MODE_AUTO_MAX_RES)
    assert extra.normal_target_db == pytest.approx(1.8, abs=1e-9)
    assert max_res.normal_target_db == pytest.approx(3.0, abs=1e-9)

    # Custom zero disables repositioning; custom reserve > ceiling permits negative target; negative reserve rejected
    off = resolve_daw_headroom_band(6.0, mode=HEADROOM_MODE_CUSTOM, custom_headroom_db=0.0)
    assert off.enabled is False
    neg_target = resolve_daw_headroom_band(6.0, mode=HEADROOM_MODE_CUSTOM, custom_headroom_db=8.0)
    assert neg_target.enabled is True and neg_target.normal_target_db == pytest.approx(-2.0, abs=1e-9)
    with pytest.raises(ValueError):
        resolve_daw_headroom_band(6.0, mode=HEADROOM_MODE_CUSTOM, custom_headroom_db=-1.0)

    # Quantization allowance q=1.0 on +6 dB vs tight ceiling where U_r < B_q discloses reduced allowance
    q_band = resolve_daw_headroom_band(6.0, quant_margin_db=1.0)
    assert q_band.normal_planning_db == pytest.approx(2.4, abs=1e-9)
    assert q_band.outlier_preference_db == pytest.approx(4.0, abs=1e-9)
    assert q_band.outlier_planning_db == pytest.approx(4.0, abs=1e-9)
    tight_q = resolve_daw_headroom_band(0.8, mode=HEADROOM_MODE_AUTO_MAX_RES, quant_margin_db=1.0)
    assert tight_q.reduced_allowance_disclosed is True


def test_huber_placement_fixtures_and_manual_exclusion_counterexample() -> None:
    """Reproduce exact 3-decimal placement fixtures across +6/+10/+12 dB and low-unit exclusion behavior."""
    cases = [
        (_evenly_spaced(-12.0, -6.0, 12), {6.0: 8.400, 10.0: 8.851, 12.0: 9.000}),
        (_evenly_spaced(-2.0, 2.0, 11) + [-20.0], {6.0: 0.066, 10.0: 0.481, 12.0: 0.643}),
        (_evenly_spaced(-2.0, 2.0, 11) + [-120.0], {6.0: 0.400, 10.0: 1.117, 12.0: 1.365}),
        (_evenly_spaced(-1.0, 1.0, 11), {6.0: -0.188, 10.0: -0.050, 12.0: 0.000}),
    ]
    for raw_faders, expected_by_ceil in cases:
        for ceil, exp_shift in expected_by_ceil.items():
            band = resolve_daw_headroom_band(ceil, mode=HEADROOM_MODE_AUTO_BALANCED)
            units = [ScoringUnit(f"u{i:02d}", f, ceil) for i, f in enumerate(raw_faders)]
            hi = min(band.normal_target_db - f for f in raw_faders)
            sol = solve_cut_taper_potential(units, upper_bound=hi)
            assert sol.feasible is True
            assert sol.unconstrained_residual < 1e-12
            assert sol.potential_db == pytest.approx(exp_shift, abs=0.001)

    # 11-unit bank alone at +6 dB centers at -0.375; adding -20 dB moves optimum by ~+0.441 to +0.066
    base11 = [ScoringUnit(f"b{i:02d}", f, 6.0) for i, f in enumerate(_evenly_spaced(-2.0, 2.0, 11))]
    k_base11 = solve_huber_root_exact(base11)
    assert k_base11 == pytest.approx(-0.375, abs=0.001)

    # Counterexample at +12 dB: [-4, 0, 2] -> +2/3 dB; forcing lowest unit (-4) out -> -1.0 dB
    full3 = [ScoringUnit(f"t{i}", f, 12.0) for i, f in enumerate((-4.0, 0.0, 2.0))]
    drop_low = [ScoringUnit(f"t{i}", f, 12.0) for i, f in enumerate((0.0, 2.0))]
    assert solve_huber_root_exact(full3) == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert solve_huber_root_exact(drop_low) == pytest.approx(-1.0, abs=1e-12)

    # Reversed bounds must return feasible=False without clamping across reversed bounds
    infeas = solve_cut_taper_potential(full3, lower_bound=2.0, upper_bound=-1.0)
    assert infeas.feasible is False


def test_numerical_corpus_36000_solves_residual_bisection_monotonicity_and_permutation() -> None:
    """Verify 2,000 seeded banks x 6 ceilings x 3 modes = 36,000 solves for residual, bisection, and monotonicity."""
    rng = random.Random(20261226)
    ceilings = (0.0, 6.0, 10.0, 12.0, 24.0, 48.0)
    max_res = 0.0
    max_bisect_err = 0.0
    total_solves = 0

    for bank_idx in range(2000):
        n = rng.randint(1, 60)
        raw_sorted = sorted(rng.uniform(-20.0, 8.0) for _ in range(n))
        k_p100 = n
        k_p95 = math.floor(0.95 * n) if n >= 8 else n
        k_p90 = math.floor(0.90 * n) if n >= 5 else n
        mode_slices = (raw_sorted[:k_p100], raw_sorted[:k_p95], raw_sorted[:k_p90])

        prev_by_mode = [-math.inf, -math.inf, -math.inf]
        for ceil in ceilings:
            roots_m: list[float] = []
            for m_idx, sl in enumerate(mode_slices):
                units = [ScoringUnit(f"u{i:03d}", f, ceil) for i, f in enumerate(sl)]
                sol = solve_cut_taper_potential(units)
                total_solves += 1
                max_res = max(max_res, sol.unconstrained_residual)
                assert sol.unconstrained_residual < 1e-12
                if bank_idx < 80:
                    ref = _bisect_huber_root(units)
                    max_bisect_err = max(max_bisect_err, abs(sol.unconstrained_root_db - ref))
                roots_m.append(sol.unconstrained_root_db)
                assert sol.unconstrained_root_db >= prev_by_mode[m_idx] - 1e-11
                prev_by_mode[m_idx] = sol.unconstrained_root_db
            assert roots_m[0] <= roots_m[1] + 1e-11 <= roots_m[2] + 2e-11

        if bank_idx < 25:
            orig = [ScoringUnit(f"id_{i:03d}", f, 6.0) for i, f in enumerate(raw_sorted)]
            shuf = list(orig)
            rng.shuffle(shuf)
            assert abs(solve_huber_root_exact(orig) - solve_huber_root_exact(shuf)) < 1e-13

    # Separate extreme-tail corpus across [-140, +30] dB
    for _ in range(120):
        n = rng.randint(1, 24)
        ext_vals = [rng.uniform(-140.0, 30.0) for _ in range(n)]
        for ceil in (0.0, 6.0, 12.0, 48.0):
            units = [ScoringUnit(f"e{i:02d}", f, ceil) for i, f in enumerate(ext_vals)]
            sol = solve_cut_taper_potential(units)
            assert sol.unconstrained_residual < 1e-12
            ref = _bisect_huber_root(units)
            assert abs(sol.unconstrained_root_db - ref) < 1e-10

    assert total_solves == 36000
    assert max_res < 1e-12
    assert max_bisect_err < 1e-10


def test_relaxation_budgets_preference_scaling_and_coupled_trim_and_floor_constraints() -> None:
    """Verify mixed-bus budgets, configurable target_peak/target_rms, trim coupling table, and floor infeasibility."""
    # Mixed bus policy table at P=+1.05, Q=+1.05, R=-18.23, b=-7.05 (defaults T_P=-6, T_R=-18)
    for policy, exp_budget in (("unrestricted", 4.0), ("protected", 1.5), ("strict", 0.0)):
        got = compute_relaxation_budget(
            baseline_gain_db=-7.05,
            post_peak_db=-6.00,
            post_rms_db=-25.28,
            post_true_peak_db=-6.00,
            target_peak_db=-6.0,
            target_rms_db=-18.0,
            max_gain_db=24.0,
            policy=policy,
        )
        assert got == pytest.approx(exp_budget, abs=1e-9)

    # Preference-driven T_P / T_R: conservative (-12 / -24) scales caps; hot T_P=-1.0 clamps A_v=0 cleanly
    cons = compute_relaxation_budget(
        baseline_gain_db=-8.0, post_peak_db=-12.0, post_rms_db=-24.0, post_true_peak_db=-12.0,
        target_peak_db=-12.0, target_rms_db=-24.0, max_gain_db=24.0, policy="unrestricted",
    )
    assert cons == pytest.approx(3.0, abs=1e-9)  # limited by RMS cap -24+3=-21 (room=3) vs peak cap -12+4=-8 (room=4)
    hot = compute_relaxation_budget(
        baseline_gain_db=-3.0, post_peak_db=-1.0, post_rms_db=-14.0, post_true_peak_db=-1.0,
        target_peak_db=-1.0, target_rms_db=-14.0, max_gain_db=24.0, policy="unrestricted",
    )
    assert hot == 0.0

    # Unverified TP fails closed by default; sample-only fallback caps at min(P_c, -5.5, T_P + 0.5)
    assert compute_relaxation_budget(
        baseline_gain_db=-6.0, post_peak_db=-6.0, post_rms_db=-20.0, post_true_peak_db=None,
        target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0,
    ) == 0.0
    assert compute_relaxation_budget(
        baseline_gain_db=-6.0, post_peak_db=-6.0, post_rms_db=-20.0, post_true_peak_db=None,
        target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, allow_unverified_sample_fallback=True,
    ) == pytest.approx(0.5, abs=1e-9)

    # Coupled trim table: b=-6, F=6, x=0, g_l=-4, f_h=4, A=3
    nd_trim = CoupledNodeSpec(
        node_id="bus", in_cut=None, out_cut=0, baseline_gain_db=-6.0, raw_fader_db=6.0, ceiling_db=6.0,
        pre_gain_min_db=-4.0, pre_gain_max_db=24.0, fader_min_db=-60.0, fader_max_db=6.0,
        preferred_fader_max_db=4.0, relaxation_budget_db=3.0,
    )
    for y_out, exp_r, exp_g, exp_f in ((-3.0, 2.0, -4.0, 1.0), (0.0, 2.0, -4.0, 4.0), (1.0, 3.0, -3.0, 4.0)):
        r_lo, r_hi = node_relaxation_interval(nd_trim, 0.0, y_out, use_preferred_fader_cap=True)
        assert r_lo == pytest.approx(exp_r, abs=1e-9) and r_lo <= r_hi
        res = solve_continuous_gain_plan([nd_trim], cut_anchors={0: y_out})
        assert res.status in ("optimal_fast", "optimal_coupled")
        assert res.node_relaxation_db["bus"] == pytest.approx(exp_r, abs=1e-6)
        assert res.node_pre_gain_db["bus"] == pytest.approx(exp_g, abs=1e-6)
        assert res.node_fader_db["bus"] == pytest.approx(exp_f, abs=1e-6)
    r_lo_bad, r_hi_bad = node_relaxation_interval(nd_trim, 0.0, 2.0, use_preferred_fader_cap=True)
    assert r_lo_bad > r_hi_bad

    # Raw faders [-60, +20] with -60 floor: physically infeasible at +6 dB, feasible via ride-room excess at +24 dB
    for ceil, exp_status in ((6.0, "infeasible"), (24.0, "optimal_coupled")):
        band = resolve_daw_headroom_band(ceil)
        pair = [
            CoupledNodeSpec("lo", None, 0, 60.0, -60.0, ceil, -144.0, 144.0, -60.0, ceil, band.normal_target_db),
            CoupledNodeSpec("hi", None, 0, -20.0, 20.0, ceil, -144.0, 144.0, -60.0, ceil, band.normal_target_db),
        ]
        res = solve_continuous_gain_plan(pair)
        assert res.status == exp_status
        if exp_status == "optimal_coupled":
            assert res.total_ride_room_excess_db > 0.0
            assert res.node_fader_db["lo"] >= -60.0 - 1e-6
            assert res.node_fader_db["hi"] <= 24.0 + 1e-6


def test_dag_cut_decomposition_asymmetric_templates_and_2000_seeded_dags() -> None:
    """Verify exact mandatory summing equality, locked passthroughs, and cut assignments across 2,000 seeded DAGs."""
    # Asymmetric Fab Crave pattern (cBAS vs ALLDRM into ALLRYT) + return-to-Cut-0 bypass (Track C -> MIX)
    nodes = ["A", "C", "F", "B", "MIX", "OUT"]
    edges = [("A", "F"), ("F", "B"), ("B", "MIX"), ("C", "MIX"), ("MIX", "OUT")]
    dec = decompose_dag_cuts(nodes, edges, leaves=["A", "C"], sinks=["OUT"], terminal_nodes=["MIX"])
    assert dec.preferred_cut_by_node["A"] == 0
    assert dec.preferred_cut_by_node["C"] == 0
    assert dec.preferred_cut_by_node["B"] == 0  # B meets C at MIX -> returns to Cut 0
    assert dec.preferred_cut_by_node["F"] == 1

    # ALLDRM asymmetric drum bus must share cut with cBAS (in_cut == out_cut -> Net 0.0 dB lock)
    fc_nodes = ["Bass", "Kick", "Snare", "EB", "KIK", "SNR", "cBAS", "cKIK", "cSNR", "ALLDRM", "ALLRYT", "MIX"]
    fc_edges = [
        ("Bass", "EB"), ("EB", "cBAS"), ("cBAS", "ALLRYT"),
        ("Kick", "KIK"), ("KIK", "cKIK"), ("cKIK", "ALLDRM"),
        ("Snare", "SNR"), ("SNR", "cSNR"), ("cSNR", "ALLDRM"),
        ("ALLDRM", "ALLRYT"), ("ALLRYT", "MIX"),
    ]
    fc_dec = decompose_dag_cuts(fc_nodes, fc_edges, leaves=["Bass", "Kick", "Snare"], terminal_nodes=["MIX"])
    assert fc_dec.preferred_cut_by_node["ALLDRM"] == fc_dec.preferred_cut_by_node["cBAS"]
    assert fc_dec.in_cut_by_node["ALLDRM"] == fc_dec.preferred_cut_by_node["ALLDRM"]

    # Cycle detection
    with pytest.raises(ValueError, match="cycle"):
        decompose_dag_cuts(["X", "Y"], [("X", "Y"), ("Y", "X")], leaves=[])

    # 2,000 seeded random DAGs: verify summing equality, locked passthroughs, and 0.0 dB spread
    rng = random.Random(20261227)
    for idx in range(2000):
        n_leaves = rng.randint(2, 6)
        n_buses = rng.randint(2, 10)
        leaf_names = [f"L{i}" for i in range(n_leaves)]
        bus_names = [f"B{i}" for i in range(n_buses)]
        all_nodes = leaf_names + bus_names + ["OUT"]
        edge_set: set[tuple[str, str]] = set()
        for lf in leaf_names:
            target = rng.choice(bus_names[: min(3, n_buses)] + ["OUT"])
            edge_set.add((lf, target))
        for i, b in enumerate(bus_names):
            downstream = bus_names[i + 1:] + ["OUT"]
            edge_set.add((b, rng.choice(downstream)))
            if len(downstream) > 1 and rng.random() < 0.2:
                edge_set.add((b, rng.choice(downstream)))
        locked = [b for b in bus_names if rng.random() < 0.15]
        d = decompose_dag_cuts(all_nodes, sorted(edge_set), leaves=leaf_names, sinks=["OUT"], locked_passthrough_nodes=locked)

        # Verify every summing junction's predecessors share identical mandatory class and preferred cut
        preds_map: dict[str, list[str]] = {n: [] for n in all_nodes}
        for u, v in edge_set:
            preds_map[v].append(u)
        for _v, ps in preds_map.items():
            if len(ps) >= 2:
                assert len({d.mandatory_class_by_node[u] for u in ps}) == 1
                assert len({d.preferred_cut_by_node[u] for u in ps}) == 1
        for lb in locked:
            if preds_map[lb]:
                assert d.mandatory_class_by_node[lb] == d.mandatory_class_by_node[preds_map[lb][0]]
                assert d.preferred_cut_by_node[lb] == d.preferred_cut_by_node[preds_map[lb][0]]
        if idx < 100:
            cut_pots = {c: rng.uniform(-6.0, 3.0) for c in set(d.preferred_cut_by_node.values())}
            deltas = {
                n: cut_pots[d.preferred_cut_by_node[n]] - (0.0 if d.in_cut_by_node[n] is None else cut_pots[d.in_cut_by_node[n]])
                for n in all_nodes
            }
            rep = validate_realized_path_intervals(d.topological_order, preds_map, leaves=leaf_names, node_deltas_db=deltas)
            assert rep.passed and rep.max_spread_db < 1e-12


def test_quantization_mean_carry_stress_integral_region_gain_optional_split_and_strict_groups() -> None:
    """Verify Test 20 (2/4/8/16-stage spread detection), Test 21 (integral region gain), and Test 22 (optional split)."""
    # Test 20: Chain of 2, 4, 8, 16 sums exposing flawed mean-based carry drift
    for stages, exp_spread, exp_pass in ((2, 0.049, True), (4, 0.098, True), (8, 0.196, False), (16, 0.392, False)):
        leaves = ["L0", "L1"] + [f"L{s}" for s in range(2, stages + 1)]
        sums = [f"S{s}" for s in range(1, stages + 1)]
        order = leaves + sums
        preds: dict[str, list[str]] = {lf: [] for lf in leaves}
        preds["S1"] = ["L0", "L1"]
        for s in range(2, stages + 1):
            preds[f"S{s}"] = [f"S{s - 1}", f"L{s}"]
        deltas = {lf: 0.0 for lf in leaves}
        deltas["S1"] = 0.049  # -(ref trim -0.049) rounded to 0
        for s in range(2, stages + 1):
            deltas[f"S{s}"] = 0.0245  # -(ref trim -0.0245) rounded to 0
        rep = validate_realized_path_intervals(order, preds, leaves=leaves, node_deltas_db=deltas)
        assert rep.max_spread_db == pytest.approx(exp_spread, abs=1e-6)
        assert rep.passed is exp_pass
        if not exp_pass:
            assert rep.violations and "S" in rep.violations[0]

    # Test 21: Integral region gain (-3.64 peak, -6 cap, +2.4 pref, +6 ceil, fixed 0 dB path change)
    nd_rg = DiscreteNodeSpec(
        node_id="Track1", in_cut=None, out_cut=0, mandatory_in_class=None, mandatory_out_class=0,
        reference_pre_gain_db=0.0, reference_fader_db=0.0, baseline_gain_db=-2.36, raw_fader_db=2.36,
        ceiling_db=6.0,
        pre_grid=HostControlGrid(-30.0, 30.0, 1, 1),  # 1 dB integer Region Gain
        fader_grid=HostControlGrid(-96.0, 6.0, 1, 10),  # 0.1 dB fader
        preferred_fader_max_db=2.4, relaxation_budget_db=0.0,
    )
    res_rg = solve_discrete_host_grid(
        [nd_rg], [], leaves=["Track1"], topological_order=["Track1"],
        continuous_potentials={0: 0.0}, cut_anchors={0: 0.0},
    )
    assert res_rg.status == "verified"
    acc = res_rg.node_controls["Track1"]
    assert acc.pre_gain_db == pytest.approx(-3.0, abs=1e-9)
    assert acc.fader_db == pytest.approx(3.0, abs=1e-9)
    assert acc.relaxation_db == pytest.approx(0.0, abs=1e-9)
    assert acc.quantization_attenuation_db == pytest.approx(0.64, abs=1e-6)
    assert acc.ride_room_shortfall_db == pytest.approx(0.60, abs=1e-6)
    assert res_rg.max_balance_spread_db == pytest.approx(0.0, abs=1e-9)

    # Test 22: Optional grouping ({0.0, 0.4} vs {0.2, 0.6}) splits for independent outputs, fails when summed
    g_zero = HostControlGrid(0.0, 0.0, explicit_values=(0.0,))
    b1_ind = DiscreteNodeSpec(
        "B1", None, 1, None, 1, 0.0, 0.0, 0.0, 0.0, 6.0, g_zero,
        HostControlGrid(0.0, 0.6, explicit_values=(0.0, 0.4)), 2.4,
    )
    b2_ind = DiscreteNodeSpec(
        "B2", None, 1, None, 2, 0.0, 0.0, 0.0, 0.0, 6.0, g_zero,
        HostControlGrid(0.0, 0.6, explicit_values=(0.2, 0.6)), 2.4,
    )
    res_split = solve_discrete_host_grid(
        [b1_ind, b2_ind], [], leaves=["B1", "B2"], topological_order=["B1", "B2"], continuous_potentials={1: 0.3},
    )
    assert res_split.status == "verified" and res_split.optional_split_applied is True

    # Repeat with both entering common sum M (mandatory equality survives -> must fail 0.10 dB check)
    b2_sum = DiscreteNodeSpec(
        "B2", None, 1, None, 1, 0.0, 0.0, 0.0, 0.0, 6.0, g_zero,
        HostControlGrid(0.0, 0.6, explicit_values=(0.2, 0.6)), 2.4,
    )
    m_node = DiscreteNodeSpec(
        "M", 1, 2, 1, 2, 0.0, 0.0, 0.0, 0.0, 6.0, g_zero, g_zero, 2.4, is_passthrough=True,
    )
    res_fail = solve_discrete_host_grid(
        [b1_ind, b2_sum, m_node], [("B1", "M"), ("B2", "M")],
        leaves=["B1", "B2"], topological_order=["B1", "B2", "M"], continuous_potentials={1: 0.3, 2: 0.3},
    )
    assert res_fail.status == "infeasible"

    # Strict alignment check fails on 0.10 dB difference even when standard spread passes
    strict_rep = validate_realized_path_intervals(
        ["L1", "L2", "M"], {"L1": [], "L2": [], "M": ["L1", "L2"]},
        leaves=["L1", "L2"], node_deltas_db={"L1": 0.0, "L2": -0.1, "M": 0.0},
        strict_groups=[("StereoPair", ["L1", "L2"])],
        exact_node_deltas={"L1": Fraction(0), "L2": Fraction(-1, 10), "M": Fraction(0)},
    )
    assert not strict_rep.passed and strict_rep.strict_violations


def test_dag_potential_prediction_matches_float64_linear_sample_propagation() -> None:
    """Acceptance Test 19: direct float64 linear sample propagation matches cut-potential prediction <= 1e-10."""
    import numpy as np

    rng = random.Random(20261228)
    np_rng = np.random.default_rng(20261228)
    n_samples = 256
    for _ in range(40):
        n_leaves = rng.randint(2, 5)
        n_buses = rng.randint(2, 6)
        leaves = [f"L{i}" for i in range(n_leaves)]
        buses = [f"B{i}" for i in range(n_buses)]
        all_nodes = leaves + buses + ["OUT"]
        edge_set: set[tuple[str, str]] = set()
        for lf in leaves:
            edge_set.add((lf, rng.choice(buses[: min(2, n_buses)] + ["OUT"])))
        for i, b in enumerate(buses):
            ds = buses[i + 1 :] + ["OUT"]
            edge_set.add((b, rng.choice(ds)))
            if len(ds) > 1 and rng.random() < 0.25:
                edge_set.add((b, rng.choice(ds)))
        dec = decompose_dag_cuts(all_nodes, sorted(edge_set), leaves=leaves, sinks=["OUT"])
        preds: dict[str, list[str]] = {n: [] for n in all_nodes}
        for u, v in edge_set:
            preds[v].append(u)
        cut_pots = {c: rng.uniform(-6.0, 4.0) for c in set(dec.preferred_cut_by_node.values())}
        deltas = {
            n: cut_pots[dec.preferred_cut_by_node[n]]
            - (0.0 if dec.in_cut_by_node[n] is None else cut_pots[dec.in_cut_by_node[n]])
            for n in all_nodes
        }
        leaf_sigs = {lf: 0.3 * np_rng.standard_normal((n_samples, 2)) for lf in leaves}
        ref_sigs: dict[str, np.ndarray] = {}
        act_sigs: dict[str, np.ndarray] = {}
        for nd in dec.topological_order:
            if nd in leaf_sigs:
                ref_in = leaf_sigs[nd]
                act_in = leaf_sigs[nd]
            else:
                ref_in = sum((ref_sigs[p] for p in preds[nd]), np.zeros((n_samples, 2), dtype=np.float64))
                act_in = sum((act_sigs[p] for p in preds[nd]), np.zeros((n_samples, 2), dtype=np.float64))
            ref_sigs[nd] = ref_in
            act_sigs[nd] = act_in * (10.0 ** (deltas[nd] / 20.0))
        out_pot = cut_pots[dec.preferred_cut_by_node["OUT"]]
        pred_out = ref_sigs["OUT"] * (10.0 ** (out_pot / 20.0))
        peak_ref = float(np.max(np.abs(pred_out)))
        max_abs_err = float(np.max(np.abs(act_sigs["OUT"] - pred_out)))
        assert max_abs_err <= 1e-10 * max(1.0, peak_ref)


def test_discrete_host_grid_matches_exhaustive_oracle_handles_max_states_and_linked_parity() -> None:
    """Acceptance Test 22 & Test 10: brute-force small-DAG oracle, max_states unresolved, and linked grid parity."""
    # 1. Exhaustive oracle comparison on 2-stage coarse grid (1 dB Region Gain + 0.5 dB fader, tight preferred cap)
    pre_g = HostControlGrid(-6.0, 2.0, 1, 1)
    fdr_g = HostControlGrid(-6.0, 6.0, 1, 2)
    nodes = [
        DiscreteNodeSpec("L1", None, 0, None, 0, 0.0, 0.0, -2.4, 2.4, 6.0, pre_g, fdr_g, 2.4, 0.5),
        DiscreteNodeSpec("L2", None, 0, None, 0, 0.0, 0.0, -1.6, 1.6, 6.0, pre_g, fdr_g, 2.4, 0.0),
        DiscreteNodeSpec("B1", 0, 1, 0, 1, 0.0, 0.0, -0.5, 0.5, 6.0, pre_g, fdr_g, 2.4, 0.0),
    ]
    edges = [("L1", "B1"), ("L2", "B1")]
    got = solve_discrete_host_grid(
        nodes, edges, leaves=["L1", "L2"], topological_order=["L1", "L2", "B1"],
        continuous_potentials={0: 0.0, 1: 0.0},
    )
    assert got.status == "verified"
    assert got.max_balance_spread_db <= 0.10 + 1e-9

    # Brute-force oracle verifying no exact-common-potential solution beats got on primary feasibility/shortfall
    oracle_best: tuple[float, float, float] | None = None
    for phi0 in (x * 0.5 for x in range(-4, 5)):
        for g1 in range(-6, 3):
            f1 = round(phi0 - g1, 6)
            if not (-6.0 <= f1 <= 6.0 and abs(f1 * 2 - round(f1 * 2)) < 1e-9):
                continue
            r1 = max(0.0, g1 - (-2.4))
            if r1 > 0.5 + 1e-9:
                continue
            for g2 in range(-6, 3):
                f2 = round(phi0 - g2, 6)
                if not (-6.0 <= f2 <= 6.0 and abs(f2 * 2 - round(f2 * 2)) < 1e-9):
                    continue
                if g2 > -1.6 + 1e-9:
                    continue
                sf = max(0.0, f1 - 2.4) + max(0.0, f2 - 2.4)
                key = (round(sf, 6), round(r1, 6), round(abs(phi0), 6))
                if oracle_best is None or key < oracle_best:
                    oracle_best = key
    assert oracle_best is not None
    got_sf = sum(got.node_controls[k].ride_room_shortfall_db for k in ("L1", "L2"))
    assert got_sf <= oracle_best[0] + 1e-6

    # 2. Search-budget exhaustion returns status == "unresolved"
    exhausted = solve_discrete_host_grid(
        nodes, edges, leaves=["L1", "L2"], topological_order=["L1", "L2", "B1"],
        continuous_potentials={0: 0.0, 1: 0.0}, max_states=0,
    )
    assert exhausted.status == "unresolved"

    # 3. Linked split-stereo outlier with asymmetric ISP budgets enforces exact 0.00 dB L/R pre-gain & fader parity
    for p_grid in (HostControlGrid(-24.0, 24.0, 1, 10), HostControlGrid(-24.0, 24.0, 1, 1)):
        pair = [
            DiscreteNodeSpec(
                "Synth.L", None, 0, None, 0, 0.0, 0.0, -9.5, 9.5, 6.0, p_grid,
                HostControlGrid(-96.0, 6.0, 1, 10), 4.0, relaxation_budget_db=0.5, linked_group_id="Synth",
            ),
            DiscreteNodeSpec(
                "Synth.R", None, 0, None, 0, 0.0, 0.0, -9.5, 9.5, 6.0, p_grid,
                HostControlGrid(-96.0, 6.0, 1, 10), 4.0, relaxation_budget_db=4.0, linked_group_id="Synth",
            ),
        ]
        res_lr = solve_discrete_host_grid(
            pair, [], leaves=["Synth.L", "Synth.R"], topological_order=["Synth.L", "Synth.R"],
            continuous_potentials={0: -3.5}, cut_anchors={0: -3.5},
        )
        assert res_lr.status == "verified"
        c_l, c_r = res_lr.node_controls["Synth.L"], res_lr.node_controls["Synth.R"]
        assert c_l.pre_gain_db == pytest.approx(c_r.pre_gain_db, abs=1e-9)
        assert c_l.fader_db == pytest.approx(c_r.fader_db, abs=1e-9)
        assert c_l.relaxation_db <= 0.5 + 1e-9 and c_r.relaxation_db <= 0.5 + 1e-9
