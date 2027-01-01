"""Phase 3 acceptance tests: strict phase groups, Dry Null, pre/post stem-print taps, and export readback (Tests 16, 27-28)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pytest

from sessionpreplib.audio import measure_true_peak_db
from sessionpreplib.fader_grid import (
    DiscreteNodeSpec,
    HostControlGrid,
    solve_discrete_host_grid,
    validate_realized_path_intervals,
)
from sessionpreplib.fader_taper import compute_relaxation_budget
from sessionpreplib.daw_processors.export_readback import verify_daw_export_readback
from sessionpreplib.signal_flow.dry_null import (
    DryNullLimits,
    StatefulDryNullAccumulator,
    StemPrintTapSpec,
    StrictPhaseGroupSpec,
    compute_dry_null_residual,
    evaluate_stem_print_tap,
    verify_serialized_controls,
)
from sessionpreplib.signal_flow.models import (
    LeafAudioInput,
    MixerInsert,
    MixerSession,
    MixerTrack,
    SignalFlowNode,
    TrimPluginInfo,
)
from sessionpreplib.signal_flow.solver import build_signal_flow


def _trim_info() -> TrimPluginInfo:
    return TrimPluginInfo(
        plugin_id="trim",
        plugin_name="Trim",
        gain_db=0.0,
        min_db=-24.0,
        max_db=24.0,
        is_active=True,
        is_bypassed=False,
        precision_decimals=1,
    )


# ---------------------------------------------------------------------------
# Test 27 & Test 16 (Stem Prints + Intersample TP Stress)
# ---------------------------------------------------------------------------


def test_pre_fader_print_rejected_independently_of_passing_post_fader_print():
    """Acceptance Test 27: -4 dBFS ref, +6 dB pre-gain, -6 dB fader -> +2 dBFS pre-fader rejected, -4 dBFS post-fader passed."""
    node = SignalFlowNode(
        track_name="DRUM_STEM",
        track_type="Aux",
        format="Stereo",
        pre_insert_peak_db=-4.0,
        pre_fader_peak_db=2.0,
        post_fader_peak_db=-4.0,
        recommended_trim_db=6.0,
        recommended_fader_db=-6.0,
        true_peak_db=2.0,
        true_peak_verified=True,
    )
    pre_res = evaluate_stem_print_tap(
        node, StemPrintTapSpec("DRUM_STEM", tap_point="pre_fader", peak_limit_db=-1.0),
    )
    post_res = evaluate_stem_print_tap(
        node, StemPrintTapSpec("DRUM_STEM", tap_point="post_fader", peak_limit_db=-1.0),
    )
    assert pre_res.passed is False
    assert pre_res.status == "failed"
    assert pre_res.measured_peak_db == pytest.approx(2.0, abs=1e-6)
    assert post_res.passed is True
    assert post_res.status == "passed"
    assert post_res.measured_peak_db == pytest.approx(-4.0, abs=1e-6)


def test_hot_post_fader_stem_print_enforces_at_least_3db_attenuation():
    """Acceptance Test 16 (stem print): +2 dBFS post-fader print cap at -1 dBFS requires >= 3 dB attenuation."""
    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    # +2.0 dBFS sine wave (~1.2589 linear)
    amp = 10.0 ** (2.0 / 20.0)
    sig = np.column_stack((amp * np.sin(2.0 * math.pi * 440.0 * t), amp * np.sin(2.0 * math.pi * 440.0 * t)))

    session = MixerSession(
        tracks=(
            MixerTrack("Kick", "Audio", "Stereo", output_bus="STEM_DRM", volume_db=0.0),
            MixerTrack(
                "STEM_DRM", "Aux", "Stereo", input_bus="STEM_DRM", output_bus="Out", volume_db=0.0,
                inserts=(MixerInsert(slot_index=0, plugin_name="Trim", is_active=True, is_bypassed=False),),
                slot_a_trim=_trim_info(),
            ),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=0.0),
        ),
        sample_rate=sr,
    )
    graph = build_signal_flow(
        session,
        {"Kick": LeafAudioInput(sig, sr, clip_gain_db=0.0, fader_db=0.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True,
        allow_leaf_convergence=True,
        stem_print_taps=[("STEM_DRM", "post_fader", -1.0)],
    )
    stem_node = graph.nodes["STEM_DRM"]
    assert stem_node.post_fader_peak_db is not None
    assert stem_node.post_fader_peak_db <= -1.0 + 0.05
    # Verify total cut shift attenuated at least 3 dB relative to +2 dBFS baseline
    assert stem_node.cut_potential_db is not None and stem_node.cut_potential_db <= -3.0 + 0.05
    assert graph.balance_validation["dry_output_verified"] is True
    assert len(graph.balance_validation["stem_print_results"]) == 1
    assert graph.balance_validation["stem_print_results"][0]["passed"] is True


def test_intersample_true_peak_stress_signal_never_falsely_verified_by_sample_peak():
    """Acceptance Test 16 (TP stress): intersample overshoot > -1 dBTP despite <= -5.5 dBFS sample peak fails closed."""
    from scipy.signal import resample_poly

    sr = 48_000
    # Construct sign-matched worst-case input for the 4x Kaiser-5 polyphase filter scaled to exactly -5.5 dBFS sample peak
    imp = np.zeros(128, dtype=np.float64)
    imp[64] = 1.0
    h = resample_poly(imp, 4, 1)
    # Extract the half-sample phase (offset 2 mod 4) filter coefficients and match signs
    phase_coeffs = h[2::4]
    amp = 10.0 ** (-5.5 / 20.0)
    worst_1d = np.where(phase_coeffs[::-1] >= 0.0, amp, -amp)
    stress = np.column_stack((worst_1d, worst_1d))
    sample_pk_db = float(20.0 * math.log10(float(np.max(np.abs(stress)))))
    tp_db = measure_true_peak_db(stress, sr)
    assert sample_pk_db == pytest.approx(-5.5, abs=1e-6)
    assert tp_db > -1.0  # Exceeds -1.0 dBTP (~+1.5 dBTP) despite -5.5 dBFS sample peak!

    # Sample-only (unverified) node at -5.5 dBFS must NEVER be marked true_peak_verified on print tap
    unverified_node = SignalFlowNode(
        track_name="HOT_PRINT",
        track_type="Aux",
        format="Stereo",
        post_fader_peak_db=-5.5,
        true_peak_db=None,
        true_peak_verified=False,
    )
    res_unv = evaluate_stem_print_tap(
        unverified_node, StemPrintTapSpec("HOT_PRINT", tap_point="post_fader", peak_limit_db=-1.0),
    )
    assert res_unv.passed is False
    assert res_unv.status == "true_peak_unverified"

    # Explicit verified true peak > -1.0 dBTP fails even when sample peak == -5.5 dBFS
    tp_fail_node = SignalFlowNode(
        track_name="HOT_PRINT",
        track_type="Aux",
        format="Stereo",
        post_fader_peak_db=sample_pk_db,
        true_peak_db=tp_db,
        recommended_fader_db=0.0,
        true_peak_verified=True,
    )
    res_tp_fail = evaluate_stem_print_tap(
        tp_fail_node,
        StemPrintTapSpec("HOT_PRINT", tap_point="post_fader", peak_limit_db=-1.0),
        measured_post_fader_tp_db=tp_db,
    )
    assert res_tp_fail.passed is False
    assert res_tp_fail.status == "failed"


# ---------------------------------------------------------------------------
# Test 28: Strict Phase-Sensitive Groups, Dry Null & Independent Bus Toggle
# ---------------------------------------------------------------------------


def test_strict_group_exact_null_passes_and_matches_streaming_accumulator():
    """Acceptance Test 28a + 29: exact aligned strict group produces exact null and matches streaming <= 1e-10."""
    rng = np.random.default_rng(123)
    n = 100_000
    s1 = 0.25 * rng.standard_normal((n, 2))
    s2 = 0.20 * rng.standard_normal((n, 2))
    phi_db = -2.4
    gain = 10.0 ** (phi_db / 20.0)
    s_ref = s1 + s2
    s_act = gain * s1 + gain * s2

    spec = StrictPhaseGroupSpec(
        group_id="OH_LR",
        members=("OH_L", "OH_R"),
        comparison_tap="DRUM_BUS",
        limits=DryNullLimits(max_residual_peak_db=-120.0, max_residual_rms_db=-130.0, max_relative_energy_db=-120.0),
    )
    full = compute_dry_null_residual(
        spec, s_act, (s1, s2), compensation_db=phi_db, exact_path_alignment=True,
        actual_shift_db=phi_db, path_spread_db=0.0, expected_reference_signal=s_ref,
    )
    assert full.status == "passed"
    assert full.relative_energy_available is True
    assert full.residual_peak_linear <= 1e-13

    # Block-streamed Dry Null equivalence
    acc = StatefulDryNullAccumulator(phi_db)
    for pos in range(0, n, 16_384):
        acc.push(s_act[pos : pos + 16_384], (s1[pos : pos + 16_384], s2[pos : pos + 16_384]))
    streamed = acc.finalize(spec, exact_path_alignment=True, actual_shift_db=phi_db, path_spread_db=0.0)
    assert streamed.status == "passed"
    assert abs(streamed.residual_peak_linear - full.residual_peak_linear) <= 1e-10
    assert abs(streamed.residual_rms_linear - full.residual_rms_linear) <= 1e-10
    assert abs(streamed.reference_contrib_energy - full.reference_contrib_energy) <= 1e-10 * max(1.0, full.reference_contrib_energy)


def test_strict_group_rejects_tolerant_only_pair_and_failed_limits():
    """Acceptance Test 28b: 0.10 dB spread passes standard balance but fails strict alignment and residual limits."""
    # Exact grid vs tolerant-only pair via discrete solver
    g_a = HostControlGrid(-24.0, 24.0, 2, 10)
    g_b = HostControlGrid(-24.0, 24.0, explicit_values=(-0.1, 0.1, 0.3))
    f_zero = HostControlGrid(0.0, 0.0, explicit_values=(0.0,))
    specs = [
        DiscreteNodeSpec("A", None, 0, None, 0, 0.0, 0.0, 0.0, 0.0, 6.0, g_a, f_zero, 2.4, 0.0),
        DiscreteNodeSpec("B", None, 0, None, 0, 0.0, 0.0, 0.0, 0.0, 6.0, g_b, f_zero, 2.4, 0.0),
    ]
    edges = [("A", "SUM"), ("B", "SUM")]
    # Standard balance allows 0.10 dB spread (A=0.0, B=0.1 -> spread 0.10 dB <= 0.10 dB)
    std_res = solve_discrete_host_grid(
        specs, edges, leaves=["A", "B"], topological_order=["A", "B", "SUM"],
        continuous_potentials={0: 0.0}, strict_groups=(), spread_limit_db=0.10,
    )
    assert std_res.status == "verified"

    # Strict group rejects because A and B have no identical host-representable tick!
    strict_res = solve_discrete_host_grid(
        specs, edges, leaves=["A", "B"], topological_order=["A", "B", "SUM"],
        continuous_potentials={0: 0.0}, strict_groups=[("PAIR", ("A", "B"))], spread_limit_db=0.10,
    )
    assert strict_res.status != "verified"

    # Direct Dry Null check with §3.6 +1/-0.99 0.10 dB spread also fails strict limits
    k = 10.0 ** (-0.10 / 20.0)
    s1 = np.array([[1.0]], dtype=np.float64)
    s2 = np.array([[-0.99]], dtype=np.float64)
    spec = StrictPhaseGroupSpec(
        group_id="PAIR", members=("A", "B"), comparison_tap="SUM",
        limits=DryNullLimits(max_residual_peak_db=-60.0, max_relative_energy_db=-60.0),
    )
    res = compute_dry_null_residual(
        spec, k * s1 + s2, (s1, s2), compensation_db=0.0, exact_path_alignment=False, path_spread_db=0.10,
    )
    assert res.status == "failed"
    assert res.residual_peak_db == pytest.approx(-38.826, abs=1e-2)
    assert res.relative_energy_db == pytest.approx(-41.793, abs=1e-2)
    assert len(res.failure_reasons) >= 2


def test_strict_group_zero_reference_energy_and_missing_settings_mark_incomplete():
    """Acceptance Test 28c: zero reference energy marks E_rel unavailable and missing limits mark incomplete."""
    zeros = np.zeros((256, 2), dtype=np.float64)
    spec_rel = StrictPhaseGroupSpec(
        group_id="SILENT_PAIR", members=("L1", "L2"), comparison_tap="BUS",
        limits=DryNullLimits(max_relative_energy_db=-80.0),
    )
    res_zero = compute_dry_null_residual(
        spec_rel, zeros, (zeros, zeros), compensation_db=0.0, exact_path_alignment=True,
    )
    assert res_zero.relative_energy_available is False
    assert res_zero.relative_energy_db is None
    assert res_zero.exact_null is False
    assert res_zero.status == "incomplete"

    # Missing residual limit leaves strict verification incomplete even on exact null
    sig = np.ones((64, 2), dtype=np.float64) * 0.25
    spec_no_lim = StrictPhaseGroupSpec("NO_LIM", ("L1", "L2"), "BUS", DryNullLimits())
    res_no_lim = compute_dry_null_residual(
        spec_no_lim, sig + sig, (sig, sig), compensation_db=0.0, exact_path_alignment=True,
    )
    assert res_no_lim.status == "incomplete"


def test_strict_bus_relaxation_toggle_is_independent_of_strict_path_alignment():
    """Acceptance Test 28d: fader_strict_bus_relaxation controls bus relaxation only, not strict path alignment."""
    # Strict bus policy zeros bus relaxation budget
    strict_budget = compute_relaxation_budget(
        baseline_gain_db=-7.05, post_peak_db=-6.0, post_rms_db=-25.28, post_true_peak_db=-6.0,
        target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, policy="strict",
    )
    prot_budget = compute_relaxation_budget(
        baseline_gain_db=-7.05, post_peak_db=-6.0, post_rms_db=-25.28, post_true_peak_db=-6.0,
        target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, policy="protected",
    )
    assert strict_budget == 0.0
    assert prot_budget == pytest.approx(1.5, abs=1e-9)

    # Standard path validation (strict_groups=()) accepts 0.08 dB spread regardless of bus relaxation toggle
    rep_std = validate_realized_path_intervals(
        ["A", "B", "SUM"], {"A": [], "B": [], "SUM": ["A", "B"]},
        leaves=["A", "B"], node_deltas_db={"A": 0.0, "B": 0.08, "SUM": 0.0},
        strict_groups=(), spread_limit_db=0.10,
    )
    assert rep_std.passed is True

    # Explicit strict phase group rejects the same 0.08 dB spread
    rep_strict = validate_realized_path_intervals(
        ["A", "B", "SUM"], {"A": [], "B": [], "SUM": ["A", "B"]},
        leaves=["A", "B"], node_deltas_db={"A": 0.0, "B": 0.08, "SUM": 0.0},
        strict_groups=[("DRUMS_OH", ("A", "B"))], spread_limit_db=0.10,
    )
    assert rep_strict.passed is False
    assert len(rep_strict.strict_violations) == 1


# ---------------------------------------------------------------------------
# Export Readback Verification Boundary Tests
# ---------------------------------------------------------------------------


def test_strict_group_dry_null_runs_end_to_end_through_build_signal_flow():
    """Acceptance Test 28 end-to-end: build_signal_flow executes strict-group Dry Null and populates balance_validation."""
    sr = 48_000
    rng = np.random.default_rng(77)
    n = sr // 2
    s1 = 0.25 * rng.standard_normal((n, 2))
    s2 = 0.20 * rng.standard_normal((n, 2))
    session = MixerSession(
        tracks=(
            MixerTrack("OH_L", "Audio", "Stereo", output_bus="DRUM_BUS", volume_db=0.0),
            MixerTrack("OH_R", "Audio", "Stereo", output_bus="DRUM_BUS", volume_db=0.0),
            MixerTrack(
                "DRUM_BUS", "Aux", "Stereo", input_bus="DRUM_BUS", output_bus="Out", volume_db=0.0,
                inserts=(MixerInsert(slot_index=0, plugin_name="Trim", is_active=True, is_bypassed=False),),
                slot_a_trim=_trim_info(),
            ),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=0.0),
        ),
        sample_rate=sr,
    )
    spec = StrictPhaseGroupSpec(
        group_id="OH_LR", members=("OH_L", "OH_R"), comparison_tap="DRUM_BUS",
        limits=DryNullLimits(max_residual_peak_db=-100.0, max_residual_rms_db=-110.0, max_relative_energy_db=-100.0),
    )
    graph = build_signal_flow(
        session,
        {"OH_L": LeafAudioInput(s1, sr, 0.0, 0.0), "OH_R": LeafAudioInput(s2, sr, 0.0, 0.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True,
        strict_groups=[("OH_LR", ("OH_L", "OH_R"))],
        dry_null_specs=[spec],
    )
    dn_list = graph.balance_validation["dry_null_results"]
    assert len(dn_list) == 1
    assert dn_list[0]["group_id"] == "OH_LR"
    assert dn_list[0]["status"] == "passed"
    assert dn_list[0]["exact_path_alignment"] is True
    assert dn_list[0]["residual_peak_linear"] <= 1e-12


def test_export_readback_verifies_rpp_with_items_dawproject_ardour_and_fails_closed(tmp_path: Path):
    """Verify serialized control readback handles RPP nested <ITEM> VOLPAN, DAWproject Channel buses, Ardour playlists, and unsupported modes."""
    # 1. REAPER .rpp WITH nested <ITEM> VOLPAN (item clip gain must NEVER overwrite track fader!)
    rpp_path = tmp_path / "test.rpp"
    g_fdr = 10.0 ** (-2.5 / 20.0)
    g_clip = 10.0 ** (-9.0 / 20.0)
    rpp_path.write_text(
        f'<REAPER_PROJECT 0.1 "7.0"\n'
        f'  <TRACK\n'
        f'    NAME "Bass_01"\n'
        f'    VOLPAN {g_fdr:.8f} 0 -1 -1 1\n'
        f'    <ITEM\n'
        f'      NAME "Bass_01"\n'
        f'      VOLPAN {g_clip:.8f} 0 1 -1\n'
        f'    >\n'
        f'  >\n'
        f'>\n',
        encoding="utf-8",
    )
    rep_rpp = verify_daw_export_readback("reaper", str(rpp_path), {"Bass_01": -2.5}, planned_clip_gains={"Bass_01": -9.0})
    assert rep_rpp.verification_boundary == "serialized"
    assert rep_rpp.passed is True
    assert rep_rpp.checked_controls == 2
    assert rep_rpp.max_error_db <= 0.01

    # 2. DAWproject .dawproject with Track AND standalone bus <Channel> AND clip gain <Points>
    dp_path = tmp_path / "test.dawproject"
    g_dp_clip = 10.0 ** (-3.5 / 20.0)
    xml_body = (
        '<Project version="1.0"><Structure>'
        '<Track id="t1" name="Kick"><Channel id="c1" role="regular"><Volume value="1.0" unit="linear"/></Channel></Track>'
        '<Channel id="c2" name="KIK" role="master"><Volume value="-1.2" unit="decibel"/></Channel>'
        '</Structure><Arrangement><Lanes><Lanes track="t1"><Clips><Clip><Clips><Clip>'
        f'<Lanes><Audio/><Points unit="linear"><Target expression="gain"/><RealPoint time="0.0" value="{g_dp_clip:.6f}"/></Points></Lanes>'
        '</Clip></Clips></Clip></Clips></Lanes></Lanes></Arrangement></Project>'
    )
    with zipfile.ZipFile(dp_path, "w") as zf:
        zf.writestr("project.xml", xml_body)
    rep_dp = verify_daw_export_readback(
        "dawproject", str(dp_path), {"Kick": 0.0, "KIK": -1.2}, planned_clip_gains={"Kick": -3.5},
    )
    assert rep_dp.verification_boundary == "serialized"
    assert rep_dp.passed is True
    assert rep_dp.checked_controls == 3

    # 3. Ardour .ardour with audio-playlist + <Region scale-amplitude>
    ard_path = tmp_path / "test.ardour"
    amp_lin = 10.0 ** (1.5 / 20.0)
    trim_lin = 10.0 ** (-3.0 / 20.0)
    reg_lin = 10.0 ** (-4.0 / 20.0)
    ard_path.write_text(
        f'<Session version="7002" sample-rate="48000"><Routes>'
        f'<Route id="10" name="cKIK" default-type="audio" audio-playlist="20">'
        f'<PresentationInfo flags="AudioTrack,OrderSet" order="0"/>'
        f'<Processor type="trim"><Controllable name="trimcontrol" value="{trim_lin:.8f}"/></Processor>'
        f'<Processor type="amp"><Controllable name="gaincontrol" value="{amp_lin:.8f}"/></Processor>'
        f'</Route></Routes>'
        f'<Playlists><Playlist id="20" name="cKIK.1" orig-track-id="10">'
        f'<Region name="r1" scale-amplitude="{reg_lin:.8f}"/>'
        f'</Playlist></Playlists></Session>',
        encoding="utf-8",
    )
    rep_ard = verify_daw_export_readback(
        "ardour", str(ard_path), {"cKIK": 1.5}, planned_trims={"cKIK": -3.0}, planned_clip_gains={"cKIK": -4.0},
    )
    assert rep_ard.passed is True
    assert rep_ard.checked_controls == 3

    # 4. Unsupported DAW fails closed (never passed=True with 0 checked controls!)
    rep_unknown = verify_daw_export_readback("unknown_daw", str(rpp_path), {"Bass_01": -2.5})
    assert rep_unknown.passed is False
    assert rep_unknown.checked_controls == 0

    # 5. Drift & missing node detection
    rep_bad = verify_serialized_controls(
        daw_mode="cubase", artifact_path="out.cpr",
        planned_faders={"KIK": 1.5, "MISSING": -2.0},
        readback_faders={"KIK": 0.0},
    )
    assert rep_bad.passed is False
    assert "MISSING:fader" in rep_bad.missing_nodes
    assert len(rep_bad.mismatches) == 2

    # 6. Multi-clip Strip Silence check: second stale item on same track MUST fail readback
    rpp_multi = tmp_path / "multi_clip.rpp"
    g_stale = 10.0 ** (-2.0 / 20.0)
    rpp_multi.write_text(
        f'<REAPER_PROJECT 0.1 "7.0"\n'
        f'  <TRACK\n'
        f'    NAME "Kick"\n'
        f'    VOLPAN {g_fdr:.8f} 0 -1 -1 1\n'
        f'    <ITEM\n      NAME "Kick_1"\n      VOLPAN {g_clip:.8f} 0 1 -1\n    >\n'
        f'    <ITEM\n      NAME "Kick_2"\n      VOLPAN {g_stale:.8f} 0 1 -1\n    >\n'
        f'  >\n'
        f'>\n',
        encoding="utf-8",
    )
    rep_stale = verify_daw_export_readback(
        "reaper", str(rpp_multi), {"Kick": -2.5}, planned_clip_gains={"Kick": -9.0}, tolerance_db=0.05,
    )
    assert rep_stale.passed is False
    assert rep_stale.max_error_db >= 6.9


def test_custom_zero_headroom_and_terminal_trim_safety_floor() -> None:
    """Test 9 + Test 14: Custom 0.0 dB keeps attenuating Mix Bus feasible, and terminal trims floor hard caps."""
    sr = 48_000
    t = np.arange(sr // 2, dtype=np.float64) / sr

    sess_cz = MixerSession(
        tracks=(
            *(MixerTrack(f"T{i}", "Audio", "Stereo", output_bus="MIX 1", volume_db=0.0) for i in range(4)),
            MixerTrack("MIX 1", "Aux", "Stereo", input_bus="MIX 1", output_bus="Out", volume_db=0.0, slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=0.0),
        ),
        sample_rate=sr,
    )
    amp_m4 = 10.0 ** (-4.0 / 20.0)
    leaves_cz = {
        f"T{i}": LeafAudioInput(
            np.column_stack((amp_m4 * np.sin(2.0 * math.pi * (200.0 + 45.0 * i) * t),) * 2),
            sr, clip_gain_db=-2.0, fader_db=2.0,
        )
        for i in range(4)
    }
    g_cz = build_signal_flow(
        sess_cz, leaves_cz,
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 0.0, "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True,
    )
    assert g_cz.balance_validation["status"] != "unconverged"
    assert not g_cz.balance_validation["conflict_diagnostics"]
    assert g_cz.nodes["MIX 1"].recommended_trim_db < -1.0

    sess_4a = MixerSession(
        tracks=(
            MixerTrack("Kick", "Audio", "Stereo", output_bus="MIX 1", volume_db=0.0),
            MixerTrack("MIX 1", "Aux", "Stereo", input_bus="MIX 1", output_bus="Out", volume_db=0.0, slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=4.04),
        ),
        sample_rate=sr,
    )
    s_m6 = (10.0 ** (-6.0 / 20.0)) * np.sin(2.0 * math.pi * 60.0 * t)
    g_4a = build_signal_flow(
        sess_4a, {"Kick": LeafAudioInput(np.column_stack((s_m6, s_m6)), sr, 0.0, 0.0)},
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 0.0, "target_peak": -6.0, "target_rms": -6.0},
        attenuate_only=True, allow_leaf_convergence=False,
    )
    assert g_4a.nodes["MIX 1"].recommended_trim_db <= -0.1 + 1e-6
    assert g_4a.balance_validation["dry_output_verified"] is True

    sess_4b = MixerSession(
        tracks=(
            MixerTrack("K0", "Audio", "Stereo", output_bus="MIX 1", volume_db=0.0),
            MixerTrack("MIX 1", "Aux", "Stereo", input_bus="MIX 1", output_bus="Out", volume_db=0.0, slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=0.0),
        ),
        sample_rate=sr,
    )
    s_isp = (10.0 ** (-3.97 / 20.0)) * np.cos(2.0 * math.pi * 12000.0 * t + math.pi / 4.0)
    g_4b = build_signal_flow(
        sess_4b, {"K0": LeafAudioInput(np.column_stack((s_isp, s_isp)), sr, 0.0, 0.0)},
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 0.0, "target_peak": -3.0, "target_rms": -3.0},
        attenuate_only=True, allow_leaf_convergence=False,
    )
    assert g_4b.balance_validation["dry_output_verified"] is True
    assert g_4b.balance_validation["status"] != "unconverged"


def test_strict_phase_group_multihop_mixed_bus_missing_member_and_nan_quarantine() -> None:
    """Test 1 + Test 7: multi-hop sub-bus, mixed-bus subset phi, missing member, NaN quarantine, and 0.0 dBTP."""
    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    s_di = (10.0 ** (-12.0 / 20.0)) * np.sin(2.0 * math.pi * 110.0 * t)
    s_amp = (10.0 ** (-12.0 / 20.0)) * np.sin(2.0 * math.pi * 110.0 * t + 0.3)
    s_sib = (10.0 ** (-10.0 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
    lim = DryNullLimits(max_residual_peak_db=-100.0, max_residual_rms_db=-110.0, max_relative_energy_db=-80.0)

    # 1. Multi-hop sub-bus (unstaged Sub_DI -0.04 vs Sub_Amp 0.0 -> ALLBAS): exact template fader preserved -> Dry Null passes
    sess_hop = MixerSession(
        tracks=(
            MixerTrack("Bass_DI", "Audio", "Stereo", output_bus="Sub_DI", volume_db=0.0),
            MixerTrack("Bass_Amp", "Audio", "Stereo", output_bus="Sub_Amp", volume_db=0.0),
            MixerTrack("Sub_DI", "Aux", "Stereo", input_bus="Sub_DI", output_bus="ALLBAS", volume_db=-0.04),
            MixerTrack("Sub_Amp", "Aux", "Stereo", input_bus="Sub_Amp", output_bus="ALLBAS", volume_db=0.0),
            MixerTrack("ALLBAS", "Aux", "Stereo", input_bus="ALLBAS", output_bus="Out", volume_db=0.0, slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=0.0),
        ),
        sample_rate=sr,
    )
    spec_hop = StrictPhaseGroupSpec(group_id="BassHop", members=("Bass_DI", "Bass_Amp"), comparison_tap="ALLBAS", limits=lim)
    g_hop = build_signal_flow(
        sess_hop,
        {"Bass_DI": LeafAudioInput(np.column_stack((s_di, s_di)), sr, -3.0, 3.0), "Bass_Amp": LeafAudioInput(np.column_stack((s_amp, s_amp)), sr, -3.0, 3.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True,
        strict_groups=[("BassHop", ("Bass_DI", "Bass_Amp"), "ALLBAS")],
        dry_null_specs=[spec_hop],
    )
    dn_hop = g_hop.balance_validation["dry_null_results"][0]
    assert dn_hop["exact_path_alignment"] is True
    assert dn_hop["status"] == "passed"
    assert dn_hop["residual_peak_db"] is None or dn_hop["residual_peak_db"] <= -200.0
    assert g_hop.balance_validation["status"] in ("verified", "converged_shifted")

    # 2. Mixed-bus subset: Bass_DI + Bass_Amp exact on MIX 1 alongside locked Gtr_Sibling with -0.08 dB drift
    sess_mix = MixerSession(
        tracks=(
            MixerTrack("Bass_DI", "Audio", "Stereo", output_bus="MIX 1", volume_db=0.0),
            MixerTrack("Bass_Amp", "Audio", "Stereo", output_bus="MIX 1", volume_db=0.0),
            MixerTrack("Gtr_Sibling", "Audio", "Stereo", output_bus="MIX 1", volume_db=0.0),
            MixerTrack("MIX 1", "Aux", "Stereo", input_bus="MIX 1", output_bus="Out", volume_db=0.0, slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", output_bus="Out", volume_db=0.0),
        ),
        sample_rate=sr,
    )
    spec_mix = StrictPhaseGroupSpec(group_id="Bass", members=("Bass_DI", "Bass_Amp"), comparison_tap="MIX 1", limits=lim)
    g_mix = build_signal_flow(
        sess_mix,
        {
            "Bass_DI": LeafAudioInput(np.column_stack((s_di, s_di)), sr, 0.0, 0.0),
            "Bass_Amp": LeafAudioInput(np.column_stack((s_amp, s_amp)), sr, 0.0, 0.0),
            "Gtr_Sibling": LeafAudioInput(np.column_stack((s_sib, s_sib)), sr, -0.08, 0.0),
        },
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=False,
        strict_groups=[("Bass", ("Bass_DI", "Bass_Amp"), "MIX 1")],
        dry_null_specs=[spec_mix],
    )
    dn_mix = g_mix.balance_validation["dry_null_results"][0]
    assert dn_mix["status"] == "passed" and dn_mix["exact_path_alignment"] is True
    assert dn_mix["residual_peak_db"] is None or dn_mix["residual_peak_db"] <= -200.0

    # 3. Missing member fails closed & NaN stream returns failed & 0.0 dBTP never dropped
    spec_miss = StrictPhaseGroupSpec(group_id="BassMiss", members=("Bass_DI", "Missing_Mic"), comparison_tap="MIX 1", limits=lim)
    g_miss = build_signal_flow(
        sess_mix, {"Bass_DI": LeafAudioInput(np.column_stack((s_di, s_di)), sr, 0.0, 0.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True,
        strict_groups=[("BassMiss", ("Bass_DI", "Missing_Mic"), "MIX 1")], dry_null_specs=[spec_miss],
    )
    assert g_miss.balance_validation["dry_null_results"][0]["status"] == "incomplete"
    assert g_miss.balance_validation["status"] == "unconverged"

    from sessionpreplib.signal_flow.streaming import BlockStreamSource, StreamingDagAnalyzer
    from sessionpreplib.signal_flow.models import SignalFlowEdge

    s_nan = np.column_stack((s_di, s_di)).copy()
    s_nan[500, 0] = np.nan
    tracks_map = {tr.name: tr for tr in sess_mix.tracks}
    edges = [SignalFlowEdge("Bass_DI", "MIX 1", "MIX 1"), SignalFlowEdge("Bass_Amp", "MIX 1", "MIX 1"), SignalFlowEdge("MIX 1", "Master", "Out")]
    an = StreamingDagAnalyzer(["Bass_DI", "Bass_Amp", "MIX 1", "Master"], edges, tracks_map, session_sr=sr)
    dn_nan = an.stream_dry_null(
        {"Bass_DI": BlockStreamSource.from_array(s_nan, sr), "Bass_Amp": BlockStreamSource.from_array(np.column_stack((s_amp, s_amp)), sr)},
        spec_mix, ref_node_gains={}, realized_node_gains={}, compensation_db=0.0, exact_path_alignment=True,
    )
    assert dn_nan.status == "failed"

    nd_zero_tp = type("N", (), {"pre_fader_peak_db": -3.0, "post_fader_peak_db": -3.0, "pre_fader_true_peak_db": -3.0, "post_fader_true_peak_db": -3.0, "true_peak_verified": True})()
    st_res = evaluate_stem_print_tap(nd_zero_tp, StemPrintTapSpec("Bus", "pre_fader", -1.0), measured_pre_fader_peak_db=-3.0, measured_pre_fader_tp_db=0.0)
    assert st_res.passed is False and st_res.measured_true_peak_db == 0.0


def test_export_readback_fail_closed_mixed_case_multiclip_and_bus_trim_rules(tmp_path: Path) -> None:
    """Serialized readback fails closed on drift/errors, matches mixed-case multi-clips, and honors bus/0 dB leaf trim rules."""
    from sessionpreplib.daw_processors.export_readback import (
        _planned_controls_from_sf_dict,
        attach_export_readback_to_signal_flow,
        verify_daw_export_readback,
    )
    from sessionpreplib.daw_processors.protools_ptx import _merge_graph_volumes
    from sessionpreplib.signal_flow.models import SignalFlowGraph, SignalFlowNode

    rpp = tmp_path / "corrupt.rpp"
    rpp.write_text(
        '<REAPER_PROJECT 0.1 "7.0" 0\n'
        '  <TRACK\n    NAME "isp"\n    VOLPAN 1.41253754 0 -1 -1 1\n'
        '    <ITEM\n      VOLPAN 0.50118723 0 1 -1\n    >\n'
        '    <ITEM\n      VOLPAN 1.0 0 1 -1\n    >\n'
        '  >\n'
        '  <TRACK\n    NAME "Drums"\n    VOLPAN 0.79432823 0 -1 -1 1\n  >\n'
        '>\n',
        encoding="utf-8",
    )
    rep_mc = verify_daw_export_readback("reaper", str(rpp), {"Isp": 3.0}, planned_clip_gains={"Isp": -6.0}, tolerance_db=0.05)
    assert rep_mc.passed is False and rep_mc.max_error_db >= 5.95

    sf_bad: dict[str, Any] = {
        "nodes": {"Isp": {"track_type": "Audio", "pre_fader_peak_db": -6.0, "recommended_fader_db": -8.0, "clip_gain_db": -6.0, "baked_gain_db": 0.0}},
        "balance_validation": {"status": "verified", "converged": True, "dry_balance_verified": True, "verification_boundary": "plan", "conflict_diagnostics": []},
    }
    rep_bad = attach_export_readback_to_signal_flow("reaper", str(rpp), sf_bad, leaf_uses_trim=False, tolerance_db=0.05)
    assert rep_bad is not None and rep_bad.passed is False
    bv_bad = sf_bad["balance_validation"]
    assert bv_bad["dry_balance_verified"] is False and bv_bad["status"] == "unconverged"
    assert bv_bad["verification_boundary"] == "plan" and bv_bad["conflict_diagnostics"]

    # Missing file exception also fails closed cleanly
    sf_err: dict[str, Any] = {
        "nodes": {"Isp": {"track_type": "Audio", "pre_fader_peak_db": -6.0, "recommended_fader_db": 0.0, "clip_gain_db": 0.0, "baked_gain_db": 0.0}},
        "balance_validation": {"status": "verified", "converged": True, "dry_balance_verified": True, "verification_boundary": "plan", "conflict_diagnostics": []},
    }
    assert attach_export_readback_to_signal_flow("reaper", str(tmp_path / "missing.rpp"), sf_err) is None
    assert sf_err["balance_validation"]["dry_balance_verified"] is False
    assert sf_err["balance_validation"]["status"] == "unconverged"

    # Empty-Slot-1 bus at 0.0 dB trim + fader move passes; unstaged overridden bus is checked; 0.0 dB leaf trim checked
    sf_bus: dict[str, Any] = {
        "nodes": {
            "Drums": {
                "track_type": "Aux", "staged": True, "is_overridden": False,
                "staging_strategy": "trim_and_fader", "slot_a_trim_plugin": "JS: Volume Adjustment",
                "slot_a_trim_active": False, "slot_a_trim_replace": False, "slot_a_trim_precision": 1,
                "template_trim_db": 0.0, "recommended_trim_db": 0.0, "recommended_fader_db": -2.0,
            },
            "ManualBus": {"track_type": "Aux", "staged": False, "is_overridden": True, "staging_strategy": "none", "recommended_fader_db": -3.5},
            "ZeroLeaf": {"track_type": "Audio", "pre_fader_peak_db": -12.0, "recommended_fader_db": 0.0, "leaf_trim_db": 0.0, "baked_gain_db": 0.0},
        },
        "balance_validation": {"status": "verified", "converged": True, "dry_balance_verified": True, "verification_boundary": "plan", "conflict_diagnostics": []},
    }
    f_map, t_map, _c_map, oz = _planned_controls_from_sf_dict(sf_bus, leaf_uses_trim=True)
    assert "Drums" in f_map and "Drums" not in t_map
    assert f_map["ManualBus"] == -3.5 and t_map["ZeroLeaf"] == 0.0 and "ZeroLeaf" in oz

    # _merge_graph_volumes compares unrounded cur fader so 0.163 -> 0.2 writes cleanly at shift=0.0
    g_ptx = SignalFlowGraph(
        samplerate=48_000, target_peak_db=-6.0, target_rms_db=-18.0, pan_law_db=-3.0,
        nodes={"Isp": SignalFlowNode("Isp", "Audio", "Stereo", clip_gain_db=-11.0, recommended_fader_db=0.2)},
        leaf_fader_shift_db=0.0, solver_mode="v13",
    )
    vols, cgs = {"Isp": 0.163}, {"Isp": -10.963}
    _merge_graph_volumes(g_ptx, ["Isp"], vols, cgs)
    assert vols["Isp"] == pytest.approx(0.2, abs=1e-6) and cgs["Isp"] == pytest.approx(-11.0, abs=1e-6)


def test_prec2_empty_slot_a_auto_insert_trims_preserved_for_strict_dry_null_and_terminal() -> None:
    """prec=2 sub-0.05 dB auto-insert trims stay retained on buses/terminals and keep meters & Dry Null truthful."""
    from sessionpreplib.signal_flow import (
        LeafAudioInput,
        MixerInsert,
        MixerSession,
        MixerTrack,
        PROTOOLS_GAIN_LIMITS,
        TrimPluginInfo,
        TrimPolicyConfig,
        build_signal_flow,
    )
    from sessionpreplib.signal_flow.dry_null import DryNullLimits, StrictPhaseGroupSpec
    from sessionpreplib.signal_flow.models import SignalFlowGraph, SignalFlowNode

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _peak_stereo(pk_db: float) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
        s[n // 4] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    stereo = _peak_stereo(-6.0)
    t_bot = TrimPluginInfo("trackcontrol", "TrackControl", 0.0, -48.0, 48.0, True, False, True, 2)
    pol_p2 = TrimPolicyConfig(
        preferred_plugin_id="auto",
        slot_label="Slot A",
        donor_by_format={"Stereo": t_bot},
    )

    # 1. Empty Slot A Sub_Top (with Slot B insert) vs active Trim Sub_Bot in a strict phase group requiring -0.04 dB trim
    slot_b_eq = (MixerInsert(slot_index=1, plugin_name="Pro-Q", is_active=True),)
    m_sg = MixerSession(
        tracks=(
            MixerTrack("MicTop", "Audio", "Stereo", output_bus="Sub_Top"),
            MixerTrack("MicBot", "Audio", "Stereo", output_bus="Sub_Bot"),
            MixerTrack("Sub_Top", "RoutingFolder", "Stereo", input_bus="Sub_Top", output_bus="Master", volume_db=-0.04, inserts=slot_b_eq),
            MixerTrack("Sub_Bot", "RoutingFolder", "Stereo", input_bus="Sub_Bot", output_bus="Master", volume_db=-0.04, slot_a_trim=t_bot, inserts=slot_b_eq),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
        trim_policy=pol_p2,
    )
    g_sg = build_signal_flow(
        m_sg,
        leaf_audio={"MicTop": LeafAudioInput(stereo, sr, 0.0, 0.0), "MicBot": LeafAudioInput(stereo, sr, 0.0, 0.0)},
        leaf_metadata={
            "MicTop": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
            "MicBot": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
        },
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
        strict_groups=[("Snare", ("MicTop", "MicBot"), "Master")],
        dry_null_specs=[StrictPhaseGroupSpec("Snare", ("MicTop", "MicBot"), "Master", DryNullLimits(max_residual_peak_db=-100.0))],
    )
    dn = g_sg.balance_validation["dry_null_results"][0]
    assert dn["status"] == "passed" and dn["exact_path_alignment"] is True
    assert dn["residual_peak_db"] is None or dn["residual_peak_db"] <= -120.0
    assert g_sg.nodes["Sub_Top"].staged is True
    assert g_sg.nodes["Sub_Top"].recommended_trim_db == pytest.approx(-0.04, abs=1e-6)
    assert g_sg.nodes["Sub_Top"].pre_fader_peak_db == pytest.approx(-6.04, abs=0.02)
    assert "Sub_Top" in g_sg.recommended_slot_a_trims()
    assert g_sg.nodes["Sub_Top"].recommended_trim_db == pytest.approx(g_sg.nodes["Sub_Bot"].recommended_trim_db, abs=1e-6)
    assert g_sg.balance_validation["dry_balance_verified"] is True

    # 2. Empty Slot A MIX 1 -> Master (+4.03 dB) requiring -0.03 dB terminal trim so Master <= -2.00 dBFS
    m_term = MixerSession(
        tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="MIX 1"),
            MixerTrack("MIX 1", "RoutingFolder", "Stereo", input_bus="MIX 1", output_bus="Master", volume_db=4.03),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
        trim_policy=pol_p2,
    )
    g_term = build_signal_flow(
        m_term,
        leaf_audio={"L1": LeafAudioInput(_peak_stereo(-6.0), sr, 0.0, 0.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_term.nodes["MIX 1"].staged is True
    assert g_term.nodes["MIX 1"].recommended_trim_db <= -0.03 + 1e-6
    assert "MIX 1" in g_term.recommended_slot_a_trims()
    assert g_term.nodes["Master"].post_fader_peak_db is not None
    assert g_term.nodes["Master"].post_fader_peak_db <= -2.00 + 1e-6
    assert g_term.balance_validation["dry_output_verified"] is True

    # 3. prec=2 -0.01 -> -0.03 dB trim (IEEE-754 diff 0.019999999999999997) is emitted by recommended_slot_a_trims()
    g_p2 = SignalFlowGraph(
        samplerate=sr, target_peak_db=-6.0, target_rms_db=-18.0, pan_law_db=-3.0, solver_mode="v13",
        nodes={
            "Bus": SignalFlowNode(
                "Bus", "Aux", "Stereo", staged=True, staging_strategy="trim_and_fader",
                slot_a_trim_plugin="TrackControl", slot_a_trim_active=True, slot_a_trim_precision=2,
                template_trim_db=-0.01, recommended_trim_db=-0.03,
            ),
        },
    )
    assert g_p2.recommended_slot_a_trims() == {"Bus": -0.03}


def test_four_stage_reaper_sub_tenth_bus_faders_and_cumulative_readback_path_drift(tmp_path: Path) -> None:
    """Sub-0.05 dB template bus faders are rewritten in REAPER and cumulative/strict serialized path drift fails closed."""
    import copy
    import soundfile as sf
    from sessionpreplib.config import default_config
    from sessionpreplib.daw_processors.export_readback import attach_export_readback_to_signal_flow
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
    from sessionpreplib.daw_processors.reaper_rpp import parse_rpp, serialize_rpp, set_track_fader_db
    from sessionpreplib.detectors import default_detectors
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors import default_processors

    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    s1 = (10.0 ** (-5.95 / 20.0)) * np.sin(2.0 * math.pi * 200.0 * t)
    s2 = (10.0 ** (-6.0 / 20.0)) * np.sin(2.0 * math.pi * 300.0 * t)
    trks, manifest = [], []
    for fn, sig in (("Kick.wav", s1), ("Snare.wav", s2)):
        p = tmp_path / fn
        arr = np.column_stack((sig, sig))
        sf.write(p, arr.astype(np.float32), sr, subtype="PCM_24")
        trks.append(TrackContext(fn, str(p), arr, sr, 2, len(t), "24", "PCM_24", 0.25))
        manifest.append(TransferEntry(fn, fn, fn[:-4]))

    # 4-stage serial bus template where B1..B4 each carry JS: Volume Adjustment + -0.049 dB template VOLPAN
    v_sub = 10.0 ** (-0.049 / 20.0)
    js_fx = (
        '    <FXCHAIN\n      SHOW 0\n      LASTSEL 0\n      DOCKED 0\n      BYPASS 0 0 0\n'
        '      <JS utility/volume ""\n        0.000000 12.000000 - - - - - - - - - - - - - -\n      >\n    >\n'
    )
    tpl_rpp = tmp_path / "four_bus.rpp"
    tpl_rpp.write_text(
        '<REAPER_PROJECT 0.1 "7.0" 0\n'
        '  SAMPLERATE 48000 1 0\n'
        f'  <TRACK\n    NAME "B4"\n    VOLPAN {v_sub:.8f} 0 -1 -1 1\n    ISBUS 1 1\n{js_fx}  >\n'
        f'  <TRACK\n    NAME "B3"\n    VOLPAN {v_sub:.8f} 0 -1 -1 1\n    ISBUS 1 1\n{js_fx}  >\n'
        f'  <TRACK\n    NAME "B2"\n    VOLPAN {v_sub:.8f} 0 -1 -1 1\n    ISBUS 1 1\n{js_fx}  >\n'
        f'  <TRACK\n    NAME "B1"\n    VOLPAN {v_sub:.8f} 0 -1 -1 1\n    ISBUS 1 1\n{js_fx}  >\n'
        '  <TRACK\n    NAME "End"\n    VOLPAN 1 0 -1 -1 1\n    ISBUS 2 -4\n    MUTE 1 0 0\n  >\n'
        '  <TRACK\n    NAME "Direct"\n    VOLPAN 1 0 -1 -1 1\n    ISBUS 1 1\n  >\n'
        '  <TRACK\n    NAME "DirectEnd"\n    VOLPAN 1 0 -1 -1 1\n    ISBUS 2 -1\n    MUTE 1 0 0\n  >\n'
        '>\n',
        encoding="utf-8",
    )
    cfg = {**default_config(), "reaper_template_path": str(tpl_rpp), "reaper_remove_empty_folders": False}
    sess = SessionContext(tracks=trks, output_tracks=list(trks), config=cfg, project_name="FourBus", transfer_manifest=manifest)
    Pipeline(default_detectors(), default_processors(), cfg).plan(sess)
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    proc = ReaperDawProcessor(template_path=str(tpl_rpp), is_blank_project=False)
    proc.configure(cfg)
    proc.fetch(sess)
    fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {"Kick.wav": fmap["B1"], "Snare.wav": fmap["Direct"]}
    out_dir = tmp_path / "out_fourbus"
    res = proc.transfer(sess, str(out_dir))
    assert res and all(r.success for r in res)
    sf_d = sess.daw_state[proc.id]["signal_flow"]
    assert sf_d["nodes"]["B1"]["staged"] is True
    assert sf_d["nodes"]["B1"]["template_fader_db"] == pytest.approx(-0.049, abs=1e-4)
    assert sf_d["balance_validation"]["verification_boundary"] == "serialized"
    assert sf_d["balance_validation"]["dry_balance_verified"] is True

    # Corrupted 4-bus cumulative drift: each bus drifts -0.04 dB (-0.16 dB total, individually within 0.05 dB)
    rpp_out = next(out_dir.rglob("*.rpp"))
    root_bad = parse_rpp(rpp_out.read_text(encoding="utf-8"))
    for ch in root_bad.find_chunks("TRACK"):
        nline = ch.find_line("NAME")
        if nline and len(nline.tokens) >= 2 and nline.tokens[1].strip('"') in ("B1", "B2", "B3", "B4"):
            nm = nline.tokens[1].strip('"')
            set_track_fader_db(ch, float(sf_d["nodes"][nm]["recommended_fader_db"]) - 0.04)
    rpp_bad = tmp_path / "drift_4bus.rpp"
    rpp_bad.write_text(serialize_rpp(root_bad), encoding="utf-8")
    sf_drift = copy.deepcopy(sf_d)
    rep_drift = attach_export_readback_to_signal_flow("reaper", str(rpp_bad), sf_drift, leaf_uses_trim=False, tolerance_db=0.05)
    assert rep_drift is not None and rep_drift.passed is False
    assert sf_drift["balance_validation"]["verification_boundary"] == "plan"
    assert sf_drift["balance_validation"]["dry_balance_verified"] is False
    assert sf_drift["balance_validation"]["status"] == "unconverged"

    # Strict phase group serialized drift: +0.03 dB on Kick (within 0.05 dB per-control, exceeds 0.02 dB strict limit)
    root_sg = parse_rpp(rpp_out.read_text(encoding="utf-8"))
    for ch in root_sg.find_chunks("TRACK"):
        nline = ch.find_line("NAME")
        if nline and len(nline.tokens) >= 2 and nline.tokens[1].strip('"') == "Kick":
            set_track_fader_db(ch, float(sf_d["nodes"]["Kick"]["recommended_fader_db"]) + 0.03)
    rpp_sg = tmp_path / "drift_strict.rpp"
    rpp_sg.write_text(serialize_rpp(root_sg), encoding="utf-8")
    sf_sg = copy.deepcopy(sf_d)
    sf_sg["balance_validation"]["strict_group_results"] = [
        {"group_id": "Drums", "comparison_tap": "Master", "members": ["Kick", "Snare"], "status": "passed"},
    ]
    rep_sg = attach_export_readback_to_signal_flow("reaper", str(rpp_sg), sf_sg, leaf_uses_trim=False, tolerance_db=0.05)
    assert rep_sg is not None and rep_sg.passed is False
    assert sf_sg["balance_validation"]["verification_boundary"] == "plan"
    assert sf_sg["balance_validation"]["dry_balance_verified"] is False


def test_constrained_rounding_buses_into_terminal_mix_keep_path_delta_and_strict_dry_null_exact() -> None:
    """Constrained-rounding buses into terminal MIX sync path_delta intervals and strict Dry Null compensation."""
    from sessionpreplib.signal_flow import (
        LeafAudioInput,
        MixerInsert,
        MixerSession,
        MixerTrack,
        PROTOOLS_GAIN_LIMITS,
        TrimPluginInfo,
        build_signal_flow,
    )
    from sessionpreplib.signal_flow.dry_null import DryNullLimits, StrictPhaseGroupSpec

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _burst(pk_db: float, freq: float, idx_off: int) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * math.pi * freq * t)
        s[n // 4 + idx_off] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    eq = (MixerInsert(slot_index=1, plugin_name="EQ", is_active=True),)
    t_p1 = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True, 1)
    t_p2 = TrimPluginInfo("trackcontrol", "TrackControl", 0.0, -48.0, 48.0, True, False, True, 2)

    # 1. Stock constrained rounding: Bus1 (-0.04 dB) + Bus2 (0.00 dB) into MIX (prec=2) -> Master with strict group
    m_cr = MixerSession(
        tracks=(
            MixerTrack("L1a", "Audio", "Stereo", output_bus="Bus1"),
            MixerTrack("L1b", "Audio", "Stereo", output_bus="Bus1"),
            MixerTrack("L2", "Audio", "Stereo", output_bus="Bus2"),
            MixerTrack("Bus1", "Aux", "Stereo", input_bus="Bus1", output_bus="MIX", volume_db=-0.04, slot_a_trim=t_p1, inserts=eq),
            MixerTrack("Bus2", "Aux", "Stereo", input_bus="Bus2", output_bus="MIX", volume_db=0.0, slot_a_trim=t_p1, inserts=eq),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=t_p2),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_cr = build_signal_flow(
        m_cr,
        leaf_audio={
            "L1a": LeafAudioInput(_burst(-8.0, 220.0, 0), sr, 2.0, -2.0),
            "L1b": LeafAudioInput(_burst(-8.0, 260.0, 12), sr, 2.0, -2.0),
            "L2": LeafAudioInput(_burst(-14.0, 330.0, 24), sr, 8.0, -8.0),
        },
        leaf_metadata={
            "L1a": {"has_intrinsic": True, "intrinsic_gain_db": 2.0},
            "L1b": {"has_intrinsic": True, "intrinsic_gain_db": 2.0},
            "L2": {"has_intrinsic": True, "intrinsic_gain_db": 8.0},
        },
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
        strict_groups=[("PairOnBus1", ("L1a", "L1b"), "Master")],
        dry_null_specs=[StrictPhaseGroupSpec("PairOnBus1", ("L1a", "L1b"), "Master", DryNullLimits(max_residual_peak_db=-90.0))],
    )
    bv_cr = g_cr.balance_validation
    dn_cr = bv_cr["dry_null_results"][0]
    b1_nd, b2_nd, mix_nd, mst_nd = (g_cr.nodes[k] for k in ("Bus1", "Bus2", "MIX", "Master"))
    assert dn_cr["status"] == "passed" and dn_cr["exact_path_alignment"] is True
    assert dn_cr["residual_peak_db"] is None or dn_cr["residual_peak_db"] <= -120.0
    assert mix_nd.path_delta_min_db == pytest.approx(round(min(b1_nd.path_delta_min_db, b2_nd.path_delta_min_db) + mix_nd.net_gain_delta_db, 3), abs=0.005)
    assert mix_nd.path_delta_max_db == pytest.approx(round(max(b1_nd.path_delta_max_db, b2_nd.path_delta_max_db) + mix_nd.net_gain_delta_db, 3), abs=0.005)
    assert mst_nd.path_delta_min_db == mix_nd.path_delta_min_db and mst_nd.path_delta_max_db == mix_nd.path_delta_max_db
    assert bv_cr["status"] in ("verified", "converged_shifted") and bv_cr["dry_balance_verified"] is True


def test_trim_only_terminal_sub_tenth_fader_preservation_and_two_decimal_manual_overrides(tmp_path: Path) -> None:
    """Untouched trim_only terminal faders stay exact (never rewritten), and 2-decimal manual overrides stay consistent."""
    import soundfile as sf
    from sessionpreplib.config import default_config
    from sessionpreplib.daw_processors.export_readback import read_daw_export_controls
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
    from sessionpreplib.detectors import default_detectors
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors import default_processors
    from sessionpreplib.signal_flow import (
        LeafAudioInput,
        MixerSession,
        MixerTrack,
        PROTOOLS_GAIN_LIMITS,
        TrimPluginInfo,
        build_signal_flow,
    )

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _burst(pk_db: float, freq: float = 220.0) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * math.pi * freq * t)
        s[n // 4] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    trm_wide = TrimPluginInfo("trackcontrol", "TrackControl", 0.0, -48.0, 48.0, True, False, True, 2)
    trm_6 = TrimPluginInfo("trim", "Trim", 0.0, -6.0, 6.0, True, False, True, 1)

    # 1. Exact -0.04 dB untouched terminal fader keeps legal -2.01 dBFS output verified
    g_a = build_signal_flow(
        MixerSession(tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="MIX"),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Out 1-2", volume_db=-0.04, slot_a_trim=trm_wide),
        ), sample_rate=sr),
        leaf_audio={"L1": LeafAudioInput(_burst(-1.97), sr, 0.0, 0.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -1.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_a.balance_validation["dry_output_verified"] is True
    assert g_a.balance_validation["dry_output_peak_db"] == pytest.approx(-2.01, abs=0.01)
    assert "MIX" not in g_a.recommended_bus_faders()

    # 2. Exact +0.04 dB untouched terminal fader catches unsafe -1.98 dBFS output
    g_b = build_signal_flow(
        MixerSession(tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="MIX"),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Out 1-2", volume_db=0.04, slot_a_trim=trm_6),
        ), sample_rate=sr),
        leaf_audio={"L1": LeafAudioInput(_burst(3.98), sr, 0.0, 0.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 0.0, "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=False, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_b.balance_validation["dry_output_verified"] is False
    assert g_b.balance_validation["dry_output_peak_db"] == pytest.approx(-1.98, abs=0.01)

    # 3. MIX (-0.44 dB) -> Master (0.0 dB) has 0.00 dB meter jump, and 2-decimal overrides stay exact across bus kinds
    g_cd = build_signal_flow(
        MixerSession(tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="StageBus"),
            MixerTrack("StageBus", "Aux", "Stereo", input_bus="StageBus", output_bus="PassBus", slot_a_trim=trm_wide),
            MixerTrack("PassBus", "Aux", "Stereo", input_bus="PassBus", output_bus="TermMix"),
            MixerTrack("TermMix", "Aux", "Stereo", input_bus="TermMix", output_bus="Master", volume_db=-0.44, slot_a_trim=trm_wide),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ), sample_rate=sr),
        leaf_audio={"L1": LeafAudioInput(_burst(-6.0), sr, 0.0, 0.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        bus_fader_overrides={"StageBus": -1.25, "PassBus": -1.25},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS, fader_step_db=0.05,
    )
    assert g_cd.nodes["StageBus"].recommended_fader_db == pytest.approx(-1.25, abs=1e-6)
    assert g_cd.nodes["PassBus"].recommended_fader_db == pytest.approx(-1.25, abs=1e-6)
    assert g_cd.nodes["TermMix"].post_fader_peak_db == g_cd.nodes["Master"].pre_insert_peak_db
    assert "TermMix" not in g_cd.recommended_bus_faders()
    assert g_cd.nodes["StageBus"].path_delta_min_db == pytest.approx(
        g_cd.nodes["L1"].net_gain_delta_db + g_cd.nodes["StageBus"].net_gain_delta_db, abs=0.005
    )

    # 4. REAPER export preserves untouched +0.055 dB trim_only terminal MIX fader on disk
    wav = tmp_path / "Lead.wav"
    arr = _burst(-6.0)
    sf.write(wav, arr.astype(np.float32), sr, subtype="PCM_24")
    v_mix = 10.0 ** (0.055 / 20.0)
    tpl = tmp_path / "term_sub.rpp"
    tpl.write_text(
        '<REAPER_PROJECT 0.1 "7.0" 0\n  SAMPLERATE 48000 1 0\n'
        f'  <TRACK\n    NAME "MIX"\n    VOLPAN {v_mix:.8f} 0 -1 -1 1\n    ISBUS 1 1\n'
        '    <FXCHAIN\n      SHOW 0\n      BYPASS 0 0 0\n'
        '      <JS utility/volume ""\n        0.000000 12.000000 - - - - - - - - - - - - - -\n      >\n    >\n  >\n'
        '  <TRACK\n    NAME "End"\n    VOLPAN 1 0 -1 -1 1\n    ISBUS 2 -1\n    MUTE 1 0 0\n  >\n>\n',
        encoding="utf-8",
    )
    cfg = {**default_config(), "reaper_remove_empty_folders": False}
    tc = TrackContext("Lead.wav", str(wav), arr, sr, 2, len(t), "24", "PCM_24", 0.25)
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="TermFdr", transfer_manifest=[TransferEntry("Lead.wav", "Lead.wav", "Lead")])
    Pipeline(default_detectors(), default_processors(), cfg).plan(sess)
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    proc = ReaperDawProcessor(template_path=str(tpl), is_blank_project=False)
    proc.configure(cfg)
    proc.fetch(sess)
    fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {"Lead.wav": fmap["MIX"]}
    out_dir = tmp_path / "out_term"
    assert all(r.success for r in proc.transfer(sess, str(out_dir)))
    rb_f, _, _ = read_daw_export_controls("reaper", str(next(out_dir.rglob("*.rpp"))))
    assert rb_f["MIX"] == pytest.approx(0.055, abs=0.002)
    assert sess.daw_state[proc.id]["signal_flow"]["balance_validation"]["verification_boundary"] == "serialized"
