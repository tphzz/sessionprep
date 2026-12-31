"""Unit & GUI tests for Post-Fader Headroom Shift, Gain Staging IA, Schema v14 Recall, and Signal Flow transparency."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

from sessionpreplib.config import (
    FADER_REBALANCE_P95,
    classify_structured_config_change,
    default_config,
)
from sessionpreplib.fader_taper import HEADROOM_MODE_AUTO_BALANCED, HEADROOM_MODE_CUSTOM
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.reports import generate_report, save_json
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


def _make_peak_track(
    name: str,
    peak_db: float,
    *,
    rms_db: float = -22.0,
    src_tp_db: float | None = None,
    group: str = "",
    outlier_override: bool | None = None,
    classification_override: str | None = None,
) -> TrackContext:
    gov, gain_db, _ = compute_peak_capped_gain(peak_db, rms_db, -6.0, -18.0, max_gain_db=24.0)
    if classification_override == "Skip":
        gov, gain_db = "Skip", 0.0
    data: dict[str, Any] = {
        "detected_peak_db": peak_db,
        "detected_rms_db": rms_db,
        "fader_offset": 0.0 if classification_override == "Skip" else -gain_db,
        "governing": gov,
        "source_true_peak_db": peak_db + 0.1 if src_tp_db is None else src_tp_db,
    }
    tc = TrackContext(
        filename=name,
        filepath=f"/fake/{name}",
        audio_data=None,
        samplerate=48000,
        channels=2,
        total_samples=48000,
        bitdepth="24",
        subtype="PCM_24",
        duration_sec=1.0,
        group=group,
        classification_override=classification_override,
        rebalance_outlier_override=outlier_override,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", gain_db, f"Auto ({gov})" if gov != "Skip" else "Skip", gov.lower(), data,
    )
    return tc


def _build_dag_fixture(
    stem_specs: list[tuple[str, float, float, str]],
    *,
    trim_min_db: float = -48.0,
    trim_max_db: float = 48.0,
    fader_max_db: float = 12.0,
    two_bus_tiers: bool = False,
) -> tuple[
    list[str],
    list[SignalFlowEdge],
    dict[str, MixerTrack],
    dict[str, SignalFlowNode],
    dict[str, BaselineNodeMetrics],
    TrimPolicyConfig,
    HostGainLimits,
]:
    trim = TrimPluginInfo("trim", "Trim", 0.0, trim_min_db, trim_max_db, True, False, True, 1)
    ins = (MixerInsert(0, "Trim"), MixerInsert(1, "Comp"))
    tracks: dict[str, MixerTrack] = {}
    edges: list[SignalFlowEdge] = []
    folders = sorted({dst for _, _, _, dst in stem_specs})

    for i, (nm, _pk, _rms, dst) in enumerate(stem_specs):
        tracks[nm] = MixerTrack(nm, "Audio", "Stereo", i, None, False, f"B_{dst}")
        edges.append(SignalFlowEdge(nm, dst, f"B_{dst}", "main"))

    mid_buses: list[str] = []
    for j, fn in enumerate(folders):
        out_bus = f"B_STEM_{fn}" if two_bus_tiers else "B_MIX1"
        out_node = f"STEM_{fn}" if two_bus_tiers else "MIX 1"
        tracks[fn] = MixerTrack(fn, "RoutingFolder", "Stereo", 50 + j, f"B_{fn}", True, out_bus, inserts=ins, slot_a_trim=trim)
        edges.append(SignalFlowEdge(fn, out_node, out_bus, "main"))
        if two_bus_tiers:
            mid_buses.append(out_node)
            tracks[out_node] = MixerTrack(out_node, "Aux", "Stereo", 80 + j, out_bus, True, "B_MIX1", inserts=ins, slot_a_trim=trim)
            edges.append(SignalFlowEdge(out_node, "MIX 1", "B_MIX1", "main"))

    tracks["MIX 1"] = MixerTrack("MIX 1", "Aux", "Stereo", 100, "B_MIX1", True, "B_OUT", inserts=ins, slot_a_trim=trim)
    tracks["Master"] = MixerTrack("Master", "Master", "Stereo", 101, "B_OUT", True, None)
    edges.append(SignalFlowEdge("MIX 1", "Master", "B_OUT", "main"))

    order = [s[0] for s in stem_specs] + folders + mid_buses + ["MIX 1", "Master"]
    in_map: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        in_map[e.target].append(e.source)

    baseline: dict[str, BaselineNodeMetrics] = {}
    nodes: dict[str, SignalFlowNode] = {}
    for nm, pk, rms, _dst in stem_specs:
        is_nf = pk <= -70.0
        gov, g_db, _ = ("Noise Floor", 0.0, "") if is_nf else compute_peak_capped_gain(pk, rms, -6.0, -18.0, max_gain_db=24.0)
        baseline[nm] = BaselineNodeMetrics(
            nm, True, not is_nf, not is_nf, in_peak_db=pk, in_rms_db=rms, in_true_peak_db=pk + 0.15,
            out_peak_db=pk, out_rms_db=rms, out_true_peak_db=pk + 0.15, tp_verified=True,
            intrinsic_gain_db=g_db, governing=gov, classification="Noise Floor" if is_nf else gov,
            is_noise_floor=is_nf, coherent_leaf_peaks={} if is_nf else {nm: pk},
        )
        nodes[nm] = SignalFlowNode(nm, "Audio", "Stereo")

    for bn in [*folders, *mid_buses, "MIX 1", "Master"]:
        pks = [10.0 ** (baseline[u].out_peak_db / 10.0) for u in in_map[bn] if baseline[u].out_peak_db is not None and not baseline[u].is_noise_floor]
        rmss = [10.0 ** (baseline[u].out_rms_db / 10.0) for u in in_map[bn] if baseline[u].out_rms_db is not None and not baseline[u].is_noise_floor]
        in_pk = 10.0 * math.log10(sum(pks)) if pks else -90.0
        in_rms = 10.0 * math.log10(sum(rmss)) if rmss else -96.0
        gov, g_db, _ = compute_peak_capped_gain(in_pk, in_rms, -6.0, -18.0, max_gain_db=24.0)
        coh: dict[str, float] = {}
        for u in in_map[bn]:
            for k, v in baseline[u].coherent_leaf_peaks.items():
                coh[k] = max(coh.get(k, -999.0), v)
        baseline[bn] = BaselineNodeMetrics(
            bn, False, True, True, in_peak_db=in_pk, in_rms_db=in_rms, in_true_peak_db=in_pk + 0.2,
            out_peak_db=in_pk, out_rms_db=in_rms, out_true_peak_db=in_pk + 0.2, tp_verified=True,
            intrinsic_gain_db=g_db, governing=gov, classification=gov, coherent_leaf_peaks=coh,
        )
        nodes[bn] = SignalFlowNode(bn, tracks[bn].track_type, "Stereo", active_inserts=("Comp",) if bn != "Master" else ())

    policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": trim})
    limits = HostGainLimits(-144.0, fader_max_db, -48.0, 48.0, trim_min_db, trim_max_db, -136.0, -140.0)
    return order, edges, tracks, nodes, baseline, policy, limits


def test_fab_crave_you_equivalent_hot_outlier_caps_post_fader_and_compensates_downstream_bus_trim() -> None:
    """Hot +1.04 dBFS P95 outlier caps <= -1.0 dBFS post-fader while preserving To Inserts, 0.00 dB balance, and bus Trim compensation."""
    stems = [
        ("Bass_01", -6.58, -17.84, "EB"),
        ("Bass_drum_01", -3.03, -15.20, "KIK"),
        ("Break_Harm_01", -4.90, -19.08, "BG"),
        ("Ch_Harms_01", -6.41, -19.15, "BG"),
        ("Ch_Lead_01", -5.36, -20.59, "VOX"),
        ("Other_Drums_01", -3.92, -20.77, "LOP"),
        ("Preco_lead_01", -7.12, -16.48, "VOX"),
        ("Strings_01", -7.78, -18.64, "SYN"),
        ("Synths_01", -2.55, -16.85, "SYN"),
        ("Vocoder_01", +1.04, -13.77, "HIT"),
        ("Vs_harms_01", -8.78, -22.41, "BG"),
        ("Vs_Lead_01", -11.37, -21.82, "BG"),
    ]
    for ceil in (12.0, 6.0):
        order_off, edges_off, tracks_off, nodes_off, base_off, pol_off, lim_off = _build_dag_fixture(stems, fader_max_db=ceil)
        out_off = solve_dag_fader_placement(
            order_off, edges_off, tracks_off, nodes_off, base_off,
            terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
            trim_policy=pol_off, has_trim_capability=True, limits=lim_off,
            cfg=DagPlacementConfig(
                target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
                rebalance_mode=FADER_REBALANCE_P95, post_headroom_enabled=False,
            ),
        )
        order_on, edges_on, tracks_on, nodes_on, base_on, pol_on, lim_on = _build_dag_fixture(stems, fader_max_db=ceil)
        out_on = solve_dag_fader_placement(
            order_on, edges_on, tracks_on, nodes_on, base_on,
            terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
            trim_policy=pol_on, has_trim_capability=True, limits=lim_on,
            cfg=DagPlacementConfig(
                target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
                rebalance_mode=FADER_REBALANCE_P95, post_headroom_enabled=True, post_max_peak_db=-1.0,
            ),
        )
        assert out_off.feasible and out_on.feasible
        assert out_on.dry_output_verified and out_on.discrete.max_balance_spread_db <= 1e-4

        voc_on = nodes_on["Vocoder_01"]
        voc_out_pk = 1.04 + float(voc_on.clip_gain_db or 0.0) + float(voc_on.recommended_fader_db)
        assert voc_out_pk <= -1.0 + 1e-6
        if ceil == 12.0:
            # Pre-fader To Inserts target (-6.0 dBFS) stays untouched on +12 dB ceiling
            voc_ins_pk = 1.04 + float(voc_on.clip_gain_db or 0.0)
            assert voc_ins_pk == pytest.approx(-6.0, abs=0.11)

        # Post-fader headroom binding on C0 names Vocoder_01 with extra downward shift and no clamp
        b0 = out_on.post_headroom_bindings["C0"]
        assert b0["active"] is True
        assert b0["driver_node"] == "Vocoder_01"
        assert b0["extra_shift_db"] < -0.5
        assert b0["clamped"] is False
        assert b0["achieved_peak_db"] <= -1.0 + 1e-6

        # Downstream bus Slot A Trim absorbs C0's shift so bus To Inserts stays identical
        delta_c0 = out_on.cut_potentials["C0"] - out_off.cut_potentials["C0"]
        for bn in ("HIT", "VOX", "SYN"):
            trim_diff = float(nodes_on[bn].recommended_trim_db) - float(nodes_off[bn].recommended_trim_db)
            assert trim_diff == pytest.approx(-delta_c0, abs=0.15)


def test_multitier_dag_enforces_post_fader_headroom_on_every_non_terminal_cut_without_touching_master() -> None:
    """Multi-tier DAG enforces post-fader headroom independently on C0, C1, and C2 without altering terminal Master limits."""
    # Quiet individual leaves (-9.5 dBFS) that sum hot on C1 and C2 (+0.5 dBFS)
    stems = [
        (f"Drm{i}", -9.5, -21.0, "DRM") for i in range(6)
    ] + [
        (f"Vox{i}", -9.5, -21.0, "VOX") for i in range(6)
    ]
    for cap_db in (-1.0, -3.0, -6.0):
        order, edges, tracks, nodes, base, pol, lim = _build_dag_fixture(
            stems, fader_max_db=12.0, two_bus_tiers=True,
        )
        out = solve_dag_fader_placement(
            order, edges, tracks, nodes, base,
            terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
            trim_policy=pol, has_trim_capability=True, limits=lim,
            cfg=DagPlacementConfig(
                target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
                rebalance_mode=FADER_REBALANCE_P95, post_headroom_enabled=True, post_max_peak_db=cap_db,
            ),
        )
        assert out.feasible and out.dry_output_verified
        assert out.discrete.max_balance_spread_db <= 1e-4
        # Every non-terminal cut (C0, C1, C2) enforces achieved_peak_db <= cap_db
        assert {"C0", "C1", "C2"}.issubset(set(out.post_headroom_bindings))
        for cid in ("C0", "C1", "C2"):
            assert out.post_headroom_bindings[cid]["achieved_peak_db"] <= cap_db + 1e-6
        # Verify terminal MIX 1 is NOT listed as a post-fader headroom cut binding
        assert all(
            b["driver_node"] not in ("MIX 1", "Master")
            for b in out.post_headroom_bindings.values()
        )


def test_post_fader_headroom_includes_auto_and_manual_outliers_and_blocks_upward_lift_past_cap() -> None:
    """Includes P95 auto & manual outliers and prevents Huber upward centering from lifting moderate peaks past the cap."""
    # 1. Manual outlier override on a +1.5 dBFS track is still capped to <= -1.0 dBFS post-fader
    trks = [_make_peak_track(f"T{i:02d}.wav", -8.0, rms_db=-20.0) for i in range(9)] + [
        _make_peak_track("ManualOut.wav", +1.5, rms_db=-14.0, outlier_override=True),
    ]
    cfg = {
        **default_config(), "_fader_ceiling_db": 12.0,
        "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0,
    }
    sess = SessionContext(tracks=trks, output_tracks=trks, config=cfg, processors=[PeakCappedRmsProcessor()])
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    pr_out = trks[-1].processor_results["bimodal_normalize"]
    assert pr_out.data["rebalance_outlier"] is True
    assert 1.5 + pr_out.gain_db + pr_out.data["fader_offset"] <= -1.0 + 1e-6
    assert sess.gain_staging["bimodal_normalize"].post_headroom_active is True
    assert sess.gain_staging["bimodal_normalize"].post_headroom_driver == "ManualOut.wav"

    # 2. Upward-lift guard: moderate -2.0 dBFS peak on a quiet bank must not be lifted past -3.0 dBFS when cap is -3.0
    quiet_bank = [_make_peak_track(f"Q{i:02d}.wav", -16.0, rms_db=-28.0) for i in range(8)] + [
        _make_peak_track("ModPeak.wav", -2.0, rms_db=-18.0),
    ]
    cfg_lift = {
        **default_config(), "_fader_ceiling_db": 12.0,
        "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -3.0,
    }
    sess_lift = SessionContext(tracks=quiet_bank, output_tracks=quiet_bank, config=cfg_lift, processors=[PeakCappedRmsProcessor()])
    apply_group_gains(sess_lift, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    for t in quiet_bank:
        pr = t.processor_results["bimodal_normalize"]
        assert pr.data["detected_peak_db"] + pr.gain_db + pr.data["fader_offset"] <= -3.0 + 1e-6


def test_post_fader_headroom_exclusions_and_discrete_coarse_grid_flooring() -> None:
    """Excludes Skip, Noise Floor, Unity/Off, named anchor, and Custom 0 dB; floors strictly on coarse 1 dB Logic grid."""
    # 1. Skip track at +8.0 dBFS and Noise Floor track do NOT trigger post-fader shift
    trks = [
        _make_peak_track(f"Clean{i}.wav", -8.0, rms_db=-20.0) for i in range(8)
    ] + [
        _make_peak_track("HotSkip.wav", +8.0, rms_db=-10.0, classification_override="Skip"),
    ]
    cfg = {**default_config(), "_fader_ceiling_db": 12.0, "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0}
    sess = SessionContext(tracks=trks, output_tracks=trks, config=cfg, processors=[PeakCappedRmsProcessor()])
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    assert sess.gain_staging["bimodal_normalize"].post_headroom_active is False

    # 2. Named anchor suppresses post-fader shift
    hot_trks = [_make_peak_track(f"A{i}.wav", -5.0) for i in range(8)] + [_make_peak_track("HotA.wav", +2.0)]
    sess_anc = SessionContext(tracks=hot_trks, output_tracks=hot_trks, config=cfg, processors=[PeakCappedRmsProcessor()])
    apply_group_gains(sess_anc, linked_groups=set(), headroom_db=8.0, anchor="A0.wav", allow_disk_reload=False)
    assert sess_anc.gain_staging["bimodal_normalize"].post_headroom_active is False
    assert hot_trks[0].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0, abs=1e-6)

    # 3. Unity / Off modes and Custom 0.0 dB never engage post-fader shift
    for mode in (GAIN_STAGING_UNITY, GAIN_STAGING_OFF):
        t_m = [_make_peak_track("HotU.wav", +2.0)]
        s_m = SessionContext(tracks=t_m, output_tracks=t_m, config=cfg, processors=[PeakCappedRmsProcessor()], gain_staging_mode=mode)
        apply_group_gains(s_m, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
        assert s_m.gain_staging["bimodal_normalize"].post_headroom_active is False

    cfg_cz = {**cfg, "fader_headroom_mode": HEADROOM_MODE_CUSTOM, "fader_headroom_db": 0.0}
    t_cz = [_make_peak_track(f"Z{i}.wav", -5.0) for i in range(8)] + [_make_peak_track("HotZ.wav", +2.0)]
    s_cz = SessionContext(tracks=t_cz, output_tracks=t_cz, config=cfg_cz, processors=[PeakCappedRmsProcessor()])
    apply_group_gains(s_cz, linked_groups=set(), headroom_db=0.0, anchor=None, allow_disk_reload=False)
    assert s_cz.gain_staging["bimodal_normalize"].post_headroom_active is False

    # 4. Coarse 1.0 dB Logic Region Gain grid floors strictly below -1.0 dBFS post-fader peak
    stems = [(f"L{i}", -6.0, -18.0, "DRM") for i in range(8)] + [("HotL", +1.35, -14.0, "HIT")]
    order, edges, tracks, nodes, base, pol, lim = _build_dag_fixture(stems, fader_max_db=6.0)
    out = solve_dag_fader_placement(
        order, edges, tracks, nodes, base,
        terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=pol, has_trim_capability=True, limits=lim,
        cfg=DagPlacementConfig(
            target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
            rebalance_mode=FADER_REBALANCE_P95, post_headroom_enabled=True, post_max_peak_db=-1.0,
            leaf_quant_step_db=1.0, fader_step_db=0.1,
        ),
    )
    assert out.feasible and out.dry_output_verified
    hot_nd = nodes["HotL"]
    assert 1.35 + float(hot_nd.clip_gain_db or 0.0) + float(hot_nd.recommended_fader_db) <= -1.0 + 1e-6


def test_rail_conflict_relaxes_only_conflicting_cut_preserves_balance_and_discloses() -> None:
    """When post-fader headroom collides with a +12 dB Trim boost rail, fallback stays feasible, preserves balance, and discloses."""
    # QuietVox (-10 dBFS -> VOX intrinsic_gain = +4 dB) hits +12 dB Trim rail at phi_C0 = -8.0 dB.
    # ExtremeFloat (+12 dBFS) is feasible without post-fader cap (phi_C0 ~ -6 dB), but post-fader -1 dBFS cap asks for -13 dB!
    stems = [
        ("QuietVox", -10.0, -22.0, "VOX"),
        ("Bulk1", -7.0, -19.0, "DRM"),
        ("Bulk2", -6.5, -18.5, "DRM"),
        ("Bulk3", -6.0, -18.0, "DRM"),
        ("Bulk4", -5.5, -17.5, "DRM"),
        ("Bulk5", -5.0, -17.0, "DRM"),
        ("Bulk6", -7.5, -19.5, "DRM"),
        ("Bulk7", -8.0, -20.0, "DRM"),
        ("ExtremeFloat", +12.0, -10.0, "HIT"),
    ]
    order, edges, tracks, nodes, base, pol, lim = _build_dag_fixture(
        stems, trim_min_db=-12.0, trim_max_db=+12.0, fader_max_db=12.0,
    )
    out = solve_dag_fader_placement(
        order, edges, tracks, nodes, base,
        terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=pol, has_trim_capability=True, limits=lim,
        cfg=DagPlacementConfig(
            target_peak_db=-6.0, target_rms_db=-18.0, headroom_mode=HEADROOM_MODE_AUTO_BALANCED,
            rebalance_mode=FADER_REBALANCE_P95, post_headroom_enabled=True, post_max_peak_db=-1.0,
        ),
    )
    assert out.feasible is True
    assert out.dry_output_verified is True
    assert out.discrete.max_balance_spread_db <= 1e-4
    b0 = out.post_headroom_bindings["C0"]
    assert b0["clamped"] is True
    assert b0["clamped_reason"]
    assert "rail" in b0["clamped_reason"].lower() or "trim" in b0["clamped_reason"].lower()
    # Tightest feasible phi_C0 is ~ -8.0 dB so VOX hits its +12.0 dB Trim boost rail cleanly
    assert out.cut_potentials["C0"] == pytest.approx(-8.0, abs=0.25)
    assert -12.0 - 1e-5 <= float(nodes["VOX"].recommended_trim_db) <= +12.0 + 1e-5


def test_phase2_apply_group_gains_and_cli_flags_and_reports_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI --post-fader-headroom / --no-post-fader-headroom / --post-fader-max-peak-db and text/JSON reports stay in sync."""
    root_dir = Path(__file__).resolve().parents[2]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import sessionprep as cli_mod

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", str(tmp_path), "--no-post-fader-headroom", "--post-fader-max-peak-db", "-3.0"])
    ns = cli_mod.parse_arguments()
    assert ns.post_headroom_enabled is False
    assert ns.post_max_peak_db == pytest.approx(-3.0)

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", str(tmp_path), "--post-fader-headroom"])
    ns_on = cli_mod.parse_arguments()
    assert ns_on.post_headroom_enabled is True

    # Text and JSON reports expose post-fader headroom fields
    trks = [_make_peak_track(f"R{i}.wav", -5.0) for i in range(8)] + [_make_peak_track("HotRep.wav", +1.2)]
    cfg = {**default_config(), "_fader_ceiling_db": 12.0, "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0}
    sess = SessionContext(tracks=trks, output_tracks=trks, config=cfg, processors=[PeakCappedRmsProcessor()])
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    gs = sess.gain_staging["bimodal_normalize"]
    assert gs.post_headroom_active is True
    assert gs.post_headroom_driver == "HotRep.wav"
    assert gs.post_headroom_extra_shift_db < -1.0

    txt_rep = generate_report(sess, cfg, str(tmp_path / "rep.txt"), [])
    js_path = tmp_path / "rep.json"
    save_json(sess, cfg, str(js_path), [])
    js_rep = json.loads(js_path.read_text(encoding="utf-8"))
    assert "Post-fader headroom" in txt_rep or "post-fader" in txt_rep.lower()
    assert js_rep["session"]["config"]["fader_post_headroom_enabled"] is True
    assert js_rep["session"]["config"]["fader_post_max_peak_db"] == pytest.approx(-1.0)


def test_gui_gain_staging_ia_composite_section_hidden_activation_and_dirty_dot_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5-root Gain Staging IA isolates Analysis vs Gain Staging, hides retired Activation losslessly, and keeps dirty dots accurate."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox, QPushButton
    from sessionprepgui import settings
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionprepgui.prefs.dialog import PreferencesDialog
    from tests.unit.qt_helpers import dispose_window

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(settings, "get_app_dir", lambda: str(tmp_path / "appdata"))

    # 1. Preferences 5-root tree order + hidden Activation preserved losslessly across save
    cfg = settings.build_defaults()
    cfg["config_presets"]["Default"]["processors"]["bimodal_normalize"]["bimodal_normalize_enabled"] = False
    dlg = PreferencesDialog(deepcopy(cfg), initial_preset_section="processors.bimodal_normalize")
    try:
        top_labels = [dlg._preset_tree.topLevelItem(i).text(0) for i in range(dlg._preset_tree.topLevelItemCount())]
        assert top_labels == ["Analysis", "Gain Staging", "Detectors", "Corrective Processing", "DAW Processors"]
        # Legacy alias routes to Gain Staging
        assert dlg._preset_tree.currentItem() is dlg._preset_items["gain_staging"]

        gs_fields = dict(dlg._cfg_widgets["gain_staging"])
        assert "bimodal_normalize_enabled" not in gs_fields
        assert "bimodal_normalize_default" not in gs_fields
        assert {"target_rms", "target_peak", "default_gain_staging_mode", "fader_post_headroom_enabled", "fader_post_max_peak_db"}.issubset(set(gs_fields))

        # Unchecking post-fader headroom dims spinbox while keeping ? clickable
        post_cb = gs_fields["fader_post_headroom_enabled"]
        post_spin = gs_fields["fader_post_max_peak_db"]
        assert isinstance(post_cb, QCheckBox) and isinstance(post_spin, QDoubleSpinBox)
        post_cb.setChecked(False)
        assert post_spin.isEnabled() is False
        assert all(b.isEnabled() for b in post_spin.parentWidget().findChildren(QPushButton) if b.text() == "?")
        post_cb.setChecked(True)
        post_spin.setValue(-2.5)
        dlg._save_btn.click()
        assert dlg.saved
        saved = dlg.result_config()["config_presets"]["Default"]
        assert saved["processors"]["bimodal_normalize"]["bimodal_normalize_enabled"] is False
        assert saved["analysis"]["fader_post_max_peak_db"] == pytest.approx(-2.5)
    finally:
        dispose_window(dlg)

    # 2. Session Config dirty-dot isolation & per-field reset uses raw preset value
    win = SessionPrepWindow()
    try:
        win.persistence_controller.restore_session_state({
            "source_dir": str(tmp_path),
            "active_config_preset": "Default",
            "session_config": deepcopy(cfg["config_presets"]["Default"]),
            "session_config_overrides": {},
            "tracks": [],
        })
        tree = win.config_controller.session_tree
        assert [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())] == [
            "Analysis", "Gain Staging", "Detectors", "Corrective Processing", "DAW Processors",
        ]
        # Editing post-fader headroom marks ONLY Gain Staging, NOT Analysis
        gs_w = dict(win.config_controller.session_widgets["gain_staging"])
        an_w = dict(win.config_controller.session_widgets["analysis"])
        gs_w["fader_post_max_peak_db"].setValue(-3.0)
        assert not win.config_controller.session_dirty_items["gain_staging"].icon(1).isNull()
        assert win.config_controller.session_dirty_items["analysis"].icon(1).isNull()

        # Per-field reset restores -1.0 preset default and clears Gain Staging dirty dot
        win.config_controller.on_session_config_field_reset("analysis.fader_post_max_peak_db", gs_w["fader_post_max_peak_db"])
        assert gs_w["fader_post_max_peak_db"].value() == pytest.approx(-1.0)
        assert win.config_controller.session_dirty_items["gain_staging"].icon(1).isNull()

        # Editing window marks ONLY Analysis, NOT Gain Staging
        an_w["window"].setValue(600)
        assert not win.config_controller.session_dirty_items["analysis"].icon(1).isNull()
        assert win.config_controller.session_dirty_items["gain_staging"].icon(1).isNull()
    finally:
        dispose_window(win)

    # Rebalance-only classification never triggers Phase 2 reanalysis
    imp = classify_structured_config_change(
        {"analysis": {"fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0}},
        {"analysis": {"fader_post_headroom_enabled": False, "fader_post_max_peak_db": -3.0}},
    )
    assert imp.requires_phase2 is False and imp.has_rebalance_change is True


def test_schema_v14_legacy_recall_preserves_v13_faders_without_dirty_dots_and_upgrades_on_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v13 -> v14 recall disables post-fader shift silently with zero dirty dots and upgrades cleanly on edit or Revert."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sessionprepgui import settings
    from sessionprepgui.batch.manager import BatchManager
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionprepgui.session.io import (
        CURRENT_VERSION,
        LEGACY_V13_NO_POST_CAP_BASELINE,
        _migrate,
        deserialize_session_state,
        serialize_session_state,
    )
    from sessionprepgui.state import WorkspaceState
    from tests.unit.qt_helpers import dispose_window

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(settings, "get_app_dir", lambda: str(tmp_path / "appdata"))

    v13_payload = {
        "version": 13,
        "source_dir": str(tmp_path),
        "active_config_preset": "Default",
        "session_config": {"analysis": {"fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED, "fader_rebalance_mode": FADER_REBALANCE_P95}},
        "session_config_overrides": {},
        "tracks": [],
    }
    mig = _migrate(deepcopy(v13_payload))
    assert mig["version"] == CURRENT_VERSION == 14
    assert mig["rebalance_baseline"] == LEGACY_V13_NO_POST_CAP_BASELINE
    assert mig["session_config"]["analysis"]["fader_post_headroom_enabled"] is False
    assert mig["session_config_overrides"] == {}

    ws = WorkspaceState()
    ws.set_legacy_rebalance_baseline(mig["rebalance_baseline"])
    bm = BatchManager(ws.config)
    flat_gui = ws.flat_config()
    flat_bm = bm._build_rehydrated_flat_config(mig, ws.config)
    assert flat_gui["_rebalance_solver_mode"] == flat_bm["_rebalance_solver_mode"] == "v13"
    assert flat_gui["fader_post_headroom_enabled"] is False
    assert flat_bm["fader_post_headroom_enabled"] is False

    # Round-trip preserves token
    ser = serialize_session_state({
        "source_dir": str(tmp_path), "rebalance_baseline": LEGACY_V13_NO_POST_CAP_BASELINE,
        "session_config": mig["session_config"], "session_config_overrides": {}, "tracks": [],
    })
    assert deserialize_session_state(ser)["rebalance_baseline"] == LEGACY_V13_NO_POST_CAP_BASELINE

    # GUI window loads v13 session with zero dirty dots, then upgrades live on Revert to Preset
    win = SessionPrepWindow()
    try:
        win.persistence_controller.restore_session_state({
            "source_dir": str(tmp_path),
            "active_config_preset": "Default",
            "rebalance_baseline": LEGACY_V13_NO_POST_CAP_BASELINE,
            "session_config": mig["session_config"],
            "session_config_overrides": {},
            "tracks": [],
        })
        assert win.state.rebalance_baseline_token == LEGACY_V13_NO_POST_CAP_BASELINE
        assert win.state.flat_config()["fader_post_headroom_enabled"] is False
        assert win.config_controller.session_dirty_items["gain_staging"].icon(1).isNull()

        win.config_controller.on_session_config_reset()
        assert win.state.rebalance_baseline_token is None
        assert win.state.flat_config()["fader_post_headroom_enabled"] is True
    finally:
        dispose_window(win)


def _sample_post_headroom_graph() -> dict[str, Any]:
    return {
        "mode": "protools",
        "gain_mode": "clip_gain_and_fader",
        "cut_potentials": {"C0": -2.1, "C1": -2.1},
        "cut_labels": {"C0": "Audio Tracks", "C1": "Routing Folders"},
        "cut_members": {"C0": ["Vocoder_01"], "C1": ["HIT"]},
        "post_headroom_enabled": True,
        "post_max_peak_db": -1.0,
        "post_headroom_bindings": {
            "C0": {
                "cap_db": -1.0, "cap_phi_db": -2.04, "achieved_phi_db": -2.1,
                "unconstrained_phi_db": -0.4, "extra_shift_db": -1.7,
                "driver_node": "Vocoder_01", "driver_raw_peak_db": 1.04,
                "achieved_peak_db": -1.06, "active": True, "clamped": False, "clamped_reason": "",
            },
            "C1": {
                "cap_db": -1.0, "cap_phi_db": -2.04, "achieved_phi_db": -2.1,
                "unconstrained_phi_db": -2.0, "extra_shift_db": -0.1,
                "driver_node": "HIT", "driver_raw_peak_db": 1.04,
                "achieved_peak_db": -1.06, "active": True, "clamped": False, "clamped_reason": "",
            },
        },
        "balance_validation": {
            "solver_mode": "v13", "dry_balance_verified": True, "max_path_spread_db": 0.0,
            "post_headroom_enabled": True, "post_max_peak_db": -1.0,
            "post_headroom_bindings": {
                "C0": {"active": True, "extra_shift_db": -1.7, "driver_node": "Vocoder_01", "achieved_peak_db": -1.06, "cap_db": -1.0, "clamped": False, "clamped_reason": ""},
            },
            "summary": "Dry Balance Verified across 2 Cuts (0.00 dB spread)",
        },
        "edges": [{"source": "Vocoder_01", "target": "HIT", "bus": "HIT", "kind": "main"}],
        "nodes": {
            "Vocoder_01": {
                "track_name": "Vocoder_01", "track_type": "Audio", "format": "Stereo",
                "governing": "Peak", "cut_id": "C0", "out_cut_id": "C0",
                "pre_insert_peak_db": 1.04, "pre_insert_rms_db": -13.77,
                "clip_gain_db": -7.1, "pre_fader_peak_db": -6.06, "pre_fader_rms_db": -20.87,
                "recommended_fader_db": 5.0, "post_fader_peak_db": -1.06, "post_fader_rms_db": -15.87,
                "net_gain_delta_db": -2.1, "is_rebalance_outlier": True, "staged": True,
            },
            "HIT": {
                "track_name": "HIT", "track_type": "RoutingFolder", "format": "Stereo",
                "governing": "Peak", "cut_id": "C1", "in_cut_id": "C0", "out_cut_id": "C1",
                "in_cut_potential_db": -2.1, "cut_potential_db": -2.1,
                "pre_insert_peak_db": -1.06, "pre_insert_rms_db": -15.87,
                "recommended_trim_db": -5.0, "auto_trim_db": -5.0,
                "slot_a_trim_plugin": "TrackControl", "staging_strategy": "trim_and_fader",
                "pre_fader_peak_db": -6.06, "pre_fader_rms_db": -20.87,
                "recommended_fader_db": 5.0, "auto_fader_db": 5.0,
                "post_fader_peak_db": -1.06, "post_fader_rms_db": -15.87,
                "net_gain_delta_db": 0.0, "feeders": ["Vocoder_01"], "staged": True,
            },
        },
    }


def test_signal_flow_ui_post_headroom_transparency_staleness_and_yellow_graph_highlight() -> None:
    """Signal Flow surfaces upstream shift + downstream Trim compensation, triggers staleness, and highlights active Graph node in #ffe047."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.daw.capabilities import signal_flow_staleness_reasons
    from sessionprepgui.daw.signal_flow_graph_view import _ACTIVE_NODE_BG, _ACTIVE_NODE_BORDER
    from sessionprepgui.daw.signal_flow_leaf import LeafRenderContext, LeafTrackMeta
    from sessionprepgui.daw.signal_flow_node_popover import GraphNodeHoverPopover, build_graph_node_explanation
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel

    app = QApplication.instance() or QApplication([])

    # 1. Staleness detects post-fader headroom toggle and threshold edits
    base_ctx = {"gain_staging_mode": "preserve_mix", "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0}
    saved_stub = {"preview_context": base_ctx}
    reasons_off = signal_flow_staleness_reasons(saved_stub, {**base_ctx, "fader_post_headroom_enabled": False})
    reasons_db = signal_flow_staleness_reasons(saved_stub, {**base_ctx, "fader_post_max_peak_db": -2.5})
    assert "daw_config" in reasons_off
    assert "daw_config" in reasons_db

    # 2. Popover + Status Pill + Table Notes surface upstream shift, downstream Trim compensation, and rail clamp
    graph_data = _sample_post_headroom_graph()
    pill_line, _pill_col = SignalFlowPanel._v13_post_headroom_pill_line(graph_data)
    assert "Vocoder_01" in pill_line and "-1.7 dB" in pill_line

    # Clamped status line discloses rail limit
    clamped_line, _clamp_col = SignalFlowPanel._v13_post_headroom_pill_line({
        "post_headroom_enabled": True, "post_max_peak_db": -1.0,
        "post_headroom_bindings": {"C0": {"active": True, "clamped": True, "clamped_reason": "Avid Trim +12 dB rail", "driver_node": "Hot", "achieved_peak_db": 2.0, "extra_shift_db": -6.0, "cap_db": -1.0}},
    })
    assert "rail-limited" in clamped_line.lower()

    # Downstream bus hover popover explains Slot A Trim incoming C0 shift compensation
    leaf_ctx = LeafRenderContext(
        daw_mode="protools", gain_mode="clip_gain_and_fader", rms_off=0.0,
        target_pk=-6.0, staging_enabled=True, leaf_shift_db=-2.1,
        post_headroom_enabled=True, post_max_peak_db=-1.0,
        post_headroom_bindings=graph_data["post_headroom_bindings"],
    )
    bus_expl = build_graph_node_explanation("HIT", "bus", graph_data["nodes"]["HIT"], graph_data, render_ctx=leaf_ctx)
    bus_text = "\n".join(bus_expl.equation_lines)
    assert "C0" in bus_text and "Vocoder_01" in bus_text and "+1.7 dB" in bus_text
    assert "-0.1 dB" in bus_text and "C1" in bus_text

    # Leaf hover popover explains upstream C0 post-fader headroom shift
    leaf_meta = LeafTrackMeta(
        "Vocoder_01", "Vocoder_01.wav", 2, "", "HIT", True,
        planned_pre_db=-7.1, planned_fader_db=5.0, raw_peak_db=1.04, raw_rms_db=-13.77,
        rebalance_outlier=True, rebalance_auto_outlier=True,
    )
    leaf_expl = build_graph_node_explanation(
        "Vocoder_01", "leaf", graph_data["nodes"]["Vocoder_01"], graph_data,
        render_ctx=leaf_ctx, leaf_meta=leaf_meta,
    )
    assert any("Post-fader headroom" in line and "-1.7 dB" in line for line in leaf_expl.equation_lines)

    # GraphNodeHoverPopover preserves exact 1 px #3c4654 slate outer border + 3 px semantic left accent bar
    from PySide6.QtCore import QRect

    pop = GraphNodeHoverPopover()
    pop.show_for_node("HIT", bus_expl, QRect(100, 100, 120, 60))
    ss = pop.styleSheet()
    assert "#3c4654" in ss and "border-left: 3px solid" in ss and "#ffe047" not in ss
    pop.close()

    # Active Graph node uses single bright yellow #ffe047 highlight; Table renders headroom summary & legend
    assert _ACTIVE_NODE_BORDER.lower() == "#ffe047"
    assert _ACTIVE_NODE_BG.lower() == "#2d2a1a"

    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("protools", gain_mode="clip_gain_and_fader")
        panel.show_graph(graph_data, staging_enabled=True, leaf_meta={"Vocoder_01": leaf_meta})
        app.processEvents()
        hit_row = panel._row_by_node["HIT"]
        hit_notes = panel.table.item(hit_row, 10).text()
        assert "C0" in hit_notes and "headroom" in hit_notes.lower()
        from PySide6.QtWidgets import QLabel, QPushButton

        cut_texts = [btn.text() for btn in panel.graph_view.cut_legend_bar.findChildren(QPushButton)]
        assert any("-1.7 dB" in t and "headroom" in t for t in cut_texts)
        graph_labels = [lbl.text() for lbl in panel.graph_view.findChildren(QLabel)]
        assert any("Selected" in t and "#ffe047" in t.lower() for t in graph_labels)
    finally:
        panel.close()


def _build_two_branch_dag(
    pks: dict[str, float],
    *,
    trim_max_db: float = 12.0,
) -> tuple[
    list[str],
    list[SignalFlowEdge],
    dict[str, MixerTrack],
    dict[str, SignalFlowNode],
    dict[str, BaselineNodeMetrics],
    TrimPolicyConfig,
    HostGainLimits,
]:
    trim = TrimPluginInfo("trim", "Trim", 0.0, -12.0, trim_max_db, True, False, True, 1)
    ins = (MixerInsert(0, "Trim"), MixerInsert(1, "Comp"))
    tr = {
        "L1": MixerTrack("L1", "Audio", "Stereo", 0, None, False, "B_B1"),
        "L2": MixerTrack("L2", "Audio", "Stereo", 1, None, False, "B_B2"),
        "B1": MixerTrack("B1", "RoutingFolder", "Stereo", 2, "B_B1", True, "B_S1", inserts=ins, slot_a_trim=trim),
        "B2": MixerTrack("B2", "RoutingFolder", "Stereo", 3, "B_B2", True, "B_S2", inserts=ins, slot_a_trim=trim),
        "S1": MixerTrack("S1", "Aux", "Stereo", 4, "B_S1", True, "B_T1", inserts=ins, slot_a_trim=trim),
        "S2": MixerTrack("S2", "Aux", "Stereo", 5, "B_S2", True, "B_T2", inserts=ins, slot_a_trim=trim),
        "T1": MixerTrack("T1", "Aux", "Stereo", 6, "B_T1", True, "B_M1", inserts=ins, slot_a_trim=trim),
        "T2": MixerTrack("T2", "Aux", "Stereo", 7, "B_T2", True, "B_M2", inserts=ins, slot_a_trim=trim),
        "M1": MixerTrack("M1", "Master", "Stereo", 8, "B_M1", True, None),
        "M2": MixerTrack("M2", "Master", "Stereo", 9, "B_M2", True, None),
    }
    ed = [
        SignalFlowEdge("L1", "B1", "B_B1", "main"), SignalFlowEdge("L2", "B2", "B_B2", "main"),
        SignalFlowEdge("B1", "S1", "B_S1", "main"), SignalFlowEdge("B2", "S2", "B_S2", "main"),
        SignalFlowEdge("S1", "T1", "B_T1", "main"), SignalFlowEdge("S2", "T2", "B_T2", "main"),
        SignalFlowEdge("T1", "M1", "B_M1", "main"), SignalFlowEdge("T2", "M2", "B_M2", "main"),
    ]
    order = ["L1", "L2", "B1", "B2", "S1", "S2", "T1", "T2", "M1", "M2"]
    base, nds = {}, {}
    for nm in order:
        pk, rms = pks[nm], pks[nm] - 12.0
        gov, g, _ = compute_peak_capped_gain(pk, rms, -6.0, -18.0, max_gain_db=24.0)
        base[nm] = BaselineNodeMetrics(
            nm, nm in ("L1", "L2"), True, True, in_peak_db=pk, in_rms_db=rms, in_true_peak_db=pk + 0.1,
            out_peak_db=pk, out_rms_db=rms, out_true_peak_db=pk + 0.1, tp_verified=True,
            intrinsic_gain_db=g, governing=gov, classification=gov, coherent_leaf_peaks={nm: pk},
        )
        nds[nm] = SignalFlowNode(
            nm, tr[nm].track_type, "Stereo", active_inserts=("Comp",) if nm not in ("L1", "L2", "M1", "M2") else (),
        )
    pol = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": trim})
    lim = HostGainLimits(-144.0, 12.0, -48.0, 48.0, -12.0, trim_max_db, -136.0, -140.0)
    return order, ed, tr, nds, base, pol, lim


def test_rail_fallback_preserves_healthy_buses_when_sibling_has_baseline_shortfall_or_rounding() -> None:
    """Pre-existing quiet-bus shortfall or baseline bus rounding must never let post-fader headroom starve healthy sibling buses."""
    # 1. Pre-existing quiet PadBus (-26 dBFS -> +20 dB intrinsic > +12 dB Trim rail) + healthy DrumBus + HotFloat (+15 dBFS)
    stems_sf = [("QuietPad", -26.0, -38.0, "PadBus")] + [(f"Drm{i}", -6.0, -18.0, "DrumBus") for i in range(7)] + [
        ("HotFloat", +15.0, -10.0, "HitBus"),
    ]
    o1, e1, t1, n1, b1, p1, l1 = _build_dag_fixture(stems_sf, trim_min_db=-12.0, trim_max_db=+12.0, fader_max_db=12.0)
    out1 = solve_dag_fader_placement(
        o1, e1, t1, n1, b1, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=p1, has_trim_capability=True, limits=l1,
        cfg=DagPlacementConfig(post_headroom_enabled=True, post_max_peak_db=-1.0),
    )
    assert out1.feasible and out1.discrete.max_balance_spread_db <= 1e-4
    assert n1["DrumBus"].pre_fader_peak_db is not None and n1["DrumBus"].pre_fader_peak_db >= -6.35
    assert out1.discrete.node_controls["DrumBus"].quantization_attenuation_db <= 0.35
    assert out1.post_headroom_bindings["C0"]["clamped"] is True
    assert out1.post_headroom_bindings["C1"]["achieved_peak_db"] <= -1.0 + 1e-6

    # 2. Baseline 0.40 dB discrete rounding on BusA + HotC (+12 dBFS) vs +12 dB Trim rail
    stems_rnd = [("QuietA", -10.0, -22.0, "BusA"), ("HotB", +3.0, -14.0, "BusB"), ("HotC", +12.0, -10.0, "BusC")] + [
        (f"M{i}", -6.0, -18.0, "BusB") for i in range(6)
    ]
    o2, e2, t2, n2, b2, p2, l2 = _build_dag_fixture(stems_rnd, trim_min_db=-12.0, trim_max_db=+12.0, fader_max_db=12.0)
    out2 = solve_dag_fader_placement(
        o2, e2, t2, n2, b2, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=p2, has_trim_capability=True, limits=l2,
        cfg=DagPlacementConfig(post_headroom_enabled=True, post_max_peak_db=-1.0),
    )
    assert out2.feasible and out2.discrete.max_balance_spread_db <= 1e-4
    assert n2["BusA"].pre_fader_peak_db is not None and n2["BusA"].pre_fader_peak_db >= -6.6
    assert out2.post_headroom_bindings["C0"]["clamped"] is True


def test_optional_split_attribution_cross_namespace_and_independent_mandatory_caps() -> None:
    """Optional-split cuts map unconstrained references by driver node and keep independent subclass caps unclamped in fallback."""
    # 1. Cross-namespace attribution when post-fader headroom triggers optional split
    pks_2c = {"L1": -6.0, "L2": -6.0, "B1": +2.0, "B2": -10.0, "S1": -4.0, "S2": -10.0, "T1": -6.0, "T2": -6.0, "M1": -6.0, "M2": -6.0}
    o_off, e_off, t_off, n_off, b_off, p_off, l_off = _build_two_branch_dag(pks_2c)
    out_off = solve_dag_fader_placement(
        o_off, e_off, t_off, n_off, b_off, terminal_nodes={"T1", "T2"}, post_terminal_nodes=set(),
        trim_policy=p_off, has_trim_capability=True, limits=l_off,
        cfg=DagPlacementConfig(post_headroom_enabled=False),
    )
    o_on, e_on, t_on, n_on, b_on, p_on, l_on = _build_two_branch_dag(pks_2c)
    out_on = solve_dag_fader_placement(
        o_on, e_on, t_on, n_on, b_on, terminal_nodes={"T1", "T2"}, post_terminal_nodes=set(),
        trim_policy=p_on, has_trim_capability=True, limits=l_on,
        cfg=DagPlacementConfig(post_headroom_enabled=True, post_max_peak_db=-7.0),
    )
    assert out_off.optional_cuts_split is False and out_on.optional_cuts_split is True
    for cid, binfo in out_on.post_headroom_bindings.items():
        drv = binfo["driver_node"]
        off_c = next(c for c, mems in out_off.cut_members.items() if drv in mems)
        assert binfo["unconstrained_phi_db"] == pytest.approx(out_off.cut_potentials[off_c], abs=0.05), cid

    # 2. Forced optional split inside rail fallback: C0 clamps on B2 rail while B1 & B2 split cleanly to -14 dBFS
    pks_2e = {"L1": +6.0, "L2": -12.0, "B1": -8.5, "B2": -12.0, "S1": -4.0, "S2": -14.0, "T1": -6.0, "T2": -6.0, "M1": -6.0, "M2": -6.0}
    o2, e2, t2, n2, b2, p2, l2 = _build_two_branch_dag(pks_2e)
    out2 = solve_dag_fader_placement(
        o2, e2, t2, n2, b2, terminal_nodes={"T1", "T2"}, post_terminal_nodes=set(),
        trim_policy=p2, has_trim_capability=True, limits=l2,
        cfg=DagPlacementConfig(post_headroom_enabled=True, post_max_peak_db=-14.0),
    )
    assert out2.feasible and out2.optional_cuts_split is True
    assert n2["B1"].post_fader_peak_db is not None and n2["B1"].post_fader_peak_db <= -14.0 + 0.05
    assert n2["B2"].post_fader_peak_db is not None and n2["B2"].post_fader_peak_db <= -14.0 + 0.05
    assert n2["S2"].pre_fader_peak_db is not None and n2["S2"].pre_fader_peak_db >= -6.25
    assert out2.post_headroom_bindings["C0"]["clamped"] is True
    for binfo in out2.post_headroom_bindings.values():
        if binfo["driver_node"] in ("B1", "B2"):
            assert binfo["clamped"] is False


def test_reports_and_phase2_card_truth_across_all_modes_and_nonfinite_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text/JSON reports and Phase 2 cards report accurate post-fader config/attribution across all modes and reject invalid CLI values."""
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX
    from sessionpreplib.signal_flow.analysis import BalanceValidationReport, _apply_placement_extras

    for tag, gs_mode, anchor, hm_mode, hm_db, solver in (
        ("Anchor", GAIN_STAGING_PRESERVE_MIX, "T0.wav", HEADROOM_MODE_AUTO_BALANCED, 8.0, "v13"),
        ("Custom0", GAIN_STAGING_PRESERVE_MIX, None, HEADROOM_MODE_CUSTOM, 0.0, "v13"),
        ("Unity", GAIN_STAGING_UNITY, None, HEADROOM_MODE_AUTO_BALANCED, 8.0, "v13"),
        ("Off", GAIN_STAGING_OFF, None, HEADROOM_MODE_AUTO_BALANCED, 8.0, "v13"),
        ("LegacyV12", GAIN_STAGING_PRESERVE_MIX, None, HEADROOM_MODE_CUSTOM, 8.0, "legacy_v12"),
    ):
        trks = [_make_peak_track(f"T{i}.wav", -5.0 + i) for i in range(4)]
        cfg = {
            **default_config(), "fader_post_headroom_enabled": False, "fader_post_max_peak_db": -3.5,
            "fader_headroom_mode": hm_mode, "fader_headroom_db": hm_db, "_rebalance_solver_mode": solver,
        }
        sess = SessionContext(tracks=trks, output_tracks=trks, config=cfg, processors=[PeakCappedRmsProcessor()], gain_staging_mode=gs_mode)
        apply_group_gains(sess, linked_groups=set(), headroom_db=hm_db, anchor=anchor, allow_disk_reload=False)
        txt = generate_report(sess, cfg, str(tmp_path / f"{tag}.txt"), [])
        jp = tmp_path / f"{tag}.json"
        save_json(sess, cfg, str(jp), [])
        js = json.loads(jp.read_text(encoding="utf-8"))
        assert js["session"]["config"]["fader_post_headroom_enabled"] is False, tag
        assert js["session"]["config"]["fader_post_max_peak_db"] == pytest.approx(-3.5), tag
        assert "Post-Fader Headroom: off" in txt, tag

    # Active shift renders in text report, JSON post_headroom block, and Phase 2 PeakCappedRms card
    trks_act = [_make_peak_track(f"A{i}.wav", -5.0) for i in range(8)] + [_make_peak_track("VocHot.wav", +1.4)]
    cfg_act = {**default_config(), "_fader_ceiling_db": 12.0, "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0}
    proc = PeakCappedRmsProcessor()
    proc.configure(cfg_act)
    sess_act = SessionContext(tracks=trks_act, output_tracks=trks_act, config=cfg_act, processors=[proc])
    apply_group_gains(sess_act, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    txt_act = generate_report(sess_act, cfg_act, str(tmp_path / "act.txt"), [])
    jp_act = tmp_path / "act.json"
    save_json(sess_act, cfg_act, str(jp_act), [])
    js_act = json.loads(jp_act.read_text(encoding="utf-8"))
    assert "driven by VocHot.wav" in txt_act
    assert js_act["session"]["post_headroom"]["active"] is True
    assert js_act["session"]["post_headroom"]["driver"] == "VocHot.wav"
    card = proc.render_card_sections(trks_act[-1].processor_results["bimodal_normalize"], trks_act[-1], show_balance_toggle=True)
    assert "Post-fader headroom" in card.details_html and "VocHot.wav" in card.details_html

    # Non-finite guards in analysis & CLI validation
    rep = BalanceValidationReport()
    _apply_placement_extras(
        rep, {"post_max_peak_db": float("nan")},
        dry_bal_ok=True, solver_mode="v13", headroom_mode="auto_balanced",
    )
    assert rep.post_max_peak_db == -1.0
    root_dir = Path(__file__).resolve().parents[2]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import sessionprep as cli_mod

    for bad_val in ("+5.0", "-30.0", "nan"):
        monkeypatch.setattr(sys, "argv", ["sessionprep.py", str(tmp_path), "--post-fader-max-peak-db", bad_val])
        with pytest.raises(SystemExit):
            cli_mod.parse_arguments()


def test_phase3_exclusions_vca_passthrough_upward_lift_extreme_caps_and_default_on_ergonomics() -> None:
    """Phase 3 honors VCA/passthrough/upward-lift/extreme caps, ignores NaN overrides & Noise Floor, and stays mix-grade ergonomic."""
    # 1. Phase 3 exclusions (Noise Floor, pan_silent, cancellation_silent, valid bus override) + NaN override still capped + VCA
    stems = [(f"K{i}", -10.0, -22.0, "DRM") for i in range(6)] + [
        ("NF", -85.0, -96.0, "DRM"),
        ("VcaTrk", -2.0, -16.0, "HIT"),
    ]
    order, edges, tracks, nodes, base, pol, lim = _build_dag_fixture(stems, fader_max_db=12.0)
    base["VcaTrk"] = BaselineNodeMetrics(
        "VcaTrk", True, True, True, in_peak_db=-2.0, in_rms_db=-16.0, in_true_peak_db=-1.8,
        out_peak_db=+1.0, out_rms_db=-13.0, out_true_peak_db=+1.2, tp_verified=True,
        intrinsic_gain_db=-4.0, governing="Peak", classification="Peak", vca_offset_db=+3.0,
        coherent_leaf_peaks={"VcaTrk": +1.0},
    )
    # NaN bus override on HIT must NOT exclude HIT from C1 capping
    out = solve_dag_fader_placement(
        order, edges, tracks, nodes, base, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=pol, has_trim_capability=True, limits=lim,
        cfg=DagPlacementConfig(
            post_headroom_enabled=True, post_max_peak_db=-1.0,
            bus_fader_overrides={"hit": float("nan")},
        ),
    )
    assert out.feasible
    assert out.post_headroom_bindings["C0"]["driver_node"] == "VcaTrk"
    assert out.post_headroom_bindings["C0"]["achieved_peak_db"] <= -1.0 + 1e-6
    assert out.post_headroom_bindings["C1"]["achieved_peak_db"] <= -1.0 + 1e-6

    # 2. Phase 3 upward-lift cap & extreme 0.0 / -24.0 dBFS bounds
    q_stems = [(f"Q{i}", -16.0, -28.0, "DRM") for i in range(6)] + [("ModP", -2.0, -18.0, "HIT")]
    for cap_val in (-3.0, 0.0, -24.0):
        oq, eq, tq, nq, bq, pq, lq = _build_dag_fixture(q_stems, fader_max_db=12.0)
        out_q = solve_dag_fader_placement(
            oq, eq, tq, nq, bq, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
            trim_policy=pq, has_trim_capability=True, limits=lq,
            cfg=DagPlacementConfig(post_headroom_enabled=True, post_max_peak_db=cap_val),
        )
        assert out_q.feasible
        if not out_q.post_headroom_bindings["C0"]["clamped"]:
            assert out_q.post_headroom_bindings["C0"]["achieved_peak_db"] <= cap_val + 1e-6

    # 3. Default-on (+1.04 dBFS outlier) multi-tier ergonomics: all non-terminal peaks <= -1.0 and bulk faders stay centered
    mix = [(f"S{i}", -7.0 + 0.5 * i, -19.0 + 0.4 * i, "DRM" if i < 6 else "VOX") for i in range(11)] + [("Hot", +1.04, -13.8, "HIT")]
    om, em, tm, nm, bm, pm, lm = _build_dag_fixture(mix, fader_max_db=12.0)
    out_m = solve_dag_fader_placement(
        om, em, tm, nm, bm, terminal_nodes={"MIX 1"}, post_terminal_nodes=set(),
        trim_policy=pm, has_trim_capability=True, limits=lm,
        cfg=DagPlacementConfig(post_headroom_enabled=True, post_max_peak_db=-1.0),
    )
    assert out_m.feasible
    assert max(b["achieved_peak_db"] for b in out_m.post_headroom_bindings.values()) <= -1.0 + 1e-6
    bulk_fdrs = sorted(abs(float(nm[s[0]].recommended_fader_db)) for s in mix[:-1])
    assert bulk_fdrs[len(bulk_fdrs) // 2] <= 4.0


def test_downstream_bus_popover_relaxed_equation_attenuate_only_terminal_and_v13_recall_edit_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relaxed bus popovers sum identically, attenuate-only clamped terminals omit fake comp, and v13 recall stays isolated."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sessionprepgui import settings
    from sessionprepgui.daw.signal_flow_leaf import LeafRenderContext
    from sessionprepgui.daw.signal_flow_node_popover import _bus_incoming_trim_comp_lines
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel, _bus_in_cut_headroom_note
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionprepgui.session.io import LEGACY_V13_NO_POST_CAP_BASELINE
    from tests.unit.qt_helpers import dispose_window

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(settings, "get_app_dir", lambda: str(tmp_path / "appdata"))

    bindings = {
        "C0": {"active": True, "extra_shift_db": -1.7, "driver_node": "Vocoder_01", "clamped": False},
        "C1": {"active": True, "extra_shift_db": -0.5, "driver_node": "HIT", "clamped": True, "achieved_peak_db": 1.2},
    }
    ctx = LeafRenderContext(
        daw_mode="protools", gain_mode="clip_gain_and_fader", rms_off=0.0, target_pk=-6.0,
        staging_enabled=True, post_headroom_enabled=True, post_max_peak_db=-1.0,
        post_headroom_bindings=bindings,
    )
    # 1. Relaxed outlier bus: -7.1 + 2.1 + 1.5 = -3.5 dB (exact RHS sum)
    relaxed_bus = {
        "staged": True, "staging_strategy": "trim_and_fader", "in_cut_id": "C0",
        "in_cut_potential_db": -2.1, "recommended_trim_db": -3.5, "relaxation_db": 1.5,
    }
    eq = _bus_incoming_trim_comp_lines(relaxed_bus, ctx, "Slot A")
    assert eq and "base -7.1" in eq[0] and "+2.1 dB In C0 comp" in eq[0] and "+1.5 dB relax" in eq[0]

    # 2. Attenuate-only terminal bus clamped at 0.0 dB emits zero fake upward comp
    term_zero = {
        "staged": True, "staging_strategy": "trim_only", "in_cut_id": "C0",
        "in_cut_potential_db": -2.1, "recommended_trim_db": 0.0,
    }
    assert _bus_incoming_trim_comp_lines(term_zero, ctx, "Slot A") == []
    assert _bus_in_cut_headroom_note(term_zero, bindings) == ""

    # 3. Status pill reports BOTH clamped C1 and active C0 cuts together
    pill_txt, _ = SignalFlowPanel._v13_post_headroom_pill_line({
        "post_headroom_enabled": True, "post_max_peak_db": -1.0, "post_headroom_bindings": bindings,
    })
    assert "C0" in pill_txt and "C1 rail-limited" in pill_txt

    # 4. Recalled v13 session editing fader_rebalance_mode does NOT silently enable post-fader headroom
    win = SessionPrepWindow()
    try:
        win.persistence_controller.restore_session_state({
            "source_dir": str(tmp_path), "active_config_preset": "Default",
            "rebalance_baseline": LEGACY_V13_NO_POST_CAP_BASELINE,
            "session_config": {"analysis": {"fader_post_headroom_enabled": False}},
            "session_config_overrides": {}, "tracks": [],
        })
        gs_w = dict(win.config_controller.session_widgets["gain_staging"])
        reb_cb = gs_w["fader_rebalance_mode"]
        reb_cb.setCurrentIndex(reb_cb.findData("p90"))
        assert win.state.rebalance_baseline_token == LEGACY_V13_NO_POST_CAP_BASELINE
        assert win.state.flat_config()["fader_post_headroom_enabled"] is False
        # Explicitly enabling post-fader headroom upgrades cleanly to v14
        gs_w["fader_post_headroom_enabled"].setChecked(True)
        assert win.state.rebalance_baseline_token is None
        assert win.state.flat_config()["fader_post_headroom_enabled"] is True
    finally:
        dispose_window(win)


def test_optional_split_midloop_and_partial_branch_conflict_fallback_and_html_guards() -> None:
    """Mid-loop splits enforce every sibling subclass, partial branch rail conflicts decouple cleanly, and HTML/bool guards hold."""
    from sessionpreplib.reports import _safe_post_max_peak_db

    def _build_two_branch(specs: dict[str, tuple[float, float, str]]):
        order = ["L1", "L2", "B1", "B2", "S1", "S2", "T1", "T2", "M1", "M2"]
        pairs = [("L1", "B1"), ("L2", "B2"), ("B1", "S1"), ("B2", "S2"), ("S1", "T1"), ("S2", "T2"), ("T1", "M1"), ("T2", "M2")]
        edges = [SignalFlowEdge(u, v, f"BUS_{v}", "main") for u, v in pairs]
        trim = TrimPluginInfo("trim", "Trim", 0.0, -12.0, 12.0, True, False, True, 1)
        ins = (MixerInsert(0, "Trim"), MixerInsert(1, "Comp"))
        out_bus = {u: f"BUS_{v}" for u, v in pairs}
        in_bus = {v: f"BUS_{v}" for u, v in pairs}
        tracks, nodes, base = {}, {}, {}
        for idx, nm in enumerate(order):
            is_leaf, is_master = nm.startswith("L"), nm.startswith("M")
            ttype = "Audio" if is_leaf else ("Master" if is_master else "Aux")
            tracks[nm] = MixerTrack(
                nm, ttype, "Stereo", idx, in_bus.get(nm), not is_leaf, out_bus.get(nm),
                inserts=() if (is_leaf or is_master) else ins,
                slot_a_trim=None if (is_leaf or is_master) else trim,
            )
            nodes[nm] = SignalFlowNode(nm, ttype, "Stereo", active_inserts=() if (is_leaf or is_master) else ("Comp",))
            pk, rms, gov = specs[nm]
            ig = (-18.0 - rms) if gov == "RMS" else (-6.0 - pk)
            base[nm] = BaselineNodeMetrics(
                nm, is_leaf, True, True, in_peak_db=pk, in_rms_db=rms, in_true_peak_db=pk + 0.1,
                out_peak_db=pk, out_rms_db=rms, out_true_peak_db=pk + 0.1, tp_verified=True,
                intrinsic_gain_db=ig, governing=gov, classification=gov,
                coherent_leaf_peaks={nm: pk} if is_leaf else {},
            )
        pol = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": trim})
        lim = HostGainLimits(-144.0, 12.0, -48.0, 48.0, -12.0, 12.0, -136.0, -140.0)
        return order, edges, tracks, nodes, base, pol, lim

    # 1. Mid-loop optional split must still cap sibling mandatory subclass S2 to <= -10.0 dBFS
    specs_mid = {
        "L1": (+12.0, 0.0, "Peak"), "L2": (-12.0, -24.0, "Peak"),
        "B1": (0.0, -12.0, "Peak"), "B2": (-8.0, -20.0, "Peak"),
        "S1": (-3.0, -3.0, "RMS"), "S2": (-14.0, -26.0, "Peak"),
        "T1": (-4.0, -16.0, "Peak"), "T2": (-6.0, -18.0, "Peak"),
        "M1": (-6.0, -18.0, "Peak"), "M2": (-6.0, -18.0, "Peak"),
    }
    o, e, t, n, b, p, lim = _build_two_branch(specs_mid)
    r_mid = solve_dag_fader_placement(
        o, e, t, n, b, terminal_nodes={"T1", "T2"}, post_terminal_nodes={"M1", "M2"},
        trim_policy=p, has_trim_capability=True, limits=lim,
        cfg=DagPlacementConfig(rebalance_mode="p100", post_headroom_enabled=True, post_max_peak_db=-10.0),
    )
    assert r_mid.feasible and r_mid.optional_cuts_split
    assert r_mid.path_report.max_spread_db <= 1e-4
    assert float(n["S2"].post_fader_peak_db) <= -10.0 + 0.05
    assert r_mid.post_headroom_bindings["C4"]["clamped"] is False

    # 2. Partially conflicting merged preferred cut splits so unconflicted B1 hits <= -8.0 dBFS cleanly
    specs_part = {
        "L1": (-6.0, -18.0, "Peak"), "L2": (-6.0, -18.0, "Peak"),
        "B1": (+4.0, -8.0, "Peak"), "B2": (0.0, -12.0, "Peak"),
        "S1": (-4.0, -16.0, "Peak"), "S2": (-14.0, -26.0, "Peak"),
        "T1": (-6.0, -18.0, "Peak"), "T2": (-6.0, -18.0, "Peak"),
        "M1": (-6.0, -18.0, "Peak"), "M2": (-6.0, -18.0, "Peak"),
    }
    o2, e2, t2, n2, b2, p2, l2 = _build_two_branch(specs_part)
    r_part = solve_dag_fader_placement(
        o2, e2, t2, n2, b2, terminal_nodes={"T1", "T2"}, post_terminal_nodes={"M1", "M2"},
        trim_policy=p2, has_trim_capability=True, limits=l2,
        cfg=DagPlacementConfig(rebalance_mode="p100", post_headroom_enabled=True, post_max_peak_db=-8.0),
    )
    assert r_part.feasible and r_part.optional_cuts_split
    assert r_part.path_report.max_spread_db <= 1e-4
    assert float(n2["B1"].post_fader_peak_db) <= -8.0 + 0.05
    assert r_part.post_headroom_bindings["C1"]["clamped"] is False
    assert r_part.post_headroom_bindings["C2"]["clamped"] is True
    assert float(n2["S1"].pre_fader_peak_db) >= -6.25
    assert float(n2["S2"].pre_fader_peak_db) >= -6.55

    # 3. Phase 2 HTML card escapes special characters in driver filename & reports rejects bool as numeric dB
    trks_h = [_make_peak_track(f"A{i}.wav", -5.0) for i in range(8)] + [_make_peak_track("Vox & <Lead>.wav", +1.4)]
    cfg_h = {**default_config(), "_fader_ceiling_db": 12.0, "fader_post_headroom_enabled": True, "fader_post_max_peak_db": -1.0}
    proc_h = PeakCappedRmsProcessor()
    proc_h.configure(cfg_h)
    sess_h = SessionContext(tracks=trks_h, output_tracks=trks_h, config=cfg_h, processors=[proc_h])
    apply_group_gains(sess_h, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    card_h = proc_h.render_card_sections(trks_h[-1].processor_results["bimodal_normalize"], trks_h[-1], show_balance_toggle=True)
    assert "Vox &amp; &lt;Lead&gt;.wav" in card_h.details_html
    assert "Vox & <Lead>.wav" not in card_h.details_html
    assert _safe_post_max_peak_db(True) == -1.0
