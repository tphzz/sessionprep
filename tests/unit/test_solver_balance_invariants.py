"""Deterministic static scenario invariance tests for Phase 2 rebalance, coupled KKT, and Phase 3 DAG placement."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pytest

from sessionpreplib.audio import db_to_linear, measure_true_peak_db
from sessionpreplib.config import (
    FADER_REBALANCE_P90,
    FADER_REBALANCE_P95,
    FADER_REBALANCE_P100,
    default_config,
)
from sessionpreplib.fader_grid import (
    DiscreteNodeSpec,
    HostControlGrid,
    solve_discrete_host_grid,
)
from sessionpreplib.fader_taper import (
    HEADROOM_MODE_AUTO_BALANCED,
    HEADROOM_MODE_AUTO_EXTRA_ROOM,
    HEADROOM_MODE_AUTO_MAX_RES,
    HEADROOM_MODE_CUSTOM,
    huber_loss,
)
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.signal_flow.cache import clear_signal_flow_cache
from sessionpreplib.signal_flow.dag_placement import (
    BaselineNodeMetrics,
    DagPlacementConfig,
    solve_dag_fader_placement,
)
from sessionpreplib.signal_flow.math import compute_peak_capped_gain, db_to_lin
from sessionpreplib.signal_flow.models import (
    HostGainLimits,
    LeafAudioInput,
    MixerInsert,
    MixerSession,
    MixerTrack,
    SignalFlowEdge,
    SignalFlowNode,
    TrimPluginInfo,
    TrimPolicyConfig,
)
from sessionpreplib.signal_flow.solver import build_signal_flow

# ── Static DAW Profiles & Mix-Grade Target Pairs ─────────────────────────────


@dataclass(frozen=True, slots=True)
class _DawGridProfile:
    name: str
    limits: HostGainLimits
    trim_min_db: float
    trim_max_db: float
    trim_precision: int
    leaf_quant_step_db: float
    fader_step_db: float


_DAW_PROFILES: tuple[_DawGridProfile, ...] = (
    _DawGridProfile(
        "cubase_6db",
        HostGainLimits(-144.0, 6.0, -48.0, 48.0, -48.0, 48.0, -136.0, -140.0),
        -48.0, 48.0, 1, 0.0, 0.1,
    ),
    _DawGridProfile(
        "logic_rg_6db",
        HostGainLimits(-96.0, 6.0, -30.0, 30.0, -96.0, 24.0, -90.0, -96.0),
        -96.0, 24.0, 1, 1.0, 0.1,
    ),
    _DawGridProfile(
        "ardour_6db",
        HostGainLimits(-120.0, 6.0, -20.0, 20.0, -20.0, 20.0, -110.0, -118.0),
        -20.0, 20.0, 1, 0.0, 0.1,
    ),
    _DawGridProfile(
        "studiopro_10db",
        HostGainLimits(-144.0, 10.0, -48.0, 24.0, -24.0, 24.0, -136.0, -140.0),
        -24.0, 24.0, 1, 0.0, 0.1,
    ),
    _DawGridProfile(
        "protools_12db",
        HostGainLimits(-144.0, 12.0, -144.0, 36.0, -144.0, 12.0, -136.0, -140.0),
        -144.0, 12.0, 1, 0.0, 0.1,
    ),
    _DawGridProfile(
        "reaper_12db",
        HostGainLimits(-150.0, 12.0, -150.0, 24.0, -150.0, 24.0, -140.0, -145.0),
        -150.0, 24.0, 2, 0.0, 0.01,
    ),
)

_TARGET_PAIRS: tuple[tuple[float, float], ...] = (
    (-6.0, -18.0),
    (-6.0, -20.0),
    (-3.0, -14.0),
    (-8.0, -20.0),
    (-10.0, -22.0),
    (-4.0, -16.0),
)

_REBALANCE_MODES: tuple[str, ...] = (
    FADER_REBALANCE_P100,
    FADER_REBALANCE_P95,
    FADER_REBALANCE_P90,
)

_HEADROOM_PROFILES: tuple[tuple[str, float], ...] = (
    (HEADROOM_MODE_AUTO_BALANCED, 8.0),
    (HEADROOM_MODE_AUTO_EXTRA_ROOM, 8.0),
    (HEADROOM_MODE_AUTO_MAX_RES, 8.0),
    (HEADROOM_MODE_CUSTOM, 4.0),
    (HEADROOM_MODE_CUSTOM, 8.0),
    (HEADROOM_MODE_CUSTOM, 0.0),
)


@dataclass(frozen=True, slots=True)
class _StaticStemSpec:
    name: str
    peak_db: float
    rms_db: float
    tp_offset_db: float = 0.2
    group_id: str | None = None
    is_skipped: bool = False
    is_noise_floor: bool = False
    outlier_override: bool | None = None
    ref_fader_db: float = 0.0


def _build_static_archetype(kind: str) -> tuple[_StaticStemSpec, ...]:
    """Return a 100% static, deterministic multitrack stem profile covering distinct level/variance regimes."""
    if kind == "tight_low_var":
        pks = (-9.8, -9.2, -8.7, -8.3, -7.9, -7.5, -7.2, -6.9, -6.6, -6.4, -6.2, -5.9)
        crests = (11.5, 12.2, 10.8, 12.6, 11.1, 13.0, 12.0, 11.4, 12.8, 11.9, 10.5, 12.4)
        return tuple(_StaticStemSpec(f"T{i:02d}", p, p - c, 0.15) for i, (p, c) in enumerate(zip(pks, crests)))
    if kind == "wide_high_var":
        pks = (-26.0, -22.5, -19.0, -16.2, -13.5, -11.0, -8.8, -6.5, -4.8, -3.1, -1.9, -0.8, 0.1, 0.8, 1.4, -14.2)
        crests = (10.0, 14.5, 11.0, 16.0, 9.5, 13.0, 15.5, 11.5, 12.0, 14.0, 10.5, 13.5, 16.5, 11.0, 15.0, 8.5)
        return tuple(_StaticStemSpec(f"W{i:02d}", p, p - c, 0.3) for i, (p, c) in enumerate(zip(pks, crests)))
    if kind == "bimodal_quiet_loud":
        pks = (-31.5, -29.0, -27.2, -25.8, -24.5, -23.0, -3.8, -2.9, -2.1, -1.4, -0.7, -0.1)
        crests = (9.0, 10.5, 11.0, 9.5, 12.0, 10.0, 13.5, 14.0, 12.5, 15.0, 13.0, 14.5)
        return tuple(_StaticStemSpec(f"B{i:02d}", p, p - c, 0.25) for i, (p, c) in enumerate(zip(pks, crests)))
    if kind == "single_hot_outlier":
        pks = (-11.4, -9.8, -8.6, -7.8, -7.1, -6.5, -5.8, -5.1, -4.4, -3.6, -2.8, 3.4)
        crests = (10.4, 12.2, 11.8, 10.8, 9.4, 12.6, 11.2, 13.5, 12.0, 14.0, 13.2, 16.8)
        tps = (0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.2, 0.3, 0.2, 0.2, 0.3, 0.7)
        return tuple(_StaticStemSpec(f"O{i:02d}", p, p - c, tp) for i, (p, c, tp) in enumerate(zip(pks, crests, tps)))
    if kind == "multi_hot_outliers":
        pks = (
            -12.5, -11.8, -10.9, -10.2, -9.6, -9.0, -8.4, -7.9, -7.3, -6.8,
            -6.2, -5.7, -5.1, -4.6, -4.0, -3.5, -2.9, 1.8, 2.7, 3.9,
        )
        return tuple(_StaticStemSpec(f"M{i:02d}", p, p - (11.0 + (i % 5) * 1.4), 0.25 + 0.1 * (i % 3)) for i, p in enumerate(pks))
    if kind == "all_quiet_recording":
        pks = (-34.0, -32.2, -30.5, -28.8, -27.1, -25.4, -23.7, -22.0, -20.5, -19.0)
        return tuple(_StaticStemSpec(f"Q{i:02d}", p, p - (10.0 + (i % 4) * 1.5), 0.15) for i, p in enumerate(pks))
    if kind == "all_hot_brickwalled":
        pks = (-1.6, -1.2, -0.8, -0.4, 0.0, 0.3, 0.7, 1.1, 1.5, 1.9)
        return tuple(_StaticStemSpec(f"H{i:02d}", p, p - (7.5 + (i % 3) * 1.0), 0.35) for i, p in enumerate(pks))
    if kind == "mixed_peak_rms_linked":
        return (
            _StaticStemSpec("Kick", -2.5, -18.5, 0.3, group_id="Drums"),
            _StaticStemSpec("Snare", -1.2, -19.8, 0.4, group_id="Drums"),
            _StaticStemSpec("OH.L", -4.5, -17.0, 0.2, group_id="OH"),
            _StaticStemSpec("OH.R", -4.8, -17.2, 1.4, group_id="OH"),
            _StaticStemSpec("Bass", -8.2, -15.4, 0.1),
            _StaticStemSpec("Sub", -9.5, -16.0, 0.1),
            _StaticStemSpec("GtrL", -6.0, -14.8, 0.2, group_id="Gtr"),
            _StaticStemSpec("GtrR", -6.4, -15.1, 0.2, group_id="Gtr"),
            _StaticStemSpec("Keys", -7.5, -16.8, 0.15),
            _StaticStemSpec("Pad", -12.0, -19.5, 0.1),
            _StaticStemSpec("VoxLead", -3.8, -16.4, 0.25),
            _StaticStemSpec("VoxHarm", -6.6, -18.2, 0.2),
            _StaticStemSpec("Perc", -2.0, -17.5, 0.35),
            _StaticStemSpec("FXHit", 2.4, -14.2, 0.6),
        )
    # whisper_and_skip_edge
    return (
        _StaticStemSpec("Bulk0", -9.2, -20.5, 0.2),
        _StaticStemSpec("Bulk1", -8.1, -19.4, 0.2),
        _StaticStemSpec("Bulk2", -7.4, -18.8, 0.2),
        _StaticStemSpec("Bulk3", -6.3, -18.1, 0.2),
        _StaticStemSpec("Bulk4", -5.2, -17.5, 0.2),
        _StaticStemSpec("Bulk5", -4.3, -16.9, 0.2),
        _StaticStemSpec("Bulk6", -3.5, -16.2, 0.2),
        _StaticStemSpec("Bulk7", -2.9, -15.8, 0.2),
        _StaticStemSpec("Bulk8", -6.8, -19.0, 0.2),
        _StaticStemSpec("Bulk9", -5.9, -18.4, 0.2),
        _StaticStemSpec("Whisper", -48.0, -58.0, 0.1),
        _StaticStemSpec("SkipStem", -1.0, -12.0, 0.2, is_skipped=True),
        _StaticStemSpec("NoiseStem", -68.0, -76.0, 0.0, is_noise_floor=True),
        _StaticStemSpec("HotSpike", 2.6, -14.5, 0.5),
    )


_ARCHETYPES: tuple[str, ...] = (
    "tight_low_var",
    "wide_high_var",
    "bimodal_quiet_loud",
    "single_hot_outlier",
    "multi_hot_outliers",
    "all_quiet_recording",
    "all_hot_brickwalled",
    "mixed_peak_rms_linked",
    "whisper_and_skip_edge",
)


# ── Static DAG Topology Builders & Analytic Power-Sum Baseline ───────────────


def _make_trim(profile: _DawGridProfile) -> TrimPluginInfo:
    return TrimPluginInfo(
        plugin_id="trim",
        plugin_name="Pre-Gain",
        gain_db=0.0,
        min_db=profile.trim_min_db,
        max_db=profile.trim_max_db,
        is_active=True,
        is_bypassed=False,
        is_clean_donor=True,
        precision_decimals=profile.trim_precision,
    )


def _route_leaves_to_topology(
    stems: tuple[_StaticStemSpec, ...],
    topo_kind: str,
    profile: _DawGridProfile,
) -> tuple[list[str], list[SignalFlowEdge], dict[str, MixerTrack], set[str], set[str]]:
    """Build deterministic MixerTrack map, topological order, edges, terminal & post-terminal sets."""
    trim = _make_trim(profile)
    ins = (MixerInsert(0, "Pre-Gain"), MixerInsert(1, "BusComp"))
    tracks: dict[str, MixerTrack] = {}
    edges: list[SignalFlowEdge] = []
    buses: list[str] = []
    terminal: set[str] = set()
    post_term: set[str] = set()

    if topo_kind == "T1_flat_master":
        buses = ["MIX 1", "Master"]
        terminal = {"MIX 1"}
        tracks["MIX 1"] = MixerTrack("MIX 1", "Aux", "Stereo", 100, "B_MIX1", True, "B_OUT", inserts=ins, slot_a_trim=trim)
        tracks["Master"] = MixerTrack("Master", "Master", "Stereo", 101, "B_OUT", True, None)
        edges.append(SignalFlowEdge("MIX 1", "Master", "B_OUT", "main"))
        for i, s in enumerate(stems):
            tracks[s.name] = MixerTrack(s.name, "Audio", "Stereo", i, None, False, "B_MIX1", volume_db=s.ref_fader_db)
            edges.append(SignalFlowEdge(s.name, "MIX 1", "B_MIX1", "main"))
    elif topo_kind == "T2_symmetric_2tier":
        fnames = ("F_DRM", "F_BAS", "F_SYN", "F_VOX")
        buses = [*fnames, "MIX 1", "Master"]
        terminal = {"MIX 1"}
        for j, fn in enumerate(fnames):
            tracks[fn] = MixerTrack(fn, "RoutingFolder", "Stereo", 50 + j, f"B_{fn}", True, "B_MIX1", inserts=ins, slot_a_trim=trim)
            edges.append(SignalFlowEdge(fn, "MIX 1", "B_MIX1", "main"))
        tracks["MIX 1"] = MixerTrack("MIX 1", "Aux", "Stereo", 100, "B_MIX1", True, "B_OUT", inserts=ins, slot_a_trim=trim)
        tracks["Master"] = MixerTrack("Master", "Master", "Stereo", 101, "B_OUT", True, None)
        edges.append(SignalFlowEdge("MIX 1", "Master", "B_OUT", "main"))
        for i, s in enumerate(stems):
            dst = fnames[i % len(fnames)]
            tracks[s.name] = MixerTrack(s.name, "Audio", "Stereo", i, None, False, f"B_{dst}", volume_db=s.ref_fader_db)
            edges.append(SignalFlowEdge(s.name, dst, f"B_{dst}", "main"))
    elif topo_kind == "T3_asymmetric_4tier_locked":
        # Fab-Crave-style asymmetric 4-tier DAG: cBAS joins ALLDRM (mandatory locked cut) at ALLRYT
        fnames = ("KIK", "DRM", "EB", "SYN", "VOX")
        cnames = ("cKIK", "cDRM", "cBAS", "cSYN", "cVOX")
        buses = [*fnames, *cnames, "ALLDRM", "ALLRYT", "ALLMUS", "ALLVOX", "MIX 1", "MIX 2", "Master"]
        terminal = {"MIX 1"}
        post_term = {"MIX 2"}
        bus_routes = [
            ("KIK", "RoutingFolder", "cKIK", True), ("DRM", "RoutingFolder", "cDRM", True),
            ("EB", "RoutingFolder", "cBAS", True), ("SYN", "RoutingFolder", "cSYN", True),
            ("VOX", "RoutingFolder", "cVOX", True),
            ("cKIK", "Aux", "ALLDRM", True), ("cDRM", "Aux", "ALLDRM", True),
            ("cBAS", "Aux", "ALLRYT", True), ("cSYN", "Aux", "ALLMUS", True), ("cVOX", "Aux", "ALLVOX", True),
            ("ALLDRM", "Aux", "ALLRYT", True),
            ("ALLRYT", "Aux", "MIX 1", True), ("ALLMUS", "Aux", "MIX 1", True), ("ALLVOX", "Aux", "MIX 1", True),
            ("MIX 1", "Aux", "MIX 2", True), ("MIX 2", "Aux", "Master", False),
        ]
        for idx_b, (bn, bt, dst, has_t) in enumerate(bus_routes):
            tracks[bn] = MixerTrack(
                bn, bt, "Stereo", 50 + idx_b, f"B_{bn}", True, f"B_{dst}",
                inserts=ins if has_t else (), slot_a_trim=trim if has_t else None,
            )
            edges.append(SignalFlowEdge(bn, dst, f"B_{dst}", "main"))
        tracks["Master"] = MixerTrack("Master", "Master", "Stereo", 120, "B_Master", True, None)
        for i, s in enumerate(stems):
            dst = fnames[i % len(fnames)]
            tracks[s.name] = MixerTrack(s.name, "Audio", "Stereo", i, None, False, f"B_{dst}", volume_db=s.ref_fader_db)
            edges.append(SignalFlowEdge(s.name, dst, f"B_{dst}", "main"))
    else:
        # T4_bypass_diamond_and_parked: direct-to-MIX bypass + 2-tier nested + insert-free folder + parked aux
        buses = ["F_PASS", "G_SUB", "G_DEEP", "PAR_AUX", "MIX 1", "Master"]
        terminal = {"MIX 1"}
        tracks["F_PASS"] = MixerTrack("F_PASS", "RoutingFolder", "Stereo", 50, "B_FPASS", True, "B_GSUB")
        tracks["G_SUB"] = MixerTrack("G_SUB", "Aux", "Stereo", 51, "B_GSUB", True, "B_GDEEP", inserts=ins, slot_a_trim=trim)
        tracks["G_DEEP"] = MixerTrack("G_DEEP", "Aux", "Stereo", 52, "B_GDEEP", True, "B_MIX1", inserts=ins, slot_a_trim=trim)
        tracks["PAR_AUX"] = MixerTrack("PAR_AUX", "Aux", "Stereo", 53, "B_PAR", True, "B_MIX1", volume_db=-144.0)
        tracks["MIX 1"] = MixerTrack("MIX 1", "Aux", "Stereo", 100, "B_MIX1", True, "B_OUT", inserts=ins, slot_a_trim=trim)
        tracks["Master"] = MixerTrack("Master", "Master", "Stereo", 101, "B_OUT", True, None)
        for u, v, b in (
            ("F_PASS", "G_SUB", "B_GSUB"), ("G_SUB", "G_DEEP", "B_GDEEP"),
            ("G_DEEP", "MIX 1", "B_MIX1"), ("PAR_AUX", "MIX 1", "B_MIX1"), ("MIX 1", "Master", "B_OUT"),
        ):
            edges.append(SignalFlowEdge(u, v, b, "main"))
        for i, s in enumerate(stems):
            if i % 3 == 0:
                dst, bname = "MIX 1", "B_MIX1"  # direct bypass to MIX 1!
            elif i % 3 == 1:
                dst, bname = "F_PASS", "B_FPASS"
            else:
                dst, bname = "G_SUB", "B_GSUB"
            tracks[s.name] = MixerTrack(s.name, "Audio", "Stereo", i, None, False, bname, volume_db=s.ref_fader_db)
            edges.append(SignalFlowEdge(s.name, dst, bname, "main"))

    order = [s.name for s in stems] + buses
    return order, edges, tracks, terminal, post_term


def _build_analytic_baseline(
    order: list[str],
    edges: list[SignalFlowEdge],
    tracks: dict[str, MixerTrack],
    stems: tuple[_StaticStemSpec, ...],
    target_pk: float,
    target_rms: float,
    max_gain_db: float = 24.0,
) -> tuple[dict[str, BaselineNodeMetrics], dict[str, SignalFlowNode]]:
    """Build exact physically consistent baseline metrics (incoherent RSS + coherent peak upper bound)."""
    stem_by_name = {s.name: s for s in stems}
    in_edges: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        if e.kind == "main":
            in_edges[e.target].append(e.source)
    # Apply linked-group governing across leaves just like Phase 2
    leaf_raw_gains: dict[str, tuple[str, float]] = {}
    for s in stems:
        if s.is_skipped or s.is_noise_floor:
            leaf_raw_gains[s.name] = ("Skip" if s.is_skipped else "NoiseFloor", 0.0)
        else:
            gov, g, _cl = compute_peak_capped_gain(s.peak_db, s.rms_db, target_pk, target_rms, max_gain_db=max_gain_db)
            leaf_raw_gains[s.name] = (gov, g)
    by_grp: dict[str, list[_StaticStemSpec]] = {}
    for s in stems:
        if s.group_id and not s.is_skipped and not s.is_noise_floor:
            by_grp.setdefault(s.group_id, []).append(s)
    for grp_members in by_grp.values():
        min_g = min(leaf_raw_gains[m.name][1] for m in grp_members)
        for m in grp_members:
            leaf_raw_gains[m.name] = (leaf_raw_gains[m.name][0], min_g)

    baseline: dict[str, BaselineNodeMetrics] = {}
    nodes: dict[str, SignalFlowNode] = {}
    for nm in order:
        trk = tracks[nm]
        if nm in stem_by_name:
            s = stem_by_name[nm]
            gov_raw, g_db = leaf_raw_gains[nm]
            cls = "Skip" if s.is_skipped else ("Noise Floor" if s.is_noise_floor else ("Peak-Capped" if gov_raw == "Peak" else "RMS-Targeted"))
            gov = None if (s.is_skipped or s.is_noise_floor) else ("Peak" if gov_raw == "Peak" else "RMS")
            tp = s.peak_db + s.tp_offset_db
            out_pk = s.peak_db + s.ref_fader_db
            out_rms = s.rms_db + s.ref_fader_db
            out_tp = tp + s.ref_fader_db
            baseline[nm] = BaselineNodeMetrics(
                node_name=nm, is_leaf=True, is_active=True, is_audible=True,
                is_skipped=s.is_skipped, is_noise_floor=s.is_noise_floor,
                ref_pre_gain_db=0.0, ref_fader_db=s.ref_fader_db,
                in_peak_db=s.peak_db, in_rms_db=s.rms_db, in_true_peak_db=tp,
                out_peak_db=out_pk, out_rms_db=out_rms, out_true_peak_db=out_tp,
                tp_verified=True, intrinsic_gain_db=g_db, governing=gov, classification=cls,
                leaf_group_id=s.group_id, leaf_override=s.outlier_override,
                coherent_leaf_peaks={nm: s.peak_db},
            )
            nodes[nm] = SignalFlowNode(track_name=nm, track_type="Audio", format="Stereo", classification=cls, governing=gov, template_fader_db=s.ref_fader_db)
            continue

        is_parked = (trk.volume_db is not None and trk.volume_db <= -140.0)
        is_act = (not trk.is_muted) and (not trk.is_inactive) and (not is_parked)
        pk_pow, rms_pow, tp_pow = 0.0, 0.0, 0.0
        coh: dict[str, float] = {}
        ups: list[str] = []
        for src in in_edges[nm]:
            sm = baseline[src]
            if not sm.is_active or not sm.is_audible or sm.out_peak_db is None or sm.out_rms_db is None:
                continue
            ups.append(src)
            pk_lin = db_to_lin(sm.out_peak_db)
            rms_lin = db_to_lin(sm.out_rms_db)
            tp_lin = db_to_lin(sm.out_true_peak_db if sm.out_true_peak_db is not None else sm.out_peak_db)
            # RMS power sum + slightly conservative peak crest sum for realistic bus build-up
            pk_pow += pk_lin * pk_lin
            rms_pow += rms_lin * rms_lin
            tp_pow += tp_lin * tp_lin
            for lf_nm, lf_pk in sm.coherent_leaf_peaks.items():
                prev = coh.get(lf_nm)
                val = lf_pk + sm.ref_fader_db
                coh[lf_nm] = val if prev is None else max(prev, val)
        if pk_pow > 0.0 and is_act:
            in_pk = 10.0 * math.log10(pk_pow)
            in_rms = 10.0 * math.log10(rms_pow)
            in_tp = 10.0 * math.log10(tp_pow)
            gov_raw, g_db, _cl = compute_peak_capped_gain(in_pk, in_rms, target_pk, target_rms, max_gain_db=max_gain_db)
            cls = "Peak-Capped" if gov_raw == "Peak" else ("RMS-Targeted" if gov_raw == "RMS" else "Noise Floor")
            gov = "Peak" if gov_raw == "Peak" else ("RMS" if gov_raw == "RMS" else None)
            ref_fdr = float(trk.volume_db or 0.0)
            baseline[nm] = BaselineNodeMetrics(
                node_name=nm, is_leaf=False, is_active=True, is_audible=True,
                ref_pre_gain_db=0.0, ref_fader_db=ref_fdr,
                in_peak_db=in_pk, in_rms_db=in_rms, in_true_peak_db=in_tp,
                out_peak_db=in_pk + ref_fdr, out_rms_db=in_rms + ref_fdr, out_true_peak_db=in_tp + ref_fdr,
                tp_verified=True, intrinsic_gain_db=g_db, governing=gov, classification=cls,
                coherent_leaf_peaks=coh,
            )
            nodes[nm] = SignalFlowNode(
                track_name=nm, track_type=trk.track_type, format="Stereo",
                classification=cls, governing=gov, upstream_tracks=tuple(ups),
                template_fader_db=ref_fdr, active_inserts=("BusComp",) if trk.slot_a_trim else (),
            )
        else:
            baseline[nm] = BaselineNodeMetrics(node_name=nm, is_leaf=False, is_active=is_act, is_audible=False, ref_fader_db=float(trk.volume_db or 0.0))
            nodes[nm] = SignalFlowNode(
                track_name=nm, track_type=trk.track_type, format="Stereo",
                classification="Silent", is_parallel_parked=is_parked,
                template_fader_db=float(trk.volume_db or 0.0),
            )
    return baseline, nodes


def _compute_all_realized_path_deltas(
    order: list[str],
    edges: list[SignalFlowEdge],
    nodes: dict[str, SignalFlowNode],
    baseline: dict[str, BaselineNodeMetrics],
) -> tuple[dict[str, tuple[float, float]], float]:
    """Independently compute min/max realized path delta (from active leaves) at every node."""
    in_map: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        if e.kind == "main":
            in_map[e.target].append(e.source)
    intervals: dict[str, tuple[float, float]] = {}
    max_spread = 0.0
    for nm in order:
        bm = baseline[nm]
        if not bm.is_active or not bm.is_audible:
            continue
        nd = nodes[nm]
        if bm.is_leaf:
            if bm.is_skipped or bm.is_noise_floor:
                continue
            pre_act = float(nd.clip_gain_db or 0.0) + float(nd.leaf_trim_db or 0.0)
            fdr_act = float(nd.recommended_fader_db)
            d = (pre_act - bm.ref_pre_gain_db) + (fdr_act - bm.ref_fader_db)
            intervals[nm] = (d, d)
        else:
            in_ivs = [intervals[s] for s in in_map[nm] if s in intervals]
            if not in_ivs:
                continue
            lo = min(iv[0] for iv in in_ivs)
            hi = max(iv[1] for iv in in_ivs)
            max_spread = max(max_spread, hi - lo)
            pre_act = float(nd.recommended_trim_db) if nd.staged else bm.ref_pre_gain_db
            fdr_act = float(nd.recommended_fader_db) if nd.staged else bm.ref_fader_db
            local_d = (pre_act - bm.ref_pre_gain_db) + (fdr_act - bm.ref_fader_db)
            intervals[nm] = (lo + local_d, hi + local_d)
    return intervals, max_spread


# ── Suite 1: 324 Static End-to-End Coupled KKT + Discrete Host-Grid Scenarios ─


def _assert_dag_scenario_invariants(
    tag: str,
    profile: _DawGridProfile,
    stems: tuple[_StaticStemSpec, ...],
    order: list[str],
    edges: list[SignalFlowEdge],
    nodes: dict[str, SignalFlowNode],
    baseline: dict[str, BaselineNodeMetrics],
    out: Any,
) -> None:
    """Assert balance, physical rails, linked-group parity, Skip/Noise hold, and dry-output safety."""
    _ivs, max_spread = _compute_all_realized_path_deltas(order, edges, nodes, baseline)
    assert max_spread <= 0.10 + 1e-6, f"{tag}: realized balance spread {max_spread:.4f} dB > 0.10 dB"
    assert out.path_report.passed, f"{tag}: path_report failed despite feasible=True"
    if out.discrete.stage_used.startswith("exact_common_"):
        assert max_spread <= 1e-5, f"{tag}: exact_common stage had non-zero spread {max_spread:.6f} dB"

    by_grp: dict[str, list[tuple[float, float]]] = {}
    for s in stems:
        nd = nodes[s.name]
        pre_act = float(nd.clip_gain_db or 0.0) + float(nd.leaf_trim_db or 0.0)
        fdr_act = float(nd.recommended_fader_db)
        if s.is_skipped or s.is_noise_floor:
            assert abs(pre_act) <= 1e-9 and abs(fdr_act - s.ref_fader_db) <= 1e-9, f"{tag}:{s.name} held track moved"
            continue
        assert profile.limits.clip_gain_min_db - 1e-5 <= pre_act <= profile.limits.clip_gain_max_db + 1e-5, f"{tag}:{s.name} pre rail"
        assert profile.limits.fader_min_db - 1e-5 <= fdr_act <= profile.limits.fader_max_db + 1e-5, f"{tag}:{s.name} fader rail"
        if s.group_id:
            by_grp.setdefault(s.group_id, []).append((pre_act, fdr_act))
    for gid, vals in by_grp.items():
        g0, f0 = vals[0]
        for g_i, f_i in vals[1:]:
            assert abs(g_i - g0) <= 1e-5 and abs(f_i - f0) <= 1e-5, f"{tag}: linked group {gid} drifted: {vals}"

    for nm in order:
        bm, nd = baseline[nm], nodes[nm]
        if not bm.is_leaf and nd.staged:
            assert profile.trim_min_db - 1e-5 <= nd.recommended_trim_db <= profile.trim_max_db + 1e-5, f"{tag}:{nm} trim rail"
            assert profile.limits.fader_min_db - 1e-5 <= nd.recommended_fader_db <= profile.limits.fader_max_db + 1e-5, f"{tag}:{nm} bus fdr rail"
            # Verify unsaturated non-outlier stageable buses aren't starved below target pre-insert gain
            if nd.staging_strategy != "trim_only" and not nd.is_rebalance_outlier and nm in _ivs:
                in_iv = _ivs[nm]
                in_shift = in_iv[1] - ((nd.recommended_trim_db - bm.ref_pre_gain_db) + (nd.recommended_fader_db - bm.ref_fader_db))
                ideal_trim = bm.intrinsic_gain_db - in_shift
                if profile.trim_min_db + 0.2 <= ideal_trim <= profile.trim_max_db - 0.2:
                    assert nd.recommended_trim_db >= ideal_trim - max(0.25, profile.fader_step_db + 0.15), (
                        f"{tag}:{nm} bus pre-insert starved: trim={nd.recommended_trim_db:.2f} vs ideal={ideal_trim:.2f}"
                    )
    assert out.dry_output_verified, f"{tag}: feasible=True but dry_output_verified=False"
    if out.dry_output_peak_db is not None:
        assert out.dry_output_peak_db <= -2.0 + 0.02, f"{tag}: dry output peak {out.dry_output_peak_db}"
    if out.dry_output_true_peak_db is not None:
        assert out.dry_output_true_peak_db <= -1.0 + 0.02, f"{tag}: dry output TP {out.dry_output_true_peak_db}"


def test_static_end_to_end_dag_balance_invariance_matrix() -> None:
    """324 static scenarios across 6 DAW grids, 6 peak/RMS targets, 9 variance archetypes, 4 DAGs, modes & profiles."""
    topos = ("T1_flat_master", "T2_symmetric_2tier", "T3_asymmetric_4tier_locked", "T4_bypass_diamond_and_parked")
    checked = 0
    non_cz_checked = 0
    non_cz_feasible = 0

    for d_idx, profile in enumerate(_DAW_PROFILES):
        for t_idx, (target_pk, target_rms) in enumerate(_TARGET_PAIRS):
            for a_idx, arch in enumerate(_ARCHETYPES):
                sid = d_idx * 54 + t_idx * 9 + a_idx
                topo_kind = topos[sid % len(topos)]
                reb_mode = _REBALANCE_MODES[(sid // 4) % len(_REBALANCE_MODES)]
                hm_mode, hm_db = _HEADROOM_PROFILES[(sid // 12) % len(_HEADROOM_PROFILES)]
                is_custom_zero = (hm_mode == HEADROOM_MODE_CUSTOM and hm_db == 0.0)
                stems = _build_static_archetype(arch)
                order, edges, tracks, term_set, post_set = _route_leaves_to_topology(stems, topo_kind, profile)
                baseline, nodes = _build_analytic_baseline(order, edges, tracks, stems, target_pk, target_rms)
                cfg = DagPlacementConfig(
                    target_peak_db=target_pk, target_rms_db=target_rms, max_gain_db=24.0,
                    headroom_mode=hm_mode, headroom_db=hm_db, rebalance_mode=reb_mode,
                    outlier_headroom_db=2.0, outlier_relax_enabled=(((sid // 2) % 2) == 0),
                    strict_bus_relaxation=(((sid // 3) % 2) == 1),
                    stage_bus_faders=True, attenuate_only=True,
                    leaf_quant_step_db=profile.leaf_quant_step_db, fader_step_db=profile.fader_step_db,
                )
                policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(profile)})
                out = solve_dag_fader_placement(
                    order, edges, tracks, nodes, baseline,
                    terminal_nodes=term_set, post_terminal_nodes=post_set,
                    trim_policy=policy, has_trim_capability=True, limits=profile.limits, cfg=cfg,
                )
                checked += 1
                tag = f"S{sid:03d}({profile.name},{topo_kind},{arch},pk={target_pk},rms={target_rms},{reb_mode},{hm_mode}/{hm_db})"
                if not is_custom_zero:
                    non_cz_checked += 1
                if not out.feasible:
                    assert is_custom_zero, f"{tag}: unexpected infeasibility ({out.continuous.status}/{out.discrete.status}): {out.conflict_diagnostics}"
                    assert out.conflict_diagnostics, f"{tag}: infeasible without diagnostics"
                    continue
                if not is_custom_zero:
                    non_cz_feasible += 1
                _assert_dag_scenario_invariants(tag, profile, stems, order, edges, nodes, baseline, out)

    assert checked == 324
    assert non_cz_checked == 276
    assert non_cz_feasible == 276


# ── Suite 2: 216 Static Phase 2 Rebalance Balance-Invariance Scenarios ───────


def test_static_phase2_v13_rebalance_balance_invariance_matrix() -> None:
    """216 static Phase 2 apply_group_gains scenarios verifying exact gain + fader_offset parity across all tracks."""
    ceilings = (6.0, 10.0, 12.0)
    targets = ((-6.0, -18.0), (-3.0, -14.0), (-8.0, -20.0), (-10.0, -22.0))
    checked = 0
    for c_idx, ceil in enumerate(ceilings):
        for t_idx, (tpk, trms) in enumerate(targets):
            for a_idx, arch in enumerate(_ARCHETYPES):
                for m_idx in range(2):
                    sid = c_idx * 72 + t_idx * 18 + a_idx * 2 + m_idx
                    reb_mode = _REBALANCE_MODES[sid % len(_REBALANCE_MODES)]
                    hm_mode, hm_db = _HEADROOM_PROFILES[(sid // 3) % len(_HEADROOM_PROFILES)]
                    relax_on = (m_idx == 0)
                    stems = _build_static_archetype(arch)
                    tracks: list[TrackContext] = []
                    linked: set[str] = set()
                    for s in stems:
                        tc = TrackContext(f"{s.name}.wav", f"/static/{s.name}.wav", None, 48000, 2, 48000, "24", "PCM_24", 1.0, status="OK")
                        tc.group = s.group_id or ""
                        if s.group_id:
                            linked.add(s.group_id)
                        if s.is_skipped:
                            tc.classification_override = "Skip"
                            tc.processor_results["bimodal_normalize"] = ProcessorResult(
                                "bimodal_normalize", 0.0, "Skip", "skip",
                                {"fader_offset": 0.0, "detected_peak_db": s.peak_db, "detected_rms_db": s.rms_db},
                            )
                        elif s.is_noise_floor:
                            tc.processor_results["bimodal_normalize"] = ProcessorResult(
                                "bimodal_normalize", 0.0, "Noise Floor", "noise_floor",
                                {"fader_offset": 0.0, "detected_peak_db": s.peak_db, "detected_rms_db": s.rms_db},
                            )
                        else:
                            gov, g_db, _cl = compute_peak_capped_gain(s.peak_db, s.rms_db, tpk, trms, max_gain_db=24.0)
                            tc.processor_results["bimodal_normalize"] = ProcessorResult(
                                "bimodal_normalize", g_db, f"Auto ({gov})", gov.lower(),
                                {
                                    "fader_offset": -g_db,
                                    "detected_peak_db": s.peak_db,
                                    "detected_rms_db": s.rms_db,
                                    "source_true_peak_db": s.peak_db + s.tp_offset_db,
                                    "governing": gov,
                                },
                            )
                        tracks.append(tc)

                    cfg = {
                        **default_config(),
                        "_fader_ceiling_db": ceil,
                        "target_peak": tpk,
                        "target_rms": trms,
                        "fader_headroom_mode": hm_mode,
                        "fader_headroom_db": hm_db,
                        "fader_rebalance_mode": reb_mode,
                        "fader_rebalance_outlier_relax": relax_on,
                    }
                    sess = SessionContext(
                        tracks=tracks, output_tracks=tracks, config=cfg,
                        processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
                    )
                    apply_group_gains(sess, linked_groups=linked, headroom_db=hm_db, anchor=None, allow_disk_reload=False)
                    checked += 1

                    # Hard invariant: gain_db + fader_offset MUST be identical across all active tracks!
                    reposition_enabled = not (hm_mode == HEADROOM_MODE_CUSTOM and hm_db == 0.0)
                    active_nets: list[float] = []
                    grp_controls: dict[str, list[tuple[float, float]]] = {}
                    for tc, s in zip(tracks, stems):
                        pr = tc.processor_results["bimodal_normalize"]
                        fdr = float(pr.data["fader_offset"])
                        if s.is_skipped or s.is_noise_floor:
                            assert pr.gain_db == 0.0 and fdr == 0.0
                            continue
                        active_nets.append(float(pr.gain_db) + fdr)
                        if reposition_enabled:
                            assert fdr <= ceil + 1e-6, f"S{sid}: {s.name} fader {fdr} > ceiling {ceil}"
                        if s.group_id:
                            grp_controls.setdefault(s.group_id, []).append((float(pr.gain_db), fdr))
                    assert (max(active_nets) - min(active_nets)) <= 1e-6, (
                        f"S{sid}({arch},ceil={ceil},pk={tpk},rms={trms},{reb_mode},{hm_mode}): "
                        f"Phase 2 balance broken! spread={max(active_nets) - min(active_nets):.6f} dB"
                    )
                    for gid, pairs in grp_controls.items():
                        for g_i, f_i in pairs[1:]:
                            assert abs(g_i - pairs[0][0]) <= 1e-6 and abs(f_i - pairs[0][1]) <= 1e-6, f"S{sid}: group {gid} drift"
    assert checked == 216


# ── Suite 3: 36 Full Audio-Waveform End-to-End Dry-Null Scenarios ────────────


def _synth_deterministic_stem(
    sr: int,
    n_samples: int,
    freq_hz: float,
    peak_db: float,
    crest_db: float,
    *,
    add_isp: bool = False,
) -> np.ndarray:
    """Synthesize a deterministic stereo audio stem with exact controlled peak, RMS crest, and optional ISP."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    # Base sustained harmonic body + localized deterministic transient pulse for desired crest factor
    body_rms_db = peak_db - crest_db
    body_amp = db_to_linear(body_rms_db + 3.0103)
    l_ch = body_amp * (0.75 * np.sin(2.0 * np.pi * freq_hz * t) + 0.25 * np.sin(2.0 * np.pi * (freq_hz * 1.5) * t + 0.4))
    r_ch = body_amp * (0.75 * np.sin(2.0 * np.pi * (freq_hz * 1.003) * t + 0.7) + 0.25 * np.sin(2.0 * np.pi * (freq_hz * 1.5) * t + 1.1))
    pk_lin = db_to_linear(peak_db)
    pos = n_samples // 3
    if add_isp:
        # Quarter-Nyquist phase-45 deg burst creates real +3 dB inter-sample peak above sample peak
        k = np.arange(64, dtype=np.float64)
        burst = np.sin(0.5 * np.pi * k + 0.25 * np.pi) / math.sin(0.25 * np.pi) * (pk_lin * 0.99)
        l_ch[pos : pos + 64] = burst
        r_ch[pos : pos + 64] = burst * 0.92
    else:
        k = np.arange(32, dtype=np.float64)
        env = np.exp(-k / 6.0) * np.cos(2.0 * np.pi * 0.08 * k)
        env = env / max(float(np.max(np.abs(env))), 1e-12) * pk_lin
        l_ch[pos : pos + 32] = env
        r_ch[pos : pos + 32] = env * 0.95
    cur_pk = float(np.max(np.abs(np.column_stack((l_ch, r_ch)))))
    if cur_pk > 0.0:
        scale = pk_lin / cur_pk
        l_ch *= scale
        r_ch *= scale
    return np.column_stack((l_ch, r_ch)).astype(np.float64)


def _simulate_independent_waveform_mix(
    order: list[str],
    edges: list[SignalFlowEdge],
    leaf_audio: dict[str, np.ndarray],
    node_gains_db: dict[str, float],
    n_samples: int,
) -> np.ndarray:
    """Independently propagate float64 waveforms through the DAG applying exact node gains."""
    in_map: dict[str, list[str]] = {n: [] for n in order}
    for e in edges:
        if e.kind == "main":
            in_map[e.target].append(e.source)
    bufs: dict[str, np.ndarray] = {}
    for nm in order:
        if nm in leaf_audio:
            sig = leaf_audio[nm]
        else:
            sig = np.zeros((n_samples, 2), dtype=np.float64)
            for src in in_map[nm]:
                if src in bufs:
                    sig = sig + bufs[src]
        g = node_gains_db.get(nm, 0.0)
        bufs[nm] = sig * (0.0 if g <= -140.0 else db_to_linear(g))
    return bufs["Master"]


def _run_waveform_dry_null_case(
    sid: int,
    profile: _DawGridProfile,
    arch: str,
    topo_kind: str,
    stems: tuple[_StaticStemSpec, ...],
    wavs: dict[str, np.ndarray],
    sr: int,
    n_samples: int,
) -> bool:
    """Execute real Phase 2 + Phase 3 streaming solver on audio and verify float64 Master dry-null."""
    target_pk, target_rms = _TARGET_PAIRS[sid % len(_TARGET_PAIRS)]
    reb_mode = _REBALANCE_MODES[sid % len(_REBALANCE_MODES)]
    hm_mode, hm_db = _HEADROOM_PROFILES[sid % len(_HEADROOM_PROFILES)]
    is_custom_zero = (hm_mode == HEADROOM_MODE_CUSTOM and hm_db == 0.0)

    cfg: dict[str, Any] = {
        **default_config(),
        "_fader_ceiling_db": profile.limits.fader_max_db,
        "target_peak": target_pk, "target_rms": target_rms, "window": 100,
        "fader_headroom_mode": hm_mode, "fader_headroom_db": hm_db,
        "fader_rebalance_mode": reb_mode, "fader_rebalance_outlier_relax": True,
    }
    tracks_ctx: list[TrackContext] = []
    linked: set[str] = set()
    for s in stems:
        tc = TrackContext(f"{s.name}.wav", f"/mem/{s.name}.wav", wavs[s.name], sr, 2, n_samples, "32", "FLOAT", n_samples / sr, status="OK")
        tc.group = s.group_id or ""
        if s.group_id:
            linked.add(s.group_id)
        tracks_ctx.append(tc)
    sess = SessionContext(tracks=tracks_ctx, output_tracks=tracks_ctx, config=cfg, processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX)
    Pipeline([], [PeakCappedRmsProcessor()], cfg, max_workers=1).plan(sess)
    if linked:
        apply_group_gains(sess, linked_groups=linked, headroom_db=hm_db, anchor=None, allow_disk_reload=False)

    order, edges, m_tracks, _term, _post = _route_leaves_to_topology(stems, topo_kind, profile)
    policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(profile)})
    mixer = MixerSession(sample_rate=sr, tracks=tuple(m_tracks[n] for n in order), trim_policy=policy)
    leaf_inputs: dict[str, LeafAudioInput] = {}
    leaf_meta: dict[str, dict[str, Any]] = {}
    for tc, s in zip(tracks_ctx, stems):
        pr = tc.processor_results["bimodal_normalize"]
        leaf_inputs[s.name] = LeafAudioInput(
            wavs[s.name], sr, clip_gain_db=float(pr.gain_db), fader_db=float(pr.data["fader_offset"]) + s.ref_fader_db,
        )
        leaf_meta[s.name] = {"leaf_group_id": s.group_id, "source_true_peak_db": measure_true_peak_db(wavs[s.name], sr)}
    graph = build_signal_flow(
        mixer, leaf_inputs, cfg,
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True,
        strict_slot_a=False, host_limits=profile.limits,
        leaf_metadata=leaf_meta, leaf_quant_step_db=profile.leaf_quant_step_db, fader_step_db=profile.fader_step_db,
    )
    bv = graph.balance_validation
    if not bv.get("dry_balance_verified") or bv.get("status") in ("unconverged", "error"):
        assert is_custom_zero, f"W{sid:02d}({profile.name},{topo_kind},{arch}): unexpected non-custom-zero rejection: {bv}"
        assert bv.get("conflict_diagnostics") or bv.get("status") == "unconverged"
        return False

    raw_gains = {n: float(m_tracks[n].volume_db or 0.0) for n in order}
    staged_gains: dict[str, float] = {}
    for n in order:
        nd = graph.nodes[n]
        if m_tracks[n].track_type == "Audio":
            staged_gains[n] = float(nd.clip_gain_db or 0.0) + float(nd.leaf_trim_db or 0.0) + float(nd.recommended_fader_db)
        elif nd.staged:
            staged_gains[n] = float(nd.recommended_trim_db) + float(nd.recommended_fader_db)
        else:
            staged_gains[n] = float(m_tracks[n].volume_db or 0.0)
    raw_mix = _simulate_independent_waveform_mix(order, edges, wavs, raw_gains, n_samples)
    staged_mix = _simulate_independent_waveform_mix(order, edges, wavs, staged_gains, n_samples)
    raw_energy = float(np.sum(raw_mix * raw_mix))
    assert raw_energy > 0.0
    alpha = float(np.sum(staged_mix * raw_mix) / raw_energy)
    assert alpha > 0.0
    residual = staged_mix - alpha * raw_mix
    rel_null_db = (
        10.0 * math.log10(max(float(np.mean(residual * residual)), 1e-30))
        - 10.0 * math.log10(max(float(np.mean(staged_mix * staged_mix)), 1e-30))
    )
    max_spread = float(bv.get("max_balance_spread_db") or 0.0)
    limit_null_db = -100.0 if max_spread <= 1e-5 else -36.0
    assert rel_null_db <= limit_null_db, (
        f"W{sid:02d}({profile.name},{topo_kind},{arch},pk={target_pk},rms={target_rms}): "
        f"DRY MIX BALANCE BROKEN! rel_null={rel_null_db:.2f} dB (limit {limit_null_db:.1f} dB, spread={max_spread:.4f})"
    )
    # §2.11 declared-gain verification: least-squares alpha MUST agree with the solver's Master cumulative path delta
    master_iv = bv.get("node_out_intervals", {}).get("Master")
    if isinstance(master_iv, (list, tuple)) and len(master_iv) == 2:
        alpha_db = 20.0 * math.log10(alpha)
        assert float(master_iv[0]) - 0.05 <= alpha_db <= float(master_iv[1]) + 0.05, (
            f"W{sid:02d}: waveform gain {alpha_db:.3f} dB outside declared Master interval {master_iv}"
        )
    return True


def test_static_audio_waveform_dry_null_across_daws_targets_and_dags() -> None:
    """36 full-pipeline audio waveform scenarios verifying staged Master nulls to scalar-shifted raw dry Master."""
    clear_signal_flow_cache()
    sr = 48000
    n_samples = sr // 4
    topos = ("T2_symmetric_2tier", "T3_asymmetric_4tier_locked", "T4_bypass_diamond_and_parked")
    archs = ("tight_low_var", "wide_high_var", "single_hot_outlier", "mixed_peak_rms_linked", "all_quiet_recording", "all_hot_brickwalled")

    audio_by_arch: dict[str, tuple[tuple[_StaticStemSpec, ...], dict[str, np.ndarray]]] = {}
    for a_i, arch in enumerate(archs):
        base_stems = _build_static_archetype(arch)
        # Include non-zero template reference fader on the first stem of alternating archetypes
        stems = tuple(
            _StaticStemSpec(
                s.name, s.peak_db, s.rms_db, s.tp_offset_db, s.group_id, s.is_skipped, s.is_noise_floor,
                s.outlier_override, ref_fader_db=(-2.5 if (i == 0 and a_i % 2 == 1) else s.ref_fader_db),
            )
            for i, s in enumerate(base_stems)
        )
        wavs = {
            s.name: _synth_deterministic_stem(
                sr, n_samples, 110.0 + 43.0 * i + 7.0 * a_i, s.peak_db, max(6.0, s.peak_db - s.rms_db),
                add_isp=(s.tp_offset_db >= 0.5),
            )
            for i, s in enumerate(stems)
        }
        audio_by_arch[arch] = (stems, wavs)

    checked = 0
    verified = 0
    for d_idx, profile in enumerate(_DAW_PROFILES):
        for s_idx in range(6):
            sid = d_idx * 6 + s_idx
            stems, wavs = audio_by_arch[archs[s_idx]]
            if _run_waveform_dry_null_case(sid, profile, archs[s_idx], topos[sid % len(topos)], stems, wavs, sr, n_samples):
                verified += 1
            checked += 1
    assert checked == 36
    assert verified >= 30
    clear_signal_flow_cache()


# ── Suite 4: 96 Static Pruned vs. Unpruned Branch-and-Bound Parity Checks ────


def test_static_discrete_branch_and_bound_matches_unpruned_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """96 static multi-cut problems prove _is_partial_cut_pruned never drops the optimal discrete solution."""
    import sessionpreplib.fader_grid as fg

    g_fine = HostControlGrid(-48.0, 48.0, 1, 10)
    g_int = HostControlGrid(-30.0, 30.0, 1, 1)
    f_6 = HostControlGrid(-96.0, 6.0, 1, 10)
    f_12 = HostControlGrid(-144.0, 12.0, 1, 10)

    checked = 0
    for idx in range(96):
        ceil = 6.0 if (idx % 2 == 0) else 12.0
        f_grid = f_6 if ceil == 6.0 else f_12
        p_grid = g_int if (idx % 4 == 3) else g_fine
        pref = 2.4 if ceil == 6.0 else 4.8
        # Deterministic raw fader spreads across 3 leaves + 2 intermediate buses + 1 stem bus (3 cuts: C0, C1, C2)
        base_shift = -3.0 + (idx % 7) * 0.9
        spread = 1.2 + ((idx // 7) % 5) * 1.6
        out_boost = 0.0 if (idx % 3 == 0) else (3.5 + (idx % 4) * 0.8)
        b_l0 = -(base_shift - spread)
        b_l1 = -(base_shift)
        b_l2 = -(base_shift + spread + out_boost)
        b_b0 = -(-1.5 + (idx % 5) * 0.7)
        b_b1 = -(0.5 - (idx % 4) * 0.6)
        b_s0 = -(-0.8 + (idx % 3) * 0.9)
        rel_l2 = 1.5 if out_boost > 0.0 else 0.0
        anchor_c0 = (round(-base_shift, 1) if (idx % 8 == 5) else None)
        anchors = {0: anchor_c0} if anchor_c0 is not None else None

        return_to_c0 = (idx % 2 == 1)
        s0_out = 0 if return_to_c0 else 2
        specs = [
            DiscreteNodeSpec("L0", None, 0, None, 0, 0.0, 0.0, b_l0, -b_l0, ceil, p_grid, f_grid, pref, 0.0),
            DiscreteNodeSpec("L1", None, 0, None, 0, 0.0, 0.0, b_l1, -b_l1, ceil, p_grid, f_grid, pref, 0.0),
            DiscreteNodeSpec("L2", None, 0, None, 0, 0.0, 0.0, b_l2, -b_l2, ceil, p_grid, f_grid, pref + (1.6 if out_boost > 0 else 0.0), rel_l2, scoring=(out_boost == 0.0)),
            DiscreteNodeSpec("B0", 0, 1, 0, 1, 0.0, 0.0, b_b0, -b_b0, ceil, g_fine, f_grid, pref, 0.0),
            DiscreteNodeSpec("B1", 0, 1, 0, 1, 0.0, 0.0, b_b1, -b_b1, ceil, g_fine, f_grid, pref, 0.0),
            DiscreteNodeSpec("S0", 1, s0_out, 1, s0_out, 0.0, 0.0, b_s0, -b_s0, ceil, g_fine, f_grid, pref, 0.0),
        ]
        edges = [("L0", "B0"), ("L1", "B0"), ("L2", "B1"), ("B0", "S0"), ("B1", "S0")]
        if return_to_c0:
            edges = [("L0", "B0"), ("L1", "B1"), ("B0", "S0"), ("B1", "S0"), ("S0", "MIX"), ("L2", "MIX")]
            order = ["L0", "L1", "L2", "B0", "B1", "S0", "MIX"]
            cont = {0: round(base_shift * -0.5, 2), 1: round(base_shift * -0.3, 2)}
        else:
            order = ["L0", "L1", "L2", "B0", "B1", "S0"]
            cont = {0: round(base_shift * -0.5, 2), 1: round(base_shift * -0.3, 2), 2: round(base_shift * -0.2, 2)}

        pruned = solve_discrete_host_grid(
            specs, edges, leaves=["L0", "L1", "L2"], topological_order=order,
            continuous_potentials=cont, cut_anchors=anchors, max_states=1500,
        )
        orig_prune = fg._is_partial_cut_pruned
        monkeypatch.setattr(fg, "_is_partial_cut_pruned", lambda *_a, **_kw: False)
        try:
            unpruned = solve_discrete_host_grid(
                specs, edges, leaves=["L0", "L1", "L2"], topological_order=order,
                continuous_potentials=cont, cut_anchors=anchors, max_states=4000,
            )
        finally:
            monkeypatch.setattr(fg, "_is_partial_cut_pruned", orig_prune)

        checked += 1
        assert pruned.status == unpruned.status, f"P{idx:02d}: status mismatch {pruned.status} vs {unpruned.status}"
        if pruned.status == "verified" and pruned.stage_used == unpruned.stage_used:
            p_loss = sum(huber_loss(s.raw_fader_db + pruned.cut_targets_db[s.out_cut], s.ceiling_db) for s in specs if s.scoring)
            u_loss = sum(huber_loss(s.raw_fader_db + unpruned.cut_targets_db[s.out_cut], s.ceiling_db) for s in specs if s.scoring)
            assert pruned.total_ride_room_shortfall_db <= unpruned.total_ride_room_shortfall_db + 1e-6
            assert pruned.max_balance_spread_db <= unpruned.max_balance_spread_db + 1e-6
            if abs(pruned.total_ride_room_shortfall_db - unpruned.total_ride_room_shortfall_db) <= 1e-6:
                assert p_loss <= u_loss + 1e-5, f"P{idx:02d}: pruned loss {p_loss:.6f} > unpruned {u_loss:.6f}"
    assert checked == 96


# ── Suite 5: Static Known Edge Cases (Anchors, Manual Overrides, Extreme Crest)


def test_static_known_edge_cases_preserve_balance_and_safety() -> None:
    """Explicit static edge-case matrix: anchors (feasible & impossible), manual flips, extreme crest, and solver bug regressions."""
    profile_cb, profile_lg, profile_pt = _DAW_PROFILES[0], _DAW_PROFILES[1], _DAW_PROFILES[4]

    # 1. Feasible named anchors pinned at 0.0 dB across 4-tier asymmetric DAG + impossible Logic anchors failing closed
    for prof, anchor_leaf, (tpk, trms), exp_feas in (
        (profile_cb, "O05", (-6.0, -18.0), True),
        (profile_pt, "O05", (-10.0, -22.0), True),
        (profile_lg, "O08", (-6.0, -18.0), True),
        (profile_lg, "O05", (-6.0, -18.0), False),  # 1 dB Logic grid floors O11 -5.4->-6.0 dB (max 0.0 < +0.5 anchor band)
        (profile_lg, "O05", (-3.0, -14.0), False),  # O05 anchor (+3.5 dB cut) overflows O11 (+3.4 dBFS) on +6 dB Logic rail
    ):
        stems = _build_static_archetype("single_hot_outlier")
        order, edges, tracks, term_set, post_set = _route_leaves_to_topology(stems, "T3_asymmetric_4tier_locked", prof)
        baseline, nodes = _build_analytic_baseline(order, edges, tracks, stems, tpk, trms)
        cfg = DagPlacementConfig(
            target_peak_db=tpk, target_rms_db=trms, named_anchor_leaf=anchor_leaf,
            leaf_quant_step_db=prof.leaf_quant_step_db, fader_step_db=prof.fader_step_db,
        )
        policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(prof)})
        out = solve_dag_fader_placement(
            order, edges, tracks, nodes, baseline,
            terminal_nodes=term_set, post_terminal_nodes=post_set,
            trim_policy=policy, has_trim_capability=True, limits=prof.limits, cfg=cfg,
        )
        assert out.feasible is exp_feas
        if exp_feas:
            assert abs(nodes[anchor_leaf].recommended_fader_db) <= (0.55 if prof.leaf_quant_step_db >= 1.0 else 0.06)
            _ivs, spread = _compute_all_realized_path_deltas(order, edges, nodes, baseline)
            assert spread <= 0.10 + 1e-6
        else:
            assert out.conflict_diagnostics
            assert out.discrete.status == "infeasible"

    # 2. Manual outlier flips (force quiet track as outlier, pin +3.4 dBFS hot outlier into bulk)
    base_stems = _build_static_archetype("single_hot_outlier")
    flipped = tuple(
        _StaticStemSpec(
            s.name, s.peak_db, s.rms_db, s.tp_offset_db, s.group_id, s.is_skipped, s.is_noise_floor,
            outlier_override=(True if s.name == "O02" else (False if s.name == "O11" else None)),
        )
        for s in base_stems
    )
    for prof in (profile_cb, profile_pt):
        order, edges, tracks, term_set, post_set = _route_leaves_to_topology(flipped, "T3_asymmetric_4tier_locked", prof)
        baseline, nodes = _build_analytic_baseline(order, edges, tracks, flipped, -6.0, -18.0)
        cfg = DagPlacementConfig(target_peak_db=-6.0, target_rms_db=-18.0, rebalance_mode=FADER_REBALANCE_P95)
        policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(prof)})
        out = solve_dag_fader_placement(
            order, edges, tracks, nodes, baseline,
            terminal_nodes=term_set, post_terminal_nodes=post_set,
            trim_policy=policy, has_trim_capability=True, limits=prof.limits, cfg=cfg,
        )
        assert out.feasible and nodes["O02"].is_rebalance_outlier is True and nodes["O11"].is_rebalance_outlier is False
        _ivs, spread = _compute_all_realized_path_deltas(order, edges, nodes, baseline)
        assert spread <= 1e-5

    # 3. Extreme crest-factor contrast (3 dB sine next to 24 dB snare impulse) on return-to-Cut-0 T4 across all 6 targets
    extreme_crest = (
        _StaticStemSpec("SinePad", -12.0, -15.0, 0.0), _StaticStemSpec("SubSine", -9.0, -12.0, 0.0),
        _StaticStemSpec("SnareImp", 0.5, -23.5, 0.4), _StaticStemSpec("KickImp", -0.5, -22.5, 0.3),
        _StaticStemSpec("HiHatImp", -2.0, -25.0, 0.2), _StaticStemSpec("VocalMid", -5.5, -17.5, 0.2),
        _StaticStemSpec("SynthMid", -4.5, -15.0, 0.2), _StaticStemSpec("OrganMid", -8.0, -13.0, 0.1),
    )
    for tpk, trms in _TARGET_PAIRS:
        order, edges, tracks, term_set, post_set = _route_leaves_to_topology(extreme_crest, "T4_bypass_diamond_and_parked", profile_cb)
        baseline, nodes = _build_analytic_baseline(order, edges, tracks, extreme_crest, tpk, trms)
        cfg = DagPlacementConfig(target_peak_db=tpk, target_rms_db=trms, rebalance_mode=FADER_REBALANCE_P95)
        policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(profile_cb)})
        out = solve_dag_fader_placement(
            order, edges, tracks, nodes, baseline,
            terminal_nodes=term_set, post_terminal_nodes=post_set,
            trim_policy=policy, has_trim_capability=True, limits=profile_cb.limits, cfg=cfg,
        )
        assert out.feasible and out.discrete.stage_used == "exact_common_preferred"
        _ivs, spread = _compute_all_realized_path_deltas(order, edges, nodes, baseline)
        assert spread <= 1e-5


def test_protools_quiet_folder_trim_saturation_and_ardour_quiet_leaf_cap_preserve_balance() -> None:
    """Regression: Pro Tools +12 dB Trim boost-rail saturation on a quiet folder + Ardour +20 dB leaf cap stay exact & feasible."""
    # 1. Pro Tools (+12 dB Trim) rock mix: hot float drums (+7 dBFS forcing Cut 0 < 0) + quiet acoustic folder (b=+21.9 -> +12.0 dB)
    pt = _DAW_PROFILES[4]
    rock_stems = (
        _StaticStemSpec("Kick", 7.0, -7.0, 0.2),
        _StaticStemSpec("Acoustic", -30.0, -42.0, 0.1),
        _StaticStemSpec("Synth", -4.0, -16.0, 0.2),
        _StaticStemSpec("Vox", -3.0, -15.0, 0.2),
        _StaticStemSpec("Snare", 6.5, -8.0, 0.3),
        _StaticStemSpec("AcRoom", -32.0, -44.0, 0.1),
        _StaticStemSpec("Pad", -6.0, -18.0, 0.2),
        _StaticStemSpec("BGVox", -5.0, -17.0, 0.2),
    )
    order, edges, tracks, term_set, post_set = _route_leaves_to_topology(rock_stems, "T2_symmetric_2tier", pt)
    baseline, nodes = _build_analytic_baseline(order, edges, tracks, rock_stems, -6.0, -18.0)
    cfg = DagPlacementConfig(target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, rebalance_mode=FADER_REBALANCE_P100)
    policy = TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(pt)})
    out_pt = solve_dag_fader_placement(
        order, edges, tracks, nodes, baseline,
        terminal_nodes=term_set, post_terminal_nodes=post_set,
        trim_policy=policy, has_trim_capability=True, limits=pt.limits, cfg=cfg,
    )
    assert out_pt.feasible and out_pt.continuous.status in ("optimal_fast", "optimal_coupled")
    assert out_pt.discrete.stage_used == "exact_common_preferred"
    assert nodes["F_BAS"].recommended_trim_db <= 12.0 + 1e-6
    assert out_pt.continuous.cut_potentials_db[0] < -1.0  # Cut 0 genuinely shifted down while F_BAS saturated at +12 dB Trim!
    _ivs, spread_pt = _compute_all_realized_path_deltas(order, edges, nodes, baseline)
    assert spread_pt <= 1e-5

    # 2. Ardour (+20 dB region gain) quiet recording (-34..-19 dBFS) with max_gain_db=24.0
    ard = _DAW_PROFILES[2]
    quiet_stems = _build_static_archetype("all_quiet_recording")
    o2, e2, t2, tm2, pt2 = _route_leaves_to_topology(quiet_stems, "T4_bypass_diamond_and_parked", ard)
    b2, n2 = _build_analytic_baseline(o2, e2, t2, quiet_stems, -6.0, -18.0)
    out_ard = solve_dag_fader_placement(
        o2, e2, t2, n2, b2,
        terminal_nodes=tm2, post_terminal_nodes=pt2,
        trim_policy=TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(ard)}),
        has_trim_capability=True, limits=ard.limits,
        cfg=DagPlacementConfig(target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0),
    )
    assert out_ard.feasible and out_ard.discrete.stage_used == "exact_common_preferred"
    assert max(float(n2[s.name].clip_gain_db or 0.0) for s in quiet_stems) <= 20.0 + 1e-6
    _ivs2, spread_ard = _compute_all_realized_path_deltas(o2, e2, n2, b2)
    assert spread_ard <= 1e-5

    # 3. Regression for Blocker #2: Ardour quiet leaf named anchor pins Q00 fader to 0.0 dB (using clamped eff_b=+20, not +24)
    ard_anc_stems = (_StaticStemSpec("Q00", -34.0, -44.0, 0.1), _StaticStemSpec("Q01", -22.0, -34.0, 0.1))
    o3, e3, t3, tm3, pt3 = _route_leaves_to_topology(ard_anc_stems, "T1_flat_master", ard)
    b3, n3 = _build_analytic_baseline(o3, e3, t3, ard_anc_stems, -6.0, -18.0)
    out_anc = solve_dag_fader_placement(
        o3, e3, t3, n3, b3,
        terminal_nodes=tm3, post_terminal_nodes=pt3,
        trim_policy=TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(ard)}),
        has_trim_capability=True, limits=ard.limits,
        cfg=DagPlacementConfig(target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, named_anchor_leaf="Q00"),
    )
    assert out_anc.feasible and abs(n3["Q00"].recommended_fader_db) <= 0.06
    assert n3["Q00"].clip_gain_db == pytest.approx(20.0, abs=1e-6)
    _ivs3, spread_anc = _compute_all_realized_path_deltas(o3, e3, n3, b3)
    assert spread_anc <= 1e-5

    # 4. Regression for Blocker #1: quiet Pro Tools T4 session with x_in > 0 never starves G_DEEP pre-insert or falsely fails
    pt_quiet = tuple(_StaticStemSpec(f"Q{i}", -32.0, -44.0, 0.1) for i in range(6))
    o4, e4, t4, tm4, pt4 = _route_leaves_to_topology(pt_quiet, "T4_bypass_diamond_and_parked", pt)
    t4["G_DEEP"] = MixerTrack("G_DEEP", "Aux", "Stereo", 52, "B_GDEEP", True, "B_MIX1", volume_db=1.0, inserts=t4["G_DEEP"].inserts, slot_a_trim=_make_trim(pt))
    b4, n4 = _build_analytic_baseline(o4, e4, t4, pt_quiet, -6.0, -18.0)
    out_pt4 = solve_dag_fader_placement(
        o4, e4, t4, n4, b4,
        terminal_nodes=tm4, post_terminal_nodes=pt4,
        trim_policy=TrimPolicyConfig(preferred_plugin_id="auto", donor_by_format={"Stereo": _make_trim(pt)}),
        has_trim_capability=True, limits=pt.limits,
        cfg=DagPlacementConfig(target_peak_db=-6.0, target_rms_db=-18.0, max_gain_db=24.0, named_anchor_leaf="Q0"),
    )
    assert out_pt4.feasible and abs(n4["Q0"].recommended_fader_db) <= 0.06
    _ivs4, spread_pt4 = _compute_all_realized_path_deltas(o4, e4, n4, b4)
    assert spread_pt4 <= 1e-5

    # 5. Regression for Blocker #3: Logic 1 dB Region Gain + 0.1 dB fader constrained-rounding anchor never false-positives
    g_rg = HostControlGrid(-30.0, 30.0, 1, 1)
    g_f6 = HostControlGrid(-96.0, 6.0, 1, 10)
    disc_res = solve_discrete_host_grid(
        [
            DiscreteNodeSpec("AnchorTrack", None, 0, None, 0, 0.0, 0.0, 2.35, -2.35, 6.0, g_rg, g_f6, 2.4, 0.0),
            DiscreteNodeSpec("HotTrack", None, 0, None, 0, 0.0, 0.0, -3.85, 3.85, 6.0, g_rg, g_f6, 2.4, 0.0),
        ],
        [("AnchorTrack", "MIX"), ("HotTrack", "MIX")],
        leaves=["AnchorTrack", "HotTrack"],
        topological_order=["AnchorTrack", "HotTrack", "MIX"],
        continuous_potentials={0: 2.35},
        cut_anchors={0: 2.35},
    )
    assert disc_res.status == "verified" and disc_res.max_balance_spread_db <= 0.10 + 1e-6
