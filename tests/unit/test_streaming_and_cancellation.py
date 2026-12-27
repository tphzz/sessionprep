"""Phase 2 acceptance tests: streaming equivalence, bounded memory, and cancellation hardening (Tests 23-26, 29-30)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from sessionpreplib.audio import measure_true_peak_db
from sessionpreplib.signal_flow.math import measure_buffer
from sessionpreplib.signal_flow.models import (
    LeafAudioInput,
    MixerInsert,
    MixerSession,
    MixerTrack,
    SignalFlowEdge,
    TrimPluginInfo,
)
from sessionpreplib.signal_flow.solver import build_signal_flow
from sessionpreplib.signal_flow.streaming import (
    BlockStreamSource,
    StatefulTruePeakMeter,
    StreamingAnalysisBudget,
    StreamingDagAnalyzer,
)


def _trim_info(gain_db: float = 0.0) -> TrimPluginInfo:
    return TrimPluginInfo(
        plugin_id="trim",
        plugin_name="Trim",
        gain_db=gain_db,
        min_db=-24.0,
        max_db=24.0,
        is_active=True,
        is_bypassed=False,
        precision_decimals=1,
    )


def _make_trim_insert() -> MixerInsert:
    return MixerInsert(slot_index=0, plugin_name="Trim", is_active=True, is_bypassed=False)


def _make_track(name: str, ttype: str, out_bus: str | None = None, *, in_bus: str | None = None, fmt: str = "Stereo") -> MixerTrack:
    inserts = (_make_trim_insert(),) if ttype == "Aux" else ()
    return MixerTrack(
        name=name,
        track_type=ttype,
        format=fmt,
        input_bus=in_bus,
        output_bus=out_bus,
        volume_db=0.0,
        inserts=inserts,
        slot_a_trim=_trim_info(0.0) if ttype == "Aux" else None,
    )


# ---------------------------------------------------------------------------
# Tests 23-24: Near cancellation and hot cancellation residual rejection
# ---------------------------------------------------------------------------


def test_near_cancellation_sign_flip_and_distinct_metrics():
    """Acceptance Test 23: +1 and -0.99 with 0.10 dB spread flip sign and separate residual vs sum delta."""
    k = 10.0 ** (-0.10 / 20.0)
    s1 = np.array([1.0], dtype=np.float64)
    s2 = np.array([-0.99], dtype=np.float64)
    s_ref = s1 + s2
    s_act = k * s1 + s2

    assert float(s_ref[0]) == pytest.approx(0.01, abs=1e-12)
    assert float(s_act[0]) == pytest.approx(-0.001446905, abs=1e-6)
    assert math.copysign(1.0, float(s_ref[0])) != math.copysign(1.0, float(s_act[0]))

    ref_db = 20.0 * math.log10(abs(float(s_ref[0])))
    act_db = 20.0 * math.log10(abs(float(s_act[0])))
    level_change_db = act_db - ref_db
    assert ref_db == pytest.approx(-40.0, abs=1e-6)
    assert act_db == pytest.approx(-56.791, abs=1e-3)
    assert level_change_db == pytest.approx(-16.791, abs=1e-3)

    # Compensated residual (Phi = 0 dB): e = s_act - s_ref = (k - 1) * s1
    e = s_act - s_ref
    e_peak_db = 20.0 * math.log10(abs(float(e[0])))
    indiv_energy = float(np.sum(s1**2) + np.sum(s2**2))
    e_rel_db = 10.0 * math.log10(float(np.sum(e**2)) / indiv_energy)
    assert e_peak_db == pytest.approx(-38.826, abs=1e-3)
    assert e_rel_db == pytest.approx(-41.793, abs=1e-3)


def test_hot_cancellation_residual_exceeds_output_cap_and_is_rejected():
    """Acceptance Test 24: opposing +40 dBFS (+100/-100) with 0.10 dB spread leaves +1.174 dBFS and fails safety."""
    sr = 48_000
    k = 10.0 ** (-0.10 / 20.0)
    n = 1024
    s1 = np.full((n, 2), 100.0, dtype=np.float64)
    s2 = np.full((n, 2), -100.0, dtype=np.float64)

    # Realized sum with 0.10 dB attenuation on first branch only
    realized = k * s1 + s2
    peak_lin = float(np.max(np.abs(realized)))
    peak_db = 20.0 * math.log10(peak_lin)
    assert peak_lin == pytest.approx(1.144690534, abs=1e-6)
    assert peak_db == pytest.approx(1.174, abs=1e-3)

    # Verify StreamingDagAnalyzer catches the exact cancellation at baseline and rejects the unsafe realized sum
    tracks = {
        "L1": _make_track("L1", "Audio", "Master"),
        "L2": _make_track("L2", "Audio", "Master"),
        "Master": _make_track("Master", "Master", "Out", in_bus="Master"),
    }
    edges = [SignalFlowEdge("L1", "Master", "Master"), SignalFlowEdge("L2", "Master", "Master")]
    analyzer = StreamingDagAnalyzer(["L1", "L2", "Master"], edges, tracks, session_sr=sr)
    sources = {"L1": BlockStreamSource.from_array(s1, sr), "L2": BlockStreamSource.from_array(s2, sr)}

    base = analyzer.run_baseline(sources)
    assert base.measurements["Master"].is_cancellation_silent is True
    assert base.baseline_metrics["Master"].is_cancellation_silent is True

    realized_meas, safe = analyzer.stream_realized_verification(
        sources,
        {"L1": (-0.10, 0.0), "L2": (0.0, 0.0), "Master": (0.0, 0.0)},
        {"Master"},
    )
    assert safe is False
    assert realized_meas["Master"].rms.peak_db == pytest.approx(1.174, abs=1e-2)


# ---------------------------------------------------------------------------
# Tests 25-26: Cancellation-silent intermediate bus & cancellation-silent master
# ---------------------------------------------------------------------------


def test_cancellation_silent_intermediate_bus_solo_and_parallel_and_hot_print_rejection():
    """Acceptance Tests 24, 25, 27: solo CANCEL_BUS->Master stays verified, hot cancellation print rejected, passive folder TP verified."""
    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    tone = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
    s_pos = np.column_stack((tone, tone))
    s_neg = -s_pos

    # 1. Solo CANCEL_BUS -> Master (NO parallel LIVE_BUS) must keep Master verified and upstream_tracks intact
    solo_sess = MixerSession(
        tracks=(
            _make_track("A", "Audio", "CANCEL_BUS"),
            _make_track("B", "Audio", "CANCEL_BUS"),
            _make_track("CANCEL_BUS", "Aux", "Out", in_bus="CANCEL_BUS"),
            _make_track("Master", "Master", "Out"),
        ),
        sample_rate=sr,
    )
    solo_graph = build_signal_flow(
        solo_sess,
        {"A": LeafAudioInput(s_pos, sr, 0.0, 0.0), "B": LeafAudioInput(s_neg, sr, 0.0, 0.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True,
    )
    assert solo_graph.nodes["CANCEL_BUS"].is_cancellation_silent is True
    assert solo_graph.nodes["Master"].is_cancellation_silent is True
    assert solo_graph.nodes["Master"].upstream_tracks
    assert solo_graph.balance_validation["dry_balance_verified"] is True
    assert solo_graph.balance_validation["dry_output_verified"] is True

    # 2. Hot cancellation (+48 dBFS opposing pulses with 0.05 dB mismatch) fails pre-fader print tap!
    hot = 10.0 ** (48.0 / 20.0)
    p_pos = np.full((sr // 8, 2), hot, dtype=np.float64)
    p_neg = -p_pos
    hot_graph = build_signal_flow(
        solo_sess,
        {"A": LeafAudioInput(p_pos, sr, 0.0, 0.0), "B": LeafAudioInput(p_neg, sr, -0.05, 0.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=False,
        leaf_metadata={
            "a": {"intrinsic_gain_db": 0.0, "has_intrinsic": True, "manual_gain_locked": True},
            "b": {"intrinsic_gain_db": -0.05, "has_intrinsic": True, "manual_gain_locked": True},
        },
        stem_print_taps=[("CANCEL_BUS", "pre_fader", -1.0)],
    )
    assert len(hot_graph.balance_validation["stem_print_results"]) == 1
    assert hot_graph.balance_validation["stem_print_results"][0]["passed"] is False
    assert hot_graph.balance_validation["dry_output_verified"] is False
    assert hot_graph.balance_validation["converged"] is False

    # 3. Clean passive folder post-fader stem print measures true peak and passes (never true_peak_unverified)
    passive_sess = MixerSession(
        tracks=(
            _make_track("Kick", "Audio", "DrumFolder"),
            MixerTrack("DrumFolder", "RoutingFolder", "Stereo", input_bus="DrumFolder", output_bus="Out", volume_db=0.0),
            _make_track("Master", "Master", "Out"),
        ),
        sample_rate=sr,
    )
    clean_sig = np.column_stack((0.63 * np.sin(2.0 * math.pi * 440.0 * t), 0.63 * np.sin(2.0 * math.pi * 440.0 * t)))
    p_graph = build_signal_flow(
        passive_sess,
        {"Kick": LeafAudioInput(clean_sig, sr, 0.0, 0.0)},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True,
        stem_print_taps=[("DrumFolder", "post_fader", -1.0)],
    )
    assert p_graph.balance_validation["stem_print_results"][0]["passed"] is True
    assert p_graph.balance_validation["stem_print_results"][0]["true_peak_verified"] is True


def test_streaming_dag_analyzer_applies_vca_offsets_and_quarantines_nan_downstream():
    """Acceptance Tests 7 & 10: StreamingDagAnalyzer honors VCA attenuation and propagates NaN to TP + Master."""
    sr = 48_000
    t = np.arange(sr // 8, dtype=np.float64) / sr
    sine_0 = np.column_stack((np.sin(2.0 * math.pi * 440.0 * t), np.sin(2.0 * math.pi * 440.0 * t)))
    sine_m12 = 0.25 * sine_0

    # 1. -6 dB VCA on Kick must attenuate Master baseline peak to -6.0 dBFS
    vca_tracks = {
        "Kick": MixerTrack("Kick", "Audio", "Stereo", output_bus="Master", volume_db=0.0, vca_offset_db=-6.0),
        "Master": _make_track("Master", "Master", "Out", in_bus="Master"),
    }
    ana_vca = StreamingDagAnalyzer(["Kick", "Master"], [SignalFlowEdge("Kick", "Master", "Master")], vca_tracks, session_sr=sr)
    res_vca = ana_vca.run_baseline({"Kick": BlockStreamSource.from_array(sine_0, sr)})
    assert res_vca.baseline_metrics["Master"].in_peak_db == pytest.approx(-6.0, abs=0.02)

    # 2. NaN in BadLeaf must flag BadLeaf true-peak AND propagate non-finite quarantine to Master
    bad = sine_m12.copy()
    bad[100, 0] = np.nan
    nan_tracks = {
        "BadLeaf": _make_track("BadLeaf", "Audio", "Master"),
        "GoodLeaf": _make_track("GoodLeaf", "Audio", "Master"),
        "Master": _make_track("Master", "Master", "Out", in_bus="Master"),
    }
    nan_edges = [SignalFlowEdge("BadLeaf", "Master", "Master"), SignalFlowEdge("GoodLeaf", "Master", "Master")]
    ana_nan = StreamingDagAnalyzer(["BadLeaf", "GoodLeaf", "Master"], nan_edges, nan_tracks, session_sr=sr)
    res_nan = ana_nan.run_baseline(
        {"BadLeaf": BlockStreamSource.from_array(bad, sr), "GoodLeaf": BlockStreamSource.from_array(sine_m12, sr)},
        measure_tp_nodes={"BadLeaf", "Master"},
    )
    assert res_nan.measurements["BadLeaf"].rms.has_non_finite is True
    assert res_nan.measurements["BadLeaf"].true_peak.has_non_finite is True
    assert res_nan.measurements["Master"].rms.has_non_finite is True
    assert res_nan.measurements["Master"].true_peak.has_non_finite is True


def test_cancellation_silent_master_retains_active_leaves_and_differs_from_empty():
    """Acceptance Test 26: active leaves cancelling at Master remain active and distinct from an empty session."""
    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    tone = 0.3 * np.sin(2.0 * math.pi * 330.0 * t)
    s_pos = np.column_stack((tone, tone))
    s_neg = -s_pos

    session = MixerSession(
        tracks=(
            _make_track("A", "Audio", "Out"),
            _make_track("B", "Audio", "Out"),
            _make_track("Master", "Master", "Out"),
        ),
        sample_rate=sr,
    )
    leaf_inputs = {
        "A": LeafAudioInput(s_pos, sr, clip_gain_db=0.0, fader_db=0.0),
        "B": LeafAudioInput(s_neg, sr, clip_gain_db=0.0, fader_db=0.0),
    }
    graph = build_signal_flow(
        session,
        leaf_inputs,
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True,
        allow_leaf_convergence=True,
    )
    val = graph.balance_validation
    assert val["active_leaf_count"] == 2
    assert graph.nodes["Master"].is_cancellation_silent is True
    assert "Master" in val["cancellation_silent_nodes"]
    assert val["dry_balance_verified"] is True
    assert val["dry_output_verified"] is True


# ---------------------------------------------------------------------------
# Test 29: Streaming equivalence vs full-buffer reference (<= 1e-10 tolerance)
# ---------------------------------------------------------------------------


def test_streaming_true_peak_matches_full_buffer_on_boundary_impulses_and_tails():
    """Acceptance Test 29a: StatefulTruePeakMeter matches full-buffer resample_poly to <= 1e-10 across boundaries."""
    sr = 48_000
    rng = np.random.default_rng(20261227)
    # 200,000 frames -> unequal partial final block at 65,536 and 16,384 block sizes
    n = 200_000
    sig = 0.25 * rng.standard_normal((n, 2))
    # Silent middle block
    sig[65_536 : 2 * 65_536] = 0.0
    # Intersample-overshoot impulse pair straddling block boundaries 65535/65536 and 131071/131072
    sig[65_534:65_538, 0] = [0.75, 0.75, -0.75, -0.75]
    sig[131_070:131_074, 1] = [-0.82, 0.82, 0.82, -0.82]

    ref_tp_db = measure_true_peak_db(sig, sr)
    ref_tp_lin = 10.0 ** (ref_tp_db / 20.0)

    for blk in (4096, 16_384, 65_536):
        meter = StatefulTruePeakMeter(sr, channels=2)
        for pos in range(0, n, blk):
            meter.push(sig[pos : pos + blk])
        res = meter.finalize()
        assert res.verified is True
        assert abs(res.peak_linear - ref_tp_lin) <= 1e-10 * max(1.0, abs(ref_tp_lin))


def test_streaming_rms_and_coherent_parallel_paths_match_full_buffer():
    """Acceptance Test 29b: streamed dry sums, RMS anchor, and multi-path coherent outlier peaks match <= 1e-10."""
    sr = 48_000
    rng = np.random.default_rng(42)
    n = 140_123  # Unequal partial final block + non-multiple of hop
    a_buf = 0.30 * rng.standard_normal((n, 2))
    b_buf = 0.20 * rng.standard_normal((n, 2))
    a_buf[65_535:65_538] = 0.90  # Boundary impulse

    # Multi-path DAG: Leaf A feeds BOTH B1 and B2 -> MIX -> Master; Leaf B feeds B2 -> MIX -> Master
    tracks = {
        "A": _make_track("A", "Audio", "B1"),
        "B": _make_track("B", "Audio", "B2"),
        "B1": _make_track("B1", "Aux", "MIX", in_bus="B1"),
        "B2": _make_track("B2", "Aux", "MIX", in_bus="B2"),
        "MIX": _make_track("MIX", "Aux", "Master", in_bus="MIX"),
        "Master": _make_track("Master", "Master", "Out", in_bus="Master"),
    }
    edges = [
        SignalFlowEdge("A", "B1", "B1"),
        SignalFlowEdge("A", "B2", "B2"),
        SignalFlowEdge("B", "B2", "B2"),
        SignalFlowEdge("B1", "MIX", "MIX"),
        SignalFlowEdge("B2", "MIX", "MIX"),
        SignalFlowEdge("MIX", "Master", "Master"),
    ]
    cfg = {"window": 400, "stereo_mode": "avg", "gate_relative_db": 40.0, "rms_anchor": "percentile", "rms_percentile": 95.0}
    analyzer = StreamingDagAnalyzer(
        ["A", "B", "B1", "B2", "MIX", "Master"],
        edges,
        tracks,
        session_sr=sr,
        cfg=cfg,
        budget=StreamingAnalysisBudget(block_frames=16_384, max_working_bytes=16 * 1024 * 1024),
    )
    sources = {"A": BlockStreamSource.from_array(a_buf, sr), "B": BlockStreamSource.from_array(b_buf, sr)}
    res = analyzer.run_baseline(sources)

    # Full-buffer reference at MIX: (A) + (A + B) = 2*A + B
    ref_mix = a_buf + (a_buf + b_buf)
    ref_pk_db, ref_rms_db, _, _, _ = measure_buffer(ref_mix, sr, None, cfg, -6.0, -18.0)
    assert ref_pk_db is not None and ref_rms_db is not None
    ref_pk_lin = 10.0 ** (ref_pk_db / 20.0)
    ref_rms_lin = 10.0 ** (ref_rms_db / 20.0)
    ref_ovr_rms = float(np.sqrt(np.mean(ref_mix**2)))

    m_mix = res.measurements["MIX"].rms
    assert abs(m_mix.peak_linear - ref_pk_lin) <= 1e-10 * max(1.0, ref_pk_lin)
    assert abs(m_mix.rms_anchor_linear - ref_rms_lin) <= 1e-10 * max(1.0, ref_rms_lin)
    assert abs(m_mix.overall_rms_linear - ref_ovr_rms) <= 1e-10 * max(1.0, ref_ovr_rms)

    # Coherent multi-path contribution of leaf A at MIX must sum BOTH A->B1->MIX and A->B2->MIX = 2*A
    coh = analyzer.stream_coherent_leaf_peaks(sources, ["A"], {"MIX"}, diagnostics=res.diagnostics)
    ref_coh_lin = float(np.max(np.abs(2.0 * a_buf)))
    got_coh_lin = 10.0 ** (coh["MIX"]["A"] / 20.0)
    assert abs(got_coh_lin - ref_coh_lin) <= 1e-10 * max(1.0, ref_coh_lin)
    assert res.diagnostics.replay_count == 1


# ---------------------------------------------------------------------------
# Test 30: Bounded working memory across 10x duration growth
# ---------------------------------------------------------------------------


def test_streaming_working_memory_and_live_blocks_stay_bounded_across_10x_duration(tmp_path):
    """Acceptance Test 30: default percentile RMS + build_signal_flow keep working memory bounded across 10x duration."""
    import soundfile as sf

    sr = 48_000
    budget = StreamingAnalysisBudget(block_frames=16_384, max_working_bytes=12 * 1024 * 1024, max_workers=1)
    mixer = MixerSession(
        tracks=(
            _make_track("L1", "Audio", "B1"),
            _make_track("L2", "Audio", "B1"),
            _make_track("B1", "Aux", "Out", in_bus="B1"),
            _make_track("Master", "Master", "Out"),
        ),
        sample_rate=sr,
    )
    cfg = {
        "window": 400, "stereo_mode": "avg", "gate_relative_db": 40.0,
        "rms_anchor": "percentile", "rms_percentile": 95.0,
        "fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0,
    }

    def _run_production(seconds: int):
        idx = np.arange(sr * seconds, dtype=np.float64) / sr
        p1 = tmp_path / f"l1_{seconds}s.wav"
        p2 = tmp_path / f"l2_{seconds}s.wav"
        sf.write(p1, np.column_stack((0.25 * np.sin(2.0 * math.pi * 220.0 * idx), 0.25 * np.sin(2.0 * math.pi * 220.0 * idx))), sr)
        sf.write(p2, np.column_stack((0.25 * np.sin(2.0 * math.pi * 330.0 * idx), 0.25 * np.sin(2.0 * math.pi * 330.0 * idx))), sr)
        return build_signal_flow(
            mixer,
            config=cfg,
            attenuate_only=True,
            allow_leaf_convergence=True,
            leaf_gains={"l1": (0.0, 0.0, 0.0, 0.0), "l2": (0.0, 0.0, 0.0, 0.0)},
            leaf_filepaths={"l1": str(p1), "l2": str(p2)},
            streaming_budget=budget,
        )

    short_g = _run_production(2)
    long_g = _run_production(20)  # 10x duration via production build_signal_flow + disk streaming!
    s_diag = short_g.balance_validation["streaming_diagnostics"]
    l_diag = long_g.balance_validation["streaming_diagnostics"]
    assert s_diag["budget_exceeded"] is False and l_diag["budget_exceeded"] is False
    assert l_diag["peak_live_blocks"] == s_diag["peak_live_blocks"]
    assert l_diag["peak_working_bytes"] <= budget.max_working_bytes
    assert l_diag["total_frames_processed"] == sr * 20

    # Also verify long 200 s percentile stream past histogram spill stays strictly O(1) bounded in StatefulRmsAccumulator
    tight_budget = StreamingAnalysisBudget(block_frames=16_384, max_working_bytes=4 * 1024 * 1024, max_workers=1)
    tracks = {t.name: t for t in mixer.tracks}
    edges = [SignalFlowEdge("L1", "B1", "B1"), SignalFlowEdge("L2", "B1", "B1"), SignalFlowEdge("B1", "Master", "Master")]

    def _run_gen(total_frames: int):
        def _mk(freq: float):
            def _read(start: int, count: int) -> np.ndarray:
                n_blk = min(count, max(0, total_frames - start))
                if n_blk <= 0:
                    return np.zeros((0, 2), dtype=np.float64)
                ix = np.arange(start, start + n_blk, dtype=np.float64) / sr
                w = 0.25 * np.sin(2.0 * math.pi * freq * ix)
                return np.column_stack((w, w))
            return _read
        srcs = {
            "L1": BlockStreamSource.from_generator(total_frames, 2, sr, _mk(220.0)),
            "L2": BlockStreamSource.from_generator(total_frames, 2, sr, _mk(330.0)),
        }
        return StreamingDagAnalyzer(
            ["L1", "L2", "B1", "Master"], edges, tracks, session_sr=sr, cfg=cfg, budget=tight_budget,
        ).run_baseline(srcs)

    g_100s = _run_gen(sr * 100)
    g_200s = _run_gen(sr * 200)
    assert g_100s.diagnostics.budget_exceeded is False and g_200s.diagnostics.budget_exceeded is False
    assert g_200s.diagnostics.peak_live_blocks == g_100s.diagnostics.peak_live_blocks
    assert g_200s.diagnostics.peak_working_bytes == g_100s.diagnostics.peak_working_bytes <= tight_budget.max_working_bytes


def test_streaming_rms_180s_modulated_envelope_and_extreme_float64_safe() -> None:
    """Acceptance Test 29 + Test 7: 30 s / 180 s modulated envelopes match <= 1e-10 linear and 1e160/1e-300 stay safe."""
    import warnings
    from sessionpreplib.signal_flow.math import measure_buffer
    from sessionpreplib.signal_flow.streaming import StatefulRmsAccumulator

    sr = 48_000
    cfg = {"window": 400, "stereo_mode": "avg", "gate_relative_db": 40.0, "rms_anchor": "percentile", "rms_percentile": 95.0}
    for dur_s, blk in ((30, 257), (180, 4096)):
        t = np.arange(sr * dur_s, dtype=np.float64) / sr
        env = 10.0 ** ((-24.0 + 12.0 * np.sin(2.0 * math.pi * 0.23 * t)) / 20.0)
        sig = env * np.sin(2.0 * math.pi * 440.0 * t)
        ref_pk, ref_rms, *_ = measure_buffer(sig, sr, None, cfg, -6.0, -18.0)
        acc = StatefulRmsAccumulator(sr, cfg, -6.0, -18.0)
        for p in range(0, sig.shape[0], blk):
            acc.push(sig[p : p + blk])
        res = acc.finalize()
        assert ref_rms is not None and res.rms_anchor_db is not None
        ref_lin = 10.0 ** (ref_rms / 20.0)
        assert abs(res.rms_anchor_linear - ref_lin) <= 1e-10 * max(1.0, abs(ref_lin))

    import sys

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for val in (1.0e160, 1.0e-300, sys.float_info.max):
            for smode in ("avg", "sum"):
                acc_ext = StatefulRmsAccumulator(sr, {"window": 10, "stereo_mode": smode, "gate_relative_db": 40.0, "rms_anchor": "percentile", "rms_percentile": 95.0}, -6.0, -18.0)
                blk_arr = np.full((4_096, 2), val, dtype=np.float64)
                for _ in range(4):
                    acc_ext.push(blk_arr)
                res_ext = acc_ext.finalize()
                assert res_ext.has_non_finite is False
                assert res_ext.peak_db is not None and math.isfinite(res_ext.peak_db)
                assert res_ext.rms_anchor_db is not None and math.isfinite(res_ext.rms_anchor_db)
                exp_off = 3.0103 if smode == "sum" else 0.0
                assert abs(res_ext.rms_anchor_db - (20.0 * math.log10(val) + exp_off)) <= 0.1
            tp_ext = StatefulTruePeakMeter(sr, 2)
            tp_ext.push(np.full((4_096, 2), val, dtype=np.float64))
            res_tp = tp_ext.finalize()
            assert res_tp.verified is True and res_tp.has_non_finite is False
            assert res_tp.peak_db is not None and math.isfinite(res_tp.peak_db)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_streaming_resampled_file_44k_to_96k_avoids_full_file_ram_retention(tmp_path) -> None:
    """Acceptance Test 30 SRC: 44.1 kHz -> 96 kHz file-backed streaming retains zero full-file closure array."""
    import soundfile as sf

    src_sr, dst_sr = 44_100, 96_000
    t = np.arange(src_sr * 4, dtype=np.float64) / src_sr
    wav = tmp_path / "s44k.wav"
    sig = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    sf.write(wav, np.column_stack((sig, sig)), src_sr, subtype="FLOAT")

    src = BlockStreamSource.from_file(wav, target_sr=dst_sr)
    try:
        closure_arrays = [
            cell.cell_contents.nbytes
            for cell in (src._reader.__closure__ or ())
            if isinstance(cell.cell_contents, np.ndarray)
        ]
        assert sum(closure_arrays) == 0, f"Unexpected resident closure array bytes: {closure_arrays}"
        assert abs(src.total_frames - (src_sr * 4 * dst_sr // src_sr)) <= 2
        blk = src.read_block(0, 8192)
        assert blk.shape == (8192, 2)
        assert float(np.max(np.abs(blk))) == pytest.approx(0.25, abs=0.01)
    finally:
        src.close()


def test_skip_and_noise_floor_tracks_resum_physical_master_and_broken_cancellation(tmp_path) -> None:
    """Skip and <= -70 dBFS Noise Floor tracks stay excluded from balance spread while physical Master/bus sums stay exact."""
    import soundfile as sf
    from sessionpreplib.config import default_config
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
    from sessionpreplib.detectors import default_detectors
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors import default_processors
    from sessionpreplib.signal_flow import PROTOOLS_GAIN_LIMITS

    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr

    # 1. Noise Floor (-75 dBFS) alongside normal stems in REAPER blank export converges with serialized readback
    trks, manifest = [], []
    for fn, db in (("T1.wav", -3.0), ("T2.wav", -3.9), ("RoomFloor.wav", -75.0)):
        p = tmp_path / fn
        sig = (10.0 ** (db / 20.0)) * np.sin(2.0 * math.pi * 180.0 * t)
        arr = np.column_stack((sig, sig))
        sf.write(p, arr.astype(np.float32), sr, subtype="PCM_24")
        tc = TrackContext(fn, str(p), arr, sr, 2, len(t), "24", "PCM_24", 0.25)
        tc.group = "Drums"
        trks.append(tc)
        manifest.append(TransferEntry(fn, fn, fn[:-4], group="Drums"))
    cfg = default_config()
    cfg["gui"] = {"groups": [{"name": "Drums", "color": "Red", "daw_link": False}], "colors": []}
    sess = SessionContext(tracks=trks, output_tracks=list(trks), config=cfg, project_name="NF", transfer_manifest=manifest)
    Pipeline(default_detectors(), default_processors(), cfg).plan(sess)
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    proc = ReaperDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    fid = sess.daw_state[proc.id]["folders"][0]["id"]
    sess.daw_state[proc.id]["assignments"] = {e.entry_id: fid for e in manifest}
    res = proc.transfer(sess, str(tmp_path / "reaper_nf"))
    assert res and all(r.success for r in res)
    bv = sess.daw_state[proc.id]["signal_flow"]["balance_validation"]
    assert bv["dry_balance_verified"] is True and bv["dry_output_verified"] is True
    assert bv["max_balance_spread_db"] == pytest.approx(0.0, abs=0.05)
    assert bv["verification_boundary"] == "serialized"

    # 2. Hot -0.5 dBFS Skip reference track -> Master re-summed to clipping peak, dry_output_verified=False
    s1 = (10.0 ** (-3.0 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
    s_skip = (10.0 ** (-0.5 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
    m_skip = MixerSession(
        tracks=(
            MixerTrack("T1", "Audio", "Stereo", output_bus="Master"),
            MixerTrack("RefSkip", "Audio", "Stereo", output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_skip = build_signal_flow(
        m_skip,
        leaf_audio={"T1": LeafAudioInput(np.column_stack((s1, s1)), sr, -12.0, 12.0), "RefSkip": LeafAudioInput(np.column_stack((s_skip, s_skip)), sr, 0.0, 0.0)},
        leaf_metadata={"T1": {"has_intrinsic": True, "intrinsic_gain_db": -12.0}, "RefSkip": {"is_skipped": True}},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_skip.nodes["Master"].post_fader_peak_db is not None and g_skip.nodes["Master"].post_fader_peak_db > 0.0
    assert g_skip.balance_validation["dry_output_verified"] is False
    assert g_skip.balance_validation["status"] == "unconverged"

    # 3. Broken cancellation when one inverted leg is Skip re-sums BUS to non-silent peak
    sa = (10.0 ** (-1.94 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
    m_can = MixerSession(
        tracks=(
            MixerTrack("SigA", "Audio", "Stereo", output_bus="BUS"),
            MixerTrack("SigB_Skip", "Audio", "Stereo", output_bus="BUS"),
            MixerTrack("BUS", "Aux", "Stereo", input_bus="BUS", output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_can = build_signal_flow(
        m_can,
        leaf_audio={"SigA": LeafAudioInput(np.column_stack((sa, sa)), sr, -4.0, 4.0), "SigB_Skip": LeafAudioInput(np.column_stack((-sa, -sa)), sr, 0.0, 0.0)},
        leaf_metadata={"SigA": {"has_intrinsic": True, "intrinsic_gain_db": -4.0}, "SigB_Skip": {"is_skipped": True}},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_can.nodes["BUS"].pre_fader_peak_db is not None and g_can.nodes["BUS"].pre_fader_peak_db > -20.0
    assert g_can.nodes["BUS"].cancellation_residual_db is not None
    assert g_can.nodes["BUS"].classification != "Silent"


def test_include_sends_realized_resum_reevaluates_stem_print_tap_and_custom_tp_limit() -> None:
    """include_sends=True re-evaluates FX-return stem-print taps after realized re-sum and honors custom true_peak_limit_dbtp."""
    from sessionpreplib.models import SessionContext
    from sessionpreplib.signal_flow import MixerSend, PROTOOLS_GAIN_LIMITS, TrimPluginInfo
    from sessionpreplib.signal_flow.v13_runner import extract_session_phase3_specs

    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    sv1 = (10.0 ** (-18.0 / 20.0)) * np.sin(2.0 * math.pi * 440.0 * t)
    sv2 = (10.0 ** (-18.0 / 20.0)) * np.sin(2.0 * math.pi * 550.0 * t)
    trim = TrimPluginInfo("trim", "Trim", 0.0, -144.0, 12.0, True, False, True, 1)
    mixer = MixerSession(
        tracks=(
            MixerTrack("Vocal1", "Audio", "Stereo", output_bus="MIX 1", volume_db=-21.0, sends=[MixerSend("Verb", "A", volume_db=12.0, is_pre_fader=False)]),
            MixerTrack("Vocal2", "Audio", "Stereo", output_bus="MIX 1", volume_db=-21.0),
            MixerTrack("MIX 1", "Aux", "Stereo", input_bus="MIX 1", output_bus="Master", slot_a_trim=trim),
            MixerTrack("Verb", "Aux", "Stereo", input_bus="Verb", output_bus="Master", volume_db=9.0),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g = build_signal_flow(
        mixer,
        leaf_audio={"Vocal1": LeafAudioInput(np.column_stack((sv1, sv1)), sr, 0.0, -21.0), "Vocal2": LeafAudioInput(np.column_stack((sv2, sv2)), sr, 0.0, -21.0)},
        stem_print_taps=[("Verb", "post_fader", -1.0, -2.0)],
        include_sends=True, attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    sp = g.balance_validation["stem_print_results"][0]
    assert g.nodes["Verb"].post_fader_peak_db is not None and g.nodes["Verb"].post_fader_peak_db > 0.0
    assert sp["measured_peak_db"] == pytest.approx(g.nodes["Verb"].post_fader_peak_db, abs=0.05)
    assert sp["true_peak_limit_dbtp"] == pytest.approx(-2.0)
    assert sp["passed"] is False and g.balance_validation["dry_output_verified"] is False

    s_p3 = SessionContext(
        tracks=[],
        config={},
        stem_print_taps=[
            {"node_name": "Verb", "tap_point": "post_fader", "peak_limit_db": -1.0, "true_peak_limit_dbtp": -2.0},
            {"node_name": "BusOnly", "tap_point": "pre_fader", "peak_limit_db": -1.0, "true_peak_limit_dbtp": None},
        ],
    )
    taps, _, _ = extract_session_phase3_specs(s_p3)
    assert taps == (("Verb", "post_fader", -1.0, -2.0), ("BusOnly", "pre_fader", -1.0, None))


def test_all_skip_session_enforces_dry_output_safety_on_clipping_and_safe_masters() -> None:
    """All-Skip sessions fail closed when clipping Master or direct output, and verify when within dry-output caps."""
    from sessionpreplib.signal_flow import PROTOOLS_GAIN_LIMITS

    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    s_clip = (10.0 ** (5.02 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
    s_safe = (10.0 ** (-5.0 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)

    # 1. All-Skip clipping Master (+5.02 dBFS) -> unconverged, dry_output_verified=False, non-empty diagnostics
    m_clip = MixerSession(
        tracks=(
            MixerTrack("SkipHot", "Audio", "Stereo", output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_clip = build_signal_flow(
        m_clip,
        leaf_audio={"SkipHot": LeafAudioInput(np.column_stack((s_clip, s_clip)), sr, 0.0, 0.0)},
        leaf_metadata={"SkipHot": {"is_skipped": True}},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv_clip = g_clip.balance_validation
    assert g_clip.nodes["Master"].post_fader_peak_db == pytest.approx(5.02, abs=0.05)
    assert bv_clip["dry_output_verified"] is False
    assert bv_clip["status"] == "unconverged" and bv_clip["converged"] is False
    assert bv_clip["conflict_diagnostics"]

    # 2. All-Skip direct external output without Master track (+5.02 dBFS) -> unconverged
    m_dir = MixerSession(
        tracks=(MixerTrack("SkipDir", "Audio", "Stereo", output_bus="Analog 1-2"),),
        sample_rate=sr,
    )
    g_dir = build_signal_flow(
        m_dir,
        leaf_audio={"SkipDir": LeafAudioInput(np.column_stack((s_clip, s_clip)), sr, 0.0, 0.0)},
        leaf_metadata={"SkipDir": {"is_skipped": True}},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv_dir = g_dir.balance_validation
    assert bv_dir["dry_output_verified"] is False
    assert bv_dir["status"] == "unconverged" and bv_dir["converged"] is False

    # 3. All-Skip safe Master (-5.0 dBFS) -> verified
    m_safe = MixerSession(
        tracks=(
            MixerTrack("SkipSafe", "Audio", "Stereo", output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_safe = build_signal_flow(
        m_safe,
        leaf_audio={"SkipSafe": LeafAudioInput(np.column_stack((s_safe, s_safe)), sr, 0.0, 0.0)},
        leaf_metadata={"SkipSafe": {"is_skipped": True}},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv_safe = g_safe.balance_validation
    assert bv_safe["dry_output_verified"] is True
    assert bv_safe["status"] == "verified" and bv_safe["converged"] is True


def test_realized_resum_allows_hot_intermediate_bus_quarantines_nan_and_ignores_no_output_aux() -> None:
    """Realized re-sum allows > -2 dBFS intermediate bus ahead of MIX, fails closed on NaN, and ignores No-Output Aux."""
    from sessionpreplib.signal_flow import MixerSend, PROTOOLS_GAIN_LIMITS, TrimPluginInfo

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _burst(pk_db: float, freq: float, idx_off: int) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * math.pi * freq * t)
        s[n // 4 + idx_off] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    # 1. Hot intermediate DrumBus (> -2 dBFS post-fader) + quiet Skip track -> MIX trims Master safely to <= -2 dBFS
    trm = TrimPluginInfo("trackcontrol", "TrackControl", 0.0, -48.0, 48.0, True, False, True, 2)
    tracks = [
        MixerTrack("DrumHit", "Audio", "Stereo", output_bus="DrumBus"),
        MixerTrack("RoomSkip", "Audio", "Stereo", output_bus="DrumBus"),
        MixerTrack("DrumBus", "Aux", "Stereo", input_bus="DrumBus", output_bus="MIX", slot_a_trim=trm),
    ]
    leaf_audio = {
        "DrumHit": LeafAudioInput(_burst(-2.5, 180.0, 0), sr, -3.5, 3.5),
        "RoomSkip": LeafAudioInput(_burst(-45.0, 240.0, 5), sr, 0.0, 0.0),
    }
    leaf_meta: dict[str, dict[str, object]] = {
        "DrumHit": {"has_intrinsic": True, "intrinsic_gain_db": -3.5},
        "RoomSkip": {"is_skipped": True},
    }
    for i in range(1, 5):
        qn, bn = f"Q{i}", f"QBus{i}"
        tracks.append(MixerTrack(qn, "Audio", "Stereo", output_bus=bn))
        tracks.append(MixerTrack(bn, "Aux", "Stereo", input_bus=bn, output_bus="MIX", slot_a_trim=trm))
        leaf_audio[qn] = LeafAudioInput(_burst(-18.0, 260.0 + 30.0 * i, i * 10), sr, 12.0, -12.0)
        leaf_meta[qn] = {"has_intrinsic": True, "intrinsic_gain_db": 12.0}
    tracks.extend([
        MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=trm),
        MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
    ])
    g_hot = build_signal_flow(
        MixerSession(tracks=tuple(tracks), sample_rate=sr),
        leaf_audio=leaf_audio, leaf_metadata=leaf_meta,
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv_h = g_hot.balance_validation
    assert g_hot.nodes["DrumBus"].pre_fader_peak_db is not None and g_hot.nodes["DrumBus"].pre_fader_peak_db <= -5.95
    assert g_hot.nodes["DrumBus"].post_fader_peak_db is not None and g_hot.nodes["DrumBus"].post_fader_peak_db > -2.0
    assert g_hot.nodes["Master"].post_fader_peak_db is not None and g_hot.nodes["Master"].post_fader_peak_db <= -2.0
    assert bv_h["dry_output_verified"] is True and bv_h["converged"] is True
    assert "non-finite" not in str(bv_h["conflict_diagnostics"]).lower()

    # 2. Actual NaN sample in stream_realized_verification must return safe=False and flag has_non_finite
    buf_nan = np.full((1024, 2), 0.1, dtype=np.float64)
    buf_nan[100, 0] = np.nan
    t_nan = {"L1": _make_track("L1", "Audio", "Master"), "Master": _make_track("Master", "Master", "Out", in_bus="Master")}
    an_nan = StreamingDagAnalyzer(["L1", "Master"], [SignalFlowEdge("L1", "Master", "Master")], t_nan, session_sr=sr)
    meas_nan, safe_nan = an_nan.stream_realized_verification(
        {"L1": BlockStreamSource.from_array(buf_nan, sr)}, {"L1": (0.0, 0.0), "Master": (0.0, 0.0)}, {"Master"},
    )
    assert meas_nan["Master"].rms.has_non_finite is True and safe_nan is False

    # 3. No-Output send-fed metering Aux (output_bus=None) > 0 dBFS does not trip Master dry-output verification
    m_noout = MixerSession(
        tracks=(
            MixerTrack("Vox", "Audio", "Stereo", output_bus="Master", sends=[MixerSend("KeyAux", "A", volume_db=12.0, is_pre_fader=False)]),
            MixerTrack("KeyAux", "Aux", "Stereo", input_bus="KeyAux", output_bus="", volume_db=6.0),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_no = build_signal_flow(
        m_noout,
        leaf_audio={"Vox": LeafAudioInput(_burst(-12.0, 300.0, 0), sr, 6.0, -6.0)},
        leaf_metadata={"Vox": {"has_intrinsic": True, "intrinsic_gain_db": 6.0}},
        include_sends=True, attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_no.nodes["KeyAux"].post_fader_peak_db is not None and g_no.nodes["KeyAux"].post_fader_peak_db > 0.0
    assert g_no.balance_validation["dry_output_verified"] is True and g_no.balance_validation["converged"] is True


def test_realized_resum_muted_and_pan_silent_sinks_stay_silent_and_quarantines_upstream_nan() -> None:
    """Muted/pan-silent sinks stay None during realized re-sum without false errors, and upstream replay NaN sets error."""
    from sessionpreplib.signal_flow import MixerSend, PROTOOLS_GAIN_LIMITS, TrimPluginInfo

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _burst(pk_db: float, freq: float, idx_off: int = 0) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * math.pi * freq * t)
        s[n // 4 + idx_off] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    # 1. Muted cue sink + muted parallel Aux downstream of re-summed nonuniform MIX -> Master stay None & verified
    trm = TrimPluginInfo("trackcontrol", "TrackControl", 0.0, -48.0, 48.0, True, False, True, 2)
    tracks = [
        MixerTrack("DrumHit", "Audio", "Stereo", output_bus="DrumBus"),
        MixerTrack("RoomSkip", "Audio", "Stereo", output_bus="DrumBus"),
        MixerTrack("DrumBus", "Aux", "Stereo", input_bus="DrumBus", output_bus="MIX", slot_a_trim=trm),
        MixerTrack("MutedCrush", "Aux", "Stereo", input_bus="DrumBus", output_bus="Master", volume_db=6.0, is_muted=True),
        MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=trm),
        MixerTrack("MutedCueSink", "Aux", "Stereo", input_bus="MIX", output_bus="Out 3-4", volume_db=6.0, is_muted=True),
        MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
    ]
    g_m = build_signal_flow(
        MixerSession(tracks=tuple(tracks), sample_rate=sr),
        leaf_audio={"DrumHit": LeafAudioInput(_burst(-2.5, 180.0), sr, -3.5, 3.5), "RoomSkip": LeafAudioInput(_burst(-45.0, 240.0, 5), sr, 0.0, 0.0)},
        leaf_metadata={"DrumHit": {"has_intrinsic": True, "intrinsic_gain_db": -3.5}, "RoomSkip": {"is_skipped": True}},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv_m = g_m.balance_validation
    assert bv_m["dry_output_verified"] is True and bv_m["converged"] is True
    assert "non-finite" not in str(bv_m["conflict_diagnostics"]).lower()
    for mname in ("MutedCrush", "MutedCueSink"):
        assert g_m.nodes[mname].post_fader_peak_db is None
        assert g_m.nodes[mname].post_fader_rms_db is None
        assert g_m.nodes[mname].post_fader_true_peak_db is None

    # 2. include_sends=True into MutedVerb sink + hard-balanced Left pan-silent sink fed Right-only audio
    right_only = np.column_stack((np.zeros(n, dtype=np.float64), _burst(-6.0, 300.0)[:, 0]))
    m_sp = MixerSession(
        tracks=(
            MixerTrack("Vox", "Audio", "Stereo", output_bus="Master", sends=[
                MixerSend("MutedVerb", "A", volume_db=6.0, is_pre_fader=False),
                MixerSend("BalLeftSink", "B", volume_db=0.0, is_pre_fader=False),
            ]),
            MixerTrack("MutedVerb", "Aux", "Stereo", input_bus="MutedVerb", output_bus="Out 3-4", volume_db=6.0, is_muted=True),
            MixerTrack("BalLeftSink", "Aux", "Stereo", input_bus="BalLeftSink", output_bus="Out 5-6", volume_db=8.0, stereo_balance=-100.0),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_sp = build_signal_flow(
        m_sp,
        leaf_audio={"Vox": LeafAudioInput(right_only, sr, 0.0, 0.0)},
        leaf_metadata={"Vox": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        include_sends=True, attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
    )
    assert g_sp.nodes["MutedVerb"].post_fader_peak_db is None
    assert g_sp.nodes["BalLeftSink"].post_fader_peak_db is None
    assert g_sp.balance_validation["dry_output_verified"] is True and g_sp.balance_validation["converged"] is True
    assert not g_sp.balance_validation["conflict_diagnostics"]

    # 3. non_finite_out captures upstream leaf NaN even when target_nodes only asks for Master
    buf_nan = np.full((1024, 2), 0.1, dtype=np.float64)
    buf_nan[100, 0] = np.nan
    t_nan = {"L1": _make_track("L1", "Audio", "Master"), "Master": _make_track("Master", "Master", "Out", in_bus="Master")}
    an_nan = StreamingDagAnalyzer(["L1", "Master"], [SignalFlowEdge("L1", "Master", "Master")], t_nan, session_sr=sr)
    nf_out: set[str] = set()
    _meas, safe_nan = an_nan.stream_realized_verification(
        {"L1": BlockStreamSource.from_array(buf_nan, sr)},
        {"L1": (0.0, 0.0), "Master": (0.0, 0.0)},
        {"Master"},
        non_finite_out=nf_out,
    )
    assert safe_nan is False and "L1" in nf_out and "Master" in nf_out


def test_broken_cancellation_exempts_muted_and_insert_free_folders_and_clears_stale_resum_meters() -> None:
    """Broken cancellation exempts muted and insert-free folders, fails closed on insert-bearing folders, and clears stale re-sum meters."""
    from typing import Any
    from sessionpreplib.signal_flow import MixerInsert, MixerSend, PROTOOLS_GAIN_LIMITS, SignalFlowNode
    from sessionpreplib.signal_flow.v13_runner import _quarantine_resum_non_finite, _refresh_sink_dry_output_peaks

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr
    sig = (10.0 ** (2.0 / 20.0)) * np.sin(2.0 * math.pi * 240.0 * t)
    buf_pos = np.column_stack((sig, sig))
    buf_neg = -buf_pos

    # 1. Opposite-polarity SigA + SigB_Skip into muted send-fed FX return + active insert-free CancelFolder -> Master
    def _run_cancel_case(folder_inserts: list[MixerInsert]) -> Any:
        sends = [MixerSend("MutedCancelVerb", "A", volume_db=0.0, is_pre_fader=False)]
        mixer = MixerSession(
            tracks=(
                MixerTrack("SigA", "Audio", "Stereo", output_bus="CancelFolder", sends=sends),
                MixerTrack("SigB_Skip", "Audio", "Stereo", output_bus="CancelFolder", sends=sends),
                MixerTrack("MutedCancelVerb", "Aux", "Stereo", input_bus="MutedCancelVerb", output_bus="Master", is_muted=True, inserts=[MixerInsert(1, "Verb", True)]),
                MixerTrack("CancelFolder", "RoutingFolder", "Stereo", input_bus="CancelFolder", output_bus="Master", inserts=folder_inserts),
                MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
            ),
            sample_rate=sr,
        )
        return build_signal_flow(
            mixer,
            leaf_audio={"SigA": LeafAudioInput(buf_pos, sr, -8.0, 8.0), "SigB_Skip": LeafAudioInput(buf_neg, sr, 0.0, 0.0)},
            leaf_metadata={"SigA": {"has_intrinsic": True, "intrinsic_gain_db": -8.0}, "SigB_Skip": {"is_skipped": True}},
            config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
            include_sends=True, attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
        )

    g_clean = _run_cancel_case([])
    bv_clean = g_clean.balance_validation
    assert bv_clean["converged"] is True and bv_clean["dry_output_verified"] is True
    assert "MutedCancelVerb" not in bv_clean["cancellation_silent_nodes"]
    assert g_clean.nodes["CancelFolder"].staged is False
    assert not bv_clean["conflict_diagnostics"]

    # Positive control: insert-bearing CancelFolder fails closed when broken cancellation exceeds insert cap
    g_ins = _run_cancel_case([MixerInsert(1, "Comp", True)])
    assert g_ins.balance_validation["status"] == "unconverged"
    assert g_ins.balance_validation["converged"] is False
    assert g_ins.balance_validation["conflict_diagnostics"]

    # 2. Realized re-sum cancelling to exact 0.0 silence clears stale baseline meters and dry_output_peak_db
    sig6 = (10.0 ** (-6.0 / 20.0)) * np.sin(2.0 * math.pi * 220.0 * t)
    b6_pos = np.column_stack((sig6, sig6))
    b6_neg = -b6_pos
    m_z = MixerSession(
        tracks=(
            MixerTrack("Sub1", "Audio", "Stereo", output_bus="BUS", volume_db=-0.04),
            MixerTrack("Sub2", "Audio", "Stereo", output_bus="BUS", volume_db=0.0),
            MixerTrack("BUS", "Aux", "Stereo", input_bus="BUS", output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_z = build_signal_flow(
        m_z,
        leaf_audio={"Sub1": LeafAudioInput(b6_pos, sr, 0.0, -0.04), "Sub2": LeafAudioInput(b6_neg, sr, 0.0, 0.0)},
        leaf_metadata={"Sub1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}, "Sub2": {"is_skipped": True}},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=PROTOOLS_GAIN_LIMITS,
        fader_step_db=0.1, leaf_quant_step_db=0.1,
    )
    for z_nm in ("BUS", "Master"):
        assert g_z.nodes[z_nm].pre_insert_peak_db is None
        assert g_z.nodes[z_nm].pre_fader_peak_db is None
        assert g_z.nodes[z_nm].post_fader_peak_db is None
        assert g_z.nodes[z_nm].classification == "Silent"
    assert g_z.balance_validation["dry_output_peak_db"] is None

    # 3. Quarantining the only sink clears stale outcome.dry_output_peak_db / dry_output_true_peak_db to None
    from types import SimpleNamespace
    from sessionpreplib.signal_flow.dag_placement import BaselineNodeMetrics

    nd_m = SignalFlowNode(track_name="Master", track_type="Master", format="Stereo", post_fader_peak_db=-6.0)
    out_stub = SimpleNamespace(
        dry_output_peak_db=-6.0, dry_output_true_peak_db=-5.8,
        unrounded_node_peaks={"Master": (-6.0, -6.0, -5.8, -5.8)},
        dry_output_verified=True, feasible=True, conflict_diagnostics=[],
    )
    _quarantine_resum_non_finite("Master", nd_m, out_stub, "Non-finite samples detected on Master during verification")  # type: ignore[arg-type]
    bm_m = BaselineNodeMetrics("Master", False, True, True, False, False, 0.0, 0.0, -6.0, -18.0, -5.8, -6.0, -18.0, -5.8, True, 0.0, "Peak", "Normal")
    inp_stub = SimpleNamespace(order=["Master"], audio_tracks={"Master": _make_track("Master", "Master", "Out", in_bus="Master")})
    _refresh_sink_dry_output_peaks(inp_stub, out_stub, {"Master": bm_m}, {"Master": []})  # type: ignore[arg-type]
    assert out_stub.dry_output_peak_db is None and out_stub.dry_output_true_peak_db is None
    assert out_stub.feasible is False and out_stub.dry_output_verified is False
