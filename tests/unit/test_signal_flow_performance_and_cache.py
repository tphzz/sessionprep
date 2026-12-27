"""Unit tests for Signal Flow DSP speedup parity, dynamic Kahn parallelism, and solver-input LRU caching."""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time
from typing import Any
import warnings

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import get_gated_rms_data, resolve_rms_anchor
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_signal_flow import preview_dawproject_signal_flow
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    ProcessorResult,
    SessionContext,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.signal_flow import (
    HostGainLimits,
    LeafAudioInput,
    MixerInsert,
    MixerSession,
    MixerTrack,
    Slot1Inspection,
    TrimPluginInfo,
    TrimPolicyConfig,
    build_signal_flow,
    clear_signal_flow_cache,
    leaf_file_signatures_from_entries,
)
from sessionpreplib.signal_flow import solver as sf_solver
from sessionpreplib.signal_flow.math import (
    ScaledContrib,
    accumulate_into,
    accumulate_scaled_chunked,
    adapt_for_target,
    has_audible_energy,
    measure_buffer,
    normalize_track_buffer,
)


def _make_sparse_signal(sr: int, duration_sec: float, channels: int, seed: int = 7) -> np.ndarray:
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)
    sig = np.zeros((n, channels) if channels > 1 else (n,), dtype=np.float64)
    # Three bursts of different amplitudes + brief trailing hit
    for start_s, dur_s, freq, amp in (
        (0.10, 0.25, 220.0, 0.25),
        (0.45, 0.25, 440.0, 0.55),
        (1.10, 0.22, 330.0, 0.18),
    ):
        s0, s1 = int(start_s * sr), min(n, int((start_s + dur_s) * sr))
        if s1 - s0 < 2:
            continue
        env = np.hanning(s1 - s0)
        burst = amp * env * (0.7 * np.sin(2.0 * np.pi * freq * t[s0:s1]) + 0.3 * rng.standard_normal(s1 - s0))
        if channels == 1:
            sig[s0:s1] += burst
        else:
            sig[s0:s1, 0] += burst
            sig[s0:s1, 1] += 0.8 * burst
    return sig


def test_linear_threshold_gating_matches_log_gate_exact() -> None:
    """Linear-power relative gating in get_gated_rms_data matches log10 gating across edge gates & bad inputs."""
    sr = 48000
    sig = _make_sparse_signal(sr, 2.0, channels=2, seed=11)
    tc = TrackContext("S.wav", "", sig, sr, 2, len(sig), "64", "DOUBLE", 2.0)
    for gate_db in (0.0, 20.0, 40.0, 60.0, -10.0, math.inf, -math.inf, float("nan")):
        res = get_gated_rms_data(tc, 400, "avg", gate_db)
        wmeans = res["window_means"]
        max_mean = float(np.max(wmeans))
        max_db = 10.0 * math.log10(max_mean)
        assert res["max_window_db"] == pytest.approx(max_db, abs=1e-12)
        if math.isfinite(gate_db) and gate_db >= 0.0:
            with np.errstate(divide="ignore"):
                wdb = np.where(wmeans > 0.0, 10.0 * np.log10(np.maximum(wmeans, 1e-300)), -np.inf)
            expected_mask = (wmeans > 0.0) & (wdb >= max_db - gate_db - 1e-12)
            assert int(np.sum(res["active_mask"] != expected_mask)) <= 2
        else:
            # Inf gate includes all positive; -inf/NaN/negative finite excludes all -> fallback to all positive
            np.testing.assert_array_equal(res["active_mask"], wmeans > 0.0)

    # Subnormal float64 input must not raise or emit RuntimeWarning
    sub_arr = np.zeros(sr, dtype=np.float64)
    sub_arr[100:200] = np.finfo(np.float64).smallest_subnormal
    sub_tc = TrackContext("Sub.wav", "", sub_arr, sr, 1, sr, "64", "DOUBLE", 1.0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sub_res = get_gated_rms_data(sub_tc, 400, "avg", 40.0)
    assert not [w for w in rec if issubclass(w.category, RuntimeWarning)]
    assert sub_res["max_window_db"] == float("-inf")

    for bad_val in (np.nan, np.inf, -np.inf):
        bad = sig.copy()
        bad[100, 0] = bad_val
        bad_tc = TrackContext("Bad.wav", "", bad, sr, 2, len(bad), "64", "DOUBLE", 2.0)
        with pytest.raises(ValueError, match="non-finite"):
            get_gated_rms_data(bad_tc, 400, "avg", 40.0)


@pytest.mark.parametrize("sr", [44100, 48000, 88200, 96000, 176400, 192000])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("stereo_mode", ["avg", "sum"])
@pytest.mark.parametrize("rms_anchor", ["percentile", "max"])
def test_subblock_measure_buffer_matches_exact_hop_across_signals_and_rates(
    sr: int, channels: int, stereo_mode: str, rms_anchor: str,
) -> None:
    """1 ms cancellation-free sub-block measure_buffer preserves exact peak and < 0.01 dB RMS parity up to 192 kHz."""
    dur = 1.0 if sr >= 176400 else 2.0
    base = _make_sparse_signal(sr, dur, channels=channels, seed=19)
    tail_len = 17
    tail = np.full((tail_len, channels) if channels > 1 else (tail_len,), 0.72, dtype=np.float64)
    buf = np.concatenate([base, tail], axis=0)
    cfg = {
        "window": 400,
        "stereo_mode": stereo_mode,
        "gate_relative_db": 40.0,
        "rms_anchor": rms_anchor,
        "rms_percentile": 95.0,
        "dbfs_convention": "standard",
    }
    pk_exact, rms_exact, cls_exact, _, err_exact = measure_buffer(buf, sr, None, cfg, -6.0, -18.0, exact_hop=True)
    pk_fast, rms_fast, cls_fast, _, err_fast = measure_buffer(buf, sr, None, cfg, -6.0, -18.0, exact_hop=False)

    assert err_exact is None and err_fast is None
    assert cls_exact == cls_fast and cls_exact in ("Peak", "RMS")
    assert pk_exact is not None and pk_fast is not None
    assert rms_exact is not None and rms_fast is not None
    assert pk_fast == pytest.approx(pk_exact, abs=1e-12)
    assert rms_fast == pytest.approx(rms_exact, abs=0.01)


def test_subblock_measure_buffer_musical_signals_short_windows_swap_symmetry_and_independent_oracle() -> None:
    """Verify calibrated tones, white/pink noise, DC, short windows (4-50 ms), 8/384 kHz, L<->R symmetry, and resolve_rms_anchor."""
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    rng = np.random.default_rng(123)
    white = 0.25 * rng.standard_normal(sr)
    freqs = np.fft.rfftfreq(sr, 1.0 / sr)
    pink_spec = np.fft.rfft(white) / np.maximum(np.sqrt(np.maximum(freqs, 1.0)), 1.0)
    pink = np.fft.irfft(pink_spec, n=sr)
    pink *= 0.25 / max(1e-9, float(np.max(np.abs(pink))))

    # 1. Calibrated tones (20 Hz, 1 kHz, 15 kHz), white, pink, DC against independent audio.resolve_rms_anchor
    cfg = {"window": 400, "stereo_mode": "avg", "gate_relative_db": 40.0, "rms_anchor": "percentile", "rms_percentile": 95.0}
    for sig in (
        0.5 * np.sin(2.0 * np.pi * 20.0 * t),
        0.5 * np.sin(2.0 * np.pi * 1000.0 * t),
        0.5 * np.sin(2.0 * np.pi * 15000.0 * t),
        white,
        pink,
        np.full(sr, 0.5, dtype=np.float64),
    ):
        tc = TrackContext("Sig.wav", "", sig, sr, 1, sr, "64", "DOUBLE", 1.0)
        oracle = resolve_rms_anchor(tc, 400, "avg", 40.0, "percentile", 95.0)["rms_anchor_db"]
        pk_f, rms_f, _, _, err_f = measure_buffer(sig, sr, None, cfg, -6.0, -18.0, exact_hop=False)
        assert err_f is None and pk_f == pytest.approx(20.0 * math.log10(float(np.max(np.abs(sig)))), abs=1e-12)
        assert rms_f == pytest.approx(oracle, abs=0.01)

    # 2. Short windows (4, 10, 50 ms) on half-hop offset burst stay strictly <= 0.01 dB vs exact_hop
    for win_ms in (4, 10, 50):
        wlen = round(win_ms * sr / 1000)
        burst = np.zeros(sr // 2, dtype=np.float64)
        burst[1003 : 1003 + wlen] = 0.5
        wcfg = {**cfg, "window": win_ms, "rms_anchor": "max"}
        _, rms_e, _, _, _ = measure_buffer(burst, sr, None, wcfg, -6.0, -18.0, exact_hop=True)
        _, rms_f, _, _, _ = measure_buffer(burst, sr, None, wcfg, -6.0, -18.0, exact_hop=False)
        assert rms_f == pytest.approx(rms_e, abs=0.01)

    # 3. Edge rates (8 kHz, 384 kHz) stay finite and accurate
    for edge_sr in (8000, 384000):
        n = edge_sr // 2
        edge_sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(n) / edge_sr)
        pk_e, rms_e, _, _, err_e = measure_buffer(edge_sig, edge_sr, None, cfg, -6.0, -18.0, exact_hop=True)
        pk_f, rms_f, _, _, err_f = measure_buffer(edge_sig, edge_sr, None, cfg, -6.0, -18.0, exact_hop=False)
        assert err_e is None and err_f is None
        assert pk_f == pytest.approx(pk_e, abs=1e-12)
        assert rms_f == pytest.approx(rms_e, abs=0.01)

    # 4. Stereo L<->R swap symmetry (< 1e-12 dB)
    st = np.column_stack((0.4 * np.sin(2.0 * np.pi * 300.0 * t), 0.15 * pink))
    for sm in ("avg", "sum"):
        scfg = {**cfg, "stereo_mode": sm}
        pk1, rms1, _, _, _ = measure_buffer(st, sr, None, scfg, -6.0, -18.0, exact_hop=False)
        pk2, rms2, _, _, _ = measure_buffer(st[:, ::-1], sr, None, scfg, -6.0, -18.0, exact_hop=False)
        assert pk1 == pytest.approx(pk2, abs=1e-12)
        assert rms1 == pytest.approx(rms2, abs=1e-12)


def test_subblock_measure_buffer_edge_cases_short_extreme_scale_subnormal_cancellation_and_nonfinite() -> None:
    """measure_buffer handles short clips, -160 dBFS cancellation, subnormals, 1e+/-120 scaling, silence, and NaN/Inf."""
    sr = 48000
    cfg = {"window": 400, "stereo_mode": "avg", "gate_relative_db": 40.0, "rms_anchor": "percentile", "rms_percentile": 95.0}

    # 1. Short clip (< 400 ms window)
    short = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / sr)
    pk_e, rms_e, cls_e, _, _ = measure_buffer(short, sr, None, cfg, -6.0, -18.0, exact_hop=True)
    pk_f, rms_f, cls_f, _, _ = measure_buffer(short, sr, None, cfg, -6.0, -18.0, exact_hop=False)
    assert cls_e == cls_f and cls_e in ("Peak", "RMS")
    assert pk_f == pytest.approx(pk_e, abs=1e-12)
    assert rms_f == pytest.approx(rms_e, abs=1e-12)

    # 2. Catastrophic prefix-sum cancellation guard (1.0 impulse + -160 dBFS tail; naive np.cumsum fails!)
    canc = np.full(sr * 2, 10.0 ** (-160.0 / 20.0), dtype=np.float64)
    canc[100] = 1.0
    w_samples = round(0.4 * sr)
    naive_cs = np.concatenate(([0.0], np.cumsum(canc * canc, dtype=np.float64)))
    naive_tail = (naive_cs[w_samples:] - naive_cs[:-w_samples])[w_samples:]
    assert not np.any(naive_tail > 0.0)  # Prove naive float64 prefix-sum catastrophically cancels tail to 0!
    pk_c, rms_c, _, _, err_c = measure_buffer(canc, sr, None, {**cfg, "gate_relative_db": 200.0}, -6.0, -18.0, exact_hop=False)
    assert err_c is None and pk_c == pytest.approx(0.0, abs=1e-12)
    assert rms_c is not None and rms_c == pytest.approx(-160.0, abs=0.01)

    # 3. Subnormal float64 inputs must classify as Noise Floor with 0 RuntimeWarnings
    for amp in (5.0e-309, 1.0e-315, float(np.finfo(np.float64).smallest_subnormal)):
        sub = np.zeros(sr, dtype=np.float64)
        sub[1000:2000] = amp
        for eh in (False, True):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                pk_u, rms_u, cls_u, _, err_u = measure_buffer(sub, sr, None, cfg, -6.0, -18.0, exact_hop=eh)
            assert not [w for w in rec if issubclass(w.category, RuntimeWarning)]
            assert err_u is None and cls_u == "Noise Floor" and pk_u is not None and math.isfinite(pk_u)
            assert rms_u is None or math.isfinite(rms_u)

    # 4. Extreme normal scaling (1e-120 and 1e120) without float64 x^2 underflow or overflow
    for scale, expected_pk, expected_cls in ((1e-120, -2400.0, "Noise Floor"), (1e120, 2400.0, "RMS")):
        scaled = np.full(sr, scale, dtype=np.float64)
        pk_s, rms_s, cls_s, _, err_s = measure_buffer(scaled, sr, None, cfg, -6.0, -18.0, exact_hop=False)
        assert err_s is None and cls_s == expected_cls
        assert pk_s == pytest.approx(expected_pk, abs=1e-6)
        assert rms_s == pytest.approx(expected_pk, abs=1e-6)

    # 5. Silent, NaN/Inf, invalid samplerate, and stereo non-aliasing copy guarantee
    zeros = np.zeros((sr // 2, 2), dtype=np.float64)
    assert not has_audible_energy(zeros)
    assert measure_buffer(zeros, sr, None, cfg, -6.0, -18.0, exact_hop=False)[2] == "Silent"
    for bad_arr in (np.array([0.1, np.nan, 0.2]), np.array([0.1, np.inf, 0.2])):
        assert measure_buffer(bad_arr, sr, None, cfg, -6.0, -18.0, exact_hop=False)[2] == "Error"
    assert measure_buffer(short, 0, None, cfg, -6.0, -18.0, exact_hop=False)[2] == "Error"
    owner = np.ascontiguousarray(np.ones((64, 2), dtype=np.float64))
    normed = normalize_track_buffer(owner, is_mono=False)
    assert normed is not None and not np.shares_memory(owner, normed)


@pytest.mark.parametrize("src_fmt,dst_fmt,pan_l,pan_r,bal,pan_law,comp", [
    ("Mono", "Mono", 0.0, None, None, -3.0, False),
    ("Stereo", "Stereo", -100.0, 100.0, 0.0, -3.0, False),
    ("Mono", "Stereo", 0.0, None, None, -3.0, False),
    ("Mono", "Stereo", -50.0, None, None, -4.5, False),
    ("Mono", "Stereo", 75.0, None, None, -6.0, True),
    ("Mono", "Stereo", 0.0, None, None, 0.0, False),
    ("Stereo", "Mono", -100.0, 100.0, 0.0, -3.0, False),
    ("Stereo", "Stereo", -100.0, 100.0, -40.0, -3.0, False),
    ("Stereo", "Stereo", -50.0, 50.0, None, -3.0, False),
])
def test_single_feeder_bypass_matches_materialized_sum_across_formats_and_pan_laws(
    monkeypatch: pytest.MonkeyPatch,
    src_fmt: str,
    dst_fmt: str,
    pan_l: float | None,
    pan_r: float | None,
    bal: float | None,
    pan_law: float,
    comp: bool,
) -> None:
    """Single-feeder analytical bypass matches forced materialized summing across all formats & pan laws."""
    sr = 48000
    sig = _make_sparse_signal(sr, 1.0, channels=1 if src_fmt == "Mono" else 2, seed=23)
    trim = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True)
    tracks = (
        MixerTrack("Leaf", "Audio", src_fmt, 0, None, False, "B1", volume_db=-2.5, pan_left=pan_l, pan_right=pan_r, stereo_balance=bal),
        MixerTrack("Bus1", "RoutingFolder", dst_fmt, 1, "B1", True, "B2", volume_db=0.0, slot_a_trim=trim),
        MixerTrack("Master", "Master", "Stereo", 2, "B2", True, None, volume_db=0.0),
    )
    mixer = MixerSession(sample_rate=sr, tracks=tracks)
    leaf_audio = {"Leaf": LeafAudioInput(sig, sr, clip_gain_db=1.5, fader_db=-2.5)}
    cfg = {"window": 400, "stereo_mode": "avg", "target_peak": -6.0, "target_rms": -18.0}

    fast_graph = build_signal_flow(
        mixer, leaf_audio, cfg, pan_law_db=pan_law, pan_law_compensated=comp, strict_slot_a=False,
    )
    monkeypatch.setattr(sf_solver, "_try_single_feeder_bypass", lambda *_a, **_kw: None)
    ref_graph = build_signal_flow(
        mixer, leaf_audio, cfg, pan_law_db=pan_law, pan_law_compensated=comp, strict_slot_a=False,
    )

    for nm in ("Leaf", "Bus1", "Master"):
        fn, rn = fast_graph.nodes[nm], ref_graph.nodes[nm]
        assert fn.pre_insert_peak_db == pytest.approx(rn.pre_insert_peak_db, abs=1e-9)
        assert fn.pre_insert_rms_db == pytest.approx(rn.pre_insert_rms_db, abs=0.01)
        assert fn.post_fader_peak_db == pytest.approx(rn.post_fader_peak_db, abs=1e-9)
        assert fn.post_fader_rms_db == pytest.approx(rn.post_fader_rms_db, abs=0.01)
        assert fn.recommended_trim_db == pytest.approx(rn.recommended_trim_db, abs=1e-9)
        assert fn.recommended_fader_db == pytest.approx(rn.recommended_fader_db, abs=1e-9)


def test_multi_feeder_chunked_sum_and_parallel_kahn_match_sequential_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel Kahn ThreadPoolExecutor yields bit-identical DAG results to sequential execution."""
    sr = 48000
    trim = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True)
    tracks: list[MixerTrack] = []
    leaf_audio: dict[str, LeafAudioInput] = {}
    for idx in range(8):
        bus = "B_DRM" if idx < 4 else "B_SYN"
        fmt = "Mono" if idx % 3 == 0 else "Stereo"
        name = f"Track_{idx:02d}"
        dur = 0.8 + 0.07 * idx  # mixed lengths
        sig = _make_sparse_signal(sr, dur, channels=1 if fmt == "Mono" else 2, seed=100 + idx)
        tracks.append(MixerTrack(name, "Audio", fmt, idx, None, False, bus, volume_db=-1.0 * idx))
        leaf_audio[name] = LeafAudioInput(sig, sr, clip_gain_db=0.5, fader_db=-1.0 * idx)
    tracks.extend([
        MixerTrack("DRM", "RoutingFolder", "Stereo", 10, "B_DRM", True, "B_MIX", slot_a_trim=trim),
        MixerTrack("SYN", "RoutingFolder", "Stereo", 11, "B_SYN", True, "B_MIX", slot_a_trim=trim),
        MixerTrack("MIX1", "Aux", "Stereo", 12, "B_MIX", True, "B_MIX2", slot_a_trim=trim),
        MixerTrack("MIX2", "Aux", "Stereo", 13, "B_MIX2", True, "B_OUT"),
        MixerTrack("Master", "Master", "Stereo", 14, "B_OUT", True, None),
    ])
    mixer = MixerSession(sample_rate=sr, tracks=tuple(tracks))
    cfg = {"window": 400, "stereo_mode": "avg", "target_peak": -6.0, "target_rms": -18.0}

    par = build_signal_flow(mixer, leaf_audio, cfg, attenuate_only=True, allow_leaf_convergence=True, strict_slot_a=False)
    monkeypatch.setattr(sf_solver, "_should_use_thread_pool", lambda *_a, **_kw: False)
    seq = build_signal_flow(mixer, leaf_audio, cfg, attenuate_only=True, allow_leaf_convergence=True, strict_slot_a=False)

    assert par.topological_order == seq.topological_order
    assert par.leaf_fader_shift_db == seq.leaf_fader_shift_db
    assert par.balance_validation == seq.balance_validation
    for nm in par.topological_order:
        pn, sn = par.nodes[nm], seq.nodes[nm]
        assert pn.upstream_tracks == sn.upstream_tracks
        assert pn.pre_insert_peak_db == pytest.approx(sn.pre_insert_peak_db, abs=1e-12)
        assert pn.pre_insert_rms_db == pytest.approx(sn.pre_insert_rms_db, abs=1e-12)
        assert pn.recommended_trim_db == sn.recommended_trim_db
        assert pn.recommended_fader_db == sn.recommended_fader_db


def test_parallel_kahn_cancellation_aborts_cleanly_without_hanging() -> None:
    """Triggering cancel_cb mid-run cancels parallel workers and raises InterruptedError promptly."""
    sr = 48000
    sig = _make_sparse_signal(sr, 0.5, channels=2, seed=31)
    tracks = [
        MixerTrack(f"T{i}", "Audio", "Stereo", i, None, False, "B1", volume_db=0.0)
        for i in range(6)
    ] + [
        MixerTrack("Bus1", "RoutingFolder", "Stereo", 10, "B1", True, "B_OUT"),
        MixerTrack("Master", "Master", "Stereo", 11, "B_OUT", True, None),
    ]
    mixer = MixerSession(sample_rate=sr, tracks=tuple(tracks))
    cancelled = threading.Event()
    loaded = [0]

    def _loader(name: str) -> LeafAudioInput:
        loaded[0] += 1
        if loaded[0] >= 2:
            cancelled.set()
        time.sleep(0.02)
        return LeafAudioInput(sig, sr)

    t0 = time.perf_counter()
    with pytest.raises(InterruptedError):
        build_signal_flow(
            mixer,
            None,
            {"window": 400},
            leaf_loader=_loader,
            leaf_gains={f"T{i}": (0.0, 0.0, 0.0) for i in range(6)},
            cancel_cb=cancelled.is_set,
            strict_slot_a=False,
        )
    assert (time.perf_counter() - t0) < 2.0


def test_solver_cache_hit_reuses_graph_without_invoking_loader_and_enforces_strict_slot_a(tmp_path: Path) -> None:
    """Cache hit returns deep copy with zero loader calls and still raises ValueError under strict_slot_a=True."""
    clear_signal_flow_cache()
    sr = 48000
    wav = tmp_path / "Lead.wav"
    sig = _make_sparse_signal(sr, 0.6, channels=2, seed=41)
    sf.write(wav, sig, sr, subtype="PCM_24")

    blocked_insp = Slot1Inspection(status="occupied_other", plugin_id="EQ3", plugin_name="FabFilter Pro-Q 3")
    donor = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True)
    tracks = (
        MixerTrack("Lead", "Audio", "Stereo", 0, None, False, "B1", volume_db=0.0),
        MixerTrack(
            "VOX", "RoutingFolder", "Stereo", 1, "B1", True, "B_OUT",
            inserts=(MixerInsert(0, "FabFilter Pro-Q 3", True, False, "EQ3"),),
            slot_a_inspection=blocked_insp,
        ),
        MixerTrack("Master", "Master", "Stereo", 2, "B_OUT", True, None),
    )
    policy = TrimPolicyConfig(
        preferred_plugin_id="auto",
        preferred_plugin_label="Auto",
        slot_label="Slot A",
        next_slot_label="Slot B",
        donor_by_format={"Stereo": donor},
    )
    mixer = MixerSession(sample_rate=sr, tracks=tracks, donor_trim_by_format={"Stereo": donor}, trim_policy=policy)
    sigs = leaf_file_signatures_from_entries({"lead": str(wav)})
    assert sigs is not None
    calls = [0]

    def _loader(_name: str) -> LeafAudioInput:
        calls[0] += 1
        arr, rate = sf.read(wav, dtype="float64", always_2d=False)
        return LeafAudioInput(arr, int(rate))

    # 1. Cold Preview (strict_slot_a=False) computes & caches graph with blocked_nodes
    g1 = build_signal_flow(
        mixer, None, {"window": 400},
        strict_slot_a=False, leaf_loader=_loader, leaf_gains={"Lead": (0.0, 0.0, 0.0)}, leaf_file_signatures=sigs,
    )
    assert calls[0] == 1
    assert "VOX" in g1.blocked_nodes

    # 2. Second non-strict call hits cache (0 loader calls) & returns an isolated deep copy
    g1.nodes["VOX"].recommended_fader_db = -99.0
    g2 = build_signal_flow(
        mixer, None, {"window": 400},
        strict_slot_a=False, leaf_loader=_loader, leaf_gains={"Lead": (0.0, 0.0, 0.0)}, leaf_file_signatures=sigs,
    )
    assert calls[0] == 1
    assert g2.nodes["VOX"].recommended_fader_db != -99.0

    # 3. strict_slot_a=True hits cache (0 loader calls) AND still raises ValueError on blocked_nodes
    with pytest.raises(ValueError, match="FabFilter Pro-Q 3"):
        build_signal_flow(
            mixer, None, {"window": 400},
            strict_slot_a=True, leaf_loader=_loader, leaf_gains={"Lead": (0.0, 0.0, 0.0)}, leaf_file_signatures=sigs,
        )
    assert calls[0] == 1
    clear_signal_flow_cache()


def test_solver_cache_invalidates_on_file_stat_overrides_routing_ceiling_and_mode_changes(tmp_path: Path) -> None:
    """Solver cache misses on WAV mtime/size change, overrides, leaf drop, ceiling, mode, or explicit clear."""
    clear_signal_flow_cache()
    sr = 48000
    wav1, wav2 = tmp_path / "A.wav", tmp_path / "B.wav"
    sig = _make_sparse_signal(sr, 0.5, channels=2, seed=55)
    sf.write(wav1, sig, sr, subtype="PCM_24")
    sf.write(wav2, sig * 0.5, sr, subtype="PCM_24")
    trim = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True)

    def _mixer(include_b: bool = True, bus_name_id: str = "B1") -> MixerSession:
        trks = [MixerTrack("A", "Audio", "Stereo", 0, None, False, bus_name_id)]
        if include_b:
            trks.append(MixerTrack("B", "Audio", "Stereo", 1, None, False, bus_name_id))
        trks.extend([
            MixerTrack("Bus1", "RoutingFolder", "Stereo", 2, bus_name_id, True, "B_OUT", slot_a_trim=trim),
            MixerTrack("Master", "Master", "Stereo", 3, "B_OUT", True, None),
        ])
        return MixerSession(sample_rate=sr, tracks=tuple(trks))

    calls = [0]

    def _loader(nm: str) -> LeafAudioInput:
        calls[0] += 1
        arr, rate = sf.read(wav1 if nm.lower() == "a" else wav2, dtype="float64", always_2d=False)
        return LeafAudioInput(arr, int(rate))

    def _run(**kwargs: Any) -> Any:
        inc_b = kwargs.pop("include_b", True)
        bus_id = kwargs.pop("bus_id", "B1")
        entries = {"a": str(wav1), **({"b": str(wav2)} if inc_b else {})}
        gains = {"A": (0.0, 0.0, 0.0), **({"B": (0.0, 0.0, 0.0)} if inc_b else {})}
        return build_signal_flow(
            _mixer(inc_b, bus_id), None, {"window": 400},
            leaf_loader=_loader, leaf_gains=gains,
            leaf_file_signatures=leaf_file_signatures_from_entries(entries),
            strict_slot_a=False, **kwargs,
        )

    _run()
    assert calls[0] == 2

    # Different synthetic bus ID ("__cubase_bus_999" vs "B1") -> HIT!
    _run(bus_id="__cubase_bus_999")
    assert calls[0] == 2

    # Bus fader override change -> MISS
    _run(bus_fader_overrides={"Bus1": -3.0})
    assert calls[0] == 4

    # Host fader ceiling change -> MISS
    _run(host_limits=HostGainLimits(fader_max_db=6.0))
    assert calls[0] == 6

    # Gain staging mode (attenuate_only) change -> MISS
    _run(attenuate_only=True)
    assert calls[0] == 8

    # Dropped leaf (e.g. Strip Silence 0-clip omission) -> MISS
    _run(include_b=False)
    assert calls[0] == 9

    # WAV mtime_ns change -> MISS
    st = os.stat(wav1)
    os.utime(wav1, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    _run()
    assert calls[0] == 11

    # Explicit clear_signal_flow_cache() -> MISS
    clear_signal_flow_cache()
    _run()
    assert calls[0] == 13
    clear_signal_flow_cache()


def test_reaper_and_dawproject_preview_to_create_hit_signal_flow_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank REAPER and Blank DAWproject (44.1 kHz) Preview -> Create hit the solver cache with 0 WAV re-reads."""
    clear_signal_flow_cache()
    sr = 44100
    wav = tmp_path / "Bass.wav"
    sig = _make_sparse_signal(sr, 0.6, channels=2, seed=77)
    sf.write(wav, sig, sr, subtype="PCM_24")

    tc = TrackContext("Bass.wav", str(wav), None, sr, 2, len(sig), "24", "PCM_24", len(sig) / sr, group="Bass")
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", -2.0, "Auto (RMS)", "RMS",
        {"gain_db": -2.0, "gain_db_individual": -2.0, "fader_offset": 2.0},
    )
    session = SessionContext(
        tracks=[tc],
        output_tracks=[tc],
        config={
            "_use_processed": False,
            "gui": {"groups": [{"name": "Bass", "color": "Blue"}], "colors": [{"name": "Blue", "argb": "FF0000FF"}]},
        },
        project_name="CacheSong",
        transfer_manifest=[TransferEntry("Bass.wav", "Bass.wav", "Bass", group="Bass")],
        gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )

    # 1. Blank REAPER Preview -> Create
    rp = ReaperDawProcessor(is_blank_project=True)
    rp.configure({"reaper_enabled": True, "reaper_track_gain_method": "clip_gain", "reaper_stage_bus_faders": True, "reaper_strip_scope": "off"})
    rp.fetch(session)
    rp_state = session.daw_state[rp.id]
    rp_fid = rp_state["folders"][0]["id"]
    rp_state["assignments"] = {"Bass.wav": rp_fid}
    rp.preview_signal_flow(session)
    orig_solve = sf_solver._solve_with_convergence
    orig_v13 = sf_solver._run_v13_dispatch
    solve_calls = [0]

    def _counted_solve(*args: Any, **kwargs: Any) -> Any:
        solve_calls[0] += 1
        return orig_solve(*args, **kwargs)

    def _counted_v13(*args: Any, **kwargs: Any) -> Any:
        solve_calls[0] += 1
        return orig_v13(*args, **kwargs)

    monkeypatch.setattr(sf_solver, "_solve_with_convergence", _counted_solve)
    monkeypatch.setattr(sf_solver, "_run_v13_dispatch", _counted_v13)
    out_rpp = tmp_path / "out_rp" / "CacheSong.rpp"
    results_rp = rp.transfer(session, str(out_rpp))
    assert results_rp and all(r.success for r in results_rp)
    assert solve_calls[0] == 0

    # 2. Blank DAWproject (44.1 kHz SR alignment!) Preview -> Create
    monkeypatch.setattr(sf_solver, "_solve_with_convergence", orig_solve)
    monkeypatch.setattr(sf_solver, "_run_v13_dispatch", orig_v13)
    session.config["dawproject_track_gain_method"] = "clip_gain"
    dp = DawProjectDawProcessor(is_blank_project=True)
    dp.configure({"dawproject_enabled": True, "dawproject_track_gain_method": "clip_gain", "dawproject_stage_bus_faders": True, "dawproject_strip_scope": "off"})
    dp.fetch(session)
    dp_state = session.daw_state[dp.id]
    dp_fid = dp_state["folders"][0]["id"]
    dp_state["assignments"] = {"Bass.wav": dp_fid}
    preview_dawproject_signal_flow(
        None, session, dp_state["assignments"], dp_state["folders"],
        gain_mode="clip_gain_and_fader", insert_track_trim=False, is_blank_project=True, stage_bus_faders=True,
    )
    solve_calls[0] = 0
    monkeypatch.setattr(sf_solver, "_solve_with_convergence", _counted_solve)
    monkeypatch.setattr(sf_solver, "_run_v13_dispatch", _counted_v13)
    out_dp = tmp_path / "CacheSong.dawproject"
    results_dp = dp.transfer(session, str(out_dp))
    assert results_dp and all(r.success for r in results_dp)
    assert solve_calls[0] == 0
    clear_signal_flow_cache()


def test_multichunk_2hop_mono_pan_and_stereo_sum_match_adapt_for_target_oracle() -> None:
    """Lengths > 65,536 across Mono->Stereo->Stereo(panned)->Mono match adapt_for_target in avg & sum modes."""
    sr, n = 48000, 70_000  # Crosses _SUM_CHUNK_SAMPLES (65,536) non-multiple!
    mono = _make_sparse_signal(sr, n / sr, channels=1, seed=81)
    leaf_trk = MixerTrack("Leaf", "Audio", "Mono", 0, None, False, "B1", pan_left=-35.0)
    bus1_trk = MixerTrack("Bus1", "RoutingFolder", "Stereo", 1, "B1", True, "B2", pan_left=-50.0, pan_right=75.0)
    bus2_trk = MixerTrack("Bus2", "Aux", "Mono", 2, "B2", True, "B_OUT")
    master_trk = MixerTrack("Master", "Master", "Stereo", 3, "B_OUT", True, None)
    mixer = MixerSession(sample_rate=sr, tracks=(leaf_trk, bus1_trk, bus2_trk, master_trk))

    # Direct reference using legacy adapt_for_target + accumulate_into
    ref_b1 = accumulate_into(None, adapt_for_target(mono, leaf_trk, bus1_trk, -3.0, compensated=False))
    ref_b2 = accumulate_into(None, adapt_for_target(ref_b1, bus1_trk, bus2_trk, -3.0, compensated=False))
    assert ref_b1 is not None and ref_b2 is not None
    # Verify accumulate_scaled_chunked on 2-hop mono_pan matches ref_b2 bit-for-bit
    gl, gr = sf_solver.pan_gains(-35.0, -3.0, compensated=False)
    chunked_b2 = accumulate_scaled_chunked(
        (ScaledContrib(mono, 1.0, bus1_trk, -3.0, False, mono_pan=(gl, gr)),),
        bus2_trk,
    )
    np.testing.assert_allclose(chunked_b2, ref_b2, rtol=1e-12, atol=1e-12)

    for sm in ("avg", "sum"):
        cfg = {"window": 400, "stereo_mode": sm, "target_peak": -6.0, "target_rms": -18.0}
        g = build_signal_flow(mixer, {"Leaf": LeafAudioInput(mono, sr)}, cfg, stage_bus_faders=False, strict_slot_a=False)
        pk1, rms1, _, _, _ = measure_buffer(ref_b1, sr, None, cfg, -6.0, -18.0, exact_hop=False)
        pk2, rms2, _, _, _ = measure_buffer(ref_b2, sr, None, cfg, -6.0, -18.0, exact_hop=False)
        assert g.nodes["Bus1"].pre_insert_peak_db == pytest.approx(round(pk1, 2), abs=0.01)  # type: ignore[arg-type]
        assert g.nodes["Bus1"].pre_insert_rms_db == pytest.approx(round(rms1, 2), abs=0.01)  # type: ignore[arg-type]
        assert g.nodes["Bus2"].pre_insert_peak_db == pytest.approx(round(pk2, 2), abs=0.01)  # type: ignore[arg-type]
        assert g.nodes["Bus2"].pre_insert_rms_db == pytest.approx(round(rms2, 2), abs=0.01)  # type: ignore[arg-type]


def test_two_hop_mono_pan_audibility_and_overflow_boundaries() -> None:
    """2-hop Mono->Stereo(bypass)->Bus must count mono_pan once across MIN_SIGNAL_DB & high-level finite boundaries."""
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sine = np.sin(2.0 * np.pi * 440.0 * t)
    cfg = {"window": 400, "stereo_mode": "avg", "target_peak": -6.0, "target_rms": -18.0}

    # 1. Single-feeder -110 dBFS mono -> -6 dB center-panned stereo B1 (-116 dBFS) -> balance-panned B2 stays audible
    m_110 = 10.0 ** (-110.0 / 20.0) * sine
    mx_single = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("M", "Audio", "Mono", 0, None, False, "B1", pan_left=0.0),
            MixerTrack("B1", "Aux", "Stereo", 1, "B1", True, "B2", stereo_balance=1.0),
            MixerTrack("B2", "Aux", "Stereo", 2, "B2", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 3, "OUT", True, None),
        ),
    )
    g_single = build_signal_flow(
        mx_single, {"M": LeafAudioInput(m_110, sr)}, cfg,
        pan_law_db=-6.0, pan_law_compensated=False, stage_bus_faders=False, strict_slot_a=False,
    )
    assert g_single.nodes["B2"].upstream_tracks == ["B1"]
    assert g_single.nodes["B2"].pre_insert_peak_db == pytest.approx(-116.02, abs=0.02)

    # 2. Multi-feeder B1 (-116 dBFS, identity pan) + L2 (-115 dBFS) -> Stereo B2 retains B1 in sum & upstream_tracks
    l2_115 = np.column_stack((10.0 ** (-115.0 / 20.0) * sine, 10.0 ** (-115.0 / 20.0) * sine))
    mx_multi = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("M", "Audio", "Mono", 0, None, False, "B1", pan_left=0.0),
            MixerTrack("B1", "Aux", "Stereo", 1, "B1", True, "B2"),
            MixerTrack("L2", "Audio", "Stereo", 2, None, False, "B2"),
            MixerTrack("B2", "Aux", "Stereo", 3, "B2", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 4, "OUT", True, None),
        ),
    )
    g_multi = build_signal_flow(
        mx_multi, {"M": LeafAudioInput(m_110, sr), "L2": LeafAudioInput(l2_115, sr)}, cfg,
        pan_law_db=-6.0, pan_law_compensated=False, stage_bus_faders=False, strict_slot_a=False,
    )
    assert g_multi.nodes["B2"].upstream_tracks == ["L2", "B1"]
    assert g_multi.nodes["B2"].pre_insert_peak_db is not None and g_multi.nodes["B2"].pre_insert_peak_db > -112.0

    # 3. Compensated -6 dB hard-L (-119 dBFS) -> B1 (-5 dB) -> Mono B2 (actual folddown -124 dBFS) is filtered as silent
    m_119 = 10.0 ** (-119.0 / 20.0) * sine
    mx_fold = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("M", "Audio", "Mono", 0, None, False, "B1", pan_left=-100.0),
            MixerTrack("B1", "Aux", "Stereo", 1, "B1", True, "B2", volume_db=-5.0),
            MixerTrack("B2", "Aux", "Mono", 2, "B2", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 3, "OUT", True, None),
        ),
    )
    g_fold = build_signal_flow(
        mx_fold, {"M": LeafAudioInput(m_119, sr)}, cfg,
        pan_law_db=-6.0, pan_law_compensated=True, stage_bus_faders=False, strict_slot_a=False,
    )
    assert g_fold.nodes["B2"].upstream_tracks == []
    assert g_fold.nodes["B2"].pre_insert_peak_db is None

    # 4. Valid finite high-level (5.62e307) compensated hard-L (+6.02 dB -> 1.12e308 < float64.max) must NOT false-error
    m_hi = 5.62e307 * sine
    l2_small = np.column_stack((0.1 * sine, 0.1 * sine))
    mx_hi = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("M", "Audio", "Mono", 0, None, False, "B1", pan_left=-100.0),
            MixerTrack("B1", "Aux", "Stereo", 1, "B1", True, "B2"),
            MixerTrack("L2", "Audio", "Stereo", 2, None, False, "B2"),
            MixerTrack("B2", "Aux", "Stereo", 3, "B2", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 4, "OUT", True, None),
        ),
    )
    g_hi = build_signal_flow(
        mx_hi, {"M": LeafAudioInput(m_hi, sr), "L2": LeafAudioInput(l2_small, sr)}, cfg,
        pan_law_db=-6.0, pan_law_compensated=True, stage_bus_faders=False, strict_slot_a=False,
    )
    assert g_hi.nodes["B2"].non_finite_error is None
    assert g_hi.nodes["B2"].classification != "Error"


def test_pan_cancelled_silent_bus_never_pollutes_downstream_upstream_staging_or_balance() -> None:
    """A stereo bus cancelled to silence by balance/pan is excluded from downstream upstream_tracks & staging."""
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    sig_l_only = np.column_stack((0.5 * np.sin(2.0 * np.pi * 440.0 * t), np.zeros(sr)))
    sig_hot = np.column_stack((0.9 * np.sin(2.0 * np.pi * 1000.0 * t), 0.9 * np.sin(2.0 * np.pi * 1000.0 * t)))
    sig_other = np.column_stack((0.25 * np.sin(2.0 * np.pi * 220.0 * t), 0.25 * np.sin(2.0 * np.pi * 220.0 * t)))
    trim = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True)

    def _run(include_silent_branch: bool):
        trks = [
            MixerTrack("LeafHot", "Audio", "Stereo", 0, None, False, "B3"),
            MixerTrack("LeafOther", "Audio", "Stereo", 1, None, False, "B_MIX"),
            MixerTrack("B3", "RoutingFolder", "Stereo", 2, "B3", True, "B2", slot_a_trim=trim),
            MixerTrack("B2", "Aux", "Stereo", 3, "B2", True, "B_MIX"),
            MixerTrack("MixBus", "Aux", "Stereo", 4, "B_MIX", True, "B_OUT", slot_a_trim=trim),
            MixerTrack("Master", "Master", "Stereo", 5, "B_OUT", True, None),
        ]
        leaves = {"LeafHot": LeafAudioInput(sig_hot, sr), "LeafOther": LeafAudioInput(sig_other, sr)}
        if include_silent_branch:
            trks.insert(0, MixerTrack("LeafL", "Audio", "Stereo", 6, None, False, "B1"))
            trks.insert(3, MixerTrack("B1", "Aux", "Stereo", 7, "B1", True, "B2", stereo_balance=100.0))
            leaves["LeafL"] = LeafAudioInput(sig_l_only, sr)
        return build_signal_flow(
            MixerSession(sample_rate=sr, tracks=tuple(trks)), leaves,
            {"window": 400}, stage_bus_faders=True, attenuate_only=True, strict_slot_a=False,
        )

    g_without = _run(False)
    g_with = _run(True)
    assert g_with.nodes["B1"].post_fader_peak_db is None
    assert g_with.nodes["B2"].upstream_tracks == g_without.nodes["B2"].upstream_tracks == ["B3"]
    assert g_with.nodes["B2"].staged == g_without.nodes["B2"].staged
    assert g_with.nodes["B2"].recommended_fader_db == g_without.nodes["B2"].recommended_fader_db
    assert g_with.balance_validation["max_balance_spread_db"] == g_without.balance_validation["max_balance_spread_db"]


def test_parallel_kahn_determinism_under_perturbed_worker_delays_overflow_and_sub120_trim_lift() -> None:
    """Reversed thread delays give identical sums, deferred overflow quarantines, and +12 dB trim lifts -125 dBFS."""
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    # 1. Catastrophic-cancellation triple sum must be identical across reversed thread delays
    l1, l2, l3 = np.full(len(t), 1e16), np.full(len(t), -1e16), 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    m5 = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("L1", "Audio", "Mono", 0, None, False, "B"),
            MixerTrack("L2", "Audio", "Mono", 1, None, False, "B"),
            MixerTrack("L3", "Audio", "Mono", 2, None, False, "B"),
            MixerTrack("B", "RoutingFolder", "Mono", 3, "B", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 4, "OUT", True, None),
        ),
    )
    gains5 = {"L1": (0.0, 0.0, 0.0), "L2": (0.0, 0.0, 0.0), "L3": (0.0, 0.0, 0.0)}
    results5 = []
    for delays in ({"L1": 0.0, "L2": 0.01, "L3": 0.05}, {"L1": 0.0, "L3": 0.01, "L2": 0.05}):
        def _ldr(nm: str, d: dict[str, float] = delays) -> LeafAudioInput:
            time.sleep(d[nm])
            return LeafAudioInput({"L1": l1, "L2": l2, "L3": l3}[nm], sr)

        g5 = build_signal_flow(m5, None, {"window": 400}, leaf_loader=_ldr, leaf_gains=gains5, stage_bus_faders=False, strict_slot_a=False)
        results5.append((g5.nodes["B"].pre_insert_peak_db, g5.nodes["B"].classification))
    assert results5[0] == results5[1] == (-6.02, "RMS")

    # 2. Deferred-gain float64 overflow & Stereo->Mono NaN quarantine (0 unhandled warnings)
    ext = np.column_stack((np.full(4800, 1e307), np.full(4800, -1e307)))
    m4 = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("LeafExt", "Audio", "Stereo", 0, None, False, "BM"),
            MixerTrack("MonoBus", "RoutingFolder", "Mono", 1, "BM", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 2, "OUT", True, None),
        ),
    )
    g4 = build_signal_flow(
        m4, {"LeafExt": LeafAudioInput(ext, sr, clip_gain_db=36.0)}, {"window": 400},
        stage_bus_faders=False, strict_slot_a=False,
    )
    assert g4.nodes["LeafExt"].non_finite_error is not None
    assert g4.balance_validation["status"] == "error"

    # 3. Sub--120 dBFS bus input (-125 dBFS) lifted to -113 dBFS by active +12 dB template Slot A Trim
    a1 = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    a2 = -(0.5 - 10.0 ** (-125.0 / 20.0)) * np.sin(2.0 * np.pi * 440.0 * t)
    trim12 = TrimPluginInfo("trim", "Trim", 12.0, -24.0, 24.0, True, False, True)
    m6 = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("A1", "Audio", "Mono", 0, None, False, "B"),
            MixerTrack("A2", "Audio", "Mono", 1, None, False, "B"),
            MixerTrack("B", "RoutingFolder", "Mono", 2, "B", True, "OUT", slot_a_trim=trim12),
            MixerTrack("Master", "Master", "Stereo", 3, "OUT", True, None),
        ),
    )
    g6 = build_signal_flow(
        m6, {"A1": LeafAudioInput(a1, sr), "A2": LeafAudioInput(a2, sr)}, {"window": 400},
        stage_bus_faders=False, strict_slot_a=False,
    )
    assert g6.nodes["B"].pre_insert_peak_db == pytest.approx(-125.0, abs=0.1)
    assert g6.nodes["B"].pre_fader_peak_db == pytest.approx(-113.0, abs=0.1)
    assert g6.nodes["B"].post_fader_peak_db == pytest.approx(-113.0, abs=0.1)


def test_cache_skips_missing_leaf_unverified_ram_audio_and_handles_mixed_case_and_max_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed leaf loads never poison cache; unverified RAM audio fails closed; mixed-case sigs hit; convergence caps at 4 passes."""
    clear_signal_flow_cache()
    sr = 48000
    wav = tmp_path / "Voice.wav"
    sig = _make_sparse_signal(sr, 0.6, channels=2, seed=93)
    sf.write(wav, sig, sr, subtype="PCM_24")
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Voice", "Audio", "Stereo", 0, None, False, "B1"),
            MixerTrack("Bus1", "RoutingFolder", "Stereo", 1, "B1", True, "OUT"),
            MixerTrack("Master", "Master", "Stereo", 2, "OUT", True, None),
        ),
    )
    st = os.stat(wav)
    mixed_sigs = {"VOICE": (os.path.normcase(os.path.realpath(wav)), int(st.st_mtime_ns), int(st.st_size))}

    # 1. Transient loader failure returning None must NOT poison _SF_CACHE
    calls = [0]

    def _flaky_loader(_nm: str) -> LeafAudioInput | None:
        calls[0] += 1
        if calls[0] == 1:
            return None
        arr, rate = sf.read(wav, dtype="float64", always_2d=False)
        return LeafAudioInput(arr, int(rate))

    g_fail = build_signal_flow(
        mixer, None, {"window": 400},
        leaf_loader=_flaky_loader, leaf_gains={"Voice": (0.0, 0.0, 0.0)},
        leaf_file_signatures=mixed_sigs, stage_bus_faders=False, strict_slot_a=False,
    )
    assert g_fail.nodes["Voice"].classification == "Silent" and calls[0] == 1
    # Retry MUST invoke loader again (not cached!) and then populate cache on success
    g_ok = build_signal_flow(
        mixer, None, {"window": 400},
        leaf_loader=_flaky_loader, leaf_gains={"Voice": (0.0, 0.0, 0.0)},
        leaf_file_signatures=mixed_sigs, stage_bus_faders=False, strict_slot_a=False,
    )
    assert g_ok.nodes["Voice"].pre_fader_peak_db is not None and calls[0] == 2
    # 3rd call with mixed-case "VOICE" signature hits cache (0 extra loader calls!)
    g_hit = build_signal_flow(
        mixer, None, {"window": 400},
        leaf_loader=_flaky_loader, leaf_gains={"Voice": (0.0, 0.0, 0.0)},
        leaf_file_signatures=mixed_sigs, stage_bus_faders=False, strict_slot_a=False,
    )
    assert calls[0] == 2 and g_hit.nodes["Voice"].pre_fader_peak_db == g_ok.nodes["Voice"].pre_fader_peak_db

    # 2. Unverified in-memory track.audio_data (missing/stale source_file_signature) fails closed to None
    ram_tc = TrackContext("Voice.wav", str(wav), sig * 0.25, sr, 2, len(sig), "24", "PCM_24", 0.6)
    assert leaf_file_signatures_from_entries({"voice": (ram_tc, ram_tc)}) is None
    ram_tc.source_file_signature = (int(st.st_size), int(st.st_mtime_ns))
    assert leaf_file_signatures_from_entries({"voice": (ram_tc, ram_tc)}) is not None

    # 3. Non-terminal intermediate bus drives real multi-pass convergence (reusing leaf cache) and caps strictly at 4 passes
    tight_trim = TrimPluginInfo("trim", "Trim", 0.0, -1.0, 1.0, True, False, True)
    hot = np.full(sr // 2, 0.9, dtype=np.float64)
    mc = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Hot", "Audio", "Mono", 0, None, False, "B1", volume_db=0.0),
            MixerTrack("B1", "RoutingFolder", "Mono", 1, "B1", True, "MIX", slot_a_trim=tight_trim),
            MixerTrack("MixBus", "Aux", "Mono", 2, "MIX", True, "OUT", slot_a_trim=tight_trim),
            MixerTrack("Master", "Master", "Stereo", 3, "OUT", True, None),
        ),
    )
    hot_loads = [0]

    def _hot_loader(_nm: str) -> LeafAudioInput:
        hot_loads[0] += 1
        return LeafAudioInput(hot, sr, clip_gain_db=18.0, fader_db=0.0)

    # v13 solves in a single pass with 1 audio read; legacy_v12 exercises multi-pass convergence capped at 4 passes
    gc_v13 = build_signal_flow(
        mc, None, {"window": 400, "target_peak": -6.0, "target_rms": -18.0},
        leaf_loader=_hot_loader, leaf_gains={"Hot": (18.0, 0.0, 0.0)},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True, strict_slot_a=False,
    )
    assert gc_v13.balance_validation["passes"] == 1 and hot_loads[0] == 1

    hot_loads[0] = 0
    gc = build_signal_flow(
        mc, None, {"window": 400, "target_peak": -6.0, "target_rms": -18.0, "_rebalance_solver_mode": "legacy_v12"},
        leaf_loader=_hot_loader, leaf_gains={"Hot": (18.0, 0.0, 0.0)},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True, strict_slot_a=False,
    )
    assert gc.balance_validation["passes"] == 2
    assert gc.leaf_fader_shift_db < 0.0
    assert hot_loads[0] == 1  # Pass 2 reused leaf_eval_cache without reloading audio

    # Persistent non-zero step in legacy_v12 terminates strictly at _MAX_CONVERGENCE_PASSES (4) with finite results
    monkeypatch.setattr(sf_solver, "_compute_next_leaf_shift_step", lambda *_a, **_kw: 1.0)
    g_cap = build_signal_flow(
        mc, {"Hot": LeafAudioInput(hot, sr, clip_gain_db=18.0, fader_db=0.0)},
        {"window": 400, "target_peak": -6.0, "target_rms": -18.0, "_rebalance_solver_mode": "legacy_v12"},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True, strict_slot_a=False,
    )
    assert g_cap.balance_validation["passes"] == sf_solver._MAX_CONVERGENCE_PASSES
    assert g_cap.leaf_fader_shift_db == pytest.approx(-(sf_solver._MAX_CONVERGENCE_PASSES - 1.0), abs=0.05)
    assert g_cap.nodes["B1"].pre_insert_peak_db is not None and math.isfinite(g_cap.nodes["B1"].pre_insert_peak_db)
    clear_signal_flow_cache()


def test_v13_baseline_cache_skips_restream_on_outlier_and_rebalance_switches_and_matches_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v13 baseline cache reuses streamed baseline on outlier/mode toggles; passthrough & L1 pruning match reference."""
    import sessionpreplib.signal_flow.streaming as sf_stream
    from sessionpreplib.audio import db_to_linear, load_track
    from sessionpreplib.config import default_config
    from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, SessionContext, TransferEntry
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor

    clear_signal_flow_cache()
    sr = 48000
    n = sr // 2
    t = np.arange(n, dtype=np.float64) / sr
    specs = [
        ("Kick.wav", -3.0, "KIK"),
        ("Bass.wav", -6.5, "EB"),
        ("Synth.wav", -2.5, "SYN"),
        ("Lead.wav", -5.0, "VOX"),
        ("Pad.wav", -7.0, "SYN"),
        ("Harm.wav", -6.0, "VOX"),
        ("Perc.wav", -4.0, "KIK"),
        ("Vocoder.wav", 0.5, "HIT"),
    ]
    tracks: list[TrackContext] = []
    manifest: list[TransferEntry] = []
    for i, (fn, pk_db, grp) in enumerate(specs):
        p = tmp_path / fn
        sig = np.sin(2.0 * np.pi * (160.0 + 30.0 * i) * t) * db_to_linear(pk_db - 12.0)
        sig[4000 + i * 50] = db_to_linear(pk_db)
        sf.write(p, np.column_stack([sig, sig]).astype(np.float32), sr, subtype="FLOAT")
        tc = load_track(str(p))
        tc.group = grp
        tracks.append(tc)
        manifest.append(TransferEntry(f"e{i}", fn, fn[:-4], group=grp))

    cfg = {
        **default_config(), "_use_processed": False, "_fader_ceiling_db": 6.0,
        "fader_rebalance_mode": "p95", "fader_headroom_mode": "auto_balanced",
        "cubase_strip_scope": "off",
    }
    pipe = Pipeline([], [PeakCappedRmsProcessor()], cfg, max_workers=1)
    sess = SessionContext(
        tracks=tracks, output_tracks=tracks, config=cfg,
        processors=[PeakCappedRmsProcessor()], transfer_manifest=manifest,
        gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    pipe.plan(sess)
    proc = CubaseDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {e.entry_id: fmap[e.group] for e in manifest}

    baseline_calls = [0]
    orig_run_baseline = sf_stream.StreamingDagAnalyzer.run_baseline

    def _counting_baseline(self_runner: Any, *args: Any, **kwargs: Any) -> Any:
        baseline_calls[0] += 1
        return orig_run_baseline(self_runner, *args, **kwargs)

    monkeypatch.setattr(sf_stream.StreamingDagAnalyzer, "run_baseline", _counting_baseline)
    g1 = proc.preview_signal_flow(sess)
    assert g1 is not None and baseline_calls[0] == 1

    # Toggling outlier override and switching P95 -> P90 hits the baseline cache (0 extra streaming passes!)
    next(tr for tr in sess.tracks if tr.filename == "Synth.wav").rebalance_outlier_override = True
    pipe.plan(sess)
    g2 = proc.preview_signal_flow(sess)
    assert g2 is not None and baseline_calls[0] == 1
    assert g2.nodes["Synth"].is_rebalance_outlier is True

    sess.config["fader_rebalance_mode"] = "p90"
    pipe.plan(sess)
    g3 = proc.preview_signal_flow(sess)
    assert g3 is not None and baseline_calls[0] == 1

    # Passthrough shortcut & L1 block pruning match unpruned reference on single-feeder bus
    monkeypatch.setattr(sf_stream.StreamingDagAnalyzer, "_find_uniform_passthroughs", lambda *_a, **_kw: {})
    clear_signal_flow_cache()
    g_ref = proc.preview_signal_flow(sess)
    assert g_ref is not None
    for nm, nd in g3.nodes.items():
        rn = g_ref.nodes[nm]
        assert nd.pre_insert_peak_db == pytest.approx(rn.pre_insert_peak_db, abs=1e-3)
        assert nd.recommended_fader_db == pytest.approx(rn.recommended_fader_db, abs=1e-3)
    clear_signal_flow_cache()


def test_multihop_passthrough_chain_preserves_verified_true_peak_when_intermediate_omitted(tmp_path: Path) -> None:
    """Multi-hop Leaf -> SubBus -> Master 1-feeder passthrough keeps verified True Peak on Master."""
    from sessionpreplib.signal_flow.streaming import BlockStreamSource, StreamingDagAnalyzer
    from sessionpreplib.signal_flow.models import SignalFlowEdge

    sr = 48000
    sig = _make_sparse_signal(sr, 0.5, channels=2, seed=77)
    wav = tmp_path / "Solo.wav"
    sf.write(wav, sig.astype(np.float32), sr, subtype="FLOAT")
    tracks = {
        "Leaf": MixerTrack("Leaf", "Audio", "Stereo", 0, None, False, "B1", volume_db=-2.0),
        "SubBus": MixerTrack("SubBus", "Aux", "Stereo", 1, "B1", True, "B2", volume_db=-1.5),
        "Master": MixerTrack("Master", "Master", "Stereo", 2, "B2", True, None, volume_db=0.0),
    }
    edges = (
        SignalFlowEdge("Leaf", "SubBus", "B1", "main"),
        SignalFlowEdge("SubBus", "Master", "B2", "main"),
    )
    an = StreamingDagAnalyzer(("Leaf", "SubBus", "Master"), edges, tracks, session_sr=sr, cfg={"window": 400})
    src = BlockStreamSource.from_file(wav)
    try:
        res_fast = an.run_baseline({"Leaf": src}, node_ref_gains={"Leaf": (0.0, -2.0), "SubBus": (0.0, -1.5), "Master": (0.0, 0.0)}, measure_tp_nodes={"Master"})
        assert res_fast.measurements["SubBus"].true_peak is None
        assert res_fast.measurements["Master"].true_peak is not None
        assert res_fast.measurements["Master"].true_peak.verified is True
        assert res_fast.baseline_metrics["Master"].tp_verified is True

        res_full = an.run_baseline({"Leaf": src}, node_ref_gains={"Leaf": (0.0, -2.0), "SubBus": (0.0, -1.5), "Master": (0.0, 0.0)}, measure_tp_nodes={"Leaf", "SubBus", "Master"})
        assert res_fast.measurements["Master"].true_peak.peak_db == pytest.approx(
            res_full.measurements["Master"].true_peak.peak_db, abs=1e-3,
        )
    finally:
        src.close()
