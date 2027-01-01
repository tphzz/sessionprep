"""Comprehensive unit and DSP verification tests for robust fader rebalancing (P100/P95/P90)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import measure_true_peak_db
from sessionpreplib.config import (
    FADER_REBALANCE_P90,
    FADER_REBALANCE_P95,
    FADER_REBALANCE_P100,
    classify_structured_config_change,
)
from sessionpreplib.daw_processors.logic_signal_flow import resolve_logic_track_staging
from sessionpreplib.gain_staging import apply_group_gains, sync_output_track_gain_state
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
from sessionpreplib.pipeline import Pipeline, load_session
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.reports import generate_report, save_json
from sessionpreplib.signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    HostGainLimits,
    LeafAudioInput,
    MixerSession,
    MixerTrack,
    TrimPluginInfo,
    build_signal_flow,
    planned_normalization_gains,
    resolve_track_staging,
)
from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource
from sessionprepgui.batch.manager import BatchManager
from sessionprepgui.daw.signal_flow_leaf import LeafRenderContext, LeafTrackMeta
from sessionprepgui.daw.signal_flow_node_popover import build_graph_node_explanation
from sessionprepgui.session.io import (
    CURRENT_VERSION,
    _migrate,
    deserialize_session_state,
    serialize_session_state,
)
from sessionprepgui.state import WorkspaceState


def _make_peak_track(
    name: str,
    peak_db: float,
    rms_db: float = -22.0,
    *,
    group: str | None = None,
    channels: int = 2,
    src_tp_db: float | None = None,
    manual_gain_db: float | None = None,
    classification_override: str | None = None,
    outlier_override: bool | None = None,
    target_peak: float = -6.0,
    target_rms: float = -18.0,
) -> TrackContext:
    g_pk = target_peak - peak_db
    g_rms = target_rms - rms_db
    gain = min(g_pk, g_rms, 24.0)
    if manual_gain_db is not None:
        gain = manual_gain_db
    elif classification_override == "RMS":
        gain = min(g_rms, 24.0)
    elif classification_override == "Peak":
        gain = min(g_pk, 24.0)
    gov = "RMS" if (classification_override == "RMS" or (classification_override != "Peak" and g_rms <= g_pk)) else "Peak"
    data: dict[str, Any] = {
        "detected_peak_db": peak_db,
        "detected_rms_db": rms_db,
        "target_peak": target_peak,
        "target_rms": target_rms,
        "gain_for_peak": g_pk,
        "gain_for_rms": g_rms,
        "post_peak_db": peak_db + gain,
        "post_rms_db": rms_db + gain,
        "fader_offset": -gain,
        "governing": gov,
        "mode": classification_override or "Auto",
    }
    if src_tp_db is not None:
        data["source_true_peak_db"] = src_tp_db
    tc = TrackContext(
        filename=name,
        filepath=f"/fake/{name}",
        audio_data=None,
        samplerate=48000,
        channels=channels,
        total_samples=48000,
        bitdepth="24",
        subtype="PCM_24",
        duration_sec=1.0,
        group=group,
        manual_gain_db=manual_gain_db,
        classification_override=classification_override,
        rebalance_outlier_override=outlier_override,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", gain, gov, gov.lower(), data,
    )
    return tc


def _make_session(
    tracks: list[TrackContext],
    *,
    ceiling: float = 6.0,
    headroom: float = 8.0,
    mode: str = FADER_REBALANCE_P95,
    outlier_hr: float = 2.0,
    relax: bool = True,
    target_peak: float = -6.0,
    target_rms: float = -18.0,
    anchor: str | None = None,
    post_headroom: bool = False,
) -> SessionContext:
    cfg: dict[str, Any] = {
        "_fader_ceiling_db": ceiling,
        "fader_headroom_db": headroom,
        "fader_post_headroom_enabled": post_headroom,
        "fader_rebalance_mode": mode,
        "fader_outlier_headroom_db": outlier_hr,
        "fader_rebalance_outlier_relax": relax,
        "target_peak": target_peak,
        "target_rms": target_rms,
        "anchor": anchor,
    }
    proc = PeakCappedRmsProcessor()
    proc.configure(cfg)
    return SessionContext(tracks=tracks, output_tracks=[], config=cfg, processors=[proc])


def _rebalance(
    session: SessionContext,
    *,
    linked_groups: set[str] | None = None,
    allow_disk_reload: bool = False,
) -> None:
    apply_group_gains(
        session,
        linked_groups=linked_groups,
        headroom_db=float(session.config.get("fader_headroom_db", 8.0)),
        anchor=session.config.get("anchor"),
        rebalance_mode=session.config.get("fader_rebalance_mode"),
        outlier_headroom_db=session.config.get("fader_outlier_headroom_db"),
        allow_outlier_relax=session.config.get("fader_rebalance_outlier_relax"),
        allow_disk_reload=allow_disk_reload,
    )


def test_logical_unit_order_statistic_split_stereo_linked_drums_and_small_n_thresholds() -> None:
    # 1. Test 10: interleaved 10-track session vs 10 split-stereo (.L/.R) linked pairs -> 0.00 dB parity
    peaks = [-10.0, -9.0, -8.5, -8.0, -7.5, -7.0, -6.5, -5.0, -3.5, +1.0]
    interleaved = [_make_peak_track(f"T{i:02d}.wav", pk, src_tp_db=pk + 0.1) for i, pk in enumerate(peaks)]
    split_stereo = [
        _make_peak_track(f"T{i:02d}.{side}.wav", pk, group=f"G{i:02d}", channels=1, src_tp_db=pk + 0.1)
        for i, pk in enumerate(peaks)
        for side in ("L", "R")
    ]
    s_int = _make_session(interleaved, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95)
    s_spl = _make_session(split_stereo, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95)
    _rebalance(s_int)
    _rebalance(s_spl, linked_groups={f"G{i:02d}" for i in range(10)})
    gs_int = s_int.gain_staging["bimodal_normalize"]
    gs_spl = s_spl.gain_staging["bimodal_normalize"]
    assert gs_int.fader_rebalance_shift == pytest.approx(gs_spl.fader_rebalance_shift, abs=1e-9)
    assert gs_int.fader_rebalance_shift == pytest.approx(-0.1, abs=1e-6)  # v13 centers bulk bank near 0 dB (T08 <= +2.4)
    # Legacy v12 recall preserves -2.5 dB downward-only shift
    s_leg12 = _make_session(
        [_make_peak_track(f"T{i:02d}.wav", pk, src_tp_db=pk + 0.1) for i, pk in enumerate(peaks)],
        ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95,
    )
    s_leg12.config["_rebalance_solver_mode"] = "legacy_v12"
    _rebalance(s_leg12)
    assert s_leg12.gain_staging["bimodal_normalize"].fader_rebalance_shift == pytest.approx(-2.5, abs=1e-6)
    for i in range(10):
        pr_l = split_stereo[2 * i].processor_results["bimodal_normalize"]
        pr_r = split_stereo[2 * i + 1].processor_results["bimodal_normalize"]
        assert pr_l.gain_db == pytest.approx(pr_r.gain_db, abs=1e-9)
        assert pr_l.data["fader_offset"] == pytest.approx(pr_r.data["fader_offset"], abs=1e-9)

    # 2. 8-mic linked drum kit collapses to 1 logical unit (does NOT consume 8 outlier slots)
    drums = [_make_peak_track(f"D{i}.wav", +2.0 if i == 0 else -4.0, group="Drums", src_tp_db=2.1) for i in range(8)]
    others = [_make_peak_track(f"I{i}.wav", -5.0, src_tp_db=-4.9) for i in range(6)]
    s_kit = _make_session(drums + others, mode=FADER_REBALANCE_P95)
    _rebalance(s_kit, linked_groups={"Drums"})
    # Only 7 logical units (1 Drums + 6 others) -> below P95 threshold N>=8 -> 0 auto-outliers
    assert s_kit.gain_staging["bimodal_normalize"].rebalance_outlier_tracks == ()

    # 3. Distinct small-N thresholds: P95 activates at N>=8 (1 at 8..21, 2 at 22); P90 at N>=5 (1 at 5..11, 2 at 12)
    def _n_auto_outliers(n: int, mode: str) -> int:
        trks = [_make_peak_track(f"X{i:02d}.wav", -4.0 + 0.1 * i, src_tp_db=-3.9 + 0.1 * i) for i in range(n)]
        sess = _make_session(trks, mode=mode, relax=False)
        _rebalance(sess)
        # Clean balanced material shows ZERO spurious visible outlier badges (Test 9)
        assert sess.gain_staging["bimodal_normalize"].rebalance_outlier_tracks == ()
        return sum(1 for t in trks if t.processor_results["bimodal_normalize"].data.get("rebalance_auto_outlier"))

    assert _n_auto_outliers(7, FADER_REBALANCE_P95) == 0
    assert _n_auto_outliers(8, FADER_REBALANCE_P95) == 1
    assert _n_auto_outliers(20, FADER_REBALANCE_P95) == 1
    assert _n_auto_outliers(21, FADER_REBALANCE_P95) == 2
    assert _n_auto_outliers(4, FADER_REBALANCE_P90) == 0
    assert _n_auto_outliers(5, FADER_REBALANCE_P90) == 1
    assert _n_auto_outliers(10, FADER_REBALANCE_P90) == 1
    assert _n_auto_outliers(11, FADER_REBALANCE_P90) == 2
    assert _n_auto_outliers(30, FADER_REBALANCE_P100) == 0

    # 4. Outlier magnitude immunity (+25 dBFS single outlier does not drag bulk shift when P95 unrelaxed <= T_out)
    # And NOISE_FLOOR_PEAK_DB boundary (-70.1 excluded vs -69.9 included)
    nf_tracks = [
        _make_peak_track(f"B{i}.wav", -5.0, src_tp_db=-4.9) for i in range(7)
    ] + [
        _make_peak_track("Hot.wav", +25.0, src_tp_db=+25.0),
        _make_peak_track("BelowNF.wav", -70.1, rms_db=-80.0),
        _make_peak_track("AboveNF.wav", -69.9, rms_db=-79.0),
    ]
    nf_tracks[-2].processor_results["bimodal_normalize"].classification = "Noise Floor"
    s_nf = _make_session(nf_tracks, mode=FADER_REBALANCE_P95, relax=False)
    _rebalance(s_nf)
    # 9 eligible units (BelowNF excluded, AboveNF included) -> P95 has 1 outlier (Hot.wav)
    assert s_nf.gain_staging["bimodal_normalize"].rebalance_outlier_tracks == ("Hot.wav",)


def test_real_pcm_isp_true_peak_ceiling_and_ram_vs_reload_determinism(tmp_path: Path) -> None:
    # Known-bad negative control: unguarded -3.0 dBFS sample peak on fs/4 45-deg sine exceeds 0.0 dBTP!
    sr_ctrl = 48000
    n_ctrl = sr_ctrl // 4
    k = np.arange(n_ctrl, dtype=np.float64)
    isp_sine = np.sin(0.5 * np.pi * k + 0.25 * np.pi)  # sample peak ~0.7071 (-3.01 dBFS), true peak ~0.0 dBTP!
    isp_sine_norm = isp_sine / np.max(np.abs(isp_sine))  # normalized to 0.0 dBFS sample peak -> ~+3.01 dBTP ISP
    raw_neg_ctrl = isp_sine_norm * (10.0 ** (-3.0 / 20.0))
    assert measure_true_peak_db(raw_neg_ctrl, sr_ctrl) > -0.1  # proves -3.0 dBFS unguarded breaches -1.0 dBTP!

    # Real PCM signals across 44.1, 48, 96, 192 kHz through PeakCappedRmsProcessor -> apply_group_gains
    rng = np.random.default_rng(42)
    for sr in (44100, 48000, 96000, 192000):
        n = min(sr // 4, 24000)
        idx = np.arange(n, dtype=np.float64)
        drum_isp = np.zeros(n, dtype=np.float64)
        drum_isp[1000:1004] = np.array([-0.55, 1.0, 1.0, -0.55])
        signals = {
            "isp_sine": np.sin(0.5 * np.pi * idx + 0.25 * np.pi) / np.sqrt(0.5) * 1.5,  # +3.5 dBFS float
            "drum_isp": drum_isp * 1.6,
            "white_noise": rng.standard_normal(n) * 0.25,
            "square_1k": np.sign(np.sin(2.0 * np.pi * 1000.0 * idx / sr)) * 0.35,
            "bass_60": np.sin(2.0 * np.pi * 60.0 * idx / sr) * 0.3,
        }
        proc = PeakCappedRmsProcessor()
        proc.configure({"target_peak": -6.0, "target_rms": -18.0, "max_gain_db": 24.0})
        tracks: list[TrackContext] = []
        for _idx_s, (label, sig) in enumerate(signals.items()):
            wav_path = tmp_path / f"{label}_{sr}.wav"
            sf.write(str(wav_path), sig.astype(np.float32), sr, subtype="FLOAT")
            tc = TrackContext(
                filename=wav_path.name, filepath=str(wav_path), audio_data=sig.copy(),
                samplerate=sr, channels=1, total_samples=n, bitdepth="32f", subtype="FLOAT",
                duration_sec=n / sr,
            )
            tc.processor_results["bimodal_normalize"] = proc.process(tc)
            tracks.append(tc)
        # Add 5 bulk tracks so N=10 triggers P95 outlier relaxation on hot isp_sine/drum_isp
        for j in range(5):
            tracks.append(_make_peak_track(f"Bulk_{sr}_{j}.wav", -5.0, rms_db=-20.0, src_tp_db=-4.9))

        # Eager source_true_peak_db must already be cached for attenuated tracks
        assert "source_true_peak_db" in tracks[0].processor_results["bimodal_normalize"].data
        assert "source_true_peak_db" in tracks[1].processor_results["bimodal_normalize"].data

        # Clear RAM audio_data and compare allow_disk_reload=False vs True -> 0.00 dB parity + <= -1.0 dBTP
        for tc in tracks:
            tc.audio_data = None
        s_noreload = _make_session(tracks, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, relax=True)
        _rebalance(s_noreload, allow_disk_reload=False)
        snap_noreload = [(t.filename, t.processor_results["bimodal_normalize"].gain_db, t.processor_results["bimodal_normalize"].data["fader_offset"]) for t in tracks]

        for tc in tracks[:2]:
            pr = tc.processor_results["bimodal_normalize"]
            assert pr.data["post_peak_db"] <= -2.0 + 1e-6
            assert pr.data["source_true_peak_db"] + pr.gain_db <= -1.0 + 1e-6

        s_reload = _make_session(tracks, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, relax=True)
        _rebalance(s_reload, allow_disk_reload=True)
        snap_reload = [(t.filename, t.processor_results["bimodal_normalize"].gain_db, t.processor_results["bimodal_normalize"].data["fader_offset"]) for t in tracks]
        assert snap_noreload == pytest.approx(snap_reload, abs=1e-9)

    # Legacy session lacking source_true_peak_db fails closed at -5.5 dBFS even if audio_data is in RAM
    leg_hot = _make_peak_track("LegacyHot.wav", +4.0, rms_db=-24.0, src_tp_db=None)
    leg_hot.audio_data = np.zeros(48000, dtype=np.float64)  # must NOT be opportunistically read!
    leg_bulk = [_make_peak_track(f"LB{i}.wav", -5.0, src_tp_db=-4.9) for i in range(8)]
    s_leg = _make_session(leg_bulk + [leg_hot], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, relax=True)
    _rebalance(s_leg)
    assert leg_hot.processor_results["bimodal_normalize"].data["post_peak_db"] <= -5.5 + 1e-6


def test_bounded_relaxation_conservative_targets_downstream_bus_cap_and_no_over_relax() -> None:
    # 1. Scenario A: Fab Crave 12 tracks on Cubase +6.0 dB (v13 Balanced + legacy v12 recall)
    fab_peaks = [-6.6, -3.0, -4.9, -6.4, -5.4, -3.9, -7.1, -7.8, -2.5, +1.05, -8.8, -11.4]
    fab_rms = [-17.8, -15.2, -19.1, -19.1, -20.6, -20.8, -16.5, -18.6, -16.9, -13.8, -22.4, -21.8]
    v13_shifts: dict[str, float] = {}
    for mode, leg_shift, leg_relax_max in (
        (FADER_REBALANCE_P100, -7.05, 0.0),
        (FADER_REBALANCE_P95, -3.5, 0.0),   # Vocoder_01 fader = +3.55 <= +4.0 -> ZERO over-relaxation!
        (FADER_REBALANCE_P90, -3.0, 0.1),   # Vocoder_01 relaxes 0.05 dB to sit at +4.0 dB
    ):
        trks = [_make_peak_track(f"Fab{i:02d}.wav", pk, rms, src_tp_db=pk + 0.1) for i, (pk, rms) in enumerate(zip(fab_peaks, fab_rms))]
        sess = _make_session(trks, ceiling=6.0, headroom=8.0, mode=mode, outlier_hr=2.0, relax=True)
        _rebalance(sess)
        gs = sess.gain_staging["bimodal_normalize"]
        v13_shifts[mode] = gs.fader_rebalance_shift
        nets = [t.processor_results["bimodal_normalize"].gain_db + t.processor_results["bimodal_normalize"].data["fader_offset"] for t in trks]
        assert max(nets) - min(nets) < 1e-9

        # Legacy v12 recall matches exact historical downward shifts & relaxation bounds
        trks_l = [_make_peak_track(f"Fab{i:02d}.wav", pk, rms, src_tp_db=pk + 0.1) for i, (pk, rms) in enumerate(zip(fab_peaks, fab_rms))]
        sess_l = _make_session(trks_l, ceiling=6.0, headroom=8.0, mode=mode, outlier_hr=2.0, relax=True)
        sess_l.config["_rebalance_solver_mode"] = "legacy_v12"
        _rebalance(sess_l)
        gs_l = sess_l.gain_staging["bimodal_normalize"]
        assert gs_l.fader_rebalance_shift == pytest.approx(leg_shift, abs=0.06)
        assert max(t.processor_results["bimodal_normalize"].data.get("outlier_relaxed_db", 0.0) for t in trks_l) <= leg_relax_max + 1e-6
    assert v13_shifts[FADER_REBALANCE_P100] <= v13_shifts[FADER_REBALANCE_P95] + 1e-6 <= v13_shifts[FADER_REBALANCE_P90] + 1e-6

    # 2. Conservative target_peak = -12 dBFS caps verified relaxation at -8.0 dBFS (target_peak + 4.0), never -2.0!
    cons_trks = [_make_peak_track(f"C{i}.wav", -10.0, rms_db=-24.0, src_tp_db=-9.9, target_peak=-12.0) for i in range(8)]
    cons_trks.append(_make_peak_track("ConsHot.wav", +2.0, rms_db=-24.0, src_tp_db=+2.0, target_peak=-12.0))
    s_cons = _make_session(cons_trks, ceiling=12.0, headroom=8.0, mode=FADER_REBALANCE_P95, target_peak=-12.0)
    _rebalance(s_cons)
    assert cons_trks[-1].processor_results["bimodal_normalize"].data["post_peak_db"] <= -8.0 + 1e-6

    # 3. Sweep target_peak / target_rms / outlier_headroom_db / ceiling / headroom=0 / all-quiet non-negativity
    for t_pk in (-20.0, -12.0, -6.0, -1.0, 0.0):
        for ceil in (0.0, 6.0, 10.0, 12.0):
            for out_hr in (0.0, 2.0, 4.0, 8.0):
                trks = [_make_peak_track(f"S{i}.wav", t_pk + 1.0, rms_db=-26.0, src_tp_db=t_pk + 1.1, target_peak=t_pk) for i in range(8)]
                trks.append(_make_peak_track("SHot.wav", t_pk + 11.0, rms_db=-24.0, src_tp_db=t_pk + 11.1, target_peak=t_pk))
                sess = _make_session(trks, ceiling=ceil, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=out_hr, target_peak=t_pk)
                _rebalance(sess)
                gs = sess.gain_staging["bimodal_normalize"]
                assert gs.fader_rebalance_shift <= 0.0 + 1e-6
                for t in trks:
                    pr = t.processor_results["bimodal_normalize"]
                    assert pr.data["fader_offset"] <= gs.outlier_fader_cap_db + 1e-6
                    assert pr.data["fader_offset"] <= ceil + 1e-6
                    if pr.data.get("outlier_relaxed_db", 0.0) > 0.0:
                        assert pr.data["post_peak_db"] <= min(-2.0, t_pk + 4.0) + 1e-6
                        assert pr.data["source_true_peak_db"] + pr.gain_db <= -1.0 + 1e-6

    # All-quiet session centers upward (capped below -2 dBFS dry safety) & custom headroom=0 disables rebalancing
    quiet = [_make_peak_track(f"Q{i}.wav", -18.0, rms_db=-26.0, src_tp_db=-17.9) for i in range(10)]
    s_q = _make_session(quiet, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95)
    _rebalance(s_q)
    assert s_q.gain_staging["bimodal_normalize"].fader_rebalance_shift >= 0.0
    assert quiet[0].processor_results["bimodal_normalize"].data["fader_offset"] == pytest.approx(0.0, abs=1e-6)
    s_hr0 = _make_session([_make_peak_track("H.wav", +4.0, src_tp_db=4.0)], ceiling=6.0, headroom=0.0, mode=FADER_REBALANCE_P95)
    _rebalance(s_hr0)
    assert s_hr0.gain_staging["bimodal_normalize"].fader_rebalance_shift == 0.0


def test_outlier_override_strict_monotonicity_across_n_2_to_60_linked_groups_and_manual_gain() -> None:
    # Fixed-pool strict monotonicity sweep across N=2..60 and all 3 modes
    for mode in (FADER_REBALANCE_P100, FADER_REBALANCE_P95, FADER_REBALANCE_P90):
        for n in (2, 4, 5, 7, 8, 12, 21, 22, 41, 42, 60):
            base_peaks = [-5.0 + 0.12 * i for i in range(n)]
            auto_trks = [_make_peak_track(f"M{i:02d}.wav", pk, src_tp_db=pk + 0.1) for i, pk in enumerate(base_peaks)]
            s_auto = _make_session(auto_trks, ceiling=6.0, headroom=8.0, mode=mode, relax=False)
            _rebalance(s_auto)
            auto_flags = {t.filename: t.processor_results["bimodal_normalize"].data["rebalance_auto_outlier"] for t in auto_trks}
            # Pick hottest non-outlier (bulk driver) and force it as manual outlier
            bulk_driver = max(
                (t for t in auto_trks if not t.processor_results["bimodal_normalize"].data["rebalance_outlier"]),
                key=lambda t: -t.processor_results["bimodal_normalize"].gain_db,
            )
            s_bulk_auto = max(
                0.0,
                max(-t.processor_results["bimodal_normalize"].gain_db for t in auto_trks if not t.processor_results["bimodal_normalize"].data["rebalance_outlier"]),
            )
            forced_trks = [
                _make_peak_track(
                    f"M{i:02d}.wav", pk, src_tp_db=pk + 0.1,
                    outlier_override=(True if f"M{i:02d}.wav" == bulk_driver.filename else None),
                )
                for i, pk in enumerate(base_peaks)
            ]
            s_forced = _make_session(forced_trks, ceiling=6.0, headroom=8.0, mode=mode, relax=False)
            _rebalance(s_forced)
            forced_auto_flags = {t.filename: t.processor_results["bimodal_normalize"].data["rebalance_auto_outlier"] for t in forced_trks}
            assert forced_auto_flags == auto_flags  # zero sibling auto-outlier flips!
            bulk_after = [t for t in forced_trks if not t.processor_results["bimodal_normalize"].data["rebalance_outlier"]]
            s_bulk_forced = max(0.0, max(-t.processor_results["bimodal_normalize"].gain_db for t in bulk_after)) if bulk_after else 0.0
            assert s_bulk_forced <= s_bulk_auto + 1e-9

    # Linked-group unified override precedence (False > True > None) + manual_gain & RMS locks + empty bulk pool
    g_a = _make_peak_track("GA.wav", +4.0, group="Vox", src_tp_db=4.1, outlier_override=True)
    g_b = _make_peak_track("GB.wav", +4.0, group="Vox", src_tp_db=4.1, outlier_override=False)
    man = _make_peak_track("Manual.wav", +3.0, src_tp_db=3.1, manual_gain_db=-9.0, outlier_override=True)
    rms_ov = _make_peak_track("RmsOv.wav", +3.0, rms_db=-10.0, src_tp_db=3.1, classification_override="RMS", outlier_override=True)
    s_edge = _make_session([g_a, g_b, man, rms_ov], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, relax=True)
    _rebalance(s_edge, linked_groups={"Vox"})
    assert g_a.processor_results["bimodal_normalize"].data["rebalance_outlier"] is False
    assert g_b.processor_results["bimodal_normalize"].data["rebalance_outlier"] is False
    assert man.processor_results["bimodal_normalize"].data["outlier_relaxed_db"] == 0.0
    assert rms_ov.processor_results["bimodal_normalize"].data["outlier_relaxed_db"] == 0.0

    # Empty bulk pool (every track forced outlier) -> no crash, respects T_out
    all_out = [_make_peak_track(f"O{i}.wav", +2.0, src_tp_db=2.1, outlier_override=True) for i in range(4)]
    s_all_out = _make_session(all_out, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, relax=True)
    _rebalance(s_all_out)
    for t in all_out:
        assert t.processor_results["bimodal_normalize"].data["fader_offset"] <= 4.0 + 1e-6


def test_end_to_end_phase2_to_phase3_daw_staging_logic_rg_anchor_baked_wav_and_cli(tmp_path: Path) -> None:
    sr = 48000
    n = sr // 4
    idx = np.arange(n, dtype=np.float64)
    # 1. Scenario B: Cubase +6.0 dB single-feeder relaxed outlier folder -> leaf_fader_shift_db == 0.0 dB!
    snare_sig = np.zeros(n, dtype=np.float64)
    snare_sig[1000:1100] = np.sin(2.0 * np.pi * 200.0 * np.arange(100) / sr) * (10.0 ** (3.0 / 20.0))  # +3 dBFS float
    snare = _make_peak_track("Snare_Hot.wav", +3.0, rms_db=-13.0, src_tp_db=+3.1)
    bulks = [_make_peak_track(f"Inst_{i:02d}.wav", -4.0, rms_db=-19.0, src_tp_db=-3.9) for i in range(11)]
    s_cb = _make_session(bulks + [snare], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    _rebalance(s_cb)
    snare_pr = snare.processor_results["bimodal_normalize"]
    assert snare_pr.data["outlier_relaxed_db"] == pytest.approx(3.0, abs=0.05)
    assert snare_pr.data["fader_offset"] == pytest.approx(4.0, abs=0.05)
    assert snare_pr.data["post_peak_db"] <= -2.0 + 1e-6
    assert snare_pr.data["source_true_peak_db"] + snare_pr.gain_db <= -1.0 + 1e-6

    pre_trim = TrimPluginInfo(
        plugin_id="cubase_pre_gain", plugin_name="Channel Pre-Gain", gain_db=0.0,
        min_db=-48.0, max_db=48.0, is_active=True, is_bypassed=False, pre_slot_a=True,
    )
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Snare_Hot", "Audio", "Mono", output_bus="SNR"),
            MixerTrack("Inst_00", "Audio", "Mono", output_bus="INS"),
            MixerTrack("SNR", "RoutingFolder", "Stereo", input_bus="SNR", input_is_bus=True, output_bus="Master", slot_a_trim=pre_trim),
            MixerTrack("INS", "RoutingFolder", "Stereo", input_bus="INS", input_is_bus=True, output_bus="Master", slot_a_trim=pre_trim),
            MixerTrack("Master", "Master", "Stereo", output_bus="Master"),
        ),
    )
    inst_sig = np.sin(2.0 * np.pi * 440.0 * idx / sr) * (10.0 ** (-4.0 / 20.0))
    leaves = {
        "Snare_Hot": LeafAudioInput(snare_sig, sr, clip_gain_db=snare_pr.gain_db, fader_db=snare_pr.data["fader_offset"]),
        "Inst_00": LeafAudioInput(inst_sig, sr, clip_gain_db=bulks[0].processor_results["bimodal_normalize"].gain_db, fader_db=bulks[0].processor_results["bimodal_normalize"].data["fader_offset"]),
    }
    graph = build_signal_flow(
        mixer, leaves, {"target_peak": -6.0, "target_rms": -18.0},
        host_limits=HostGainLimits(fader_max_db=6.0),
    )
    assert graph.balance_validation["leaf_fader_shift_db"] == pytest.approx(0.0, abs=1e-6)

    # 2. Logic Pro 1 dB integer Region Gain floor guard prevents relaxed outlier from breaching -2.0 dBFS / -1.0 dBTP
    lg_wav = tmp_path / "LogicHot.wav"
    sf.write(str(lg_wav), (np.sin(2.0 * np.pi * 440.0 * idx / sr) * 0.5).astype(np.float32), sr, subtype="FLOAT")
    lg_hot = _make_peak_track("LogicHot.wav", +2.6, rms_db=-24.0, src_tp_db=+3.4)
    lg_hot.filepath = str(lg_wav)
    lg_bulks = [_make_peak_track(f"LB{i}.wav", -4.0, src_tp_db=-3.9) for i in range(9)]
    s_lg = _make_session(lg_bulks + [lg_hot], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    s_lg.config["_clip_gain_quant_margin_db"] = 1.0
    _rebalance(s_lg)
    staging = resolve_logic_track_staging(s_lg, lg_hot, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    assert lg_hot.processor_results["bimodal_normalize"].data["detected_peak_db"] + staging.clip_gain_db <= -2.0 + 1e-6
    assert lg_hot.processor_results["bimodal_normalize"].data["source_true_peak_db"] + staging.clip_gain_db <= -1.0 + 1e-6
    assert staging.fader_db <= 6.0 + 1e-6

    # 3. Named anchor bypasses rebalance shift & relaxation (S_final = 0.0, r_i = 0.0)
    anc_trks = [_make_peak_track(f"A{i}.wav", -4.0, src_tp_db=-3.9) for i in range(8)] + [
        _make_peak_track("Vocal_Lead.wav", +3.0, src_tp_db=+3.1),
    ]
    s_anc = _make_session(anc_trks, ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, anchor="Vocal_Lead")
    _rebalance(s_anc)
    gs_anc = s_anc.gain_staging["bimodal_normalize"]
    assert gs_anc.fader_rebalance_shift == 0.0 and gs_anc.anchor_track == "Vocal_Lead.wav"
    assert all(t.processor_results["bimodal_normalize"].data["outlier_relaxed_db"] == 0.0 for t in anc_trks)

    # 4. Legacy gain-baked prepared WAV lock + Pipeline.execute() destructive WAV bake guard
    baked_wav = tmp_path / "baked.wav"
    hot_sig = np.sin(2.0 * np.pi * 440.0 * idx / sr) * (10.0 ** (2.5 / 20.0))
    sf.write(str(baked_wav), hot_sig.astype(np.float32), sr, subtype="FLOAT")
    baked_tc = _make_peak_track("baked.wav", +2.5, rms_db=-24.0, src_tp_db=+2.6)
    baked_tc.filepath = str(baked_wav)
    baked_tc.processed_filepath = str(baked_wav)
    baked_tc.applied_processors = ["bimodal_normalize"]
    s_bak = _make_session([_make_peak_track(f"K{i}.wav", -4.0, src_tp_db=-3.9) for i in range(8)] + [baked_tc])
    s_bak.prepare_state = "ready"
    _rebalance(s_bak)
    assert baked_tc.processor_results["bimodal_normalize"].data["outlier_relaxed_db"] == 0.0

    # Pipeline.execute() with bake_gain=True disables outlier peak relaxation so baked WAV strictly obeys target_peak
    out_dir = tmp_path / "out_baked"
    src_wavs = []
    for i in range(9):
        p = tmp_path / f"cli_{i:02d}.wav"
        amp = 10.0 ** ((+3.0 if i == 8 else -4.0) / 20.0)
        sf.write(str(p), (np.sin(2.0 * np.pi * 440.0 * idx / sr) * amp).astype(np.float32), sr, subtype="FLOAT")
        src_wavs.append(p)
    pipe = Pipeline(
        detectors=[],
        audio_processors=[PeakCappedRmsProcessor()],
        config={"target_peak": -6.0, "target_rms": -18.0, "fader_rebalance_mode": "p95", "fader_rebalance_outlier_relax": True},
    )
    sess_cli = load_session(str(tmp_path), pipe.config, filenames=[p.name for p in src_wavs])
    pipe.plan(sess_cli)
    pipe.execute(sess_cli, str(out_dir))
    baked_hot_audio, _ = sf.read(str(out_dir / "cli_08.wav"), dtype="float64")
    baked_pk_db = 20.0 * np.log10(float(np.max(np.abs(baked_hot_audio))))
    assert baked_pk_db <= -5.95


def test_v11_legacy_spsession_recall_in_gui_and_batch_manager_and_zero_gui_thread_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # 1. v11 -> v12 migration preserves P100 + outlier_relax=False with legacy_p100 baseline and 0 dirty overrides
    v11_data: dict[str, Any] = {
        "version": 11,
        "source_dir": "/fake/src",
        "active_config_preset": "Default",
        "session_config_overrides": {},
        "session_config": {"analysis": {"target_peak": -6.0, "target_rms": -18.0, "fader_headroom_db": 8.0}},
        "tracks": [],
    }
    migrated = _migrate(dict(v11_data))
    assert migrated["version"] == CURRENT_VERSION == 14
    assert migrated["rebalance_baseline"] == "legacy_p100"
    assert migrated["session_config"]["analysis"]["fader_rebalance_mode"] == FADER_REBALANCE_P100
    assert migrated["session_config"]["analysis"]["fader_rebalance_outlier_relax"] is False
    assert migrated["session_config_overrides"] == {}

    # Round-trip serialize_session_state / deserialize_session_state preserves rebalance_outlier_override & rejects junk
    t_true = _make_peak_track("OvTrue.wav", +2.0, outlier_override=True)
    t_false = _make_peak_track("OvFalse.wav", +2.0, outlier_override=False)
    t_none = _make_peak_track("OvNone.wav", -4.0, outlier_override=None)
    raw_ser = serialize_session_state({
        "source_dir": str(tmp_path),
        "session_config": {"analysis": {"fader_rebalance_mode": FADER_REBALANCE_P95}},
        "session_config_overrides": {},
        "tracks": [t_true, t_false, t_none],
    })
    restored = deserialize_session_state(raw_ser)
    ov_by_name = {t.filename: t.rebalance_outlier_override for t in restored["tracks"]}
    assert ov_by_name == {"OvTrue.wav": True, "OvFalse.wav": False, "OvNone.wav": None}
    bad_ser = json.loads(json.dumps(raw_ser))
    bad_ser["tracks"]["OvNone.wav"]["rebalance_outlier_override"] = "invalid_string"
    with pytest.raises(ValueError, match="rebalance_outlier_override"):
        deserialize_session_state(bad_ser)

    # GUI WorkspaceState recalls P100 without dirty session_overrides
    ws = WorkspaceState()
    ws.set_legacy_p100_rebalance_baseline(True)
    ws.session_overrides = {}
    flat_gui = ws.flat_config()
    assert flat_gui["fader_rebalance_mode"] == FADER_REBALANCE_P100
    assert flat_gui["fader_rebalance_outlier_relax"] is False

    # BatchManager recalls identical P100 baseline for migrated v11 data
    bm = BatchManager(ws.config)
    flat_bm = bm._build_rehydrated_flat_config(migrated, ws.config)
    assert flat_bm["fader_rebalance_mode"] == FADER_REBALANCE_P100
    assert flat_bm["fader_rebalance_outlier_relax"] is False

    # 2. ConfigChangeImpact: rebalance-only edits never trigger Phase 2 reanalysis
    old_cfg = {"analysis": {"fader_rebalance_mode": "p95", "fader_outlier_headroom_db": 2.0, "fader_rebalance_outlier_relax": True}}
    new_cfg = {"analysis": {"fader_rebalance_mode": "p90", "fader_outlier_headroom_db": 3.0, "fader_rebalance_outlier_relax": False}}
    impact = classify_structured_config_change(old_cfg, new_cfg)
    assert impact.requires_phase2 is False and impact.has_rebalance_change is True

    # 3. Zero-IO spy: live P100/P95/P90 & Outlier clicks make ZERO load_track or measure_true_peak_db calls
    calls = {"io": 0}

    def _boom(*_a: Any, **_kw: Any) -> Any:
        calls["io"] += 1
        raise AssertionError("Unexpected disk/TP I/O on GUI thread")

    monkeypatch.setattr("sessionpreplib.audio.load_track", _boom)
    monkeypatch.setattr("sessionpreplib.audio.measure_true_peak_db", _boom)
    trks = [_make_peak_track(f"Z{i}.wav", -4.0, src_tp_db=-3.9) for i in range(9)] + [
        _make_peak_track("ZHot.wav", +3.0, src_tp_db=+3.1),
    ]
    sess = _make_session(trks, mode=FADER_REBALANCE_P95)
    for mode in (FADER_REBALANCE_P100, FADER_REBALANCE_P95, FADER_REBALANCE_P90):
        sess.config["fader_rebalance_mode"] = mode
        _rebalance(sess)
    trks[-1].rebalance_outlier_override = False
    _rebalance(sess)
    assert calls["io"] == 0

    # 4. Reports export rebalance provenance; Unity/Off clears all stale outlier keys
    trks[-1].rebalance_outlier_override = None
    sess.config["fader_rebalance_mode"] = FADER_REBALANCE_P95
    _rebalance(sess)
    txt_path = tmp_path / "sessionprep.txt"
    js_path = tmp_path / "sessionprep.json"
    txt_rep = generate_report(sess, sess.config, str(txt_path), [])
    save_json(sess, sess.config, str(js_path), [])
    js_rep = json.loads(js_path.read_text(encoding="utf-8"))
    assert "Fader Rebalance: P95" in txt_rep and js_rep["session"]["config"]["fader_rebalance_mode"] == "p95"
    assert js_rep["tracks"][-1]["processing"]["rebalance_outlier"] is True

    for gs_mode in (GAIN_STAGING_UNITY, GAIN_STAGING_OFF):
        sess.set_gain_staging_mode(gs_mode)
        _rebalance(sess)
        for t in trks:
            d = t.processor_results["bimodal_normalize"].data
            assert "rebalance_outlier" not in d and "outlier_relaxed_db" not in d
    sess.set_gain_staging_mode(GAIN_STAGING_PRESERVE_MIX)
    sync_output_track_gain_state(sess)


def test_phase2_report_truth_aes17_invariance_and_post_gain_strip_silence_refresh() -> None:
    # 1. Phase 2 File Report truth for a peak-relaxed outlier (header + 5-col table + TP row + toggle link)
    hot = _make_peak_track("Snare_Hot.wav", +3.0, rms_db=-13.0, src_tp_db=+3.1)
    bulks = [_make_peak_track(f"T{i}.wav", -4.0, rms_db=-19.0, src_tp_db=-3.9) for i in range(9)]
    sess = _make_session(bulks + [hot], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    _rebalance(sess)
    proc = sess.processors[0]
    assert isinstance(proc, PeakCappedRmsProcessor)
    pr = hot.processor_results["bimodal_normalize"]
    html_std = proc.render_html(pr, hot, show_balance_toggle=True)
    assert "Outlier +3.0 dB" in html_std
    assert "Relaxed +3.0 dB" in html_std
    assert "True Peak" in html_std
    assert "outlier:toggle" in html_std and "Pin to bulk" in html_std

    # 2. AES17 shifts RMS readouts +3.01 dB with 0.00 dB change to gain, peak, fader, or relaxation
    gain_before = pr.gain_db
    fdr_before = pr.data["fader_offset"]
    relax_before = pr.data["outlier_relaxed_db"]
    sess.config["dbfs_convention"] = "aes17"
    proc.configure(sess.config)
    _rebalance(sess)
    assert pr.gain_db == pytest.approx(gain_before, abs=1e-9)
    assert pr.data["fader_offset"] == pytest.approx(fdr_before, abs=1e-9)
    assert pr.data["outlier_relaxed_db"] == pytest.approx(relax_before, abs=1e-9)
    html_aes = html.unescape(proc.render_html(pr, hot, show_balance_toggle=True))
    assert "RMS (p95)" in html_aes and "\u221215.0" in html_aes  # target -18.0 + 3.01 = -15.0 dBFS!

    # 3. Post-gain metrics (post_peak_db / post_rms_db) track outlier relaxation changes immediately
    assert pr.data["post_peak_db"] == pytest.approx(hot.processor_results["bimodal_normalize"].data["detected_peak_db"] + pr.gain_db, abs=1e-6)
    hot.rebalance_outlier_override = False
    _rebalance(sess)
    assert pr.data["outlier_relaxed_db"] == 0.0
    assert pr.data["post_peak_db"] == pytest.approx(-6.0, abs=1e-6)


def test_tp_ulp_sweep_split_stereo_parity_and_multisource_output_sync(tmp_path: Path) -> None:
    sr = 48000
    idx = np.arange(sr // 2, dtype=np.float64)

    # 1. 791-step float64 ULP sweep on fs/4 45° ISP burst triggers ZERO false amber warnings at -1.0 dBTP
    isp_unit = np.sin(0.5 * np.pi * idx + np.pi / 4.0)
    isp_unit = isp_unit / float(np.max(np.abs(isp_unit)))
    isp_tp_unit = measure_true_peak_db(isp_unit, sr)
    bulks_ulp = [_make_peak_track(f"U{i}.wav", -5.0, rms_db=-24.0, src_tp_db=-4.9) for i in range(9)]
    amber_hits = 0
    for step in range(10, 801):
        pk = step / 100.0
        hot = _make_peak_track("ISP.wav", pk, rms_db=-24.0, src_tp_db=pk + isp_tp_unit)
        s_ulp = _make_session(bulks_ulp + [hot], ceiling=12.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=0.0, relax=True)
        _rebalance(s_ulp)
        pr_h = hot.processor_results["bimodal_normalize"]
        post_tp = pr_h.data.get("post_true_peak_db")
        assert post_tp is None or post_tp <= -1.0 + 1e-12
        if pr_h.data["peak_warning_level"] != "none":
            amber_hits += 1
    assert amber_hits == 0

    # 2. Split-stereo .L/.R with quiet R channel matches interleaved stereo at target_peak = -4.0 dBFS
    b_l = np.zeros(sr // 2, dtype=np.float64)
    b_r = np.zeros(sr // 2, dtype=np.float64)
    burst = np.sin(2.0 * np.pi * 1000.0 * np.arange(200) / sr)
    b_l[1000:1200] = burst * (10.0 ** (3.0 / 20.0))
    b_r[1000:1200] = burst * (10.0 ** (-30.0 / 20.0))
    proc_c = PeakCappedRmsProcessor()
    cfg_c = {"target_peak": -4.0, "target_rms": -16.0, "max_gain_db": 24.0}
    proc_c.configure(cfg_c)

    def _run_pair(split: bool) -> tuple[float, float]:
        bulks_c = [_make_peak_track(f"B{i}.wav", -3.0, rms_db=-24.0, src_tp_db=-2.9, target_peak=-4.0, target_rms=-16.0) for i in range(8)]
        if split:
            tl = TrackContext("FX.L.wav", "/f/l", b_l.copy(), sr, 1, len(b_l), "32f", "FLOAT", 0.5, status="OK", group="FX")
            tr = TrackContext("FX.R.wav", "/f/r", b_r.copy(), sr, 1, len(b_r), "32f", "FLOAT", 0.5, status="OK", group="FX")
            tl.processor_results["bimodal_normalize"] = proc_c.process(tl)
            tr.processor_results["bimodal_normalize"] = proc_c.process(tr)
            tl.audio_data = None
            tr.audio_data = None
            sess_c = _make_session(bulks_c + [tl, tr], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True, target_peak=-4.0, target_rms=-16.0)
            sess_c.config.update(cfg_c)
            _rebalance(sess_c, linked_groups={"FX"})
            return sess_c.gain_staging["bimodal_normalize"].fader_rebalance_shift, tl.processor_results["bimodal_normalize"].gain_db
        st = np.column_stack([b_l, b_r])
        ts = TrackContext("FX.wav", "/f/s", st, sr, 2, len(b_l), "32f", "FLOAT", 0.5, status="OK")
        ts.processor_results["bimodal_normalize"] = proc_c.process(ts)
        ts.audio_data = None
        sess_c = _make_session(bulks_c + [ts], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
        sess_c.config.update(cfg_c)
        _rebalance(sess_c)
        return sess_c.gain_staging["bimodal_normalize"].fader_rebalance_shift, ts.processor_results["bimodal_normalize"].gain_db

    s_int, g_int = _run_pair(False)
    s_spl, g_spl = _run_pair(True)
    assert s_spl == pytest.approx(s_int, abs=1e-6)
    assert g_spl == pytest.approx(g_int, abs=1e-6)

    # 3. Multi-source TopologyMapping output_tracks sync under rebalance + conflict detection
    sig_m = np.zeros(sr // 2, dtype=np.float64)
    sig_m[1000:1200] = burst
    for nm, db in [("Gtr.L.wav", -4.0), ("Gtr.R.wav", -4.0), *[(f"S{i}.wav", -4.0) for i in range(7)], ("S7.wav", +3.0)]:
        sf.write(str(tmp_path / nm), (sig_m * (10.0 ** (db / 20.0))).astype(np.float32), sr, subtype="FLOAT")
    pipe_m = Pipeline(
        detectors=[], audio_processors=[PeakCappedRmsProcessor()],
        config={"target_peak": -6.0, "target_rms": -18.0, "_fader_ceiling_db": 12.0, "fader_headroom_db": 8.0,
                "fader_rebalance_mode": "p100", "fader_rebalance_outlier_relax": True, "_gain_linked_groups": {"Gtr"}},
    )
    sess_m = load_session(str(tmp_path), pipe_m.config, filenames=["Gtr.L.wav", "Gtr.R.wav", *[f"S{i}.wav" for i in range(8)]])
    for t in sess_m.tracks:
        if t.filename in ("Gtr.L.wav", "Gtr.R.wav"):
            t.group = "Gtr"
    sess_m.topology = TopologyMapping(entries=[
        TopologyEntry("Gtr_Stereo.wav", 2, [
            TopologySource("Gtr.L.wav", [ChannelRoute(0, 0)]),
            TopologySource("Gtr.R.wav", [ChannelRoute(0, 1)]),
        ]),
        *[TopologyEntry(f"S{i}.wav", 1, [TopologySource(f"S{i}.wav", [ChannelRoute(0, 0)])]) for i in range(8)],
    ])
    pipe_m.plan(sess_m)
    pipe_m.prepare(sess_m, str(tmp_path / "prep"), bake_gain=False)
    sess_m.config["_fader_ceiling_db"] = 6.0
    sess_m.config["fader_rebalance_mode"] = FADER_REBALANCE_P95
    apply_group_gains(sess_m, linked_groups={"Gtr"}, headroom_db=8.0, anchor=None, rebalance_mode="p95", outlier_headroom_db=2.0, allow_outlier_relax=True, allow_disk_reload=False)
    assert sync_output_track_gain_state(sess_m) is False
    nets = [sum(planned_normalization_gains(sess_m, ot)) for ot in sess_m.output_tracks]
    assert max(nets) - min(nets) <= 1e-6


def test_auto_rms_and_group_limited_relaxed_readouts_logic_rg_and_prepare_bake_guard(tmp_path: Path) -> None:
    # 1. Auto (RMS) low-crest outlier + linked OH.L/OH.R group_limited readouts tell exact truth
    sr = 48000
    idx = np.arange(sr // 2, dtype=np.float64)
    rms_out = _make_peak_track("Synth_Hot.wav", peak_db=-5.0, rms_db=-8.01, src_tp_db=-4.9)
    oh_l = _make_peak_track("OH.L.wav", peak_db=+3.0, rms_db=-20.0, group="OH", src_tp_db=+3.1)
    oh_r = _make_peak_track("OH.R.wav", peak_db=0.0, rms_db=-23.0, group="OH", src_tp_db=+0.1)
    bulks = [_make_peak_track(f"M{i}.wav", -4.0, rms_db=-22.0, src_tp_db=-3.9) for i in range(20)]
    sess = _make_session(bulks + [rms_out, oh_l, oh_r], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    _rebalance(sess, linked_groups={"OH"})
    proc = sess.processors[0]
    assert isinstance(proc, PeakCappedRmsProcessor)
    pr_rms = rms_out.processor_results["bimodal_normalize"]
    assert pr_rms.data["outlier_relaxed_db"] == pytest.approx(3.0, abs=0.05)
    html_rms = html.unescape(proc.render_html(pr_rms, rms_out, show_balance_toggle=True))
    assert "above ceiling" not in html_rms
    assert "above target" in html_rms
    assert "\u221210.0 dB \u2192 \u22127.0 dB" in html_rms
    pr_ohr = oh_r.processor_results["bimodal_normalize"]
    html_ohr = html.unescape(proc.render_html(pr_ohr, oh_r, show_balance_toggle=True))
    assert "Group-limited" in html_ohr

    ctx = LeafRenderContext(daw_mode="cubase", gain_mode="clip_gain_and_fader", rms_off=0.0, target_pk=-6.0, staging_enabled=True)
    meta_rms = LeafTrackMeta(
        "Synth_Hot", "Synth_Hot.wav", 2, "", "SYN", True,
        planned_pre_db=pr_rms.gain_db, planned_fader_db=pr_rms.data["fader_offset"],
        source_filename="Synth_Hot.wav", rebalance_outlier=True, rebalance_auto_outlier=True,
        outlier_relaxed_db=pr_rms.data["outlier_relaxed_db"],
        gain_before_outlier_relax_db=pr_rms.data["gain_db_before_outlier_relax"],
        source_true_peak_db=-4.9, post_true_peak_db=None,
    )
    node_rms = {
        "track_name": "Synth_Hot", "track_type": "Audio", "format": "Stereo",
        "classification": "Sustained", "governing": "RMS",
        "pre_insert_peak_db": -5.0, "pre_insert_rms_db": -8.01,
        "clip_gain_db": pr_rms.gain_db, "leaf_trim_db": 0.0, "baked_gain_db": 0.0,
        "pre_fader_peak_db": pr_rms.data["post_peak_db"], "pre_fader_rms_db": pr_rms.data["post_rms_db"],
        "recommended_fader_db": pr_rms.data["fader_offset"],
        "post_fader_peak_db": pr_rms.data["post_peak_db"] + pr_rms.data["fader_offset"],
        "post_fader_rms_db": pr_rms.data["post_rms_db"] + pr_rms.data["fader_offset"],
        "net_gain_delta_db": pr_rms.gain_db + pr_rms.data["fader_offset"],
    }
    exp = build_graph_node_explanation("Synth_Hot", "leaf", node_rms, {"target_rms_db": -18.0}, render_ctx=ctx, leaf_meta=meta_rms)
    assert "above -6.0 dBFS" not in exp.plain_text
    assert "RMS target" in exp.plain_text
    assert "Unverified" not in exp.plain_text

    # 2. Logic RG guard: no over-flooring on mild relax, target_rms=0.0 safe, 0 < headroom < 1.0 balanced, lazy flat_config consistent
    lg_mild = _make_peak_track("Mild.wav", -0.85, rms_db=-24.0, src_tp_db=-0.75, target_rms=0.0)
    lg_mild.filepath = str(tmp_path / "Mild.wav")
    sf.write(lg_mild.filepath, np.zeros(1024, dtype=np.float32), sr, subtype="FLOAT")
    lg_mild.processor_results["bimodal_normalize"].gain_db = -5.1
    lg_mild.processor_results["bimodal_normalize"].data.update({"outlier_relaxed_db": 0.05, "fader_offset": 2.1, "target_rms": 0.0})
    st_mild = resolve_logic_track_staging(sess, lg_mild, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    assert st_mild.clip_gain_db == pytest.approx(-5.1)  # 0.1 dB quantized, not over-floored

    lg_hot = _make_peak_track("LgTight.wav", +4.1, rms_db=-24.0, src_tp_db=+4.1)
    lg_hot.filepath = lg_mild.filepath
    s_tight = _make_session([_make_peak_track(f"LT{i}.wav", -4.0, src_tp_db=-3.9) for i in range(9)] + [lg_hot],
                            ceiling=6.0, headroom=0.5, mode=FADER_REBALANCE_P95, outlier_hr=0.0, relax=True)
    s_tight.config["_clip_gain_quant_margin_db"] = 0.1
    _rebalance(s_tight)
    st_tight = resolve_logic_track_staging(s_tight, lg_hot, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    pr_t = lg_hot.processor_results["bimodal_normalize"]
    assert st_tight.fader_db <= 6.0 + 1e-6
    assert (st_tight.clip_gain_db + st_tight.fader_db) == pytest.approx(pr_t.gain_db + pr_t.data["fader_offset"], abs=0.02)

    ws_lg = WorkspaceState()
    ws_lg.session_overrides = {
        "daw_processors.protools.protools_enabled": False,
        "daw_processors.dawproject.dawproject_enabled": False,
        "daw_processors.reaper.reaper_enabled": False,
        "daw_processors.logic.logic_enabled": True,
        "daw_processors.logic.logic_track_gain_method": "clip_gain",
    }
    assert ws_lg.flat_config()["_clip_gain_quant_margin_db"] == pytest.approx(0.1)

    # 3. Pipeline.prepare(..., bake_gain=True) disables outlier relaxation and reports reflect applied state
    for i in range(9):
        amp = 10.0 ** ((+3.0 if i == 8 else -4.0) / 20.0)
        sf.write(str(tmp_path / f"pb_{i}.wav"), (np.sin(2.0 * np.pi * 440.0 * idx / sr) * amp).astype(np.float32), sr, subtype="FLOAT")
    pipe_b = Pipeline(
        detectors=[], audio_processors=[PeakCappedRmsProcessor()],
        config={"target_peak": -6.0, "target_rms": -18.0, "fader_rebalance_mode": "p95", "fader_rebalance_outlier_relax": True},
    )
    sess_b = load_session(str(tmp_path), pipe_b.config, filenames=[f"pb_{i}.wav" for i in range(9)])
    pipe_b.plan(sess_b)
    pipe_b.prepare(sess_b, str(tmp_path / "prep_baked"), bake_gain=True)
    baked_aud, _ = sf.read(str(tmp_path / "prep_baked" / "pb_8.wav"), dtype="float64")
    assert 20.0 * np.log10(float(np.max(np.abs(baked_aud)))) <= -5.95
    txt_b = generate_report(sess_b, pipe_b.config, str(tmp_path / "r.txt"), [])
    save_json(sess_b, pipe_b.config, str(tmp_path / "r.json"), [])
    assert "Outlier Peak Relax: off" in txt_b
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["session"]["config"]["fader_rebalance_outlier_relax"] is False


def test_baked_multisource_rebalance_invariance_logic_linked_stereo_and_tight_headroom(tmp_path: Path) -> None:
    sr = 48000
    idx = np.arange(sr // 2, dtype=np.float64)
    sine = np.sin(2.0 * np.pi * 440.0 * idx / sr)

    # 1. Baked multi-source prepare(bake_gain=True) stays locked across subsequent rebalance & preserves session headroom
    src_peaks = {"Gtr.L.wav": +3.0, "Gtr.R.wav": -1.0, **{f"S{i}.wav": -4.0 for i in range(8)}}
    for nm, db in src_peaks.items():
        sf.write(str(tmp_path / nm), (sine * (10.0 ** (db / 20.0))).astype(np.float32), sr, subtype="FLOAT")
    cfg_b: dict[str, Any] = {
        "target_peak": -6.0, "target_rms": -18.0, "_fader_ceiling_db": 6.0,
        "fader_headroom_mode": "custom", "fader_headroom_db": 4.0,
        "fader_rebalance_mode": "p95", "fader_outlier_headroom_db": 2.0,
        "fader_rebalance_outlier_relax": True, "_gain_linked_groups": {"Gtr"},
    }
    pipe_plan = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=cfg_b)
    sess_b = load_session(str(tmp_path), cfg_b, filenames=list(src_peaks))
    for t in sess_b.tracks:
        if t.filename in ("Gtr.L.wav", "Gtr.R.wav"):
            t.group = "Gtr"
    sess_b.topology = TopologyMapping(entries=[
        TopologyEntry("Gtr_Stereo.wav", 2, [
            TopologySource("Gtr.L.wav", [ChannelRoute(0, 0)]),
            TopologySource("Gtr.R.wav", [ChannelRoute(0, 1)]),
        ]),
        *[TopologyEntry(f"S{i}.wav", 1, [TopologySource(f"S{i}.wav", [ChannelRoute(0, 0)])]) for i in range(8)],
    ])
    pipe_plan.plan(sess_b)
    # Also verify Pipeline(config={}) falls back to session.config["fader_headroom_db"] == 4.0
    pipe_empty = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config={})
    pipe_empty.prepare(sess_b, str(tmp_path / "baked_ms"), bake_gain=True)
    assert sess_b.gain_staging["bimodal_normalize"].headroom_db == pytest.approx(4.0)

    apply_group_gains(
        sess_b, linked_groups={"Gtr"}, headroom_db=4.0, anchor=None,
        rebalance_mode="p95", outlier_headroom_db=2.0, allow_outlier_relax=True, allow_disk_reload=False,
    )
    assert sync_output_track_gain_state(sess_b) is False
    actual_nets: list[float] = []
    for ot in sess_b.output_tracks:
        aud, _ = sf.read(ot.processed_filepath or ot.filepath, dtype="float64")
        disk_pk = 20.0 * np.log10(float(np.max(np.abs(aud))))
        orig_pk = +3.0 if ot.filename == "Gtr_Stereo.wav" else -4.0
        plan = resolve_track_staging(sess_b, ot, GAIN_MODE_CLIP_AND_FADER)
        actual_nets.append((disk_pk - orig_pk) + plan.clip_gain_db + plan.fader_db)
    assert max(actual_nets) - min(actual_nets) <= 1e-3

    # 2. Logic Pro linked split-stereo .L/.R relaxed outliers receive identical 0.1 dB Region Gain
    dummy_wav = tmp_path / "dummy.wav"
    sf.write(str(dummy_wav), np.zeros(256, dtype=np.float32), sr, subtype="FLOAT")
    syn_l = _make_peak_track("Synth.L.wav", +3.4, rms_db=-20.0, group="Synth", src_tp_db=+6.4)
    syn_r = _make_peak_track("Synth.R.wav", -1.0, rms_db=-24.0, group="Synth", src_tp_db=-1.0)
    syn_l.filepath = syn_r.filepath = str(dummy_wav)
    bulks_lg = [_make_peak_track(f"LG{i}.wav", -2.6, rms_db=-22.0, src_tp_db=-2.5) for i in range(8)]
    s_link = _make_session(bulks_lg + [syn_l, syn_r], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    s_link.config["_clip_gain_quant_margin_db"] = 0.1
    _rebalance(s_link, linked_groups={"Synth"})
    pl_l = resolve_logic_track_staging(s_link, syn_l, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    pl_r = resolve_logic_track_staging(s_link, syn_r, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    assert pl_l.clip_gain_db == pl_r.clip_gain_db == pytest.approx(-7.4)
    assert 6.4 + pl_l.clip_gain_db <= -1.0 + 1e-6
    assert pl_l.fader_db == pytest.approx(pl_r.fader_db, abs=1e-6)

    # 3. Logic tight-headroom (0 < headroom < 1.0) preserves <= -1.0 dBTP & P100 >= P95 monotonicity
    hot_ceil = _make_peak_track("HotAtCeil.wav", +4.60, rms_db=-24.0, src_tp_db=+5.60, target_peak=-2.0)
    hot_ceil.filepath = str(dummy_wav)
    b_ceil = [_make_peak_track(f"C{i}.wav", -6.0, rms_db=-24.0, src_tp_db=-5.9, target_peak=-2.0) for i in range(9)]
    s_c = _make_session(b_ceil + [hot_ceil], ceiling=6.0, headroom=0.20, mode=FADER_REBALANCE_P95, outlier_hr=0.0, relax=True, target_peak=-2.0)
    s_c.config["_clip_gain_quant_margin_db"] = 1.0
    _rebalance(s_c)
    pl_c = resolve_logic_track_staging(s_c, hot_ceil, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    assert 5.60 + pl_c.clip_gain_db <= -1.0 + 1e-6
    assert 4.60 + pl_c.clip_gain_db <= -2.0 + 1e-6
    assert pl_c.fader_db <= 6.0 + 1e-6

    def _run_mono(mode: str, relax: bool) -> float:
        h = _make_peak_track("HotSmallR.wav", -0.30, rms_db=-24.0, src_tp_db=+4.60)
        bs = [_make_peak_track(f"M{i}.wav", -0.50, rms_db=-24.0, src_tp_db=-0.40) for i in range(9)]
        sm = _make_session(bs + [h], ceiling=6.0, headroom=0.50, mode=mode, outlier_hr=0.0, relax=relax)
        sm.config["_clip_gain_quant_margin_db"] = 1.0
        _rebalance(sm)
        return sm.gain_staging["bimodal_normalize"].fader_rebalance_shift

    s_p100 = _run_mono(FADER_REBALANCE_P100, False)
    s_p95_no = _run_mono(FADER_REBALANCE_P95, False)
    s_p95_yes = _run_mono(FADER_REBALANCE_P95, True)
    assert s_p95_yes >= s_p95_no - 1e-9 >= s_p100 - 2e-9

    # 4. BatchManager honors session_config_overrides when session_config is None
    ws_bm = WorkspaceState()
    bm = BatchManager(ws_bm.config)
    flat_ov = bm._build_rehydrated_flat_config({
        "rebalance_baseline": "legacy_p100",
        "session_config": None,
        "session_config_overrides": {"analysis.fader_rebalance_mode": FADER_REBALANCE_P95},
    }, ws_bm.config)
    assert flat_ov["fader_rebalance_mode"] == FADER_REBALANCE_P95


def test_ungrouped_unequal_multisource_unity_output_stays_synced_across_ceiling_mode_and_outlier_edits(tmp_path: Path) -> None:
    """Non-baked unequal-gain multi-source outputs pick the peak-safe governing source on Prepare and every rebalance."""
    from sessionpreplib.audio import db_to_linear, load_track
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, GAIN_STAGING_UNITY
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource

    sr = 48000
    t_ax = np.arange(sr // 2, dtype=np.float64) / sr
    pulse = np.zeros_like(t_ax)
    pulse[2000] = 1.0
    quiet_l_wav = tmp_path / "Gtr.L.wav"
    hot_r_wav = tmp_path / "Gtr.R.wav"
    sf.write(str(quiet_l_wav), (pulse * db_to_linear(-2.0)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(hot_r_wav), (pulse * db_to_linear(+5.5)).astype(np.float32), sr, subtype="FLOAT")

    bulk_tracks: list[TrackContext] = []
    for idx in range(8):
        p = tmp_path / f"Bulk{idx}.wav"
        sf.write(str(p), (pulse * db_to_linear(-4.0)).astype(np.float32), sr, subtype="FLOAT")
        bulk_tracks.append(load_track(str(p)))
    gtr_l, gtr_r = load_track(str(quiet_l_wav)), load_track(str(hot_r_wav))

    topo = TopologyMapping(entries=[
        TopologyEntry("Gtr_Stereo.wav", 2, [
            TopologySource("Gtr.L.wav", [ChannelRoute(0, 0)]),
            TopologySource("Gtr.R.wav", [ChannelRoute(0, 1)]),
        ]),
        *[TopologyEntry(b.filename, 1, [TopologySource(b.filename, [ChannelRoute(0, 0)])]) for b in bulk_tracks],
    ])
    cfg = {
        "target_peak": -6.0, "target_rms": -18.0, "fader_headroom_db": 8.0,
        "fader_post_headroom_enabled": False,
        "fader_rebalance_mode": FADER_REBALANCE_P95, "fader_outlier_headroom_db": 2.0,
        "fader_rebalance_outlier_relax": True, "_fader_ceiling_db": 12.0,
    }
    sess = SessionContext(
        tracks=bulk_tracks + [gtr_l, gtr_r], config=cfg, topology=topo,
        processors=[PeakCappedRmsProcessor()],
    )
    pipe = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=cfg)
    pipe.plan(sess)
    pipe.prepare(sess, str(tmp_path / "prep_unity"), bake_gain=False)

    out_by_name = {ot.filename: ot for ot in sess.output_tracks}
    ot_gtr = out_by_name["Gtr_Stereo.wav"]
    ot_bulk = out_by_name["Bulk0.wav"]

    # 1. Initial Prepare(bake_gain=False) selects hotter peak-safe Gtr.R (not names[0] Gtr.L)
    pr_gtr = ot_gtr.processor_results["bimodal_normalize"]
    assert pr_gtr.gain_db == pytest.approx(gtr_r.processor_results["bimodal_normalize"].gain_db, abs=1e-6)
    assert pr_gtr.data["rebalance_outlier"] is True
    assert pr_gtr.data["outlier_relaxed_db"] > 0.0
    plan_gtr_12 = resolve_track_staging(sess, ot_gtr, GAIN_MODE_CLIP_AND_FADER)
    plan_blk_12 = resolve_track_staging(sess, ot_bulk, GAIN_MODE_CLIP_AND_FADER)
    assert (plan_gtr_12.clip_gain_db + plan_gtr_12.fader_db) == pytest.approx(
        plan_blk_12.clip_gain_db + plan_blk_12.fader_db, abs=1e-6,
    )

    # 2. DAW ceiling switch (+12 -> +6 dB) keeps 0.00 dB relative balance (no frozen metadata)
    sess.config["_fader_ceiling_db"] = 6.0
    apply_group_gains(
        sess, linked_groups=set(), headroom_db=8.0, anchor=None,
        rebalance_mode=FADER_REBALANCE_P95, outlier_headroom_db=2.0,
        allow_outlier_relax=True, allow_disk_reload=False,
    )
    assert sync_output_track_gain_state(sess) is False
    plan_gtr_6 = resolve_track_staging(sess, ot_gtr, GAIN_MODE_CLIP_AND_FADER)
    plan_blk_6 = resolve_track_staging(sess, ot_bulk, GAIN_MODE_CLIP_AND_FADER)
    assert (plan_gtr_6.clip_gain_db + plan_gtr_6.fader_db) == pytest.approx(
        plan_blk_6.clip_gain_db + plan_blk_6.fader_db, abs=1e-6,
    )

    # 3. Preserve Mix -> Unity clears stale relaxation & zeroes fader
    sess.set_gain_staging_mode(GAIN_STAGING_UNITY)
    apply_group_gains(
        sess, linked_groups=set(), headroom_db=8.0, anchor=None,
        rebalance_mode=FADER_REBALANCE_P95, outlier_headroom_db=2.0,
        allow_outlier_relax=True, allow_disk_reload=False,
    )
    assert sync_output_track_gain_state(sess) is False
    assert pr_gtr.gain_db == pytest.approx(-11.5, abs=1e-4)
    assert pr_gtr.data.get("outlier_relaxed_db", 0.0) == 0.0
    assert pr_gtr.data["fader_offset"] == 0.0

    # 4. Preserve Mix outlier toggles Auto -> False -> True -> Auto stay synchronized on ot_gtr
    sess.set_gain_staging_mode(GAIN_STAGING_PRESERVE_MIX)
    for ov, expected_out in ((False, False), (True, True), (None, True)):
        gtr_l.rebalance_outlier_override = ov
        gtr_r.rebalance_outlier_override = ov
        apply_group_gains(
            sess, linked_groups=set(), headroom_db=8.0, anchor=None,
            rebalance_mode=FADER_REBALANCE_P95, outlier_headroom_db=2.0,
            allow_outlier_relax=True, allow_disk_reload=False,
        )
        assert sync_output_track_gain_state(sess) is False
        assert ot_gtr.rebalance_outlier_override is ov
        assert bool(ot_gtr.processor_results["bimodal_normalize"].data.get("rebalance_outlier", False)) is expected_out


def test_multisource_unity_skip_isolation_isp_envelope_and_logic_rg_true_peak_cap(tmp_path: Path) -> None:
    """Multi-source unity outputs isolate names[0] skip, aggregate ISP warnings, and obey Logic RG <= -1.0 dBTP."""
    from sessionpreplib.audio import db_to_linear, load_track, measure_true_peak_db
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource
    from sessionprepgui.daw.capabilities import build_tracks_fingerprints

    sr = 48000
    n = sr // 2
    idx = np.arange(n, dtype=np.float64)
    pulse = np.zeros(n, dtype=np.float64)
    pulse[2000] = 1.0

    # Case 1: names[0] has processor_skip while names[1] is active Peak -> ot stays active, isolates skip set, and fingerprints update
    p_l = tmp_path / "SkipL.wav"
    p_r = tmp_path / "HotR.wav"
    sf.write(str(p_l), (pulse * db_to_linear(-2.0)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_r), (pulse * db_to_linear(+3.0)).astype(np.float32), sr, subtype="FLOAT")
    bulks1: list[TrackContext] = []
    for i in range(8):
        bp = tmp_path / f"B1_{i}.wav"
        sf.write(str(bp), (pulse * db_to_linear(-4.0)).astype(np.float32), sr, subtype="FLOAT")
        bulks1.append(load_track(str(bp)))
    tl1, tr1 = load_track(str(p_l)), load_track(str(p_r))
    tl1.processor_skip.add("bimodal_normalize")
    topo1 = TopologyMapping(entries=[
        TopologyEntry("Mix1_St.wav", 2, [TopologySource("SkipL.wav", [ChannelRoute(0, 0)]), TopologySource("HotR.wav", [ChannelRoute(0, 1)])]),
        *[TopologyEntry(b.filename, 1, [TopologySource(b.filename, [ChannelRoute(0, 0)])]) for b in bulks1],
    ])
    cfg1 = {
        "target_peak": -6.0, "target_rms": -18.0, "fader_headroom_mode": "custom", "fader_headroom_db": 4.0,
        "fader_rebalance_mode": FADER_REBALANCE_P100, "_fader_ceiling_db": 6.0,
    }
    s1 = SessionContext(tracks=[tl1, tr1, *bulks1], config=cfg1, topology=topo1, processors=[PeakCappedRmsProcessor()])
    pipe1 = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=cfg1)
    pipe1.plan(s1)
    pipe1.prepare(s1, str(tmp_path / "p1"), bake_gain=False)
    ot1 = next(o for o in s1.output_tracks if o.filename == "Mix1_St.wav")
    assert ot1.processor_skip is not tl1.processor_skip and "bimodal_normalize" not in ot1.processor_skip
    st1 = resolve_track_staging(s1, ot1, GAIN_MODE_CLIP_AND_FADER)
    assert st1.clip_gain_db == pytest.approx(-9.0, abs=1e-4)
    assert (st1.clip_gain_db + st1.fader_db) == pytest.approx(-7.0, abs=1e-4)
    e1_id = next(e.entry_id for e in s1.transfer_manifest if e.output_filename == "Mix1_St.wav")
    fp_before, _ = build_tracks_fingerprints(s1, {e1_id: "f1"})
    s1.config["_fader_ceiling_db"] = 2.0
    apply_group_gains(s1, linked_groups=set(), headroom_db=4.0, anchor=None, rebalance_mode=FADER_REBALANCE_P100, allow_disk_reload=False)
    sync_output_track_gain_state(s1)
    fp_after, _ = build_tracks_fingerprints(s1, {e1_id: "f1"})
    assert fp_after[e1_id] != fp_before[e1_id]

    # Case 2: Lower-gain Auto (RMS) L paired with fs/4 45-deg ISP R preserves worst-case post_peak, post_true_peak & red warning
    sq_l = np.sign(np.sin(2.0 * np.pi * 200.0 * idx / sr)) * db_to_linear(-14.9)
    isp_burst = np.zeros(n, dtype=np.float64)
    isp_burst[4000:4400] = np.sin(0.5 * np.pi * np.arange(400) + np.pi / 4.0) / np.sin(np.pi / 4.0) * db_to_linear(+0.5)
    p_sq, p_isp = tmp_path / "SqL.wav", tmp_path / "IspR.wav"
    sf.write(str(p_sq), sq_l.astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_isp), isp_burst.astype(np.float32), sr, subtype="FLOAT")
    tl2, tr2 = load_track(str(p_sq)), load_track(str(p_isp))
    topo2 = TopologyMapping(entries=[TopologyEntry("Isp_St.wav", 2, [TopologySource("SqL.wav", [ChannelRoute(0, 0)]), TopologySource("IspR.wav", [ChannelRoute(0, 1)])])])
    cfg2 = {"target_peak": -2.5, "target_rms": -18.0, "fader_headroom_db": 8.0, "fader_rebalance_mode": FADER_REBALANCE_P100, "fader_rebalance_outlier_relax": False, "_fader_ceiling_db": 6.0}
    s2 = SessionContext(tracks=[tl2, tr2], config=cfg2, topology=topo2, processors=[PeakCappedRmsProcessor()])
    pipe2 = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=cfg2)
    pipe2.plan(s2)
    pipe2.prepare(s2, str(tmp_path / "p2"), bake_gain=False)
    ot2 = s2.output_tracks[0]
    d2 = ot2.processor_results["bimodal_normalize"].data
    assert d2["post_peak_db"] == pytest.approx(-2.6, abs=0.05)
    assert d2["post_true_peak_db"] is not None and d2["post_true_peak_db"] > 0.3
    assert d2["peak_warning_level"] == "red"

    # Case 3: Logic Pro tight-headroom ungrouped multi-source (bulk L + relaxed ISP R) enforces RG cap <= -1.0 dBTP
    isp4 = np.zeros(n, dtype=np.float64)
    isp4[4000:4004] = np.array([-0.55, 1.0, 1.0, -0.55]) * db_to_linear(+0.20)
    p_bl, p_ir = tmp_path / "BulkL.wav", tmp_path / "RelaxIspR.wav"
    sf.write(str(p_bl), (pulse * db_to_linear(-0.60)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_ir), isp4.astype(np.float32), sr, subtype="FLOAT")
    bulks3: list[TrackContext] = []
    for i in range(18):
        bp = tmp_path / f"B3_{i}.wav"
        sf.write(str(bp), (pulse * db_to_linear(-4.0)).astype(np.float32), sr, subtype="FLOAT")
        bulks3.append(load_track(str(bp)))
    tl3, tr3 = load_track(str(p_bl)), load_track(str(p_ir))
    topo3 = TopologyMapping(entries=[
        TopologyEntry("Logic_St.wav", 2, [TopologySource("BulkL.wav", [ChannelRoute(0, 0)]), TopologySource("RelaxIspR.wav", [ChannelRoute(0, 1)])]),
        *[TopologyEntry(b.filename, 1, [TopologySource(b.filename, [ChannelRoute(0, 0)])]) for b in bulks3],
    ])
    cfg3 = {
        "target_peak": -6.0, "target_rms": -18.0, "fader_headroom_db": 0.5,
        "fader_rebalance_mode": FADER_REBALANCE_P95, "fader_outlier_headroom_db": 0.0,
        "fader_rebalance_outlier_relax": True, "_fader_ceiling_db": 6.0, "_clip_gain_quant_margin_db": 1.0,
    }
    s3 = SessionContext(tracks=[*bulks3, tl3, tr3], config=cfg3, topology=topo3, processors=[PeakCappedRmsProcessor()])
    pipe3 = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=cfg3)
    pipe3.plan(s3)
    pipe3.prepare(s3, str(tmp_path / "p3"), bake_gain=False)
    ot3 = next(o for o in s3.output_tracks if o.filename == "Logic_St.wav")
    pl_ot_logic = resolve_logic_track_staging(s3, ot3, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    aud3, _ = sf.read(ot3.processed_filepath or ot3.filepath, dtype="float64")
    disk_tp3 = measure_true_peak_db(aud3, sr)
    assert disk_tp3 + pl_ot_logic.clip_gain_db <= -1.0 + 1e-6
    assert ot3.processor_results["bimodal_normalize"].data["post_peak_db"] == pytest.approx(0.20 + ot3.processor_results["bimodal_normalize"].gain_db, abs=0.05)


def test_routed_same_channel_summing_non_unity_route_and_logic_rg_ceiling_invariants(tmp_path: Path) -> None:
    """Linear per-target-channel summing preserves peak/ISP warning truth and Logic RG <= -1.0 dBTP on folds/sums/boosts."""
    from sessionpreplib.audio import db_to_linear, load_track, measure_true_peak_db
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource, sum_to_mono

    sr = 48000
    n = sr // 2
    pulse = np.zeros(n, dtype=np.float64)
    pulse[2000] = 1.0
    isp_unit = np.zeros(n, dtype=np.float64)
    isp_unit[4000:4400] = np.sin(0.5 * np.pi * np.arange(400) + np.pi / 4.0) / np.sin(np.pi / 4.0)

    # 1. Equal-gain 0.5 + 0.5 mono fold preserves exact -2.50 dBFS / +0.63 dBTP Red ISP warning
    p_il, p_ir = tmp_path / "IspL.wav", tmp_path / "IspR.wav"
    for p in (p_il, p_ir):
        sf.write(str(p), (isp_unit * db_to_linear(+0.5)).astype(np.float32), sr, subtype="FLOAT")
    s_avg = SessionContext(
        tracks=[load_track(str(p_il)), load_track(str(p_ir))],
        config={"target_peak": -2.5, "target_rms": -18.0, "fader_rebalance_mode": FADER_REBALANCE_P100, "fader_rebalance_outlier_relax": False, "_fader_ceiling_db": 6.0},
        topology=TopologyMapping(entries=[TopologyEntry("Average.wav", 1, [TopologySource("IspL.wav", [ChannelRoute(0, 0, 0.5)]), TopologySource("IspR.wav", [ChannelRoute(0, 0, 0.5)])])]),
        processors=[PeakCappedRmsProcessor()],
    )
    pipe_avg = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=s_avg.config)
    pipe_avg.plan(s_avg)
    pipe_avg.prepare(s_avg, str(tmp_path / "p_avg"), bake_gain=False)
    d_avg = s_avg.output_tracks[0].processor_results["bimodal_normalize"].data
    assert d_avg["post_peak_db"] == pytest.approx(-2.5, abs=0.1)
    assert d_avg["post_true_peak_db"] is not None and d_avg["post_true_peak_db"] > 0.4
    assert d_avg["peak_warning_level"] == "red"

    # 2. Single-source 2.0x route boost preserves +6.02 dB peak/ISP Red warning
    p_b2 = tmp_path / "Src2x.wav"
    sf.write(str(p_b2), (isp_unit * db_to_linear(+0.2)).astype(np.float32), sr, subtype="FLOAT")
    s_b2 = SessionContext(
        tracks=[load_track(str(p_b2))],
        config={"target_peak": -6.0, "target_rms": -18.0, "fader_rebalance_mode": FADER_REBALANCE_P100, "_fader_ceiling_db": 6.0},
        topology=TopologyMapping(entries=[TopologyEntry("Boost2x.wav", 1, [TopologySource("Src2x.wav", [ChannelRoute(0, 0, 2.0)])])]),
        processors=[PeakCappedRmsProcessor()],
    )
    pipe_b2 = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=s_b2.config)
    pipe_b2.plan(s_b2)
    pipe_b2.prepare(s_b2, str(tmp_path / "p_b2"), bake_gain=False)
    d_b2 = s_b2.output_tracks[0].processor_results["bimodal_normalize"].data
    assert d_b2["post_peak_db"] == pytest.approx(0.02, abs=0.1)
    assert d_b2["peak_warning_level"] == "red"

    # 3. sum_to_mono(2), 0.5+0.5 fold, coherent 1.0+1.0 sum, and filename collision obey Logic RG <= -1.0 dBTP
    bulks = []
    for i in range(18):
        bp = tmp_path / f"Blk_{i}.wav"
        sf.write(str(bp), (pulse * db_to_linear(-4.0)).astype(np.float32), sr, subtype="FLOAT")
        bulks.append(load_track(str(bp)))
    hot_mono = (isp_unit * db_to_linear(+3.3)).astype(np.float32)
    p_st = tmp_path / "StHot.wav"
    p_side = tmp_path / "SideR.wav"
    p_ha, p_hb = tmp_path / "HotA.wav", tmp_path / "HotB.wav"
    sf.write(str(p_st), np.column_stack([hot_mono, hot_mono]), sr, subtype="FLOAT")
    sf.write(str(p_side), (pulse * db_to_linear(-4.0)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_ha), hot_mono, sr, subtype="FLOAT")
    sf.write(str(p_hb), hot_mono, sr, subtype="FLOAT")
    t_st, t_side, t_ha, t_hb = load_track(str(p_st)), load_track(str(p_side)), load_track(str(p_ha)), load_track(str(p_hb))
    t_ha.group = t_hb.group = "Sum"
    topo_fold = TopologyMapping(entries=[
        TopologyEntry("Folded_St.wav", 2, [TopologySource("StHot.wav", sum_to_mono(2)), TopologySource("SideR.wav", [ChannelRoute(0, 1, 1.0)])]),
        *[TopologyEntry(b.filename, 1, [TopologySource(b.filename, [ChannelRoute(0, 0, 1.0)])]) for b in bulks],
    ])
    topo_sum = TopologyMapping(entries=[
        TopologyEntry("HotA.wav", 1, [TopologySource("HotA.wav", [ChannelRoute(0, 0, 1.0)]), TopologySource("HotB.wav", [ChannelRoute(0, 0, 1.0)])]),
        *[TopologyEntry(b.filename, 1, [TopologySource(b.filename, [ChannelRoute(0, 0, 1.0)])]) for b in bulks],
    ])
    cfg_l = {
        "target_peak": -6.0, "target_rms": -18.0, "fader_headroom_db": 8.0,
        "fader_rebalance_mode": FADER_REBALANCE_P95, "fader_outlier_headroom_db": 2.0,
        "fader_rebalance_outlier_relax": True, "_fader_ceiling_db": 6.0, "_clip_gain_quant_margin_db": 1.0,
    }
    for sub_idx, (trks, topo_x, out_name) in enumerate((
        ([*bulks, t_st, t_side], topo_fold, "Folded_St.wav"),
        ([*bulks, t_ha, t_hb], topo_sum, "HotA.wav"),
    )):
        sx = SessionContext(tracks=trks, config=dict(cfg_l), topology=topo_x, processors=[PeakCappedRmsProcessor()])
        px = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=sx.config)
        px.plan(sx)
        px.prepare(sx, str(tmp_path / f"p_logic_{sub_idx}"), bake_gain=False)
        ot = next(o for o in sx.output_tracks if o.filename == out_name)
        pl = resolve_logic_track_staging(sx, ot, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
        aud, _ = sf.read(ot.processed_filepath or ot.filepath, dtype="float64")
        assert measure_true_peak_db(aud, sr) + pl.clip_gain_db <= -1.0 + 1e-6
        if out_name == "HotA.wav":
            # Direct source call with colliding filename HotA.wav still enforces HotA.wav's own cap (never sliced off)
            pl_src = resolve_logic_track_staging(sx, t_ha, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
            assert measure_true_peak_db(hot_mono.astype(np.float64), sr) + pl_src.clip_gain_db <= -1.0 + 1e-6


def test_logic_rg_unlinked_preview_snapshot_and_inactive_linked_siblings_isolation(tmp_path: Path) -> None:
    """Preview snapshot preserves _gain_linked_groups, fingerprint tracks Gain Link, and Skip/Silent stay 0 dB."""
    from sessionpreplib.models import TransferEntry
    from sessionprepgui.daw.capabilities import build_tracks_fingerprints
    from sessionprepgui.daw.signal_flow_controller import _snapshot_session_for_preview

    sr = 48000
    dummy = tmp_path / "dummy.wav"
    sf.write(str(dummy), np.zeros(256, dtype=np.float32), sr, subtype="FLOAT")

    # 1. Unlinked GUI group "Synths": relaxed outlier + quiet pad stay isolated across _snapshot_session_for_preview
    bulks = [_make_peak_track(f"U{i}.wav", -2.6, rms_db=-22.0, src_tp_db=-2.5) for i in range(8)]
    s_hit = _make_peak_track("Synth_Hit.wav", +3.4, rms_db=-20.0, group="Synths", src_tp_db=+4.4)
    s_pad = _make_peak_track("Synth_Pad.wav", -18.0, rms_db=-30.0, group="Synths", src_tp_db=-17.9)
    for t in (*bulks, s_hit, s_pad):
        t.filepath = str(dummy)
    sess = _make_session(bulks + [s_hit, s_pad], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    sess.config["_clip_gain_quant_margin_db"] = 1.0
    sess.transfer_manifest = [TransferEntry("e_pad", "Synth_Pad.wav", "Synth_Pad", 1)]
    _rebalance(sess, linked_groups=set())

    live_pad = resolve_logic_track_staging(sess, s_pad, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    snap = _snapshot_session_for_preview(sess, {"_clip_gain_quant_margin_db": 1.0})
    snap_pad = next(t for t in snap.tracks if t.filename == "Synth_Pad.wav")
    prev_pad = resolve_logic_track_staging(snap, snap_pad, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    assert prev_pad.clip_gain_db == live_pad.clip_gain_db == 12.0
    assert prev_pad.fader_db == pytest.approx(live_pad.fader_db, abs=1e-6)

    # Toggling _gain_linked_groups invalidates build_tracks_fingerprints even before gains change
    fp_unlinked, src_unlinked = build_tracks_fingerprints(sess, {"e_pad": "f1"})
    sess.config["_gain_linked_groups"] = {"Synths"}
    fp_linked, src_linked = build_tracks_fingerprints(sess, {"e_pad": "f1"})
    assert fp_linked["e_pad"] != fp_unlinked["e_pad"]
    assert src_linked["e_pad"] != src_unlinked["e_pad"]

    # 2. Linked group "OH" containing relaxed OH.L + hot Skip track (+7.5 dBFS / +8.5 dBTP) + Silent track
    oh_l = _make_peak_track("OH.L.wav", +3.4, rms_db=-20.0, group="OH", src_tp_db=+4.4)
    oh_skip = _make_peak_track("OH_Cue.wav", +7.5, rms_db=-16.0, group="OH", src_tp_db=+8.5)
    oh_skip.classification_override = "Skip"
    oh_skip.processor_results["bimodal_normalize"].classification = "Skip"
    oh_skip.processor_results["bimodal_normalize"].gain_db = 0.0
    oh_sil = _make_peak_track("OH_Sil.wav", -120.0, rms_db=-120.0, group="OH")
    oh_sil.processor_results["bimodal_normalize"].classification = "Silent"
    oh_sil.processor_results["bimodal_normalize"].gain_db = 0.0
    for t in (oh_l, oh_skip, oh_sil):
        t.filepath = str(dummy)
    s_oh = _make_session(bulks + [oh_l, oh_skip, oh_sil], ceiling=6.0, headroom=8.0, mode=FADER_REBALANCE_P95, outlier_hr=2.0, relax=True)
    s_oh.config["_clip_gain_quant_margin_db"] = 0.1
    _rebalance(s_oh, linked_groups={"OH"})
    pl_l = resolve_logic_track_staging(s_oh, oh_l, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    pl_skip = resolve_logic_track_staging(s_oh, oh_skip, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    pl_sil = resolve_logic_track_staging(s_oh, oh_sil, gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0)
    assert pl_skip.clip_gain_db == 0.0 and pl_skip.fader_db == 0.0
    assert pl_sil.clip_gain_db == 0.0 and pl_sil.fader_db == 0.0
    assert pl_l.clip_gain_db == pytest.approx(-7.4)  # -9.4 + 2.0 relax -> -7.4 dB, NOT dragged to OH_Cue's -9.5!


def test_post_prepare_group_edits_sync_output_group_and_logic_rg_caps(tmp_path: Path) -> None:
    """Post-Prepare group removal & linking sync output_tracks.group and Logic Pro 0.1 dB Region Gain caps."""
    from sessionpreplib.audio import db_to_linear, load_track
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource

    sr = 48000
    pulse = np.zeros(sr // 2, dtype=np.float64)
    pulse[2000] = 1.0
    p_hit, p_pad = tmp_path / "PHit.wav", tmp_path / "PPad.wav"
    p_sl, p_sr = tmp_path / "PSL.wav", tmp_path / "PSR.wav"
    sf.write(str(p_hit), (pulse * db_to_linear(+3.4)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_pad), (pulse * db_to_linear(-18.0)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_sl), (pulse * db_to_linear(+3.4)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(p_sr), (pulse * db_to_linear(-1.0)).astype(np.float32), sr, subtype="FLOAT")
    p_blks = []
    for i in range(18):
        bp = tmp_path / f"PB_{i}.wav"
        sf.write(str(bp), (pulse * db_to_linear(-2.6)).astype(np.float32), sr, subtype="FLOAT")
        p_blks.append(load_track(str(bp)))
    t_hit, t_pad, t_sl, t_sr = load_track(str(p_hit)), load_track(str(p_pad)), load_track(str(p_sl)), load_track(str(p_sr))
    t_hit.group = t_pad.group = "Synths"
    all_t = [*p_blks, t_hit, t_pad, t_sl, t_sr]
    cfg_p = {
        "target_peak": -6.0, "target_rms": -18.0, "fader_headroom_db": 8.0,
        "fader_rebalance_mode": FADER_REBALANCE_P90, "fader_outlier_headroom_db": 2.0,
        "fader_rebalance_outlier_relax": True, "_fader_ceiling_db": 6.0, "_clip_gain_quant_margin_db": 0.1,
    }
    s_p = SessionContext(
        tracks=all_t, config=cfg_p, processors=[PeakCappedRmsProcessor()],
        topology=TopologyMapping(entries=[TopologyEntry(t.filename, 1, [TopologySource(t.filename, [ChannelRoute(0, 0)])]) for t in all_t]),
    )
    pipe_p = Pipeline(detectors=[], audio_processors=[PeakCappedRmsProcessor()], config=cfg_p)
    pipe_p.plan(s_p)
    pipe_p.prepare(s_p, str(tmp_path / "p_grp"), bake_gain=False)
    ot_map = {o.filename: o for o in s_p.output_tracks}
    # Ungroup PPad from Synths and link PSL/PSR into Split after Prepare
    t_pad.group = None
    t_sl.group = t_sr.group = "Split"
    t_sl.processor_results["bimodal_normalize"].data["source_true_peak_db"] = +6.4
    apply_group_gains(
        s_p, linked_groups={"Synths", "Split"}, headroom_db=8.0, anchor=None,
        rebalance_mode=FADER_REBALANCE_P90, outlier_headroom_db=2.0, allow_outlier_relax=True, allow_disk_reload=False,
    )
    sync_output_track_gain_state(s_p)
    assert ot_map["PPad.wav"].group is None and ot_map["PSL.wav"].group == "Split" and ot_map["PSR.wav"].group == "Split"
    assert resolve_logic_track_staging(s_p, ot_map["PPad.wav"], gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0).clip_gain_db == 12.0
    rg_sl = resolve_logic_track_staging(s_p, ot_map["PSL.wav"], gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0).clip_gain_db
    rg_sr = resolve_logic_track_staging(s_p, ot_map["PSR.wav"], gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=6.0).clip_gain_db
    assert rg_sl == rg_sr == pytest.approx(-8.4)
    assert 6.4 + rg_sl <= -1.0 + 1e-6
