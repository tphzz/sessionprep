"""Focused Phase 3 v13 solver, DSP, fail-closed, and direct DAW writer contract regressions."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import db_to_linear, load_track
from sessionpreplib.config import HEADROOM_MODE_AUTO_BALANCED, default_config
from sessionpreplib.daw_processors.ardour_writer import _patch_ardour_leaf_region_gains
from sessionpreplib.daw_processors.dawproject import (
    _patch_dawproject_leaf_clip_gain_xml,
    _patch_graph_leaf_pre_gains,
)
from sessionpreplib.daw_processors.studiopro_writer import _patch_studiopro_leaf_clip_gains
from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, SessionContext
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.signal_flow.models import (
    HostGainLimits,
    LeafAudioInput,
    MixerSession,
    MixerTrack,
    TrimPluginInfo,
)
from sessionpreplib.signal_flow.solver import build_signal_flow
from sessionpreplib.signal_flow.v13_runner import build_session_leaf_metadata


def _trim_info(min_db: float = -24.0, max_db: float = 24.0) -> TrimPluginInfo:
    return TrimPluginInfo("trim", "Trim", 0.0, min_db, max_db, True, False)


def _v13_cfg(ceiling: float = 6.0, **extra: Any) -> dict[str, Any]:
    return {
        **default_config(),
        "_rebalance_solver_mode": "v13",
        "_fader_ceiling_db": ceiling,
        "target_peak": -6.0,
        "target_rms": -18.0,
        "fader_headroom_mode": HEADROOM_MODE_AUTO_BALANCED,
        "fader_rebalance_mode": "p95",
        "fader_rebalance_outlier_relax": True,
        **extra,
    }


def _sine(sr: int, freq: float, peak_db: float, dur_s: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * freq * t) * db_to_linear(peak_db)
    return np.column_stack([sig, sig])


def _write_wav(path: Path, data: np.ndarray, sr: int = 48000) -> str:
    sf.write(path, data.astype(np.float32), sr, subtype="FLOAT")
    return str(path)


def _musical_stem(
    sr: int, freq: float, peak_db: float = -6.0, hit_pos: int = 1000, dur_s: float = 0.6,
) -> np.ndarray:
    sig = np.zeros(int(sr * dur_s), dtype=np.float64)
    env = np.exp(-np.arange(120) / 14.0) * np.sin(2.0 * np.pi * freq * np.arange(120) / sr)
    env = env / max(float(np.max(np.abs(env))), 1e-12) * db_to_linear(peak_db)
    sig[hit_pos : hit_pos + 120] = env
    return np.column_stack([sig, sig])


def test_linked_drum_kit_plus_vocal_phase2_equals_phase3_v13_parity(tmp_path: Path) -> None:
    """10-track linked drum kit + 1 vocal collapses to 2 logical units with identical Phase 2/3 C0."""
    sr = 48000
    tracks = []
    for i in range(10):
        wav = _write_wav(
            tmp_path / f"Drum_{i:02d}.wav",
            _musical_stem(sr, 400.0 + 37.0 * i, -6.0, hit_pos=800 + i * 2400),
            sr,
        )
        tc = load_track(wav)
        tc.group = "Drums"
        tracks.append(tc)
    vox = load_track(_write_wav(tmp_path / "LeadVox.wav", _musical_stem(sr, 600.0, -6.0, hit_pos=25000), sr))
    vox.group = "Vox"
    tracks.append(vox)

    cfg = _v13_cfg(
        6.0,
        _use_processed=False,
        _gain_linked_groups={"Drums"},
        gui={"groups": [{"name": "Drums", "gain_linked": True}, {"name": "Vox", "gain_linked": False}]},
    )
    pipe = Pipeline([], [PeakCappedRmsProcessor()], cfg, max_workers=1)
    sess = SessionContext(
        tracks=tracks, output_tracks=tracks, config=cfg,
        processors=[PeakCappedRmsProcessor()], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    pipe.plan(sess)
    p2_shift = float(tracks[0].processor_results["bimodal_normalize"].data.get("fader_rebalance_shift", 0.0))
    assert p2_shift == pytest.approx(0.0, abs=0.2)

    mixer_tracks: list[MixerTrack] = []
    leaf_audio: dict[str, LeafAudioInput] = {}
    track_by_leaf: dict[str, Any] = {}
    for tc in tracks:
        pr = tc.processor_results["bimodal_normalize"]
        name = Path(tc.filepath).stem
        out_bus = "DRUMS" if tc.group == "Drums" else "MIX"
        cg = float(pr.gain_db)
        fdr = float(pr.data.get("fader_offset", 0.0))
        mixer_tracks.append(MixerTrack(name, "Audio", "Stereo", output_bus=out_bus, volume_db=fdr))
        leaf_audio[name] = LeafAudioInput(tc.audio_data, sr, clip_gain_db=cg, fader_db=fdr)
        track_by_leaf[name] = tc
    mixer_tracks.extend([
        MixerTrack("DRUMS", "Aux", "Stereo", input_bus="DRUMS", output_bus="MIX", slot_a_trim=_trim_info()),
        MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=_trim_info()),
        MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
    ])
    meta, anchor = build_session_leaf_metadata(sess, track_by_leaf)
    graph = build_signal_flow(
        MixerSession(sample_rate=sr, tracks=tuple(mixer_tracks)),
        leaf_audio,
        cfg,
        host_limits=HostGainLimits(fader_max_db=6.0),
        attenuate_only=True,
        allow_leaf_convergence=True,
        leaf_metadata=meta,
        named_anchor_leaf=anchor,
    )
    assert graph.cut_potentials["C0"] == pytest.approx(p2_shift, abs=0.2)
    bv = graph.balance_validation
    assert bv is not None and bv["taper_health"]["unit_count"] == 2
    assert bv["taper_health"]["median_fader_db"] == pytest.approx(0.0, abs=0.5)


@pytest.mark.parametrize("leaf_quant_step_db", [0.1, 1.0])
def test_linked_split_stereo_asymmetric_isp_parity_through_build_signal_flow(leaf_quant_step_db: float) -> None:
    """Split-stereo .L/.R pair with asymmetric ISP stays locked at 0.00 dB L/R delta across grids."""
    sr = 48000
    n = sr // 2
    t = np.arange(n, dtype=np.float64) / sr
    hot_l = np.sin(2.0 * np.pi * 12000.0 * t + np.pi / 4.0) * db_to_linear(-0.5)
    for k in range(200, 260, 4):
        hot_l[k : k + 4] = [1.1, 1.1, -1.1, -1.1]
    calm_r = np.sin(2.0 * np.pi * 440.0 * t) * db_to_linear(-6.0)
    mixer_tracks = [
        MixerTrack("OH.L", "Audio", "Mono", output_bus="OH", volume_db=7.0),
        MixerTrack("OH.R", "Audio", "Mono", output_bus="OH", volume_db=7.0),
    ]
    leaf_audio = {
        "OH.L": LeafAudioInput(hot_l[:, None], sr, clip_gain_db=-7.0, fader_db=7.0),
        "OH.R": LeafAudioInput(calm_r[:, None], sr, clip_gain_db=-7.0, fader_db=7.0),
    }
    meta: dict[str, dict[str, Any]] = {
        "oh.l": {"has_intrinsic": True, "intrinsic_gain_db": -7.0, "group_id": "OH_PAIR", "outlier_override": True},
        "oh.r": {"has_intrinsic": True, "intrinsic_gain_db": -7.0, "group_id": "OH_PAIR", "outlier_override": True},
    }
    for i in range(8):
        sig = np.sin(2.0 * np.pi * (180.0 + 40.0 * i) * t) * db_to_linear(-5.0)
        nm = f"Bulk{i}"
        mixer_tracks.append(MixerTrack(nm, "Audio", "Mono", output_bus="OH", volume_db=1.0))
        leaf_audio[nm] = LeafAudioInput(sig[:, None], sr, clip_gain_db=-1.0, fader_db=1.0)
        meta[nm.lower()] = {"has_intrinsic": True, "intrinsic_gain_db": -1.0}
    mixer_tracks.extend([
        MixerTrack("OH", "Aux", "Stereo", input_bus="OH", output_bus="Master", slot_a_trim=_trim_info()),
        MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
    ])
    graph = build_signal_flow(
        MixerSession(sample_rate=sr, tracks=tuple(mixer_tracks)),
        leaf_audio,
        _v13_cfg(6.0),
        host_limits=HostGainLimits(fader_max_db=6.0),
        attenuate_only=True,
        allow_leaf_convergence=True,
        leaf_metadata=meta,
        leaf_quant_step_db=leaf_quant_step_db,
    )
    nl = graph.nodes["OH.L"]
    nr = graph.nodes["OH.R"]
    assert nl.clip_gain_db == pytest.approx(nr.clip_gain_db, abs=1e-9)
    assert nl.recommended_fader_db == pytest.approx(nr.recommended_fader_db, abs=1e-9)


def test_skip_and_noise_floor_tracks_held_and_unscored_in_phase3_v13() -> None:
    """Skip and Noise Floor (-85 dBFS) tracks are held at 0 dB and excluded from taper scoring."""
    sr = 48000
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Main", "Audio", "Stereo", output_bus="MIX", volume_db=3.0),
            MixerTrack("Skipped", "Audio", "Stereo", output_bus="MIX", volume_db=0.0),
            MixerTrack("Floor", "Audio", "Stereo", output_bus="MIX", volume_db=0.0),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
    )
    leaf_audio = {
        "Main": LeafAudioInput(_sine(sr, 300.0, -3.0), sr, clip_gain_db=-3.0, fader_db=3.0),
        "Skipped": LeafAudioInput(_sine(sr, 500.0, -2.0), sr, clip_gain_db=0.0, fader_db=0.0),
        "Floor": LeafAudioInput(_sine(sr, 700.0, -85.0), sr, clip_gain_db=0.0, fader_db=0.0),
    }
    meta = {
        "main": {"has_intrinsic": True, "intrinsic_gain_db": -3.0},
        "skipped": {"has_intrinsic": True, "intrinsic_gain_db": 0.0, "is_skipped": True},
        "floor": {"has_intrinsic": True, "intrinsic_gain_db": 0.0, "is_noise_floor": True},
    }
    graph = build_signal_flow(
        mixer, leaf_audio, _v13_cfg(6.0),
        host_limits=HostGainLimits(fader_max_db=6.0),
        attenuate_only=True,
        allow_leaf_convergence=True,
        leaf_metadata=meta,
    )
    assert graph.nodes["Skipped"].clip_gain_db == pytest.approx(0.0, abs=1e-6)
    assert graph.nodes["Skipped"].recommended_fader_db == pytest.approx(0.0, abs=1e-6)
    assert graph.nodes["Floor"].clip_gain_db == pytest.approx(0.0, abs=1e-6)
    assert graph.nodes["Floor"].recommended_fader_db == pytest.approx(0.0, abs=1e-6)
    bv = graph.balance_validation
    assert bv is not None and bv["taper_health"]["unit_count"] == 1


def test_ardour_terminal_rail_saturation_master_fader_and_direct_to_master_cap() -> None:
    """Ardour -20 dB trim rail + +6 dB Master fader + direct-to-Master path enforces dry output cap."""
    sr = 48000
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("HotA", "Audio", "Stereo", output_bus="MIX", volume_db=18.0),
            MixerTrack("HotB", "Audio", "Stereo", output_bus="MIX", volume_db=18.0),
            MixerTrack("Direct", "Audio", "Stereo", output_bus="Master", volume_db=18.0),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master",
                       slot_a_trim=_trim_info(-20.0, 20.0)),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master", volume_db=6.0),
        ),
    )
    leaf_audio = {
        "HotA": LeafAudioInput(_sine(sr, 250.0, +18.0), sr, clip_gain_db=-18.0, fader_db=18.0),
        "HotB": LeafAudioInput(_sine(sr, 250.0, +18.0), sr, clip_gain_db=-18.0, fader_db=18.0),
        "Direct": LeafAudioInput(_sine(sr, 330.0, +12.0), sr, clip_gain_db=-18.0, fader_db=18.0),
    }
    limits = HostGainLimits(fader_max_db=6.0, clip_gain_min_db=-20.0, clip_gain_max_db=20.0)
    graph = build_signal_flow(
        mixer, leaf_audio, _v13_cfg(6.0),
        host_limits=limits,
        attenuate_only=True,
        allow_leaf_convergence=True,
    )
    bv = graph.balance_validation
    assert bv is not None
    if bv["dry_output_verified"]:
        assert bv["dry_output_peak_db"] is not None and bv["dry_output_peak_db"] <= -2.0 + 1e-3
    else:
        assert bv["converged"] is False
        assert bv["conflicts"]


def test_allow_leaf_convergence_false_runs_v13_bus_cuts_with_locked_leaves() -> None:
    """allow_leaf_convergence=False with solver_mode='v13' locks leaves and still solves bus cuts."""
    sr = 48000
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("A", "Audio", "Stereo", output_bus="SUB", volume_db=2.0),
            MixerTrack("B", "Audio", "Stereo", output_bus="SUB", volume_db=2.0),
            MixerTrack("SUB", "Aux", "Stereo", input_bus="SUB", output_bus="MIX", slot_a_trim=_trim_info()),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
    )
    leaf_audio = {
        "A": LeafAudioInput(_sine(sr, 220.0, -4.0), sr, clip_gain_db=-2.0, fader_db=2.0),
        "B": LeafAudioInput(_sine(sr, 330.0, -4.0), sr, clip_gain_db=-2.0, fader_db=2.0),
    }
    graph = build_signal_flow(
        mixer, leaf_audio, _v13_cfg(6.0),
        host_limits=HostGainLimits(fader_max_db=6.0),
        attenuate_only=True,
        allow_leaf_convergence=False,
    )
    assert graph.solver_mode == "v13"
    assert graph.nodes["A"].clip_gain_db == pytest.approx(-2.0, abs=1e-6)
    assert graph.nodes["A"].recommended_fader_db == pytest.approx(2.0, abs=1e-6)
    assert "SUB" in graph.nodes and graph.nodes["SUB"].out_cut_id is not None


def test_manual_bus_override_on_branch_a_does_not_mask_branch_b_spread_violation() -> None:
    """A manual bus override on BranchA never suppresses a spread error on unrelated BranchB."""
    sr = 48000
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("A", "Audio", "Stereo", output_bus="BranchA", volume_db=0.0),
            MixerTrack("B1", "Audio", "Stereo", output_bus="BranchB", volume_db=0.0),
            MixerTrack("B2", "Audio", "Stereo", output_bus="BranchB", volume_db=0.0),
            MixerTrack("BranchA", "Aux", "Stereo", input_bus="BranchA", output_bus="Master", slot_a_trim=_trim_info()),
            MixerTrack("BranchB", "Aux", "Stereo", input_bus="BranchB", output_bus="Master", slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
    )
    leaf_audio = {
        "A": LeafAudioInput(_sine(sr, 220.0, -6.0), sr, clip_gain_db=0.0, fader_db=0.0),
        "B1": LeafAudioInput(_sine(sr, 330.0, -6.0), sr, clip_gain_db=0.0, fader_db=0.0),
        "B2": LeafAudioInput(_sine(sr, 440.0, -6.0), sr, clip_gain_db=-4.0, fader_db=0.0),
    }
    graph = build_signal_flow(
        mixer, leaf_audio, _v13_cfg(6.0),
        host_limits=HostGainLimits(fader_max_db=6.0),
        attenuate_only=True,
        allow_leaf_convergence=False,
        bus_fader_overrides={"BranchA": -3.0},
    )
    bv = graph.balance_validation
    assert bv is not None
    assert bv["dry_balance_verified"] is False
    assert bv["max_balance_spread_db"] > 0.10


def test_unmatched_non_unity_leaf_alongside_neutral_metadata_fails_closed() -> None:
    """An unmatched non-unity leaf next to neutral leaf_metadata fails closed instead of assuming unity."""
    sr = 48000
    mixer = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Known", "Audio", "Stereo", output_bus="MIX", volume_db=0.0),
            MixerTrack("Ghost", "Audio", "Stereo", output_bus="MIX", volume_db=-1.0),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=_trim_info()),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
    )
    leaf_audio = {
        "Known": LeafAudioInput(_sine(sr, 220.0, -6.0), sr, clip_gain_db=0.0, fader_db=0.0),
        "Ghost": LeafAudioInput(_sine(sr, 330.0, -3.0), sr, clip_gain_db=-3.0, fader_db=-1.0),
    }
    meta = {"known": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}}
    graph = build_signal_flow(
        mixer, leaf_audio, _v13_cfg(6.0),
        host_limits=HostGainLimits(fader_max_db=6.0),
        attenuate_only=True,
        allow_leaf_convergence=False,
        leaf_metadata=meta,
    )
    bv = graph.balance_validation
    assert bv is not None
    assert bv["dry_balance_verified"] is False


def test_studiopro_dawproject_and_ardour_direct_leaf_clip_gain_writers(tmp_path: Path) -> None:
    """Direct leaf writers handle Studio Pro 0<->nonzero, DAWproject Strip Silence/fail-closed, and Ardour playlists."""
    from lxml import etree
    from songlib.lowlevel import SongBuffer

    sp_xml = (
        '<?xml version="1.0" encoding="UTF-8"?><Song><List x:id="Tracks">'
        '<MediaTrack name="Kick"><UID x:id="channelID" uid="{AAA-111}" />'
        '<List x:id="Events"><AudioEvent start="0" /></List></MediaTrack>'
        '</List></Song>'
    )
    sp_path = tmp_path / "mini.song"
    with zipfile.ZipFile(sp_path, "w") as zf:
        zf.writestr("Song/song.xml", sp_xml)
    patched = _patch_studiopro_leaf_clip_gains(sp_path.read_bytes(), {"{AAA-111}": -3.5})
    txt_neg = SongBuffer.from_bytes(patched).read_text("Song/song.xml")
    assert 'x:id="volumeCurve"' in txt_neg and "</AudioEvent>" in txt_neg
    reverted = _patch_studiopro_leaf_clip_gains(patched, {"{AAA-111}": 0.0})
    txt_zero = SongBuffer.from_bytes(reverted).read_text("Song/song.xml")
    assert 'level="1"' in txt_zero or 'x:id="volumeCurve"' not in txt_zero

    dp_xml = etree.fromstring(
        b'<Project><Arrangement><Lanes>'
        b'<Lanes track="t1"><Clips>'
        b'<Clip time="0"><Audio sampleRate="48000" channels="1"/></Clip>'
        b'<Clip time="1"><Audio sampleRate="48000" channels="1"/></Clip>'
        b'</Clips></Lanes>'
        b'</Lanes></Arrangement></Project>'
    )
    _patch_dawproject_leaf_clip_gain_xml(dp_xml, "t1", -3.5)
    pts = dp_xml.findall(".//Points/RealPoint")
    assert len(pts) == 2 and all(float(p.get("value")) == pytest.approx(db_to_linear(-3.5), abs=1e-4) for p in pts)

    from sessionpreplib.daw_processors.dawproject import _ArchivePatchState
    from sessionpreplib.signal_flow.models import TrackStagingPlan

    dp_ch_xml = etree.fromstring(
        b'<Project><Structure><Track id="t1" name="Lead"><Channel id="c1"><Devices>'
        b'<Plugin deviceName="OtherPlug" deviceID="OTHER" enabled="true"/>'
        b'</Devices></Channel></Track></Structure></Project>'
    )
    trk_el = dp_ch_xml.find(".//Track")
    fake_graph = type("G", (), {
        "solver_mode": "v13",
        "nodes": {"Lead": type("N", (), {"track_type": "Audio", "clip_gain_db": 0.0, "leaf_trim_db": -3.0})()},
    })()
    fake_mmap = type("M", (), {"node_by_channel_id": {"c1": "Lead"}})()
    pstate = _ArchivePatchState(lambda: "id99", set(), [0], {}, None)
    failed = _patch_graph_leaf_pre_gains(
        dp_ch_xml, fake_graph, fake_mmap, [("Lead", trk_el, None, TrackStagingPlan("lead.wav"), "Stereo")],
        {}, lambda _r: None, pstate, (True, True, True),
    )
    assert "c1" in failed


def test_mixed_case_named_anchor_pins_zero_db_on_protools_and_dawproject(tmp_path: Path) -> None:
    """Mixed-case named anchor matches lowercase leaf_entries in Pro Tools and DAWproject Phase 3."""
    import soundfile as sf
    from sessionpreplib.audio import load_track
    from sessionpreplib.config import default_config
    from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
    from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, SessionContext, TransferEntry
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    tracks, manifest = [], []
    for i, (nm, pk_db) in enumerate((("AnchorKick", -20.0), ("S1", -6.0), ("S2", -6.0), ("S3", -6.0))):
        wav = tmp_path / f"{nm}.wav"
        sig = np.sin(2.0 * np.pi * (200.0 + 40.0 * i) * t) * (10.0 ** (pk_db / 20.0))
        sf.write(wav, np.column_stack((sig, sig)).astype(np.float32), sr, subtype="FLOAT")
        tc = load_track(str(wav))
        tc.group = "DRM"
        tracks.append(tc)
        manifest.append(TransferEntry(f"e{i}", wav.name, nm, group="DRM"))
    for cls, sub in ((ProToolsDawProcessor, "pt_anc"), (DawProjectDawProcessor, "dp_anc.dawproject")):
        cfg = {
            **default_config(), "_use_processed": False, "anchor": "AnchorKick",
            "dawproject_track_gain_method": "clip_gain", "dawproject_strip_scope": "off",
            "protools_strip_scope": "off",
        }
        pipe = Pipeline([], [PeakCappedRmsProcessor()], cfg, max_workers=1)
        sess = SessionContext(
            tracks=tracks, output_tracks=tracks, config=cfg,
            processors=[PeakCappedRmsProcessor()], project_name="AncTest",
            transfer_manifest=manifest, gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        pipe.plan(sess)
        proc = cls(is_blank_project=True)
        proc.configure(sess.config)
        proc.fetch(sess)
        fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
        sess.daw_state[proc.id]["assignments"] = {e.entry_id: fmap["DRM"] for e in manifest}
        out_p = tmp_path / sub
        if cls is ProToolsDawProcessor:
            out_p.mkdir(parents=True, exist_ok=True)
        res = proc.transfer(sess, str(out_p))
        assert res and all(r.success for r in res)
        sf_d = sess.daw_state[proc.id]["signal_flow"]
        assert abs(float(sf_d["nodes"]["AnchorKick"]["recommended_fader_db"])) <= 0.1


def test_coarse_grid_outlier_quantization_accounting_and_spsession_phase3_validation(tmp_path: Path) -> None:
    """Coarse 1 dB outlier quantization logs quantization_attenuation_db, and .spsession validates Phase 3 schemas."""
    from sessionpreplib.fader_grid import DiscreteNodeSpec, HostControlGrid, _evaluate_pair_for_node
    from sessionprepgui.session.io import deserialize_session_state
    from sessionpreplib.reports import generate_report
    from sessionpreplib.config import default_config
    from sessionpreplib.models import SessionContext

    nd = DiscreteNodeSpec(
        node_id="Hot", in_cut=None, out_cut=0, mandatory_in_class=None, mandatory_out_class=0,
        reference_pre_gain_db=0.0, reference_fader_db=0.0, baseline_gain_db=-6.0, raw_fader_db=6.0,
        ceiling_db=6.0, pre_grid=HostControlGrid(-30.0, 30.0, 1, 1), fader_grid=HostControlGrid(-144.0, 6.0, 1, 10),
        preferred_fader_max_db=4.0, relaxation_budget_db=4.0, planned_relaxation_db=0.90,
    )
    acc = _evaluate_pair_for_node(nd, -6.0, 3.8, 0.0, allow_ride_room_excess=False)
    assert acc is not None
    assert acc.relaxation_db == pytest.approx(0.90, abs=1e-6)
    assert acc.quantization_attenuation_db == pytest.approx(0.90, abs=1e-6)
    assert acc.gain_rounding_error_db == pytest.approx(-0.90, abs=1e-6)
    assert acc.ride_room_shortfall_db == 0.0

    with pytest.raises(ValueError, match="strict_phase_groups"):
        deserialize_session_state({"schema_version": 13, "strict_phase_groups": [{"group_id": "", "members": []}]})
    with pytest.raises(ValueError, match="stem_print_taps"):
        deserialize_session_state({"schema_version": 13, "stem_print_taps": [{"node_name": "B1", "tap_point": "bad"}]})
    with pytest.raises(ValueError, match="dry_null_config"):
        deserialize_session_state({"schema_version": 13, "dry_null_config": {"max_residual_peak_db": float("nan")}})

    sess = SessionContext(tracks=[], config=default_config())
    sess.daw_state["cubase_0"] = {
        "signal_flow": {
            "balance_validation": {
                "solver_mode": "v13",
                "verification_boundary": "serialized",
                "reduced_allowance_disclosed": True,
                "optional_cuts_split": True,
                "cancellation_silent_nodes": ["CANCEL_BUS"],
                "strict_group_results": [{"group_id": "OH", "comparison_tap": "DRM", "exact_path_alignment": True, "status": "passed"}],
                "dry_null_results": [{"group_id": "OH", "comparison_tap": "DRM", "status": "passed", "residual_peak_db": -140.0, "residual_rms_db": -150.0, "relative_energy_db": -130.0, "compensation_db": -2.0}],
                "stem_print_results": [{"node_name": "DRM", "tap_point": "post_fader", "status": "passed", "passed": True}],
                "export_readback": {"daw_mode": "cubase", "passed": True, "max_error_db": 0.002, "checked_controls": 12},
            },
        },
    }
    rpt_path = tmp_path / "rpt.txt"
    txt = generate_report(sess, default_config(), str(rpt_path), [])
    for needle in ("Verification Boundary: serialized", "Exact Path Alignment", "Dry Null Measured", "Cancellation-Silent Nodes: CANCEL_BUS", "Serialized Export Readback"):
        assert needle in txt

    ar_root = ET.fromstring(
        '<Session><Routes><Route id="10" name="Kick" audio-playlist="pl-10"/></Routes>'
        '<Playlists><Playlist id="pl-10" orig-track-id="10"><Region id="r1" name="Kick"/></Playlist></Playlists>'
        '</Session>'
    )
    route_el = ar_root.find(".//Route")
    assert route_el is not None
    _patch_ardour_leaf_region_gains(ar_root, route_el, -4.0)
    assert float(ar_root.find(".//Region").get("scale-amplitude")) == pytest.approx(db_to_linear(-4.0), abs=1e-5)


def test_phase2_quiet_bulk_with_hot_outlier_never_shifts_above_output_cap() -> None:
    """Phase 2 v13 rebalance never shifts a bank upward when a source track already exceeds -2.0 dBFS / -1.0 dBTP."""
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext

    trks = []
    for i in range(19):
        t = TrackContext(f"Q{i:02d}.wav", f"Q{i:02d}.wav", None, 48_000, 2, 4_800, "24", "PCM_24", 0.1)
        t.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", 12.0, "RMS-Targeted", "RMS",
            {"gain_db": 12.0, "gain_db_individual": 12.0, "fader_offset": -12.0, "detected_peak_db": -30.0, "source_true_peak_db": -30.0},
        )
        trks.append(t)
    hot = TrackContext("Hot.wav", "Hot.wav", None, 48_000, 2, 4_800, "24", "PCM_24", 0.1)
    hot.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", -5.5, "Peak-Capped", "Peak",
        {"gain_db": -5.5, "gain_db_individual": -5.5, "fader_offset": 5.5, "detected_peak_db": -0.5, "source_true_peak_db": -0.4},
    )
    trks.append(hot)
    sess = SessionContext(
        tracks=trks, output_tracks=list(trks),
        config={"fader_rebalance_mode": "p95", "fader_rebalance_outlier_relax": True},
    )
    apply_group_gains(sess, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
    hot_res = hot.processor_results["bimodal_normalize"]
    assert -0.5 + hot_res.gain_db + hot_res.data["fader_offset"] <= -0.5 + 1e-6


def test_noninteger_named_anchor_with_linked_group_and_fast_dfs_pruning(tmp_path: Path) -> None:
    """Non-integer-dB named anchors with linked groups solve cleanly on DAWproject, and 20-leaf incompatible DFS prunes fast."""
    import time
    import soundfile as sf
    from sessionpreplib.config import default_config
    from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
    from sessionpreplib.detectors import default_detectors
    from sessionpreplib.fader_grid import DiscreteNodeSpec, HostControlGrid, solve_discrete_host_grid
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
    from sessionpreplib.pipeline import Pipeline
    from sessionpreplib.processors import default_processors

    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    specs = [("AnchorKick.wav", -14.73, "Drums"), ("SibA.wav", -12.12, "Gtr"), ("SibB.wav", -11.88, "Gtr"), ("SibC.wav", -12.41, "Gtr")]
    trks, manifest = [], []
    for fn, db, grp in specs:
        p = tmp_path / fn
        sig = (10.0 ** (db / 20.0)) * np.sin(2.0 * np.pi * 150.0 * t)
        arr = np.column_stack((sig, sig))
        sf.write(p, arr.astype(np.float32), sr, subtype="PCM_24")
        tc = TrackContext(fn, str(p), arr, sr, 2, len(t), "24", "PCM_24", 0.25)
        tc.group = grp
        trks.append(tc)
        manifest.append(TransferEntry(fn, fn, fn[:-4], group=grp))
    cfg = default_config()
    cfg["anchor"] = "AnchorKick"
    cfg["dawproject_gain_mode"] = "clip_gain_and_fader"
    cfg["gui"] = {"groups": [{"name": "Drums", "color": "Red", "daw_link": False}, {"name": "Gtr", "color": "Blue", "daw_link": True}], "colors": []}
    sess = SessionContext(tracks=trks, output_tracks=list(trks), config=cfg, project_name="AncDP", transfer_manifest=manifest)
    Pipeline(default_detectors(), default_processors(), cfg).plan(sess)
    apply_group_gains(sess, linked_groups={"Gtr"}, headroom_db=8.0, anchor="AnchorKick", allow_disk_reload=False)
    proc = DawProjectDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    fid = sess.daw_state[proc.id]["folders"][0]["id"]
    sess.daw_state[proc.id]["assignments"] = {e.entry_id: fid for e in manifest}
    res = proc.transfer(sess, str(tmp_path / "anc.dawproject"))
    assert res and all(r.success for r in res)
    bv = sess.daw_state[proc.id]["signal_flow"]["balance_validation"]
    assert bv["dry_balance_verified"] is True and bv["max_balance_spread_db"] == pytest.approx(0.0, abs=0.05)
    assert bv["verification_boundary"] == "serialized"

    g_pre = HostControlGrid(-24.0, 24.0, step_den=10)
    g_fdr = HostControlGrid(-144.0, 6.0, step_den=10)
    nodes_20 = [
        DiscreteNodeSpec(
            node_id=f"L{i:02d}", in_cut=None, out_cut=0, mandatory_in_class=None, mandatory_out_class=0,
            reference_pre_gain_db=0.0, reference_fader_db=0.0, baseline_gain_db=0.0, raw_fader_db=0.0,
            ceiling_db=6.0,
            pre_grid=HostControlGrid(0.0, 0.0, explicit_values=(0.0,)) if i in (0, 1) else g_pre,
            fader_grid=HostControlGrid(0.0, 0.0, explicit_values=(0.0,)) if i == 0 else (HostControlGrid(0.3, 0.3, explicit_values=(0.3,)) if i == 1 else g_fdr),
            preferred_fader_max_db=0.0,
        )
        for i in range(20)
    ]
    t0 = time.perf_counter()
    res20 = solve_discrete_host_grid(
        nodes_20, [(f"L{i:02d}", "Master") for i in range(20)],
        leaves=[f"L{i:02d}" for i in range(20)],
        topological_order=[f"L{i:02d}" for i in range(20)] + ["Master"],
        continuous_potentials={0: 0.0}, max_states=100,
    )
    assert (time.perf_counter() - t0) < 0.25
    assert res20.status in ("infeasible", "unresolved")


def test_optional_cut_split_continuous_and_discrete_namespace_with_downstream_terminal() -> None:
    """Continuous and discrete optional_split_applied=True keep mandatory cut IDs consistent into downstream terminals."""
    from sessionpreplib.signal_flow import (
        HostGainLimits,
        LeafAudioInput,
        MixerSession,
        MixerTrack,
        TrimPluginInfo,
        build_signal_flow,
    )

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _peak_sig(pk_db: float, freq: float) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * np.pi * freq * t)
        s[n // 4] = 10.0 ** (pk_db / 20.0)
        return s

    s_hot = _peak_sig(0.0, 220.0)
    s_med = _peak_sig(-6.0, 330.0)

    # 1. Continuous optional split: SubA (+5 dB) vs SubB (-5 dB) with tight fader floor (-6 dB) and trim rails
    #    forcing continuous solver to split {SubA, SubB} into separate mandatory cuts before StemA/StemB -> MIX -> Master.
    t_sub = TrimPluginInfo("trim", "Trim", 0.0, -12.0, 12.0, True, False, True, 1)
    t_stem = TrimPluginInfo("trim", "Trim", 0.0, -12.0, 12.0, True, False, True, 1)
    t_mix = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 12.0, True, False, True, 1)
    lim_cont = HostGainLimits(
        fader_min_db=-6.0, fader_max_db=6.0, clip_gain_min_db=-36.0, clip_gain_max_db=36.0,
    )
    m_cont = MixerSession(
        tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="SubA"),
            MixerTrack("L2", "Audio", "Stereo", output_bus="SubB"),
            MixerTrack("SubA", "Aux", "Stereo", input_bus="SubA", output_bus="StemA", volume_db=5.0, slot_a_trim=t_sub),
            MixerTrack("SubB", "Aux", "Stereo", input_bus="SubB", output_bus="StemB", volume_db=-5.0, slot_a_trim=t_sub),
            MixerTrack("StemA", "Aux", "Stereo", input_bus="StemA", output_bus="MIX", volume_db=0.0, slot_a_trim=t_stem),
            MixerTrack("StemB", "Aux", "Stereo", input_bus="StemB", output_bus="MIX", volume_db=5.0, slot_a_trim=t_stem),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", volume_db=0.0, slot_a_trim=t_mix),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_cont = build_signal_flow(
        m_cont,
        leaf_audio={
            "L1": LeafAudioInput(np.column_stack((s_hot, s_hot)), sr, -6.0, 6.0),
            "L2": LeafAudioInput(np.column_stack((s_med, s_med)), sr, 0.0, 0.0),
        },
        leaf_metadata={
            "L1": {"has_intrinsic": True, "intrinsic_gain_db": -6.0},
            "L2": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
        },
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 2.0, "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_cont,
        fader_step_db=0.1, leaf_quant_step_db=0.01,
    )
    bv_c = g_cont.balance_validation
    assert g_cont.optional_cuts_split is True
    assert bv_c["status"] in ("verified", "converged_shifted")
    assert bv_c["dry_balance_verified"] is True and bv_c["dry_output_verified"] is True
    assert g_cont.nodes["SubA"].out_cut_id != g_cont.nodes["SubB"].out_cut_id
    assert g_cont.nodes["SubA"].cut_display_label != g_cont.nodes["SubB"].cut_display_label
    assert g_cont.nodes["MIX"].in_cut_id == g_cont.nodes["StemA"].out_cut_id == g_cont.nodes["StemB"].out_cut_id
    assert abs((g_cont.nodes["MIX"].path_delta_max_db or 0.0) - (g_cont.nodes["MIX"].path_delta_min_db or 0.0)) <= 0.10

    # 2. Discrete-only optional split: continuous succeeds on preferred cut, discrete 1.0 dB grid requires split.
    t_fix = TrimPluginInfo("trim", "Trim", 0.0, 0.0, 0.0, True, False, True, 1)
    t_fine = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True, 2)
    m_disc = MixerSession(
        tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="SubA"),
            MixerTrack("L2", "Audio", "Stereo", output_bus="SubB"),
            MixerTrack("SubA", "Aux", "Stereo", input_bus="SubA", output_bus="StemA", volume_db=0.45, slot_a_trim=t_fix),
            MixerTrack("SubB", "Aux", "Stereo", input_bus="SubB", output_bus="StemB", volume_db=0.0, slot_a_trim=t_fix),
            MixerTrack("StemA", "Aux", "Stereo", input_bus="StemA", output_bus="MIX", volume_db=0.0, slot_a_trim=t_fine),
            MixerTrack("StemB", "Aux", "Stereo", input_bus="StemB", output_bus="MIX", volume_db=0.0, slot_a_trim=t_fine),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", volume_db=0.0, slot_a_trim=t_fine),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_disc = build_signal_flow(
        m_disc,
        leaf_audio={
            "L1": LeafAudioInput(np.column_stack((s_med, s_med)), sr, 0.0, 0.0),
            "L2": LeafAudioInput(np.column_stack((s_med, s_med)), sr, 0.0, 0.0),
        },
        leaf_metadata={
            "L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
            "L2": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
        },
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 2.0, "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_cont,
        fader_step_db=1.0, leaf_quant_step_db=0.5,
    )
    bv_d = g_disc.balance_validation
    assert g_disc.optional_cuts_split is True
    assert bv_d["status"] in ("verified", "converged_shifted")
    assert bv_d["dry_balance_verified"] is True and bv_d["dry_output_verified"] is True
    assert g_disc.nodes["SubA"].out_cut_id != g_disc.nodes["SubB"].out_cut_id
    assert g_disc.nodes["MIX"].in_cut_id == g_disc.nodes["StemA"].out_cut_id == g_disc.nodes["StemB"].out_cut_id
    assert abs((g_disc.nodes["Master"].path_delta_max_db or 0.0) - (g_disc.nodes["Master"].path_delta_min_db or 0.0)) <= 0.10


def test_multi_output_optional_split_coarse_grid_and_outlier_proxy_recompute() -> None:
    """Multi-Master optional splits stay verified, coarse 1 dB grids keep legal targets, and split outliers proxy-center."""
    from sessionpreplib.signal_flow import (
        HostGainLimits,
        LeafAudioInput,
        MixerSession,
        MixerTrack,
        TrimPluginInfo,
        build_signal_flow,
    )

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _peak_stereo(pk_db: float, freq: float = 220.0) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * np.pi * freq * t)
        s[n // 4] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    # 1. Multi-Master optional split + forced outlier SubB on split class: independent Masters verify & SubB proxy-centers to 0 dB
    t_sub = TrimPluginInfo("trim", "Trim", 0.0, -12.0, 12.0, True, False, True, 1)
    lim_6 = HostGainLimits(fader_min_db=-6.0, fader_max_db=6.0, clip_gain_min_db=-36.0, clip_gain_max_db=36.0)
    m_multi = MixerSession(
        tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="SubA"),
            MixerTrack("L2", "Audio", "Stereo", output_bus="SubB"),
            MixerTrack("SubA", "Aux", "Stereo", input_bus="SubA", output_bus="Out1", volume_db=5.0, slot_a_trim=t_sub),
            MixerTrack("SubB", "Aux", "Stereo", input_bus="SubB", output_bus="Out2", volume_db=-5.0, slot_a_trim=t_sub),
            MixerTrack("Master1", "Master", "Stereo", output_bus="Out1"),
            MixerTrack("Master2", "Master", "Stereo", output_bus="Out2"),
        ),
        sample_rate=sr,
    )
    g_multi = build_signal_flow(
        m_multi,
        leaf_audio={"L1": LeafAudioInput(_peak_stereo(0.0), sr, -6.0, 6.0), "L2": LeafAudioInput(_peak_stereo(-16.0, 330.0), sr, 10.0, -10.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": -6.0}, "L2": {"has_intrinsic": True, "intrinsic_gain_db": 10.0}},
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 2.0, "target_peak": -6.0, "target_rms": -18.0},
        bus_outlier_overrides={"SubB": True},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_6,
    )
    bv_m = g_multi.balance_validation
    assert g_multi.optional_cuts_split is True
    assert abs((g_multi.nodes["Master1"].path_delta_min_db or 0.0) - (g_multi.nodes["Master2"].path_delta_min_db or 0.0)) > 10.0
    assert g_multi.nodes["SubB"].recommended_fader_db == pytest.approx(0.0, abs=0.2)
    assert bv_m["dry_balance_verified"] is True and bv_m["dry_output_verified"] is True
    assert bv_m["status"] in ("verified", "converged_shifted") and bv_m["max_balance_spread_db"] <= 0.10

    # 2. Coarse 1.0 dB grid discrete-only optional split recomputes fresh continuous potential for SubB (0 dB fader)
    t_fix = TrimPluginInfo("trim", "Trim", 0.0, 0.0, 0.0, True, False, True, 1)
    t_wide = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True, 2)
    m_coarse = MixerSession(
        tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="SubA"),
            MixerTrack("L2", "Audio", "Stereo", output_bus="SubB"),
            MixerTrack("SubA", "Aux", "Stereo", input_bus="SubA", output_bus="StemA", volume_db=0.45, slot_a_trim=t_fix),
            MixerTrack("SubB", "Aux", "Stereo", input_bus="SubB", output_bus="StemB", volume_db=-5.0, slot_a_trim=t_fix),
            MixerTrack("StemA", "Aux", "Stereo", input_bus="StemA", output_bus="MIX", volume_db=0.0, slot_a_trim=t_wide),
            MixerTrack("StemB", "Aux", "Stereo", input_bus="StemB", output_bus="MIX", volume_db=0.0, slot_a_trim=t_wide),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", volume_db=0.0, slot_a_trim=t_wide),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_coarse = build_signal_flow(
        m_coarse,
        leaf_audio={"L1": LeafAudioInput(_peak_stereo(-6.0), sr, 0.0, 0.0), "L2": LeafAudioInput(_peak_stereo(-6.0, 330.0), sr, 0.0, 0.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}, "L2": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_6,
        fader_step_db=1.0, leaf_quant_step_db=0.5,
    )
    bv_co = g_coarse.balance_validation
    assert bv_co["status"] in ("verified", "converged_shifted") and bv_co["dry_balance_verified"] is True
    assert g_coarse.optional_cuts_split is True
    assert g_coarse.nodes["SubA"].recommended_fader_db == pytest.approx(0.0, abs=0.1)
    assert g_coarse.nodes["SubB"].recommended_fader_db == pytest.approx(0.0, abs=0.1)

    # 3. fader_step_db=0.05 preserves 2-decimal precision on bus recommended_fader_db
    m_fine = MixerSession(
        tracks=(
            MixerTrack("L1", "Audio", "Stereo", output_bus="BusA"),
            MixerTrack("BusA", "Aux", "Stereo", input_bus="BusA", output_bus="Master", volume_db=0.05, slot_a_trim=t_wide),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_fine = build_signal_flow(
        m_fine,
        leaf_audio={"L1": LeafAudioInput(_peak_stereo(-6.0), sr, 0.0, 0.0)},
        leaf_metadata={"L1": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        config={"fader_headroom_mode": "custom", "fader_headroom_db": 2.0, "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_6,
        fader_step_db=0.05, leaf_quant_step_db=0.01,
    )
    assert g_fine.balance_validation["status"] in ("verified", "converged_shifted")
    assert g_fine.nodes["BusA"].path_delta_min_db == pytest.approx(
        g_fine.nodes["L1"].net_gain_delta_db + g_fine.nodes["BusA"].net_gain_delta_db, abs=0.02
    )


def test_named_anchor_coarse_pre_gain_grid_pins_nearest_tick_against_asymmetric_siblings() -> None:
    """Named anchor pins C0 to nearest legal host tick on coarse 1 dB pre-gain grids despite sibling Huber pull."""
    from sessionpreplib.signal_flow import (
        HostGainLimits,
        LeafAudioInput,
        MixerSession,
        MixerTrack,
        TrimPluginInfo,
        build_signal_flow,
    )

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _peak_stereo(pk_db: float, freq: float) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * np.pi * freq * t)
        s[n // 4] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    t_mix = TrimPluginInfo("trim", "Trim", 0.0, -24.0, 24.0, True, False, True, 2)
    tracks = [MixerTrack("AnchorKick", "Audio", "Stereo", output_bus="MIX")]
    leaf_audio = {"AnchorKick": LeafAudioInput(_peak_stereo(-8.37, 150.0), sr, 2.37, -2.37)}
    leaf_meta: dict[str, dict[str, object]] = {"AnchorKick": {"has_intrinsic": True, "intrinsic_gain_db": 2.37}}
    for i in range(6):
        nm = f"Sib{i}"
        tracks.append(MixerTrack(nm, "Audio", "Stereo", output_bus="MIX"))
        leaf_audio[nm] = LeafAudioInput(_peak_stereo(-14.0, 220.0 + 35.0 * i), sr, 8.0, -8.0)
        leaf_meta[nm] = {"has_intrinsic": True, "intrinsic_gain_db": 8.0}
    tracks.extend([
        MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=t_mix),
        MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
    ])
    mixer = MixerSession(tracks=tuple(tracks), sample_rate=sr)
    lim_logic = HostGainLimits(fader_min_db=-144.0, fader_max_db=6.0, clip_gain_min_db=-30.0, clip_gain_max_db=30.0)

    # Logic Pro 1.0 dB Region Gain + 0.1 dB fader: C0 pins to +2.4 dB (0.03 dB off +2.37), NOT pulled to +3.1 dB
    g_01 = build_signal_flow(
        mixer, leaf_audio=leaf_audio, leaf_metadata=leaf_meta,
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        named_anchor_leaf="AnchorKick",
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_logic,
        leaf_quant_step_db=1.0, fader_step_db=0.1,
    )
    assert g_01.balance_validation["dry_balance_verified"] is True
    assert g_01.cut_potentials["C0"] == pytest.approx(2.4, abs=0.05)
    assert g_01.nodes["AnchorKick"].clip_gain_db == pytest.approx(2.0, abs=1e-6)
    assert g_01.nodes["AnchorKick"].recommended_fader_db == pytest.approx(0.4, abs=0.05)

    # 1.0 dB Region Gain + 1.0 dB fader: C0 pins to +2.0 dB (0.37 dB off +2.37), NOT pulled to +4.0 dB
    g_10 = build_signal_flow(
        mixer, leaf_audio=leaf_audio, leaf_metadata=leaf_meta,
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        named_anchor_leaf="AnchorKick",
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_logic,
        leaf_quant_step_db=1.0, fader_step_db=1.0,
    )
    assert g_10.balance_validation["dry_balance_verified"] is True
    assert g_10.cut_potentials["C0"] == pytest.approx(2.0, abs=0.05)


def test_anchored_off_grid_bus_with_ride_room_excess_and_uniform_pan_silent_nodes() -> None:
    """Anchored off-grid template fader solves cleanly, and uniform-path pan-silent nodes stay None without false aborts."""
    from sessionpreplib.signal_flow import (
        HostGainLimits,
        LeafAudioInput,
        MixerInsert,
        MixerSession,
        MixerTrack,
        TrimPluginInfo,
        build_signal_flow,
    )

    sr = 48_000
    n = sr // 4
    t = np.arange(n, dtype=np.float64) / sr

    def _peak_stereo(pk_db: float, freq: float) -> np.ndarray:
        s = (10.0 ** ((pk_db - 14.0) / 20.0)) * np.sin(2.0 * np.pi * freq * t)
        s[n // 4] = 10.0 ** (pk_db / 20.0)
        return np.column_stack((s, s))

    # 1. Direct-to-MIX topology: off-grid Stem (-0.04 dB, 0.1 dB trim grid with non-zero ref trim) + AnchorKick + HotTrack ride-room shortfall
    trm1 = TrimPluginInfo("pre_gain", "Pre-Gain", -3.0, -48.0, 48.0, True, False, True, 1)
    trm = TrimPluginInfo("trackcontrol", "TrackControl", 0.0, -48.0, 48.0, True, False, True, 2)
    eq = MixerInsert(1, "EQ", True)
    lim_6 = HostGainLimits(fader_min_db=-144.0, fader_max_db=6.0, clip_gain_min_db=-48.0, clip_gain_max_db=48.0)
    m_anc = MixerSession(
        tracks=(
            MixerTrack("TrackA", "Audio", "Stereo", output_bus="Stem"),
            MixerTrack("Stem", "Aux", "Stereo", input_bus="Stem", output_bus="MIX", volume_db=-0.04, slot_a_trim=trm1, inserts=[eq]),
            MixerTrack("AnchorKick", "Audio", "Stereo", output_bus="MIX"),
            MixerTrack("HotTrack", "Audio", "Stereo", output_bus="MIX"),
            MixerTrack("MIX", "Aux", "Stereo", input_bus="MIX", output_bus="Master", slot_a_trim=trm1),
            MixerTrack("Master", "Master", "Stereo", input_bus="Master"),
        ),
        sample_rate=sr,
    )
    g_anc = build_signal_flow(
        m_anc,
        leaf_audio={
            "TrackA": LeafAudioInput(_peak_stereo(-18.0, 150.0), sr, 12.0, -12.0),
            "AnchorKick": LeafAudioInput(_peak_stereo(-8.0, 210.0), sr, 2.0, -2.0),
            "HotTrack": LeafAudioInput(_peak_stereo(-4.0, 310.0), sr, -2.0, 2.0),
        },
        leaf_metadata={
            "TrackA": {"has_intrinsic": True, "intrinsic_gain_db": 12.0},
            "AnchorKick": {"has_intrinsic": True, "intrinsic_gain_db": 2.0},
            "HotTrack": {"has_intrinsic": True, "intrinsic_gain_db": -2.0},
        },
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        named_anchor_leaf="AnchorKick",
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_6,
        fader_step_db=0.1, leaf_quant_step_db=0.1,
    )
    bv_anc = g_anc.balance_validation
    assert bv_anc["status"] in ("verified", "converged_shifted")
    assert bv_anc["dry_balance_verified"] is True
    assert bv_anc["max_balance_spread_db"] <= 0.10 + 1e-6
    assert g_anc.nodes["HotTrack"].ride_room_shortfall_db == pytest.approx(1.6, abs=0.05)

    # 2. Uniform-path pan-silent controlled leaf, staged bus, trim-only terminal, and un-parked -144 dB bus
    right_hot = np.column_stack((np.zeros(n, dtype=np.float64), _peak_stereo(-1.5, 280.0)[:, 0]))
    tracks_p: list[MixerTrack] = [
        MixerTrack("RLead", "Audio", "Stereo", output_bus="Analog 3-4", stereo_balance=-100.0),
        MixerTrack("BalStageSrc", "Audio", "Stereo", output_bus="BalStageBus"),
        MixerTrack("BalStageBus", "Aux", "Stereo", input_bus="BalStageBus", output_bus="Master", stereo_balance=-100.0, slot_a_trim=trm, inserts=[eq]),
        MixerTrack("BalTermSrc", "Audio", "Stereo", output_bus="BalTermMix"),
        MixerTrack("BalTermMix", "Aux", "Stereo", input_bus="BalTermMix", output_bus="Out 5-6", volume_db=5.0, stereo_balance=-100.0, slot_a_trim=trm),
        MixerTrack("ParkedSrc", "Audio", "Stereo", output_bus="ParkedBus"),
        MixerTrack("ParkedBus", "Aux", "Stereo", input_bus="ParkedBus", output_bus="Out 7-8", volume_db=-144.0),
    ]
    audio_p: dict[str, LeafAudioInput] = {
        "RLead": LeafAudioInput(right_hot, sr, -4.5, 4.5),
        "BalStageSrc": LeafAudioInput(right_hot, sr, -4.5, 4.5),
        "BalTermSrc": LeafAudioInput(right_hot, sr, -4.5, 4.5),
        "ParkedSrc": LeafAudioInput(_peak_stereo(-12.0, 260.0), sr, 6.0, -6.0),
    }
    meta_p: dict[str, dict[str, object]] = {
        "RLead": {"has_intrinsic": True, "intrinsic_gain_db": -4.5},
        "BalStageSrc": {"has_intrinsic": True, "intrinsic_gain_db": -4.5},
        "BalTermSrc": {"has_intrinsic": True, "intrinsic_gain_db": -4.5},
        "ParkedSrc": {"has_intrinsic": True, "intrinsic_gain_db": 6.0},
    }
    for i in range(4):
        vn = f"Vox{i}"
        tracks_p.append(MixerTrack(vn, "Audio", "Stereo", output_bus="Master"))
        audio_p[vn] = LeafAudioInput(_peak_stereo(-16.0, 320.0 + 30.0 * i), sr, 10.0, -10.0)
        meta_p[vn] = {"has_intrinsic": True, "intrinsic_gain_db": 10.0}
    tracks_p.append(MixerTrack("Master", "Master", "Stereo", input_bus="Master"))
    g_p = build_signal_flow(
        MixerSession(tracks=tuple(tracks_p), sample_rate=sr),
        leaf_audio=audio_p, leaf_metadata=meta_p,
        bus_fader_overrides={"parkedbus": 0.0},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_6,
    )
    assert g_p.balance_validation["dry_output_verified"] is True
    assert g_p.balance_validation["converged"] is True
    for ps_nm in ("RLead", "BalStageBus", "BalTermMix"):
        assert g_p.nodes[ps_nm].post_fader_peak_db is None
        assert g_p.nodes[ps_nm].post_fader_true_peak_db is None
    assert g_p.nodes["BalTermMix"].pre_fader_peak_db == pytest.approx(-6.0, abs=0.25)
    assert g_p.nodes["ParkedBus"].post_fader_peak_db is not None

    # 3. Single pan-silent direct-out leaf alone still verifies dry output as silent
    g_solo = build_signal_flow(
        MixerSession(tracks=(MixerTrack("RLead", "Audio", "Stereo", output_bus="Analog 3-4", stereo_balance=-100.0),), sample_rate=sr),
        leaf_audio={"RLead": LeafAudioInput(right_hot, sr, -4.5, 4.5)},
        leaf_metadata={"RLead": {"has_intrinsic": True, "intrinsic_gain_db": -4.5}},
        config={"fader_headroom_mode": "auto_balanced", "target_peak": -6.0, "target_rms": -18.0},
        attenuate_only=True, allow_leaf_convergence=True, host_limits=lim_6,
    )
    assert g_solo.nodes["RLead"].post_fader_peak_db is None
    assert g_solo.balance_validation["dry_output_verified"] is True
    assert g_solo.balance_validation["converged"] is True
