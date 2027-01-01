"""Unit tests for REAPER template audit and offline Signal Flow DAG reconstruction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processors.reaper_audit import audit_reaper_template
from sessionpreplib.daw_processors.reaper_rpp import parse_rpp
from sessionpreplib.daw_processors.reaper_signal_flow import (
    ReaperStageOptions,
    rpp_to_mixer_session,
    run_reaper_signal_flow,
)
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext
from sessionpreplib.signal_flow import GAIN_MODE_CLIP_AND_FADER, TrackStagingPlan

_MIX_TEMPLATE_RPP = """<REAPER_PROJECT 0.1 "7.15" 1700000000
  SAMPLERATE 44100 0 0
  PANLAW 0.70794578438414
  <TRACK {F-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    GROUP_FLAGS 0 1 0 0 0 0 0 0
    TRACKID {F-KIK}
    MAINSEND 0 0
  >
  <TRACK {T-KIK-IN}
    NAME "Kick_In"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {T-KIK-IN}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
  <TRACK {T-KIK-OUT}
    NAME "Kick_Out"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    TRACKID {T-KIK-OUT}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
  <TRACK {B-CKIK}
    NAME "cKIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CKIK}
    MAINSEND 1 0
    <FXCHAIN
      BYPASS 0 0 0
      <VST "VST3: ReaComp (Cockos)" reacomp.vst3 0 "" 1
        QUFB
      >
    >
  >
  <TRACK {VCA-KIK}
    NAME "KIK-VCA"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 1 0 0 0 0 0 0 0
    TRACKID {VCA-KIK}
    MAINSEND 0 0
  >
>
"""


def test_audit_reaper_template_blank_missing_and_warnings(tmp_path: Path) -> None:
    blank = audit_reaper_template("", is_blank_project=True, track_sample_rates=(48000,))
    assert blank.is_valid is True
    assert blank.is_blank_project is True
    assert blank.warnings == ()

    missing = audit_reaper_template(str(tmp_path / "missing.rpp"))
    assert missing.is_valid is False
    assert missing.errors

    wrong_ext = tmp_path / "not_reaper.txt"
    wrong_ext.write_text("hi", encoding="utf-8")
    assert audit_reaper_template(str(wrong_ext)).is_valid is False

    rpp_file = tmp_path / "mix_44k.rpp"
    rpp_file.write_text(_MIX_TEMPLATE_RPP, encoding="utf-8")
    audit = audit_reaper_template(
        str(rpp_file),
        configured_pan_law_db=0.0,
        track_sample_rates=(48000,),
        trim_plugin="trackcontrol",
        apply_trim_gain=True,
    )
    assert audit.is_valid is True
    assert audit.template_samplerate == 44100
    assert audit.template_pan_law_db == pytest.approx(-3.0, abs=0.05)
    assert audit.folder_count == 1
    assert len(audit.warnings) == 1  # sample rate only (PANLAW auto-read + TrackControl synthesized donor-free)
    assert not any("PANLAW" in w for w in audit.warnings)


def test_rpp_to_mixer_session_extracts_isbus_auxrecv_vca_and_solves_signal_flow(tmp_path: Path) -> None:
    root = parse_rpp(_MIX_TEMPLATE_RPP)
    mmap = rpp_to_mixer_session(root, preferred_trim_plugin="jsfx_volume", apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}

    assert by_name["KIK"].track_type == "RoutingFolder"
    assert by_name["KIK"].output_bus == by_name["cKIK"].input_bus  # MAINSEND 0 + post-fader AUXRECV -> main out
    assert by_name["cKIK"].track_type == "Aux"
    assert by_name["Kick_In"].output_bus == by_name["KIK"].input_bus
    assert mmap.vca_notes_by_name.get("KIK") == "KIK-VCA"
    assert mmap.mixer.donor_trim_by_format is not None
    assert mmap.mixer.donor_trim_by_format["Stereo"].plugin_id == "jsfx_volume"

    # Write two hot sine waves (-4 dBFS peak each -> sum > -6 dBFS on KIK/cKIK)
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    sig = (0.63 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    f1 = tmp_path / "Kick_In.wav"
    f2 = tmp_path / "Kick_Out.wav"
    sf.write(str(f1), sig, sr)
    sf.write(str(f2), sig, sr)

    tc1 = TrackContext("Kick_In.wav", str(f1), None, sr, 1, len(sig), "24-bit", "PCM_24", 0.5)
    tc2 = TrackContext("Kick_Out.wav", str(f2), None, sr, 1, len(sig), "24-bit", "PCM_24", 0.5)
    tc1.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 0.0, "Peak", "peak")
    tc2.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 0.0, "Peak", "peak")
    session = SessionContext(
        tracks=[tc1, tc2],
        output_tracks=[tc1, tc2],
        config={"target_peak": -6.0, "target_rms": -18.0},
    )
    leaf_entries = {
        "kick_in": (str(f1), TrackStagingPlan(str(f1), clip_gain_db=0.0, fader_db=0.0)),
        "kick_out": (str(f2), TrackStagingPlan(str(f2), clip_gain_db=0.0, fader_db=0.0)),
    }
    leaf_gains = {
        "kick_in": (0.0, 0.0, 0.0, 0.0),
        "kick_out": (0.0, 0.0, 0.0, 0.0),
    }
    graph = run_reaper_signal_flow(
        mmap, session, leaf_entries, leaf_gains,
        ReaperStageOptions(gain_mode=GAIN_MODE_CLIP_AND_FADER, fader_ceiling_db=12.0),
    )
    assert "KIK" in graph.nodes and "cKIK" in graph.nodes
    # Two identical -4.01 dBFS mono sine waves summed at -3 dB pan law -> +2.01 dBFS peak, -1.00 dBFS RMS
    # Peak-Capped RMS target = min(-18.0 - (-1.0), -6.0 - 2.01) = -17.0 dB
    kik = graph.nodes["KIK"]
    assert kik.staged is True
    assert kik.pre_insert_peak_db == pytest.approx(2.01, abs=0.15)
    assert kik.recommended_trim_db == pytest.approx(-17.0, abs=0.15)
    assert kik.slot_a_trim_plugin == "JS: Volume Adjustment"
    assert graph.balance_validation.get("status") in ("verified", "converged_shifted")


@pytest.mark.parametrize("pan_law_amp", [1.0, 0.70794578438414])
def test_reaper_stereo_multihop_unity_passthrough_and_channel_isolation(tmp_path: Path, pan_law_amp: float) -> None:
    rpp_text = f"""<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  PANLAW {pan_law_amp}
  <TRACK {{F-STEM}}
    NAME "STEM_FOLDER"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {{F-STEM}}
    MAINSEND 0 0
  >
  <TRACK {{T-SYNTH}}
    NAME "Stereo_Synth"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    NCHAN 2
    TRACKID {{T-SYNTH}}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
  <TRACK {{B-MIX}}
    NAME "MixBus"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {{B-MIX}}
    MAINSEND 1 0
  >
>
"""
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    # Left channel = -6.02 dBFS sine, Right channel = digital silence (tests stereo unity & isolation)
    stereo = np.column_stack([0.5 * np.sin(2.0 * np.pi * 440.0 * t), np.zeros_like(t)]).astype(np.float32)
    wav = tmp_path / "Stereo_Synth.wav"
    sf.write(str(wav), stereo, sr)
    tc = TrackContext("Stereo_Synth.wav", str(wav), None, sr, 2, len(t), "24-bit", "PCM_24", 0.5)
    session = SessionContext(tracks=[tc], output_tracks=[tc], config={"target_peak": -6.0, "target_rms": -18.0})

    mmap = rpp_to_mixer_session(parse_rpp(rpp_text))
    by_name = {trk.name: trk for trk in mmap.mixer.tracks}
    assert by_name["Stereo_Synth"].pan_left is None and by_name["Stereo_Synth"].pan_right is None
    assert by_name["STEM_FOLDER"].pan_left is None and by_name["MixBus"].pan_left is None

    graph = run_reaper_signal_flow(
        mmap, session,
        {"stereo_synth": (str(wav), TrackStagingPlan(str(wav), clip_gain_db=0.0, fader_db=0.0))},
        {"stereo_synth": (0.0, 0.0, 0.0, 0.0)},
        ReaperStageOptions(stage_bus_faders=False),
    )
    # Zero phantom +6.02 dB / +3.02 dB boost across 2 stereo bus hops
    assert graph.nodes["STEM_FOLDER"].pre_insert_peak_db == pytest.approx(-6.02, abs=0.05)
    assert graph.nodes["MixBus"].pre_insert_peak_db == pytest.approx(-6.02, abs=0.05)
    assert graph.nodes["Master"].pre_insert_peak_db == pytest.approx(-6.02, abs=0.05)


def test_reaper_auxrecv_ignores_midi_sidechain_and_applies_nonunity_send_and_vca(tmp_path: Path) -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  PANLAW 1.0
  <TRACK {F-BASS}
    NAME "BASS"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    GROUP_FLAGS 0 1 0 0 0 0 0 0
    TRACKID {F-BASS}
    MAINSEND 0 0
  >
  <TRACK {T-BASS}
    NAME "Bass_DI"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    NCHAN 2
    TRACKID {T-BASS}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
  <TRACK {T-SC}
    NAME "Sidechain_Comp"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 2 -1:U 0 -1 ''
    AUXRECV 0 0 1 0 0 0 0 -1 0 -1:U 0 -1 ''
    TRACKID {T-SC}
    MAINSEND 1 0
  >
  <TRACK {B-SUB}
    NAME "SubBus"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 0.50118723362727 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-SUB}
    MAINSEND 1 0
  >
  <TRACK {VCA-1}
    NAME "BASS-VCA"
    VOLPAN 0.50118723362727 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 1 0 0 0 0 0 0 0
    TRACKID {VCA-1}
    MAINSEND 0 0
  >
>
"""
    mmap = rpp_to_mixer_session(parse_rpp(rpp_text))
    by_name = {trk.name: trk for trk in mmap.mixer.tracks}
    # Sidechain (dst_ch=2) and MIDI-only (src_ch=-1) AUXRECV must NOT make Sidechain_Comp an Aux or hijack BASS output
    assert by_name["Sidechain_Comp"].track_type == "Audio"
    assert by_name["BASS"].output_bus == by_name["SubBus"].input_bus
    # VCA lead (-6.0 dB) + non-unity post-fader main send (-6.0 dB) = -12.0 dB cumulative post-fader offset
    assert by_name["BASS"].vca_offset_db == pytest.approx(-12.0, abs=0.05)


def test_reaper_apply_trim_gain_false_disables_existing_slot1_trim_in_solver() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  <TRACK {B-BUS}
    NAME "MixBus"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {B-BUS}
    MAINSEND 1 0
    <FXCHAIN
      BYPASS 0 0 0
      <JS utility/volume "JS: Volume Adjustment"
        0.000000 150.000000 - -
      >
    >
  >
>
"""
    mmap_off = rpp_to_mixer_session(parse_rpp(rpp_text), apply_trim_gain=False)
    bus = next(t for t in mmap_off.mixer.tracks if t.name == "MixBus")
    assert bus.slot_a_trim is None
    assert mmap_off.mixer.donor_trim_by_format is None


def test_reaper_mainsend0_skips_parked_inf_send_and_ignores_offline_slot1_trim() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  <TRACK {F-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-KIK}
    MAINSEND 0 0
    <FXCHAIN
      BYPASS 0 1 0
      <JS utility/volume "JS: Volume Adjustment"
        0.000000 150.000000 - -
      >
    >
  >
  <TRACK {T-KIK}
    NAME "Kick_In"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    TRACKID {T-KIK}
    MAINSEND 1 0
  >
  <TRACK {B-PAR}
    NAME "ParComp"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 0 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-PAR}
    MAINSEND 1 0
  >
  <TRACK {B-DRUM}
    NAME "DrumBus"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 0.70794578438414 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-DRUM}
    MAINSEND 1 0
  >
>
"""
    mmap = rpp_to_mixer_session(parse_rpp(rpp_text), apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    # Offline Slot 1 Trim (BYPASS 0 1 0) is recognized as an inactive supported trim so export brings it online (Q1)
    assert by_name["KIK"].slot_a_trim is not None
    assert by_name["KIK"].slot_a_trim.is_active is False and by_name["KIK"].slot_a_trim.is_bypassed is False
    assert by_name["KIK"].slot_a_inspection is not None and by_name["KIK"].slot_a_inspection.status == "supported_trim"
    # Parked -inf send to ParComp must be skipped in favor of active -3.0 dB send to DrumBus
    assert by_name["KIK"].output_bus == by_name["DrumBus"].input_bus
    assert by_name["KIK"].vca_offset_db == pytest.approx(-3.0, abs=0.05)


def test_reaper_mainsend0_prefers_live_main_bus_over_parked_parallel_aux_and_parses_r7_vca_flags() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  <TRACK {F-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 8
    TRACKID {F-KIK}
    MAINSEND 0 0
  >
  <TRACK {B-PAR}
    NAME "RYT-PA"
    VOLPAN 0 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-PAR}
    MAINSEND 0 0
  >
  <TRACK {B-ALLDRM}
    NAME "ALLDRM"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-ALLDRM}
    MAINSEND 1 0
  >
  <TRACK {VCA-DRM}
    NAME "DRM-VCA"
    VOLPAN 0.50118723362727 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 8 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 8 0
    TRACKID {VCA-DRM}
    MAINSEND 1 0
  >
>
"""
    mmap = rpp_to_mixer_session(parse_rpp(rpp_text))
    by_name = {t.name: t for t in mmap.mixer.tracks}
    # Even though RYT-PA appears earlier at unity send, its track fader is parked at -inf -> ALLDRM wins!
    assert by_name["KIK"].output_bus == by_name["ALLDRM"].input_bus
    # REAPER 7 22-field GROUP_FLAGS (tokens 21 & 22) must link DRM-VCA and propagate its -6.0 dB offset
    assert mmap.vca_notes_by_name.get("KIK") == "DRM-VCA"
    assert by_name["KIK"].vca_offset_db == pytest.approx(-6.0, abs=0.05)


def test_reaper_compensated_pan_law_and_per_track_volpan_override_in_signal_flow(tmp_path: Path) -> None:
    """Verify REAPER PANLAW > 1.0 (gain compensation) and per-track VOLPAN token-3 overrides."""
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float32) / sr
    # -12.04 dBFS peak mono sine wave
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_c = tmp_path / "Center_Mono.wav"
    wav_l = tmp_path / "HardLeft_Mono.wav"
    wav_ov = tmp_path / "Override_Mono.wav"
    for p in (wav_c, wav_l, wav_ov):
        sf.write(str(p), sig, sr)

    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  PANLAW 1.4125375446
  <TRACK {F-C}
    NAME "Bus_Center"
    VOLPAN 1 0 1 -1 1
    ISBUS 1 1
    TRACKID {F-C}
    MAINSEND 1 0
  >
  <TRACK {T-C}
    NAME "Center_Mono"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    NCHAN 1
    TRACKID {T-C}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
  <TRACK {F-L}
    NAME "Bus_HardLeft"
    VOLPAN 1 0 1 -1 1
    ISBUS 1 1
    TRACKID {F-L}
    MAINSEND 1 0
  >
  <TRACK {T-L}
    NAME "HardLeft_Mono"
    VOLPAN 1 -1 -1 -1 1
    ISBUS 2 -1
    NCHAN 1
    TRACKID {T-L}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
  <TRACK {F-OV}
    NAME "Bus_Override"
    VOLPAN 1 0 1 -1 1
    ISBUS 1 1
    TRACKID {F-OV}
    MAINSEND 1 0
  >
  <TRACK {T-OV}
    NAME "Override_Mono"
    VOLPAN 1 0 0.7079457844 -1 1
    ISBUS 2 -1
    NCHAN 1
    TRACKID {T-OV}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
>
"""
    rpp_file = tmp_path / "comp_pan.rpp"
    rpp_file.write_text(rpp_text, encoding="utf-8")
    audit = audit_reaper_template(str(rpp_file), configured_pan_law_db=0.0, track_sample_rates=(48000,))
    assert audit.is_valid is True
    assert audit.template_pan_law is not None
    assert audit.template_pan_law.depth_db == pytest.approx(-3.0, abs=0.05)
    assert audit.template_pan_law.compensated is True
    assert not any("PANLAW" in w for w in audit.warnings)

    mmap = rpp_to_mixer_session(parse_rpp(rpp_text))
    tcs = [
        TrackContext(p.name, str(p), None, sr, 1, len(sig), "24-bit", "PCM_24", 0.25)
        for p in (wav_c, wav_l, wav_ov)
    ]
    session = SessionContext(tracks=tcs, output_tracks=tcs, config={"target_peak": -6.0, "target_rms": -18.0})
    entries = {
        "center_mono": (str(wav_c), TrackStagingPlan(str(wav_c), clip_gain_db=0.0, fader_db=0.0)),
        "hardleft_mono": (str(wav_l), TrackStagingPlan(str(wav_l), clip_gain_db=0.0, fader_db=0.0)),
        "override_mono": (str(wav_ov), TrackStagingPlan(str(wav_ov), clip_gain_db=0.0, fader_db=0.0)),
    }
    gains = {k: (0.0, 0.0, 0.0, 0.0) for k in entries}
    graph = run_reaper_signal_flow(mmap, session, entries, gains, ReaperStageOptions(stage_bus_faders=False))
    assert graph.pan_law_db == pytest.approx(-3.0, abs=0.05)
    assert graph.pan_law_compensated is True
    assert graph.to_dict()["pan_law_compensated"] is True

    # Project PANLAW 1.4125 (-3 dB compensated): center = 0.0 dB (-12.04 dBFS), hard L = +3.0 dB (-9.04 dBFS)
    assert graph.nodes["Bus_Center"].pre_insert_peak_db == pytest.approx(-12.04, abs=0.08)
    assert graph.nodes["Bus_HardLeft"].pre_insert_peak_db == pytest.approx(-9.04, abs=0.08)
    # Per-track VOLPAN token-3 override 0.7079 (-3 dB uncompensated): center = -3.0 dB (-15.04 dBFS)
    assert graph.nodes["Bus_Override"].pre_insert_peak_db == pytest.approx(-15.04, abs=0.08)


def test_reaper_track_zero_db_override_disables_project_compensated_boost(tmp_path: Path) -> None:
    """Hard-panned mono track overriding compensated project PANLAW to 0 dB stays at unity."""
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float32) / sr
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav = tmp_path / "ZeroOv.wav"
    sf.write(str(wav), sig, sr)
    rpp_text = (
        '<REAPER_PROJECT 0.1 "7.15" 0\n  SAMPLERATE 48000 0 0\n  PANLAW 1.4125375446\n'
        '  <TRACK {F}\n    NAME "Bus"\n    VOLPAN 1 0 1 -1 1\n    ISBUS 1 1\n    TRACKID {F}\n    MAINSEND 1 0\n  >\n'
        '  <TRACK {T}\n    NAME "ZeroOv"\n    VOLPAN 1 -1 1 -1 1\n    ISBUS 2 -1\n    NCHAN 1\n'
        '    TRACKID {T}\n    MAINSEND 1 0\n    <ITEM\n      POSITION 0\n      LENGTH 1\n      VOLPAN 1 0 1 -1\n    >\n'
        "  >\n>\n"
    )
    mmap = rpp_to_mixer_session(parse_rpp(rpp_text))
    tc = TrackContext(wav.name, str(wav), None, sr, 1, len(sig), "24-bit", "PCM_24", 0.25)
    session = SessionContext(tracks=[tc], output_tracks=[tc], config={"target_peak": -6.0, "target_rms": -18.0})
    graph = run_reaper_signal_flow(
        mmap, session,
        {"zeroov": (str(wav), TrackStagingPlan(str(wav), clip_gain_db=0.0, fader_db=0.0))},
        {"zeroov": (0.0, 0.0, 0.0, 0.0)},
        ReaperStageOptions(stage_bus_faders=False),
    )
    # Hard-left at 0.0 dB track override -> -12.04 dBFS (not -9.04 dBFS from project +3 dB boost)
    assert graph.nodes["Bus"].pre_insert_peak_db == pytest.approx(-12.04, abs=0.08)


def test_reaper_signal_flow_parses_trimmed_22_token_high_groups_cascade_mute_and_cycles() -> None:
    """Verify 22-token trimmed GROUP_FLAGS, GROUP_FLAGS_HIGH (32..63), 3-tier cascade, mute clamp, and cycle safety."""
    db_m1 = 10.0 ** (-1.0 / 20.0)
    db_m2 = 10.0 ** (-2.0 / 20.0)
    db_m3 = 10.0 ** (-3.0 / 20.0)
    db_p3 = 10.0 ** (3.0 / 20.0)
    rpp_text = f"""<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  PANLAW 1.0
  <TRACK {{V-MASTER}}
    NAME "Master Control"
    VOLPAN {db_m1} 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 128 0 128 0 0 0 0 0 0 0 0 0 0 0 0 0 128
    TRACKID {{V-MASTER}}
    MAINSEND 1 0
  >
  <TRACK {{V-DRM}}
    NAME "Drums Master"
    VOLPAN {db_m2} 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 8 128 8 128 0 0 0 0 0 0 0 0 0 0 0 0 8 128
    TRACKID {{V-DRM}}
    MAINSEND 1 0
  >
  <TRACK {{V-KIK}}
    NAME "Kick Level"
    VOLPAN {db_m3} 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 8 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 8
    GROUP_FLAGS_HIGH 0 0 0 0 8 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 8 0
    TRACKID {{V-KIK}}
    MAINSEND 1 0
  >
  <TRACK {{T-KIK}}
    NAME "Kick_In"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS_HIGH 0 0 0 0 0 8 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 8
    TRACKID {{T-KIK}}
    MAINSEND 1 0
  >
  <TRACK {{V-MUTE}}
    NAME "Muted Ancestor"
    VOLPAN 1 0 -1 -1 1
    MUTESOLO 1 0 0
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {{V-MUTE}}
    MAINSEND 1 0
  >
  <TRACK {{V-CHILD}}
    NAME "Child VCA"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 2 1 2 1 0 0 0 0 0 0 0 0 0 0 0 0 2 1
    TRACKID {{V-CHILD}}
    MAINSEND 1 0
  >
  <TRACK {{T-MUTED}}
    NAME "Muted_Leaf"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 2 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 2
    TRACKID {{T-MUTED}}
    MAINSEND 0 0
  >
  <TRACK {{B-HOT}}
    NAME "HotBus"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 6 0 {db_p3} 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {{B-HOT}}
    MAINSEND 1 0
  >
  <TRACK {{V-CYC-A}}
    NAME "Cycle A"
    VOLPAN {db_m1} 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 16 32 0 0 0 0 0 0 0 0 0 0 0 0 0 0 16 32
    TRACKID {{V-CYC-A}}
    MAINSEND 1 0
  >
  <TRACK {{V-CYC-B}}
    NAME "Cycle B"
    VOLPAN {db_m2} 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 32 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 32 16
    TRACKID {{V-CYC-B}}
    MAINSEND 1 0
  >
  <TRACK {{T-CYC}}
    NAME "Cycle_Leaf"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 16
    TRACKID {{T-CYC}}
    MAINSEND 1 0
  >
>
"""
    mmap = rpp_to_mixer_session(parse_rpp(rpp_text))
    by_name = {t.name: t for t in mmap.mixer.tracks}

    # 3-tier cascade (group 35 in GROUP_FLAGS_HIGH -> group 3 -> trimmed 22-token group 7) = -6.0 dB
    assert by_name["Kick_In"].vca_offset_db == pytest.approx(-6.0, abs=0.05)
    assert mmap.vca_notes_by_name["Kick_In"] == "Kick Level, Drums Master, Master Control"

    # Muted ancestor VCA stays clamped at -150.0 dB even with a +3.0 dB main send to HotBus
    assert by_name["Muted_Leaf"].vca_offset_db == pytest.approx(-150.0, abs=0.05)
    assert "Muted Ancestor" in mmap.vca_notes_by_name["Muted_Leaf"]

    # Mutual VCA cycle terminates safely and sums each cycle member once (-1.0 + -2.0 = -3.0 dB)
    assert by_name["Cycle_Leaf"].vca_offset_db == pytest.approx(-3.0, abs=0.05)
