"""End-to-end tests for ReaperDawProcessor (Template Mode, Blank Project Mode, Media/, Strip Silence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processors import create_runtime_daw_processors, default_daw_processors
from sessionpreplib.daw_processors.reaper import BLANK_REAPER_INSTANCE_ID, ReaperDawProcessor
from sessionpreplib.daw_processors.reaper_rpp import (
    REAPER_GF_MUTE_FOLLOW,
    REAPER_GF_MUTE_LEAD,
    REAPER_GF_SOLO_FOLLOW,
    REAPER_GF_SOLO_LEAD,
    REAPER_GF_VCA_FOLLOW,
    REAPER_GF_VCA_LEAD,
    extract_folder_tree,
    is_pure_vca_control_track,
    parse_rpp,
    read_project_group_names,
    read_track_lead_fields_for_group,
    read_track_vca_masks,
    reaper_amp_to_db,
    set_track_group_field_bits,
    track_name,
    track_volpan,
)
from sessionpreplib.daw_processors.reaper_signal_flow import rpp_to_mixer_session
from sessionpreplib.daw_processors.reaper_trim import inspect_reaper_slot1_trim
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry

_TEMPLATE_RPP = """<REAPER_PROJECT 0.1 "7.15" 1700000000
  SAMPLERATE 48000 0 0
  PANLAW 1.0
  <TRACK {F-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-KIK}
    MAINSEND 0 0
  >
  <TRACK {P-KIK}
    NAME "KIK_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    TRACKID {P-KIK}
    MAINSEND 1 0
  >
  <TRACK {F-EMPTY}
    NAME "EMPTY_VOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-EMPTY}
    MAINSEND 0 0
  >
  <TRACK {P-EMPTY}
    NAME "VOX_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    TRACKID {P-EMPTY}
    MAINSEND 1 0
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
  <TRACK {B-CVOX}
    NAME "cVOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 2 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CVOX}
    MAINSEND 1 0
  >
>
"""


def _write_test_wav(path: Path, sr: int = 48000, *, amp: float = 0.5, with_silence_gap: bool = False) -> int:
    if with_silence_gap:
        burst = (amp * np.sin(2.0 * np.pi * 220.0 * np.arange(sr // 2) / sr)).astype(np.float32)
        gap = np.zeros(sr * 2, dtype=np.float32)
        data = np.concatenate([burst, gap, burst])
    else:
        t = np.arange(sr // 2, dtype=np.float32) / sr
        data = (amp * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)
    sf.write(str(path), data, sr)
    return len(data)


def _make_session(tmp_path: Path, *, with_silence: bool = False) -> SessionContext:
    sr = 48000
    f_kik = tmp_path / "Kick_In.wav"
    f_snr_orig = tmp_path / "Snare_Top.wav"
    f_snr_rep = tmp_path / "Snare_Top_repaired.wav"
    n1 = _write_test_wav(f_kik, sr, amp=0.5, with_silence_gap=with_silence)
    n2 = _write_test_wav(f_snr_orig, sr, amp=0.4)
    _write_test_wav(f_snr_rep, sr, amp=0.4)

    tc1 = TrackContext("Kick_In.wav", str(f_kik), None, sr, 1, n1, "24-bit", "PCM_24", n1 / sr, group="KIK")
    tc1.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 4.2, "Peak", "peak")

    tc2 = TrackContext(
        "Snare_Top.wav", str(f_snr_orig), None, sr, 1, n2, "24-bit", "PCM_24", n2 / sr, group="SNR",
        processed_filepath=str(f_snr_rep), applied_processors=["dc_remove"],
    )
    tc2.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", -3.0, "RMS", "rms")

    manifest = [
        TransferEntry("Kick_In.wav", "Kick_In.wav", "Kick_In", group="KIK"),
        TransferEntry("Snare_Top.wav", "Snare_Top.wav", "Snare_Top", group="SNR"),
    ]
    return SessionContext(
        tracks=[tc1, tc2],
        output_tracks=[tc1, tc2],
        transfer_manifest=manifest,
        prepare_state="ready",
        project_name="Carousel_Mix_v1",
        config={
            "target_peak": -6.0,
            "target_rms": -18.0,
            "reaper_strip_scope": "all_tracks" if with_silence else "off",
            "reaper_strip_threshold_db": -55.0,
            "reaper_strip_min_duration_ms": 1000,
            "reaper_strip_micro_fade_ms": 5.0,
            "gui": {
                "groups": [
                    {"name": "KIK", "color": "Red"},
                    {"name": "SNR", "color": "Amber"},
                    {"name": "VOX", "color": "Pink"},
                ],
                "colors": [
                    {"name": "Red", "argb": "#FFE06C75"},
                    {"name": "Amber", "argb": "#FFE5C07B"},
                ],
            },
        },
    )


def test_reaper_processor_factory_and_blank_project_instance() -> None:
    defaults = [dp.id for dp in default_daw_processors()]
    assert "reaper" in defaults

    procs = create_runtime_daw_processors({
        "reaper_enabled": True,
        "reaper_enable_blank_project": True,
        "reaper_templates": [{"name": "Rock Mix", "template_path": "D:/rock.rpp", "fader_ceiling_db": 12.0}],
    })
    reapers = [p for p in procs if isinstance(p, ReaperDawProcessor)]
    assert [p.id for p in reapers] == ["reaper_0", BLANK_REAPER_INSTANCE_ID]
    assert reapers[0].is_blank_project is False
    assert reapers[1].is_blank_project is True


def test_reaper_blank_project_mode_creates_auto_folders_media_and_item_gain(tmp_path: Path) -> None:
    session = _make_session(tmp_path, with_silence=True)
    proc = ReaperDawProcessor(instance_id=BLANK_REAPER_INSTANCE_ID, is_blank_project=True)
    proc.configure({"reaper_enabled": True, "reaper_project_dir": str(tmp_path / "out")})

    ok, msg = proc.check_connectivity()
    assert ok is True and "Blank" in msg

    proc.fetch(session)
    folders = session.daw_state[proc.id]["folders"]
    assert [f["name"] for f in folders] == ["KIK", "SNR", "VOX"]
    by_name = {f["name"]: f["id"] for f in folders}
    session.daw_state[proc.id]["assignments"] = {
        "Kick_In.wav": by_name["KIK"],
        "Snare_Top.wav": by_name["SNR"],
    }

    # Offline Signal Flow preview works with zero template
    preview = proc.preview_signal_flow(session)
    assert preview is not None
    assert "KIK" in preview.nodes and "Master" in preview.nodes

    out_rpp = tmp_path / "out" / "Carousel_Mix_v1" / "Carousel_Mix_v1.rpp"
    results = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and r.success for r in results)
    assert out_rpp.is_file()

    # Media/ folder holds copied audio including automatically routed repaired WAV
    media_dir = out_rpp.parent / "Media"
    assert (media_dir / "Kick_In.wav").is_file()
    assert (media_dir / "Snare_Top_repaired.wav").is_file()

    root = parse_rpp(out_rpp.read_text(encoding="utf-8"))
    tree = extract_folder_tree(root.find_chunks("TRACK"))
    # Empty VOX group must be omitted from Blank Project .rpp
    assert [track_name(nd.chunk) for nd in tree] == ["KIK", "SNR"]

    kick_trk = tree[0].children[0].chunk
    assert track_name(kick_trk) == "Kick_In"
    assert kick_trk.find_line("PEAKCOL") is not None
    fader_db, _ = track_volpan(kick_trk)
    assert fader_db == pytest.approx(preview.nodes["Kick_In"].recommended_fader_db, abs=0.1)

    # Strip Silence split Kick_In into 2 non-destructive <ITEM> subclips with Item Gain +4.2 dB
    items = kick_trk.find_chunks("ITEM")
    assert len(items) == 2
    vol_tok = items[0].find_line("VOLPAN")
    assert vol_tok is not None
    assert reaper_amp_to_db(float(vol_tok.tokens[1])) == pytest.approx(4.2, abs=0.1)
    assert float(items[1].find_line("SOFFS").tokens[1]) > 2.0  # type: ignore[union-attr]
    src_line = items[0].find_chunk("SOURCE").find_line("FILE")  # type: ignore[union-attr]
    assert src_line is not None and src_line.tokens[1] == "Media/Kick_In.wav"


def test_reaper_template_mode_preserves_template_stages_jsfx_and_remaps_auxrecv(tmp_path: Path) -> None:
    tpl = tmp_path / "mix_tpl.rpp"
    tpl.write_text(_TEMPLATE_RPP, encoding="utf-8")
    session = _make_session(tmp_path, with_silence=False)
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="Rock Mix", template_path=str(tpl))
    proc.configure({"reaper_enabled": True, "reaper_project_dir": str(tmp_path / "out")})

    proc.fetch(session)
    folders = session.daw_state[proc.id]["folders"]
    kik_fid = next(f["id"] for f in folders if f["name"] == "KIK")
    session.daw_state[proc.id]["assignments"] = {
        "Kick_In.wav": kik_fid,
        "Snare_Top.wav": kik_fid,
    }

    # Refusing to overwrite template itself
    refused = proc.transfer(session, str(tpl))
    assert refused and refused[0].success is False

    out_rpp = tmp_path / "out" / "Rock_Out" / "Rock_Out.rpp"
    results = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and r.success for r in results)

    root = parse_rpp(out_rpp.read_text(encoding="utf-8"))
    tracks = root.find_chunks("TRACK")
    names = [track_name(t) for t in tracks]
    assert "KIK" in names and "cKIK" in names and "Kick_In" in names
    # Empty template folder EMPTY_VOX (with item-less placeholder) and orphaned bus cVOX must be pruned!
    assert "EMPTY_VOX" not in names and "VOX_Placeholder" not in names and "cVOX" not in names
    assert any(r.command.command_type == "remove_empty_folder" and r.command.target == "EMPTY_VOX" for r in results)
    assert any(r.command.command_type == "remove_unused_bus" and r.command.target == "cVOX" for r in results)
    assert extract_folder_tree(tracks)  # Balanced ISBUS verified

    # Verify cKIK AUXRECV still targets KIK's exact 0-based track index
    kik_idx = names.index("KIK")
    ckik_trk = tracks[names.index("cKIK")]
    recvs = ckik_trk.find_lines("AUXRECV")
    assert len(recvs) == 1
    assert int(recvs[0].tokens[1]) == kik_idx

    # Two tracks summing into KIK folder exceed target -> JSFX Slot 1 Trim auto-inserted on KIK
    kik_trk = tracks[kik_idx]
    trim = inspect_reaper_slot1_trim(kik_trk)
    assert trim is not None
    assert trim.plugin_id == "jsfx_volume"
    assert trim.gain_db < 0.0


def test_reaper_template_mode_preserves_empty_folders_when_pruning_disabled(tmp_path: Path) -> None:
    tpl = tmp_path / "mix_tpl.rpp"
    tpl.write_text(_TEMPLATE_RPP, encoding="utf-8")
    session = _make_session(tmp_path, with_silence=False)
    session.config["reaper_remove_empty_folders"] = False
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="Rock Mix", template_path=str(tpl))
    proc.fetch(session)
    kik_fid = next(f["id"] for f in session.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    session.daw_state[proc.id]["assignments"] = {"Kick_In.wav": kik_fid}

    out_rpp = tmp_path / "out" / "KeepEmpty" / "KeepEmpty.rpp"
    results = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and r.success for r in results)
    tracks = parse_rpp(out_rpp.read_text(encoding="utf-8")).find_chunks("TRACK")
    names = [track_name(t) for t in tracks]
    assert "EMPTY_VOX" in names and "cVOX" in names
    cvox = tracks[names.index("cVOX")]
    assert int(cvox.find_lines("AUXRECV")[0].tokens[1]) == names.index("EMPTY_VOX")


def test_reaper_master_track_collision_and_batch_no_clobber_media(tmp_path: Path) -> None:
    sr = 48000
    wav = tmp_path / "Master.wav"
    n = _write_test_wav(wav, sr, amp=0.5)
    tc = TrackContext("Master.wav", str(wav), None, sr, 1, n, "24-bit", "PCM_24", n / sr, group="REF")
    tc.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 0.0, "Peak", "peak")
    session = SessionContext(
        tracks=[tc], output_tracks=[tc],
        transfer_manifest=[TransferEntry("Master.wav", "Master.wav", "Master", group="REF")],
        prepare_state="ready", project_name="MasterTest",
        config={"target_peak": -6.0, "target_rms": -18.0, "gui": {"groups": [{"name": "REF"}]}},
    )
    proc = ReaperDawProcessor(instance_id=BLANK_REAPER_INSTANCE_ID, is_blank_project=True)
    proc.fetch(session)
    ref_fid = session.daw_state[proc.id]["folders"][0]["id"]
    session.daw_state[proc.id]["assignments"] = {"Master.wav": ref_fid}

    out_rpp = tmp_path / "out" / "MasterTest.rpp"
    res = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    tracks = parse_rpp(out_rpp.read_text(encoding="utf-8")).find_chunks("TRACK")
    # Track named "Master" was disambiguated so it never collides with synthetic Master bus
    assert any(track_name(t).startswith("Master_") for t in tracks)

    # Batch mode (_batch_transfer=True) must refuse existing output BEFORE touching Media/
    sentinel = out_rpp.parent / "Media" / "Master.wav"
    sentinel.write_bytes(b"ORIGINAL_SENTINEL")
    session.config["_batch_transfer"] = True
    res2 = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and not r.success for r in res2)
    assert sentinel.read_bytes() == b"ORIGINAL_SENTINEL"


def test_reaper_strip_silence_skip_empty_keep_whole_and_missing_vst3_donor_safety(tmp_path: Path) -> None:
    sr = 48000
    silent_wav = tmp_path / "Silent.wav"
    sf.write(str(silent_wav), np.zeros(sr, dtype=np.float32), sr)
    tc = TrackContext("Silent.wav", str(silent_wav), None, sr, 1, sr, "24-bit", "PCM_24", 1.0, group="VOX")
    tc.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 0.0, "Peak", "peak")
    session = SessionContext(
        tracks=[tc], output_tracks=[tc],
        transfer_manifest=[TransferEntry("Silent.wav", "Silent.wav", "Silent", group="VOX")],
        prepare_state="ready", project_name="SilentTest",
        config={
            "reaper_strip_scope": "all_tracks",
            "reaper_strip_all_silent_policy": "skip_empty",
            "gui": {"groups": [{"name": "VOX"}]},
        },
    )
    proc = ReaperDawProcessor(instance_id=BLANK_REAPER_INSTANCE_ID, is_blank_project=True)
    proc.fetch(session)
    fid = session.daw_state[proc.id]["folders"][0]["id"]
    session.daw_state[proc.id]["assignments"] = {"Silent.wav": fid}

    out1 = tmp_path / "skip" / "Silent.rpp"
    proc.transfer(session, str(out1))
    assert not (out1.parent / "Media" / "Silent.wav").exists()
    leaf1 = parse_rpp(out1.read_text(encoding="utf-8")).find_chunks("TRACK")[1]
    assert leaf1.find_chunks("ITEM") == []

    # keep_whole_warn retains full clip and records kept_whole_fallback=True
    session.config["reaper_strip_all_silent_policy"] = "keep_whole_warn"
    out2 = tmp_path / "keep" / "Silent.rpp"
    res2 = proc.transfer(session, str(out2))
    strip_cmd = next(r.command for r in res2 if r.command.command_type == "strip_silence")
    assert strip_cmd.params.get("kept_whole_fallback") is True
    assert len(parse_rpp(out2.read_text(encoding="utf-8")).find_chunks("TRACK")[1].find_chunks("ITEM")) == 1

    # Donor-free VST3 synthesis (Q3) instantiates calibrated REAPER 7 TrackControl cleanly on donorless templates
    tpl = tmp_path / "mix_tpl.rpp"
    tpl.write_text(_TEMPLATE_RPP, encoding="utf-8")
    sess_hot = _make_session(tmp_path, with_silence=False)
    sess_hot.config["reaper_trim_plugin"] = "trackcontrol"
    proc_tpl = ReaperDawProcessor(instance_id="reaper_0", template_name="Rock", template_path=str(tpl))
    proc_tpl.fetch(sess_hot)
    kik_fid = next(f["id"] for f in sess_hot.daw_state[proc_tpl.id]["folders"] if f["name"] == "KIK")
    sess_hot.daw_state[proc_tpl.id]["assignments"] = {"Kick_In.wav": kik_fid, "Snare_Top.wav": kik_fid}
    out3 = tmp_path / "no_donor" / "Rock.rpp"
    res3 = proc_tpl.transfer(sess_hot, str(out3))
    kik_trk = next(t for t in parse_rpp(out3.read_text(encoding="utf-8")).find_chunks("TRACK") if track_name(t) == "KIK")
    kik_trim = inspect_reaper_slot1_trim(kik_trk)
    assert kik_trim is not None and kik_trim.plugin_id == "trackcontrol" and kik_trim.gain_db < 0.0
    assert any(r.command.command_type == "set_slot_a_trim" for r in res3)
    fdb, _ = track_volpan(kik_trk)
    assert fdb == pytest.approx(0.0, abs=0.1)  # Terminal bus staged via Slot 1 Trim, fader stays at 0.0 dB


def test_reaper_empty_isbus0_entry_bus_folders_are_fetched_promoted_and_pruned(tmp_path: Path) -> None:
    empty_folder_tpl = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  <TRACK {E-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {E-KIK}
    MAINSEND 0 0
  >
  <TRACK {V-KIK}
    NAME "KIK-VCA"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 8
    TRACKID {V-KIK}
    MAINSEND 1 0
  >
  <TRACK {E-VOX}
    NAME "VOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {E-VOX}
    MAINSEND 0 0
  >
  <TRACK {B-CKIK}
    NAME "cKIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CKIK}
    MAINSEND 1 0
  >
  <TRACK {B-CVOX}
    NAME "cVOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 2 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CVOX}
    MAINSEND 1 0
  >
>
"""
    tpl = tmp_path / "empty_folders.rpp"
    tpl.write_text(empty_folder_tpl, encoding="utf-8")
    session = _make_session(tmp_path, with_silence=False)
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="EmptyFolders", template_path=str(tpl))

    audit = proc.audit_template(session)
    assert audit.is_valid is True and audit.folder_count == 2

    proc.fetch(session)
    folders = session.daw_state[proc.id]["folders"]
    assert [f["name"] for f in folders] == ["KIK", "VOX"]

    kik_fid = next(f["id"] for f in folders if f["name"] == "KIK")
    session.daw_state[proc.id]["assignments"] = {"Kick_In.wav": kik_fid}
    out_rpp = tmp_path / "out" / "EmptyFoldersOut.rpp"
    res = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    out_tracks = parse_rpp(out_rpp.read_text(encoding="utf-8")).find_chunks("TRACK")
    out_names = [track_name(t) for t in out_tracks]
    assert "KIK" in out_names and "Kick_In" in out_names and "cKIK" in out_names
    assert "VOX" not in out_names and "cVOX" not in out_names
    tree = extract_folder_tree(out_tracks)
    kik_node = next(nd for nd in tree if track_name(nd.chunk) == "KIK")
    assert [track_name(c.chunk) for c in kik_node.children] == ["Kick_In"]
    ckik = out_tracks[out_names.index("cKIK")]
    assert int(ckik.find_lines("AUXRECV")[0].tokens[1]) == out_names.index("KIK")


def _build_structural_vca_template_rpp() -> str:
    return """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  GROUP_NAME 0 "Drums Master"
  GROUP_NAME 1 "Warmth Master"
  GROUP_NAME 2 "Reverb Level"
  GROUP_NAME 3 "Master Control"
  <TRACK {F-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {F-KIK}
    MAINSEND 0 0
  >
  <TRACK {V-KIK}
    NAME "Kick Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-KIK}
    MAINSEND 1 0
  >
  <TRACK {F-SNR}
    NAME "SNR"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {F-SNR}
    MAINSEND 0 0
  >
  <TRACK {V-SNR}
    NAME "Snare Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-SNR}
    MAINSEND 1 0
  >
  <TRACK {V-DRM}
    NAME "Drums Master"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 1 8 1 8 0 0 0 0 0 0 0 0 0 0 0 0 1 8
    TRACKID {V-DRM}
    MAINSEND 1 0
  >
  <TRACK {F-PAD}
    NAME "PAD"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {F-PAD}
    MAINSEND 0 0
  >
  <TRACK {V-PAD}
    NAME "Pad Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 2 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 2
    TRACKID {V-PAD}
    MAINSEND 1 0
  >
  <TRACK {V-WRM}
    NAME "Warmth Master"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 2 8 2 8 0 0 0 0 0 0 0 0 0 0 0 0 2 8
    TRACKID {V-WRM}
    MAINSEND 1 0
  >
  <TRACK {B-CKIK}
    NAME "cKIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CKIK}
    MAINSEND 1 0
  >
  <TRACK {B-CSNR}
    NAME "cSNR"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 2 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CSNR}
    MAINSEND 1 0
  >
  <TRACK {B-CPAD}
    NAME "cPAD"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 5 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CPAD}
    MAINSEND 1 0
  >
  <TRACK {B-RV}
    NAME "RV-BUS"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 8 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    GROUP_FLAGS 0 0 0 0 0 4 0 4 0 0 0 0 0 0 0 0 0 0 0 0 0 4
    TRACKID {B-RV}
    MAINSEND 1 0
  >
  <TRACK {V-RV}
    NAME "Reverb Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 4 8 4 8 0 0 0 0 0 0 0 0 0 0 0 0 4 8
    TRACKID {V-RV}
    MAINSEND 1 0
  >
  <TRACK {V-ALL}
    NAME "Master Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 8 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 8
    TRACKID {V-ALL}
    MAINSEND 1 0
  >
  <TRACK {A-LIVE}
    NAME "Live Guitar Audio"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {A-LIVE}
    MAINSEND 1 0
    <ITEM
      POSITION 0
      LENGTH 1
      VOLPAN 1 0 1 -1
    >
  >
>
"""


def test_reaper_structural_vca_linking_and_cascading_orphan_pruning_without_vca_names(tmp_path: Path) -> None:
    tpl = tmp_path / "structural_vcas.rpp"
    tpl.write_text(_build_structural_vca_template_rpp(), encoding="utf-8")
    session = _make_session(tmp_path, with_silence=False)
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="StructVCA", template_path=str(tpl))
    proc.fetch(session)
    kik_fid = next(f["id"] for f in session.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    session.daw_state[proc.id]["assignments"] = {"Kick_In.wav": kik_fid}

    out_rpp = tmp_path / "out" / "LinkedAndPruned.rpp"
    results = proc.transfer(session, str(out_rpp))
    assert any(r.command.command_type == "save_project" and r.success for r in results)
    link_cmds = [r for r in results if r.command.command_type == "link_vca"]
    assert len(link_cmds) == 1 and link_cmds[0].success and link_cmds[0].command.target == "Kick Level"
    pruned_vca_targets = {r.command.target for r in results if r.command.command_type == "remove_unused_vca"}
    assert pruned_vca_targets == {"Snare Level", "Pad Level", "Warmth Master"}

    root = parse_rpp(out_rpp.read_text(encoding="utf-8"))
    tracks = root.find_chunks("TRACK")
    by_name = {track_name(t): t for t in tracks}
    assert {"KIK", "Kick_In", "Kick Level", "Drums Master", "cKIK", "RV-BUS", "Reverb Level", "Master Control", "Live Guitar Audio"} <= set(by_name)
    for gone in ("SNR", "cSNR", "Snare Level", "PAD", "Pad Level", "Warmth Master", "cPAD"):
        assert gone not in by_name

    # Kick Level leads group 4 (lowest free slot) while preserving upstream follow bit 0 (Drums Master)
    g_idx = int(link_cmds[0].command.params["group"])
    assert g_idx == 4
    k_lead, k_follow = read_track_vca_masks(by_name["Kick Level"])
    assert k_lead == (1 << g_idx) and k_follow == 1
    leaf_lead, leaf_follow = read_track_vca_masks(by_name["Kick_In"])
    assert leaf_lead == 0 and leaf_follow == (1 << g_idx)
    k_gf = by_name["Kick Level"].find_line("GROUP_FLAGS")
    leaf_gf = by_name["Kick_In"].find_line("GROUP_FLAGS")
    assert k_gf is not None and leaf_gf is not None
    assert int(k_gf.tokens[REAPER_GF_MUTE_LEAD]) & (1 << g_idx)
    assert int(k_gf.tokens[REAPER_GF_SOLO_LEAD]) & (1 << g_idx)
    assert int(leaf_gf.tokens[REAPER_GF_MUTE_FOLLOW]) & (1 << g_idx)
    assert int(leaf_gf.tokens[REAPER_GF_SOLO_FOLLOW]) & (1 << g_idx)
    assert int(leaf_gf.tokens[REAPER_GF_VCA_FOLLOW]) & (1 << g_idx)

    # Dead Warmth Master GROUP_NAME (slot 1) cleaned up; Kick Level GROUP_NAME added
    group_names = read_project_group_names(root)
    assert 1 not in group_names
    assert group_names[g_idx] == "Kick Level"
    assert extract_folder_tree(tracks)
    names = [track_name(t) for t in tracks]
    assert int(by_name["cKIK"].find_lines("AUXRECV")[0].tokens[1]) == names.index("KIK")
    assert int(by_name["RV-BUS"].find_lines("AUXRECV")[0].tokens[1]) == names.index("cKIK")

    # With reaper_remove_empty_folders=False, active VCAs still link while unused VCAs stay intact
    session.config["reaper_remove_empty_folders"] = False
    out_keep = tmp_path / "out" / "KeepUnused.rpp"
    proc.transfer(session, str(out_keep))
    keep_by_name = {track_name(t): t for t in parse_rpp(out_keep.read_text(encoding="utf-8")).find_chunks("TRACK")}
    assert {"Snare Level", "Pad Level", "Warmth Master"} <= set(keep_by_name)
    assert read_track_vca_masks(keep_by_name["Kick_In"])[1] != 0


def _build_priority_vca_template_rpp() -> str:
    return """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  GROUP_NAME 0 "Master Control"
  GROUP_NAME 1 "Bass Control"
  GROUP_NAME 2 "Guitar Control"
  GROUP_NAME 4 "Dead Trim"
  <TRACK {F-BASS}
    NAME "BASS"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    GROUP_FLAGS 0 0 0 0 0 2 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 2
    TRACKID {F-BASS}
    MAINSEND 1 0
  >
  <TRACK {P-BASS}
    NAME "Bass_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    TRACKID {P-BASS}
    MAINSEND 1 0
  >
  <TRACK {V-BASS}
    NAME "Bass Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 2 1 2 1 0 0 0 0 0 0 0 0 0 0 0 0 2 1
    TRACKID {V-BASS}
    MAINSEND 1 0
  >
  <TRACK {F-GTR}
    NAME "GTR"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-GTR}
    MAINSEND 1 0
  >
  <TRACK {P-GTR}
    NAME "Gtr_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 0 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 4
    TRACKID {P-GTR}
    MAINSEND 1 0
  >
  <TRACK {V-GTR}
    NAME "Guitar Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 4 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 4 1
    TRACKID {V-GTR}
    MAINSEND 1 0
  >
  <TRACK {F-VOX}
    NAME "VOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-VOX}
    MAINSEND 1 0
  >
  <TRACK {V-VOX}
    NAME "Vocal Trim"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-VOX}
    MAINSEND 1 0
  >
  <TRACK {F-DEAD}
    NAME "DEAD_F"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-DEAD}
    MAINSEND 1 0
  >
  <TRACK {P-DEAD}
    NAME "Dead_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 16 0 16 0 0 0 0 0 0 0 0 0 0 0 0 0 16
    TRACKID {P-DEAD}
    MAINSEND 1 0
  >
  <TRACK {V-DEAD}
    NAME "Dead Trim"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 16 1 16 1 0 0 0 0 0 0 0 0 0 0 0 0 16 1
    TRACKID {V-DEAD}
    MAINSEND 1 0
  >
  <TRACK {F-ORG}
    NAME "VCA_BOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-ORG}
    MAINSEND 1 0
  >
  <TRACK {V-ORPHAN}
    NAME "Orphan Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-ORPHAN}
    MAINSEND 1 0
  >
  <TRACK {V-MASTER}
    NAME "Master Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-MASTER}
    MAINSEND 1 0
  >
>
"""


def test_reaper_vca_priority1_double_gain_guard_priority2_nested_and_dead_nested_pruning(tmp_path: Path) -> None:
    sr = 48000
    wavs = [tmp_path / f"{nm}.wav" for nm in ("Bass_DI", "Gtr_L", "Lead_Vox")]
    tcs = []
    manifest = []
    for p in wavs:
        n = _write_test_wav(p, sr, amp=0.4)
        tc = TrackContext(p.name, str(p), None, sr, 1, n, "24-bit", "PCM_24", n / sr)
        tc.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 0.0, "Peak", "peak")
        tcs.append(tc)
        manifest.append(TransferEntry(p.name, p.name, p.stem))
    session = SessionContext(tracks=tcs, output_tracks=tcs, transfer_manifest=manifest, prepare_state="ready", config={})
    tpl = tmp_path / "priorities.rpp"
    tpl.write_text(_build_priority_vca_template_rpp(), encoding="utf-8")
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="Priorities", template_path=str(tpl))
    proc.fetch(session)
    fmap = {f["name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {
        "Bass_DI.wav": fmap["BASS"],
        "Gtr_L.wav": fmap["GTR"],
        "Lead_Vox.wav": fmap["VOX"],
    }

    out_rpp = tmp_path / "out" / "PrioritiesOut.rpp"
    results = proc.transfer(session, str(out_rpp))
    root = parse_rpp(out_rpp.read_text(encoding="utf-8"))
    by_name = {track_name(t): t for t in root.find_chunks("TRACK")}

    # Priority 1 folder-level link: Bass_DI gets NO group 1 follow bit (double-gain guard)
    assert read_track_vca_masks(by_name["Bass_DI"]) == (0, 0)
    assert "Bass Control" in by_name
    assert any(
        r.command.command_type == "link_vca" and r.command.target == "Bass Control"
        and r.command.params.get("mode") == "existing_folder_link"
        for r in results
    )
    # Priority 1 child-level link: Gtr_L reuses group 2 with Mute+VCA Follow only (no Solo Follow), and placeholder survives
    gtr_gf = by_name["Gtr_L"].find_line("GROUP_FLAGS")
    assert gtr_gf is not None and "Gtr_Placeholder" in by_name
    assert int(gtr_gf.tokens[REAPER_GF_VCA_FOLLOW]) == 4
    assert int(gtr_gf.tokens[REAPER_GF_MUTE_FOLLOW]) == 4
    assert int(gtr_gf.tokens[REAPER_GF_SOLO_FOLLOW]) == 0
    # Priority 2 nested VCA inside ISBUS 1 1 folder: Vocal Trim linked to Lead_Vox
    vox_lead, vox_follow = read_track_vca_masks(by_name["Vocal Trim"])
    assert vox_lead != 0 and vox_follow == 1
    assert read_track_vca_masks(by_name["Lead_Vox"]) == (0, vox_lead)
    # Unused nested VCA folder DEAD_F + Dead Trim + GROUP_NAME 4 pruned cleanly; empty VCA_BOX collapsed
    for gone in ("DEAD_F", "Dead_Placeholder", "Dead Trim", "VCA_BOX", "Orphan Control"):
        assert gone not in by_name
    assert 4 not in read_project_group_names(root)


def test_reaper_vca_64_group_high_spillover_and_slot_exhaustion_warning(tmp_path: Path) -> None:
    def _make_filled_rpp(num_occupied: int) -> str:
        g_names = "\n".join(f'  GROUP_NAME {i} "Used_{i}"' for i in range(num_occupied))
        return f"""<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
{g_names}
  <TRACK {{F-KIK}}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {{F-KIK}}
    MAINSEND 0 0
  >
  <TRACK {{V-KIK}}
    NAME "Kick Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {{V-KIK}}
    MAINSEND 1 0
  >
  <TRACK {{B-CKIK}}
    NAME "cKIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {{B-CKIK}}
    MAINSEND 1 0
  >
  <TRACK {{V-ALL}}
    NAME "Master Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {{V-ALL}}
    MAINSEND 1 0
  >
>
"""
    session = _make_session(tmp_path, with_silence=False)
    # 32 occupied slots (0..31) -> spills cleanly into slot 32 via GROUP_FLAGS_HIGH
    tpl32 = tmp_path / "full32.rpp"
    tpl32.write_text(_make_filled_rpp(32), encoding="utf-8")
    proc32 = ReaperDawProcessor(instance_id="reaper_0", template_name="Full32", template_path=str(tpl32))
    proc32.fetch(session)
    kik_fid = next(f["id"] for f in session.daw_state[proc32.id]["folders"] if f["name"] == "KIK")
    session.daw_state[proc32.id]["assignments"] = {"Kick_In.wav": kik_fid}

    out32 = tmp_path / "out32" / "Spillover.rpp"
    res32 = proc32.transfer(session, str(out32))
    link32 = next(r for r in res32 if r.command.command_type == "link_vca")
    assert link32.success is True and link32.command.params["group"] == 32
    root32 = parse_rpp(out32.read_text(encoding="utf-8"))
    by_name32 = {track_name(t): t for t in root32.find_chunks("TRACK")}
    assert read_project_group_names(root32)[32] == "Kick Level"
    assert read_track_vca_masks(by_name32["Kick Level"]) == (1 << 32, 1)
    assert read_track_vca_masks(by_name32["Kick_In"]) == (0, 1 << 32)
    high_ln = by_name32["Kick Level"].find_line("GROUP_FLAGS_HIGH")
    assert high_ln is not None and int(high_ln.tokens[REAPER_GF_VCA_LEAD]) == 1

    # All 64 slots occupied -> logs link_vca failure warning and preserves active folder's VCA track
    tpl64 = tmp_path / "full64.rpp"
    tpl64.write_text(_make_filled_rpp(64), encoding="utf-8")
    proc64 = ReaperDawProcessor(instance_id="reaper_1", template_name="Full64", template_path=str(tpl64))
    proc64.fetch(session)
    kik_fid64 = next(f["id"] for f in session.daw_state[proc64.id]["folders"] if f["name"] == "KIK")
    session.daw_state[proc64.id]["assignments"] = {"Kick_In.wav": kik_fid64}

    out64 = tmp_path / "out64" / "Exhausted.rpp"
    res64 = proc64.transfer(session, str(out64))
    link64 = next(r for r in res64 if r.command.command_type == "link_vca")
    assert link64.success is False and "64" in link64.error
    by_name64 = {track_name(t): t for t in parse_rpp(out64.read_text(encoding="utf-8")).find_chunks("TRACK")}
    assert "Kick Level" in by_name64


def test_reaper_vca_codec_ignores_trimmed_non_vca_groups_handles_signed_bit31_and_excludes_hwout_recfx() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  <TRACK {B-DRM}
    NAME "DRM_BUS"
    VOLPAN 0.50118723362727 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 1 1 0 0 1 1
    GROUP_FLAGS_HIGH 2 2 0 0 2 2
    TRACKID {B-DRM}
    MAINSEND 1 0
  >
  <TRACK {B-MUS}
    NAME "MUS_BUS"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 1 1 0 0 1 1
    GROUP_FLAGS_HIGH 2 2 0 0 2 2
    TRACKID {B-MUS}
    MAINSEND 1 0
  >
  <TRACK {V-SIGN31}
    NAME "SignedBit31"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -2147483648 0
    GROUP_FLAGS_HIGH 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -2147483648 0
    TRACKID {V-SIGN31}
    MAINSEND 1 0
  >
  <TRACK {T-HW}
    NAME "HwOutTrack"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    HWOUT 0 0 1 0 0 0 0 -1:U -1
    GROUP_FLAGS 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {T-HW}
    MAINSEND 1 0
  >
  <TRACK {T-RECFX}
    NAME "RecFxTrack"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {T-RECFX}
    MAINSEND 1 0
    <FXCHAIN_REC
      <VST "VST3: ReaEQ" reaeq.vst3 0 "" 1
        QUFB
      >
    >
  >
>
"""
    root = parse_rpp(rpp_text)
    tracks = root.find_chunks("TRACK")
    tree = extract_folder_tree(tracks)
    nodes_by_name = {track_name(nd.chunk): nd for nd in tree}

    # Trimmed non-VCA Volume/Mute groups on GROUP_FLAGS and GROUP_FLAGS_HIGH must NEVER be misread as VCA flags
    assert read_track_vca_masks(nodes_by_name["DRM_BUS"].chunk) == (0, 0)
    assert read_track_lead_fields_for_group(nodes_by_name["DRM_BUS"].chunk, 0) == ()
    assert read_track_lead_fields_for_group(nodes_by_name["DRM_BUS"].chunk, 33) == ()
    mmap = rpp_to_mixer_session(root)
    mus = next(t for t in mmap.mixer.tracks if t.name == "MUS_BUS")
    assert mus.vca_offset_db == pytest.approx(0.0, abs=1e-6)
    assert "MUS_BUS" not in mmap.vca_notes_by_name

    # Signed 32-bit negative bitmasks (-2147483648 == bit 31) decode & round-trip cleanly across slots 31 and 63
    s31 = nodes_by_name["SignedBit31"].chunk
    assert read_track_vca_masks(s31) == ((1 << 31) | (1 << 63), 0)
    set_track_group_field_bits(s31, 0, (REAPER_GF_VCA_LEAD,))
    assert read_track_vca_masks(s31) == (1 | (1 << 31) | (1 << 63), 0)

    # Tracks with HWOUT or FXCHAIN_REC plugins are excluded from is_pure_vca_control_track
    assert is_pure_vca_control_track(nodes_by_name["HwOutTrack"], incoming_uids=set(), outgoing_uids=set()) is False
    assert is_pure_vca_control_track(nodes_by_name["RecFxTrack"], incoming_uids=set(), outgoing_uids=set()) is False


def _build_nested_and_shared_vca_template_rpp() -> str:
    return """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  GROUP_NAME 0 "Drums Master"
  GROUP_NAME 5 "Tom Level"
  GROUP_NAME 6 "Shared Master"
  GROUP_NAME 7 "BusBox Control"
  <TRACK {F-DRM}
    NAME "DRUMS"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-DRM}
    MAINSEND 1 0
  >
  <TRACK {E-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {E-KIK}
    MAINSEND 0 0
  >
  <TRACK {V-KIK}
    NAME "Kick Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-KIK}
    MAINSEND 1 0
  >
  <TRACK {B-CKIK}
    NAME "cKIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    AUXRECV 1 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CKIK}
    MAINSEND 1 0
  >
  <TRACK {V-DRM}
    NAME "Drums Master"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-DRM}
    MAINSEND 1 0
  >
  <TRACK {E-TOM}
    NAME "TOM"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {E-TOM}
    MAINSEND 0 0
  >
  <TRACK {V-TOM}
    NAME "Tom Level"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 32 0 32 0 0 0 0 0 0 0 0 0 0 0 0 0 32
    TRACKID {V-TOM}
    MAINSEND 1 0
  >
  <TRACK {B-CTOM}
    NAME "cTOM"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 5 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CTOM}
    MAINSEND 1 0
  >
  <TRACK {F-GA}
    NAME "GTR_A"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    GROUP_FLAGS 0 0 0 0 0 64 0 64 0 0 0 0 0 0 0 0 0 0 0 0 0 64
    TRACKID {F-GA}
    MAINSEND 1 0
  >
  <TRACK {P-GA}
    NAME "GtrA_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {P-GA}
    MAINSEND 1 0
  >
  <TRACK {F-GB}
    NAME "GTR_B"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    GROUP_FLAGS 0 0 0 0 0 64 0 64 0 0 0 0 0 0 0 0 0 0 0 0 0 64
    TRACKID {F-GB}
    MAINSEND 1 0
  >
  <TRACK {P-GB}
    NAME "GtrB_Placeholder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    TRACKID {P-GB}
    MAINSEND 1 0
  >
  <TRACK {V-SHARED}
    NAME "Shared Master"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 64 0 64 0 0 0 0 0 0 0 0 0 0 0 0 0 64
    TRACKID {V-SHARED}
    MAINSEND 1 0
  >
  <TRACK {E-PAD}
    NAME "PAD"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    TRACKID {E-PAD}
    MAINSEND 0 0
  >
  <TRACK {F-BUSBOX}
    NAME "BUS_BOX"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    GROUP_FLAGS 0 0 0 0 0 128 0 128 0 0 0 0 0 0 0 0 0 0 0 0 0 128
    TRACKID {F-BUSBOX}
    MAINSEND 1 0
  >
  <TRACK {B-CPAD}
    NAME "cPAD"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    AUXRECV 13 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {B-CPAD}
    MAINSEND 1 0
  >
  <TRACK {V-BUSBOX}
    NAME "BusBox Control"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 128 0 128 0 0 0 0 0 0 0 0 0 0 0 0 0 128
    TRACKID {V-BUSBOX}
    MAINSEND 1 0
  >
>
"""


def test_reaper_vca_nested_entry_preallocated_shared_direct_and_fixed_point_bus_folder_prune(tmp_path: Path) -> None:
    sr = 48000
    wavs = [tmp_path / f"{nm}.wav" for nm in ("Kick_1", "Tom_1", "Gtr_A1", "Gtr_B1")]
    tcs, manifest = [], []
    for p in wavs:
        n = _write_test_wav(p, sr, amp=0.4)
        tc = TrackContext(p.name, str(p), None, sr, 1, n, "24-bit", "PCM_24", n / sr)
        tc.processor_results["bimodal_normalize"] = ProcessorResult("bimodal_normalize", 0.0, "Peak", "peak")
        tcs.append(tc)
        manifest.append(TransferEntry(p.name, p.name, p.stem))
    session = SessionContext(tracks=tcs, output_tracks=tcs, transfer_manifest=manifest, prepare_state="ready", config={})
    tpl = tmp_path / "nested_shared.rpp"
    tpl.write_text(_build_nested_and_shared_vca_template_rpp(), encoding="utf-8")
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="NestedShared", template_path=str(tpl))
    proc.fetch(session)
    fmap = {f["name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {
        "Kick_1.wav": fmap["KIK"],
        "Tom_1.wav": fmap["TOM"],
        "Gtr_A1.wav": fmap["GTR_A"],
        "Gtr_B1.wav": fmap["GTR_B"],
    }

    out_rpp = tmp_path / "out" / "NestedSharedOut.rpp"
    results = proc.transfer(session, str(out_rpp))
    root = parse_rpp(out_rpp.read_text(encoding="utf-8"))
    by_name = {track_name(t): t for t in root.find_chunks("TRACK")}

    # Nested KIK (inside DRUMS) owns Kick Level (not stolen by DRUMS), preserving Drums Master cascade
    kik_lead, kik_follow = read_track_vca_masks(by_name["Kick Level"])
    assert kik_lead != 0 and kik_follow == 1
    assert read_track_vca_masks(by_name["Kick_1"]) == (0, kik_lead)
    assert "Drums Master" in by_name

    # Pre-allocated empty adjacent VCA Tom Level reuses existing group 5
    assert read_track_vca_masks(by_name["Tom Level"]) == (1 << 5, 0)
    assert read_track_vca_masks(by_name["Tom_1"]) == (0, 1 << 5)

    # Both GTR_A and GTR_B share direct-folder VCA Shared Master -> double-gain guard holds for BOTH
    assert read_track_vca_masks(by_name["Gtr_A1"]) == (0, 0)
    assert read_track_vca_masks(by_name["Gtr_B1"]) == (0, 0)
    direct_links = [r for r in results if r.command.command_type == "link_vca" and r.command.params.get("mode") == "existing_folder_link"]
    assert {r.command.params["folder"] for r in direct_links} == {"GTR_A", "GTR_B"}
    # Placeholder inside active folder GTR_A is not deleted by VCA pruning
    assert "GtrA_Placeholder" in by_name

    # Outer fixed-point prune: PAD -> cPAD -> empties BUS_BOX -> collapses BUS_BOX -> prunes BusBox Control & GROUP_NAME 7
    for gone in ("PAD", "cPAD", "BUS_BOX", "BusBox Control"):
        assert gone not in by_name
    assert 7 not in read_project_group_names(root)


def test_reaper_link_template_vcas_disabled_skips_vca_linking_and_respects_cleanup(tmp_path: Path) -> None:
    tpl = tmp_path / "structural_vcas.rpp"
    tpl.write_text(_build_structural_vca_template_rpp(), encoding="utf-8")

    for remove_empty, tag in ((True, "RpVcaOffPrune"), (False, "RpVcaOffKeep")):
        tag_dir = tmp_path / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        session = _make_session(tag_dir, with_silence=False)
        session.config["reaper_link_template_vcas"] = False
        session.config["reaper_remove_empty_folders"] = remove_empty
        proc = ReaperDawProcessor(instance_id="reaper_0", template_name="StructVCA", template_path=str(tpl))
        proc.configure(session.config)
        proc.fetch(session)
        kik_fid = next(f["id"] for f in session.daw_state["reaper_0"]["folders"] if f["name"] == "KIK")
        session.daw_state["reaper_0"]["assignments"] = {"Kick_In.wav": kik_fid}

        out_rpp = tmp_path / f"{tag}_out" / f"{tag}.rpp"
        res = proc.transfer(session, str(out_rpp))
        assert any(r.command.command_type == "save_project" and r.success for r in res)
        assert not any(r.command.command_type == "link_vca" for r in res)

        root = parse_rpp(out_rpp.read_text(encoding="utf-8"))
        tracks_by_name = {track_name(t): t for t in root.find_chunks("TRACK")}
        _lead, follow = read_track_vca_masks(tracks_by_name["Kick_In"])
        assert follow == 0, "Kick_In should not follow any VCA when reaper_link_template_vcas=False"
        if remove_empty:
            assert "Kick Level" not in tracks_by_name
            assert "Snare Level" not in tracks_by_name
            assert "Drums Master" in tracks_by_name  # still controls Live Guitar Audio
            assert "Reverb Level" in tracks_by_name and "Master Control" in tracks_by_name
        else:
            assert "Kick Level" in tracks_by_name and "Drums Master" in tracks_by_name


def test_reaper_downstream_bus_chain_vca_guard_and_standalone_nested_vca_pruning(tmp_path: Path) -> None:
    """Bus-chain double-VCA guard blocks REAPER leaf VCA linking when downstream bus follows an ancestor VCA; standalone leaf VCAs prune when Off."""
    rpp_text = """<REAPER_PROJECT 0.1 "7.15" 0
  SAMPLERATE 48000 0 0
  GROUP_NAME 0 "MUS-VCA"
  <TRACK {F-GTR}
    NAME "GTR"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-GTR}
    MAINSEND 0 0
  >
  <TRACK {V-GTR}
    NAME "GTR-VCA"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {V-GTR}
    MAINSEND 1 0
  >
  <TRACK {B-CMUS}
    NAME "cMUS"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    GROUP_FLAGS 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1
    TRACKID {B-CMUS}
    MAINSEND 1 0
  >
  <TRACK {V-MUS}
    NAME "MUS-VCA"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    GROUP_FLAGS 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0
    TRACKID {V-MUS}
    MAINSEND 1 0
  >
  <TRACK {F-KIK}
    NAME "KIK"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {F-KIK}
    MAINSEND 1 0
  >
  <TRACK {V-KIK}
    NAME "KIK-VCA"
    VOLPAN 1 0 -1 -1 1
    ISBUS 2 -1
    GROUP_FLAGS 0 0 0 0 2 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0
    TRACKID {V-KIK}
    MAINSEND 1 0
  >
>
"""
    tpl = tmp_path / "downstream_guard.rpp"
    tpl.write_text(rpp_text, encoding="utf-8")

    def _run(link_vcas: bool, tag: str) -> dict[str, object]:
        d = tmp_path / tag
        d.mkdir(parents=True, exist_ok=True)
        sess = _make_session(d, with_silence=False)
        sess.config["reaper_link_template_vcas"] = link_vcas
        sess.config["reaper_remove_empty_folders"] = True
        proc = ReaperDawProcessor(instance_id="reaper_0", template_name="Guard", template_path=str(tpl))
        proc.configure(sess.config)
        proc.fetch(sess)
        fmap = {f["name"]: f["id"] for f in sess.daw_state["reaper_0"]["folders"]}
        sess.daw_state["reaper_0"]["assignments"] = {"Kick_In.wav": fmap["KIK"], "Snare_Top.wav": fmap["GTR"]}
        out = tmp_path / f"{tag}_out" / f"{tag}.rpp"
        res = proc.transfer(sess, str(out))
        assert any(r.command.command_type == "save_project" and r.success for r in res)
        return {track_name(t): t for t in parse_rpp(out.read_text(encoding="utf-8")).find_chunks("TRACK")}

    on_map = _run(True, "GuardOn")
    # Snare_Top in GTR must NOT be linked to GTR-VCA because cMUS already follows ancestor MUS-VCA
    assert read_track_vca_masks(on_map["Snare_Top"]) == (0, 0)
    assert "MUS-VCA" in on_map and "GTR-VCA" not in on_map
    # Kick_In in KIK links cleanly to standalone nested KIK-VCA
    assert read_track_vca_masks(on_map["Kick_In"])[1] != 0 and "KIK-VCA" in on_map

    off_map = _run(False, "GuardOff")
    assert read_track_vca_masks(off_map["Kick_In"]) == (0, 0)
    assert "KIK-VCA" not in off_map
    assert "MUS-VCA" in off_map
