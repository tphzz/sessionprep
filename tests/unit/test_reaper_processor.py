"""End-to-end tests for ReaperDawProcessor (Template Mode, Blank Project Mode, Media/, Strip Silence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processors import create_runtime_daw_processors, default_daw_processors
from sessionpreplib.daw_processors.reaper import BLANK_REAPER_INSTANCE_ID, ReaperDawProcessor
from sessionpreplib.daw_processors.reaper_rpp import (
    extract_folder_tree,
    parse_rpp,
    reaper_amp_to_db,
    track_name,
    track_volpan,
)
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
    assert fader_db == pytest.approx(-4.2, abs=0.1)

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

    # Missing VST3 donor must fall back cleanly (no fake Slot 1 Trim, no uncompensated bus fader boost)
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
    assert inspect_reaper_slot1_trim(kik_trk) is None
    assert not any(r.command.command_type == "set_slot_a_trim" for r in res3)
    fdb, _ = track_volpan(kik_trk)
    assert fdb <= 0.0  # fader_only attenuation only; never a positive compensating boost without trim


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
