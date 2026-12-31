"""Unit and round-trip tests for StudioProDawProcessor, template audit, Strip Silence, and atomic output."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import songlib
from songlib.lowlevel import verify_song_archive

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.studiopro import (
    BLANK_STUDIOPRO_INSTANCE_ID,
    StudioProDawProcessor,
)
from sessionpreplib.daw_processors.studiopro_audit import audit_studiopro_template
from sessionpreplib.daw_processors.studiopro_signal_flow import TRIM_PLUGIN_INPUT_FX, TRIM_PLUGIN_MIXTOOL
from sessionpreplib.daw_processors.studiopro_writer import (
    StagedStudioProWav,
    _normalize_strip_spans_seconds,
    apply_studiopro_bus_and_leaf_staging,
    build_mixtool_insert_spec,
    extend_song_length_seconds,
    stage_studiopro_wav,
)
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.strip_silence import STRIP_ALL_SILENT_SKIP_EMPTY, STRIP_SCOPE_ALL_TRACKS, StripRegion, StripSilenceResult


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000, subtype: str = "PCM_24") -> None:
    sf.write(path, samples.astype(np.float32), sr, subtype=subtype)


def _make_tc(wav_path: Path, *, gain_db: float, group: str = "Drums") -> TrackContext:
    info = sf.info(wav_path)
    tc = TrackContext(
        filename=wav_path.name,
        filepath=str(wav_path),
        audio_data=None,
        samplerate=int(info.samplerate),
        channels=int(info.channels),
        total_samples=int(info.frames),
        bitdepth="16-bit" if info.subtype == "PCM_16" else "24-bit",
        subtype=str(info.subtype),
        duration_sec=float(info.frames) / float(info.samplerate),
        group=group,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        classification="RMS",
        gain_db=gain_db,
        method="rms",
        data={"gain_db": gain_db, "fader_offset": -gain_db},
    )
    return tc


def _build_rich_template(dest: Path, *, sr: int = 48000, with_existing_audio: bool = False) -> Path:
    b = songlib.SongSessionBuilder(title="MixTemplate", sample_rate=sr, bit_depth=24, tempo_bpm=120.0)
    b.add_vca("UnusedVCA", volume_db=0.0)
    b.add_bus("Bass", kind="AudioGroupChannel", output_name="Main")
    b.add_bus_folder("Drums", output_name="Main", inserts=(build_mixtool_insert_spec(0.0),))
    b.add_folder("Overheads", parent_folder="Drums", expanded=False)
    b.add_bus_folder("UnusedFolder", output_name="Main")
    if with_existing_audio:
        clip = songlib.SongClipSpec(
            name="RefLoop",
            file_path="Media/ref_loop.wav",
            start_seconds=0.0,
            length_seconds=1.0,
            sample_rate=sr,
            bit_depth=24,
            channels=2,
            frame_count=sr,
        )
        b.add_audio_track("RefLoop", format="Stereo", output_name="Main", clips=(clip,))
    return b.save(dest)


def test_studiopro_audit_blank_and_template_validation(tmp_path: Path) -> None:
    blank = audit_studiopro_template("", is_blank_project=True, track_sample_rates=(44100,), track_bit_depths=(16,))
    assert blank.is_valid and blank.is_blank_project
    assert blank.effective_target_samplerate == 44100
    assert blank.effective_target_bit_depth == 16
    assert blank.warnings == ()

    mixed = audit_studiopro_template("", is_blank_project=True, track_sample_rates=(44100, 96000))
    assert mixed.effective_target_samplerate == 96000
    assert any("96000 Hz" in w and "44100 Hz" in w for w in mixed.warnings)

    assert not audit_studiopro_template(str(tmp_path / "missing.song")).is_valid
    wrong_ext = tmp_path / "demo.rpp"
    wrong_ext.write_text("<REAPER_PROJECT>", encoding="utf-8")
    assert not audit_studiopro_template(str(wrong_ext)).is_valid

    corrupt = tmp_path / "corrupt.song"
    corrupt.write_bytes(b"not a zip archive")
    assert not audit_studiopro_template(str(corrupt)).is_valid

    tpl_comp = tmp_path / "slot1_comp.song"
    b = songlib.SongSessionBuilder(title="Comp")
    b.add_bus_folder("Drums", inserts=(songlib.SongInsertSpec(name="Compressor", class_id="{11111111-1111-1111-1111-111111111111}"),))
    b.save(tpl_comp)
    assert audit_studiopro_template(str(tpl_comp), trim_plugin=TRIM_PLUGIN_INPUT_FX).warnings == ()
    mt_audit = audit_studiopro_template(str(tpl_comp), trim_plugin=TRIM_PLUGIN_MIXTOOL)
    assert mt_audit.is_valid and any("Slot 1 is occupied" in w for w in mt_audit.warnings)


def test_studiopro_output_paths_and_self_overwrite_guard(tmp_path: Path) -> None:
    proc = StudioProDawProcessor(is_blank_project=True)
    cfg = default_config()
    cfg["studiopro_project_dir"] = str(tmp_path)
    proc.configure(cfg)
    sess = SessionContext(tracks=[], config=cfg, project_name="My:Mix/v1")
    assert proc.default_output_path(sess) == os.path.join(str(tmp_path), "My_Mix_v1", "My_Mix_v1.song")
    assert proc.output_path_in_dir(str(tmp_path / "custom"), sess) == os.path.join(
        str(tmp_path / "custom"), "My_Mix_v1", "My_Mix_v1.song"
    )

    tpl = _build_rich_template(tmp_path / "MyTpl.song")
    tproc = StudioProDawProcessor(instance_id="studiopro_0", template_name="MyTpl", template_path=str(tpl))
    tproc.configure(cfg)
    sess.daw_state["studiopro_0"] = {"assignments": {"e1": "folder:1"}}
    res = tproc.transfer(sess, str(tpl))
    assert len(res) == 1 and not res[0].success and "preserve" in (res[0].error or "").lower()


def test_studiopro_blank_zero_donor_end_to_end_clip_gain_and_trim_modes(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr) / sr
    kick_wav = tmp_path / "Kick.wav"
    oh_wav = tmp_path / "OH.wav"
    _write_wav(kick_wav, 0.25 * np.sin(2 * np.pi * 80 * t), sr=sr)
    _write_wav(oh_wav, np.column_stack([0.2 * np.sin(2 * np.pi * 400 * t), 0.2 * np.cos(2 * np.pi * 400 * t)]), sr=sr)

    tc_k = _make_tc(kick_wav, gain_db=-4.5, group="Drums")
    tc_oh = _make_tc(oh_wav, gain_db=3.0, group="Drums")
    cfg = default_config()
    cfg["gui"] = {
        "groups": [{"name": "Drums", "color": "Red"}],
        "colors": [{"name": "Red", "argb": "#ffe53935"}],
    }
    cfg["studiopro_gain_mode"] = "clip_gain_and_fader"
    cfg["studiopro_trim_plugin"] = TRIM_PLUGIN_INPUT_FX
    cfg["studiopro_stage_bus_faders"] = True
    sess = SessionContext(tracks=[tc_k, tc_oh], output_tracks=[tc_k, tc_oh], config=cfg, project_name="BlankDemo")
    sess.transfer_manifest = [
        TransferEntry("e1", "Kick.wav", "Kick", "Drums"),
        TransferEntry("e2", "OH.wav", "OH", "Drums"),
    ]

    proc = StudioProDawProcessor(instance_id=BLANK_STUDIOPRO_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["folders"] if f["name"] == "Drums")
    sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["assignments"] = {"e1": drums_fid, "e2": drums_fid}

    dest_song = tmp_path / "out" / "BlankDemo" / "BlankDemo.song"
    results = proc.transfer(sess, str(dest_song))
    assert any(r.command.command_type == "save_project" and r.success for r in results)
    assert dest_song.is_file()
    assert (dest_song.parent / "Media" / "Kick.wav").is_file()
    assert (dest_song.parent / "Media" / "OH.wav").is_file()

    assert verify_song_archive(dest_song).is_valid
    song = songlib.SongSession.open(dest_song)
    assert song.info.sample_rate == 44100
    kick_trk = song.find_track("Kick")
    oh_trk = song.find_track("OH")
    assert kick_trk.parent_folder == "Drums" and oh_trk.parent_folder == "Drums"
    assert len(kick_trk.events) == 1 and kick_trk.events[0].gain_db == pytest.approx(-4.5, abs=0.05)
    assert song.find_channel("Kick").output_name == "Drums"
    assert song.find_channel("Kick").format == "Mono"
    assert song.find_channel("OH").format == "Stereo"
    assert song.find_channel("Drums").input_gain_db is not None
    assert "RecordUnit" not in songlib.lowlevel.SongBuffer.from_bytes(dest_song.read_bytes()).read_text("Devices/audiomixer.xml")
    assert song.info.transport is not None and song.info.transport.position_seconds == pytest.approx(0.0)


def test_studiopro_template_patching_nested_routing_pruning_mixtool_inplace_and_src(tmp_path: Path) -> None:
    tpl = _build_rich_template(tmp_path / "MixTpl.song", sr=48000, with_existing_audio=True)
    # 44.1 kHz incoming stem against populated 48 kHz template -> triggers Kaiser polyphase SRC
    sr_in = 44100
    t = np.arange(sr_in) / sr_in
    oh_wav = tmp_path / "OH_44k.wav"
    bass_wav = tmp_path / "Bass_48k.wav"
    _write_wav(oh_wav, np.column_stack([0.3 * np.sin(2 * np.pi * 220 * t), 0.3 * np.cos(2 * np.pi * 220 * t)]), sr=sr_in)
    _write_wav(bass_wav, 0.35 * np.sin(2 * np.pi * 90 * np.arange(48000) / 48000), sr=48000)

    tc_oh = _make_tc(oh_wav, gain_db=-2.0, group="Drums")
    tc_bass = _make_tc(bass_wav, gain_db=1.5, group="Bass")
    cfg = default_config()
    cfg["studiopro_gain_mode"] = "trim_and_fader"
    cfg["studiopro_insert_track_trim"] = True
    cfg["studiopro_trim_plugin"] = TRIM_PLUGIN_MIXTOOL
    cfg["studiopro_stage_bus_faders"] = True
    cfg["studiopro_remove_empty_folders"] = True
    sess = SessionContext(tracks=[tc_oh, tc_bass], output_tracks=[tc_oh, tc_bass], config=cfg, project_name="PatchedMix")
    sess.transfer_manifest = [
        TransferEntry("e1", "OH_44k.wav", "OH_L_R", "Drums"),
        TransferEntry("e2", "Bass_48k.wav", "BassDI", "Bass"),
    ]

    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="MixTpl", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["studiopro_0"]["folders"]
    oh_fid = next(f["id"] for f in folders if f["name"] == "Overheads")
    # Standalone Group buses stay out of fresh folder-template fetch unless preserved from saved assignments
    assert not any(f["name"] == "Bass" for f in folders)
    bass_ch_tpl = songlib.SongSession.open(tpl).find_channel("Bass")
    bass_fid = f"bus:{bass_ch_tpl.uid or bass_ch_tpl.index}"
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": oh_fid, "e2": bass_fid}
    proc.fetch(sess)
    assert any(f["id"] == bass_fid for f in sess.daw_state["studiopro_0"]["folders"])

    dest_song = tmp_path / "out" / "PatchedMix" / "PatchedMix.song"
    results = proc.transfer(sess, str(dest_song))
    assert any(r.command.command_type == "save_project" and r.success for r in results)

    # Staged OH_44k.wav was resampled cleanly to template's 48 kHz
    assert sf.info(dest_song.parent / "Media" / "OH_44k.wav").samplerate == 48000

    song = songlib.SongSession.open(dest_song)
    assert song.info.sample_rate == 48000
    # OH_L_R placed inside plain subfolder Overheads auto-routed to enclosing Bus Folder Drums!
    assert song.find_track("OH_L_R").parent_folder == "Overheads"
    assert song.find_channel("OH_L_R").output_name == "Drums"
    assert song.find_track("Overheads").expanded is True
    assert song.find_channel("BassDI").output_name == "Bass"
    # Existing Mixtool on Drums updated in-place (still 1 Mixtool, not duplicated!)
    drums_inserts = [ins for ins in song.find_channel("Drums").inserts if not ins.post_fader]
    assert len(drums_inserts) == 1 and drums_inserts[0].name == "Mixtool"
    # Track Slot 1 Mixtool present on OH_L_R and BassDI
    assert song.find_channel("OH_L_R").inserts[0].name == "Mixtool"
    # Empty UnusedFolder, its bus, and UnusedVCA were pruned
    assert not any(t.name == "UnusedFolder" for t in song.tracks)
    assert not any(c.label == "UnusedFolder" for c in song.channels)
    assert not any(c.label == "UnusedVCA" for c in song.channels)


def test_studiopro_strip_silence_subclips_deduplication_and_skip_empty(tmp_path: Path) -> None:
    sr = 48000
    phrase = 0.4 * np.sin(2 * np.pi * 300 * np.arange(sr // 2) / sr)
    silence = np.zeros(sr * 2, dtype=np.float32)
    vox = np.concatenate([phrase, silence, phrase]).astype(np.float32)
    vox_wav = tmp_path / "LeadVox.wav"
    silent_wav = tmp_path / "GhostMic.wav"
    _write_wav(vox_wav, vox, sr=sr)
    _write_wav(silent_wav, np.zeros(sr, dtype=np.float32), sr=sr)

    tc_v = _make_tc(vox_wav, gain_db=-3.0, group="Vocals")
    tc_s = _make_tc(silent_wav, gain_db=0.0, group="Vocals")
    cfg = default_config()
    cfg["studiopro_strip_scope"] = STRIP_SCOPE_ALL_TRACKS
    cfg["studiopro_strip_threshold_db"] = -40.0
    cfg["studiopro_strip_min_duration_ms"] = 500
    cfg["studiopro_strip_start_pad_ms"] = 20
    cfg["studiopro_strip_end_pad_ms"] = 50
    cfg["studiopro_strip_micro_fade_ms"] = 5.0
    cfg["studiopro_strip_all_silent_policy"] = STRIP_ALL_SILENT_SKIP_EMPTY
    sess = SessionContext(tracks=[tc_v, tc_s], output_tracks=[tc_v, tc_s], config=cfg, project_name="StripTest")
    sess.transfer_manifest = [
        TransferEntry("e1", "LeadVox.wav", "LeadVox", "Vocals"),
        TransferEntry("e2", "LeadVox.wav", "LeadVox_Dbl", "Vocals"),
        TransferEntry("e3", "GhostMic.wav", "GhostMic", "Vocals"),
    ]

    proc = StudioProDawProcessor(instance_id=BLANK_STUDIOPRO_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    vox_fid = sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["folders"][0]["id"]
    sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["assignments"] = {"e1": vox_fid, "e2": vox_fid, "e3": vox_fid}

    dest_song = tmp_path / "StripTest" / "StripTest.song"
    results = proc.transfer(sess, str(dest_song))
    assert any(r.command.command_type == "save_project" and r.success for r in results)

    # N:1 deduplication: LeadVox.wav staged once; silent GhostMic.wav omitted from Media/
    assert (dest_song.parent / "Media" / "LeadVox.wav").is_file()
    assert not (dest_song.parent / "Media" / "GhostMic.wav").exists()

    song = songlib.SongSession.open(dest_song)
    vox_trk = song.find_track("LeadVox")
    assert len(vox_trk.events) == 2
    assert vox_trk.events[0].gain_db == pytest.approx(-3.0, abs=0.05)
    assert vox_trk.events[0].fade_out_seconds is not None and vox_trk.events[0].fade_out_seconds > 0.0
    assert vox_trk.events[1].fade_in_seconds is not None and vox_trk.events[1].fade_in_seconds > 0.0
    assert len(song.find_track("GhostMic").events) == 0
    # Single deduplicated AudioClip in mediapool with useCount == 4 (2 events x 2 tracks)
    assert len(song.media) == 1 and song.media[0].use_count == 4


def test_studiopro_batch_mode_blocks_existing_project_and_preserves_files(tmp_path: Path) -> None:
    wav = tmp_path / "Kick.wav"
    _write_wav(wav, 0.2 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_tc(wav, gain_db=0.0, group="Drums")
    cfg = default_config()
    cfg["_batch_transfer"] = True
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="BatchSong")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Drums")]
    proc = StudioProDawProcessor(instance_id=BLANK_STUDIOPRO_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    fid = sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["folders"][0]["id"]
    sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["assignments"] = {"e1": fid}

    existing_dir = tmp_path / "BatchSong"
    existing_dir.mkdir()
    sentinel = existing_dir / "keep_me.txt"
    sentinel.write_text("original", encoding="utf-8")

    results = proc.transfer(sess, str(existing_dir / "BatchSong.song"))
    assert results and not any(r.success for r in results)
    assert sentinel.read_text(encoding="utf-8") == "original"


def test_studiopro_transfer_protects_template_sibling_ancestor_dir_path_and_regular_file(tmp_path: Path) -> None:
    tpl_sub = tmp_path / "Templates" / "Sub"
    tpl_sub.mkdir(parents=True)
    tpl = _build_rich_template(tpl_sub / "MixTpl.song")
    wav = tmp_path / "Kick.wav"
    _write_wav(wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_tc(wav, gain_db=0.0, group="Drums")
    cfg = default_config()
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="SafeSong")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Drums")]

    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="MixTpl", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state["studiopro_0"]["folders"] if f["name"] == "Drums")
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": drums_fid}

    # Same directory with different .song name and ancestor directory must both be blocked; template survives
    r_sib = proc.transfer(sess, str(tpl_sub / "NewSong.song"))
    assert r_sib and not any(r.success for r in r_sib) and tpl.is_file()
    r_anc = proc.transfer(sess, str(tmp_path / "Templates" / "NewSong.song"))
    assert r_anc and not any(r.success for r in r_anc) and tpl.is_file()

    # Existing regular file at dest_dir is rejected without deleting it
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("keep", encoding="utf-8")
    r_file = proc.transfer(sess, str(reg_file / "SafeSong.song"))
    assert r_file and not any(r.success for r in r_file) and reg_file.read_text(encoding="utf-8") == "keep"

    # Directory-only output_path nests into <dir>/<stem>/<stem>.song without wiping sibling files
    out_parent = tmp_path / "Exports"
    out_parent.mkdir()
    sibling = out_parent / "keep_sibling.txt"
    sibling.write_text("intact", encoding="utf-8")
    r_dir = proc.transfer(sess, str(out_parent))
    assert any(r.command.command_type == "save_project" and r.success for r in r_dir)
    assert sibling.read_text(encoding="utf-8") == "intact"
    assert (out_parent / "SafeSong" / "SafeSong.song").is_file()


def test_studiopro_template_renamed_main_duplicate_subfolders_and_cycle_guard(tmp_path: Path) -> None:
    tpl_path = tmp_path / "DupFoldersMainOut.song"
    b = songlib.SongSessionBuilder(title="DupFolders")
    b.add_bus_folder("Drums", output_name="Main")
    b.add_folder("Perc", parent_folder="Drums", expanded=False)
    b.add_bus_folder("Synth", output_name="Main")
    b.add_folder("Perc", parent_folder="Synth", expanded=False)
    b.add_folder("PlainTop", expanded=False)
    raw = b.to_bytes()
    # Rename AudioOutputChannel "Main" -> "Main Out" everywhere in audiomixer.xml
    buf = songlib.lowlevel.SongBuffer.from_bytes(raw)
    mixer_xml = buf.read_text("Devices/audiomixer.xml").replace('name="Main" label="Main"', 'name="Main Out" label="Main Out"')
    mixer_xml = mixer_xml.replace('friendlyName="Main"', 'friendlyName="Main Out"')
    buf.write_text("Devices/audiomixer.xml", mixer_xml)
    tpl_path.write_bytes(buf.to_bytes())

    wav1, wav2 = tmp_path / "SynthPerc.wav", tmp_path / "Plain.wav"
    _write_wav(wav1, 0.25 * np.sin(2 * np.pi * 200 * np.arange(48000) / 48000))
    _write_wav(wav2, 0.25 * np.sin(2 * np.pi * 300 * np.arange(48000) / 48000))
    tc1, tc2 = _make_tc(wav1, gain_db=0.0, group="Synth"), _make_tc(wav2, gain_db=0.0, group="FX")
    cfg = default_config()
    sess = SessionContext(tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=cfg, project_name="DupResult")
    sess.transfer_manifest = [
        TransferEntry("e1", "SynthPerc.wav", "SynthPerc", "Synth"),
        TransferEntry("e2", "Plain.wav", "PlainTrk", "FX"),
    ]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="Dup", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["studiopro_0"]["folders"]
    synth_perc = next(f for f in folders if f["name"] == "Perc" and f["bus_name"] == "Synth")
    plain_top = next(f for f in folders if f["name"] == "PlainTop")
    # Inject a cyclic dummy folder entry to verify cycle guard cannot hang
    folders.append({"id": "folder:cycA", "name": "CycA", "parent_id": "folder:cycB"})
    folders.append({"id": "folder:cycB", "name": "CycB", "parent_id": "folder:cycA"})
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": synth_perc["id"], "e2": plain_top["id"]}

    dest = tmp_path / "out" / "DupResult" / "DupResult.song"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    song = songlib.SongSession.open(dest)
    sp_trk = song.find_track("SynthPerc")
    assert sp_trk.parent_folder_id == synth_perc["track_id"]
    assert song.find_channel("SynthPerc").output_name == "Synth"
    assert song.find_channel("PlainTrk").output_name == "Main Out"
    # Drums/Perc was empty and pruned while Synth/Perc was kept and expanded
    perc_folders = [t for t in song.tracks if t.tag == "FolderTrack" and t.name == "Perc"]
    assert len(perc_folders) == 1 and perc_folders[0].track_id == synth_perc["track_id"]
    assert perc_folders[0].expanded is True


def test_studiopro_blank_main_group_disambiguates_and_preserves_bus_routing(tmp_path: Path) -> None:
    wav1, wav2 = tmp_path / "Vox1.wav", tmp_path / "Vox2.wav"
    _write_wav(wav1, 0.3 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000))
    _write_wav(wav2, 0.3 * np.sin(2 * np.pi * 330 * np.arange(48000) / 48000))
    tc1, tc2 = _make_tc(wav1, gain_db=0.0, group="Main"), _make_tc(wav2, gain_db=0.0, group="Main")
    cfg = default_config()
    cfg["gui"] = {"groups": [{"name": "Main", "color": "Blue"}], "colors": [{"name": "Blue", "argb": "#ff2288ff"}]}
    sess = SessionContext(tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=cfg, project_name="MainGroup")
    sess.transfer_manifest = [
        TransferEntry("e1", "Vox1.wav", "Vox1", "Main"),
        TransferEntry("e2", "Vox2.wav", "Vox2", "Main"),
    ]
    proc = StudioProDawProcessor(instance_id=BLANK_STUDIOPRO_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    main_fid = sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["folders"][0]["id"]
    sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["assignments"] = {"e1": main_fid, "e2": main_fid}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    assert "Main" in graph.nodes and graph.nodes["Main"].track_type == "Master"
    assert "Main (Bus)" in graph.nodes and graph.nodes["Main (Bus)"].track_type == "RoutingFolder"

    dest = tmp_path / "out" / "MainGroup" / "MainGroup.song"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    song = songlib.SongSession.open(dest)
    bus_ch = song.find_channel("Main (Bus)")
    assert bus_ch.kind == "AudioGroupChannel"
    assert song.find_channel("Vox1").output_id is not None and bus_ch.uid in song.find_channel("Vox1").output_id


def test_studiopro_float32_src_preserves_overs_template_media_length_and_mixtool_failure(tmp_path: Path) -> None:
    # 1. 32-bit float WAV with >0 dBFS overs resamples to 32-bit FLOAT without clipping
    sr_in = 44100
    hot_sig = (1.5 * np.sin(2 * np.pi * 100 * np.arange(sr_in) / sr_in)).astype(np.float32)
    hot_wav = tmp_path / "HotFloat.wav"
    sf.write(hot_wav, hot_sig, sr_in, format="WAV", subtype="FLOAT")
    staged = stage_studiopro_wav(
        hot_wav, tmp_path / "s_media", tmp_path / "f_media",
        target_sr=48000, target_bit_depth=24, used_names_lc=set(), staged_by_src={},
    )
    assert staged.converted and staged.bit_depth == 32 and staged.clipped_peak == 0.0
    assert sf.info(staged.staged_path).subtype == "FLOAT"
    data_out, _ = sf.read(staged.staged_path, dtype="float32")
    assert float(np.max(np.abs(data_out))) > 1.4

    # 2. Contained strip-silence span preserves outer fade-out duration
    sr_res = StripSilenceResult(
        regions=(
            StripRegion(start_sample=48000, end_sample=384000, fade_in_samples=480, fade_out_samples=960),
            StripRegion(start_sample=96000, end_sample=240000, fade_in_samples=144, fade_out_samples=144),
        ),
        total_samples=480000,
        kept_samples=336000,
        stripped_ratio=0.3,
        all_below_threshold=False,
        kept_whole_fallback=False,
    )
    dummy_staged = StagedStudioProWav("Media/x.wav", tmp_path / "x.wav", tmp_path / "x.wav", 1, 480000, 48000, 48000, 24, False)
    spans = _normalize_strip_spans_seconds(sr_res, dummy_staged)
    assert len(spans) == 1 and spans[0][1] == pytest.approx(8.0) and spans[0][3] == pytest.approx(0.02)

    # 3. extend_song_length_seconds extends Root/@length, End marker, and metainfo Media:Length
    b = songlib.SongSessionBuilder(title="LenCheck", tempo_bpm=120.0)
    b.add_bus_folder("Drums", inserts=(build_mixtool_insert_spec(0.0),))
    raw_bytes = b.to_bytes()
    ext_bytes = extend_song_length_seconds(raw_bytes, 360.0, tempo_bpm=120.0)
    ext_song = songlib.SongSession.from_bytes(ext_bytes)
    assert ext_song.info.length_seconds is not None and ext_song.info.length_seconds >= 360.0

    # 4. Valid in-place Mixtool update flips dirty="0" -> dirty="1"; missing .fxpreset reports applied=False and skips fader shift
    zero_buf = songlib.lowlevel.SongBuffer.from_bytes(ext_bytes)
    zero_xml = zero_buf.read_text("Devices/audiomixer.xml").replace('dirty="1"', 'dirty="0"')
    assert 'dirty="1"' not in zero_xml
    zero_buf.write_text("Devices/audiomixer.xml", zero_xml)
    zero_bytes = zero_buf.to_bytes()
    zero_song = songlib.SongSession.from_bytes(zero_bytes)
    uid_map = {"Drums": zero_song.find_channel("Drums").uid}
    ok_bytes, ok_tlog, ok_flog = apply_studiopro_bus_and_leaf_staging(
        zero_bytes, zero_song, uid_map,
        recommended_trims={"Drums": -3.5}, recommended_faders={"Drums": 3.5}, leaf_fader_updates={},
        trim_plugin=TRIM_PLUGIN_MIXTOOL,
    )
    assert ok_tlog[0][2] is True and ok_flog == [("Drums", 3.5)]
    assert 'dirty="1"' in songlib.lowlevel.SongBuffer.from_bytes(ok_bytes).read_text("Devices/audiomixer.xml")

    bad_buf = songlib.lowlevel.SongBuffer.from_bytes(ext_bytes)
    ppath = ext_song.find_channel("Drums").inserts[0].preset_path
    assert ppath is not None
    bad_buf.remove_entry(ppath)
    bad_bytes = bad_buf.to_bytes()
    _upd, fail_tlog, fail_flog = apply_studiopro_bus_and_leaf_staging(
        bad_bytes, songlib.SongSession.from_bytes(bad_bytes), uid_map,
        recommended_trims={"Drums": -3.5}, recommended_faders={"Drums": 3.5}, leaf_fader_updates={},
        trim_plugin=TRIM_PLUGIN_MIXTOOL,
    )
    assert fail_tlog[0][2] is False and fail_flog == []

    # 5. Populated template copies pre-existing template Media/ files and relinks them into exported Media/
    tpl_dir = tmp_path / "PopTplDir"
    (tpl_dir / "Media").mkdir(parents=True)
    _write_wav(tpl_dir / "Media" / "ref_loop.wav", np.column_stack([np.zeros(48000), np.zeros(48000)]), sr=48000)
    tpl_file = _build_rich_template(tpl_dir / "PopTpl.song", sr=48000, with_existing_audio=True)
    tc_hot = _make_tc(hot_wav, gain_db=0.0, group="Drums")
    cfg = default_config()
    sess = SessionContext(tracks=[tc_hot], output_tracks=[tc_hot], config=cfg, project_name="PopOut")
    sess.transfer_manifest = [TransferEntry("e1", hot_wav.name, "HotTrk", "Drums")]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="PopTpl", template_path=str(tpl_file))
    proc.configure(cfg)
    proc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state["studiopro_0"]["folders"] if f["name"] == "Drums")
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": drums_fid}
    out_song = tmp_path / "out_pop" / "PopOut" / "PopOut.song"
    res = proc.transfer(sess, str(out_song))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    assert (out_song.parent / "Media" / "ref_loop.wav").is_file()
    exported = songlib.SongSession.open(out_song)
    ref_clip = next(m for m in exported.media if "ref_loop.wav" in (m.file_path or ""))
    assert str(out_song.parent / "Media" / "ref_loop.wav").replace("\\", "/").lower() in ref_clip.file_path.replace("\\", "/").lower()


def test_studiopro_duplicate_bus_folders_prune_empty_bus_and_dedup_template_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tpl_dir = tmp_path / "TplDupBus"
    (tpl_dir / "Media").mkdir(parents=True)
    tpl_wav = tpl_dir / "Media" / "ref_loop.wav"
    _write_wav(tpl_wav, np.full((48000, 2), 0.25, dtype=np.float32), sr=48000)
    # Decoy file under process CWD to confirm relative template paths resolve against tpl_dir, never CWD
    cwd_dir = tmp_path / "FakeCwd"
    (cwd_dir / "Media").mkdir(parents=True)
    _write_wav(cwd_dir / "Media" / "ref_loop.wav", np.full((48000, 2), -0.9, dtype=np.float32), sr=48000)

    tpl_path = tpl_dir / "DupBus.song"
    b = songlib.SongSessionBuilder(title="DupBus", sample_rate=48000, bit_depth=24)
    b.add_bus_folder("Drums", output_name="Main")
    b.add_bus_folder("Drums", output_name="Main")
    clip1 = songlib.SongClipSpec(
        name="RefA", file_path="Media/ref_loop.wav", start_seconds=0.0, length_seconds=1.0,
        sample_rate=48000, bit_depth=24, channels=2, frame_count=48000,
    )
    clip2 = songlib.SongClipSpec(
        name="RefB", file_path="./Media/ref_loop.wav", start_seconds=1.0, length_seconds=1.0,
        sample_rate=48000, bit_depth=24, channels=2, frame_count=48000,
    )
    b.add_audio_track("RefA", format="Stereo", output_name="Main", clips=(clip1,))
    b.add_audio_track("RefB", format="Stereo", output_name="Main", clips=(clip2,))
    b.save(tpl_path)

    kick_wav = tmp_path / "Kick.wav"
    _write_wav(kick_wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_tc(kick_wav, gain_db=0.0, group="Drums")
    cfg = default_config()
    cfg["studiopro_remove_empty_folders"] = True
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="DupBusOut")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Drums")]

    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="DupBus", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    drums_folders = [f for f in sess.daw_state["studiopro_0"]["folders"] if f["name"] == "Drums"]
    assert len(drums_folders) == 2
    second_drums = drums_folders[1]
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": second_drums["id"]}

    monkeypatch.chdir(cwd_dir)
    out_song = tmp_path / "out_dup_bus" / "DupBusOut" / "DupBusOut.song"
    res = proc.transfer(sess, str(out_song))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    exported = songlib.SongSession.open(out_song)
    drums_buses = [c for c in exported.channels if c.kind == "AudioGroupChannel" and (c.label or c.name) == "Drums"]
    assert len(drums_buses) == 1 and drums_buses[0].uid == second_drums["bus_channel_uid"]
    kick_ch = exported.find_channel("Kick")
    assert kick_ch.output_id is not None and second_drums["bus_channel_uid"] in kick_ch.output_id
    # Shared template WAV was copied once from tpl_dir (peak +0.25, not CWD -0.9) without ref_loop_2.wav
    media_files = sorted(p.name for p in (out_song.parent / "Media").glob("ref_loop*.wav"))
    assert media_files == ["ref_loop.wav"]
    ref_data, _ = sf.read(out_song.parent / "Media" / "ref_loop.wav", dtype="float32")
    assert float(np.mean(ref_data)) > 0.2


def test_studiopro_prune_preserves_fx_automation_folders_and_cleans_pruned_vca_lanes() -> None:
    from sessionpreplib.daw_processors.studiopro_writer import prune_empty_folders_and_vcas_exact

    b = songlib.SongSessionBuilder(title="AutoPrune", sample_rate=48000, bit_depth=24)
    b.add_folder("KIK", bus_channel=songlib.SongChannelSpec(name="KIK", kind="AudioGroupChannel", group_name="AudioGroup", output_name="Main", vca_parent="KIK-VCA"))
    b.add_audio_track("Kick", parent_folder="KIK", output_name="KIK")
    b.add_folder("BRS", bus_channel=songlib.SongChannelSpec(name="BRS", kind="AudioGroupChannel", group_name="AudioGroup", output_name="Main", vca_parent="BRS-VCA"))
    b.add_bus_folder("FXRV", output_name="Main")
    b.add_bus("RV-CLS", kind="AudioEffectChannel", output_name="FXRV")
    b.add_vca("KIK-VCA")
    b.add_vca("BRS-VCA")
    raw = b.to_bytes()

    parsed = songlib.SongSession.from_bytes(raw)
    ch_uid = {(c.label or c.name): c.uid for c in parsed.channels if c.uid}
    fld_tid = {t.name: t.track_id for t in parsed.tracks if t.tag == "FolderTrack" and t.track_id}
    buf = songlib.lowlevel.SongBuffer.from_bytes(raw)
    song_xml = buf.read_text("Song/song.xml")
    auto_xml = (
        f'\t\t\t<AutomationTrack version="1" trackID="{{11111111-1111-1111-1111-111111111111}}" '
        f'parentFolder="{fld_tid["KIK"]}" timeFormat="2" name="KIK-VCA">\r\n'
        f'\t\t\t\t<Attributes x:id="AutomationRegionList" focusRegion="0" visible="0">\r\n'
        f'\t\t\t\t\t<AutomationRegion title="Volume" identity="param:///AudioMixer/{ch_uid["KIK-VCA"]}/volume" metaIdentity="AudioVCAChannel/volume">\r\n'
        f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/KIK-VCA/Volume.envelopex"/>\r\n'
        f'\t\t\t\t\t</AutomationRegion>\r\n\t\t\t\t</Attributes>\r\n\t\t\t</AutomationTrack>\r\n'
        f'\t\t\t<AutomationTrack version="1" trackID="{{22222222-2222-2222-2222-222222222222}}" '
        f'parentFolder="{fld_tid["BRS"]}" timeFormat="2" name="BRS-VCA">\r\n'
        f'\t\t\t\t<Attributes x:id="AutomationRegionList" focusRegion="0" visible="0">\r\n'
        f'\t\t\t\t\t<AutomationRegion title="Volume" identity="param:///AudioMixer/{ch_uid["BRS-VCA"]}/volume" metaIdentity="AudioVCAChannel/volume">\r\n'
        f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/BRS-VCA/Volume.envelopex"/>\r\n'
        f'\t\t\t\t\t</AutomationRegion>\r\n\t\t\t\t</Attributes>\r\n\t\t\t</AutomationTrack>\r\n'
        f'\t\t\t<AutomationTrack version="1" trackID="{{33333333-3333-3333-3333-333333333333}}" '
        f'parentFolder="{fld_tid["FXRV"]}" timeFormat="2" name="RV-CLS">\r\n'
        f'\t\t\t\t<Attributes x:id="AutomationRegionList" focusRegion="0" visible="0">\r\n'
        f'\t\t\t\t\t<AutomationRegion title="Volume" identity="param:///AudioMixer/{ch_uid["RV-CLS"]}/volume" metaIdentity="AudioEffectChannel/volume">\r\n'
        f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/RV-CLS/Volume.envelopex"/>\r\n'
        f'\t\t\t\t\t</AutomationRegion>\r\n\t\t\t\t</Attributes>\r\n\t\t\t</AutomationTrack>\r\n'
    )
    ins_at = song_xml.rfind("</List>")
    buf.write_text("Song/song.xml", song_xml[:ins_at] + auto_xml + song_xml[ins_at:])
    for rel in ("Envelopes/KIK-VCA/Volume.envelopex", "Envelopes/BRS-VCA/Volume.envelopex", "Envelopes/RV-CLS/Volume.envelopex"):
        buf.write_bytes(rel, b"{i\x06events[]}")

    pruned_bytes, folders_pruned, vcas_pruned = prune_empty_folders_and_vcas_exact(buf.to_bytes())
    assert folders_pruned == 1 and vcas_pruned == 1
    out = songlib.SongSession.from_bytes(pruned_bytes)
    assert [t.name for t in out.tracks if t.tag == "FolderTrack"] == ["KIK", "FXRV"]
    assert [t.name for t in out.tracks if t.tag == "AutomationTrack"] == ["KIK-VCA", "RV-CLS"]
    out_buf = songlib.lowlevel.SongBuffer.from_bytes(pruned_bytes)
    assert out_buf.has_entry("Envelopes/KIK-VCA/Volume.envelopex")
    assert out_buf.has_entry("Envelopes/RV-CLS/Volume.envelopex")
    assert not out_buf.has_entry("Envelopes/BRS-VCA/Volume.envelopex")
    assert "__sp_keep_folder__" not in out_buf.read_text("Song/song.xml")


def test_studiopro_spaced_project_and_media_paths_unencoded_and_relink_clean(tmp_path: Path) -> None:
    tpl = _build_rich_template(tmp_path / "My Mix Template.song")
    src_dir = tmp_path / "My Mix Stems Source"
    src_dir.mkdir()
    wav1 = src_dir / "Bass drum_01.wav"
    wav2 = src_dir / "Lead Vox copy _01.wav"
    _write_wav(wav1, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    _write_wav(wav2, 0.25 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000))
    tc1, tc2 = _make_tc(wav1, gain_db=0.0, group="Drums"), _make_tc(wav2, gain_db=0.0, group="VOX")

    # 1) Template mode into a project folder whose name contains spaces
    cfg = default_config()
    sess = SessionContext(tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=cfg, project_name="My Mix Stems")
    sess.transfer_manifest = [
        TransferEntry("e1", wav1.name, "Bass drum_01", "Drums"),
        TransferEntry("e2", wav2.name, "Lead Vox copy _01", "VOX"),
    ]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="My Mix Template", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state["studiopro_0"]["folders"] if f["name"] == "Drums")
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": drums_fid, "e2": drums_fid}

    out_parent = tmp_path / "Output Studio Pro"
    res = proc.transfer(sess, str(out_parent))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    tpl_song = out_parent / "My Mix Stems" / "My Mix Stems.song"
    raw_mp = songlib.lowlevel.SongBuffer.from_bytes(tpl_song.read_bytes()).read_text("Song/mediapool.xml")
    assert "%20" not in raw_mp
    assert "My Mix Stems/Media/Bass drum_01.wav" in raw_mp
    assert "My Mix Stems/Media/Lead Vox copy _01.wav" in raw_mp
    assert "My Mix Stems/My Mix Stems.song" in raw_mp
    rep = songlib.relink_check(songlib.SongSession.open(tpl_song))
    assert rep.total_clips == 2 and rep.resolved_count == 2 and rep.missing_count == 0 and rep.external_count == 0

    # 2) Blank project mode into a project folder with spaces
    blank_sess = SessionContext(
        tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=default_config(), project_name="My Mix Blank"
    )
    blank_sess.transfer_manifest = [
        TransferEntry("e1", wav1.name, "Bass drum_01", "Drums"),
        TransferEntry("e2", wav2.name, "Lead Vox copy _01", "VOX"),
    ]
    blank_proc = StudioProDawProcessor(instance_id=BLANK_STUDIOPRO_INSTANCE_ID, is_blank_project=True)
    blank_proc.configure(blank_sess.config)
    blank_proc.fetch(blank_sess)
    blank_fid = blank_sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["folders"][0]["id"]
    blank_sess.daw_state[BLANK_STUDIOPRO_INSTANCE_ID]["assignments"] = {"e1": blank_fid, "e2": blank_fid}

    res_blank = blank_proc.transfer(blank_sess, str(out_parent))
    assert any(r.command.command_type == "save_project" and r.success for r in res_blank)
    blank_song = out_parent / "My Mix Blank" / "My Mix Blank.song"
    blank_mp = songlib.lowlevel.SongBuffer.from_bytes(blank_song.read_bytes()).read_text("Song/mediapool.xml")
    assert "%20" not in blank_mp
    assert "My Mix Blank/Media/Bass drum_01.wav" in blank_mp
    assert "My Mix Blank/Media/Lead Vox copy _01.wav" in blank_mp
    assert "My Mix Blank/My Mix Blank.song" in blank_mp
    blank_rep = songlib.relink_check(songlib.SongSession.open(blank_song))
    assert blank_rep.total_clips == 2 and blank_rep.resolved_count == 2 and blank_rep.missing_count == 0 and blank_rep.external_count == 0


def _inject_studiopro_vca_auto_lanes(raw: bytes, folder_vca_pairs: list[tuple[str, str]]) -> bytes:
    parsed = songlib.SongSession.from_bytes(raw)
    ch_uid = {(c.label or c.name): c.uid for c in parsed.channels if c.uid}
    fld_tid = {t.name: t.track_id for t in parsed.tracks if t.tag == "FolderTrack" and t.track_id}
    buf = songlib.lowlevel.SongBuffer.from_bytes(raw)
    song_xml = buf.read_text("Song/song.xml")
    blocks: list[str] = []
    for idx, (fname, vname) in enumerate(folder_vca_pairs, 1):
        blocks.append(
            f'\t\t\t<AutomationTrack version="1" trackID="{{11111111-1111-1111-1111-1111111111{idx:02d}}}" '
            f'parentFolder="{fld_tid[fname]}" timeFormat="2" name="{vname}">\r\n'
            f'\t\t\t\t<Attributes x:id="AutomationRegionList" focusRegion="0" visible="0">\r\n'
            f'\t\t\t\t\t<AutomationRegion title="Volume" identity="param:///AudioMixer/{ch_uid[vname]}/volume" metaIdentity="AudioVCAChannel/volume"/>\r\n'
            f'\t\t\t\t</Attributes>\r\n\t\t\t</AutomationTrack>\r\n'
        )
    ins_at = song_xml.rfind("</List>")
    buf.write_text("Song/song.xml", song_xml[:ins_at] + "".join(blocks) + song_xml[ins_at:])
    return buf.to_bytes()


def test_studiopro_leaf_vca_linking_structural_and_name_fallback_with_toggle_and_prune(tmp_path: Path) -> None:
    b = songlib.SongSessionBuilder(title="LeafVcaTpl", sample_rate=48000, bit_depth=24)
    b.add_vca("ALL-VCA")
    b.add_vca("DRM-VCA", vca_parent="ALL-VCA")
    b.add_vca("FX-VCA", vca_parent="ALL-VCA")
    b.add_vca("KIK-VCA", vca_parent="DRM-VCA")
    b.add_vca("SNR-VCA", vca_parent="DRM-VCA")
    b.add_vca("VOX-VCA", vca_parent="ALL-VCA")
    b.add_bus_folder("KIK", output_name="Main")
    b.add_bus_folder("SNR", output_name="Main")
    b.add_bus_folder("VOX", output_name="Main")
    b.add_bus("REV-1", kind="AudioEffectChannel", output_name="Main", vca_parent="FX-VCA")
    tpl = tmp_path / "leaf_vca.song"
    tpl.write_bytes(_inject_studiopro_vca_auto_lanes(b.to_bytes(), [("KIK", "KIK-VCA"), ("SNR", "SNR-VCA")]))

    wav_k, wav_v = tmp_path / "Kick.wav", tmp_path / "LeadVox.wav"
    tone = 0.25 * np.sin(2 * np.pi * 110 * np.arange(48000) / 48000)
    _write_wav(wav_k, tone)
    _write_wav(wav_v, tone)
    tc_k, tc_v = _make_tc(wav_k, gain_db=0.0, group="Drums"), _make_tc(wav_v, gain_db=0.0, group="VOX")

    def _run_export(link_vcas: bool, prune: bool, tag: str) -> tuple[songlib.SongSession, list]:
        cfg = default_config()
        cfg["studiopro_link_template_vcas"] = link_vcas
        cfg["studiopro_remove_empty_folders"] = prune
        sess = SessionContext(tracks=[tc_k, tc_v], output_tracks=[tc_k, tc_v], config=cfg, project_name=tag)
        sess.transfer_manifest = [
            TransferEntry("e1", wav_k.name, "Kick", "Drums"),
            TransferEntry("e2", wav_v.name, "LeadVox", "VOX"),
        ]
        proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="Leaf", template_path=str(tpl))
        proc.configure(cfg)
        proc.fetch(sess)
        fids = {f["name"]: f["id"] for f in sess.daw_state["studiopro_0"]["folders"]}
        sess.daw_state["studiopro_0"]["assignments"] = {"e1": fids["KIK"], "e2": fids["VOX"]}
        out_song = tmp_path / tag / f"{tag}.song"
        res = proc.transfer(sess, str(out_song))
        assert any(r.command.command_type == "save_project" and r.success for r in res)
        return songlib.SongSession.open(out_song), res

    exp_on, res_on = _run_export(True, True, "VcaOn")
    assert exp_on.find_channel("Kick").vca_parent == "KIK-VCA"
    assert exp_on.find_channel("LeadVox").vca_parent == "VOX-VCA"
    assert exp_on.find_channel("KIK").vca_parent is None
    assert exp_on.find_channel("VOX").vca_parent is None
    assert sorted(c.label or c.name for c in exp_on.channels if c.kind == "AudioVCAChannel") == [
        "ALL-VCA", "DRM-VCA", "FX-VCA", "KIK-VCA", "VOX-VCA",
    ]
    assert {r.command.target for r in res_on if r.command.command_type == "link_vca" and r.success} == {"KIK-VCA", "VOX-VCA"}

    exp_off_prune, res_off = _run_export(False, True, "VcaOffPrune")
    assert exp_off_prune.find_channel("Kick").vca_parent is None
    assert exp_off_prune.find_channel("LeadVox").vca_parent is None
    assert not any(r.command.command_type == "link_vca" for r in res_off)
    assert sorted(c.label or c.name for c in exp_off_prune.channels if c.kind == "AudioVCAChannel") == ["ALL-VCA", "FX-VCA"]

    exp_off_keep, _ = _run_export(False, False, "VcaOffKeep")
    assert exp_off_keep.find_channel("Kick").vca_parent is None
    assert len([c for c in exp_off_keep.channels if c.kind == "AudioVCAChannel"]) == 6


def test_studiopro_leaf_vca_double_gain_guard_and_non_unity_preview_parity(tmp_path: Path) -> None:
    b = songlib.SongSessionBuilder(title="GuardAndParity", sample_rate=48000, bit_depth=24)
    b.add_vca("DRM-VCA", volume_db=-2.0)
    b.add_vca("KIK-VCA", volume_db=-3.0, vca_parent="DRM-VCA")
    b.add_vca("BASS-VCA", volume_db=-2.0)
    b.add_vca("MUS-VCA", volume_db=-1.5)
    b.add_vca("GTR-VCA", volume_db=-1.0, vca_parent="MUS-VCA")
    b.add_bus("cMUS", kind="AudioGroupChannel", output_name="Main", vca_parent="MUS-VCA")
    b.add_bus_folder("KIK", output_name="Main")
    b.add_folder("BASS", bus_channel=songlib.SongChannelSpec(name="BASS", kind="AudioGroupChannel", group_name="AudioGroup", output_name="Main", vca_parent="BASS-VCA"))
    b.add_bus_folder("GTR", output_name="cMUS")
    tpl = tmp_path / "guard_parity.song"
    tpl.write_bytes(_inject_studiopro_vca_auto_lanes(b.to_bytes(), [("KIK", "KIK-VCA"), ("BASS", "BASS-VCA"), ("GTR", "GTR-VCA")]))

    tone = 0.2 * np.sin(2 * np.pi * 120 * np.arange(48000) / 48000)
    wavs = [tmp_path / n for n in ("Kick_In.wav", "Bass_In.wav", "Gtr_In.wav")]
    for w in wavs:
        _write_wav(w, tone)
    tcs = [_make_tc(w, gain_db=0.0, group="Mix") for w in wavs]
    cfg = default_config()
    cfg["studiopro_link_template_vcas"] = True
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="ParityOut")
    sess.transfer_manifest = [
        TransferEntry("e1", "Kick_In.wav", "Kick_In", "Mix"),
        TransferEntry("e2", "Bass_In.wav", "Bass_In", "Mix"),
        TransferEntry("e3", "Gtr_In.wav", "Gtr_In", "Mix"),
    ]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="Guard", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    fids = {f["name"]: f["id"] for f in sess.daw_state["studiopro_0"]["folders"]}
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": fids["KIK"], "e2": fids["BASS"], "e3": fids["GTR"]}

    preview = proc.preview_signal_flow(sess)
    assert preview is not None
    assert preview.nodes["Kick_In"].vca_offset_db == pytest.approx(-5.0, abs=0.05)
    assert preview.nodes["Bass_In"].vca_offset_db == pytest.approx(0.0, abs=0.05)
    assert preview.nodes["Gtr_In"].vca_offset_db == pytest.approx(0.0, abs=0.05)

    out_song = tmp_path / "ParityOut" / "ParityOut.song"
    res = proc.transfer(sess, str(out_song))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    exp = songlib.SongSession.open(out_song)
    assert exp.find_channel("Kick_In").vca_parent == "KIK-VCA"
    assert exp.find_channel("Bass_In").vca_parent is None
    assert exp.find_channel("Gtr_In").vca_parent is None
    sf_exp = sess.daw_state["studiopro_0"]["signal_flow"]
    assert sf_exp["nodes"]["Kick_In"]["vca_offset_db"] == pytest.approx(preview.nodes["Kick_In"].vca_offset_db, abs=0.05)
    assert sf_exp["nodes"]["KIK"]["pre_insert_peak_db"] == pytest.approx(preview.nodes["KIK"].pre_insert_peak_db, abs=0.05)


def test_studiopro_vca_whitespace_label_super_vca_guard_output_uid_and_preexisting_track_topology(tmp_path: Path) -> None:
    """Whitespace VCA labels link safely, super-VCAs are not misbound, /Output UIDs resolve, and pre-existing slaved tracks survive."""
    from sessionpreplib.daw_processors.daw_topology_extractors import extract_studiopro_template_snapshot
    from sessionpreplib.daw_processors.studiopro_signal_flow import (
        discover_studiopro_folder_vcas,
        studiopro_vca_effective_state,
    )
    from sessionpreplib.daw_processors.template_topology import evaluate_template_topology

    b = songlib.SongSessionBuilder(title="SpVcaEdge", sample_rate=48000, bit_depth=24)
    b.add_vca("DRM-VCA", volume_db=-2.0)
    b.add_vca("KIK-VCA ", volume_db=-3.0, vca_parent="DRM-VCA")
    b.add_vca("DUP-VCA")
    b.add_vca("DUP-VCA")
    b.add_vca("PRE-VCA")
    b.add_bus_folder("DRM", output_name="Main")
    b.add_bus_folder("KIK", parent_folder="DRM", output_name="DRM")
    b.add_bus_folder("DUP", output_name="Main")
    b.add_bus_folder("PRE", output_name="Main")
    b.add_audio_track("ExistingLead", parent_folder="PRE", output_name="PRE", vca_parent="PRE-VCA")
    raw_bytes = _inject_studiopro_vca_auto_lanes(b.to_bytes(), [("KIK", "KIK-VCA "), ("DRM", "DRM-VCA")])
    tpl = tmp_path / "sp_vca_edge.song"
    tpl.write_bytes(raw_bytes)

    parsed = songlib.SongSession.open(tpl)
    # Verify super-VCA DRM-VCA is NOT bound as leaf VCA on DRM, DUP-VCA duplicate is skipped, and KIK-VCA  is bound
    from sessionpreplib.daw_processors.daw_topology_extractors import _sp_read_song_xml_if_present
    from sessionpreplib.daw_processors.studiopro_signal_flow import collect_studiopro_assignable_folders
    bindings = discover_studiopro_folder_vcas(parsed, _sp_read_song_xml_if_present(tpl))
    by_fname = {f["name"]: bindings.get(f["id"]) for f in collect_studiopro_assignable_folders(parsed)}
    assert by_fname["KIK"] is not None and by_fname["KIK"].vca_lookup_name == "KIK-VCA "
    assert by_fname["DRM"] is None
    assert by_fname["DUP"] is None

    # Verify /Output UID resolution even when friendlyName is stale/renamed
    drm_vca = parsed.find_channel("DRM-VCA")
    kik_vca = parsed.find_channel("KIK-VCA ")
    object.__setattr__(kik_vca, "vca_parent_id", f"{drm_vca.uid}/Output")
    object.__setattr__(kik_vca, "vca_parent", "StaleOldName")
    assert studiopro_vca_effective_state(parsed, kik_vca.uid) == (-5.0, False)

    # Verify transfer succeeds with whitespace-padded VCA label (no SongNotFoundError)
    wav = tmp_path / "Kick_In.wav"
    _write_wav(wav, 0.2 * np.sin(2 * np.pi * 120 * np.arange(48000) / 48000))
    tc = _make_tc(wav, gain_db=0.0, group="Drums")
    cfg = default_config()
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="SpEdgeOut")
    sess.transfer_manifest = [TransferEntry("e1", "Kick_In.wav", "Kick_In", "Drums")]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="Edge", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    fids = {f["name"]: f["id"] for f in sess.daw_state["studiopro_0"]["folders"]}
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": fids["KIK"]}
    out_song = tmp_path / "SpEdgeOut" / "SpEdgeOut.song"
    res = proc.transfer(sess, str(out_song))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    exp = songlib.SongSession.open(out_song)
    assert exp.find_channel("Kick_In").vca_parent == "KIK-VCA "

    # Verify pre-existing slaved track keeps PRE-VCA alive in topology preview even when link_template_vcas=False
    snap = extract_studiopro_template_snapshot(tpl)
    assert snap is not None
    plan_off = evaluate_template_topology(snap, {"e1": fids["KIK"]}, cleanup_enabled=True, link_template_vcas=False)
    assert "PRE-VCA" not in plan_off.orphan_vcas_pruned
    assert "KIK-VCA" in plan_off.orphan_vcas_pruned
