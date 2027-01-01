"""Unit and round-trip tests for CubaseDawProcessor, template audit, Strip Silence, and atomic output."""

from __future__ import annotations

import os
from pathlib import Path
import struct

from cprlib import (
    CprRecord,
    CprSession,
    CprSessionBuilder,
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineGroupChannelRequest,
    OfflineInsertSpec,
    build_offline_cpr_bytes,
    verify_cpr_container,
)
from cprlib.lowlevel import (
    parse_cpr_container,
    parse_record_sequence,
    read_archive_object_header,
    rebuild_rif2_container,
    scan_mixer_scroll_spans,
    serialize_record,
)
import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.cubase import (
    BLANK_CUBASE_INSTANCE_ID,
    CubaseDawProcessor,
)
from sessionpreplib.daw_processors.cubase_audit import (
    audit_cubase_template,
    is_cubase_float_sample_format,
    resolve_target_cubase_bit_depth,
)
from sessionpreplib.daw_processors.cubase_writer import (
    apply_cubase_bus_and_leaf_staging,
    finalize_cubase_cpr_bytes,
    nearest_cubase_color_index,
    rgb_hex_to_argb_u32,
    stage_cubase_wav,
)
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.strip_silence import (
    STRIP_ALL_SILENT_SKIP_EMPTY,
    STRIP_SCOPE_ALL_TRACKS,
)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000, subtype: str = "PCM_24") -> None:
    sf.write(path, samples.astype(np.float32), sr, subtype=subtype)


def _make_tc(wav_path: Path, *, gain_db: float, group: str = "Drums") -> TrackContext:
    info = sf.info(wav_path)
    if info.subtype == "FLOAT":
        bd = "32-bit float"
    elif info.subtype == "PCM_16":
        bd = "16-bit"
    else:
        bd = "24-bit"
    tc = TrackContext(
        filename=wav_path.name,
        filepath=str(wav_path),
        audio_data=None,
        samplerate=int(info.samplerate),
        channels=int(info.channels),
        total_samples=int(info.frames),
        bitdepth=bd,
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


def _build_rich_template(
    dest: Path,
    *,
    sr: int = 48000,
    bit_depth: int = 24,
    is_float: bool = False,
    with_existing_audio: bool = False,
) -> Path:
    tracks: list[OfflineAudioTrackRequest] = []
    audio_dir = dest.parent / "Audio"
    if with_existing_audio:
        audio_dir.mkdir(parents=True, exist_ok=True)
        ref_wav = audio_dir / "ref_loop.wav"
        _write_wav(ref_wav, np.zeros((sr, 2), dtype=np.float32), sr=sr)
        tracks.append(
            OfflineAudioTrackRequest(
                name="RefLoop",
                channels=2,
                output_bus="Stereo Out",
                events=(OfflineAudioEventSpec(wav_path=ref_wav, start_sec=0.0),),
            )
        )
    comp = OfflineInsertSpec(
        plugin_name="Compressor",
        plugin_uid="565354434F4D50000000000000000001",
        slot_index=0,
        active=True,
    )
    req = OfflineCprWriteRequest(
        sample_rate=float(sr),
        bit_depth=bit_depth,
        is_float=is_float,
        pan_law_code=6,
        project_name=dest.name,
        project_dir=str(dest.parent),
        audio_dir=audio_dir if with_existing_audio else None,
        copy_audio_files=False,
        folders=(
            OfflineFolderRequest(name="DRUMS"),
            OfflineFolderRequest(name="Overheads", parent_folder="DRUMS"),
            OfflineFolderRequest(name="UnusedFolder"),
        ),
        group_channels=(
            OfflineGroupChannelRequest(name="MIX BUS", channels=2, output_bus="Stereo Out", inserts=(comp,)),
            OfflineGroupChannelRequest(
                name="DRM_BUS", channels=2, folder="DRUMS", link_to_folder=True,
                output_bus="MIX BUS", inserts=(comp,),
            ),
            OfflineGroupChannelRequest(name="BASS_BUS", channels=2, output_bus="MIX BUS"),
        ),
        tracks=tuple(tracks),
    )
    raw_bytes, _ = build_offline_cpr_bytes(req)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw_bytes)
    return dest


def test_cubase_audit_blank_template_legacy_riff_and_float_bit_depth(tmp_path: Path) -> None:
    blank = audit_cubase_template(
        "", is_blank_project=True, track_sample_rates=(44100,), track_formats=((16, False),),
    )
    assert blank.is_valid and blank.is_blank_project
    assert blank.effective_target_samplerate == 44100
    assert blank.effective_target_bit_depth == 16 and not blank.effective_target_is_float
    assert blank.warnings == ()

    blank_flt = audit_cubase_template(
        "", is_blank_project=True, track_sample_rates=(48000,), track_formats=((32, True),),
    )
    assert blank_flt.effective_target_bit_depth == 32 and blank_flt.effective_target_is_float

    mixed = audit_cubase_template("", is_blank_project=True, track_sample_rates=(44100, 96000))
    assert mixed.effective_target_samplerate == 96000
    assert any("96000 Hz" in w and "44100 Hz" in w for w in mixed.warnings)

    # Missing, wrong extension, legacy 32-bit RIFF, and corrupt files are rejected cleanly
    assert not audit_cubase_template(str(tmp_path / "missing.cpr")).is_valid
    wrong_ext = tmp_path / "demo.song"
    wrong_ext.write_bytes(b"PK\x03\x04")
    assert not audit_cubase_template(str(wrong_ext)).is_valid

    legacy_riff = tmp_path / "legacy_cubase11.cpr"
    legacy_riff.write_bytes(b"RIFF\x20\x00\x00\x00CPR " + b"\x00" * 32)
    leg_res = audit_cubase_template(str(legacy_riff))
    assert not leg_res.is_valid and any("Cubase 12+" in e or "RIFF" in e for e in leg_res.errors)

    corrupt = tmp_path / "corrupt.cpr"
    corrupt.write_bytes(b"not a valid cpr container")
    assert not audit_cubase_template(str(corrupt)).is_valid

    # Float template preserves float format even when incoming stems are 16-bit PCM
    assert is_cubase_float_sample_format("32-bit float") is True
    bd, flt = resolve_target_cubase_bit_depth(
        ((16, False),), template_bit_depth=32, template_is_float=True, has_existing_audio=False,
    )
    assert bd == 32 and flt is True

    # Surround (>2ch) track triggers non-blocking audit warning
    tpl = _build_rich_template(tmp_path / "MixTpl.cpr", sr=48000, with_existing_audio=True)
    aud = audit_cubase_template(
        str(tpl), track_sample_rates=(44100,), track_channel_counts=(6,),
    )
    assert aud.is_valid and aud.has_warnings
    assert any("48000 Hz" in w and "44100 Hz" in w for w in aud.warnings)
    assert any(">2 channels" in w or "stereo" in w.lower() for w in aud.warnings)


def test_cubase_output_paths_and_self_overwrite_and_containment_guards(tmp_path: Path) -> None:
    proc = CubaseDawProcessor(is_blank_project=True)
    cfg = default_config()
    cfg["cubase_project_dir"] = str(tmp_path)
    proc.configure(cfg)
    sess = SessionContext(tracks=[], config=cfg, project_name="My:Mix/v1")
    assert proc.default_output_path(sess) == os.path.join(str(tmp_path), "My_Mix_v1", "My_Mix_v1.cpr")
    assert proc.output_path_in_dir(str(tmp_path / "custom"), sess) == os.path.join(
        str(tmp_path / "custom"), "My_Mix_v1", "My_Mix_v1.cpr",
    )

    tpl_sub = tmp_path / "Templates" / "Sub"
    tpl = _build_rich_template(tpl_sub / "MixTpl.cpr")
    wav = tmp_path / "Kick.wav"
    _write_wav(wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_tc(wav, gain_db=0.0, group="Drums")
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="SafeMix")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Drums")]

    tproc = CubaseDawProcessor(instance_id="cubase_0", template_name="MixTpl", template_path=str(tpl))
    tproc.configure(cfg)
    tproc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state["cubase_0"]["folders"] if f["name"] == "DRUMS")
    sess.daw_state["cubase_0"]["assignments"] = {"e1": drums_fid}

    # Overwriting template, sibling in template dir, ancestor of template, or regular file must all be blocked
    for bad_target in (
        str(tpl),
        str(tpl_sub / "Sibling.cpr"),
        str(tmp_path / "Templates" / "Ancestor.cpr"),
    ):
        res = tproc.transfer(sess, bad_target)
        assert res and not any(r.success for r in res) and tpl.is_file()

    reg_file = tmp_path / "existing_file"
    reg_file.write_text("keep", encoding="utf-8")
    r_file = tproc.transfer(sess, str(reg_file / "SafeMix.cpr"))
    assert r_file and not any(r.success for r in r_file) and reg_file.read_text(encoding="utf-8") == "keep"


def test_cubase_blank_zero_donor_end_to_end_clip_gain_pre_gain_and_colors(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr) / sr
    kick_wav = tmp_path / "Kick.wav"
    oh_wav = tmp_path / "OH.wav"
    _write_wav(kick_wav, 0.25 * np.sin(2 * np.pi * 80 * t), sr=sr)
    _write_wav(
        oh_wav,
        np.column_stack([0.2 * np.sin(2 * np.pi * 400 * t), 0.2 * np.cos(2 * np.pi * 400 * t)]),
        sr=sr,
    )

    tc_k = _make_tc(kick_wav, gain_db=-4.5, group="Drums")
    tc_oh = _make_tc(oh_wav, gain_db=3.0, group="Drums")
    cfg = default_config()
    cfg["gui"] = {
        "groups": [{"name": "Drums", "color": "Red"}],
        "colors": [{"name": "Red", "argb": "#ffe53935"}],
    }
    cfg["cubase_gain_mode"] = "clip_gain_and_fader"
    cfg["cubase_stage_bus_faders"] = True
    cfg["cubase_apply_track_colors"] = True
    sess = SessionContext(tracks=[tc_k, tc_oh], output_tracks=[tc_k, tc_oh], config=cfg, project_name="BlankDemo")
    sess.transfer_manifest = [
        TransferEntry("e1", "Kick.wav", "Kick", "Drums"),
        TransferEntry("e2", "OH.wav", "OH", "Drums"),
    ]

    proc = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"] if f["name"] == "Drums")
    sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": drums_fid, "e2": drums_fid}

    dest_cpr = tmp_path / "out" / "BlankDemo" / "BlankDemo.cpr"
    results = proc.transfer(sess, str(dest_cpr))
    assert any(r.command.command_type == "save_project" and r.success for r in results)
    assert dest_cpr.is_file()
    assert (dest_cpr.parent / "Audio" / "Kick.wav").is_file()
    assert (dest_cpr.parent / "Audio" / "OH.wav").is_file()

    assert verify_cpr_container(dest_cpr.read_bytes()).ok
    cpr = CprSession.open(dest_cpr)
    assert int(round(cpr.settings.sample_rate or 0)) == 44100
    assert any(f.name == "Drums" and f.group_channel_index is not None for f in cpr.folders)
    kick_ch = next(c for c in cpr.channels if c.name == "Kick")
    oh_ch = next(c for c in cpr.channels if c.name == "OH")
    drums_ch = next(c for c in cpr.channels if c.name == "Drums" and c.channel_type == "group")
    assert kick_ch.output_bus_name == "Drums" and oh_ch.output_bus_name == "Drums"
    assert kick_ch.channel_width == 1 and oh_ch.channel_width == 2
    assert drums_ch.volume_db is not None
    assert any(rgb_hex_to_argb_u32(c.rgb_hex) == rgb_hex_to_argb_u32("#ffe53935") for c in cpr.color_palette)
    assert cpr.window_view.active_window == "project"
    assert cpr.window_view.open_windows == ("PArrangeWindow",)
    assert cpr.window_view.vertical_scroll == 0
    assert cpr.window_view.zoom_left == pytest.approx(0.0, abs=1e-6)
    assert cpr.window_view.mixer_horizontal_scroll is None
    assert cpr.window_view.mixer_scroll_positions == ()

    # Also test Pre-Gain mode (`trim_and_fader`) writes leaf Pre-Gain cleanly
    cfg2 = dict(cfg)
    cfg2["cubase_gain_mode"] = "trim_and_fader"
    cfg2["cubase_insert_track_trim"] = True
    sess2 = SessionContext(tracks=[tc_k], output_tracks=[tc_k], config=cfg2, project_name="BlankPreGain")
    sess2.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Drums")]
    proc.configure(cfg2)
    proc.fetch(sess2)
    fid2 = sess2.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"][0]["id"]
    sess2.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": fid2}
    dest_pre = tmp_path / "out_pre" / "BlankPreGain" / "BlankPreGain.cpr"
    res2 = proc.transfer(sess2, str(dest_pre))
    assert any(r.command.command_type == "save_project" and r.success for r in res2)
    cpr2 = CprSession.open(dest_pre)
    kick_pre = next(c for c in cpr2.channels if c.name == "Kick")
    assert kick_pre.pre_gain_db == pytest.approx(-4.5, abs=0.1)


def test_cubase_template_patching_nested_tggf_routing_pre_gain_src_and_float_preservation(tmp_path: Path) -> None:
    tpl = _build_rich_template(
        tmp_path / "TplDir" / "MixTpl.cpr", sr=48000, bit_depth=32, is_float=True, with_existing_audio=True,
    )
    sr_in = 44100
    t = np.arange(sr_in) / sr_in
    oh_wav = tmp_path / "OH_44k.wav"
    bass_wav = tmp_path / "Bass_48k.wav"
    _write_wav(
        oh_wav,
        np.column_stack([0.35 * np.sin(2 * np.pi * 220 * t), 0.35 * np.cos(2 * np.pi * 220 * t)]),
        sr=sr_in,
    )
    _write_wav(bass_wav, 0.35 * np.sin(2 * np.pi * 90 * np.arange(48000) / 48000), sr=48000)

    tc_oh = _make_tc(oh_wav, gain_db=-2.0, group="Drums")
    tc_bass = _make_tc(bass_wav, gain_db=1.5, group="Bass")
    cfg = default_config()
    cfg["cubase_gain_mode"] = "clip_gain_and_fader"
    cfg["cubase_stage_bus_faders"] = True
    cfg["cubase_apply_trim_gain"] = True
    sess = SessionContext(tracks=[tc_oh, tc_bass], output_tracks=[tc_oh, tc_bass], config=cfg, project_name="PatchedMix")
    sess.transfer_manifest = [
        TransferEntry("e1", "OH_44k.wav", "OH_L_R", "Drums"),
        TransferEntry("e2", "Bass_48k.wav", "BassDI", "Bass"),
    ]

    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="MixTpl", template_path=str(tpl), fader_ceiling_db=6.0)
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["cubase_0"]["folders"]
    oh_fid = next(f["id"] for f in folders if f["name"] == "Overheads")
    # Standalone Group buses stay out of fresh folder-template fetch unless preserved from saved assignments
    assert not any(f["name"] == "BASS_BUS" for f in folders)
    bass_ch_tpl = next(c for c in CprSession.open(tpl).channels if c.name == "BASS_BUS")
    bass_fid = f"group:{bass_ch_tpl.index}"
    sess.daw_state["cubase_0"]["assignments"] = {"e1": oh_fid, "e2": bass_fid}
    proc.fetch(sess)
    assert any(f["id"] == bass_fid for f in sess.daw_state["cubase_0"]["folders"])

    dest_cpr = tmp_path / "out" / "PatchedMix" / "PatchedMix.cpr"
    results = proc.transfer(sess, str(dest_cpr))
    assert any(r.command.command_type == "save_project" and r.success for r in results)

    # Populated 48 kHz template kept SR=48000 and resampled OH_44k.wav -> 48 kHz, plus copied ref_loop.wav
    assert sf.info(dest_cpr.parent / "Audio" / "OH_44k.wav").samplerate == 48000
    assert (dest_cpr.parent / "Audio" / "ref_loop.wav").is_file()

    exported = CprSession.open(dest_cpr)
    assert int(round(exported.settings.sample_rate or 0)) == 48000
    assert is_cubase_float_sample_format(exported.settings.sample_format) is True
    # OH_L_R placed inside Overheads subfolder auto-routed to enclosing DRM_BUS!
    oh_ch = next(c for c in exported.channels if c.name == "OH_L_R")
    bass_ch = next(c for c in exported.channels if c.name == "BassDI")
    assert oh_ch.output_bus_name == "DRM_BUS"
    assert bass_ch.output_bus_name == "BASS_BUS"
    # Template's unused folder was pruned on export (cubase_remove_empty_folders defaults to True)
    assert not any(f.name == "UnusedFolder" for f in exported.folders)
    # MixBus received in-place Pre-Gain staging without removing its existing Slot 1 Compressor
    mix_ch = next(c for c in exported.channels if c.name == "MIX BUS")
    assert mix_ch.pre_gain_db is not None and mix_ch.pre_gain_db < 0.0
    assert any(ins.plugin_name == "Compressor" for ins in mix_ch.inserts)


def test_cubase_strip_silence_subclips_deduplication_and_skip_empty(tmp_path: Path) -> None:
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
    cfg["cubase_strip_scope"] = STRIP_SCOPE_ALL_TRACKS
    cfg["cubase_strip_threshold_db"] = -40.0
    cfg["cubase_strip_min_duration_ms"] = 500
    cfg["cubase_strip_start_pad_ms"] = 20
    cfg["cubase_strip_end_pad_ms"] = 50
    cfg["cubase_strip_micro_fade_ms"] = 5.0
    cfg["cubase_strip_all_silent_policy"] = STRIP_ALL_SILENT_SKIP_EMPTY
    sess = SessionContext(tracks=[tc_v, tc_s], output_tracks=[tc_v, tc_s], config=cfg, project_name="StripTest")
    sess.transfer_manifest = [
        TransferEntry("e1", "LeadVox.wav", "LeadVox", "Vocals"),
        TransferEntry("e2", "LeadVox.wav", "LeadVox_Dbl", "Vocals"),
        TransferEntry("e3", "GhostMic.wav", "GhostMic", "Vocals"),
    ]

    proc = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    vox_fid = sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"][0]["id"]
    sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": vox_fid, "e2": vox_fid, "e3": vox_fid}

    dest_cpr = tmp_path / "StripTest" / "StripTest.cpr"
    results = proc.transfer(sess, str(dest_cpr))
    assert any(r.command.command_type == "save_project" and r.success for r in results)

    # N:1 deduplication: LeadVox.wav staged once; silent GhostMic.wav omitted from Audio/
    assert (dest_cpr.parent / "Audio" / "LeadVox.wav").is_file()
    assert not (dest_cpr.parent / "Audio" / "GhostMic.wav").exists()

    cpr = CprSession.open(dest_cpr)
    vox_trk = next(t for t in cpr.tracks if t.name == "LeadVox")
    ghost_trk = next(t for t in cpr.tracks if t.name == "GhostMic")
    assert len(vox_trk.events) == 2
    assert len(ghost_trk.events) == 0


def test_cubase_blank_stereo_out_group_disambiguates_and_batch_blocks_overwrite(tmp_path: Path) -> None:
    wav1, wav2 = tmp_path / "Vox1.wav", tmp_path / "Vox2.wav"
    _write_wav(wav1, 0.3 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000))
    _write_wav(wav2, 0.3 * np.sin(2 * np.pi * 330 * np.arange(48000) / 48000))
    tc1, tc2 = _make_tc(wav1, gain_db=0.0, group="Stereo Out"), _make_tc(wav2, gain_db=0.0, group="Stereo Out")
    cfg = default_config()
    cfg["gui"] = {
        "groups": [{"name": "Stereo Out", "color": "Blue"}],
        "colors": [{"name": "Blue", "argb": "#ff2288ff"}],
    }
    sess = SessionContext(tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=cfg, project_name="StereoOutGroup")
    sess.transfer_manifest = [
        TransferEntry("e1", "Vox1.wav", "Vox1", "Stereo Out"),
        TransferEntry("e2", "Vox2.wav", "Vox2", "Stereo Out"),
    ]
    proc = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    so_fid = sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"][0]["id"]
    sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": so_fid, "e2": so_fid}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    assert "Stereo Out" in graph.nodes and graph.nodes["Stereo Out"].track_type == "Master"
    assert "Stereo Out (Bus)" in graph.nodes and graph.nodes["Stereo Out (Bus)"].track_type == "RoutingFolder"

    dest = tmp_path / "out" / "StereoOutGroup" / "StereoOutGroup.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    cpr = CprSession.open(dest)
    assert any(c.name == "Stereo Out (Bus)" and c.channel_type == "group" for c in cpr.channels)

    # Batch mode refuses overwriting an existing non-empty project directory
    cfg_batch = dict(cfg)
    cfg_batch["_batch_transfer"] = True
    sess_batch = SessionContext(tracks=[tc1], output_tracks=[tc1], config=cfg_batch, project_name="BatchSong")
    sess_batch.transfer_manifest = [TransferEntry("e1", "Vox1.wav", "Vox1", "Stereo Out")]
    proc.configure(cfg_batch)
    proc.fetch(sess_batch)
    fid_b = sess_batch.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"][0]["id"]
    sess_batch.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": fid_b}
    existing_dir = tmp_path / "BatchSong"
    existing_dir.mkdir()
    sentinel = existing_dir / "keep_me.txt"
    sentinel.write_text("original", encoding="utf-8")
    res_b = proc.transfer(sess_batch, str(existing_dir / "BatchSong.cpr"))
    assert res_b and not any(r.success for r in res_b)
    assert sentinel.read_text(encoding="utf-8") == "original"


def test_cubase_float32_src_color_matching_and_staging_failure_suppression(tmp_path: Path) -> None:
    # 32-bit float WAV with >0 dBFS overs resamples to 32-bit FLOAT without clipping
    sr_in = 44100
    hot_sig = (1.5 * np.sin(2 * np.pi * 100 * np.arange(sr_in) / sr_in)).astype(np.float32)
    hot_wav = tmp_path / "HotFloat.wav"
    sf.write(hot_wav, hot_sig, sr_in, format="WAV", subtype="FLOAT")
    staged = stage_cubase_wav(
        hot_wav, tmp_path / "s_audio", tmp_path / "f_audio",
        target_sr=48000, target_bit_depth=24, target_is_float=False,
        used_names_lc=set(), staged_by_src={},
    )
    assert staged.converted and staged.bit_depth == 32 and staged.clipped_peak == 0.0
    assert sf.info(staged.staged_path).subtype == "FLOAT"
    data_out, _ = sf.read(staged.staged_path, dtype="float32")
    assert float(np.max(np.abs(data_out))) > 1.4

    # Color helper returns 0-based UColorSet index closest to target RGB
    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        colors=(("Red", 0xFFE53935), ("Green", 0xFF43A047), ("Blue", 0xFF1E88E5)),
        group_channels=(OfflineGroupChannelRequest(name="Drums", channels=2, output_bus="Stereo Out"),),
    )
    cpr_bytes, _ = build_offline_cpr_bytes(req)
    cpr = CprSession.from_bytes(cpr_bytes)
    assert nearest_cubase_color_index("#40a245", cpr.color_palette) == 1

    # Invalid channel_index suppresses paired fader shift cleanly (no half-applied staging)
    _upd, fail_tlog, fail_flog = apply_cubase_bus_and_leaf_staging(
        cpr_bytes,
        channel_index_by_name={"MissingBus": 9999},
        raw_name_by_index={9999: "MissingBus"},
        recommended_trims={"MissingBus": -3.5},
        recommended_faders={"MissingBus": 3.5},
        leaf_fader_updates={},
    )
    assert fail_tlog == [("MissingBus", -3.5, False, "Channel Pre-Gain")]
    assert fail_flog == []


def test_cubase_template_multi_folder_out_of_order_channel_binding_and_convergence(tmp_path: Path) -> None:
    tpl_path = tmp_path / "MultiFolder.cpr"
    audio_dir = tmp_path / "Audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = audio_dir / "existing_ref.wav"
    _write_wav(ref_wav, np.zeros((48000, 2), dtype=np.float32), sr=48000)

    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        pan_law_code=6,
        project_name=tpl_path.name,
        project_dir=str(tmp_path),
        audio_dir=audio_dir,
        copy_audio_files=False,
        folders=(OfflineFolderRequest(name="FolderA"), OfflineFolderRequest(name="FolderB")),
        group_channels=(
            OfflineGroupChannelRequest(name="MixBus", channels=2, output_bus="Stereo Out"),
            OfflineGroupChannelRequest(name="BusA", channels=2, folder="FolderA", link_to_folder=True, output_bus="MixBus"),
            OfflineGroupChannelRequest(name="BusB", channels=2, folder="FolderB", link_to_folder=True, output_bus="MixBus"),
        ),
        tracks=(
            OfflineAudioTrackRequest(
                name="RefLoop", channels=2, folder="FolderB", output_bus="Stereo Out", volume_db=-1.5,
                events=(OfflineAudioEventSpec(wav_path=ref_wav, start_sec=0.0),),
            ),
        ),
    )
    tpl_bytes, _ = build_offline_cpr_bytes(req)
    tpl_path.write_bytes(tpl_bytes)

    t = np.arange(48000) / 48000.0
    wav_a = tmp_path / "StemA.wav"
    wav_b = tmp_path / "StemB.wav"
    _write_wav(wav_a, 0.35 * np.sin(2 * np.pi * 110 * t), sr=48000)
    _write_wav(wav_b, 0.35 * np.sin(2 * np.pi * 220 * t), sr=48000)
    tc_a = _make_tc(wav_a, gain_db=-4.0, group="A")
    tc_b = _make_tc(wav_b, gain_db=+2.0, group="B")

    cfg = default_config()
    cfg["cubase_gain_mode"] = "clip_gain_and_fader"
    cfg["cubase_stage_bus_faders"] = True
    sess = SessionContext(tracks=[tc_a, tc_b], output_tracks=[tc_a, tc_b], config=cfg, project_name="MultiBind")
    sess.transfer_manifest = [
        TransferEntry("e_b", "StemB.wav", "TrackForB", "B"),
        TransferEntry("e_a", "StemA.wav", "TrackForA", "A"),
    ]
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Multi", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["cubase_0"]["folders"]
    fa_id = next(f["id"] for f in folders if f["name"] == "FolderA")
    fb_id = next(f["id"] for f in folders if f["name"] == "FolderB")
    # Assign in reverse folder order: TrackForB (FolderB) listed before TrackForA (FolderA)
    sess.daw_state["cubase_0"]["assignments"] = {"e_b": fb_id, "e_a": fa_id}
    sess.daw_state["cubase_0"]["track_order"] = {fb_id: ["e_b"], fa_id: ["e_a"]}

    dest = tmp_path / "out" / "MultiBind" / "MultiBind.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    exported = CprSession.open(dest)
    ref_ch = next(c for c in exported.channels if c.name == "RefLoop")
    ch_a = next(c for c in exported.channels if c.name == "TrackForA")
    ch_b = next(c for c in exported.channels if c.name == "TrackForB")
    # Pre-existing template audio track stays untouched; new tracks bind strictly by name/routing
    assert ref_ch.volume_db == pytest.approx(-1.5, abs=0.1)
    assert ch_a.output_bus_name == "BusA" and ch_b.output_bus_name == "BusB"
    assert ch_a.volume_db is not None and ch_b.volume_db is not None
    assert ch_a.volume_db > ch_b.volume_db  # +4.0 dB inverse fader vs -2.0 dB inverse fader


def test_cubase_blank_sanitizes_slash_and_system_folders_and_honors_routing_color_toggles(tmp_path: Path) -> None:
    wav1, wav2 = tmp_path / "Synth.wav", tmp_path / "Vox.wav"
    _write_wav(wav1, 0.25 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000))
    _write_wav(wav2, 0.25 * np.sin(2 * np.pi * 330 * np.arange(48000) / 48000))
    tc1 = _make_tc(wav1, gain_db=0.0, group="Keys/Synths")
    tc2 = _make_tc(wav2, gain_db=0.0, group="VCA")

    cfg = default_config()
    cfg["gui"] = {
        "groups": [
            {"name": "Keys/Synths", "color": "BrightRed"},
            {"name": "VCA", "color": "BrightRed"},
        ],
        "colors": [{"name": "BrightRed", "argb": "#ffff1122"}],
    }
    cfg["cubase_auto_route_folders"] = False
    cfg["cubase_apply_track_colors"] = False

    sess = SessionContext(tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=cfg, project_name="SanitizedBlank")
    sess.transfer_manifest = [
        TransferEntry("e1", "Synth.wav", "Synth", "Keys/Synths"),
        TransferEntry("e2", "Vox.wav", "Vox", "VCA"),
    ]
    proc = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"]
    f_keys = next(f for f in folders if f["name"] == "Keys - Synths")
    f_vca = next(f for f in folders if f["name"] == "VCA (Bus)")
    sess.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": f_keys["id"], "e2": f_vca["id"]}

    dest = tmp_path / "out" / "SanitizedBlank" / "SanitizedBlank.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    exported = CprSession.open(dest)
    folder_names = {f.name for f in exported.folders if not f.is_system}
    assert {"Keys - Synths", "VCA (Bus)"} <= folder_names
    # Auto-route disabled -> audio tracks route directly to Stereo Out instead of folder Group Channels
    synth_ch = next(c for c in exported.channels if c.name == "Synth")
    vox_ch = next(c for c in exported.channels if c.name == "Vox")
    assert synth_ch.output_bus_name == "Stereo Out" and vox_ch.output_bus_name == "Stereo Out"
    # Track colors disabled -> custom #ff1122 color was not injected into UColorSet
    assert not any(rgb_hex_to_argb_u32(c.rgb_hex) == rgb_hex_to_argb_u32("#ffff1122") for c in exported.color_palette)


def test_cubase_template_without_window_layouts_flat_template_and_audit_edge_cases(tmp_path: Path) -> None:
    # 1. Float format prefix detection ("flt32"/"flt64") + 352.8/384 kHz sample-rate support
    assert is_cubase_float_sample_format("flt32") is True
    assert is_cubase_float_sample_format("flt64") is True
    assert is_cubase_float_sample_format("int24") is False
    hi_sr = audit_cubase_template("", is_blank_project=True, track_sample_rates=(352800,))
    assert hi_sr.is_valid and hi_sr.effective_target_samplerate == 352800 and hi_sr.warnings == ()
    hi_sr2 = audit_cubase_template("", is_blank_project=True, track_sample_rates=(384000,))
    assert hi_sr2.is_valid and hi_sr2.effective_target_samplerate == 384000 and hi_sr2.warnings == ()

    # 2. Flat 0-folder/0-group template without WindowLayouts audits with warning and transfers cleanly
    flat_bytes, _ = build_offline_cpr_bytes(OfflineCprWriteRequest(sample_rate=48000.0, bit_depth=24))
    assert b"WindowLayouts" in flat_bytes
    no_wl_bytes = flat_bytes.replace(b"WindowLayouts", b"XindowLayouts")
    flat_tpl = tmp_path / "FlatNoWL.cpr"
    flat_tpl.write_bytes(no_wl_bytes)

    aud = audit_cubase_template(str(flat_tpl))
    assert aud.is_valid and aud.has_warnings
    assert any("Top Level" in w for w in aud.warnings)

    wav = tmp_path / "Lead.wav"
    _write_wav(wav, 0.25 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000))
    tc = _make_tc(wav, gain_db=0.0, group="Vocals")
    cfg = default_config()
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="FlatOut")
    sess.transfer_manifest = [TransferEntry("e1", "Lead.wav", "Lead", "Vocals")]
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Flat", template_path=str(flat_tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    assert sess.daw_state["cubase_0"]["folders"][0]["id"] == "top_level"
    sess.daw_state["cubase_0"]["assignments"] = {"e1": "top_level"}

    dest = tmp_path / "out" / "FlatOut" / "FlatOut.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    exported = CprSession.open(dest)
    assert any(c.name == "Lead" and c.output_bus_name == "Stereo Out" for c in exported.channels)

    # 3. Regular file blocking dest_dir.parent returns failed DawCommandResult instead of uncaught OSError
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("x", encoding="utf-8")
    blocked_res = proc.transfer(sess, str(blocker_file / "Sub" / "FlatOut.cpr"))
    assert blocked_res and not any(r.success for r in blocked_res)
    assert any(r.command.command_type == "save_project" and not r.success for r in blocked_res)


def test_cubase_template_orphan_pruning_enabled_and_disabled(tmp_path: Path) -> None:
    """cubase_remove_empty_folders prunes empty folders, cascading buses, and unused VCAs while preserving FX."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "KIK-VCA")
    b.add_link_group("Group 2", "WRM-VCA")

    f_kik = b.add_folder("KIK")
    b.add_group_channel("KIK", folder=f_kik, link_to_folder=True, output_bus="MIX", vca_group="Group 1")
    b.add_vca_fader("KIK-VCA", folder=f_kik, controls_group="Group 1")

    f_pad = b.add_folder("PAD")
    b.add_group_channel("PAD", folder=f_pad, link_to_folder=True, output_bus="cWRM", vca_group="Group 2")
    b.add_vca_fader("PAD-VCA", folder=f_pad, controls_group="Group 2")
    b.add_group_channel("cWRM", output_bus="MIX")
    b.add_group_channel("MIX", output_bus="Stereo Out")

    f_fx = b.add_folder("FXRV")
    b.add_group_channel("FXRV", folder=f_fx, link_to_folder=True, output_bus="MIX")
    b.add_fx_channel("RV-PLT", folder=f_fx, output_bus="Stereo Out")

    tpl_path = tmp_path / "MixTemplate.cpr"
    tpl_path.write_bytes(b.build_bytes())

    wav = tmp_path / "Kick.wav"
    _write_wav(wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_tc(wav, gain_db=-4.0, group="Kick")

    def _run(prune_enabled: bool, out_name: str) -> tuple[CprSession, list]:
        cfg = default_config()
        cfg["cubase_remove_empty_folders"] = prune_enabled
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name=out_name)
        sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Kick")]
        proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Mix", template_path=str(tpl_path))
        proc.configure(cfg)
        proc.fetch(sess)
        kik_fid = next(f["id"] for f in sess.daw_state["cubase_0"]["folders"] if f["name"] == "KIK")
        sess.daw_state["cubase_0"]["assignments"] = {"e1": kik_fid}
        dest = tmp_path / "out" / out_name / f"{out_name}.cpr"
        res = proc.transfer(sess, str(dest))
        assert any(r.command.command_type == "save_project" and r.success for r in res)
        assert verify_cpr_container(dest.read_bytes(), allow_legacy=False).ok
        return CprSession.open(dest), res

    # Default enabled: PAD folder, PAD/cWRM buses, PAD-VCA, and Group 2 link group are pruned; KIK/MIX/FXRV survive
    pruned_cpr, pruned_res = _run(True, "PrunedMix")
    pruned_names = {t.name for t in pruned_cpr.tracks}
    assert {"Stereo Out", "KIK", "KIK-VCA", "Kick", "MIX", "FXRV", "RV-PLT"} <= pruned_names
    assert not ({"PAD", "PAD-VCA", "cWRM"} & pruned_names)
    assert {lg.group_id for lg in pruned_cpr.link_groups} == {"Group 1"}
    prune_cmds = [r for r in pruned_res if r.command.command_type == "prune_empty_folders"]
    assert len(prune_cmds) == 1 and prune_cmds[0].success
    assert prune_cmds[0].command.params["folders_pruned"] == 1
    assert prune_cmds[0].command.params["buses_pruned"] == 2
    assert prune_cmds[0].command.params["vcas_pruned"] == 1
    assert prune_cmds[0].command.params["link_groups_pruned"] == 1
    assert pruned_cpr.channel("Kick").output_bus_name == "KIK"

    # Disabled: empty PAD folder, cWRM bus, PAD-VCA, and Group 2 remain intact
    kept_cpr, kept_res = _run(False, "KeptMix")
    kept_names = {t.name for t in kept_cpr.tracks}
    assert {"PAD", "PAD-VCA", "cWRM", "KIK", "KIK-VCA", "Kick", "MIX", "FXRV", "RV-PLT"} <= kept_names
    assert {lg.group_id for lg in kept_cpr.link_groups} == {"Group 1", "Group 2"}
    assert not any(r.command.command_type == "prune_empty_folders" for r in kept_res)


def test_cubase_orphan_pruning_edge_cases_autoroute_off_ref_audio_overrides_and_blank(tmp_path: Path) -> None:
    """Verify auto_route_folders=False, pre-existing template audio, stale bus overrides, and blank mode."""
    tpl_dir = tmp_path / "Tpl"
    tpl_audio = tpl_dir / "Audio"
    tpl_audio.mkdir(parents=True)
    ref_wav = tpl_audio / "ref_click.wav"
    _write_wav(ref_wav, np.zeros(48000, dtype=np.float32), sr=48000)

    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "KIK-VCA")
    b.add_link_group("Group 2", "PAD-VCA")
    f_kik = b.add_folder("KIK")
    b.add_group_channel("KIK", folder=f_kik, link_to_folder=True, output_bus="MIX", vca_group="Group 1")
    b.add_vca_fader("KIK-VCA", folder=f_kik, controls_group="Group 1")
    f_ref = b.add_folder("REF")
    b.add_group_channel("REF", folder=f_ref, link_to_folder=True, output_bus="MIX")
    b.add_audio_track("RefClick", folder=f_ref, output_bus="REF").add_event(ref_wav, start_sec=0.0)
    f_pad = b.add_folder("PAD")
    b.add_group_channel("PAD", folder=f_pad, link_to_folder=True, output_bus="cWRM", vca_group="Group 2")
    b.add_vca_fader("PAD-VCA", folder=f_pad, controls_group="Group 2")
    b.add_group_channel("cWRM", output_bus="MIX")
    b.add_group_channel("MIX", output_bus="Stereo Out")
    tpl_path = tpl_dir / "EdgeTpl.cpr"
    tpl_path.write_bytes(b.build_bytes())

    kick_wav = tmp_path / "Kick.wav"
    _write_wav(kick_wav, 0.8 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_tc(kick_wav, gain_db=-3.0, group="Kick")

    # 1. auto_route_folders=False + pre-existing REF audio preserves KIK (tGgF) & REF while pruning PAD/cWRM
    cfg = default_config()
    cfg["cubase_remove_empty_folders"] = True
    cfg["cubase_auto_route_folders"] = False
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="EdgePrune")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Kick")]
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Edge", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    kik_fid = next(f["id"] for f in sess.daw_state["cubase_0"]["folders"] if f["name"] == "KIK")
    sess.daw_state["cubase_0"]["assignments"] = {"e1": kik_fid}
    dest = tmp_path / "out" / "EdgePrune" / "EdgePrune.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    exported = CprSession.open(dest)
    names = {t.name for t in exported.tracks}
    assert {"Stereo Out", "KIK", "KIK-VCA", "Kick", "REF", "RefClick", "MIX"} <= names
    assert not ({"PAD", "PAD-VCA", "cWRM"} & names)
    assert exported.channel("Kick").output_bus_name == "Stereo Out"

    # 2. Stale bus_fader_overrides on pruned buses (PAD, cWRM) ignored cleanly while active MIX override applies
    cfg_ov = default_config()
    cfg_ov["cubase_remove_empty_folders"] = True
    sess_ov = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg_ov, project_name="EdgeOverrides")
    sess_ov.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Kick")]
    proc.configure(cfg_ov)
    proc.fetch(sess_ov)
    sess_ov.daw_state["cubase_0"]["assignments"] = {"e1": kik_fid}
    sess_ov.daw_state["cubase_0"]["bus_fader_overrides"] = {"PAD": -5.0, "cWRM": -4.0, "MIX": -2.5}
    dest_ov = tmp_path / "out" / "EdgeOverrides" / "EdgeOverrides.cpr"
    res_ov = proc.transfer(sess_ov, str(dest_ov))
    assert any(r.command.command_type == "save_project" and r.success for r in res_ov)
    exp_ov = CprSession.open(dest_ov)
    assert not ({"PAD", "PAD-VCA", "cWRM"} & {t.name for t in exp_ov.tracks})
    assert exp_ov.channel("MIX").volume_db == pytest.approx(-2.5, abs=0.1)

    # 3. Blank Project mode never runs template orphan pruning
    cfg_blank = default_config()
    cfg_blank["cubase_remove_empty_folders"] = True
    sess_b = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg_blank, project_name="BlankNoPrune")
    sess_b.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Kick")]
    bproc = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
    bproc.configure(cfg_blank)
    bproc.fetch(sess_b)
    b_fid = sess_b.daw_state[BLANK_CUBASE_INSTANCE_ID]["folders"][0]["id"]
    sess_b.daw_state[BLANK_CUBASE_INSTANCE_ID]["assignments"] = {"e1": b_fid}
    dest_b = tmp_path / "out" / "BlankNoPrune" / "BlankNoPrune.cpr"
    res_b = bproc.transfer(sess_b, str(dest_b))
    assert any(r.command.command_type == "save_project" and r.success for r in res_b)
    assert not any(r.command.command_type == "prune_empty_folders" for r in res_b)


def test_cubase_template_transfer_places_audio_before_folder_vcas(tmp_path: Path) -> None:
    """Inserted audio tracks land before existing folder VCAs (detected structurally, never by name)."""
    tpl_dir = tmp_path / "Tpl"
    tpl_audio = tpl_dir / "Audio"
    tpl_audio.mkdir(parents=True)
    existing_vox_wav = tpl_audio / "existing_vox.wav"
    _write_wav(existing_vox_wav, np.zeros(48000, dtype=np.float32), sr=48000)

    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "Kick Master")
    b.add_link_group("Group 2", "VOX-VCA")
    f_kik = b.add_folder("KIK")
    b.add_group_channel("KIK", folder=f_kik, link_to_folder=True, output_bus="MIX", vca_group="Group 1")
    b.add_vca_fader("Kick Master", folder=f_kik, controls_group="Group 1")

    f_vox = b.add_folder("VOX")
    b.add_group_channel("VOX", folder=f_vox, link_to_folder=True, output_bus="MIX", vca_group="Group 2")
    b.add_audio_track("ExistingVox", folder=f_vox, output_bus="VOX").add_event(existing_vox_wav, start_sec=0.0)
    b.add_vca_fader("VOX-VCA", folder=f_vox, controls_group="Group 2")
    b.add_group_channel("MIX", output_bus="Stereo Out")

    tpl_path = tpl_dir / "VcaOrderTpl.cpr"
    tpl_path.write_bytes(b.build_bytes())

    t = np.arange(48000) / 48000.0
    kik_in, kik_out, lead_vox = tmp_path / "KickIn.wav", tmp_path / "KickOut.wav", tmp_path / "LeadVox.wav"
    _write_wav(kik_in, 0.25 * np.sin(2 * np.pi * 70 * t), sr=48000)
    _write_wav(kik_out, 0.25 * np.sin(2 * np.pi * 100 * t), sr=48000)
    _write_wav(lead_vox, 0.25 * np.sin(2 * np.pi * 300 * t), sr=48000)
    tcs = [
        _make_tc(kik_in, gain_db=-2.0, group="Kick"),
        _make_tc(kik_out, gain_db=-1.0, group="Kick"),
        _make_tc(lead_vox, gain_db=0.0, group="Vox"),
    ]
    cfg = default_config()
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="VcaOrderOut")
    sess.transfer_manifest = [
        TransferEntry("e1", "KickIn.wav", "KickIn", "Kick"),
        TransferEntry("e2", "KickOut.wav", "KickOut", "Kick"),
        TransferEntry("e3", "LeadVox.wav", "LeadVox", "Vox"),
    ]
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="VcaOrder", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["cubase_0"]["folders"]
    kik_fid = next(f["id"] for f in folders if f["name"] == "KIK")
    vox_fid = next(f["id"] for f in folders if f["name"] == "VOX")
    sess.daw_state["cubase_0"]["assignments"] = {"e1": kik_fid, "e2": kik_fid, "e3": vox_fid}
    sess.daw_state["cubase_0"]["track_order"] = {kik_fid: ["e1", "e2"], vox_fid: ["e3"]}

    dest = tmp_path / "out" / "VcaOrderOut" / "VcaOrderOut.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    exported = CprSession.open(dest)
    kik_children = [(trk.name, trk.track_type) for trk in exported.tracks if trk.folder_path == ("KIK",)]
    vox_children = [(trk.name, trk.track_type) for trk in exported.tracks if trk.folder_path == ("VOX",)]
    assert kik_children == [
        ("KIK", "group"),
        ("KickIn", "audio"),
        ("KickOut", "audio"),
        ("Kick Master", "vca"),
    ]
    assert vox_children == [
        ("VOX", "group"),
        ("ExistingVox", "audio"),
        ("LeadVox", "audio"),
        ("VOX-VCA", "vca"),
    ]
    assert exported.channel("KickIn").output_bus_name == "KIK"
    assert exported.channel("KickOut").output_bus_name == "KIK"
    assert exported.channel("LeadVox").output_bus_name == "VOX"
    assert {lg.group_id for lg in exported.link_groups} == {"Group 1", "Group 2"}


def _cpr_root_payload(name: str, obj_type: str) -> bytes:
    nb, tb = name.encode("ascii") + b"\x00", obj_type.encode("ascii") + b"\x00"
    return struct.pack(">I", len(nb)) + nb + struct.pack(">I", len(tb)) + tb


def _cpr_obj_chain(base_cls: str, sub_cls: str, payload: bytes) -> bytes:
    bb, sb = base_cls.encode("ascii") + b"\x00", sub_cls.encode("ascii") + b"\x00"
    return (
        b"\xff\xff\xff\xff\xff\xff\xff\xfe"
        + struct.pack(">I", len(bb)) + bb + struct.pack(">H", 0)
        + b"\xff\xff\xff\xff\xff\xff\xff\xff"
        + struct.pack(">I", len(sb)) + sb + struct.pack(">HQ", 0, len(payload))
        + payload
    )


def _splice_devices_mixer_units(dev_arch: bytes, unit_recs: tuple[CprRecord, ...]) -> bytes:
    obj = read_archive_object_header(dev_arch, 0, {})
    recs, _, _ = parse_record_sequence(dev_arch, obj.payload_offset + 4, len(dev_arch))
    mx = next(r for r in recs if r.name == "Mixer")
    existing = mx.value if isinstance(mx.value, tuple) else ()
    new_mx = serialize_record(
        CprRecord("Mixer", 2, (*existing, CprRecord("unitAttr", 2, unit_recs, subtype_code=0x0006)), subtype_code=0x0006)
    )
    return _cpr_obj_chain("CmObject", "FAttributes", dev_arch[obj.payload_offset : mx.offset] + new_mx + dev_arch[mx.end_offset :])


def _inject_open_mixer_and_scroll(
    cpr_bytes: bytes,
    *,
    include_zoom_left: bool = True,
    include_layouts: bool = True,
    empty_window_layouts: bool = False,
) -> bytes:
    unit_recs = tuple(
        CprRecord(
            uname, 2, (
                CprRecord("verticalScroll", 1, vscroll),
                CprRecord("GConfig", 2, (CprRecord("version", 1, 1), CprRecord("horizontalScroll", 1, hscroll)), subtype_code=0x0006),
            ), subtype_code=0x0006,
        )
        for uname, hscroll, vscroll in (("Mixer 1", 29, 12), ("IMC-1", 42, 3), ("CTR-1", 15, 4))
    )
    hdr = parse_cpr_container(cpr_bytes, allow_legacy=False)
    sections: list[tuple[str, bytes]] = []
    idx = 0
    while idx < len(hdr.sections):
        sec = hdr.sections[idx]
        if sec.tag == "ROOT" and sec.root_name in ("WindowLayouts", "ProjectLayouts"):
            idx += 2 if idx + 1 < len(hdr.sections) and hdr.sections[idx + 1].tag == "ARCH" else 1
            continue
        if sec.tag == "ROOT" and sec.root_name == "Devices" and idx + 1 < len(hdr.sections) and hdr.sections[idx + 1].tag == "ARCH":
            dev_sec = hdr.sections[idx + 1]
            sections.append(("ROOT", cpr_bytes[sec.payload_offset : sec.end_offset]))
            sections.append(("ARCH", _splice_devices_mixer_units(cpr_bytes[dev_sec.payload_offset : dev_sec.end_offset], unit_recs)))
            idx += 2
            continue
        sections.append((sec.tag, cpr_bytes[sec.payload_offset : sec.end_offset]))
        idx += 1

    if empty_window_layouts:
        sections.append(("ROOT", _cpr_root_payload("WindowLayouts", "UWindowLayout")))
        sections.append(("ARCH", _cpr_obj_chain("CmObject", "UWindowLayout", struct.pack(">IQ", 6, 0))))
    elif include_layouts:
        ctrl = (CprRecord("VerticalScroll", 1, 260), CprRecord("DataZoom", 4, 1.0))
        state_items: list[CprRecord] = [CprRecord("Maximized", 1, 1)]
        if include_zoom_left:
            state_items.append(CprRecord("Zoom Left", 4, 8.5))
        state_items.append(CprRecord("Controller", 2, (ctrl,), subtype_code=0x0005))
        arr_recs = (
            CprRecord("Factory ID", 8, "PArrangeWindow", string_encoding="plain_nul"),
            CprRecord("State", 2, tuple(state_items), subtype_code=0x0006),
        )
        mx_recs = (
            CprRecord("Factory ID", 8, "Mixer", string_encoding="plain_nul"),
            CprRecord("State", 2, (CprRecord("Maximized", 1, 0),), subtype_code=0x0006),
        )
        wl_body = (
            struct.pack(">IQ", 6, 2)
            + struct.pack(">I", len(mx_recs)) + b"".join(serialize_record(r) for r in mx_recs)
            + struct.pack(">I", len(arr_recs)) + b"".join(serialize_record(r) for r in arr_recs)
            + struct.pack(">III", 2, 0, 1) + b"\x00\x02\x00\x00\x0d\x70\x00\x00\x09\xd8"
        )
        sections.append(("ROOT", _cpr_root_payload("WindowLayouts", "UWindowLayout")))
        sections.append(("ARCH", _cpr_obj_chain("CmObject", "UWindowLayout", wl_body)))

        ws_grp = (
            CprRecord("Name", 8, "None", string_encoding="plain_nul"),
            CprRecord("Window States", 2, (mx_recs, arr_recs), subtype_code=0x0005),
            CprRecord("Z-Order", 2, (0, 1), subtype_code=0x0002),
            CprRecord("GUID", 8, "WS-GUID", string_encoding="plain_nul"),
        )
        ws_root = CprRecord(
            "Workspaces", 2, (
                CprRecord("Active Workspace GUID", 8, "WS-GUID", string_encoding="plain_nul"),
                CprRecord("Active Workspace Index", 1, 0),
                CprRecord("None Workspace", 2, (ws_grp,), subtype_code=0x0005),
            ), subtype_code=0x0006,
        )
        sections.append(("ROOT", _cpr_root_payload("ProjectLayouts", "FAttributes")))
        sections.append(("ARCH", _cpr_obj_chain("CmObject", "FAttributes", struct.pack(">I", 1) + serialize_record(ws_root))))

    return rebuild_rif2_container(sections)


def test_cubase_finalize_closes_open_mixer_and_resets_mixer_scroll_leftmost(tmp_path: Path) -> None:
    """Exported Cubase .cpr files close MixConsole by default and reset all MixConsole scrolls to leftmost (0)."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    f_drm = b.add_folder("DRUMS")
    b.add_group_channel("DRUMS", folder=f_drm, link_to_folder=True, output_bus="Stereo Out")
    tpl_bytes = _inject_open_mixer_and_scroll(b.build_bytes())

    pre = CprSession.from_bytes(tpl_bytes)
    assert pre.window_view.active_window == "mixer"
    assert "Mixer" in pre.window_view.open_windows
    assert pre.window_view.mixer_horizontal_scroll == 29
    assert dict(pre.window_view.mixer_scroll_positions) == {"Mixer 1": 29, "IMC-1": 42, "CTR-1": 15}

    tpl_path = tmp_path / "OpenMixerTpl.cpr"
    tpl_path.write_bytes(tpl_bytes)
    assert audit_cubase_template(str(tpl_path)).is_valid
    wav = tmp_path / "Kick.wav"
    _write_wav(wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000), sr=48000)
    tc = _make_tc(wav, gain_db=-3.0, group="Drums")
    cfg = default_config()
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="MixerClosedOut")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", "Drums")]

    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="OpenMixer", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    drm_fid = next(f["id"] for f in sess.daw_state["cubase_0"]["folders"] if f["name"] == "DRUMS")
    sess.daw_state["cubase_0"]["assignments"] = {"e1": drm_fid}

    dest = tmp_path / "out" / "MixerClosedOut" / "MixerClosedOut.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)

    exported_bytes = dest.read_bytes()
    exported = CprSession.from_bytes(exported_bytes)
    assert exported.window_view.active_window == "project"
    assert exported.window_view.open_windows == ("PArrangeWindow",)
    assert exported.window_view.vertical_scroll == 0
    assert exported.window_view.zoom_left == pytest.approx(0.0, abs=1e-6)
    assert exported.window_view.mixer_horizontal_scroll == 0
    assert dict(exported.window_view.mixer_scroll_positions) == {"Mixer 1": 0, "IMC-1": 0, "CTR-1": 0}
    spans = scan_mixer_scroll_spans(exported_bytes, parse_cpr_container(exported_bytes, allow_legacy=False))
    assert all(sp.horizontal_scroll == 0 and sp.vertical_scroll == 0 for sp in spans)
    assert not any(trk.selected for trk in exported.tracks)

    # Fallback 1: PArrangeWindow missing Zoom Left still closes Mixer and resets Project & MixConsole scrolls to 0
    no_zl = finalize_cubase_cpr_bytes(_inject_open_mixer_and_scroll(b.build_bytes(), include_zoom_left=False))
    no_zl_sess = CprSession.from_bytes(no_zl)
    assert no_zl_sess.window_view.active_window == "project"
    assert no_zl_sess.window_view.open_windows == ("PArrangeWindow",)
    assert no_zl_sess.window_view.vertical_scroll == 0
    assert no_zl_sess.window_view.mixer_horizontal_scroll == 0
    assert dict(no_zl_sess.window_view.mixer_scroll_positions) == {"Mixer 1": 0, "IMC-1": 0, "CTR-1": 0}
    no_zl_spans = scan_mixer_scroll_spans(no_zl, parse_cpr_container(no_zl, allow_legacy=False))
    assert all(sp.horizontal_scroll == 0 and sp.vertical_scroll == 0 for sp in no_zl_spans)

    # Fallback 2: Template without WindowLayouts/ProjectLayouts still resets MixConsole horizontal & vertical scroll to 0
    no_lay = finalize_cubase_cpr_bytes(_inject_open_mixer_and_scroll(b.build_bytes(), include_layouts=False))
    no_lay_sess = CprSession.from_bytes(no_lay)
    assert no_lay_sess.window_view.mixer_horizontal_scroll == 0
    assert dict(no_lay_sess.window_view.mixer_scroll_positions) == {"Mixer 1": 0, "IMC-1": 0, "CTR-1": 0}
    no_lay_spans = scan_mixer_scroll_spans(no_lay, parse_cpr_container(no_lay, allow_legacy=False))
    assert all(sp.horizontal_scroll == 0 and sp.vertical_scroll == 0 for sp in no_lay_spans)

    # Fallback 3: Non-standard empty WindowLayouts (CprCorruptFileError in strict set_window_view) still resets MixConsole scroll
    empty_wl = finalize_cubase_cpr_bytes(_inject_open_mixer_and_scroll(b.build_bytes(), empty_window_layouts=True))
    empty_wl_sess = CprSession.from_bytes(empty_wl)
    assert empty_wl_sess.window_view.mixer_horizontal_scroll == 0
    assert dict(empty_wl_sess.window_view.mixer_scroll_positions) == {"Mixer 1": 0, "IMC-1": 0, "CTR-1": 0}
    empty_wl_spans = scan_mixer_scroll_spans(empty_wl, parse_cpr_container(empty_wl, allow_legacy=False))
    assert all(sp.horizontal_scroll == 0 and sp.vertical_scroll == 0 for sp in empty_wl_spans)


def test_cubase_leaf_vca_linking_structural_and_name_fallback_with_toggle_and_prune(tmp_path: Path) -> None:
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    f_kik = b.add_folder("KIK")
    b.add_group_channel("KIK", folder=f_kik, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("KIK-VCA", controls_group="Group 1", folder=f_kik, vca_group="Group 5")
    f_snr = b.add_folder("SNR")
    b.add_group_channel("SNR", folder=f_snr, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("SNR-VCA", controls_group="Group 2", folder=f_snr, vca_group="Group 5")
    f_vox = b.add_folder("VOX")
    b.add_group_channel("VOX", folder=f_vox, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("VOX-VCA", controls_group="Group 3", vca_group="Group 6")
    b.add_fx_channel("REV-1", output_bus="Stereo Out", vca_group="Group 4")
    b.add_vca_fader("FX-VCA", controls_group="Group 4", vca_group="Group 6")
    b.add_vca_fader("DRM-VCA", controls_group="Group 5", vca_group="Group 6")
    b.add_vca_fader("ALL-VCA", controls_group="Group 6")
    tpl = tmp_path / "leaf_vca.cpr"
    tpl.write_bytes(b.build_bytes())

    wav_k, wav_v = tmp_path / "Kick.wav", tmp_path / "LeadVox.wav"
    tone = 0.25 * np.sin(2 * np.pi * 110 * np.arange(48000) / 48000)
    _write_wav(wav_k, tone, sr=48000)
    _write_wav(wav_v, tone, sr=48000)
    tc_k, tc_v = _make_tc(wav_k, gain_db=0.0, group="Drums"), _make_tc(wav_v, gain_db=0.0, group="VOX")

    def _run(link_vcas: bool, prune: bool, tag: str) -> tuple[CprSession, list]:
        cfg = default_config()
        cfg["cubase_link_template_vcas"] = link_vcas
        cfg["cubase_remove_empty_folders"] = prune
        sess = SessionContext(tracks=[tc_k, tc_v], output_tracks=[tc_k, tc_v], config=cfg, project_name=tag)
        sess.transfer_manifest = [
            TransferEntry("e1", wav_k.name, "Kick", "Drums"),
            TransferEntry("e2", wav_v.name, "LeadVox", "VOX"),
        ]
        proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Leaf", template_path=str(tpl))
        proc.configure(cfg)
        proc.fetch(sess)
        fids = {f["name"]: f["id"] for f in sess.daw_state["cubase_0"]["folders"]}
        sess.daw_state["cubase_0"]["assignments"] = {"e1": fids["KIK"], "e2": fids["VOX"]}
        dest = tmp_path / tag / f"{tag}.cpr"
        res = proc.transfer(sess, str(dest))
        assert any(r.command.command_type == "save_project" and r.success for r in res)
        return CprSession.open(dest, allow_legacy=False), res

    exp_on, res_on = _run(True, True, "CbVcaOn")
    ch_on = {c.name: c for c in exp_on.channels}
    assert ch_on["Kick"].vca_group == "Group 1"
    assert ch_on["LeadVox"].vca_group == "Group 3"
    assert ch_on["KIK"].vca_group is None and ch_on["VOX"].vca_group is None
    assert sorted(c.name for c in exp_on.channels if c.channel_type == "vca") == [
        "ALL-VCA", "DRM-VCA", "FX-VCA", "KIK-VCA", "VOX-VCA",
    ]
    assert {r.command.target for r in res_on if r.command.command_type == "link_vca" and r.success} == {"KIK-VCA", "VOX-VCA"}

    exp_off_prune, res_off = _run(False, True, "CbVcaOffPrune")
    ch_off = {c.name: c for c in exp_off_prune.channels}
    assert ch_off["Kick"].vca_group is None and ch_off["LeadVox"].vca_group is None
    assert not any(r.command.command_type == "link_vca" for r in res_off)
    assert sorted(c.name for c in exp_off_prune.channels if c.channel_type == "vca") == ["ALL-VCA", "FX-VCA"]

    exp_off_keep, _ = _run(False, False, "CbVcaOffKeep")
    assert {c.name: c for c in exp_off_keep.channels}["Kick"].vca_group is None
    assert len([c for c in exp_off_keep.channels if c.channel_type == "vca"]) == 6


def test_cubase_leaf_vca_double_gain_guard_and_non_unity_preview_parity(tmp_path: Path) -> None:
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_vca_fader("DRM-VCA", controls_group="Group 10", volume_db=-2.0)
    b.add_vca_fader("MUS-VCA", controls_group="Group 11", volume_db=-1.5)
    b.add_group_channel("cMUS", output_bus="Stereo Out", vca_group="Group 11")
    f_kik = b.add_folder("KIK")
    b.add_group_channel("KIK", folder=f_kik, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("KIK-VCA", controls_group="Group 1", folder=f_kik, volume_db=-3.0, vca_group="Group 10")
    f_bas = b.add_folder("BASS")
    b.add_group_channel("BASS", folder=f_bas, link_to_folder=True, output_bus="Stereo Out", vca_group="Group 2")
    b.add_vca_fader("BASS-VCA", controls_group="Group 2", folder=f_bas, volume_db=-2.0)
    f_gtr = b.add_folder("GTR")
    b.add_group_channel("GTR", folder=f_gtr, link_to_folder=True, output_bus="cMUS")
    b.add_vca_fader("GTR-VCA", controls_group="Group 3", folder=f_gtr, volume_db=-1.0, vca_group="Group 11")
    tpl = tmp_path / "cb_guard_parity.cpr"
    tpl.write_bytes(b.build_bytes())

    tone = 0.2 * np.sin(2 * np.pi * 120 * np.arange(48000) / 48000)
    wavs = [tmp_path / n for n in ("Kick_In.wav", "Bass_In.wav", "Gtr_In.wav")]
    for w in wavs:
        _write_wav(w, tone, sr=48000)
    tcs = [_make_tc(w, gain_db=0.0, group="Mix") for w in wavs]
    cfg = default_config()
    cfg["cubase_link_template_vcas"] = True
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="CbParityOut")
    sess.transfer_manifest = [
        TransferEntry("e1", "Kick_In.wav", "Kick_In", "Mix"),
        TransferEntry("e2", "Bass_In.wav", "Bass_In", "Mix"),
        TransferEntry("e3", "Gtr_In.wav", "Gtr_In", "Mix"),
    ]
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Guard", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    fids = {f["name"]: f["id"] for f in sess.daw_state["cubase_0"]["folders"]}
    sess.daw_state["cubase_0"]["assignments"] = {"e1": fids["KIK"], "e2": fids["BASS"], "e3": fids["GTR"]}

    preview = proc.preview_signal_flow(sess)
    assert preview is not None
    assert preview.nodes["Kick_In"].vca_offset_db == pytest.approx(-5.0, abs=0.05)
    assert preview.nodes["Bass_In"].vca_offset_db == pytest.approx(0.0, abs=0.05)
    assert preview.nodes["Gtr_In"].vca_offset_db == pytest.approx(0.0, abs=0.05)

    dest = tmp_path / "CbParityOut" / "CbParityOut.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    exp = CprSession.open(dest, allow_legacy=False)
    ch_map = {c.name: c for c in exp.channels}
    assert ch_map["Kick_In"].vca_group == "Group 1"
    assert ch_map["Bass_In"].vca_group is None
    assert ch_map["Gtr_In"].vca_group is None
    sf_exp = sess.daw_state["cubase_0"]["signal_flow"]
    assert sf_exp["nodes"]["Kick_In"]["vca_offset_db"] == pytest.approx(preview.nodes["Kick_In"].vca_offset_db, abs=0.05)
    assert sf_exp["nodes"]["KIK"]["pre_insert_peak_db"] == pytest.approx(preview.nodes["KIK"].pre_insert_peak_db, abs=0.05)


def test_cubase_vca_parent_folder_parity_empty_group_direct_routing_and_preexisting_track(tmp_path: Path) -> None:
    """Cubase preview matches export for unpopulated live parent folders, pre-existing slaved tracks, empty VCA groups, and Direct Routing Summing Mode."""
    from cprlib import CprDirectRouting, CprDirectRoutingSlot
    from sessionpreplib.daw_processors.cubase_signal_flow import discover_cubase_folder_vcas
    from sessionpreplib.daw_processors.daw_topology_extractors import extract_cubase_template_snapshot
    from sessionpreplib.daw_processors.template_topology import evaluate_template_topology

    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    f_drm = b.add_folder("DRUMS")
    b.add_group_channel("DRUMS", folder=f_drm, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("DRUMS-VCA", controls_group="Group 1", folder=f_drm)
    f_kik = b.add_folder("KIK", parent=f_drm)
    b.add_group_channel("KIK", folder=f_kik, link_to_folder=True, output_bus="DRUMS")
    b.add_vca_fader("KIK-VCA", controls_group="Group 2", folder=f_kik)
    f_pre = b.add_folder("PRE")
    b.add_group_channel("PRE", folder=f_pre, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("PRE-VCA", controls_group="Group 3", folder=f_pre)
    b.add_audio_track("ExistingVox", folder=f_pre, output_bus="PRE", vca_group="Group 3")
    f_bad = b.add_folder("BAD")
    b.add_group_channel("BAD", folder=f_bad, link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("BAD-VCA", controls_group=None, folder=f_bad)
    tpl = tmp_path / "cb_edge_parity.cpr"
    tpl.write_bytes(b.build_bytes())

    parsed = CprSession.open(tpl, allow_legacy=False)
    binds = discover_cubase_folder_vcas(parsed)
    assert all(bind.vca_name != "BAD-VCA" for bind in binds.values())

    # Parent folder DRUMS is live (via child KIK) with 0 tracks assigned directly: preview & export BOTH prune DRUMS-VCA
    snap = extract_cubase_template_snapshot(tpl)
    assert snap is not None
    kik_fid = next(fid for fid in snap.ordered_folder_ids if snap.nodes_by_id[fid].name == "KIK")
    plan_on = evaluate_template_topology(snap, {"e1": kik_fid}, cleanup_enabled=True, link_template_vcas=True)
    assert "DRUMS-VCA" in plan_on.orphan_vcas_pruned and "KIK-VCA" not in plan_on.orphan_vcas_pruned
    assert "PRE-VCA" not in plan_on.orphan_vcas_pruned
    plan_off = evaluate_template_topology(snap, {"e1": kik_fid}, cleanup_enabled=True, link_template_vcas=False)
    assert "PRE-VCA" not in plan_off.orphan_vcas_pruned and "KIK-VCA" in plan_off.orphan_vcas_pruned

    wav = tmp_path / "Kick_In.wav"
    _write_wav(wav, 0.2 * np.sin(2 * np.pi * 120 * np.arange(48000) / 48000), sr=48000)
    tc = _make_tc(wav, gain_db=0.0, group="Drums")
    cfg = default_config()
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="CbEdgeOut")
    sess.transfer_manifest = [TransferEntry("e1", "Kick_In.wav", "Kick_In", "Drums")]
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Edge", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    fids = {f["name"]: f["id"] for f in sess.daw_state["cubase_0"]["folders"]}
    sess.daw_state["cubase_0"]["assignments"] = {"e1": fids["KIK"]}
    dest = tmp_path / "CbEdgeOut" / "CbEdgeOut.cpr"
    res = proc.transfer(sess, str(dest))
    assert any(r.command.command_type == "save_project" and r.success for r in res)
    exp = CprSession.open(dest, allow_legacy=False)
    surv_vcas = sorted(c.name for c in exp.channels if c.channel_type == "vca")
    assert surv_vcas == ["KIK-VCA", "PRE-VCA"]

    # Direct Routing Summing Mode BFS: Slot 0 -> Stereo Out (no VCA), Slot 1 -> cMUS (MUS-VCA) blocks GTR-VCA -> MUS-VCA
    b2 = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b2.add_vca_fader("MUS-VCA", controls_group="Group 10")
    b2.add_group_channel("cMUS", output_bus="Stereo Out", vca_group="Group 10")
    f_gtr = b2.add_folder("GTR")
    b2.add_group_channel("GTR", folder=f_gtr, link_to_folder=True, output_bus="Stereo Out")
    b2.add_vca_fader("GTR-VCA", controls_group="Group 1", folder=f_gtr, vca_group="Group 10")
    s2 = CprSession.from_bytes(b2.build_bytes(), allow_legacy=False)
    gtr_ch = next(c for c in s2.channels if c.name == "GTR")
    cmus_ch = next(c for c in s2.channels if c.name == "cMUS")
    object.__setattr__(gtr_ch, "direct_routing", CprDirectRouting(
        summing_mode=True, bypassed=False,
        slots=(CprDirectRoutingSlot(slot_index=1, enabled=True, destination_uid=cmus_ch.bus_uid, destination_name="cMUS"),),
    ))
    assert discover_cubase_folder_vcas(s2) == {}
