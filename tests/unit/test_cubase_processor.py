"""Unit and round-trip tests for CubaseDawProcessor, template audit, Strip Silence, and atomic output."""

from __future__ import annotations

import os
from pathlib import Path

from cprlib import (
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
