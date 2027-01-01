"""Unit tests for Fender Studio Pro signal-flow adapter, Mixtool/InputFX trim, and VCA/pan/send mapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import songlib
from songlib.lowlevel import build_mixtool_fxpreset_bytes

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.daw_processors.studiopro_audit import STUDIOPRO_FADER_MAX_DB
from sessionpreplib.daw_processors.studiopro_signal_flow import (
    TRIM_PLUGIN_INPUT_FX,
    TRIM_PLUGIN_MIXTOOL,
    inspect_studiopro_slot1_mixtool,
    normalize_studiopro_gain_mode,
    normalize_studiopro_trim_plugin,
    resolve_studiopro_track_staging,
    studiopro_to_mixer_session,
)
from sessionpreplib.daw_processors.studiopro_writer import build_mixtool_insert_spec
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    SessionContext,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor


def _make_wav_track(
    tmp_path: Path,
    name: str,
    amp: float,
    gain_db: float,
    *,
    ch: int = 1,
    grp: str = "Drums",
    sr: int = 48000,
) -> TrackContext:
    t = np.arange(sr) / sr
    sig = amp * np.sin(2 * np.pi * 120 * t)
    if ch == 2:
        sig = np.column_stack([sig, amp * np.cos(2 * np.pi * 120 * t)])
    p = tmp_path / name
    sf.write(p, sig.astype(np.float32), sr, subtype="PCM_24")
    tc = TrackContext(
        filename=name, filepath=str(p), audio_data=None, samplerate=sr, channels=ch,
        total_samples=sr, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0, group=grp,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=gain_db, method="rms",
        data={"gain_db": gain_db, "fader_offset": -gain_db},
    )
    return tc


def test_studiopro_track_staging_preserves_balance_rebalance_and_ceiling(tmp_path: Path) -> None:
    tc_hot = _make_wav_track(tmp_path, "hot_snare.wav", 0.9, gain_db=-12.5)
    tc_quiet = _make_wav_track(tmp_path, "quiet_pad.wav", 0.25, gain_db=4.4)
    cfg = default_config()
    cfg["_fader_ceiling_db"] = STUDIOPRO_FADER_MAX_DB
    sess = SessionContext(
        tracks=[tc_hot, tc_quiet], output_tracks=[tc_hot, tc_quiet], config=cfg, processors=[PeakCappedRmsProcessor()]
    )

    # Rebalanced with 4.0 dB headroom against Studio Pro's +10.0 dB fader ceiling
    apply_group_gains(sess, linked_groups=set(), headroom_db=4.0, anchor=None, allow_disk_reload=False)
    p_hot = resolve_studiopro_track_staging(sess, tc_hot, gain_mode="clip_gain_and_fader")
    p_quiet = resolve_studiopro_track_staging(sess, tc_quiet, gain_mode="clip_gain_and_fader")
    assert p_hot.fader_db <= STUDIOPRO_FADER_MAX_DB and p_hot.fader_db <= 6.1
    assert abs((p_hot.clip_gain_db + p_hot.fader_db) - (p_quiet.clip_gain_db + p_quiet.fader_db)) < 0.01

    # Un-rebalanced hot track respects +10.0 dB ceiling while preserving 0.00 dB net gain
    tc_raw = _make_wav_track(tmp_path, "raw_hot.wav", 0.9, gain_db=-12.5)
    sess_raw = SessionContext(tracks=[tc_raw], output_tracks=[tc_raw], config=cfg)
    p_cg = resolve_studiopro_track_staging(sess_raw, tc_raw, gain_mode="clip_gain_and_fader")
    assert p_cg.fader_db == pytest.approx(10.0, abs=0.01)
    assert (p_cg.clip_gain_db + p_cg.fader_db) == pytest.approx(0.0, abs=0.01)
    p_tr = resolve_studiopro_track_staging(sess_raw, tc_raw, gain_mode="trim_and_fader", apply_trim_gain=True)
    assert p_tr.fader_db == pytest.approx(10.0, abs=0.01)
    assert (p_tr.trim_gain_db + p_tr.fader_db) == pytest.approx(0.0, abs=0.01)

    # Unity, Off, apply_trim_gain=False, and normalizers
    sess_u = SessionContext(tracks=[tc_quiet], output_tracks=[tc_quiet], config=cfg, gain_staging_mode=GAIN_STAGING_UNITY)
    pu = resolve_studiopro_track_staging(sess_u, tc_quiet, gain_mode="clip_gain_and_fader")
    assert pu.clip_gain_db == pytest.approx(4.4, abs=0.01) and pu.fader_db == pytest.approx(0.0)
    sess_off = SessionContext(tracks=[tc_quiet], output_tracks=[tc_quiet], config=cfg, gain_staging_mode=GAIN_STAGING_OFF)
    poff = resolve_studiopro_track_staging(sess_off, tc_quiet, gain_mode="clip_gain_and_fader")
    assert poff.clip_gain_db == 0.0 and poff.trim_gain_db == 0.0 and poff.fader_db == 0.0
    p_no_trim = resolve_studiopro_track_staging(sess_raw, tc_raw, gain_mode="trim_and_fader", apply_trim_gain=False)
    assert p_no_trim.trim_gain_db == 0.0 and p_no_trim.fader_db == 0.0
    assert normalize_studiopro_gain_mode("event_gain_and_fader") == "clip_gain_and_fader"
    assert normalize_studiopro_gain_mode("event_gain_unity") == "clip_gain_and_fader"
    assert normalize_studiopro_gain_mode("trim") == "trim_and_fader"
    assert normalize_studiopro_trim_plugin("mixtool") == TRIM_PLUGIN_MIXTOOL
    assert normalize_studiopro_trim_plugin("unknown") == TRIM_PLUGIN_INPUT_FX


def test_studiopro_slot1_mixtool_inspection_validates_clean_bypassed_and_dirty_states() -> None:
    b = songlib.SongSessionBuilder(title="MixtoolCheck")
    b.add_bus_folder("CleanBus", inserts=(build_mixtool_insert_spec(-3.5),))
    b.add_bus_folder("BypBus", inserts=(build_mixtool_insert_spec(-2.0, bypassed=True),))
    dirty_bytes = build_mixtool_fxpreset_bytes(gain_db=-1.5, invert_phase_l=True)
    dirty_spec = songlib.SongInsertSpec(
        name="Mixtool",
        class_id=songlib.constants.MIXTOOL_CLASS_ID,
        preset_type="fxpreset",
        category="AudioEffect",
        sub_category="(Native)/Tool",
        preset_bytes=dirty_bytes,
    )
    b.add_bus_folder("DirtyBus", inserts=(dirty_spec,))
    b.add_bus_folder(
        "OtherBus",
        inserts=(songlib.SongInsertSpec(name="Pro EQ", class_id="{D9AE9ACD-69B4-4B43-B8D5-983E39C559A5}"),),
    )
    song = songlib.SongSession.from_bytes(b.to_bytes())

    clean = inspect_studiopro_slot1_mixtool(song.find_channel("CleanBus"))
    assert clean is not None and clean.is_clean_donor and not clean.is_bypassed
    assert clean.gain_db == pytest.approx(-3.5, abs=0.05)

    byp = inspect_studiopro_slot1_mixtool(song.find_channel("BypBus"))
    assert byp is not None and byp.is_bypassed and not byp.is_clean_donor

    dirty = inspect_studiopro_slot1_mixtool(song.find_channel("DirtyBus"))
    assert dirty is not None and not dirty.is_clean_donor

    assert inspect_studiopro_slot1_mixtool(song.find_channel("OtherBus")) is None


def test_studiopro_mixer_map_captures_vca_cascade_dual_pan_sends_and_filters_sidechain() -> None:
    b = songlib.SongSessionBuilder(title="RoutingCheck")
    b.add_vca("VCA Master", volume_db=-2.0)
    b.add_vca("VCA Drums", volume_db=-3.0, vca_parent="VCA Master")
    b.add_bus("Reverb", kind="AudioEffectChannel", output_name="Main")
    b.add_bus("CompBus", kind="AudioGroupChannel", output_name="Main")
    b.add_bus_folder("Drums", output_name="Main")
    b.add_folder("Overheads", parent_folder="Drums")
    b.add_audio_track(
        "OH",
        format="Stereo",
        pan=-0.5,
        pan_right=0.75,
        pan_stereo_mode=1,
        output_name="Drums",
        vca_parent="VCA Drums",
        parent_folder="Overheads",
        sends=(
            songlib.SongSendSpec(destination_name="Reverb", level_db=-12.0, pre_fader=True),
        ),
    )
    song = songlib.SongSession.from_bytes(b.to_bytes())

    mmap = studiopro_to_mixer_session(song, trim_plugin=TRIM_PLUGIN_INPUT_FX, apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert mmap.pan_law_db == pytest.approx(-3.0)
    assert by_name["Drums"].track_type == "RoutingFolder"
    assert by_name["Reverb"].track_type == "Aux"
    assert by_name["CompBus"].track_type == "Aux"
    assert by_name["Main"].track_type == "Master"

    oh = by_name["OH"]
    assert oh.vca_offset_db == pytest.approx(-5.0, abs=0.05)
    assert oh.pan_left == pytest.approx(-50.0, abs=0.5)
    assert oh.pan_right == pytest.approx(75.0, abs=0.5)
    assert len(oh.sends) == 1 and oh.sends[0].is_pre_fader and oh.sends[0].volume_db == pytest.approx(-12.0, abs=0.1)

    # Nested plain subfolder 'Overheads' maps to enclosing Bus Folder 'Drums'
    oh_fid = next(k for k, v in mmap.folder_id_to_bus_name.items() if v == "Drums" and k.startswith("folder:"))
    assert mmap.folder_id_to_track_name[oh_fid] == "Drums"
    assert by_name["Drums"].slot_a_trim is not None
    assert by_name["Drums"].slot_a_trim.plugin_id == "studiopro:input_fx"
    assert by_name["Drums"].slot_a_trim.gain_db == pytest.approx(0.0)
    assert by_name["Drums"].slot_a_trim.pre_slot_a is True
    assert mmap.mixer.donor_trim_by_format is not None
    donor = mmap.mixer.donor_trim_by_format["Stereo"]
    assert donor.plugin_id == "studiopro:input_fx" and donor.pre_slot_a is True


def test_studiopro_signal_flow_stages_input_fx_even_with_slot1_compressor_and_detects_mixtool_block(
    tmp_path: Path,
) -> None:
    tpl_path = tmp_path / "BusCompTemplate.song"
    b = songlib.SongSessionBuilder(title="BusComp")
    b.add_bus("MixBus", kind="AudioGroupChannel", output_name="Main", inserts=(build_mixtool_insert_spec(0.0),))
    b.add_bus(
        "DrumSub",
        kind="AudioGroupChannel",
        output_name="MixBus",
        inserts=(songlib.SongInsertSpec(name="Compressor", class_id="{00000000-0000-0000-0000-000000000002}"),),
    )
    b.add_bus_folder(
        "Drums",
        output_name="DrumSub",
        inserts=(songlib.SongInsertSpec(name="Compressor", class_id="{00000000-0000-0000-0000-000000000001}"),),
    )
    b.add_bus_folder(
        "Bass",
        output_name="DrumSub",
        inserts=(songlib.SongInsertSpec(name="Compressor", class_id="{00000000-0000-0000-0000-000000000003}"),),
    )
    b.save(tpl_path)

    t1 = _make_wav_track(tmp_path, "kick.wav", 0.5, gain_db=0.0, ch=1, grp="Drums")
    t2 = _make_wav_track(tmp_path, "snare.wav", 0.5, gain_db=0.0, ch=1, grp="Drums")
    t3 = _make_wav_track(tmp_path, "bass.wav", 0.5, gain_db=0.0, ch=1, grp="Bass")
    cfg = default_config()
    cfg["studiopro_stage_bus_faders"] = True
    cfg["studiopro_apply_trim_gain"] = True
    cfg["studiopro_trim_plugin"] = TRIM_PLUGIN_INPUT_FX
    sess = SessionContext(tracks=[t1, t2, t3], output_tracks=[t1, t2, t3], config=cfg)
    sess.transfer_manifest = [
        TransferEntry("e1", "kick.wav", "Kick", "Drums"),
        TransferEntry("e2", "snare.wav", "Snare", "Drums"),
        TransferEntry("e3", "bass.wav", "Bass", "Bass"),
    ]

    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="BusComp", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["studiopro_0"]["folders"]
    drums_fid = next(f["id"] for f in folders if f["name"] == "Drums")
    bass_fid = next(f["id"] for f in folders if f["name"] == "Bass")
    assert not any(f["name"] == "DrumSub" for f in folders)
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": drums_fid, "e2": drums_fid, "e3": bass_fid}

    # With InputFX trim, existing Slot 1 Compressors NEVER block bus staging
    graph_fx = proc.preview_signal_flow(sess)
    assert graph_fx is not None
    assert graph_fx.nodes["Drums"].slot_a_blocked_error is None
    assert graph_fx.nodes["DrumSub"].slot_a_blocked_error is None
    assert graph_fx.nodes["DrumSub"].recommended_trim_db < 0.0

    # With Mixtool Slot 1 trim, Aux bus with occupied Slot 1 Compressor is cleanly flagged as blocked
    sess.config["studiopro_trim_plugin"] = TRIM_PLUGIN_MIXTOOL
    graph_mt = proc.preview_signal_flow(sess)
    assert graph_mt is not None
    assert graph_mt.nodes["DrumSub"].slot_a_blocked_error is not None


def test_studiopro_input_fx_stages_all_active_folders_and_buses_uniformly(tmp_path: Path) -> None:
    tpl_path = tmp_path / "PureFolders.song"
    b = songlib.SongSessionBuilder(title="PureFolders")
    b.add_bus(
        "MixBus",
        kind="AudioGroupChannel",
        output_name="Main",
        inserts=(songlib.SongInsertSpec(name="Pro EQ", class_id="{D9AE9ACD-69B4-4B43-B8D5-983E39C559A5}"),),
    )
    b.add_bus_folder("Drums", output_name="MixBus")
    b.add_bus_folder("Bass", output_name="MixBus")
    b.save(tpl_path)

    t1 = _make_wav_track(tmp_path, "kick.wav", 0.5, gain_db=0.0, ch=1, grp="Drums")
    t2 = _make_wav_track(tmp_path, "bass.wav", 0.5, gain_db=0.0, ch=1, grp="Bass")
    cfg = default_config()
    cfg["studiopro_stage_bus_faders"] = True
    cfg["studiopro_apply_trim_gain"] = True
    cfg["studiopro_trim_plugin"] = TRIM_PLUGIN_INPUT_FX
    sess = SessionContext(tracks=[t1, t2], output_tracks=[t1, t2], config=cfg)
    sess.transfer_manifest = [
        TransferEntry("e1", "kick.wav", "Kick", "Drums"),
        TransferEntry("e2", "bass.wav", "Bass", "Bass"),
    ]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="PureFolders", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["studiopro_0"]["folders"]
    d_fid = next(f["id"] for f in folders if f["name"] == "Drums")
    b_fid = next(f["id"] for f in folders if f["name"] == "Bass")
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": d_fid, "e2": b_fid}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    assert graph.balance_validation["status"] == "verified"
    for bname in ("Drums", "Bass", "MixBus"):
        assert graph.nodes[bname].staged is True
        assert graph.nodes[bname].governing in ("Peak", "RMS")
        assert graph.nodes[bname].slot_a_trim_plugin == "Channel Input Trim"
        assert bname in graph.recommended_slot_a_trims()
    assert graph.nodes["MixBus"].slot_a_blocked_error is None
    assert graph.recommended_slot_a_trims()["MixBus"] < 0.0

    # Pre-existing non-zero InputFX gain IS preserved as slot_a_trim
    ed = songlib.SongSessionEditor.open(tpl_path)
    ed.channel("Drums").set_input_gain_db(-3.0)
    song_pre = songlib.SongSession.from_bytes(ed.to_bytes())
    mmap_pre = studiopro_to_mixer_session(song_pre, trim_plugin=TRIM_PLUGIN_INPUT_FX, apply_trim_gain=True)
    drums_trk = next(t for t in mmap_pre.mixer.tracks if t.name == "Drums")
    assert drums_trk.slot_a_trim is not None and drums_trk.slot_a_trim.gain_db == pytest.approx(-3.0, abs=0.05)


def test_studiopro_mixtool_bypassed_not_blocked_mono_bus_and_stereo_balance_pan(tmp_path: Path) -> None:
    tpl_path = tmp_path / "BypassAndPan.song"
    b = songlib.SongSessionBuilder(title="BypassAndPan")
    b.add_bus("MixBus", kind="AudioGroupChannel", output_name="Main", inserts=(build_mixtool_insert_spec(0.0),))
    b.add_bus(
        "BypassedSub",
        kind="AudioGroupChannel",
        output_name="MixBus",
        inserts=(
            build_mixtool_insert_spec(-2.0, bypassed=True),
            songlib.SongInsertSpec(name="Pro EQ", class_id="{D9AE9ACD-69B4-4B43-B8D5-983E39C559A5}"),
        ),
    )
    b.add_bus("MonoBus", kind="AudioGroupChannel", output_name="MixBus")
    b.add_audio_track("BalancedPad", format="Stereo", pan=-0.5, pan_stereo_mode=0, output_name="MixBus")
    raw_bytes = b.to_bytes()
    # Mark MonoBus speakerType as Mono in Devices/audiomixer.xml
    buf = songlib.lowlevel.SongBuffer.from_bytes(raw_bytes)
    mixer_xml = buf.read_text("Devices/audiomixer.xml")
    idx = mixer_xml.find('name="MonoBus"')
    spk_idx = mixer_xml.find('type="Stereo"', idx)
    mixer_xml = mixer_xml[:spk_idx] + 'type="Mono"' + mixer_xml[spk_idx + len('type="Stereo"') :]
    buf.write_text("Devices/audiomixer.xml", mixer_xml)
    tpl_path.write_bytes(buf.to_bytes())

    song = songlib.SongSession.open(tpl_path)
    mmap = studiopro_to_mixer_session(song, trim_plugin=TRIM_PLUGIN_MIXTOOL, apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["MonoBus"].format == "Mono"
    assert by_name["BalancedPad"].stereo_balance == pytest.approx(-50.0, abs=0.5)
    assert by_name["BypassedSub"].slot_a_trim is not None and by_name["BypassedSub"].slot_a_trim.is_bypassed

    t1 = _make_wav_track(tmp_path, "kick.wav", 0.5, gain_db=0.0, ch=1, grp="Drums")
    cfg = default_config()
    cfg["studiopro_trim_plugin"] = TRIM_PLUGIN_MIXTOOL
    sess = SessionContext(tracks=[t1], output_tracks=[t1], config=cfg)
    sess.transfer_manifest = [TransferEntry("e1", "kick.wav", "Kick", "Drums")]
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="BypassAndPan", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    byp_fid = next(f["id"] for f in sess.daw_state["studiopro_0"]["folders"] if f["name"] == "BypassedSub")
    sess.daw_state["studiopro_0"]["assignments"] = {"e1": byp_fid}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    assert graph.nodes["BypassedSub"].slot_a_blocked_error is None
