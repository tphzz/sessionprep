"""Comprehensive unit tests covering PTX Extension Phases 1-6:
- Smart unit/time/note/key/slot/color/fps/pull parsers (units.py)
- Phase 1: Custom busses (Mono/Stereo/5.1/7.1.4 + subpaths), rename_bus, track I/O & multi-out,
  sends A-J (add/update/clear/pan/auto-guard), user_delay, set_track_folder + cycle guard,
  remove_tracks + folder child guard & cascade, Pro Tools -3.01 dB panning law verification
- Phase 2: Tempo map + conductor, meter map, key signatures, all 19 SMPTE rates, 9 pull codes,
  transport loop/record mode, multi-point track/send/clip-gain/plugin automation (Samples & Ticks)
- Phase 3: MIDI clips (notes, CC, PB, Prog+Bank, ChAT, PolyAT, SysEx), empty_midi_track,
  clip loops (0x242B), sync points, 34B centered crossfade, move/trim/split/place/delete clip,
  alternate playlists, anonymous playlist fix, clip groups + dissolve
- Phase 4: All 17 Avid stock AAX plugins (elck, All , MD_3, PiII) encode -> parse -> decode
  round-trips, multi-mono 0x2617, insert state/params/remove, single- & multi-chunk .tfx presets
  and AaxPresetLibrary triad/wildcard matching + corrupt-file isolation
- Phase 5: Blob-free create_blank_ptx_bytes(), build_index_0002_from_scratch(), donorless
  write_offline_ptx_session(ptxt_path=None)
- Phase 6: Unified PtxSession.open().edit(), PtxSessionBuilder, PtxSessionSpec JSON round-trip,
  relink_check(), verify_directory_0002(), rebuild_directory_0002(), diff_ptx_sessions(), diff_ptx_chunks()
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

import pytest

from sessionpreplib.ptx import (
    FPS_CODE_MAP,
    STOCK_AVID_PLUGINS,
    AaxPresetLibrary,
    BarBeat,
    Ms,
    OfflineAudioTrackRequest,
    OfflinePtxWriteRequest,
    PtxAutomationPoint,
    PtxBusRequest,
    PtxClipLoop,
    PtxInsertRequest,
    PtxKeySignature,
    PtxMeterEvent,
    PtxMidiClipRequest,
    PtxMidiControlEvent,
    PtxMidiControlLane,
    PtxMidiNote,
    PtxMidiSysEx,
    PtxNotFoundError,
    PtxPatchBuilder,
    PtxSendPatch,
    PtxSendRequest,
    PtxSession,
    PtxSessionBuilder,
    PtxSessionSpec,
    PtxTempoEvent,
    PtxValidationError,
    Samples,
    Seconds,
    Ticks,
    Timecode,
    build_index_0002_from_scratch,
    create_blank_ptx_bytes,
    decode_insert_parameters,
    decrypt_ptx,
    diff_ptx_chunks,
    diff_ptx_sessions,
    encrypt_ptx,
    format_key_signature,
    lookup_stock_plugin,
    pan_gains,
    parse_color_index,
    parse_fps_code,
    parse_key_signature,
    parse_note_number,
    parse_pull_code,
    parse_slot_index,
    parse_time_to_samples,
    parse_time_to_ticks,
    patch_add_buses,
    patch_add_insert,
    patch_add_midi_clip,
    patch_empty_midi_track,
    patch_key_signatures,
    patch_meter_map,
    patch_remove_tracks,
    patch_rename_bus,
    patch_set_track_folder,
    patch_tempo_map,
    patch_timeline_transport,
    patch_track_automation,
    patch_track_io,
    patch_track_sends,
    patch_track_user_delay,
    read_tfx_preset,
    rebuild_directory_0002,
    relink_check,
    validate_index_0002,
    verify_directory_0002,
    write_offline_ptx_session,
)
from sessionpreplib.ptx.writer_midi import serialize_centered_fade_262f


def _write_test_wav(path: Path, *, sr: int = 48000, channels: int = 1, sampwidth: int = 3, frames: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(b"\x00" * (frames * channels * sampwidth))
    return path


def _make_tfx_bytes(
    *, mfr: bytes = b"FabF", prod: bytes = b"FQ3 ", pid: bytes = b"FQ3s", chunks: list[tuple[bytes, bytes]]
) -> bytes:
    """Build a synthetic valid single-chunk or multi-chunk Pro Tools .tfx preset file."""
    body = bytearray()
    for tag, payload in chunks:
        csz = 24 + len(payload)
        body.extend(struct.pack(">II", csz, 1) + mfr + prod + pid + tag + payload)
    return bytes(body)


def _sample_session_bytes(tmp_path: Path | None = None) -> bytes:
    """Build a compact multi-track donorless session for patcher tests."""
    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24, tempo=120.0, meter=(4, 4))
    drums = b.add_bus("Drums", format="Stereo")
    verb = b.add_bus("Verb", format="Stereo")
    rf = b.add_folder("DRUMS", routing=True, format="Stereo", input=drums)
    kick = b.add_audio_track("Kick", format="Mono", folder=rf, output=drums)
    if tmp_path is not None:
        wav = _write_test_wav(tmp_path / "Audio Files" / "Kick.wav", sr=48000, channels=1, frames=96000)
        kick.add_clip(wav, at=0, length=96000, clip_name="Kick_01")
    b.add_aux_track("VerbAux", format="Stereo", input=verb)
    b.add_midi_track("SynthMIDI")
    b.add_instrument_track("Keys", format="Stereo")
    b.add_master_track("Master", format="Stereo")
    return b.to_bytes()


# ---------------------------------------------------------------------------
# Layer 1: Smart Units & Converters
# ---------------------------------------------------------------------------


def test_units_time_note_key_slot_color_fps_pull() -> None:
    assert parse_time_to_samples(Samples(1000), sample_rate=48000) == 1000
    assert parse_time_to_samples(Seconds(1.5), sample_rate=48000) == 72000
    assert parse_time_to_samples("2.5s", sample_rate=48000) == 120000
    assert parse_time_to_samples(Ms(10), sample_rate=48000) == 480
    assert parse_time_to_samples("500ms", sample_rate=48000) == 24000
    assert parse_time_to_samples(BarBeat(1, 1, 0), sample_rate=48000, tempo_bpm=120.0) == 0
    assert parse_time_to_samples("bar:2", sample_rate=48000, tempo_bpm=120.0, meter=(4, 4)) == 96000
    assert parse_time_to_samples("2 bars", sample_rate=48000, tempo_bpm=120.0, is_duration=True) == 192000
    assert parse_time_to_samples(Timecode("01:00:01:00"), sample_rate=48000, fps=24.0, start_seconds=3600.0) == 48000
    assert parse_time_to_ticks(Ticks(960000), sample_rate=48000) == 960000
    assert parse_time_to_ticks("bar:2", sample_rate=48000, tempo_bpm=120.0, meter=(4, 4)) == 3_840_000

    assert parse_note_number("C4") == 60
    assert parse_note_number("F#3") == 54
    assert parse_note_number("Bb2") == 46
    assert parse_note_number(72) == 72
    with pytest.raises(PtxValidationError):
        parse_note_number(128)
    with pytest.raises(PtxValidationError):
        parse_note_number("H4")

    assert parse_key_signature("C major") == (0, True)
    assert parse_key_signature("D minor") == (-1, False)
    assert parse_key_signature("F#m") == (3, False)
    assert format_key_signature(-1, False) == "D minor"
    assert format_key_signature(2, True) == "D major"

    assert parse_slot_index("A") == 0
    assert parse_slot_index("j") == 9
    assert parse_slot_index(4) == 4
    with pytest.raises(PtxValidationError):
        parse_slot_index("K")

    assert parse_color_index("red") >= 0
    assert parse_color_index("#ff0000") >= 0
    assert parse_color_index(12) == 12
    assert parse_fps_code("23.976") in FPS_CODE_MAP
    assert parse_fps_code("29.97df") in FPS_CODE_MAP
    assert parse_pull_code("0.1% down") == 11988
    assert parse_pull_code("none") == 12000


# ---------------------------------------------------------------------------
# Phase 1: Busses, Routing, Sends, User Delay, Folders, Track Removal, Pan Law
# ---------------------------------------------------------------------------


def test_phase1_buses_routing_sends_delay_folders_and_removal(tmp_path: Path) -> None:
    raw = _sample_session_bytes(tmp_path)
    # 1. Add custom Mono, Stereo, 5.1, and 7.1.4 busses
    raw, added = patch_add_buses(
        raw,
        [
            PtxBusRequest("MonoBus", track_format="Mono"),
            PtxBusRequest("MixBus", track_format="Stereo"),
            PtxBusRequest("SurroundBus", track_format="5.1"),
            PtxBusRequest("AtmosBus", track_format="7.1.4", create_subpaths=False),
        ],
    )
    assert len(added) == 4
    sess = PtxSession.from_bytes(raw)
    bus_names = {p.name for p in sess.signal_paths if p.source_chunk == "0x2603"}
    assert {"MonoBus", "MixBus", "SurroundBus", "AtmosBus"}.issubset(bus_names)
    assert sess.bus("MixBus").channel_count == 2
    assert sess.bus("SurroundBus").channel_count == 6

    # 2. Rename bus updates 0x2603 and track routing references
    raw, _ = patch_rename_bus(raw, "Drums", "DrumSub")
    sess = PtxSession.from_bytes(raw)
    assert sess.track("Kick").main_output is not None
    assert sess.track("Kick").main_output.name == "DrumSub"

    # 3. Track I/O (input + output + Ctrl+Click multi-output)
    raw, _ = patch_track_io(raw, "Kick", input_bus="MonoBus", output_bus="MixBus", additional_outputs=["DrumSub"])
    sess = PtxSession.from_bytes(raw)
    kick = sess.track("Kick")
    assert kick.input_path is not None and kick.input_path.name == "MonoBus"
    assert kick.main_output is not None and kick.main_output.name == "MixBus"
    assert any(o.name == "DrumSub" for o in kick.additional_outputs)

    # 4. Sends A-J add, update, pan, and clear
    raw, _ = patch_track_sends(
        raw, "Kick", "A", PtxSendRequest("Kick", "A", "Verb", level_db=-10.0, is_pre_fader=True, pan_left=-50, pan_right=50)
    )
    sess = PtxSession.from_bytes(raw)
    send_a = sess.track("Kick").send("A")
    assert send_a is not None
    assert send_a.destination.name == "Verb"
    assert send_a.is_pre_fader is True
    assert send_a.volume_db == pytest.approx(-10.0, abs=0.25)

    raw, _ = patch_track_sends(raw, "Kick", "A", PtxSendPatch(level_db=-4.5, is_muted=True, is_inactive=True))
    sess = PtxSession.from_bytes(raw)
    send_a2 = sess.track("Kick").send(0)
    assert send_a2 is not None and send_a2.is_muted is True and send_a2.is_active is False
    assert send_a2.volume_db == pytest.approx(-4.5, abs=0.25)

    raw, _ = patch_track_sends(raw, "Kick", "A", None)
    assert PtxSession.from_bytes(raw).track("Kick").send("A") is None

    # 5. User delay samples
    raw, _ = patch_track_user_delay(raw, {"Kick": 42, "VerbAux": -15})
    sess = PtxSession.from_bytes(raw)
    assert sess.track("Kick").user_delay_samples == 42
    assert sess.track("VerbAux").user_delay_samples == -15

    # 6. Reparent folder & cycle guard
    raw, _ = patch_set_track_folder(raw, "VerbAux", "DRUMS")
    assert PtxSession.from_bytes(raw).track("VerbAux").parent_folder_uuid == PtxSession.from_bytes(raw).track("DRUMS").uuid_braced
    with pytest.raises(PtxValidationError):
        patch_set_track_folder(raw, "DRUMS", "DRUMS")

    # 7. Track removal: non-empty folder guard + cascade removal
    with pytest.raises(PtxValidationError):
        patch_remove_tracks(raw, ["DRUMS"], cascade_folder_children=False)
    raw, removed = patch_remove_tracks(raw, ["DRUMS"], cascade_folder_children=True)
    assert set(removed) == {"DRUMS", "Kick", "VerbAux"}
    sess = PtxSession.from_bytes(raw)
    assert "Kick" not in {t.name for t in sess.tracks}
    assert validate_index_0002(sess.decrypted)


def test_pro_tools_pan_law_constant_power_benchmark() -> None:
    """Verify pan_gains(-3.0103 dB) matches Pro Tools constant-power law across the sweep."""
    for pan in range(-100, 101, 10):
        lg, rg = pan_gains(float(pan), pan_law_db=-3.010299956639812)
        assert math.hypot(lg, rg) == pytest.approx(1.0, abs=1e-4)
    cl, cr = pan_gains(0.0, pan_law_db=-3.010299956639812)
    assert 20.0 * math.log10(cl) == pytest.approx(-3.0103, abs=1e-3)
    assert cr == pytest.approx(cl, abs=1e-6)


# ---------------------------------------------------------------------------
# Phase 2: Timing, Session Setup, and Multi-Point Automation
# ---------------------------------------------------------------------------


def test_phase2_tempo_meter_keysig_transport_and_automation(tmp_path: Path) -> None:
    raw = _sample_session_bytes(tmp_path)
    assert len(FPS_CODE_MAP) == 19

    raw, _ = patch_tempo_map(raw, [PtxTempoEvent(0, 128.0), PtxTempoEvent(3_840_000, 140.0)], conductor_enabled=True)
    raw, _ = patch_meter_map(raw, [PtxMeterEvent(0, 6, 8, bar=1), PtxMeterEvent(2_880_000, 4, 4, bar=2)])
    raw, _ = patch_key_signatures(raw, [PtxKeySignature(0, is_major=False, sharps=-1), PtxKeySignature(3_840_000, is_major=True, sharps=2)])
    raw, _ = patch_timeline_transport(raw, fps="29.97df", pull="0.1% down", loop_playback=True, record_mode="quick_punch")

    sess = PtxSession.from_bytes(raw)
    assert len(sess.tempo_events) == 2
    assert sess.tempo_events[0].bpm == pytest.approx(128.0, abs=0.05)
    assert sess.tempo_events[1].bpm == pytest.approx(140.0, abs=0.05)
    assert [(m.numerator, m.denominator) for m in sess.meter_events] == [(6, 8), (4, 4)]
    assert [(k.sharps, k.is_major) for k in sess.key_signatures] == [(-1, False), (2, True)]
    assert sess.info.pull_code == 11988
    assert sess.info.loop_playback is True
    assert sess.info.record_mode_code == 3
    assert sess.info.record_mode == "QuickPunch"

    # Multi-point track volume, mute, pan automation (Samples & Ticks)
    raw, _ = patch_track_automation(
        raw, "Kick", "volume", [PtxAutomationPoint(0, -6.0), PtxAutomationPoint(48000, 0.0), PtxAutomationPoint(96000, -12.0)],
    )
    raw, _ = patch_track_automation(raw, "Kick", "mute", [(0, 0.0), (24000, 1.0)])
    raw, _ = patch_track_automation(raw, "Kick", "pan_left", [(0, -100.0), (48000, 100.0)])

    # Multi-point send automation + overwrite guard
    raw, _ = patch_track_sends(raw, "Kick", "A", PtxSendRequest("Kick", "A", "Verb", level_db=-6.0))
    pb = PtxPatchBuilder.from_bytes(raw)
    pb.set_send_automation("Kick", "A", "level", [(0, -12.0), (48000, -3.0)])
    pb.add_insert(PtxInsertRequest("Kick", "A", "Trim", params={"gain_db": -2.0}))
    pb.set_plugin_automation("Kick", "A", "Gain", [(0, 0.5), (48000, 0.755)], param_index=0)
    raw, _ = pb.build()

    # Guard against accidental destruction of multi-point send automation
    with pytest.raises(PtxValidationError):
        patch_track_sends(raw, "Kick", "A", PtxSendPatch(level_db=0.0), overwrite_automation=False)

    sess = PtxSession.from_bytes(raw)
    kick = sess.track("Kick")
    vol_lane = kick.volume_automation
    assert vol_lane is not None
    assert len(vol_lane.points) == 3
    assert vol_lane.points[1].value == pytest.approx(0.0, abs=0.2)
    assert len(kick.inserts[0].automation) == 1
    assert len(kick.inserts[0].automation[0].points) == 2
    assert validate_index_0002(sess.decrypted)


# ---------------------------------------------------------------------------
# Phase 3: MIDI, Loops, Sync Points, Fades, Clip Ops, Playlists, Clip Groups
# ---------------------------------------------------------------------------


def test_phase3_midi_clips_sysex_and_empty_midi(tmp_path: Path) -> None:
    raw = _sample_session_bytes(tmp_path)
    req = PtxMidiClipRequest(
        track_name="SynthMIDI",
        name="LeadLine",
        start_tick=0,
        length_ticks=3_840_000,
        notes=(
            PtxMidiNote(0, 60, 480_000, 100),
            PtxMidiNote(960_000, 64, 480_000, 110),
        ),
        control_lanes=(
            PtxMidiControlLane(1, "pitch_bend", 0, [PtxMidiControlEvent(0, 0), PtxMidiControlEvent(480_000, 4096)]),
            PtxMidiControlLane(2, "cc", 64, [PtxMidiControlEvent(0, 127), PtxMidiControlEvent(960_000, 0)]),
            PtxMidiControlLane(3, "program_change", 0, [PtxMidiControlEvent(0, (1 << 15) | (2 << 8) | 5)]),
            PtxMidiControlLane(4, "channel_pressure", 0, [PtxMidiControlEvent(0, 80)]),
        ),
        sysex=(PtxMidiSysEx(0, b"\xf0\x7e\x7f\x06\x01\xf7"),),
        clip_loop=PtxClipLoop(mode=1, count=4),
    )
    raw, _ = patch_add_midi_clip(raw, req)
    sess = PtxSession.from_bytes(raw)
    assert len(sess.midi_clips) == 1
    assert len(sess.midi_chunks) == 1
    mc = sess.midi_chunks[0]
    assert [(n.pitch, n.velocity) for n in mc.notes] == [(60, 100), (64, 110)]
    assert len(mc.control_lanes) == 4
    prog_lane = next(lane for lane in mc.control_lanes if lane.lane_type_code == 3)
    assert len(prog_lane.program_banks) == 1 and prog_lane.program_banks[0].program == 5
    assert len(mc.sysex) == 1 and mc.sysex[0].data == b"\xf0\x7e\x7f\x06\x01\xf7"
    pls = sess.midi_playlists.get("SynthMIDI", [])
    assert len(pls) == 1 and pls[0].clip_loop is not None and pls[0].clip_loop.count == 4

    raw, _ = patch_empty_midi_track(raw, "SynthMIDI")
    assert PtxSession.from_bytes(raw).midi_playlists.get("SynthMIDI", []) == []


def test_phase3_clip_ops_loops_sync_playlists_and_clip_groups(tmp_path: Path) -> None:
    raw = _sample_session_bytes(tmp_path)
    # 34-byte centered crossfade serializer check
    cf34 = serialize_centered_fade_262f("crossfade", 4800)
    assert len(cf34) >= 34

    pb = PtxPatchBuilder.from_bytes(raw)
    pb.set_sync_point(0, 2400)
    pb.set_clip_loop("Kick", 0, PtxClipLoop(mode=1, count=2))
    pb.split_clip("Kick", 0, 48000)
    pb.move_clip("Kick", 48000, 60000)
    pb.place_clip("Kick", 0, 120000)
    pb.add_playlist("Kick", "Kick.01")
    pb.fix_anonymous_playlists()
    raw, _ = pb.build()

    sess = PtxSession.from_bytes(raw)
    assert sess.clips[0].sync_point_samples == 2400
    kick_clips = sorted(sess.track("Kick").clips, key=lambda c: c.start_sample)
    assert [c.start_sample for c in kick_clips] == [0, 60000, 120000]
    assert any(p.name == "Kick.01" for p in sess.playlists)

    # Create and dissolve clip group
    raw, _ = PtxPatchBuilder.from_bytes(raw).create_clip_group("Kick", 0, 108000, "KickGrp").build()
    sess_g = PtxSession.from_bytes(raw)
    assert any(g.name == "KickGrp" for g in sess_g.compound_clips)
    assert any(c.is_compound for c in sess_g.track("Kick").clips)

    raw, _ = PtxPatchBuilder.from_bytes(raw).dissolve_clip_group("Kick", "KickGrp").build()
    sess_d = PtxSession.from_bytes(raw)
    assert not any(c.is_compound for c in sess_d.track("Kick").clips)
    assert validate_index_0002(sess_d.decrypted)


# ---------------------------------------------------------------------------
# Phase 4: All 17 Stock Avid Plugins, Multi-Mono, Insert Ops, & .tfx Presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", STOCK_AVID_PLUGINS, ids=[s.name for s in STOCK_AVID_PLUGINS])
def test_phase4_all_17_stock_avid_plugins_roundtrip(spec) -> None:
    """Every one of the 17 stock Avid plugins encodes, parses, and decodes cleanly."""
    assert lookup_stock_plugin(spec.name) == spec
    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    trk = b.add_audio_track("T1", format="Stereo")
    params = {"gain_db": -3.0} if spec.name == "Trim" else None
    trk.add_insert("A", spec.name, params=params)
    raw = b.to_bytes()
    sess = PtxSession.from_bytes(raw)
    ins = sess.track("T1").insert("A")
    assert ins is not None
    assert ins.plugin_name == spec.name
    assert ins.fourcc.startswith(f"{spec.mfr.decode('latin1')}/{spec.prod.decode('latin1')}/")
    decoded = decode_insert_parameters(ins)
    assert decoded is not None
    if spec.name == "Trim":
        assert decoded.parameters["gain_db"] == pytest.approx(-3.0, abs=0.25)
    assert validate_index_0002(sess.decrypted)


def test_phase4_multimono_insert_state_params_remove_and_tfx(tmp_path: Path) -> None:
    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    b.add_audio_track("Vox", format="Stereo")
    raw = b.to_bytes()

    # Multi-mono insert (0x2617), state toggle, param update, and remove
    raw, _ = patch_add_insert(raw, PtxInsertRequest("Vox", "A", "EQ3 7-Band", multi_mono=True, params={"d_frq2": 120.0}))
    sess = PtxSession.from_bytes(raw)
    ins = sess.track("Vox").insert("A")
    assert ins is not None and ins.multi_mono is True

    pb = PtxPatchBuilder.from_bytes(raw)
    pb.set_insert_state("Vox", "A", is_bypassed=True, is_active=False)
    pb.set_insert_params("Vox", "A", {"d_frq2": 250.0, "d_gai2": 3.5})
    raw, _ = pb.build()
    ins2 = PtxSession.from_bytes(raw).track("Vox").insert("A")
    assert ins2 is not None and ins2.is_bypassed is True and ins2.is_active is False
    dec2 = decode_insert_parameters(ins2)
    assert dec2 is not None and dec2.raw_controls["frq2"] == pytest.approx(250.0, abs=0.05)

    raw, _ = PtxPatchBuilder.from_bytes(raw).remove_insert("Vox", "A").build()
    assert PtxSession.from_bytes(raw).track("Vox").insert("A") is None

    # .tfx single-chunk, multi-chunk, library discovery, and corrupt-file isolation
    pdir = tmp_path / "Plug-In Settings" / "Pro-Q 3"
    pdir.mkdir(parents=True)
    tfx1 = pdir / "Vocal Clean.tfx"
    tfx1.write_bytes(_make_tfx_bytes(chunks=[(b"FQ3p", b"\x01\x02\x03\x04")]))
    tfx2 = pdir / "MultiChunk.tfx"
    tfx2.write_bytes(_make_tfx_bytes(chunks=[(b"Main", b"abcd"), (b"Extr", b"123456")]))
    bad = pdir / "Corrupt.tfx"
    bad.write_bytes(b"NOT_A_TFX")

    parsed1 = read_tfx_preset(tfx1)
    assert parsed1.fourcc == "FabF/FQ3 /FQ3s" and len(parsed1.chunks) == 1
    assert parsed1.chunks[0].chunk_id == b"FQ3p" and parsed1.chunks[0].raw.endswith(b"\x01\x02\x03\x04")

    parsed2 = read_tfx_preset(tfx2)
    assert len(parsed2.chunks) == 2 and parsed2.chunks[1].raw.endswith(b"123456")

    lib = AaxPresetLibrary.discover(preset_dirs=[tmp_path / "Plug-In Settings"])
    assert len(lib) == 2  # corrupt file cleanly isolated
    found = lib.find("Pro-Q 3", "Vocal Clean")
    assert found is not None and found.name == "Vocal Clean"


# ---------------------------------------------------------------------------
# Phase 5: Donorless Synthesis & From-Scratch 0x0002
# ---------------------------------------------------------------------------


def test_phase5_donorless_blank_and_offline_writer(tmp_path: Path) -> None:
    blank = create_blank_ptx_bytes(sample_rate=96000, bit_depth=32, tempo_bpm=135.0, meter=(3, 4), io_preset="5.1")
    sess = PtxSession.from_bytes(blank)
    assert sess.info.sample_rate == 96000
    assert sess.info.bit_depth == 32
    assert sess.tempo_events[0].bpm == pytest.approx(135.0, abs=0.05)
    assert (sess.meter_events[0].numerator, sess.meter_events[0].denominator) == (3, 4)
    assert validate_index_0002(sess.decrypted)
    assert verify_directory_0002(blank).is_valid

    # From-scratch 0x0002 rebuild matches cleanly
    rebuilt_0002 = build_index_0002_from_scratch(sess.decrypted)
    assert len(rebuilt_0002.entries) > 0

    # write_offline_ptx_session with ptxt_path=None bootstraps donorlessly!
    out_ptx = tmp_path / "DonorlessOffline.ptx"
    res = write_offline_ptx_session(
        OfflinePtxWriteRequest(
            ptxt_path=None,
            output_ptx_path=out_ptx,
            session_dir=tmp_path,
            sample_rate=48000,
            bit_depth=24,
            tracks=(OfflineAudioTrackRequest(track_name="LeadVox", track_format="Mono"),),
        )
    )
    assert out_ptx.is_file() and res.created_tracks == ("LeadVox",)
    loaded = PtxSession.open(out_ptx)
    assert loaded.track("LeadVox").format == "Mono"
    assert validate_index_0002(loaded.decrypted)


# ---------------------------------------------------------------------------
# Phase 6: Unified Ergonomic API, JSON Spec I/O, and Diagnostics
# ---------------------------------------------------------------------------


def test_phase6_ergonomic_builder_editor_and_relink(tmp_path: Path) -> None:
    wav = _write_test_wav(tmp_path / "Audio Files" / "Snare.wav", sr=48000, channels=1, frames=48000)

    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24, tempo=120.0, meter=(4, 4))
    drums = b.add_bus("Drums", format="Stereo")
    verb = b.add_bus("Hall", format="Stereo")
    folder = b.add_folder("DRUMS", routing=True, format="Stereo", input=drums, color="red")
    snare = b.add_audio_track("Snare", format="Mono", folder=folder, output=drums, volume_db=-2.5)
    snare.add_clip(wav, at="bar:1", fade_in_ms=5, fade_out_ms=10)
    snare.add_send("A", verb, db=-9.0, pre_fader=True)
    snare.add_insert("A", "Trim", gain_db=-3.0)
    b.add_aux_track("HallAux", format="Stereo", input=verb)
    b.add_vca_track("DrumsVCA")
    b.add_group("DrumGrp", [snare], vca="DrumsVCA")
    b.add_marker("Chorus", at="bar:5", color="blue")
    b.add_key_signature("A minor", bar=1)
    ptx_path = b.save(tmp_path / "Mix.ptx")

    sess = PtxSession.open(ptx_path)
    assert sess.track("Snare").volume_db == pytest.approx(-2.5, abs=0.2)
    assert sess.track("Snare").send("A") is not None
    assert sess.track("Snare").insert("A") is not None
    assert sess.key_signatures[0].sharps == 0 and sess.key_signatures[0].is_major is False
    report = sess.relink_check(search_dir=tmp_path)
    assert report.ok and report.missing_count == 0
    assert verify_directory_0002(ptx_path).is_valid

    wav.unlink()
    bad_report = relink_check(sess, search_dirs=[tmp_path])
    assert not bad_report.ok and bad_report.missing_count == 1

    edited_path = tmp_path / "Mix_Edited.ptx"
    with sess.edit() as ed:
        ed.set_tempo(126.0).add_bus("Parallel", format="Stereo")
        ed.track("Snare").set_volume(-4.0).set_user_delay(8).set_insert("B", "D-Verb")
        ed.track("Snare").clip_at("bar:1").set_mute(True).set_fade_in(ms=4)
        ed.deselect_all_tracks()
        ed.save(edited_path)

    sess2 = PtxSession.open(edited_path)
    assert sess2.tempo_events[0].bpm == pytest.approx(126.0, abs=0.05)
    assert sess2.track("Snare").user_delay_samples == 8
    assert sess2.track("Snare").insert("B") is not None
    assert sess2.track("Snare").clips[0].is_muted is True

    sdiff = diff_ptx_sessions(sess, sess2)
    assert not sdiff.is_equal and "Parallel" in sdiff.added_buses and "Snare" in sdiff.changed_tracks
    assert sdiff.tempo_changed is True and len(diff_ptx_chunks(ptx_path, edited_path)) > 0


def test_phase6_directory_repair_and_json_spec_roundtrip() -> None:
    spec = PtxSessionSpec(
        sample_rate=48000, bit_depth=24, tempo=118.0, meter=(4, 4),
        buses=[{"name": "Music", "format": "Stereo"}],
        tracks=[
            {"name": "Guitar", "type": "Audio", "format": "Mono", "output": "Music", "inserts": [{"slot": "A", "plugin": "Trim"}]},
        ],
        markers=[{"name": "Intro", "at": "bar:1"}],
        key_signatures=[{"key": "G major", "bar": 1}],
    )
    spec_rt = PtxSessionSpec.from_json(spec.to_json())
    raw_spec = PtxSessionBuilder.from_spec(spec_rt).to_bytes()
    sess_spec = PtxSession.from_bytes(raw_spec)
    assert sess_spec.track("Guitar").insert("A") is not None
    assert sess_spec.key_signatures[0].sharps == 1
    with pytest.raises(PtxNotFoundError):
        sess_spec.track("NonExistent")

    dec, delta = decrypt_ptx(raw_spec)
    corrupted = bytearray(dec)
    struct.pack_into("<I", corrupted, 0x1B, 0xDEADBEEF)
    corrupted_raw = encrypt_ptx(bytes(corrupted), delta, k0=0x33)
    assert not verify_directory_0002(corrupted_raw).is_valid
    repaired_raw = rebuild_directory_0002(corrupted_raw)
    assert verify_directory_0002(repaired_raw).is_valid
    assert (repaired_raw[0x14] ^ 0x5A) == 0x33


# ---------------------------------------------------------------------------
# Review Round 1 Regression Tests (Critical #1-#8 & Important #1-#12)
# ---------------------------------------------------------------------------


def test_regression_clip_group_dissolve_shared_trim_and_split_attrs(tmp_path: Path) -> None:
    wav = _write_test_wav(tmp_path / "Kick.wav", sr=48000, channels=1, frames=48000)
    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    k = b.add_audio_track("Kick", format="Mono")
    k.add_clip(wav, at=0, muted=True)
    raw = b.to_bytes()

    # Duplicate clip, then trim first placement -> second placement must remain 48000 samples (cloned 0x2629)
    raw2, _ = (
        PtxPatchBuilder.from_bytes(raw)
        .place_clip("Kick", 0, 96000)
        .trim_clip("Kick", 0, 0, 24000)
        .split_clip("Kick", 0, 12000)
        .create_clip_group("Kick", 0, 24000, "KickGrp")
        .build()
    )
    s_grp = PtxSession.from_bytes(raw2)
    clips_grp = sorted(s_grp.track("Kick").clips, key=lambda c: c.start_sample)
    assert clips_grp[0].is_compound and clips_grp[0].clip_name == "KickGrp"
    assert clips_grp[1].start_sample == 96000 and clips_grp[1].length_samples == 48000

    # Dissolve clip group -> restores both 12000-sample halves with original mute flag preserved on right half
    raw3, _ = PtxPatchBuilder.from_bytes(raw2).dissolve_clip_group("Kick", "KickGrp").build()
    s_dis = PtxSession.from_bytes(raw3)
    restored = sorted([c for c in s_dis.track("Kick").clips if not c.is_compound], key=lambda c: c.start_sample)
    assert [(c.start_sample, c.length_samples) for c in restored] == [(0, 12000), (12000, 12000), (96000, 48000)]
    assert restored[1].is_muted is True


def test_regression_bus_id_parity_sidechain_and_rename() -> None:
    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    sc = b.add_bus("KeyBus", format="Mono")
    aux = b.add_bus("DrumsBus", format="Stereo")
    k = b.add_audio_track("Kick", format="Stereo", output=aux)
    # Slot A is multi-mono (0x2617) BEFORE Slot B standard (0x2616), both sidechained to KeyBus
    k.add_insert("A", "Dyn3 Compressor/Limiter", sidechain_bus=sc, multi_mono=True)
    k.add_insert("B", "Dyn3 Compressor/Limiter", sidechain_bus=sc, multi_mono=False)
    raw = b.to_bytes()

    # Rename to a longer name, then to a shorter name — neither must crash or leave stale 0x260E
    raw2, _ = (
        PtxPatchBuilder.from_bytes(raw)
        .set_track_io("Kick", output_bus="DrumsBus")
        .rename_bus("KeyBus", "KickSidechainLong")
        .build()
    )
    assert verify_directory_0002(raw2).is_valid
    sess2 = PtxSession.from_bytes(raw2)
    assert sess2.track("Kick").main_output is not None and sess2.track("Kick").main_output.name == "DrumsBus"
    for slot in ("A", "B"):
        ins = sess2.track("Kick").insert(slot)
        assert ins is not None and ins.sidechain is not None and ins.sidechain.name == "KickSidechainLong"
    dec2, _ = decrypt_ptx(raw2)
    assert b"\x06\x00\x00\x00KeyBus" not in dec2

    raw3, _ = PtxPatchBuilder.from_bytes(raw2).rename_bus("KickSidechainLong", "K").build()
    assert verify_directory_0002(raw3).is_valid
    sess3 = PtxSession.from_bytes(raw3)
    for slot in ("A", "B"):
        ins = sess3.track("Kick").insert(slot)
        assert ins is not None and ins.sidechain is not None and ins.sidechain.name == "K"


def test_regression_pull_codes_high_fps_and_units_validation() -> None:
    from sessionpreplib.ptx.models import AUDIO_PULL_CODE_MAP

    assert parse_pull_code("+0.1%") == 12011
    assert AUDIO_PULL_CODE_MAP[12011] == "+0.1%"
    for invalid in ("abcs", "abcms", "bar:x"):
        with pytest.raises(PtxValidationError):
            parse_time_to_samples(invalid)
    with pytest.raises(PtxValidationError):
        parse_fps_code("999")

    raw = PtxSessionBuilder(sample_rate=48000, fps="24").to_bytes()
    raw50, _ = PtxPatchBuilder.from_bytes(raw).set_timeline_transport(fps="50", pull="+0.1%").build()
    s50 = PtxSession.from_bytes(raw50)
    assert s50.info.fps_code == 10 and s50.info.frame_rate == pytest.approx(50.0)
    assert s50.info.pull_code == 12011


def test_regression_folder_cycle_nonempty_reparent_and_track_order() -> None:
    b = PtxSessionBuilder(sample_rate=48000)
    f_a = b.add_folder("F_A", routing=False)
    f_b = b.add_folder("F_B", routing=False, parent=f_a)
    b.add_folder("F_C", routing=False, parent=f_b)
    b.add_audio_track("Lead", format="Mono", folder=f_b)
    b.add_folder("F_D", routing=False)
    b.add_aux_track("Aux1", format="Stereo")
    b.add_audio_track("Bass", format="Mono")
    raw = b.to_bytes()

    sess0 = PtxSession.from_bytes(raw)
    # Track order preserves interleaved Aux1 before Bass (not grouped Audio-first)
    names0 = [t.name for t in sess0.tracks]
    assert names0.index("Aux1") < names0.index("Bass")

    # Multi-level cycle F_A -> F_C must be rejected
    with pytest.raises(PtxValidationError, match="cycle"):
        PtxPatchBuilder.from_bytes(raw).set_track_folder("F_A", "F_C").build()

    # Reparenting non-empty folder F_B into F_D preserves its child F_C and Lead
    raw2, _ = PtxPatchBuilder.from_bytes(raw).set_track_folder("F_B", "F_D").build()
    sess2 = PtxSession.from_bytes(raw2)
    assert sess2.track("F_B").parent_folder_name == "F_D"
    assert sess2.track("F_C").parent_folder_name == "F_B"
    assert sess2.track("Lead").parent_folder_name == "F_B"


def test_regression_auto_level_alias_vca_guard_discrete_and_elck() -> None:
    from sessionpreplib.ptx.writer_primitives import encode_plugin_auto_lane_260b

    b = PtxSessionBuilder(sample_rate=48000)
    k = b.add_audio_track("Kick", format="Mono")
    k.add_insert("A", "Channel Strip")
    b.add_vca_track("DrumsVCA")
    raw = b.to_bytes()

    # "level" alias works on Audio; non-(volume, mute) fails on VCA
    raw2, _ = PtxPatchBuilder.from_bytes(raw).set_track_automation("Kick", "level", [(0, -3.0), (48000, 0.0)]).build()
    s2 = PtxSession.from_bytes(raw2)
    vol_auto = s2.track("Kick").volume_automation
    assert vol_auto is not None and len(vol_auto.points) == 2
    with pytest.raises(PtxValidationError):
        PtxPatchBuilder.from_bytes(raw).set_track_automation("DrumsVCA", "pan_left", [(0, 0.0)]).build()

    # Channel Strip variable-length elck tags decode cleanly into ins.state.controls
    ins = s2.track("Kick").insert("A")
    assert ins is not None and ins.state is not None
    assert "Input Trim" in ins.state.controls and "Fader Volume" in ins.state.controls
    assert "Process Order" in ins.state.controls

    # discrete_steps=2 encodes Master Bypass integer steps: 0.0 -> 0 (off) and 1.0 -> 1 (on)
    raw_lane = encode_plugin_auto_lane_260b(
        [PtxAutomationPoint(0, 0.0), PtxAutomationPoint(48000, 1.0)],
        discrete_steps=2,
    )
    assert struct.pack("<i", 0) in raw_lane and struct.pack("<i", 1) in raw_lane


def test_regression_shared_wav_dedup_fade_out_tempo_and_rf64(tmp_path: Path) -> None:
    from sessionpreplib.ptx.diagnostics import _probe_wav_header

    wav = _write_test_wav(tmp_path / "Loop.wav", sr=48000, channels=1, frames=48000)
    b = PtxSessionBuilder(sample_rate=48000, tempo=120.0)
    k = b.add_audio_track("Kick", format="Mono")
    k.add_clip(wav, at=0).add_clip(wav, at=48000)
    raw = b.to_bytes()
    s0 = PtxSession.from_bytes(raw)
    assert len(s0.audio_files) == 1

    # ClipEditor.set_fade_out aligns to clip end; set_tempo updates bar conversion for add_marker
    with s0.edit() as ed:
        ed.set_tempo(140.0).add_marker("Bar2", at="bar:2")
        ed.track("Kick").clip_at(0).set_fade_out(ms=10)
        raw2 = ed.to_bytes()
    s2 = PtxSession.from_bytes(raw2)
    fades = s2.track("Kick").fade_placements
    assert len(fades) == 1 and fades[0].fade_type == "out"
    assert fades[0].start_sample == 48000 - 480
    expected_bar2 = int(round((4.0 * 60.0 / 140.0) * 48000))
    assert s2.markers[0].start_sample == pytest.approx(expected_bar2, abs=2)

    # RF64 streaming header probe reads 64-bit ds64 data size without loading PCM
    rf64_path = tmp_path / "Big.wav"
    ds64_body = struct.pack("<QQQI", 100, 48000 * 3, 48000, 0)
    fmt_body = struct.pack("<HHIIHH", 1, 1, 48000, 48000 * 3, 3, 24)
    rf64_bytes = (
        b"RF64" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
        + b"ds64" + struct.pack("<I", len(ds64_body)) + ds64_body
        + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    )
    rf64_path.write_bytes(rf64_bytes)
    assert _probe_wav_header(rf64_path) == (48000, 1, 24, 48000)


# ---------------------------------------------------------------------------
# Four-Review Remediation Regression Suite (P0 / P1 / P2)
# ---------------------------------------------------------------------------


def test_review_51_skeleton_expansion_and_corrupt_ptx_rejection() -> None:
    """5.1 <=4KB skeletons keep valid xor_delta when expanded past 4KB; garbage payloads raise."""
    from sessionpreplib.ptx.models import PTX_MAGIC, PtxCorruptFileError

    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24, io_preset="5.1", main_out="Out 1-6")
    for idx in range(4):
        t = b.add_audio_track(f"Stem_{idx}", format="5.1")
        t.add_insert("A", "Trim", gain_db=-1.5)
    raw = b.to_bytes()
    assert len(raw) > 8192
    dec, delta = decrypt_ptx(raw)
    assert delta != 0 and validate_index_0002(dec)
    sess = PtxSession.from_bytes(raw)
    assert len(sess.tracks) == 4 and not sess.warnings

    garbage = PTX_MAGIC + b"\x00\x05\x53\x5A" + (b"\x00" * 5000)
    with pytest.raises(PtxCorruptFileError):
        decrypt_ptx(garbage)


def test_review_instrument_0x2621_full_mixer_and_bus_rename() -> None:
    """Instrument tracks (0x2621 without 0x261B) support inserts, sends, I/O, delay, auto, and bus rename."""
    b = PtxSessionBuilder(sample_rate=48000)
    syn_out = b.add_bus("SynthOut", format="Stereo")
    verb = b.add_bus("SynthVerb", format="Stereo")
    sc = b.add_bus("KeyIn", format="Mono")
    inst = b.add_instrument_track("LeadSynth", format="Stereo", output=syn_out)
    inst.add_send("A", verb, db=-8.0, pre_fader=True)
    inst.add_insert("A", "Dyn3 Compressor/Limiter", sidechain_bus=sc)
    raw = b.to_bytes()

    raw2, _ = (
        PtxPatchBuilder.from_bytes(raw)
        .set_insert_state("LeadSynth", "A", is_bypassed=True, is_active=False)
        .set_insert_params("LeadSynth", "A", {"threshold_db": -18.0})
        .set_track_automation("LeadSynth", "volume", [(0, -3.0), (960_000, -6.0)], timebase="Ticks")
        .set_send_automation("LeadSynth", "A", "level", [(0, -10.0), (960_000, -4.0)], timebase="Ticks")
        .set_plugin_automation("LeadSynth", "A", "sldC", [(0, 0.5), (960_000, 0.75)], timebase="Ticks")
        .rename_bus("SynthOut", "KeysBus")
        .rename_bus("SynthVerb", "PlateBus")
        .build()
    )
    sess = PtxSession.from_bytes(raw2)
    tr = sess.track("LeadSynth")
    assert tr.main_output is not None and tr.main_output.name == "KeysBus"
    assert tr.send("A") is not None and tr.send("A").destination.name == "PlateBus"
    ins = tr.insert("A")
    assert ins is not None and ins.is_bypassed is True and ins.is_active is False
    assert ins.state is not None and ins.state.controls["sldC"] == pytest.approx(-18.0, abs=0.2)
    assert tr.volume_automation is not None and tr.volume_automation.timebase == "Ticks"
    assert len(ins.automation) == 1 and validate_index_0002(sess.decrypted)


def test_review_1029_live_dsp_alignment_stock_trim_and_tfx(tmp_path: Path) -> None:
    """0x1029 live fields align at +96/+100/+108/+136; Stock Trim defaults to 0.0 dB; multi-chunk .tfx count=1."""
    from sessionpreplib.ptx.codec import find_subchunk_spans
    from sessionpreplib.ptx.stock_plugins import build_stock_plugin_1038, lookup_stock_plugin
    from sessionpreplib.ptx.tfx_presets import TfxChunk, TfxPreset

    b = PtxSessionBuilder(sample_rate=48000)
    verb = b.add_bus("Verb", format="Stereo")
    k = b.add_audio_track("Kick", format="Stereo", volume_db=-6.0)
    k.add_send("A", verb, db=-6.0, pan_left=-50, pan_right=50)
    k.add_insert("A", lookup_stock_plugin("Trim"))  # Accepts StockPluginSpec directly!
    raw = b.to_bytes()
    sess = PtxSession.from_bytes(raw)

    # Verify exact 0x1029 live DSP bytes on send A (no ±65486 misalignment)
    c2624 = sess.chunk_map[0x2624].raw
    d_blocks = find_subchunk_spans(c2624, 0x260D)
    s1029 = find_subchunk_spans(d_blocks[1][1], 0x1029)[0][1]
    assert struct.unpack_from("<i", s1029, 10)[0] == -60
    assert struct.unpack_from("<i", s1029, 96)[0] == -60
    assert struct.unpack_from("<i", s1029, 22)[0] == -50
    assert struct.unpack_from("<i", s1029, 108)[0] == -50
    assert struct.unpack_from("<i", s1029, 50)[0] == 50
    assert struct.unpack_from("<i", s1029, 136)[0] == 50

    # Stock Trim default gain must be 0.0 dB unity (not +4.73 dB) + 56-byte BE header + trailing 4 zero bytes
    from sessionpreplib.ptx import decode_insert_parameters

    ins = sess.track("Kick").insert("A")
    assert ins is not None and ins.state is not None
    decoded_trim = decode_insert_parameters(ins)
    assert decoded_trim is not None and decoded_trim.parameters["gain_db"] == pytest.approx(0.0, abs=0.05)
    assert sess.track("Kick").slot_a_trim is not None
    assert sess.track("Kick").slot_a_trim.gain_db == pytest.approx(0.0, abs=0.05)
    trim_1038 = build_stock_plugin_1038(lookup_stock_plugin("Trim"), use_stereo=True)
    assert trim_1038[-4:] == b"\x00\x00\x00\x00"
    with pytest.raises(PtxValidationError):
        build_stock_plugin_1038(lookup_stock_plugin("Trim"), params={"nonexistent_param": 1.0})

    # Verify subchunk-chain framing across all 17 stock plugins (including Click II and Mod Delay III)
    from sessionpreplib.ptx.stock_plugins import STOCK_AVID_PLUGINS, decode_stock_binary_params

    for sp in STOCK_AVID_PLUGINS:
        c38 = build_stock_plugin_1038(sp, use_stereo=True)
        assert c38[-4:] == b"\x00\x00\x00\x00"
        inner_len = struct.unpack_from("<I", c38, 13)[0]
        inner = c38[17 : 17 + inner_len]
        be_sz = struct.unpack_from(">I", inner, 0)[0]
        if be_sz < inner_len:
            sz2 = struct.unpack_from(">I", inner, be_sz)[0]
            assert be_sz + sz2 == inner_len, f"{sp.name}: be_sz={be_sz} + sz2={sz2} != {inner_len}"
        else:
            assert be_sz == inner_len, f"{sp.name}: be_sz={be_sz} != {inner_len}"

    # Raw payload without 0x1038 trailer must not misread last param as master_bypass
    bf76_1038 = build_stock_plugin_1038(lookup_stock_plugin("BF-76"), use_stereo=True)
    bf_dec = decode_stock_binary_params("BF-76", "All ", bf76_1038[73:-4])
    assert bf_dec is not None and bf_dec["master_bypass"] is False
    for bad_delay in (float("nan"), 10**12, True):
        with pytest.raises(PtxValidationError):
            build_stock_plugin_1038(lookup_stock_plugin("Time Adjuster"), params={"delay_samples_l": bad_delay})

    # Multi-chunk .tfx writes block count 1 (not len(chunks))
    ch1 = struct.pack(">Ii", 56 + 8, 1) + b"DigiTrimTR11elck" + (b"\x00" * 32) + (b"\x01" * 8)
    ch2 = struct.pack(">Ii", 56 + 8, 1) + b"DigiTrimTR11elck" + (b"\x00" * 32) + (b"\x02" * 8)
    preset = TfxPreset(
        path=tmp_path / "Multi.tfx", name="Multi", category="", folder_name="",
        manufacturer_id_num=0, product_id_num=0, plugin_id_num=0, fourcc="Digi/Trim/TR11",
        chunks=(
            TfxChunk(1, b"Digi", b"Trim", b"TR11", b"elck", ch1),
            TfxChunk(1, b"Digi", b"Trim", b"TR11", b"elck", ch2),
        ),
        raw_bytes=ch1 + ch2,
    )
    c1038 = preset.to_1038_chunk()
    assert struct.unpack_from("<I", c1038, 9)[0] == 1


def test_review_260b_scale_high_fps_pulls_midi_mute_and_multimono() -> None:
    """Verify 0x260B round-trip, high-FPS 50/59.94DF/60/120 start TC, +4% pulls, MIDI mute, and 0x2617 active."""
    from sessionpreplib.ptx import decode_plugin_automation_value
    from sessionpreplib.ptx.codec import format_timecode

    # 1. High-FPS start timecode round-trip + 59.94 DF math + all three +4% pull codes
    for fps_lbl in ("50", "59.94 Drop", "60", "120"):
        raw = PtxSessionBuilder(sample_rate=48000, fps=fps_lbl, start_timecode="01:00:00:00").to_bytes()
        s = PtxSession.from_bytes(raw)
        assert s.info.start_timecode.startswith("01:00:00")
        assert s.info.start_seconds == pytest.approx(3600.0, abs=1.0)
    assert format_timecode(3600, 14) == "00:01:00;04"  # 59.94 DF drops 4 frames at minute 1

    base = PtxSessionBuilder(sample_rate=48000, fps="24", start_timecode="01:00:00:00").to_bytes()
    for pcode in (12500, 12512, 12487):
        patched, _ = patch_timeline_transport(base, pull=pcode)
        assert PtxSession.from_bytes(patched).info.pull_code == pcode
    fps60, _ = patch_timeline_transport(base, fps="60")
    assert PtxSession.from_bytes(fps60).info.start_seconds == pytest.approx(3600.0, abs=0.5)

    # 2. 0x260B plugin automation exact round-trip (continuous + Master Bypass) + MIDI mute + 0x2617 active
    b = PtxSessionBuilder(sample_rate=48000)
    k = b.add_audio_track("Kick", format="Stereo")
    k.add_insert("A", "EQ3 1-Band", multi_mono=True, active=True)
    k.automate_plugin("A", "gain", [(0, 0.0), (24000, 0.5), (48000, 1.0)], param_name="Gain")
    k.automate_plugin("A", "Master Bypass", [(0, 0.0), (48000, 1.0)], param_name="Master Bypass")
    m = b.add_midi_track("Synth")
    m.add_midi_clip("MutedClip", at=0, length="1 bar", notes=[(0, "C4", "1 beat", 100)], muted=True)
    s2 = PtxSession.from_bytes(b.to_bytes())

    assert s2.track("Synth").midi_clips[0].is_muted is True
    ins = s2.track("Kick").insert("A")
    assert ins is not None and ins.multi_mono is True and ins.is_active is True
    gain_lane = next(a for a in ins.automation if a.parameter_tag == "gain")
    assert [decode_plugin_automation_value("EQ3 1-Band", "gain", pt.value) for pt in gain_lane.points] == [
        pytest.approx(-18.0, abs=0.05), pytest.approx(0.0, abs=0.05), pytest.approx(18.0, abs=0.05),
    ]
    byp_lane = next(a for a in ins.automation if a.parameter_name == "Master Bypass")
    assert [decode_plugin_automation_value("EQ3 1-Band", "", pt.value, parameter_name="Master Bypass") for pt in byp_lane.points] == [0.0, 1.0]


def test_review_surround_playlist_fade_boundary_compound_and_oom(tmp_path: Path) -> None:
    """Surround 7.1.4 playlist works; adjacent fade-in untouched on move/delete; compound clips & OOM guarded."""
    wav = _write_test_wav(tmp_path / "Stem.wav", sr=48000, channels=1, frames=48000)
    b = PtxSessionBuilder(sample_rate=48000)
    atm = b.add_audio_track("AtmosBed", format="7.1.4")
    atm.add_playlist("AtmosAlt")
    k = b.add_audio_track("Kick", format="Mono")
    k.add_clip(wav, at=0).add_clip(wav, at=48000, fade_in_ms=10)
    raw = b.to_bytes()
    s = PtxSession.from_bytes(raw)
    assert any(p.name == "AtmosAlt" and len(p.lane_indices) == 12 for p in s.playlists)

    # Deleting clip at 0 must NOT delete adjacent clip's fade-in at 48000
    raw_del, _ = PtxPatchBuilder.from_bytes(raw).delete_clip("Kick", 0).build()
    s_del = PtxSession.from_bytes(raw_del)
    assert len(s_del.track("Kick").fade_placements) == 1
    assert s_del.track("Kick").fade_placements[0].start_sample == 48000

    # Compound clip guards: trim/split/clip_gains reject compound clips without corrupting unrelated clips
    raw_grp, _ = PtxPatchBuilder.from_bytes(raw).create_clip_group("Kick", 0, 96000, "KickGrp").build()
    with pytest.raises(PtxValidationError):
        PtxPatchBuilder.from_bytes(raw_grp).trim_clip("Kick", 0, 0, 24000).build()
    with pytest.raises(PtxValidationError):
        PtxPatchBuilder.from_bytes(raw_grp).split_clip("Kick", 0, 24000).build()
    with pytest.raises(PtxValidationError):
        PtxPatchBuilder.from_bytes(raw_grp).set_clip_gains({"Kick": -3.0}).build()

    # OOM DoS cap: 0xFFFFFFFF loop_count resolves safely without hanging
    from dataclasses import replace as dc_replace

    s_grp = PtxSession.from_bytes(raw_grp)
    kick_pl = next(p for p in s_grp.playlists if p.name == "Kick")
    kick_pl.placements[0] = dc_replace(kick_pl.placements[0], is_compound=True, loop_count=0xFFFF_FFFF)
    evs = s_grp.resolve_audio_events("Kick")
    assert len(evs) <= 16


def test_review_units_timeline_diagnostics_and_wav_probe(tmp_path: Path) -> None:
    """Hardened units, BarBeat markers, WAV fmt-after-data, path-traversal guard, and chunk duplicate diff."""
    from sessionpreplib.ptx import PtxAudioFile, PtxBarBeat, PtxMarker, Ticks
    from sessionpreplib.ptx.wav_probe import probe_wav_header

    assert parse_fps_code("29.97 non drop") == 3
    assert parse_fps_code("29.97 nondrop") == 3
    assert parse_time_to_ticks("1:2:0", tempo_bpm=120.0) == 960_000
    assert parse_time_to_ticks("t960000") == 960_000
    assert parse_time_to_ticks("ppq:960") == 960_000
    assert parse_time_to_ticks(Ticks.from_ppq(960)) == 960_000
    assert parse_time_to_ticks(PtxBarBeat(2, 1, 0)) == 3_840_000
    with pytest.raises(PtxValidationError):
        parse_key_signature((True, True))  # type: ignore[arg-type]
    with pytest.raises(PtxValidationError):
        parse_time_to_samples(Seconds(float("nan")))
    with pytest.raises(PtxValidationError):
        parse_time_to_samples(Seconds(1.0), sample_rate=0)

    # WAV with data BEFORE fmt chunk probes cleanly; missing ds64 RF64 returns None
    wav_rev = tmp_path / "FmtAfterData.wav"
    pcm = b"\x00\x00" * 100
    fmt = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    wav_rev.write_bytes(b"RIFF" + struct.pack("<I", 4 + 8 + len(pcm) + 8 + len(fmt)) + b"WAVE" + b"data" + struct.pack("<I", len(pcm)) + pcm + b"fmt " + struct.pack("<I", len(fmt)) + fmt)
    assert probe_wav_header(wav_rev) == (48000, 1, 16, 100)
    bad_rf64 = tmp_path / "NoDs64.wav"
    bad_rf64.write_bytes(b"RF64\xff\xff\xff\xffWAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data\xff\xff\xff\xff")
    assert probe_wav_header(bad_rf64) is None

    # Crafted RF64 ds64 >= 2**63 must return None cleanly (not unhandled ValueError)
    huge_ds64 = struct.pack("<QQQ", 0, 0xFFFF_FFFF_FFFF_FFFF, 0) + (b"\x00" * 4)
    huge_rf64 = tmp_path / "HugeDs64.wav"
    huge_rf64.write_bytes(
        b"RF64\xff\xff\xff\xffWAVEds64" + struct.pack("<I", len(huge_ds64)) + huge_ds64
        + b"data\xff\xff\xff\xfffmt " + struct.pack("<I", len(fmt)) + fmt
    )
    assert probe_wav_header(huge_rf64) is None

    # BarBeat tick marker uses ticks_to_seconds (not samples_to_seconds)
    s = PtxSession.from_bytes(PtxSessionBuilder(sample_rate=48000, tempo=120.0).to_bytes())
    s.markers.append(PtxMarker(1, "Bar2", 3_840_000, 3_840_000, reference="BarBeat"))
    assert s.timeline.session_duration_seconds() == pytest.approx(2.0, abs=0.05)

    # Path traversal audio filename is rejected by relink_check
    secret = tmp_path / "secret.wav"
    _write_test_wav(secret, sr=48000, channels=1, frames=48000)
    sub_dir = tmp_path / "session"
    sub_dir.mkdir()
    s.audio_files.append(PtxAudioFile(0, 1, "../secret.wav", path=str(secret)))
    rep = relink_check(s, search_dirs=[sub_dir])
    assert not rep.ok and rep.missing_count == 1


def test_review_ergonomic_editor_builder_and_api_polish(tmp_path: Path) -> None:
    """Tick auto, send preservation, context warning/save_to, split+gain, missing WAV fail-fast, and to_spec."""
    from sessionpreplib.ptx.models import PtxSessionSettings
    from sessionpreplib.ptx.session import PtxSession as CanonicalSession

    # Canonical L5 PtxSession facade provides statically typed edit() and relink_check(); PtxNotFoundError has clean str()
    raw0 = PtxSessionBuilder(sample_rate=48000).to_bytes()
    assert CanonicalSession.from_bytes(raw0).edit() is not None
    assert str(PtxNotFoundError("Track 'X' not found")) == "Track 'X' not found"

    # TrackBuilder.add_clip fails fast on missing WAV unless allow_missing=True; set_output(None) stays None
    wav = _write_test_wav(tmp_path / "Kick.wav", sr=48000, channels=1, frames=96000)
    b = PtxSessionBuilder(sample_rate=48000, tempo=120.0)
    verb = b.add_bus("Verb", format="Stereo")
    k = b.add_audio_track("Kick", format="Mono")
    with pytest.raises(FileNotFoundError):
        k.add_clip(tmp_path / "DoesNotExist.wav")
    k.add_clip(wav, at=0, clip_gain_db=-3.0).add_clip(wav, at=96000, clip_gain_db=+2.0)
    k.add_send("A", verb, db=-6.0, muted=True, pan_left=-40)
    k.set_timebase("Ticks")
    no_out = b.add_audio_track("Unrouted", format="Mono").set_output(None)
    assert no_out.name == "Unrouted"
    spec_rt = PtxSessionSpec.from_json(b.to_spec().to_json())
    assert spec_rt.tracks[0]["name"] == "Kick"
    raw = b.to_bytes()
    s = PtxSession.from_bytes(raw)
    assert s.track("Unrouted").main_output is None
    assert s.track("Kick").timebase == "Ticks"

    # Unsaved context exit warns; save_to auto-saves; set_send preserves muted/pan; tick auto writes ticks; split+gain works
    with pytest.warns(ResourceWarning):
        with s.edit() as ed_warn:
            ed_warn.set_tempo(125.0)

    out_path = tmp_path / "AutoSaved.ptx"
    with s.edit(save_to=out_path) as ed:
        ed.set_session_settings(PtxSessionSettings(pull_code=11988, loop_playback=True, record_mode="QuickPunch"))
        ed.track("Kick").set_send("A", verb, db=-9.0, pre_fader=True)
        ed.track("Kick").automate_volume([(0, -2.0), ("bar:2", -6.0)])
        left, right = ed.track("Kick").clip_at(0).split(48000)
        left.set_gain(-4.0)
        right.set_gain(+3.0)
        dup = right.duplicate_to(192000)
        dup.set_mute(True)

    s2 = PtxSession.open(out_path)
    assert s2.info.pull_code == 11988 and s2.info.loop_playback is True and s2.info.record_mode == "QuickPunch"
    snd = s2.track("Kick").send("A")
    assert snd is not None and snd.is_muted is True and snd.is_pre_fader is True and snd.pan_left == -40
    va = s2.track("Kick").volume_automation
    assert va is not None and va.timebase == "Ticks" and va.points[1].position == 3_840_000
    gains = {c.start_sample: s2.clip_gain_curves[s2.clips[c.clip_index].clip_gain_curve_index].breakpoints[0].gain_db for c in s2.track("Kick").clips if c.start_sample in (0, 48000)}
    assert gains[0] == pytest.approx(-4.0, abs=0.1) and gains[48000] == pytest.approx(3.0, abs=0.1)
    assert any(c.start_sample == 192000 and c.is_muted for c in s2.track("Kick").clips)


def test_review_round2_high_fps_subpaths_to_spec_and_editor_atomicity(tmp_path: Path) -> None:
    """High-FPS frame scaling, stereo subpath bus rename, to_spec bar/plugin fidelity, post-save warn, atomic rollback."""
    from sessionpreplib.ptx import PtxBuffer
    from sessionpreplib.ptx.patch_session import patch_session_settings_on_buffer
    from sessionpreplib.ptx.stock_plugins import lookup_stock_plugin
    from sessionpreplib.ptx.wav_probe import probe_audio_header
    from sessionpreplib.ptx.writer_timing import compute_start_frames_204d

    # 1. High-FPS non-zero frame scaling (60fps code=11 has scale=2 -> ff=30 maps to eff_ff=15)
    assert compute_start_frames_204d(11, "01:00:00:30") == (108015, 108015)
    with pytest.raises(PtxValidationError):
        compute_start_frames_204d(3, "01:00:00:59")

    # 2. to_spec() preserves key_signature bar=9, StockPluginSpec name, and muted flag
    b = PtxSessionBuilder(sample_rate=48000, tempo=120.0)
    b.add_key_signature("D minor", bar=9)
    b.add_bus("InstBus", format="Stereo")
    k = b.add_audio_track("Kick", format="Stereo").set_mute(True)
    k.add_insert("A", lookup_stock_plugin("Trim"))
    spec = PtxSessionSpec.from_json(b.to_spec().to_json())
    assert spec.key_signatures == [{"key": "D minor", "bar": 9}]
    assert spec.tracks[0]["muted"] is True
    assert spec.tracks[0]["inserts"][0]["plugin"] == "Trim"

    # 3. rename_bus renames stereo bus AND its .L / .R subpaths
    raw = b.to_bytes()
    s = PtxSession.from_bytes(raw)
    with s.edit() as ed:
        ed.rename_bus("InstBus", "KeysBus")
        ed.track(0).rename("KickRenamed")
        ed.track(0).set_volume(-4.0)  # track(0) resolves to renamed "KickRenamed"
        raw2 = ed.to_bytes()
    s2 = PtxSession.from_bytes(raw2)
    sp_names = {p.name for p in s2.signal_paths}
    assert {"KeysBus", "KeysBus.L", "KeysBus.R"} <= sp_names
    assert not ({"InstBus", "InstBus.L", "InstBus.R"} & sp_names)
    assert s2.track("KickRenamed").volume_db == pytest.approx(-4.0, abs=0.15)

    # 4. Post-save edit inside context manager still triggers ResourceWarning on __exit__
    with pytest.warns(ResourceWarning):
        with s.edit() as ed_post:
            ed_post.set_tempo(125.0)
            _ = ed_post.to_bytes()
            ed_post.set_tempo(130.0)

    # 5. Direct *_on_buffer rolls back cleanly on mid-mutation error
    buf = PtxBuffer.from_encrypted(raw)
    before_bytes = bytes(buf.data)
    with pytest.raises(PtxValidationError):
        patch_session_settings_on_buffer(buf, sample_rate=96000, fps_code=999999)
    assert bytes(buf.data) == before_bytes
    assert buf.session.info.sample_rate == 48000

    # 6. AIFF COMM header probing via probe_audio_header (48000 Hz = 0x400E BB80 000000000000)
    comm = struct.pack(">hIh", 2, 48000, 24) + bytes.fromhex("400ebb80000000000000")
    aiff_path = tmp_path / "Tone.aiff"
    aiff_path.write_bytes(b"FORM" + struct.pack(">I", 4 + 8 + len(comm)) + b"AIFFCOMM" + struct.pack(">I", len(comm)) + comm)
    assert probe_audio_header(aiff_path) == (48000, 2, 24, 48000)


def test_review_round3_binary_security_atomicity_and_api_regressions(tmp_path: Path) -> None:
    """Verify all round-3 fresh-review fixes across binary format, security, atomicity, and API ergonomics."""
    from dataclasses import replace as dc_replace

    from sessionpreplib.ptx import (
        BarBeatLike,
        PtxBuffer,
        Seconds,
        create_blank_ptx_bytes,
        parse_record_mode_code,
        patch_rename_bus,
        patch_session_settings,
        rebuild_directory_0002,
        verify_directory_0002,
    )
    from sessionpreplib.ptx._document import splice_nested
    from sessionpreplib.ptx.codec import decrypt_ptx
    from sessionpreplib.ptx.diagnostics import _is_safe_basename, _is_unc_or_network_path
    from sessionpreplib.ptx.patch_clip_ops import patch_move_clip_on_buffer
    from sessionpreplib.ptx.patch_timing import patch_timeline_transport_on_buffer
    from sessionpreplib.ptx.patch_tracks import patch_track_states_on_buffer
    from sessionpreplib.ptx.stock_plugins import build_stock_plugin_1038, decode_stock_binary_params, lookup_stock_plugin
    from sessionpreplib.ptx.writer_midi import serialize_midi_clip_2633
    from sessionpreplib.ptx.writer_timing import compute_start_frames_204d, patch_204d_fps_in_buffer

    # 1. 0x204D session_length must NOT overwrite start_timecode; start_frames updates sf2 (DF x4) and start_timecode
    raw_tc = create_blank_ptx_bytes(fps_code=1, start_timecode="01:00:00:00", session_length="24:00:00:00")
    raw_len, _ = patch_session_settings(raw_tc, session_length="12:00:00:00")
    s_len = PtxSession.from_bytes(raw_len)
    assert s_len.info.session_length_timecode == "12:00:00:00"
    assert s_len.info.start_timecode == "01:00:00:00"
    raw_sf0, _ = patch_session_settings(raw_tc, start_frames=0)
    assert PtxSession.from_bytes(raw_sf0).info.start_timecode == "00:00:00:00"
    raw_df = create_blank_ptx_bytes(fps_code=5, start_timecode="01:00:00;00")
    raw_df2, _ = patch_session_settings(raw_df, start_frames=1800)
    s_df2 = PtxSession.from_bytes(raw_df2)
    assert struct.unpack_from("<I", s_df2.chunk_map[0x204D].raw, 9 + 44)[0] == 7200
    assert s_df2.info.start_timecode == "00:01:00;02"

    # 2. POW-r Dither 8-byte All payload decodes cleanly without 0x1038 trailer leak; BarBeatLike exported
    assert BarBeatLike is not None and parse_record_mode_code("QuickPunch") == 3
    powr_1038 = build_stock_plugin_1038(lookup_stock_plugin("POW-r Dither"), use_stereo=True)
    assert decode_stock_binary_params("POW-r Dither", "All ", powr_1038[73:-4]) is not None
    b_powr = PtxSessionBuilder(sample_rate=48000)
    b_powr.add_audio_track("M", format="Stereo").add_insert("A", "POW-r Dither")
    s_powr = PtxSession.from_bytes(b_powr.to_bytes())
    assert s_powr.track("M").insert("A").state.payload_size == 8

    # 3. Compact non-drop FPS strings + strict compute_start_frames_204d + atomic patch_204d_fps_in_buffer
    assert parse_fps_code("29.97ndf") == 3
    assert parse_fps_code("29.97non-drop") == 3
    with pytest.raises(PtxValidationError):
        compute_start_frames_204d(1, "xx:01:00:00:00:yy")
    with pytest.raises(PtxValidationError):
        compute_start_frames_204d(1, "24:00:00:00")
    dec_tc, _ = decrypt_ptx(raw_tc)
    buf_tc = bytearray(dec_tc)
    snap_tc = bytes(buf_tc)
    c204d = PtxSession.from_bytes(raw_tc).chunk_map[0x204D]
    with pytest.raises(PtxValidationError):
        patch_204d_fps_in_buffer(buf_tc, c204d.offset, len(c204d.raw), 999)
    assert bytes(buf_tc) == snap_tc

    # 4. Security: mixed-slash UNC & ADS / NUL rejection
    for unc in (r"\/192.0.2.1\share\a.wav", r"/\192.0.2.1\share\a.wav", r"/\?\UNC\192.0.2.1\share\a.wav"):
        assert _is_unc_or_network_path(unc) is True
    assert _is_safe_basename("foo.wav:ads") is False
    assert _is_safe_basename("foo\x00.wav") is False

    # 5. Exception discipline, bounds, & indexless .ptx support
    with pytest.raises(PtxValidationError):
        splice_nested(bytearray(b"abcdef"), -2, -1, b"X", ())
    with pytest.raises(PtxValidationError):
        serialize_midi_clip_2633("C", 1 << 40, 0)
    with pytest.raises(PtxValidationError):
        parse_slot_index("²")
    with pytest.raises(PtxValidationError):
        parse_time_to_samples(Seconds(1e308))
    buf_idxless = PtxBuffer.from_encrypted(raw_tc)
    c0002 = buf_idxless.session.chunk_map[0x0002]
    del buf_idxless.data[c0002.offset :]
    struct.pack_into("<I", buf_idxless.data, 0x1B, 0)
    buf_idxless.invalidate()
    patch_timeline_transport_on_buffer(buf_idxless, loop_playback=True)
    rebuilt_raw = rebuild_directory_0002(buf_idxless.to_encrypted())
    assert verify_directory_0002(bytearray(rebuilt_raw)).is_valid is True

    # 6. Multi-meter bar-to-tick accumulation (builder + editor + 0x2029 bar round-trip)
    b_mm = PtxSessionBuilder(sample_rate=48000, tempo=120.0)
    b_mm.set_meter_map([(1, 3, 4), (5, 4, 4)])
    assert b_mm.meter_events[1].tick == 11_520_000 and b_mm.meter_events[1].bar == 5
    s_mm = PtxSession.from_bytes(b_mm.to_bytes())
    assert s_mm.meter_events[1].bar == 5 and s_mm.timeline.ticks_to_bar_beat(11_520_000).bar == 5
    with s_mm.edit() as ed_mm:
        ed_mm.set_meter([(1, 3, 4), (5, 4, 4)])
        s_mm2 = PtxSession.from_bytes(ed_mm.to_bytes())
    assert s_mm2.meter_events[1].tick == 11_520_000 and s_mm2.meter_events[1].bar == 5

    # 7. Rename bus by UUID + atomic rollback on patch_track_states_on_buffer + clip_move upper bound
    wav = _write_test_wav(tmp_path / "Clip.wav", sr=48000, channels=1, frames=48000)
    b_ed = PtxSessionBuilder(sample_rate=48000, tempo=120.0, loop_playback=True, record_mode="QuickPunch")
    bus_h = b_ed.add_bus("OldBus", format="Stereo")
    rf = b_ed.add_folder("DRUMS", routing=True, format="Stereo").set_folder_open(False)
    t1 = b_ed.add_audio_track("T1", format="Mono", folder=rf, output=bus_h).set_solo_safe(True).set_height("Small")
    t1.add_clip(wav, at=0).add_playlist("T1Alt").add_send("A", bus_h, db=-6.0, inactive=True)
    t1.add_insert("A", "Dyn3 Compressor/Limiter", sidechain_bus=bus_h, bypassed=True, multi_mono=False)
    t1.automate_volume([("bar:2", -3.0)], timebase="ticks")
    b_ed.add_audio_track("T2", format="Mono").automate_mute([(0, False), (48000, True)])
    b_ed.add_midi_track("MidiTrk")
    b_ed.add_group("G1", ["T1", "T2"], active=False)
    assert b_ed.track("T1").name == "T1"

    # Full PtxSessionSpec JSON file round-trip
    spec_file = tmp_path / "template.json"
    b_ed.to_spec().to_json_file(spec_file)
    b_rt = PtxSessionBuilder.from_spec(PtxSessionSpec.from_json_file(spec_file))
    assert b_rt.loop_playback is True and b_rt.record_mode == 3
    assert b_rt.track("MidiTrk")._t.timebase == "Ticks"
    assert b_rt.track("T1")._t.is_solo_safe is True and b_rt.track("T1")._t.playlists == ["T1Alt"]
    assert b_rt.track("T1")._t.inserts[0].sidechain_bus == "OldBus" and b_rt.track("T1")._t.inserts[0].is_bypassed is True

    raw_ed = b_ed.to_bytes()
    s_ed = PtxSession.from_bytes(raw_ed)
    assert s_ed.track("T1").volume_automation is not None and s_ed.track("T1").volume_automation.timebase == "Ticks"
    # Rename bus by UUID
    old_bus_uuid = next(p.uuid_hex for p in s_ed.signal_paths if p.name == "OldBus")
    raw_u, res_u = patch_rename_bus(raw_ed, old_bus_uuid, "NewBus")
    assert res_u["occurrences"] > 0 and PtxSession.from_bytes(raw_u).signal_path_by_name("NewBus") is not None

    # Atomic rollback on patch_track_states_on_buffer
    buf_st = PtxBuffer.from_encrypted(raw_ed)
    snap_st = bytes(buf_st.data)
    with pytest.raises((PtxValidationError, PtxNotFoundError)):
        patch_track_states_on_buffer(buf_st, {"T1": {"mute": True}, "NoSuchTrack": {"mute": True}})
    assert bytes(buf_st.data) == snap_st and buf_st.session.track("T1").is_muted is False
    with pytest.raises(PtxValidationError):
        patch_move_clip_on_buffer(buf_st, "T1", 0, 1 << 60)

    # 7b. _apply_2629_trim(clone=True) preserves 0x262A trailer and mints a fresh clip_guid16
    from sessionpreplib.ptx.codec import find_subchunk_spans, splice_top_chunk
    from sessionpreplib.ptx.patch_clip_ops import patch_place_clip_on_buffer, patch_trim_clip_on_buffer

    buf_tr = PtxBuffer.from_encrypted(raw_ed)
    patch_place_clip_on_buffer(buf_tr, "T1", 0, 96000)
    c262a = buf_tr.session.chunk_map[0x262A]
    trailer = b"\xde\xad\xbe\xef"
    new_262a = bytearray(c262a.raw + trailer)
    struct.pack_into("<I", new_262a, 3, len(new_262a) - 7)
    splice_top_chunk(buf_tr.data, 0x262A, bytes(new_262a))
    buf_tr.invalidate()
    patch_trim_clip_on_buffer(buf_tr, "T1", 96000, new_start_sample=96000, new_end_sample=120000)
    s_tr = PtxSession.from_bytes(buf_tr.to_encrypted())
    spans29 = find_subchunk_spans(s_tr.chunk_map[0x262A].raw, 0x2629)
    g0 = find_subchunk_spans(spans29[0][1], 0x2628)[0][1][-16:]
    g1 = find_subchunk_spans(spans29[-1][1], 0x2628)[0][1][-16:]
    assert len(spans29) >= 2 and g0 != g1
    assert s_tr.chunk_map[0x262A].raw.endswith(trailer)
    assert verify_directory_0002(buf_tr.to_encrypted()).is_valid is True

    # 8. Editor: discard() + new edit still warns; cascade_folder_children updates track(0); SR override; fade validation
    with pytest.warns(ResourceWarning):
        with s_ed.edit() as ed_d:
            ed_d.track("T1").set_volume(-3.0)
            ed_d.discard()
            ed_d.track("T1").set_volume(-6.0)
    with s_ed.edit() as ed_c:
        assert ed_c.session is s_ed
        ed_c.remove_tracks(["DRUMS"], cascade_folder_children=True)
        assert ed_c.track(0).name == "T2"
        ed_c.set_session_settings(sample_rate=96000).add_marker("OneSec", at="1s")
        with pytest.raises(PtxValidationError):
            ed_c.track("T1").clip_at(0).set_fade_in(ms=-5.0)
        with pytest.raises(PtxValidationError):
            ed_c.track("T1").clip_at(0).set_fade_in("10ms", ms=10.0)
        raw_c = ed_c.to_bytes()
    s_c = PtxSession.from_bytes(raw_c)
    assert next(m for m in s_c.markers if m.name == "OneSec").start_sample == 96000
    assert s_c.relink_check(search_dirs=[tmp_path]).ok is True

    # 9. Non-compound loop_count=0xFFFFFFFF guarded in arrangement.py
    pl_t1 = next(p for p in s_ed.playlists if p.name == "T1")
    pl_t1.placements[0] = dc_replace(pl_t1.placements[0], loop_count=0xFFFF_FFFF)
    assert s_ed.resolve_audio_events("T1")[0].length_samples == 48000

    # 10. High-FPS start_frames scaling (60 fps & 59.94 DF) + atomic sf2 overflow rejection
    from sessionpreplib.ptx.writer_chunks import patch_session_timecode_204d_decrypted

    raw60 = create_blank_ptx_bytes(fps_code=13, start_timecode="01:00:00:00")
    raw60_p, _ = patch_session_settings(raw60, start_frames=108000)
    assert PtxSession.from_bytes(raw60_p).info.start_timecode == "01:00:00:00"
    raw5994 = create_blank_ptx_bytes(fps_code=12, start_timecode="01:00:00;00")
    raw5994_p, _ = patch_session_settings(raw5994, start_frames=1800)
    assert PtxSession.from_bytes(raw5994_p).info.start_timecode == "00:01:00;04"
    dec_ov, _ = decrypt_ptx(raw_tc)
    buf_ov = bytearray(dec_ov)
    snap_ov = bytes(buf_ov)
    with pytest.raises(PtxValidationError):
        patch_session_timecode_204d_decrypted(buf_ov, fps_code=5, start_frames=0x8000_0000)
    assert bytes(buf_ov) == snap_ov

    # 11. Zero-donor set_folder_open(False) (builder, spec round-trip, and 0x2587-stripped editor) + clip_gain_db guards
    assert s_ed.track("DRUMS").is_folder_open is False
    assert PtxSession.from_bytes(b_rt.to_bytes()).track("DRUMS").is_folder_open is False
    # Strip 0x2587 from a donorless session with an open folder, then close via PtxSessionEditor
    b_op = PtxSessionBuilder(sample_rate=48000)
    f_op = b_op.add_folder("F", routing=True, format="Stereo")
    b_op.add_audio_track("A1", format="Mono", folder=f_op)
    buf_no87 = PtxBuffer.from_encrypted(b_op.to_bytes())
    c87 = buf_no87.session.chunk_map[0x2587]
    del buf_no87.data[c87.offset : c87.offset + len(c87.raw)]
    raw_no87 = rebuild_directory_0002(buf_no87.to_encrypted())
    s_no87 = PtxSession.from_bytes(raw_no87)
    assert 0x2587 not in s_no87.chunk_map and s_no87.track("F").is_folder_open is True
    with s_no87.edit() as ed_no87:
        ed_no87.track("F").set_folder_open(False)
        raw_closed87 = ed_no87.to_bytes()
    s_closed87 = PtxSession.from_bytes(raw_closed87)
    assert s_closed87.track("F").is_folder_open is False and verify_directory_0002(raw_closed87).is_valid is True
    with pytest.raises(PtxValidationError):
        b_op.track("A1").add_clip(wav, clip_gain_db=True)
    with pytest.raises(PtxValidationError):
        b_op.track("A1").add_clip(wav, clip_gain_db="bad")  # type: ignore[arg-type]


def test_review_round4_binary_codec_and_patcher_regressions(tmp_path: Path) -> None:
    """Round-3 four-review regressions: binary codecs, track_order, chunk tree, high-FPS TC, loops, fades, orphans."""
    import struct

    from sessionpreplib.ptx import (
        AudioFileWriteSpec,
        OfflineAudioTrackRequest,
        OfflineClipSpec,
        OfflineNonAudioTrackRequest,
        OfflinePtxWriteRequest,
        PtxClipLoop,
        PtxPatchBuilder,
        PtxSession,
        PtxSessionBuilder,
        PtxValidationError,
        build_offline_ptx_bytes,
        create_blank_ptx_bytes,
        decode_insert_parameters,
        patch_session_settings,
        rebuild_directory_0002,
        verify_directory_0002,
    )
    from sessionpreplib.ptx.patch_clip_ops import _apply_2629_trim
    from sessionpreplib.ptx.plugin_trim_reader import avid_trim_db_to_step

    # 1. 0x1028 bit_depth + is_interleaved byte offsets
    for bd, ilv in ((16, False), (16, True), (24, False), (24, True), (32, False), (32, True)):
        s_fmt = PtxSession.from_bytes(create_blank_ptx_bytes(bit_depth=bd, is_interleaved=ilv))
        assert s_fmt.info.bit_depth == bd
        assert s_fmt.info.is_interleaved is ilv

    # 2. Unified Avid Trim binary codec (stock_plugins vs plugin_trim_reader vs decode_insert_parameters)
    for target_db in (-90.0, -60.0, -30.0, -6.0, 0.0, 6.0):
        bt = PtxSessionBuilder(sample_rate=48000)
        bt.add_audio_track("T", format="Stereo").add_insert("A", "Trim", params={"gain_db": target_db})
        st = PtxSession.from_bytes(bt.to_bytes())
        tr = st.track("T")
        assert tr.slot_a_trim is not None
        decoded = decode_insert_parameters(tr.inserts[0])
        assert decoded is not None
        assert abs(tr.slot_a_trim.gain_db - decoded.parameters["gain_db"]) < 0.01
        assert abs(tr.slot_a_trim.gain_db - target_db) <= 0.25
    with pytest.raises(PtxValidationError):
        avid_trim_db_to_step(True)
    with pytest.raises(PtxValidationError):
        avid_trim_db_to_step(float("nan"))

    # 3. OfflinePtxWriteRequest.track_order preserves Audio (0x1015/0x1054) and MIDI (0x1058) wiring
    raw_blank = create_blank_ptx_bytes(sample_rate=48000)
    af0 = AudioFileWriteSpec("kick.wav", 48000, 1, 24, 48000, b"\x11" * 8, b"\x00" * 32, 0)
    af1 = AudioFileWriteSpec("snare.wav", 48000, 1, 24, 48000, b"\x22" * 8, b"\x00" * 32, 0)
    req = OfflinePtxWriteRequest(
        sample_rate=48000, bit_depth=24, audio_files=(af0, af1),
        tracks=(
            OfflineAudioTrackRequest("Kick", track_format="Mono", clips=(OfflineClipSpec(0, "KickClip", 48000, 0),)),
            OfflineAudioTrackRequest("Snare", track_format="Mono", clips=(OfflineClipSpec(1, "SnareClip", 48000, 48000),)),
        ),
        extra_tracks=(
            OfflineNonAudioTrackRequest("Piano", "Midi", None),
            OfflineNonAudioTrackRequest("Synth", "Midi", None),
        ),
        track_order=("Snare", "Synth", "Kick", "Piano"),
    )
    raw_ord, _ = build_offline_ptx_bytes(raw_blank, req)
    s_ord = PtxSession.from_bytes(raw_ord)
    assert [t.name for t in s_ord.tracks] == ["Snare", "Synth", "Kick", "Piano"]
    assert s_ord.track("Snare").clips[0].clip_name == "SnareClip"
    assert s_ord.track("Kick").clips[0].clip_name == "KickClip"
    with s_ord.edit() as ed_m:
        ed_m.track("Synth").add_midi_clip("SynthPart", at=0, length="1 bar", notes=[(0, "C4", "1 beat", 100)])
        ed_m.track("Piano").add_midi_clip("PianoPart", at=0, length="1 bar", notes=[(0, "E4", "1 beat", 90)])
        raw_ord_m = ed_m.to_bytes()
    s_ord_m = PtxSession.from_bytes(raw_ord_m)
    assert s_ord_m.track("Synth").midi_clips[0].clip_name == "SynthPart"
    assert s_ord_m.track("Piano").midi_clips[0].clip_name == "PianoPart"

    # 4. parse_chunk_tree 0x5A payload guard + 0x104F 0x242B is_time_locked offset + fade-out "standard" + case-mismatch curve
    wav = tmp_path / "loop_test.wav"
    _write_test_wav(wav, frames=48000, channels=1, sr=48000)
    b_lp = PtxSessionBuilder(sample_rate=48000)
    t_vox = b_lp.add_audio_track("Vox", format="Mono")
    t_vox.add_clip(wav, at=0x0E00005A, clip_name="LongPos")
    t_vox.add_playlist("Vox.01")
    raw_lp = b_lp.to_bytes()
    with PtxSession.from_bytes(raw_lp).edit() as ed_lp:
        ed_lp.track("Vox").clip_at(0x0E00005A).set_loop(PtxClipLoop(count=4)).set_time_locked(True).set_fade_out(2000, shape="standard")
        raw_lp2 = ed_lp.to_bytes()
    chk_lp = verify_directory_0002(raw_lp2)
    assert chk_lp.is_valid and chk_lp.is_exact
    s_lp = PtxSession.from_bytes(rebuild_directory_0002(raw_lp2))
    plc = s_lp.track("Vox").clips[0]
    assert plc.clip_loop is not None and plc.clip_loop.count == 4 and plc.is_time_locked is True
    assert any(f.fade_type == "out" and f.shape_name == "standard" for f in s_lp.fades)
    # Case-mismatch set_clip_gain_curve_at
    raw_cg, _ = PtxPatchBuilder.from_bytes(raw_lp2).set_clip_gain_curve_at("vox", 0x0E00005A, [(0, 0.0), (24000, -6.0)]).build()
    s_cg = PtxSession.from_bytes(raw_cg)
    assert len(s_cg.clip_gain_curves[-1].breakpoints) == 2
    assert abs(s_cg.clip_gain_curves[-1].breakpoints[-1].gain_db - (-6.0)) < 0.2

    # 5. Alternate playlist rename + track removal orphan compaction
    with s_lp.edit() as ed_rn:
        ed_rn.track("Vox").rename("LeadVox")
        raw_rn = ed_rn.to_bytes()
    s_rn = PtxSession.from_bytes(raw_rn)
    assert any(pl.name == "LeadVox.01" for pl in s_rn.track("LeadVox").alternate_playlists)

    b_rm = PtxSessionBuilder(sample_rate=48000)
    b_rm.add_audio_track("Keep", format="Mono")
    b_rm.add_audio_track("Drop", format="Mono").add_clip(wav, at=0)
    with PtxSession.from_bytes(b_rm.to_bytes()).edit() as ed_rm:
        ed_rm.remove_tracks(["Drop"])
        ed_rm.track("Keep").rename("Drop")
        raw_rm = ed_rm.to_bytes()
    assert PtxSession.from_bytes(raw_rm).track("Drop").clips == []

    # 6. High-FPS timeline.seconds_to_timecode & 60 fps session_length validation
    raw60 = create_blank_ptx_bytes(fps_code=13, start_timecode="01:00:00:00")
    s60 = PtxSession.from_bytes(raw60)
    assert s60.timeline.seconds_to_timecode(0.0, include_session_start=True) == "01:00:00:00"
    assert s60.timeline.seconds_to_timecode(1.0, include_session_start=True) == "01:00:01:00"
    raw60_len, _ = patch_session_settings(raw60, session_length="12:00:00:45")
    assert PtxSession.from_bytes(raw60_len).info.session_length_timecode == "12:00:00:45"
    s120 = PtxSession.from_bytes(create_blank_ptx_bytes(fps_code=15, start_timecode="01:00:00:00"))
    assert s120.timeline.seconds_to_timecode(0.0, include_session_start=True) == "01:00:00:00"

    # 7. _apply_2629_trim(clone=True) does not overwrite trailing 16B on v4 0x2628
    from sessionpreplib.ptx import PtxBuffer
    from sessionpreplib.ptx.codec import find_subchunk_spans

    buf_v4 = PtxBuffer.from_encrypted(raw_lp)
    c262a_v4 = buf_v4.session.chunk_map[0x262A]
    rel29_v4, raw29_v4 = find_subchunk_spans(c262a_v4.raw, 0x2629)[0]
    rel28_v4, b28_v4 = find_subchunk_spans(raw29_v4, 0x2628)[0]
    abs28_v4 = c262a_v4.offset + rel29_v4 + rel28_v4
    tail16 = b"\xAB\xCD" * 8
    struct.pack_into("<H", buf_v4.data, abs28_v4 + 1, 4)
    buf_v4.data[abs28_v4 + len(b28_v4) - 16 : abs28_v4 + len(b28_v4)] = tail16
    buf_v4.invalidate()
    cloned_idx = _apply_2629_trim(buf_v4, 0, 0, 0, 24000, clone=True)
    cloned_29 = find_subchunk_spans(buf_v4.session.chunk_map[0x262A].raw, 0x2629)[cloned_idx][1]
    cloned_28 = find_subchunk_spans(cloned_29, 0x2628)[0][1]
    assert cloned_28[-16:] == tail16


def test_review_round4_security_identity_and_api_regressions(tmp_path: Path) -> None:
    """Round-3 four-review regressions: ReDoS, UNC/ADS/device safety, atomic buffers, unified PtxSession, API."""
    import struct
    import time

    from sessionpreplib.ptx import (
        PtxBuffer,
        PtxCorruptFileError,
        PtxGroupAttributes,
        PtxInsertRequest,
        PtxNotFoundError,
        PtxPatchBuilder,
        PtxSession,
        PtxSessionBuilder,
        PtxSessionEditor,
        PtxSessionSpec,
        PtxTrackStatePatch,
        PtxValidationError,
        format_key_signature,
        parse_note_number,
        parse_pull_code,
        parse_time_to_ticks,
        patch_add_insert,
        patch_slot_a_trim_gains,
        patch_track_volumes,
        rebuild_directory_0002,
        relink_check,
        verify_directory_0002,
    )
    from sessionpreplib.ptx._document import validate_decrypted_ptx_pair
    from sessionpreplib.ptx.codec import decrypt_ptx, is_safe_basename, is_unsafe_local_path
    from sessionpreplib.ptx.patch_automation import patch_track_automation_on_buffer
    from sessionpreplib.ptx.patch_routing import patch_track_user_delay_on_buffer
    from sessionpreplib.ptx.patch_tracks import patch_deselect_all_tracks_on_buffer, patch_track_states_on_buffer
    from sessionpreplib.ptx.plugin_trim import _patch_protility_1038, _patch_trackcontrol_1038
    from sessionpreplib.ptx.units import build_sequential_meter_events
    from sessionpreplib.ptx.wav_probe import probe_audio_header, probe_wav_header
    from sessionpreplib.signal_flow.trim_codecs import patch_protility_vc2_xml

    # 1. Protility VC2! linear scan (no O(N^2) ReDoS)
    evil_xml = b"<root>" + b"<slotA>" * 15000
    t0 = time.monotonic()
    with pytest.raises(ValueError):
        patch_protility_vc2_xml(evil_xml, -3.0)
    assert time.monotonic() - t0 < 0.25

    # 2. UNC / \??\UNC / ADS / drive-relative / Windows device-name blocking
    assert is_unsafe_local_path(r"\\evil\share\a.wav") is True
    assert is_unsafe_local_path(r"\??\UNC\evil\share\a.wav") is True
    assert is_unsafe_local_path(r"C:\tmp\ok.wav:evilstream") is True
    assert is_unsafe_local_path("C:ok.wav") is True
    assert is_unsafe_local_path(r"C:\tmp\CON.wav") is True
    assert is_safe_basename("CON.wav") is False
    assert is_safe_basename("NUL") is False

    b = PtxSessionBuilder(sample_rate=48000, start_timecode="01:00:00:00")
    bus1 = b.add_bus("Bus 1", format="Stereo")
    bus2 = b.add_bus("Bus 2", format="Stereo")
    rf = b.add_folder("F", routing=True, format="Stereo", input=bus1)
    t1 = b.add_audio_track("T1", format="Stereo", folder=rf, output=bus1)
    t1.set_output(bus1, additional=[bus2])
    t1.add_send("A", bus2, db=-6.0)
    t1.add_insert("A", "EQ3 7-Band", params={"d_gai2": 3.0})
    attrs = PtxGroupAttributes(follow_globals=False, main_volume=True, insert_controls=["a", "b"])
    b.add_group("G1", [t1], attributes=attrs)
    raw = b.to_bytes()
    ptx_path = tmp_path / "unified.ptx"
    ptx_path.write_bytes(raw)

    # UNC Path preset rejected in patch_add_insert
    for bad_preset in (Path(r"\\evil\share\p.tfx"), r"\??\UNC\evil\share\p.tfx"):
        with pytest.raises(PtxValidationError):
            patch_add_insert(raw, PtxInsertRequest("T1", "B", "EQ3 7-Band", preset=bad_preset))
    with pytest.raises(PtxValidationError):
        b.track("T1").add_clip(r"\\evil\share\a.wav")

    # 3. Unified PtxSession class identity across all entry points
    buf_pub = PtxBuffer.from_encrypted(raw)
    assert isinstance(buf_pub.session, PtxSession)
    assert hasattr(buf_pub.session, "edit") and hasattr(buf_pub.session, "relink_check")
    ed_open = PtxSessionEditor.open(ptx_path)
    assert isinstance(ed_open.session, PtxSession)
    assert isinstance(ed_open.build_buffer().session, PtxSession)
    pb_buf, _ = PtxPatchBuilder.from_bytes(raw).build_buffer()
    assert isinstance(pb_buf.session, PtxSession)

    # 4. effective_send_volume_db(int), control_value("d_gai2"), PtxGroupAttributes JSON round-trip, set_output(None)
    s = buf_pub.session
    assert s.effective_send_volume_db("T1", 0) == s.effective_send_volume_db("T1", "A")
    assert s.effective_send_volume_db("T1", 0) == pytest.approx(-6.0, abs=0.2)
    eq_ins = s.track("T1").insert(0)
    assert eq_ins is not None and eq_ins.control_value("d_gai2") == eq_ins.control_value("gai2")
    spec_rt = PtxSessionSpec.from_json(b.to_spec().to_json())
    s_spec = PtxSession.from_bytes(PtxSessionBuilder.from_spec(spec_rt).to_bytes())
    g_rt = next(g for g in s_spec.groups if g.name == "G1")
    assert g_rt.attributes.follow_globals is False and g_rt.attributes.main_volume is True
    assert g_rt.attributes.insert_controls == ["a", "b"]
    # set_output(None) clears both main_output and additional_outputs (no silent promotion)
    with s.edit() as ed_out:
        ed_out.track("T1").set_output(None)
        raw_no_out = ed_out.to_bytes()
    s_no_out = PtxSession.from_bytes(raw_no_out)
    assert s_no_out.track("T1").main_output is None and s_no_out.track("T1").additional_outputs == []

    # 5. Live start_frames override, pull aliases, eager validation, int TrackRef, rebuild_directory_0002(Path)
    with s.edit() as ed_tc:
        ed_tc.set_session_settings(start_frames=86400 * 2).add_marker("TwoHrPlus5", at="02:00:05:00")
        raw_tc = ed_tc.to_bytes()
    assert next(m for m in PtxSession.from_bytes(raw_tc).markers if m.name == "TwoHrPlus5").start_sample == 5 * 48000
    assert parse_pull_code("+4% +0.1%") == 12512 and parse_pull_code("+4% -0.1%") == 12487
    with pytest.raises(PtxNotFoundError):
        s.edit().track("DoesNotExist")
    with pytest.raises(PtxValidationError):
        PtxSessionBuilder().add_folder("BF", routing=False, volume_db=-3.0)
    with pytest.raises(PtxValidationError):
        b.add_bus("Bus 1")
    raw_idx, _ = (
        PtxPatchBuilder.from_bytes(raw)
        .set_track_volumes({1: -4.5})
        .set_track_states({1: PtxTrackStatePatch(is_muted=True)})
        .clear_track_inputs([1])
        .rename_tracks({1: "T1_Idx"})
        .build()
    )
    s_idx = PtxSession.from_bytes(raw_idx)
    assert s_idx.track("T1_Idx").volume_db == pytest.approx(-4.5, abs=0.2) and s_idx.track("T1_Idx").is_muted is True
    assert verify_directory_0002(rebuild_directory_0002(ptx_path)).is_valid is True

    # 6. .aifc probing + relink_check positional search_dir + UNC blocked even with allow_external_paths=True
    aifc_path = tmp_path / "tone.aifc"
    # Minimal valid AIFF-C header (FORM + AIFC + COMM + SSND)
    comm_body = struct.pack(">hIh", 1, 1000, 16) + b"\x40\x0e\xbb\x80\x00\x00\x00\x00\x00\x00" + b"NONE\x00\x00"
    comm_chunk = b"COMM" + struct.pack(">I", len(comm_body)) + comm_body
    form_body = b"AIFC" + comm_chunk
    aifc_path.write_bytes(b"FORM" + struct.pack(">I", len(form_body)) + form_body)
    assert probe_audio_header(aifc_path) == (48000, 1, 16, 1000)
    b_aifc = PtxSessionBuilder(sample_rate=48000, bit_depth=16, audio_format="AIFF")
    b_aifc.add_audio_track("AifcTrk", format="Mono").add_clip(aifc_path)
    s_aifc = PtxSession.from_bytes(b_aifc.to_bytes())
    assert relink_check(s_aifc, tmp_path).ok is True
    s_aifc.audio_files[0].path = r"\??\UNC\evil\share\tone.aifc"
    s_aifc.audio_files[0].filename = "missing_tone.aifc"
    assert relink_check(s_aifc, tmp_path, allow_external_paths=True).ok is False

    # 7. Stale 0x2587 + 0x1054 timebase in same patch_track_states_on_buffer call + atomic rollbacks
    buf_87 = PtxBuffer.from_encrypted(raw)
    c87 = buf_87.session.chunk_map[0x2587]
    del buf_87.data[c87.offset : c87.offset + len(c87.raw)]
    buf_87 = PtxBuffer.from_encrypted(rebuild_directory_0002(buf_87.to_encrypted()))
    patch_track_states_on_buffer(
        buf_87, {"F": PtxTrackStatePatch(is_folder_open=False), "T1": PtxTrackStatePatch(timebase="Ticks")},
    )
    assert buf_87.session.track("F").is_folder_open is False
    assert buf_87.session.track("T1").timebase == "Ticks"
    assert verify_directory_0002(buf_87.to_encrypted()).is_valid is True

    snap = bytes(buf_87.data)
    with pytest.raises(PtxValidationError):
        patch_track_automation_on_buffer(buf_87, "T1", "unknown_param", [(0, 0.0)])
    assert bytes(buf_87.data) == snap
    with pytest.raises(PtxValidationError):
        patch_track_user_delay_on_buffer(buf_87, {"T1": True})  # type: ignore[dict-item]
    assert bytes(buf_87.data) == snap
    assert patch_deselect_all_tracks_on_buffer(buf_87) >= 0

    # 8. validate_decrypted_ptx_pair indexless 0x1B + duplicate 0x1028 + WAV format guards + input hygiene
    dec, dlt = decrypt_ptx(raw)
    dup_dec = bytearray(dec)
    c1028 = PtxSession.from_bytes(raw).chunk_map[0x1028]
    dup_dec[c1028.offset : c1028.offset] = c1028.raw
    with pytest.raises(PtxCorruptFileError):
        validate_decrypted_ptx_pair(dec, dlt, bytes(dup_dec), dlt)
    bad_wav = tmp_path / "mp3_in_wav.wav"
    fmt_mp3 = struct.pack("<HHIIHH", 0x0055, 2, 48000, 192000, 4, 16)
    bad_wav.write_bytes(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt_mp3) + 8) + b"WAVEfmt " + struct.pack("<I", len(fmt_mp3)) + fmt_mp3 + b"data\x00\x00\x00\x00")
    assert probe_wav_header(bad_wav) is None

    for bad_fn in (
        lambda: parse_note_number("C\u0664"),
        lambda: parse_time_to_ticks("bar:\u0665"),
        lambda: parse_time_to_ticks("9" * 5000),
        lambda: parse_time_to_ticks("99:99:99:999"),
        lambda: format_key_signature("foo"),  # type: ignore[arg-type]
        lambda: build_sequential_meter_events([(1, 4)]),  # type: ignore[list-item]
        lambda: patch_track_volumes(raw, {"T1": "bad"}),  # type: ignore[dict-item]
        lambda: patch_slot_a_trim_gains(raw, {"T1": "bad"}),  # type: ignore[dict-item]
    ):
        with pytest.raises(PtxValidationError):
            bad_fn()
    with pytest.raises(PtxCorruptFileError):
        _patch_trackcontrol_1038(
            b"\x5a\x00\x00" + struct.pack("<I", 61) + b"\x38\x10" + b"\x00\x00\x00\x00" + struct.pack("<I", 48)
            + b"DMGATrCtRTST" + b"d_2dl \x00\x00" + b"\x00" * 8 + struct.pack(">I", 32) + b"\x00" * 16 + b"DGCTZIP " + b"\xff\xff\xff\xff",
            -3.0, b"DMGATrCtRTST",
        )
    with pytest.raises(PtxCorruptFileError):
        _patch_protility_1038(
            b"\x5a\x00\x00" + struct.pack("<I", 76) + b"\x38\x10" + b"\x00\x00\x00\x00" + struct.pack("<I", 60)
            + b"PrAuPrTyjccc" + b"d_GAIN\x00\x00" + b"\x00" * 8 + struct.pack(">I", 40) + b"\x00" * 16 + b"juce" + b"VC2!" + struct.pack("<I", 8) + b"<badxml>",
            -3.0, b"PrAuPrTyjccc",
        )

    # 9. Round-4 polish regressions: set_output("Bus") without additional=, FPS-only start_seconds,
    #    lowlevel PtxBuffer upgrade, Protility <slotA * N + </slotA> linear scan, writer.ptxt_path UNC, non-ASCII drive, AIFF bd>64.
    from sessionpreplib.ptx import OfflinePtxWriteRequest, write_offline_ptx_session
    from sessionpreplib.ptx.lowlevel import PtxBuffer as LowLevelPtxBuffer
    from sessionpreplib.ptx.wav_probe import probe_aiff_header
    from sessionpreplib.signal_flow.trim_codecs import read_protility_vc2_xml

    with s.edit() as ed_setout:
        ed_setout.track("T1").set_output("Bus 2")
        raw_so = ed_setout.to_bytes()
    s_so = PtxSession.from_bytes(raw_so)
    assert s_so.track("T1").main_output is not None and s_so.track("T1").main_output.name == "Bus 2"

    with s.edit() as ed_fps:
        ed_fps.set_timecode(fps="30").add_marker("At1h0m2s", at="01:00:02:00")
        raw_fps_m = ed_fps.to_bytes()
    assert next(m for m in PtxSession.from_bytes(raw_fps_m).markers if m.name == "At1h0m2s").start_sample == 2 * 48000

    ll_buf = LowLevelPtxBuffer.from_encrypted(raw)
    _ = ll_buf.session
    up_buf, _ = PtxPatchBuilder.from_buffer(ll_buf).build_buffer()
    assert isinstance(up_buf.session, PtxSession) and hasattr(up_buf.session, "edit")

    t_lin = time.monotonic()
    assert read_protility_vc2_xml(("<VC2>" + "<slotA " * 30000 + "</slotA></VC2>").encode("utf-8")) is None
    assert time.monotonic() - t_lin < 0.25

    assert is_unsafe_local_path("\u00e9:\\foo.wav") is True
    with pytest.raises(PtxValidationError):
        PtxSessionBuilder(tempo="abc")  # type: ignore[arg-type]
    with pytest.raises(PtxValidationError):
        PtxSessionSpec.from_json('{"tempo": NaN}')
    with pytest.raises(PtxValidationError):
        write_offline_ptx_session(
            OfflinePtxWriteRequest(ptxt_path=Path(r"\\evil\share\tpl.ptxt"), output_ptx_path=tmp_path / "out.ptx")
        )
    bad_aiff = tmp_path / "bad_bd.aiff"
    bad_comm = struct.pack(">hIh", 1, 100, 32760) + b"\x40\x0e\xbb\x80\x00\x00\x00\x00\x00\x00"
    bad_form = b"AIFF" + b"COMM" + struct.pack(">I", len(bad_comm)) + bad_comm
    bad_aiff.write_bytes(b"FORM" + struct.pack(">I", len(bad_form)) + bad_form)
    assert probe_aiff_header(bad_aiff) is None
