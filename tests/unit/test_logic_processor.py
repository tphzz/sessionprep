"""Unit and end-to-end tests for LogicDawProcessor, Logic audit, colors, and binary writer."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shutil
import struct
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.logic import (
    BLANK_LOGIC_INSTANCE_ID,
    LogicDawProcessor,
)
from sessionpreplib.daw_processors.logic_audit import (
    SUPPORTED_LOGIC_FORMATS,
    audit_logic_template,
    resolve_blank_logic_seed,
)
from sessionpreplib.daw_processors.logic_colors import (
    LOGIC_PALETTE_MAX,
    LOGIC_PALETTE_MIN,
    hex_to_logic_colour,
    rgb_to_logic_colour,
)
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry


def _write_test_wav(path: Path, samples: np.ndarray, sr: int = 48000, subtype: str = "PCM_24") -> None:
    sf.write(path, samples.astype(np.float32), sr, subtype=subtype)


def _make_track_context(
    wav_path: Path,
    *,
    gain_db: float,
    group: str = "KIK",
) -> TrackContext:
    info = sf.info(wav_path)
    tc = TrackContext(
        filename=wav_path.name,
        filepath=str(wav_path),
        audio_data=None,
        samplerate=int(info.samplerate),
        channels=int(info.channels),
        total_samples=int(info.frames),
        bitdepth="24-bit",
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


def _build_synthetic_two_stack_template(dest_bundle: Path) -> Path:
    """Clone bundled blank seed and add two Summing Stacks (KIK + UNUSED) with placeholders."""
    from logicxkit.logic._edit import bump_track_count
    from logicxkit.logic.services.arrange.addtrack import add_track
    from logicxkit.logic.services.arrange.environment import rename_track
    from logicxkit.logic.services.arrange.stack_summing import create_summing_stack
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.stream.validate import writing_formats
    from logicxkit.logicx.container import first_alternative

    seed = resolve_blank_logic_seed()
    assert seed is not None
    shutil.copytree(seed, dest_bundle)
    alt = first_alternative(dest_bundle)
    data_file = dest_bundle / "Alternatives" / alt / "ProjectData"
    data = data_file.read_bytes()
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        first_oid = int(read_tracks(data)[0]["object_id"])
        data = rename_track(data, first_oid, "KIK Placeholder")
        data, m2 = add_track(data, name="UNUSED Placeholder", after=first_oid, kind="audio", stereo=False, member=False)
        oid2 = int(m2["object_id"])
        data, _s1 = create_summing_stack(data, name="KIK", members=[first_oid])
        data, _s2 = create_summing_stack(data, name="UNUSED", members=[oid2])
    data_file.write_bytes(data)
    bump_track_count(data_file, by=3)
    return dest_bundle


def test_logic_colors_maps_calibrated_swatches_and_neutrals() -> None:
    red = hex_to_logic_colour("#FFE53935")
    gold = hex_to_logic_colour("#FFFB8C00")
    gray = hex_to_logic_colour("#808080")
    assert red is not None and LOGIC_PALETTE_MIN <= red <= LOGIC_PALETTE_MAX
    assert gold is not None and LOGIC_PALETTE_MIN <= gold <= LOGIC_PALETTE_MAX
    assert gray is not None and (gray - LOGIC_PALETTE_MIN) % 24 == 23
    assert hex_to_logic_colour("not-a-hex") is None
    assert LOGIC_PALETTE_MIN <= rgb_to_logic_colour((0, 0, 0)) <= LOGIC_PALETTE_MAX


def test_logic_audit_blank_seed_and_invalid_templates(tmp_path: Path) -> None:
    # Single-rate 44.1 kHz session adopts 44100 Hz natively on clean Blank seed (zero SRC warning)
    blank = audit_logic_template("", is_blank_project=True, track_sample_rates=(44100,))
    assert blank.is_valid
    assert blank.is_blank_project
    assert blank.format_word in SUPPORTED_LOGIC_FORMATS
    assert blank.effective_target_samplerate == 44100
    assert blank.detected_pan_law is not None and blank.detected_pan_law.label == "-3 dB compensated"
    assert blank.warnings == ()

    # Mixed rates (44.1 + 96 kHz) select highest rate (96 kHz) and warn only about outlier 44.1 kHz
    mixed = audit_logic_template("", is_blank_project=True, track_sample_rates=(44100, 96000))
    assert mixed.effective_target_samplerate == 96000
    assert any("96000 Hz" in w and "44100 Hz" in w for w in mixed.warnings)

    missing = audit_logic_template(str(tmp_path / "missing.logicx"))
    assert not missing.is_valid
    assert missing.errors

    wrong_ext = tmp_path / "demo.rpp"
    wrong_ext.write_text("<REAPER_PROJECT>", encoding="utf-8")
    bad_ext = audit_logic_template(str(wrong_ext))
    assert not bad_ext.is_valid

    # Corrupt format word (2512 = unsupported older Logic version)
    from logicxkit.logic.services.stream.validate import FORMAT_AT

    old_bundle = tmp_path / "old_logic.logicx"
    seed = resolve_blank_logic_seed()
    assert seed is not None
    shutil.copytree(seed, old_bundle)
    pdata = old_bundle / "Alternatives" / "000" / "ProjectData"
    raw = bytearray(pdata.read_bytes())
    struct.pack_into("<H", raw, FORMAT_AT, 2512)
    pdata.write_bytes(bytes(raw))
    old_audit = audit_logic_template(str(old_bundle))
    assert not old_audit.is_valid
    assert any("2512" in e for e in old_audit.errors)


def test_logic_output_path_has_no_extra_wrapper_directory(tmp_path: Path) -> None:
    proc = LogicDawProcessor(is_blank_project=True)
    cfg = default_config()
    cfg["logic_project_dir"] = str(tmp_path)
    proc.configure(cfg)
    sess = SessionContext(tracks=[], config=cfg, project_name="My:Mix/v1")
    out = proc.default_output_path(sess)
    assert out == os.path.join(str(tmp_path), "My_Mix_v1.logicx")
    assert proc.output_path_in_dir(str(tmp_path / "custom"), sess) == os.path.join(
        str(tmp_path / "custom"), "My_Mix_v1.logicx"
    )

    # Template self-overwrite guard
    tpl = tmp_path / "MyTpl.logicx"
    tpl.mkdir()
    tp = LogicDawProcessor(instance_index=0, template_name="MyTpl", template_path=str(tpl))
    tp.configure(cfg)
    sess.daw_state[tp.id] = {"assignments": {"e1": "stack:1"}, "folders": [{"id": "stack:1", "name": "KIK"}]}
    res = tp.transfer(sess, str(tpl))
    assert len(res) == 1 and not res[0].success
    assert "different output path" in res[0].error.lower()


def test_logic_blank_project_transfer_creates_summing_stacks_reuses_audio1_and_validates(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logic.services.mixer.levels import read_levels
    from logicxkit.logic.services.regions.audio_regions import read_audio_regions
    from logicxkit.logic.services.stream.validate import validate_project
    from logicxkit.logicx.container import project_data

    sr48 = 48000
    t = np.arange(sr48 * 4) / sr48
    kick = np.zeros(sr48 * 4, dtype=np.float32)
    kick[int(0.2 * sr48):int(0.6 * sr48)] = 0.25 * np.sin(2 * np.pi * 60 * t[: int(0.4 * sr48)])
    kick[int(2.6 * sr48):int(3.2 * sr48)] = 0.25 * np.sin(2 * np.pi * 60 * t[: int(0.6 * sr48)])
    _write_test_wav(tmp_path / "Kick.wav", kick, sr=48000)

    sr44 = 44100
    snare = 0.3 * np.sin(2 * np.pi * 200 * np.arange(sr44 * 2) / sr44)
    _write_test_wav(tmp_path / "Snare.wav", snare, sr=44100)

    pad = np.column_stack([0.15 * np.sin(2 * np.pi * 440 * t), 0.15 * np.cos(2 * np.pi * 440 * t)])
    _write_test_wav(tmp_path / "Pad.wav", pad, sr=48000)

    tcs = [
        _make_track_context(tmp_path / "Kick.wav", gain_db=4.4, group="KIK"),
        _make_track_context(tmp_path / "Snare.wav", gain_db=5.6, group="SNR"),
        _make_track_context(tmp_path / "Pad.wav", gain_db=-2.7, group="SYN"),
    ]
    cfg = default_config()
    cfg["logic_strip_scope"] = "all_tracks"
    cfg["gui"] = {
        "groups": [{"name": "KIK", "color": "Red"}, {"name": "SNR", "color": "Orange"}, {"name": "SYN", "color": "Blue"}],
        "colors": [
            {"name": "Red", "argb": "#FFE53935"},
            {"name": "Orange", "argb": "#FFFB8C00"},
            {"name": "Blue", "argb": "#FF1E88E5"},
        ],
    }
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="BlankMix")
    sess.transfer_manifest = [
        TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick", group="KIK"),
        TransferEntry(entry_id="e2", output_filename="Snare.wav", daw_track_name="Snare", group="SNR"),
        TransferEntry(entry_id="e3", output_filename="Pad.wav", daw_track_name="Pad", group="SYN"),
    ]

    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    assert proc.id == BLANK_LOGIC_INSTANCE_ID
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:KIK", "e2": "blank_group:SNR", "e3": "blank_group:SYN"}

    dest = tmp_path / "BlankMix.logicx"
    results = proc.transfer(sess, str(dest))
    assert results and all(r.success for r in results)
    assert dest.is_dir()

    data = project_data(find_project(dest))
    assert validate_project(data) == []
    assert [s.name for s in read_stacks(data)] == ["KIK", "SNR", "SYN"]
    track_names = [t["name"] for t in read_tracks(data)]
    assert "Audio 1" not in track_names
    assert {"Kick", "Snare", "Pad"}.issubset(set(track_names))

    from sessionpreplib.daw_processors.export_readback import read_daw_export_controls
    from sessionpreplib.daw_processors.logic_writer import read_logic_audio_region_gains_db

    regs = read_audio_regions(data)
    kick_regs = [r for r in regs if r.track == "Kick"]
    snare_regs = [r for r in regs if r.track == "Snare"]
    pad_regs = [r for r in regs if r.track == "Pad"]
    assert len(kick_regs) == 2
    assert all(r.fade.in_ms == 3 and r.fade.out_ms == 3 for r in kick_regs)
    assert len(snare_regs) == 1
    assert len(pad_regs) == 1

    rg_by_track: dict[str, list[float]] = {}
    for _oid, tnm, gdb in read_logic_audio_region_gains_db(data):
        rg_by_track.setdefault(tnm, []).append(gdb)
    assert rg_by_track["Kick"] == [pytest.approx(4.4, abs=0.05), pytest.approx(4.4, abs=0.05)]
    assert rg_by_track["Snare"] == [pytest.approx(5.6, abs=0.05)]
    assert rg_by_track["Pad"] == [pytest.approx(-2.7, abs=0.05)]

    # Export readback reads exact 0.1 dB Region Gains from binary entry bytes
    _rb_fdr, _rb_trm, rb_clips = read_daw_export_controls("logic", str(dest))
    assert list(rb_clips["Kick"]) == [pytest.approx(4.4, abs=0.05), pytest.approx(4.4, abs=0.05)]
    assert list(rb_clips["Snare"]) == [pytest.approx(5.6, abs=0.05)]
    assert list(rb_clips["Pad"]) == [pytest.approx(-2.7, abs=0.05)]

    # Verify exact realized dry balance parity across all 3 tracks (RG + fader equal across Cut 0)
    bmap = bound_channels(data)
    lvls = read_levels(data)
    by_name = {t["name"]: int(t["object_id"]) for t in read_tracks(data)}
    nets = [
        rg_by_track["Kick"][0] + lvls[bmap[by_name["Kick"]]]["fader_db"],
        rg_by_track["Snare"][0] + lvls[bmap[by_name["Snare"]]]["fader_db"],
        rg_by_track["Pad"][0] + lvls[bmap[by_name["Pad"]]]["fader_db"],
    ]
    assert max(nets) - min(nets) < 0.15


def test_logic_template_transfer_reuses_placeholder_and_hides_unused_stacks(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.stream.validate import validate_project
    from logicxkit.logicx.container import project_data

    tpl = _build_synthetic_two_stack_template(tmp_path / "TwoStack.logicx")
    wav1 = tmp_path / "Kick_In.wav"
    wav2 = tmp_path / "Kick_Out.wav"
    sig = 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000)
    _write_test_wav(wav1, sig)
    _write_test_wav(wav2, sig * 0.8)

    tcs = [_make_track_context(wav1, gain_db=3.2, group="KIK"), _make_track_context(wav2, gain_db=4.8, group="KIK")]
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="TplMix")
    sess.transfer_manifest = [
        TransferEntry(entry_id="e1", output_filename="Kick_In.wav", daw_track_name="Kick_In", group="KIK"),
        TransferEntry(entry_id="e2", output_filename="Kick_Out.wav", daw_track_name="Kick_Out", group="KIK"),
    ]

    proc = LogicDawProcessor(instance_index=0, template_name="TwoStack", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state[proc.id]["folders"]
    kik_id = next(f["id"] for f in folders if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"e1": kik_id, "e2": kik_id}

    dest = tmp_path / "TplMix.logicx"
    results = proc.transfer(sess, str(dest))
    assert results and all(r.success for r in results)

    data = project_data(find_project(dest))
    assert validate_project(data) == []
    tracks = read_tracks(data)
    by_name = {t["name"]: t for t in tracks}
    assert "KIK Placeholder" not in by_name
    assert {"Kick_In", "Kick_Out"}.issubset(set(by_name))
    assert by_name["KIK"]["hidden"] is False and by_name["KIK"]["on"] is True
    assert by_name["UNUSED"]["hidden"] is True and by_name["UNUSED"]["on"] is False
    assert by_name["UNUSED Placeholder"]["hidden"] is True and by_name["UNUSED Placeholder"]["on"] is False


def test_logic_slot1_trim_mode_inserts_utility_gain_and_fader(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logic.services.stream.validate import validate_project
    from logicxkit.logicx.container import project_data
    from sessionpreplib.daw_processors.logic_signal_flow import inspect_logic_slot1_gain

    wav = tmp_path / "Bass.wav"
    _write_test_wav(wav, 0.2 * np.sin(2 * np.pi * 100 * np.arange(48000) / 48000))
    tc = _make_track_context(wav, gain_db=3.7, group="BAS")
    cfg = default_config()
    cfg["logic_gain_mode"] = "trim_and_fader"
    cfg["logic_insert_track_trim"] = True
    cfg["logic_apply_trim_gain"] = True
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="TrimMix")
    sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Bass.wav", daw_track_name="Bass", group="BAS")]

    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:BAS"}
    dest = tmp_path / "TrimMix.logicx"
    results = proc.transfer(sess, str(dest))
    assert results and all(r.success for r in results)

    data = project_data(find_project(dest))
    assert validate_project(data) == []
    bmap = bound_channels(data)
    bass_oid = next(int(t["object_id"]) for t in read_tracks(data) if t["name"] == "Bass")
    slot1 = inspect_logic_slot1_gain(data, bmap[bass_oid], object_id=bass_oid)
    assert slot1 is not None and slot1.is_clean_donor
    assert abs(slot1.gain_db - 3.7) < 0.05


def test_logic_batch_mode_refuses_overwrite_and_strip_skip_empty(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.regions.audio_regions import read_audio_regions
    from logicxkit.logic.services.stream.validate import validate_project
    from logicxkit.logicx.container import project_data

    wav = tmp_path / "Silent.wav"
    _write_test_wav(wav, np.zeros(48000 * 3, dtype=np.float32))
    tc = _make_track_context(wav, gain_db=0.0, group="VOX")
    cfg: dict[str, Any] = default_config()
    cfg["logic_strip_scope"] = "all_tracks"
    cfg["logic_strip_all_silent_policy"] = "skip_empty"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="SilentMix")
    sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Silent.wav", daw_track_name="Silent", group="VOX")]

    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:VOX"}

    dest = tmp_path / "SilentMix.logicx"
    res1 = proc.transfer(sess, str(dest))
    assert res1 and all(r.success for r in res1)
    data = project_data(find_project(dest))
    assert validate_project(data) == []
    assert read_audio_regions(data) == []

    # Batch mode must refuse to overwrite existing bundle
    sess.config["_batch_transfer"] = True
    res2 = proc.transfer(sess, str(dest))
    assert any(not r.success and "already exists" in r.error.lower() for r in res2)


def test_logic_audit_rejects_zero_audio_template_and_targets_active_alternative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.mixer import binding as lx_binding
    from sessionpreplib.daw_processors.logic_audit import resolve_active_alternative

    tpl = _build_synthetic_two_stack_template(tmp_path / "MultiAlt.logicx")
    # Duplicate 000 -> 001 and mark activeVariant = 1 in Resources/ProjectInformation.plist
    shutil.copytree(tpl / "Alternatives" / "000", tpl / "Alternatives" / "001")
    info_plist = tpl / "Resources" / "ProjectInformation.plist"
    meta = plistlib.loads(info_plist.read_bytes()) if info_plist.is_file() else {}
    meta["activeVariant"] = 1
    info_plist.write_bytes(plistlib.dumps(meta))

    active_alt, alts = resolve_active_alternative(tpl)
    assert active_alt == "001" and alts == ["000", "001"]
    aud = audit_logic_template(str(tpl))
    assert aud.is_valid
    assert any("2 Project Alternatives" in w and "'001'" in w for w in aud.warnings)

    # Transfer updates active alternative 001 (not 000)
    wav = tmp_path / "Kick.wav"
    _write_test_wav(wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_track_context(wav, gain_db=2.0, group="KIK")
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="AltMix")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", group="KIK")]
    proc = LogicDawProcessor(instance_index=0, template_name="MultiAlt", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    kik_id = next(f["id"] for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"e1": kik_id}
    out = tmp_path / "AltOut.logicx"
    res = proc.transfer(sess, str(out))
    assert res and all(r.success for r in res)
    d0 = (find_project(out) / "Alternatives" / "000" / "ProjectData").read_bytes()
    d1 = (find_project(out) / "Alternatives" / "001" / "ProjectData").read_bytes()
    assert "Kick" not in {t["name"] for t in read_tracks(d0)}
    assert "Kick" in {t["name"] for t in read_tracks(d1)}

    # Template with zero bound Audio strips must fail audit
    from sessionpreplib.daw_processors.template_audit_cache import clear_template_audit_cache

    clear_template_audit_cache()
    monkeypatch.setattr(lx_binding, "bound_channels", lambda _d: {})
    aud_no_audio = audit_logic_template(str(tpl))
    assert not aud_no_audio.is_valid
    assert any("at least one Audio track" in e for e in aud_no_audio.errors)


def test_logic_pure_aux_multi_bus_routing_survives_owner_shifts(tmp_path: Path) -> None:
    from logicxkit.logic._edit import bump_track_count
    from logicxkit.logic.services.arrange.addtrack import add_track
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels, channels, input_labels, output_labels
    from logicxkit.logic.services.mixer.routing import set_input
    from logicxkit.logic.services.stream.validate import validate_project, writing_formats
    from logicxkit.logicx.container import project_data

    # Build a template with 1 starter Audio track + 2 pure Aux strips (Bus 1 & Bus 2), zero Track Stacks
    tpl = tmp_path / "PureAux.logicx"
    seed = resolve_blank_logic_seed()
    assert seed is not None
    shutil.copytree(seed, tpl)
    df = tpl / "Alternatives" / "000" / "ProjectData"
    raw = df.read_bytes()
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        a1_oid = int(read_tracks(raw)[0]["object_id"])
        raw, m1 = add_track(raw, name="Drums Aux", after=a1_oid, kind="aux", stereo=True)
        raw, m2 = add_track(raw, name="Bass Aux", after=int(m1["object_id"]), kind="aux", stereo=True)
        bmap_init = bound_channels(raw)
        ch_init = channels(raw)
        bus1_ow = next(ow for ow, c in ch_init.items() if c.label == "Bus 1")
        bus2_ow = next(ow for ow, c in ch_init.items() if c.label == "Bus 2")
        raw = set_input(raw, bmap_init[int(m1["object_id"])], bus1_ow)
        raw = set_input(raw, bmap_init[int(m2["object_id"])], bus2_ow)
    df.write_bytes(raw)
    bump_track_count(df, by=2)
    bmap_tpl = bound_channels(raw)
    in_tpl = input_labels(raw)
    drums_bus = in_tpl[bmap_tpl[int(m1["object_id"])]]
    bass_bus = in_tpl[bmap_tpl[int(m2["object_id"])]]
    assert drums_bus and bass_bus and drums_bus != bass_bus

    sig = 0.25 * np.sin(2 * np.pi * 100 * np.arange(48000) / 48000)
    names = ["K1.wav", "K2.wav", "B1.wav", "B2.wav"]
    tcs = []
    for nm in names:
        _write_test_wav(tmp_path / nm, sig)
        tcs.append(_make_track_context(tmp_path / nm, gain_db=2.0, group="MIX"))
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="AuxMix")
    sess.transfer_manifest = [TransferEntry(f"e{i}", nm, nm[:-4], group="MIX") for i, nm in enumerate(names, 1)]
    proc = LogicDawProcessor(instance_index=0, template_name="PureAux", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    assert "Drums Aux" in folders and "Bass Aux" in folders
    sess.daw_state[proc.id]["assignments"] = {
        "e1": folders["Drums Aux"], "e2": folders["Drums Aux"],
        "e3": folders["Bass Aux"], "e4": folders["Bass Aux"],
    }
    dest = tmp_path / "AuxOut.logicx"
    res = proc.transfer(sess, str(dest))
    assert res and all(r.success for r in res)
    out_data = project_data(find_project(dest))
    assert validate_project(out_data) == []
    bmap_out = bound_channels(out_data)
    out_lbls = output_labels(out_data)
    oid_by_name = {t["name"]: int(t["object_id"]) for t in read_tracks(out_data)}
    assert out_lbls[bmap_out[oid_by_name["K1"]]] == drums_bus
    assert out_lbls[bmap_out[oid_by_name["K2"]]] == drums_bus
    assert out_lbls[bmap_out[oid_by_name["B1"]]] == bass_bus
    assert out_lbls[bmap_out[oid_by_name["B2"]]] == bass_bus


def test_logic_template_disambiguates_existing_wav_and_resets_hidden_placeholder(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.arrange.track_flags import set_hidden, set_power
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logic.services.mixer.levels import read_levels, set_levels
    from logicxkit.logic.services.stream.validate import validate_project, writing_formats
    from logicxkit.logicx.container import project_data

    tpl = _build_synthetic_two_stack_template(tmp_path / "CollisionTpl.logicx")
    # Pre-populate colliding Media/Audio Files/Kick.wav with distinct bytes
    media_dir = tpl / "Media" / "Audio Files"
    media_dir.mkdir(parents=True, exist_ok=True)
    orig_bytes = b"RIFF_ORIGINAL_TEMPLATE_KICK_BYTES"
    (media_dir / "Kick.wav").write_bytes(orig_bytes)

    # Mark KIK Placeholder hidden, powered off, and panned hard left
    df = tpl / "Alternatives" / "000" / "ProjectData"
    raw = df.read_bytes()
    ph_oid = next(int(t["object_id"]) for t in read_tracks(raw) if t["name"] == "KIK Placeholder")
    ph_ow = bound_channels(raw)[ph_oid]
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        raw = set_hidden(raw, ph_oid, True)
        raw = set_power(raw, ph_oid, False)
        raw, _ = set_levels(raw, {ph_ow: {"pan": 10}})
    df.write_bytes(raw)

    wav = tmp_path / "Kick.wav"
    _write_test_wav(wav, 0.25 * np.sin(2 * np.pi * 80 * np.arange(48000) / 48000))
    tc = _make_track_context(wav, gain_db=2.0, group="KIK")
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="CollMix")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", group="KIK")]
    proc = LogicDawProcessor(instance_index=0, template_name="Coll", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    kik_id = next(f["id"] for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"e1": kik_id}

    dest = tmp_path / "CollOut.logicx"
    res = proc.transfer(sess, str(dest))
    assert res and all(r.success for r in res)
    assert (dest / "Media" / "Audio Files" / "Kick.wav").read_bytes() == orig_bytes
    assert (dest / "Media" / "Audio Files" / "Kick_2.wav").is_file()

    out_data = project_data(find_project(dest))
    assert validate_project(out_data) == []
    kick_trk = next(t for t in read_tracks(out_data) if t["name"] == "Kick")
    assert kick_trk["hidden"] is False and kick_trk["on"] is True
    kick_ow = bound_channels(out_data)[int(kick_trk["object_id"])]
    assert read_levels(out_data)[kick_ow]["pan_display"] == 0


def test_logic_strip_silence_odd_eof_resampled_short_fades_and_keep_whole_warn(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.regions.audio_regions import read_audio_regions
    from logicxkit.logic.services.stream.validate import validate_project, writing_formats
    from logicxkit.logicx.container import project_data
    from sessionpreplib.daw_processors.logic_writer import LogicRegionSpotSpec, spot_and_strip_audio_region
    from sessionpreplib.strip_silence import StripRegion, StripSilenceResult

    seed = resolve_blank_logic_seed()
    assert seed is not None

    # 1. Odd 48013-frame WAV reaching EOF + tiny 144-sample (3 ms) short subclip with 2+2 ms fades
    odd_wav = tmp_path / "OddEOF.wav"
    sig_odd = np.zeros(48013, dtype=np.float32)
    sig_odd[24000:] = 0.25 * np.sin(2 * np.pi * 120 * np.arange(24013) / 48000.0)
    _write_test_wav(odd_wav, sig_odd, sr=48000)

    bundle = tmp_path / "OddCheck.logicx"
    shutil.copytree(seed, bundle)
    media = bundle / "Media" / "Audio Files"
    media.mkdir(parents=True, exist_ok=True)
    data = project_data(find_project(bundle))
    strip_res = StripSilenceResult(
        regions=(
            StripRegion(1000, 1144, fade_in_samples=96, fade_out_samples=96),
            StripRegion(24000, 48013, fade_in_samples=144, fade_out_samples=0),
        ),
        total_samples=48013,
        kept_samples=24157,
        stripped_ratio=0.49,
        all_below_threshold=False,
        kept_whole_fallback=False,
    )
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        data, count = spot_and_strip_audio_region(
            data,
            LogicRegionSpotSpec(
                track_name="Audio 1", staged_wav=odd_wav, media_dir=media,
                project_sr=48000, src_sr=48000, total_frames=48013, strip_res=strip_res,
            ),
        )
    assert count == 2
    assert validate_project(data) == []
    regs = read_audio_regions(data)
    assert len(regs) == 2
    for reg in regs:
        assert reg.offset + reg.frames <= 48013
        reg_ms = (reg.frames / 48000.0) * 1000.0
        assert (reg.fade.in_ms + reg.fade.out_ms) <= reg_ms + 0.5

    # 2. Resampled 44.1 kHz 3-burst track + all-silent keep_whole_warn track in Blank transfer
    sr44 = 44100
    bursts = np.zeros(sr44 * 6, dtype=np.float32)
    for start_s in (0.1, 2.5, 5.0):
        s0, s1 = int(start_s * sr44), int((start_s + 0.4) * sr44)
        bursts[s0:s1] = 0.25 * np.sin(2 * np.pi * 220 * np.arange(s1 - s0) / sr44)
    _write_test_wav(tmp_path / "Multi44.wav", bursts, sr=sr44)
    _write_test_wav(tmp_path / "QuietAll.wav", np.zeros(48000 * 2, dtype=np.float32), sr=48000)

    tcs = [
        _make_track_context(tmp_path / "Multi44.wav", gain_db=2.0, group="KIK"),
        _make_track_context(tmp_path / "QuietAll.wav", gain_db=0.0, group="KIK"),
    ]
    cfg = default_config()
    cfg["logic_strip_scope"] = "all_tracks"
    cfg["logic_strip_all_silent_policy"] = "keep_whole_warn"
    sess = SessionContext(tracks=tcs, output_tracks=tcs, config=cfg, project_name="StripMix")
    sess.transfer_manifest = [
        TransferEntry("e1", "Multi44.wav", "Multi44", group="KIK"),
        TransferEntry("e2", "QuietAll.wav", "QuietAll", group="KIK"),
    ]
    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:KIK", "e2": "blank_group:KIK"}
    dest = tmp_path / "StripOut.logicx"
    res = proc.transfer(sess, str(dest))
    assert res and all(r.success for r in res)
    d_out = project_data(find_project(dest))
    assert validate_project(d_out) == []
    assert len([r for r in read_audio_regions(d_out) if r.track == "Multi44"]) == 3
    assert len([r for r in read_audio_regions(d_out) if r.track == "QuietAll"]) == 1
    assert any(
        r.command.command_type == "strip_silence" and r.command.target == "QuietAll" and r.command.params.get("kept_whole_fallback")
        for r in res
    )


def test_logic_atomic_commit_rollback_and_trim_mode_clip_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logicx.container import project_data
    from sessionpreplib.daw_processors.logic_signal_flow import inspect_logic_slot1_gain
    from sessionpreplib.daw_processors.logic_writer import commit_logicx_bundle_atomic

    # 1. Atomic commit rollback restores original bundle byte-for-byte on second os.replace failure
    orig = tmp_path / "Existing.logicx"
    orig.mkdir()
    (orig / "sentinel.txt").write_bytes(b"ORIGINAL_PROJECT_DATA")
    staged = tmp_path / ".Existing.logicx.stage"
    staged.mkdir()
    (staged / "sentinel.txt").write_bytes(b"NEW_BROKEN_DATA")

    real_replace = os.replace
    calls = {"n": 0}

    def _fail_second_replace(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("Simulated disk full during atomic swap")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(OSError, match="Simulated disk full"):
        commit_logicx_bundle_atomic(staged, orig, replace_existing=True)
    monkeypatch.setattr(os, "replace", real_replace)
    assert (orig / "sentinel.txt").read_bytes() == b"ORIGINAL_PROJECT_DATA"

    # Regular file at dest path is refused
    reg = tmp_path / "NotADir.logicx"
    reg.write_bytes(b"plain file")
    with pytest.raises(IsADirectoryError):
        commit_logicx_bundle_atomic(staged, reg, replace_existing=True)

    # 2. trim_and_fader auto-inserts Slot 1 Trim even if logic_insert_track_trim=False + surfaces float clip warning
    hot_wav = tmp_path / "HotFloat.wav"
    sf.write(
        hot_wav,
        (1.4 * np.sin(2 * np.pi * 120 * np.arange(48000) / 48000.0)).astype(np.float32),
        48000,
        subtype="FLOAT",
    )
    tc = _make_track_context(hot_wav, gain_db=-4.2, group="BAS")
    cfg = default_config()
    cfg["logic_gain_mode"] = "trim_and_fader"
    cfg["logic_insert_track_trim"] = False
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="AutoTrimClip")
    sess.transfer_manifest = [TransferEntry("e1", "HotFloat.wav", "HotFloat", group="BAS")]
    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:BAS"}
    dest = tmp_path / "AutoTrimClip.logicx"
    res = proc.transfer(sess, str(dest))
    assert res and all(r.success for r in res)
    assert any(r.command.command_type == "stage_audio_warning" and "clipped" in r.error.lower() for r in res)
    out_data = project_data(find_project(dest))
    oid = next(int(t["object_id"]) for t in read_tracks(out_data) if t["name"] == "HotFloat")
    slot1 = inspect_logic_slot1_gain(out_data, bound_channels(out_data)[oid], object_id=oid)
    assert slot1 is not None and slot1.gain_db == pytest.approx(-4.2, abs=0.05)


def test_logic_auto_samplerate_matching_and_existing_audio_guard(tmp_path: Path) -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.regions.audio_write import add_audio_region
    from logicxkit.logic.services.song.events import BAR_ONE
    from logicxkit.logic.services.stream.validate import validate_project, writing_formats
    from logicxkit.logicx.container import project_data
    from sessionpreplib.daw_processors.logic_audit import (
        VALID_LOGIC_SAMPLE_RATES,
        logic_project_samplerate,
        read_logic_metadata,
        read_logic_project_samplerate_from_data,
        resolve_target_logic_samplerate,
    )
    from sessionpreplib.daw_processors.logic_writer import set_logic_project_samplerate

    # 1. Binary gnoS sample-rate writer round-trips all 6 supported Logic Pro rates cleanly
    seed = resolve_blank_logic_seed()
    assert seed is not None
    seed_data = project_data(find_project(seed))
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        for sr in VALID_LOGIC_SAMPLE_RATES:
            patched = set_logic_project_samplerate(seed_data, sr)
            assert read_logic_project_samplerate_from_data(patched) == sr
            assert validate_project(patched) == []
    with pytest.raises(ValueError, match="Unsupported Logic Pro sample rate"):
        set_logic_project_samplerate(seed_data, 22050)

    # Tie-break prefers highest valid rate; existing audio locks to template SR
    assert resolve_target_logic_samplerate([44100, 96000], template_sr=48000, has_existing_audio=False) == 96000
    assert resolve_target_logic_samplerate([44100, 44100, 96000], template_sr=48000, has_existing_audio=False) == 44100
    assert resolve_target_logic_samplerate([44100, 44100], template_sr=48000, has_existing_audio=True) == 48000

    # 2. Blank Project transfer with 44.1 kHz tracks updates ProjectData & MetaData.plist to 44100 Hz (no resampling)
    w44 = tmp_path / "Kick44.wav"
    _write_test_wav(w44, 0.25 * np.sin(2 * np.pi * 80 * np.arange(44100) / 44100.0), sr=44100)
    tc44 = _make_track_context(w44, gain_db=2.0, group="KIK")
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc44], output_tracks=[tc44], config=cfg, project_name="Mix44")
    sess.transfer_manifest = [TransferEntry("e1", "Kick44.wav", "Kick44", group="KIK")]
    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:KIK"}
    dest44 = tmp_path / "Mix44.logicx"
    res44 = proc.transfer(sess, str(dest44))
    assert res44 and all(r.success for r in res44)
    assert any(r.command.command_type == "set_project_samplerate" and r.command.params["to_sr"] == 44100 for r in res44)
    out44_data = project_data(find_project(dest44))
    assert validate_project(out44_data) == []
    assert read_logic_project_samplerate_from_data(out44_data) == 44100
    assert read_logic_metadata(dest44).get("SampleRate") == 44100
    assert logic_project_samplerate(dest44, data=out44_data) == 44100
    staged_wav = dest44 / "Media" / "Audio Files" / "Kick44.wav"
    assert sf.info(staged_wav).samplerate == 44100
    assert staged_wav.read_bytes() == w44.read_bytes()

    # 3. Template containing a pre-existing 48 kHz audio region preserves 48 kHz and resamples incoming 44.1 kHz track
    tpl = _build_synthetic_two_stack_template(tmp_path / "HasAudioTpl.logicx")
    ref48 = tmp_path / "Ref48.wav"
    _write_test_wav(ref48, 0.2 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000.0), sr=48000)
    tpl_media = tpl / "Media" / "Audio Files"
    tpl_media.mkdir(parents=True, exist_ok=True)
    df = tpl / "Alternatives" / "000" / "ProjectData"
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        d_aud, _ = add_audio_region(df.read_bytes(), track="UNUSED Placeholder", start=BAR_ONE, wav=ref48, media_folder=tpl_media, rate=48000)
    df.write_bytes(d_aud)
    aud = audit_logic_template(str(tpl), track_sample_rates=(44100,))
    assert aud.has_existing_audio and aud.effective_target_samplerate == 48000
    assert any("pre-existing audio" in w and "44100 Hz" in w for w in aud.warnings)

    tp = LogicDawProcessor(instance_index=0, template_name="HasAudio", template_path=str(tpl))
    tp.configure(cfg)
    tp.fetch(sess)
    kik_id = next(f["id"] for f in sess.daw_state[tp.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[tp.id]["assignments"] = {"e1": kik_id}
    dest_locked = tmp_path / "Locked48.logicx"
    res_l = tp.transfer(sess, str(dest_locked))
    assert res_l and all(r.success for r in res_l)
    locked_data = project_data(find_project(dest_locked))
    assert read_logic_project_samplerate_from_data(locked_data) == 48000
    assert sf.info(dest_locked / "Media" / "Audio Files" / "Kick44.wav").samplerate == 48000


def test_logic_region_gain_binary_codec_uses_tenths_db_and_preserves_entry_flags(tmp_path: Path) -> None:
    """Logic Region Gain writes whole dB to +52 and tenths to +48 low5 (0.1 dB), preserving Reverse/Flex bits."""
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.regions.region_entry import _container, _entry
    from logicxkit.logic.services.regions.region_locate import located
    from logicxkit.logic.services.regions.region_params import REVERSE_BIT, RegionParams
    from logicxkit.logic.services.regions.region_params_write import set_params
    from logicxkit.logic.services.stream.stream import project_records
    from logicxkit.logic.services.stream.validate import validate_project
    from logicxkit.logicx.container import project_data
    from sessionpreplib.daw_processors.logic_writer import (
        decode_logic_region_gain_bytes,
        encode_logic_region_gain_bytes,
        patch_track_regions_gain_db,
        read_logic_audio_region_gains_db,
        set_logic_region_gain_db,
    )

    # 1. Exact known Logic Pro byte pairs (+52 whole dB i8, +48 low-5 signed tenths)
    known = [
        (0.0, 0x00, 0x00),
        (-0.4, 0x00, 0x1C),
        (-0.6, 0x00, 0x1A),
        (-1.7, 0xFF, 0x19),
        (-3.5, 0xFD, 0x1B),
        (-4.0, 0xFC, 0x00),
        (-6.0, 0xFA, 0x00),
        (3.5, 0x03, 0x05),
        (-30.0, 0xE2, 0x00),
        (30.0, 0x1E, 0x00),
    ]
    for db, exp_whole, exp_rem in known:
        whole_b, rem_bits = encode_logic_region_gain_bytes(db)
        assert (whole_b, rem_bits) == (exp_whole, exp_rem), f"{db} dB"
        assert decode_logic_region_gain_bytes(rem_bits, whole_b) == pytest.approx(db, abs=1e-9)

    # Full 601-step -30.0..+30.0 dB sweep + clamping + non-finite guard + high-bit preservation
    for tenths in range(-300, 301):
        db = round(tenths / 10.0, 1)
        wb, rb = encode_logic_region_gain_bytes(db)
        assert decode_logic_region_gain_bytes(0xA0 | rb, wb) == pytest.approx(db, abs=1e-9)
    assert encode_logic_region_gain_bytes(-45.0) == (0xE2, 0x00)
    assert encode_logic_region_gain_bytes(45.0) == (0x1E, 0x00)
    assert encode_logic_region_gain_bytes(float("nan")) == (0x00, 0x00)

    # 2. Live ProjectData write, byte-offset verification, Reverse bit preservation, and batch patch
    w = tmp_path / "Synth.wav"
    _write_test_wav(w, 0.2 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000.0), sr=48000)
    tc = _make_track_context(w, gain_db=-4.0, group="SYN")
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="RgBytes")
    sess.transfer_manifest = [TransferEntry("e1", "Synth.wav", "Synths_01", group="SYN")]
    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:SYN"}
    dest = tmp_path / "RgBytes.logicx"
    assert all(r.success for r in proc.transfer(sess, str(dest)))

    data = project_data(find_project(dest))
    # Set Reverse bit via logicxkit, then apply -6.3 dB via our codec -> Reverse bit must stay intact
    data = set_params(data, 1, RegionParams(gain=0, reverse=True))
    data = set_logic_region_gain_db(data, 1, -6.3)
    assert validate_project(data) == []
    recs = project_records(data)
    _song, payload = _container(recs, None)
    ent = _entry(payload, located(data, 1, None))
    assert ent[52] == (-6 & 0xFF)
    assert (ent[48] & 0x1F) == (-3 & 0x1F)
    assert bool(ent[48] & REVERSE_BIT) is True
    assert read_logic_audio_region_gains_db(data)[0][2] == pytest.approx(-6.3, abs=1e-9)

    data = patch_track_regions_gain_db(data, "Synths_01", -4.0)
    assert validate_project(data) == []
    assert read_logic_audio_region_gains_db(data)[0][2] == pytest.approx(-4.0, abs=1e-9)

    # 3. Empty blank project readback returns [] and multi-region object_id patching updates all subclips & resets to 0.0
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from sessionpreplib.daw_processors.logic_audit import resolve_blank_logic_seed

    blank_data = project_data(find_project(resolve_blank_logic_seed()))
    assert read_logic_audio_region_gains_db(blank_data) == []

    sr = 48000
    t = np.arange(sr * 4) / sr
    gated = np.zeros(sr * 4, dtype=np.float32)
    gated[int(0.2 * sr):int(0.6 * sr)] = 0.25 * np.sin(2 * np.pi * 80 * t[: int(0.4 * sr)])
    gated[int(2.6 * sr):int(3.2 * sr)] = 0.25 * np.sin(2 * np.pi * 80 * t[: int(0.6 * sr)])
    w_multi = tmp_path / "GatedKick.wav"
    _write_test_wav(w_multi, gated, sr=sr)
    tc_m = _make_track_context(w_multi, gain_db=-3.5, group="KIK")
    cfg_m = default_config()
    cfg_m["logic_strip_scope"] = "all_tracks"
    sess_m = SessionContext(tracks=[tc_m], output_tracks=[tc_m], config=cfg_m, project_name="MultiRg")
    sess_m.transfer_manifest = [TransferEntry("e1", "GatedKick.wav", "GatedKick", group="KIK")]
    proc_m = LogicDawProcessor(is_blank_project=True)
    proc_m.configure(cfg_m)
    proc_m.fetch(sess_m)
    sess_m.daw_state[proc_m.id]["assignments"] = {"e1": "blank_group:KIK"}
    dest_m = tmp_path / "MultiRg.logicx"
    assert all(r.success for r in proc_m.transfer(sess_m, str(dest_m)))
    dm = project_data(find_project(dest_m))
    oid_m = next(int(tr["object_id"]) for tr in read_tracks(dm) if tr["name"] == "GatedKick")
    assert len(read_logic_audio_region_gains_db(dm)) == 2

    dm = patch_track_regions_gain_db(dm, "unused_name", -1.7, object_id=oid_m)
    assert validate_project(dm) == []
    assert [g for _, _, g in read_logic_audio_region_gains_db(dm)] == [pytest.approx(-1.7), pytest.approx(-1.7)]
    dm = patch_track_regions_gain_db(dm, "unused_name", 0.0, object_id=oid_m)
    assert validate_project(dm) == []
    assert [g for _, _, g in read_logic_audio_region_gains_db(dm)] == [pytest.approx(0.0), pytest.approx(0.0)]
