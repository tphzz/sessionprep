"""End-to-end unit tests for ArdourDawProcessor (Blank Project & Mix Template workflows)."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf

from sessionpreplib.daw_processors.ardour import (
    BLANK_ARDOUR_INSTANCE_ID,
    ArdourDawProcessor,
)
from sessionpreplib.daw_processors.ardour_writer import (
    add_ardour_bus_and_group,
    finalize_ardour_xml_bytes,
)
from sessionpreplib.daw_processors.ardour_xml import (
    ArdourIdAllocator,
    build_blank_ardour_xml,
    db_to_linear_ardour,
    parse_ardour_file,
    parse_ardour_xml,
)
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    SessionContext,
    TrackContext,
    TransferEntry,
)


def _write_test_wav(path: Path, sr: int = 48000, channels: int = 2, amp: float = 0.25, dur_s: float = 1.0) -> None:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    data = np.column_stack([tone, tone]) if channels == 2 else tone
    sf.write(str(path), data, sr, subtype="PCM_24")


def _write_burst_wav(path: Path, sr: int = 48000) -> None:
    """Create a 2-second WAV with silence around a 0.4 s audio burst for Strip Silence testing."""
    n = sr * 2
    buf = np.zeros((n, 2), dtype=np.float32)
    t = np.arange(int(sr * 0.4), dtype=np.float32) / float(sr)
    burst = (0.3 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    start = int(sr * 0.8)
    buf[start : start + len(burst), 0] = burst
    buf[start : start + len(burst), 1] = burst
    sf.write(str(path), buf, sr, subtype="PCM_24")


def _make_session(
    tmp_path: Path,
    tracks_spec: list[tuple[str, str, int, float, float, str]],
    *,
    gain_staging_mode: str = GAIN_STAGING_PRESERVE_MIX,
    extra_config: dict | None = None,
) -> SessionContext:
    """Build a minimal analyzed SessionContext from ``(entry_id, fname, ch, gain_db, fader_db, group)``."""
    src_dir = tmp_path / "src"
    src_dir.mkdir(exist_ok=True)
    out_tracks: list[TrackContext] = []
    manifest: list[TransferEntry] = []
    for eid, fname, ch, gain_db, fader_db, grp in tracks_spec:
        fpath = src_dir / fname
        if not fpath.exists():
            _write_test_wav(fpath, sr=48000, channels=ch, amp=0.25)
        info = sf.info(str(fpath))
        tc = TrackContext(
            filename=fname,
            filepath=str(fpath),
            audio_data=None,
            samplerate=int(info.samplerate),
            channels=int(info.channels),
            total_samples=int(info.frames),
            bitdepth="24-bit",
            subtype=str(info.subtype),
            duration_sec=float(info.frames) / float(info.samplerate),
            group=grp,
            status="OK",
        )
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            processor_id="bimodal_normalize",
            classification="Sustained",
            gain_db=gain_db,
            method="RMS",
            data={"fader_offset": fader_db, "gain_db_individual": gain_db},
        )
        out_tracks.append(tc)
        manifest.append(TransferEntry(
            entry_id=eid,
            output_filename=fname,
            daw_track_name=Path(fname).stem,
            group=grp,
        ))
    cfg: dict = {
        "_source_dir": str(src_dir),
        "target_rms": -18.0,
        "target_peak": -6.0,
        "gui": {
            "groups": [
                {"name": "Kick", "color": "Red", "strip_silence": True},
                {"name": "Vocals", "color": "Green", "strip_silence": False},
            ],
            "colors": [
                {"name": "Red", "argb": "#ffd94444"},
                {"name": "Green", "argb": "#ff44aa66"},
            ],
        },
    }
    if extra_config:
        cfg.update(extra_config)
    return SessionContext(
        tracks=out_tracks,
        output_tracks=out_tracks,
        transfer_manifest=manifest,
        config=cfg,
        project_name="TestMix",
        gain_staging_mode=gain_staging_mode,
    )


def test_blank_ardour_project_transfer_region_gain_colors_and_single_interchange_dir(tmp_path: Path) -> None:
    session = _make_session(tmp_path, [
        ("e1", "Kick.wav", 2, -3.0, 3.0, "Kick"),
        ("e2", "LeadVox.wav", 1, 2.5, -2.5, "Vocals"),
    ])
    proc = ArdourDawProcessor(instance_id=BLANK_ARDOUR_INSTANCE_ID, is_blank_project=True)
    proc.configure(session.config)
    assert proc.check_connectivity()[0] is True

    proc.fetch(session)
    folders = session.daw_state[proc.id]["folders"]
    by_name = {f["name"]: f["id"] for f in folders}
    session.daw_state[proc.id]["assignments"] = {"e1": by_name["Kick"], "e2": by_name["Vocals"]}

    preview = proc.preview_signal_flow(session)
    assert preview is not None
    assert "Kick" in preview.nodes and "Vocals" in preview.nodes

    out_ardour = tmp_path / "out" / "TestMix" / "TestMix.ardour"
    progress_vals: list[int] = []
    res = proc.transfer(session, str(out_ardour), progress_cb=lambda cur, tot, _m: progress_vals.append(cur))
    assert res and all(r.success for r in res)
    assert progress_vals == sorted(progress_vals) and progress_vals[-1] == 1000
    assert out_ardour.is_file()

    # Verify strictly ONE subdirectory inside interchange/
    ic_children = [p for p in (out_ardour.parent / "interchange").iterdir() if p.is_dir()]
    assert len(ic_children) == 1
    af_dir = ic_children[0] / "audiofiles"
    assert (af_dir / "Kick.wav").is_file() and (af_dir / "LeadVox.wav").is_file()

    parsed = parse_ardour_file(out_ardour)
    assert parsed.info.sample_rate == 48000
    kick_trk = parsed.route_by_name("Kick (2)") or next(r for r in parsed.routes if r.is_audio_track and "Kick" in r.name)
    vox_trk = next(r for r in parsed.routes if r.is_audio_track and "LeadVox" in r.name)
    assert kick_trk.color_hex == "#d94444"
    assert vox_trk.color_hex == "#44aa66"
    assert "Kick" in kick_trk.output_targets
    assert "Vocals" in vox_trk.output_targets
    assert len(parsed.sources) == 3  # 2 channels stereo Kick + 1 channel mono LeadVox


def test_ardour_trim_mode_and_strip_silence_subclips(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir(exist_ok=True)
    _write_burst_wav(src_dir / "KickBurst.wav", sr=48000)
    session = _make_session(
        tmp_path,
        [("e1", "KickBurst.wav", 2, -4.0, 0.0, "Kick")],
        gain_staging_mode=GAIN_STAGING_UNITY,
        extra_config={
            "ardour_track_gain_method": "trim",
            "ardour_strip_scope": "all_tracks",
            "ardour_strip_threshold_db": -40.0,
            "ardour_strip_min_duration_ms": 200.0,
            "ardour_strip_micro_fade_ms": 10.0,
        },
    )
    proc = ArdourDawProcessor(instance_id=BLANK_ARDOUR_INSTANCE_ID, is_blank_project=True)
    proc.configure(session.config)
    proc.fetch(session)
    fid = session.daw_state[proc.id]["folders"][0]["id"]
    session.daw_state[proc.id]["assignments"] = {"e1": fid}

    out_ardour = tmp_path / "out_trim" / "TrimMix" / "TrimMix.ardour"
    res = proc.transfer(session, str(out_ardour))
    assert res and all(r.success for r in res)

    parsed = parse_ardour_file(out_ardour)
    trk = next(r for r in parsed.routes if r.is_audio_track)
    assert abs(trk.trim_db - (-4.0)) < 0.1
    # Region scale-amplitude should remain 1.0 in Input Trim mode, with custom FadeIn/FadeOut
    pls = parsed.root.find("Playlists")
    assert pls is not None
    pl = pls.find(f"Playlist[@id='{trk.audio_playlist_id}']")
    assert pl is not None
    regions = pl.findall("Region")
    assert len(regions) == 1
    assert abs(float(regions[0].get("scale-amplitude") or "0") - 1.0) < 1e-4
    assert regions[0].find("FadeIn/AutomationList/events") is not None
    assert regions[0].find("FadeOut/AutomationList/events") is not None


def test_mix_template_orphan_pruning_preserves_fx_and_stages_buses(tmp_path: Path) -> None:
    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("Tpl", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    alldrm_id, _ = add_ardour_bus_and_group(root, alloc, "ALLDRM", target_bus_name="Master")
    rgs = root.find("RouteGroups")
    assert rgs is not None
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") == alldrm_id:
            rgs.remove(rg)
    kik_id, _ = add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="ALLDRM")
    unused_id, _ = add_ardour_bus_and_group(root, alloc, "GTR", target_bus_name="Master")
    fx_id, _ = add_ardour_bus_and_group(root, alloc, "FXRV", target_bus_name="Master")
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") == fx_id:
            rgs.remove(rg)
    # Add intsend KIK -> FXRV and unused VCA on GTR
    routes = root.find("Routes")
    assert routes is not None
    kik_el = next(r for r in routes.findall("Route") if r.get("id") == kik_id)
    send_el = ET.SubElement(kik_el, "Processor", {"id": alloc.next_id(), "name": "FXRV", "active": "1", "type": "intsend", "target": fx_id})
    ET.SubElement(send_el, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": f"{db_to_linear_ardour(-10.0):.6g}"})
    vm = root.find("VCAManager")
    assert vm is not None
    vca_unused = ET.SubElement(vm, "VCA", {"name": "GTR-VCA", "number": "1"})
    ET.SubElement(vca_unused, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": "1"})
    ET.SubElement(vca_unused, "Slavable")
    gtr_el = next(r for r in routes.findall("Route") if r.get("id") == unused_id)
    ET.SubElement(gtr_el.find("Slavable"), "Master", {"number": "1"})  # type: ignore[arg-type]

    tpl_dir = tmp_path / "tpl"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "mix.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    session = _make_session(tmp_path, [("e1", "Kick.wav", 2, -2.0, 2.0, "Kick")])
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="Mix", template_path=str(tpl_file))
    proc.configure(session.config)
    proc.fetch(session)
    kik_folder = next(f for f in session.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    session.daw_state[proc.id]["assignments"] = {"e1": kik_folder["id"]}

    out_ardour = tmp_path / "out_tpl" / "OutMix" / "OutMix.ardour"
    res = proc.transfer(session, str(out_ardour))
    assert res and all(r.success for r in res)

    exported = parse_ardour_file(out_ardour)
    assert exported.route_by_name("KIK") is not None
    assert exported.route_by_name("ALLDRM") is not None
    assert exported.route_by_name("FXRV") is not None
    assert exported.route_by_name("GTR") is None
    assert not any(v.name == "GTR-VCA" for v in exported.vcas)
    # Exported session must get a fresh UUID and actively stage bus Input Trim / Fader
    assert exported.root.get("uuid") and exported.root.get("uuid") != tpl_sess.root.get("uuid")
    kik_bus = exported.route_by_name("KIK")
    assert kik_bus is not None and kik_bus.trim_active
    assert any(r.command.command_type == "set_slot_a_trim" and r.command.target == "KIK" and r.success for r in res)


def test_template_containment_and_batch_overwrite_guards(tmp_path: Path) -> None:
    tpl_dir = tmp_path / "tpl_guard"
    (tpl_dir / "plugins").mkdir(parents=True)
    (tpl_dir / "plugins" / "state.bin").write_bytes(b"state")
    tpl_file = tpl_dir / "mix.ardour"
    tpl_file.write_bytes(build_blank_ardour_xml("mix", 48000))

    session = _make_session(tmp_path, [("e1", "Kick.wav", 2, 0.0, 0.0, "Kick")])
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="Guard", template_path=str(tpl_file))
    proc.configure(session.config)
    proc.fetch(session)
    fid = session.daw_state[proc.id]["folders"][0]["id"]
    session.daw_state[proc.id]["assignments"] = {"e1": fid}

    # Saving on template file OR inside template subdirectories (plugins/, Sub/) must be rejected
    for bad_target in (
        tpl_dir / "mix.ardour",
        tpl_dir / "plugins" / "plugins.ardour",
        tpl_dir / "plugins" / "Sub" / "Sub.ardour",
    ):
        res_bad = proc.transfer(session, str(bad_target))
        assert res_bad and not res_bad[-1].success
    assert (tpl_dir / "plugins" / "state.bin").read_bytes() == b"state"

    # Saving over the source audio directory must also be rejected
    res_src = proc.transfer(session, str(tmp_path / "src" / "SrcMix.ardour"))
    assert res_src and not res_src[-1].success

    # Batch mode must not overwrite existing destination
    dest = tmp_path / "existing" / "TestMix" / "TestMix.ardour"
    dest.parent.mkdir(parents=True)
    session.config["_batch_transfer"] = True
    res_batch = proc.transfer(session, str(dest))
    assert res_batch and not res_batch[-1].success


def test_preview_vs_transfer_vca_parity_no_double_scaling_and_val_ctrl_sync(tmp_path: Path) -> None:
    """RouteGroup VCA avoids double-scaling when subgroup bus is slaved, matches preview on basic groups, and syncs val-ctrl."""
    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("VcaMix", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    alldrm_id, _ = add_ardour_bus_and_group(root, alloc, "ALLDRM", target_bus_name="Master")
    rgs = root.find("RouteGroups")
    assert rgs is not None
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") == alldrm_id:
            rgs.remove(rg)
    kik_id, kik_rg_id = add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="ALLDRM")
    # Basic RouteGroup (no subgroup bus) with VCA 2 = -6 dB
    basic_rg_id = alloc.next_id()
    ET.SubElement(rgs, "RouteGroup", {
        "id": basic_rg_id, "name": "VOX_GRP", "active": "1", "group-master-number": "2", "routes": "",
    })
    vm = root.find("VCAManager")
    assert vm is not None
    v1 = ET.SubElement(vm, "VCA", {"name": "KIK-VCA", "number": "1"})
    v1_ctrl_id = alloc.next_id()
    ET.SubElement(v1, "Controllable", {"name": "gaincontrol", "id": v1_ctrl_id, "value": f"{db_to_linear_ardour(-4.0):.8g}"})
    ET.SubElement(v1, "Controllable", {"name": "mute", "id": alloc.next_id(), "value": "0"})
    ET.SubElement(v1, "Slavable")
    v2 = ET.SubElement(vm, "VCA", {"name": "VOX-VCA", "number": "2"})
    ET.SubElement(v2, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": f"{db_to_linear_ardour(-6.0):.8g}"})
    ET.SubElement(v2, "Controllable", {"name": "mute", "id": alloc.next_id(), "value": "0"})
    ET.SubElement(v2, "Slavable")

    routes = root.find("Routes")
    assert routes is not None
    kik_el = next(r for r in routes.findall("Route") if r.get("id") == kik_id)
    ET.SubElement(kik_el.find("Slavable"), "Master", {"number": "1"})  # type: ignore[arg-type]
    # Add real Ardour <masters><master val-ctrl="..."/></masters> on KIK's amp gaincontrol
    kik_gc = kik_el.find("Processor[@type='amp']/Controllable[@name='gaincontrol']")
    assert kik_gc is not None
    ms = ET.SubElement(kik_gc, "masters")
    ET.SubElement(ms, "master", {"id": v1_ctrl_id, "val-ctrl": "1", "val-master": f"{db_to_linear_ardour(-4.0):.8g}"})
    for rg in rgs.findall("RouteGroup"):
        if rg.get("id") == kik_rg_id:
            rg.set("group-master-number", "1")
    alloc.vca_counter = 3

    tpl_dir = tmp_path / "tpl_vca"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "vca.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    session = _make_session(tmp_path, [
        ("e1", "Kick.wav", 2, 0.0, 0.0, "Kick"),
        ("e2", "LeadVox.wav", 2, 0.0, 0.0, "Vocals"),
    ])
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="VcaMix", template_path=str(tpl_file))
    proc.configure(session.config)
    proc.fetch(session)
    by_name = {f["name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {"e1": by_name["KIK"], "e2": by_name["VOX_GRP"]}

    preview = proc.preview_signal_flow(session)
    assert preview is not None
    out_ardour = tmp_path / "out_vca" / "VcaOut" / "VcaOut.ardour"
    res = proc.transfer(session, str(out_ardour))
    assert res and all(r.success for r in res)

    exported = parse_ardour_file(out_ardour)
    kick_trk = exported.route_by_name("Kick")
    vox_trk = exported.route_by_name("LeadVox")
    assert kick_trk is not None and kick_trk.vca_master_numbers == ()  # no double VCA scaling!
    assert vox_trk is not None and vox_trk.vca_master_numbers == (2,)
    # Preview and transfer Signal Flow must match on KIK, ALLDRM, and Master
    sf_tx = session.daw_state[proc.id]["signal_flow"]["nodes"]
    assert abs(preview.nodes["KIK"].pre_insert_peak_db - sf_tx["KIK"]["pre_insert_peak_db"]) < 0.05
    assert abs(preview.nodes["Master"].post_fader_peak_db - sf_tx["Master"]["post_fader_peak_db"]) < 0.05
    # Verify <masters><master val-ctrl="..."/> synced with KIK's patched gaincontrol value
    exp_kik = next(r for r in exported.root.findall("Routes/Route") if r.get("name") == "KIK")
    gc = exp_kik.find("Processor[@type='amp']/Controllable[@name='gaincontrol']")
    assert gc is not None
    m_el = gc.find("masters/master")
    assert m_el is not None and m_el.get("val-ctrl") == gc.get("value")


def test_colon_slash_sanitization_sidecar_copy_resampling_format_and_atomic_cleanup(tmp_path: Path) -> None:
    """Blank ':'/'/'/'click' names route cleanly, template sidecars/format update, SRC resamples, and cleanup handles files."""
    from sessionpreplib.daw_processors.ardour_writer import cleanup_dir_safe, commit_ardour_project_atomic

    # 1. Blank project with ':' / '/' / 'Click' group & track names + 44.1 kHz outlier resampling
    src_dir = tmp_path / "src"
    src_dir.mkdir(exist_ok=True)
    _write_test_wav(src_dir / "A_48k.wav", sr=48000, channels=2, amp=0.25)
    _write_test_wav(src_dir / "B_44k.wav", sr=44100, channels=2, amp=0.25)
    session = _make_session(
        tmp_path,
        [("e1", "A_48k.wav", 2, -2.0, 2.0, "FX: Vocals/Main"), ("e2", "B_44k.wav", 2, -1.0, 1.0, "Click")],
        extra_config={
            "gui": {
                "groups": [
                    {"name": "FX: Vocals/Main", "color": "Red"},
                    {"name": "Click", "color": "Green"},
                ],
                "colors": [{"name": "Red", "argb": "#ffd94444"}, {"name": "Green", "argb": "#ff44aa66"}],
            },
        },
    )
    session.transfer_manifest[0].daw_track_name = "Vox: Lead/1"
    proc = ArdourDawProcessor(instance_id=BLANK_ARDOUR_INSTANCE_ID, is_blank_project=True)
    proc.configure(session.config)
    proc.fetch(session)
    by_grp = {f["group_name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {"e1": by_grp["FX: Vocals/Main"], "e2": by_grp["Click"]}

    out_blank = tmp_path / "out_san" / "SanMix" / "SanMix.ardour"
    res = proc.transfer(session, str(out_blank))
    assert res and all(r.success for r in res)
    parsed = parse_ardour_file(out_blank)
    for r in parsed.routes:
        assert ":" not in r.name and "/" not in r.name
    # Both tracks must resolve valid output_targets to their sanitized buses (not dropped by JACK ':' parser)
    vox_trk = next(r for r in parsed.routes if r.is_audio_track and "Vox" in r.name)
    assert "FX - Vocals - Main" in vox_trk.output_targets
    assert parsed.route_by_name("Click (Bus)") is not None
    # Verify 44.1 kHz outlier was resampled to 48 kHz
    af_dir = next((out_blank.parent / "interchange").iterdir()) / "audiofiles"
    assert sf.info(str(af_dir / "B_44k.wav")).samplerate == 48000

    # 2. Empty 16-bit template adapts native-file-data-format to 24-bit and copies plugins/ sidecars
    tpl_dir = tmp_path / "tpl_16"
    (tpl_dir / "plugins" / "100").mkdir(parents=True)
    (tpl_dir / "plugins" / "100" / "state.ttl").write_text("@prefix lv2: <> .", encoding="utf-8")
    tpl_file = tpl_dir / "t16.ardour"
    tpl_file.write_bytes(build_blank_ardour_xml("t16", 48000, bit_depth=16, is_float=False))
    sess2 = _make_session(tmp_path, [("e1", "A_48k.wav", 2, 0.0, 0.0, "Kick")])
    p2 = ArdourDawProcessor(instance_id="ardour_0", template_name="T16", template_path=str(tpl_file))
    p2.configure(sess2.config)
    p2.fetch(sess2)
    sess2.daw_state[p2.id]["assignments"] = {"e1": sess2.daw_state[p2.id]["folders"][0]["id"]}
    out_t16 = tmp_path / "out_t16" / "T16Out" / "T16Out.ardour"
    res2 = p2.transfer(sess2, str(out_t16))
    assert res2 and all(r.success for r in res2)
    exp2 = parse_ardour_file(out_t16)
    assert exp2.info.bit_depth == 24 and not exp2.info.is_float
    assert (out_t16.parent / "plugins" / "100" / "state.ttl").is_file()

    # 3. cleanup_dir_safe handles regular files & commit_ardour_project_atomic rejects file target
    reg_file = tmp_path / "regular.txt"
    reg_file.write_text("hi", encoding="utf-8")
    cleanup_dir_safe(reg_file)
    assert not reg_file.exists()
    staged_tmp = tmp_path / "staged_ok"
    staged_tmp.mkdir()
    bad_file_dest = tmp_path / "blocker_file"
    bad_file_dest.write_text("do not overwrite", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="non-directory"):
        commit_ardour_project_atomic(staged_tmp, bad_file_dest)


def test_auto_route_off_preserves_assigned_bus_and_skip_empty_policy_and_bad_wav_rejection(tmp_path: Path) -> None:
    """auto_route_folders=False keeps assigned bus, skip_empty omits regions, and >2ch/0-frame/NaN WAVs fail cleanly."""
    import pytest
    from sessionpreplib.daw_processors.ardour_writer import stage_ardour_wav

    # 1. >2 ch, 0-frame, and NaN float WAV rejection in stage_ardour_wav
    bad_dir = tmp_path / "bad_wavs"
    bad_dir.mkdir()
    af_out = tmp_path / "af_out"
    af_out.mkdir()
    w4 = bad_dir / "quad.wav"
    sf.write(str(w4), np.zeros((1000, 4), dtype=np.float32), 48000, subtype="PCM_24")
    with pytest.raises(ValueError, match="mono or stereo"):
        stage_ardour_wav(w4, af_out, target_sr=48000, target_bit_depth=24, target_is_float=False, used_names_lc=set(), staged_by_src={})
    w0 = bad_dir / "empty.wav"
    sf.write(str(w0), np.zeros((0, 2), dtype=np.float32), 48000, subtype="PCM_24")
    with pytest.raises(ValueError, match="0 frames"):
        stage_ardour_wav(w0, af_out, target_sr=48000, target_bit_depth=24, target_is_float=False, used_names_lc=set(), staged_by_src={})
    wnan = bad_dir / "nan.wav"
    nan_buf = np.zeros((1000, 2), dtype=np.float32)
    nan_buf[10, 0] = np.nan
    sf.write(str(wnan), nan_buf, 48000, subtype="FLOAT")
    with pytest.raises(ValueError, match="(?i)non-finite"):
        stage_ardour_wav(wnan, af_out, target_sr=48000, target_bit_depth=32, target_is_float=True, used_names_lc=set(), staged_by_src={})

    # 2. auto_route_folders=False keeps assigned subgroup bus + all_silent_policy='skip_empty' omits regions
    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("AutoOff", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="Master")
    add_ardour_bus_and_group(root, alloc, "UNUSED", target_bus_name="Master")
    tpl_dir = tmp_path / "tpl_off"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "off.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    src_dir = tmp_path / "src"
    src_dir.mkdir(exist_ok=True)
    sf.write(str(src_dir / "Quiet.wav"), np.zeros((48000, 2), dtype=np.float32), 48000, subtype="PCM_24")
    sess = _make_session(
        tmp_path,
        [("e1", "Quiet.wav", 2, 0.0, 0.0, "Kick")],
        extra_config={
            "ardour_auto_route_folders": False,
            "ardour_remove_empty_folders": True,
            "ardour_strip_scope": "all_tracks",
            "ardour_strip_threshold_db": -40.0,
            "ardour_strip_all_silent_policy": "skip_empty",
        },
    )
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="Off", template_path=str(tpl_file))
    proc.configure(sess.config)
    proc.fetch(sess)
    kik_f = next(f for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"e1": kik_f["id"]}

    out_off = tmp_path / "out_off" / "OffOut" / "OffOut.ardour"
    res = proc.transfer(sess, str(out_off))
    assert res and all(r.success for r in res)
    exp = parse_ardour_file(out_off)
    assert exp.route_by_name("KIK") is not None and exp.route_by_name("UNUSED") is None
    qtrk = exp.route_by_name("Quiet")
    assert qtrk is not None and "Master" in qtrk.output_targets
    assert exp.playlist_region_counts.get(qtrk.audio_playlist_id, 0) == 0
