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


def test_mix_template_orders_tracks_after_folder_bus_moves_master_last_and_prunes_sidechain_conns(
    tmp_path: Path,
) -> None:
    """Inserted tracks sit directly after their folder bus, Master sits last, orders compact, and pruned SC conns vanish."""
    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("OrderTpl", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    rgs = root.find("RouteGroups")
    routes = root.find("Routes")
    vm = root.find("VCAManager")
    assert rgs is not None and routes is not None and vm is not None

    def _add_plain_bus(name: str, target: str) -> str:
        bid, _ = add_ardour_bus_and_group(root, alloc, name, target_bus_name=target)
        for rg in list(rgs.findall("RouteGroup")):
            if rg.get("subgroup-bus") == bid:
                rgs.remove(rg)
        return bid

    kik_id, _ = add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="Master")
    eb_id, _ = add_ardour_bus_and_group(root, alloc, "EB", target_bus_name="Master")
    vox_id, _ = add_ardour_bus_and_group(root, alloc, "VOX", target_bus_name="Master")
    fxrv_id, fxrv_rg = add_ardour_bus_and_group(root, alloc, "FXRV", target_bus_name="Master")
    rv_cls_id = _add_plain_bus("RV-CLS", "FXRV")
    cvox_id = _add_plain_bus("cVOX", "Master")
    cvoxdbl_id = _add_plain_bus("cVOXDBL", "Master")
    mix3_id = _add_plain_bus("MIX 3", "Master")
    del eb_id, vox_id, fxrv_id, cvox_id, mix3_id

    # Mark RV-CLS as member of FXRV RouteGroup and send KIK -> RV-CLS so FXRV/RV-CLS stay live
    for rg in rgs.findall("RouteGroup"):
        if rg.get("id") == fxrv_rg:
            rg.set("routes", f"{rv_cls_id} ")
    kik_el = next(r for r in routes.findall("Route") if r.get("id") == kik_id)
    send_el = ET.SubElement(kik_el, "Processor", {"id": alloc.next_id(), "name": "RV-CLS", "active": "1", "type": "intsend", "target": rv_cls_id})
    ET.SubElement(send_el, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": "0.5"})
    # Rewire VOX -> cVOX so cVOX stays live while cVOXDBL is pruned
    vox_el = next(r for r in routes.findall("Route") if r.get("name") == "VOX")
    for p in vox_el.findall("IO[@direction='Output']/Port"):
        for c in list(p.findall("Connection")):
            p.remove(c)
        ch = (p.get("name") or "1").rsplit(" ", 1)[-1]
        ET.SubElement(p, "Connection", {"other": f"cVOX/audio_in {ch}"})
    # Attach nested VST3 sidechain on RV-CLS fed by both cVOX (live) and cVOXDBL (pruned)
    rv_el = next(r for r in routes.findall("Route") if r.get("id") == rv_cls_id)
    vst_el = ET.SubElement(rv_el, "Processor", {"id": alloc.next_id(), "name": "Pro-Q 4", "active": "0", "type": "vst3"})
    sc_el = ET.SubElement(vst_el, "Processor", {"id": alloc.next_id(), "name": "SC RV-CLS/Pro-Q 4", "active": "1", "type": "sidechain"})
    sc_io = ET.SubElement(sc_el, "IO", {"name": "SC RV-CLS/Pro-Q 4", "id": alloc.next_id(), "direction": "Input"})
    sc_p1 = ET.SubElement(sc_io, "Port", {"name": "SC RV-CLS/Pro-Q 4/audio_in 1", "type": "audio", "direction": "Input"})
    ET.SubElement(sc_p1, "Connection", {"other": "cVOX/audio_out 1"})
    ET.SubElement(sc_p1, "Connection", {"other": "cVOXDBL/audio_out 1"})
    # Keep a live VCA on KIK group so we verify VCAs sort strictly after Master
    for rg in rgs.findall("RouteGroup"):
        if rg.get("subgroup-bus") == kik_id:
            rg.set("group-master-number", "1")
    v1 = ET.SubElement(vm, "VCA", {"name": "KIK-VCA", "number": "1"})
    ET.SubElement(v1, "PresentationInfo", {"order": "50", "flags": "VCA,OrderSet", "color": "0"})
    ET.SubElement(v1, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": "1"})
    ET.SubElement(v1, "Slavable")
    alloc.vca_counter = 2
    del cvoxdbl_id

    tpl_dir = tmp_path / "tpl_ord"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "order.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    # Deliberately assign tracks in scrambled order across EB, KIK, VOX, KIK
    session = _make_session(tmp_path, [
        ("e1", "Bass_01.wav", 2, 0.0, 0.0, "Bass"),
        ("e2", "Kick_01.wav", 2, 0.0, 0.0, "Kick"),
        ("e3", "LeadVox_01.wav", 1, 0.0, 0.0, "Vocals"),
        ("e4", "KickSub_01.wav", 2, 0.0, 0.0, "Kick"),
    ])
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="Ord", template_path=str(tpl_file))
    proc.configure(session.config)
    proc.fetch(session)
    by_name = {f["name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {
        "e1": by_name["EB"],
        "e2": by_name["KIK"],
        "e3": by_name["VOX"],
        "e4": by_name["KIK"],
    }

    out_ardour = tmp_path / "out_ord" / "OrdOut" / "OrdOut.ardour"
    res = proc.transfer(session, str(out_ardour))
    assert res and all(r.success for r in res)

    exp = parse_ardour_file(out_ardour)
    ordered_routes = [(r.order, r.name) for r in sorted(exp.routes, key=lambda r: r.order)]
    expected_names = ["KIK", "Kick_01", "KickSub_01", "EB", "Bass_01", "VOX", "LeadVox_01", "FXRV", "RV-CLS", "cVOX", "Master"]
    assert ordered_routes == list(enumerate(expected_names))
    # XML <Route> child order matches PresentationInfo@order
    xml_names = [el.get("name") for el in exp.root.findall("Routes/Route")]
    assert xml_names == expected_names
    # Surviving VCA sits strictly after Master with contiguous order
    vca_pi = exp.root.find("VCAManager/VCA[@name='KIK-VCA']/PresentationInfo")
    assert vca_pi is not None and vca_pi.get("order") == str(len(expected_names))
    # Nested sidechain pruned cVOXDBL while preserving cVOX
    rv_out = next(el for el in exp.root.findall("Routes/Route") if el.get("name") == "RV-CLS")
    sc_conns = [c.get("other") for c in rv_out.findall(".//Processor[@type='sidechain']//Connection")]
    assert sc_conns == ["cVOX/audio_out 1"]


def test_blank_ardour_project_groups_tracks_after_folder_bus_and_places_master_last(tmp_path: Path) -> None:
    """Blank Ardour project creates buses in SessionPrep group order, groups member tracks under each bus, and puts Master last."""
    session = _make_session(
        tmp_path,
        [
            ("e1", "Bass_01.wav", 2, 0.0, 0.0, "Bass"),
            ("e2", "Kick_01.wav", 2, 0.0, 0.0, "Kick"),
            ("e3", "SubBass_01.wav", 2, 0.0, 0.0, "Bass"),
            ("e4", "Vox_01.wav", 1, 0.0, 0.0, "Vocals"),
        ],
        extra_config={
            "gui": {
                "groups": [
                    {"name": "Kick", "color": "Red"},
                    {"name": "Vocals", "color": "Green"},
                    {"name": "Bass", "color": "Blue"},
                ],
                "colors": [
                    {"name": "Red", "argb": "#ffd94444"},
                    {"name": "Green", "argb": "#ff44aa66"},
                    {"name": "Blue", "argb": "#ff4466dd"},
                ],
            }
        },
    )
    proc = ArdourDawProcessor(instance_id=BLANK_ARDOUR_INSTANCE_ID, is_blank_project=True)
    proc.configure(session.config)
    proc.fetch(session)
    by_name = {f["name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {
        "e1": by_name["Bass"],
        "e2": by_name["Kick"],
        "e3": by_name["Bass"],
        "e4": by_name["Vocals"],
    }

    out_ardour = tmp_path / "out_blank_ord" / "BlankOrd" / "BlankOrd.ardour"
    res = proc.transfer(session, str(out_ardour))
    assert res and all(r.success for r in res)

    exp = parse_ardour_file(out_ardour)
    ordered = [(r.order, r.name) for r in sorted(exp.routes, key=lambda r: r.order)]
    assert ordered == list(enumerate(["Kick", "Kick_01", "Vocals", "Vox_01", "Bass", "Bass_01", "SubBass_01", "Master"]))


def test_normalize_ardour_strip_order_edge_cases_and_bidirectional_sidechain_pruning() -> None:
    """Order compaction handles contiguous members, special routes, missing PI, unanchored clustering, master_at_end, and reverse SC pruning."""
    from sessionpreplib.daw_processors.ardour_writer import (
        normalize_ardour_strip_order,
        prune_ardour_template_orphans,
    )

    root = parse_ardour_xml(build_blank_ardour_xml("EdgeOrd", 48000)).root
    alloc = ArdourIdAllocator(root)
    routes = root.find("Routes")
    rgs = root.find("RouteGroups")
    assert routes is not None and rgs is not None

    fxrv_id, fxrv_rg = add_ardour_bus_and_group(root, alloc, "FXRV", target_bus_name="Master")
    rv_cls_id, _ = add_ardour_bus_and_group(root, alloc, "RV-CLS", target_bus_name="FXRV")
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") == rv_cls_id:
            rgs.remove(rg)
        elif rg.get("id") == fxrv_rg:
            rg.set("routes", f"{rv_cls_id} ")

    # Special MonitorOut route with UINT32_MAX order must remain untouched
    mon_el = ET.SubElement(routes, "Route", {"id": alloc.next_id(), "name": "Monitor"})
    ET.SubElement(mon_el, "PresentationInfo", {"order": "4294967295", "flags": "MonitorOut,OrderSet", "color": "0"})
    # AudioTrack missing PresentationInfo + duplicate orders + unanchored group clustering
    t_fx = ET.SubElement(routes, "Route", {"id": "9001", "name": "NewFX", "audio-playlist": "p1", "route-group": "FXRV"})
    t_u1 = ET.SubElement(routes, "Route", {"id": "9002", "name": "U_A1", "audio-playlist": "p2", "route-group": "EmptyGrp"})
    ET.SubElement(t_u1, "PresentationInfo", {"order": "5", "flags": "AudioTrack,OrderSet", "color": "0"})
    t_ung = ET.SubElement(routes, "Route", {"id": "9003", "name": "TopSolo", "audio-playlist": "p3"})
    ET.SubElement(t_ung, "PresentationInfo", {"order": "5", "flags": "AudioTrack,OrderSet", "color": "0"})
    t_u2 = ET.SubElement(routes, "Route", {"id": "9004", "name": "U_A2", "audio-playlist": "p4", "route-group": "EmptyGrp"})
    ET.SubElement(t_u2, "PresentationInfo", {"order": "5", "flags": "AudioTrack,OrderSet", "color": "0"})
    del t_fx

    anchors = {"9001": fxrv_id, "9002": "", "9003": "", "9004": "missing_pruned_id"}
    normalize_ardour_strip_order(root, inserted_anchor_by_route_id=anchors, master_at_end=True)
    names_end = [r.get("name") for r in routes.findall("Route") if r.get("name") != "Monitor"]
    assert names_end == ["FXRV", "RV-CLS", "NewFX", "U_A1", "U_A2", "TopSolo", "Master"]
    assert mon_el.find("PresentationInfo").get("order") == "4294967295"  # type: ignore[union-attr]
    new_fx_pi = next(r for r in routes.findall("Route") if r.get("id") == "9001").find("PresentationInfo")
    assert new_fx_pi is not None and "AudioTrack" in (new_fx_pi.get("flags") or "")
    # Idempotence & master_at_end=False
    snap_first = [(r.get("name"), r.find("PresentationInfo").get("order")) for r in routes.findall("Route")]  # type: ignore[union-attr]
    normalize_ardour_strip_order(root, master_at_end=True)
    snap_second = [(r.get("name"), r.find("PresentationInfo").get("order")) for r in routes.findall("Route")]  # type: ignore[union-attr]
    assert snap_second == snap_first
    normalize_ardour_strip_order(root, master_at_end=False)
    assert [r.get("name") for r in routes.findall("Route") if r.get("name") != "Monitor"][0] == "Master"

    # Bidirectional sidechain pruning: pruning a sidechain-hosting bus removes reverse connections on surviving feeder
    root2 = parse_ardour_xml(build_blank_ardour_xml("RevSC", 48000)).root
    alloc2 = ArdourIdAllocator(root2)
    ckik_id, _ = add_ardour_bus_and_group(root2, alloc2, "cKIK", target_bus_name="Master")
    eb_id, _ = add_ardour_bus_and_group(root2, alloc2, "EB", target_bus_name="Master")
    routes2 = root2.find("Routes")
    assert routes2 is not None
    ckik_el = next(r for r in routes2.findall("Route") if r.get("id") == ckik_id)
    eb_el = next(r for r in routes2.findall("Route") if r.get("id") == eb_id)
    sc_vst = ET.SubElement(eb_el, "Processor", {"id": alloc2.next_id(), "name": "Pro-Q 4", "active": "0", "type": "vst3"})
    sc_p = ET.SubElement(sc_vst, "Processor", {"id": alloc2.next_id(), "name": "SC EB/Pro-Q 4 1", "active": "1", "type": "sidechain"})
    sc_io = ET.SubElement(sc_p, "IO", {"name": "SC EB/Pro-Q 4 1", "id": alloc2.next_id(), "direction": "Input"})
    sc_port = ET.SubElement(sc_io, "Port", {"name": "SC EB/Pro-Q 4 1/audio_in 1", "type": "audio", "direction": "Input"})
    ET.SubElement(sc_port, "Connection", {"other": "cKIK/audio_out 1"})
    ckik_out_p1 = ckik_el.find("IO[@direction='Output']/Port")
    assert ckik_out_p1 is not None
    ET.SubElement(ckik_out_p1, "Connection", {"other": "SC EB/Pro-Q 4 1/audio_in 1"})

    prune_ardour_template_orphans(root2, preserve_bus_ids={ckik_id})
    ckik_conns = [c.get("other") for c in ckik_el.findall(".//Connection")]
    assert not any("SC EB/" in (c or "") for c in ckik_conns)


def test_basic_routegroup_reordered_members_pruned_member_and_auto_route_off_ordering(tmp_path: Path) -> None:
    """Basic RouteGroup resolves anchor by visual order after pruning, and auto_route_folders=False preserves folder adjacency."""
    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("BasicRG", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    routes = root.find("Routes")
    rgs = root.find("RouteGroups")
    assert routes is not None and rgs is not None

    # Create two existing AudioTracks (Vox_A at order 1, Vox_B at order 2), an unused bus, and an Other bus + KIK folder
    def _mk_existing_track(name: str, order: int) -> str:
        rid, pl = alloc.next_id(), alloc.next_id()
        r_el = ET.SubElement(routes, "Route", {"id": rid, "name": name, "audio-playlist": pl, "route-group": "VOX_GRP"})
        ET.SubElement(r_el, "PresentationInfo", {"order": str(order), "flags": "AudioTrack,OrderSet", "color": "0"})
        io_out = ET.SubElement(r_el, "IO", {"name": name, "id": alloc.next_id(), "direction": "Output", "default-type": "audio"})
        p1 = ET.SubElement(io_out, "Port", {"name": f"{name}/audio_out 1", "type": "audio", "direction": "Output"})
        ET.SubElement(p1, "Connection", {"other": "Master/audio_in 1"})
        ET.SubElement(r_el, "Slavable")
        return rid

    vox_a_id = _mk_existing_track("Vox_A", 1)
    vox_b_id = _mk_existing_track("Vox_B", 2)
    pruned_bus_id, _ = add_ardour_bus_and_group(root, alloc, "DeadBus", target_bus_name="Master")
    kik_id, _ = add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="Master")
    other_id, _ = add_ardour_bus_and_group(root, alloc, "OTHER", target_bus_name="Master")
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") in (pruned_bus_id, other_id):
            rgs.remove(rg)
    del kik_id
    # Basic RouteGroup lists Vox_B before Vox_A and ends with a bus that will be pruned
    ET.SubElement(rgs, "RouteGroup", {
        "id": alloc.next_id(), "name": "VOX_GRP", "active": "1",
        "routes": f"{vox_b_id} {vox_a_id} {pruned_bus_id} ",
    })

    tpl_dir = tmp_path / "tpl_basic_rg"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "basic.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    session = _make_session(
        tmp_path,
        [("e1", "NewVox.wav", 1, 0.0, 0.0, "Vocals"), ("e2", "KickHit.wav", 2, 0.0, 0.0, "Kick")],
        extra_config={"ardour_auto_route_folders": False, "ardour_remove_empty_folders": True},
    )
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="BasicRG", template_path=str(tpl_file))
    proc.configure(session.config)
    proc.fetch(session)
    by_name = {f["name"]: f["id"] for f in session.daw_state[proc.id]["folders"]}
    session.daw_state[proc.id]["assignments"] = {"e1": by_name["VOX_GRP"], "e2": by_name["KIK"]}

    out_ardour = tmp_path / "out_basic_rg" / "BasicOut" / "BasicOut.ardour"
    res = proc.transfer(session, str(out_ardour))
    assert res and all(r.success for r in res)

    exp = parse_ardour_file(out_ardour)
    ordered_names = [r.name for r in sorted(exp.routes, key=lambda r: r.order)]
    assert ordered_names == ["Vox_A", "Vox_B", "NewVox", "KIK", "KickHit", "Master"]
    assert "Master" in (exp.route_by_name("KickHit").output_targets)  # type: ignore[union-attr]


def test_ardour_link_template_vcas_toggle_clears_unslaved_group_master_and_matches_preview(tmp_path: Path) -> None:
    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("ArVcaToggle", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    kik_id, kik_rg = add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="Master")
    fx_id, _ = add_ardour_bus_and_group(root, alloc, "REV-1", target_bus_name="Master")
    rgs = root.find("RouteGroups")
    routes = root.find("Routes")
    assert rgs is not None and routes is not None
    # Make REV-1 an FX bus fed via send from KIK, and slave REV-1 to FX-VCA (#3)
    kik_el = next(r for r in routes.findall("Route") if r.get("id") == kik_id)
    fx_el = next(r for r in routes.findall("Route") if r.get("id") == fx_id)
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("id") == kik_rg:
            rg.set("group-master-number", "1")
        elif rg.get("subgroup-bus") == fx_id:
            rgs.remove(rg)
    ET.SubElement(kik_el, "Processor", {"id": alloc.next_id(), "name": "REV-1", "active": "1", "type": "intsend", "target": fx_id})
    fx_slav = fx_el.find("Slavable")
    if fx_slav is None:
        fx_slav = ET.SubElement(fx_el, "Slavable")
    ET.SubElement(fx_slav, "Master", {"number": "3"})
    vm = root.find("VCAManager")
    if vm is None:
        vm = ET.SubElement(root, "VCAManager")
    for num, nm, g_db, parent_n in ((1, "KIK-VCA", -3.0, 2), (2, "DRM-VCA", -2.0, 0), (3, "FX-VCA", 0.0, 0)):
        vel = ET.SubElement(vm, "VCA", {"id": alloc.next_id(), "name": nm, "number": str(num)})
        ET.SubElement(vel, "PresentationInfo", {"order": str(10 + num), "flags": "VCA,OrderSet", "color": "0"})
        ET.SubElement(vel, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": f"{db_to_linear_ardour(g_db):.12g}"})
        ET.SubElement(vel, "Controllable", {"name": "mute", "id": alloc.next_id(), "value": "0"})
        slav = ET.SubElement(vel, "Slavable")
        if parent_n:
            ET.SubElement(slav, "Master", {"number": str(parent_n)})
    tpl_dir = tmp_path / "tpl_ar_vca"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "ar_vca.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    def _run(link_vcas: bool, prune: bool, tag: str) -> tuple[object, object]:
        tag_dir = tmp_path / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        sess = _make_session(
            tag_dir,
            [("e1", "Kick.wav", 2, 0.0, 0.0, "Kick")],
            extra_config={"ardour_link_template_vcas": link_vcas, "ardour_remove_empty_folders": prune},
        )
        proc = ArdourDawProcessor(instance_id="ardour_0", template_name="ArVca", template_path=str(tpl_file))
        proc.configure(sess.config)
        proc.fetch(sess)
        fids = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
        sess.daw_state[proc.id]["assignments"] = {"e1": fids["KIK"]}
        prev = proc.preview_signal_flow(sess)
        out = tmp_path / f"{tag}_out" / f"{tag}.ardour"
        res = proc.transfer(sess, str(out))
        assert res and all(r.success for r in res)
        return parse_ardour_file(out), prev

    exp_on, prev_on = _run(True, True, "ArVcaOn")
    assert exp_on.route_by_name("Kick").vca_master_numbers == (1,)  # type: ignore[union-attr]
    assert prev_on.nodes["Kick"].vca_offset_db == -5.0  # type: ignore[union-attr]
    assert sorted(v.name for v in exp_on.vcas) == ["DRM-VCA", "FX-VCA", "KIK-VCA"]  # type: ignore[union-attr]

    exp_off_p, prev_off = _run(False, True, "ArVcaOffPrune")
    assert exp_off_p.route_by_name("Kick").vca_master_numbers == ()  # type: ignore[union-attr]
    assert prev_off.nodes["Kick"].vca_offset_db == 0.0  # type: ignore[union-attr]
    assert next(rg for rg in exp_off_p.route_groups if rg.name == "KIK").group_master_number == 0  # type: ignore[union-attr]
    assert [v.name for v in exp_off_p.vcas] == ["FX-VCA"]  # type: ignore[union-attr]

    exp_off_k, _ = _run(False, False, "ArVcaOffKeep")
    assert exp_off_k.route_by_name("Kick").vca_master_numbers == ()  # type: ignore[union-attr]
    assert next(rg for rg in exp_off_k.route_groups if rg.name == "KIK").group_master_number == 0  # type: ignore[union-attr]
    assert sorted(v.name for v in exp_off_k.vcas) == ["DRM-VCA", "FX-VCA", "KIK-VCA"]  # type: ignore[union-attr]


def test_ardour_vca_off_detaches_unpopulated_surviving_groups_preserves_preslaved_and_blank_mode(tmp_path: Path) -> None:
    """Disabling ardour_link_template_vcas with cleanup matches preview across unpopulated surviving RouteGroups, preserves pre-slaved groups, and succeeds in Blank mode."""
    from sessionpreplib.daw_processors.daw_topology_extractors import extract_ardour_template_snapshot
    from sessionpreplib.daw_processors.template_topology import evaluate_template_topology

    tpl_sess = parse_ardour_xml(build_blank_ardour_xml("ArParityOff", 48000))
    root = tpl_sess.root
    alloc = ArdourIdAllocator(root)
    cmus_id, cmus_rg = add_ardour_bus_and_group(root, alloc, "cMUS", target_bus_name="Master")
    gtr_id, gtr_rg = add_ardour_bus_and_group(root, alloc, "GTR", target_bus_name="cMUS")
    pre_id, pre_rg = add_ardour_bus_and_group(root, alloc, "PRE", target_bus_name="Master")
    rgs = root.find("RouteGroups")
    routes = root.find("Routes")
    assert rgs is not None and routes is not None
    # Slave cMUS bus to MUS-VCA (#2); assign unslaved CMUS-VCA (#4) to cMUS RouteGroup and GTR-VCA (#3 -> #2) to GTR RouteGroup
    cmus_el = next(r for r in routes.findall("Route") if r.get("id") == cmus_id)
    cmus_slav = cmus_el.find("Slavable")
    if cmus_slav is None:
        cmus_slav = ET.SubElement(cmus_el, "Slavable")
    ET.SubElement(cmus_slav, "Master", {"number": "2"})
    # Pre-existing slaved track inside PRE RouteGroup on PRE-VCA (#5)
    pre_trk_id = alloc.next_id()
    pre_trk = ET.SubElement(routes, "Route", {"id": pre_trk_id, "name": "PreAudio", "default-type": "audio"})
    ET.SubElement(pre_trk, "PresentationInfo", {"order": "5", "flags": "AudioTrack,OrderSet", "color": "0"})
    pre_slav = ET.SubElement(pre_trk, "Slavable")
    ET.SubElement(pre_slav, "Master", {"number": "5"})
    for rg in rgs.findall("RouteGroup"):
        if rg.get("id") == gtr_rg:
            rg.set("group-master-number", "3")
        elif rg.get("id") == cmus_rg:
            rg.set("group-master-number", "4")
        elif rg.get("id") == pre_rg:
            rg.set("group-master-number", "5")
            rg.set("routes", pre_trk_id)
    vm = root.find("VCAManager")
    if vm is None:
        vm = ET.SubElement(root, "VCAManager")
    for num, nm, parent_n in ((2, "MUS-VCA", 0), (3, "GTR-VCA", 2), (4, "CMUS-VCA", 0), (5, "PRE-VCA", 0)):
        vel = ET.SubElement(vm, "VCA", {"id": alloc.next_id(), "name": nm, "number": str(num)})
        ET.SubElement(vel, "PresentationInfo", {"order": str(20 + num), "flags": "VCA,OrderSet", "color": "0"})
        ET.SubElement(vel, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": "1"})
        ET.SubElement(vel, "Controllable", {"name": "mute", "id": alloc.next_id(), "value": "0"})
        slav = ET.SubElement(vel, "Slavable")
        if parent_n:
            ET.SubElement(slav, "Master", {"number": str(parent_n)})
    tpl_dir = tmp_path / "tpl_ar_parity"
    tpl_dir.mkdir()
    tpl_file = tpl_dir / "ar_parity.ardour"
    tpl_file.write_bytes(finalize_ardour_xml_bytes(root, alloc))

    snap = extract_ardour_template_snapshot(tpl_file)
    assert snap is not None
    gtr_nid = f"group:{gtr_rg}"
    assert snap.nodes_by_id[gtr_nid].vca_track is None  # Bus-chain double-VCA guard suppresses blocked GTR-VCA on GTR
    plan_off = evaluate_template_topology(snap, {"e1": gtr_nid}, cleanup_enabled=True, link_template_vcas=False)
    assert set(plan_off.orphan_vcas_pruned) == {"CMUS-VCA", "GTR-VCA"}

    src_dir = tmp_path / "src_run"
    src_dir.mkdir()
    sess = _make_session(
        src_dir, [("e1", "Gtr.wav", 2, 0.0, 0.0, "Gtr")],
        extra_config={"ardour_link_template_vcas": False, "ardour_remove_empty_folders": True},
    )
    proc = ArdourDawProcessor(instance_id="ardour_0", template_name="Parity", template_path=str(tpl_file))
    proc.configure(sess.config)
    proc.fetch(sess)
    fids = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {"e1": fids["GTR"]}
    out = tmp_path / "out_parity" / "ArParityOff.ardour"
    res = proc.transfer(sess, str(out))
    assert res and all(r.success for r in res)
    exp = parse_ardour_file(out)
    assert sorted(v.name for v in exp.vcas) == ["MUS-VCA", "PRE-VCA"]
    assert next(rg for rg in exp.route_groups if rg.name == "PRE").group_master_number == 5

    # Blank Ardour project with ardour_link_template_vcas=False succeeds cleanly
    blank_proc = ArdourDawProcessor(instance_id="ardour_blank", template_name="Blank Ardour", is_blank_project=True)
    blank_proc.configure(sess.config)
    blank_proc.fetch(sess)
    bfids = sess.daw_state[blank_proc.id]["folders"]
    assert bfids
    sess.daw_state[blank_proc.id]["assignments"] = {"e1": bfids[0]["id"]}
    out_blank = tmp_path / "out_blank" / "BlankNoVca.ardour"
    res_blank = blank_proc.transfer(sess, str(out_blank))
    assert res_blank and all(r.success for r in res_blank)
