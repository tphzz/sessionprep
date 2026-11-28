"""Unit tests for Pro Tools and DAWproject Gain Insert Plugin settings and AAX cache cross-validation."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    DAWPROJECT_TRIM_PLUGIN_LABELS,
    dawproject_config_params,
    dawproject_xml_to_mixer_session,
    preview_dawproject_signal_flow,
)
from sessionpreplib.daw_processors.dawproject_vst3 import select_vst3_trim_donor
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.protools_ptx import (
    PROTOOLS_TRIM_PLUGIN_LABELS,
    ptx_config_params,
    resolve_protools_trim_availability,
)
from sessionpreplib.daw_processors.protools_ptx_offline import execute_offline_ptx_creation
from sessionpreplib.daw_processors.protools_ptx_plan import build_protools_creation_plan
from sessionpreplib.daw_processors.protools_ptx_preview import (
    preview_protools_signal_flow,
    read_template_folders_from_ptxt,
)
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.ptx import AaxTrimAvailability, PtxSession
from tests.unit.test_dawproject_signal_flow import (
    CUBASE_MIX_TEMPLATE_XML,
    _make_protility_vstpreset,
    _make_trackcontrol_vstpreset,
)
from tests.unit.test_protools_ptx_orchestration import _build_nested_folder_ptx


def _write_loud_wav(path: Path, peak: float = 0.8, sr: int = 48000, channels: int = 2) -> Path:
    t = np.arange(sr // 5, dtype=np.float64) / sr
    sig = peak * np.sin(2.0 * np.pi * 440.0 * t)
    data = sig if channels == 1 else np.column_stack([sig, sig])
    sf.write(path, data, sr, subtype="PCM_24")
    return path


def test_config_params_expose_gain_insert_choices_and_labels():
    pt_params = {p.key: p for p in ptx_config_params()}
    assert "protools_trim_plugin" in pt_params
    pt_spec = pt_params["protools_trim_plugin"]
    assert pt_spec.default == "auto"
    assert pt_spec.choices == ["auto", "trim", "trackcontrol", "protility"]
    assert pt_spec.choice_labels == PROTOOLS_TRIM_PLUGIN_LABELS

    dp_params = {p.key: p for p in dawproject_config_params()}
    assert "dawproject_trim_plugin" in dp_params
    dp_spec = dp_params["dawproject_trim_plugin"]
    assert dp_spec.default == "auto"
    assert dp_spec.choices == ["auto", "trackcontrol", "protility"]
    assert dp_spec.choice_labels == DAWPROJECT_TRIM_PLUGIN_LABELS


def test_resolve_protools_trim_availability_cross_validates_aax_cache():
    avail_only_trim = AaxTrimAvailability(
        cache_available=True,
        available_plugins=frozenset({"trim"}),
        variants_by_plugin={},
    )
    assert resolve_protools_trim_availability("auto", aax_availability=avail_only_trim)[:2] == ("auto", True)
    assert resolve_protools_trim_availability("trim", aax_availability=avail_only_trim)[:2] == ("trim", True)
    pid, allow, _, warn = resolve_protools_trim_availability("trackcontrol", aax_availability=avail_only_trim)
    assert pid == "trackcontrol" and allow is False and warn is not None and "TrackControl" in warn

    avail_no_cache = AaxTrimAvailability(
        cache_available=False,
        available_plugins=frozenset({"trim", "trackcontrol", "protility"}),
        variants_by_plugin={},
    )
    pid2, allow2, _, warn2 = resolve_protools_trim_availability("protility", aax_availability=avail_no_cache)
    assert pid2 == "protility" and allow2 is True and warn2 is None


def test_protools_plan_and_preview_respect_trim_plugin_and_uncached_warning(tmp_path: Path):
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    folders = read_template_folders_from_ptxt(ptxt)
    sub_id = next(f["id"] for f in folders if f["name"] == "Sub")
    wav = _write_loud_wav(tmp_path / "Kick.wav", peak=0.8, channels=2)
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 2, 9600, "24", "PCM_24", 0.2)
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", 0.0, "Peak", "Peak", {"fader_offset": 0.0},
    )
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="GainChoiceRun",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )

    avail_all = AaxTrimAvailability(
        cache_available=True,
        available_plugins=frozenset({"trim", "trackcontrol", "protility"}),
        variants_by_plugin={},
    )
    plan_ok = build_protools_creation_plan(
        ptxt, sess, {"Kick.wav": sub_id}, folders,
        trim_plugin="protility", aax_availability=avail_all,
    )
    assert plan_ok.trim_plugin == "protility"
    assert plan_ok.allow_donorless_trim_synthesis is True
    assert not any("AAX plugin cache" in w for w in plan_ok.warnings)

    # Uncached plugin emits warning and disables donor-free synthesis without crashing plan/preview
    avail_none = AaxTrimAvailability(
        cache_available=True,
        available_plugins=frozenset({"trim"}),
        variants_by_plugin={},
    )
    plan_warn = build_protools_creation_plan(
        ptxt, sess, {"Kick.wav": sub_id}, folders,
        trim_plugin="trackcontrol", aax_availability=avail_none,
    )
    assert plan_warn.trim_plugin == "trackcontrol"
    assert plan_warn.allow_donorless_trim_synthesis is False
    assert any("TrackControl" in w and "AAX plugin cache" in w for w in plan_warn.warnings)

    prev_graph = preview_protools_signal_flow(
        ptxt, sess, {"Kick.wav": sub_id}, folders,
        trim_plugin="trackcontrol", aax_availability=avail_none,
    )
    assert prev_graph is not None


def test_protools_offline_transfer_synthesizes_chosen_trim_plugin_on_donorless_template(tmp_path: Path):
    import struct
    from sessionpreplib.ptx.codec import decrypt_ptx, encrypt_ptx, find_zchunk_offset, resize_zchunk_ancestors, shift_index_0002
    from sessionpreplib.ptx.writer_primitives import build_zchunk
    from tests.unit.test_ptx_writer import _build_clean_template_ptxt

    # Take the clean donorless template and give KIK (track 0) a real empty 0x2627 Slot A (0x2625)
    dec, xd = decrypt_ptx(_build_clean_template_ptxt())
    buf = bytearray(dec)
    c2624_off = find_zchunk_offset(buf, 0x2624)
    c261e_off = find_zchunk_offset(buf, 0x261E, c2624_off + 13)
    c261e_end = c261e_off + 7 + struct.unpack_from("<I", buf, c261e_off + 3)[0]
    empty_slot = build_zchunk(0x2625, build_zchunk(0x2626, b"", version=1), version=1)
    c261b = build_zchunk(0x261B, build_zchunk(0x2627, struct.pack("<H", 1) + empty_slot, version=1), version=15)
    buf[c261e_end:c261e_end] = c261b
    resize_zchunk_ancestors(buf, (c261e_off, c2624_off), len(c261b))
    shift_index_0002(buf, c261e_end, len(c261b))

    ptxt = tmp_path / "Donorless.ptxt"
    ptxt.write_bytes(encrypt_ptx(bytes(buf), xd))
    wav1 = _write_loud_wav(tmp_path / "Kick1.wav", peak=0.95, channels=2)
    wav2 = _write_loud_wav(tmp_path / "Kick2.wav", peak=0.95, channels=2)
    tc1 = TrackContext("Kick1.wav", str(wav1), None, 48000, 2, 9600, "24", "PCM_24", 0.2)
    tc2 = TrackContext("Kick2.wav", str(wav2), None, 48000, 2, 9600, "24", "PCM_24", 0.2)
    sess = SessionContext(
        tracks=[tc1, tc2], output_tracks=[tc1, tc2], config={}, project_name="SynthTrimRun",
        transfer_manifest=[
            TransferEntry("Kick1.wav", "Kick1.wav", "Kick1"),
            TransferEntry("Kick2.wav", "Kick2.wav", "Kick2"),
        ],
    )
    folders = read_template_folders_from_ptxt(ptxt)
    kik_id = next(f["id"] for f in folders if f["name"] == "KIK")
    avail_all = AaxTrimAvailability(
        cache_available=True,
        available_plugins=frozenset({"trim", "trackcontrol", "protility"}),
        variants_by_plugin={},
    )
    for choice, expected_pid in (("auto", "trim"), ("trim", "trim"), ("protility", "protility")):
        sess.project_name = f"SynthTrim_{choice}"
        plan = build_protools_creation_plan(
            ptxt, sess, {"Kick1.wav": kik_id, "Kick2.wav": kik_id}, folders,
            trim_plugin=choice, aax_availability=avail_all,
        )
        proj_dir = tmp_path / f"out_{choice}"
        proj_dir.mkdir()
        out = execute_offline_ptx_creation(plan, proj_dir)
        written = PtxSession.from_file(out.write_result.ptx_path)
        kik_trk = written.track_by_name("KIK")
        assert kik_trk is not None and kik_trk.slot_a_trim is not None
        assert kik_trk.slot_a_trim.plugin_id == expected_pid
        assert kik_trk.slot_a_trim.is_active is True
    assert ProToolsDawProcessor.config_params()  # smoke check param registration


def test_dawproject_trim_plugin_filters_donors_and_warns_without_substituting(tmp_path: Path, caplog):
    # Template has TrackControl on VOX and Protility on DRM -> explicit choice must select matching donor,
    # and choosing a plugin absent from a TrackControl-only template skips Slot 1 insertion cleanly.
    tc_preset = _make_trackcontrol_vstpreset(0.0)
    pr_preset = _make_protility_vstpreset(0.0)

    tc_only_tpl = tmp_path / "tc_only.dawproject"
    with zipfile.ZipFile(tc_only_tpl, "w") as zf:
        zf.writestr("project.xml", CUBASE_MIX_TEMPLATE_XML)
        zf.writestr("plugins/tc_vox.vstpreset", tc_preset)

    with zipfile.ZipFile(tc_only_tpl, "r") as zf:
        root = ET.fromstring(zf.read("project.xml"))
        mmap_tc = dawproject_xml_to_mixer_session(
            root, lambda p: zf.read(p) if p in zf.namelist() else None,
            apply_trim_gain=True, preferred_trim_plugin="trackcontrol",
        )
        mmap_pr = dawproject_xml_to_mixer_session(
            root, lambda p: zf.read(p) if p in zf.namelist() else None,
            apply_trim_gain=True, preferred_trim_plugin="protility",
        )
    assert select_vst3_trim_donor(mmap_tc.donors, "Stereo", preferred_plugin_id="trackcontrol") is not None
    assert select_vst3_trim_donor(mmap_tc.donors, "Stereo", preferred_plugin_id="protility") is None
    assert mmap_tc.mixer.donor_trim_by_format and "Stereo" in mmap_tc.mixer.donor_trim_by_format
    assert mmap_pr.mixer.donor_trim_by_format == {}

    # Transfer with dawproject_trim_plugin='protility' on a TrackControl-only template:
    # must warn and NOT substitute TrackControl on the newly created audio track!
    wav = _write_loud_wav(tmp_path / "Vox.wav", peak=0.5, channels=2)
    tc = TrackContext("Vox.wav", str(wav), None, 48000, 2, 9600, "24", "PCM_24", 0.2)
    dp = DawProjectDawProcessor.create_instances({
        "dawproject_templates": [{"name": "TCOnly", "template_path": str(tc_only_tpl)}],
    })[0]
    dp.configure({"dawproject_enabled": True})
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc],
        config={"dawproject_insert_track_trim": True, "dawproject_trim_plugin": "protility", "dawproject_apply_trim_gain": False},
        project_name="NoSubstRun",
        transfer_manifest=[TransferEntry("Vox.wav", "Vox.wav", "LeadVox")],
        daw_state={dp.id: {"folders": [{"id": "f_vox", "name": "VOX"}], "assignments": {"Vox.wav": "f_vox"}}},
    )
    out_file = tmp_path / "out.dawproject"
    caplog.clear()
    with caplog.at_level("WARNING"):
        results = dp.transfer(sess, str(out_file))
    assert results and all(r.success for r in results)
    assert any("protility" in rec.message.lower() for rec in caplog.records)
    with zipfile.ZipFile(out_file, "r") as zf:
        out_root = ET.fromstring(zf.read("project.xml"))
    lead_trk = next(t for t in out_root.iter("Track") if t.get("name") == "LeadVox")
    assert lead_trk.find("Channel/Devices/Vst3Plugin") is None

    # Signal flow preview with explicit 'protility' on TrackControl-only template also stays clean
    prev = preview_dawproject_signal_flow(
        tc_only_tpl, sess, {"Vox.wav": "f_vox"}, [{"id": "f_vox", "name": "VOX"}],
        trim_plugin="protility", apply_trim_gain=True,
    )
    assert prev is not None
    assert pr_preset[:4] == b"VST3"

    # Bus-only path (insert_track_trim=False, apply_trim_gain=True) also emits missing-donor warning
    out_bus_only = tmp_path / "out_bus_only.dawproject"
    sess_bus = SessionContext(
        tracks=[tc], output_tracks=[tc],
        config={"dawproject_insert_track_trim": False, "dawproject_trim_plugin": "protility", "dawproject_apply_trim_gain": True},
        project_name="BusOnlyWarnRun",
        transfer_manifest=[TransferEntry("Vox.wav", "Vox.wav", "LeadVox")],
        daw_state={dp.id: {"folders": [{"id": "f_vox", "name": "VOX"}], "assignments": {"Vox.wav": "f_vox"}}},
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        res_bus = dp.transfer(sess_bus, str(out_bus_only))
    assert res_bus and all(r.success for r in res_bus)
    assert any("protility" in rec.message.lower() for rec in caplog.records)


def test_protools_donorless_occupied_mix_bus_slot_a_falls_back_to_fader_without_crashing():
    from sessionpreplib.ptx import LeafAudioInput, build_annotated_signal_flow
    from sessionpreplib.signal_flow.models import MixerInsert, MixerSession, MixerTrack, TrimPluginInfo
    from sessionpreplib.signal_flow.solver import build_signal_flow

    # Donorless template where terminal MIX bus has a non-trim SSL Bus Comp in Slot A:
    # synthetic-only mode must NOT crash under strict_slot_a=True and must fall back to fader staging.
    sr = 48000
    t = np.arange(sr // 5, dtype=np.float64) / sr
    sig = 0.8 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([sig, sig])
    k1 = MixerTrack("K1", "Audio", "Stereo", 0, None, False, "MIX", "", 0.0, None, None, False, False)
    k2 = MixerTrack("K2", "Audio", "Stereo", 1, None, False, "MIX", "", 0.0, None, None, False, False)
    mix = MixerTrack(
        "MIX", "Aux", "Stereo", 2, "MIX", True, "Main Out", "", 0.0, None, None, False, False,
        inserts=(MixerInsert(slot_index=0, plugin_name="SSLComp", is_active=True, is_bypassed=False),),
    )
    trim_info = TrimPluginInfo("trim", "Trim", 0.0, -144.0, 6.0, True, False, True, 2)
    mixer = MixerSession(sr, (k1, k2, mix), donor_trim_by_format={"Stereo": trim_info})
    leaves = {
        "K1": LeafAudioInput(stereo, sr, 0.0, 0.0),
        "K2": LeafAudioInput(stereo, sr, 0.0, 0.0),
    }
    graph = build_signal_flow(mixer, leaves, stage_bus_faders=True, attenuate_only=True, strict_slot_a=True)
    assert graph.nodes["MIX"].slot_a_blocked_error is None
    assert graph.nodes["MIX"].staged is True
    assert graph.nodes["MIX"].staging_strategy == "fader_only"
    assert graph.nodes["MIX"].recommended_fader_db < 0.0
    assert build_annotated_signal_flow is not None


def test_protools_signal_flow_reflects_selected_trim_plugin_gain_ceiling(tmp_path: Path):
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    folders = read_template_folders_from_ptxt(ptxt)
    sub_id = next(f["id"] for f in folders if f["name"] == "Sub")
    # Very quiet audio so clip_unity (attenuate_only=False) boosts up to the plugin ceiling
    wav = _write_loud_wav(tmp_path / "Quiet.wav", peak=0.01, channels=2)
    tc = TrackContext("Quiet.wav", str(wav), None, 48000, 2, 9600, "24", "PCM_24", 0.2)
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config={"target_peak": -6.0, "target_rms": -18.0, "max_gain_db": 30.0},
        transfer_manifest=[TransferEntry("Quiet.wav", "Quiet.wav", "Quiet")],
    )
    avail_all = AaxTrimAvailability(
        cache_available=True,
        available_plugins=frozenset({"trim", "trackcontrol", "protility"}),
        variants_by_plugin={},
    )
    expected = {"trim": 6.0, "trackcontrol": 18.0, "protility": 24.0}
    for choice, max_db in expected.items():
        g = preview_protools_signal_flow(
            ptxt, sess, {"Quiet.wav": sub_id}, folders,
            gain_mode="clip_gain_unity", trim_plugin=choice, aax_availability=avail_all,
        )
        kik = g.nodes["KIK"]
        assert kik.slot_a_trim_id == choice
        assert kik.slot_a_trim_max_db == pytest.approx(max_db, abs=1e-6)
        assert kik.recommended_trim_db == pytest.approx(max_db, abs=0.15)


def test_protools_uncached_protility_skips_empty_slot_a_without_substituting_trackcontrol():
    from sessionpreplib.ptx import PtxSession, patch_slot_a_trim_gains
    from tests.unit.test_ptx_plugin_trim import (
        _build_1038_trackcontrol,
        _build_plugin_trim_ptx,
        _slot_2616,
        _slot_2625_empty,
        _wrap_slots,
    )

    # Track 0 has existing TrackControl Slot A; Track 1 has empty Slot A.
    # Selecting uncached protility (allow_donorless_synthesis=False) must NOT substitute TrackControl on Track 1,
    # while still patching existing TrackControl on Track 0 in place.
    raw = _build_plugin_trim_ptx(
        slot_overrides={
            0: _wrap_slots([_slot_2616(0, _build_1038_trackcontrol(b"RTST", 0.0), is_active=True)]),
            1: _wrap_slots([_slot_2625_empty()]),
        },
    )
    s0 = PtxSession.from_bytes(raw)
    t0, t1 = s0.tracks[0].name, s0.tracks[1].name
    with pytest.raises(ValueError, match="no matching Stereo Slot A Trim donor"):
        patch_slot_a_trim_gains(
            raw, {t1: -4.0}, preferred_plugin_id="protility", allow_donorless_synthesis=False,
        )
    patched, _ = patch_slot_a_trim_gains(
        raw, {t0: -4.5}, preferred_plugin_id="protility", allow_donorless_synthesis=False,
    )
    s1 = PtxSession.from_bytes(patched)
    assert s1.tracks[0].slot_a_trim is not None
    assert s1.tracks[0].slot_a_trim.plugin_id == "trackcontrol"
    assert s1.tracks[0].slot_a_trim.gain_db == pytest.approx(-4.5, abs=0.05)
    assert s1.tracks[1].slot_a_trim is None


def test_ensure_plugin_registered_1018_cold_start_and_dedup():
    from sessionpreplib.ptx.codec import decrypt_ptx, validate_index_0002
    from sessionpreplib.ptx.writer_plugins import ensure_plugin_registered_1018, synthetic_trim_info_and_1017
    from tests.unit.test_ptx_writer import _build_clean_template_ptxt

    raw = _build_clean_template_ptxt()
    sess = PtxSession.from_bytes(raw)
    assert 0x1018 not in sess.chunk_map
    dec, _ = decrypt_ptx(raw)
    buf = bytearray(dec)
    info, entry = synthetic_trim_info_and_1017("trim", "Stereo")
    extra: dict[tuple[str, str], int] = {}

    idx0 = ensure_plugin_registered_1018(buf, sess, info, entry, extra)
    assert idx0 == 0
    # Second registration of same plugin deduplicates via extra_registered
    idx1 = ensure_plugin_registered_1018(buf, sess, info, entry, extra)
    assert idx1 == 0
    validate_index_0002(bytes(buf))

    # Re-parsing the buffer finds the newly registered plugin at index 0 and deduplicates via session.plugins
    from sessionpreplib.ptx.codec import encrypt_ptx
    sess2 = PtxSession.from_bytes(encrypt_ptx(bytes(buf), 0x33))
    assert len(sess2.plugins) == 1 and sess2.plugins[0].type_4cc == "TR11"
    idx2 = ensure_plugin_registered_1018(buf, sess2, info, entry, {})
    assert idx2 == 0
