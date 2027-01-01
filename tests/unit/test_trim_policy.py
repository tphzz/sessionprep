"""Unified 6-DAW Pre-Insert Trim policy, replacement, activation, and strict export tests."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cprlib
from cprlib import (
    OfflineFolderRequest,
    OfflineGroupChannelRequest,
    OfflineInsertSpec,
    build_offline_cpr_bytes,
)
import numpy as np
import pytest
import soundfile as sf
import songlib

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.cubase_signal_flow import cubase_to_mixer_session
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    dawproject_xml_to_mixer_session,
    preview_dawproject_signal_flow,
)
from sessionpreplib.daw_processors.dawproject_vst3 import (
    extract_vstpreset_chunk,
    inspect_vst3_slot1_trim,
    parse_vstpreset,
    synthesize_trackcontrol_vstpreset,
)
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.logic_signal_flow import (
    LOGIC_GAIN_PLUGIN_NAME,
    logic_to_mixer_session,
)
from sessionpreplib.daw_processors.protools_ptx import AaxTrimAvailability
from sessionpreplib.daw_processors.protools_ptx_offline import execute_offline_ptx_creation
from sessionpreplib.daw_processors.protools_ptx_plan import build_protools_creation_plan
from sessionpreplib.daw_processors.protools_ptx_preview import read_template_folders_from_ptxt
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.daw_processors.reaper_rpp import (
    RppChunk,
    RppLine,
    parse_rpp,
    serialize_rpp,
    track_name,
)
from sessionpreplib.daw_processors.reaper_signal_flow import rpp_to_mixer_session
from sessionpreplib.daw_processors.reaper_trim import (
    apply_reaper_slot1_trim,
    inspect_reaper_slot1_trim,
    synthesize_reaper_vst3_donor,
)
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.daw_processors.studiopro_signal_flow import (
    TRIM_PLUGIN_INPUT_FX,
    TRIM_PLUGIN_MIXTOOL,
    studiopro_to_mixer_session,
)
from sessionpreplib.daw_processors.studiopro_writer import build_mixtool_insert_spec
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.signal_flow import (
    GAIN_MODE_TRIM_AND_FADER,
    LeafAudioInput,
    MixerInsert,
    MixerSession,
    MixerTrack,
    Slot1Inspection,
    TrimPluginInfo,
    TrimPolicyConfig,
    build_signal_flow,
    evaluate_bus_slot1_trim,
    format_blocked_buses_error,
    has_active_non_trim_inserts,
    has_non_trim_inserts,
    validate_signal_flow_balance,
)


def _tone_wav(path: Path, peak_lin: float = 0.75, *, sr: int = 48000, freq: float = 220.0) -> TrackContext:
    t = np.arange(sr // 2, dtype=np.float32) / sr
    sig = np.column_stack([peak_lin * np.sin(2.0 * np.pi * freq * t), peak_lin * np.sin(2.0 * np.pi * freq * t)])
    sf.write(path, sig, sr, subtype="PCM_24")
    tc = TrackContext(
        filename=path.name, filepath=str(path), audio_data=None, samplerate=sr, channels=2,
        total_samples=len(t), bitdepth="24-bit", subtype="PCM_24", duration_sec=0.5,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="Auto (RMS)", method="RMS",
        gain_db=0.0, data={"gain_db": 0.0, "fader_offset": 0.0},
    )
    return tc


def _make_trim(
    pid: str,
    name: str,
    *,
    active: bool = True,
    bypassed: bool = False,
    clean: bool = True,
    pre: bool = False,
) -> TrimPluginInfo:
    return TrimPluginInfo(
        plugin_id=pid, plugin_name=name, gain_db=0.0, min_db=-144.0, max_db=18.0,
        is_active=active, is_bypassed=bypassed, is_clean_donor=clean, precision_decimals=2, pre_slot_a=pre,
    )


def _bus(
    name: str,
    *,
    ttype: str = "Aux",
    inserts: tuple[MixerInsert, ...] = (),
    trim: TrimPluginInfo | None = None,
    insp: Slot1Inspection | None = None,
) -> MixerTrack:
    return MixerTrack(
        name=name, track_type=ttype, format="Stereo", index=0,
        input_bus=name, input_is_bus=True, output_bus="Out 1-2", parent_folder="",
        volume_db=0.0, pan_left=None, pan_right=None, is_muted=False, is_inactive=False,
        inserts=inserts, slot_a_trim=trim, slot_a_inspection=insp,
    )


def test_trim_policy_decision_matrix_empty_active_offline_bypassed_dirty_and_replace() -> None:
    tc_donor = _make_trim("trackcontrol", "TrackControl")
    pr_donor = _make_trim("protility", "Protility")
    pol_auto = TrimPolicyConfig(
        preferred_plugin_id="auto", preferred_plugin_label="Auto", slot_label="Slot 1", next_slot_label="Slot 2",
        donor_by_format={"Stereo": tc_donor}, auto_choice_label="Auto (Template / TrackControl)",
    )
    pol_pr = TrimPolicyConfig(
        preferred_plugin_id="protility", preferred_plugin_label="Protility", slot_label="Slot 1", next_slot_label="Slot 2",
        donor_by_format={"Stereo": pr_donor}, alternative_hint="switch to InputFX",
    )

    # Empty Slot 1 -> auto_insert when required & non-zero; skip when zero; skip on post-terminal
    empty_bus = _bus("MIX")
    d_ins = evaluate_bus_slot1_trim(empty_bus, pol_auto, is_terminal=True, is_post_terminal=False, needed_trim_db=-3.0)
    assert d_ins.action == "auto_insert" and d_ins.auto_insert and d_ins.trim_info == tc_donor
    d_zero = evaluate_bus_slot1_trim(empty_bus, pol_auto, is_terminal=True, is_post_terminal=False, needed_trim_db=0.0)
    assert d_zero.action == "skip"
    d_post = evaluate_bus_slot1_trim(empty_bus, pol_auto, is_terminal=False, is_post_terminal=True, needed_trim_db=-6.0)
    assert d_post.action == "skip"

    # Active, offline/inactive, bypassed, and dirty matching trims -> use_existing under Auto; replaced under explicit !=
    for active, bypassed, clean in ((True, False, True), (False, False, True), (True, True, False), (True, False, False)):
        tc_existing = _make_trim("trackcontrol", "TrackControl", active=active, bypassed=bypassed, clean=clean)
        trk = _bus("BUS", trim=tc_existing)
        d_keep = evaluate_bus_slot1_trim(trk, pol_auto, is_terminal=False, is_post_terminal=False, needed_trim_db=-4.0)
        assert d_keep.action == "use_existing" and d_keep.trim_info == tc_existing
        d_rep = evaluate_bus_slot1_trim(trk, pol_pr, is_terminal=False, is_post_terminal=False, needed_trim_db=-4.0)
        assert d_rep.action == "replace_existing" and d_rep.replace_existing and d_rep.trim_info == pr_donor
        assert d_rep.replaced_plugin_name == "TrackControl"

    # Unrelated plugin in Slot 1 -> ALWAYS blocked with clear remediation; exempt post-terminal
    comp_bus = _bus("MIX", inserts=(MixerInsert(0, "SSLComp", is_active=True, is_bypassed=False),))
    d_blk = evaluate_bus_slot1_trim(comp_bus, pol_pr, is_terminal=True, is_post_terminal=False, needed_trim_db=-5.0)
    assert d_blk.action == "blocked" and d_blk.blocked_code == "occupied_other"
    assert d_blk.blocked_reason and "SSLComp" in d_blk.blocked_reason and "Slot 2" in d_blk.blocked_reason
    assert "switch to InputFX" in d_blk.blocked_reason
    d_post_blk = evaluate_bus_slot1_trim(comp_bus, pol_pr, is_terminal=False, is_post_terminal=True, needed_trim_db=-5.0)
    assert d_post_blk.action == "skip"

    # Unpatchable broken trim -> blocked under Auto/matching, replaced cleanly under explicit different plugin;
    # skips cleanly when has_trim_capability=False or bus does not require staging!
    broken = _bus(
        "MIX",
        insp=Slot1Inspection("unpatchable_trim", "trackcontrol", "TrackControl", None, "corrupt state"),
    )
    d_unp = evaluate_bus_slot1_trim(broken, pol_auto, is_terminal=True, is_post_terminal=False, needed_trim_db=-4.0)
    assert d_unp.action == "blocked" and d_unp.blocked_code == "unpatchable_trim" and "corrupt state" in (d_unp.blocked_reason or "")
    d_unp_rep = evaluate_bus_slot1_trim(broken, pol_pr, is_terminal=True, is_post_terminal=False, needed_trim_db=-4.0)
    assert d_unp_rep.action == "replace_existing" and d_unp_rep.trim_info == pr_donor
    d_unp_nocap = evaluate_bus_slot1_trim(
        broken, pol_pr, is_terminal=True, is_post_terminal=False, needed_trim_db=-4.0, has_trim_capability=False,
    )
    assert d_unp_nocap.action == "skip"
    d_unp_noreq = evaluate_bus_slot1_trim(
        broken, pol_pr, is_terminal=False, is_post_terminal=False, needed_trim_db=-4.0, has_trim_capability=True,
    )
    assert d_unp_noreq.action == "skip"

    # Native pre_slot_a always uses built-in pre-gain (even on non-terminal or zero-insert buses) and never blocks Slot 1
    pre_trim = _make_trim("cubase:pre_gain", "Channel Pre-Gain", pre=True)
    pol_pre = TrimPolicyConfig(
        preferred_plugin_id="cubase:pre_gain", preferred_plugin_label="Channel Pre-Gain",
        slot_label="Pre-Gain", pre_slot_a=True, donor_by_format={"Stereo": pre_trim},
    )
    d_pre = evaluate_bus_slot1_trim(comp_bus, pol_pre, is_terminal=True, is_post_terminal=False, needed_trim_db=-5.0)
    assert d_pre.action == "use_existing" and d_pre.trim_info == pre_trim
    d_pre_folder = evaluate_bus_slot1_trim(empty_bus, pol_pre, is_terminal=False, is_post_terminal=False, needed_trim_db=0.0)
    assert d_pre_folder.action == "use_existing" and d_pre_folder.trim_info == pre_trim
    d_pre_post = evaluate_bus_slot1_trim(empty_bus, pol_pre, is_terminal=False, is_post_terminal=True, needed_trim_db=-4.0)
    assert d_pre_post.action == "skip"


def test_solver_intermediate_routing_folder_with_active_inserts_vs_zero_insert_folder_and_strict_multi_bus_error() -> None:
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    hot = np.column_stack([0.8 * np.sin(2.0 * np.pi * 220.0 * t), 0.8 * np.sin(2.0 * np.pi * 220.0 * t)])
    tc_donor = _make_trim("trackcontrol", "TrackControl")
    policy = TrimPolicyConfig(
        preferred_plugin_id="auto", preferred_plugin_label="Auto", slot_label="Slot 1", next_slot_label="Slot 2",
        donor_by_format={"Stereo": tc_donor},
    )

    # Active Slot 2 EQ on RoutingFolder DRUMS forces Slot 1 auto-insert; bare RoutingFolder BASS stays unity 0.0 dB
    tracks = (
        MixerTrack("K1", "Audio", "Stereo", 0, None, False, "DRUMS", "DRUMS", 0.0, None, None, False, False),
        MixerTrack("B1", "Audio", "Stereo", 1, None, False, "BASS", "BASS", 0.0, None, None, False, False),
        MixerTrack(
            "DRUMS", "RoutingFolder", "Stereo", 2, "DRUMS", True, "MIX", "", 0.0, None, None, False, False,
            inserts=(MixerInsert(1, "Pro-Q 4", is_active=True, is_bypassed=False),),
        ),
        MixerTrack("BASS", "RoutingFolder", "Stereo", 3, "BASS", True, "MIX", "", 0.0, None, None, False, False),
        MixerTrack("MIX", "Aux", "Stereo", 4, "MIX", True, "Out 1-2", "", 0.0, None, None, False, False),
    )
    assert has_active_non_trim_inserts(tracks[2], policy) is True
    assert has_active_non_trim_inserts(tracks[3], policy) is False

    mixer = MixerSession(sr, tracks, donor_trim_by_format={"Stereo": tc_donor}, trim_policy=policy)
    leaves = {"K1": LeafAudioInput(hot, sr, 0.0, 0.0), "B1": LeafAudioInput(hot, sr, 0.0, 0.0)}
    graph = build_signal_flow(mixer, leaves, stage_bus_faders=True, attenuate_only=True, strict_slot_a=True)
    assert graph.slot_label == "Slot 1"
    assert graph.nodes["DRUMS"].staged and graph.nodes["DRUMS"].slot_a_trim_auto_insert
    assert graph.nodes["DRUMS"].recommended_trim_db < 0.0
    assert graph.nodes["BASS"].staged is False and graph.nodes["BASS"].recommended_fader_db == 0.0
    assert graph.nodes["MIX"].staged and graph.nodes["MIX"].slot_a_trim_auto_insert

    # Occupying Slot 1 on BOTH DRUMS and MIX -> preview reports BOTH with "Slot 1 blocked", strict export raises consolidated error
    blocked_tracks = (
        tracks[0],
        tracks[1],
        MixerTrack(
            "DRUMS", "RoutingFolder", "Stereo", 2, "DRUMS", True, "MIX", "", 0.0, None, None, False, False,
            inserts=(MixerInsert(0, "Distressor", is_active=True, is_bypassed=False),),
        ),
        tracks[3],
        MixerTrack(
            "MIX", "Aux", "Stereo", 4, "MIX", True, "Out 1-2", "", 0.0, None, None, False, False,
            inserts=(MixerInsert(0, "SSLComp", is_active=True, is_bypassed=False),),
        ),
    )
    mixer_blk = MixerSession(sr, blocked_tracks, donor_trim_by_format={"Stereo": tc_donor}, trim_policy=policy)
    g_prev = build_signal_flow(mixer_blk, leaves, stage_bus_faders=True, attenuate_only=True, strict_slot_a=False)
    assert set(g_prev.blocked_nodes.keys()) == {"DRUMS", "MIX"}
    assert g_prev.nodes["DRUMS"].staged is False and g_prev.nodes["MIX"].staged is False
    val = validate_signal_flow_balance(
        mixer_blk, g_prev.nodes, g_prev.edges, attenuate_only=True, slot_label="Slot 1",
    )
    assert val.status == "blocked" and "Slot 1 blocked" in val.summary
    with pytest.raises(ValueError) as exc_info:
        build_signal_flow(mixer_blk, leaves, stage_bus_faders=True, attenuate_only=True, strict_slot_a=True)
    err_text = str(exc_info.value)
    assert "DRUMS" in err_text and "MIX" in err_text and "2 bus(es)" in err_text
    assert "Slot 1" in format_blocked_buses_error(g_prev.blocked_nodes, slot_label="Slot 1")


def test_reaper_v7_single_block_vst3_synthesis_roundtrip_offline_activation_and_explicit_replacement(tmp_path: Path) -> None:
    # 1. Verified REAPER 7 0xFEED5EEE single-block synthesis round-trips for both TrackControl and Protility
    for pid, target_db in (("trackcontrol", -7.25), ("protility", -4.5)):
        donor = synthesize_reaper_vst3_donor(pid)
        assert donor.plugin_id == pid and donor.vst_header_args and donor.raw_lines
        trk = RppChunk(tag="TRACK", children=[RppLine('NAME "Bus"')])
        res = apply_reaper_slot1_trim(trk, target_db, preferred_plugin=pid)
        assert res["gain_applied"] is True and res["auto_inserted"] is True
        insp = inspect_reaper_slot1_trim(trk)
        assert insp is not None and insp.plugin_id == pid and insp.is_active and not insp.is_bypassed
        assert insp.gain_db == pytest.approx(target_db, abs=0.1)

    # 2. Offline REAPER 7 TrackControl (BYPASS 0 1 0) on bus: Auto activates & patches; Protility replaces; unrelated blocks export
    tc_donor = synthesize_reaper_vst3_donor("trackcontrol")
    tc_vst_chunk = RppChunk(
        tag="VST",
        args=list(tc_donor.vst_header_args),
        children=[RppLine(line) for line in tc_donor.raw_lines],
    )
    tpl_rpp = RppChunk(
        tag="REAPER_PROJECT",
        args=["0.1", '"7.15"', "0"],
        children=[
            RppLine("SAMPLERATE 48000 0 0"),
            RppChunk(
                tag="TRACK",
                args=["{F-KIK}"],
                children=[
                    RppLine('NAME "KIK"'), RppLine("VOLPAN 1 0 -1 -1 1"), RppLine("ISBUS 1 1"),
                    RppLine("TRACKID {F-KIK}"), RppLine("MAINSEND 1 0"),
                    RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 1 0"), tc_vst_chunk]),
                ],
            ),
            RppChunk(
                tag="TRACK",
                args=["{T-END}"],
                children=[
                    RppLine('NAME "SeedChild"'), RppLine("VOLPAN 1 0 -1 -1 1"), RppLine("ISBUS 2 -1"),
                    RppLine("TRACKID {T-END}"), RppLine("MAINSEND 1 0"),
                ],
            ),
        ],
    )
    mmap_pr = rpp_to_mixer_session(tpl_rpp, preferred_trim_plugin="protility", apply_trim_gain=True)
    kik_m = next(t for t in mmap_pr.mixer.tracks if t.name == "KIK")
    assert kik_m.slot_a_trim is not None and kik_m.slot_a_trim.plugin_id == "trackcontrol"
    assert kik_m.slot_a_trim.is_active is False

    # End-to-end transfer with explicit 'protility' replaces offline TrackControl -> active Protility
    t1 = _tone_wav(tmp_path / "K1.wav", peak_lin=0.8)
    t2 = _tone_wav(tmp_path / "K2.wav", peak_lin=0.8, freq=330.0)
    tpl_path = tmp_path / "r7_offline.rpp"
    tpl_path.write_text(serialize_rpp(tpl_rpp), encoding="utf-8")
    cfg = {**default_config(), "reaper_trim_plugin": "protility", "reaper_stage_bus_faders": True}
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg,
        transfer_manifest=[TransferEntry("K1.wav", "K1.wav", "K1"), TransferEntry("K2.wav", "K2.wav", "K2")],
    )
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="R7", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    kik_fid = next(f["id"] for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"K1.wav": kik_fid, "K2.wav": kik_fid}
    out_rpp = tmp_path / "out_pr" / "Mix.rpp"
    res_pr = proc.transfer(sess, str(out_rpp))
    assert res_pr and all(r.success for r in res_pr), [r.error for r in res_pr if not r.success]
    written_kik = next(t for t in parse_rpp(out_rpp.read_text(encoding="utf-8")).find_chunks("TRACK") if track_name(t) == "KIK")
    written_trim = inspect_reaper_slot1_trim(written_kik)
    assert written_trim is not None and written_trim.plugin_id == "protility" and written_trim.is_active and not written_trim.is_bypassed
    assert written_trim.gain_db < 0.0

    # Unrelated VST3 in Slot 1 -> strict export refuses cleanly without writing a half-staged project
    blocked_rpp = tmp_path / "r7_blocked.rpp"
    blocked_rpp.write_text(
        '<REAPER_PROJECT 0.1 "7.15" 0\n  SAMPLERATE 48000 0 0\n'
        '  <TRACK {F-KIK}\n    NAME "KIK"\n    VOLPAN 1 0 -1 -1 1\n    ISBUS 1 1\n    TRACKID {F-KIK}\n    MAINSEND 1 0\n'
        '    <FXCHAIN\n      BYPASS 0 0 0\n      <VST "VST3: Pro-C 2 (FabFilter)" Pro-C2.vst3 0 "" 1234\n      >\n    >\n  >\n'
        '  <TRACK {T-END}\n    NAME "SeedChild"\n    VOLPAN 1 0 -1 -1 1\n    ISBUS 2 -1\n    TRACKID {T-END}\n    MAINSEND 1 0\n  >\n>\n',
        encoding="utf-8",
    )
    proc_blk = ReaperDawProcessor(instance_id="reaper_1", template_name="Blk", template_path=str(blocked_rpp))
    proc_blk.configure(cfg)
    proc_blk.fetch(sess)
    kik_fid2 = next(f["id"] for f in sess.daw_state[proc_blk.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc_blk.id]["assignments"] = {"K1.wav": kik_fid2, "K2.wav": kik_fid2}
    res_blk = proc_blk.transfer(sess, str(tmp_path / "out_blk" / "Blocked.rpp"))
    assert any(not r.success and "Pro-C 2" in (r.error or "") for r in res_blk)


def test_dawproject_cubase_flat_equalizer_nonblocking_auto_trackcontrol_synthesis_replace_and_strict_export(
    tmp_path: Path,
) -> None:
    # 1. Flat Cubase <Equalizer> at Devices[0] neither blocks Slot 1 nor forces intermediate staging; non-zero band DOES count
    eq_xml = """<Project version="1.0"><Application name="Cubase" version="16.0"/><Structure>
      <Channel id="ch_m" role="master" audioChannels="2" name="Master"/>
      <Track id="f_flat" name="FlatFolder" contentType="tracks">
        <Channel id="ch_flat" role="submix" audioChannels="2" name="FlatFolder" destination="ch_mix">
          <Devices><Equalizer id="eq1" deviceName="EQ"><Enabled value="true"/>
            <Band type="bell"><Enabled value="true"/><Gain value="0.0" unit="decibel"/></Band>
          </Equalizer></Devices>
        </Channel>
      </Track>
      <Track id="f_eq" name="ActiveEqFolder" contentType="tracks">
        <Channel id="ch_eq" role="submix" audioChannels="2" name="ActiveEqFolder" destination="ch_mix">
          <Devices><Equalizer id="eq2" deviceName="EQ"><Enabled value="true"/>
            <Band type="bell"><Enabled value="true"/><Gain value="3.5" unit="decibel"/></Band>
          </Equalizer></Devices>
        </Channel>
      </Track>
      <Channel id="ch_mix" role="submix" audioChannels="2" name="MIX BUS" destination="ch_m">
        <Devices>
          <Equalizer id="eq3" deviceName="EQ"><Enabled value="true"/></Equalizer>
          <Vst3Plugin id="p_tc" name="TrackControl" deviceID="56534544-4754-4354-7261-636B436F6E74"
                      deviceName="TrackControl" deviceVendor="DMG Audio" deviceRole="audioFX" loaded="false">
            <Enabled value="false"/><State path="plugins/tc_mix.vstpreset"/>
          </Vst3Plugin>
        </Devices>
      </Channel>
    </Structure></Project>"""
    tpl = tmp_path / "CubaseEq.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", eq_xml)
        zf.writestr("metadata.xml", "<MetaData/>")
        zf.writestr("plugins/tc_mix.vstpreset", synthesize_trackcontrol_vstpreset(0.0))

    with ZipFile(tpl, "r") as zf:
        root = ET.fromstring(zf.read("project.xml"))
        mmap = dawproject_xml_to_mixer_session(
            root, lambda p: zf.read(p) if p in zf.namelist() else None,
            apply_trim_gain=True, preferred_trim_plugin="protility",
        )
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["FlatFolder"].slot_a_inspection is not None and by_name["FlatFolder"].slot_a_inspection.status == "empty"
    assert not has_active_non_trim_inserts(by_name["FlatFolder"], mmap.mixer.trim_policy)  # type: ignore[arg-type]
    assert has_active_non_trim_inserts(by_name["ActiveEqFolder"], mmap.mixer.trim_policy)  # type: ignore[arg-type]
    assert by_name["MIX BUS"].slot_a_inspection is not None and by_name["MIX BUS"].slot_a_inspection.status == "supported_trim"

    # End-to-end transfer with explicit 'protility' replaces MIX BUS TrackControl -> active Protility and stages ActiveEqFolder
    t1 = _tone_wav(tmp_path / "A.wav", peak_lin=0.8)
    t2 = _tone_wav(tmp_path / "B.wav", peak_lin=0.8, freq=330.0)
    cfg = {**default_config(), "dawproject_trim_plugin": "protility", "dawproject_apply_trim_gain": True}
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg,
        transfer_manifest=[TransferEntry("e1", "A.wav", "A"), TransferEntry("e2", "B.wav", "B")],
    )
    proc = DawProjectDawProcessor(template_path=str(tpl), template_fader_ceiling_db=6.0)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "f_flat", "e2": "f_eq"}
    out_dp = tmp_path / "Replaced.dawproject"
    res = proc.transfer(sess, str(out_dp))
    assert res and all(r.success for r in res), [r.error for r in res if not r.success]
    with ZipFile(out_dp, "r") as zf:
        out_root = ET.fromstring(zf.read("project.xml"))
        mix_vst = out_root.find(".//Channel[@id='ch_mix']/Devices/Vst3Plugin")
        assert mix_vst is not None and mix_vst.get("loaded") == "true"
        donor = inspect_vst3_slot1_trim(mix_vst, lambda p: zf.read(p) if p in zf.namelist() else None)
        assert donor is not None and donor.plugin_id == "protility" and donor.trim_info.gain_db < 0.0
        comp = extract_vstpreset_chunk(parse_vstpreset(zf.read(donor.state_path)), b"Comp")
        assert comp is not None and comp.startswith(b"VC2!")

    # Unrelated plugin in MIX BUS Slot 1 -> preview flags blocked, transfer refuses under strict Slot 1
    blk_xml = eq_xml.replace(
        '<Vst3Plugin id="p_tc" name="TrackControl" deviceID="56534544-4754-4354-7261-636B436F6E74"\n'
        '                      deviceName="TrackControl" deviceVendor="DMG Audio" deviceRole="audioFX" loaded="false">\n'
        '            <Enabled value="false"/><State path="plugins/tc_mix.vstpreset"/>\n          </Vst3Plugin>',
        '<Vst3Plugin id="p_ssl" name="SSLComp" deviceID="11111111-1111-1111-1111-111111111111" '
        'deviceName="SSLComp" deviceRole="audioFX" loaded="true"><Enabled value="true"/></Vst3Plugin>',
    )
    tpl_blk = tmp_path / "Blocked.dawproject"
    with ZipFile(tpl_blk, "w") as zf:
        zf.writestr("project.xml", blk_xml)
        zf.writestr("metadata.xml", "<MetaData/>")
    g_prev = preview_dawproject_signal_flow(
        tpl_blk, sess, {"e1": "f_flat", "e2": "f_eq"},
        [{"id": "f_flat", "name": "FlatFolder"}, {"id": "f_eq", "name": "ActiveEqFolder"}],
        gain_mode=GAIN_MODE_TRIM_AND_FADER, trim_plugin="auto", apply_trim_gain=True,
    )
    assert "MIX BUS" in g_prev.blocked_nodes
    proc_blk = DawProjectDawProcessor(template_path=str(tpl_blk), template_fader_ceiling_db=6.0)
    proc_blk.configure(cfg)
    proc_blk.fetch(sess)
    sess.daw_state[proc_blk.id]["assignments"] = {"e1": "f_flat", "e2": "f_eq"}
    res_blk = proc_blk.transfer(sess, str(tmp_path / "ShouldFail.dawproject"))
    assert any(not r.success and "SSLComp" in (r.error or "") for r in res_blk)


def test_studiopro_disabled_insert_mapping_gain_only_mixtool_patch_unbypass_and_strict_mixtool_block(
    tmp_path: Path,
) -> None:
    from songlib.lowlevel import build_mixtool_fxpreset_bytes

    dirty_mixtool_xml = (
        build_mixtool_fxpreset_bytes(gain_db=0.0)
        .replace(b'phaseflipleft="0"', b'phaseflipleft="1"')
        .replace(b'dcblock="0"', b'dcblock="1"')
    )
    mixtool_spec = build_mixtool_insert_spec(0.0)
    dirty_spec = songlib.SongInsertSpec(
        name=mixtool_spec.name, class_id=mixtool_spec.class_id,
        bypassed=True, disabled=True, preset_bytes=dirty_mixtool_xml,
    )
    disabled_comp = songlib.SongInsertSpec(
        name="DisabledComp", class_id="{00000000-0000-0000-0000-000000000099}", disabled=True,
    )
    tpl_path = tmp_path / "DirtyMixtool.song"
    b = songlib.SongSessionBuilder(title="DirtyMixtool")
    b.add_bus("MixBus", kind="AudioGroupChannel", output_name="Main", inserts=(dirty_spec,))
    b.add_bus_folder("Drums", output_name="MixBus")
    b.add_bus_folder("Bass", output_name="MixBus")
    b.add_bus_folder("DisabledSlot1Bus", output_name="MixBus", inserts=(disabled_comp,))
    b.save(tpl_path)

    # 1. Disabled insert maps to is_active=False (yet still counts as a template insert requiring Slot 1 staging!);
    # dirty/bypassed/disabled Mixtool is recognized as supported_trim.
    mmap = studiopro_to_mixer_session(songlib.SongSession.open(tpl_path), trim_plugin=TRIM_PLUGIN_MIXTOOL)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["DisabledSlot1Bus"].inserts[0].is_active is False
    assert not has_active_non_trim_inserts(by_name["DisabledSlot1Bus"], mmap.mixer.trim_policy)  # type: ignore[arg-type]
    assert has_non_trim_inserts(by_name["DisabledSlot1Bus"], mmap.mixer.trim_policy)  # type: ignore[arg-type]
    assert by_name["MixBus"].slot_a_inspection is not None and by_name["MixBus"].slot_a_inspection.status == "supported_trim"
    assert by_name["MixBus"].slot_a_trim is not None and by_name["MixBus"].slot_a_trim.is_bypassed is True

    # 2. Export under Mixtool activates/unbypasses FX01 and patches ONLY gain while preserving phaseflipleft & dcblock
    t1 = _tone_wav(tmp_path / "K.wav", peak_lin=0.8)
    t2 = _tone_wav(tmp_path / "B.wav", peak_lin=0.8, freq=330.0)
    cfg = {**default_config(), "studiopro_trim_plugin": TRIM_PLUGIN_MIXTOOL, "studiopro_stage_bus_faders": True}
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg,
        transfer_manifest=[TransferEntry("e1", "K.wav", "K"), TransferEntry("e2", "B.wav", "B")],
    )
    proc = StudioProDawProcessor(instance_id="studiopro_0", template_name="DirtyMT", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    folders = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {"e1": folders["Drums"], "e2": folders["Bass"]}
    out_song = tmp_path / "out_sp" / "Patched.song"
    res = proc.transfer(sess, str(out_song))
    assert res and all(r.success for r in res), [r.error for r in res if not r.success]
    opened = songlib.SongSession.open(out_song)
    mix_ch = next(ch for ch in opened.channels if ch.name == "MixBus")
    ins0 = mix_ch.inserts[0]
    assert ins0.bypassed is False and ins0.disabled is False
    with ZipFile(out_song, "r") as zf:
        preset_text = zf.read(ins0.preset_path).decode("utf-8")
    assert 'phaseflipleft="1"' in preset_text and 'dcblock="1"' in preset_text and 'gain="1.0"' not in preset_text

    # 3. Unrelated plugin in Slot 1 under Mixtool blocks export cleanly; switching to InputFX succeeds
    blk_path = tmp_path / "BlockedMT.song"
    b2 = songlib.SongSessionBuilder(title="BlockedMT")
    b2.add_bus(
        "MixBus", kind="AudioGroupChannel", output_name="Main",
        inserts=(songlib.SongInsertSpec(name="SSLComp", class_id="{00000000-0000-0000-0000-000000000042}"),),
    )
    b2.add_bus_folder("Drums", output_name="MixBus")
    b2.add_bus_folder("Bass", output_name="MixBus")
    b2.save(blk_path)
    proc_blk = StudioProDawProcessor(instance_id="studiopro_1", template_name="BlkMT", template_path=str(blk_path))
    proc_blk.configure(cfg)
    proc_blk.fetch(sess)
    f2 = {f["name"]: f["id"] for f in sess.daw_state[proc_blk.id]["folders"]}
    sess.daw_state[proc_blk.id]["assignments"] = {"e1": f2["Drums"], "e2": f2["Bass"]}
    res_blk = proc_blk.transfer(sess, str(tmp_path / "out_blk" / "ShouldFail.song"))
    assert any(not r.success and "SSLComp" in (r.error or "") and "InputFX" in (r.error or "") for r in res_blk)

    sess.config["studiopro_trim_plugin"] = TRIM_PLUGIN_INPUT_FX
    proc_blk.configure(sess.config)
    res_fx = proc_blk.transfer(sess, str(tmp_path / "out_fx" / "OkInputFX.song"))
    assert res_fx and all(r.success for r in res_fx), [r.error for r in res_fx if not r.success]


def test_protools_atomic_slot_a_replace_and_unbypass_offline_roundtrip(tmp_path: Path) -> None:
    import struct

    from ptxlib import PtxPatchBuilder, PtxSession
    from ptxlib.lowlevel import build_zchunk, decrypt_ptx, encrypt_ptx, find_zchunk_offset, resize_zchunk_ancestors, shift_index_0002
    from tests.unit._ptx_fixtures import _build_clean_template_ptxt

    # Build a clean template where KIK has an empty 0x2627 Slot A, then seed inactive TrackControl on KIK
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
    seed_ptx = PtxPatchBuilder.from_bytes(encrypt_ptx(bytes(buf), xd))
    seed_ptx.set_slot_a_trim_gains(
        {"KIK": 0.0}, allow_auto_insert=True, preferred_plugin_id="trackcontrol", allow_donorless_synthesis=True,
    )
    seed_bytes, _seed_summary = seed_ptx.build()
    ptxt = tmp_path / "WithTC.ptxt"
    ptxt.write_bytes(seed_bytes)
    assert PtxSession.from_file(ptxt).track_by_name("KIK").slot_a_trim.plugin_id == "trackcontrol"  # type: ignore[union-attr]

    t1 = _tone_wav(tmp_path / "K1.wav", peak_lin=0.85)
    t2 = _tone_wav(tmp_path / "K2.wav", peak_lin=0.85, freq=330.0)
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config={}, project_name="ReplacePT",
        transfer_manifest=[TransferEntry("K1.wav", "K1.wav", "K1"), TransferEntry("K2.wav", "K2.wav", "K2")],
    )
    folders = read_template_folders_from_ptxt(ptxt)
    kik_id = next(f["id"] for f in folders if f["name"] == "KIK")
    avail = AaxTrimAvailability(cache_available=False, available_plugins=frozenset({"trim", "trackcontrol", "protility"}), variants_by_plugin={})

    # Explicit 'protility' replaces Slot A TrackControl -> active Protility atomically!
    plan = build_protools_creation_plan(
        ptxt, sess, {"K1.wav": kik_id, "K2.wav": kik_id}, folders,
        trim_plugin="protility", aax_availability=avail,
    )
    assert "KIK" in plan.replace_slot_a_trim_tracks
    out_dir = tmp_path / "out_pt"
    out_dir.mkdir()
    out = execute_offline_ptx_creation(plan, out_dir)
    written = PtxSession.from_file(out.write_result.ptx_path)
    kik_after = written.track_by_name("KIK")
    assert kik_after is not None and kik_after.slot_a_trim is not None
    assert kik_after.slot_a_trim.plugin_id == "protility" and kik_after.slot_a_trim.is_active is True
    assert kik_after.slot_a_trim.gain_db < 0.0


def test_logic_slot1_label_strict_export_and_cubase_routing_folder_pre_gain(tmp_path: Path) -> None:
    import shutil

    from logicxkit.logic._edit import bump_track_count
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stack_summing import create_summing_stack
    from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks
    from logicxkit.logic.services.mixer.add_plugin import add_plugin
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logic.services.mixer.plugin_library import find_donor, load_library
    from logicxkit.logic.services.mixer.slot_width import STEREO
    from logicxkit.logic.services.mixer.transplant import slot_class_version
    from logicxkit.logic.services.stream.validate import writing_formats
    from logicxkit.logicx.container import project_data
    from logicxkit.utils.data import data_dirs

    from sessionpreplib.daw_processors.logic_audit import SUPPORTED_LOGIC_FORMATS, resolve_blank_logic_seed
    from sessionpreplib.daw_processors.logic_writer import apply_slot1_utility_gain

    # 1. Logic Pro: native plugin 183 displays "Utility -> Gain" (never raw "183") and unrelated Slot 1 blocks export
    seed = resolve_blank_logic_seed()
    assert seed is not None
    tpl_lg = tmp_path / "LogicBlk.logicx"
    shutil.copytree(seed, tpl_lg)
    df = tpl_lg / "Alternatives" / "000" / "ProjectData"
    raw = df.read_bytes()
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        oid = int(read_tracks(raw)[0]["object_id"])
        raw, _stk = create_summing_stack(raw, name="KIK", members=[oid])
        stk_oid = int(read_stacks(raw)[0].object_id)
        stk_owner = bound_channels(raw)[stk_oid]
        raw_gain, ok = apply_slot1_utility_gain(raw, stk_owner, -2.0, stereo=True, object_id=stk_oid)
    assert ok
    mmap_gain = logic_to_mixer_session(raw_gain, sample_rate=48000)
    kik_g = next(t for t in mmap_gain.mixer.tracks if t.name == "KIK")
    assert kik_g.inserts[0].plugin_name == LOGIC_GAIN_PLUGIN_NAME

    # Put a non-Gain plugin (Channel EQ) in Slot 1 of KIK -> strict export blocks!
    eq_donor = find_donor(load_library(data_dirs("donors")), "Channel EQ", width=STEREO, version=slot_class_version(raw))
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        raw_blk, _ = add_plugin(raw, stk_owner, eq_donor.raw, at=1, id_offsets=eq_donor.id_offsets, type_id=eq_donor.type_id)
    df.write_bytes(raw_blk)
    bump_track_count(df, by=1)
    assert project_data(find_project(tpl_lg))

    t1 = _tone_wav(tmp_path / "K1.wav", peak_lin=0.85)
    t2 = _tone_wav(tmp_path / "K2.wav", peak_lin=0.85, freq=330.0)
    cfg = {**default_config(), "logic_stage_bus_faders": True, "logic_apply_trim_gain": True}
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg, project_name="BlkLogic",
        transfer_manifest=[TransferEntry("e1", "K1.wav", "K1"), TransferEntry("e2", "K2.wav", "K2")],
    )
    proc_lg = LogicDawProcessor(instance_index=0, template_name="BlkLG", template_path=str(tpl_lg))
    proc_lg.configure(cfg)
    proc_lg.fetch(sess)
    kik_fid = next(f["id"] for f in sess.daw_state[proc_lg.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc_lg.id]["assignments"] = {"e1": kik_fid, "e2": kik_fid}
    res_lg = proc_lg.transfer(sess, str(tmp_path / "ShouldFail.logicx"))
    assert any(not r.success and "Slot 1" in (r.error or "") for r in res_lg)

    # 2. Cubase: intermediate RoutingFolder with active insert stages cleanly via native Pre-Gain (never blocks Slot 1!)
    cpr_bytes, _cpr_res = build_offline_cpr_bytes(
        cprlib.OfflineCprWriteRequest(
            folders=(OfflineFolderRequest("DRUMS"), OfflineFolderRequest("BASS")),
            group_channels=(
                OfflineGroupChannelRequest(
                    "DRUMS", folder="DRUMS", link_to_folder=True, output_bus="MIX",
                    inserts=(OfflineInsertSpec("Compressor", "565354434F4D50000000000000000001", slot_index=0, active=True),),
                ),
                OfflineGroupChannelRequest("BASS", folder="BASS", link_to_folder=True, output_bus="MIX"),
                OfflineGroupChannelRequest("MIX", output_bus="Stereo Out"),
            ),
        )
    )
    cpr_tpl = tmp_path / "CubaseFolder.cpr"
    cpr_tpl.write_bytes(cpr_bytes)
    cb_mmap = cubase_to_mixer_session(cprlib.CprSession.from_bytes(cpr_bytes))
    assert cb_mmap.mixer.trim_policy is not None and cb_mmap.mixer.trim_policy.pre_slot_a is True
    assert cb_mmap.mixer.trim_policy.slot_label == "Pre-Gain"
    proc_cb = CubaseDawProcessor(instance_id="cubase_0", template_name="CB", template_path=str(cpr_tpl))
    proc_cb.configure(default_config())
    proc_cb.fetch(sess)
    cb_folders = {f["name"]: f["id"] for f in sess.daw_state[proc_cb.id]["folders"]}
    sess.daw_state[proc_cb.id]["assignments"] = {"e1": cb_folders["DRUMS"], "e2": cb_folders["BASS"]}
    g_cb = proc_cb.preview_signal_flow(sess)
    assert g_cb is not None and g_cb.slot_label == "Pre-Gain" and not g_cb.blocked_nodes
    assert g_cb.nodes["DRUMS"].staged and g_cb.nodes["DRUMS"].recommended_trim_db < 0.0


def test_dawproject_leading_equalizer_auto_patch_unloaded_eq_and_notch_band_regression(tmp_path: Path) -> None:
    """In-place Auto patch activates & patches Slot 1 VST3 behind Cubase <Equalizer>; unloaded/notch EQ behave accurately."""
    eq_xml = """<Project version="1.0"><Application name="Cubase" version="16.0"/><Structure>
      <Channel id="ch_m" role="master" audioChannels="2" name="Master"/>
      <Track id="f_unloaded" name="UnloadedEq" contentType="tracks">
        <Channel id="ch_u" role="submix" audioChannels="2" name="UnloadedEq" destination="ch_mix">
          <Devices><Equalizer id="eq_u" deviceName="EQ" loaded="false"><Enabled value="true"/>
            <Band type="bell"><Enabled value="true"/><Gain value="6.0" unit="decibel"/></Band>
          </Equalizer></Devices>
        </Channel>
      </Track>
      <Track id="f_notch" name="NotchEq" contentType="tracks">
        <Channel id="ch_n" role="submix" audioChannels="2" name="NotchEq" destination="ch_mix">
          <Devices><Equalizer id="eq_n" deviceName="EQ" loaded="true"><Enabled value="true"/>
            <Band type="notch"><Enabled value="true"/></Band>
          </Equalizer></Devices>
        </Channel>
      </Track>
      <Channel id="ch_mix" role="submix" audioChannels="2" name="MIX BUS" destination="ch_m">
        <Devices>
          <Equalizer id="eq_m" deviceName="EQ" loaded="true"><Enabled value="true"/></Equalizer>
          <Vst3Plugin id="p_tc" name="TrackControl" deviceID="56534544-4754-4354-7261-636B436F6E74"
                      deviceName="TrackControl" deviceVendor="DMG Audio" deviceRole="audioFX" loaded="false">
            <Enabled value="false"/><State path="plugins/tc_mix.vstpreset"/>
          </Vst3Plugin>
        </Devices>
      </Channel>
    </Structure></Project>"""
    tpl = tmp_path / "CubaseEqAuto.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", eq_xml)
        zf.writestr("metadata.xml", "<MetaData/>")
        zf.writestr("plugins/tc_mix.vstpreset", synthesize_trackcontrol_vstpreset(0.0))

    with ZipFile(tpl, "r") as zf:
        mmap = dawproject_xml_to_mixer_session(
            ET.fromstring(zf.read("project.xml")),
            lambda p: zf.read(p) if p in zf.namelist() else None,
            apply_trim_gain=True, preferred_trim_plugin="auto",
        )
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert not has_active_non_trim_inserts(by_name["UnloadedEq"], mmap.mixer.trim_policy)  # type: ignore[arg-type]
    assert has_active_non_trim_inserts(by_name["NotchEq"], mmap.mixer.trim_policy)  # type: ignore[arg-type]

    t1 = _tone_wav(tmp_path / "A.wav", peak_lin=0.8)
    t2 = _tone_wav(tmp_path / "B.wav", peak_lin=0.8, freq=330.0)
    cfg = {**default_config(), "dawproject_trim_plugin": "auto", "dawproject_apply_trim_gain": True}
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg,
        transfer_manifest=[TransferEntry("e1", "A.wav", "A"), TransferEntry("e2", "B.wav", "B")],
    )
    proc = DawProjectDawProcessor(template_path=str(tpl), template_fader_ceiling_db=6.0)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "f_unloaded", "e2": "f_notch"}
    out_dp = tmp_path / "AutoPatched.dawproject"
    res = proc.transfer(sess, str(out_dp))
    assert res and all(r.success for r in res), [r.error for r in res if not r.success]
    with ZipFile(out_dp, "r") as zf:
        out_root = ET.fromstring(zf.read("project.xml"))
        mix_vst = out_root.find(".//Channel[@id='ch_mix']/Devices/Vst3Plugin")
        assert mix_vst is not None and mix_vst.get("loaded") == "true"
        en_el = mix_vst.find("Enabled")
        assert en_el is not None and en_el.get("value") == "true"
        donor = inspect_vst3_slot1_trim(mix_vst, lambda p: zf.read(p) if p in zf.namelist() else None)
        assert donor is not None and donor.plugin_id == "trackcontrol" and donor.trim_info.gain_db < 0.0


def test_replaced_trim_omits_false_unsimulated_inserts_and_renders_graph_repl_badge() -> None:
    """Replacing an active Slot 1 Trim does not flag the replaced trim as an unsimulated insert and shows (repl)."""
    from sessionprepgui.daw.signal_flow_graph_view import _card_metric_lines
    from sessionprepgui.daw.signal_flow_panel import _collect_unsimulated_inserts, _node_notes

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    hot = np.column_stack([0.8 * np.sin(2.0 * np.pi * 220.0 * t), 0.8 * np.sin(2.0 * np.pi * 220.0 * t)])
    tc_active = _make_trim("trackcontrol", "TrackControl", active=True, bypassed=False)
    pr_donor = _make_trim("protility", "Protility", active=True, bypassed=False)
    policy = TrimPolicyConfig(
        preferred_plugin_id="protility", preferred_plugin_label="Protility",
        slot_label="Slot 1", next_slot_label="Slot 2", donor_by_format={"Stereo": pr_donor},
    )
    tracks = (
        MixerTrack("K1", "Audio", "Stereo", 0, None, False, "MIX", "", 0.0, None, None, False, False),
        MixerTrack("K2", "Audio", "Stereo", 1, None, False, "MIX", "", 0.0, None, None, False, False),
        MixerTrack(
            "MIX", "Aux", "Stereo", 2, "MIX", True, "Out 1-2", "", 0.0, None, None, False, False,
            inserts=(MixerInsert(0, "TrackControl", is_active=True, is_bypassed=False),),
            slot_a_trim=tc_active,
        ),
    )
    mixer = MixerSession(sr, tracks, donor_trim_by_format={"Stereo": pr_donor}, trim_policy=policy)
    leaves = {"K1": LeafAudioInput(hot, sr, 0.0, 0.0), "K2": LeafAudioInput(hot, sr, 0.0, 0.0)}
    graph = build_signal_flow(mixer, leaves, stage_bus_faders=True, attenuate_only=True, strict_slot_a=True)
    gd = graph.to_dict()
    assert gd["balance_validation"]["unsimulated_insert_busses"] == []
    assert _collect_unsimulated_inserts(gd) == ([], 0)
    mix_d = gd["nodes"]["MIX"]
    notes = _node_notes(mix_d, staging_enabled=True, daw_mode="reaper")
    assert "insert: TrackControl" not in notes
    assert "(replace TrackControl)" in notes
    rows = _card_metric_lines("terminal", mix_d, 0.0, -6.0, True, daw_mode="reaper")
    trim_row = next(v for lbl, v, _c in rows if lbl == "S1")
    assert "(repl)" in trim_row


def test_reaper_v7_golden_framing_and_post_prune_auto_donor_consistency(tmp_path: Path) -> None:
    """Synthesized REAPER 7 VST3 blocks match verified 68-byte framing, and post-prune Auto stays consistent."""
    import base64
    import struct

    # 1. Golden 68-byte prefix/header + 14-byte all-zero trailer invariant for TrackControl & Protility
    for pid, exp_uid_hash in (("trackcontrol", 1809842180), ("protility", 1508553160)):
        donor = synthesize_reaper_vst3_donor(pid)
        raw = base64.b64decode("".join(line.strip() for line in donor.raw_lines))
        uid_hash, magic = struct.unpack_from("<II", raw, 0)
        assert uid_hash == exp_uid_hash and magic == 0xFEED5EEE
        outer_len, ver1, flags, comp_len, one2 = struct.unpack_from("<5I", raw, 48)
        assert (ver1, flags, one2) == (1, 0, 1)
        assert outer_len == 16 + comp_len
        assert raw[68 + comp_len :] == b"\x00" * 14

    # 2. When an unused folder carrying the only Protility donor is pruned under Auto, written plugin matches solver plan
    pr_donor = synthesize_reaper_vst3_donor("protility")
    pr_vst = RppChunk(tag="VST", args=list(pr_donor.vst_header_args), children=[RppLine(ln) for ln in pr_donor.raw_lines])
    rpp_ast = RppChunk(
        tag="REAPER_PROJECT", args=["0.1", '"7.15"', "0"],
        children=[
            RppLine("SAMPLERATE 48000 0 0"),
            RppChunk(tag="TRACK", args=["{F-USED}"], children=[
                RppLine('NAME "USED"'), RppLine("VOLPAN 1 0 -1 -1 1"), RppLine("ISBUS 1 1"),
                RppLine("TRACKID {F-USED}"), RppLine("MAINSEND 1 0"),
            ]),
            RppChunk(tag="TRACK", args=["{T-END1}"], children=[
                RppLine('NAME "UChild"'), RppLine("VOLPAN 1 0 -1 -1 1"), RppLine("ISBUS 2 -1"),
                RppLine("TRACKID {T-END1}"), RppLine("MAINSEND 1 0"),
            ]),
            RppChunk(tag="TRACK", args=["{F-DEAD}"], children=[
                RppLine('NAME "UNUSED"'), RppLine("VOLPAN 1 0 -1 -1 1"), RppLine("ISBUS 1 1"),
                RppLine("TRACKID {F-DEAD}"), RppLine("MAINSEND 1 0"),
                RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), pr_vst]),
            ]),
            RppChunk(tag="TRACK", args=["{T-END2}"], children=[
                RppLine('NAME "DChild"'), RppLine("VOLPAN 1 0 -1 -1 1"), RppLine("ISBUS 2 -1"),
                RppLine("TRACKID {T-END2}"), RppLine("MAINSEND 1 0"),
            ]),
        ],
    )
    tpl_path = tmp_path / "PruneDonor.rpp"
    tpl_path.write_text(serialize_rpp(rpp_ast), encoding="utf-8")
    t1 = _tone_wav(tmp_path / "A.wav", peak_lin=0.8)
    t2 = _tone_wav(tmp_path / "B.wav", peak_lin=0.8, freq=330.0)
    cfg = {
        **default_config(), "reaper_trim_plugin": "auto",
        "reaper_stage_bus_faders": True, "reaper_remove_empty_folders": True,
    }
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg,
        transfer_manifest=[TransferEntry("A.wav", "A.wav", "A"), TransferEntry("B.wav", "B.wav", "B")],
    )
    proc = ReaperDawProcessor(instance_id="reaper_0", template_name="PruneD", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    used_fid = next(f["id"] for f in sess.daw_state[proc.id]["folders"] if f["name"] == "USED")
    sess.daw_state[proc.id]["assignments"] = {"A.wav": used_fid, "B.wav": used_fid}
    out_rpp = tmp_path / "out_prune" / "Pruned.rpp"
    res = proc.transfer(sess, str(out_rpp))
    assert res and all(r.success for r in res), [r.error for r in res if not r.success]
    used_trk = next(t for t in parse_rpp(out_rpp.read_text(encoding="utf-8")).find_chunks("TRACK") if track_name(t) == "USED")
    written_trim = inspect_reaper_slot1_trim(used_trk)
    sf_node = sess.daw_state[proc.id]["signal_flow"]["nodes"]["USED"]
    assert written_trim is not None and written_trim.plugin_id == sf_node["slot_a_trim_id"] == "jsfx_volume"


def test_cubase_native_pre_gain_stages_all_active_folders_and_powered_off_submix_chains(tmp_path: Path) -> None:
    """Cubase native Pre-Gain stages insertless Folders and powered-off submix buses while exempting post-terminal."""
    off_eq = OfflineInsertSpec("Pro-Q 4", "56535446513400000000000000000001", slot_index=1, active=False)
    cpr_bytes, _ = build_offline_cpr_bytes(
        cprlib.OfflineCprWriteRequest(
            folders=(OfflineFolderRequest("KIK"), OfflineFolderRequest("BAS")),
            group_channels=(
                OfflineGroupChannelRequest("KIK", folder="KIK", link_to_folder=True, output_bus="cKIK"),
                OfflineGroupChannelRequest("BAS", folder="BAS", link_to_folder=True, output_bus="cBAS"),
                OfflineGroupChannelRequest("cKIK", output_bus="MIX 1", inserts=(off_eq,)),
                OfflineGroupChannelRequest("cBAS", output_bus="MIX 1", inserts=(off_eq,)),
                OfflineGroupChannelRequest("MIX 1", output_bus="MIX 2"),
                OfflineGroupChannelRequest("MIX 2", output_bus="Stereo Out"),
            ),
        )
    )
    tpl = tmp_path / "PoweredOffMixTemplate.cpr"
    tpl.write_bytes(cpr_bytes)
    t1 = _tone_wav(tmp_path / "kick.wav", peak_lin=0.25, freq=110.0)
    t2 = _tone_wav(tmp_path / "bass.wav", peak_lin=0.25, freq=165.0)
    for tc in (t1, t2):
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            processor_id="bimodal_normalize", classification="RMS", method="RMS",
            gain_db=-2.0, data={"gain_db": -2.0, "fader_offset": -4.0},
        )
    cfg = {**default_config(), "cubase_stage_bus_faders": True, "cubase_apply_trim_gain": True}
    sess = SessionContext(
        tracks=[t1, t2], output_tracks=[t1, t2], config=cfg,
        transfer_manifest=[TransferEntry("e1", "kick.wav", "Kick"), TransferEntry("e2", "bass.wav", "Bass")],
    )
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="CB", template_path=str(tpl), fader_ceiling_db=6.0)
    proc.configure(cfg)
    proc.fetch(sess)
    fmap = {f["name"]: f["id"] for f in sess.daw_state[proc.id]["folders"]}
    sess.daw_state[proc.id]["assignments"] = {"e1": fmap["KIK"], "e2": fmap["BAS"]}

    g = proc.preview_signal_flow(sess)
    assert g is not None and not g.blocked_nodes
    assert g.balance_validation["status"] in ("verified", "converged_shifted")
    assert g.balance_validation["converged"] is True
    for bname in ("KIK", "BAS", "cKIK", "cBAS", "MIX 1"):
        nd = g.nodes[bname]
        assert nd.staged is True and nd.governing in ("Peak", "RMS"), f"{bname} must be staged"
        assert nd.slot_a_trim_plugin == "Channel Pre-Gain" and not nd.slot_a_trim_auto_insert
    assert abs(g.nodes["KIK"].recommended_trim_db) > 0.1
    assert g.nodes["MIX 2"].is_post_terminal is True and g.nodes["MIX 2"].staged is False

    out_cpr = tmp_path / "out_cb" / "Staged.cpr"
    res = proc.transfer(sess, str(out_cpr))
    assert res and all(r.success for r in res), [r.error for r in res if not r.success]
    written = cprlib.CprSession.from_file(out_cpr)
    ch_by_name = {c.name: c for c in written.channels}
    assert (ch_by_name["KIK"].pre_gain_db or 0.0) == pytest.approx(g.nodes["KIK"].recommended_trim_db, abs=0.1)
    assert (ch_by_name["cKIK"].pre_gain_db or 0.0) == pytest.approx(g.nodes["cKIK"].recommended_trim_db, abs=0.1)
    assert abs(ch_by_name["MIX 2"].pre_gain_db or 0.0) < 0.05


def test_slot1_plugin_buses_stage_powered_off_slot2_inserts_and_block_powered_off_slot1_conflicts() -> None:
    """Powered-off/bypassed Slot 2 template inserts trigger Slot 1 auto-insert; powered-off Slot 1 unrelated plugin blocks."""
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    hot = np.column_stack([0.8 * np.sin(2.0 * np.pi * 220.0 * t), 0.8 * np.sin(2.0 * np.pi * 220.0 * t)])
    tc_donor = _make_trim("trackcontrol", "TrackControl")
    policy = TrimPolicyConfig(
        preferred_plugin_id="auto", preferred_plugin_label="Auto", slot_label="Slot 1", next_slot_label="Slot 2",
        donor_by_format={"Stereo": tc_donor},
    )
    tracks = (
        MixerTrack("K1", "Audio", "Stereo", 0, None, False, "OFF_S2", "OFF_S2", 0.0, None, None, False, False),
        MixerTrack("B1", "Audio", "Stereo", 1, None, False, "OFF_S1", "OFF_S1", 0.0, None, None, False, False),
        MixerTrack(
            "OFF_S2", "Aux", "Stereo", 2, "OFF_S2", True, "MIX", "", 0.0, None, None, False, False,
            inserts=(MixerInsert(1, "SSL 4K E", is_active=False, is_bypassed=False),),
        ),
        MixerTrack(
            "OFF_S1", "Aux", "Stereo", 3, "OFF_S1", True, "MIX", "", 0.0, None, None, False, False,
            inserts=(MixerInsert(0, "PSP Metra", is_active=True, is_bypassed=True),),
        ),
        MixerTrack("MIX", "Aux", "Stereo", 4, "MIX", True, "Out 1-2", "", 0.0, None, None, False, False),
    )
    assert has_non_trim_inserts(tracks[2], policy) is True
    assert has_non_trim_inserts(tracks[3], policy) is True
    mixer = MixerSession(sr, tracks, donor_trim_by_format={"Stereo": tc_donor}, trim_policy=policy)
    leaves = {"K1": LeafAudioInput(hot, sr, 0.0, 0.0), "B1": LeafAudioInput(hot, sr, 0.0, 0.0)}
    g = build_signal_flow(mixer, leaves, stage_bus_faders=True, attenuate_only=True, strict_slot_a=False)
    assert g.nodes["OFF_S2"].staged is True and g.nodes["OFF_S2"].slot_a_trim_auto_insert is True
    assert "OFF_S1" in g.blocked_nodes and "PSP Metra" in g.blocked_nodes["OFF_S1"]
