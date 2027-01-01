"""Unit tests for Cubase / Nuendo signal-flow adapter, Channel Strip Pre-Gain, tGgF links, VCA, and pan laws."""

from __future__ import annotations

from pathlib import Path

import cprlib
from cprlib import (
    CprChannel,
    CprDirectRouting,
    CprDirectRoutingSlot,
    CprFolderNode,
    CprSession,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineFxChannelRequest,
    OfflineGroupChannelRequest,
    OfflineInsertSpec,
    OfflineLinkGroupRequest,
    OfflineSendSpec,
    OfflineVcaFaderRequest,
    build_offline_cpr_bytes,
)
import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.cubase_audit import (
    CUBASE_DEFAULT_FADER_CEILING_DB,
    parse_cubase_pan_law_db,
)
from sessionpreplib.daw_processors.cubase_signal_flow import (
    CUBASE_PRE_GAIN_MAX_DB,
    CUBASE_PRE_GAIN_MIN_DB,
    collect_cubase_assignable_folders,
    cubase_pre_gain_trim_info,
    cubase_to_mixer_session,
    normalize_cubase_gain_mode,
    resolve_cubase_track_staging,
)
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
        filename=name,
        filepath=str(p),
        audio_data=None,
        samplerate=sr,
        channels=ch,
        total_samples=sr,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=1.0,
        group=grp,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        classification="RMS",
        gain_db=gain_db,
        method="rms",
        data={"gain_db": gain_db, "fader_offset": -gain_db},
    )
    return tc


def test_cubase_track_staging_preserves_balance_ceiling_and_normalizers(tmp_path: Path) -> None:
    tc_hot = _make_wav_track(tmp_path, "hot_snare.wav", 0.9, gain_db=-10.0)
    tc_quiet = _make_wav_track(tmp_path, "quiet_pad.wav", 0.25, gain_db=4.4)
    cfg = default_config()
    cfg["_fader_ceiling_db"] = CUBASE_DEFAULT_FADER_CEILING_DB
    sess = SessionContext(
        tracks=[tc_hot, tc_quiet],
        output_tracks=[tc_hot, tc_quiet],
        config=cfg,
        processors=[PeakCappedRmsProcessor()],
    )

    apply_group_gains(sess, linked_groups=set(), headroom_db=2.0, anchor=None, allow_disk_reload=False)
    p_hot = resolve_cubase_track_staging(sess, tc_hot, gain_mode="clip_gain_and_fader", fader_ceiling_db=6.0)
    p_quiet = resolve_cubase_track_staging(sess, tc_quiet, gain_mode="clip_gain_and_fader", fader_ceiling_db=6.0)
    assert p_hot.fader_db <= 6.01
    assert abs((p_hot.clip_gain_db + p_hot.fader_db) - (p_quiet.clip_gain_db + p_quiet.fader_db)) < 0.01

    tc_raw = _make_wav_track(tmp_path, "raw_hot.wav", 0.9, gain_db=-10.0)
    sess_raw = SessionContext(tracks=[tc_raw], output_tracks=[tc_raw], config=cfg)
    p_cg = resolve_cubase_track_staging(sess_raw, tc_raw, gain_mode="clip_gain_and_fader", fader_ceiling_db=6.0)
    assert p_cg.fader_db == pytest.approx(6.0, abs=0.01)
    assert (p_cg.clip_gain_db + p_cg.fader_db) == pytest.approx(0.0, abs=0.01)

    p_tr = resolve_cubase_track_staging(
        sess_raw, tc_raw, gain_mode="trim_and_fader", apply_trim_gain=True, fader_ceiling_db=6.0,
    )
    assert p_tr.fader_db == pytest.approx(6.0, abs=0.01)
    assert (p_tr.trim_gain_db + p_tr.fader_db) == pytest.approx(0.0, abs=0.01)

    sess_u = SessionContext(tracks=[tc_quiet], output_tracks=[tc_quiet], config=cfg, gain_staging_mode=GAIN_STAGING_UNITY)
    pu = resolve_cubase_track_staging(sess_u, tc_quiet, gain_mode="clip_gain_and_fader")
    assert pu.clip_gain_db == pytest.approx(4.4, abs=0.01) and pu.fader_db == pytest.approx(0.0)

    sess_off = SessionContext(tracks=[tc_quiet], output_tracks=[tc_quiet], config=cfg, gain_staging_mode=GAIN_STAGING_OFF)
    poff = resolve_cubase_track_staging(sess_off, tc_quiet, gain_mode="clip_gain_and_fader")
    assert poff.clip_gain_db == 0.0 and poff.trim_gain_db == 0.0 and poff.fader_db == 0.0

    p_no_trim = resolve_cubase_track_staging(sess_raw, tc_raw, gain_mode="trim_and_fader", apply_trim_gain=False)
    assert p_no_trim.trim_gain_db == 0.0 and p_no_trim.fader_db == 0.0

    assert normalize_cubase_gain_mode("event_gain_and_fader") == "clip_gain_and_fader"
    assert normalize_cubase_gain_mode("event_gain_unity") == "clip_gain_and_fader"
    assert normalize_cubase_gain_mode("trim") == "trim_and_fader"
    assert normalize_cubase_gain_mode("clip_gain") == "clip_gain_and_fader"

    info = cubase_pre_gain_trim_info()
    assert info.pre_slot_a is True
    assert info.min_db == CUBASE_PRE_GAIN_MIN_DB and info.max_db == CUBASE_PRE_GAIN_MAX_DB


def test_cubase_pan_law_codes_and_label_parsing() -> None:
    assert parse_cubase_pan_law_db(1) == -6.0
    assert parse_cubase_pan_law_db(4) == 0.0
    assert parse_cubase_pan_law_db(6) == -3.0
    assert parse_cubase_pan_law_db(None, "Equal Power") == -3.0
    assert parse_cubase_pan_law_db(None, "-4.5 dB") == -4.5
    assert parse_cubase_pan_law_db(None, None) == -3.0


def test_cubase_assignable_folders_tggf_inherited_subfolder_and_standalone_groups() -> None:
    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        pan_law_code=6,
        folders=(
            OfflineFolderRequest(name="DRUMS"),
            OfflineFolderRequest(name="OH_Sub", parent_folder="DRUMS"),
            OfflineFolderRequest(name="PlainTop"),
        ),
        group_channels=(
            OfflineGroupChannelRequest(name="MIX BUS", channels=2, output_bus="Stereo Out"),
            # Differently named linked Group Channel attached to DRUMS folder via tGgF!
            OfflineGroupChannelRequest(
                name="DRM_GRP", channels=2, folder="DRUMS", link_to_folder=True, output_bus="MIX BUS",
            ),
            # Standalone Group Channel not linked to any folder
            OfflineGroupChannelRequest(name="BASS_BUS", channels=2, output_bus="MIX BUS"),
        ),
    )
    cpr_bytes, _ = build_offline_cpr_bytes(req)
    sess = CprSession.from_bytes(cpr_bytes)

    folders = collect_cubase_assignable_folders(sess)
    by_name = {f["name"]: f for f in folders}

    # DRUMS folder resolves exact linked Group Channel DRM_GRP (despite different name)
    assert by_name["DRUMS"]["folder_type"] == "routing"
    assert by_name["DRUMS"]["bus_name"] == "DRM_GRP"
    assert by_name["DRUMS"]["has_direct_bus"] is True
    assert by_name["DRUMS"]["output_bus_name"] == "MIX BUS"

    # Plain nested subfolder OH_Sub inherits enclosing DRM_GRP bus
    assert by_name["OH_Sub"]["folder_type"] == "basic"
    assert by_name["OH_Sub"]["parent_id"] == by_name["DRUMS"]["id"]
    assert by_name["OH_Sub"]["bus_name"] == "DRM_GRP"
    assert by_name["OH_Sub"]["has_direct_bus"] is False

    # Plain top-level folder has no bus
    assert by_name["PlainTop"]["folder_type"] == "basic"
    assert by_name["PlainTop"]["bus_name"] == ""

    # When folders exist, primary assignable list excludes standalone Group Channels (shown in Downstream Buses section)
    assert "DRM_GRP" not in by_name
    assert "BASS_BUS" not in by_name
    assert "MIX BUS" not in by_name

    # Bus-only template with zero folders falls back to exposing standalone Group Channels directly
    bus_only_req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        group_channels=(
            OfflineGroupChannelRequest(name="MIX BUS", channels=2, output_bus="Stereo Out"),
            OfflineGroupChannelRequest(name="BASS_BUS", channels=2, output_bus="MIX BUS"),
        ),
    )
    bus_only_bytes, _ = build_offline_cpr_bytes(bus_only_req)
    bus_only_by_name = {f["name"]: f for f in collect_cubase_assignable_folders(CprSession.from_bytes(bus_only_bytes))}
    assert bus_only_by_name["BASS_BUS"]["folder_type"] == "aux"
    assert bus_only_by_name["MIX BUS"]["folder_type"] == "aux"


def test_cubase_mixer_map_vca_cascade_sends_pre_gain_and_pan_law() -> None:
    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        pan_law_code=1,  # -6 dB
        folders=(OfflineFolderRequest(name="DRUMS"),),
        group_channels=(
            OfflineGroupChannelRequest(
                name="DRUMS", channels=2, folder="DRUMS", link_to_folder=True,
                output_bus="Stereo Out", pre_gain_db=-2.5,
            ),
        ),
        fx_channels=(
            OfflineFxChannelRequest(name="FX_VERB", channels=2, output_bus="Stereo Out"),
        ),
        vca_faders=(
            OfflineVcaFaderRequest(name="VCA_MASTER", controls_group="MasterLink", volume_db=-2.0),
            OfflineVcaFaderRequest(name="VCA_DRUMS", controls_group="DrumLink", volume_db=-3.0, vca_group="MasterLink"),
        ),
        link_groups=(
            OfflineLinkGroupRequest(group_id="MasterLink", name="MasterLink"),
            OfflineLinkGroupRequest(group_id="DrumLink", name="DrumLink"),
        ),
        tracks=(
            OfflineAudioTrackRequest(
                name="Kick",
                channels=1,
                folder="DRUMS",
                output_bus="DRUMS",
                vca_group="DrumLink",
                pan=-0.5,
                sends=(OfflineSendSpec(destination="FX_VERB", level_db=-12.0, pre_fader=True),),
            ),
        ),
    )
    cpr_bytes, _ = build_offline_cpr_bytes(req)
    sess = CprSession.from_bytes(cpr_bytes)

    mmap = cubase_to_mixer_session(sess, apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}

    assert mmap.pan_law_db == pytest.approx(-6.0)
    assert by_name["DRUMS"].track_type == "RoutingFolder"
    assert by_name["DRUMS"].slot_a_trim is not None
    assert by_name["DRUMS"].slot_a_trim.gain_db == pytest.approx(-2.5, abs=0.1)
    assert by_name["FX_VERB"].track_type == "Aux"
    assert by_name["Stereo Out"].track_type == "Master"

    kick = by_name["Kick"]
    assert kick.vca_offset_db == pytest.approx(-5.0, abs=0.15)
    assert kick.pan_left == pytest.approx(-50.0, abs=1.0)
    assert len(kick.sends) == 1
    assert kick.sends[0].is_pre_fader is True
    assert kick.sends[0].volume_db == pytest.approx(-12.0, abs=0.2)

    assert mmap.mixer.donor_trim_by_format is not None
    donor = mmap.mixer.donor_trim_by_format["Stereo"]
    assert donor.plugin_id == "cubase:pre_gain" and donor.pre_slot_a is True


def test_cubase_signal_flow_pre_gain_never_blocked_by_slot1_vst3_and_respects_ceiling(tmp_path: Path) -> None:
    tpl_path = tmp_path / "BusCompTemplate.cpr"
    comp = OfflineInsertSpec(
        plugin_name="Compressor",
        plugin_uid="565354434F4D50000000000000000001",
        slot_index=0,
        active=True,
    )
    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        pan_law_code=6,
        folders=(OfflineFolderRequest(name="Drums"), OfflineFolderRequest(name="Bass")),
        group_channels=(
            OfflineGroupChannelRequest(name="MixBus", channels=2, output_bus="Stereo Out", inserts=(comp,)),
            OfflineGroupChannelRequest(name="DrumSub", channels=2, output_bus="MixBus", inserts=(comp,)),
            OfflineGroupChannelRequest(
                name="Drums", channels=2, folder="Drums", link_to_folder=True,
                output_bus="DrumSub", inserts=(comp,),
            ),
            OfflineGroupChannelRequest(
                name="Bass", channels=2, folder="Bass", link_to_folder=True,
                output_bus="MixBus", inserts=(comp,),
            ),
        ),
    )
    cpr_bytes, _ = build_offline_cpr_bytes(req)
    tpl_path.write_bytes(cpr_bytes)

    t1 = _make_wav_track(tmp_path, "kick.wav", 0.5, gain_db=0.0, ch=1, grp="Drums")
    t2 = _make_wav_track(tmp_path, "snare.wav", 0.5, gain_db=0.0, ch=1, grp="Drums")
    t3 = _make_wav_track(tmp_path, "bass.wav", 0.5, gain_db=0.0, ch=1, grp="Bass")
    cfg = default_config()
    cfg["cubase_stage_bus_faders"] = True
    cfg["cubase_apply_trim_gain"] = True
    sess = SessionContext(tracks=[t1, t2, t3], output_tracks=[t1, t2, t3], config=cfg)
    sess.transfer_manifest = [
        TransferEntry("e1", "kick.wav", "Kick", "Drums"),
        TransferEntry("e2", "snare.wav", "Snare", "Drums"),
        TransferEntry("e3", "bass.wav", "Bass", "Bass"),
    ]

    proc = CubaseDawProcessor(
        instance_id="cubase_0", template_name="BusComp", template_path=str(tpl_path), fader_ceiling_db=6.0,
    )
    proc.configure(cfg)
    proc.fetch(sess)
    folders = sess.daw_state["cubase_0"]["folders"]
    drums_fid = next(f["id"] for f in folders if f["name"] == "Drums")
    bass_fid = next(f["id"] for f in folders if f["name"] == "Bass")
    assert not any(f["name"] == "DrumSub" for f in folders)
    sess.daw_state["cubase_0"]["assignments"] = {"e1": drums_fid, "e2": drums_fid, "e3": bass_fid}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    # Built-in Channel Strip Pre-Gain is pre-Slot 1: existing Slot 1 VST3 Compressors NEVER block staging
    assert graph.nodes["Drums"].slot_a_blocked_error is None
    assert graph.nodes["DrumSub"].slot_a_blocked_error is None
    assert graph.nodes["MixBus"].slot_a_blocked_error is None
    assert graph.nodes["DrumSub"].recommended_trim_db < 0.0
    assert graph.nodes["MixBus"].recommended_trim_db < 0.0
    # Bus faders never exceed configured +6.0 dB ceiling
    for bus_name, fdr_db in graph.recommended_bus_faders().items():
        assert fdr_db <= 6.01, f"{bus_name} fader {fdr_db} exceeded +6.0 dB ceiling"
    # Verify cprlib version compatibility contract
    assert hasattr(cprlib, "CprFolderNode")


def test_cubase_center_panned_stereo_buses_preserve_unity_without_phantom_boost(tmp_path: Path) -> None:
    tpl_path = tmp_path / "UnityChain.cpr"
    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        pan_law_code=6,
        folders=(OfflineFolderRequest(name="DRUMS"),),
        group_channels=(
            OfflineGroupChannelRequest(name="MIX BUS", channels=2, output_bus="Stereo Out"),
            OfflineGroupChannelRequest(
                name="DRUMS", channels=2, folder="DRUMS", link_to_folder=True, output_bus="MIX BUS",
            ),
            OfflineGroupChannelRequest(name="PANNED", channels=2, output_bus="Stereo Out", pan=-0.5),
        ),
    )
    cpr_bytes, _ = build_offline_cpr_bytes(req)
    tpl_path.write_bytes(cpr_bytes)
    sess_cpr = CprSession.from_bytes(cpr_bytes)

    # Center-panned stereo channels must map to identity pan (None, None, None), NOT (50.0, 50.0, None)
    mmap = cubase_to_mixer_session(sess_cpr, apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["DRUMS"].pan_left is None and by_name["DRUMS"].pan_right is None and by_name["DRUMS"].stereo_balance is None
    assert by_name["MIX BUS"].pan_left is None and by_name["MIX BUS"].pan_right is None and by_name["MIX BUS"].stereo_balance is None
    assert by_name["PANNED"].pan_left is None and by_name["PANNED"].pan_right is None
    assert by_name["PANNED"].stereo_balance == pytest.approx(-50.0, abs=1.0)

    # Summing a stereo stem through DRUMS -> MIX BUS -> Stereo Out at 0 dB must stay exact unity (0 dB delta)
    st = _make_wav_track(tmp_path, "oh.wav", 0.25, gain_db=0.0, ch=2, grp="Drums")
    cfg = default_config()
    cfg["cubase_stage_bus_faders"] = False
    cfg["cubase_gain_mode"] = "none"
    sess = SessionContext(tracks=[st], output_tracks=[st], config=cfg)
    sess.transfer_manifest = [TransferEntry("e1", "oh.wav", "OH", "Drums")]

    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Unity", template_path=str(tpl_path))
    proc.configure(cfg)
    proc.fetch(sess)
    drums_fid = next(f["id"] for f in sess.daw_state["cubase_0"]["folders"] if f["name"] == "DRUMS")
    sess.daw_state["cubase_0"]["assignments"] = {"e1": drums_fid}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    oh_pk = graph.nodes["OH"].post_fader_peak_db
    assert oh_pk is not None
    assert graph.nodes["DRUMS"].pre_fader_peak_db == pytest.approx(oh_pk, abs=0.05)
    assert graph.nodes["DRUMS"].post_fader_peak_db == pytest.approx(oh_pk, abs=0.05)
    assert graph.nodes["MIX BUS"].pre_fader_peak_db == pytest.approx(oh_pk, abs=0.05)
    assert graph.nodes["MIX BUS"].post_fader_peak_db == pytest.approx(oh_pk, abs=0.05)
    assert graph.nodes["Stereo Out"].post_fader_peak_db == pytest.approx(oh_pk, abs=0.05)


def test_cubase_direct_routing_fallback_no_bus_disconnection_and_folder_fallbacks() -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    req = OfflineCprWriteRequest(
        sample_rate=48000.0,
        bit_depth=24,
        pan_law_code=6,
        folders=(OfflineFolderRequest(name="Guitars"),),
        group_channels=(
            OfflineGroupChannelRequest(name="MIX BUS", channels=2, output_bus="Stereo Out"),
            OfflineGroupChannelRequest(
                name="GTR_GRP", channels=2, folder="Guitars", link_to_folder=False, output_bus="MIX BUS",
            ),
            OfflineGroupChannelRequest(name="NO_BUS_GRP", channels=2, output_bus="Stereo Out"),
        ),
    )
    cpr_bytes, _ = build_offline_cpr_bytes(req)
    sess = CprSession.from_bytes(cpr_bytes)
    mix_ch = next(c for c in sess.channels if c.name == "MIX BUS")

    # 1. Direct Routing fallback when output_bus_enabled=False, plus explicit "No Bus" stays disconnected
    patched_channels: list[CprChannel] = []
    for ch in sess.channels:
        if ch.name == "GTR_GRP":
            patched_channels.append(replace(
                ch,
                output_bus_enabled=False,
                output_bus_uid=None,
                output_bus_name=None,
                direct_routing=CprDirectRouting(
                    summing_mode=False,
                    bypassed=False,
                    slots=(
                        CprDirectRoutingSlot(slot_index=0, enabled=False, destination_uid=None, destination_name=None),
                        CprDirectRoutingSlot(slot_index=1, enabled=True, destination_uid=mix_ch.bus_uid, destination_name="MIX BUS"),
                    ),
                ),
            ))
        elif ch.name == "NO_BUS_GRP":
            patched_channels.append(replace(
                ch, output_bus_enabled=True, output_bus_uid=None, output_bus_name=None, direct_routing=None,
            ))
        else:
            patched_channels.append(ch)
    mod_sess: CprSession = SimpleNamespace(  # type: ignore[assignment]
        channels=tuple(patched_channels),
        tracks=sess.tracks,
        folders=sess.folders,
        link_groups=sess.link_groups,
        settings=sess.settings,
        info=sess.info,
    )
    mmap = cubase_to_mixer_session(mod_sess, apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["GTR_GRP"].output_bus == by_name["MIX BUS"].input_bus
    assert by_name["NO_BUS_GRP"].output_bus is None

    # 2. Unlinked sole direct child Group Channel inside plain folder binds via direct-child fallback
    unlinked_folders = tuple(
        CprFolderNode(
            name=f.name, folder_path=f.folder_path, is_system=f.is_system,
            has_group_channel=False, track_indices=f.track_indices, children=f.children,
            group_track_index=None, group_channel_index=None,
        )
        for f in sess.folders
    )
    fallback_sess: CprSession = SimpleNamespace(  # type: ignore[assignment]
        channels=sess.channels,
        tracks=sess.tracks,
        folders=unlinked_folders,
        link_groups=sess.link_groups,
        settings=sess.settings,
        info=sess.info,
    )
    assignable = collect_cubase_assignable_folders(fallback_sess)
    gtr_f = next(f for f in assignable if f["name"] == "Guitars")
    assert gtr_f["folder_type"] == "routing" and gtr_f["bus_name"] == "GTR_GRP"

    # 3. Template with 0 folders and 0 groups exposes "Top Level (No Folder)"
    flat_bytes, _ = build_offline_cpr_bytes(OfflineCprWriteRequest(sample_rate=48000.0, bit_depth=24))
    flat_sess = CprSession.from_bytes(flat_bytes)
    flat_folders = collect_cubase_assignable_folders(flat_sess)
    assert len(flat_folders) == 1
    assert flat_folders[0]["id"] == "top_level" and flat_folders[0]["name"] == "Top Level (No Folder)"
