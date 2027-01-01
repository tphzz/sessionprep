"""Unit tests for Ardour Signal Flow DAG adapter, panner mapping, VCA chains, and Input Trim."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from sessionpreplib.daw_processors.ardour_signal_flow import (
    ARDOUR_MAIN_BUS_ID,
    ardour_host_limits,
    ardour_input_trim_info,
    ardour_to_mixer_session,
    ardour_trim_policy,
    classify_ardour_buses,
    collect_ardour_assignable_folders,
)
from sessionpreplib.daw_processors.ardour_writer import (
    add_ardour_bus_and_group,
    finalize_ardour_xml_bytes,
)
from sessionpreplib.daw_processors.ardour_xml import (
    ArdourIdAllocator,
    build_blank_ardour_xml,
    db_to_linear_ardour,
    parse_ardour_xml,
)
from sessionpreplib.daw_processors.daw_topology_extractors import extract_ardour_snapshot_from_session
from sessionpreplib.daw_processors.template_topology import MASTER_NODE_ID, evaluate_template_topology
from sessionpreplib.signal_flow import evaluate_bus_slot1_trim


def _build_multi_tier_ardour_xml() -> bytes:
    """Create KIK (RouteGroup+Bus) -> ALLDRM -> Master, FXRV (intsend from KIK), VCA1 -> KIK, VCA2 -> VCA1."""
    sess = parse_ardour_xml(build_blank_ardour_xml("MixTpl", 48000))
    root = sess.root
    alloc = ArdourIdAllocator(root)
    alldrm_id, _ = add_ardour_bus_and_group(root, alloc, "ALLDRM", target_bus_name="Master")
    # Remove ALLDRM's RouteGroup so ALLDRM is a pure downstream AudioBus
    rgs = root.find("RouteGroups")
    assert rgs is not None
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") == alldrm_id:
            rgs.remove(rg)

    kik_id, kik_rg_id = add_ardour_bus_and_group(root, alloc, "KIK", target_bus_name="ALLDRM", color_hex="#d94444")
    fx_id, _ = add_ardour_bus_and_group(root, alloc, "FXRV", target_bus_name="Master", color_hex="#4488cc")
    for rg in list(rgs.findall("RouteGroup")):
        if rg.get("subgroup-bus") == fx_id:
            rgs.remove(rg)

    # Add an LV2 insert on ALLDRM before Amp and an inactive trim to test pre_slot_a + auto-activate
    routes = root.find("Routes")
    assert routes is not None
    alldrm_el = next(r for r in routes.findall("Route") if r.get("id") == alldrm_id)
    for proc in alldrm_el.findall("Processor"):
        if proc.get("type") == "trim":
            proc.set("active", "0")
    amp_idx = next(i for i, ch in enumerate(list(alldrm_el)) if ch.tag == "Processor" and ch.get("type") == "amp")
    lv2_el = ET.Element("Processor", {
        "id": alloc.next_id(), "name": "Calf Compressor", "active": "1",
        "type": "lv2", "unique-id": "http://calf.sourceforge.net/plugins/Compressor",
    })
    alldrm_el.insert(amp_idx, lv2_el)

    # Add post-fader intsend from KIK -> FXRV
    kik_el = next(r for r in routes.findall("Route") if r.get("id") == kik_id)
    send_el = ET.SubElement(kik_el, "Processor", {
        "id": alloc.next_id(), "name": "FXRV", "active": "1", "type": "intsend",
        "role": "Aux", "target": fx_id,
    })
    ET.SubElement(send_el, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": f"{db_to_linear_ardour(-12.0):.6g}"})

    # Add cascading VCAs: VCA1 (-2 dB) slaves KIK; VCA2 (-3 dB) slaves VCA1
    vm = root.find("VCAManager")
    assert vm is not None
    v1 = ET.SubElement(vm, "VCA", {"name": "KIK-VCA", "number": "1"})
    ET.SubElement(v1, "PresentationInfo", {"order": "10", "flags": "VCA,OrderSet", "color": "0"})
    ET.SubElement(v1, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": f"{db_to_linear_ardour(-2.0):.8g}"})
    ET.SubElement(v1, "Controllable", {"name": "mute", "id": alloc.next_id(), "value": "0"})
    s1 = ET.SubElement(v1, "Slavable")
    ET.SubElement(s1, "Master", {"number": "2"})

    v2 = ET.SubElement(vm, "VCA", {"name": "DRM-VCA", "number": "2"})
    ET.SubElement(v2, "PresentationInfo", {"order": "11", "flags": "VCA,OrderSet", "color": "0"})
    ET.SubElement(v2, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "value": f"{db_to_linear_ardour(-3.0):.8g}"})
    ET.SubElement(v2, "Controllable", {"name": "mute", "id": alloc.next_id(), "value": "0"})
    ET.SubElement(v2, "Slavable")

    kik_slav = kik_el.find("Slavable")
    assert kik_slav is not None
    ET.SubElement(kik_slav, "Master", {"number": "1"})
    for rg in rgs.findall("RouteGroup"):
        if rg.get("id") == kik_rg_id:
            rg.set("group-master-number", "1")
    alloc.vca_counter = 3
    return finalize_ardour_xml_bytes(root, alloc)


def test_bus_classification_and_assignable_folders() -> None:
    sess = parse_ardour_xml(_build_multi_tier_ardour_xml())
    primary, downstream, fx = classify_ardour_buses(sess)
    kik = sess.route_by_name("KIK")
    alldrm = sess.route_by_name("ALLDRM")
    fxrv = sess.route_by_name("FXRV")
    assert kik is not None and alldrm is not None and fxrv is not None
    assert kik.route_id in primary
    assert alldrm.route_id in downstream
    assert fxrv.route_id in fx

    folders = collect_ardour_assignable_folders(sess)
    assert len(folders) == 1
    assert folders[0]["name"] == "KIK"
    assert folders[0]["folder_type"] == "routing"
    assert folders[0]["output_bus_name"] == "ALLDRM"
    assert folders[0]["vca_number"] == 1


def test_mixer_session_vca_cascade_and_pre_slot_a_trim_not_blocked_by_lv2() -> None:
    sess = parse_ardour_xml(_build_multi_tier_ardour_xml())
    mmap = ardour_to_mixer_session(sess, apply_trim_gain=True)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["KIK"].track_type == "RoutingFolder"
    assert by_name["ALLDRM"].track_type == "Aux"
    assert by_name["FXRV"].track_type == "Aux"
    assert by_name["Master"].track_type == "Master"
    assert by_name["ALLDRM"].output_bus == ARDOUR_MAIN_BUS_ID
    assert by_name["KIK"].output_bus == by_name["ALLDRM"].input_bus
    # Cascading VCA1 (-2 dB) + VCA2 (-3 dB) = -5.0 dB on KIK
    assert abs(by_name["KIK"].vca_offset_db - (-5.0)) < 0.01

    # ALLDRM has an LV2 plugin in Slot 1 AND inactive trim; pre_slot_a Input Trim must never block!
    assert len(by_name["ALLDRM"].inserts) == 1
    assert by_name["ALLDRM"].inserts[0].plugin_name == "Calf Compressor"
    policy = ardour_trim_policy(apply_trim_gain=True)
    assert policy is not None
    dec = evaluate_bus_slot1_trim(
        by_name["ALLDRM"],
        policy,
        is_terminal=False,
        is_post_terminal=False,
        needed_trim_db=3.0,
    )
    assert dec.action != "blocked"
    assert dec.trim_info is not None
    assert dec.trim_info.pre_slot_a is True
    assert dec.trim_info.min_db == -20.0 and dec.trim_info.max_db == 20.0


def test_ardour_topology_extractor_chains_and_pruning_plan() -> None:
    sess = parse_ardour_xml(_build_multi_tier_ardour_xml())
    snap = extract_ardour_snapshot_from_session(sess, "mix.ardour")
    assert snap.daw_mode == "ardour"
    assert snap.master_name == "Master"
    assert len(snap.ordered_folder_ids) == 1
    assert len(snap.ordered_bus_ids) == 2
    assert len(snap.ordered_vca_ids) == 2

    kik_fid = snap.ordered_folder_ids[0]
    topo_active = evaluate_template_topology(snap, {"e1": kik_fid}, cleanup_enabled=True, auto_route_enabled=True)
    kik_plan = topo_active.plans_by_id[kik_fid]
    assert kik_plan.fate == "active"
    assert kik_plan.output_chain == ("ALLDRM", "Master")
    assert not topo_active.empty_folders_pruned
    assert not topo_active.orphan_buses_pruned
    assert not topo_active.orphan_vcas_pruned

    topo_empty = evaluate_template_topology(snap, {}, cleanup_enabled=True, auto_route_enabled=True)
    assert "KIK" in topo_empty.empty_folders_pruned
    assert "ALLDRM" in topo_empty.orphan_buses_pruned
    assert set(topo_empty.orphan_vcas_pruned) == {"KIK-VCA", "DRM-VCA"}
    assert "FXRV" in topo_empty.preserved_fx_nodes
    assert MASTER_NODE_ID == "__master__"


def test_ardour_host_limits_and_trim_info_bounds() -> None:
    limits = ardour_host_limits(6.0)
    assert limits.fader_max_db == 6.0
    assert limits.leaf_trim_min_db == -20.0
    assert limits.leaf_trim_max_db == 20.0
    assert limits.clip_gain_min_db == -96.0
    assert limits.clip_gain_max_db == 24.0
    tinfo = ardour_input_trim_info(2.5)
    assert tinfo.plugin_id == "ardour:trim"
    assert tinfo.pre_slot_a is True


def test_panner_shell_child_panner_uri_decodes_equal_power_stereo_and_balance() -> None:
    sess = parse_ardour_xml(build_blank_ardour_xml("PanTest", 48000))
    root = sess.root
    alloc = ArdourIdAllocator(root)
    b_ep_id, _ = add_ardour_bus_and_group(root, alloc, "EP_BUS", target_bus_name="Master")
    b_bal_id, _ = add_ardour_bus_and_group(root, alloc, "BAL_BUS", target_bus_name="Master")
    routes = root.find("Routes")
    assert routes is not None

    ep_el = next(r for r in routes.findall("Route") if r.get("id") == b_ep_id)
    ep_pan = ep_el.find("Pannable")
    assert ep_pan is not None
    for c in ep_pan.findall("Controllable"):
        if c.get("name") == "pan-azimuth":
            c.set("value", "0.5")
        elif c.get("name") == "pan-width":
            c.set("value", "0.0")  # collapsed to mono center
    ep_ps = ep_el.find("Processor[@type='main-outs']/PannerShell")
    assert ep_ps is not None
    ep_ps.set("user-panner", "")
    ET.SubElement(ep_ps, "Panner", {"uri": "http://ardour.org/plugin/panner_2in2out", "type": "Equal Power Stereo"})

    bal_el = next(r for r in routes.findall("Route") if r.get("id") == b_bal_id)
    bal_pan = bal_el.find("Pannable")
    assert bal_pan is not None
    for c in bal_pan.findall("Controllable"):
        if c.get("name") == "pan-azimuth":
            c.set("value", "0.75")
    bal_ps = bal_el.find("Processor[@type='main-outs']/PannerShell")
    assert bal_ps is not None
    bal_ps.set("user-panner", "")
    ET.SubElement(bal_ps, "Panner", {"uri": "http://ardour.org/plugin/panner_balance", "type": "Stereo Balance"})

    parsed = parse_ardour_xml(finalize_ardour_xml_bytes(root, alloc))
    ep_route = parsed.route_by_name("EP_BUS")
    bal_route = parsed.route_by_name("BAL_BUS")
    assert ep_route is not None and "panner_2in2out" in ep_route.panner_uri
    assert bal_route is not None and "panner_balance" in bal_route.panner_uri

    mmap = ardour_to_mixer_session(parsed)
    by_name = {t.name: t for t in mmap.mixer.tracks}
    assert by_name["EP_BUS"].pan_left == 0.0 and by_name["EP_BUS"].pan_right == 0.0
    assert by_name["EP_BUS"].stereo_balance is None
    assert by_name["BAL_BUS"].pan_left is None and by_name["BAL_BUS"].pan_right is None
    assert by_name["BAL_BUS"].stereo_balance == 50.0


def test_topology_ignores_bus_ids_in_routegroup_and_keeps_miditrack_feeders() -> None:
    sess = parse_ardour_xml(build_blank_ardour_xml("BusRgMidi", 48000))
    root = sess.root
    alloc = ArdourIdAllocator(root)
    gtr_id, gtr_rg_id = add_ardour_bus_and_group(root, alloc, "GTR", target_bus_name="Master")
    keys_id, _ = add_ardour_bus_and_group(root, alloc, "KEYS", target_bus_name="Master")
    rgs = root.find("RouteGroups")
    assert rgs is not None
    # Put GTR's own bus ID inside RouteGroup/@routes (must NOT look like pre-existing audio tracks!)
    for rg in rgs.findall("RouteGroup"):
        if rg.get("id") == gtr_rg_id:
            rg.set("routes", f"{gtr_id} ")
        elif rg.get("subgroup-bus") == keys_id:
            rgs.remove(rg)

    # Add an existing template MidiTrack feeding KEYS AudioBus
    routes = root.find("Routes")
    assert routes is not None
    midi_id = alloc.next_id()
    midi_el = ET.SubElement(routes, "Route", {"id": midi_id, "name": "SynthMIDI", "default-type": "midi"})
    ET.SubElement(midi_el, "PresentationInfo", {"order": "20", "flags": "MidiTrack,OrderSet", "color": "0"})
    io_out = ET.SubElement(midi_el, "IO", {"name": "SynthMIDI", "id": alloc.next_id(), "direction": "Output"})
    p1 = ET.SubElement(io_out, "Port", {"name": "SynthMIDI/audio_out 1", "type": "audio", "direction": "Output"})
    ET.SubElement(p1, "Connection", {"other": "KEYS/audio_in 1"})

    parsed = parse_ardour_xml(finalize_ardour_xml_bytes(root, alloc))
    snap = extract_ardour_snapshot_from_session(parsed, "mix.ardour")
    topo = evaluate_template_topology(snap, {}, cleanup_enabled=True, auto_route_enabled=True)
    assert "GTR" in topo.empty_folders_pruned
    assert "KEYS" not in topo.orphan_buses_pruned
    assert topo.plans_by_id[f"bus:{keys_id}"].fate == "active"

    # Export orphan pruning matches topology 100%: prunes GTR bus+group, preserves KEYS fed by MidiTrack
    from sessionpreplib.daw_processors.ardour_writer import prune_ardour_template_orphans

    prune_res = prune_ardour_template_orphans(parsed.root)
    assert "GTR" in prune_res.buses_removed and "GTR" in prune_res.groups_removed
    assert "KEYS" not in prune_res.buses_removed


def test_resolve_ardour_track_staging_ceiling_pullback_and_apply_trim_false(tmp_path) -> None:
    from sessionpreplib.daw_processors.ardour_signal_flow import resolve_ardour_track_staging
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, ProcessorResult, SessionContext, TrackContext

    wav = tmp_path / "Hot.wav"
    wav.write_bytes(b"")
    tc = TrackContext(
        filename="Hot.wav", filepath=str(wav), audio_data=None, samplerate=48000, channels=2,
        total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0, status="OK",
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="Peak", gain_db=-10.0, method="peak",
        data={"fader_offset": 10.0, "gain_db_individual": -10.0},
    )
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config={}, gain_staging_mode=GAIN_STAGING_PRESERVE_MIX)
    # Fader ceiling +6.0 dB must pull back Region Gain from -10.0 to -6.0 dB so inverse fader stays +6.0 dB
    plan = resolve_ardour_track_staging(sess, tc, gain_mode="clip_gain_and_fader", fader_ceiling_db=6.0)
    assert abs(plan.clip_gain_db - (-6.0)) < 1e-3 and abs(plan.fader_db - 6.0) < 1e-3

    # apply_trim_gain=False in trim mode suppresses leaf trim and fader offset cleanly
    plan_no_trim = resolve_ardour_track_staging(
        sess, tc, gain_mode="trim_and_fader", apply_trim_gain=False, fader_ceiling_db=6.0
    )
    assert plan_no_trim.trim_gain_db == 0.0 and plan_no_trim.fader_db == 0.0
