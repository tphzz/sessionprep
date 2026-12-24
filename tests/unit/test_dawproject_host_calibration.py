"""Unit tests for DAWproject host-calibrated parity (nested subclips, VST3 synthesis, XSD normalization, Clip Gain)."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import load_track
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    audit_dawproject_template,
    normalize_dawproject_channel_order_xml,
    preview_dawproject_signal_flow,
)
from sessionpreplib.daw_processors.dawproject_vst3 import (
    _decode_comp_trim_state,
    extract_vstpreset_chunk,
    parse_vstpreset,
    patch_vst3_trim_preset,
    resolve_vst3_trim_donor,
    synthesize_protility_vstpreset,
    synthesize_trackcontrol_vstpreset,
)
from sessionpreplib.models import GAIN_STAGING_UNITY, ProcessorResult, SessionContext, TransferEntry
from sessionpreplib.signal_flow import GAIN_MODE_CLIP_AND_FADER, TRACK_GAIN_METHOD_CLIP

from dawproject_xsd_helper import assert_valid_dawproject_xml

CUBASE_OUT_OF_ORDER_TEMPLATE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="Cubase" version="16.0.5"/>
  <Transport>
    <Tempo unit="bpm" value="120"/>
    <TimeSignature numerator="4" denominator="4"/>
  </Transport>
  <Structure>
    <Track contentType="tracks" loaded="true" id="id_io" name="Input/Output"/>
    <Track contentType="tracks" loaded="true" id="id_drums" name="Drums">
      <Channel role="submix" audioChannels="2" id="ch_drums" name="Drums" destination="ch_out">
        <Mute value="false" id="m_d"/>
        <Pan value="0.5" unit="normalized" min="0" max="1" id="p_d"/>
        <Volume value="1" unit="linear" min="0" max="2" id="v_d"/>
        <Devices>
          <Equalizer id="eq_d" deviceRole="audioFX" deviceName="EQ" deviceID="297BA567D83144E1AE921DEF07B41156">
            <Enabled value="true"/>
          </Equalizer>
        </Devices>
        <Sends>
          <Send id="s_d" type="post" destination="ch_fx">
            <Enable value="true" id="se_d"/>
            <Volume value="0.5" unit="linear" min="0" max="2" id="sv_d"/>
          </Send>
        </Sends>
      </Channel>
    </Track>
    <Channel role="effect" audioChannels="2" id="ch_fx" name="FX" destination="ch_out">
      <Mute value="false" id="m_fx"/>
      <Volume value="1" unit="linear" min="0" max="2" id="v_fx"/>
      <Devices/>
    </Channel>
    <Channel role="master" audioChannels="2" id="ch_out" name="Stereo Out">
      <Mute value="false" id="m_o"/>
      <Pan value="0.5" unit="normalized" min="0" max="1" id="p_o"/>
      <Volume value="1" unit="linear" min="0" max="2" id="v_o"/>
      <Devices/>
    </Channel>
  </Structure>
  <Arrangement><Lanes timeUnit="seconds"/></Arrangement>
</Project>"""


def _write_two_burst_wav(path: Path, sr: int = 48000, *, amp: float = 0.25) -> None:
    pcm = np.zeros(5 * sr, dtype=np.float32)
    t = np.arange(sr // 2, dtype=np.float32) / sr
    burst = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm[sr // 2 : sr] = burst
    pcm[3 * sr : 7 * sr // 2] = burst
    sf.write(path, pcm, sr, subtype="FLOAT")


def test_vst3_synthesizers_roundtrip_and_hybrid_donor_resolution():
    """Synthetic TrackControl & Protility VST3 presets decode cleanly and hybrid resolution keeps Auto donor-only."""
    for target in (0.0, 6.0, -12.0, -3.5):
        tc_raw = synthesize_trackcontrol_vstpreset(target)
        tc_vp = parse_vstpreset(tc_raw)
        assert tc_vp.class_id == "56534544475443547261636B436F6E74"
        tc_comp = extract_vstpreset_chunk(tc_vp, b"Comp")
        assert tc_comp is not None and tc_comp.startswith(b"ZIP ")
        assert _decode_comp_trim_state("trackcontrol", tc_comp) == (pytest.approx(target, abs=0.02), True, False)

        pr_raw = synthesize_protility_vstpreset(target)
        pr_vp = parse_vstpreset(pr_raw)
        assert pr_vp.class_id == "ABCDEF019182FAEB5072417550725479"
        pr_comp = extract_vstpreset_chunk(pr_vp, b"Comp")
        assert pr_comp is not None and pr_comp.startswith(b"VC2!") and pr_comp.endswith(b"JUCEPrivateData")
        assert _decode_comp_trim_state("protility", pr_comp) == (pytest.approx(target, abs=0.05), True, False)

    # Synthesized 0 dB Protility patched to +6.0 dB matches synthesized +6.0 dB byte-for-byte
    assert patch_vst3_trim_preset(synthesize_protility_vstpreset(0.0), "protility", 6.0) == synthesize_protility_vstpreset(6.0)

    # Non-finite and bool gains rejected
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            synthesize_trackcontrol_vstpreset(bad)
        with pytest.raises(ValueError):
            synthesize_protility_vstpreset(bad)

    # Unified Q3 rule: Auto falls back to synthesized calibrated TrackControl when template has no donors
    assert resolve_vst3_trim_donor((), "Stereo", require_calibrated=True, preferred_plugin_id="auto", allow_synthesize=False) is None
    synth_auto = resolve_vst3_trim_donor((), "Stereo", require_calibrated=True, preferred_plugin_id="auto")
    assert synth_auto is not None and synth_auto.plugin_id == "trackcontrol" and synth_auto.is_calibrated
    synth_tc = resolve_vst3_trim_donor((), "Mono", require_calibrated=True, preferred_plugin_id="trackcontrol")
    synth_pr = resolve_vst3_trim_donor((), "Stereo", require_calibrated=True, preferred_plugin_id="protility")
    assert synth_tc is not None and synth_tc.plugin_id == "trackcontrol" and synth_tc.is_calibrated
    assert synth_pr is not None and synth_pr.plugin_id == "protility" and synth_pr.is_calibrated


def test_cubase_template_channel_xsd_normalization_and_synthetic_io_folder_exclusion(tmp_path: Path):
    """Exports from Cubase 16 out-of-order templates pass strict XSD 1.0 and exclude empty Cubase Input/Output."""
    tpl = tmp_path / "Cubase16.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", CUBASE_OUT_OF_ORDER_TEMPLATE_XML)
        zf.writestr("metadata.xml", "<MetaData/>")

    wav = tmp_path / "Kick.wav"
    _write_two_burst_wav(wav)
    tc = load_track(str(wav))
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="Auto (Peak)", method="Peak",
        gain_db=-4.0, data={"fader_offset": 4.0},
    )
    session = SessionContext(
        tracks=[tc],
        config={
            "dawproject_trim_plugin": "trackcontrol",
            "dawproject_insert_track_trim": True,
            "dawproject_apply_trim_gain": True,
            "dawproject_strip_scope": "off",
        },
        output_tracks=[tc],
        transfer_manifest=[TransferEntry("e1", wav.name, "Kick")],
    )
    dp = DawProjectDawProcessor(template_path=str(tpl))
    dp.fetch(session)
    folder_names = [f["name"] for f in session.daw_state[dp.id]["folders"]]
    assert folder_names == ["Drums"]  # Cubase's empty synthetic Input/Output excluded

    # Non-Cubase template with empty Input/Output keeps it visible
    bitwig_tpl = tmp_path / "Bitwig.dawproject"
    with ZipFile(bitwig_tpl, "w") as zf:
        zf.writestr("project.xml", CUBASE_OUT_OF_ORDER_TEMPLATE_XML.replace('name="Cubase"', 'name="Bitwig Studio"'))
    dp_bw = DawProjectDawProcessor(template_path=str(bitwig_tpl))
    dp_bw.fetch(session)
    assert [f["name"] for f in session.daw_state[dp_bw.id]["folders"]] == ["Input/Output", "Drums"]

    session.daw_state[dp.id]["assignments"] = {"e1": "id_drums"}
    out = tmp_path / "NormalizedCubase.dawproject"
    results = dp.transfer(session, str(out))
    assert all(r.success for r in results), [r.error for r in results]
    with ZipFile(out) as zf:
        xml_bytes = zf.read("project.xml")
        assert_valid_dawproject_xml(xml_bytes)
        root = ET.fromstring(xml_bytes)
        drums_ch = root.find(".//Channel[@id='ch_drums']")
        assert drums_ch is not None
        assert [c.tag for c in drums_ch] == ["Devices", "Mute", "Pan", "Sends", "Volume"]
        # Synthesized TrackControl was inserted onto Kick even though Cubase template had zero donors
        kick_plug = root.find(".//Track[@name='Kick']/Channel/Devices/Vst3Plugin")
        assert kick_plug is not None and kick_plug.get("deviceID") == "56534544475443547261636B436F6E74"

    # Direct helper is idempotent once normalized
    assert normalize_dawproject_channel_order_xml(root) == 0


def test_dawproject_clip_gain_modes_emit_xsd_valid_points_and_cubase_audit_warning(tmp_path: Path):
    """Clip Gain modes write Bitwig-verified <Target expression='gain'/> on whole & stripped clips and warn on Cubase."""
    bitwig_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="Bitwig Studio" version="6.1.7"/>
  <Structure>
    <Track id="t_m" name="Master" contentType="audio notes">
      <Channel id="ch_m" role="master" audioChannels="2"/>
    </Track>
    <Track id="f_vox" name="Vox" contentType="tracks">
      <Channel id="ch_vox" role="submix" audioChannels="2" destination="ch_m"/>
    </Track>
  </Structure>
  <Arrangement><Lanes timeUnit="seconds"/></Arrangement>
</Project>"""
    bw_tpl = tmp_path / "BitwigTpl.dawproject"
    with ZipFile(bw_tpl, "w") as zf:
        zf.writestr("project.xml", bitwig_xml)
        zf.writestr("metadata.xml", "<MetaData/>")

    # Bitwig audit produces no Cubase Clip Gain warning
    bw_audit = audit_dawproject_template(bw_tpl, gain_mode=GAIN_MODE_CLIP_AND_FADER, insert_track_trim=False)
    assert bw_audit.is_valid and not any("Cubase" in w for w in bw_audit.warnings)

    wav = tmp_path / "Lead.wav"
    # Bursts at -64 dBFS: below -60 dB raw, above -60 dB once +6.0 dB Clip Gain is applied (post_gain check!)
    _write_two_burst_wav(wav, amp=10.0 ** (-64.0 / 20.0))
    tc = load_track(str(wav))
    tc.group = "Vox"
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="Auto (Peak)", method="Peak",
        gain_db=6.0, data={"fader_offset": -6.0},
    )
    session = SessionContext(
        tracks=[tc],
        config={
            "_use_processed": False,
            "dawproject_track_gain_method": TRACK_GAIN_METHOD_CLIP,
            "dawproject_apply_trim_gain": False,
            "dawproject_strip_scope": "all_tracks",
            "dawproject_strip_threshold_db": -60.0,
            "dawproject_strip_detection_ref": "post_gain",
            "dawproject_strip_all_silent_policy": "skip_empty",
        },
        output_tracks=[tc],
        transfer_manifest=[TransferEntry("e1", wav.name, "Lead", group="Vox")],
    )
    dp = DawProjectDawProcessor(template_path=str(bw_tpl), template_fader_ceiling_db=6.0)
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "f_vox"}

    # Preview signal flow accounts for clip_gain_db + inverse fader cleanly
    graph = preview_dawproject_signal_flow(
        bw_tpl, session, {"e1": "f_vox"}, session.daw_state[dp.id]["folders"],
        gain_mode=GAIN_MODE_CLIP_AND_FADER, insert_track_trim=False, apply_trim_gain=False,
    )
    assert graph.nodes["Lead"].clip_gain_db == pytest.approx(6.0)
    assert graph.nodes["Lead"].recommended_fader_db == pytest.approx(-6.0)
    assert graph.balance_validation["converged"] is True

    out = tmp_path / "ClipGainStripped.dawproject"
    results = dp.transfer(session, str(out))
    assert all(r.success for r in results), [r.error for r in results]
    assert any(r.command.command_type == "set_clip_gain" and r.command.params["clip_gain_db"] == 6.0 for r in results)

    with ZipFile(out) as zf:
        xml_bytes = zf.read("project.xml")
        assert_valid_dawproject_xml(xml_bytes)
        root = ET.fromstring(xml_bytes)
        trk = root.find(".//Track[@id='f_vox']/Track")
        assert trk is not None
        vol = trk.find("Channel/Volume")
        assert float(vol.get("value")) == pytest.approx(10.0 ** (-6.0 / 20.0), rel=1e-4)
        outer_clips = root.findall(f".//Lanes[@track='{trk.get('id')}']/Clips/Clip")
        assert len(outer_clips) == 2  # post_gain saw +6 dB Clip Gain -> 2 bursts kept!
        for oc in outer_clips:
            inner = oc.find("Clips/Clip")
            assert inner is not None
            target = inner.find("Lanes/Points/Target")
            pt = inner.find("Lanes/Points/RealPoint")
            assert target is not None and target.get("expression") == "gain"
            assert pt is not None and float(pt.get("value")) == pytest.approx(10.0 ** (6.0 / 20.0), rel=1e-4)

    # Session Gain Staging: Unity keeps fader at 0.0 dB (1.0 linear) while writing Clip Gain
    session.set_gain_staging_mode(GAIN_STAGING_UNITY)
    out_u = tmp_path / "ClipGainUnity.dawproject"
    assert all(r.success for r in dp.transfer(session, str(out_u)))
    with ZipFile(out_u) as zf:
        xml_u = zf.read("project.xml")
        assert_valid_dawproject_xml(xml_u)
        root_u = ET.fromstring(xml_u)
        vol_u = root_u.find(".//Track[@id='f_vox']/Track/Channel/Volume")
        assert float(vol_u.get("value")) == pytest.approx(1.0, abs=1e-4)


def test_cubase_equalizer_and_channel_order_normalized_strict_xsd():
    """Real Cubase 16 projects emit <Devices> after <Volume> AND <Enabled>/<State> after <Band>."""
    xml_in = (
        '<Project version="1.0">'
        '  <Application name="Cubase" version="16.0.5"/>'
        '  <Structure>'
        '    <Track id="t1" contentType="audio" name="Master">'
        '      <Channel id="ch1" role="master" audioChannels="2">'
        '        <Mute value="false" id="m1"/>'
        '        <Volume value="1" unit="linear" id="v1"/>'
        '        <Devices>'
        '          <Equalizer id="eq1" deviceRole="audioFX" deviceName="EQ">'
        '            <Band type="lowShelf" order="1"><Freq value="100" unit="hertz" id="f1"/></Band>'
        '            <Band type="bell" order="2"><Freq value="800" unit="hertz" id="f2"/></Band>'
        '            <Enabled value="true"/>'
        '            <State path="plugins/eq.vstpreset" external="false"/>'
        '          </Equalizer>'
        '        </Devices>'
        '      </Channel>'
        '    </Track>'
        '  </Structure>'
        '</Project>'
    )
    root = ET.fromstring(xml_in)
    reordered = normalize_dawproject_channel_order_xml(root)
    assert reordered == 2
    assert [c.tag for c in root.find(".//Channel")] == ["Devices", "Mute", "Volume"]
    eq = root.find(".//Equalizer")
    assert [c.tag for c in eq] == ["Enabled", "State", "Band", "Band"]
    assert [b.get("order") for b in eq.findall("Band")] == ["1", "2"]
    assert_valid_dawproject_xml(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def test_skip_empty_omits_set_clip_gain_log_and_protility_rounds_negative_zero(tmp_path: Path):
    """Strip Silence skip_empty emits no set_clip_gain log; tiny negative Protility gain avoids '-0.0'."""
    pr_zero = synthesize_protility_vstpreset(-0.01)
    assert b'value="-0.0"' not in pr_zero
    assert b'PRESET_MODIFIED="0"' in pr_zero

    bw_tpl = tmp_path / "BitwigEmpty.dawproject"
    with ZipFile(bw_tpl, "w") as zf:
        zf.writestr(
            "project.xml",
            '<Project version="1.0"><Application name="Bitwig Studio" version="6.1.7"/>'
            '<Structure><Channel id="mixOut" role="master"/><Track id="f_vox" name="Vox" contentType="tracks">'
            '<Channel id="ch_vox" role="submix" destination="mixOut"/></Track></Structure>'
            '<Arrangement><Lanes timeUnit="seconds"/></Arrangement></Project>',
        )
        zf.writestr("metadata.xml", "<MetaData/>")
    sr = 48000
    wav = tmp_path / "Silent.wav"
    sf.write(wav, np.zeros((2 * sr, 1), dtype=np.float32), sr, subtype="PCM_24")
    tc = load_track(str(wav))
    tc.group = "Vox"
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="Auto (RMS)", method="RMS",
        gain_db=6.0, data={"fader_offset": -6.0},
    )
    session = SessionContext(
        tracks=[tc],
        config={
            "_use_processed": False,
            "dawproject_gain_mode": GAIN_MODE_CLIP_AND_FADER,
            "dawproject_insert_track_trim": False,
            "dawproject_strip_scope": "all_tracks",
            "dawproject_strip_all_silent_policy": "skip_empty",
            "gui": {"groups": [{"name": "Vox", "strip_silence": True}], "colors": []},
        },
        output_tracks=[tc],
        transfer_manifest=[TransferEntry("e1", wav.name, "Silent", group="Vox")],
    )
    dp = DawProjectDawProcessor(template_path=str(bw_tpl), template_fader_ceiling_db=6.0)
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "f_vox"}
    session.daw_state[dp.id]["track_order"] = {"f_vox": ["e1"]}
    results = dp.transfer(session, str(tmp_path / "SkipEmptyClipGain.dawproject"))
    assert all(r.success for r in results)
    assert not any(r.command.command_type == "set_clip_gain" for r in results)
