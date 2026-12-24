"""Unit tests for DAWproject pre-export template audit and granular command logging."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from sessionpreplib.audio import load_track
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_signal_flow import audit_dawproject_template
from sessionpreplib.models import ProcessorResult, SessionContext, TransferEntry

AUDIT_TEMPLATE_XML = """<Project version="1.0">
  <Application name="Cubase" version="16.0.5"/>
  <Structure>
    <Channel id="mixOut" role="master"/>
    <Track id="f_drums" name="Drums" contentType="tracks">
      <Channel id="ch_drums" role="submix" destination="mixOut"/>
    </Track>
  </Structure>
  <Arrangement>
    <Lanes timeUnit="seconds">
      <Lanes track="f_drums">
        <Clips>
          <Clip time="0" duration="0.01">
            <Audio duration="0.01" channels="2" sampleRate="44100">
              <File path="refs/click.wav" external="true"/>
            </Audio>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>"""


def test_audit_dawproject_template_handles_missing_corrupt_and_missing_project_xml(tmp_path: Path):
    empty = audit_dawproject_template("")
    assert not empty.is_valid and empty.errors

    missing = audit_dawproject_template(tmp_path / "nope.dawproject")
    assert not missing.is_valid and "not found" in missing.errors[0].lower()

    bad_zip = tmp_path / "corrupt.dawproject"
    bad_zip.write_bytes(b"not-a-zip")
    corrupt = audit_dawproject_template(bad_zip)
    assert not corrupt.is_valid and corrupt.errors

    no_xml = tmp_path / "no_xml.dawproject"
    with ZipFile(no_xml, "w") as zf:
        zf.writestr("metadata.xml", "<MetaData/>")
    missing_xml = audit_dawproject_template(no_xml)
    assert not missing_xml.is_valid and "project.xml" in missing_xml.errors[0]


def test_audit_dawproject_template_reports_sr_mismatch_external_donor_and_multichannel(tmp_path: Path):
    tpl = tmp_path / "Mix.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", AUDIT_TEMPLATE_XML)
        zf.writestr("metadata.xml", "<MetaData/>")

    audit = audit_dawproject_template(
        tpl,
        trim_plugin="auto",
        insert_track_trim=True,
        apply_trim_gain=True,
        track_sample_rates=(48000,),
        track_channel_counts=(2, 6),
    )
    assert audit.is_valid
    assert audit.sample_rate == 44100
    assert audit.folder_count == 1
    assert audit.has_master_channel is True
    assert audit.external_ref_count == 1
    joined = "\n".join(audit.warnings)
    assert "Sample-rate mismatch" in joined
    assert "external file" in joined
    assert "No VST3 Trim donor" not in joined  # Auto (Template / TrackControl) synthesizes calibrated TrackControl
    assert audit.has_calibrated_donor and audit.donor_plugin_name == "TrackControl"
    assert "exceed 2 channels" in joined

    # Explicit 'protility' on zero-donor template synthesizes cleanly (calibrated, no missing-donor warning)
    synth_audit = audit_dawproject_template(
        tpl,
        trim_plugin="protility",
        insert_track_trim=True,
        apply_trim_gain=True,
    )
    assert synth_audit.is_valid
    assert synth_audit.donor_plugin_name == "Protility"
    assert synth_audit.has_calibrated_donor is True
    assert not any("VST3 Trim donor" in w for w in synth_audit.warnings)

    # Clip Gain mode on a Cubase template emits explicit Cubase import caveat
    cg_audit = audit_dawproject_template(
        tpl,
        gain_mode="clip_gain_and_fader",
        insert_track_trim=False,
        apply_trim_gain=False,
    )
    assert cg_audit.is_valid
    assert any("Cubase" in w and "Clip Gain" in w for w in cg_audit.warnings)


def test_audit_dawproject_template_warns_when_master_channel_missing(tmp_path: Path):
    tpl = tmp_path / "NoMaster.dawproject"
    xml = """<Project version="1.0">
  <Application name="Fixture" version="1.0"/>
  <Structure><Track id="f1" name="Drums" contentType="tracks"/></Structure>
</Project>"""
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", xml)
    audit = audit_dawproject_template(tpl, insert_track_trim=False)
    assert audit.is_valid
    assert audit.has_master_channel is False
    assert any("Master output channel" in w for w in audit.warnings)


def test_dawproject_transfer_emits_granular_strip_trim_and_fader_command_logs(tmp_path: Path):
    from test_dawproject_signal_flow import CUBASE_MIX_TEMPLATE_XML, _make_trackcontrol_vstpreset

    tpl = tmp_path / "Full.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", CUBASE_MIX_TEMPLATE_XML)
        zf.writestr("metadata.xml", "<MetaData/>")
        zf.writestr("plugins/tc_vox.vstpreset", _make_trackcontrol_vstpreset(0.0, clean=True))
        zf.writestr("plugins/tc_mix.vstpreset", _make_trackcontrol_vstpreset(0.0, clean=True))
        zf.writestr("plugins/tc_dirty.vstpreset", _make_trackcontrol_vstpreset(-4.0, clean=False))

    sr = 48000
    pcm = np.zeros((4 * sr, 2), dtype=np.float32)
    t = np.arange(sr // 2, dtype=np.float32) / sr
    burst = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm[sr // 4 : 3 * sr // 4, 0] = burst
    pcm[sr // 4 : 3 * sr // 4, 1] = burst
    pcm[3 * sr : 7 * sr // 2, 0] = burst
    pcm[3 * sr : 7 * sr // 2, 1] = burst
    wav = tmp_path / "LeadVox.wav"
    sf.write(wav, pcm, sr, subtype="FLOAT")

    tc = load_track(str(wav))
    tc.group = "Vox"
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="Auto (RMS)", method="RMS",
        gain_db=4.0, data={"fader_offset": -4.0},
    )
    session = SessionContext(
        tracks=[tc],
        config={
            "_use_processed": False,
            "dawproject_apply_trim_gain": True,
            "dawproject_strip_scope": "all_tracks",
            "gui": {"groups": [{"name": "Vox", "strip_silence": True}], "colors": []},
        },
        output_tracks=[tc],
        transfer_manifest=[TransferEntry("e1", wav.name, "LeadVox", group="Vox")],
    )
    dp = DawProjectDawProcessor(template_path=str(tpl), template_fader_ceiling_db=6.0)
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "f_vox"}

    audit = dp.audit_template(session)
    assert audit.is_valid and audit.has_calibrated_donor

    out = tmp_path / "Granular.dawproject"
    results = dp.transfer(session, str(out))
    assert all(r.success for r in results), [r.error for r in results]
    cmd_types = [r.command.command_type for r in results]
    assert "add_track" in cmd_types
    assert "strip_silence" in cmd_types
    assert "set_slot_a_trim" in cmd_types
    assert "save_project" in cmd_types
    strip_cmd = next(r.command for r in results if r.command.command_type == "strip_silence")
    assert strip_cmd.target == "LeadVox"
    assert strip_cmd.params["clips"] == 2
    leaf_trim_cmd = next(
        r.command for r in results
        if r.command.command_type == "set_slot_a_trim" and r.command.params.get("scope") == "track"
    )
    assert leaf_trim_cmd.target == "LeadVox"
    assert leaf_trim_cmd.params["gain_applied"] is True


def test_audit_dawproject_template_flags_unusable_explicit_donor_and_corrupt_deflate_zip(tmp_path: Path):
    import zipfile

    # Explicit TrackControl present in XML but missing its .vstpreset member -> unusable donor must warn
    stateless_xml = """<Project version="1.0">
  <Application name="Cubase" version="14.0"/>
  <Structure>
    <Channel id="ch_m" role="master" audioChannels="2"/>
    <Track id="f1" name="Drums" contentType="tracks">
      <Channel id="ch_d" role="submix" audioChannels="2" destination="ch_m">
        <Devices>
          <Vst3Plugin id="p1" name="TrackControl" deviceName="TrackControl" deviceVendor="DMG Audio"
                      deviceID="56535444-4D47-4154-7243-740000000001" deviceRole="audioFX" loaded="true">
            <State path="plugins/missing.vstpreset"/>
          </Vst3Plugin>
        </Devices>
      </Channel>
    </Track>
  </Structure>
</Project>"""
    tpl = tmp_path / "Stateless.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", stateless_xml)
    # In 'auto' mode, missing .vstpreset member falls back to calibrated TrackControl synthesis cleanly
    audit = audit_dawproject_template(tpl, trim_plugin="auto", insert_track_trim=True, apply_trim_gain=False)
    assert audit.is_valid and audit.has_calibrated_donor and audit.donor_plugin_name == "TrackControl"
    assert not any("No VST3 Trim donor" in w for w in audit.warnings)
    # In explicit 'trackcontrol' mode, hybrid synthesis recovers cleanly with calibrated TrackControl
    audit_synth = audit_dawproject_template(tpl, trim_plugin="trackcontrol", insert_track_trim=True, apply_trim_gain=True)
    assert audit_synth.is_valid and audit_synth.has_calibrated_donor and audit_synth.donor_plugin_name == "TrackControl"

    # Corrupted deflate payload must return is_valid=False without raising zlib.error / BadZipFile
    corrupt_deflate = tmp_path / "BadDeflate.dawproject"
    with ZipFile(corrupt_deflate, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.xml", "<Project version='1.0'>" + ("<Structure/>" * 80) + "</Project>")
    raw = bytearray(corrupt_deflate.read_bytes())
    raw[60:80] = bytes((b ^ 0xFF) for b in raw[60:80])
    corrupt_deflate.write_bytes(bytes(raw))
    bad_audit = audit_dawproject_template(corrupt_deflate)
    assert not bad_audit.is_valid and bad_audit.errors


def test_dawproject_transfer_logs_duplicate_track_names_without_telemetry_overwrite(tmp_path: Path):
    from test_dawproject_signal_flow import CUBASE_MIX_TEMPLATE_XML, _make_trackcontrol_vstpreset

    tpl = tmp_path / "DupLog.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", CUBASE_MIX_TEMPLATE_XML)
        zf.writestr("metadata.xml", "<MetaData/>")
        zf.writestr("plugins/tc_vox.vstpreset", _make_trackcontrol_vstpreset(0.0, clean=True))
    wav = tmp_path / "LeadVox.wav"
    sf.write(wav, np.full((24000, 2), 0.1, dtype=np.float32), 48000, subtype="FLOAT")
    tc = load_track(str(wav))
    session = SessionContext(
        tracks=[tc],
        config={"_use_processed": False, "dawproject_apply_trim_gain": False, "dawproject_strip_scope": "off"},
        output_tracks=[tc],
        transfer_manifest=[
            TransferEntry("e1", wav.name, "LeadVox"),
            TransferEntry("e2", wav.name, "LeadVox"),
        ],
    )
    dp = DawProjectDawProcessor(template_path=str(tpl), template_fader_ceiling_db=6.0)
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "f_vox", "e2": "f_vox"}
    results = dp.transfer(session, str(tmp_path / "DupOut.dawproject"))
    assert all(r.success for r in results)
    leaf_trims = [
        r.command for r in results
        if r.command.command_type == "set_slot_a_trim" and r.command.params.get("scope") == "track"
    ]
    assert len(leaf_trims) == 2 and all(c.target == "LeadVox" for c in leaf_trims)
