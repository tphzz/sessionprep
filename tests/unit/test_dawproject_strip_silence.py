"""Unit tests for DAWproject non-destructive Strip Silence subclip export."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import load_track
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry

from dawproject_xsd_helper import assert_valid_dawproject_xml

STRIP_TEMPLATE_XML = """<Project version="1.0">
  <Application name="Fixture" version="1.0"/>
  <Structure>
    <Channel id="mixOut" role="master"/>
    <Track id="drums" name="Drums" contentType="tracks">
      <Channel id="drumsBus" role="submix" destination="mixOut"/>
    </Track>
  </Structure>
  <Arrangement><Lanes timeUnit="seconds"/></Arrangement>
</Project>"""


def _write_two_burst_wav(path: Path, sr: int = 48000, *, amp: float = 0.5) -> None:
    """Create a 5.0 s mono WAV with active bursts at [0.5..1.0 s] and [3.5..4.0 s]."""
    n = 5 * sr
    pcm = np.zeros(n, dtype=np.float32)
    t = np.arange(int(0.5 * sr), dtype=np.float32) / sr
    burst = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm[int(0.5 * sr) : int(1.0 * sr)] = burst
    pcm[int(3.5 * sr) : int(4.0 * sr)] = burst
    sf.write(path, pcm, sr, subtype="FLOAT")


def _make_template(tmp_path: Path) -> Path:
    tpl = tmp_path / "Mix.dawproject"
    with ZipFile(tpl, "w") as zf:
        zf.writestr("project.xml", STRIP_TEMPLATE_XML)
        zf.writestr("metadata.xml", "<MetaData/>")
    return tpl


def test_dawproject_strip_silence_emits_multi_subclips_and_micro_fades(tmp_path: Path):
    tpl = _make_template(tmp_path)
    wav = tmp_path / "Snare.wav"
    _write_two_burst_wav(wav)
    trk = load_track(str(wav))
    trk.group = "Snare"
    entry = TransferEntry("e1", wav.name, "Snare", group="Snare")

    dp = DawProjectDawProcessor(template_path=str(tpl))
    dp.configure({"dawproject_strip_scope": "group_opt_in"})
    session = SessionContext(
        tracks=[trk],
        config={"gui": {"groups": [{"name": "Snare", "strip_silence": True}], "colors": []}},
        output_tracks=[trk],
        transfer_manifest=[entry],
    )
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "drums"}

    out = tmp_path / "Stripped.dawproject"
    results = dp.transfer(session, str(out))
    assert all(r.success for r in results), [r.error for r in results]

    with ZipFile(out) as zf:
        audio_members = [m for m in zf.namelist() if m.startswith("audio/")]
        assert audio_members == ["audio/Snare.wav"]
        xml_bytes = zf.read("project.xml")
        assert_valid_dawproject_xml(xml_bytes)
        root = ET.fromstring(xml_bytes)
        new_trk = root.find(".//Track[@id='drums']/Track")
        assert new_trk is not None
        clips = root.findall(f".//Lanes[@track='{new_trk.get('id')}']/Clips/Clip")
        assert len(clips) == 2
        assert [c.get("name") for c in clips] == ["Snare-01", "Snare-02"]
        for clip in clips:
            t0 = float(clip.get("time") or 0.0)
            dur = float(clip.get("duration") or 0.0)
            ps = float(clip.get("playStart") or 0.0)
            assert t0 == pytest.approx(ps, abs=1e-6)
            assert clip.get("playStop") is None
            assert clip.get("enable") == "true"
            assert dur > 0.4
            assert clip.get("fadeTimeUnit") == "seconds"
            assert float(clip.get("fadeInTime") or 0.0) == pytest.approx(0.003, abs=1e-4)
            assert float(clip.get("fadeOutTime") or 0.0) == pytest.approx(0.003, abs=1e-4)
            inner = clip.find("Clips/Clip")
            assert inner is not None
            assert float(inner.get("time") or 0.0) == 0.0
            assert float(inner.get("duration") or 0.0) == pytest.approx(5.0, abs=1e-4)
            assert inner.get("contentTimeUnit") == "seconds"
            assert float(inner.get("playStart") or 0.0) == 0.0
            assert float(inner.get("playStop") or 0.0) == pytest.approx(5.0, abs=1e-4)
            file_el = inner.find("Audio/File")
            assert file_el is not None and file_el.get("path") == "audio/Snare.wav"


def test_dawproject_strip_silence_all_silent_policies(tmp_path: Path):
    tpl = _make_template(tmp_path)
    wav = tmp_path / "Quiet.wav"
    sr = 48000
    sf.write(wav, np.full(2 * sr, 1e-5, dtype=np.float32), sr, subtype="FLOAT")
    trk = load_track(str(wav))
    trk.group = "Snare"
    entry = TransferEntry("e1", wav.name, "Quiet", group="Snare")

    # 1. keep_whole_warn keeps the full clip intact
    dp_keep = DawProjectDawProcessor(template_path=str(tpl))
    dp_keep.configure({
        "dawproject_strip_scope": "all_tracks",
        "dawproject_strip_threshold_db": -60.0,
        "dawproject_strip_all_silent_policy": "keep_whole_warn",
    })
    sess_keep = SessionContext([trk], {}, output_tracks=[trk], transfer_manifest=[entry])
    dp_keep.fetch(sess_keep)
    sess_keep.daw_state[dp_keep.id]["assignments"] = {"e1": "drums"}
    out_keep = tmp_path / "KeepWhole.dawproject"
    assert all(r.success for r in dp_keep.transfer(sess_keep, str(out_keep)))
    with ZipFile(out_keep) as zf:
        root = ET.fromstring(zf.read("project.xml"))
        tid = root.find(".//Track[@id='drums']/Track").get("id")
        clips = root.findall(f".//Lanes[@track='{tid}']/Clips/Clip")
        assert len(clips) == 1
        assert float(clips[0].get("time") or 0.0) == 0.0
        assert float(clips[0].get("duration") or 0.0) == pytest.approx(2.0, abs=1e-4)
        assert "audio/Quiet.wav" in zf.namelist()

    # 2. skip_empty creates track with empty <Clips/> and does not embed unused WAV
    dp_skip = DawProjectDawProcessor(template_path=str(tpl))
    dp_skip.configure({
        "dawproject_strip_scope": "all_tracks",
        "dawproject_strip_threshold_db": -60.0,
        "dawproject_strip_all_silent_policy": "skip_empty",
    })
    sess_skip = SessionContext([trk], {}, output_tracks=[trk], transfer_manifest=[entry])
    dp_skip.fetch(sess_skip)
    sess_skip.daw_state[dp_skip.id]["assignments"] = {"e1": "drums"}
    out_skip = tmp_path / "SkipEmpty.dawproject"
    assert all(r.success for r in dp_skip.transfer(sess_skip, str(out_skip)))
    with ZipFile(out_skip) as zf:
        xml_bytes = zf.read("project.xml")
        assert_valid_dawproject_xml(xml_bytes)
        root = ET.fromstring(xml_bytes)
        tid = root.find(".//Track[@id='drums']/Track").get("id")
        clips = root.findall(f".//Lanes[@track='{tid}']/Clips/Clip")
        assert clips == []
        assert "audio/Quiet.wav" not in zf.namelist()


def test_dawproject_strip_silence_overrides_and_fetch_preservation(tmp_path: Path):
    tpl = _make_template(tmp_path)
    wav = tmp_path / "Pad.wav"
    _write_two_burst_wav(wav)
    trk = load_track(str(wav))
    trk.group = "Synth"
    entry = TransferEntry("e1", wav.name, "Pad", group="Synth")

    dp = DawProjectDawProcessor(template_path=str(tpl))
    session = SessionContext(
        tracks=[trk],
        config={"gui": {"groups": [{"name": "Synth", "strip_silence": False}], "colors": []}},
        output_tracks=[trk],
        transfer_manifest=[entry],
    )
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "drums"}
    session.daw_state[dp.id]["strip_overrides"] = {
        "e1": {"mode": "custom", "params": {"threshold_db": -55.0, "min_duration_ms": 1000, "micro_fade_ms": 0.0}},
    }

    # Re-fetch must preserve strip_overrides
    dp.fetch(session)
    assert "e1" in session.daw_state[dp.id]["strip_overrides"]

    out = tmp_path / "CustomOverride.dawproject"
    assert all(r.success for r in dp.transfer(session, str(out)))
    with ZipFile(out) as zf:
        root = ET.fromstring(zf.read("project.xml"))
        tid = root.find(".//Track[@id='drums']/Track").get("id")
        clips = root.findall(f".//Lanes[@track='{tid}']/Clips/Clip")
        assert len(clips) == 2
        assert all(c.get("fadeInTime") is None and c.get("fadeOutTime") is None for c in clips)


def test_dawproject_strip_silence_post_gain_respects_unity_trim_mode(tmp_path: Path):
    tpl = _make_template(tmp_path)
    wav = tmp_path / "QuietBurst.wav"
    # Bursts at -66 dBFS (below -60 dB raw, above -60 dB if +12 dB trim were applied)
    _write_two_burst_wav(wav, amp=10.0 ** (-66.0 / 20.0))
    trk = load_track(str(wav))
    trk.group = "Snare"
    trk.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", gain_db=12.0, classification="Auto (Peak)", method="Peak",
    )
    entry = TransferEntry("e1", wav.name, "QuietBurst", group="Snare")

    # Unity mode (dawproject_apply_trim_gain=False): effective trim_gain_db == 0.0 -> all below threshold
    dp = DawProjectDawProcessor(template_path=str(tpl))
    session = SessionContext(
        tracks=[trk],
        config={
            "dawproject_apply_trim_gain": False,
            "dawproject_strip_scope": "all_tracks",
            "dawproject_strip_threshold_db": -60.0,
            "dawproject_strip_detection_ref": "post_gain",
            "dawproject_strip_all_silent_policy": "skip_empty",
        },
        output_tracks=[trk],
        transfer_manifest=[entry],
    )
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e1": "drums"}
    out = tmp_path / "UnityPostGain.dawproject"
    assert all(r.success for r in dp.transfer(session, str(out)))
    with ZipFile(out) as zf:
        root = ET.fromstring(zf.read("project.xml"))
        tid = root.find(".//Track[@id='drums']/Track").get("id")
        assert root.findall(f".//Lanes[@track='{tid}']/Clips/Clip") == []


def test_dawproject_strip_silence_corrupt_audio_isolates_failed_track(tmp_path: Path):
    tpl = _make_template(tmp_path)
    good_wav = tmp_path / "GoodSnare.wav"
    _write_two_burst_wav(good_wav)
    bad_wav = tmp_path / "CorruptKick.wav"
    bad_wav.write_bytes(b"NOT_A_VALID_WAV_HEADER_1234567890")

    good_tc = load_track(str(good_wav))
    good_tc.group = "Snare"
    bad_tc = TrackContext(
        filename=bad_wav.name, filepath=str(bad_wav), audio_data=None,
        samplerate=48000, channels=1, total_samples=48000, bitdepth="24",
        subtype="PCM_24", duration_sec=1.0, group="Snare",
    )
    session = SessionContext(
        tracks=[bad_tc, good_tc],
        config={"dawproject_strip_scope": "all_tracks"},
        output_tracks=[bad_tc, good_tc],
        transfer_manifest=[
            TransferEntry("e_bad", bad_wav.name, "CorruptKick", group="Snare"),
            TransferEntry("e_good", good_wav.name, "GoodSnare", group="Snare"),
        ],
    )
    dp = DawProjectDawProcessor(template_path=str(tpl))
    dp.fetch(session)
    session.daw_state[dp.id]["assignments"] = {"e_bad": "drums", "e_good": "drums"}

    out = tmp_path / "Isolated.dawproject"
    results = dp.transfer(session, str(out))
    bad_res = [r for r in results if r.command.target == "e_bad"]
    assert len(bad_res) == 1 and not bad_res[0].success
    assert any(r.command.command_type == "save_project" and r.success for r in results)
    with ZipFile(out) as zf:
        raw_xml = zf.read("project.xml")
        assert_valid_dawproject_xml(raw_xml)
        root = ET.fromstring(raw_xml)
        names = [t.get("name") for t in root.findall(".//Track[@id='drums']/Track")]
        assert names == ["GoodSnare"]
