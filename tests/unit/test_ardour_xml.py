"""Unit tests for pure-Python Ardour 7/8/9 XML parser, codecs, audit, and blank synthesizer."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from sessionpreplib.daw_processors.ardour_audit import (
    audit_ardour_template,
    resolve_target_ardour_bit_depth,
    resolve_target_ardour_samplerate,
)
from sessionpreplib.daw_processors.ardour_xml import (
    SUPERCLOCK_TICKS_PER_SECOND,
    ArdourIdAllocator,
    ArdourMixbusUnsupportedError,
    ArdourUnsupportedVersionError,
    ArdourXmlError,
    ardour_rgba_to_hex,
    build_blank_ardour_xml,
    db_to_linear_ardour,
    format_timecnt,
    format_timepos,
    hex_color_to_ardour_rgba,
    legalize_ardour_dir_name,
    linear_to_db_ardour,
    parse_ardour_xml,
    parse_temporal_cnt,
    parse_temporal_pos,
    samples_to_superclock,
    superclock_to_samples,
    verify_ardour_xml,
)


@pytest.mark.parametrize("sr", [44100, 48000, 88200, 96000, 176400, 192000])
def test_superclock_conversion_exact_across_standard_sample_rates(sr: int) -> None:
    assert SUPERCLOCK_TICKS_PER_SECOND % sr == 0
    one_sec = samples_to_superclock(sr, sr)
    assert one_sec == SUPERCLOCK_TICKS_PER_SECOND
    assert superclock_to_samples(one_sec, sr) == sr
    quarter = samples_to_superclock(sr // 4, sr)
    assert superclock_to_samples(quarter, sr) == sr // 4


def test_temporal_pos_and_cnt_roundtrip() -> None:
    sc_dur = samples_to_superclock(24000, 48000)
    sc_pos = samples_to_superclock(12000, 48000)
    assert parse_temporal_pos(format_timepos(sc_pos)) == sc_pos
    assert parse_temporal_cnt(format_timecnt(sc_dur, sc_pos)) == (sc_dur, sc_pos)
    assert parse_temporal_pos("48000", sample_rate=48000) == SUPERCLOCK_TICKS_PER_SECOND


def test_db_linear_and_rgba_codecs() -> None:
    assert abs(linear_to_db_ardour(db_to_linear_ardour(-6.0)) - (-6.0)) < 1e-6
    assert abs(linear_to_db_ardour(db_to_linear_ardour(3.5)) - 3.5) < 1e-6
    assert db_to_linear_ardour(-200.0) == 0.0
    assert linear_to_db_ardour(0.0) == -144.0
    rgba = hex_color_to_ardour_rgba("#d94444")
    assert rgba == 0xD94444FF
    assert ardour_rgba_to_hex(rgba) == "#d94444"
    assert ardour_rgba_to_hex(0) == ""
    assert legalize_ardour_dir_name("My Song / v2:final") == "My Song _ v2_final"


def test_blank_ardour_xml_synthesizes_valid_v7004_session() -> None:
    raw = build_blank_ardour_xml("Demo Mix", 96000, bit_depth=24, is_float=False)
    info = verify_ardour_xml(raw)
    assert info.version == 7004
    assert info.name == "Demo Mix"
    assert info.sample_rate == 96000
    assert info.bit_depth == 24
    assert info.is_float is False
    assert info.is_template is False

    sess = parse_ardour_xml(raw)
    master = sess.master_route()
    assert master is not None
    assert master.name == "Master"
    assert master.is_master is True
    assert master.input_audio_channels == 2
    assert master.output_audio_channels == 2

    alloc = ArdourIdAllocator(sess.root)
    new_id = int(alloc.next_id())
    assert new_id > info.id_counter


def test_legacy_ardour_v6_and_mixbus_are_rejected(tmp_path: Path) -> None:
    v6_xml = b'<?xml version="1.0" encoding="UTF-8"?><Session version="6000" sample-rate="48000" name="old"/>'
    with pytest.raises(ArdourUnsupportedVersionError):
        parse_ardour_xml(v6_xml)

    v6_file = tmp_path / "old.ardour"
    v6_file.write_bytes(v6_xml)
    audit_v6 = audit_ardour_template(v6_file)
    assert not audit_v6.is_valid
    assert any("7000" in e or "6" in e for e in audit_v6.errors)

    mixbus_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<Session version="7004" sample-rate="48000" name="mb">'
        b'<ProgramVersion created-with="Mixbus 10.0" modified-with="Mixbus 10.0"/>'
        b"<Routes/></Session>"
    )
    with pytest.raises(ArdourMixbusUnsupportedError):
        parse_ardour_xml(mixbus_xml)

    mb_file = tmp_path / "mb.ardour"
    mb_file.write_bytes(mixbus_xml)
    audit_mb = audit_ardour_template(mb_file)
    assert not audit_mb.is_valid
    assert any("Mixbus" in e for e in audit_mb.errors)


def test_mixbus_presentation_flag_is_rejected_even_without_program_version() -> None:
    xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<Session version="7004" sample-rate="48000" name="mb_flag">'
        b'<Routes><Route id="1" name="Bus 1"><PresentationInfo order="1" flags="Mixbus,AudioBus" color="0"/></Route></Routes>'
        b"</Session>"
    )
    with pytest.raises(ArdourMixbusUnsupportedError):
        parse_ardour_xml(xml)


def test_session_template_without_name_and_samplerate_parses_and_audits(tmp_path: Path) -> None:
    raw = build_blank_ardour_xml("Temp", 48000)
    root = ET.fromstring(raw)
    root.attrib.pop("name", None)
    root.attrib.pop("sample-rate", None)
    root.attrib.pop("uuid", None)
    tpl_path = tmp_path / "mix.template"
    tpl_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))

    audit = audit_ardour_template(tpl_path, track_sample_rates=(96000,))
    assert audit.is_valid
    assert audit.is_session_template is True
    assert audit.effective_target_samplerate == 96000


def test_corrupt_xml_and_missing_master_fail_audit(tmp_path: Path) -> None:
    bad = tmp_path / "bad.ardour"
    bad.write_bytes(b"<Session><broken")
    with pytest.raises(ArdourXmlError):
        parse_ardour_xml(bad.read_bytes())
    assert not audit_ardour_template(bad).is_valid

    no_master = tmp_path / "nomaster.ardour"
    no_master.write_bytes(b'<?xml version="1.0"?><Session version="7004" sample-rate="48000"><Routes/></Session>')
    res = audit_ardour_template(no_master)
    assert not res.is_valid
    assert any("Master" in e for e in res.errors)


def test_samplerate_and_bit_depth_resolution() -> None:
    assert resolve_target_ardour_samplerate([96000, 96000, 48000], template_sr=48000, has_existing_audio=False) == 96000
    assert resolve_target_ardour_samplerate([96000], template_sr=48000, has_existing_audio=True) == 48000
    assert resolve_target_ardour_bit_depth([(24, False), (24, False)], template_bit_depth=16, template_is_float=False, has_existing_audio=False) == (24, False)
    assert resolve_target_ardour_bit_depth([(24, False)], template_bit_depth=32, template_is_float=True, has_existing_audio=False) == (32, True)


def test_xml_security_dtd_entity_size_limit_duplicate_routegroup_and_plugins_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sessionpreplib.daw_processors import ardour_audit, ardour_xml

    dtd_xml = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "a">]><Session version="7004"/>'
    with pytest.raises(ArdourXmlError, match="DTD|ENTITY"):
        parse_ardour_xml(dtd_xml)

    # Size-cap enforcement in both parse_ardour_file and audit_ardour_template
    oversize = tmp_path / "huge.ardour"
    oversize.write_bytes(build_blank_ardour_xml("Huge", 48000))
    monkeypatch.setattr(ardour_xml, "MAX_ARDOUR_FILE_BYTES", 64)
    monkeypatch.setattr(ardour_audit, "MAX_ARDOUR_FILE_BYTES", 64)
    with pytest.raises(ArdourXmlError, match="safety limit"):
        ardour_xml.parse_ardour_file(oversize)
    res_big = audit_ardour_template(oversize)
    assert not res_big.is_valid and any("safety limit" in e for e in res_big.errors)
    monkeypatch.undo()

    # Duplicate casefolded RouteGroup warning + OSError tolerance on template plugins/ scan
    root = ET.fromstring(build_blank_ardour_xml("DupRG", 48000))
    rgs = root.find("RouteGroups")
    assert rgs is not None
    ET.SubElement(rgs, "RouteGroup", {"id": "1001", "name": "Drums", "routes": ""})
    ET.SubElement(rgs, "RouteGroup", {"id": "1002", "name": "DRUMS", "routes": ""})
    tpl_dir = tmp_path / "tpl_dup"
    (tpl_dir / "plugins").mkdir(parents=True)
    tpl_file = tpl_dir / "dup.template"
    tpl_file.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))

    orig_iterdir = Path.iterdir

    def _guarded_iterdir(self: Path):
        if self.name == "plugins":
            raise PermissionError("access denied")
        return orig_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", _guarded_iterdir)
    aud = audit_ardour_template(tpl_file)
    assert aud.is_valid
    assert any("Duplicate template RouteGroup name" in w for w in aud.warnings)
