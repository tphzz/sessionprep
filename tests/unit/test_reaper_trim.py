"""Unit tests for REAPER Slot 1 Trim (built-in JSFX utility/volume & optional VST3 donors)."""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib

import pytest

from sessionpreplib.daw_processors.reaper_rpp import RppChunk, RppLine, parse_rpp, serialize_rpp
from sessionpreplib.daw_processors.reaper_trim import (
    JSFX_VOLUME_CEILING_DB,
    JSFX_VOLUME_DISPLAY,
    apply_reaper_slot1_trim,
    build_jsfx_volume_nodes,
    collect_reaper_vst3_donors,
    format_rpp_fx_summary,
    inspect_reaper_slot1_trim,
    normalize_reaper_trim_plugin,
    patch_jsfx_volume_chunk,
    read_jsfx_volume_gain_db,
    resolve_reaper_trim_donor,
)


def _make_trackcontrol_vst_chunk(
    gain_db: float = 0.0,
    *,
    extra_params: dict[str, float] | None = None,
    reaper_framed: bool = False,
) -> RppChunk:
    if abs(gain_db) < 1e-6 and not extra_params:
        params: dict[str, float] | str = "default"
    else:
        params = {"kOpGain": (gain_db + 200.0) / 218.0}
        if extra_params:
            params.update(extra_params)
    payload = json.dumps({"settings": {"currentAB": 0}, "ab": [{"parameters": params}]}).encode() + b"\x00"
    comp = b"DGCT\x00\x00\x00\x00ZIP " + zlib.compress(payload)
    if reaper_framed:
        hdr_b64 = base64.b64encode(b"REAPER_HDR_16B!!").decode("ascii")  # ends with ==
        ctrl = b"CTRL_STATE_BYTES"
        state_blob = struct.pack("<I", len(comp)) + comp + struct.pack("<I", len(ctrl)) + ctrl
        state_b64 = base64.b64encode(state_blob).decode("ascii")
        trl_b64 = base64.b64encode(b"\x00\x00\x10\x00\x00\x00").decode("ascii")
        lines = [RppLine(hdr_b64), *[RppLine(state_b64[i : i + 128]) for i in range(0, len(state_b64), 128)], RppLine(trl_b64)]
    else:
        lines = [RppLine(base64.b64encode(comp).decode("ascii"))]
    return RppChunk(
        tag="VST",
        args=["VST3: TrackControl (DMG Audio)", "TrackControl.vst3", "0", "", "12345"],
        children=lines,
    )


def _make_protility_vst_chunk(gain_db: float = 0.0, *, pan: float = 0.0) -> RppChunk:
    xml = (
        f'<PROTILITY activeSlot="A"><slotA PRESET_MODIFIED="0">'
        f'<PARAM id="GAIN" value="{gain_db:.1f}"/><PARAM id="PAN" value="{pan:.1f}"/>'
        f"</slotA></PROTILITY>\x00"
    ).encode()
    blob = b"VC2!" + struct.pack("<I", len(xml)) + xml
    b64 = base64.b64encode(blob).decode("ascii")
    return RppChunk(
        tag="VST",
        args=["VST3: Protility (Process.Audio)", "Protility.vst3", "0", "", "54321"],
        children=[RppLine(b64)],
    )


def test_jsfx_volume_build_inspect_and_in_place_patch_preserves_150db_ceiling() -> None:
    trk = RppChunk(tag="TRACK", children=[RppLine('NAME "cKIK"')])
    info = apply_reaper_slot1_trim(trk, -2.55, preferred_plugin="jsfx_volume")
    assert info["gain_applied"] is True
    assert info["auto_inserted"] is True
    assert info["plugin"] == JSFX_VOLUME_DISPLAY

    inspected = inspect_reaper_slot1_trim(trk)
    assert inspected is not None
    assert inspected.plugin_id == "jsfx_volume"
    assert inspected.gain_db == pytest.approx(-2.55, abs=0.01)

    # Slider 2 (max volume limiter ceiling) must be >= 150 dB to prevent clipping
    fx = trk.find_chunk("FXCHAIN")
    assert fx is not None
    js = fx.find_chunk("JS")
    assert js is not None
    slider_toks = js.children[0].tokens  # type: ignore[union-attr]
    assert float(slider_toks[1]) == pytest.approx(JSFX_VOLUME_CEILING_DB, abs=0.01)

    # Patching again updates Slot 1 in-place without duplicating JSFX
    info2 = apply_reaper_slot1_trim(trk, 3.25, preferred_plugin="jsfx_volume")
    assert info2["auto_inserted"] is False
    assert len(fx.find_chunks("JS")) == 1
    assert read_jsfx_volume_gain_db(js) == pytest.approx(3.25, abs=0.01)


def test_jsfx_volume_roundtrip_through_rpp_serialization() -> None:
    root = RppChunk(
        tag="REAPER_PROJECT",
        args=["0.1", "7.0", "0"],
        children=[
            RppChunk(
                tag="TRACK",
                args=["{A}"],
                children=[
                    RppLine('NAME "MixBus"'),
                    RppChunk(tag="FXCHAIN", children=build_jsfx_volume_nodes(-4.75)),
                ],
            )
        ],
    )
    reparsed = parse_rpp(serialize_rpp(root))
    trk = reparsed.find_chunks("TRACK")[0]
    info = inspect_reaper_slot1_trim(trk)
    assert info is not None
    assert info.gain_db == pytest.approx(-4.75, abs=0.01)
    assert format_rpp_fx_summary(trk) == [JSFX_VOLUME_DISPLAY]


def test_vst3_donor_collection_cloning_and_patching_for_trackcontrol_and_protility() -> None:
    donor_tc = RppChunk(
        tag="TRACK",
        children=[
            RppLine('NAME "TC_Donor"'),
            RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), _make_trackcontrol_vst_chunk(0.0)]),
        ],
    )
    donor_pr = RppChunk(
        tag="TRACK",
        children=[
            RppLine('NAME "PR_Donor"'),
            RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), _make_protility_vst_chunk(0.0)]),
        ],
    )
    root = RppChunk(tag="REAPER_PROJECT", children=[donor_tc, donor_pr])
    donors = collect_reaper_vst3_donors(root)
    assert set(donors.keys()) == {"trackcontrol", "protility"}

    target = RppChunk(tag="TRACK", children=[RppLine('NAME "TargetBus"')])
    res = apply_reaper_slot1_trim(target, -3.5, preferred_plugin="trackcontrol", donors=donors)
    assert res["gain_applied"] is True
    assert res["auto_inserted"] is True
    inspected = inspect_reaper_slot1_trim(target)
    assert inspected is not None
    assert inspected.plugin_id == "trackcontrol"
    assert inspected.gain_db == pytest.approx(-3.5, abs=0.1)


def test_resolve_trim_donor_fallback_matrix() -> None:
    assert normalize_reaper_trim_plugin("utility/volume") == "jsfx_volume"
    assert normalize_reaper_trim_plugin("trackcontrol_vst3") == "trackcontrol"
    assert normalize_reaper_trim_plugin("auto") == "auto"

    pid, donor, info = resolve_reaper_trim_donor({}, "auto")
    assert pid == "jsfx_volume" and donor is None and info is not None

    # Q3: explicit trackcontrol/protility synthesize verified REAPER 7 VST3 donors when template has none
    pid2, donor2, info2 = resolve_reaper_trim_donor({}, "trackcontrol")
    assert pid2 == "trackcontrol" and donor2 is not None and info2 is not None
    pid3, donor3, info3 = resolve_reaper_trim_donor({}, "protility")
    assert pid3 == "protility" and donor3 is not None and info3 is not None


def test_jsfx_volume_compensates_pow2_formula_and_overrides_dash_ceiling() -> None:
    for target_db in (-60.0, -12.0, 0.0, 12.0):
        nodes = build_jsfx_volume_nodes(target_db)
        js = next(n for n in nodes if isinstance(n, RppChunk) and n.tag == "JS")
        slider1 = float(js.children[0].tokens[0])  # type: ignore[union-attr]
        # Cockos utility/volume computes 2^(slider1 / 6); verify actual dB within 0.001 dB
        actual_db = 20.0 * math.log10(2.0 ** (slider1 / 6.0))
        assert actual_db == pytest.approx(target_db, abs=0.001)
        assert read_jsfx_volume_gain_db(js) == pytest.approx(target_db, abs=0.01)

    # Existing utility/volume with "-" for Slider 2 (default 0 dBFS hard clipper) must be overridden to 150 dB
    dash_js = RppChunk(tag="JS", args=["utility/volume", ""], children=[RppLine("0.0 - - -")])
    assert patch_jsfx_volume_chunk(dash_js, -6.0) is True
    toks = dash_js.children[0].tokens  # type: ignore[union-attr]
    assert float(toks[1]) == pytest.approx(JSFX_VOLUME_CEILING_DB, abs=0.01)


def test_jsfx_volume_pan_preserves_pan_and_rejects_panned_or_nonfinite() -> None:
    clean_vp = RppChunk(tag="JS", args=["utility/volume_pan", "JS: Volume/Pan"], children=[RppLine("0.0 0.0 0.0 -")])
    assert patch_jsfx_volume_chunk(clean_vp, -8.5) is True
    toks = clean_vp.children[0].tokens  # type: ignore[union-attr]
    assert float(toks[0]) == pytest.approx(-8.5, abs=0.001)
    assert toks[1] == "0.0"  # Slider 2 (Pan) must never be overwritten to 150.0!

    # Q2: dirty panned utility/volume_pan is readable and patches Slider 1 in place while preserving Pan (-50.0)
    panned_vp = RppChunk(tag="JS", args=["utility/volume_pan", "JS: Volume/Pan"], children=[RppLine("0.0 -50.0 0.0 -")])
    assert read_jsfx_volume_gain_db(panned_vp) == pytest.approx(0.0, abs=0.001)
    assert patch_jsfx_volume_chunk(panned_vp, -3.0) is True
    assert panned_vp.children[0].tokens[1] == "-50.0"  # type: ignore[union-attr]

    # apply_reaper_slot1_trim patches panned volume_pan in place while keeping Pan untouched
    trk = RppChunk(tag="TRACK", children=[RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), panned_vp])])
    res = apply_reaper_slot1_trim(trk, -4.0, preferred_plugin="jsfx_volume")
    assert res["gain_applied"] is True and res["auto_inserted"] is False
    assert panned_vp.children[0].tokens[1] == "-50.0"  # type: ignore[union-attr]
    assert read_jsfx_volume_gain_db(panned_vp) == pytest.approx(-4.0, abs=0.01)

    # Non-finite / bool gains must be rejected BEFORE clamping (never +24 dB!)
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            build_jsfx_volume_nodes(bad)
        assert patch_jsfx_volume_chunk(clean_vp, bad) is False
        out = apply_reaper_slot1_trim(RppChunk(tag="TRACK"), bad)
        assert out["gain_applied"] is False


def test_vst3_multiblock_reaper_framing_preserves_header_controller_and_rejects_dirty_donors() -> None:
    clean_framed = _make_trackcontrol_vst_chunk(0.0, reaper_framed=True)
    dirty_tc = _make_trackcontrol_vst_chunk(0.0, extra_params={"kHpfFreq": 0.4})
    bypassed_tc = _make_trackcontrol_vst_chunk(0.0, extra_params={"kBypass": 1.0})
    dirty_pr = _make_protility_vst_chunk(0.0, pan=0.5)

    root = RppChunk(
        tag="REAPER_PROJECT",
        children=[
            RppChunk(tag="TRACK", children=[RppLine('NAME "Dirty"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), dirty_tc])]),
            RppChunk(tag="TRACK", children=[RppLine('NAME "Byp"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), bypassed_tc])]),
            RppChunk(tag="TRACK", children=[RppLine('NAME "DirtyPr"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), dirty_pr])]),
            RppChunk(tag="TRACK", children=[RppLine('NAME "Clean"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), clean_framed])]),
        ],
    )
    byp_info = inspect_reaper_slot1_trim(root.find_chunks("TRACK")[1])
    assert byp_info is not None and byp_info.is_bypassed is True
    dirty_info = inspect_reaper_slot1_trim(root.find_chunks("TRACK")[0])
    assert dirty_info is not None and dirty_info.is_clean_donor is False

    donors = collect_reaper_vst3_donors(root)
    assert set(donors.keys()) == {"trackcontrol"}  # dirty/bypassed donors excluded

    target = RppChunk(tag="TRACK", children=[RppLine('NAME "Bus"')])
    res = apply_reaper_slot1_trim(target, -7.25, preferred_plugin="trackcontrol", donors=donors)
    assert res["gain_applied"] is True
    vst = target.find_chunk("FXCHAIN").find_chunk("VST")  # type: ignore[union-attr]
    assert vst is not None
    # Header block and trailer block preserved verbatim; state block updated with exact comp_len + ctrl bytes
    assert vst.children[0].raw == clean_framed.children[0].raw  # type: ignore[union-attr]
    assert vst.children[-1].raw == clean_framed.children[-1].raw  # type: ignore[union-attr]
    state_b64 = "".join(c.raw for c in vst.children[1:-1])  # type: ignore[union-attr]
    state_raw = base64.b64decode(state_b64)
    comp_len = struct.unpack_from("<I", state_raw, 0)[0]
    ctrl_len = struct.unpack_from("<I", state_raw, 4 + comp_len)[0]
    assert state_raw[8 + comp_len : 8 + comp_len + ctrl_len] == b"CTRL_STATE_BYTES"
    inspected = inspect_reaper_slot1_trim(target)
    assert inspected is not None and inspected.gain_db == pytest.approx(-7.25, abs=0.1)


def test_offline_bypassed_and_dirty_slot1_are_activated_and_patched_or_replaced_and_unrecognized_protility_fails_closed() -> None:
    # Q1: Offline JSFX utility/volume (BYPASS 0 1 0) is brought online (BYPASS 0 0 0) and patched in place
    offline_js = RppChunk(tag="JS", args=["utility/volume", JSFX_VOLUME_DISPLAY], children=[RppLine("0.0 150.0 -")])
    trk_off = RppChunk(tag="TRACK", children=[RppLine('NAME "Drums"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 1 0"), offline_js])])
    info_off = inspect_reaper_slot1_trim(trk_off)
    assert info_off is not None and info_off.is_active is False and info_off.is_bypassed is False

    res = apply_reaper_slot1_trim(trk_off, -6.0, preferred_plugin="jsfx_volume")
    assert res["gain_applied"] is True and res["auto_inserted"] is False
    inspected_after = inspect_reaper_slot1_trim(trk_off)
    assert inspected_after is not None and inspected_after.is_active is True and inspected_after.is_bypassed is False
    assert inspected_after.gain_db == pytest.approx(-6.0, abs=0.01)

    # Q2 + Q4: Dirty TrackControl (kHpfFreq) is patched in place under auto/trackcontrol, and replaced under replace_existing=True
    dirty_tc = _make_trackcontrol_vst_chunk(0.0, extra_params={"kHpfFreq": 0.4})
    trk_dirty = RppChunk(tag="TRACK", children=[RppLine('NAME "Gtr"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), dirty_tc])])
    res_patch = apply_reaper_slot1_trim(trk_dirty, -4.0, preferred_plugin="auto")
    assert res_patch["gain_applied"] is True and res_patch["auto_inserted"] is False
    after_patch = inspect_reaper_slot1_trim(trk_dirty)
    assert after_patch is not None and after_patch.plugin_id == "trackcontrol" and after_patch.gain_db == pytest.approx(-4.0, abs=0.1)
    assert after_patch.is_clean_donor is False  # kHpfFreq preserved

    res_rep = apply_reaper_slot1_trim(trk_dirty, -4.0, preferred_plugin="jsfx_volume", replace_existing=True)
    assert res_rep["gain_applied"] is True and res_rep["replaced"] == "VST3: TrackControl (DMG Audio)"
    assert inspect_reaper_slot1_trim(trk_dirty).plugin_id == "jsfx_volume"  # type: ignore[union-attr]

    # Unrecognized outer wrapper around Protility VC2! must fail closed (never corrupt stale outer length)
    xml = b'<PROTILITY activeSlot="A"><slotA PRESET_MODIFIED="0"><PARAM id="GAIN" value="0.0"/><PARAM id="PAN" value="0.0"/></slotA></PROTILITY>\x00'
    vc2_blob = b"VC2!" + struct.pack("<I", len(xml)) + xml
    wrapped = struct.pack("<II", len(vc2_blob), 1) + vc2_blob + b"EXTRA_TRAILER"
    vst_wrapped = RppChunk(
        tag="VST",
        args=["VST3: Protility (Process.Audio)", "Protility.vst3", "0", "", "54321"],
        children=[RppLine(base64.b64encode(wrapped).decode("ascii"))],
    )
    trk_wrap = RppChunk(tag="TRACK", children=[RppLine('NAME "Wrap"'), RppChunk(tag="FXCHAIN", children=[RppLine("BYPASS 0 0 0"), vst_wrapped])])
    assert inspect_reaper_slot1_trim(trk_wrap) is None
    assert collect_reaper_vst3_donors(RppChunk(tag="REAPER_PROJECT", children=[trk_wrap])) == {}
