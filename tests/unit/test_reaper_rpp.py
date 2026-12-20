"""Unit tests for pure-Python REAPER (.rpp) AST parser, serializer, ISBUS tree, and AUXRECV remapping."""

from __future__ import annotations

import math

import pytest

from sessionpreplib.daw_processors.reaper_rpp import (
    MIN_REAPER_DB,
    RppChunk,
    RppLine,
    RppTrackNode,
    db_to_reaper_amp,
    decode_reaper_pan_law,
    extract_folder_tree,
    flatten_folder_tree,
    format_rpp_tokens,
    hex_color_to_peakcol,
    parse_rpp,
    project_pan_law,
    project_pan_law_db,
    project_samplerate,
    reaper_amp_to_db,
    remap_auxrecv_indices,
    serialize_rpp,
    set_track_fader_db,
    tokenize_rpp_line,
    track_isbus,
    track_name,
    track_pan_law,
    track_volpan,
)

_SAMPLE_RPP = """<REAPER_PROJECT 0.1 "7.15" 1700000000
  SAMPLERATE 48000 0 0
  PANLAW 0.70794578438414
  <EXT
    CUSTOM_KEY "value with spaces"
  >
  <TRACK {11111111-1111-1111-1111-111111111111}
    NAME "Drums Folder"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {11111111-1111-1111-1111-111111111111}
    MAINSEND 1 0
  >
  <TRACK {22222222-2222-2222-2222-222222222222}
    NAME "Kick Sub"
    VOLPAN 1 0 -1 -1 1
    ISBUS 1 1
    TRACKID {22222222-2222-2222-2222-222222222222}
    MAINSEND 1 0
  >
  <TRACK {33333333-3333-3333-3333-333333333333}
    NAME "Kick In"
    VOLPAN 0.50118723362727 0 -1 -1 1
    ISBUS 2 -2
    TRACKID {33333333-3333-3333-3333-333333333333}
    MAINSEND 1 0
    <FXCHAIN
      BYPASS 0 0 0
      <VST "VST3: ReaEQ (Cockos)" reaeq.vst3 0 "" 123456
        QUFBQUFBQUFBQUFB
      >
    >
  >
  <TRACK {44444444-4444-4444-4444-444444444444}
    NAME "Drum Bus"
    VOLPAN 1 0 -1 -1 1
    ISBUS 0 0
    AUXRECV 0 0 1 0 0 0 0 0 0 -1:U 0 -1 ''
    TRACKID {44444444-4444-4444-4444-444444444444}
    MAINSEND 1 0
  >
>
"""


def test_rpp_lossless_roundtrip_preserves_unknown_chunks_and_quotes() -> None:
    root = parse_rpp(_SAMPLE_RPP)
    assert root.tag == "REAPER_PROJECT"
    assert project_samplerate(root) == 48000
    assert project_pan_law_db(root) == pytest.approx(-3.0, abs=0.05)

    ext = root.find_chunk("EXT")
    assert ext is not None
    assert ext.find_line("CUSTOM_KEY") is not None

    out = serialize_rpp(root)
    reparsed = parse_rpp(out)
    assert len(reparsed.find_chunks("TRACK")) == 4
    assert "QUFBQUFBQUFBQUFB" in out
    assert track_name(reparsed.find_chunks("TRACK")[0]) == "Drums Folder"


def test_tokenize_and_format_reaper_three_quote_styles() -> None:
    line = format_rpp_tokens(["NAME", 'Kick "In"', "Snare 'Top'", 'Both "a" and \'b\'', ""])
    toks = tokenize_rpp_line(line)
    assert toks == ["NAME", 'Kick "In"', "Snare 'Top'", 'Both "a" and \'b\'', ""]


def test_isbus_nested_folder_tree_roundtrip_and_insertion() -> None:
    root = parse_rpp(_SAMPLE_RPP)
    tracks = root.find_chunks("TRACK")
    tree = extract_folder_tree(tracks)
    assert len(tree) == 2  # Drums Folder + Drum Bus
    drums = tree[0]
    assert track_name(drums.chunk) == "Drums Folder"
    assert len(drums.children) == 1
    kick_sub = drums.children[0]
    assert len(kick_sub.children) == 1

    # Insert a sibling track under Kick Sub and verify ISBUS deltas rebalance cleanly
    new_trk = RppChunk(tag="TRACK", children=[RppLine('NAME "Kick Out"'), RppLine("ISBUS 0 0")])
    kick_sub.children.append(RppTrackNode(uid="{55555555-5555-5555-5555-555555555555}", chunk=new_trk))
    flat = flatten_folder_tree(tree)
    assert [track_name(nd.chunk) for nd in flat] == [
        "Drums Folder", "Kick Sub", "Kick In", "Kick Out", "Drum Bus",
    ]
    assert [track_isbus(nd.chunk) for nd in flat] == [
        (1, 1), (1, 1), (0, 0), (2, -2), (0, 0),
    ]


def test_isbus_malformed_hierarchy_raises_value_error() -> None:
    unclosed = """<REAPER_PROJECT 0.1 "7.0" 0
  <TRACK {A}
    NAME "Open"
    ISBUS 1 1
  >
>
"""
    root = parse_rpp(unclosed)
    with pytest.raises(ValueError, match="Unclosed ISBUS"):
        extract_folder_tree(root.find_chunks("TRACK"))

    underflow = """<REAPER_PROJECT 0.1 "7.0" 0
  <TRACK {A}
    NAME "BadClose"
    ISBUS 2 -1
  >
>
"""
    root2 = parse_rpp(underflow)
    with pytest.raises(ValueError, match="Unbalanced ISBUS"):
        extract_folder_tree(root2.find_chunks("TRACK"))


def test_auxrecv_indices_remap_after_insertion_and_drop_when_source_pruned() -> None:
    root = parse_rpp(_SAMPLE_RPP)
    tree = extract_folder_tree(root.find_chunks("TRACK"))
    old_flat = flatten_folder_tree(tree)
    old_uid_by_idx = {i: nd.uid for i, nd in enumerate(old_flat)}

    # Insert a track at index 0 -> Drums Folder shifts from index 0 to index 1
    prepended = RppTrackNode(
        uid="{00000000-0000-0000-0000-000000000001}",
        chunk=RppChunk(tag="TRACK", children=[RppLine('NAME "Intro"'), RppLine("ISBUS 0 0")]),
    )
    tree.insert(0, prepended)
    new_flat = flatten_folder_tree(tree)
    remap_auxrecv_indices(old_uid_by_idx, new_flat)
    drum_bus = next(nd.chunk for nd in new_flat if track_name(nd.chunk) == "Drum Bus")
    recvs = drum_bus.find_lines("AUXRECV")
    assert len(recvs) == 1
    assert recvs[0].tokens[1] == "1"

    # Now prune Drums Folder -> AUXRECV pointing to pruned source must be dropped
    pruned_tree = [nd for nd in tree if track_name(nd.chunk) != "Drums Folder"]
    pruned_flat = flatten_folder_tree(pruned_tree)
    remap_auxrecv_indices({i: nd.uid for i, nd in enumerate(new_flat)}, pruned_flat)
    drum_bus2 = next(nd.chunk for nd in pruned_flat if track_name(nd.chunk) == "Drum Bus")
    assert drum_bus2.find_lines("AUXRECV") == []


def test_volpan_db_amp_and_peakcol_bgr_encoding() -> None:
    assert db_to_reaper_amp(0.0) == pytest.approx(1.0, abs=1e-9)
    assert db_to_reaper_amp(-6.0205999) == pytest.approx(0.5, abs=1e-6)
    assert db_to_reaper_amp(12.0) == pytest.approx(3.9810717, abs=1e-6)
    assert db_to_reaper_amp(-150.0) == 0.0
    assert db_to_reaper_amp(float("-inf")) == 0.0
    assert reaper_amp_to_db(0.0) == MIN_REAPER_DB
    assert reaper_amp_to_db(db_to_reaper_amp(-4.5)) == pytest.approx(-4.5, abs=1e-6)

    trk = RppChunk(tag="TRACK", children=[RppLine("VOLPAN 1 0.25 -1 -1 1")])
    set_track_fader_db(trk, 6.0)
    db, pan = track_volpan(trk)
    assert db == pytest.approx(6.0, abs=1e-5)
    assert pan == pytest.approx(0.25, abs=1e-5)

    # RGB #E06C75 -> R=0xE0, G=0x6C, B=0x75 -> 0x01756CE0
    assert hex_color_to_peakcol("#E06C75") == 0x01756CE0
    assert hex_color_to_peakcol("bad") is None
    assert math.isfinite(reaper_amp_to_db(1.0))


def test_reaper_db_amp_monotonic_floor_and_nonfinite_guards() -> None:
    amps = [0.0, 1e-12, 1e-9, 1e-8, 3.16227766e-8, 1e-7, 1e-3, 1.0]
    dbs = [reaper_amp_to_db(a) for a in amps]
    assert all(db >= MIN_REAPER_DB for db in dbs)
    assert all(dbs[i] <= dbs[i + 1] for i in range(len(dbs) - 1))

    assert db_to_reaper_amp(float("nan")) == 0.0
    assert db_to_reaper_amp(float("inf")) == 0.0
    assert db_to_reaper_amp(1e9) == pytest.approx(10.0 ** (200.0 / 20.0))
    assert db_to_reaper_amp(True) == 0.0
    assert reaper_amp_to_db(float("nan")) == MIN_REAPER_DB
    assert reaper_amp_to_db(True) == MIN_REAPER_DB

    bad_root = parse_rpp(
        '<REAPER_PROJECT 0.1 "7.0" 0\n  SAMPLERATE inf 0 0\n  PANLAW nan\n'
        '  <TRACK {A}\n    NAME "T"\n    VOLPAN 1 nan -1 -1 1\n  >\n>\n'
    )
    assert project_samplerate(bad_root) == 48000
    assert project_pan_law_db(bad_root) is None
    fdb, pan = track_volpan(bad_root.find_chunks("TRACK")[0])
    assert fdb == pytest.approx(0.0) and pan == pytest.approx(0.0)


def test_reaper_pan_law_decodes_uncompensated_compensated_and_track_overrides() -> None:
    zero = decode_reaper_pan_law(1.0)
    assert zero is not None and zero.depth_db == 0.0 and zero.compensated is False

    uncomp3 = decode_reaper_pan_law(0.7079457844)
    assert uncomp3 is not None and uncomp3.depth_db == pytest.approx(-3.0, abs=0.02)
    assert uncomp3.compensated is False

    comp3 = decode_reaper_pan_law(1.4125375446)
    assert comp3 is not None and comp3.depth_db == pytest.approx(-3.0, abs=0.02)
    assert comp3.compensated is True and "compensated" in comp3.label

    comp6 = decode_reaper_pan_law(1.9952623150)
    assert comp6 is not None and comp6.depth_db == pytest.approx(-6.0, abs=0.02)
    assert comp6.compensated is True

    assert decode_reaper_pan_law(-1.0) is None
    assert decode_reaper_pan_law(0.0) is None
    assert decode_reaper_pan_law(True) is None
    assert decode_reaper_pan_law(float("nan")) is None
    assert decode_reaper_pan_law(float("inf")) is None
    assert decode_reaper_pan_law(float("-inf")) is None
    assert decode_reaper_pan_law(1e-12) is None
    assert decode_reaper_pan_law(1e200) is None
    assert decode_reaper_pan_law(1e308) is None

    rpp = parse_rpp(
        '<REAPER_PROJECT 0.1 "7.15" 0\n'
        "  PANLAW 1.4125375446\n"
        "  <TRACK {A}\n    NAME Inherit\n    VOLPAN 1 0 -1 -1 1\n  >\n"
        "  <TRACK {B}\n    NAME Zero\n    VOLPAN 1 0 1 -1 1\n  >\n"
        "  <TRACK {C}\n    NAME Minus3\n    VOLPAN 1 0 0.7079457844 -1 1\n  >\n"
        "  <TRACK {D}\n    NAME Comp6\n    VOLPAN 1 0 1.9952623150 -1 1\n  >\n"
        "  <TRACK {E}\n    NAME Short\n    VOLPAN 1 0\n  >\n"
        "  <TRACK {F}\n    NAME Bad\n    VOLPAN 1 0 bad -1 1\n  >\n"
        ">\n"
    )
    proj = project_pan_law(rpp)
    assert proj is not None and proj.depth_db == pytest.approx(-3.0, abs=0.02) and proj.compensated is True
    assert project_pan_law_db(rpp) == pytest.approx(-3.0, abs=0.02)

    tracks = rpp.find_chunks("TRACK")
    assert track_pan_law(tracks[0]) is None
    t_zero = track_pan_law(tracks[1])
    assert t_zero is not None and t_zero.depth_db == 0.0 and t_zero.compensated is False
    t_m3 = track_pan_law(tracks[2])
    assert t_m3 is not None and t_m3.depth_db == pytest.approx(-3.0, abs=0.02) and t_m3.compensated is False
    t_c6 = track_pan_law(tracks[3])
    assert t_c6 is not None and t_c6.depth_db == pytest.approx(-6.0, abs=0.02) and t_c6.compensated is True
    assert track_pan_law(tracks[4]) is None
    assert track_pan_law(tracks[5]) is None
