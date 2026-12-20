"""SessionPrep <-> ptxlib integration tests (PTSL calibration, offline pipeline, audit caveats, facade)."""


from __future__ import annotations


import logging
from pathlib import Path
from types import SimpleNamespace


import numpy as np
import pytest
import soundfile as sf


import ptxlib


from ptxlib import (
    OfflineNonAudioTrackRequest,
    OfflinePtxWriteRequest,
    PtxSession,
    PtxSessionBuilder,
    PtxTrack,
    write_offline_ptx_session,
)
from ptxlib.patches import patch_track_states, patch_window_view


from sessionpreplib import ptx as sp_ptx


from sessionpreplib.daw_processors import protools_ptx, ptsl_helpers


from sessionpreplib.daw_processors.protools import ProToolsDawProcessor


from sessionpreplib.daw_processors.protools_ptx import EmptyTrackCleanupPlan, apply_post_close_ptx_patches


from sessionpreplib.daw_processors.protools_ptx_media import (
    TargetAudioSpec,
    _embed_protools_wav_identity,
    stage_session_audio_files,
)


from sessionpreplib.daw_processors.protools_ptx_offline import _build_expand_track_states, execute_offline_ptx_creation


from sessionpreplib.daw_processors.protools_ptx_plan import _collect_expand_routing_folders, build_protools_creation_plan


from sessionpreplib.daw_processors.protools_ptx_preview import inspect_protools_template_topology


from sessionpreplib.models import SessionContext, TrackContext, TransferEntry


from tests.unit._ptx_fixtures import (
    _build_clean_template_ptxt,
    _build_synthetic_ptx,
    _inject_chunk_2016,
    _write_wav,
)



def test_sessionpreplib_ptx_facade_reexports_ptxlib() -> None:
    """Verify sessionpreplib.ptx exposes every public ptxlib symbol plus Signal Flow adapters."""
    for name in ptxlib.__all__:
        assert hasattr(sp_ptx, name), f"Missing ptxlib re-export: {name}"
    assert hasattr(sp_ptx, "build_annotated_signal_flow")
    assert hasattr(sp_ptx, "validate_signal_flow_balance")


def test_sessionprep_topology_audit_and_caveat_logging(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ptx_file = tmp_path / "BuilderSong.ptx"
    ptx_file.write_bytes(_build_synthetic_ptx())
    topo = inspect_protools_template_topology(ptx_file)
    assert topo.audit is not None
    assert topo.audit.has_unparsed_tempo_ramps is False

    ptx_warn = PtxSession.from_bytes(_build_synthetic_ptx())
    ptx_warn.has_unparsed_tempo_ramps = True
    with caplog.at_level(logging.WARNING):
        protools_ptx.log_ptx_audit_caveats(ptx_warn.audit(), "TestTemplate.ptxt")
    assert "unparsed tempo ramps" in caplog.text


def test_calibrate_signalpath_base_consensus_and_drift(monkeypatch):
    sess = PtxSession.from_bytes(_build_synthetic_ptx())
    base = 0x30000180
    live = [SimpleNamespace(id=t.uuid_braced, name=t.name) for t in sess.tracks]
    mapping = {
        sess.track_by_name("KIK").uuid_braced: [hex(base + 0)],
        sess.track_by_name("Kick").uuid_braced: [hex(base + 0)],
        sess.track_by_name("Snare").uuid_braced: [hex(base + 1)],  # unsaved output drift
    }
    monkeypatch.setattr(
        ptsl_helpers,
        "get_track_main_output_assignments",
        lambda _eng, tids: mapping.get(tids[0], []),
    )
    resolved_base, verified, warnings = ptsl_helpers.calibrate_signalpath_base(object(), sess, live)
    assert resolved_base == base
    assert verified == 2
    assert len(warnings) == 1

def test_calibrate_signalpath_base_rejects_ties_malformed_and_zero_matches(monkeypatch):
    sess = PtxSession.from_bytes(_build_synthetic_ptx())
    live = [SimpleNamespace(id=t.uuid_braced, name=t.name) for t in sess.tracks]

    # Strict 1-vs-1 tie must raise RuntimeError instead of guessing
    tie_map = {
        sess.track_by_name("KIK").uuid_braced: [hex(0x30000100)],
        sess.track_by_name("Kick").uuid_braced: [hex(0x30000200)],
    }
    monkeypatch.setattr(ptsl_helpers, "get_track_main_output_assignments", lambda _e, tids: tie_map.get(tids[0], []))
    with pytest.raises(RuntimeError, match="Ambiguous"):
        ptsl_helpers.calibrate_signalpath_base(object(), sess, live)

    # Malformed / non-string / empty assignments raise zero-match RuntimeError
    bad_map = {sess.track_by_name("KIK").uuid_braced: ["not-hex"], sess.track_by_name("Kick").uuid_braced: [None]}
    monkeypatch.setattr(ptsl_helpers, "get_track_main_output_assignments", lambda _e, tids: bad_map.get(tids[0], []))
    with pytest.raises(RuntimeError, match="no routed tracks matched"):
        ptsl_helpers.calibrate_signalpath_base(object(), sess, live)

def test_offline_ptx_writer_and_post_close_patch_default_to_edit_top(tmp_path: Path) -> None:
    builder = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    builder.add_folder("DRUMS", routing=True, format="Stereo")
    template_bytes = _inject_chunk_2016(builder.to_bytes(), active_edit=True, scroll_y=0)
    mix_scrolled, _ = patch_window_view(template_bytes, active_window="Mix", edit_scroll_y=4464)
    ptxt = tmp_path / "MixTemplate.ptxt"
    ptxt.write_bytes(mix_scrolled)
    pre = PtxSession.from_file(ptxt)
    assert pre.info.active_window == "Mix" and pre.info.edit_scroll_y == 4464

    # 1. Direct OfflinePtxWriteRequest with active_window="Edit", edit_scroll_y=0
    out_ptx = tmp_path / "SessionOut.ptx"
    write_offline_ptx_session(
        OfflinePtxWriteRequest(
            ptxt_path=ptxt,
            output_ptx_path=out_ptx,
            session_dir=tmp_path,
            active_window="Edit",
            edit_scroll_y=0,
        )
    )
    parsed = PtxSession.from_file(out_ptx)
    assert parsed.info.active_window == "Edit"
    assert parsed.info.edit_scroll_y == 0

    # 2. Full SessionPrep offline pipeline defaults to Edit + scroll 0
    wav = tmp_path / "Kick.wav"
    sf.write(wav, np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_24")
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    sess = SessionContext(
        tracks=[tc],
        output_tracks=[tc],
        config={},
        project_name="Demo",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    rf = pre.track_by_name("DRUMS")
    assert rf is not None
    plan = build_protools_creation_plan(
        ptxt,
        sess,
        {"Kick.wav": rf.uuid_braced},
        [{"id": rf.uuid_braced, "name": "DRUMS"}],
        compute_signal_flow=False,
    )
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir()
    created = execute_offline_ptx_creation(plan, proj_dir)
    s_offline = PtxSession.from_file(created.write_result.ptx_path)
    assert s_offline.info.active_window == "Edit"
    assert s_offline.info.edit_scroll_y == 0

    # 3. PTSL Hybrid apply_post_close_ptx_patches defaults to Edit + scroll 0
    hybrid_ptx = tmp_path / "Hybrid.ptx"
    hybrid_ptx.write_bytes(mix_scrolled)
    orig_hybrid, summary = apply_post_close_ptx_patches(hybrid_ptx)
    assert orig_hybrid == mix_scrolled
    assert summary["session_settings"].get("active_window") == "Edit"
    assert summary["session_settings"].get("edit_scroll_y") == 0
    s_hyb = PtxSession.from_file(hybrid_ptx)
    assert s_hyb.info.active_window == "Edit"
    assert s_hyb.info.edit_scroll_y == 0

def test_wav_bwf_umid_strips_preexisting_duplicates_and_rejects_rf64(tmp_path: Path):
    src = _write_wav(tmp_path / "BwfSource.wav", 48000, 1, frames=4800)
    # Pre-seed stale bext + umid + minf chunks into source WAV
    stale_id, stale_umid, _ = _embed_protools_wav_identity(src)
    assert src.read_bytes().count(b"bext") == 1

    proj_root = tmp_path / "projects"
    proj_root.mkdir()
    staged = stage_session_audio_files(proj_root, "CleanBwf", [src], TargetAudioSpec(48000, 24))
    out_bytes = Path(staged.staged_files[0].dest_path).read_bytes()
    # Must contain EXACTLY ONE of each chunk with the NEW identity (zero duplicates, zero stale IDs)
    assert out_bytes.count(b"bext") == 1
    assert out_bytes.count(b"umid") == 1
    assert out_bytes.count(b"minf") == 1
    assert staged.staged_files[0].file_id8 in out_bytes
    assert staged.staged_files[0].file_id8 != stale_id
    assert stale_umid not in out_bytes
    # Verify soundfile still reads the rewritten WAV cleanly
    info = sf.info(staged.staged_files[0].dest_path)
    assert info.frames == 4800 and info.samplerate == 48000

    # RF64 WAV must raise ValueError rather than silently returning unembedded UMIDs
    rf64 = tmp_path / "Big.wav"
    rf64.write_bytes(b"RF64\xff\xff\xff\xffWAVEds64\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="RF64"):
        _embed_protools_wav_identity(rf64)

def test_protools_processor_offline_transfer_end_to_end_and_empty_plan_guard(tmp_path: Path):
    ptxt = tmp_path / "Mix.ptxt"
    ptxt.write_bytes(_build_clean_template_ptxt())
    wav = _write_wav(tmp_path / "Kick.wav", 48000, 1, frames=4800)
    proj_root = tmp_path / "out"
    proj_root.mkdir()

    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    proc = ProToolsDawProcessor(instance_index=0, instance_group="", instance_name="Mix", instance_ptxt_path=str(ptxt))
    proc.configure({
        "protools_transfer_backend": "offline_ptx",
        "protools_project_dir": str(proj_root),
        "protools_stage_bus_faders": False,
    })
    ok, msg = proc.check_connectivity()
    assert ok is True and "Offline .ptx ready" in msg

    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="OfflineRun",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    proc.fetch(sess, ignore_cache=True)
    kik_folder = next(f for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"Kick.wav": kik_folder["id"]}

    results = proc.transfer(sess, "")
    assert results and all(r.success for r in results)
    ptx_out = proj_root / "OfflineRun" / "OfflineRun.ptx"
    assert ptx_out.is_file()
    parsed = PtxSession.from_file(ptx_out)
    assert [t.name for t in parsed.tracks] == ["KIK", "Kick", "KIK-VCA"]

    # Empty plan guard: invalid folder target -> fails cleanly without creating session dir!
    sess_bad = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="NoTracksRun",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
        daw_state={proc.id: {"folders": [{"id": "bogus", "name": "MissingFolder"}], "assignments": {"Kick.wav": "bogus"}}},
    )
    bad_res = proc.transfer(sess_bad, "")
    assert any(not r.success for r in bad_res)
    assert not (proj_root / "NoTracksRun").exists()

def test_offline_ptx_creation_expands_collapsed_routing_folders_by_default(tmp_path: Path):

    collapsed_raw, _ = patch_track_states(
        _build_clean_template_ptxt(),
        {"KIK": {"folder_open": False}, "VOX": {"folder_open": False}},
    )
    ptxt = tmp_path / "Collapsed.ptxt"
    ptxt.write_bytes(collapsed_raw)
    tpl_sess = PtxSession.from_file(ptxt)
    assert tpl_sess.track_by_name("KIK").is_folder_open is False  # type: ignore[union-attr]
    assert tpl_sess.track_by_name("VOX").is_folder_open is False  # type: ignore[union-attr]

    wav = _write_wav(tmp_path / "Kick.wav", 48000, 1, frames=4800)
    proj_root = tmp_path / "out"
    proj_root.mkdir()
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    proc = ProToolsDawProcessor(instance_index=0, instance_group="", instance_name="Collapsed", instance_ptxt_path=str(ptxt))
    proc.configure({
        "protools_transfer_backend": "offline_ptx",
        "protools_project_dir": str(proj_root),
        "protools_stage_bus_faders": False,
    })
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="ExpandedRun",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    proc.fetch(sess, ignore_cache=True)
    kik_folder = next(f for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"Kick.wav": kik_folder["id"]}

    results = proc.transfer(sess, "")
    assert results and all(r.success for r in results)
    out_sess = PtxSession.from_file(proj_root / "ExpandedRun" / "ExpandedRun.ptx")
    assert [t.name for t in out_sess.tracks] == ["KIK", "Kick", "KIK-VCA"]
    assert out_sess.track_by_name("KIK").is_folder_open is True  # type: ignore[union-attr]

    # General-purpose write_offline_ptx_session preserves collapsed state when track_states is omitted
    raw_dir = proj_root / "RawRun"
    raw_dir.mkdir()
    raw_out = write_offline_ptx_session(OfflinePtxWriteRequest(
        ptxt_path=ptxt, output_ptx_path=raw_dir / "RawRun.ptx", session_dir=raw_dir,
        sample_rate=48000, bit_depth=24, audio_files=(), tracks=(),
    ))
    raw_sess = PtxSession.from_file(raw_out.ptx_path)
    assert raw_sess.track_by_name("KIK").is_folder_open is False  # type: ignore[union-attr]


def test_offline_ptx_expands_enclosing_basic_folder_and_handles_edge_cases(tmp_path: Path):
    # Build a template where collapsed BasicFolder 'DrumsBox' encloses collapsed RoutingFolder 'SubRF',
    # while unrelated BasicFolder 'UtilBox' (holding a surviving Midi track) stays collapsed.
    base_ptxt = tmp_path / "Base.ptxt"
    base_ptxt.write_bytes(_build_clean_template_ptxt())
    ext_ptxt = tmp_path / "Nested.ptxt"
    write_offline_ptx_session(OfflinePtxWriteRequest(
        ptxt_path=base_ptxt, output_ptx_path=ext_ptxt, session_dir=tmp_path,
        sample_rate=48000, bit_depth=24, audio_files=(), tracks=(),
        extra_tracks=(
            OfflineNonAudioTrackRequest("DrumsBox", "BasicFolder", is_folder_open=False),
            OfflineNonAudioTrackRequest("SubRF", "RoutingFolder", channels=2, parent_folder_name="DrumsBox", is_folder_open=False),
            OfflineNonAudioTrackRequest("UtilBox", "BasicFolder", is_folder_open=False),
            OfflineNonAudioTrackRequest("UtilMidi", "Midi", parent_folder_name="UtilBox"),
        ),
    ))
    collapsed_bytes, _ = patch_track_states(ext_ptxt.read_bytes(), {"KIK": {"folder_open": False}})
    ext_ptxt.write_bytes(collapsed_bytes)
    pre = PtxSession.from_file(ext_ptxt)
    assert pre.track_by_name("DrumsBox").is_folder_open is False  # type: ignore[union-attr]
    assert pre.track_by_name("SubRF").is_folder_open is False  # type: ignore[union-attr]
    assert pre.track_by_name("UtilBox").is_folder_open is False  # type: ignore[union-attr]

    wav = _write_wav(tmp_path / "Kick.wav", 48000, 1, frames=4800)
    proj_root = tmp_path / "out"
    proj_root.mkdir()
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="NestedRun",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    sub_rf = pre.track_by_name("SubRF")
    assert sub_rf is not None
    plan = build_protools_creation_plan(
        ext_ptxt, sess, {"Kick.wav": sub_rf.uuid_braced},
        [{"id": sub_rf.uuid_braced, "name": "SubRF"}],
        compute_signal_flow=False,
    )
    assert "DrumsBox" in plan.expand_folder_names and "SubRF" in plan.expand_folder_names
    assert "UtilBox" not in plan.expand_folder_names

    out = execute_offline_ptx_creation(plan, proj_root)
    post = PtxSession.from_file(out.write_result.ptx_path)
    assert post.track_by_name("DrumsBox").is_folder_open is True  # type: ignore[union-attr]
    assert post.track_by_name("SubRF").is_folder_open is True  # type: ignore[union-attr]
    assert post.track_by_name("UtilBox").is_folder_open is False  # type: ignore[union-attr]

    # Cycle protection + case-insensitive dedup + deleted-folder filter
    t_a = PtxTrack(index=0, name="A", track_type="BasicFolder", uuid_hex="a" * 32, uuid_braced="{aaaaaaaa-aaaaaaaa-aaaaaaaa-aaaaaaaa}", format="None", parent_folder_uuid="{bbbbbbbb-bbbbbbbb-bbbbbbbb-bbbbbbbb}")
    t_b = PtxTrack(index=1, name="B", track_type="RoutingFolder", uuid_hex="b" * 32, uuid_braced="{bbbbbbbb-bbbbbbbb-bbbbbbbb-bbbbbbbb}", format="Stereo", parent_folder_uuid="{aaaaaaaa-aaaaaaaa-aaaaaaaa-aaaaaaaa}")
    assert _collect_expand_routing_folders(SimpleNamespace(tracks=[t_a, t_b]), EmptyTrackCleanupPlan([], [], {})) == ("A", "B")  # type: ignore[arg-type]
    assert list(_build_expand_track_states(("KIK", "kik", "VOX"), ("vox",)).keys()) == ["KIK"]


def test_execute_offline_ptx_creation_rollback_and_existing_dir_guard(tmp_path: Path) -> None:
    from dataclasses import replace as dc_replace

    ptxt_min = tmp_path / "Minimal.ptxt"
    ptxt_min.write_bytes(_build_clean_template_ptxt(include_0f3d=False, include_2587=False))
    wav = _write_wav(tmp_path / "Kick.wav", 48000, 1, frames=4800)
    proj_root = tmp_path / "out"
    proj_root.mkdir()
    tpl = PtxSession.from_file(ptxt_min)
    kik = tpl.track_by_name("KIK")
    assert kik is not None

    existing = proj_root / "ExistingSession"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("safe")
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="ExistingSession",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    plan_existing = build_protools_creation_plan(
        ptxt_min, sess, {"Kick.wav": kik.uuid_braced}, [{"id": kik.uuid_braced, "name": "KIK"}],
        compute_signal_flow=False,
    )
    with pytest.raises(FileExistsError):
        execute_offline_ptx_creation(plan_existing, proj_root)
    assert sentinel.is_file()

    sess_rb = SessionContext(
        tracks=[tc], output_tracks=[tc], config={}, project_name="RollbackSong",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    plan_rb = build_protools_creation_plan(
        ptxt_min, sess_rb, {"Kick.wav": kik.uuid_braced}, [{"id": kik.uuid_braced, "name": "KIK"}],
        compute_signal_flow=False,
    )
    bad_plan = dc_replace(plan_rb, tracks=(dc_replace(plan_rb.tracks[0], parent_folder_uuid="{00000000-0000-0000-0000-000000000000}"),))
    with pytest.raises(ValueError, match="missing, non-folder, or deleted parent folder"):
        execute_offline_ptx_creation(bad_plan, proj_root)
    assert not (proj_root / "RollbackSong").exists()

