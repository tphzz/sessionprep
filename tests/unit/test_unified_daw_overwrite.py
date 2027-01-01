"""Cross-DAW regression suite for the unified atomic overwrite and destination-safety model."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import zipfile

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.project_io import (
    DestinationCheckSpec,
    cleanup_dir_safe,
    commit_project_dir_atomic,
    path_lexists,
    validate_project_destination,
)
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionpreplib.ptx import PtxSession


def _write_test_wav(path: Path, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, sig, sr, subtype="PCM_24")
    return path


def _make_blank_daw_case(
    daw_kind: str, tmp_path: Path, *, project_name: str = "MixOne"
) -> tuple[Any, SessionContext, Path, Path]:
    src_wav = _write_test_wav(tmp_path / "src_stems" / "Kick.wav")
    cfg = default_config()
    cfg["gui"] = {
        "groups": [{"name": "Drums", "color": "Red"}],
        "colors": [{"name": "Red", "argb": "#ffe53935"}],
    }
    cfg["_source_dir"] = str(src_wav.parent)
    out_root = tmp_path / "out_projects"
    out_root.mkdir(exist_ok=True)

    tc = TrackContext(
        filename="Kick.wav",
        filepath=str(src_wav),
        audio_data=None,
        samplerate=48000,
        channels=1,
        total_samples=12000,
        bitdepth="24",
        subtype="PCM_24",
        duration_sec=0.25,
        group="Drums",
    )
    session = SessionContext(
        tracks=[tc],
        output_tracks=[tc],
        config=cfg,
        project_name=project_name,
        transfer_manifest=[TransferEntry("e1", "Kick.wav", "Kick", "Drums")],
    )
    proc_map: dict[str, Any] = {
        "protools": lambda: ProToolsDawProcessor(is_blank_project=True),
        "reaper": lambda: ReaperDawProcessor(is_blank_project=True),
        "logic": lambda: LogicDawProcessor(is_blank_project=True),
        "studiopro": lambda: StudioProDawProcessor(is_blank_project=True),
        "cubase": lambda: CubaseDawProcessor(is_blank_project=True),
        "ardour": lambda: ArdourDawProcessor(is_blank_project=True),
    }
    proc = proc_map[daw_kind]()
    cfg[f"{daw_kind}_project_dir"] = str(out_root)
    if daw_kind == "protools":
        cfg["protools_stage_bus_faders"] = False
    proc.configure(cfg)
    proc.fetch(session, ignore_cache=True)
    fid = session.daw_state[proc.id]["folders"][0]["id"]
    session.daw_state[proc.id]["assignments"] = {"e1": fid}
    output_path = Path(proc.output_path_in_dir(str(out_root), session))
    proj_root = Path(proc.project_root_for_output_path(str(output_path)))
    return proc, session, output_path, proj_root


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        os.symlink(target_dir, link_path, target_is_directory=True)


def test_project_io_atomic_commit_rollback_locked_file_and_type_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "Song"
    dest.mkdir()
    (dest / "orig.txt").write_text("KEEP_ME", encoding="utf-8")

    # 1. Batch / non-overwrite refusal leaves original intact
    staged1 = tmp_path / ".stage1"
    staged1.mkdir()
    (staged1 / "new.txt").write_text("NEW", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        commit_project_dir_atomic(staged1, dest, replace_existing=False, daw_label="TestDAW")
    assert (dest / "orig.txt").read_text(encoding="utf-8") == "KEEP_ME"

    # 2. Simulated Windows locked-file PermissionError preserves original with actionable text
    real_replace = os.replace

    def _deny_first(src: Any, dst: Any) -> None:
        raise PermissionError("WinError 5: locked")

    monkeypatch.setattr(os, "replace", _deny_first)
    with pytest.raises(PermissionError, match="open in another application"):
        commit_project_dir_atomic(staged1, dest, replace_existing=True, daw_label="TestDAW")
    monkeypatch.setattr(os, "replace", real_replace)
    assert (dest / "orig.txt").read_text(encoding="utf-8") == "KEEP_ME"

    # 3. Simulated failure on second os.replace rolls back backup cleanly
    calls = {"n": 0}

    def _fail_second(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second)
    with pytest.raises(OSError, match="disk full"):
        commit_project_dir_atomic(staged1, dest, replace_existing=True, daw_label="TestDAW")
    monkeypatch.setattr(os, "replace", real_replace)
    assert (dest / "orig.txt").read_text(encoding="utf-8") == "KEEP_ME"

    # 4. Successful atomic replace removes stale files and leaves no backup leftovers
    commit_project_dir_atomic(staged1, dest, replace_existing=True, daw_label="TestDAW")
    assert not (dest / "orig.txt").exists()
    assert (dest / "new.txt").read_text(encoding="utf-8") == "NEW"
    assert not list(tmp_path.glob(".Song.sp_old_*"))

    # 5. Regular file at folder destination is refused
    reg = tmp_path / "plain_file"
    reg.write_text("DATA", encoding="utf-8")
    staged2 = tmp_path / ".stage2"
    staged2.mkdir()
    with pytest.raises(FileExistsError, match="non-directory"):
        commit_project_dir_atomic(staged2, reg, replace_existing=True, daw_label="TestDAW")
    assert reg.read_text(encoding="utf-8") == "DATA"


@pytest.mark.parametrize("daw_kind", ["protools", "reaper", "logic", "studiopro", "cubase", "ardour"])
def test_all_folder_daws_atomic_overwrite_cleans_stale_files_and_refuses_batch(
    daw_kind: str, tmp_path: Path
) -> None:
    proc, session, output_path, proj_root = _make_blank_daw_case(daw_kind, tmp_path)

    # First clean creation succeeds
    res1 = proc.transfer(session, str(output_path))
    assert res1 and all(r.success for r in res1), [r.error for r in res1 if not r.success]
    assert output_path.exists() and proj_root.is_dir()

    # Drop stale files inside the created project folder/bundle
    stale_note = proj_root / "stale_leftover.txt"
    stale_note.write_text("OLD_RUN_LEFTOVER", encoding="utf-8")

    # Interactive overwrite replaces the entire folder atomically and wipes stale files
    res2 = proc.transfer(session, str(output_path))
    assert res2 and all(r.success for r in res2), [r.error for r in res2 if not r.success]
    assert output_path.exists()
    assert not stale_note.exists(), f"{daw_kind} left stale file behind on overwrite"
    assert not list(proj_root.parent.glob(f".{proj_root.name}.sp_*"))

    # Pro Tools PTX must embed final session directory path (never temporary staging dir)
    if daw_kind == "protools":
        create_res = next(r for r in res2 if r.command.command_type == "create_session")
        assert Path(create_res.command.params["path"]) == output_path
        parsed = PtxSession.open(output_path)
        assert parsed.audio_files
        assert all(".sp_stage_" not in (af.path or "") for af in parsed.audio_files)

    # Batch Mode refuses overwrite upfront and keeps existing folder intact
    sentinel = proj_root / "batch_sentinel.txt"
    sentinel.write_text("KEEP_IN_BATCH", encoding="utf-8")
    session.config["_batch_transfer"] = True
    res3 = proc.transfer(session, str(output_path))
    assert res3 and not any(r.success for r in res3)
    assert any("already exists" in (r.error or "").lower() for r in res3)
    assert sentinel.read_text(encoding="utf-8") == "KEEP_IN_BATCH"


def test_dawproject_upfront_batch_refusal_and_atomic_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_wav = _write_test_wav(tmp_path / "src" / "Kick.wav")
    cfg = default_config()
    cfg["_source_dir"] = str(src_wav.parent)
    tc = TrackContext("Kick.wav", str(src_wav), None, 48000, 1, 12000, "24", "PCM_24", 0.25, group="Drums")
    session = SessionContext(
        tracks=[tc], output_tracks=[tc], config=cfg, project_name="DpMix",
        transfer_manifest=[TransferEntry("e1", "Kick.wav", "Kick", "Drums")],
    )
    proc = DawProjectDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(session, ignore_cache=True)
    fid = session.daw_state[proc.id]["folders"][0]["id"]
    session.daw_state[proc.id]["assignments"] = {"e1": fid}

    dest = tmp_path / "out" / "DpMix.dawproject"
    res1 = proc.transfer(session, str(dest))
    assert res1 and all(r.success for r in res1), [r.error for r in res1 if not r.success]
    assert dest.is_file() and zipfile.is_zipfile(dest)

    # Interactive overwrite replaces atomically
    res2 = proc.transfer(session, str(dest))
    assert res2 and all(r.success for r in res2)

    # Batch Mode refuses upfront BEFORE entering _add_tracks (zero wasted compute)
    def _must_not_run(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("DAWproject batch collision must fail upfront before _add_tracks")

    monkeypatch.setattr(proc, "_add_tracks", _must_not_run)
    session.config["_batch_transfer"] = True
    res3 = proc.transfer(session, str(dest))
    assert res3 and not res3[0].success and "already exists" in (res3[0].error or "").lower()

    # Directory at target file path is refused cleanly
    dir_target = tmp_path / "dir_target.dawproject"
    dir_target.mkdir()
    session.config["_batch_transfer"] = False
    res4 = proc.transfer(session, str(dir_target))
    assert res4 and not res4[0].success and "directory" in (res4[0].error or "").lower()


@pytest.mark.parametrize("daw_kind", ["protools", "reaper", "logic", "studiopro", "cubase", "ardour"])
def test_all_folder_daws_block_source_audio_containment(daw_kind: str, tmp_path: Path) -> None:
    proc, session, _out, _root = _make_blank_daw_case(daw_kind, tmp_path, project_name="src_stems")
    src_dir = tmp_path / "src_stems"
    assert (src_dir / "Kick.wav").is_file()

    # Targeting the exact source audio folder (or its parent) must be blocked before touching files
    if daw_kind == "logic":
        bad_dest = str(src_dir)
    else:
        bad_dest = proc.output_path_in_dir(str(tmp_path), session)
    err = proc.validate_output_destination(session, bad_dest, replace_existing=True)
    assert err is not None and "source audio" in err.lower()

    res = proc.transfer(session, bad_dest)
    assert res and not any(r.success for r in res)
    assert (src_dir / "Kick.wav").is_file()


def test_gui_and_batch_manager_enforce_strict_empty_dir_and_safety_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from sessionprepgui.batch.manager import BatchManager
    from sessionprepgui.batch.panel import BatchItem
    from tests.unit.test_unified_daw_save import _cleanup, _make_controller

    _app = QApplication.instance() or QApplication([])
    cb_dir = tmp_path / "cb_root"
    (cb_dir / "EmptySong").mkdir(parents=True)  # pre-existing EMPTY project folder

    ctrl, state, _shell = _make_controller(tmp_path, cubase_dir=str(cb_dir), batch_mode=False)
    try:
        cb = next(p for p in state.daw_processors if isinstance(p, CubaseDawProcessor))
        snap = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="EmptySong")

        questions: list[tuple[str, str]] = []
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda _p, title, body, *_a: (questions.append((title, body)) or QMessageBox.StandardButton.No),
        )
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, body: warnings.append((title, body)))

        # Option 2a: empty existing dir prompts in interactive mode and blocks in Batch enqueue
        assert ctrl.resolve_output_path(cb, snap, batch_mode=False) is None
        assert len(questions) == 1 and questions[0][0] == "Overwrite Existing Project?"
        assert "replace the entire folder" in questions[0][1]
        assert ctrl.resolve_output_path(cb, snap, batch_mode=True) is None
        assert len(warnings) == 1 and warnings[0][0] == "Project Already Exists"

        # Source-audio containment is blocked in GUI pre-flight WITHOUT offering overwrite
        questions.clear()
        warnings.clear()
        src_parent = str(Path(state.source_dir).parent)
        cb.configure({"cubase_project_dir": src_parent})
        snap_src = SessionContext(
            tracks=[], config={"_source_dir": state.source_dir}, project_name=Path(state.source_dir).name
        )
        assert ctrl.resolve_output_path(cb, snap_src, batch_mode=False) is None
        assert questions == []
        assert len(warnings) == 1 and warnings[0][0] == "Invalid Project Destination"

        # BatchManager._process_next also catches pre-existing empty project_root before DawCheckWorker
        cb.configure({"cubase_project_dir": str(cb_dir)})
        mgr = BatchManager(None)
        monkeypatch.setattr(mgr, "_get_daw_processor", lambda _pid, _cfg: cb)
        monkeypatch.setattr(mgr, "_rehydrate_session", lambda _st: snap)
        finished: list[tuple[str, str, str]] = []
        mgr.item_finished.connect(lambda iid, status, txt: finished.append((iid, status, txt)))
        item = BatchItem(
            id="job1",
            project_name="EmptySong",
            daw_processor_id=cb.id,
            daw_processor_name=cb.name,
            output_path=str(cb_dir / "EmptySong" / "EmptySong.cpr"),
            session_state={"source_dir": state.source_dir},
        )
        mgr.start_single(item)
        assert any(status == "Failed" and "already exists" in txt.lower() for _i, status, txt in finished)

        # Legacy .spbatch item with empty output_path still fails via default_output_path() check
        finished.clear()
        legacy_item = BatchItem(
            id="job_legacy",
            project_name="EmptySong",
            daw_processor_id=cb.id,
            daw_processor_name=cb.name,
            output_path="",
            session_state={"source_dir": state.source_dir},
        )
        mgr.start_single(legacy_item)
        assert any(status == "Failed" and "already exists" in txt.lower() for _i, status, txt in finished)

        # Logic Pro interactive overwrite dialog uses explicit .logicx bundle warning copy
        lp_dir = tmp_path / "lp_root"
        (lp_dir / "BundleMix.logicx").mkdir(parents=True)
        lp = next(p for p in state.daw_processors if isinstance(p, LogicDawProcessor))
        lp.configure({"logic_project_dir": str(lp_dir)})
        questions.clear()
        snap_lp = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="BundleMix")
        assert ctrl.resolve_output_path(lp, snap_lp, batch_mode=False) is None
        assert len(questions) == 1 and "replace the entire .logicx bundle" in questions[0][1]
    finally:
        _cleanup(ctrl)


def test_project_io_and_daws_handle_live_and_broken_links_safely(tmp_path: Path) -> None:
    # 1. Broken directory junction / symlink: refused on replace_existing=False, replaced cleanly on True
    doomed_target = tmp_path / "removed_target"
    doomed_target.mkdir()
    broken_link = tmp_path / "BrokenSong"
    _create_dir_link(broken_link, doomed_target)
    doomed_target.rmdir()
    assert path_lexists(broken_link)

    err_batch = validate_project_destination(DestinationCheckSpec(
        output_path=broken_link / "BrokenSong.cpr",
        project_root=broken_link,
        output_kind="folder",
        daw_label="Cubase",
        replace_existing=False,
    ))
    assert err_batch is not None and "already exists" in err_batch.lower()

    st_a = tmp_path / ".stage_a"
    st_a.mkdir()
    (st_a / "ok.txt").write_text("FRESH", encoding="utf-8")
    with pytest.raises(FileExistsError):
        commit_project_dir_atomic(st_a, broken_link, replace_existing=False, daw_label="Cubase")
    commit_project_dir_atomic(st_a, broken_link, replace_existing=True, daw_label="Cubase")
    assert (broken_link / "ok.txt").read_text(encoding="utf-8") == "FRESH"

    # 2. Live junction / symlink: replacing preserves external target; Pro Tools PTX embeds final dest path
    ext_target = tmp_path / "WRONG_OLD_TARGET"
    ext_target.mkdir()
    (ext_target / "keep.txt").write_text("DO_NOT_DELETE", encoding="utf-8")

    proc, session, output_path, proj_root = _make_blank_daw_case("protools", tmp_path, project_name="LinkSong")
    _create_dir_link(proj_root, ext_target)
    res_pt = proc.transfer(session, str(output_path))
    assert res_pt and all(r.success for r in res_pt), [r.error for r in res_pt if not r.success]
    assert (ext_target / "keep.txt").read_text(encoding="utf-8") == "DO_NOT_DELETE"
    parsed = PtxSession.open(output_path)
    assert parsed.audio_files
    assert all("WRONG_OLD_TARGET" not in (af.path or "") for af in parsed.audio_files)
    assert all("LinkSong" in (af.path or "") for af in parsed.audio_files)

    # 3. DAWproject file target rejects directory junction upfront
    dp_junc = tmp_path / "Junc.dawproject"
    _create_dir_link(dp_junc, ext_target)
    dp_err = validate_project_destination(DestinationCheckSpec(
        output_path=dp_junc, project_root=dp_junc, output_kind="file", daw_label="DAWproject",
    ))
    assert dp_err is not None and "directory" in dp_err.lower()
    cleanup_dir_safe(dp_junc)
    assert (ext_target / "keep.txt").read_text(encoding="utf-8") == "DO_NOT_DELETE"


def test_protools_ptsl_hybrid_and_session_name_and_template_containment_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_wav = _write_test_wav(tmp_path / "src_audio" / "Kick.wav")
    out_dir = tmp_path / "pt_out"
    (out_dir / "ExistingMix").mkdir(parents=True)

    cfg = default_config()
    cfg["protools_transfer_backend"] = "ptsl_hybrid"
    cfg["protools_project_dir"] = str(out_dir)
    tc = TrackContext("Kick.wav", str(src_wav), None, 48000, 1, 12000, "24", "PCM_24", 0.25, group="Drums")
    sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config=cfg, project_name="ExistingMix",
        transfer_manifest=[TransferEntry("e1", "Kick.wav", "Kick", "Drums")],
    )
    pt = ProToolsDawProcessor(instance_index=0, instance_group="g", instance_name="tpl")
    pt.configure(cfg)
    sess.daw_state[pt.id] = {
        "folders": [{"id": "f1", "name": "DRUMS"}],
        "assignments": {"e1": "f1"},
    }
    assert pt.supports_overwrite is False
    assert pt.project_root_for_output_path("Song.ptx") == "Song.ptx"

    # Invalid Pro Tools session names rejected upfront in validate_output_destination
    for bad_name in (".", "..", "CON", "Mix."):
        bad_sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name=bad_name)
        err = pt.validate_output_destination(bad_sess, str(out_dir / bad_name / f"{bad_name}.ptx"))
        assert err is not None and "invalid pro tools session name" in err.lower()

    # Live PTSL refuses pre-existing folder and source-audio containment BEFORE opening engine
    monkeypatch.setattr(pt, "_open_engine", lambda: (_ for _ in ()).throw(AssertionError("must not connect")))
    res_exist = pt.transfer(sess, str(out_dir / "ExistingMix" / "ExistingMix.ptx"))
    assert res_exist and not any(r.success for r in res_exist)
    assert any("already exists" in (r.error or "").lower() for r in res_exist)

    src_sess = SessionContext(
        tracks=[tc], output_tracks=[tc], config=cfg, project_name="src_audio",
        transfer_manifest=[TransferEntry("e1", "Kick.wav", "Kick", "Drums")],
        daw_state=sess.daw_state,
    )
    res_src = pt.transfer(src_sess, str(tmp_path / "src_audio" / "src_audio.ptx"))
    assert res_src and not any(r.success for r in res_src)
    assert any("source audio" in (r.error or "").lower() for r in res_src)

    # REAPER template-folder containment and Ardour template-parent containment
    rp_tpl = tmp_path / "rp_tpl_dir" / "Mix.rpp"
    rp_tpl.parent.mkdir()
    rp_tpl.write_text("<REAPER_PROJECT 0.1\n>", encoding="utf-8")
    rp = ReaperDawProcessor(instance_id="reaper_0", template_name="Mix", template_path=str(rp_tpl))
    assert rp.validate_output_destination(sess, str(rp_tpl.parent / "Sibling.rpp")) is not None

    ar_tpl = tmp_path / "ar_tpl_dir" / "Mix.ardour"
    ar_tpl.parent.mkdir()
    ar_tpl.write_text("<Session/>", encoding="utf-8")
    ar = ArdourDawProcessor(instance_id="ardour_0", template_name="Mix", template_path=str(ar_tpl))
    assert ar.validate_output_destination(sess, str(ar_tpl.parent / "Sub" / "Sub.ardour")) is not None
