"""Focused unit & GUI tests for unified DAW save / destination path behavior."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any
import zipfile

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from tests.unit.qt_helpers import dispose_window
from tests.unit.test_protools_ptx_integration import _build_clean_template_ptxt
from tests.unit.test_protools_ptx_orchestration import _build_nested_folder_ptx


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _FakeShell:
    def __init__(self, *, batch_mode: bool = False) -> None:
        self.batch_mode = batch_mode
        self.statuses: list[str] = []

    def current_phase(self) -> int:
        return 2

    def register_phase_progress_layout(self, _phase: int, _layout: Any) -> None:
        pass

    def is_batch_mode(self) -> bool:
        return self.batch_mode

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass

    def dialog_parent(self) -> Any:
        return None

    def progress_start(self, _msg: str) -> None:
        pass

    def progress_message(self, _msg: str) -> None:
        pass

    def progress_value(self, _cur: int, _tot: int) -> None:
        pass

    def progress_finish(self, _msg: str) -> None:
        pass

    def progress_fail(self, _msg: str) -> None:
        pass

    def show_status(self, msg: str) -> None:
        self.statuses.append(msg)


def _make_valid_dawproject_template(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "project.xml",
            '<?xml version="1.0" encoding="UTF-8"?><Project version="1.0"><Structure>'
            '<Track id="t_m" name="Master" contentType="audio" loaded="true">'
            '<Channel id="c_m" role="master" audioChannels="2"/></Track>'
            '<Track id="f_drm" name="Drums" contentType="tracks" loaded="true"/>'
            "</Structure></Project>",
        )
    return path


def _make_controller(
    tmp_path: Path,
    *,
    default_project_dir: str = "",
    protools_dir: str = "",
    reaper_dir: str = "",
    dawproject_dir: str = "",
    logic_dir: str = "",
    studiopro_dir: str = "",
    cubase_dir: str = "",
    batch_mode: bool = False,
) -> tuple[SessionAssemblyController, WorkspaceState, _FakeShell]:
    ptxt = tmp_path / "MixTpl.ptxt"
    if not ptxt.exists():
        ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    dp_tpl = _make_valid_dawproject_template(tmp_path / "MixTpl.dawproject")

    cfg = build_defaults()
    cfg["app"]["default_project_dir"] = default_project_dir
    preset = cfg["config_presets"]["Default"]
    preset["daw_processors"]["protools"].update({
        "protools_transfer_backend": "offline_ptx",
        "protools_project_dir": protools_dir,
        "protools_templates": [{"group": "bnz", "name": "MixTpl", "ptxt_path": str(ptxt)}],
    })
    preset["daw_processors"]["dawproject"].update({
        "dawproject_project_dir": dawproject_dir,
        "dawproject_templates": [{"name": "DP", "template_path": str(dp_tpl)}],
    })
    preset["daw_processors"]["reaper"].update({
        "reaper_project_dir": reaper_dir,
        "reaper_enable_blank_project": True,
    })
    preset["daw_processors"]["logic"].update({
        "logic_project_dir": logic_dir,
        "logic_enable_blank_project": True,
    })
    preset["daw_processors"]["studiopro"].update({
        "studiopro_project_dir": studiopro_dir,
        "studiopro_enable_blank_project": True,
    })
    preset["daw_processors"]["cubase"].update({
        "cubase_project_dir": cubase_dir,
        "cubase_enable_blank_project": True,
    })

    src_dir = tmp_path / "source_stems"
    src_dir.mkdir(exist_ok=True)
    shell = _FakeShell(batch_mode=batch_mode)
    state = WorkspaceState(None, config=cfg)
    state.source_dir = str(src_dir)
    ctrl = SessionAssemblyController(
        state,
        shell,
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: False,
        on_is_prepare_running=lambda: False,
    )
    return ctrl, state, shell


def _cleanup(ctrl: SessionAssemblyController) -> None:
    ctrl.dispose()
    dispose_window(ctrl.page)
    QApplication.processEvents()


def test_configured_project_dir_saves_directly_without_dialog_for_all_daws(
    qapp, tmp_path: Path, monkeypatch
):
    pt_dir = tmp_path / "pt_projects"
    rp_dir = tmp_path / "rp_projects"
    dp_dir = tmp_path / "dp_projects"
    for d in (pt_dir, rp_dir, dp_dir):
        d.mkdir()

    ctrl, state, _shell = _make_controller(
        tmp_path, protools_dir=str(pt_dir), reaper_dir=str(rp_dir), dawproject_dir=str(dp_dir),
    )
    try:
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("No folder dialog expected")),
        )
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("No file dialog expected")),
        )
        snap = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="Song One")

        pt = next(p for p in state.daw_processors if isinstance(p, ProToolsDawProcessor))
        rp = next(p for p in state.daw_processors if isinstance(p, ReaperDawProcessor))
        dp = next(p for p in state.daw_processors if isinstance(p, DawProjectDawProcessor))

        assert ctrl.resolve_output_path(pt, snap, batch_mode=False) == str(pt_dir / "Song One" / "Song One.ptx")
        assert ctrl.resolve_output_path(rp, snap, batch_mode=False) == str(rp_dir / "Song One" / "Song One.rpp")
        assert ctrl.resolve_output_path(dp, snap, batch_mode=False) == str(dp_dir / "Song One.dawproject")
        assert dp.default_output_path(snap) == str(dp_dir / "Song One.dawproject")
    finally:
        _cleanup(ctrl)


def test_configured_project_dir_guards_against_silent_overwrites(
    qapp, tmp_path: Path, monkeypatch
):
    pt_dir, rp_dir, dp_dir = tmp_path / "pt", tmp_path / "rp", tmp_path / "dp"
    (pt_dir / "Song One").mkdir(parents=True)
    (rp_dir / "Song One").mkdir(parents=True)
    (rp_dir / "Song One" / "Song One.rpp").write_text("<REAPER_PROJECT\n>", encoding="utf-8")
    dp_dir.mkdir(parents=True)
    (dp_dir / "Song One.dawproject").write_bytes(b"existing")

    ctrl, state, _shell = _make_controller(
        tmp_path, protools_dir=str(pt_dir), reaper_dir=str(rp_dir), dawproject_dir=str(dp_dir),
    )
    try:
        warnings: list[str] = []
        questions: list[tuple[str, str]] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _msg: warnings.append(title))
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda _p, title, body, *_a: (questions.append((title, body)) or QMessageBox.StandardButton.No),
        )

        snap = SessionContext(tracks=[], config={}, project_name="Song One")
        pt = next(p for p in state.daw_processors if isinstance(p, ProToolsDawProcessor))
        rp = next(p for p in state.daw_processors if isinstance(p, ReaperDawProcessor))
        dp = next(p for p in state.daw_processors if isinstance(p, DawProjectDawProcessor))

        # Pro Tools Offline .ptx, REAPER, and DAWproject all prompt uniformly on interactive overwrite
        assert ctrl.resolve_output_path(pt, snap, batch_mode=False) is None
        assert ctrl.resolve_output_path(rp, snap, batch_mode=False) is None
        assert ctrl.resolve_output_path(dp, snap, batch_mode=False) is None
        assert [t for t, _b in questions] == [
            "Overwrite Existing Project?",
            "Overwrite Existing Project?",
            "Overwrite Existing File?",
        ]
        assert "replace the entire folder" in questions[0][1]
        assert "replace the entire folder" in questions[1][1]
        assert warnings == []

        monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
        assert ctrl.resolve_output_path(pt, snap, batch_mode=False) == str(pt_dir / "Song One" / "Song One.ptx")
        assert ctrl.resolve_output_path(rp, snap, batch_mode=False) == str(rp_dir / "Song One" / "Song One.rpp")
        assert ctrl.resolve_output_path(dp, snap, batch_mode=False) == str(dp_dir / "Song One.dawproject")

        # Live PTSL mode explicitly refuses overwrite (supports_overwrite=False)
        pt.configure({"protools_transfer_backend": "ptsl_hybrid", "protools_project_dir": str(pt_dir)})
        assert pt.supports_overwrite is False
        assert ctrl.resolve_output_path(pt, snap, batch_mode=False) is None
        assert warnings == ["Project Already Exists"]
    finally:
        _cleanup(ctrl)


def test_empty_project_dir_prompts_with_matching_dialog_and_global_start_dir(
    qapp, tmp_path: Path, monkeypatch
):
    global_default = tmp_path / "global_mixes"
    chosen_parent = tmp_path / "client_drive"
    global_default.mkdir()
    chosen_parent.mkdir()

    ctrl, state, _shell = _make_controller(
        tmp_path, default_project_dir=str(global_default),
        protools_dir="", reaper_dir="", dawproject_dir="",
    )
    try:
        folder_calls: list[tuple[str, str]] = []
        file_calls: list[tuple[str, str, str]] = []

        def fake_folder(_parent, title, start_dir):
            folder_calls.append((title, start_dir))
            return str(chosen_parent)

        def fake_save(_parent, title, initial_path, filt):
            file_calls.append((title, initial_path, filt))
            return str(chosen_parent / "CustomName.dawproject"), filt

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", fake_folder)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", fake_save)

        snap = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="Client Mix")
        pt = next(p for p in state.daw_processors if isinstance(p, ProToolsDawProcessor))
        rp = next(p for p in state.daw_processors if isinstance(p, ReaperDawProcessor))
        dp = next(p for p in state.daw_processors if isinstance(p, DawProjectDawProcessor))

        assert pt.check_connectivity()[0] is True
        assert ctrl._validate_transfer_target(pt, "Client Mix") is True
        assert ctrl._validate_transfer_target(rp, "Client Mix") is True
        assert ctrl._validate_transfer_target(dp, "Client Mix") is True

        assert ctrl.resolve_output_path(pt, snap, batch_mode=False) == str(
            chosen_parent / "Client Mix" / "Client Mix.ptx"
        )
        assert ctrl.resolve_output_path(rp, snap, batch_mode=False) == str(
            chosen_parent / "Client Mix" / "Client Mix.rpp"
        )
        assert ctrl.resolve_output_path(dp, snap, batch_mode=False) == str(
            chosen_parent / "CustomName.dawproject"
        )

        assert len(folder_calls) == 2
        assert all(start == str(global_default) for _t, start in folder_calls)
        assert "Pro Tools" in folder_calls[0][0] and "Client Mix" in folder_calls[0][0]
        assert "REAPER" in folder_calls[1][0] and "Client Mix" in folder_calls[1][0]
        assert file_calls == [(
            "Save DAWproject",
            str(global_default / "Client Mix.dawproject"),
            "DAWproject (*.dawproject);;All Files (*)",
        )]

        # Cancellation returns None cleanly across all 3 DAWs
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: "")
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: ("", ""))
        assert ctrl.resolve_output_path(pt, snap, batch_mode=False) is None
        assert ctrl.resolve_output_path(rp, snap, batch_mode=False) is None
        assert ctrl.resolve_output_path(dp, snap, batch_mode=False) is None
    finally:
        _cleanup(ctrl)


def test_empty_project_dir_falls_back_to_source_dir_and_nonexistent_dir_still_errors(
    qapp, tmp_path: Path, monkeypatch
):
    missing = tmp_path / "does_not_exist"
    ctrl, state, _shell = _make_controller(
        tmp_path, default_project_dir="", protools_dir="", reaper_dir=str(missing), dawproject_dir="",
    )
    try:
        seen_starts: list[str] = []
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory",
            lambda _p, _t, start: (seen_starts.append(start) or ""),
        )
        snap = SessionContext(tracks=[], config={}, project_name="FallbackMix")
        pt = next(p for p in state.daw_processors if isinstance(p, ProToolsDawProcessor))
        ctrl.resolve_output_path(pt, snap, batch_mode=False)
        assert seen_starts == [state.source_dir]

        criticals: list[str] = []
        monkeypatch.setattr(QMessageBox, "critical", lambda _p, title, _m: criticals.append(title))
        rp = next(p for p in state.daw_processors if isinstance(p, ReaperDawProcessor))
        assert ctrl._validate_transfer_target(rp, "FallbackMix") is False
        assert criticals == ["Project Directory Not Found"]
    finally:
        _cleanup(ctrl)


def test_protools_offline_transfer_uses_explicit_output_path_when_project_dir_empty(tmp_path: Path):
    ptxt = tmp_path / "MixTpl.ptxt"
    ptxt.write_bytes(_build_clean_template_ptxt())
    chosen_parent = tmp_path / "free_placement_parent"
    chosen_parent.mkdir()

    wav = tmp_path / "Kick.wav"
    sf.write(wav, np.zeros((4800, 1), dtype=np.float32), 48000, subtype="PCM_24")

    proc = ProToolsDawProcessor(
        instance_index=0, instance_group="", instance_name="MixTpl", instance_ptxt_path=str(ptxt),
    )
    proc.configure({
        "protools_transfer_backend": "offline_ptx",
        "protools_project_dir": "",
        "protools_stage_bus_faders": False,
    })
    assert proc.check_connectivity()[0] is True

    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    session = SessionContext(
        tracks=[tc],
        output_tracks=[tc],
        config={},
        project_name="FreePlaceMix",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    proc.fetch(session, ignore_cache=True)
    kik_folder = next(f for f in session.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    session.daw_state[proc.id]["assignments"] = {"Kick.wav": kik_folder["id"]}

    # Passing either the .ptx target path (Batch/GUI format) or parent dir works cleanly
    ptx_target = chosen_parent / "FreePlaceMix" / "FreePlaceMix.ptx"
    assert proc._resolve_target_project_dir("Song/Song.ptx") == str(Path.cwd())
    results = proc.transfer(session, str(ptx_target))
    assert results and all(r.success for r in results), [r.error for r in results if not r.success]
    assert ptx_target.is_file()
    assert (chosen_parent / "FreePlaceMix" / "Audio Files").is_dir()


def test_batch_mode_matches_interactive_prompts_for_all_daws_and_blocks_overwrites(
    qapp, tmp_path: Path, monkeypatch
):
    rp_dir = tmp_path / "reaper_root"
    chosen = tmp_path / "batch_chosen"
    rp_dir.mkdir()
    chosen.mkdir()
    ctrl, state, shell = _make_controller(
        tmp_path, protools_dir="", reaper_dir=str(rp_dir), dawproject_dir="", batch_mode=True,
    )
    try:
        pt = next(p for p in state.daw_processors if isinstance(p, ProToolsDawProcessor))
        rp = next(p for p in state.daw_processors if isinstance(p, ReaperDawProcessor))
        dp = next(p for p in state.daw_processors if isinstance(p, DawProjectDawProcessor))

        # All 3 DAWs allow empty project_dir in Batch Mode and prompt once on Enqueue
        assert ctrl._validate_transfer_target(pt, "SongA") is True
        assert ctrl._validate_transfer_target(rp, "SongA") is True
        assert ctrl._validate_transfer_target(dp, "SongA") is True

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(chosen))
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_a: (str(chosen / "SongA.dawproject"), ""),
        )
        snap = SessionContext(
            tracks=[], config={"_source_dir": state.source_dir}, project_name="SongA",
        )
        assert ctrl.resolve_output_path(pt, snap, batch_mode=True) == str(chosen / "SongA" / "SongA.ptx")
        assert ctrl.resolve_output_path(rp, snap, batch_mode=True) == str(rp_dir / "SongA" / "SongA.rpp")
        assert ctrl.resolve_output_path(dp, snap, batch_mode=True) == str(chosen / "SongA.dawproject")

        # Batch Mode refuses overwriting existing REAPER or DAWproject outputs at Enqueue time
        warnings: list[str] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))
        (rp_dir / "SongA").mkdir()
        (rp_dir / "SongA" / "SongA.rpp").write_text("<REAPER_PROJECT\n>", encoding="utf-8")
        (chosen / "SongA.dawproject").write_bytes(b"existing")
        assert ctrl.resolve_output_path(rp, snap, batch_mode=True) is None
        assert ctrl.resolve_output_path(dp, snap, batch_mode=True) is None
        assert warnings == ["Project Already Exists", "Project Already Exists"]

        # Tooltip updates cleanly in both Batch Mode and normal mode
        ctrl.page.project_name_edit.setText("AlbumTrack01")
        state.active_daw_processor = pt
        ctrl.update_lifecycle_buttons()
        assert "Prompts once for parent folder when enqueueing" in ctrl.page.transfer_action.toolTip()

        shell.batch_mode = False
        state.active_daw_processor = rp
        ctrl.update_lifecycle_buttons()
        assert str(rp_dir / "AlbumTrack01" / "AlbumTrack01.rpp") in ctrl.page.transfer_action.toolTip()
    finally:
        _cleanup(ctrl)


def test_dawproject_transfer_refuses_to_overwrite_its_own_template(tmp_path: Path):
    tpl = _make_valid_dawproject_template(tmp_path / "MyTemplate.dawproject")
    proc = DawProjectDawProcessor(instance_index=0, template_name="MyTemplate", template_path=str(tpl))
    proc.configure({"dawproject_project_dir": str(tmp_path)})
    session = SessionContext(
        tracks=[],
        config={},
        project_name="MyTemplate",
        daw_state={proc.id: {"folders": [{"id": "f_drm", "name": "Drums"}], "assignments": {"k": "f_drm"}}},
    )
    results = proc.transfer(session, str(tpl))
    assert len(results) == 1 and not results[0].success
    assert "preserve the DAWproject template" in (results[0].error or "")
    assert proc.output_path_in_dir(str(tmp_path), SessionContext(tracks=[], config={}, project_name="   ")) == str(
        tmp_path / "dawproject.dawproject"
    )


def test_protools_batch_output_path_and_open_project_folder_with_empty_project_dir(
    qapp, tmp_path: Path, monkeypatch
):
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QMainWindow

    from sessionprepgui.batch.controller import BatchQueueController
    from sessionprepgui.batch.panel import BatchItem

    pt_dir = tmp_path / "pt_batch_root"
    pt_dir.mkdir()
    ctrl, state, shell = _make_controller(tmp_path, protools_dir=str(pt_dir), batch_mode=True)
    win = QMainWindow()
    batch_ctrl = BatchQueueController(state, shell, win, on_restore_session=lambda _s: False)
    try:
        pt = next(p for p in state.daw_processors if isinstance(p, ProToolsDawProcessor))
        snap = SessionContext(tracks=[], config={}, project_name="BatchSong")
        out_path = ctrl.resolve_output_path(pt, snap, batch_mode=True)
        expected = pt_dir / "BatchSong" / "BatchSong.ptx"
        assert out_path == str(expected)
        assert not expected.exists()
        assert Path(out_path).parent == pt_dir / "BatchSong"

        # Open Project Folder works for free-placed items even when processor project_dir is empty
        pt.configure({"protools_transfer_backend": "offline_ptx", "protools_project_dir": ""})
        free_parent = tmp_path / "free_batch_dest"
        free_parent.mkdir()
        opened: list[str] = []
        monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: (opened.append(url.toLocalFile()) or True))
        item = BatchItem(
            id="b1", project_name="FreeSong", daw_processor_id=pt.id, daw_processor_name=pt.name,
            output_path=str(free_parent / "FreeSong" / "FreeSong.ptx"), session_state={},
        )
        batch_ctrl.open_project_folder(item)
        assert Path(opened[-1]) == free_parent
        (free_parent / "FreeSong").mkdir()
        batch_ctrl.open_project_folder(item)
        assert Path(opened[-1]) == free_parent / "FreeSong"
    finally:
        dispose_window(win)
        _cleanup(ctrl)


def test_logic_unified_save_and_batch_destination_symmetry(
    qapp, tmp_path: Path, monkeypatch
):
    lp_dir = tmp_path / "logic_projects"
    chosen = tmp_path / "chosen_logic_parent"
    lp_dir.mkdir()
    chosen.mkdir()
    ctrl, state, _shell = _make_controller(tmp_path, logic_dir=str(lp_dir), batch_mode=False)
    try:
        lp = next(p for p in state.daw_processors if isinstance(p, LogicDawProcessor))
        snap = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="Song One")

        # Configured logic_project_dir places <ProjectName>.logicx directly without extra wrapper folder
        assert ctrl.resolve_output_path(lp, snap, batch_mode=False) == str(lp_dir / "Song One.logicx")
        assert lp.default_output_path(snap) == str(lp_dir / "Song One.logicx")

        # Existing .logicx bundle triggers overwrite confirmation in interactive mode and blocks in batch mode
        (lp_dir / "Song One.logicx").mkdir()
        questions: list[str] = []
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda _p, title, *_a: (questions.append(title) or QMessageBox.StandardButton.No),
        )
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))
        assert ctrl.resolve_output_path(lp, snap, batch_mode=False) is None
        assert questions == ["Overwrite Existing Project?"]
        assert ctrl.resolve_output_path(lp, snap, batch_mode=True) is None
        assert warnings == ["Project Already Exists"]

        # Empty logic_project_dir prompts for parent folder and resolves <chosen>/<ProjectName>.logicx
        lp.configure({"logic_project_dir": ""})
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(chosen))
        assert ctrl.resolve_output_path(lp, snap, batch_mode=False) == str(chosen / "Song One.logicx")
        assert ctrl.resolve_output_path(lp, snap, batch_mode=True) == str(chosen / "Song One.logicx")
    finally:
        _cleanup(ctrl)


def test_logic_sibling_project_in_non_empty_parent_does_not_trigger_false_overwrite(
    qapp, tmp_path: Path, monkeypatch
):
    lp_dir = tmp_path / "logic_projects"
    lp_dir.mkdir()
    existing_bundle = lp_dir / "Song One.logicx"
    (existing_bundle / "Alternatives").mkdir(parents=True)
    # No trailing slash produces mixed '/' and '\' separators on Windows (exact reported shape)
    mixed_dir = lp_dir.as_posix()
    trailing_dir = lp_dir.as_posix() + "/"

    ctrl, state, _shell = _make_controller(tmp_path, logic_dir=mixed_dir, batch_mode=False)
    try:
        lp = next(p for p in state.daw_processors if isinstance(p, LogicDawProcessor))
        questions: list[str] = []
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda _p, title, *_a: (questions.append(title) or QMessageBox.StandardButton.No),
        )
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))

        snap_two = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="Song Two")
        for cfg_dir in (mixed_dir, trailing_dir):
            lp.configure({"logic_project_dir": cfg_dir})
            expected = os.path.join(cfg_dir, "Song Two.logicx")
            assert ctrl.resolve_output_path(lp, snap_two, batch_mode=False) == expected
            assert ctrl.resolve_output_path(lp, snap_two, batch_mode=True) == expected
        assert questions == [] and warnings == []

        # Prompting for a non-empty parent folder (empty logic_project_dir) also skips false overwrite
        lp.configure({"logic_project_dir": ""})
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(lp_dir))
        assert ctrl.resolve_output_path(lp, snap_two, batch_mode=False) == str(lp_dir / "Song Two.logicx")
        assert ctrl.resolve_output_path(lp, snap_two, batch_mode=True) == str(lp_dir / "Song Two.logicx")
        assert questions == [] and warnings == []

        # Regular file colliding with <ProjectName>.logicx refuses cleanly in interactive and batch modes
        lp.configure({"logic_project_dir": str(lp_dir)})
        file_collision = lp_dir / "File Collision.logicx"
        file_collision.write_bytes(b"not a bundle")
        snap_file = SessionContext(tracks=[], config={}, project_name="File Collision")
        assert ctrl.resolve_output_path(lp, snap_file, batch_mode=False) is None
        assert ctrl.resolve_output_path(lp, snap_file, batch_mode=True) is None
        assert warnings == ["Project Already Exists", "Project Already Exists"]
        assert questions == []

        # Symlink at <ProjectName>.logicx (even pointing to a file) goes through overwrite/batch guard
        warnings.clear()
        real_islink = os.path.islink
        monkeypatch.setattr(
            os.path, "islink", lambda p: Path(p) == file_collision or real_islink(p)
        )
        assert ctrl.resolve_output_path(lp, snap_file, batch_mode=False) is None
        assert questions == ["Overwrite Existing Project?"]
        assert ctrl.resolve_output_path(lp, snap_file, batch_mode=True) is None
        assert warnings == ["Project Already Exists"]
        monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
        assert ctrl.resolve_output_path(lp, snap_file, batch_mode=False) == str(file_collision)
    finally:
        _cleanup(ctrl)


def test_folder_collision_handles_unc_share_roots_and_nested_folder_daws(
    qapp, tmp_path: Path, monkeypatch
):
    # 1. Windows UNC share roots (no trailing slash, forward-slash, extended-length) must detect direct bundles
    questions: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda _p, title, *_a: (questions.append(title) or QMessageBox.StandardButton.No),
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))

    def _fail_scandir(_p):
        raise AssertionError("scandir must not scan shared UNC parent root for a direct bundle target")

    seen_lexists: list[str] = []

    def _record_lexists(p: str) -> bool:
        seen_lexists.append(p)
        return False

    monkeypatch.setattr(os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(os.path, "isdir", lambda _p: True)
    monkeypatch.setattr(os.path, "lexists", _record_lexists)
    monkeypatch.setattr(os, "scandir", _fail_scandir)
    bundle_cases: list[tuple[str, str]] = [
        ("//server/share", "//server/share/Song Two.logicx"),
        ("  //server/share  ", "//server/share/Song Two.logicx"),
        ("/real/link/../projects", "/real/link/../projects/Song Two.logicx"),
    ]
    if sys.platform == "win32":
        bundle_cases.extend([
            (r"\\server\share", r"\\server\share\Song Two.logicx"),
            (r"\\?\UNC\server\share", r"\\?\UNC\server\share\Song Two.logicx"),
        ])
    for parent_candidate, target_candidate in bundle_cases:
        assert SessionAssemblyController._confirm_folder_collision(
            None, target_candidate, parent_dir=parent_candidate, allow_overwrite=True
        ) is True
        assert SessionAssemblyController._confirm_folder_collision(
            None, target_candidate, parent_dir=parent_candidate, allow_overwrite=False
        ) is True
    assert questions == [] and warnings == []
    # Path must preserve '<symlink>/..' rather than lexically collapsing it via os.path.normpath
    assert any(".." in p and "link" in p for p in seen_lexists)

    # 2. Nested-folder DAW (Cubase) still flags a non-empty <parent>/<ProjectName>/ without a .cpr file
    monkeypatch.undo()
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda _p, title, *_a: (questions.append(title) or QMessageBox.StandardButton.No),
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))
    cb_dir = tmp_path / "cubase_projects"
    (cb_dir / "Song One" / "Audio").mkdir(parents=True)
    ctrl, state, _shell = _make_controller(tmp_path, cubase_dir=str(cb_dir), batch_mode=False)
    try:
        cb = next(p for p in state.daw_processors if isinstance(p, CubaseDawProcessor))
        snap_one = SessionContext(tracks=[], config={}, project_name="Song One")
        snap_two = SessionContext(tracks=[], config={}, project_name="Song Two")
        assert ctrl.resolve_output_path(cb, snap_one, batch_mode=False) is None
        assert questions == ["Overwrite Existing Project?"]
        assert ctrl.resolve_output_path(cb, snap_one, batch_mode=True) is None
        assert warnings == ["Project Already Exists"]
        # Sibling project name in the same non-empty parent proceeds cleanly
        assert ctrl.resolve_output_path(cb, snap_two, batch_mode=False) == str(cb_dir / "Song Two" / "Song Two.cpr")
        assert ctrl.resolve_output_path(cb, snap_two, batch_mode=True) == str(cb_dir / "Song Two" / "Song Two.cpr")
    finally:
        _cleanup(ctrl)


def test_studiopro_unified_save_and_batch_destination_symmetry(
    qapp, tmp_path: Path, monkeypatch
):
    sp_dir = tmp_path / "studiopro_songs"
    chosen = tmp_path / "chosen_sp_parent"
    sp_dir.mkdir()
    chosen.mkdir()
    ctrl, state, _shell = _make_controller(tmp_path, studiopro_dir=str(sp_dir), batch_mode=False)
    try:
        sp = next(p for p in state.daw_processors if isinstance(p, StudioProDawProcessor))
        snap = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="Song One")

        assert ctrl.resolve_output_path(sp, snap, batch_mode=False) == str(sp_dir / "Song One" / "Song One.song")
        assert sp.default_output_path(snap) == str(sp_dir / "Song One" / "Song One.song")

        (sp_dir / "Song One").mkdir(parents=True)
        (sp_dir / "Song One" / "Song One.song").write_bytes(b"existing")
        questions: list[str] = []
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda _p, title, *_a: (questions.append(title) or QMessageBox.StandardButton.No),
        )
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))
        assert ctrl.resolve_output_path(sp, snap, batch_mode=False) is None
        assert questions == ["Overwrite Existing Project?"]
        assert ctrl.resolve_output_path(sp, snap, batch_mode=True) is None
        assert warnings == ["Project Already Exists"]

        sp.configure({"studiopro_project_dir": ""})
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(chosen))
        assert ctrl.resolve_output_path(sp, snap, batch_mode=False) == str(chosen / "Song One" / "Song One.song")
        assert ctrl.resolve_output_path(sp, snap, batch_mode=True) == str(chosen / "Song One" / "Song One.song")
    finally:
        _cleanup(ctrl)


def test_cubase_unified_save_and_batch_destination_symmetry(
    qapp, tmp_path: Path, monkeypatch
):
    cb_dir = tmp_path / "cubase_projects"
    chosen = tmp_path / "chosen_cb_parent"
    cb_dir.mkdir()
    chosen.mkdir()
    ctrl, state, _shell = _make_controller(tmp_path, cubase_dir=str(cb_dir), batch_mode=False)
    try:
        cb = next(p for p in state.daw_processors if isinstance(p, CubaseDawProcessor))
        snap = SessionContext(tracks=[], config={"_source_dir": state.source_dir}, project_name="Song One")

        assert ctrl.resolve_output_path(cb, snap, batch_mode=False) == str(cb_dir / "Song One" / "Song One.cpr")
        assert cb.default_output_path(snap) == str(cb_dir / "Song One" / "Song One.cpr")

        (cb_dir / "Song One").mkdir(parents=True)
        (cb_dir / "Song One" / "Song One.cpr").write_bytes(b"existing")
        questions: list[str] = []
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda _p, title, *_a: (questions.append(title) or QMessageBox.StandardButton.No),
        )
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _m: warnings.append(title))
        assert ctrl.resolve_output_path(cb, snap, batch_mode=False) is None
        assert questions == ["Overwrite Existing Project?"]
        assert ctrl.resolve_output_path(cb, snap, batch_mode=True) is None
        assert warnings == ["Project Already Exists"]

        cb.configure({"cubase_project_dir": ""})
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(chosen))
        assert ctrl.resolve_output_path(cb, snap, batch_mode=False) == str(chosen / "Song One" / "Song One.cpr")
        assert ctrl.resolve_output_path(cb, snap, batch_mode=True) == str(chosen / "Song One" / "Song One.cpr")
    finally:
        _cleanup(ctrl)
