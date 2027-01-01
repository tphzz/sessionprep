"""Focused GUI unit tests for Export Unaltered Sum, Preferences card, and companion export."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionpreplib.raw_sum import (
    RawSumFileContribution,
    RawSumOptions,
    RawSumTrackSource,
    ResolvedPanLaw,
)
from sessionpreplib.topology import passthrough_routes
from sessionprepgui.analysis.worker import SessionAssemblyWorker
from sessionprepgui.export_sum_controller import (
    CompanionSumConfig,
    build_companion_sum_config,
)
from sessionprepgui.export_sum_dialog import ExportSumDialogContext, ExportUnalteredSumDialog
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionprepgui.prefs.page_general import GeneralPage
from sessionprepgui.progress import ProgressCoordinator
from sessionprepgui.settings import _merge_structured, build_defaults
from sessionprepgui.widgets import ProgressPanel


def _qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 5.0) -> None:
    app = _qt_app()
    deadline = time.monotonic() + timeout_s
    while not predicate():
        app.processEvents()
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for Qt condition")
        time.sleep(0.01)
    app.processEvents()


def _write_wav(path: Path, data: np.ndarray, sr: int = 48_000, subtype: str = "FLOAT") -> str:
    sf.write(str(path), data, sr, subtype=subtype)
    return str(path)


def _make_track(path: str, channels: int, sr: int = 48_000, frames: int = 4096) -> TrackContext:
    return TrackContext(
        filename=Path(path).name,
        filepath=path,
        audio_data=None,
        samplerate=sr,
        channels=channels,
        bitdepth="32-bit Float",
        subtype="FLOAT",
        duration_sec=frames / float(sr),
        total_samples=frames,
        status="OK",
    )


def _make_source(path: str, name: str, channels: int) -> RawSumTrackSource:
    return RawSumTrackSource(name, channels, (RawSumFileContribution(path, tuple(passthrough_routes(channels))),))


def test_export_dialog_auto_pan_law_scope_and_banners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _qt_app()
    p_m = _write_wav(tmp_path / "vox.wav", np.full(2048, 0.25, dtype=np.float32))
    p_s = _write_wav(tmp_path / "pad.wav", np.full((2048, 2), 0.15, dtype=np.float32))
    p_44 = _write_wav(tmp_path / "old44.wav", np.full((2048, 2), 0.1, dtype=np.float32), sr=44_100)
    src_m = _make_source(p_m, "vox.wav", 1)
    src_s = _make_source(p_s, "pad.wav", 2)
    src_44 = _make_source(p_44, "old44.wav", 2)

    out_wav = tmp_path / "MyMix_Unaltered_Sum.wav"
    ctx = ExportSumDialogContext(
        default_output_path=str(out_wav),
        all_sources=(src_m, src_s, src_44),
        assigned_sources=(src_m, src_s),
        default_assigned_only=True,
        active_daw_pan_law=ResolvedPanLaw(-3.0, True, "Logic Pro", "StudioMix"),
        initial_format="float32",
        initial_pan_law_mode="match_daw",
    )
    dlg = ExportUnalteredSumDialog(ctx)
    try:
        assert dlg._scope_combo is not None
        assert dlg._scope_combo.currentData() is True
        assert dlg._pan_combo.currentData() == "match_daw"
        assert "0.0 dB center unity" in dlg._pan_caption.text()
        assert dlg._blocking_banner.isHidden()
        assert dlg._warning_banner.isHidden()
        assert dlg._export_btn.isEnabled()

        # Selecting 24-bit PCM reveals amber warning without blocking Export
        dlg._format_combo.setCurrentIndex(dlg._format_combo.findData("pcm24"))
        assert dlg._blocking_banner.isHidden()
        assert not dlg._warning_banner.isHidden()
        assert dlg._export_btn.isEnabled()

        # Switching to All session tracks exposes the 44.1 kHz mismatch and disables Export
        dlg._scope_combo.setCurrentIndex(dlg._scope_combo.findData(False))
        assert not dlg._blocking_banner.isHidden()
        assert "sample rates" in dlg._blocking_title.text().lower()
        assert dlg._warning_banner.isHidden()
        assert not dlg._export_btn.isEnabled()

        # Switching back to valid assigned tracks + colliding path blocks Export
        dlg._scope_combo.setCurrentIndex(dlg._scope_combo.findData(True))
        assert dlg._export_btn.isEnabled()
        dlg._path_edit.setText(p_m)
        assert not dlg._blocking_banner.isHidden()
        assert not dlg._export_btn.isEnabled()

        # Overwrite prompt guards an existing file path not confirmed via Browse
        out_wav.write_bytes(b"OLD")
        dlg._path_edit.setText(str(out_wav))
        prompts: list[str] = []
        def _ask_no(*_a: Any, **_kw: Any) -> QMessageBox.StandardButton:
            prompts.append("asked")
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", _ask_no)
        dlg._on_accept()
        assert prompts == ["asked"]
        assert dlg.result_config() is None

        monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: QMessageBox.StandardButton.Yes)
        dlg._on_accept()
        res = dlg.result_config()
        assert res is not None
        assert res.options.pan_law_db == -3.0
        assert res.options.pan_law_compensated is True
        assert res.options.output_format == "pcm24"
    finally:
        dlg.close()
        dlg.deleteLater()


def test_export_dialog_all_stereo_disables_pan_law_and_no_daw_falls_back(tmp_path: Path) -> None:
    _qt_app()
    p_s = _write_wav(tmp_path / "pad.wav", np.full((1024, 2), 0.1, dtype=np.float32))
    src_s = _make_source(p_s, "pad.wav", 2)
    ctx = ExportSumDialogContext(
        default_output_path=str(tmp_path / "out.wav"),
        all_sources=(src_s,),
        assigned_sources=(),
        active_daw_pan_law=None,
        initial_pan_law_mode="match_daw",
    )
    dlg = ExportUnalteredSumDialog(ctx)
    try:
        assert dlg._scope_combo is None
        assert not dlg._pan_combo.isEnabled()
        assert "All tracks are stereo" in dlg._pan_caption.text()
        assert dlg._pan_combo.currentData() == "0.0"
        assert dlg._export_btn.isEnabled()

        # Accepting all-stereo or no-active-DAW dialog preserves saved 'match_daw' preference
        dlg._on_accept()
        res = dlg.result_config()
        assert res is not None
        assert res.selected_pan_law_mode == "match_daw"
        assert res.options.pan_law_db == 0.0
    finally:
        dlg.close()
        dlg.deleteLater()

    # Phase 1/2 mono+stereo with no active DAW preserves 'match_daw' unless user picks an explicit override
    p_m = _write_wav(tmp_path / "vox.wav", np.full(1024, 0.2, dtype=np.float32))
    ctx_no_daw = ExportSumDialogContext(
        default_output_path=str(tmp_path / "out_nodaw.wav"),
        all_sources=(_make_source(p_m, "vox.wav", 1), src_s),
        active_daw_pan_law=None,
        initial_pan_law_mode="match_daw",
    )
    dlg2 = ExportUnalteredSumDialog(ctx_no_daw)
    try:
        assert dlg2._pan_combo.isEnabled()
        assert dlg2._pan_combo.currentData() == "0.0"
        dlg2._on_accept()
        res2 = dlg2.result_config()
        assert res2 is not None
        assert res2.selected_pan_law_mode == "match_daw"
    finally:
        dlg2.close()
        dlg2.deleteLater()


def test_progress_panel_optional_cancel_button_and_tab_migration() -> None:
    _qt_app()
    host = QWidget()
    lay0 = QVBoxLayout(host)
    lay1 = QVBoxLayout()
    lay0.addLayout(lay1)
    try:
        phase = [0]
        coord = ProgressCoordinator(lambda: phase[0], parent=host)
        coord.register_phase_layout(0, lay0)
        coord.register_phase_layout(1, lay1)

        # Standard start() keeps Cancel hidden
        coord.start("Analyzing\u2026")
        p0: ProgressPanel = coord.panel_for_phase(0)
        assert p0._cancel_btn.isHidden()

        # Cancellable start() shows Cancel and migrates across phase tabs
        cancelled: list[bool] = []
        coord.start("Exporting\u2026", on_cancel=lambda: cancelled.append(True))
        assert not p0._cancel_btn.isHidden()

        phase[0] = 1
        coord.on_phase_changed(1)
        p1: ProgressPanel = coord.panel_for_phase(1)
        assert not p1._cancel_btn.isHidden()
        assert p0.isHidden()

        p1._cancel_btn.click()
        assert cancelled == [True]
        assert not p1._cancel_btn.isEnabled()
        assert "Cancelling" in p1._cancel_btn.text()

        # Switching back to phase 0 preserves the disabled "Cancelling..." state
        phase[0] = 0
        coord.on_phase_changed(0)
        assert not p0._cancel_btn.isEnabled()
        assert "Cancelling" in p0._cancel_btn.text()

        coord.clear()
        assert p0._cancel_cb is None and p1._cancel_cb is None
        assert p0._cancel_btn.isHidden() and p1._cancel_btn.isHidden()
    finally:
        host.close()
        host.deleteLater()


def test_preferences_reference_sum_card_gating_and_roundtrip() -> None:
    _qt_app()
    page = GeneralPage()
    try:
        cfg = build_defaults()
        page.load(cfg)

        by_key = dict(page.param_widgets)
        toggle = by_key["export_reference_sum_on_create"]
        fmt_combo = by_key["reference_sum_format"]
        pan_combo = by_key["reference_sum_pan_law"]
        assert isinstance(toggle, QCheckBox)
        assert isinstance(fmt_combo, QComboBox)
        assert isinstance(pan_combo, QComboBox)

        # Default Off: dependent combos disabled while every '?' help button remains enabled
        assert not toggle.isChecked()
        assert not fmt_combo.isEnabled()
        assert not pan_combo.isEnabled()
        for key in ("export_reference_sum_on_create", "reference_sum_format", "reference_sum_pan_law"):
            help_btn = getattr(by_key[key], "_param_help_button", None)
            assert isinstance(help_btn, QPushButton)
            assert help_btn.isEnabled()

        # Enabling toggle enables both dependent rows and commits cleanly
        toggle.setChecked(True)
        assert fmt_combo.isEnabled()
        assert pan_combo.isEnabled()
        fmt_combo.setCurrentIndex(fmt_combo.findData("float64"))
        pan_combo.setCurrentIndex(pan_combo.findData("-3.0"))

        saved: dict[str, Any] = {}
        page.commit(saved)
        assert saved["app"]["export_reference_sum_on_create"] is True
        assert saved["app"]["reference_sum_format"] == "float64"
        assert saved["app"]["reference_sum_pan_law"] == "-3.0"

        # Invalid persisted values sanitize back to safe defaults on config merge
        merged = _merge_structured(
            build_defaults(),
            {"app": {"reference_sum_format": "mp3", "reference_sum_pan_law": "invalid", "export_reference_sum_on_create": 1}},
        )
        assert merged["app"]["export_reference_sum_on_create"] is True
        assert merged["app"]["reference_sum_format"] == "float32"
        assert merged["app"]["reference_sum_pan_law"] == "match_daw"
    finally:
        page.close()
        page.deleteLater()


def test_mainwindow_file_menu_and_async_export_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _qt_app()
    monkeypatch.setattr("sessionprepgui.mainwindow.load_config", lambda: build_defaults())
    win = SessionPrepWindow()
    try:
        assert win._export_sum_action.shortcut().toString() == "Ctrl+Shift+E"
        assert not win._export_sum_action.isEnabled()

        p1 = _write_wav(tmp_path / "kick.wav", np.full(4096, 0.25, dtype=np.float32))
        p2 = _write_wav(tmp_path / "synth.wav", np.full((4096, 2), 0.15, dtype=np.float32))
        t1, t2 = _make_track(p1, 1, frames=4096), _make_track(p2, 2, frames=4096)
        win._state.source_dir = str(tmp_path)
        win._state.session = SessionContext(tracks=[t1, t2], output_tracks=[t1, t2], config={}, project_name="TestSong")
        assert win._export_sum_action.isEnabled()

        out_wav = tmp_path / "exported_sum.wav"
        monkeypatch.setattr("sessionprepgui.export_sum_controller.persist_export_sum_prefs", lambda _u: None)

        def _fake_exec(self_dlg: ExportUnalteredSumDialog) -> int:
            self_dlg._path_edit.setText(str(out_wav))
            self_dlg._on_accept()
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(ExportUnalteredSumDialog, "exec", _fake_exec)
        win._export_sum_ctrl.open_dialog_and_export()

        _wait_until(lambda: not win._export_sum_ctrl.is_running() and out_wav.is_file())
        rendered, sr = sf.read(str(out_wav), dtype="float64", always_2d=True)
        assert sr == 48_000
        np.testing.assert_allclose(rendered, 0.40, atol=1e-6)
        assert "Exported unaltered sum" in win._status_bar.currentMessage()
        assert win._export_sum_action.isEnabled()
    finally:
        win.close()
        win.deleteLater()


def test_session_assembly_worker_companion_export_and_failure_isolation(tmp_path: Path) -> None:
    _qt_app()
    p1 = _write_wav(tmp_path / "kick.wav", np.full(2048, 0.3, dtype=np.float32))
    p2 = _write_wav(tmp_path / "pad.wav", np.full((2048, 2), 0.2, dtype=np.float32))
    p44 = _write_wav(tmp_path / "bad44.wav", np.full((2048, 2), 0.1, dtype=np.float32), sr=44_100)
    t1, t2 = _make_track(p1, 1, frames=2048), _make_track(p2, 2, frames=2048)

    proj_dir = tmp_path / "MyMix"
    proj_dir.mkdir()
    proj_file = proj_dir / "MyMix.rpp"

    class _FakeReaper:
        id = "reaper"
        name = "REAPER"
        output_kind = "folder"
        is_bundle_output = False
        is_blank_project = True

        def project_root_for_output_path(self, out: str) -> str:
            return str(Path(out).parent)

        def transfer(self, _sess: Any, out: str, progress_cb: Any = None, close_when_done: bool = True) -> list[Any]:
            if progress_cb:
                progress_cb(1, 2, "Writing project\u2026")
                progress_cb(2, 2, "Done")
            Path(out).write_text("REAPER_OK", encoding="utf-8")
            return [SimpleNamespace(success=True, command=SimpleNamespace(command_type="write", target=""), error="")]

    dp = _FakeReaper()
    manifest = [
        TransferEntry(entry_id="kick.wav", output_filename="kick.wav", daw_track_name="Kick"),
        TransferEntry(entry_id="pad.wav", output_filename="pad.wav", daw_track_name="Pad"),
    ]
    sess = SessionContext(
        tracks=[t1, t2],
        output_tracks=[t1, t2],
        config={"reaper_pan_law_db": -3.0},
        project_name="MyMix",
        transfer_manifest=manifest,
        daw_state={"reaper": {"assignments": {"kick.wav": "f1", "pad.wav": "f1"}}},
    )

    assert build_companion_sum_config(dp, sess, str(proj_file), {"export_reference_sum_on_create": False}, sess.config) is None
    assert build_companion_sum_config(dp, sess, "", {"export_reference_sum_on_create": True}, sess.config) is None

    comp = build_companion_sum_config(
        dp,
        sess,
        str(proj_file),
        {"export_reference_sum_on_create": True, "reference_sum_format": "float32", "reference_sum_pan_law": "match_daw"},
        sess.config,
    )
    assert comp is not None
    assert Path(comp.output_path) == proj_dir / "MyMix_Unaltered_Sum.wav"
    assert comp.options.pan_law_db == -3.0

    prog_vals: list[tuple[int, int]] = []
    outcomes: list[tuple[bool, str]] = []
    w = SessionAssemblyWorker(dp, sess, str(proj_file), companion_sum=comp)  # type: ignore[arg-type]
    w.progress_value.connect(lambda c, t: prog_vals.append((c, t)))
    w.result.connect(lambda ok, msg, _r: outcomes.append((ok, msg)))
    w.start()
    _wait_until(lambda: len(outcomes) == 1)
    w.wait()

    assert outcomes[0][0] is True
    assert "unaltered sum" in outcomes[0][1].lower()
    assert (proj_dir / "MyMix_Unaltered_Sum.wav").is_file()
    assert any(c <= 90 and t == 100 for c, t in prog_vals)
    assert prog_vals[-1] == (100, 100)

    # Failure isolation: mixed-rate companion sum fails without failing DAW assembly
    bad_comp = CompanionSumConfig(
        output_path=str(proj_dir / "Broken_Unaltered_Sum.wav"),
        sources=(_make_source(p1, "kick.wav", 1), _make_source(p44, "bad44.wav", 2)),
        options=RawSumOptions(),
    )
    outcomes2: list[tuple[bool, str]] = []
    w2 = SessionAssemblyWorker(dp, sess, str(proj_file), companion_sum=bad_comp)  # type: ignore[arg-type]
    w2.result.connect(lambda ok, msg, _r: outcomes2.append((ok, msg)))
    w2.start()
    _wait_until(lambda: len(outcomes2) == 1)
    w2.wait()

    assert outcomes2[0][0] is True
    assert "reference sum skipped" in outcomes2[0][1].lower()
    assert proj_file.read_text(encoding="utf-8") == "REAPER_OK"
    assert not (proj_dir / "Broken_Unaltered_Sum.wav").exists()


def test_mainwindow_phase1_enablement_and_export_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _qt_app()
    monkeypatch.setattr("sessionprepgui.mainwindow.load_config", lambda: build_defaults())
    win = SessionPrepWindow()
    try:
        p1 = _write_wav(tmp_path / "stem.wav", np.full((65_536, 2), 0.2, dtype=np.float32))
        t1 = _make_track(p1, 2, frames=65_536)
        win._state.topology_dir = str(tmp_path)
        win._state.topo_source_tracks = [t1]
        win._state.topo_topology = SimpleNamespace(entries=[])
        assert win._export_sum_action.isEnabled()

        out_wav = tmp_path / "cancelled.wav"
        monkeypatch.setattr("sessionprepgui.export_sum_controller.persist_export_sum_prefs", lambda _u: None)

        def _fake_export(
            _sources: Any, _output: str, _opts: Any, *, progress_cb: Any = None, cancel_cb: Any = None
        ) -> Any:
            from sessionpreplib.raw_sum import RawSumCancelledError

            for _ in range(100):
                if cancel_cb is not None and cancel_cb():
                    raise RawSumCancelledError("cancelled")
                time.sleep(0.01)
            raise AssertionError("Expected cancellation")

        monkeypatch.setattr("sessionprepgui.export_sum_controller.export_unaltered_sum", _fake_export)

        def _fake_exec(self_dlg: ExportUnalteredSumDialog) -> int:
            self_dlg._path_edit.setText(str(out_wav))
            self_dlg._on_accept()
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(ExportUnalteredSumDialog, "exec", _fake_exec)
        win._state.topo_topology = None
        win._export_sum_ctrl.open_dialog_and_export()
        assert win._export_sum_ctrl.is_running()
        assert not win._export_sum_action.isEnabled()
        assert not win._open_action.isEnabled()
        assert not win._topology_ctrl.page.apply_action.isEnabled()
        assert not win._topology_ctrl.page.reset_action.isEnabled()

        win._export_sum_ctrl.cancel_export()
        _wait_until(lambda: not win._export_sum_ctrl.is_running())
        assert not out_wav.exists()
        assert "cancelled" in win._status_bar.currentMessage().lower()
        assert win._export_sum_action.isEnabled()
        assert win._open_action.isEnabled()
        assert win._topology_ctrl.page.reset_action.isEnabled()

        # Export is blocked while Phase 1 Apply or Phase 1/2 analysis is running
        win._topology_ctrl.apply_worker = object()
        win._update_export_sum_action()
        assert not win._export_sum_action.isEnabled()
        win._topology_ctrl.apply_worker = None

        win._ensure_phase2()
        assert win._analysis_ctrl is not None and win._phase2_page is not None
        win._state.session = SessionContext(tracks=[t1], output_tracks=[t1], config={}, project_name="Loaded")
        win._analysis_ctrl.p1_worker = object()  # type: ignore[assignment]
        win._update_export_sum_action()
        assert not win._export_sum_action.isEnabled()
        win._analysis_ctrl.p1_worker = None

        # Session load busy keeps Prepare disabled even while an earlier session is loaded
        win._on_session_load_busy_changed(True)
        assert not win._phase2_page.prepare_action.isEnabled()
        assert not win._phase2_page.analyze_action.isEnabled()
        win._on_session_load_busy_changed(False)
    finally:
        win.close()
        win.deleteLater()
