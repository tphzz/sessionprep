"""Tests for stat-keyed template audit snapshot caching and async TemplateAuditController."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
import zipfile
from typing import Any

from PySide6.QtWidgets import QApplication
import pytest

from sessionpreplib.daw_processors import cubase_audit, logic_audit, reaper_audit, studiopro_audit
from sessionpreplib.daw_processors.dawproject_signal_flow import audit_dawproject_template
from sessionpreplib.daw_processors.template_audit_cache import (
    clear_template_audit_cache,
    template_audit_requires_async,
)
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionprepgui.daw.page import SessionAssemblyPage
from sessionprepgui.daw.template_audit_controller import TemplateAuditController
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState


@pytest.fixture
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


def _write_minimal_rpp(path: Path, sample_rate: int = 48000) -> Path:
    path.write_text(
        f'<REAPER_PROJECT 0.1 "7.0" 1700000000\n  SAMPLERATE {sample_rate} 0 0\n'
        '  <TRACK {11111111-1111-1111-1111-111111111111}\n'
        '    NAME "Drums"\n'
        '    ISBUS 1 1\n'
        '    TRACKID {11111111-1111-1111-1111-111111111111}\n'
        '  >\n'
        '  <TRACK {22222222-2222-2222-2222-222222222222}\n'
        '    NAME "Kick"\n'
        '    ISBUS 2 -1\n'
        '    TRACKID {22222222-2222-2222-2222-222222222222}\n'
        '  >\n'
        '>\n',
        encoding="utf-8",
    )
    return path


def _write_minimal_dawproject(path: Path, sample_rate: int = 48000) -> Path:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Project version="1.0">'
        '<Application name="Bitwig Studio" version="5.1"/>'
        '<Structure>'
        '<Track id="f1" name="Drums" contentType="tracks">'
        '<Channel id="c1" role="regular" destination="m1"/>'
        '</Track>'
        '<Track id="m1t" name="Master" contentType="audio">'
        '<Channel id="m1" role="master"/>'
        '</Track>'
        '</Structure>'
        f'<Arrangement><Lanes><Clips><Clip><Audio sampleRate="{sample_rate}"/></Clip></Clips></Lanes></Arrangement>'
        '</Project>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("project.xml", xml)
    return path


def test_reaper_and_dawproject_snapshot_cache_hits_and_invalidates_on_file_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_template_audit_cache()
    rpp = _write_minimal_rpp(tmp_path / "mix.rpp", sample_rate=48000)

    rpp_parses = 0
    orig_parse = reaper_audit.parse_rpp

    def counting_parse(text: str) -> Any:
        nonlocal rpp_parses
        rpp_parses += 1
        return orig_parse(text)

    monkeypatch.setattr(reaper_audit, "parse_rpp", counting_parse)

    aud1 = reaper_audit.audit_reaper_template(str(rpp), track_sample_rates=(48000,))
    assert aud1.is_valid and aud1.warnings == () and rpp_parses == 1

    # Different session sample rates must hit snapshot cache without re-parsing and still emit mismatch warning
    aud2 = reaper_audit.audit_reaper_template(str(rpp), track_sample_rates=(44100,))
    assert aud2.is_valid and any("44100 Hz" in w for w in aud2.warnings)
    assert rpp_parses == 1

    # Editing file content/mtime invalidates snapshot cache and re-parses
    _write_minimal_rpp(rpp, sample_rate=96000)
    st = os.stat(rpp)
    os.utime(rpp, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    aud3 = reaper_audit.audit_reaper_template(str(rpp), track_sample_rates=(96000,))
    assert aud3.is_valid and aud3.template_samplerate == 96000 and aud3.warnings == ()
    assert rpp_parses == 2

    # DAWproject snapshot cache hits across session rate changes and invalidates on edit
    dp = _write_minimal_dawproject(tmp_path / "tpl.dawproject", sample_rate=48000)
    dp_aud1 = audit_dawproject_template(dp, track_sample_rates=(48000,))
    assert dp_aud1.is_valid and dp_aud1.sample_rate == 48000
    assert not template_audit_requires_async("dawproject", str(dp), size_threshold_bytes=1)
    dp_aud2 = audit_dawproject_template(dp, track_sample_rates=(44100,))
    assert dp_aud2.is_valid and any("44100 Hz" in w for w in dp_aud2.warnings)


def test_cubase_studiopro_and_logic_blank_seed_snapshot_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_template_audit_cache()

    # Blank Logic Pro bundled seed inspection parses once and caches across calls
    seed = logic_audit.resolve_blank_logic_seed()
    if seed is not None:
        logic_calls = 0
        orig_validate_logic = logic_audit._validate_logic_bundle_data

        def counting_logic(bundle_path: Path, *, is_blank: bool) -> Any:
            nonlocal logic_calls
            logic_calls += 1
            return orig_validate_logic(bundle_path, is_blank=is_blank)

        monkeypatch.setattr(logic_audit, "_validate_logic_bundle_data", counting_logic)
        a1 = logic_audit.audit_logic_template("", is_blank_project=True, track_sample_rates=(48000,))
        a2 = logic_audit.audit_logic_template("", is_blank_project=True, track_sample_rates=(44100, 48000))
        assert a1.is_valid and a2.is_valid and logic_calls == 1

    # Corrupt Studio Pro .song archive fails cleanly in single-read validation without caching failure
    bad_song = tmp_path / "corrupt.song"
    bad_song.write_bytes(b"not a zip archive")
    bad_aud = studiopro_audit.audit_studiopro_template(str(bad_song))
    assert not bad_aud.is_valid and bad_aud.errors

    # Corrupt Cubase .cpr fails cleanly without caching failure
    bad_cpr = tmp_path / "corrupt.cpr"
    bad_cpr.write_bytes(b"RIFF\x00\x00\x00\x00")
    bad_cb = cubase_audit.audit_cubase_template(str(bad_cpr))
    assert not bad_cb.is_valid and bad_cb.errors


def test_template_audit_controller_async_prewarm_and_stale_generation_drop(
    qapp: QApplication, tmp_path: Path
) -> None:
    clear_template_audit_cache()
    rpp = _write_minimal_rpp(tmp_path / "large.rpp", sample_rate=48000)

    release_gate = threading.Event()
    started_gate = threading.Event()

    class _SlowReaperProc:
        id = "reaper_0"
        name = "REAPER (Slow)"
        is_blank_project = False
        fader_ceiling_db = 12.0
        template_path = str(rpp)
        template_identity = ("reaper", str(rpp))

        def audit_template(self, session: SessionContext | None = None, *, config: Any = None) -> Any:
            del config
            if session is None:
                started_gate.set()
                release_gate.wait(timeout=5.0)
            rates = (44100,) if (session is not None and session.transfer_manifest) else ()
            return reaper_audit.audit_reaper_template(str(rpp), track_sample_rates=rates)

    class _StubShell:
        def is_closing_after_daw(self) -> bool:
            return False

        def resume_close_after_daw(self) -> None:
            pass

    state = WorkspaceState(config=build_defaults())
    tc = TrackContext(
        filename="Kick.wav", filepath=str(tmp_path / "Kick.wav"), audio_data=None,
        samplerate=44100, channels=1, total_samples=44100, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0,
    )
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=build_defaults())
    sess.transfer_manifest = [TransferEntry(entry_id="e1", output_filename="Kick.wav", daw_track_name="Kick")]
    state.session = sess
    proc = _SlowReaperProc()
    state.active_daw_processor = proc

    page = SessionAssemblyPage()
    readiness_pings: list[bool | None] = []
    ctrl = TemplateAuditController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        page,
        on_sync_dawproject_summary=lambda: None,
        async_size_threshold_bytes=1,
        start_delay_ms=0,
    )
    ctrl.readiness_changed.connect(lambda: readiness_pings.append(ctrl.ready))
    try:
        # 1. Cold uncached template starts async worker, shows Checking..., sets ready=False
        ctrl.refresh("reaper")
        assert ctrl.ready is False
        assert ctrl.is_checking is True
        assert "Checking template" in page.daw_check_label.text()
        assert started_gate.wait(timeout=3.0)

        # 2. Release worker -> finishes in background and re-evaluates live 44.1 kHz session mismatch on GUI thread
        release_gate.set()
        deadline = time.perf_counter() + 5.0
        while ctrl.has_running_workers() and time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert ctrl.ready is True
        assert "Template audit (1)" in page.daw_check_label.text()
        assert any("44100 Hz" in w for w in ctrl.last_warnings)
        assert True in readiness_pings

        # 3. Subsequent refresh is synchronous cache hit with zero worker spawned
        ctrl.refresh("reaper")
        assert not ctrl.has_running_workers()
        assert ctrl.ready is True

        # 4. Stale generation drop when processor changes while a new async parse is running
        clear_template_audit_cache()
        release_gate.clear()
        started_gate.clear()
        ctrl.refresh("reaper")
        assert started_gate.wait(timeout=3.0)
        state.active_daw_processor = None
        ctrl.reset()
        release_gate.set()
        deadline = time.perf_counter() + 5.0
        while ctrl.has_running_workers() and time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()
        assert ctrl.ready is None
    finally:
        release_gate.set()
        ctrl.dispose()
        page.deleteLater()
        qapp.processEvents()


def test_template_audit_close_during_pending_delay_does_not_hang(
    qapp: QApplication, tmp_path: Path
) -> None:
    clear_template_audit_cache()
    rpp = _write_minimal_rpp(tmp_path / "pending.rpp", sample_rate=48000)

    class _Proc:
        id = "reaper_0"
        name = "REAPER"
        is_blank_project = False
        fader_ceiling_db = 12.0
        template_path = str(rpp)
        template_identity = ("reaper", str(rpp))

        def audit_template(self, session: SessionContext | None = None, *, config: Any = None) -> Any:
            del session, config
            return reaper_audit.audit_reaper_template(str(rpp))

    class _ClosingShell:
        def __init__(self) -> None:
            self.closing = False
            self.resume_calls = 0

        def is_closing_after_daw(self) -> bool:
            return self.closing

        def resume_close_after_daw(self) -> None:
            self.resume_calls += 1

    state = WorkspaceState(config=build_defaults())
    state.session = SessionContext(tracks=[], output_tracks=[], config=build_defaults())
    state.active_daw_processor = _Proc()
    shell = _ClosingShell()
    page = SessionAssemblyPage()
    ctrl = TemplateAuditController(
        state,
        shell,  # type: ignore[arg-type]
        page,
        on_sync_dawproject_summary=lambda: None,
        async_size_threshold_bytes=1,
        start_delay_ms=40,
    )
    try:
        ctrl.refresh("reaper")
        # Pending unstarted timer must NOT report as a running QThread blocking closeEvent
        assert ctrl.is_checking is True
        assert ctrl.has_running_workers() is False

        # Even if close_after_daw is set externally while deferred launch is queued,
        # timer abort must invoke resume_close_after_daw() and never launch the worker.
        shell.closing = True
        deadline = time.perf_counter() + 1.0
        while shell.resume_calls == 0 and time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert shell.resume_calls >= 1
        assert ctrl.has_running_workers() is False
    finally:
        ctrl.dispose()
        page.deleteLater()
        qapp.processEvents()


def test_template_audit_heavy_to_sync_to_heavy_switch_does_not_deadlock(
    qapp: QApplication, tmp_path: Path
) -> None:
    clear_template_audit_cache()
    rpp = _write_minimal_rpp(tmp_path / "heavy.rpp", sample_rate=48000)

    first_started = threading.Event()
    release_first = threading.Event()
    call_num = 0

    class _HeavyProc:
        id = "reaper_0"
        name = "REAPER Heavy"
        is_blank_project = False
        fader_ceiling_db = 12.0
        template_path = str(rpp)
        template_identity = ("reaper", str(rpp))

        def audit_template(self, session: SessionContext | None = None, *, config: Any = None) -> Any:
            nonlocal call_num
            del config
            if session is None:
                call_num += 1
                if call_num == 1:
                    first_started.set()
                    release_first.wait(timeout=5.0)
            return reaper_audit.audit_reaper_template(str(rpp))

    class _SyncBlankProc:
        id = "reaper_blank"
        name = "Blank REAPER"
        is_blank_project = True
        fader_ceiling_db = 12.0
        template_path = ""
        template_identity = ("reaper", "__blank__")

        def audit_template(self, session: SessionContext | None = None, *, config: Any = None) -> Any:
            del session, config
            return reaper_audit.audit_reaper_template("", is_blank_project=True)

    class _StubShell:
        def is_closing_after_daw(self) -> bool:
            return False

        def resume_close_after_daw(self) -> None:
            pass

    state = WorkspaceState(config=build_defaults())
    state.session = SessionContext(tracks=[], output_tracks=[], config=build_defaults())
    heavy = _HeavyProc()
    blank = _SyncBlankProc()
    state.active_daw_processor = heavy
    page = SessionAssemblyPage()
    ctrl = TemplateAuditController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        page,
        on_sync_dawproject_summary=lambda: None,
        async_size_threshold_bytes=1,
        start_delay_ms=0,
    )
    try:
        ctrl.refresh("reaper")
        assert first_started.wait(timeout=3.0)

        # Switch to sync blank target while heavy worker #1 is still blocked
        state.active_daw_processor = blank
        ctrl.refresh("reaper")
        assert ctrl.ready is True

        # Switch back to heavy target while worker #1 is STILL blocked:
        # must launch a fresh worker #2 instead of deadlocking on retired worker #1.
        state.active_daw_processor = heavy
        ctrl.refresh("reaper")
        assert ctrl.ready is False
        assert ctrl.is_checking is True

        release_first.set()
        deadline = time.perf_counter() + 5.0
        while (ctrl.has_running_workers() or ctrl.ready is not True) and time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert ctrl.ready is True
        assert "Checking template" not in page.daw_check_label.text()
    finally:
        release_first.set()
        ctrl.dispose()
        page.deleteLater()
        qapp.processEvents()


def test_template_audit_silent_prewarm_for_blank_logic_and_studiopro_bounded_read_guard(
    qapp: QApplication,
) -> None:
    clear_template_audit_cache()

    # Studio Pro audit must reject unsafe network/UNC paths through songlib.lowlevel.read_file_bounded
    song_obj, unc_errs = studiopro_audit._validate_template_song(Path(r"\\example.invalid\share\mix.song"))
    assert song_obj is None
    assert unc_errs and "unsafe or network path" in unc_errs[0].lower()

    seed = logic_audit.resolve_blank_logic_seed()
    if seed is None:
        return

    from sessionpreplib.daw_processors.logic import LogicDawProcessor

    class _StubShell:
        def is_closing_after_daw(self) -> bool:
            return False

        def resume_close_after_daw(self) -> None:
            pass

    state = WorkspaceState(config=build_defaults())
    state.session = SessionContext(tracks=[], output_tracks=[], config=build_defaults())
    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(state.flat_config())
    state.active_daw_processor = proc
    page = SessionAssemblyPage()
    ctrl = TemplateAuditController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        page,
        on_sync_dawproject_summary=lambda: None,
        start_delay_ms=0,
    )
    try:
        # Silent prewarm on cold Blank Logic Pro schedules background parse without flashing Checking...
        ctrl.refresh("logic", silent_prewarm=True)
        assert ctrl.is_prewarming is True or ctrl.ready is True
        assert ctrl.is_checking is False

        deadline = time.perf_counter() + 5.0
        while (ctrl.has_running_workers() or ctrl.ready is None) and time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()
        assert ctrl.ready is True
        assert "Blank project ready" in page.daw_check_label.text()
    finally:
        ctrl.dispose()
        page.deleteLater()
        qapp.processEvents()


def test_mainwindow_close_stops_and_joins_running_template_audit_worker_cleanly(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QEvent, QThread

    from sessionprepgui import mainwindow
    from sessionpreplib.daw_processors.logic import LogicDawProcessor

    clear_template_audit_cache()
    started = threading.Event()
    interrupted = threading.Event()
    monkeypatch.setattr(mainwindow, "load_config", build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *_a, **_kw: None)

    win = mainwindow.SessionPrepWindow()
    try:
        cfg = build_defaults()
        win._state.session = SessionContext(tracks=[], output_tracks=[], config=cfg)
        proc = LogicDawProcessor(is_blank_project=True)
        proc.configure(win._state.flat_config())
        orig_audit = proc.audit_template

        def _slow_audit(*args: Any, **kwargs: Any) -> Any:
            started.set()
            worker_thread = QThread.currentThread()
            fallback_deadline = time.perf_counter() + 5.0
            while not worker_thread.isInterruptionRequested() and time.perf_counter() < fallback_deadline:
                time.sleep(0.005)
            if worker_thread.isInterruptionRequested():
                interrupted.set()
            return orig_audit(*args, **kwargs)

        monkeypatch.setattr(proc, "audit_template", _slow_audit)
        win._state.active_daw_processor = proc

        # Cancelling via reset() before start_delay_ms stops _launch_timer so worker never starts.
        win.daw_controller.sync_protools_ui_mode()
        assert win.daw_controller.audit_ctrl._launch_timer.isActive() is True
        win.daw_controller.audit_ctrl.reset()
        assert win.daw_controller.audit_ctrl._launch_timer.isActive() is False
        wait_until = time.perf_counter() + 0.05
        while time.perf_counter() < wait_until:
            qapp.processEvents()
            time.sleep(0.005)
        assert not started.is_set()

        # Now let the deferred worker start, retire it mid-flight, and verify close() joins it cleanly.
        win.daw_controller.sync_protools_ui_mode()
        deadline = time.perf_counter() + 2.0
        while not started.is_set() and time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.005)
        assert started.is_set()
        assert win.daw_controller.audit_ctrl.has_running_workers() is True

        win.daw_controller.audit_ctrl.reset()
        assert win.daw_controller.audit_ctrl.has_running_workers() is True
        assert win.daw_controller.has_running_workers() is False

        assert win.close() is True
        assert interrupted.is_set()
        assert win.daw_controller.audit_ctrl.has_running_workers() is False
        assert not any(w.isRunning() for w in win.daw_controller.audit_ctrl.findChildren(QThread))
    finally:
        win.daw_controller.dispose()
        win.close()
        win.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()
