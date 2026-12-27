"""Regression tests for GUI startup latency, lazy imports, OS-native CSS fonts, and lazy phases."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication

from sessionpreplib.daw_processors import create_runtime_daw_processors
from sessionpreplib.daw_processors.config_specs import default_active_daw_fader_ceiling_db
from sessionpreplib.daw_processors.cubase import BLANK_CUBASE_INSTANCE_ID, CubaseDawProcessor
from sessionpreplib.paths import get_app_dir
from sessionprepgui.batch.panel import BatchItem
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionprepgui.theme import MONO_FONT_FAMILY, UI_SANS_FONT_FAMILY
from sessionprepgui.tracks.table_widgets import _PHASE_ANALYSIS, _PHASE_SETUP, _PHASE_TOPOLOGY
from tests.unit.qt_helpers import dispose_window

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_CSS_GENERIC_FONT_RE = re.compile(r"font-family\s*:[^;]*\b(monospace|sans-serif)\b", re.IGNORECASE)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_cold_gui_window_startup_skips_heavy_dsp_daw_and_secondary_ui_modules() -> None:
    """Constructing and closing SessionPrepWindow() must not pull DSP/DAW/secondary UI libs."""
    repo_root = Path(__file__).resolve().parents[2]
    probe = (
        "import json, os, sys\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "from sessionpreplib.logging_setup import setup_logging\n"
        "from sessionpreplib.config import build_structured_defaults, validate_structured_config\n"
        "from sessionprepgui.settings import load_config\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from sessionprepgui.mainwindow import SessionPrepWindow\n"
        "load_config()\n"
        "assert not validate_structured_config(build_structured_defaults())\n"
        "app = QApplication([])\n"
        "win = SessionPrepWindow()\n"
        "forbidden_p1 = [\n"
        "    'numpy', 'scipy', 'soundfile', 'ptxlib', 'cprlib', 'songlib', 'logicxkit',\n"
        "    'sessionpreplib._version', 'sessionprepgui.prefs.dialog',\n"
        "    'sessionprepgui.daw.controller', 'sessionprepgui.tracks.phase2_page',\n"
        "]\n"
        "loaded_p1 = [m for m in forbidden_p1 if m in sys.modules]\n"
        "win._ensure_phase2()\n"
        "forbidden_p2 = ['ptxlib', 'cprlib', 'songlib', 'logicxkit', 'sessionprepgui.daw.controller']\n"
        "loaded_p2 = [m for m in forbidden_p2 if m in sys.modules]\n"
        "win.close()\n"
        "app.processEvents()\n"
        "print(json.dumps({'p1': loaded_p1, 'p2': loaded_p2}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["p1"] == [], f"Unexpected eager Phase 1 startup imports: {result['p1']}"
    assert result["p2"] == [], f"Unexpected DAW backend imports during Phase 2 hydration: {result['p2']}"


def test_get_app_dir_uses_sys_platform_without_calling_platform_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_app_dir() resolves OS config directories via sys.platform, avoiding Windows WMI stalls."""
    monkeypatch.setattr(
        platform,
        "system",
        lambda: (_ for _ in ()).throw(AssertionError("platform.system() must not be called")),
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", r"C:\Users\Test\AppData\Roaming")
    assert get_app_dir().endswith(os.path.join("Roaming", "sessionprep"))

    monkeypatch.setattr(sys, "platform", "darwin")
    assert get_app_dir().endswith(os.path.join("Library", "Application Support", "sessionprep"))

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/tmp/xdg-test")
    assert get_app_dir().endswith(os.path.join("xdg-test", "sessionprep"))


def test_theme_and_gui_stylesheets_avoid_windows_generic_font_fallback_stalls() -> None:
    """Qt CSS must use concrete OS-native families on Windows/macOS instead of generic fallbacks."""
    if sys.platform == "win32":
        assert MONO_FONT_FAMILY == "Consolas"
        assert UI_SANS_FONT_FAMILY == "'Segoe UI'"
    elif sys.platform == "darwin":
        assert MONO_FONT_FAMILY == "Menlo"
        assert UI_SANS_FONT_FAMILY == "'Helvetica Neue'"

    gui_root = Path(__file__).resolve().parents[2] / "sessionprepgui"
    offenders: list[str] = []
    for py_path in sorted(gui_root.rglob("*.py")):
        if py_path.name == "theme.py":
            continue
        text = py_path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if _CSS_GENERIC_FONT_RE.search(line):
                offenders.append(f"{py_path.relative_to(gui_root)}:{lineno}: {line.strip()}")
    assert not offenders, f"Found CSS generic font fallback stalls: {offenders}"


def test_flat_config_resolves_default_daw_fader_ceiling_before_phase3_materialization(
    qapp: QApplication,
) -> None:
    """Phase 2 flat_config() reflects the active DAW ceiling even while Phase 3 is unbuilt."""
    all_disabled = {
        "protools_enabled": False,
        "dawproject_enabled": False,
        "reaper_enabled": False,
        "logic_enabled": False,
        "studiopro_enabled": False,
        "cubase_enabled": False,
    }
    cases = [
        ({**all_disabled, "protools_enabled": True, "protools_templates": [{"group": "Mix", "name": "T1", "fader_ceiling_db": 6.0}]}, 6.0),
        ({**all_disabled, "dawproject_enabled": True}, 6.0),
        ({**all_disabled, "reaper_enabled": True}, 12.0),
        ({**all_disabled, "logic_enabled": True}, 6.0),
        ({**all_disabled, "studiopro_enabled": True}, 10.0),
        ({**all_disabled, "cubase_enabled": True}, 6.0),
        ({**all_disabled, "cubase_enabled": True, "cubase_templates": [{"name": "Mix", "template_path": "/t.cpr", "fader_ceiling_db": 9.0}]}, 9.0),
    ]
    for flat, expected in cases:
        runtime_first = create_runtime_daw_processors(flat)[0]
        assert default_active_daw_fader_ceiling_db(flat) == pytest.approx(expected)
        assert runtime_first.fader_ceiling_db == pytest.approx(expected)

    win = SessionPrepWindow()
    try:
        assert win._phase3_ready is False
        for daw_id in ("protools", "dawproject", "reaper", "logic", "studiopro"):
            win.state.session_overrides[f"daw_processors.{daw_id}.{daw_id}_enabled"] = False
        win.state.session_overrides["daw_processors.cubase.cubase_enabled"] = True
        assert win.state.active_daw_processor is None
        assert win.state.flat_config()["_fader_ceiling_db"] == pytest.approx(6.0)
        assert win._phase3_ready is False
    finally:
        dispose_window(win)


def test_window_startup_defers_phase2_and_phase3_and_closes_cleanly(qapp: QApplication) -> None:
    """SessionPrepWindow builds only Phase 1 at startup and closes without hydrating disabled tabs."""
    win = SessionPrepWindow()
    try:
        assert win._phase2_ready is False
        assert win._phase3_ready is False
        assert win._phase_tabs.count() == 3
        assert win._phase_tabs.currentIndex() == _PHASE_TOPOLOGY
        assert win._phase_tabs.widget(_PHASE_TOPOLOGY) is win.topology_controller.page
        assert not win.is_phase_enabled(_PHASE_ANALYSIS)
        assert not win.is_phase_enabled(_PHASE_SETUP)
        assert win.is_batch_mode() is False
        assert win.geometry().width() > 0 and win.geometry().height() > 0
        win._refresh_report_browser_fonts()
        assert win._phase2_ready is False
        assert win._phase3_ready is False
    finally:
        win.close()
        qapp.processEvents()
        assert win._phase2_ready is False
        assert win._phase3_ready is False
        win.deleteLater()
        qapp.processEvents()


def test_preferences_save_from_phase1_does_not_materialize_disabled_phases(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving Preferences while only Phase 1 is built updates Phase 1 without hydrating Phase 2/3."""
    import sessionprepgui.mainwindow as mw_mod
    import sessionprepgui.prefs as prefs_pkg

    win = SessionPrepWindow()
    try:
        updated_cfg = {**win.state.config}
        updated_cfg["app"] = {**updated_cfg.get("app", {}), "invert_scroll": "both", "monitor_pan_law_db": "0"}
        saved_configs: list[dict[str, Any]] = []

        class _FakePrefsDialog:
            def __init__(
                self,
                _cfg: Any,
                *,
                parent: Any = None,
                initial_preset_section: Any = None,
                help_store: Any = None,
            ) -> None:
                self.saved = True

            def exec(self) -> int:
                return 1

            def result_config(self) -> dict[str, Any]:
                return updated_cfg

            def preset_name_after_save(self, name: str) -> str:
                return name

        monkeypatch.setattr(prefs_pkg, "PreferencesDialog", _FakePrefsDialog)
        monkeypatch.setattr(mw_mod, "save_config", lambda cfg: saved_configs.append(cfg))

        win._on_preferences()
        assert len(saved_configs) == 1
        assert win.state.config["app"]["invert_scroll"] == "both"
        assert win.topology_controller.page.wf_panel.waveform._invert_h is True
        assert win.topology_controller.page.wf_panel.waveform._invert_v is True
        assert win._phase2_ready is False
        assert win._phase3_ready is False
    finally:
        dispose_window(win)


def test_phase1_playback_and_spacebar_work_before_phase2_materializes(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 1 Spacebar, cursor updates, finish, and errors work while Phase 2 is still unbuilt."""
    win = SessionPrepWindow()
    try:
        events: list[tuple[str, Any]] = []
        topo = win.topology_controller
        monkeypatch.setattr(topo, "toggle_playback", lambda: events.append(("toggle", None)))
        monkeypatch.setattr(
            topo, "stop_preview", lambda return_to_start=True: events.append(("stop", return_to_start))
        )
        monkeypatch.setattr(topo, "update_time_label", lambda pos: events.append(("time", pos)))

        win._on_space_shortcut()
        win._on_playback_cursor_updated(128)
        win._on_playback_finished()
        win._on_playback_error("device busy")

        assert ("toggle", None) in events
        assert ("time", 128) in events
        assert ("stop", True) in events
        assert "device busy" in win._status_bar.currentMessage()
        assert win._phase2_ready is False
        assert win._phase3_ready is False
    finally:
        dispose_window(win)


def test_lazy_phase2_and_phase3_materialization_preserves_state_and_bindings(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opening a folder hydrates Phase 2 only; hydrating Phase 3 binds setup_table and project name."""
    audio_dir = tmp_path / "My Lazy Song"
    audio_dir.mkdir()
    sf.write(str(audio_dir / "Kick.wav"), np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_24")

    win = SessionPrepWindow()
    try:
        monkeypatch.setattr(win.analysis_controller, "run_phase1_analysis", lambda: None)
        assert win._phase2_ready is True
        assert win._phase3_ready is False

        win.persistence_controller.load_directory(str(audio_dir))
        assert win._phase3_ready is False
        assert win.persistence_controller.current_project_name() == "My Lazy Song"
        assert win.state.session is not None
        assert win.state.session.project_name == "My Lazy Song"

        daw_ctrl = win.daw_controller
        assert win._phase3_ready is True
        assert win._phase_tabs.widget(_PHASE_SETUP) is daw_ctrl.page
        assert daw_ctrl.page.project_name_edit.text() == "My Lazy Song"
        assert win.track_table_controller._setup_table is daw_ctrl.page.setup_table
        assert win.persistence_controller._daw_ctrl is daw_ctrl
    finally:
        dispose_window(win)


def test_phase3_materialization_synchronizes_preset_active_daw_combo_and_summary(
    qapp: QApplication,
) -> None:
    """Pre-setting state.active_daw_processor before Phase 3 hydrates keeps combo and summary in sync."""
    win = SessionPrepWindow()
    try:
        win.state.session_overrides["daw_processors.cubase.cubase_enabled"] = True
        win.state.session_overrides["daw_processors.cubase.cubase_enable_blank_project"] = True
        cb = CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True)
        win.state.active_daw_processor = cb
        daw_ctrl = win.daw_controller
        assert win.state.active_daw_processor is cb
        assert "Cubase" in daw_ctrl.page.daw_combo.currentText()
        assert "Bus +6.0 dB" in daw_ctrl.page.ptx_summary_label.text()
    finally:
        dispose_window(win)

    stub_win = SessionPrepWindow()
    try:
        custom_stub = CubaseDawProcessor(instance_id="custom_unregistered_stub", is_blank_project=True)
        stub_win.state.active_daw_processor = custom_stub
        stub_ctrl = stub_win.daw_controller
        assert stub_win.state.active_daw_processor is custom_stub
        assert "Bus +6.0 dB" in stub_ctrl.page.ptx_summary_label.text()
    finally:
        dispose_window(stub_win)


def test_batch_open_project_folder_works_before_phase3_materialization(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold-loaded .spbatch items can open their DAW project folder even while Phase 3 is unbuilt."""
    proj_dir = tmp_path / "Cubase Projects"
    song_dir = proj_dir / "Queued Mix"
    song_dir.mkdir(parents=True)
    opened_urls: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toLocalFile()) or True)

    win = SessionPrepWindow()
    try:
        win.state.session_overrides["daw_processors.cubase.cubase_enabled"] = True
        win.state.session_overrides["daw_processors.cubase.cubase_enable_blank_project"] = True
        win.state.session_overrides["daw_processors.cubase.cubase_project_dir"] = str(proj_dir)
        item = BatchItem(
            id="item-1",
            project_name="Queued Mix",
            daw_processor_id="cubase_blank",
            daw_processor_name="Cubase / Nuendo – Blank Cubase / Nuendo Project",
            output_path="",
            session_state={"source_dir": str(tmp_path)},
        )
        assert win._phase3_ready is False
        win.batch_controller.open_project_folder(item)
        assert win._phase3_ready is False
        assert len(opened_urls) == 1
        assert Path(opened_urls[0]).resolve() == song_dir.resolve()
    finally:
        dispose_window(win)


def test_restore_session_materializes_phase3_and_restores_project_name(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """Restoring a saved .spsession from cold Phase 1 hydrates Phase 2 and Phase 3 seamlessly."""
    audio_dir = tmp_path / "Restored Dir"
    audio_dir.mkdir()
    wav_path = audio_dir / "Bass.wav"
    sf.write(str(wav_path), np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_24")

    win = SessionPrepWindow()
    try:
        assert win._phase2_ready is False
        assert win._phase3_ready is False
        ok = win.persistence_controller.restore_session_state(
            {
                "source_dir": str(audio_dir),
                "active_config_preset": "Default",
                "session_config": win.state.effective_session_config(),
                "session_config_overrides": {},
                "session_groups": [],
                "daw_state": {},
                "tracks": [],
                "output_tracks": [],
                "transfer_manifest": [],
                "project_name": "Restored Mix",
                "recursive_scan": False,
                "gain_staging_mode": "preserve_mix",
            }
        )
        assert ok is True
        assert win._phase2_ready is True
        assert win._phase3_ready is True
        assert win.daw_controller.page.project_name_edit.text() == "Restored Mix"
    finally:
        dispose_window(win)
