"""Regression guards for startup import laziness, theme ordering, and deferred probes."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from ptxlib import AaxPluginCatalog
from ptxlib._core import aax_catalog
from ptxlib._core.aax_catalog import _list_cache_files

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_core_and_gui_imports_stay_lazy_without_scipy():
    code = """
import sys
import sessionpreplib
assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)
assert "sessionpreplib.daw_processors" not in sys.modules
assert "sessionpreplib.ptx" not in sys.modules
assert "ptxlib" not in sys.modules

import sessionpreplib.audio
import sessionpreplib.config
import sessionpreplib.models
import sessionpreplib.repairs
import sessionpreplib.spectrum
import sessionpreplib.signal_flow.math
import sessionpreplib.daw_processors.protools_ptx_media
import sessionprepgui
assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)

for name in sessionpreplib.__all__:
    assert hasattr(sessionpreplib, name), f"Missing lazy export {name}"
try:
    getattr(sessionpreplib, "_nonexistent_export_xyz")
    raise AssertionError("Expected AttributeError")
except AttributeError:
    pass
print("OK")
"""
    proc = _run_python(code)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_cli_help_version_and_isolated_lazy_attribute_resolution():
    for flag in ("--help", "--version"):
        code = f"""
import sys
import sessionprep
sys.argv = ["sessionprep", {flag!r}]
try:
    sessionprep.parse_arguments()
except SystemExit as exc:
    assert exc.code == 0, f"Unexpected exit code: {{exc.code}}"
for banned in ("rich", "numpy", "scipy", "soundfile", "sessionpreplib.pipeline"):
    assert banned not in sys.modules, f"{{banned}} was eagerly imported for {flag}"
print("OK")
"""
        proc = _run_python(code)
        assert proc.returncode == 0, f"flag={flag}\nstdout={proc.stdout}\nstderr={proc.stderr}"
        assert "OK" in proc.stdout

    # Normal parse must omit `version` from Namespace; isolated attribute access resolves lazily
    code = """
import sys
import sessionprep
sys.argv = ["sessionprep", "dummy_dir"]
args = sessionprep.parse_arguments()
assert not hasattr(args, "version"), "Unexpected version attribute on parsed Namespace"
assert isinstance(sessionprep.__version__, str) and sessionprep.__version__
assert sessionprep.Pipeline is not None
assert sessionprep.console is not None
print("OK")
"""
    proc = _run_python(code)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_aax_list_cache_files_handles_regular_dirs_symlinks_and_skips_empty_bundle_walk(
    tmp_path: Path, monkeypatch
):
    cache_dir = tmp_path / "cache"
    outside_dir = tmp_path / "outside"
    cache_dir.mkdir()
    outside_dir.mkdir()

    regular = cache_dir / "Trim.aaxplugin_DAEPlugInRunner.plugincache.txt"
    regular.write_text("ok", encoding="latin-1")
    fake_dir = cache_dir / "Dir.aaxplugin_DAEPlugInRunner.plugincache.txt"
    fake_dir.mkdir()
    in_root_target = cache_dir / "ChannelStrip.aaxplugin_DAEPlugInRunner.plugincache.txt"
    in_root_target.write_text("ok", encoding="latin-1")
    outside_target = outside_dir / "Evil.aaxplugin_DAEPlugInRunner.plugincache.txt"
    outside_target.write_text("secret", encoding="latin-1")

    # Deterministic stubbed os.scandir verifying in-root symlink, escaping symlink, and directory exclusion
    class _StubEntry:
        def __init__(self, path: Path, *, is_sym: bool, is_file_nof: bool, is_file_f: bool):
            self.name = path.name
            self.path = str(path)
            self._is_sym = is_sym
            self._is_file_nof = is_file_nof
            self._is_file_f = is_file_f

        def is_symlink(self) -> bool:
            return self._is_sym

        def is_file(self, *, follow_symlinks: bool = True) -> bool:
            return self._is_file_f if follow_symlinks else self._is_file_nof

    class _StubScan:
        def __init__(self, entries):
            self._entries = entries

        def __enter__(self):
            return iter(self._entries)

        def __exit__(self, *_a):
            return False

    fake_in_link = cache_dir / "InLink.aaxplugin_DAEPlugInRunner.plugincache.txt"
    fake_out_link = cache_dir / "OutLink.aaxplugin_DAEPlugInRunner.plugincache.txt"
    orig_resolve = Path.resolve

    def _patched_resolve(self: Path, strict: bool = False) -> Path:
        if self == fake_in_link:
            return orig_resolve(in_root_target)
        if self == fake_out_link:
            return orig_resolve(outside_target)
        return orig_resolve(self, strict=strict)

    entries = [
        _StubEntry(regular, is_sym=False, is_file_nof=True, is_file_f=True),
        _StubEntry(fake_dir, is_sym=False, is_file_nof=False, is_file_f=False),
        _StubEntry(fake_in_link, is_sym=True, is_file_nof=False, is_file_f=True),
        _StubEntry(fake_out_link, is_sym=True, is_file_nof=False, is_file_f=True),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(os, "scandir", lambda _p: _StubScan(entries))
        mp.setattr(Path, "resolve", _patched_resolve)
        found = _list_cache_files([cache_dir])

    assert regular.resolve() in found
    assert in_root_target.resolve() in found
    assert fake_dir.resolve() not in found
    assert outside_target.resolve() not in found

    # Empty target_files (hints match nothing) must skip _collect_installed_bundles walk
    walk_calls: list[bool] = []
    monkeypatch.setattr(aax_catalog, "_collect_installed_bundles", lambda _dirs: walk_calls.append(True) or set())
    cat = AaxPluginCatalog.discover(
        cache_dirs=[cache_dir], plugin_dirs=[tmp_path], verify_installed=True, filename_hints=("nomatch_xyz",)
    )
    assert cat.cache_available is True and cat.variants == ()
    assert walk_calls == []


def test_apply_dark_app_style_and_theme_contract(_font_app):
    from PySide6.QtWidgets import QWidget

    from sessionprepgui.theme import STYLESHEET, _has_desktop_style, apply_dark_app_style, apply_dark_theme

    apply_dark_app_style()
    assert _has_desktop_style(_font_app)

    widget = QWidget()
    try:
        apply_dark_theme(widget)
        assert widget.styleSheet() == STYLESHEET
        with pytest.raises(TypeError):
            apply_dark_theme(_font_app)  # type: ignore[arg-type]
    finally:
        widget.deleteLater()
        _font_app.processEvents()


def test_phase3_defers_template_parse_at_startup_and_syncs_readiness_on_session_load(
    _font_app, tmp_path: Path, monkeypatch
):
    from sessionpreplib.models import SessionContext
    from sessionprepgui.daw.controller import SessionAssemblyController
    from sessionprepgui.settings import build_defaults
    from sessionprepgui.state import WorkspaceState

    parse_calls: list[bool] = []
    monkeypatch.setattr(
        "sessionprepgui.daw.signal_flow_controller.SignalFlowController.refresh_template_topology",
        lambda self: parse_calls.append(True) or None,
    )

    class _StubShell:
        def __init__(self) -> None:
            self.phase = 0

        def current_phase(self) -> int:
            return self.phase

        def register_phase_progress_layout(self, *_a) -> None:
            pass

        def is_batch_mode(self) -> bool:
            return False

        def show_status(self, *_a) -> None:
            pass

    cfg = build_defaults()
    dp_cfg = cfg["config_presets"]["Default"]["daw_processors"]["dawproject"]
    dp_cfg["dawproject_templates"] = [
        {"name": "Missing Tpl", "template_path": str(tmp_path / "missing.dawproject"), "fader_ceiling_db": 6.0}
    ]
    state = WorkspaceState(config=cfg)
    shell = _StubShell()
    ctrl = SessionAssemblyController(
        state,
        shell,  # type: ignore[arg-type]
        on_capture_session_state=dict,
        on_enqueue_batch_item=lambda _item: False,
        on_is_prepare_running=lambda: False,
    )
    try:
        # 1. Startup with session=None defers template parse and DAWproject readiness
        assert parse_calls == []
        dp_id = next(dp.id for dp in state.daw_processors if dp.id.startswith("dawproject"))
        ctrl.populate_daw_combo(preferred_id=dp_id)
        assert parse_calls == []
        assert ctrl._dawproject_ready is None

        # 2. Restoring a session with assignments + unready DAWproject template syncs readiness and disables Create
        session = SessionContext(tracks=[], config={})
        session.daw_state[dp_id] = {"folders": ["Drums"], "assignments": {"kick.wav": "Drums"}}
        state.session = session
        ctrl.sync_protools_ui_mode()
        assert len(parse_calls) >= 1
        assert ctrl._dawproject_ready is False
        assert not ctrl.page.transfer_action.isEnabled()

        # 3. Entering Phase 3 also refreshes topology when still unset
        prev_calls = len(parse_calls)
        shell.phase = 2
        ctrl.on_phase_entered()
        assert len(parse_calls) > prev_calls
        assert not ctrl.page.transfer_action.isEnabled()
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        _font_app.processEvents()
