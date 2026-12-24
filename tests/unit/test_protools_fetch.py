from __future__ import annotations

import sys
import types
import json
import platform
from types import SimpleNamespace
from pathlib import Path

import pytest

from sessionpreplib.daw_processors import protools
from sessionpreplib.models import SessionContext


class _FakeEngine:
    def __init__(self, *args, tracks=None, fail_first_track_list=False, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.closed = False
        self._tracks = tracks or []
        self._fail_first_track_list = fail_first_track_list
        self.track_list_calls = 0
        self.open_path = ""

    def track_list(self):
        self.track_list_calls += 1
        if self._fail_first_track_list and self.track_list_calls == 1:
            raise RuntimeError("track list not ready")
        return self._tracks

    def close(self):
        self.closed = True

    def session_path(self):
        return self.open_path


@pytest.fixture
def fake_ptsl(monkeypatch):
    module = types.ModuleType("ptsl")
    module.PTSL_pb2 = SimpleNamespace(
        TrackType=SimpleNamespace(RoutingFolder=1, BasicFolder=2)
    )
    engines = []

    def engine_factory(*args, **kwargs):
        engine = _FakeEngine(
            *args,
            tracks=[
                SimpleNamespace(
                    type=1,
                    id="folder-1",
                    name="Routing",
                    index=1,
                    parent_folder_id="",
                )
            ],
            fail_first_track_list=True,
            **kwargs,
        )
        engines.append(engine)
        return engine

    module.Engine = engine_factory
    monkeypatch.setitem(sys.modules, "ptsl", module)
    errors = types.ModuleType("ptsl.errors")
    errors.CommandError = RuntimeError
    monkeypatch.setitem(sys.modules, "ptsl.errors", errors)
    return engines


@pytest.fixture(params=("Windows", "Darwin"))
def supported_template_platform(request, monkeypatch):
    """Exercise native template-cache paths independently of the test host."""
    monkeypatch.setattr(platform, "system", lambda: request.param)


def _processor(tmp_path, timeout=60.0):
    processor = protools.ProToolsDawProcessor(
        instance_index=0,
        instance_group="SessionPrep",
        instance_name="Template",
    )
    processor.configure(
        {
            "protools_transfer_backend": "ptsl_hybrid",
            "protools_temp_dir": str(tmp_path),
            "protools_template_create_timeout": timeout,
            "protools_command_delay": 0.01,
        }
    )
    return processor


def _session():
    return SessionContext(tracks=[], config={})


def _template_file(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    template_file = (
        home
        / "Documents"
        / "Pro Tools"
        / "Session Templates"
        / "SessionPrep"
        / "Template.ptxt"
    )
    template_file.parent.mkdir(parents=True)
    template_file.write_text("template", encoding="utf-8")
    return template_file


def _cache_file(tmp_path, monkeypatch):
    cache_dir = tmp_path / "app"
    cache_dir.mkdir()
    monkeypatch.setattr(protools, "get_app_dir", lambda: str(cache_dir), raising=False)

    import sessionpreplib.config as config
    import sessionpreplib.paths as paths

    monkeypatch.setattr(config, "get_app_dir", lambda: str(cache_dir))
    monkeypatch.setattr(paths, "get_app_dir", lambda: str(cache_dir))
    return cache_dir / "pt_template_cache.json"


def _fake_create_session(engine, name, directory, *_args, **_kwargs):
    engine.open_path = str(Path(directory) / name / f"{name}.ptx")


def _allow_fresh_fetch(monkeypatch):
    monkeypatch.setattr(protools.ptslh, "wait_for_host_ready", lambda *a, **k: True)
    monkeypatch.setattr(protools.ptslh, "is_session_open", lambda _engine: False)
    monkeypatch.setattr(protools.ptslh, "close_session", lambda _engine: None)
    monkeypatch.setattr(
        protools.ptslh,
        "create_session_from_template",
        _fake_create_session,
    )


def test_fetch_passes_template_timeout_and_retries_track_list(
    fake_ptsl, monkeypatch, tmp_path
):
    monkeypatch.setattr(protools.ptslh, "wait_for_host_ready", lambda *a, **k: True)
    monkeypatch.setattr(protools.ptslh, "is_session_open", lambda _engine: False)
    monkeypatch.setattr(protools.ptslh, "close_session", lambda _engine: None)

    create_calls = []

    def fake_create_session_from_template(*args, **kwargs):
        create_calls.append((args, kwargs))
        _fake_create_session(*args, **kwargs)

    monkeypatch.setattr(
        protools.ptslh,
        "create_session_from_template",
        fake_create_session_from_template,
    )

    progress = []
    result = _processor(tmp_path, timeout=60.0).fetch(
        _session(),
        progress_cb=lambda current, total, message: progress.append(message),
    )

    assert create_calls[0][1]["timeout"] == 60.0
    assert fake_ptsl[0].track_list_calls == 2
    assert result.daw_state["protools_0"]["folders"][0]["name"] == "Routing"
    assert progress[-1] == "Fetch complete"


def test_fetch_failure_does_not_emit_fetch_complete(
    fake_ptsl, monkeypatch, tmp_path
):
    monkeypatch.setattr(protools.ptslh, "wait_for_host_ready", lambda *a, **k: True)
    monkeypatch.setattr(protools.ptslh, "is_session_open", lambda _engine: False)
    closed_sessions = []
    monkeypatch.setattr(protools.ptslh, "close_session", closed_sessions.append)

    def fail_create_session_from_template(*args, **kwargs):
        raise RuntimeError("template creation failed")

    monkeypatch.setattr(
        protools.ptslh,
        "create_session_from_template",
        fail_create_session_from_template,
    )

    progress = []
    with pytest.raises(RuntimeError, match="template creation failed"):
        _processor(tmp_path, timeout=60.0).fetch(
            _session(),
            progress_cb=lambda current, total, message: progress.append(message),
        )

    assert "Fetch complete" not in progress
    assert closed_sessions == []


def test_fetch_refuses_to_read_folders_from_another_open_session(fake_ptsl, monkeypatch, tmp_path):
    _allow_fresh_fetch(monkeypatch)

    def create_then_switch(engine, *_args, **_kwargs):
        engine.open_path = str(tmp_path / "other.ptx")

    monkeypatch.setattr(protools.ptslh, "create_session_from_template", create_then_switch)
    session = _session()

    with pytest.raises(RuntimeError, match="Pro Tools switched sessions"):
        _processor(tmp_path).fetch(session, ignore_cache=True)

    assert fake_ptsl[0].track_list_calls == 0
    assert session.daw_state == {}


@pytest.mark.usefixtures("supported_template_platform")
def test_fetch_uses_valid_template_cache_without_opening_ptsl(
    fake_ptsl, monkeypatch, tmp_path
):
    template_file = _template_file(tmp_path, monkeypatch)
    cache_file = _cache_file(tmp_path, monkeypatch)
    cache_file.write_text(
        json.dumps(
            {
                "SessionPrep/Template": {
                    "mtime": template_file.stat().st_mtime,
                    "folders": [
                        {
                            "id": "cached-folder",
                            "name": "Cached",
                            "folder_type": "routing",
                            "index": 1,
                            "parent_id": None,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    result = _processor(tmp_path).fetch(_session())

    assert fake_ptsl == []
    assert result.daw_state["protools_0"]["folders"][0]["name"] == "Cached"


@pytest.mark.usefixtures("supported_template_platform")
def test_fetch_ignore_cache_opens_ptsl_despite_valid_cache(
    fake_ptsl, monkeypatch, tmp_path
):
    template_file = _template_file(tmp_path, monkeypatch)
    cache_file = _cache_file(tmp_path, monkeypatch)
    cache_file.write_text(
        json.dumps(
            {
                "SessionPrep/Template": {
                    "mtime": template_file.stat().st_mtime,
                    "folders": [
                        {
                            "id": "cached-folder",
                            "name": "Cached",
                            "folder_type": "routing",
                            "index": 1,
                            "parent_id": None,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    _allow_fresh_fetch(monkeypatch)

    result = _processor(tmp_path).fetch(_session(), ignore_cache=True)

    assert len(fake_ptsl) == 1
    assert result.daw_state["protools_0"]["folders"][0]["name"] == "Routing"


@pytest.mark.usefixtures("supported_template_platform")
def test_fetch_ignore_cache_refreshes_template_cache(
    fake_ptsl, monkeypatch, tmp_path
):
    template_file = _template_file(tmp_path, monkeypatch)
    cache_file = _cache_file(tmp_path, monkeypatch)
    cache_file.write_text(
        json.dumps(
            {
                "SessionPrep/Template": {
                    "mtime": template_file.stat().st_mtime,
                    "folders": [
                        {
                            "id": "old-folder",
                            "name": "Old",
                            "folder_type": "routing",
                            "index": 1,
                            "parent_id": None,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    _allow_fresh_fetch(monkeypatch)

    _processor(tmp_path).fetch(_session(), ignore_cache=True)

    cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
    folders = cache_data["SessionPrep/Template"]["folders"]
    assert folders[0]["name"] == "Routing"
    assert cache_data["SessionPrep/Template"]["mtime"] == template_file.stat().st_mtime


def test_linux_fetch_does_not_use_or_rewrite_native_template_cache(
    fake_ptsl, monkeypatch, tmp_path
):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    template_file = _template_file(tmp_path, monkeypatch)
    cache_file = _cache_file(tmp_path, monkeypatch)
    cached = {
        "SessionPrep/Template": {
            "mtime": template_file.stat().st_mtime,
            "folders": [{"id": "old-folder", "name": "Old"}],
        }
    }
    cached_bytes = json.dumps(cached).encode("utf-8")
    cache_file.write_bytes(cached_bytes)
    _allow_fresh_fetch(monkeypatch)

    result = _processor(tmp_path).fetch(_session())

    assert len(fake_ptsl) == 1
    assert fake_ptsl[0].closed
    assert result.daw_state["protools_0"]["folders"][0]["name"] == "Routing"
    assert cache_file.read_bytes() == cached_bytes


def test_offline_ptxt_fetch_always_reads_source_file_ignoring_stale_json_cache(
    monkeypatch, tmp_path
):
    from sessionpreplib.daw_processors.template_audit_cache import (
        clear_template_audit_cache,
        file_stat_signature,
        get_cached_template_snapshot,
        invalidate_template_audit_cache,
        store_cached_template_snapshot,
    )
    from tests.unit._ptx_fixtures import _build_clean_template_ptxt

    ptxt = tmp_path / "RealTemplate.ptxt"
    ptxt.write_bytes(_build_clean_template_ptxt())
    other = tmp_path / "Other.cpr"
    other.write_bytes(b"other")

    # Seed a stale pt_template_cache.json entry with matching mtime & wrong folder name
    cache_file = _cache_file(tmp_path, monkeypatch)
    norm_key = f"Templates/RealTemplate|{protools.os.path.normcase(protools.os.path.normpath(str(ptxt)))}"
    cache_file.write_text(
        json.dumps({
            norm_key: {
                "mtime": ptxt.stat().st_mtime,
                "folders": [{"id": "stale", "name": "StaleCachedFolder", "folder_type": "routing", "index": 1, "parent_id": None}],
            }
        }),
        encoding="utf-8",
    )

    proc = protools.ProToolsDawProcessor(
        instance_index=0,
        instance_group="Templates",
        instance_name="RealTemplate",
        instance_ptxt_path=str(ptxt),
    )
    proc.configure({"protools_transfer_backend": "offline_ptx"})
    sess = SessionContext(tracks=[], config={}, daw_state={"protools_0": {"signal_flow": {"stale": True}}})
    res = proc.fetch(sess, ignore_cache=False)
    folder_names = [f["name"] for f in res.daw_state["protools_0"]["folders"]]
    assert "KIK" in folder_names and "StaleCachedFolder" not in folder_names
    assert "signal_flow" not in res.daw_state["protools_0"]

    # Targeted template_audit_cache invalidation evicts matching template entries without touching unrelated paths
    clear_template_audit_cache()
    sig_pt = file_stat_signature(ptxt)
    sig_other = file_stat_signature(other)
    assert sig_pt is not None and sig_other is not None
    store_cached_template_snapshot("protools_topo", sig_pt, "snap_pt")
    store_cached_template_snapshot("dawproject", (sig_pt, "auto"), "snap_dp")
    store_cached_template_snapshot("cubase", sig_other, "snap_other")
    evicted = invalidate_template_audit_cache(ptxt)
    assert evicted == 2
    assert get_cached_template_snapshot("protools_topo", sig_pt) is None
    assert get_cached_template_snapshot("dawproject", (sig_pt, "auto")) is None
    assert get_cached_template_snapshot("cubase", sig_other) == "snap_other"
