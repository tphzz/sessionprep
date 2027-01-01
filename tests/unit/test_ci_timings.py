"""Unit tests for packaging/github/ci_timings.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "packaging" / "github" / "ci_timings.py"


def _load_ci_timings() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sessionprep_ci_timings", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci_timings = _load_ci_timings()


def test_format_duration_handles_subminute_minute_hour_and_negative_values() -> None:
    assert ci_timings.format_duration(-5.0) == "0.0s"
    assert ci_timings.format_duration(0.0) == "0.0s"
    assert ci_timings.format_duration(42.34) == "42.3s"
    assert ci_timings.format_duration(65.2) == "1m 05.2s"
    assert ci_timings.format_duration(3661.5) == "1h 01m 01.5s"


def test_run_phase_records_duration_exit_code_and_group_markers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "nested" / "timings.jsonl"
    ok_code = ci_timings.main(
        [
            "run", "--log", str(log_path), "--phase", "Check env", "--group", "--",
            sys.executable, "-c", "import os, sys; assert os.environ.get('PYTHONUNBUFFERED') == '1'; sys.exit(0)",
        ]
    )
    fail_code = ci_timings.main(
        ["run", "--log", str(log_path), "--phase", "Failing step", "--", sys.executable, "-c", "import sys; sys.exit(7)"]
    )
    assert ok_code == 0
    assert fail_code == 7
    out = capsys.readouterr().out
    assert "::group::Check env\n" in out
    assert "::endgroup::\n" in out
    assert "[timing] Check env:" in out
    assert "(exit 7)" in out

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["kind"] == "phase" and records[0]["phase"] == "Check env" and records[0]["exit_code"] == 0
    assert records[1]["phase"] == "Failing step" and records[1]["exit_code"] == 7
    assert records[0]["seconds"] >= 0.0 and records[1]["seconds"] >= 0.0


def test_nuitka_tracker_parses_windows_cli_and_gui_clcache_direct_and_nodirect() -> None:
    sample_events = [
        (10.0, "[BUILD] Building target: CLI"),
        (11.0, "Nuitka: Starting Python compilation with: Version '4.0'"),
        (31.0, "Nuitka: Completed Python level compilation and optimization."),
        (46.0, "Nuitka: Running data composer tool for optimal constant value handling."),
        (51.0, "Nuitka: Running C compilation via Scons."),
        (111.0, "Nuitka-Scons: Backend C linking with 1400 files (no progress information available)."),
        (119.0, "Nuitka-Scons: Compiled 1400 C files using clcache with 1390 cache hits and 10 cache misses."),
        (126.0, "Nuitka: Successfully created 'dist_nuitka/sessionprep.dist/sessionprep.exe'."),
        (130.0, "[BUILD] Building target: GUI"),
        (131.0, "Nuitka: Starting Python compilation with: Version '4.0'"),
        (161.0, "Nuitka: Completed Python level compilation and optimization."),
        (181.0, "Nuitka: Running data composer tool for optimal constant value handling."),
        (188.0, "Nuitka: Running C compilation via Scons."),
        (248.0, "Nuitka-Scons: Backend C linking with 1440 files (no progress information available)."),
        (258.0, "Nuitka-Scons: Compiled 1440 C files using clcache with 1440 cache hits and 0 cache misses."),
        (270.0, "Nuitka: Successfully created 'dist_nuitka/sessionprep-gui.dist/sessionprep-gui.exe'."),
    ]
    tracker_direct = ci_timings._NuitkaStreamTracker(clcache_nodirect="0")
    tracker_nodirect = ci_timings._NuitkaStreamTracker(clcache_nodirect="1")
    for ts, line in sample_events:
        tracker_direct.feed(line, ts)
        tracker_nodirect.feed(line, ts)

    assert len(tracker_direct.targets) == 2
    cli_sub = tracker_direct.targets[0].to_subphase_dict(fallback_end=999.0)
    assert cli_sub == {
        "target": "CLI",
        "python_s": 20.0,
        "codegen_s": 15.0,
        "data_composer_s": 5.0,
        "scons_c_s": 60.0,
        "link_bundle_s": 15.0,
        "total_s": 115.0,
        "c_files": 1400,
    }
    assert tracker_direct.targets[0].to_cache_dict() == {
        "target": "CLI", "tool": "clcache", "mode": "direct", "hits": 1390, "misses": 10,
    }
    assert tracker_direct.targets[1].to_cache_dict() == {
        "target": "GUI", "tool": "clcache", "mode": "direct", "hits": 1440, "misses": 0,
    }
    assert tracker_nodirect.targets[0].to_cache_dict()["mode"] == "nodirect"


def test_nuitka_tracker_parses_unix_ccache_hits_and_misses_and_single_file_link() -> None:
    tracker = ci_timings._NuitkaStreamTracker(clcache_nodirect=None)
    events = [
        (1.0, "Nuitka: Starting Python compilation with: Version '4.0'"),
        (5.0, "Nuitka: Completed Python level compilation and optimization."),
        (8.0, "Nuitka: Running data composer tool for optimal constant value handling."),
        (10.0, "Nuitka: Running C compilation via Scons."),
        (20.0, "Nuitka-Scons: Backend C linking."),
        (22.0, "Nuitka-Scons: Cached C files (using ccache) with result 'cache hit': 1200"),
        (22.5, "Nuitka-Scons: Cached C files (using ccache) with result 'cache miss': 50"),
        (25.0, "Nuitka: Successfully created 'dist_nuitka/SessionPrep.app'."),
    ]
    for ts, line in events:
        tracker.feed(line, ts)

    assert len(tracker.targets) == 1
    sub = tracker.targets[0].to_subphase_dict(fallback_end=30.0)
    assert sub["target"] == "target-1"
    assert sub["scons_c_s"] == 10.0 and sub["link_bundle_s"] == 5.0 and sub["c_files"] == 0
    assert tracker.targets[0].to_cache_dict() == {
        "target": "target-1", "tool": "ccache", "mode": "direct", "hits": 1200, "misses": 50,
    }


def test_run_nuitka_phase_streams_output_and_logs_subphases_and_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLCACHE_NODIRECT", "0")
    emitter = tmp_path / "fake_nuitka.py"
    emitter.write_text(
        "\n".join(
            [
                "print('[BUILD] Building target: CLI')",
                "print(\"Nuitka: Starting Python compilation with: Version '4.0'\")",
                "print('Nuitka: Completed Python level compilation and optimization.')",
                "print('Nuitka: Running data composer tool for optimal constant value handling.')",
                "print('Nuitka: Running C compilation via Scons.')",
                "print('Nuitka-Scons: Backend C linking with 10 files (no progress information available).')",
                "print('Nuitka-Scons: Compiled 10 C files using clcache with 9 cache hits and 1 cache misses.')",
                "print(\"Nuitka: Successfully created 'out.exe'.\")",
            ]
        ),
        encoding="utf-8",
    )
    log_path = tmp_path / "nuitka.jsonl"
    code = ci_timings.main(
        ["nuitka", "--log", str(log_path), "--phase", "Compile CLI", "--", sys.executable, str(emitter)]
    )
    assert code == 0
    assert "Nuitka: Successfully created" in capsys.readouterr().out
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in records] == ["phase", "nuitka", "compiler_cache"]
    assert records[1]["targets"][0]["target"] == "CLI"
    assert records[2]["targets"][0] == {
        "target": "CLI", "tool": "clcache", "mode": "direct", "hits": 9, "misses": 1,
    }


def test_parse_pytest_durations_extracts_sorted_entries_and_stops_at_next_section() -> None:
    output = [
        "........",
        "============================= slowest 15 durations =============================",
        "1.25s setup    tests/unit/test_a.py::test_setup_cost",
        "4.50s call     tests/unit/test_b.py::test_heavy",
        "0.75s teardown tests/unit/test_a.py::test_setup_cost",
        "",
        "(500 durations < 0.005s hidden.  Use -vv to show these durations.)",
        "=========================== short test summary info ============================",
        "9.99s call     tests/unit/test_not_a_duration.py::test_should_not_be_parsed",
    ]
    parsed = ci_timings.parse_pytest_durations(output, top=2)
    assert parsed == [
        {"seconds": 4.5, "stage": "call", "nodeid": "tests/unit/test_b.py::test_heavy"},
        {"seconds": 1.25, "stage": "setup", "nodeid": "tests/unit/test_a.py::test_setup_cost"},
    ]

    empty_section = [
        "============================= slowest 15 durations =============================",
        "(all durations < 0.005s hidden)",
        "=========================== short test summary info ============================",
        "9.99s call     tests/unit/test_bleed.py::test_must_not_bleed",
    ]
    assert ci_timings.parse_pytest_durations(empty_section, top=15) == []

    # Failure traceback quoting the durations header must be overridden by the final real section
    with_traceback_quote = [
        "E       AssertionError: missing header",
        "        ============================= slowest 15 durations =============================",
        "        99.99s call     tests/unit/test_fake_fixture.py::test_quoted",
        "=========================== short test summary info ============================",
        "FAILED tests/unit/test_ci_timings.py::test_x",
        "============================= slowest 15 durations =============================",
        "1.75s call     tests/unit/test_real.py::test_actual",
        "=== 1 failed, 10 passed in 2.00s ===",
    ]
    assert ci_timings.parse_pytest_durations(with_traceback_quote, top=15) == [
        {"seconds": 1.75, "stage": "call", "nodeid": "tests/unit/test_real.py::test_actual"},
    ]


def test_run_pytest_phase_records_slowest_tests_via_cli(tmp_path: Path) -> None:
    emitter = tmp_path / "fake_pytest.py"
    emitter.write_text(
        "\n".join(
            [
                "print('============================= slowest 15 durations =============================')",
                "print('2.40s call     tests/unit/test_sample.py::test_slow')",
                "print('0.80s setup    tests/unit/test_sample.py::test_fast')",
                "print('=== 2 passed in 3.20s ===')",
            ]
        ),
        encoding="utf-8",
    )
    log_path = tmp_path / "pytest.jsonl"
    code = ci_timings.main(
        ["pytest", "--log", str(log_path), "--phase", "Tests", "--top", "5", "--", sys.executable, str(emitter)]
    )
    assert code == 0
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in records] == ["phase", "pytest_slowest"]
    assert records[1]["tests"][0]["nodeid"] == "tests/unit/test_sample.py::test_slow"


def test_render_job_summary_renders_all_tables_and_escapes_cells() -> None:
    records = [
        {"kind": "phase", "phase": "Build | CLI", "seconds": 90.0, "exit_code": 0},
        {"kind": "phase", "phase": "Smoke\ncheck", "seconds": 10.0, "exit_code": 2},
        {
            "kind": "nuitka",
            "phase": "Compile CLI and GUI",
            "targets": [
                {
                    "target": "CLI", "python_s": 20.0, "codegen_s": 10.0, "data_composer_s": 5.0,
                    "scons_c_s": 40.0, "link_bundle_s": None, "total_s": 75.0,
                },
            ],
        },
        {
            "kind": "compiler_cache",
            "phase": "Compile CLI and GUI",
            "targets": [
                {"target": "CLI", "tool": "clcache", "mode": "direct", "hits": 90, "misses": 10},
                {"target": "GUI", "tool": "clcache", "mode": "direct", "hits": 100, "misses": 0},
            ],
        },
        {
            "kind": "pytest_slowest",
            "phase": "Regression tests",
            "tests": [
                {"seconds": 3.5, "stage": "call", "nodeid": "tests/test_x.py::test_pipe[a|b]"},
                {"seconds": 1.2, "stage": "call", "nodeid": "tests/test_x.py::test_tick[a`b``c]"},
            ],
        },
    ]
    md = ci_timings.render_job_summary(records, title="win-x64 (Release)")
    assert "### win-x64 (Release)" in md
    assert "| Build \\| CLI | 1m 30.0s | 90.0% | ok |" in md
    assert "| Smoke check | 10.0s | 10.0% | failed (2) |" in md
    assert "| **Measured total** | **1m 40.0s** | **100.0%** | |" in md
    assert "| CLI | 20.0s | 10.0s | 5.0s | 40.0s | n/a | 1m 15.0s |" in md
    assert "| **Total** | | | **190** | **10** | **95.0%** |" in md
    assert "| 1 | call | 3.5s | `tests/test_x.py::test_pipe[a\\|b]` |" in md
    assert "| 2 | call | 1.2s | ```tests/test_x.py::test_tick[a`b``c]``` |" in md


def test_summary_cli_handles_missing_or_corrupt_jsonl_gracefully(tmp_path: Path) -> None:
    missing_log = tmp_path / "does-not-exist.jsonl"
    out_summary = tmp_path / "step_summary.md"
    assert ci_timings.main(
        ["summary", "--log", str(missing_log), "--title", "Empty Job", "--github-step-summary", str(out_summary)]
    ) == 0
    assert "_No timed phases recorded._" in out_summary.read_text(encoding="utf-8")

    corrupt_log = tmp_path / "corrupt.jsonl"
    corrupt_log.write_text(
        "{bad json\n[1, 2, 3]\n" + json.dumps({"kind": "phase", "phase": "Valid", "seconds": 1.5, "exit_code": 0}) + "\n",
        encoding="utf-8",
    )
    out_summary2 = tmp_path / "step_summary2.md"
    assert ci_timings.main(
        ["summary", "--log", str(corrupt_log), "--title", "Partial", "--github-step-summary", str(out_summary2)]
    ) == 0
    text = out_summary2.read_text(encoding="utf-8")
    assert "| Valid | 1.5s | 100.0% | ok |" in text


def test_render_workflow_summary_computes_queue_execution_total_and_wall_clock() -> None:
    jobs = [
        {
            "name": "checks / checks",
            "created_at": "2026-12-25T10:00:00Z",
            "started_at": "2026-12-25T10:00:05Z",
            "completed_at": "2026-12-25T10:03:05Z",
            "conclusion": "success",
        },
        {
            "name": "windows-x64 / build",
            "created_at": "2026-12-25T10:03:06Z",
            "started_at": "2026-12-25T10:04:06Z",
            "completed_at": "2026-12-25T10:14:06Z",
            "conclusion": "success",
        },
        {
            "name": "Workflow timing summary",
            "created_at": "2026-12-25T10:14:07Z",
            "started_at": "2026-12-25T10:14:10Z",
            "completed_at": None,
            "status": "in_progress",
            "conclusion": None,
        },
        {
            "name": "release",
            "created_at": "2026-12-25T10:14:06Z",
            "started_at": None,
            "completed_at": None,
            "status": "completed",
            "conclusion": "skipped",
        },
        {
            "name": "queued-job",
            "created_at": "2026-12-25T10:14:06Z",
            "started_at": None,
            "completed_at": None,
            "status": "queued",
            "conclusion": None,
        },
    ]
    md = ci_timings.render_workflow_summary(jobs)
    assert "| checks / checks | 5.0s | 3m 00.0s | 3m 05.0s | success |" in md
    assert "| windows-x64 / build | 1m 00.0s | 10m 00.0s | 11m 00.0s | success |" in md
    assert "| Workflow timing summary | 3.0s | in progress | in progress | in_progress |" in md
    assert "| release | n/a | n/a | n/a | skipped |" in md
    assert "| queued-job | n/a | n/a | n/a | queued |" in md
    assert "| **Workflow wall-clock span** | | | **14m 10.0s** | |" in md


def test_publish_workflow_summary_fails_open_on_errors_and_writes_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary_file = tmp_path / "wf_summary.md"

    # Invalid repository or run_id fails open (returns 0, writes nothing)
    for bad_repo in ("not a repo!", "../admin", "owner/..", "./repo", "owner/."):
        assert ci_timings.publish_workflow_summary(repository=bad_repo, run_id=1, github_step_summary=summary_file) == 0
    assert ci_timings.publish_workflow_summary(repository="tphzz/sessionprep", run_id=0, github_step_summary=summary_file) == 0
    assert not summary_file.exists()

    # Missing token fails open
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert ci_timings.publish_workflow_summary(repository="tphzz/sessionprep", run_id=42, github_step_summary=summary_file) == 0
    assert not summary_file.exists()

    monkeypatch.setenv("GH_TOKEN", "dummy-token")

    # Timeout and non-zero exit fail open
    def _raise_timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="gh", timeout=60)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert ci_timings.publish_workflow_summary(repository="tphzz/sessionprep", run_id=42, github_step_summary=summary_file) == 0

    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess(args=["gh"], returncode=1, stdout="", stderr="err")
    )
    assert ci_timings.publish_workflow_summary(repository="tphzz/sessionprep", run_id=42, github_step_summary=summary_file) == 0

    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess(args=["gh"], returncode=0, stdout="{bad", stderr="")
    )
    assert ci_timings.publish_workflow_summary(repository="tphzz/sessionprep", run_id=42, github_step_summary=summary_file) == 0
    assert not summary_file.exists()

    # Paginated --slurp payload writes rendered summary
    payload = json.dumps(
        [
            {
                "jobs": [
                    {
                        "name": "checks",
                        "created_at": "2026-12-25T10:00:00Z",
                        "started_at": "2026-12-25T10:00:02Z",
                        "completed_at": "2026-12-25T10:02:02Z",
                        "conclusion": "success",
                    }
                ]
            }
        ]
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess(args=["gh"], returncode=0, stdout=payload, stderr="")
    )
    assert ci_timings.main(
        ["workflow-summary", "--repository", "tphzz/sessionprep", "--run-id", "42", "--github-step-summary", str(summary_file)]
    ) == 0
    rendered = summary_file.read_text(encoding="utf-8")
    assert "### Workflow Timing Summary" in rendered
    assert "| checks | 2.0s | 2m 00.0s | 2m 02.0s | success |" in rendered


def test_empty_command_exits_with_cli_usage_error(tmp_path: Path) -> None:
    log_path = tmp_path / "empty.jsonl"
    for subcommand in ("run", "nuitka", "pytest"):
        with pytest.raises(SystemExit) as exc_info:
            ci_timings.main([subcommand, "--log", str(log_path), "--phase", "Empty", "--"])
        assert exc_info.value.code == 2


def test_spawn_oserror_records_failed_phase_across_all_executors(tmp_path: Path) -> None:
    missing = str(tmp_path / "definitely-missing-binary-xyz")
    for idx, subcommand in enumerate(("run", "nuitka", "pytest")):
        log_path = tmp_path / f"missing_{idx}.jsonl"
        with pytest.raises(OSError):
            ci_timings.main([subcommand, "--log", str(log_path), "--phase", f"Missing {subcommand}", "--", missing])
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 1
        assert records[0]["kind"] == "phase" and records[0]["exit_code"] == 1


def test_nuitka_and_pytest_propagate_nonzero_exit_and_preserve_partial_telemetry(tmp_path: Path) -> None:
    failing_nuitka = tmp_path / "fail_nuitka.py"
    failing_nuitka.write_text(
        "\n".join(
            [
                "import sys",
                "print('[BUILD] Building target: CLI')",
                "print(\"Nuitka: Starting Python compilation with: Version '4.0'\")",
                "print('Nuitka: Completed Python level compilation and optimization.')",
                "sys.exit(3)",
            ]
        ),
        encoding="utf-8",
    )
    nuitka_log = tmp_path / "fail_nuitka.jsonl"
    assert ci_timings.main(
        ["nuitka", "--log", str(nuitka_log), "--phase", "Compile", "--", sys.executable, str(failing_nuitka)]
    ) == 3
    records = [json.loads(line) for line in nuitka_log.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in records] == ["phase", "nuitka"]
    assert records[0]["exit_code"] == 3
    assert records[1]["targets"][0]["python_s"] is not None
    assert records[1]["targets"][0]["scons_c_s"] is None

    failing_pytest = tmp_path / "fail_pytest.py"
    failing_pytest.write_text(
        "\n".join(
            [
                "import sys",
                "print('============================= slowest 15 durations =============================')",
                "print('1.10s call     tests/unit/test_fail.py::test_boom')",
                "print('=== 1 failed in 1.20s ===')",
                "sys.exit(1)",
            ]
        ),
        encoding="utf-8",
    )
    pytest_log = tmp_path / "fail_pytest.jsonl"
    assert ci_timings.main(
        ["pytest", "--log", str(pytest_log), "--phase", "Tests", "--", sys.executable, str(failing_pytest)]
    ) == 1
    pt_records = [json.loads(line) for line in pytest_log.read_text(encoding="utf-8").splitlines()]
    assert pt_records[0]["exit_code"] == 1
    assert pt_records[1]["tests"][0]["nodeid"] == "tests/unit/test_fail.py::test_boom"


def test_stream_interruption_terminates_child_and_still_logs_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time; print('ready', flush=True); time.sleep(30)\n", encoding="utf-8")
    log_path = tmp_path / "interrupted.jsonl"

    def _interrupt_on_output(text: str) -> None:
        if "ready" in text:
            raise KeyboardInterrupt

    monkeypatch.setattr(ci_timings, "_safe_stdout_write", _interrupt_on_output)
    with pytest.raises(KeyboardInterrupt):
        ci_timings.run_nuitka_phase(log_path=log_path, phase="Interrupted", command=[sys.executable, str(sleeper)])
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1 and records[0]["phase"] == "Interrupted" and records[0]["exit_code"] == 1


def test_summary_and_workflow_summary_fail_open_on_empty_or_unwritable_summary_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "corrupt_fields.jsonl"
    log_path.write_text(
        json.dumps({"kind": "phase", "phase": "Bad fields", "seconds": "oops", "exit_code": "bad"}) + "\n",
        encoding="utf-8",
    )
    # Empty --github-step-summary "" must not open "." or raise PermissionError / IsADirectoryError
    assert ci_timings.main(["summary", "--log", str(log_path), "--title", "Resilient", "--github-step-summary", ""]) == 0
    # Passing a directory path triggers OSError inside write_summary() and must still fail open
    assert ci_timings.main(
        ["summary", "--log", str(log_path), "--title", "Dir target", "--github-step-summary", str(tmp_path)]
    ) == 0

    monkeypatch.setenv("GH_TOKEN", "dummy-token")
    payload = json.dumps([{"jobs": [{"name": "checks", "status": "completed", "conclusion": "success"}]}])
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess(args=["gh"], returncode=0, stdout=payload, stderr="")
    )
    assert ci_timings.main(
        ["workflow-summary", "--repository", "tphzz/sessionprep", "--run-id", "7", "--github-step-summary", ""]
    ) == 0
    assert ci_timings.main(
        ["workflow-summary", "--repository", "tphzz/sessionprep", "--run-id", "7", "--github-step-summary", str(tmp_path)]
    ) == 0
