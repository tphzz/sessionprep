"""Measure CI phase durations, Nuitka sub-phases, compiler cache stats, pytest hotspots, and workflow timings."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

_REPOSITORY_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_PYTEST_DURATIONS_HEADER_RE = re.compile(r"^\s*=+\s+slowest(?:\s+\d+)?\s+durations\s+=+\s*$", re.IGNORECASE)
_PYTEST_DURATION_LINE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)s\s+(setup|call|teardown)\s+(.+?)\s*$")
_BUILD_TARGET_RE = re.compile(r"\[BUILD\]\s+Building target:\s+([A-Za-z0-9_-]+)")
_NUITKA_LINK_RE = re.compile(r"Nuitka-Scons:\s+Backend C linking(?:\s+with (\d+) files)?")
_NUITKA_CLCACHE_RE = re.compile(
    r"Nuitka-Scons:\s+Compiled (\d+) C files using clcache with (\d+) cache hits and (\d+) cache misses\."
)
_NUITKA_CCACHE_HIT_RE = re.compile(r"Nuitka-Scons:\s+Cached C files \(using ccache\) with result 'cache hit':\s*(\d+)")
_NUITKA_CCACHE_MISS_RE = re.compile(
    r"Nuitka-Scons:\s+Cached C files \(using ccache\) with result 'cache miss':\s*(\d+)"
)


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _safe_stdout_write(text: str) -> None:
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        safe = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        sys.stdout.write(safe)
    sys.stdout.flush()


def format_duration(seconds: float) -> str:
    value = max(0.0, float(seconds))
    if value < 60.0:
        return f"{value:.1f}s"
    minutes, remainder = divmod(value, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m {remainder:04.1f}s"
    hours, rem_minutes = divmod(int(minutes), 60)
    return f"{hours}h {rem_minutes:02d}m {remainder:04.1f}s"


def _resolve_command(command: Sequence[str]) -> list[str]:
    if not command:
        raise ValueError("command must not be empty")
    resolved = list(command)
    executable = resolved[0]
    if os.name == "nt" or (os.sep not in executable and "/" not in executable):
        found = shutil.which(executable)
        if found:
            resolved[0] = found
    return resolved


def _optional_path(raw: str) -> Path | None:
    stripped = raw.strip()
    return Path(stripped) if stripped else None


def _is_valid_repository(repository: str) -> bool:
    if not _REPOSITORY_RE.fullmatch(repository):
        return False
    owner, repo = repository.split("/", 1)
    return owner not in {".", ".."} and repo not in {".", ".."}


def _unbuffered_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _append_record(log_path: Path, record: Mapping[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(record), sort_keys=True) + "\n")


def _load_records(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _code_span(value: str) -> str:
    escaped = _escape_cell(value)
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", escaped)), default=0)
    fence = "`" * (longest + 1)
    needs_pad = escaped.startswith(("`", " ")) or escaped.endswith(("`", " "))
    return f"{fence} {escaped} {fence}" if needs_pad else f"{fence}{escaped}{fence}"


def _safe_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def _safe_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _stream_command(resolved: list[str], on_line: Callable[[str, float], None]) -> int:
    process = subprocess.Popen(
        resolved,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=_unbuffered_env(),
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            _safe_stdout_write(line)
            on_line(line, time.monotonic())
        process.stdout.close()
        return process.wait()
    except BaseException:
        if process.stdout is not None:
            process.stdout.close()
        _terminate_process(process)
        raise


def run_phase(
    *,
    log_path: Path,
    phase: str,
    command: Sequence[str],
    group: bool = False,
) -> int:
    resolved = _resolve_command(command)
    if group:
        _safe_stdout_write(f"::group::{phase}\n")
    start = time.monotonic()
    returncode = 1
    try:
        completed = subprocess.run(resolved, env=_unbuffered_env(), check=False)
        returncode = completed.returncode
    finally:
        elapsed = time.monotonic() - start
        if group:
            _safe_stdout_write("::endgroup::\n")
        _safe_stdout_write(f"[timing] {phase}: {format_duration(elapsed)} (exit {returncode})\n")
        _append_record(
            log_path,
            {"kind": "phase", "phase": phase, "seconds": round(elapsed, 3), "exit_code": returncode},
        )
    return returncode


@dataclass
class _NuitkaTargetTrace:
    target: str
    started_at: float
    marks: dict[str, float] = field(default_factory=dict)
    c_files: int = 0
    cache_tool: str = ""
    cache_mode: str = ""
    cache_hits: int = 0
    cache_misses: int = 0

    def to_subphase_dict(self, fallback_end: float) -> dict[str, Any]:
        t_start = self.started_at
        t_py = self.marks.get("py_done")
        t_dc = self.marks.get("data_composer")
        t_sc = self.marks.get("scons_start")
        t_lk = self.marks.get("link_start")
        t_end = self.marks.get("done", fallback_end)

        def _delta(a: float | None, b: float | None) -> float | None:
            if a is None or b is None:
                return None
            return round(max(0.0, b - a), 3)

        return {
            "target": self.target,
            "python_s": _delta(t_start, t_py),
            "codegen_s": _delta(t_py, t_dc),
            "data_composer_s": _delta(t_dc, t_sc),
            "scons_c_s": _delta(t_sc, t_lk),
            "link_bundle_s": _delta(t_lk, t_end),
            "total_s": round(max(0.0, t_end - t_start), 3),
            "c_files": self.c_files,
        }

    def to_cache_dict(self) -> dict[str, Any] | None:
        if not self.cache_tool:
            return None
        return {
            "target": self.target,
            "tool": self.cache_tool,
            "mode": self.cache_mode,
            "hits": self.cache_hits,
            "misses": self.cache_misses,
        }


class _NuitkaStreamTracker:
    """Parse Nuitka milestone lines and compiler cache stats from a live output stream."""

    def __init__(self, *, clcache_nodirect: str | None) -> None:
        self._clcache_mode = "direct" if clcache_nodirect == "0" else "nodirect"
        self._pending_target: str | None = None
        self.targets: list[_NuitkaTargetTrace] = []
        self._active: _NuitkaTargetTrace | None = None

    def _next_target_label(self) -> str:
        if self._pending_target:
            label = self._pending_target
            self._pending_target = None
            return label
        return f"target-{len(self.targets) + 1}"

    def _handle_cache_line(self, line: str) -> None:
        if self._active is None:
            return
        m_cl = _NUITKA_CLCACHE_RE.search(line)
        if m_cl:
            self._active.c_files = int(m_cl.group(1))
            self._active.cache_tool = "clcache"
            self._active.cache_mode = self._clcache_mode
            self._active.cache_hits = int(m_cl.group(2))
            self._active.cache_misses = int(m_cl.group(3))
            return
        m_hit = _NUITKA_CCACHE_HIT_RE.search(line)
        if m_hit:
            self._active.cache_tool = "ccache"
            self._active.cache_mode = "direct"
            self._active.cache_hits = int(m_hit.group(1))
            return
        m_miss = _NUITKA_CCACHE_MISS_RE.search(line)
        if m_miss:
            self._active.cache_tool = "ccache"
            self._active.cache_mode = "direct"
            self._active.cache_misses = int(m_miss.group(1))

    def feed(self, line: str, now: float) -> None:
        m_tgt = _BUILD_TARGET_RE.search(line)
        if m_tgt:
            self._pending_target = m_tgt.group(1).upper()
            return
        if "Nuitka: Starting Python compilation with:" in line:
            trace = _NuitkaTargetTrace(target=self._next_target_label(), started_at=now)
            self.targets.append(trace)
            self._active = trace
            return
        if self._active is None:
            return
        if "Nuitka: Completed Python level compilation and optimization." in line:
            self._active.marks["py_done"] = now
        elif "Nuitka: Running data composer tool" in line:
            self._active.marks["data_composer"] = now
        elif "Nuitka: Running C compilation via Scons." in line:
            self._active.marks["scons_start"] = now
        elif "Nuitka: Successfully created" in line:
            self._active.marks["done"] = now
        else:
            m_lk = _NUITKA_LINK_RE.search(line)
            if m_lk:
                self._active.marks["link_start"] = now
                if m_lk.group(1):
                    self._active.c_files = int(m_lk.group(1))
            else:
                self._handle_cache_line(line)


def run_nuitka_phase(
    *,
    log_path: Path,
    phase: str,
    command: Sequence[str],
) -> int:
    resolved = _resolve_command(command)
    tracker = _NuitkaStreamTracker(clcache_nodirect=os.environ.get("CLCACHE_NODIRECT"))
    start = time.monotonic()
    returncode = 1
    try:
        returncode = _stream_command(resolved, tracker.feed)
    finally:
        end = time.monotonic()
        elapsed = end - start
        _safe_stdout_write(f"[timing] {phase}: {format_duration(elapsed)} (exit {returncode})\n")
        _append_record(
            log_path,
            {"kind": "phase", "phase": phase, "seconds": round(elapsed, 3), "exit_code": returncode},
        )
        if tracker.targets:
            subphases = [t.to_subphase_dict(end) for t in tracker.targets]
            _append_record(log_path, {"kind": "nuitka", "phase": phase, "targets": subphases})
            caches = [c for t in tracker.targets if (c := t.to_cache_dict()) is not None]
            if caches:
                _append_record(log_path, {"kind": "compiler_cache", "phase": phase, "targets": caches})
    return returncode


def parse_pytest_durations(lines: Sequence[str], *, top: int = 15) -> list[dict[str, Any]]:
    in_section = False
    entries: list[dict[str, Any]] = []
    for raw in lines:
        stripped = raw.strip()
        if _PYTEST_DURATIONS_HEADER_RE.match(stripped):
            in_section = True
            entries = []
            continue
        if not in_section:
            continue
        if stripped.startswith("="):
            in_section = False
            continue
        if not stripped:
            if entries:
                in_section = False
            continue
        match = _PYTEST_DURATION_LINE_RE.match(raw)
        if match:
            entries.append(
                {
                    "seconds": round(float(match.group(1)), 3),
                    "stage": match.group(2),
                    "nodeid": match.group(3),
                }
            )
    entries.sort(key=lambda item: (-float(item["seconds"]), str(item["nodeid"])))
    return entries[: max(0, top)]


def run_pytest_phase(
    *,
    log_path: Path,
    phase: str,
    command: Sequence[str],
    top: int = 15,
) -> int:
    resolved = _resolve_command(command)
    captured: list[str] = []
    start = time.monotonic()
    returncode = 1
    try:
        returncode = _stream_command(resolved, lambda line, _now: captured.append(line))
    finally:
        elapsed = time.monotonic() - start
        slowest = parse_pytest_durations(captured, top=top)
        _safe_stdout_write(f"[timing] {phase}: {format_duration(elapsed)} (exit {returncode})\n")
        _append_record(
            log_path,
            {"kind": "phase", "phase": phase, "seconds": round(elapsed, 3), "exit_code": returncode},
        )
        if slowest:
            _append_record(log_path, {"kind": "pytest_slowest", "phase": phase, "tests": slowest})
    return returncode


def _render_phases_section(records: Sequence[Mapping[str, Any]]) -> list[str]:
    phases = [r for r in records if r.get("kind") == "phase"]
    if not phases:
        return ["_No timed phases recorded._", ""]
    total_s = sum(_safe_float(r.get("seconds")) for r in phases)
    lines = ["| Phase | Duration | Share | Status |", "|---|---:|---:|---|"]
    for rec in phases:
        name = _escape_cell(str(rec.get("phase", "unknown")))
        sec = _safe_float(rec.get("seconds"))
        share = (100.0 * sec / total_s) if total_s > 0.0 else 0.0
        code = _safe_int(rec.get("exit_code"))
        status = "ok" if code == 0 else f"failed ({code})"
        lines.append(f"| {name} | {format_duration(sec)} | {share:.1f}% | {status} |")
    lines.append(f"| **Measured total** | **{format_duration(total_s)}** | **100.0%** | |")
    lines.append("")
    return lines


def _fmt_opt_dur(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return format_duration(float(value))


def _render_nuitka_sections(records: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for rec in records:
        if rec.get("kind") != "nuitka":
            continue
        targets = rec.get("targets")
        if not isinstance(targets, list) or not targets:
            continue
        phase = _escape_cell(str(rec.get("phase", "Nuitka")))
        lines.extend(
            [
                f"#### Nuitka Sub-Phases — {phase}",
                "",
                "| Target | Python compile | C codegen | Data composer | SCons C compile | Link & bundle | Total |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in targets:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"| {_escape_cell(str(item.get('target', 'unknown')))} "
                f"| {_fmt_opt_dur(item.get('python_s'))} "
                f"| {_fmt_opt_dur(item.get('codegen_s'))} "
                f"| {_fmt_opt_dur(item.get('data_composer_s'))} "
                f"| {_fmt_opt_dur(item.get('scons_c_s'))} "
                f"| {_fmt_opt_dur(item.get('link_bundle_s'))} "
                f"| {_fmt_opt_dur(item.get('total_s'))} |"
            )
        lines.append("")
    return lines


def _render_cache_sections(records: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for rec in records:
        if rec.get("kind") != "compiler_cache":
            continue
        targets = rec.get("targets")
        if not isinstance(targets, list) or not targets:
            continue
        phase = _escape_cell(str(rec.get("phase", "Compiler cache")))
        lines.extend(
            [
                f"#### Compiler Cache — {phase}",
                "",
                "| Target | Tool | Mode | Hits | Misses | Hit rate |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        tot_h = tot_m = 0
        for item in targets:
            if not isinstance(item, dict):
                continue
            hits = _safe_int(item.get("hits"))
            misses = _safe_int(item.get("misses"))
            tot_h += hits
            tot_m += misses
            denom = hits + misses
            rate = f"{(100.0 * hits / denom):.1f}%" if denom else "n/a"
            lines.append(
                f"| {_escape_cell(str(item.get('target', 'unknown')))} "
                f"| {_escape_cell(str(item.get('tool', 'unknown')))} "
                f"| {_escape_cell(str(item.get('mode', 'n/a')))} "
                f"| {hits} | {misses} | {rate} |"
            )
        if len(targets) > 1:
            denom = tot_h + tot_m
            rate = f"{(100.0 * tot_h / denom):.1f}%" if denom else "n/a"
            lines.append(f"| **Total** | | | **{tot_h}** | **{tot_m}** | **{rate}** |")
        lines.append("")
    return lines


def _render_pytest_sections(records: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for rec in records:
        if rec.get("kind") != "pytest_slowest":
            continue
        tests = rec.get("tests")
        if not isinstance(tests, list) or not tests:
            continue
        phase = _escape_cell(str(rec.get("phase", "pytest")))
        lines.extend(
            [
                f"#### Slowest Pytest Durations — {phase}",
                "",
                "| # | Stage | Duration | Test |",
                "|---:|---|---:|---|",
            ]
        )
        for idx, item in enumerate(tests, start=1):
            if not isinstance(item, dict):
                continue
            sec = _safe_float(item.get("seconds"))
            stage = _escape_cell(str(item.get("stage", "")))
            nodeid = _code_span(str(item.get("nodeid", "")))
            lines.append(f"| {idx} | {stage} | {format_duration(sec)} | {nodeid} |")
        lines.append("")
    return lines


def render_job_summary(records: Sequence[Mapping[str, Any]], *, title: str) -> str:
    lines = [f"### {title}", ""]
    lines.extend(_render_phases_section(records))
    lines.extend(_render_nuitka_sections(records))
    lines.extend(_render_cache_sections(records))
    lines.extend(_render_pytest_sections(records))
    return "\n".join(lines).rstrip() + "\n"


def _parse_iso_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def render_workflow_summary(jobs: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "### Workflow Timing Summary",
        "",
        "| Job | Queue | Execution | Total | Conclusion |",
        "|---|---:|---:|---:|---|",
    ]
    earliest: datetime | None = None
    latest: datetime | None = None
    for job in jobs:
        name = _escape_cell(str(job.get("name", "unknown")))
        created = _parse_iso_timestamp(job.get("created_at"))
        started = _parse_iso_timestamp(job.get("started_at"))
        completed = _parse_iso_timestamp(job.get("completed_at"))
        if created is not None and (earliest is None or created < earliest):
            earliest = created
        end_mark = completed or started
        if end_mark is not None and (latest is None or end_mark > latest):
            latest = end_mark
        queue_s = max(0.0, (started - created).total_seconds()) if (created and started) else None
        exec_s = max(0.0, (completed - started).total_seconds()) if (started and completed) else None
        total_s = ((queue_s or 0.0) + exec_s) if exec_s is not None else None
        fallback = "in progress" if job.get("status") == "in_progress" and completed is None else "n/a"
        conclusion = str(job.get("conclusion") or job.get("status") or "unknown")
        lines.append(
            f"| {name} "
            f"| {format_duration(queue_s) if queue_s is not None else 'n/a'} "
            f"| {format_duration(exec_s) if exec_s is not None else fallback} "
            f"| {format_duration(total_s) if total_s is not None else fallback} "
            f"| {_escape_cell(conclusion)} |"
        )
    if earliest is not None and latest is not None:
        span = format_duration(max(0.0, (latest - earliest).total_seconds()))
        lines.append(f"| **Workflow wall-clock span** | | | **{span}** | |")
    lines.append("")
    return "\n".join(lines)


def write_summary(path: Path | None, markdown: str) -> None:
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(markdown)
                if not markdown.endswith("\n\n"):
                    stream.write("\n")
        except OSError as error:
            print(f"[timing] summary write skipped: {type(error).__name__}", file=sys.stderr)
    _safe_stdout_write(markdown if markdown.endswith("\n") else markdown + "\n")


def publish_workflow_summary(
    *,
    repository: str,
    run_id: int,
    github_step_summary: Path | None,
) -> int:
    if not _is_valid_repository(repository) or run_id <= 0:
        print("[timing] workflow-summary skipped: invalid repository or run ID", file=sys.stderr)
        return 0
    if not (os.environ.get("GH_TOKEN", "").strip() or os.environ.get("GITHUB_TOKEN", "").strip()):
        print("[timing] workflow-summary skipped: no GitHub token available", file=sys.stderr)
        return 0
    command = [
        "gh", "api", f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100",
        "--hostname", "github.com", "--paginate", "--slurp",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"[timing] workflow-summary skipped: {type(error).__name__}", file=sys.stderr)
        return 0
    if completed.returncode != 0 or not completed.stdout.strip():
        print(f"[timing] workflow-summary skipped: gh api exited {completed.returncode}", file=sys.stderr)
        return 0
    try:
        pages = json.loads(completed.stdout)
    except json.JSONDecodeError:
        print("[timing] workflow-summary skipped: malformed JSON from GitHub", file=sys.stderr)
        return 0
    jobs = [
        item
        for page in (pages if isinstance(pages, list) else [])
        if isinstance(page, dict) and isinstance(page.get("jobs"), list)
        for item in page["jobs"]
        if isinstance(item, dict)
    ]
    if jobs:
        write_summary(github_step_summary, render_workflow_summary(jobs))
    return 0


def _strip_separator(command: Sequence[str]) -> list[str]:
    values = list(command)
    return values[1:] if values[:1] == ["--"] else values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    run_p = sub.add_parser("run", help="Time a command and log its duration")
    run_p.add_argument("--log", type=Path, required=True)
    run_p.add_argument("--phase", required=True)
    run_p.add_argument("--group", action="store_true")
    run_p.add_argument("command", nargs=argparse.REMAINDER)

    nuitka_p = sub.add_parser("nuitka", help="Time Nuitka compile and record sub-phases & cache stats")
    nuitka_p.add_argument("--log", type=Path, required=True)
    nuitka_p.add_argument("--phase", required=True)
    nuitka_p.add_argument("command", nargs=argparse.REMAINDER)

    pytest_p = sub.add_parser("pytest", help="Time pytest and record slowest test durations")
    pytest_p.add_argument("--log", type=Path, required=True)
    pytest_p.add_argument("--phase", required=True)
    pytest_p.add_argument("--top", type=int, default=15)
    pytest_p.add_argument("command", nargs=argparse.REMAINDER)

    sum_p = sub.add_parser("summary", help="Render per-job Markdown timing summary")
    sum_p.add_argument("--log", type=Path, required=True)
    sum_p.add_argument("--title", required=True)
    sum_p.add_argument("--github-step-summary", type=_optional_path)

    wf_p = sub.add_parser("workflow-summary", help="Render run-wide job timings from the GitHub API")
    wf_p.add_argument("--repository", required=True)
    wf_p.add_argument("--run-id", type=int, required=True)
    wf_p.add_argument("--github-step-summary", type=_optional_path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.subcommand in {"run", "nuitka", "pytest"}:
        command = _strip_separator(args.command)
        if not command:
            parser.error("command must not be empty")
        if args.subcommand == "run":
            return run_phase(log_path=args.log, phase=args.phase, command=command, group=args.group)
        if args.subcommand == "nuitka":
            return run_nuitka_phase(log_path=args.log, phase=args.phase, command=command)
        return run_pytest_phase(log_path=args.log, phase=args.phase, command=command, top=args.top)
    if args.subcommand == "summary":
        write_summary(args.github_step_summary, render_job_summary(_load_records(args.log), title=args.title))
        return 0
    return publish_workflow_summary(
        repository=args.repository, run_id=args.run_id, github_step_summary=args.github_step_summary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
