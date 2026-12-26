from pathlib import Path

import json
import yaml
import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_manual_entrypoints_and_checkbox_defaults():
    for name in ("build-nuitka.yml", "build-windows-x64.yml", "build-windows-arm64.yml",
                 "build-linux-x64.yml", "build-linux-arm64.yml", "build-macos.yml"):
        workflow = load(name)
        assert set(workflow["on"]) == {"workflow_dispatch"}
        inputs = workflow["on"]["workflow_dispatch"]["inputs"]
        assert inputs["debug"]["type"] == "boolean" and inputs["debug"]["default"] is False
        if name in ("build-nuitka.yml", "build-macos.yml"):
            assert inputs["notarize_macos"]["default"] is False
        assert workflow["concurrency"]["cancel-in-progress"] is False
        assert workflow["concurrency"]["queue"] == "max"


def test_all_platforms_preserves_hardware_lanes_and_release_join():
    assert not (WORKFLOWS / "93-windows-bundle.yml").exists()
    jobs = load("build-nuitka.yml")["jobs"]
    assert "windows-installer" not in jobs
    assert "linux-x64" in jobs["windows-x64"]["needs"]
    assert "linux-arm64" in jobs["windows-arm64"]["needs"]
    assert "windows-arm64" in jobs["macos"]["needs"]
    assert set(jobs["release"]["needs"]) == {
        "checks", "linux-x64", "windows-x64", "linux-arm64", "windows-arm64", "macos",
    }
    assert "!inputs.debug" in jobs["release"]["if"]
    assert jobs["release"]["permissions"]["contents"] == "write"
    publish_step = next(
        step for step in jobs["release"]["steps"]
        if "publish-draft-release.sh" in step.get("run", "")
    )
    assert "--upload-concurrency 2" in publish_step["run"]


def test_only_all_platforms_can_publish():
    for path in WORKFLOWS.glob("*.yml"):
        workflow = load(path.name)
        if path.name != "build-nuitka.yml":
            assert workflow["permissions"]["contents"] == "read"
            assert "publish-draft-release" not in path.read_text()
            for job in workflow["jobs"].values():
                assert job.get("permissions", {}).get("contents") != "write"


def test_check_job_collects_offline_integration_without_live_hardware():
    checks = load("90-build-checks.yml")["jobs"]["checks"]["steps"]
    command, = [line for step in checks for line in step.get("run", "").splitlines() if " pytest " in line]
    import shlex
    arguments = shlex.split(command)
    assert arguments[arguments.index("-m") + 1] == "not ptsl_live"
    assert not any(arg.startswith("tests/") for arg in arguments)
    assert "-rs" in arguments and any(arg.startswith("--durations=") for arg in arguments)


@pytest.mark.parametrize("workflow", ["91-build-platform.yml", "92-build-macos.yml"])
def test_native_smoke_runs_on_packaged_payload_before_artifact_upload(workflow):
    _, builds = native_build_steps(workflow)
    assert builds
    for step in builds:
        script = step["run"]
        assert script.index("build.py compile") < script.index("build.py package") < script.index("smoke.py native")


def test_resource_locks_are_shared_and_never_cancel_running_work():
    for name in ("90-build-checks.yml", "91-build-platform.yml", "92-build-macos.yml"):
        for job in load(name)["jobs"].values():
            lock = job["concurrency"]
            assert lock["queue"] == "max" and lock["cancel-in-progress"] is False
            assert "github.ref" not in lock["group"] and "github.workflow" not in lock["group"]
            if job["runs-on"] == "${{ fromJSON(inputs.runner_labels) }}":
                callers = [j for path in WORKFLOWS.glob("*.yml") for j in load(path.name)["jobs"].values()
                           if j.get("uses", "").endswith("91-build-platform.yml")]
                assert callers
                for caller in callers:
                    assert json.loads(caller["with"]["runner_labels"])[0] == "self-hosted"
                    expected = "sessionprep-apple-silicon-host" if caller["with"]["platform"].endswith("arm64") else "sessionprep-x64-host"
                    assert caller["with"]["resource_group"] == expected
            else:
                assert job["runs-on"][0] == "self-hosted"


def test_no_certificate_import_or_tag_forced_notarization():
    content = (WORKFLOWS / "92-build-macos.yml").read_text()
    assert "notarize_macos" in content
    assert "import-codesign-certs" not in content and "P12_BASE64" not in content
    assert "github.ref_type" not in content


def test_runner_context_is_only_used_after_job_is_scheduled():
    for path in WORKFLOWS.glob("*.yml"):
        for job in load(path.name)["jobs"].values():
            assert all("runner." not in str(value) for value in job.get("env", {}).values())


def test_windows_native_python_validation_precedes_uv_and_exports():
    steps = next(iter(load("91-build-platform.yml")["jobs"].values()))["steps"]
    index, step = next((i, step) for i, step in enumerate(steps)
                       if step.get("name") == "Verify native Windows Python and expose Git Bash")
    script = step["run"]
    assert "windows_python.ps1" in script
    assert "Find-SessionPrepPython" in script
    assert script.index("Find-SessionPrepPython") < script.index('"CI_PYTHON=$python"')
    assert index < next(i for i, step in enumerate(steps) if step.get("name") == "Set up uv")



def test_windows_python_powershell_guard_rejects_wrong_arch_before_export(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    import sysconfig
    import pytest
    powershell = shutil.which("powershell.exe")
    if sys.platform != "win32" or powershell is None:
        pytest.skip("Native PowerShell verification requires Windows")
    native = {"win-amd64": "win-x64", "win-arm64": "win-arm64"}.get(sysconfig.get_platform())
    if native is None:
        pytest.skip("Native PowerShell verification requires 64-bit Windows Python")
    source = tmp_path / "source [literal]"
    (source / "packaging/github").mkdir(parents=True)
    shutil.copy2(ROOT / "build_conf.py", source)
    shutil.copy2(ROOT / "packaging/github/windows_python.ps1", source / "packaging/github")
    for target in ("win-x64", "win-arm64"):
        succeeds = target == native
        steps = next(iter(load("91-build-platform.yml")["jobs"].values()))["steps"]
        script = next(step["run"] for step in steps
                      if step.get("name") == "Verify native Windows Python and expose Git Bash")
        script = script.split("$git =", 1)[0]
        destination = tmp_path / (target + ".env")
        environment = dict(os.environ, SOURCE_DIR=source.name, BUILD_PLATFORM=target,
                           CI_PYTHON=sys.executable, GITHUB_ENV=str(destination),
                           PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", script],
                                env=environment, cwd=tmp_path, text=True, capture_output=True)
        assert (result.returncode == 0) is succeeds, result.stdout + result.stderr
        if succeeds:
            assert "CI_PYTHON=" + sys.executable in destination.read_text(encoding="utf-8-sig")
        else:
            assert not destination.exists()
            assert target in result.stdout + result.stderr


def test_platform_builds_are_gui_only_and_split_windows_signing_kits():
    import fnmatch

    for name in ("91-build-platform.yml", "92-build-macos.yml"):
        _, builds = native_build_steps(name)
        assert builds
        for step in builds:
            assert "--extra cli" not in step["run"]
            assert "--extra gui" in step["run"]

    steps = load("91-build-platform.yml")["jobs"]["build"]["steps"]
    build_step = next(step for step in steps if "build.py package" in step.get("run", ""))
    assert "--kit-output signing-kit" in build_step["run"]

    kit_upload = next(step for step in steps if step.get("name") == "Upload Windows signing kit")
    assert "runner.os == 'Windows'" in kit_upload["if"]
    assert kit_upload["with"]["path"].endswith("/signing-kit")
    # Signing kit artifact names must NOT match release download glob `sessionprep-*-release`.
    for platform in ("win-x64", "win-arm64"):
        kit_name = f"sessionprep-{platform}-release-signing-kit"
        assert not fnmatch.fnmatch(kit_name, "sessionprep-*-release")
        assert fnmatch.fnmatch(f"sessionprep-{platform}-release", "sessionprep-*-release")


# ── Build caching ───────────────────────────────────────────────────────────

def native_build_steps(name):
    job = next(iter(load(name)["jobs"].values()))
    return job, [step for step in job["steps"] if "build.py compile" in step.get("run", "")]


@pytest.mark.parametrize("name", ["91-build-platform.yml", "92-build-macos.yml"])
def test_native_builds_reuse_stable_folders_so_compiler_caches_hit(name):
    """Compiler caches key on absolute paths; run-scoped folders made every compile a miss."""
    job, builds = native_build_steps(name)
    assert builds
    folders = [job["env"]["SOURCE_DIR"]] + [step["env"].get("SOURCE_DIR", "") for step in builds]
    environments = [step["env"]["UV_PROJECT_ENVIRONMENT"] for step in builds]
    for value in folders + environments:
        assert "run_id" not in value and "run_attempt" not in value and "runner.temp" not in value
    assert all(value.startswith("${{ github.workspace }}/env-") for value in environments)
    assert len(set(environments)) == len(environments)          # one environment per architecture
    for step in job["steps"]:
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"].get("clean", True) is True        # stale outputs are removed
        assert not step.get("name", "").startswith("Clean only run-owned")


def test_self_hosted_builds_keep_caches_local():
    for path in WORKFLOWS.glob("*.yml"):
        for job in load(path.name)["jobs"].values():
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                assert not uses.startswith("actions/cache@"), path.name
                if uses.startswith("astral-sh/setup-uv@"):
                    # Saving the remote uv cache prunes downloaded wheels locally.
                    assert step["with"]["enable-cache"] is False, path.name


def test_logicxkit_package_data_excludes_swift_and_macos_signing_relocates_data():
    import build_conf

    assert set(build_conf.TARGETS) == {"gui"}
    entries = build_conf.TARGETS["gui"]["nuitka_include_package_data"]
    assert "logicxkit" not in entries
    assert "logicxkit:*.slot" in entries and "logicxkit:*.json" in entries

    sign_script = (ROOT / "packaging" / "macos" / "appbundle-sign.sh").read_text(encoding="utf-8")
    assert "$macos_dir/sessionpreplib/res" in sign_script
    assert '[ ! -e "$resources_dir/sessionpreplib/res" ]' in sign_script
    assert "../../Resources/sessionpreplib/res" in sign_script
    assert "$macos_dir/logicxkit/data" in sign_script
    assert '[ ! -e "$resources_dir/logicxkit/data" ]' in sign_script
    assert "../../Resources/logicxkit/data" in sign_script
    assert 'file -b -- "$binary"' in sign_script
    assert "*Mach-O*" in sign_script


# ── CI timing transparency & build speedups ─────────────────────────────────

def test_all_ci_jobs_record_step_scoped_timing_logs_and_publish_summaries():
    targets = [
        ("90-build-checks.yml", "checks", False),
        ("91-build-platform.yml", "build", True),
        ("92-build-macos.yml", "macos", False),
        ("build-nuitka.yml", "release", False),
    ]
    for filename, job_name, needs_cygpath in targets:
        steps = load(filename)["jobs"][job_name]["steps"]
        cfg_idx, cfg_step = next(
            (i, s) for i, s in enumerate(steps) if s.get("name") == "Configure timing log"
        )
        assert "SESSIONPREP_TIMING_LOG=" in cfg_step["run"]
        assert "GITHUB_ENV" in cfg_step["run"]
        if needs_cygpath:
            assert "cygpath -m" in cfg_step["run"]

        pub_idx, pub_step = next(
            (i, s) for i, s in enumerate(steps) if s.get("name") == "Publish timing summary"
        )
        assert pub_idx > cfg_idx
        assert "always()" in pub_step["if"] and "env.SESSIONPREP_TIMING_LOG != ''" in pub_step["if"]
        assert "trap 'rm -f \"$SESSIONPREP_TIMING_LOG\"' EXIT" in pub_step["run"]
        assert "ci_timings.py" in pub_step["run"] and " summary " in pub_step["run"]
        assert '"${GITHUB_STEP_SUMMARY:-}"' in pub_step["run"]
        assert '|| echo "::warning::' in pub_step["run"]
        assert "${{ inputs." not in pub_step["run"]


def test_windows_native_build_enables_clcache_direct_mode():
    _, builds = native_build_steps("91-build-platform.yml")
    assert len(builds) == 1
    script = builds[0]["run"]
    win_guard = 'if [[ "${RUNNER_OS:-}" == "Windows" ]]; then'
    assert win_guard in script
    guard_block = script.split(win_guard, 1)[1].split("fi", 1)[0]
    assert "export CLCACHE_NODIRECT=0" in guard_block
    assert "export CLCACHE_OBJECT_CACHE_TIMEOUT_MS=60000" in guard_block
    assert "ci_timings.py nuitka" in script
    assert script.index(win_guard) < script.index("ci_timings.py nuitka")


def test_checks_workflow_runs_pytest_in_parallel_with_bounded_workers():
    import shlex

    checks = load("90-build-checks.yml")["jobs"]["checks"]["steps"]
    command, = [line for step in checks for line in step.get("run", "").splitlines() if " pytest " in line]
    arguments = shlex.split(command)
    assert "packaging/github/ci_timings.py" in arguments
    assert arguments[arguments.index("-n") + 1] == "auto"
    assert "--maxprocesses=4" in arguments
    assert arguments[arguments.index("--dist") + 1] == "worksteal"
    assert "--durations=15" in arguments


def test_workflow_summary_job_is_read_only_non_blocking_and_cleans_up():
    jobs = load("build-nuitka.yml")["jobs"]
    summary = jobs["workflow-summary"]
    assert "!cancelled()" in summary["if"]
    expected_needs = {
        "checks", "linux-x64", "windows-x64", "linux-arm64",
        "windows-arm64", "macos", "release",
    }
    assert set(summary["needs"]) == expected_needs
    assert summary["permissions"] == {"actions": "read", "contents": "read"}
    assert summary["concurrency"]["cancel-in-progress"] is False
    assert summary["concurrency"]["queue"] == "max"
    steps = summary["steps"]
    assert any(s.get("uses", "").startswith("actions/setup-python@") for s in steps)
    pub = next(s for s in steps if s.get("name") == "Publish workflow timing summary")
    assert "ci_timings.py" in pub["run"] and "workflow-summary" in pub["run"]
    assert '"${GITHUB_STEP_SUMMARY:-}"' in pub["run"]
    assert '|| echo "::warning::' in pub["run"]
    assert pub["env"]["GH_TOKEN"] == "${{ github.token }}"
    cleanup = next(s for s in steps if s.get("name") == "Clean only run-owned workspace")
    assert "always()" in cleanup["if"]

