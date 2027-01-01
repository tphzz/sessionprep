import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("windows_installer", ROOT / "packaging/windows/build_installer.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def _make_pe(machine: int) -> bytes:
    content = bytearray(132)
    content[:2] = b"MZ"
    content[60:64] = (100).to_bytes(4, "little")
    content[100:104] = b"PE\0\0"
    content[104:106] = machine.to_bytes(2, "little")
    return bytes(content)


def test_pe_machine_check_distinguishes_x64_and_arm64(tmp_path):
    binary = tmp_path / "program.exe"
    binary.write_bytes(_make_pe(0xAA64))
    installer.verify_pe(binary, "arm64")
    with pytest.raises(ValueError, match="architecture"):
        installer.verify_pe(binary, "x64")


@pytest.mark.parametrize("architecture", ["x64", "arm64"])
def test_inno_compiles_native_gui_only_definitions(tmp_path, architecture):
    if sys.platform != "win32":
        pytest.skip("Inno Setup compiler is only available on Windows")
    try:
        installer.resolve_iscc()
    except ValueError as error:
        if installer.os.environ.get("ISCC_PATH") or installer.os.environ.get("ISCC"):
            raise
        pytest.skip(str(error))
    stage = tmp_path / "kit"
    stage.mkdir()
    installer.copy_definitions(stage)
    target = stage / "dist_nuitka" / "sessionprep-gui.dist" / f"sessionprep-gui-win-{architecture}.exe"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"test fixture; never executed")
    output = tmp_path / "output"
    output.mkdir()
    installer.compile_installer(stage, output, "0.4.3", "win-" + architecture, "dist_nuitka")
    assert (output / f"sessionprep-0.4.3-win-{architecture}-setup.exe").is_file()


@pytest.mark.parametrize("architecture,machine", [("x64", 0x8664), ("arm64", 0xAA64)])
def test_single_mode_writes_stored_signing_kit_to_separate_kit_output(
    tmp_path, monkeypatch, architecture, machine
):
    fake_root = tmp_path / "repo"
    for rel in (
        "packaging/windows/sessionprep.iss",
        "packaging/windows/sessionprep-signed.iss",
        "packaging/windows/sessionprep-common.isinc",
        "sessionprepgui/res/sessionprep.ico",
    ):
        dest = fake_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"stub")
    gui_exe = fake_root / "dist_nuitka" / "sessionprep-gui.dist" / f"sessionprep-gui-win-{architecture}.exe"
    gui_exe.parent.mkdir(parents=True)
    gui_exe.write_bytes(_make_pe(machine))

    out_dir = tmp_path / "output"
    kit_dir = tmp_path / "signing-kit"

    def fake_compile(stage, output, version, suffix, payload_dir):
        assert suffix == f"win-{architecture}"
        assert payload_dir == "dist_nuitka"
        assert (stage / "dist_nuitka" / "sessionprep-gui.dist" / gui_exe.name).is_file()
        assert not (stage / "dist_nuitka" / "sessionprep.dist").exists()
        setup = output / f"sessionprep-{version}-{suffix}-setup.exe"
        setup.write_bytes(b"setup")

    monkeypatch.setattr(installer, "ROOT", fake_root)
    monkeypatch.setattr(installer, "resolve_iscc", lambda: str(tmp_path / "ISCC.exe"))
    monkeypatch.setattr(installer, "compile_installer", fake_compile)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_installer.py",
            "single",
            "--architecture",
            architecture,
            "--version",
            "0.4.3",
            "--sha",
            "a" * 40,
            "--configuration",
            "release",
            "--output",
            str(out_dir),
            "--kit-output",
            str(kit_dir),
        ],
    )
    installer.main()

    assert (out_dir / f"sessionprep-0.4.3-win-{architecture}-setup.exe").is_file()
    assert not (out_dir / f"sessionprep-0.4.3-win-{architecture}-innosetup-input.zip").exists()
    kit_zip = kit_dir / f"sessionprep-0.4.3-win-{architecture}-innosetup-input.zip"
    assert kit_zip.is_file()
    with zipfile.ZipFile(kit_zip) as archive:
        assert archive.infolist()
        assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())
        meta = json.loads(archive.read("innosetup-rebuild.json").decode("utf-8"))
        assert meta["architecture"] == architecture
        assert meta["configuration"] == "release"
        assert f"dist_nuitka/sessionprep-gui.dist/{gui_exe.name}" in archive.namelist()


@pytest.fixture
def inno_environment(tmp_path, monkeypatch):
    for name in ("ISCC_PATH", "ISCC", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Program Files x86"))
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    return tmp_path


def fake_compiler(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"compiler fixture; never executed")
    return path


@pytest.mark.parametrize("name", ["ISCC_PATH", "ISCC"])
def test_inno_explicit_path_precedes_path_and_discovery(inno_environment, monkeypatch, name):
    selected = fake_compiler(inno_environment / "custom compiler" / "ISCC.exe")
    other = fake_compiler(inno_environment / "other" / "ISCC.exe")
    monkeypatch.setenv(name, str(selected))
    monkeypatch.setattr(installer.shutil, "which", lambda command: str(other))
    if name == "ISCC_PATH":
        monkeypatch.setenv("ISCC", str(other))
    assert installer.resolve_iscc() == str(selected.resolve())


@pytest.mark.parametrize("name", ["ISCC_PATH", "ISCC"])
def test_inno_invalid_explicit_path_fails_without_fallback(inno_environment, monkeypatch, name):
    monkeypatch.setenv(name, str(inno_environment / "missing.exe"))
    monkeypatch.setattr(installer.shutil, "which", lambda command: pytest.fail("Invalid override must not fall back"))
    with pytest.raises(ValueError, match=name):
        installer.resolve_iscc()


def test_inno_accepts_compiler_from_path(inno_environment, monkeypatch):
    selected = fake_compiler(inno_environment / "on path" / "ISCC.exe")
    monkeypatch.setattr(installer.shutil, "which", lambda name: str(selected))
    assert installer.resolve_iscc() == str(selected.resolve())


@pytest.mark.parametrize("root", ["ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "LOCALAPPDATA"])
@pytest.mark.parametrize("version", ["6", "7"])
def test_inno_discovers_machine_and_user_installations(inno_environment, monkeypatch, root, version):
    base = inno_environment / root
    monkeypatch.setenv(root, str(base))
    if root == "LOCALAPPDATA":
        base /= "Programs"
    selected = fake_compiler(base / ("Inno Setup " + version) / "ISCC.exe")
    assert installer.resolve_iscc() == str(selected.resolve())


def test_inno_missing_compiler_explains_configuration(inno_environment):
    with pytest.raises(ValueError, match="ISCC_PATH"):
        installer.resolve_iscc()


def test_inno_check_mode_requires_no_payload_arguments(inno_environment, monkeypatch, capsys):
    import sys
    selected = fake_compiler(inno_environment / "Inno Setup 7" / "ISCC.exe")
    monkeypatch.setenv("ISCC_PATH", str(selected))
    monkeypatch.setattr(sys, "argv", ["build_installer.py", "check"])
    monkeypatch.setattr(installer.subprocess, "run", lambda *a, **kw: pytest.fail("Check must not compile an installer"))
    installer.main()
    assert str(selected.resolve()) in capsys.readouterr().out


def test_inno_compile_uses_iscc_path_as_one_argument(inno_environment, monkeypatch):
    selected = fake_compiler(inno_environment / "Inno Setup 7" / "ISCC.exe")
    monkeypatch.setenv("ISCC_PATH", str(selected))
    stage, output = inno_environment / "stage", inno_environment / "output"
    stage.mkdir()
    output.mkdir()
    calls = []
    def compile_fixture(command, **kwargs):
        calls.append(command)
        (output / "sessionprep-0.3.5-win-x64-setup.exe").write_bytes(b"installer fixture")
    monkeypatch.setattr(installer.subprocess, "run", compile_fixture)
    installer.compile_installer(stage, output, "0.3.5", "win-x64", "dist_nuitka")
    assert calls[0][0] == str(selected.resolve())
    assert calls[0][1] == "/O" + str(output)


def test_inno_common_configures_lzma2_gui_only_cleanup_and_icon_guard():
    text = (ROOT / "packaging/windows/sessionprep-common.isinc").read_text(encoding="utf-8")
    assert "Compression=lzma2" in text
    assert "LZMANumBlockThreads=4" in text
    assert "SolidCompression=yes" in text
    assert "win-universal" not in text
    assert "sessionprep.dist" not in text
    assert "addtopath" not in text

    install_delete = text.split("[InstallDelete]", 1)[1].split("[Files]", 1)[0]
    assert 'Name: "{app}\\sessionprep-win-x64.exe"' in install_delete
    assert 'Name: "{app}\\sessionprep-win-arm64.exe"' in install_delete

    files_section = text.split("[Files]", 1)[1].split("[Icons]", 1)[0]
    icon_pos = files_section.index('DestName: "sessionprep.ico"')
    gui_pos = files_section.index(r"sessionprep-gui.dist\*")
    assert icon_pos < gui_pos

    icon_block = files_section[:gui_pos]
    assert "Check: NeedsIconInstall" in icon_block
    assert "restartreplace" in icon_block
    assert "GetSHA256OfFile(AddBackslash(SourcePath) + AppIconSrc)" in text
    assert "GetSHA1OfFile(AddBackslash(SourcePath) + AppIconSrc)" in text
    assert "function NeedsIconInstall: Boolean;" in text
    assert "RemoveDirFromPath(ExpandConstant('{app}'))" in text

    uninstall_section = text.split("[UninstallDelete]", 1)[1].split("[Code]", 1)[0]
    assert 'Name: "{app}\\sessionprep.ico"' in uninstall_section
    assert 'Type: dirifempty; Name: "{app}"' in uninstall_section
