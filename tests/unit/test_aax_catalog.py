"""Unit tests for local Pro Tools AAXPlugInCache discovery and supported trim validation."""

from __future__ import annotations

from pathlib import Path
import platform

from sessionpreplib.ptx.aax_catalog import (
    AaxPluginCatalog,
    default_aax_cache_dirs,
    default_aax_plugin_dirs,
    probe_supported_trim_plugins,
)


def _make_cache_txt(
    file_name: str,
    mod_date: int,
    plugins: list[tuple[str, str, str, int, str, int, str, int, int, int, str]],
) -> str:
    lines = [
        "numPlugInFileEntries: 1",
        "file entry: 1",
        f"\tnumPlugIns: {len(plugins)}",
        f"\tfileName: {file_name}",
        f"\tmodificationDate: {mod_date}",
    ]
    for idx, (name, mfg_name, mfg_id, mfg_num, prod_id, prod_num, plug_id, plug_num, ptype, ch, eff_id) in enumerate(
        plugins, start=1,
    ):
        stem = 0 if ch == 1 else 1
        lines.extend([
            f"\tplugin: {idx}",
            f"\t\tname: {name}",
            f"\t\tmanufacturerID: {mfg_id} ({mfg_num})",
            f"\t\tproductID: {prod_id} ({prod_num})",
            f"\t\tplugInID: {plug_id} ({plug_num})",
            f"\t\tPIName: {name}",
            f"\t\tMfgName: {mfg_name}",
            f"\t\tNumInputs: {ch}",
            f"\t\tNumOutputs: {ch}",
            f"\t\tPlugInType: {ptype}",
            f"\t\tStemFormats.Input: {stem}",
            f"\t\tStemFormats.Output: {stem}",
            "\t\tStemFormats.SideChainIn: -100",
            f"\t\tEffectID: {eff_id}",
        ])
    return "\n".join(lines) + "\n"


def test_default_aax_dirs_per_os(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    assert len(default_aax_cache_dirs()) == 2
    assert default_aax_plugin_dirs()[0].name == "Plug-Ins"

    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert any("AAXPluginCache" in str(p) for p in default_aax_cache_dirs())
    assert any("Application Support" in str(p) for p in default_aax_plugin_dirs())

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert default_aax_cache_dirs() == ()
    assert default_aax_plugin_dirs() == ()


def test_aax_catalog_discover_dedup_bundle_check_and_trim_probe(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    plugin_dir = tmp_path / "Plug-Ins"
    cache_dir.mkdir()
    (plugin_dir / "DMGAudio" / "TrackControl.aaxplugin").mkdir(parents=True)
    # Note: Protility.aaxplugin is intentionally NOT installed in plugin_dir (stale cache!)

    tc_old = _make_cache_txt("TrackControl.aaxplugin", 100, [
        ("TrackControl", "DMGAudio", "DMGA", 1145915201, "TrCt", 1416774516, "RTST", 1381258068, 3, 2, "com.dmgaudio.TrackControl.aax"),
    ])
    tc_new = _make_cache_txt("TrackControl.aaxplugin", 200, [
        ("TrackControl", "DMGAudio", "DMGA", 1145915201, "TrCt", 1416774516, "RTST", 1381258068, 3, 2, "com.dmgaudio.TrackControl.aax"),
        ("TrackControl", "DMGAudio", "DMGA", 1145915201, "TrCt", 1416774516, "RTMN", 1381256526, 3, 1, "com.dmgaudio.TrackControl.aax"),
        ("TrackControl", "DMGAudio", "DMGA", 1145915201, "TrCt", 1416774516, "ASST", 1095979860, 1, 2, "com.dmgaudio.TrackControl.aax"),
    ])
    prot_stale = _make_cache_txt("Protility.aaxplugin", 150, [
        ("Protility", "Process.audio", "PrAu", 1349665141, "PrTy", 1349670009, "jccc", 1784898403, 3, 2, "com.Process.Audio.Protility"),
    ])
    (cache_dir / "TrackControl.aaxplugin_ProTools.plugincache.txt").write_text(tc_old, encoding="latin-1")
    (cache_dir / "TrackControl.aaxplugin_DAEPlugInRunner.plugincache.txt").write_text(tc_new, encoding="latin-1")
    (cache_dir / "Protility.aaxplugin_DAEPlugInRunner.plugincache.txt").write_text(prot_stale, encoding="latin-1")
    (cache_dir / "Corrupt.aaxplugin_DAEPlugInRunner.plugincache.txt").write_text("not valid\n", encoding="latin-1")

    cat = AaxPluginCatalog.discover(cache_dirs=[cache_dir], plugin_dirs=[plugin_dir], verify_installed=True)
    assert cat.cache_available is True
    assert len(cat.list_plugins(native_only=True)) == 2
    assert cat.find("DMGA/TrCt/RTST", channels=2) is not None
    assert cat.find("DMGA/TrCt/RTMN", channels=1) is not None
    assert cat.find("Protility") is None  # filtered out because bundle is absent

    avail = probe_supported_trim_plugins(cache_dirs=[cache_dir], plugin_dirs=[plugin_dir], verify_installed=True)
    assert avail.cache_available is True
    assert avail.is_available("auto") is True
    assert avail.is_available("trim") is True  # stock Trim always available even without Trim cache file
    assert avail.is_available("trackcontrol") is True
    assert avail.is_available("protility") is False
    assert avail.variant_for("trackcontrol", "Stereo").plugin_id == "RTST"  # type: ignore[union-attr]
    assert avail.variant_for("trackcontrol", "Mono").plugin_id == "RTMN"  # type: ignore[union-attr]

    # Without verify_installed, cached Protility is reported available
    avail_unverified = probe_supported_trim_plugins(cache_dirs=[cache_dir], plugin_dirs=[plugin_dir], verify_installed=False)
    assert avail_unverified.is_available("protility") is True


def test_aax_trim_probe_missing_cache_and_non_ascii_fourcc(tmp_path: Path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    avail = probe_supported_trim_plugins(cache_dirs=[empty_dir])
    assert avail.cache_available is False
    assert all(avail.is_available(pid) for pid in ("auto", "trim", "trackcontrol", "protility"))

    # Non-ASCII FourCC bytes are hex-sanitized without crashing
    cache_dir = tmp_path / "weird"
    cache_dir.mkdir()
    raw = (
        "numPlugInFileEntries: 1\nfile entry: 1\n\tfileName: Weird.aaxplugin\n\tmodificationDate: 1\n"
        "\tplugin: 1\n\t\tname: WeirdEQ\n\t\tmanufacturerID: \xd2\xc0\xaa\xa5 (3535841957)\n"
        "\t\tproductID: WdEQ (1466189137)\n\t\tplugInID: St01 (1399861297)\n\t\tPlugInType: 3\n"
        "\t\tNumInputs: 2\n\t\tNumOutputs: 2\n\t\tEffectID: com.test.weirdeq\n"
    )
    (cache_dir / "Weird.aaxplugin_DAEPlugInRunner.plugincache.txt").write_bytes(raw.encode("latin-1"))
    cat = AaxPluginCatalog.discover(cache_dirs=[cache_dir], verify_installed=False)
    v = cat.find("com.test.weirdeq")
    assert v is not None and v.manufacturer_id == "0xD2C0AAA5" and v.manufacturer_id_num == 3535841957
