"""Local Pro Tools ``AAXPlugInCache`` discovery and supported gain-trim availability probing.

Reads Pro Tools's plain-text ``*.plugincache.txt`` files on Windows and macOS without loading
any AAX binary, cross-checks installed ``.aaxplugin`` bundles when requested, and exposes both
a general-purpose :class:`AaxPluginCatalog` and fast :func:`probe_supported_trim_plugins`
validation for SessionPrep's supported Slot A gain-trim plugins.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import platform
from typing import Any

from .plugin_trim_reader import SLOT_A_TRIM_SPECS, SlotATrimSpec

AAX_PLUGIN_TYPE_AUDIOSUITE = 1
AAX_PLUGIN_TYPE_NATIVE = 3
AAX_PLUGIN_TYPE_DSP = 8

_CACHE_SUFFIXES = ("_daepluginrunner.plugincache.txt", "_protools.plugincache.txt")
_TRIM_CACHE_HINTS = ("trackcontrol", "protility", "trim")
_MAX_CACHE_FILE_BYTES = 64 * 1024 * 1024


def default_aax_cache_dirs() -> tuple[Path, ...]:
    """Return default Pro Tools ``AAXPlugInCache`` directories on Windows/macOS, else ``()``."""
    sys_name = platform.system()
    if sys_name == "Windows":
        dirs = [Path("C:/Users/Public/Pro Tools/AAXPlugInCache")]
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            dirs.append(Path(appdata) / "Avid" / "Pro Tools")
        return tuple(dirs)
    if sys_name == "Darwin":
        return (
            Path("/Users/Shared/Pro Tools/AAXPluginCache"),
            Path.home() / "Library" / "Preferences" / "Avid" / "Pro Tools",
        )
    return ()


def default_aax_plugin_dirs() -> tuple[Path, ...]:
    """Return default Pro Tools ``.aaxplugin`` installation directories on Windows/macOS."""
    sys_name = platform.system()
    if sys_name == "Windows":
        return (Path("C:/Program Files/Common Files/Avid/Audio/Plug-Ins"),)
    if sys_name == "Darwin":
        return (Path("/Library/Application Support/Avid/Audio/Plug-Ins"),)
    return ()


@dataclass(frozen=True)
class AaxPluginVariant:
    """Single AAX plugin variant parsed from a Pro Tools ``.plugincache.txt`` entry."""

    file_name: str
    name: str
    pi_name: str
    manufacturer_name: str
    manufacturer_id: str
    manufacturer_id_num: int
    product_id: str
    product_id_num: int
    plugin_id: str
    plugin_id_num: int
    effect_id: str
    plugin_type: int
    num_inputs: int
    num_outputs: int
    stem_format_input: int
    stem_format_output: int
    stem_format_sidechain: int = -100
    modification_date: int = 0
    cache_path: Path | None = None

    @property
    def is_native(self) -> bool:
        return self.plugin_type == AAX_PLUGIN_TYPE_NATIVE

    @property
    def supports_sidechain(self) -> bool:
        return self.stem_format_sidechain >= 0

    @property
    def triad_u32(self) -> tuple[int, int, int]:
        return (self.manufacturer_id_num, self.product_id_num, self.plugin_id_num)

    @property
    def fourcc(self) -> str:
        return f"{self.manufacturer_id}/{self.product_id}/{self.plugin_id}"

    @property
    def display_name(self) -> str:
        return self.pi_name or self.name


def _parse_fourcc_field(value: str) -> tuple[str, int]:
    """Parse ``'DMGA (1145915201)'`` or ``'(0)'`` into ``(safe_fourcc, uint32)``."""
    trimmed = value.strip()
    open_p = trimmed.find("(")
    close_p = trimmed.find(")", open_p + 1) if open_p >= 0 else -1
    num = 0
    if open_p >= 0 and close_p > open_p:
        fourcc_raw = trimmed[:open_p].strip()
        try:
            num = int(trimmed[open_p + 1 : close_p].strip()) & 0xFFFF_FFFF
        except ValueError:
            num = 0
    else:
        fourcc_raw = trimmed
    if fourcc_raw and any(ord(ch) > 127 for ch in fourcc_raw):
        fourcc_raw = "0x" + "".join(f"{ord(ch) & 0xFF:02X}" for ch in fourcc_raw)
    return fourcc_raw, num


def _safe_int(value: str, default: int = 0) -> int:
    try:
        return int(value.strip())
    except ValueError:
        return default


def _build_variant_from_fields(
    fields: Mapping[str, Any],
    file_name: str,
    mod_date: int,
    cache_path: Path,
) -> AaxPluginVariant | None:
    if not (fields.get("name") or fields.get("pi_name") or fields.get("effect_id")):
        return None
    return AaxPluginVariant(
        file_name=file_name,
        name=str(fields.get("name", "")),
        pi_name=str(fields.get("pi_name", "")),
        manufacturer_name=str(fields.get("manufacturer_name", "")),
        manufacturer_id=str(fields.get("manufacturer_id", "")),
        manufacturer_id_num=int(fields.get("manufacturer_id_num", 0)),
        product_id=str(fields.get("product_id", "")),
        product_id_num=int(fields.get("product_id_num", 0)),
        plugin_id=str(fields.get("plugin_id", "")),
        plugin_id_num=int(fields.get("plugin_id_num", 0)),
        effect_id=str(fields.get("effect_id", "")),
        plugin_type=int(fields.get("plugin_type", 0)),
        num_inputs=int(fields.get("num_inputs", 0)),
        num_outputs=int(fields.get("num_outputs", 0)),
        stem_format_input=int(fields.get("stem_format_input", 0)),
        stem_format_output=int(fields.get("stem_format_output", 0)),
        stem_format_sidechain=int(fields.get("stem_format_sidechain", -100)),
        modification_date=mod_date,
        cache_path=cache_path,
    )


def _apply_plugin_field(fields: dict[str, Any], key: str, val: str) -> None:
    if key == "name":
        fields["name"] = val
    elif key == "PIName":
        fields["pi_name"] = val
    elif key == "MfgName":
        fields["manufacturer_name"] = val
    elif key == "manufacturerID":
        fields["manufacturer_id"], fields["manufacturer_id_num"] = _parse_fourcc_field(val)
    elif key == "productID":
        fields["product_id"], fields["product_id_num"] = _parse_fourcc_field(val)
    elif key == "plugInID":
        fields["plugin_id"], fields["plugin_id_num"] = _parse_fourcc_field(val)
    elif key == "EffectID":
        fields["effect_id"] = val
    elif key == "PlugInType":
        fields["plugin_type"] = _safe_int(val, 0)
    elif key == "NumInputs":
        fields["num_inputs"] = _safe_int(val, 0)
    elif key == "NumOutputs":
        fields["num_outputs"] = _safe_int(val, 0)
    elif key == "StemFormats.Input":
        fields["stem_format_input"] = _safe_int(val, 0)
    elif key == "StemFormats.Output":
        fields["stem_format_output"] = _safe_int(val, 0)
    elif key == "StemFormats.SideChainIn":
        fields["stem_format_sidechain"] = _safe_int(val, -100)


def parse_aax_cache_file(cache_file: Path) -> tuple[str, int, list[AaxPluginVariant]]:
    """Parse one ``.plugincache.txt`` file into ``(file_name, modification_date, variants)``."""
    file_name = ""
    mod_date = 0
    variants: list[AaxPluginVariant] = []
    current: dict[str, Any] | None = None
    bytes_read = 0

    with cache_file.open("rb") as fh:
        while raw_bytes := fh.readline(_MAX_CACHE_FILE_BYTES - bytes_read + 1):
            bytes_read += len(raw_bytes)
            if bytes_read > _MAX_CACHE_FILE_BYTES:
                raise OSError(f"AAX cache file {cache_file.name} exceeds {_MAX_CACHE_FILE_BYTES} bytes")
            raw_line = raw_bytes.decode("latin-1").rstrip("\r\n")
            tabs = len(raw_line) - len(raw_line.lstrip("\t"))
            stripped = raw_line.strip()
            if not stripped or ":" not in stripped:
                continue
            key, _, val = stripped.partition(":")
            key, val = key.strip(), val.strip()
            if tabs == 0 and key == "file entry":
                if current is not None:
                    built = _build_variant_from_fields(current, file_name, mod_date, cache_file)
                    if built is not None:
                        variants.append(built)
                    current = None
                file_name, mod_date = "", 0
            elif tabs == 1 and key == "fileName":
                file_name = val
            elif tabs == 1 and key == "modificationDate":
                mod_date = _safe_int(val, 0)
            elif tabs == 1 and key == "plugin":
                if current is not None:
                    built = _build_variant_from_fields(current, file_name, mod_date, cache_file)
                    if built is not None:
                        variants.append(built)
                current = {}
            elif tabs == 2 and current is not None:
                _apply_plugin_field(current, key, val)

    if current is not None:
        built = _build_variant_from_fields(current, file_name, mod_date, cache_file)
        if built is not None:
            variants.append(built)
    return file_name, mod_date, variants


def _is_cache_filename(name: str) -> bool:
    low = name.lower()
    return low.endswith(".plugincache.txt")


def _cache_file_group_key(cache_file: Path, parsed_file_name: str) -> str:
    if parsed_file_name:
        return parsed_file_name.lower()
    low = cache_file.name.lower()
    for suffix in _CACHE_SUFFIXES:
        if low.endswith(suffix):
            return low[: -len(suffix)]
    return low


def _collect_installed_bundles(plugin_dirs: Sequence[Path]) -> set[str]:
    """Collect lowercase ``.aaxplugin`` bundle directory names without descending inside bundles."""
    installed: set[str] = set()
    for root in plugin_dirs:
        if not root.is_dir():
            continue
        try:
            for _dirpath, dirnames, _filenames in os.walk(root):
                keep: list[str] = []
                for dname in dirnames:
                    if dname.lower().endswith(".aaxplugin"):
                        installed.add(dname.lower())
                    else:
                        keep.append(dname)
                dirnames[:] = keep
        except OSError:
            continue
    return installed


def _list_cache_files(cache_dirs: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    for cdir in cache_dirs:
        if not cdir.is_dir():
            continue
        try:
            root_resolved = cdir.resolve()
            with os.scandir(cdir) as it:
                for entry in it:
                    if not _is_cache_filename(entry.name):
                        continue
                    if not entry.is_symlink():
                        if entry.is_file(follow_symlinks=False):
                            found.append(root_resolved / entry.name)
                        continue
                    if not entry.is_file(follow_symlinks=True):
                        continue
                    resolved = Path(entry.path).resolve()
                    if resolved.is_relative_to(root_resolved):
                        found.append(resolved)
        except OSError:
            continue
    return found


def _dedup_rank(mod_date: int, path: Path) -> tuple[int, int]:
    is_runner = 1 if path.name.lower().endswith("_daepluginrunner.plugincache.txt") else 0
    return (mod_date, is_runner)


@dataclass(frozen=True)
class AaxPluginCatalog:
    """Indexed local Pro Tools AAX plugin catalog built from ``AAXPlugInCache`` files."""

    variants: tuple[AaxPluginVariant, ...]
    cache_available: bool
    cache_dirs: tuple[Path, ...] = ()
    warnings: tuple[str, ...] = ()

    @classmethod
    def discover(
        cls,
        *,
        cache_dirs: Sequence[Path | str] | None = None,
        plugin_dirs: Sequence[Path | str] | None = None,
        verify_installed: bool = True,
        filename_hints: Sequence[str] | None = None,
    ) -> AaxPluginCatalog:
        """Discover installed AAX plugin variants from local ``.plugincache.txt`` files."""
        resolved_cache_dirs = (
            tuple(Path(p) for p in cache_dirs) if cache_dirs is not None else default_aax_cache_dirs()
        )
        all_files = _list_cache_files(resolved_cache_dirs)
        if not all_files:
            return cls(variants=(), cache_available=False, cache_dirs=resolved_cache_dirs)

        hints_lc = tuple(h.lower() for h in (filename_hints or ()) if h)
        target_files = (
            [p for p in all_files if any(h in p.name.lower() for h in hints_lc)]
            if hints_lc
            else all_files
        )
        installed_bundles: set[str] | None = None
        if verify_installed and target_files:
            resolved_plugin_dirs = (
                tuple(Path(p) for p in plugin_dirs) if plugin_dirs is not None else default_aax_plugin_dirs()
            )
            if any(d.is_dir() for d in resolved_plugin_dirs):
                installed_bundles = _collect_installed_bundles(resolved_plugin_dirs)

        best_by_bundle: dict[str, tuple[tuple[int, int], list[AaxPluginVariant]]] = {}
        warnings: list[str] = []
        for cpath in target_files:
            try:
                fname, mod_date, parsed = parse_aax_cache_file(cpath)
            except OSError as exc:
                warnings.append(f"Unreadable AAX cache {cpath.name}: {exc}")
                continue
            if not parsed:
                continue
            bkey = _cache_file_group_key(cpath, fname)
            bundle_name = (fname or bkey).lower()
            if installed_bundles is not None and bundle_name.endswith(".aaxplugin") and bundle_name not in installed_bundles:
                continue
            rank = _dedup_rank(mod_date, cpath)
            prev = best_by_bundle.get(bkey)
            if prev is None or rank > prev[0]:
                best_by_bundle[bkey] = (rank, parsed)

        merged: list[AaxPluginVariant] = []
        for _bkey in sorted(best_by_bundle):
            merged.extend(best_by_bundle[_bkey][1])
        return cls(
            variants=tuple(merged),
            cache_available=True,
            cache_dirs=resolved_cache_dirs,
            warnings=tuple(warnings),
        )

    def list_plugins(
        self,
        *,
        native_only: bool = True,
        manufacturer: str | None = None,
        channels: int | None = None,
    ) -> list[AaxPluginVariant]:
        """Return matching plugin variants filtered by native mode, vendor, and I/O width."""
        mfg_lc = manufacturer.strip().lower() if manufacturer else None
        out: list[AaxPluginVariant] = []
        for v in self.variants:
            if native_only and not v.is_native:
                continue
            if mfg_lc and mfg_lc not in v.manufacturer_name.lower() and mfg_lc != v.manufacturer_id.lower():
                continue
            if channels is not None and (v.num_inputs != channels or v.num_outputs != channels):
                continue
            out.append(v)
        return out

    def variants_for_product(
        self,
        manufacturer_id_num: int,
        product_id_num: int,
        *,
        native_only: bool = True,
    ) -> list[AaxPluginVariant]:
        """Return all variants matching ``(manufacturer_id_num, product_id_num)``."""
        return [
            v for v in self.variants
            if (not native_only or v.is_native)
            and v.manufacturer_id_num == manufacturer_id_num
            and v.product_id_num == product_id_num
        ]

    def find(
        self,
        query: str,
        *,
        channels: int | None = None,
        native_only: bool = True,
    ) -> AaxPluginVariant | None:
        """Resolve a plugin by ``MFG/PROD/PLUG`` 4CC, ``EffectID``, or display name."""
        q = query.strip().lower()
        if not q:
            return None
        for v in self.list_plugins(native_only=native_only, channels=channels):
            if q in (v.fourcc.lower(), v.effect_id.lower(), v.display_name.lower(), v.name.lower()):
                return v
        return None


def _variant_matches_trim_spec(variant: AaxPluginVariant, spec: SlotATrimSpec) -> bool:
    return (
        variant.is_native
        and variant.manufacturer_id == spec.manufacturer_4cc
        and variant.product_id == spec.product_4cc
        and variant.plugin_id in spec.type_4ccs
        and (not variant.effect_id or variant.effect_id in spec.bundle_ids)
    )


@dataclass(frozen=True)
class AaxTrimAvailability:
    """Cross-validated local availability of SessionPrep's supported Pro Tools Slot A trims."""

    cache_available: bool
    available_plugins: frozenset[str]
    variants_by_plugin: Mapping[str, tuple[AaxPluginVariant, ...]]

    def is_available(self, plugin_id: str) -> bool:
        """Return True when *plugin_id* is usable locally (``auto``/``trim`` always True)."""
        pid = (plugin_id or "auto").strip().lower()
        if pid in ("auto", "trim"):
            return True
        if not self.cache_available:
            return True
        return pid in self.available_plugins

    def variant_for(self, plugin_id: str, track_format: str) -> AaxPluginVariant | None:
        """Return the matching Native Mono/Stereo :class:`AaxPluginVariant` if discovered."""
        if track_format not in ("Mono", "Stereo"):
            return None
        variants = self.variants_by_plugin.get(plugin_id.strip().lower(), ())
        if not variants:
            return None
        want_ch = 1 if track_format == "Mono" else 2
        for v in variants:
            if v.num_inputs == want_ch and v.num_outputs == want_ch:
                return v
        return variants[0] if plugin_id.strip().lower() == "trim" else None


def probe_supported_trim_plugins(
    *,
    catalog: AaxPluginCatalog | None = None,
    cache_dirs: Sequence[Path | str] | None = None,
    plugin_dirs: Sequence[Path | str] | None = None,
    verify_installed: bool = True,
) -> AaxTrimAvailability:
    """Cross-validate supported Slot A trim plugins against the local Pro Tools AAX cache.

    Stock Avid ``trim`` is always treated as available (ships with Pro Tools). When no local
    ``AAXPlugInCache`` is available (e.g. Linux or Pro Tools not installed), ``cache_available``
    is ``False`` and all supported plugins remain non-blocked.
    """
    if catalog is None:
        use_hints = _TRIM_CACHE_HINTS if cache_dirs is None else None
        catalog = AaxPluginCatalog.discover(
            cache_dirs=cache_dirs,
            plugin_dirs=plugin_dirs,
            verify_installed=verify_installed,
            filename_hints=use_hints,
        )
    variants_by_plugin: dict[str, tuple[AaxPluginVariant, ...]] = {}
    available: set[str] = {"trim"}
    for spec in SLOT_A_TRIM_SPECS:
        matched = tuple(v for v in catalog.variants if _variant_matches_trim_spec(v, spec))
        if matched:
            variants_by_plugin[spec.plugin_id] = matched
            available.add(spec.plugin_id)
        elif not catalog.cache_available:
            available.add(spec.plugin_id)
    return AaxTrimAvailability(
        cache_available=catalog.cache_available,
        available_plugins=frozenset(available),
        variants_by_plugin=variants_by_plugin,
    )
