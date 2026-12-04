"""Pure-Python Pro Tools ``.tfx`` preset parser, validator, and local library index."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import struct
import sys

from .aax_catalog import AaxPluginCatalog, AaxPluginVariant
from .codec import read_file_bounded
from .models import PtxCorruptFileError, PtxValidationError
from .writer_primitives import build_zchunk

_WILDCARD_4CCS = frozenset({b"XXXX", b"tnat", b"****", b"\x00\x00\x00\x00"})
_MAX_TFX_BYTES = 64 * 1024 * 1024
_MAX_TFX_CHUNKS = 4096


@dataclass(frozen=True)
class TfxChunk:
    """Single big-endian AAX state chunk parsed from a ``.tfx`` preset file."""

    version: int
    manufacturer_4cc: bytes
    product_4cc: bytes
    plugin_4cc: bytes
    chunk_id: bytes
    raw: bytes


@dataclass(frozen=True)
class TfxPreset:
    """Validated Pro Tools ``.tfx`` preset (single-chunk or multi-chunk)."""

    path: Path
    name: str
    category: str
    folder_name: str
    manufacturer_id_num: int
    product_id_num: int
    plugin_id_num: int
    fourcc: str
    chunks: tuple[TfxChunk, ...]
    raw_bytes: bytes

    def matches_variant(self, variant: AaxPluginVariant) -> bool:
        """Return True when this preset's ``(manufacturer, product)`` matches *variant*."""
        return (
            self.manufacturer_id_num == variant.manufacturer_id_num
            and self.product_id_num == variant.product_id_num
        )

    def to_1038_chunk(self, *, target_plugin_4cc: bytes | None = None) -> bytes:
        """Wrap this preset into a validated ``0x1038`` (v2) Z-chunk ready for ``build_aax_insert_2616()``."""
        if target_plugin_4cc is not None and (not isinstance(target_plugin_4cc, (bytes, bytearray)) or len(target_plugin_4cc) != 4):
            raise PtxValidationError(f"target_plugin_4cc must be 4 bytes, got {target_plugin_4cc!r}")
        parts: list[bytes] = []
        for ch in self.chunks:
            raw = ch.raw
            if target_plugin_4cc is not None and ch.plugin_4cc in _WILDCARD_4CCS:
                raw = raw[:16] + bytes(target_plugin_4cc) + raw[20:]
            parts.append(raw)
        inner = b"".join(parts)
        return build_zchunk(0x1038, struct.pack("<II", 1, len(inner)) + inner + b"\x00\x00\x00\x00", version=2)


def read_tfx_preset(path: str | Path, *, root_dir: Path | None = None) -> TfxPreset:
    """Parse and validate a single-chunk or multi-chunk Pro Tools ``.tfx`` preset file."""
    p = Path(path)
    raw = read_file_bounded(p, max_bytes=_MAX_TFX_BYTES, label=".tfx preset")
    if len(raw) < 24:
        raise PtxCorruptFileError(f"Truncated .tfx preset ({len(raw)} bytes): {p}")
    chunks: list[TfxChunk] = []
    pos = 0
    while pos < len(raw):
        if len(chunks) >= _MAX_TFX_CHUNKS:
            raise PtxCorruptFileError(f".tfx preset exceeds {_MAX_TFX_CHUNKS} chunk safety limit: {p}")
        if pos + 24 > len(raw):
            raise PtxCorruptFileError(f"Truncated .tfx chunk header at offset {pos}: {p}")
        csz, ver = struct.unpack_from(">II", raw, pos)
        if csz < 24 or pos + csz > len(raw):
            raise PtxCorruptFileError(f"Invalid .tfx chunk size {csz} at offset {pos} (len={len(raw)}): {p}")
        mfr = raw[pos + 8 : pos + 12]
        prod = raw[pos + 12 : pos + 16]
        plug = raw[pos + 16 : pos + 20]
        cid = raw[pos + 20 : pos + 24]
        chunks.append(TfxChunk(ver, mfr, prod, plug, cid, raw[pos : pos + csz]))
        pos += csz
    if not chunks:
        raise PtxCorruptFileError(f"Empty .tfx preset: {p}")
    c0 = chunks[0]
    m_num = struct.unpack(">I", c0.manufacturer_4cc)[0]
    p_num = struct.unpack(">I", c0.product_4cc)[0]
    t_num = struct.unpack(">I", c0.plugin_4cc)[0]
    fourcc = f"{c0.manufacturer_4cc.decode('latin1')}/{c0.product_4cc.decode('latin1')}/{c0.plugin_4cc.decode('latin1')}"
    folder_name, category = _derive_folder_and_category(p, root_dir)
    return TfxPreset(
        path=p, name=p.stem, category=category, folder_name=folder_name,
        manufacturer_id_num=m_num, product_id_num=p_num, plugin_id_num=t_num,
        fourcc=fourcc, chunks=tuple(chunks), raw_bytes=raw,
    )


def _derive_folder_and_category(preset_path: Path, root_dir: Path | None) -> tuple[str, str]:
    if root_dir is not None:
        try:
            rel = preset_path.relative_to(root_dir)
            if len(rel.parts) >= 2:
                folder = rel.parts[0]
                cat = "/".join(rel.parts[1:-1]) if len(rel.parts) > 2 else ""
                return folder, cat
        except ValueError:
            pass
    return preset_path.parent.name, ""


def default_tfx_preset_dirs() -> list[Path]:
    """Return standard Pro Tools ``Plug-In Settings`` directories on the current machine."""
    home = Path.home()
    candidates = [home / "Documents" / "Pro Tools" / "Plug-In Settings"]
    if sys.platform == "win32":
        candidates.append(Path("C:/Users/Public/Pro Tools/Plug-In Settings"))
    elif sys.platform == "darwin":
        candidates.append(Path("/Users/Shared/Pro Tools/Plug-In Settings"))
    return [d for d in candidates if d.is_dir()]


class AaxPresetLibrary:
    """Indexed collection of locally available Pro Tools ``.tfx`` plugin presets."""

    def __init__(
        self,
        presets: Sequence[TfxPreset],
        *,
        warnings: Sequence[str] = (),
        catalog: AaxPluginCatalog | None = None,
    ) -> None:
        self.presets: tuple[TfxPreset, ...] = tuple(presets)
        self.warnings: tuple[str, ...] = tuple(warnings)
        self.catalog = catalog
        self._by_product: dict[tuple[int, int], list[TfxPreset]] = {}
        for pr in self.presets:
            self._by_product.setdefault((pr.manufacturer_id_num, pr.product_id_num), []).append(pr)

    def __len__(self) -> int:
        return len(self.presets)

    def __iter__(self) -> Iterator[TfxPreset]:
        return iter(self.presets)

    def __repr__(self) -> str:
        return f"AaxPresetLibrary(presets={len(self.presets)}, warnings={len(self.warnings)})"

    @classmethod
    def discover(
        cls,
        *,
        preset_dirs: Sequence[str | Path] | None = None,
        catalog: AaxPluginCatalog | None = None,
    ) -> AaxPresetLibrary:
        """Scan Pro Tools preset directories for ``.tfx`` files, isolating corrupt files in ``.warnings``."""
        dirs = [Path(d) for d in preset_dirs] if preset_dirs is not None else default_tfx_preset_dirs()
        presets: list[TfxPreset] = []
        warnings: list[str] = []
        seen: set[Path] = set()
        for root in dirs:
            if not root.is_dir():
                continue
            root_resolved = root.resolve()
            for tfx_path in sorted(p for p in root.rglob("*") if p.suffix.lower() == ".tfx" and p.is_file()):
                resolved = tfx_path.resolve()
                if not resolved.is_relative_to(root_resolved):
                    warnings.append(f"{tfx_path}: Skipped symlink escaping preset root {root_resolved}")
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    presets.append(read_tfx_preset(resolved, root_dir=root_resolved))
                except (PtxCorruptFileError, PtxValidationError, OSError) as exc:
                    warnings.append(f"{tfx_path}: {exc}")
        return cls(presets, warnings=warnings, catalog=catalog)

    def presets_for_plugin(
        self, plugin: AaxPluginVariant | str, *, category: str | None = None,
    ) -> list[TfxPreset]:
        """Return all compatible ``.tfx`` presets for *plugin* (by variant triad or folder/plugin name)."""
        if isinstance(plugin, AaxPluginVariant):
            matches = list(self._by_product.get((plugin.manufacturer_id_num, plugin.product_id_num), ()))
        else:
            q = plugin.strip().lower()
            matches = [p for p in self.presets if p.folder_name.lower() == q or q in p.folder_name.lower()]
            if not matches and self.catalog is not None:
                var = self.catalog.find(plugin)
                if var is not None:
                    matches = list(self._by_product.get((var.manufacturer_id_num, var.product_id_num), ()))
        if category is not None:
            cat_l = category.strip().lower()
            matches = [p for p in matches if p.category.lower() == cat_l or cat_l in p.category.lower()]
        return matches

    def find_preset(
        self, plugin: AaxPluginVariant | str, preset_name: str, *, category: str | None = None,
    ) -> TfxPreset | None:
        """Find a single ``.tfx`` preset by exact or case-insensitive stem match."""
        cands = self.presets_for_plugin(plugin, category=category)
        target = preset_name.strip().lower().removesuffix(".tfx")
        exact = next((p for p in cands if p.name.lower() == target), None)
        if exact is not None:
            return exact
        return next((p for p in cands if target in p.name.lower()), None)

    def find(
        self, plugin: AaxPluginVariant | str, preset_name: str, *, category: str | None = None,
    ) -> TfxPreset | None:
        """Ergonomic alias for :meth:`find_preset`."""
        return self.find_preset(plugin, preset_name, category=category)
