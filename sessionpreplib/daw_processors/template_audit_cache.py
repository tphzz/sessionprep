"""Thread-safe stat-keyed LRU cache for immutable DAW template audit snapshots.

Caches only file-level structural metadata parsed from unmodified template files
(never session-dependent track warnings). Any edit to a template file on disk
changes its ``(mtime_ns, size)`` signature and automatically invalidates the entry.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
import os
from pathlib import Path
import plistlib
import threading
from typing import Any

_CACHE_MAXSIZE = 64
_CACHE_LOCK = threading.RLock()
_SNAPSHOT_CACHE: OrderedDict[tuple[str, Hashable], Any] = OrderedDict()
_TOPOLOGY_WARMERS: dict[str, Callable[..., Any]] = {}

ASYNC_AUDIT_SIZE_THRESHOLD_BYTES = 64 * 1024
_DAWPROJECT_TRIM_IDS: frozenset[str] = frozenset({"auto", "trackcontrol", "protility"})


def file_stat_signature(path: Path) -> tuple[str, int, int] | None:
    """Return ``(normalized_realpath, mtime_ns, size)`` for an existing file, or ``None``."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    norm = os.path.normcase(os.path.realpath(str(path)))
    return norm, int(st.st_mtime_ns), int(st.st_size)


def _resolve_logic_active_alt(bundle_path: Path) -> tuple[str, tuple[str, ...]] | None:
    alt_dir = bundle_path / "Alternatives"
    if not alt_dir.is_dir():
        return None
    alts = sorted(p.name for p in alt_dir.iterdir() if p.is_dir() and (p / "ProjectData").is_file())
    if not alts:
        return None
    info_plist = bundle_path / "Resources" / "ProjectInformation.plist"
    if info_plist.is_file():
        try:
            with info_plist.open("rb") as fh:
                parsed = plistlib.load(fh)
            if isinstance(parsed, dict):
                raw = parsed.get("activeVariant")
                if raw is None:
                    raw = parsed.get("ActiveVariant")
                cand: str | None = None
                if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                    cand = f"{raw:03d}"
                elif isinstance(raw, str) and raw.strip():
                    s = raw.strip()
                    cand = f"{int(s):03d}" if s.isdigit() else s
                if cand and cand in alts:
                    return cand, tuple(alts)
        except Exception:
            pass
    return alts[0], tuple(alts)


def logic_bundle_stat_signature(bundle_path: Path) -> tuple[Any, ...] | None:
    """Return a composite stat signature covering a ``.logicx`` bundle's active alternative."""
    if not bundle_path.is_dir():
        return None
    resolved = _resolve_logic_active_alt(bundle_path)
    if resolved is None:
        return None
    active_alt, alts = resolved
    norm = os.path.normcase(os.path.realpath(str(bundle_path)))
    info_sig = file_stat_signature(bundle_path / "Resources" / "ProjectInformation.plist")
    alt_dir = bundle_path / "Alternatives" / active_alt
    pdata_sig = file_stat_signature(alt_dir / "ProjectData")
    if pdata_sig is None:
        return None
    meta_sig = file_stat_signature(alt_dir / "MetaData.plist")
    return norm, active_alt, alts, info_sig, pdata_sig, meta_sig


def template_payload_size_bytes(kind: str, template_path: str) -> int | None:
    """Return the primary template payload byte size, or ``None`` if unavailable."""
    raw = (template_path or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if kind == "logic":
        if not path.is_dir():
            return None
        resolved = _resolve_logic_active_alt(path)
        if resolved is None:
            return None
        try:
            st = os.stat(path / "Alternatives" / resolved[0] / "ProjectData")
            return int(st.st_size)
        except OSError:
            return None
    try:
        if not path.is_file():
            return None
        return int(os.stat(path).st_size)
    except OSError:
        return None


def get_cached_template_snapshot(kind: str, key: Hashable) -> Any | None:
    """Look up a cached snapshot and promote it to MRU on hit."""
    full_key = (kind, key)
    with _CACHE_LOCK:
        value = _SNAPSHOT_CACHE.get(full_key)
        if value is not None:
            _SNAPSHOT_CACHE.move_to_end(full_key)
        return value


def store_cached_template_snapshot(kind: str, key: Hashable, snapshot: Any) -> None:
    """Store an immutable template snapshot under ``(kind, key)`` with LRU eviction."""
    full_key = (kind, key)
    with _CACHE_LOCK:
        _SNAPSHOT_CACHE[full_key] = snapshot
        _SNAPSHOT_CACHE.move_to_end(full_key)
        while len(_SNAPSHOT_CACHE) > _CACHE_MAXSIZE:
            _SNAPSHOT_CACHE.popitem(last=False)


def has_cached_template_snapshot(kind: str, key: Hashable) -> bool:
    """Return ``True`` if ``(kind, key)`` is currently cached."""
    with _CACHE_LOCK:
        return (kind, key) in _SNAPSHOT_CACHE


def register_topology_snapshot_warmer(mode: str, builder: Callable[..., Any]) -> None:
    """Register a higher-layer topology snapshot builder for *mode* without cyclic imports."""
    with _CACHE_LOCK:
        _TOPOLOGY_WARMERS[mode] = builder


def warm_topology_snapshot_from_parsed(
    mode: str,
    topo_kind: str,
    cache_key: Hashable,
    *args: Any,
    **kwargs: Any,
) -> None:
    """Populate ``(topo_kind, cache_key)`` from an already-parsed template object if registered."""
    with _CACHE_LOCK:
        builder = _TOPOLOGY_WARMERS.get(mode)
        if builder is None or (topo_kind, cache_key) in _SNAPSHOT_CACHE:
            return
    try:
        snap = builder(*args, **kwargs)
    except Exception:
        return
    if snap is not None:
        store_cached_template_snapshot(topo_kind, cache_key, snap)


def clear_template_audit_cache() -> None:
    """Clear all cached template audit snapshots (primarily for unit tests)."""
    with _CACHE_LOCK:
        _SNAPSHOT_CACHE.clear()


def _key_references_norm_path(key: Any, norm_path: str) -> bool:
    if isinstance(key, str):
        return key == norm_path
    if isinstance(key, tuple):
        return any(_key_references_norm_path(item, norm_path) for item in key)
    return False


def invalidate_template_audit_cache(path: Path | str | None = None) -> int:
    """Evict cached audit/topology snapshots for *path* (or all entries when ``None``)."""
    with _CACHE_LOCK:
        if path is None:
            removed = len(_SNAPSHOT_CACHE)
            _SNAPSHOT_CACHE.clear()
            return removed
        norm = os.path.normcase(os.path.realpath(str(path)))
        drop = [full_key for full_key in _SNAPSHOT_CACHE if _key_references_norm_path(full_key[1], norm)]
        for full_key in drop:
            _SNAPSHOT_CACHE.pop(full_key, None)
        return len(drop)


def template_audit_requires_async(
    kind: str,
    template_path: str,
    *,
    is_blank_project: bool = False,
    flat_config: Mapping[str, Any] | None = None,
    size_threshold_bytes: int = ASYNC_AUDIT_SIZE_THRESHOLD_BYTES,
) -> bool:
    """Return ``True`` if auditing *template_path* will perform an uncached heavy disk parse."""
    if is_blank_project:
        return False

    raw = (template_path or "").strip()
    if not raw:
        return False
    path = Path(raw)
    if kind == "logic":
        if path.suffix.lower() != ".logicx" or not path.is_dir():
            return False
        sig = logic_bundle_stat_signature(path)
        if sig is None or has_cached_template_snapshot("logic", (False, sig)):
            return False
    else:
        ext_map: dict[str, tuple[str, ...]] = {
            "cubase": (".cpr",),
            "studiopro": (".song",),
            "reaper": (".rpp",),
            "dawproject": (".dawproject",),
            "ardour": (".ardour", ".template"),
        }
        expected_exts = ext_map.get(kind)
        if expected_exts and path.suffix.lower() not in expected_exts:
            return False
        sig_file = file_stat_signature(path)
        if sig_file is None:
            return False
        cache_key: Hashable = sig_file
        if kind == "dawproject":
            raw_pref = str((flat_config or {}).get("dawproject_trim_plugin", "auto") or "auto").strip().lower()
            pref = raw_pref if raw_pref in _DAWPROJECT_TRIM_IDS else "auto"
            cache_key = (sig_file, pref)
        if has_cached_template_snapshot(kind, cache_key):
            return False

    payload_size = template_payload_size_bytes(kind, raw)
    return payload_size is not None and payload_size >= size_threshold_bytes
