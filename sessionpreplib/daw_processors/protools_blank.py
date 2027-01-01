"""Zero-template Blank Pro Tools Project synthesis helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from ptxlib import PtxSessionBuilder
from ptxlib.constants import VALID_PROTOOLS_PAN_DEPTHS
from ptxlib.lowlevel import closest_pt_color_index

from ..models import SessionContext
from .protools_ptx_media import resolve_target_audio_spec

BLANK_PROTOOLS_INSTANCE_ID = "protools_blank"
BLANK_PROTOOLS_DISPLAY_NAME = "Blank Pro Tools Project"
_BLANK_FOLDER_PREFIX = "__protools_blank_folder__:"
_RESERVED_PT_NAMES_CF: frozenset[str] = frozenset({"out 1-2", "master", "main"})


def _snap_pt_pan_depth_db(pan_law_db: Any) -> float:
    """Snap a continuous pan-law value to the nearest valid Pro Tools pan depth."""
    if isinstance(pan_law_db, bool):
        return -3.0
    try:
        val = float(pan_law_db)
    except (TypeError, ValueError, OverflowError):
        return -3.0
    if not math.isfinite(val):
        return -3.0
    return float(min(VALID_PROTOOLS_PAN_DEPTHS, key=lambda cand: abs(cand - val)))


def _safe_blank_folder_name(raw_name: str, used_cf: set[str]) -> str:
    clean = " ".join((raw_name or "").replace("/", " - ").split()).strip(" -") or "Tracks"
    if clean.casefold() in _RESERVED_PT_NAMES_CF:
        clean = f"{clean} (Folder)"
    cand = clean
    suffix = 2
    while cand.casefold() in used_cf:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_cf.add(cand.casefold())
    return cand


def _resolve_group_pt_color(group_name: str | None, session: SessionContext) -> int | None:
    if not group_name:
        return None
    gui_cfg = session.config.get("gui")
    if not isinstance(gui_cfg, Mapping):
        return None
    groups = gui_cfg.get("groups") or ()
    colors = gui_cfg.get("colors") or ()
    color_name = next(
        (g.get("color") for g in groups if isinstance(g, Mapping) and g.get("name") == group_name),
        None,
    )
    if not color_name:
        return None
    argb = next(
        (c.get("argb") for c in colors if isinstance(c, Mapping) and c.get("name") == color_name),
        None,
    )
    if not argb:
        return None
    return closest_pt_color_index(str(argb))


def build_blank_protools_folders(session: SessionContext) -> list[dict[str, Any]]:
    """Synthesize assignable top-level Routing Folder descriptors from active SessionPrep groups."""
    names: list[str] = []
    seen_cf: set[str] = set()
    gui_cfg = session.config.get("gui")
    raw_groups = (gui_cfg.get("groups") or ()) if isinstance(gui_cfg, Mapping) else ()
    for grp in raw_groups:
        if isinstance(grp, Mapping):
            nm = str(grp.get("name", "")).strip()
            if nm and nm.casefold() not in seen_cf:
                seen_cf.add(nm.casefold())
                names.append(nm)
    has_ungrouped = False
    for entry in session.transfer_manifest:
        nm = (entry.group or "").strip()
        if not nm:
            has_ungrouped = True
            continue
        if nm.casefold() not in seen_cf:
            seen_cf.add(nm.casefold())
            names.append(nm)
    if has_ungrouped and names and "ungrouped" not in seen_cf:
        names.append("Ungrouped")
    if not names:
        names.append("Tracks")

    used_cf: set[str] = set(_RESERVED_PT_NAMES_CF)
    folders: list[dict[str, Any]] = []
    for idx, nm in enumerate(names):
        safe_nm = _safe_blank_folder_name(nm, used_cf)
        folders.append({
            "id": f"{_BLANK_FOLDER_PREFIX}{nm}",
            "name": safe_nm,
            "group_name": nm,
            "folder_type": "routing",
            "index": idx + 1,
            "parent_id": None,
            "input_bus_name": safe_nm,
            "output_bus_name": "Out 1-2",
            "is_blank_auto": True,
        })
    return folders


def build_blank_protools_ptx_bytes(
    session: SessionContext,
    folders: Sequence[Mapping[str, Any]] | None = None,
    *,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    pan_law_db: float = -3.0,
    apply_track_colors: bool = True,
) -> bytes:
    """Synthesize an in-memory blank Pro Tools ``.ptx`` template with Routing Folders per group."""
    effective_folders = list(folders) if folders else build_blank_protools_folders(session)
    audio_spec = resolve_target_audio_spec(
        session.output_tracks,
        template_sample_rate=sample_rate or 48000,
        template_bit_depth=bit_depth or 24,
    )
    sr = sample_rate if sample_rate is not None else audio_spec.sample_rate
    bd = bit_depth if bit_depth is not None else audio_spec.bit_depth
    builder = PtxSessionBuilder(
        sample_rate=sr,
        bit_depth=bd,
        main_out="Out 1-2",
        pan_depth_db=_snap_pt_pan_depth_db(pan_law_db),
    )
    used_folder_cf: set[str] = set(_RESERVED_PT_NAMES_CF)
    used_bus_cf: set[str] = set(_RESERVED_PT_NAMES_CF)
    for fdict in effective_folders:
        raw_name = str(fdict.get("name") or fdict.get("group_name") or "Tracks").strip()
        folder_name = _safe_blank_folder_name(raw_name or "Tracks", used_folder_cf)
        bus_base = str(fdict.get("input_bus_name") or folder_name).strip() or folder_name
        bus_name = _safe_blank_folder_name(bus_base, used_bus_cf)
        bus = builder.add_bus(bus_name, format="Stereo")
        grp_name = str(fdict.get("group_name") or folder_name)
        color_idx = _resolve_group_pt_color(grp_name, session) if apply_track_colors else None
        builder.add_folder(
            folder_name,
            routing=True,
            format="Stereo",
            input=bus,
            output="Out 1-2",
            color=color_idx,
        )
    return builder.to_bytes()


def write_blank_protools_ptxt(
    session: SessionContext,
    dest_path: str | Path,
    folders: Sequence[Mapping[str, Any]] | None = None,
    *,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    pan_law_db: float = -3.0,
    apply_track_colors: bool = True,
) -> Path:
    """Write a synthesized blank Pro Tools template to *dest_path* and return its ``Path``."""
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = build_blank_protools_ptx_bytes(
        session,
        folders,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        pan_law_db=pan_law_db,
        apply_track_colors=apply_track_colors,
    )
    out.write_bytes(raw)
    return out
