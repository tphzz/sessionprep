"""Zero-template Blank DAWproject synthesis helpers (DAWProject 1.0 XSD compliant)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import io
import re
from typing import Any
from xml.etree import ElementTree as ET
import zipfile

from ..models import SessionContext

BLANK_DAWPROJECT_INSTANCE_ID = "dawproject_blank"
BLANK_DAWPROJECT_DISPLAY_NAME = "Blank DAWproject"
_BLANK_ID_PREFIX = "sp_blank_folder_"
_RESERVED_DP_NAMES_CF: frozenset[str] = frozenset({"master", "main", "stereo out"})
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _safe_blank_folder_name(raw_name: str, used_cf: set[str]) -> str:
    clean = " ".join((raw_name or "").replace("/", " - ").split()).strip(" -") or "Tracks"
    if clean.casefold() in _RESERVED_DP_NAMES_CF:
        clean = f"{clean} (Bus)"
    cand = clean
    suffix = 2
    while cand.casefold() in used_cf:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_cf.add(cand.casefold())
    return cand


def _blank_folder_xml_id(raw_name: str, used_ids: set[str]) -> str:
    slug = _NON_SLUG_RE.sub("_", (raw_name or "").strip().lower()).strip("_") or "tracks"
    base = f"{_BLANK_ID_PREFIX}{slug}"
    cand = base
    suffix = 2
    while cand in used_ids:
        cand = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(cand)
    return cand


def _argb_to_rgb_hex(argb: str) -> str | None:
    s = (argb or "").strip().lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return f"#{s.lower()}"
    return None


def _resolve_group_rgb(group_name: str | None, session: SessionContext) -> str | None:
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
    return _argb_to_rgb_hex(str(argb)) if argb else None


def build_blank_dawproject_folders(session: SessionContext) -> list[dict[str, Any]]:
    """Synthesize assignable top-level Submix Folder descriptors from active SessionPrep groups."""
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

    used_cf: set[str] = set(_RESERVED_DP_NAMES_CF)
    used_ids: set[str] = set()
    folders: list[dict[str, Any]] = []
    for idx, nm in enumerate(names):
        safe_nm = _safe_blank_folder_name(nm, used_cf)
        folders.append({
            "id": _blank_folder_xml_id(nm, used_ids),
            "name": safe_nm,
            "group_name": nm,
            "folder_type": "routing",
            "index": idx,
            "parent_id": None,
            "bus_name": safe_nm,
            "has_direct_bus": True,
            "output_bus_name": "Master",
            "is_blank_auto": True,
        })
    return folders


def _alloc_xml_id(next_id: list[int], used_ids: set[str]) -> str:
    while True:
        val = f"id{next_id[0]}"
        next_id[0] += 1
        if val not in used_ids:
            used_ids.add(val)
            return val


def _append_default_channel(
    parent: ET.Element,
    *,
    next_id: list[int],
    used_ids: set[str],
    name: str,
    role: str,
    destination: str | None = None,
    color: str | None = None,
) -> str:
    cid = _alloc_xml_id(next_id, used_ids)
    attrs: dict[str, str] = {
        "id": cid,
        "name": name,
        "role": role,
        "audioChannels": "2",
    }
    if destination:
        attrs["destination"] = destination
    if color:
        attrs["color"] = color
    ch_el = ET.SubElement(parent, "Channel", attrs)
    ET.SubElement(ch_el, "Mute", {"id": _alloc_xml_id(next_id, used_ids), "name": "Mute", "value": "false"})
    ET.SubElement(
        ch_el,
        "Pan",
        {"id": _alloc_xml_id(next_id, used_ids), "name": "Pan", "unit": "normalized", "min": "0.0", "max": "1.0", "value": "0.5"},
    )
    ET.SubElement(
        ch_el,
        "Volume",
        {"id": _alloc_xml_id(next_id, used_ids), "name": "Volume", "unit": "linear", "min": "0.0", "max": "2.0", "value": "1.0"},
    )
    return cid


def build_blank_dawproject_bytes(
    session: SessionContext,
    folders: Sequence[Mapping[str, Any]] | None = None,
    *,
    project_name: str = "",
    apply_track_colors: bool = True,
) -> bytes:
    """Synthesize a strict DAWProject 1.0 XSD-valid in-memory ``.dawproject`` ZIP archive."""
    effective_folders = list(folders) if folders else build_blank_dawproject_folders(session)
    next_id = [0]
    used_ids: set[str] = set()

    from .._version import __version__

    project = ET.Element("Project", {"version": "1.0"})
    ET.SubElement(project, "Application", {"name": "SessionPrep", "version": __version__})

    transport = ET.SubElement(project, "Transport")
    ET.SubElement(transport, "Tempo", {"id": _alloc_xml_id(next_id, used_ids), "unit": "bpm", "value": "120.0"})
    ET.SubElement(
        transport, "TimeSignature", {"id": _alloc_xml_id(next_id, used_ids), "numerator": "4", "denominator": "4"}
    )

    structure = ET.SubElement(project, "Structure")
    master_track = ET.SubElement(
        structure,
        "Track",
        {"id": _alloc_xml_id(next_id, used_ids), "name": "Master", "contentType": "audio", "loaded": "true"},
    )
    master_cid = _append_default_channel(
        master_track, next_id=next_id, used_ids=used_ids, name="Master", role="master"
    )

    for fdict in effective_folders:
        fname = str(fdict.get("name") or fdict.get("group_name") or "Tracks").strip() or "Tracks"
        fid = str(fdict.get("id") or "").strip()
        if not fid or fid in used_ids or not re.match(r"^[A-Za-z_][A-Za-z0-9._-]*$", fid):
            fid = _blank_folder_xml_id(fname, used_ids)
        else:
            used_ids.add(fid)
        grp_name = str(fdict.get("group_name") or fname)
        color = _resolve_group_rgb(grp_name, session) if apply_track_colors else None
        t_attrs: dict[str, str] = {
            "id": fid,
            "name": fname,
            "contentType": "tracks",
            "loaded": "true",
        }
        if color:
            t_attrs["color"] = color
        folder_el = ET.SubElement(structure, "Track", t_attrs)
        _append_default_channel(
            folder_el,
            next_id=next_id,
            used_ids=used_ids,
            name=fname,
            role="submix",
            destination=master_cid,
            color=color,
        )

    arrangement = ET.SubElement(project, "Arrangement", {"id": _alloc_xml_id(next_id, used_ids)})
    ET.SubElement(arrangement, "Lanes", {"id": _alloc_xml_id(next_id, used_ids), "timeUnit": "seconds"})
    ET.SubElement(project, "Scenes")

    meta = ET.Element("MetaData")
    title = (project_name or getattr(session, "project_name", "") or "").strip()
    if title:
        t_el = ET.SubElement(meta, "Title")
        t_el.text = title

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.xml", ET.tostring(meta, encoding="utf-8", xml_declaration=True))
        zf.writestr("project.xml", ET.tostring(project, encoding="utf-8", xml_declaration=True))
    return buf.getvalue()
