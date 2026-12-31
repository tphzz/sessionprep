"""Unified 6-DAW Phase 3 ``Routing & Folders`` tree presenter and Downstream Buses & Auxes renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
import os
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem

from sessionpreplib.daw_processor import is_repaired_transfer_track
from sessionpreplib.daw_processors.ardour_signal_flow import (
    REGION_GAIN_ARDOUR_MODES,
    resolve_ardour_track_staging,
)
from sessionpreplib.daw_processors.cubase_signal_flow import (
    CLIP_GAIN_CUBASE_MODES,
    resolve_cubase_track_staging,
)
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    CLIP_GAIN_DAWPROJECT_MODES,
    resolve_dawproject_track_staging,
)
from sessionpreplib.daw_processors.logic_signal_flow import (
    REGION_GAIN_LOGIC_MODES,
    resolve_logic_track_staging,
)
from sessionpreplib.daw_processors.reaper_signal_flow import (
    ITEM_GAIN_REAPER_MODES,
    resolve_reaper_track_staging,
)
from sessionpreplib.daw_processors.studiopro_signal_flow import (
    CLIP_GAIN_STUDIOPRO_MODES,
    TRIM_PLUGIN_INPUT_FX,
    resolve_studiopro_track_staging,
)
from sessionpreplib.daw_processors.template_topology import (
    DawNodePlan,
    DawTemplateNode,
    DawTemplateTopology,
)
from sessionpreplib.models import SessionContext, TransferEntry

from ..state import WorkspaceState
from ..theme import COLORS
from ..tracks.group_utils import tint_group_color

_PRUNED_FATES: frozenset[str] = frozenset({"pruned_empty", "pruned_orphan", "hidden_powered_off"})


@dataclass(frozen=True)
class FolderTreeRenderContext:
    """Immutable pre-resolved lookup tables and icons for one Phase 3 tree render pass."""

    state: WorkspaceState
    session: SessionContext
    mode: str
    opts: dict[str, Any]
    topo: DawTemplateTopology | None
    primary_folders: list[dict[str, Any]]
    children_map: dict[str | None, list[dict[str, Any]]]
    folder_tracks: dict[str, list[str]]
    track_map: dict[str, Any]
    entry_map: dict[str, TransferEntry]
    gcm: dict[str, str]
    routing_icon: QIcon
    fx_icon: QIcon
    basic_icon: QIcon
    bus_icon: QIcon
    column_count: int


def make_folder_icon(color_hex: str) -> QIcon:
    """Paint a compact rounded square icon for folder rows."""
    sz = 14
    pix = QPixmap(sz, sz)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color_hex))
    p.setPen(QPen(QColor(color_hex).darker(130), 1))
    p.drawRoundedRect(1, 1, sz - 2, sz - 2, 3, 3)
    p.end()
    return QIcon(pix)


def make_bus_icon(color_hex: str) -> QIcon:
    """Paint a compact circular node icon distinguishing read-only downstream bus/aux rows."""
    sz = 14
    pix = QPixmap(sz, sz)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color_hex))
    p.setPen(QPen(QColor(color_hex).darker(135), 1))
    p.drawEllipse(3, 3, sz - 6, sz - 6)
    p.end()
    return QIcon(pix)


def partition_primary_and_legacy_aux(
    folders: Sequence[dict[str, Any]],
    assignments: Mapping[str, str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Keep primary folders + any legacy assigned ``aux`` rows; move unassigned legacy ``aux`` rows out."""
    has_non_aux = any(str(f.get("folder_type", "")).lower() != "aux" for f in folders)
    if not has_non_aux:
        return list(folders), set()
    assigned_fids = set(assignments.values())
    primary: list[dict[str, Any]] = []
    demoted_ids: set[str] = set()
    for folder in folders:
        fid = str(folder.get("id", ""))
        ftype = str(folder.get("folder_type", "")).lower()
        if ftype == "aux" and fid not in assigned_fids:
            demoted_ids.add(fid)
            continue
        primary.append(folder)
    return primary, demoted_ids


def format_node_fate_suffix(
    plan: DawNodePlan,
    *,
    is_blank_project: bool = False,
) -> tuple[str, str]:
    """Return ``(fate_tag, color_hex)`` matching the 7-state cross-DAW export-fate contract."""
    fate = plan.fate
    if fate == "active":
        return "", COLORS["metadata"]
    if fate == "active_parallel":
        return "Active (parallel)", COLORS["metadata"]
    if fate == "preserved_fx":
        return "Preserved (FX)", COLORS["information"]
    if fate == "pruned_empty":
        return ("Omitted (empty)" if is_blank_project else "Pruned (empty)"), COLORS["dim"]
    if fate == "pruned_orphan":
        return "Pruned (orphan)", COLORS["dim"]
    if fate == "hidden_powered_off":
        return "Hidden & powered off", COLORS["dim"]
    if "mixer-only" in plan.fate_reason.lower():
        return "Kept (mixer-only)", COLORS["dim"]
    if "no upstream template feeders" in plan.fate_reason.lower():
        return "Kept (standalone)", COLORS["dim"]
    return "Kept (cleanup off)", COLORS["dim"]


def format_node_routing_status(
    plan: DawNodePlan | None,
    *,
    fallback_chain: str = "",
    is_blank_project: bool = False,
) -> tuple[str, str]:
    """Format Column 3 (``Routing & Status``) with full output chain first and trailing fate tag."""
    if plan is None:
        return (fallback_chain or "\u2014"), COLORS["metadata"]
    chain = plan.output_chain_text or fallback_chain
    tag, color = format_node_fate_suffix(plan, is_blank_project=is_blank_project)
    if tag and chain:
        return f"{chain} \u00b7 {tag}", color
    if chain:
        return chain, color
    if tag:
        return tag, color
    return "Active", COLORS["metadata"]


def build_node_tooltip(
    node: DawTemplateNode | None,
    plan: DawNodePlan | None,
    *,
    fallback_name: str = "",
) -> str:
    """Build structured HTML hover tooltip showing full chain, feeders, and cascading cleanup."""
    title = escape((plan.name if plan else None) or (node.name if node else None) or fallback_name)
    role = escape(node.role_label) if (node and node.role_label) else ""
    hdr = f"{title} ({role})" if role else title
    rows: list[tuple[str, str]] = []
    if plan is not None:
        if plan.output_chain_text:
            rows.append(("Routing", plan.output_chain_text))
        rows.append(("Export fate", plan.fate_reason))
        if plan.assigned_track_count > 0:
            rows.append(("Assigned tracks", str(plan.assigned_track_count)))
        if plan.live_feeders:
            rows.append(("Live feeders", ", ".join(plan.live_feeders)))
        if plan.pruned_feeders:
            rows.append(("Pruned feeders", ", ".join(plan.pruned_feeders)))
        casc: list[str] = [*plan.pruned_downstream_buses, *plan.pruned_vcas]
        if casc:
            verb = "Also hides" if plan.fate == "hidden_powered_off" else "Also prunes"
            rows.append((verb, ", ".join(casc)))
    if not rows:
        return ""
    body = "".join(
        f'<div style="margin-top:2px;"><span style="color:{COLORS["metadata"]};">{escape(k)}:</span> '
        f'<span style="color:{COLORS["text"]};">{escape(v)}</span></div>'
        for k, v in rows
    )
    return f'<div style="color:{COLORS["heading"]}; font-weight:600; margin-bottom:2px;">{hdr}</div>{body}'


def _apply_row_tooltip(item: QTreeWidgetItem, tooltip_html: str, col_count: int) -> None:
    if not tooltip_html:
        return
    for col in range(col_count):
        item.setToolTip(col, tooltip_html)


def _lookup_folder_node_and_plan(
    topo: DawTemplateTopology | None,
    folder: dict[str, Any],
) -> tuple[DawTemplateNode | None, DawNodePlan | None]:
    if topo is None:
        return None, None
    fid = str(folder.get("id", ""))
    fname = str(folder.get("name", ""))
    return topo.snapshot.lookup_node(fid, fname), topo.lookup_plan(fid, fname)


def _folder_bus_role_cell(
    folder: dict[str, Any],
    node: DawTemplateNode | None,
    *,
    mode: str,
) -> tuple[str, str]:
    if node is not None:
        if node.node_kind == "fx_folder":
            return "FX Folder", COLORS["information"]
        if mode == "protools" and node.input_bus:
            return f"Bus: {node.input_bus}", COLORS["text"]
        if node.role_label:
            is_basic = node.node_kind == "basic_folder"
            return node.role_label, COLORS["metadata"] if is_basic else COLORS["text"]
    ftype = str(folder.get("folder_type", "routing")).lower()
    if mode == "protools":
        bus = str(folder.get("input_bus_name") or (folder.get("name") if folder.get("is_blank_auto") else "") or "")
        return (f"Bus: {bus}", COLORS["text"]) if bus else ("Basic Folder", COLORS["metadata"])
    if ftype == "aux":
        return "Group Bus", COLORS["text"]
    if ftype in ("basic", "basicfolder"):
        return "Basic Folder", COLORS["metadata"]
    if mode == "logic":
        return "Summing Stack", COLORS["text"]
    if mode == "dawproject":
        return "Submix Folder", COLORS["text"]
    if mode == "ardour":
        return "Group + Bus", COLORS["text"]
    return "Folder Bus", COLORS["text"]


def _protools_folder_slot_cell(
    folder: dict[str, Any],
    node: DawTemplateNode | None,
    plan: DawNodePlan | None,
    member_count: int,
    opts: dict[str, Any],
) -> tuple[str, str]:
    if plan is not None and plan.fate in _PRUNED_FATES:
        return "\u2014", COLORS["dim"]
    if plan is not None and plan.fate == "preserved_fx":
        return "FX Return", COLORS["metadata"]
    vca_val = node.vca_track if node is not None else None
    vca = vca_val if (vca_val and opts.get("link_template_vcas", True) and str(opts.get("group_type", "")).lower() != "edit") else None
    if not opts.get("auto_group_folders", True):
        return "Auto-grouping off", COLORS["dim"]
    if member_count > 0:
        if vca:
            return f"Group: {folder['name']} \u2192 {vca}", COLORS["clean"]
        if folder.get("is_blank_auto"):
            return f"Group: {folder['name']} ({opts.get('group_type', 'Mix/Edit')})", COLORS["metadata"]
        return f"Group: {folder['name']} (no VCA)", COLORS["metadata"]
    if vca:
        return f"VCA: {vca} (0 tracks)", COLORS["dim"]
    return "\u2014", COLORS["dim"]


def _dawproject_folder_slot_cell(
    folder: dict[str, Any],
    plan: DawNodePlan | None,
    member_count: int,
    opts: dict[str, Any],
    topo: DawTemplateTopology | None,
) -> tuple[str, str]:
    if plan is not None and plan.fate in _PRUNED_FATES:
        return "\u2014", COLORS["dim"]
    if plan is not None and plan.fate == "preserved_fx":
        return "FX Return", COLORS["metadata"]
    donor = topo.donor_plugin_name if topo is not None else None
    has_cal = bool(topo.has_calibrated_donor) if topo is not None else False
    is_clip = opts.get("gain_mode") in CLIP_GAIN_DAWPROJECT_MODES
    is_trim = opts.get("gain_mode") in ("trim_and_fader", "trim_unity")
    if not opts.get("insert_track_trim", False):
        return ("Clip Gain" if (is_clip and member_count > 0) else "\u2014"), COLORS["dim"]
    if member_count == 0:
        return "\u2014", COLORS["dim"]
    if donor:
        tag = "calibrated" if (opts.get("apply_trim_gain", True) and has_cal and is_trim) else "0.0 dB"
        return f"Children: {donor} ({tag})", COLORS["clean"]
    return ("Fader fallback" if folder.get("is_blank_auto") else "No VST3 donor"), COLORS["attention"]


def _folder_slot_cell(
    folder: dict[str, Any],
    node: DawTemplateNode | None,
    plan: DawNodePlan | None,
    member_count: int,
    ctx: FolderTreeRenderContext,
) -> tuple[str, str]:
    mode, opts = ctx.mode, ctx.opts
    if mode == "protools":
        return _protools_folder_slot_cell(folder, node, plan, member_count, opts)
    if mode == "dawproject":
        return _dawproject_folder_slot_cell(folder, plan, member_count, opts, ctx.topo)
    if plan is not None and plan.fate in _PRUNED_FATES:
        return "\u2014", COLORS["dim"]
    if plan is not None and plan.fate == "preserved_fx":
        return "FX Return", COLORS["metadata"]
    populated = member_count > 0 or (plan is not None and plan.fate in ("active", "active_parallel"))
    if not populated:
        return "\u2014", COLORS["dim"]
    stage_bus = bool(opts.get("stage_bus_faders", True))
    is_blank = bool(opts.get("is_blank_project", False))
    if mode == "reaper":
        if is_blank:
            if member_count > 1 and stage_bus:
                return "Bus: JSFX utility/volume", COLORS["clean"]
            return "Unity folder", COLORS["metadata"]
        return ("Bus: Slot 1 Trim" if stage_bus else "Unity folder"), (COLORS["clean"] if stage_bus else COLORS["metadata"])
    if mode == "logic":
        return ("Bus: Utility \u2192 Gain" if stage_bus else "Summing Stack"), (COLORS["clean"] if stage_bus else COLORS["metadata"])
    if mode == "studiopro":
        tlbl = "Input Trim" if opts.get("trim_plugin") == TRIM_PLUGIN_INPUT_FX else "Slot 1 Mixtool"
        has_bus = is_blank or bool(folder.get("bus_name") or (node and node.bus_name))
        return (f"Bus: {tlbl}", COLORS["clean"]) if (has_bus and stage_bus) else ("Bus Folder" if has_bus else "Plain Folder", COLORS["metadata"])
    if mode == "cubase":
        has_bus = is_blank or bool(folder.get("bus_name") or (node and node.bus_name))
        return ("Bus: Pre-Gain", COLORS["clean"]) if (has_bus and stage_bus) else ("Folder + Group" if has_bus else "Plain Folder", COLORS["metadata"])
    if mode == "ardour":
        has_bus = is_blank or bool(folder.get("bus_name") or (node and node.bus_name))
        return ("Bus: Input Trim", COLORS["clean"]) if (has_bus and stage_bus) else ("Group + Bus" if has_bus else "RouteGroup", COLORS["metadata"])
    return "\u2014", COLORS["dim"]


def _decorate_folder_item(
    item: QTreeWidgetItem,
    folder: dict[str, Any],
    member_count: int,
    ctx: FolderTreeRenderContext,
) -> None:
    node, plan = _lookup_folder_node_and_plan(ctx.topo, folder)
    if node is not None and node.node_kind == "fx_folder":
        item.setIcon(0, ctx.fx_icon)
    elif node is not None and node.node_kind == "basic_folder":
        item.setIcon(0, ctx.basic_icon)
    else:
        item.setIcon(0, ctx.routing_icon if folder.get("folder_type") != "basic" else ctx.basic_icon)
    if plan is not None and plan.fate in _PRUNED_FATES:
        item.setForeground(0, QColor(COLORS["dim"]))
    elif plan is not None and plan.fate == "preserved_fx":
        item.setForeground(0, QColor(COLORS["text"]))

    if ctx.column_count < 4:
        return
    role_txt, role_col = _folder_bus_role_cell(folder, node, mode=ctx.mode)
    item.setText(1, role_txt)
    item.setForeground(1, QColor(COLORS["dim"] if (plan and plan.fate in _PRUNED_FATES) else role_col))

    slot_txt, slot_col = _folder_slot_cell(folder, node, plan, member_count, ctx)
    item.setText(2, slot_txt)
    item.setForeground(2, QColor(slot_col))

    is_blank = bool(ctx.opts.get("is_blank_project", False))
    raw_out = str(folder.get("output_bus_name") or "").strip()
    if is_blank:
        master = ctx.topo.snapshot.master_name if ctx.topo is not None else (raw_out or "Master")
        fallback = f"\u2192 {master}"
    elif raw_out:
        fallback = f"\u2192 {raw_out}"
    else:
        fallback = ""
    route_txt, route_col = format_node_routing_status(plan, fallback_chain=fallback, is_blank_project=is_blank)
    if is_blank and plan is not None and plan.fate == "active" and ctx.opts.get("apply_track_colors", True):
        route_txt = f"{route_txt} \u00b7 Group Color"
    item.setText(3, route_txt)
    item.setForeground(3, QColor(route_col))
    _apply_row_tooltip(item, build_node_tooltip(node, plan, fallback_name=str(folder.get("name", ""))), ctx.column_count)


def _track_slot_cell(
    folder: dict[str, Any],
    track: Any,
    ctx: FolderTreeRenderContext,
) -> tuple[str, str]:
    mode, opts, session = ctx.mode, ctx.opts, ctx.session
    if mode == "protools":
        grp_on = bool(opts.get("auto_group_folders", True))
        return (f"member of {folder['name']}", COLORS["metadata"]) if grp_on else ("\u2014", COLORS["dim"])
    if mode == "dawproject":
        donor = ctx.topo.donor_plugin_name if ctx.topo is not None else None
        has_cal = bool(ctx.topo.has_calibrated_donor) if ctx.topo is not None else False
        if not (opts.get("insert_track_trim") and donor):
            return "\u2014", COLORS["dim"]
        tag = _dawproject_track_trim_tag(session, track, ctx.topo, opts, has_cal=has_cal)
        return f"{donor} ({tag})", COLORS["metadata"]
    if track is None:
        return "\u2014", COLORS["dim"]
    try:
        if mode == "reaper":
            plan = resolve_reaper_track_staging(
                session, track, gain_mode=opts["gain_mode"],
                apply_trim_gain=bool(opts["insert_track_trim"] and opts["apply_trim_gain"]),
                fader_ceiling_db=float(opts["fader_ceiling_db"]),
            )
            if opts["gain_mode"] in ITEM_GAIN_REAPER_MODES:
                return f"Item Gain ({plan.clip_gain_db:+.1f} dB)", COLORS["metadata"]
            return (f"Slot 1 Trim ({plan.trim_gain_db:+.1f} dB)", COLORS["metadata"]) if opts["insert_track_trim"] else ("\u2014", COLORS["dim"])
        if mode == "logic":
            plan = resolve_logic_track_staging(
                session, track, gain_mode=opts["gain_mode"],
                apply_trim_gain=bool(opts["insert_track_trim"] and opts["apply_trim_gain"]),
                fader_ceiling_db=float(opts["fader_ceiling_db"]),
            )
            if opts["gain_mode"] in REGION_GAIN_LOGIC_MODES:
                return f"Region Gain ({int(round(plan.clip_gain_db)):+d} dB)", COLORS["metadata"]
            return (f"Utility \u2192 Gain ({plan.trim_gain_db:+.1f} dB)", COLORS["metadata"]) if opts["insert_track_trim"] else ("\u2014", COLORS["dim"])
        if mode == "studiopro":
            plan = resolve_studiopro_track_staging(
                session, track, gain_mode=opts["gain_mode"],
                apply_trim_gain=bool(opts["insert_track_trim"] and opts["apply_trim_gain"]),
                fader_ceiling_db=float(opts["fader_ceiling_db"]),
            )
            if opts["gain_mode"] in CLIP_GAIN_STUDIOPRO_MODES:
                return f"Clip Gain ({plan.clip_gain_db:+.1f} dB)", COLORS["metadata"]
            tlbl = "Input Trim" if opts["trim_plugin"] == TRIM_PLUGIN_INPUT_FX else "Mixtool"
            return (f"{tlbl} ({plan.trim_gain_db:+.1f} dB)", COLORS["metadata"]) if opts["insert_track_trim"] else ("\u2014", COLORS["dim"])
        if mode == "cubase":
            plan = resolve_cubase_track_staging(
                session, track, gain_mode=opts["gain_mode"],
                apply_trim_gain=bool(opts["insert_track_trim"] and opts["apply_trim_gain"]),
                fader_ceiling_db=float(opts["fader_ceiling_db"]),
            )
            if opts["gain_mode"] in CLIP_GAIN_CUBASE_MODES:
                return f"Clip Gain ({plan.clip_gain_db:+.1f} dB)", COLORS["metadata"]
            return (f"Pre-Gain ({plan.trim_gain_db:+.1f} dB)", COLORS["metadata"]) if opts["insert_track_trim"] else ("\u2014", COLORS["dim"])
        if mode == "ardour":
            plan = resolve_ardour_track_staging(
                session, track, gain_mode=opts["gain_mode"],
                apply_trim_gain=bool(opts["insert_track_trim"] and opts["apply_trim_gain"]),
                fader_ceiling_db=float(opts["fader_ceiling_db"]),
            )
            if opts["gain_mode"] in REGION_GAIN_ARDOUR_MODES:
                return f"Region Gain ({plan.clip_gain_db:+.1f} dB)", COLORS["metadata"]
            return (f"Input Trim ({plan.trim_gain_db:+.1f} dB)", COLORS["metadata"]) if opts["insert_track_trim"] else ("\u2014", COLORS["dim"])
    except ValueError:
        return "Clip Gain", COLORS["metadata"]
    return "\u2014", COLORS["dim"]


def _dawproject_track_trim_tag(
    session: SessionContext,
    track: Any,
    topo: DawTemplateTopology | None,
    opts: dict[str, Any],
    *,
    has_cal: bool,
) -> str:
    if opts.get("gain_mode") in CLIP_GAIN_DAWPROJECT_MODES or not (opts.get("apply_trim_gain", True) and has_cal):
        return "0.0 dB"
    if track is None:
        return "calibrated"
    try:
        plan = resolve_dawproject_track_staging(
            session, track, gain_mode=opts["gain_mode"], apply_trim_gain=True,
            fader_ceiling_db=float(opts["fader_ceiling_db"]),
            leaf_trim_min_db=topo.donor_min_db if topo else None,
            leaf_trim_max_db=topo.donor_max_db if topo else None,
        )
        return "0.0 dB" if abs(plan.trim_gain_db) < 0.05 else f"{plan.trim_gain_db:+.1f} dB"
    except ValueError:
        return "calibrated"


def _resolve_folder_routing_label(
    folder: dict[str, Any],
    node: DawTemplateNode | None,
    topo: DawTemplateTopology | None,
) -> str:
    if node is not None:
        if node.resolved_routing_label:
            return node.resolved_routing_label
        if node.resolved_routing_target and topo is not None:
            tgt_node = topo.snapshot.nodes_by_id.get(node.resolved_routing_target)
            if tgt_node is not None:
                return tgt_node.input_bus or tgt_node.bus_name or tgt_node.name
        if node.bus_name or node.input_bus:
            return node.bus_name or node.input_bus or ""
        if node.node_kind == "basic_folder":
            return ""
    return str(folder.get("bus_name") or folder.get("input_bus_name") or "")


def _track_routing_cell(
    folder: dict[str, Any],
    ctx: FolderTreeRenderContext,
) -> tuple[str, str]:
    mode, opts = ctx.mode, ctx.opts
    node, _plan = _lookup_folder_node_and_plan(ctx.topo, folder)
    master = ctx.topo.snapshot.master_name if ctx.topo is not None else "Master"
    fname = str(folder.get("name", ""))
    target_lbl = _resolve_folder_routing_label(folder, node, ctx.topo)

    if mode == "protools":
        if not opts.get("auto_route", True):
            return f"\u2192 {master} (auto-route off)", COLORS["dim"]
        return (f"\u2192 Bus: {target_lbl}", COLORS["text"]) if target_lbl else ("\u2014", COLORS["metadata"])
    if mode == "studiopro":
        if not opts.get("auto_route_folders", True):
            return f"\u2192 {master} (auto-route off)", COLORS["dim"]
        return (f"\u2192 Bus: {target_lbl}", COLORS["text"]) if target_lbl else (f"\u2192 {master}", COLORS["text"])
    if mode == "cubase":
        if not opts.get("auto_route_folders", True):
            return f"\u2192 {master} (auto-route off)", COLORS["dim"]
        return (f"\u2192 Group: {target_lbl}", COLORS["text"]) if target_lbl else (f"\u2192 {master}", COLORS["text"])
    if mode == "ardour":
        if not opts.get("auto_route_folders", True):
            return f"\u2192 {master} (auto-route off)", COLORS["dim"]
        return (f"Auto-routed \u2192 {target_lbl} (AudioBus)", COLORS["text"]) if target_lbl else (f"\u2192 {master}", COLORS["text"])
    if mode == "logic":
        return f"\u2192 Stack: {fname}", COLORS["text"]
    if mode == "reaper":
        return f"\u2192 Folder: {fname}", COLORS["text"]
    if mode == "dawproject":
        return (f"\u2192 Bus: {target_lbl}", COLORS["text"]) if target_lbl else (f"\u2192 {master}", COLORS["text"])
    return "\u2014", COLORS["metadata"]


def _add_track_item(
    parent_item: QTreeWidgetItem,
    folder: dict[str, Any],
    fname: str,
    ctx: FolderTreeRenderContext,
) -> None:
    track_item = QTreeWidgetItem(parent_item)
    te = ctx.entry_map.get(fname)
    out_fn = te.output_filename if te else fname
    tc = ctx.track_map.get(out_fn)
    repaired_tag = (
        "  (repaired WAV)"
        if (tc is not None and is_repaired_transfer_track(ctx.session, tc))
        else ""
    )
    if te:
        default_stem = os.path.splitext(te.output_filename)[0]
        label = (
            f"{te.daw_track_name}  \u2190 {te.output_filename}{repaired_tag}"
            if te.daw_track_name != default_stem
            else f"{fname}{repaired_tag}"
        )
    else:
        label = f"{fname}{repaired_tag}"
    track_item.setText(0, label)
    track_item.setData(0, Qt.ItemDataRole.UserRole, fname)
    track_item.setData(0, Qt.ItemDataRole.UserRole + 1, "track")
    track_item.setFlags(
        (track_item.flags() | Qt.ItemFlag.ItemIsDragEnabled) & ~Qt.ItemFlag.ItemIsDropEnabled
    )
    if ctx.column_count >= 4:
        track_item.setText(1, "\u2014")
        track_item.setForeground(1, QColor(COLORS["metadata"]))
        slot_txt, slot_col = _track_slot_cell(folder, tc, ctx)
        track_item.setText(2, slot_txt)
        track_item.setForeground(2, QColor(slot_col))
        route_txt, route_col = _track_routing_cell(folder, ctx)
        track_item.setText(3, route_txt)
        track_item.setForeground(3, QColor(route_col))
    if tc and tc.group:
        tint = tint_group_color(ctx.state, tc.group, ctx.gcm)
        if tint:
            for col in range(ctx.column_count):
                track_item.setBackground(col, tint)


def _add_folder_subtree(
    parent_widget: Any,
    folder: dict[str, Any],
    ctx: FolderTreeRenderContext,
) -> None:
    item = QTreeWidgetItem(parent_widget)
    item.setText(0, folder["name"])
    item.setData(0, Qt.ItemDataRole.UserRole, folder["id"])
    item.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")
    item.setFlags(
        (item.flags() | Qt.ItemFlag.ItemIsDropEnabled) & ~Qt.ItemFlag.ItemIsDragEnabled
    )
    member_fnames = ctx.folder_tracks.get(folder["id"], [])
    _decorate_folder_item(item, folder, len(member_fnames), ctx)
    for fname in member_fnames:
        _add_track_item(item, folder, fname, ctx)
    for child in ctx.children_map.get(folder["id"], []):
        _add_folder_subtree(item, child, ctx)
    item.setExpanded(True)


def _downstream_bus_slot_cell(
    node: DawTemplateNode,
    plan: DawNodePlan,
    ctx: FolderTreeRenderContext,
) -> tuple[str, str]:
    if plan.fate in _PRUNED_FATES or plan.fate == "preserved_kept":
        return "\u2014", COLORS["dim"]
    if plan.fate == "preserved_fx":
        return "FX Return", COLORS["metadata"]
    if node.vca_track and (ctx.opts.get("link_template_vcas", True) or not node.vca_track_is_conditional):
        return f"VCA: {node.vca_track}", COLORS["metadata"]
    if not ctx.opts.get("stage_bus_faders", True):
        return "\u2014", COLORS["dim"]
    mode = ctx.mode
    if mode == "cubase":
        return "Pre-Gain", COLORS["metadata"]
    if mode == "ardour":
        return "Input Trim", COLORS["metadata"]
    if mode == "logic":
        return "Utility \u2192 Gain", COLORS["metadata"]
    if mode == "studiopro":
        lbl = "Input Trim" if ctx.opts.get("trim_plugin") == TRIM_PLUGIN_INPUT_FX else "Slot 1 Mixtool"
        return lbl, COLORS["metadata"]
    if mode == "reaper":
        return "Slot 1 Trim", COLORS["metadata"]
    if mode == "dawproject":
        return "Slot 1 Trim", COLORS["metadata"]
    if mode == "protools":
        return "Slot A Trim", COLORS["metadata"]
    return "\u2014", COLORS["dim"]


def _append_downstream_buses_section(
    tree: QTreeWidget,
    ctx: FolderTreeRenderContext,
    *,
    downstream_expanded: bool,
) -> QTreeWidgetItem | None:
    topo = ctx.topo
    if topo is None or topo.snapshot.is_blank_project or not topo.snapshot.ordered_bus_ids:
        return None
    primary_ids = {str(f.get("id", "")) for f in ctx.primary_folders}
    bus_ids = [bid for bid in topo.snapshot.ordered_bus_ids if bid not in primary_ids]
    if not bus_ids:
        return None

    section_item = QTreeWidgetItem(tree)
    section_item.setText(0, f"{topo.downstream_section_label(exclude_ids=primary_ids)}   \u2014   Read-only preview")
    section_item.setToolTip(0, "Non-droppable read-only preview of template downstream buses and auxes.")
    section_item.setData(0, Qt.ItemDataRole.UserRole, "__downstream_buses__")
    section_item.setData(0, Qt.ItemDataRole.UserRole + 1, "section")
    section_item.setFlags(
        (section_item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled) & ~Qt.ItemFlag.ItemIsDragEnabled
    )
    bold = QFont(section_item.font(0))
    bold.setWeight(QFont.Weight.DemiBold)
    section_item.setFont(0, bold)
    section_item.setForeground(0, QColor(COLORS["text"]))
    section_bg = QColor("#2a2d32")
    for col in range(ctx.column_count):
        section_item.setBackground(col, section_bg)
    section_item.setFirstColumnSpanned(True)

    for bid in bus_ids:
        node = topo.snapshot.nodes_by_id.get(bid)
        plan = topo.plans_by_id.get(bid)
        if node is None or plan is None:
            continue
        bus_item = QTreeWidgetItem(section_item)
        bus_item.setText(0, node.name)
        bus_item.setData(0, Qt.ItemDataRole.UserRole, bid)
        bus_item.setData(0, Qt.ItemDataRole.UserRole + 1, "bus_preview")
        bus_item.setFlags(
            (bus_item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled) & ~Qt.ItemFlag.ItemIsDragEnabled
        )
        is_dim = plan.fate in _PRUNED_FATES or plan.fate == "preserved_kept"
        icon_obj = ctx.fx_icon if plan.fate == "preserved_fx" else ctx.bus_icon
        bus_item.setIcon(0, icon_obj)
        bus_item.setForeground(0, QColor(COLORS["dim"] if is_dim else COLORS["text"]))
        if ctx.column_count >= 4:
            bus_item.setText(1, node.role_label or "Bus")
            bus_item.setForeground(1, QColor(COLORS["dim"] if is_dim else COLORS["metadata"]))
            slot_txt, slot_col = _downstream_bus_slot_cell(node, plan, ctx)
            bus_item.setText(2, slot_txt)
            bus_item.setForeground(2, QColor(slot_col))
            route_txt, route_col = format_node_routing_status(plan)
            bus_item.setText(3, route_txt)
            bus_item.setForeground(3, QColor(route_col))
            _apply_row_tooltip(bus_item, build_node_tooltip(node, plan), ctx.column_count)

    section_item.setExpanded(bool(downstream_expanded))
    return section_item


def fit_routing_status_column(tree: QTreeWidget) -> None:
    """Size Column 3 (``Routing & Status``) to fit untruncated chains with a 320 px floor."""
    if tree.columnCount() < 4:
        return
    tree.resizeColumnToContents(3)
    content_w = tree.columnWidth(3) + 16
    rem_w = tree.viewport().width() - sum(tree.columnWidth(c) for c in range(3))
    tree.setColumnWidth(3, max(320, content_w, rem_w))


def populate_unified_folder_tree(
    tree: QTreeWidget,
    ctx: FolderTreeRenderContext,
    *,
    downstream_expanded: bool = False,
) -> QTreeWidgetItem | None:
    """Populate *tree* with primary folders and the collapsible ``Downstream Buses & Auxes`` section."""
    tree.setUpdatesEnabled(False)
    try:
        tree.clear()
        for folder in ctx.children_map.get(None, []):
            _add_folder_subtree(tree, folder, ctx)
        section_item = _append_downstream_buses_section(tree, ctx, downstream_expanded=downstream_expanded)
        fit_routing_status_column(tree)
        return section_item
    finally:
        tree.setUpdatesEnabled(True)
