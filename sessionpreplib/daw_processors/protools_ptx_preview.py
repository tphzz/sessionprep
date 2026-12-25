"""Offline Pro Tools ``.ptxt`` template topology inspection and signal-flow preview."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..models import SessionContext, TrackContext
from ..signal_flow import (
    leaf_file_signatures_from_entries,
    resolve_effective_gain_mode,
    signal_flow_attenuate_only,
)
from ..ptx import (
    AaxTrimAvailability,
    LeafAudioInput,
    PtxGroup,
    PtxSession,
    PtxSessionAudit,
    PtxSignalPathRef,
    PtxTrack,
    SignalFlowGraph,
    build_annotated_signal_flow,
)
from .protools_ptx import (
    GAIN_MODE_CLIP_AND_FADER,
    EmptyTrackCleanupPlan,
    ProToolsTrackStaging,
    _build_bus_family_map,
    _find_folder_vca,
    log_ptx_audit_caveats,
    plan_empty_folders_and_vcas,
    plan_folder_groups_and_vcas,
    resolve_protools_track_staging,
    resolve_protools_trim_availability,
)
from .template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    store_cached_template_snapshot,
)
from .template_topology import (
    MASTER_NODE_ID,
    DawTemplateNode,
    DawTemplateSnapshot,
    NodeKind,
    build_blank_topology_snapshot,
)


@dataclass(frozen=True)
class TemplateFolderMeta:
    """Resolved offline routing and VCA metadata for one Pro Tools template folder."""

    folder_id: str
    folder_name: str
    folder_type: str  # "routing" | "basic"
    input_bus: str | None
    resolved_routing_bus: str | None
    vca_track: str | None
    output_chain: str


@dataclass(frozen=True)
class TemplateTopologySummary:
    """Parsed offline ``.ptxt`` folder metadata indexed by folder UUID and lowercase name."""

    ptxt_path: str
    by_id: dict[str, TemplateFolderMeta] = field(default_factory=dict)
    by_name: dict[str, TemplateFolderMeta] = field(default_factory=dict)
    audit: PtxSessionAudit | None = None

    def lookup(self, folder_id: str, folder_name: str) -> TemplateFolderMeta | None:
        return self.by_id.get(folder_id) or self.by_name.get(folder_name.lower())


def resolve_ancestor_routing_bus(ptx: PtxSession, folder: PtxTrack) -> str | None:
    cur: PtxTrack | None = folder
    seen: set[str] = set()
    while cur is not None and cur.name.lower() not in seen:
        seen.add(cur.name.lower())
        if cur.track_type == "RoutingFolder":
            return cur.input_path.name if cur.input_path else None
        cur = ptx.track_by_name(cur.parent_folder_name) if cur.parent_folder_name else None
    return None


_resolve_ancestor_routing_bus = resolve_ancestor_routing_bus


def _trace_output_chain(ptx: PtxSession, start: PtxTrack) -> str:
    by_input: dict[str, PtxTrack] = {}
    for trk in ptx.tracks:
        if trk.track_type in ("RoutingFolder", "Aux") and trk.input_path:
            by_input.setdefault(trk.input_path.name.lower(), trk)
    chain: list[str] = []
    cur: PtxTrack | None = start
    seen: set[str] = {start.name.lower()}
    while cur is not None and cur.main_output is not None and cur.main_output.name:
        out_name = cur.main_output.name
        nxt = by_input.get(out_name.lower())
        if nxt is None:
            if cur.main_output.kind != "bus" or out_name.lower() not in seen:
                chain.append(out_name)
            break
        if nxt.name.lower() in seen:
            break
        seen.add(nxt.name.lower())
        chain.append(nxt.name)
        cur = nxt
    return ("\u2192 " + " \u2192 ".join(chain)) if chain else ""


def _ptx_master_output_name(ptx: PtxSession) -> str:
    for trk in ptx.tracks:
        if trk.track_type == "Master" and trk.main_output and trk.main_output.name:
            return trk.main_output.name
    for trk in ptx.tracks:
        if trk.main_output and trk.main_output.kind == "output" and trk.main_output.name:
            return trk.main_output.name
    return "Out 1-2"


def _ptx_node_id(trk: PtxTrack) -> str:
    if trk.uuid_braced:
        return trk.uuid_braced
    prefix = "vca" if trk.track_type == "Vca" else ("aux" if trk.track_type == "Aux" else "folder")
    return f"{prefix}:{trk.index}:{trk.name}"


def _ptx_classify_fx_and_content(
    ptx: PtxSession,
) -> tuple[set[str], set[str], set[str]]:
    """Return ``(fx_folder_lows, fx_aux_lows, content_folder_lows)`` from pre-existing children."""
    folder_types = ("RoutingFolder", "BasicFolder")
    direct_aux_children: dict[str, list[str]] = {}
    content_folders: set[str] = set()
    parent_of = {t.name.lower(): t.parent_folder_name.lower() for t in ptx.tracks if t.parent_folder_name}
    for trk in ptx.tracks:
        p_low = trk.parent_folder_name.lower() if trk.parent_folder_name else ""
        if not p_low:
            continue
        if trk.track_type == "Aux":
            direct_aux_children.setdefault(p_low, []).append(trk.name.lower())
        elif trk.track_type not in (*folder_types, "Vca"):
            cur = p_low
            while cur:
                content_folders.add(cur)
                cur = parent_of.get(cur, "")
    fx_folders = {f for f, auxes in direct_aux_children.items() if auxes and f not in content_folders}
    fx_auxes = {a for f in fx_folders for a in direct_aux_children[f]}
    return fx_folders, fx_auxes, content_folders


def _ptx_resolve_bus_target(
    ref: PtxSignalPathRef | None,
    input_to_nid: Mapping[str, str],
    bus_family: Mapping[str, set[str]],
    master_name_lc: str,
) -> str | None:
    if ref is None or not ref.name:
        return None
    low = ref.name.lower()
    if low in input_to_nid:
        return input_to_nid[low]
    for fam_bus in bus_family.get(low, ()):
        if fam_bus in input_to_nid:
            return input_to_nid[fam_bus]
    if low == master_name_lc or ref.kind != "bus":
        return MASTER_NODE_ID
    return None


def _ptx_build_vca_nodes(
    ptx: PtxSession,
    id_by_name_lc: Mapping[str, str],
    folder_vca_targets: Mapping[str, list[str]],
    nodes_by_id: dict[str, DawTemplateNode],
    nodes_by_name: dict[str, DawTemplateNode],
) -> tuple[str, ...]:
    group_members: dict[str, set[str]] = {}
    controlled_vcas: set[str] = set()
    for grp in ptx.groups:
        if grp.name == "<ALL>" or not grp.vca_track_name:
            continue
        v_low = grp.vca_track_name.lower()
        m_ids = {id_by_name_lc[m.lower()] for m in grp.member_names if m.lower() in id_by_name_lc}
        group_members.setdefault(v_low, set()).update(m_ids)
        controlled_vcas.update(m.lower() for m in grp.member_names)

    ordered_vcas: list[str] = []
    for trk in ptx.tracks:
        if trk.track_type != "Vca":
            continue
        low = trk.name.lower()
        nid = _ptx_node_id(trk)
        parent_nid = id_by_name_lc.get(trk.parent_folder_name.lower()) if trk.parent_folder_name else None
        controlled = set(group_members.get(low, ())) | set(folder_vca_targets.get(low, ()))
        is_prunable = bool(controlled) or (low in controlled_vcas) or (parent_nid is not None)
        node = DawTemplateNode(
            node_id=nid,
            name=trk.name,
            node_kind="vca",
            parent_id=parent_nid,
            vca_controlled_ids=tuple(sorted(controlled)),
            is_prunable=is_prunable,
            role_label="VCA",
        )
        nodes_by_id[nid] = node
        nodes_by_name.setdefault(low, node)
        ordered_vcas.append(nid)
    return tuple(ordered_vcas)


@dataclass(frozen=True, slots=True)
class _PtxGraphIndex:
    bus_family: Mapping[str, set[str]]
    id_by_name_lc: Mapping[str, str]
    input_to_nid: Mapping[str, str]
    master_name: str
    master_name_lc: str
    main_fed: frozenset[str]
    send_fed: frozenset[str]
    fx_folders: frozenset[str]
    fx_auxes: frozenset[str]
    content_folders: frozenset[str]


def _ptx_build_graph_index(ptx: PtxSession) -> _PtxGraphIndex:
    bus_family = _build_bus_family_map(ptx)
    master_name = _ptx_master_output_name(ptx)
    master_name_lc = master_name.lower()
    fx_folders, fx_auxes, content_folders = _ptx_classify_fx_and_content(ptx)
    id_by_name_lc: dict[str, str] = {}
    input_to_nid: dict[str, str] = {}
    for trk in ptx.tracks:
        if trk.track_type in ("RoutingFolder", "BasicFolder", "Aux", "Vca"):
            nid = _ptx_node_id(trk)
            id_by_name_lc.setdefault(trk.name.lower(), nid)
            if trk.track_type in ("RoutingFolder", "Aux") and trk.input_path and trk.input_path.name:
                input_to_nid.setdefault(trk.input_path.name.lower(), nid)
    main_fed: set[str] = set()
    send_fed: set[str] = set()
    for trk in ptx.tracks:
        if trk.track_type == "Vca":
            continue
        out_nid = _ptx_resolve_bus_target(trk.main_output, input_to_nid, bus_family, master_name_lc)
        if out_nid and out_nid != MASTER_NODE_ID:
            main_fed.add(out_nid)
        for s in trk.sends:
            if not s.is_muted:
                s_nid = _ptx_resolve_bus_target(s.destination, input_to_nid, bus_family, master_name_lc)
                if s_nid and s_nid != MASTER_NODE_ID:
                    send_fed.add(s_nid)
    return _PtxGraphIndex(
        bus_family=bus_family,
        id_by_name_lc=id_by_name_lc,
        input_to_nid=input_to_nid,
        master_name=master_name,
        master_name_lc=master_name_lc,
        main_fed=frozenset(main_fed),
        send_fed=frozenset(send_fed),
        fx_folders=frozenset(fx_folders),
        fx_auxes=frozenset(fx_auxes),
        content_folders=frozenset(content_folders),
    )


def _ptx_split_sends(trk: PtxTrack, idx: _PtxGraphIndex) -> tuple[tuple[str, ...], tuple[str, ...]]:
    active: list[str] = []
    parked: list[str] = []
    for s in trk.sends:
        tgt = _ptx_resolve_bus_target(s.destination, idx.input_to_nid, idx.bus_family, idx.master_name_lc)
        if tgt is None or tgt == MASTER_NODE_ID:
            continue
        (parked if s.is_muted else active).append(tgt)
    return tuple(active), tuple(parked)


def _ptx_make_folder_node(
    ptx: PtxSession,
    trk: PtxTrack,
    idx: _PtxGraphIndex,
    folder_vca_targets: dict[str, list[str]],
) -> DawTemplateNode:
    nid = _ptx_node_id(trk)
    low = trk.name.lower()
    is_routing = trk.track_type == "RoutingFolder"
    parent_nid = idx.id_by_name_lc.get(trk.parent_folder_name.lower()) if trk.parent_folder_name else None
    out_nid = _ptx_resolve_bus_target(trk.main_output, idx.input_to_nid, idx.bus_family, idx.master_name_lc)
    act_sends, parked_sends = _ptx_split_sends(trk, idx)
    resolved_bus = resolve_ancestor_routing_bus(ptx, trk)
    resolved_nid = idx.input_to_nid.get(resolved_bus.lower()) if resolved_bus else None
    vca = _find_folder_vca(ptx, trk.name)
    vca_name = vca.name if vca is not None else None
    if vca_name:
        folder_vca_targets.setdefault(vca_name.lower(), []).append(nid)
    nkind: NodeKind = "fx_folder" if low in idx.fx_folders else ("routing_folder" if is_routing else "basic_folder")
    in_bus = trk.input_path.name if (is_routing and trk.input_path) else None
    role_lbl = "FX Folder" if nkind == "fx_folder" else (f"Bus: {in_bus}" if in_bus else "Basic Folder")
    return DawTemplateNode(
        node_id=nid,
        name=trk.name,
        node_kind=nkind,
        parent_id=parent_nid,
        input_bus=in_bus,
        resolved_routing_target=resolved_nid,
        resolved_routing_label=resolved_bus,
        main_output_target=out_nid,
        active_send_targets=act_sends,
        parked_send_targets=parked_sends,
        vca_track=vca_name,
        has_preexisting_content=(low in idx.content_folders),
        raw_folder_type="routing" if is_routing else "basic",
        bus_name=in_bus or (resolved_bus or ""),
        role_label=role_lbl,
    )


def _ptx_make_aux_node(trk: PtxTrack, idx: _PtxGraphIndex) -> DawTemplateNode | None:
    if trk.input_path is None or trk.input_path.kind != "bus" or not trk.input_path.name:
        return None
    nid = _ptx_node_id(trk)
    low = trk.name.lower()
    parent_nid = idx.id_by_name_lc.get(trk.parent_folder_name.lower()) if trk.parent_folder_name else None
    out_nid = _ptx_resolve_bus_target(trk.main_output, idx.input_to_nid, idx.bus_family, idx.master_name_lc)
    act_sends, parked_sends = _ptx_split_sends(trk, idx)
    is_fx = low in idx.fx_auxes
    is_parallel = (
        not is_fx
        and nid not in idx.main_fed
        and nid in idx.send_fed
        and out_nid is not None
        and (trk.volume_db is None or trk.volume_db <= -90.0 or trk.is_muted)
    )
    return DawTemplateNode(
        node_id=nid,
        name=trk.name,
        node_kind="fx_bus" if is_fx else "bus",
        parent_id=parent_nid,
        input_bus=trk.input_path.name,
        main_output_target=out_nid,
        active_send_targets=act_sends,
        parked_send_targets=parked_sends,
        is_parallel_parked=is_parallel,
        raw_folder_type="aux",
        bus_name=trk.input_path.name,
        role_label="FX Bus" if is_fx else ("Parallel Bus" if is_parallel else "Aux Bus"),
    )


def _build_protools_snapshot(ptx: PtxSession, ptxt_path: str) -> DawTemplateSnapshot:
    idx = _ptx_build_graph_index(ptx)
    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    ordered_folders: list[str] = []
    ordered_buses: list[str] = []
    folder_vca_targets: dict[str, list[str]] = {}

    for trk in ptx.tracks:
        if trk.track_type in ("RoutingFolder", "BasicFolder"):
            node = _ptx_make_folder_node(ptx, trk, idx, folder_vca_targets)
            nodes_by_id[node.node_id] = node
            nodes_by_name[node.name.lower()] = node
            ordered_folders.append(node.node_id)
        elif trk.track_type == "Aux":
            aux_node = _ptx_make_aux_node(trk, idx)
            if aux_node is not None:
                nodes_by_id[aux_node.node_id] = aux_node
                nodes_by_name.setdefault(aux_node.name.lower(), aux_node)
                ordered_buses.append(aux_node.node_id)

    ordered_vcas = _ptx_build_vca_nodes(ptx, idx.id_by_name_lc, folder_vca_targets, nodes_by_id, nodes_by_name)
    return DawTemplateSnapshot(
        daw_mode="protools",
        template_path=ptxt_path,
        master_name=_ptx_master_output_name(ptx),
        nodes_by_id=nodes_by_id,
        nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(ordered_folders),
        ordered_bus_ids=tuple(ordered_buses),
        ordered_vca_ids=ordered_vcas,
        supports_deletion=True,
        audit=ptx.audit(),
    )


def extract_protools_template_snapshot(
    ptxt_path: str | Path,
    *,
    ptx: PtxSession | None = None,
) -> DawTemplateSnapshot:
    """Parse (or reuse cached) ``DawTemplateSnapshot`` for a Pro Tools ``.ptxt`` / ``.ptx`` template."""
    path = Path(ptxt_path)
    if ptx is None:
        sig = file_stat_signature(path)
        if sig is not None:
            cached = get_cached_template_snapshot("protools_topo", sig)
            if isinstance(cached, DawTemplateSnapshot):
                return cached
        loaded = PtxSession.from_file(path)
        snap = _build_protools_snapshot(loaded, str(path))
        if sig is not None:
            store_cached_template_snapshot("protools_topo", sig, snap)
        return snap
    return _build_protools_snapshot(ptx, str(path))


def extract_blank_protools_snapshot(folders: list[dict[str, Any]]) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` for Blank Pro Tools Project mode."""
    return build_blank_topology_snapshot("protools", "Out 1-2", folders, supports_deletion=True)


def inspect_protools_template_topology(ptxt_path: str | Path) -> TemplateTopologySummary:
    """Parse *ptxt_path* offline and return folder input bus, VCA, and output-chain metadata."""
    ptx = PtxSession.from_file(ptxt_path)
    by_id: dict[str, TemplateFolderMeta] = {}
    by_name: dict[str, TemplateFolderMeta] = {}
    for trk in ptx.tracks:
        if trk.track_type not in ("RoutingFolder", "BasicFolder"):
            continue
        ftype = "routing" if trk.track_type == "RoutingFolder" else "basic"
        in_bus = trk.input_path.name if (ftype == "routing" and trk.input_path) else None
        resolved_bus = _resolve_ancestor_routing_bus(ptx, trk)
        vca = _find_folder_vca(ptx, trk.name)
        vca_name = vca.name if vca is not None else None
        chain = _trace_output_chain(ptx, trk) if ftype == "routing" else (
            f"Walks up → Bus: {resolved_bus}" if resolved_bus else ""
        )
        meta = TemplateFolderMeta(
            folder_id=trk.uuid_braced,
            folder_name=trk.name,
            folder_type=ftype,
            input_bus=in_bus,
            resolved_routing_bus=resolved_bus,
            vca_track=vca_name,
            output_chain=chain,
        )
        if trk.uuid_braced:
            by_id[trk.uuid_braced] = meta
        by_name[trk.name.lower()] = meta
    return TemplateTopologySummary(ptxt_path=str(ptxt_path), by_id=by_id, by_name=by_name, audit=ptx.audit())


def read_template_folders_from_ptxt(ptxt_path: str | Path) -> list[dict[str, Any]]:
    """Read RoutingFolder and BasicFolder entries directly from a local ``.ptxt`` file offline.

    Returns dictionaries matching the PTSL Fetch schema:
    ``{"id", "name", "folder_type", "index", "parent_id"}``.
    Raises ``ValueError`` if any folder has a missing or duplicate UUID.
    """
    ptx = PtxSession.from_file(ptxt_path)
    if not ptx.chunks or 0x2519 not in ptx.chunk_map:
        raise ValueError(f"Invalid or corrupt .ptxt template (missing track directory): {ptxt_path}")
    folders: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for trk in ptx.tracks:
        if trk.track_type not in ("RoutingFolder", "BasicFolder"):
            continue
        if not trk.uuid_braced:
            raise ValueError(f"Template folder {trk.name!r} is missing a UUID in {ptxt_path}")
        low_id = trk.uuid_braced.lower()
        if low_id in seen_ids:
            raise ValueError(f"Duplicate folder UUID {trk.uuid_braced} in {ptxt_path}")
        seen_ids.add(low_id)
        folders.append({
            "id": trk.uuid_braced,
            "name": trk.name,
            "folder_type": "routing" if trk.track_type == "RoutingFolder" else "basic",
            "index": trk.index + 1,
            "parent_id": trk.parent_folder_uuid or None,
        })
    return folders


def find_folder_track(ptx: PtxSession, folder_id: str, folder_lookup: dict[str, dict[str, Any]]) -> PtxTrack | None:
    by_uuid = {t.uuid_braced.lower(): t for t in ptx.tracks if t.uuid_braced}
    trk = by_uuid.get(folder_id.lower())
    if trk is not None:
        return trk
    fdict = folder_lookup.get(folder_id)
    if fdict and fdict.get("name"):
        return ptx.track_by_name(str(fdict["name"]))
    return None


_find_folder_track = find_folder_track


def apply_virtual_folder_groups(
    ptx: PtxSession,
    virtual_names: list[str],
    *,
    link_template_vcas: bool,
    group_type: str,
) -> None:
    """Mirror ``plan_folder_groups_and_vcas`` on virtual preview tracks so VCA offsets apply."""
    actions = plan_folder_groups_and_vcas(
        ptx, virtual_names, link_vcas=link_template_vcas, group_type=group_type,
    )
    by_name = {t.name.lower(): t for t in ptx.tracks}
    is_mix = group_type.strip().lower() != "edit"
    for act in actions:
        if act.op == "modify":
            for grp in ptx.groups:
                if grp.name.lower() != act.group_name.lower():
                    continue
                for member in act.member_tracks:
                    if member not in grp.member_names:
                        grp.member_names.append(member)
                if act.vca_track and not grp.vca_track_name:
                    grp.vca_track_name = act.vca_track
                grp.is_edit_active = False
                grp.is_mix_active = False
        else:
            ptx.groups.append(
                PtxGroup(
                    index=len(ptx.groups),
                    name=act.group_name,
                    kind="mix" if is_mix else "edit",
                    group_type=act.group_type,
                    id_number=len(ptx.groups) + 1,
                    id_letter="",
                    is_edit_active=False,
                    is_mix_active=False,
                    vca_track_name=act.vca_track,
                    member_names=list(act.member_tracks),
                )
            )
        for member in act.member_tracks:
            trk = by_name.get(member.lower())
            if trk is not None and act.group_name not in trk.groups:
                trk.groups.append(act.group_name)


_apply_virtual_folder_groups = apply_virtual_folder_groups


@dataclass(frozen=True, slots=True)
class _VirtualLeafOptions:
    auto_route: bool
    gain_mode: str
    auto_group_folders: bool
    link_template_vcas: bool
    group_type: str
    fader_ceiling_db: float = 12.0


def _inject_virtual_leaves(
    ptx: PtxSession,
    session: SessionContext,
    assignments: Mapping[str, str],
    folders: list[dict[str, Any]],
    opts: _VirtualLeafOptions,
    excluded: dict[str, str],
) -> tuple[dict[str, tuple[TrackContext, ProToolsTrackStaging]], dict[str, tuple[float, float, float]]]:
    if session.config.get("_use_processed") is True and session.prepare_state != "ready":
        raise ValueError("Prepared audio is out of date. Run Prepare again.")
    out_map = {t.filename: t for t in session.output_tracks}
    folder_lookup = {str(f.get("id", "")): f for f in folders}
    leaf_entries: dict[str, tuple[TrackContext, ProToolsTrackStaging]] = {}
    leaf_gains: dict[str, tuple[float, float, float]] = {}
    virtual_names: list[str] = []
    used_names = {t.name.lower() for t in ptx.tracks}

    for entry in session.transfer_manifest:
        fid = assignments.get(entry.entry_id)
        track = out_map.get(entry.output_filename) if fid else None
        folder_trk = _find_folder_track(ptx, fid, folder_lookup) if fid else None
        if track is None or folder_trk is None:
            continue
        target_bus = _resolve_ancestor_routing_bus(ptx, folder_trk) if opts.auto_route else None
        if opts.auto_route and not target_bus:
            continue
        try:
            staging = resolve_protools_track_staging(
                session, track, gain_mode=opts.gain_mode, fader_ceiling_db=opts.fader_ceiling_db,
            )
        except (ValueError, OSError) as exc:
            excluded[track.filename] = str(exc)
            continue
        vname = _unique_virtual_name(entry.daw_track_name, used_names)
        main_out = PtxSignalPathRef(name=target_bus, kind="bus", uuid_hex="") if target_bus else None
        ptx.tracks.append(
            PtxTrack(
                index=len(ptx.tracks), name=vname, track_type="Audio",
                format="Stereo" if track.channels >= 2 else "Mono",
                uuid_hex="", uuid_braced="", parent_folder_name=folder_trk.name,
                main_output=main_out, volume_db=staging.fader_db,
            )
        )
        leaf_entries[vname.lower()] = (track, staging)
        leaf_gains[vname] = (staging.clip_gain_db, staging.fader_db, staging.baked_gain_db)
        virtual_names.append(vname)

    if opts.auto_group_folders and virtual_names:
        _apply_virtual_folder_groups(
            ptx, virtual_names, link_template_vcas=opts.link_template_vcas, group_type=opts.group_type,
        )
    return leaf_entries, leaf_gains


def unique_virtual_name(base_name: str, used_names: set[str]) -> str:
    vname = base_name
    suffix = 2
    while vname.lower() in used_names:
        vname = f"{base_name}_{suffix}"
        suffix += 1
    used_names.add(vname.lower())
    return vname


_unique_virtual_name = unique_virtual_name


def load_preview_leaf(
    track_name: str,
    leaf_entries: dict[str, tuple[TrackContext, ProToolsTrackStaging]],
    excluded: dict[str, str],
) -> LeafAudioInput | None:
    pair = leaf_entries.get(track_name.lower())
    if pair is None:
        return None
    track, staging = pair
    same_src = track.audio_data is not None and (
        os.path.normcase(os.path.realpath(staging.filepath))
        == os.path.normcase(os.path.realpath(track.filepath))
    )
    if same_src and track.audio_data is not None:
        arr = np.asarray(track.audio_data, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            excluded[track.filename] = "Non-finite samples (NaN/Inf)"
            return None
        return LeafAudioInput(arr, track.samplerate, staging.clip_gain_db, staging.fader_db, staging.baked_gain_db)
    try:
        samples, sr = sf.read(staging.filepath, dtype="float64", always_2d=False)
        arr = np.asarray(samples, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            excluded[track.filename] = "Non-finite samples (NaN/Inf)"
            return None
        return LeafAudioInput(arr, int(sr), staging.clip_gain_db, staging.fader_db, staging.baked_gain_db)
    except Exception as exc:
        excluded[track.filename] = str(exc)
        return None


_load_preview_leaf = load_preview_leaf


def prune_preview_empty_branches(
    ptx: PtxSession,
    *,
    remove_unused_aux_tracks: bool,
    plan: EmptyTrackCleanupPlan | None = None,
) -> None:
    """Mirror Create's empty-folder/VCA/orphaned-Aux cleanup on the in-memory preview session."""
    if plan is None:
        if not remove_unused_aux_tracks:
            return
        plan = plan_empty_folders_and_vcas(ptx, remove_unused_aux_tracks=True)
    removed = {
        t.name.lower()
        for t in (*plan.empty_folders, *plan.unused_vcas, *plan.orphaned_auxes)
    }
    if removed:
        ptx.tracks = [t for t in ptx.tracks if t.name.lower() not in removed]


_prune_preview_empty_branches = prune_preview_empty_branches


def _load_preview_ptx(
    ptxt_path: str | Path | None,
    session: SessionContext,
    folders: list[dict[str, Any]],
    *,
    is_blank_project: bool,
    pan_law_db: float,
) -> PtxSession:
    if is_blank_project:
        from .protools_blank import build_blank_protools_ptx_bytes

        return PtxSession.from_bytes(
            build_blank_protools_ptx_bytes(session, folders, pan_law_db=pan_law_db),
        )
    if ptxt_path is None:
        raise ValueError("Pro Tools template path is required when is_blank_project is False.")
    ptx = PtxSession.from_file(ptxt_path)
    log_ptx_audit_caveats(ptx.audit(), str(ptxt_path))
    return ptx


def preview_protools_signal_flow(
    ptxt_path: str | Path | None,
    session: SessionContext,
    assignments: Mapping[str, str],
    folders: list[dict[str, Any]],
    *,
    auto_route: bool = True,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    trim_plugin: str = "auto",
    auto_group_folders: bool = True,
    link_template_vcas: bool = True,
    group_type: str = "Mix/Edit",
    stage_bus_faders: bool = True,
    pan_law_db: float = -3.0,
    fader_ceiling_db: float = 12.0,
    is_blank_project: bool = False,
    remove_unused_aux_tracks: bool = True,
    bus_fader_overrides: Mapping[str, float] | None = None,
    aax_availability: AaxTrimAvailability | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Compute an offline annotated Pro Tools signal-flow preview from a ``.ptxt`` or blank session."""
    ptx = _load_preview_ptx(ptxt_path, session, folders, is_blank_project=is_blank_project, pan_law_db=pan_law_db)
    resolved_trim, allow_synth, avail, _trim_warn = resolve_protools_trim_availability(
        trim_plugin, aax_availability=aax_availability,
    )
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(
        "clip_gain", gain_staging_mode=gs_mode,
    )
    eff_stage_buses = bool(stage_bus_faders and session.gain_staging_enabled)
    excluded: dict[str, str] = {}
    leaf_entries, leaf_gains = _inject_virtual_leaves(
        ptx, session, assignments, folders,
        _VirtualLeafOptions(
            auto_route=auto_route, gain_mode=eff_mode,
            auto_group_folders=auto_group_folders, link_template_vcas=link_template_vcas,
            group_type=group_type, fader_ceiling_db=fader_ceiling_db,
        ),
        excluded,
    )
    _prune_preview_empty_branches(ptx, remove_unused_aux_tracks=remove_unused_aux_tracks)
    sf_cfg = dict(session.config)
    sf_cfg["protools_pan_law_db"] = pan_law_db
    attenuate_only = signal_flow_attenuate_only(eff_mode, gain_staging_mode=gs_mode)
    allow_convergence = eff_mode == GAIN_MODE_CLIP_AND_FADER and eff_stage_buses
    graph = build_annotated_signal_flow(
        ptx, None, sf_cfg,
        stage_bus_faders=eff_stage_buses,
        attenuate_only=attenuate_only,
        strict_slot_a=False,
        allow_leaf_convergence=allow_convergence,
        leaf_loader=lambda name: _load_preview_leaf(name, leaf_entries, excluded),
        leaf_gains=leaf_gains,
        leaf_file_signatures=leaf_file_signatures_from_entries(leaf_entries),
        bus_fader_overrides=bus_fader_overrides,
        preferred_trim_plugin=resolved_trim,
        allow_donorless_synthesis=allow_synth,
        aax_availability=avail,
        fader_ceiling_db=fader_ceiling_db,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
    graph.excluded_tracks = excluded
    return graph
