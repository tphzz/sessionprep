"""Unified per-DAW :class:`DawTemplateSnapshot` extractors (DAWproject, REAPER, Logic, Studio Pro, Cubase).

Each extractor parses a template once (cached via :mod:`.template_audit_cache` on
file stat signatures) and returns a DAW-agnostic :class:`DawTemplateSnapshot`
whose folder ``node_id`` values match the exact ``folder["id"]`` emitted by that
processor's ``fetch()`` method.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET
import zipfile

from .template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    logic_bundle_stat_signature,
    register_topology_snapshot_warmer,
    store_cached_template_snapshot,
)
from .template_topology import (
    MASTER_NODE_ID,
    DawTemplateNode,
    DawTemplateSnapshot,
    NodeKind,
    build_blank_topology_snapshot,
)

if TYPE_CHECKING:
    from cprlib import CprChannel, CprFolderNode, CprSession
    import songlib

    from .ardour_xml import ArdourRoute, ArdourSession
    from .reaper_rpp import RppChunk, RppTrackNode

log = logging.getLogger(__name__)

_SP_BUS_KINDS: frozenset[str] = frozenset({"AudioGroupChannel", "BusChannel"})
_SP_FX_KINDS: frozenset[str] = frozenset({"AudioEffectChannel", "FXChannel"})
_SP_VCA_KINDS: frozenset[str] = frozenset({"AudioVCAChannel", "VCAChannel"})
_SP_CONTENT_TAGS: frozenset[str] = frozenset({"MediaTrack", "SynthTrack", "InstrumentTrack"})
_CPR_CONTENT_TYPES: frozenset[str] = frozenset({"audio", "instrument", "midi", "sampler"})


# ── DAWproject ─────────────────────────────────────────────────────────


def _dp_channel_id_map(
    raw_entries: list[tuple[Any | None, Any, str, str]],
    master_cid: str | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Map channel_id -> node_id and folder_elem_id -> channel_id."""
    from . import dawproject_signal_flow as _dp_sf

    cid_to_nid: dict[str, str] = {}
    trk_to_cid: dict[str, str] = {}
    for trk_el, ch_el, _pname, cid in raw_entries:
        if cid == master_cid:
            cid_to_nid[cid] = MASTER_NODE_ID
            continue
        role = (ch_el.get("role") or "regular").strip().lower()
        if trk_el is not None and _dp_sf._is_folder_elem(trk_el):
            fid = str(trk_el.get("id") or cid)
            cid_to_nid[cid] = fid
            trk_to_cid[fid] = cid
        elif role == "vca":
            vid = str(trk_el.get("id") if trk_el is not None else cid)
            cid_to_nid[cid] = f"vca:{vid}"
        elif role in ("submix", "effect") or trk_el is None:
            cid_to_nid[cid] = f"bus:{cid}"
    return cid_to_nid, trk_to_cid


def _dp_extract_sends(ch_el: Any, cid_to_nid: Mapping[str, str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from . import dawproject_signal_flow as _dp_sf

    sends_el = ch_el.find("Sends")
    if sends_el is None:
        return (), ()
    active: list[str] = []
    parked: list[str] = []
    for snd in sends_el.findall("Send"):
        dest = (snd.get("destination") or "").strip()
        tgt = cid_to_nid.get(dest)
        if not tgt or tgt == MASTER_NODE_ID:
            continue
        en_el = snd.find("Enable")
        enabled = _dp_sf._xml_bool(en_el.get("value"), True) if en_el is not None else True
        (active if enabled else parked).append(tgt)
    return tuple(active), tuple(parked)


def _dp_has_non_vca_audio_child(folder_el: Any) -> tuple[bool, bool]:
    """Return ``(has_content_child, has_effect_child)`` across descendants of *folder_el*."""
    from . import dawproject_signal_flow as _dp_sf

    has_content = False
    has_effect = False
    for child in folder_el.findall("Track"):
        if _dp_sf._is_folder_elem(child):
            c_cont, c_eff = _dp_has_non_vca_audio_child(child)
            has_content = has_content or c_cont
            has_effect = has_effect or c_eff
            continue
        ch = child.find("Channel")
        role = (ch.get("role") or "regular").strip().lower() if ch is not None else "regular"
        if role == "effect":
            has_effect = True
        elif role not in ("vca", "submix"):
            has_content = True
    return has_content, has_effect


def _dp_collect_folders(
    root: Any,
    cid_to_nid: Mapping[str, str],
    trk_to_cid: Mapping[str, str],
    effect_dest_cids: set[str],
    *,
    has_top_effects: bool,
    master_cid: str | None,
) -> tuple[list[DawTemplateNode], dict[str, str]]:
    from . import dawproject_signal_flow as _dp_sf

    is_cubase = _dp_sf.is_cubase_template_app(root)
    nodes: list[DawTemplateNode] = []
    folder_vca_by_fid: dict[str, str] = {}
    structure = root.find("Structure")
    if structure is None:
        return nodes, folder_vca_by_fid

    def _walk(
        parent_el: Any,
        parent_fid: str | None,
        ancestor_target: str | None,
        ancestor_label: str | None,
        is_top: bool,
    ) -> None:
        for trk in parent_el.findall("Track"):
            if not _dp_sf._is_folder_elem(trk):
                continue
            fid = str(trk.get("id") or "")
            fname = str(trk.get("name") or "(unnamed)")
            ch_el = trk.find("Channel")
            if _dp_sf.is_cubase_synthetic_io_folder(
                fname,
                parent_id=None if is_top else parent_fid,
                has_channel=ch_el is not None,
                has_children=bool(trk.findall("Track")),
                is_cubase_app=is_cubase,
            ):
                continue
            own_cid = trk_to_cid.get(fid)
            has_content, has_fx_child = _dp_has_non_vca_audio_child(trk)
            is_fx = (
                has_fx_child
                or (own_cid is not None and own_cid in effect_dest_cids)
                or (is_cubase and has_top_effects and not trk.findall("Track") and _dp_sf.is_dawproject_fx_folder_name(fname))
            )
            dest_cid = (ch_el.get("destination") or "").strip() if ch_el is not None else ""
            out_nid = cid_to_nid.get(dest_cid) if dest_cid else (MASTER_NODE_ID if ch_el is not None else None)
            act_sends, parked_sends = _dp_extract_sends(ch_el, cid_to_nid) if ch_el is not None else ((), ())
            resolved_tgt = fid if ch_el is not None else (ancestor_target or MASTER_NODE_ID)
            resolved_lbl = fname if ch_el is not None else ancestor_label
            nkind: NodeKind = "fx_folder" if is_fx else ("routing_folder" if ch_el is not None else "basic_folder")
            role_lbl = "FX Folder" if is_fx else ("Submix Folder" if ch_el is not None else "Basic Folder")
            nodes.append(DawTemplateNode(
                node_id=fid,
                name=fname,
                node_kind=nkind,
                parent_id=parent_fid,
                input_bus=fname if ch_el is not None else None,
                resolved_routing_target=resolved_tgt,
                resolved_routing_label=resolved_lbl,
                main_output_target=out_nid,
                active_send_targets=act_sends,
                parked_send_targets=parked_sends,
                has_preexisting_content=has_content,
                raw_folder_type="routing" if ch_el is not None else "basic",
                bus_name=fname if ch_el is not None else "",
                role_label=role_lbl,
            ))
            _walk(
                trk,
                fid,
                fid if ch_el is not None else ancestor_target,
                fname if ch_el is not None else ancestor_label,
                False,
            )

    _walk(structure, None, None, None, True)
    return nodes, folder_vca_by_fid


def _dp_collect_buses_and_vcas(
    raw_entries: list[tuple[Any | None, Any, str, str]],
    cid_to_nid: Mapping[str, str],
    master_cid: str | None,
    main_fed: set[str],
    folder_ids_by_name: Mapping[str, str],
) -> tuple[list[DawTemplateNode], list[DawTemplateNode]]:
    from . import dawproject_signal_flow as _dp_sf

    buses: list[DawTemplateNode] = []
    vcas: list[DawTemplateNode] = []
    for trk_el, ch_el, parent_name, cid in raw_entries:
        if cid == master_cid or (trk_el is not None and _dp_sf._is_folder_elem(trk_el)):
            continue
        role = (ch_el.get("role") or "regular").strip().lower()
        name = str((trk_el.get("name") if trk_el is not None else None) or ch_el.get("name") or cid)
        parent_nid = folder_ids_by_name.get(parent_name.lower()) if parent_name else None
        if role == "vca":
            vid = cid_to_nid.get(cid, f"vca:{cid}")
            dest_cid = (ch_el.get("destination") or "").strip()
            tgt = cid_to_nid.get(dest_cid)
            controlled = (tgt,) if (tgt and tgt != MASTER_NODE_ID) else ()
            vcas.append(DawTemplateNode(
                node_id=vid, name=name, node_kind="vca", parent_id=parent_nid,
                vca_controlled_ids=controlled, is_prunable=bool(controlled) or parent_nid is not None, role_label="VCA",
            ))
            continue
        if role not in ("submix", "effect") and trk_el is not None:
            continue
        if role == "master":
            continue
        bid = cid_to_nid.get(cid, f"bus:{cid}")
        dest_cid = (ch_el.get("destination") or "").strip()
        out_nid = cid_to_nid.get(dest_cid) if dest_cid else MASTER_NODE_ID
        act_sends, parked_sends = _dp_extract_sends(ch_el, cid_to_nid)
        vol_db = _dp_sf._parse_volume_db(ch_el.find("Volume"))
        mute_el = ch_el.find("Mute")
        muted = _dp_sf._xml_bool(mute_el.get("value"), False) if mute_el is not None else False
        is_fx = role == "effect"
        is_parallel = not is_fx and bid not in main_fed and out_nid is not None and (vol_db <= -90.0 or muted)
        buses.append(DawTemplateNode(
            node_id=bid,
            name=name,
            node_kind="fx_bus" if is_fx else "bus",
            parent_id=parent_nid,
            input_bus=name,
            main_output_target=out_nid,
            active_send_targets=act_sends,
            parked_send_targets=parked_sends,
            is_parallel_parked=is_parallel,
            raw_folder_type="aux",
            bus_name=name,
            role_label="FX Bus" if is_fx else ("Parallel Bus" if is_parallel else "Submix"),
        ))
    return buses, vcas


def extract_dawproject_snapshot_from_root(
    root: Any,
    template_path: str | Path,
    *,
    read_member: Any = None,
    trim_plugin: str = "auto",
) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` directly from a parsed DAWproject XML root."""
    from . import dawproject_signal_flow as _dp_sf

    pref = _dp_sf.normalize_dawproject_trim_plugin(trim_plugin)
    mmap = _dp_sf.dawproject_xml_to_mixer_session(root, read_member, apply_trim_gain=True, preferred_trim_plugin=pref)
    legacy_topo = _dp_sf._inspect_topology_from_root(root, mmap, template_path, preferred_trim_plugin=pref)
    raw_entries = _dp_sf._collect_raw_channels(root)
    master_cid = _dp_sf._identify_master_channel_id(raw_entries)
    master_name = mmap.node_by_channel_id.get(master_cid or "", "Stereo Out") if master_cid else "Stereo Out"
    cid_to_nid, trk_to_cid = _dp_channel_id_map(raw_entries, master_cid)

    effect_dest_cids: set[str] = set()
    main_fed: set[str] = set()
    has_top_effects = False
    for trk_el, ch_el, _pn, _cid in raw_entries:
        role = (ch_el.get("role") or "regular").strip().lower()
        dest = (ch_el.get("destination") or "").strip()
        if role == "effect":
            if trk_el is None:
                has_top_effects = True
            if dest:
                effect_dest_cids.add(dest)
        if role != "vca" and dest and dest in cid_to_nid and cid_to_nid[dest] != MASTER_NODE_ID:
            main_fed.add(cid_to_nid[dest])

    folder_nodes, _ = _dp_collect_folders(
        root, cid_to_nid, trk_to_cid, effect_dest_cids, has_top_effects=has_top_effects, master_cid=master_cid,
    )
    folder_ids_by_name = {n.name.lower(): n.node_id for n in folder_nodes}
    bus_nodes, vca_nodes = _dp_collect_buses_and_vcas(raw_entries, cid_to_nid, master_cid, main_fed, folder_ids_by_name)

    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    for nd in (*folder_nodes, *bus_nodes, *vca_nodes):
        nodes_by_id[nd.node_id] = nd
        if nd.node_kind in ("routing_folder", "basic_folder", "fx_folder"):
            nodes_by_name[nd.name.lower()] = nd
        else:
            nodes_by_name.setdefault(nd.name.lower(), nd)

    return DawTemplateSnapshot(
        daw_mode="dawproject",
        template_path=str(template_path),
        master_name=master_name,
        nodes_by_id=nodes_by_id,
        nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(n.node_id for n in folder_nodes),
        ordered_bus_ids=tuple(n.node_id for n in bus_nodes),
        ordered_vca_ids=tuple(n.node_id for n in vca_nodes),
        supports_deletion=True,
        donor_plugin_name=legacy_topo.donor_plugin_name,
        has_calibrated_donor=legacy_topo.has_calibrated_donor,
        donor_min_db=legacy_topo.donor_min_db,
        donor_max_db=legacy_topo.donor_max_db,
        calibrated_bounds_by_format=legacy_topo.calibrated_bounds_by_format,
    )


def extract_dawproject_template_snapshot(
    template_path: str | Path,
    *,
    trim_plugin: str = "auto",
) -> DawTemplateSnapshot:
    """Parse (or reuse cached) :class:`DawTemplateSnapshot` for a ``.dawproject`` template."""
    from . import dawproject_signal_flow as _dp_sf

    path = Path(template_path)
    pref = _dp_sf.normalize_dawproject_trim_plugin(trim_plugin)
    sig = file_stat_signature(path)
    cache_key = (sig, pref) if sig is not None else None
    if cache_key is not None:
        cached = get_cached_template_snapshot("dawproject_topo", cache_key)
        if isinstance(cached, DawTemplateSnapshot):
            return cached
    with zipfile.ZipFile(path, "r") as zf:
        root = ET.fromstring(_dp_sf.read_dawproject_project_xml(zf))
        names_lc = {m.replace("\\", "/").lower(): m for m in zf.namelist()}

        def _read_member(rel: str) -> bytes | None:
            actual = names_lc.get(rel.replace("\\", "/").lower())
            return zf.read(actual) if actual else None

        snap = extract_dawproject_snapshot_from_root(root, path, read_member=_read_member, trim_plugin=pref)
    if cache_key is not None:
        store_cached_template_snapshot("dawproject_topo", cache_key, snap)
    return snap


# ── REAPER ─────────────────────────────────────────────────────────────


def _rpp_collect_audio_recvs(
    flat_nodes: list[RppTrackNode],
) -> tuple[dict[str, list[tuple[str, float, bool]]], dict[str, list[tuple[str, float, bool]]]]:
    """Return ``(outgoing_by_src_uid, incoming_by_dst_uid)`` filtering out sidechain & MIDI AUXRECVs."""
    from . import reaper_rpp as _rpp

    n_tracks = len(flat_nodes)
    uid_by_idx = {i: nd.uid for i, nd in enumerate(flat_nodes)}
    outgoing: dict[str, list[tuple[str, float, bool]]] = {}
    incoming: dict[str, list[tuple[str, float, bool]]] = {}
    for dst_nd in flat_nodes:
        for ln in dst_nd.chunk.find_lines("AUXRECV"):
            parsed = _rpp.parse_auxrecv_audio_line(ln, n_tracks)
            if parsed is None:
                continue
            src_idx, _mode, amp, muted = parsed
            src_uid = uid_by_idx.get(src_idx)
            if src_uid is None:
                continue
            outgoing.setdefault(src_uid, []).append((dst_nd.uid, float(amp), bool(muted)))
            incoming.setdefault(dst_nd.uid, []).append((src_uid, float(amp), bool(muted)))
    return outgoing, incoming


def _rpp_resolve_output_and_sends(
    nd: RppTrackNode,
    parent_uid: str | None,
    outgoing: Mapping[str, list[tuple[str, float, bool]]],
    live_bus_uids: set[str],
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    from . import reaper_rpp as _rpp

    sends_raw = list(outgoing.get(nd.uid, ()))
    if _rpp.track_mainsend(nd.chunk):
        main_out: str | None = parent_uid if parent_uid is not None else MASTER_NODE_ID
    else:
        candidates = [(i, dst, amp) for i, (dst, amp, mut) in enumerate(sends_raw) if not mut and amp > 1e-6]
        pick = next((i for i, dst, amp in candidates if abs(amp - 1.0) < 0.02 and dst in live_bus_uids), None)
        if pick is None:
            pick = next((i for i, dst, _a in candidates if dst in live_bus_uids), None)
        if pick is None and candidates:
            pick = candidates[0][0]
        if pick is not None:
            main_out = sends_raw.pop(pick)[0]
        else:
            main_out = None
    active_sends = tuple(dst for dst, _amp, mut in sends_raw if not mut)
    parked_sends = tuple(dst for dst, _amp, mut in sends_raw if mut)
    return main_out, active_sends, parked_sends


def _rpp_vca_links(
    tree: list[RppTrackNode],
    flat_nodes: list[RppTrackNode],
    empty_entry_uids: set[str],
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]], dict[str, str], set[str]]:
    """Return ``(pure_vcas, static_controlled, cond_folder_bindings, vca_name_by_folder, cond_folders)``."""
    from . import reaper_rpp as _rpp
    from .reaper import _collect_vca_followers_by_lead, _discover_template_folder_vcas

    raw_in, raw_out = _rpp.collect_raw_auxrecv_uid_sets(flat_nodes)
    pure_vcas = {
        nd.uid for nd in flat_nodes if _rpp.is_pure_vca_control_track(nd, incoming_uids=raw_in, outgoing_uids=raw_out)
    }
    bindings = _discover_template_folder_vcas(tree, empty_entry_uids, raw_in, raw_out)
    followers_by_lead, _ = _collect_vca_followers_by_lead(tree, raw_in, raw_out)
    name_by_uid = {nd.uid: (_rpp.track_name(nd.chunk) or nd.uid) for nd in flat_nodes}

    static_controlled: dict[str, set[str]] = {v: set(followers_by_lead.get(v, ())) for v in pure_vcas}
    cond_bindings: dict[str, set[str]] = {}
    vca_name_by_folder: dict[str, str] = {}
    cond_folders: set[str] = set()
    for fuid, bind in bindings.items():
        if bind.controls_folder_directly:
            static_controlled.setdefault(bind.vca_uid, set()).add(fuid)
        else:
            cond_bindings.setdefault(bind.vca_uid, set()).add(fuid)
            cond_folders.add(fuid)
        vca_name_by_folder[fuid] = name_by_uid.get(bind.vca_uid, bind.vca_uid)
    return pure_vcas, static_controlled, cond_bindings, vca_name_by_folder, cond_folders


@dataclass(frozen=True, slots=True)
class _RppGraphCtx:
    folder_uids: frozenset[str]
    parent_by_uid: Mapping[str, str | None]
    outgoing: Mapping[str, list[tuple[str, float, bool]]]
    incoming: Mapping[str, list[tuple[str, float, bool]]]
    pure_vcas: frozenset[str]
    vca_controlled: Mapping[str, set[str]]
    vca_folder_bindings: Mapping[str, set[str]]
    vca_by_folder: Mapping[str, str]
    conditional_vca_folders: frozenset[str]
    live_bus_uids: frozenset[str]
    main_fed: frozenset[str]


def _rpp_make_node(nd: RppTrackNode, ctx: _RppGraphCtx) -> tuple[str, DawTemplateNode] | None:
    from . import reaper_rpp as _rpp
    from . import reaper_signal_flow as _rpp_sf

    nm = _rpp.track_name(nd.chunk) or nd.uid
    puid = ctx.parent_by_uid.get(nd.uid)
    if nd.uid in ctx.pure_vcas:
        ctrl = tuple(sorted(ctx.vca_controlled.get(nd.uid, ())))
        cond = tuple(sorted(ctx.vca_folder_bindings.get(nd.uid, ())))
        l_mask, f_mask = _rpp.read_track_vca_masks(nd.chunk)
        is_prun = bool(ctrl or cond) or (l_mask == 0 and f_mask != 0) or (puid is not None)
        return "vca", DawTemplateNode(
            node_id=nd.uid, name=nm, node_kind="vca", parent_id=puid,
            vca_controlled_ids=ctrl, vca_folder_binding_ids=cond, is_prunable=is_prun, role_label="VCA",
        )
    out_uid, act_s, pk_s = _rpp_resolve_output_and_sends(nd, puid, ctx.outgoing, set(ctx.live_bus_uids))
    vol_db, _pan = _rpp.track_volpan(nd.chunk)
    muted = _rpp_sf._track_is_muted(nd.chunk)
    if nd.uid in ctx.folder_uids:
        has_items = any(c.chunk.find_chunk("ITEM") is not None for c in _rpp_sf._flatten_tree_in_order([nd]))
        return "folder", DawTemplateNode(
            node_id=nd.uid, name=nm, node_kind="routing_folder",
            parent_id=puid if puid in ctx.folder_uids else None, input_bus=nm,
            resolved_routing_target=nd.uid, resolved_routing_label=nm,
            main_output_target=out_uid, active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=ctx.vca_by_folder.get(nd.uid),
            vca_track_is_conditional=(nd.uid in ctx.conditional_vca_folders),
            has_preexisting_content=has_items,
            raw_folder_type="routing", bus_name=nm, role_label="Folder Bus",
        )
    if nd.uid in ctx.incoming and nd.chunk.find_chunk("ITEM") is None:
        inc = ctx.incoming.get(nd.uid, ())
        is_fx = bool(inc) and all(amp <= 1e-6 for _s, amp, _m in inc) and vol_db > -90.0 and not muted
        is_par = (not is_fx) and (nd.uid not in ctx.main_fed) and (out_uid is not None) and (vol_db <= -90.0 or muted)
        return "bus", DawTemplateNode(
            node_id=nd.uid, name=nm, node_kind="fx_bus" if is_fx else "bus",
            parent_id=puid if puid in ctx.folder_uids else None, input_bus=nm,
            main_output_target=out_uid, active_send_targets=act_s, parked_send_targets=pk_s,
            is_parallel_parked=is_par, raw_folder_type="aux", bus_name=nm,
            role_label="FX Bus" if is_fx else ("Parallel Bus" if is_par else "Submix"),
        )
    return None


def _rpp_build_nodes(
    flat_nodes: list[RppTrackNode],
    ctx: _RppGraphCtx,
) -> tuple[dict[str, DawTemplateNode], dict[str, DawTemplateNode], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    ordered_folders: list[str] = []
    ordered_buses: list[str] = []
    ordered_vcas: list[str] = []
    for nd in flat_nodes:
        built = _rpp_make_node(nd, ctx)
        if built is None:
            continue
        bucket, node = built
        nodes_by_id[node.node_id] = node
        if bucket == "folder":
            nodes_by_name[node.name.lower()] = node
            ordered_folders.append(node.node_id)
        elif bucket == "bus":
            nodes_by_name.setdefault(node.name.lower(), node)
            ordered_buses.append(node.node_id)
        else:
            nodes_by_name.setdefault(node.name.lower(), node)
            ordered_vcas.append(node.node_id)
    return nodes_by_id, nodes_by_name, tuple(ordered_folders), tuple(ordered_buses), tuple(ordered_vcas)


def extract_reaper_snapshot_from_root(root: RppChunk, rpp_path: str | Path) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` directly from a parsed REAPER ``<REAPER_PROJECT>``."""
    from . import reaper_rpp as _rpp
    from . import reaper_signal_flow as _rpp_sf

    tracks = root.find_chunks("TRACK")
    tree = _rpp.extract_folder_tree(tracks)
    flat_nodes = _rpp_sf._flatten_tree_in_order(tree)
    folder_dicts, empty_entry_uids = _rpp.collect_reaper_assignable_folders(tracks, tree)
    folder_uids = frozenset(str(f["id"]) for f in folder_dicts)
    parent_by_uid: dict[str, str | None] = {str(f["id"]): f.get("parent_id") for f in folder_dicts}

    def _map_parents(nodes: list[RppTrackNode], puid: str | None) -> None:
        for nd in nodes:
            parent_by_uid.setdefault(nd.uid, puid)
            _map_parents(nd.children, nd.uid)

    _map_parents(tree, None)
    outgoing, incoming = _rpp_collect_audio_recvs(flat_nodes)
    pure_vcas, vca_controlled, vca_folder_bindings, vca_by_folder, cond_vca_folders = _rpp_vca_links(
        tree, flat_nodes, empty_entry_uids
    )
    live_bus = frozenset(
        nd.uid for nd in flat_nodes
        if not _rpp_sf._track_is_muted(nd.chunk) and _rpp.track_volpan(nd.chunk)[0] > -90.0
        and (_rpp.track_mainsend(nd.chunk) or bool(outgoing.get(nd.uid)))
    )
    main_fed: set[str] = set()
    for nd in flat_nodes:
        if nd.uid not in pure_vcas:
            out_uid, _as, _ps = _rpp_resolve_output_and_sends(nd, parent_by_uid.get(nd.uid), outgoing, set(live_bus))
            if out_uid and out_uid != MASTER_NODE_ID:
                main_fed.add(out_uid)
    ctx = _RppGraphCtx(
        folder_uids=folder_uids, parent_by_uid=parent_by_uid, outgoing=outgoing, incoming=incoming,
        pure_vcas=frozenset(pure_vcas), vca_controlled=vca_controlled,
        vca_folder_bindings=vca_folder_bindings, vca_by_folder=vca_by_folder,
        conditional_vca_folders=frozenset(cond_vca_folders),
        live_bus_uids=live_bus, main_fed=frozenset(main_fed),
    )
    nodes_by_id, nodes_by_name, ordered_folders, ordered_buses, ordered_vcas = _rpp_build_nodes(flat_nodes, ctx)
    return DawTemplateSnapshot(
        daw_mode="reaper", template_path=str(rpp_path), master_name="Master",
        nodes_by_id=nodes_by_id, nodes_by_name=nodes_by_name,
        ordered_folder_ids=ordered_folders, ordered_bus_ids=ordered_buses,
        ordered_vca_ids=ordered_vcas, supports_deletion=True,
    )


def extract_reaper_template_snapshot(rpp_path: str | Path) -> DawTemplateSnapshot:
    """Parse (or reuse cached) :class:`DawTemplateSnapshot` for a REAPER ``.rpp`` template."""
    from .reaper_rpp import parse_rpp

    path = Path(rpp_path)
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("reaper_topo", sig)
        if isinstance(cached, DawTemplateSnapshot):
            return cached
    root = parse_rpp(path.read_text(encoding="utf-8", errors="replace"))
    snap = extract_reaper_snapshot_from_root(root, path)
    if sig is not None:
        store_cached_template_snapshot("reaper_topo", sig, snap)
    return snap


# ── Logic Pro ──────────────────────────────────────────────────────────


def _logic_stack_has_content(
    data: bytes,
    st: Any,
    stack_oids: set[int],
    key_to_oid: Mapping[int, int],
) -> bool:
    from .logic_writer import find_clean_placeholder_oids

    member_oids = [key_to_oid[int(mk)] for mk, _nm in st.members if int(mk) in key_to_oid]
    direct_non_stack = [oid for oid in member_oids if oid not in stack_oids]
    if not direct_non_stack:
        return False
    placeholders = set(find_clean_placeholder_oids(data, direct_non_stack))
    return any(oid not in placeholders for oid in direct_non_stack)


def _logic_index_mixer_graph(
    lmap: Any,
    stack_by_oid: Mapping[int, Any],
) -> tuple[dict[str, str], dict[str, str], set[str], dict[str, list[float]]]:
    from .logic_signal_flow import LOGIC_STEREO_OUT_BUS_ID

    bus_id_to_nid: dict[str, str] = {LOGIC_STEREO_OUT_BUS_ID: MASTER_NODE_ID}
    nid_by_name: dict[str, str] = {}
    for mt in lmap.mixer.tracks:
        if mt.track_type == "Master":
            continue
        oid = lmap.object_id_by_track_name.get(mt.name)
        ow = lmap.owner_by_track_name.get(mt.name)
        if oid is not None and oid in stack_by_oid:
            nid = f"stack:{oid}"
        elif mt.track_type == "Aux" and ow is not None:
            nid = f"aux:{ow}"
        else:
            continue
        nid_by_name[mt.name] = nid
        if mt.input_bus:
            bus_id_to_nid[mt.input_bus] = nid
    main_fed: set[str] = set()
    send_levels_in: dict[str, list[float]] = {}
    for mt in lmap.mixer.tracks:
        if mt.output_bus and mt.output_bus in bus_id_to_nid and bus_id_to_nid[mt.output_bus] != MASTER_NODE_ID:
            main_fed.add(bus_id_to_nid[mt.output_bus])
        for s in mt.sends:
            if not s.is_muted and s.destination_bus in bus_id_to_nid:
                tgt = bus_id_to_nid[s.destination_bus]
                if tgt != MASTER_NODE_ID:
                    send_levels_in.setdefault(tgt, []).append(float(s.volume_db) if s.volume_db is not None else -144.0)
    return bus_id_to_nid, nid_by_name, main_fed, send_levels_in


def _logic_build_aux_nodes(
    lmap: Any,
    nid_by_name: Mapping[str, str],
    bus_id_to_nid: Mapping[str, str],
    main_fed: set[str],
    send_levels_in: Mapping[str, list[float]],
    arrange_oids: set[int],
) -> list[DawTemplateNode]:
    aux_nodes: list[DawTemplateNode] = []
    for mt in lmap.mixer.tracks:
        nid = nid_by_name.get(mt.name)
        if not nid or not nid.startswith("aux:"):
            continue
        oid = lmap.object_id_by_track_name.get(mt.name)
        out_nid = bus_id_to_nid.get(mt.output_bus) if mt.output_bus else None
        act_sends = tuple(
            tgt for s in mt.sends
            if not s.is_muted and (tgt := bus_id_to_nid.get(s.destination_bus)) and tgt != MASTER_NODE_ID
        )
        s_in = send_levels_in.get(nid, [])
        has_active_send = any(v > -90.0 for v in s_in)
        is_parallel = (
            nid not in main_fed and has_active_send and out_nid is not None and (-105.0 <= mt.volume_db <= -85.0 or mt.is_muted)
        )
        is_fx = nid not in main_fed and not has_active_send and out_nid is not None and out_nid != MASTER_NODE_ID
        aux_nodes.append(DawTemplateNode(
            node_id=nid, name=mt.name, node_kind="fx_bus" if is_fx else "bus",
            input_bus=mt.input_bus, main_output_target=out_nid, active_send_targets=act_sends,
            is_arrange_row=(oid is not None and oid in arrange_oids),
            is_parallel_parked=is_parallel, raw_folder_type="Aux", bus_name=mt.name,
            role_label="FX Bus" if is_fx else ("Parallel Bus" if is_parallel else "Aux Bus"),
        ))
    return aux_nodes


def extract_logic_snapshot_from_bytes(data: bytes, template_path: str | Path) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` from a Logic Pro ``ProjectData`` binary image."""
    from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks
    from .logic_signal_flow import logic_to_mixer_session

    lmap = logic_to_mixer_session(data, apply_trim_gain=True)
    stacks = read_stacks(data)
    arrange_tracks = read_tracks(data)
    arrange_oids = {int(t["object_id"]) for t in arrange_tracks}
    key_to_oid = {int(t["key"]): int(t["object_id"]) for t in arrange_tracks}
    stack_by_oid = {int(s.object_id): s for s in stacks}
    bus_id_to_nid, nid_by_name, main_fed, send_levels_in = _logic_index_mixer_graph(lmap, stack_by_oid)
    mt_by_nid = {nid: mt for mt in lmap.mixer.tracks if (nid := nid_by_name.get(mt.name))}

    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    ordered_folders: list[str] = []
    ordered_buses: list[str] = []
    for st in stacks:
        nid = f"stack:{int(st.object_id)}"
        mt = mt_by_nid.get(nid)
        out_nid = bus_id_to_nid.get(mt.output_bus) if (mt and mt.output_bus) else None
        act_sends = tuple(
            tgt for s in (mt.sends if mt else ())
            if not s.is_muted and (tgt := bus_id_to_nid.get(s.destination_bus)) and tgt != MASTER_NODE_ID
        )
        p_nid = f"stack:{int(st.parent)}" if st.parent is not None else None
        is_sum = st.kind == "summing"
        node = DawTemplateNode(
            node_id=nid, name=st.name, node_kind="routing_folder" if is_sum else "basic_folder",
            parent_id=p_nid, input_bus=mt.input_bus if (mt and is_sum) else None,
            resolved_routing_target=nid if is_sum else p_nid, resolved_routing_label=st.name if is_sum else None,
            main_output_target=out_nid, active_send_targets=act_sends,
            has_preexisting_content=_logic_stack_has_content(data, st, set(stack_by_oid), key_to_oid),
            is_arrange_row=True, raw_folder_type="RoutingFolder" if is_sum else "BasicFolder",
            bus_name=st.name if is_sum else "", role_label="Summing Stack" if is_sum else "Folder Stack",
        )
        nodes_by_id[nid] = node
        nodes_by_name[st.name.lower()] = node
        ordered_folders.append(nid)

    for aux in _logic_build_aux_nodes(lmap, nid_by_name, bus_id_to_nid, main_fed, send_levels_in, arrange_oids):
        nodes_by_id[aux.node_id] = aux
        nodes_by_name.setdefault(aux.name.lower(), aux)
        (ordered_folders if not stacks else ordered_buses).append(aux.node_id)

    return DawTemplateSnapshot(
        daw_mode="logic", template_path=str(template_path), master_name="Stereo Out",
        nodes_by_id=nodes_by_id, nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(ordered_folders), ordered_bus_ids=tuple(ordered_buses),
        supports_deletion=False,
    )


def extract_logic_template_snapshot(logicx_path: str | Path) -> DawTemplateSnapshot:
    """Parse (or reuse cached) :class:`DawTemplateSnapshot` for a Logic Pro ``.logicx`` bundle."""
    from .logic_audit import read_active_project_data

    path = Path(logicx_path)
    sig = logic_bundle_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("logic_topo", sig)
        if isinstance(cached, DawTemplateSnapshot):
            return cached
    data, _alt, _alts = read_active_project_data(path)
    snap = extract_logic_snapshot_from_bytes(data, path)
    if sig is not None:
        store_cached_template_snapshot("logic_topo", sig, snap)
    return snap


# ── Fender Studio Pro ──────────────────────────────────────────────────


def _sp_resolve_target(
    dest_id: str | None,
    dest_name: str | None,
    uid_to_nid: Mapping[str, str],
    name_to_nid: Mapping[str, str],
    main_uids: set[str],
) -> str | None:
    if dest_id:
        base = dest_id.split("/", 1)[0].strip().lower()
        if base in main_uids:
            return MASTER_NODE_ID
        if base in uid_to_nid:
            return uid_to_nid[base]
    if dest_name:
        key = dest_name.strip().lower()
        if key in ("main", "master"):
            return MASTER_NODE_ID
        return name_to_nid.get(key)
    return None


def _sp_collect_channel_sends(
    ch: songlib.SongChannel,
    uid_to_nid: Mapping[str, str],
    name_to_nid: Mapping[str, str],
    main_uids: set[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    active: list[str] = []
    parked: list[str] = []
    for s in ch.sends:
        if s.is_sidechain:
            continue
        tgt = _sp_resolve_target(s.destination_id, s.destination_name, uid_to_nid, name_to_nid, main_uids)
        if tgt is None or tgt == MASTER_NODE_ID:
            continue
        (parked if s.bypassed else active).append(tgt)
    return tuple(active), tuple(parked)


def _sp_index_graph(song: songlib.SongSession) -> tuple[dict[str, str], dict[str, str], set[str], set[str], set[str], set[str]]:
    folder_tracks = [t for t in song.tracks if t.tag == "FolderTrack"]
    ch_by_uid = {c.uid.lower(): c for c in song.channels if c.uid}
    uid_to_nid: dict[str, str] = {}
    name_to_nid: dict[str, str] = {}
    main_uids: set[str] = set()
    for trk in folder_tracks:
        fid = f"folder:{trk.track_id or trk.index}"
        if trk.channel_id:
            uid_to_nid[trk.channel_id.lower()] = fid
            ch = ch_by_uid.get(trk.channel_id.lower())
            if ch is not None:
                lbl = (ch.label or ch.name or "").strip().lower()
                if lbl:
                    name_to_nid.setdefault(lbl, fid)
    for ch in song.channels:
        if ch.kind == "AudioOutputChannel" and ch.uid:
            main_uids.add(ch.uid.lower())
        elif ch.kind in _SP_BUS_KINDS or ch.kind in _SP_FX_KINDS:
            bid = uid_to_nid.get((ch.uid or "").lower()) or f"bus:{ch.uid or ch.index}"
            if ch.uid:
                uid_to_nid.setdefault(ch.uid.lower(), bid)
            for k in (ch.label, ch.name):
                if k and k.strip():
                    name_to_nid.setdefault(k.strip().lower(), bid)
        elif ch.kind in _SP_VCA_KINDS and ch.uid:
            uid_to_nid[ch.uid.lower()] = f"vca:{ch.uid}"
            lbl = (ch.label or ch.name or "").strip().lower()
            if lbl:
                name_to_nid.setdefault(lbl, f"vca:{ch.uid}")

    main_fed: set[str] = set()
    send_fed: set[str] = set()
    fx_fed_nids: set[str] = set()
    for ch in song.channels:
        if ch.kind in _SP_VCA_KINDS:
            continue
        out_nid = _sp_resolve_target(ch.output_id, ch.output_name, uid_to_nid, name_to_nid, main_uids)
        if out_nid and out_nid != MASTER_NODE_ID:
            main_fed.add(out_nid)
            if ch.kind in _SP_FX_KINDS:
                fx_fed_nids.add(out_nid)
        act, _pk = _sp_collect_channel_sends(ch, uid_to_nid, name_to_nid, main_uids)
        send_fed.update(act)
    return uid_to_nid, name_to_nid, main_uids, main_fed, send_fed, fx_fed_nids


def _sp_content_folder_ids(song: songlib.SongSession) -> set[str]:
    folder_by_tid = {t.track_id.lower(): t for t in song.tracks if t.tag == "FolderTrack" and t.track_id}
    content: set[str] = set()
    for trk in song.tracks:
        if trk.tag not in _SP_CONTENT_TAGS or not trk.parent_folder_id:
            continue
        cur_id: str | None = trk.parent_folder_id.lower()
        seen: set[str] = set()
        while cur_id and cur_id in folder_by_tid and cur_id not in seen:
            seen.add(cur_id)
            ft = folder_by_tid[cur_id]
            content.add(f"folder:{ft.track_id or ft.index}")
            cur_id = ft.parent_folder_id.lower() if ft.parent_folder_id else None
    return content


def _sp_build_vca_maps(
    song: songlib.SongSession,
    uid_to_nid: Mapping[str, str],
    name_to_nid: Mapping[str, str],
    main_uids: set[str],
) -> tuple[dict[str, set[str]], dict[str, str]]:
    vca_controlled: dict[str, set[str]] = {}
    vca_name_by_ch_uid: dict[str, str] = {}
    for ch in song.channels:
        if not (ch.vca_parent_id or ch.vca_parent):
            continue
        v_nid = _sp_resolve_target(ch.vca_parent_id, ch.vca_parent, uid_to_nid, name_to_nid, main_uids)
        src_nid = uid_to_nid.get((ch.uid or "").lower())
        if not src_nid and ch.kind not in _SP_VCA_KINDS:
            src_nid = f"track:{ch.uid or ch.name or ch.label}"
        if v_nid and v_nid.startswith("vca:") and src_nid:
            vca_controlled.setdefault(v_nid, set()).add(src_nid)
            if ch.uid and ch.vca_parent:
                vca_name_by_ch_uid[ch.uid.lower()] = ch.vca_parent
    return vca_controlled, vca_name_by_ch_uid


def _sp_read_song_xml_if_present(song_path: str | Path) -> str | None:
    path = Path(song_path) if song_path else None
    if path is None or not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if name.replace("\\", "/").lower() == "song/song.xml":
                    return zf.read(name).decode("utf-8", errors="replace")
    except Exception:
        return None
    return None


@dataclass(frozen=True, slots=True)
class _SpTopoCtx:
    uid_to_nid: Mapping[str, str]
    name_to_nid: Mapping[str, str]
    main_uids: set[str]
    main_fed: set[str]
    send_fed: set[str]
    fx_fed_nids: set[str]
    vca_controlled: Mapping[str, set[str]]
    vca_name_by_ch_uid: Mapping[str, str]
    vca_folder_bindings: Mapping[str, set[str]]
    cond_vca_by_fid: Mapping[str, str]


def _sp_build_folder_nodes(
    song: songlib.SongSession,
    ctx: _SpTopoCtx,
) -> tuple[list[DawTemplateNode], set[str]]:
    ch_by_uid = {c.uid.lower(): c for c in song.channels if c.uid}
    folder_tracks = [t for t in song.tracks if t.tag == "FolderTrack"]
    folder_by_tid = {t.track_id.lower(): t for t in folder_tracks if t.track_id}
    content_fids = _sp_content_folder_ids(song)
    nodes: list[DawTemplateNode] = []
    bound_bus_uids: set[str] = set()
    for idx, trk in enumerate(folder_tracks):
        fid = f"folder:{trk.track_id or trk.index}"
        direct_ch = ch_by_uid.get(trk.channel_id.lower()) if trk.channel_id else None
        if direct_ch is not None and direct_ch.uid:
            bound_bus_uids.add(direct_ch.uid.lower())
        p_trk = folder_by_tid.get(trk.parent_folder_id.lower()) if trk.parent_folder_id else None
        p_nid = f"folder:{p_trk.track_id or p_trk.index}" if p_trk is not None else None
        out_nid = (
            _sp_resolve_target(direct_ch.output_id, direct_ch.output_name, ctx.uid_to_nid, ctx.name_to_nid, ctx.main_uids)
            if direct_ch is not None else None
        )
        act_s, pk_s = (
            _sp_collect_channel_sends(direct_ch, ctx.uid_to_nid, ctx.name_to_nid, ctx.main_uids)
            if direct_ch is not None else ((), ())
        )
        is_fx = fid in ctx.fx_fed_nids
        nkind: NodeKind = "fx_folder" if is_fx else ("routing_folder" if direct_ch is not None else "basic_folder")
        bname = (direct_ch.label or direct_ch.name) if direct_ch is not None else ""
        static_vca = ctx.vca_name_by_ch_uid.get((direct_ch.uid or "").lower()) if direct_ch is not None else None
        cond_vca = ctx.cond_vca_by_fid.get(fid)
        nodes.append(DawTemplateNode(
            node_id=fid, name=trk.name or f"Folder {idx + 1}", node_kind=nkind, parent_id=p_nid,
            input_bus=bname or None, resolved_routing_target=fid if direct_ch is not None else p_nid,
            resolved_routing_label=bname or None,
            main_output_target=out_nid or (MASTER_NODE_ID if direct_ch is not None else None),
            active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=static_vca or cond_vca,
            vca_track_is_conditional=bool(cond_vca and not static_vca),
            has_preexisting_content=(fid in content_fids), raw_folder_type="routing" if direct_ch is not None else "basic",
            bus_name=bname, role_label="FX Folder" if is_fx else ("Bus Folder" if direct_ch is not None else "Basic Folder"),
        ))
    return nodes, bound_bus_uids


def _sp_build_bus_and_vca_nodes(
    song: songlib.SongSession,
    ctx: _SpTopoCtx,
    bound_bus_uids: set[str],
) -> tuple[list[DawTemplateNode], list[DawTemplateNode]]:
    buses: list[DawTemplateNode] = []
    vcas: list[DawTemplateNode] = []
    for ch in song.channels:
        uid_lc = (ch.uid or "").lower()
        if ch.kind in _SP_VCA_KINDS:
            vid = f"vca:{ch.uid or ch.index}"
            nm = (ch.label or ch.name or f"VCA {ch.index + 1}").strip()
            vcas.append(DawTemplateNode(
                node_id=vid, name=nm, node_kind="vca",
                vca_controlled_ids=tuple(sorted(ctx.vca_controlled.get(vid, ()))),
                vca_folder_binding_ids=tuple(sorted(ctx.vca_folder_bindings.get(vid, ()))),
                is_prunable=True, role_label="VCA",
            ))
            continue
        if (ch.kind not in _SP_BUS_KINDS and ch.kind not in _SP_FX_KINDS) or (uid_lc and uid_lc in bound_bus_uids):
            continue
        bid = f"bus:{ch.uid or ch.index}"
        nm = (ch.label or ch.name or f"Bus {ch.index + 1}").strip()
        out_nid = _sp_resolve_target(ch.output_id, ch.output_name, ctx.uid_to_nid, ctx.name_to_nid, ctx.main_uids) or MASTER_NODE_ID
        act_s, pk_s = _sp_collect_channel_sends(ch, ctx.uid_to_nid, ctx.name_to_nid, ctx.main_uids)
        is_fx = ch.kind in _SP_FX_KINDS
        is_par = (
            not is_fx and bid not in ctx.main_fed and bid in ctx.send_fed
            and (ch.volume_db is None or ch.volume_db <= -90.0 or bool(ch.muted))
        )
        cond_vca = ctx.cond_vca_by_fid.get(bid)
        buses.append(DawTemplateNode(
            node_id=bid, name=nm, node_kind="fx_bus" if is_fx else "bus", input_bus=nm,
            main_output_target=out_nid, active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=cond_vca, vca_track_is_conditional=bool(cond_vca),
            is_parallel_parked=is_par, raw_folder_type="aux", bus_name=nm,
            role_label="FX Bus" if is_fx else ("Parallel Bus" if is_par else "Group Bus"),
        ))
    return buses, vcas


def extract_studiopro_snapshot_from_session(
    song: songlib.SongSession,
    song_path: str | Path,
    *,
    song_xml: str | None = None,
) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` from a parsed ``songlib.SongSession``."""
    from .studiopro_signal_flow import discover_studiopro_folder_vcas

    uid_to_nid, name_to_nid, main_uids, main_fed, send_fed, fx_fed_nids = _sp_index_graph(song)
    vca_controlled, vca_name_by_ch_uid = _sp_build_vca_maps(song, uid_to_nid, name_to_nid, main_uids)
    eff_xml = song_xml if song_xml is not None else _sp_read_song_xml_if_present(song_path)
    leaf_vca_bindings = discover_studiopro_folder_vcas(song, eff_xml)
    vca_folder_bindings: dict[str, set[str]] = {}
    cond_vca_by_fid: dict[str, str] = {}
    for fid, bind in leaf_vca_bindings.items():
        vca_folder_bindings.setdefault(f"vca:{bind.vca_uid}", set()).add(fid)
        cond_vca_by_fid[fid] = bind.vca_name
    ctx = _SpTopoCtx(
        uid_to_nid=uid_to_nid, name_to_nid=name_to_nid, main_uids=main_uids,
        main_fed=main_fed, send_fed=send_fed, fx_fed_nids=fx_fed_nids,
        vca_controlled=vca_controlled, vca_name_by_ch_uid=vca_name_by_ch_uid,
        vca_folder_bindings=vca_folder_bindings, cond_vca_by_fid=cond_vca_by_fid,
    )
    folder_nodes, bound_bus_uids = _sp_build_folder_nodes(song, ctx)
    bus_nodes, vca_nodes = _sp_build_bus_and_vca_nodes(song, ctx, bound_bus_uids)
    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    ordered_folders = [n.node_id for n in folder_nodes]
    ordered_buses: list[str] = []
    for nd in folder_nodes:
        nodes_by_id[nd.node_id] = nd
        nodes_by_name[nd.name.lower()] = nd
    for bnode in bus_nodes:
        nodes_by_id[bnode.node_id] = bnode
        nodes_by_name.setdefault(bnode.name.lower(), bnode)
        if not folder_nodes and bnode.node_kind != "fx_bus":
            ordered_folders.append(bnode.node_id)
        else:
            ordered_buses.append(bnode.node_id)
    for vnode in vca_nodes:
        nodes_by_id[vnode.node_id] = vnode
        nodes_by_name.setdefault(vnode.name.lower(), vnode)
    return DawTemplateSnapshot(
        daw_mode="studiopro", template_path=str(song_path), master_name="Main",
        nodes_by_id=nodes_by_id, nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(ordered_folders), ordered_bus_ids=tuple(ordered_buses),
        ordered_vca_ids=tuple(v.node_id for v in vca_nodes), supports_deletion=True,
    )


def extract_studiopro_template_snapshot(song_path: str | Path) -> DawTemplateSnapshot:
    """Parse (or reuse cached) :class:`DawTemplateSnapshot` for a Studio Pro ``.song`` template."""
    import songlib

    path = Path(song_path)
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("studiopro_topo", sig)
        if isinstance(cached, DawTemplateSnapshot):
            return cached
    snap = extract_studiopro_snapshot_from_session(songlib.SongSession.open(path), path)
    if sig is not None:
        store_cached_template_snapshot("studiopro_topo", sig, snap)
    return snap


# ── Cubase / Nuendo ────────────────────────────────────────────────────


def _cpr_resolve_dest(
    dest_uid: int | None,
    dest_name: str | None,
    uid_to_nid: Mapping[int, str],
    name_to_nid: Mapping[str, str],
    output_uids: set[int],
) -> str | None:
    if dest_uid is not None and dest_uid > 0:
        if dest_uid in output_uids:
            return MASTER_NODE_ID
        if dest_uid in uid_to_nid:
            return uid_to_nid[dest_uid]
    if dest_name:
        key = dest_name.strip().lower()
        if key in ("stereo out", "main", "master"):
            return MASTER_NODE_ID
        return name_to_nid.get(key)
    return None


def _cpr_channel_out_and_sends(
    ch: CprChannel,
    uid_to_nid: Mapping[int, str],
    name_to_nid: Mapping[str, str],
    output_uids: set[int],
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    out_nid = (
        _cpr_resolve_dest(ch.output_bus_uid, ch.output_bus_name, uid_to_nid, name_to_nid, output_uids)
        if ch.output_bus_enabled else None
    )
    active: list[str] = []
    parked: list[str] = []
    if ch.direct_routing is not None and not ch.direct_routing.bypassed:
        for slot in sorted(ch.direct_routing.slots, key=lambda s: s.slot_index):
            if slot.slot_index >= 1 and slot.enabled:
                dt = _cpr_resolve_dest(slot.destination_uid, slot.destination_name, uid_to_nid, name_to_nid, output_uids)
                if dt is not None:
                    if out_nid is None:
                        out_nid = dt
                    elif dt != MASTER_NODE_ID:
                        active.append(dt)
    for snd in ch.sends:
        d_uid = snd.destination_id if isinstance(snd.destination_id, int) and not isinstance(snd.destination_id, bool) else None
        d_name = snd.destination_name or (snd.destination_id if isinstance(snd.destination_id, str) else None)
        tgt = _cpr_resolve_dest(d_uid, d_name, uid_to_nid, name_to_nid, output_uids)
        if tgt is None or tgt == MASTER_NODE_ID:
            continue
        (active if snd.enabled else parked).append(tgt)
    return out_nid, tuple(active), tuple(parked)


def _cpr_walk_folder_specs(
    sess: CprSession,
) -> tuple[list[tuple[str, str | None, CprFolderNode, CprChannel | None, bool]], dict[int, str]]:
    """Return ordered ``(fid, parent_fid, node, direct_bus, is_explicit_tggf)`` and ``group_ch_idx -> fid``."""
    from .cubase_signal_flow import _next_unique_fid, _resolve_folder_direct_group

    ch_by_idx = {ch.index: ch for ch in sess.channels}
    trk_by_idx = {t.index: t for t in sess.tracks}
    bound: set[int] = set()
    used_fids: set[str] = set()
    specs: list[tuple[str, str | None, CprFolderNode, CprChannel | None, bool]] = []
    ch_idx_to_fid: dict[int, str] = {}

    def _seed(nodes: Sequence[CprFolderNode]) -> None:
        for nd in nodes:
            if not nd.is_system:
                if nd.group_channel_index is not None:
                    bound.add(nd.group_channel_index)
                _seed(nd.children)

    def _walk(nodes: Sequence[CprFolderNode], parent_fid: str | None) -> None:
        for nd in nodes:
            if nd.is_system:
                continue
            selector = "/".join(nd.folder_path)
            fid = _next_unique_fid(f"folder:{selector}", used_fids)
            is_tggf = nd.group_channel_index is not None
            direct_bus, _g_trk = _resolve_folder_direct_group(nd, trk_by_idx, ch_by_idx, bound)
            if direct_bus is not None:
                bound.add(direct_bus.index)
                ch_idx_to_fid[direct_bus.index] = fid
            specs.append((fid, parent_fid, nd, direct_bus, is_tggf))
            _walk(nd.children, fid)

    _seed(sess.folders)
    _walk(sess.folders, None)
    return specs, ch_idx_to_fid


def _cpr_vca_map(
    sess: CprSession,
    ch_idx_to_nid: Mapping[int, str],
) -> tuple[dict[str, set[str]], dict[str, str]]:
    vca_controlled: dict[str, set[str]] = {}
    vca_name_by_nid: dict[str, str] = {}
    vca_by_group: dict[str, list[CprChannel]] = {}
    for ch in sess.channels:
        if ch.channel_type == "vca" and ch.vca_controls_group:
            vca_by_group.setdefault(ch.vca_controls_group, []).append(ch)
    ch_by_idx = {c.index: c for c in sess.channels}
    for ch in sess.channels:
        if not ch.vca_group:
            continue
        tgt_nid = ch_idx_to_nid.get(ch.index)
        if not tgt_nid and ch.channel_type not in ("vca", "output"):
            tgt_nid = f"track:{ch.index}"
        if not tgt_nid:
            continue
        for vca in vca_by_group.get(ch.vca_group, ()):
            vid = f"vca:{vca.index}"
            vca_controlled.setdefault(vid, set()).add(tgt_nid)
            vca_name_by_nid.setdefault(tgt_nid, vca.name)
    for lg in sess.link_groups:
        for v_idx in lg.vca_channel_indices:
            vid = f"vca:{v_idx}"
            v_ch = ch_by_idx.get(v_idx)
            for m_idx in lg.member_channel_indices:
                if m_idx == v_idx:
                    continue
                m_nid = ch_idx_to_nid.get(m_idx)
                if not m_nid:
                    m_ch = ch_by_idx.get(m_idx)
                    if m_ch is not None and m_ch.channel_type not in ("vca", "output"):
                        m_nid = f"track:{m_idx}"
                if m_nid:
                    vca_controlled.setdefault(vid, set()).add(m_nid)
                    if v_ch is not None:
                        vca_name_by_nid.setdefault(m_nid, v_ch.name)
    return vca_controlled, vca_name_by_nid


@dataclass(frozen=True, slots=True)
class _CprGraphCtx:
    master_name: str
    ch_idx_to_fid: Mapping[int, str]
    uid_to_nid: Mapping[int, str]
    name_to_nid: Mapping[str, str]
    output_uids: frozenset[int]
    main_fed: frozenset[str]
    send_fed: frozenset[str]
    vca_controlled: dict[str, set[str]]
    vca_name_by_nid: dict[str, str]
    vca_folder_bindings: Mapping[str, set[str]]
    cond_vca_by_fid: Mapping[str, str]


def _cpr_index_channels(
    sess: CprSession,
    ch_idx_to_fid: Mapping[int, str],
) -> _CprGraphCtx:
    from .cubase_signal_flow import discover_cubase_folder_vcas

    uid_to_nid: dict[int, str] = {}
    name_to_nid: dict[str, str] = {}
    output_uids: set[int] = set()
    ch_idx_to_nid: dict[int, str] = {}
    master_name = "Stereo Out"
    for ch in sess.channels:
        if ch.channel_type == "output":
            if ch.name.strip().lower() == "stereo out" or master_name == "Stereo Out":
                master_name = ch.name.strip() or "Stereo Out"
            for u in (ch.bus_uid, ch.output_bus_self_uid):
                if u is not None and u > 0:
                    output_uids.add(u)
        elif ch.channel_type in ("group", "fx"):
            nid = ch_idx_to_fid.get(ch.index) or f"group:{ch.index}"
            ch_idx_to_nid[ch.index] = nid
            for u in (ch.bus_uid, ch.output_bus_self_uid):
                if u is not None and u > 0:
                    uid_to_nid.setdefault(u, nid)
            if ch.name and ch.name.strip():
                name_to_nid.setdefault(ch.name.strip().lower(), nid)
        elif ch.channel_type == "vca":
            ch_idx_to_nid[ch.index] = f"vca:{ch.index}"
    main_fed: set[str] = set()
    send_fed: set[str] = set()
    for ch in sess.channels:
        if ch.channel_type == "vca":
            continue
        out_nid, act_s, _pk_s = _cpr_channel_out_and_sends(ch, uid_to_nid, name_to_nid, output_uids)
        if out_nid and out_nid != MASTER_NODE_ID:
            main_fed.add(out_nid)
        send_fed.update(act_s)
    vca_controlled, vca_name_by_nid = _cpr_vca_map(sess, ch_idx_to_nid)
    vca_folder_bindings: dict[str, set[str]] = {}
    cond_vca_by_fid: dict[str, str] = {}
    for fid, bind in discover_cubase_folder_vcas(sess).items():
        vca_folder_bindings.setdefault(f"vca:{bind.vca_channel_index}", set()).add(fid)
        cond_vca_by_fid[fid] = bind.vca_name
    return _CprGraphCtx(
        master_name=master_name, ch_idx_to_fid=ch_idx_to_fid, uid_to_nid=uid_to_nid,
        name_to_nid=name_to_nid, output_uids=frozenset(output_uids),
        main_fed=frozenset(main_fed), send_fed=frozenset(send_fed),
        vca_controlled=vca_controlled, vca_name_by_nid=vca_name_by_nid,
        vca_folder_bindings=vca_folder_bindings, cond_vca_by_fid=cond_vca_by_fid,
    )


def _cpr_build_folder_nodes(
    sess: CprSession,
    folder_specs: list[tuple[str, str | None, CprFolderNode, CprChannel | None, bool]],
    ctx: _CprGraphCtx,
) -> tuple[list[DawTemplateNode], dict[int, str], dict[int, str]]:
    trk_by_idx = {t.index: t for t in sess.tracks}
    folder_nodes: list[DawTemplateNode] = []
    vca_parent_fid: dict[int, str] = {}
    fx_parent_fid: dict[int, str] = {}
    out_uids = set(ctx.output_uids)
    for fid, parent_fid, nd, direct_bus, is_tggf in folder_specs:
        child_tracks = [trk_by_idx[i] for i in nd.track_indices if i in trk_by_idx]
        has_content = any(t.track_type in _CPR_CONTENT_TYPES for t in child_tracks)
        has_fx = any(t.track_type == "fx" for t in child_tracks)
        for t in child_tracks:
            if t.channel_index is not None:
                if t.track_type == "vca":
                    vca_parent_fid[t.channel_index] = fid
                elif t.track_type == "fx":
                    fx_parent_fid[t.channel_index] = fid
        out_nid, act_s, pk_s = (
            _cpr_channel_out_and_sends(direct_bus, ctx.uid_to_nid, ctx.name_to_nid, out_uids)
            if direct_bus is not None else (None, (), ())
        )
        is_fx_f = has_fx and not has_content
        is_prun = direct_bus is None or is_tggf or fid in ctx.main_fed or fid in ctx.send_fed
        nkind: NodeKind = "fx_folder" if is_fx_f else ("routing_folder" if direct_bus is not None else "basic_folder")
        static_vca = ctx.vca_name_by_nid.get(fid)
        cond_vca = ctx.cond_vca_by_fid.get(fid)
        folder_nodes.append(DawTemplateNode(
            node_id=fid, name=nd.name or fid, node_kind=nkind, parent_id=parent_fid,
            input_bus=direct_bus.name if direct_bus is not None else None,
            resolved_routing_target=fid if direct_bus is not None else parent_fid,
            resolved_routing_label=direct_bus.name if direct_bus is not None else None,
            main_output_target=out_nid, active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=static_vca or cond_vca,
            vca_track_is_conditional=bool(cond_vca and not static_vca),
            has_preexisting_content=has_content, is_prunable=is_prun,
            raw_folder_type="routing" if direct_bus is not None else "basic",
            bus_name=direct_bus.name if direct_bus is not None else "",
            role_label="FX Folder" if is_fx_f else ("Folder + Group" if direct_bus is not None else "Basic Folder"),
        ))
    return folder_nodes, vca_parent_fid, fx_parent_fid


def _cpr_build_bus_and_vca_nodes(
    sess: CprSession,
    ctx: _CprGraphCtx,
    vca_parent_fid: Mapping[int, str],
    fx_parent_fid: Mapping[int, str],
) -> tuple[list[DawTemplateNode], list[DawTemplateNode]]:
    buses: list[DawTemplateNode] = []
    vcas: list[DawTemplateNode] = []
    out_uids = set(ctx.output_uids)
    for ch in sess.channels:
        if ch.channel_type == "vca":
            vid = f"vca:{ch.index}"
            vcas.append(DawTemplateNode(
                node_id=vid, name=ch.name or f"VCA {ch.index + 1}", node_kind="vca",
                parent_id=vca_parent_fid.get(ch.index),
                vca_controlled_ids=tuple(sorted(ctx.vca_controlled.get(vid, ()))),
                vca_folder_binding_ids=tuple(sorted(ctx.vca_folder_bindings.get(vid, ()))),
                is_prunable=True, role_label="VCA",
            ))
            continue
        if ch.channel_type not in ("group", "fx") or ch.index in ctx.ch_idx_to_fid:
            continue
        bid = f"group:{ch.index}"
        out_nid, act_s, pk_s = _cpr_channel_out_and_sends(ch, ctx.uid_to_nid, ctx.name_to_nid, out_uids)
        is_fx = ch.channel_type == "fx"
        is_par = (
            not is_fx and bid not in ctx.main_fed and bid in ctx.send_fed and out_nid is not None
            and (ch.volume_db is None or ch.volume_db <= -90.0 or bool(ch.muted))
        )
        static_vca = ctx.vca_name_by_nid.get(bid)
        cond_vca = ctx.cond_vca_by_fid.get(bid)
        buses.append(DawTemplateNode(
            node_id=bid, name=ch.name or f"Group {ch.index + 1}", node_kind="fx_bus" if is_fx else "bus",
            parent_id=fx_parent_fid.get(ch.index), input_bus=ch.name or None,
            main_output_target=out_nid, active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=static_vca or cond_vca,
            vca_track_is_conditional=bool(cond_vca and not static_vca),
            is_parallel_parked=is_par,
            raw_folder_type="aux", bus_name=ch.name or "",
            role_label="FX Bus" if is_fx else ("Parallel Bus" if is_par else "Group Bus"),
        ))
    return buses, vcas


def extract_cubase_snapshot_from_session(sess: CprSession, cpr_path: str | Path) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` from a parsed ``cprlib.CprSession``."""
    folder_specs, ch_idx_to_fid = _cpr_walk_folder_specs(sess)
    ctx = _cpr_index_channels(sess, ch_idx_to_fid)
    folder_nodes, vca_parent_fid, fx_parent_fid = _cpr_build_folder_nodes(sess, folder_specs, ctx)
    bus_nodes, vca_nodes = _cpr_build_bus_and_vca_nodes(sess, ctx, vca_parent_fid, fx_parent_fid)
    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    ordered_folders = [n.node_id for n in folder_nodes]
    ordered_buses: list[str] = []
    for nd in folder_nodes:
        nodes_by_id[nd.node_id] = nd
        nodes_by_name[nd.name.lower()] = nd
    for bnode in bus_nodes:
        nodes_by_id[bnode.node_id] = bnode
        nodes_by_name.setdefault(bnode.name.lower(), bnode)
        if not folder_specs and bnode.node_kind != "fx_bus":
            ordered_folders.append(bnode.node_id)
        else:
            ordered_buses.append(bnode.node_id)
    for vnode in vca_nodes:
        nodes_by_id[vnode.node_id] = vnode
        nodes_by_name.setdefault(vnode.name.lower(), vnode)
    return DawTemplateSnapshot(
        daw_mode="cubase", template_path=str(cpr_path), master_name=ctx.master_name,
        nodes_by_id=nodes_by_id, nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(ordered_folders), ordered_bus_ids=tuple(ordered_buses),
        ordered_vca_ids=tuple(v.node_id for v in vca_nodes), supports_deletion=True,
    )


def extract_cubase_template_snapshot(cpr_path: str | Path) -> DawTemplateSnapshot:
    """Parse (or reuse cached) :class:`DawTemplateSnapshot` for a Cubase / Nuendo ``.cpr`` template."""
    from cprlib import CprSession

    path = Path(cpr_path)
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("cubase_topo", sig)
        if isinstance(cached, DawTemplateSnapshot):
            return cached
    snap = extract_cubase_snapshot_from_session(CprSession.open(path), path)
    if sig is not None:
        store_cached_template_snapshot("cubase_topo", sig, snap)
    return snap


# ── Ardour ─────────────────────────────────────────────────────────────


def _ardour_route_targets(
    route: ArdourRoute,
    bus_nid_by_name_lc: Mapping[str, str],
    bus_nid_by_rid: Mapping[str, str],
    master_name_lc: str,
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    main_out: str | None = None
    for tname in route.output_targets:
        low = tname.strip().lower()
        if low == master_name_lc or low == "master":
            main_out = MASTER_NODE_ID
            break
        hit = bus_nid_by_name_lc.get(low)
        if hit and hit != bus_nid_by_rid.get(route.route_id):
            main_out = hit
            break
    act_sends: list[str] = []
    parked_sends: list[str] = []
    for snd in route.sends:
        tgt = bus_nid_by_rid.get(snd.target_route_id)
        if not tgt or tgt == MASTER_NODE_ID:
            continue
        (act_sends if snd.active else parked_sends).append(tgt)
    return main_out, tuple(act_sends), tuple(parked_sends)


@dataclass(frozen=True, slots=True)
class _ArdourTopoCtx:
    master_lc: str
    bus_by_id: Mapping[str, ArdourRoute]
    bus_nid_by_rid: Mapping[str, str]
    bus_nid_by_name_lc: Mapping[str, str]
    primary_ids: frozenset[str]
    fx_ids: frozenset[str]
    live_track_ids: frozenset[str]
    track_by_id: Mapping[str, ArdourRoute]
    track_fed_nids: frozenset[str]
    vca_name_by_num: Mapping[int, str]
    vca_controlled: dict[int, set[str]]
    vca_folder_bindings: dict[int, set[str]]


def _ardour_group_nodes(
    sess: ArdourSession,
    ctx: _ArdourTopoCtx,
) -> tuple[list[DawTemplateNode], set[str]]:
    from .ardour_signal_flow import ardour_bus_chain_vca_numbers

    folder_nodes: list[DawTemplateNode] = []
    claimed_bus_ids: set[str] = set()
    vca_by_num = {v.number: v for v in sess.vcas}

    def _vca_anc(start_n: int) -> set[int]:
        seen: set[int] = set()
        stk = [start_n]
        while stk:
            c = stk.pop()
            if c > 0 and c not in seen:
                seen.add(c)
                vo = vca_by_num.get(c)
                if vo is not None:
                    stk.extend(vo.master_numbers)
        return seen

    for rg in sess.route_groups:
        nid = f"group:{rg.group_id}"
        sub_bus = ctx.bus_by_id.get(rg.subgroup_bus_id) if rg.subgroup_bus_id else None
        if sub_bus is not None:
            claimed_bus_ids.add(sub_bus.route_id)
            out_nid, act_s, pk_s = _ardour_route_targets(sub_bus, ctx.bus_nid_by_name_lc, ctx.bus_nid_by_rid, ctx.master_lc)
            for vn in sub_bus.vca_master_numbers:
                ctx.vca_controlled.setdefault(vn, set()).add(nid)
        else:
            out_nid, act_s, pk_s = (MASTER_NODE_ID, (), ())
        is_cond_vca = False
        vca_lbl: str | None = None
        if rg.group_master_number > 0:
            bus_chain_vcas = ardour_bus_chain_vca_numbers(sess, sub_bus.route_id) if sub_bus is not None else frozenset()
            pre_slaved = any(
                rg.group_master_number in ctx.track_by_id[rid].vca_master_numbers
                for rid in rg.route_ids
                if rid in ctx.track_by_id
            )
            direct_bus_slaved = sub_bus is not None and rg.group_master_number in sub_bus.vca_master_numbers
            if pre_slaved or direct_bus_slaved:
                ctx.vca_controlled.setdefault(rg.group_master_number, set()).add(nid)
                vca_lbl = ctx.vca_name_by_num.get(rg.group_master_number)
            elif _vca_anc(rg.group_master_number) & bus_chain_vcas:
                ctx.vca_folder_bindings.setdefault(rg.group_master_number, set()).add(nid)
            else:
                ctx.vca_folder_bindings.setdefault(rg.group_master_number, set()).add(nid)
                vca_lbl = ctx.vca_name_by_num.get(rg.group_master_number)
                is_cond_vca = True
        if not vca_lbl and sub_bus is not None and sub_bus.vca_master_numbers:
            vca_lbl = ctx.vca_name_by_num.get(sub_bus.vca_master_numbers[0])
            is_cond_vca = False
        has_content = any(rid in ctx.live_track_ids for rid in rg.route_ids) or (nid in ctx.track_fed_nids)
        folder_nodes.append(DawTemplateNode(
            node_id=nid, name=rg.name or (sub_bus.name if sub_bus is not None else nid),
            node_kind="routing_folder" if sub_bus is not None else "basic_folder",
            input_bus=sub_bus.name if sub_bus is not None else None,
            resolved_routing_target=nid if sub_bus is not None else MASTER_NODE_ID,
            resolved_routing_label=sub_bus.name if sub_bus is not None else None,
            main_output_target=out_nid, active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=vca_lbl, vca_track_is_conditional=is_cond_vca,
            has_preexisting_content=has_content,
            raw_folder_type="routing" if sub_bus is not None else "basic",
            bus_name=sub_bus.name if sub_bus is not None else "",
            role_label="Group + Bus" if sub_bus is not None else "Route Group",
        ))
    return folder_nodes, claimed_bus_ids


def _ardour_unclaimed_bus_nodes(
    ctx: _ArdourTopoCtx,
    claimed_bus_ids: set[str],
) -> tuple[list[DawTemplateNode], list[DawTemplateNode]]:
    primary_nodes: list[DawTemplateNode] = []
    bus_nodes: list[DawTemplateNode] = []
    for bus in sorted(ctx.bus_by_id.values(), key=lambda r: r.order):
        if bus.route_id in claimed_bus_ids:
            continue
        nid = f"bus:{bus.route_id}"
        out_nid, act_s, pk_s = _ardour_route_targets(bus, ctx.bus_nid_by_name_lc, ctx.bus_nid_by_rid, ctx.master_lc)
        for vn in bus.vca_master_numbers:
            ctx.vca_controlled.setdefault(vn, set()).add(nid)
        vca_lbl = ctx.vca_name_by_num.get(bus.vca_master_numbers[0]) if bus.vca_master_numbers else None
        is_fx = bus.route_id in ctx.fx_ids
        is_primary = bus.route_id in ctx.primary_ids and not is_fx
        is_par = (not is_fx) and (not is_primary) and (out_nid is not None) and (bus.fader_db <= -90.0 or bus.muted)
        node = DawTemplateNode(
            node_id=nid, name=bus.name or nid,
            node_kind="routing_folder" if is_primary else ("fx_bus" if is_fx else "bus"),
            input_bus=bus.name or None,
            resolved_routing_target=nid if is_primary else None,
            resolved_routing_label=bus.name if is_primary else None,
            main_output_target=out_nid, active_send_targets=act_s, parked_send_targets=pk_s,
            vca_track=vca_lbl, has_preexisting_content=(nid in ctx.track_fed_nids),
            is_parallel_parked=is_par,
            raw_folder_type="routing" if is_primary else "aux",
            bus_name=bus.name or "",
            role_label="Audio Bus" if is_primary else ("FX Bus" if is_fx else ("Parallel Bus" if is_par else "Submix Bus")),
        )
        (primary_nodes if is_primary else bus_nodes).append(node)
    return primary_nodes, bus_nodes


def _ardour_build_nodes(
    sess: ArdourSession,
) -> tuple[str, list[DawTemplateNode], list[DawTemplateNode], list[DawTemplateNode]]:
    from .ardour_signal_flow import classify_ardour_buses

    master = sess.master_route()
    master_name = master.name if (master is not None and master.name) else "Master"
    primary_ids, _downstream_ids, fx_ids = classify_ardour_buses(sess)
    rg_by_bus_id = {rg.subgroup_bus_id: rg for rg in sess.route_groups if rg.subgroup_bus_id}
    bus_by_id = {r.route_id: r for r in sess.routes if r.is_audio_bus}
    bus_nid_by_rid: dict[str, str] = {}
    bus_nid_by_name_lc: dict[str, str] = {}
    for bus in bus_by_id.values():
        rg = rg_by_bus_id.get(bus.route_id)
        nid = f"group:{rg.group_id}" if rg is not None else f"bus:{bus.route_id}"
        bus_nid_by_rid[bus.route_id] = nid
        if bus.name.strip():
            bus_nid_by_name_lc.setdefault(bus.name.strip().lower(), nid)
    live_tracks = [r for r in sess.routes if not r.is_audio_bus and not r.is_master and not r.is_special]
    live_track_ids = frozenset(r.route_id for r in live_tracks)
    track_fed_nids: set[str] = set()
    track_slaved_vcas: set[int] = set()
    for trk in live_tracks:
        track_slaved_vcas.update(n for n in trk.vca_master_numbers if n > 0)
        for tname in trk.output_targets:
            hit = bus_nid_by_name_lc.get(tname.strip().lower())
            if hit:
                track_fed_nids.add(hit)
        for snd in trk.sends:
            hit = bus_nid_by_rid.get(snd.target_route_id)
            if hit:
                track_fed_nids.add(hit)
    vca_controlled: dict[int, set[str]] = {}
    vca_folder_bindings: dict[int, set[str]] = {}
    for v in sess.vcas:
        for parent_v in v.master_numbers:
            if parent_v > 0:
                vca_controlled.setdefault(parent_v, set()).add(f"vca:{v.number}")
    ctx = _ArdourTopoCtx(
        master_lc=master_name.strip().lower(), bus_by_id=bus_by_id,
        bus_nid_by_rid=bus_nid_by_rid, bus_nid_by_name_lc=bus_nid_by_name_lc,
        primary_ids=frozenset(primary_ids), fx_ids=frozenset(fx_ids),
        live_track_ids=live_track_ids, track_by_id={r.route_id: r for r in live_tracks},
        track_fed_nids=frozenset(track_fed_nids),
        vca_name_by_num={v.number: v.name for v in sess.vcas},
        vca_controlled=vca_controlled, vca_folder_bindings=vca_folder_bindings,
    )
    folder_nodes, claimed_bus_ids = _ardour_group_nodes(sess, ctx)
    primary_nodes, bus_nodes = _ardour_unclaimed_bus_nodes(ctx, claimed_bus_ids)
    folder_nodes.extend(primary_nodes)
    vca_nodes = [
        DawTemplateNode(
            node_id=f"vca:{v.number}", name=v.name or f"VCA {v.number}", node_kind="vca",
            vca_controlled_ids=tuple(sorted(ctx.vca_controlled.get(v.number, ()))),
            vca_folder_binding_ids=tuple(sorted(ctx.vca_folder_bindings.get(v.number, ()))),
            is_prunable=(v.number not in track_slaved_vcas), role_label="VCA",
        )
        for v in sess.vcas
    ]
    return master_name, folder_nodes, bus_nodes, vca_nodes


def extract_ardour_snapshot_from_session(sess: ArdourSession, ardour_path: str | Path) -> DawTemplateSnapshot:
    """Build a :class:`DawTemplateSnapshot` from a parsed :class:`ArdourSession`."""
    master_name, folder_nodes, bus_nodes, vca_nodes = _ardour_build_nodes(sess)
    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    for nd in folder_nodes:
        nodes_by_id[nd.node_id] = nd
        nodes_by_name[nd.name.lower()] = nd
    for nd in (*bus_nodes, *vca_nodes):
        nodes_by_id[nd.node_id] = nd
        nodes_by_name.setdefault(nd.name.lower(), nd)
    return DawTemplateSnapshot(
        daw_mode="ardour",
        template_path=str(ardour_path),
        master_name=master_name,
        nodes_by_id=nodes_by_id,
        nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(n.node_id for n in folder_nodes),
        ordered_bus_ids=tuple(n.node_id for n in bus_nodes),
        ordered_vca_ids=tuple(n.node_id for n in vca_nodes),
        supports_deletion=True,
    )


def extract_ardour_template_snapshot(ardour_path: str | Path) -> DawTemplateSnapshot:
    """Parse (or reuse cached) :class:`DawTemplateSnapshot` for an Ardour ``.ardour`` / ``.template`` file."""
    from .ardour_xml import parse_ardour_file

    path = Path(ardour_path)
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("ardour_topo", sig)
        if isinstance(cached, DawTemplateSnapshot):
            return cached
    snap = extract_ardour_snapshot_from_session(parse_ardour_file(path), path)
    if sig is not None:
        store_cached_template_snapshot("ardour_topo", sig, snap)
    return snap


# ── Unified Dispatcher ─────────────────────────────────────────────────


_MASTER_BY_DAW: dict[str, str] = {
    "protools": "Out 1-2",
    "dawproject": "Master",
    "reaper": "Master",
    "logic": "Stereo Out",
    "studiopro": "Main",
    "cubase": "Stereo Out",
    "ardour": "Master",
}


def _blank_dawproject_donor_meta(
    trim_plugin: str,
) -> tuple[str | None, bool, float | None, float | None, dict[str, tuple[float, float]]]:
    from .dawproject_signal_flow import normalize_dawproject_trim_plugin
    from .dawproject_vst3 import resolve_vst3_trim_donor

    pref = normalize_dawproject_trim_plugin(trim_plugin)
    bounds: dict[str, tuple[float, float]] = {}
    donor_name: str | None = None
    for fmt in ("Mono", "Stereo"):
        donor = resolve_vst3_trim_donor({}, fmt, require_calibrated=True, preferred_plugin_id=pref)
        if donor is not None:
            donor_name = donor_name or donor.trim_info.plugin_name
            bounds[fmt] = (donor.trim_info.min_db, donor.trim_info.max_db)
    if not bounds:
        return None, False, None, None, {}
    mins = [b[0] for b in bounds.values()]
    maxs = [b[1] for b in bounds.values()]
    return donor_name, True, max(mins), min(maxs), bounds


def get_cached_daw_template_snapshot(
    daw_mode: str,
    template_path: str | Path | None,
    *,
    is_blank_project: bool = False,
    folders: Sequence[Mapping[str, Any]] | None = None,
    trim_plugin: str = "auto",
) -> DawTemplateSnapshot | None:
    """Return an already-cached :class:`DawTemplateSnapshot` without performing disk parsing."""
    mode = (daw_mode or "").strip().lower()
    if is_blank_project:
        return load_daw_template_snapshot(
            mode, None, is_blank_project=True, folders=folders, trim_plugin=trim_plugin,
        )
    raw_path = str(template_path or "").strip()
    if not raw_path:
        return None
    path = Path(raw_path)
    if mode == "logic":
        sig = logic_bundle_stat_signature(path)
        cached = get_cached_template_snapshot("logic_topo", sig) if sig is not None else None
        return cached if isinstance(cached, DawTemplateSnapshot) else None
    sig_file = file_stat_signature(path)
    if sig_file is None:
        return None
    if mode == "dawproject":
        from . import dawproject_signal_flow as _dp_sf

        pref = _dp_sf.normalize_dawproject_trim_plugin(trim_plugin)
        cached = get_cached_template_snapshot("dawproject_topo", (sig_file, pref))
        return cached if isinstance(cached, DawTemplateSnapshot) else None
    kind_by_mode = {
        "protools": "protools_topo",
        "reaper": "reaper_topo",
        "studiopro": "studiopro_topo",
        "cubase": "cubase_topo",
        "ardour": "ardour_topo",
    }
    kind = kind_by_mode.get(mode)
    if kind is None:
        return None
    cached = get_cached_template_snapshot(kind, sig_file)
    return cached if isinstance(cached, DawTemplateSnapshot) else None


def load_daw_template_snapshot(
    daw_mode: str,
    template_path: str | Path | None,
    *,
    is_blank_project: bool = False,
    folders: Sequence[Mapping[str, Any]] | None = None,
    trim_plugin: str = "auto",
) -> DawTemplateSnapshot | None:
    """Load (or reuse cached) :class:`DawTemplateSnapshot` for any of the 6 supported DAWs."""
    mode = (daw_mode or "").strip().lower()
    if is_blank_project:
        if mode == "protools":
            from .protools_ptx_preview import extract_blank_protools_snapshot

            return extract_blank_protools_snapshot([dict(f) for f in (folders or ())])
        donor_name: str | None = None
        has_cal = False
        dmin: float | None = None
        dmax: float | None = None
        cal_bounds: dict[str, tuple[float, float]] = {}
        if mode == "dawproject":
            donor_name, has_cal, dmin, dmax, cal_bounds = _blank_dawproject_donor_meta(trim_plugin)
        return build_blank_topology_snapshot(
            mode,
            _MASTER_BY_DAW.get(mode, "Master"),
            list(folders or ()),
            supports_deletion=(mode != "logic"),
            donor_plugin_name=donor_name,
            has_calibrated_donor=has_cal,
            donor_min_db=dmin,
            donor_max_db=dmax,
            calibrated_bounds_by_format=cal_bounds,
        )
    raw_path = str(template_path or "").strip()
    if not raw_path:
        return None
    if mode == "protools":
        from .protools_ptx_preview import extract_protools_template_snapshot

        return extract_protools_template_snapshot(raw_path)
    if mode == "dawproject":
        return extract_dawproject_template_snapshot(raw_path, trim_plugin=trim_plugin)
    if mode == "reaper":
        return extract_reaper_template_snapshot(raw_path)
    if mode == "logic":
        return extract_logic_template_snapshot(raw_path)
    if mode == "studiopro":
        return extract_studiopro_template_snapshot(raw_path)
    if mode == "cubase":
        return extract_cubase_template_snapshot(raw_path)
    if mode == "ardour":
        return extract_ardour_template_snapshot(raw_path)
    return None


register_topology_snapshot_warmer("dawproject", extract_dawproject_snapshot_from_root)
register_topology_snapshot_warmer("reaper", extract_reaper_snapshot_from_root)
register_topology_snapshot_warmer("logic", extract_logic_snapshot_from_bytes)
register_topology_snapshot_warmer("studiopro", extract_studiopro_snapshot_from_session)
register_topology_snapshot_warmer("cubase", extract_cubase_snapshot_from_session)
register_topology_snapshot_warmer("ardour", extract_ardour_snapshot_from_session)
