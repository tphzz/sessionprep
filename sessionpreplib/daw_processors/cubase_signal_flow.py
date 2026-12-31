"""Cubase / Nuendo (``.cpr``) signal-flow DAG adapter, config schema, and staging resolver."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
import logging
import math
import os
from typing import Any

from cprlib import CprChannel, CprFolderNode, CprSession
import numpy as np
import soundfile as sf

from ..models import ParamSpec, SessionContext, TrackContext
from ..signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_NONE,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    TRACK_GAIN_METHOD_CLIP,
    TRACK_GAIN_METHOD_TRIM,
    HostGainLimits,
    LeafAudioInput,
    MixerInsert,
    MixerSend,
    MixerSession,
    MixerTrack,
    SignalFlowGraph,
    TrackStagingPlan,
    TrimPluginInfo,
    TrimPolicyConfig,
    build_signal_flow,
    leaf_file_signatures_from_entries,
    normalize_track_gain_method,
    resolve_effective_gain_mode,
    resolve_track_staging,
    signal_flow_attenuate_only,
)
from ..strip_silence import (
    ResolvedTrackStrip,
    StripSilenceParams,
    build_strip_silence_params,
    default_group_strip_silence,
    resolve_track_strip_decision,
)
from .config_specs import cubase_core_config_params
from .cubase_audit import (
    CUBASE_DEFAULT_FADER_CEILING_DB,
    CUBASE_DEFAULT_PAN_LAW_DB,
    CUBASE_FADER_MAX_DB,
    CUBASE_FADER_MIN_DB,
    parse_cubase_pan_law_db,
)

log = logging.getLogger(__name__)

CUBASE_CLIP_GAIN_MIN_DB = -96.0
CUBASE_CLIP_GAIN_MAX_DB = 24.0
CUBASE_PRE_GAIN_MIN_DB = -48.0
CUBASE_PRE_GAIN_MAX_DB = 48.0
CUBASE_MAIN_BUS_ID = "__cubase_stereo_out__"

VALID_CUBASE_GAIN_MODES: tuple[str, ...] = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    GAIN_MODE_NONE,
)

CLIP_GAIN_CUBASE_MODES: frozenset[str] = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})


def normalize_cubase_gain_mode(value: str | None) -> str:
    """Normalize Cubase / Nuendo track gain method or legacy gain-mode string."""
    method = normalize_track_gain_method(value, default=TRACK_GAIN_METHOD_CLIP)
    return GAIN_MODE_TRIM_AND_FADER if method == TRACK_GAIN_METHOD_TRIM else GAIN_MODE_CLIP_AND_FADER


def cubase_config_params() -> list[ParamSpec]:
    """Return Cubase / Nuendo gain-staging, Pre-Gain, routing, and color ParamSpecs."""
    return cubase_core_config_params()


def cubase_strip_silence_config_params() -> list[ParamSpec]:
    """Return Cubase / Nuendo non-destructive Strip Silence ParamSpecs."""
    return build_strip_silence_params("cubase_strip_")


def cubase_host_limits(fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB) -> HostGainLimits:
    """Build Cubase / Nuendo ``HostGainLimits`` with per-template fader ceiling (up to +12.0 dB)."""
    ceiling = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else CUBASE_DEFAULT_FADER_CEILING_DB
    return HostGainLimits(
        fader_min_db=CUBASE_FADER_MIN_DB,
        fader_max_db=max(0.0, min(CUBASE_FADER_MAX_DB, ceiling)),
        clip_gain_min_db=CUBASE_CLIP_GAIN_MIN_DB,
        clip_gain_max_db=CUBASE_CLIP_GAIN_MAX_DB,
        leaf_trim_min_db=CUBASE_PRE_GAIN_MIN_DB,
        leaf_trim_max_db=CUBASE_PRE_GAIN_MAX_DB,
        leaf_shift_floor_db=-136.0,
        parallel_inf_db=-140.0,
    )


def cubase_pre_gain_trim_info(gain_db: float = 0.0) -> TrimPluginInfo:
    """Return the built-in Cubase / Nuendo Channel Strip Pre-Gain descriptor (pre-Slot 1)."""
    return TrimPluginInfo(
        plugin_id="cubase:pre_gain",
        plugin_name="Channel Pre-Gain",
        gain_db=round(float(gain_db), 4),
        min_db=CUBASE_PRE_GAIN_MIN_DB,
        max_db=CUBASE_PRE_GAIN_MAX_DB,
        is_active=True,
        is_bypassed=False,
        is_clean_donor=True,
        precision_decimals=1,
        pre_slot_a=True,
    )


def resolve_cubase_track_staging(
    session: SessionContext,
    track: TrackContext,
    *,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB,
) -> TrackStagingPlan:
    """Resolve transfer media path and Cubase Clip Gain / Pre-Gain / Fader staging plan."""
    eff_mode = resolve_effective_gain_mode(
        normalize_cubase_gain_mode(gain_mode),
        gain_staging_mode=session.effective_gain_staging_mode(),
    )
    limits = cubase_host_limits(fader_ceiling_db)
    plan = resolve_track_staging(session, track, eff_mode, limits=limits)
    if not apply_trim_gain and abs(plan.baked_gain_db) < 1e-9 and abs(plan.trim_gain_db) > 1e-9:
        return TrackStagingPlan(
            filepath=plan.filepath,
            clip_gain_db=0.0,
            trim_gain_db=0.0,
            fader_db=0.0,
            baked_gain_db=plan.baked_gain_db,
            prepared_fader_db=plan.prepared_fader_db,
        )
    if eff_mode in (GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_TRIM_AND_FADER) and abs(plan.baked_gain_db) < 1e-9:
        is_clip = eff_mode == GAIN_MODE_CLIP_AND_FADER
        pre_gain = plan.clip_gain_db if is_clip else plan.trim_gain_db
        lo_pre = limits.clip_gain_min_db if is_clip else limits.leaf_trim_min_db
        hi_pre = limits.clip_gain_max_db if is_clip else limits.leaf_trim_max_db
        target_net = pre_gain + plan.fader_db
        fader = plan.fader_db
        if fader > limits.fader_max_db:
            pre_gain = max(lo_pre, min(hi_pre, target_net - limits.fader_max_db))
            fader = max(limits.fader_min_db, min(limits.fader_max_db, target_net - pre_gain))
        elif fader < limits.fader_min_db:
            pre_gain = max(lo_pre, min(hi_pre, target_net - limits.fader_min_db))
            fader = max(limits.fader_min_db, min(limits.fader_max_db, target_net - pre_gain))
        return TrackStagingPlan(
            filepath=plan.filepath,
            clip_gain_db=(round(pre_gain, 4) + 0.0) if is_clip else 0.0,
            trim_gain_db=(round(pre_gain, 4) + 0.0) if not is_clip else 0.0,
            fader_db=round(fader, 4) + 0.0,
            baked_gain_db=plan.baked_gain_db,
            prepared_fader_db=plan.prepared_fader_db,
        )
    return plan


def resolve_cubase_track_strip(
    session: SessionContext,
    entry_id: str,
    group_name: str,
    *,
    scope: str,
    base_params: StripSilenceParams,
    strip_overrides: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective Strip Silence settings for one Cubase / Nuendo transfer track."""
    raw_groups = session.config.get("gui", {}).get("groups", [])
    group_opt_in = default_group_strip_silence(group_name)
    for grp in raw_groups:
        if isinstance(grp, Mapping) and str(grp.get("name", "")) == group_name:
            if "strip_silence" in grp:
                group_opt_in = bool(grp["strip_silence"])
            break
    override = strip_overrides.get(entry_id) if isinstance(strip_overrides, Mapping) else None
    return resolve_track_strip_decision(
        scope=scope,
        group_opt_in=group_opt_in,
        base_params=base_params,
        override=override if isinstance(override, Mapping) else None,
    )


@dataclass(frozen=True)
class CubaseStageOptions:
    """Bundled Cubase / Nuendo gain-staging, Pre-Gain, routing, and Signal Flow solver options."""

    gain_mode: str = GAIN_MODE_CLIP_AND_FADER
    insert_track_trim: bool = False
    apply_trim_gain: bool = True
    stage_bus_faders: bool = True
    auto_route_folders: bool = True
    remove_empty_folders: bool = True
    apply_track_colors: bool = True
    link_template_vcas: bool = True
    fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB
    bus_fader_overrides: dict[str, float] | None = None
    bus_outlier_overrides: dict[str, bool] | None = None


@dataclass(frozen=True)
class CubaseFolderVcaBinding:
    """Validated mapping from an assignable Cubase folder to an unlinked template leaf VCA."""

    vca_channel_index: int
    vca_name: str
    vca_group: str


@dataclass
class CubaseMixerMap:
    """Mapping between a parsed ``cprlib.CprSession`` and its DAW-agnostic ``MixerSession``."""

    mixer: MixerSession
    channel_index_by_name: dict[str, int] = field(default_factory=dict)
    channel_name_by_index: dict[int, str] = field(default_factory=dict)
    raw_channel_name_by_index: dict[int, str] = field(default_factory=dict)
    bus_id_by_track_name: dict[str, str] = field(default_factory=dict)
    bus_uid_by_track_name: dict[str, int] = field(default_factory=dict)
    folder_id_to_track_name: dict[str, str] = field(default_factory=dict)
    folder_id_to_bus_name: dict[str, str] = field(default_factory=dict)
    pan_law_db: float = CUBASE_DEFAULT_PAN_LAW_DB


def _unique_name(base: str, used_lc: set[str], fallback: str) -> str:
    clean = (base or "").strip() or fallback
    if clean.lower() in ("stereo out", "main", "master"):
        clean = f"{clean} ({fallback})"
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
    return cand


def _build_cubase_parent_vca_map(sess: CprSession) -> dict[int, list[CprChannel]]:
    """Map every channel index to the VCA channels directly controlling it."""
    vca_by_group: dict[str, list[CprChannel]] = {}
    for ch in sess.channels:
        if ch.channel_type == "vca" and ch.vca_controls_group:
            vca_by_group.setdefault(ch.vca_controls_group, []).append(ch)
    ch_by_idx = {ch.index: ch for ch in sess.channels}

    parent_vcas: dict[int, list[CprChannel]] = {}
    for ch in sess.channels:
        if ch.vca_group:
            parent_vcas.setdefault(ch.index, []).extend(vca_by_group.get(ch.vca_group, ()))
    for lg in sess.link_groups:
        lg_vcas = [ch_by_idx[i] for i in lg.vca_channel_indices if i in ch_by_idx]
        if not lg_vcas:
            continue
        for member_idx in lg.member_channel_indices:
            existing = parent_vcas.setdefault(member_idx, [])
            seen_i = {v.index for v in existing}
            for vc in lg_vcas:
                if vc.index not in seen_i and vc.index != member_idx:
                    existing.append(vc)
                    seen_i.add(vc.index)
    return parent_vcas


def _compute_cubase_vca_chain_state(sess: CprSession) -> dict[int, tuple[float, bool]]:
    """Compute cumulative ``(offset_db, muted)`` for every channel controlled by VCA faders."""
    parent_vcas = _build_cubase_parent_vca_map(sess)

    def _walk(start_idx: int) -> tuple[float, bool]:
        total_db = 0.0
        muted = False
        visited: set[int] = {start_idx}
        stack = list(parent_vcas.get(start_idx, ()))
        while stack:
            vca = stack.pop()
            if vca.index in visited:
                continue
            visited.add(vca.index)
            vdb = vca.volume_db
            if vca.muted or vdb is None or not math.isfinite(vdb) or vdb <= CUBASE_FADER_MIN_DB:
                muted = True
            else:
                total_db += float(vdb)
            stack.extend(parent_vcas.get(vca.index, ()))
        return round(total_db, 4), muted

    return {ch.index: _walk(ch.index) for ch in sess.channels}


def cubase_vca_effective_state(
    sess: CprSession,
    vca_ch_index: int,
    *,
    vca_chain_state: Mapping[int, tuple[float, bool]] | None = None,
) -> tuple[float, bool]:
    """Return cumulative ``(offset_db, muted)`` for a leaf track slaved to *vca_ch_index*."""
    vca = next((c for c in sess.channels if c.index == vca_ch_index and c.channel_type == "vca"), None)
    if vca is None:
        return 0.0, False
    chain = _compute_cubase_vca_chain_state(sess) if vca_chain_state is None else vca_chain_state
    parent_db, parent_muted = chain.get(vca_ch_index, (0.0, False))
    vdb = vca.volume_db
    if vca.muted or vdb is None or not math.isfinite(vdb) or vdb <= CUBASE_FADER_MIN_DB or parent_muted:
        return 0.0, True
    return round(float(vdb) + float(parent_db), 4), False


@dataclass(frozen=True)
class _CubaseVcaIndex:
    ch_by_idx: Mapping[int, CprChannel]
    ch_by_uid: Mapping[int, CprChannel]
    ch_by_name: Mapping[str, CprChannel]
    trk_by_idx: Mapping[int, Any]
    vca_by_idx: Mapping[int, CprChannel]
    vca_by_name: Mapping[str, CprChannel]
    vca_name_counts: Mapping[str, int]
    members_by_group: Mapping[str, frozenset[int]]
    parent_vcas: Mapping[int, list[CprChannel]]
    folder_node_by_fid: Mapping[str, CprFolderNode]


def _cubase_folder_nodes_by_fid(sess: CprSession) -> dict[str, CprFolderNode]:
    used_fids: set[str] = set()
    by_fid: dict[str, CprFolderNode] = {}

    def _walk(nodes: Sequence[CprFolderNode]) -> None:
        for nd in nodes:
            if nd.is_system:
                continue
            fid = _next_unique_fid(f"folder:{'/'.join(nd.folder_path)}", used_fids)
            by_fid[fid] = nd
            _walk(nd.children)

    _walk(sess.folders)
    return by_fid


def _build_cubase_vca_index(sess: CprSession) -> _CubaseVcaIndex:
    ch_by_idx = {ch.index: ch for ch in sess.channels}
    ch_by_uid: dict[int, CprChannel] = {}
    ch_by_name: dict[str, CprChannel] = {}
    vca_by_idx: dict[int, CprChannel] = {}
    vca_by_name: dict[str, CprChannel] = {}
    vca_name_counts: dict[str, int] = {}
    members_by_group: dict[str, set[int]] = {}
    for ch in sess.channels:
        for uid in (ch.bus_uid, ch.output_bus_self_uid):
            if uid is not None and uid > 0:
                ch_by_uid.setdefault(uid, ch)
        nm_lc = (ch.name or "").strip().lower()
        if ch.channel_type == "vca":
            vca_by_idx[ch.index] = ch
            if nm_lc:
                vca_by_name.setdefault(nm_lc, ch)
                vca_name_counts[nm_lc] = vca_name_counts.get(nm_lc, 0) + 1
        elif nm_lc:
            ch_by_name.setdefault(nm_lc, ch)
        if ch.vca_group:
            members_by_group.setdefault(ch.vca_group, set()).add(ch.index)
    for lg in sess.link_groups:
        grp_names: set[str] = set()
        for vi in lg.vca_channel_indices:
            vch = vca_by_idx.get(vi)
            if vch is not None and vch.vca_controls_group:
                grp_names.add(vch.vca_controls_group)
        for gn in grp_names:
            bucket = members_by_group.setdefault(gn, set())
            for mi in lg.member_channel_indices:
                if mi not in lg.vca_channel_indices:
                    bucket.add(mi)
    return _CubaseVcaIndex(
        ch_by_idx=ch_by_idx,
        ch_by_uid=ch_by_uid,
        ch_by_name=ch_by_name,
        trk_by_idx={t.index: t for t in sess.tracks},
        vca_by_idx=vca_by_idx,
        vca_by_name=vca_by_name,
        vca_name_counts=vca_name_counts,
        members_by_group={k: frozenset(v) for k, v in members_by_group.items()},
        parent_vcas=_build_cubase_parent_vca_map(sess),
        folder_node_by_fid=_cubase_folder_nodes_by_fid(sess),
    )


def _cubase_vca_ancestors(start_vca_idx: int, parent_vcas: Mapping[int, list[CprChannel]]) -> set[int]:
    ancestors: set[int] = set()
    stack = [start_vca_idx]
    while stack:
        cur = stack.pop()
        if cur in ancestors:
            continue
        ancestors.add(cur)
        for pv in parent_vcas.get(cur, ()):
            stack.append(pv.index)
    return ancestors


def _cubase_next_buses(ch: CprChannel, idx: _CubaseVcaIndex) -> list[CprChannel]:
    out: list[CprChannel] = []
    seen: set[int] = set()

    def _add(hit: CprChannel | None) -> None:
        if hit is not None and hit.index not in seen:
            seen.add(hit.index)
            out.append(hit)

    if ch.output_bus_enabled:
        if ch.output_bus_uid and ch.output_bus_uid in idx.ch_by_uid:
            _add(idx.ch_by_uid[ch.output_bus_uid])
        elif ch.output_bus_name:
            _add(idx.ch_by_name.get(ch.output_bus_name.strip().lower()))
    if ch.direct_routing is not None and not ch.direct_routing.bypassed:
        for slot in sorted(ch.direct_routing.slots, key=lambda s: s.slot_index):
            if slot.slot_index >= 1 and slot.enabled:
                if slot.destination_uid and slot.destination_uid in idx.ch_by_uid:
                    _add(idx.ch_by_uid[slot.destination_uid])
                elif slot.destination_name:
                    _add(idx.ch_by_name.get(slot.destination_name.strip().lower()))
    return out


def _cubase_bus_chain_vca_indices(start_ch_idx: int, idx: _CubaseVcaIndex) -> set[int]:
    vcas: set[int] = set()
    visited: set[int] = set()
    start = idx.ch_by_idx.get(start_ch_idx)
    queue: list[CprChannel] = [start] if start is not None else []
    while queue:
        cur = queue.pop(0)
        if cur.index in visited or cur.channel_type == "output":
            continue
        visited.add(cur.index)
        for pv in idx.parent_vcas.get(cur.index, ()):
            vcas.update(_cubase_vca_ancestors(pv.index, idx.parent_vcas))
        queue.extend(_cubase_next_buses(cur, idx))
    return vcas


def _cubase_candidate_vca(fdict: Mapping[str, Any], idx: _CubaseVcaIndex) -> CprChannel | None:
    fid = str(fdict["id"])
    nd = idx.folder_node_by_fid.get(fid)
    if nd is not None:
        child_vcas = [
            idx.vca_by_idx[idx.trk_by_idx[ti].channel_index]
            for ti in nd.track_indices
            if ti in idx.trk_by_idx
            and idx.trk_by_idx[ti].track_type == "vca"
            and idx.trk_by_idx[ti].channel_index in idx.vca_by_idx
        ]
        if len(child_vcas) == 1:
            return child_vcas[0]
        if len(child_vcas) > 1:
            return None
    fname_lc = str(fdict.get("name") or "").strip().lower()
    if not fname_lc:
        return None
    for pat in (f"{fname_lc}-vca", f"{fname_lc} vca", f"{fname_lc}_vca"):
        if idx.vca_name_counts.get(pat, 0) == 1 and pat in idx.vca_by_name:
            return idx.vca_by_name[pat]
    return None


def discover_cubase_folder_vcas(
    sess: CprSession,
    *,
    auto_route_folders: bool = True,
) -> dict[str, CubaseFolderVcaBinding]:
    """Pair assignable Cubase folders with clean, unlinked template leaf VCA faders."""
    idx = _build_cubase_vca_index(sess)
    if not idx.vca_by_idx:
        return {}
    bindings: dict[str, CubaseFolderVcaBinding] = {}
    claimed: set[int] = set()
    for fdict in collect_cubase_assignable_folders(sess):
        vca = _cubase_candidate_vca(fdict, idx)
        if vca is None or vca.index in claimed:
            continue
        grp = (vca.vca_controls_group or "").strip()
        if not grp:
            log.debug("Skipping Cubase VCA '%s' (no GroupToControl link group configured)", vca.name)
            continue
        nd = idx.folder_node_by_fid.get(str(fdict["id"]))
        folder_audio_ch_indices = {
            idx.trk_by_idx[ti].channel_index
            for ti in (nd.track_indices if nd is not None else ())
            if ti in idx.trk_by_idx
            and idx.trk_by_idx[ti].track_type == "audio"
            and idx.trk_by_idx[ti].channel_index is not None
        }
        members = idx.members_by_group.get(grp, frozenset())
        if any(
            (mi not in idx.ch_by_idx)
            or (idx.ch_by_idx[mi].channel_type != "audio")
            or (mi not in folder_audio_ch_indices)
            for mi in members
        ):
            continue
        bus_ch_idx = fdict.get("bus_channel_index")
        if auto_route_folders and isinstance(bus_ch_idx, int) and not isinstance(bus_ch_idx, bool):
            if _cubase_vca_ancestors(vca.index, idx.parent_vcas) & _cubase_bus_chain_vca_indices(bus_ch_idx, idx):
                continue
        claimed.add(vca.index)
        bindings[str(fdict["id"])] = CubaseFolderVcaBinding(
            vca_channel_index=vca.index,
            vca_name=vca.name or f"VCA {vca.index + 1}",
            vca_group=grp,
        )
    return bindings


def _resolve_folder_direct_group(
    node: CprFolderNode,
    trk_by_idx: Mapping[int, Any],
    ch_by_idx: Mapping[int, CprChannel],
    claimed_indices: set[int],
) -> tuple[CprChannel | None, Any]:
    """Return ``(direct_group_channel, group_track)`` via ``tGgF`` link or unambiguous sole child Group."""
    if node.group_channel_index is not None:
        cand = ch_by_idx.get(node.group_channel_index)
        if cand is not None and cand.channel_type == "group":
            g_trk = trk_by_idx.get(node.group_track_index) if node.group_track_index is not None else None
            return cand, g_trk
    direct_groups = [
        trk_by_idx[i]
        for i in node.track_indices
        if i in trk_by_idx
        and trk_by_idx[i].track_type == "group"
        and trk_by_idx[i].channel_index is not None
        and trk_by_idx[i].channel_index not in claimed_indices
    ]
    if len(direct_groups) == 1:
        g_trk = direct_groups[0]
        cand = ch_by_idx.get(g_trk.channel_index)
        if cand is not None and cand.channel_type == "group":
            return cand, g_trk
    return None, None


def _collect_linked_folder_group_indices(sess: CprSession) -> set[int]:
    ch_by_idx = {ch.index: ch for ch in sess.channels}
    trk_by_idx = {t.index: t for t in sess.tracks}
    claimed: set[int] = set()

    def _collect_explicit(nodes: Sequence[CprFolderNode]) -> None:
        for node in nodes:
            if node.is_system:
                continue
            if node.group_channel_index is not None:
                claimed.add(node.group_channel_index)
            _collect_explicit(node.children)

    def _collect_all(nodes: Sequence[CprFolderNode]) -> None:
        for node in nodes:
            if node.is_system:
                continue
            direct_bus, _g_trk = _resolve_folder_direct_group(node, trk_by_idx, ch_by_idx, claimed)
            if direct_bus is not None:
                claimed.add(direct_bus.index)
            _collect_all(node.children)

    _collect_explicit(sess.folders)
    _collect_all(sess.folders)
    return claimed


def _top_level_folder_dict() -> dict[str, Any]:
    return {
        "id": "top_level",
        "name": "Top Level (No Folder)",
        "folder_type": "basic",
        "index": 0,
        "parent_id": None,
        "folder_path": [],
        "folder_selector": "",
        "bus_channel_index": None,
        "bus_uid": None,
        "bus_name": "",
        "has_direct_bus": False,
        "output_bus_name": "Stereo Out",
        "color": "",
    }


def _resolve_bus_output_name(bus: CprChannel | None, ch_by_uid: Mapping[int, CprChannel]) -> str:
    if bus is None:
        return ""
    if bus.output_bus_name:
        return bus.output_bus_name
    if bus.output_bus_uid and bus.output_bus_uid in ch_by_uid:
        return ch_by_uid[bus.output_bus_uid].name
    return ""


def _next_unique_fid(base_fid: str, used_fids: set[str]) -> str:
    cand = base_fid
    suffix = 2
    while cand in used_fids:
        cand = f"{base_fid}#{suffix}"
        suffix += 1
    used_fids.add(cand)
    return cand


def collect_cubase_assignable_folders(
    sess: CprSession,
    *,
    preserve_bus_ids: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Return assignable Folder Tracks, falling back to standalone Group Channels when folderless or preserved."""
    ch_by_idx = {ch.index: ch for ch in sess.channels}
    ch_by_uid = {ch.bus_uid: ch for ch in sess.channels if ch.bus_uid is not None and ch.bus_uid > 0}
    trk_by_idx = {t.index: t for t in sess.tracks}
    folders: list[dict[str, Any]] = []
    bound_group_indices: set[int] = set()
    used_fids: set[str] = set()
    preserved = frozenset(preserve_bus_ids)

    def _seed_explicit(nodes: Sequence[CprFolderNode]) -> None:
        for node in nodes:
            if not node.is_system:
                if node.group_channel_index is not None:
                    bound_group_indices.add(node.group_channel_index)
                _seed_explicit(node.children)

    def _walk(nodes: Sequence[CprFolderNode], parent_fid: str | None, inherited_bus: CprChannel | None) -> None:
        for node in nodes:
            if node.is_system:
                continue
            selector = "/".join(node.folder_path)
            fid = _next_unique_fid(f"folder:{selector}", used_fids)
            direct_bus, g_trk = _resolve_folder_direct_group(node, trk_by_idx, ch_by_idx, bound_group_indices)
            if direct_bus is not None:
                bound_group_indices.add(direct_bus.index)
            eff_bus = direct_bus if direct_bus is not None else inherited_bus
            folders.append({
                "id": fid, "name": node.name or selector or f"Folder {len(folders) + 1}",
                "folder_type": "routing" if direct_bus is not None else "basic",
                "index": len(folders), "parent_id": parent_fid,
                "folder_path": list(node.folder_path), "folder_selector": selector,
                "bus_channel_index": eff_bus.index if eff_bus is not None else None,
                "bus_uid": eff_bus.bus_uid if eff_bus is not None else None,
                "bus_name": eff_bus.name if eff_bus is not None else "",
                "has_direct_bus": direct_bus is not None,
                "output_bus_name": _resolve_bus_output_name(eff_bus, ch_by_uid),
                "color": (g_trk.color_hex or "") if g_trk is not None else "",
            })
            _walk(node.children, fid, eff_bus)

    _seed_explicit(sess.folders)
    _walk(sess.folders, None, None)

    include_all_buses = not folders
    if include_all_buses or preserved:
        for ch in sess.channels:
            if ch.channel_type != "group" or ch.index in bound_group_indices:
                continue
            base_gid = f"group:{ch.index}"
            if not include_all_buses and base_gid not in preserved:
                continue
            folders.append({
                "id": _next_unique_fid(base_gid, used_fids),
                "name": ch.name or f"Group {ch.index + 1}", "folder_type": "aux",
                "index": len(folders), "parent_id": None, "folder_path": [], "folder_selector": "",
                "bus_channel_index": ch.index, "bus_uid": ch.bus_uid,
                "bus_name": ch.name or f"Group {ch.index + 1}", "has_direct_bus": True,
                "output_bus_name": _resolve_bus_output_name(ch, ch_by_uid), "color": "",
            })
    if not folders:
        folders.append(_top_level_folder_dict())
    return folders


def _resolve_cubase_pan(ch: CprChannel, fmt: str) -> tuple[float | None, float | None, float | None]:
    if fmt == "Mono":
        pv = float(ch.pan) if (ch.pan is not None and math.isfinite(ch.pan)) else 0.0
        return round(max(-100.0, min(100.0, pv * 100.0)), 2), None, None
    if ch.pan is not None and math.isfinite(ch.pan) and abs(ch.pan) > 1e-4:
        bal = round(max(-100.0, min(100.0, float(ch.pan) * 100.0)), 2)
        return None, None, bal
    return None, None, None


def _resolve_cubase_dest_bus_id(
    dest_uid: int | None,
    dest_name: str | None,
    uid_to_bus_id: Mapping[int, str],
    name_to_bus_id: Mapping[str, str],
    output_uids: set[int],
) -> str | None:
    if dest_uid is not None and dest_uid > 0:
        if dest_uid in output_uids:
            return CUBASE_MAIN_BUS_ID
        found = uid_to_bus_id.get(dest_uid)
        if found:
            return found
    if dest_name:
        key = dest_name.strip().lower()
        if key in ("stereo out", "main", "master"):
            return CUBASE_MAIN_BUS_ID
        return name_to_bus_id.get(key)
    return None


def _build_cubase_sends(
    ch: CprChannel,
    uid_to_bus_id: Mapping[int, str],
    name_to_bus_id: Mapping[str, str],
    output_uids: set[int],
) -> tuple[MixerSend, ...]:
    out: list[MixerSend] = []
    for snd in ch.sends:
        d_uid = snd.destination_id if isinstance(snd.destination_id, int) and not isinstance(snd.destination_id, bool) else None
        d_name = snd.destination_name or (snd.destination_id if isinstance(snd.destination_id, str) else None)
        dst = _resolve_cubase_dest_bus_id(d_uid, d_name, uid_to_bus_id, name_to_bus_id, output_uids)
        if not dst:
            continue
        vol = float(snd.level_db) if (snd.level_db is not None and math.isfinite(snd.level_db)) else CUBASE_FADER_MIN_DB
        out.append(MixerSend(
            destination_bus=dst,
            slot=f"Send {snd.slot_index + 1}",
            volume_db=vol,
            is_muted=not bool(snd.enabled),
            is_pre_fader=bool(snd.pre_fader),
        ))
    return tuple(out)


@dataclass(frozen=True)
class _CubaseMixerContext:
    linked_group_indices: frozenset[int]
    uid_to_bus_id: Mapping[int, str]
    name_to_bus_id: Mapping[str, str]
    output_uids: set[int]
    vca_state: Mapping[int, tuple[float, bool]]
    apply_trim_gain: bool


def _resolve_cubase_output_bus(ch: CprChannel, ctx: _CubaseMixerContext) -> str | None:
    """Resolve primary output bus or first enabled Direct Routing slot (Slots 2..8) when primary is off/unassigned."""
    if ch.output_bus_enabled:
        primary = _resolve_cubase_dest_bus_id(
            ch.output_bus_uid, ch.output_bus_name, ctx.uid_to_bus_id, ctx.name_to_bus_id, ctx.output_uids
        )
        if primary is not None:
            return primary
    if ch.direct_routing is not None and not ch.direct_routing.bypassed:
        for slot in sorted(ch.direct_routing.slots, key=lambda s: s.slot_index):
            if slot.slot_index >= 1 and slot.enabled and (slot.destination_uid or slot.destination_name):
                dest = _resolve_cubase_dest_bus_id(
                    slot.destination_uid,
                    slot.destination_name,
                    ctx.uid_to_bus_id,
                    ctx.name_to_bus_id,
                    ctx.output_uids,
                )
                if dest is not None:
                    return dest
    return None


def _cubase_channel_to_mixer_track(
    ch: CprChannel,
    idx: int,
    ctx: _CubaseMixerContext,
    used_lc: set[str],
) -> tuple[MixerTrack, str, str | None]:
    is_group = ch.channel_type == "group"
    is_fx = ch.channel_type == "fx"
    if is_group and ch.index in ctx.linked_group_indices:
        ttype = "RoutingFolder"
    elif is_group or is_fx:
        ttype = "Aux"
    else:
        ttype = "Audio"
    mname = _unique_name(ch.name, used_lc, f"Ch {ch.index + 1}")
    fmt = "Mono" if ch.channel_width == 1 else "Stereo"
    vol_db = float(ch.volume_db) if (ch.volume_db is not None and math.isfinite(ch.volume_db)) else CUBASE_FADER_MIN_DB
    pan_l, pan_r, stereo_bal = _resolve_cubase_pan(ch, fmt)
    vca_off, vca_mut = ctx.vca_state.get(ch.index, (0.0, False))
    in_bus = (
        ctx.uid_to_bus_id.get(ch.bus_uid)
        if (ttype in ("RoutingFolder", "Aux") and ch.bus_uid is not None)
        else None
    )
    out_bus = _resolve_cubase_output_bus(ch, ctx)
    inserts = tuple(
        MixerInsert(
            slot_index=ins.slot_index,
            plugin_name=ins.plugin_name,
            is_active=bool(ins.active),
            is_bypassed=bool(ins.bypassed or ch.inserts_bypassed),
            plugin_identifier=ins.plugin_uid or "vst3",
        )
        for ins in ch.inserts
        if not ins.post_fader
    )
    # Always expose built-in Channel Strip Pre-Gain on stageable buses when apply_trim_gain is enabled
    # so every active Folder Group and Submix/Stem bus is consistently calibrated (even at 0.0 dB default).
    pre_trim: TrimPluginInfo | None = None
    if ctx.apply_trim_gain and ttype in ("RoutingFolder", "Aux"):
        raw_pre = (
            float(ch.pre_gain_db)
            if (ch.pre_gain_db is not None and math.isfinite(ch.pre_gain_db))
            else 0.0
        )
        pre_trim = cubase_pre_gain_trim_info(raw_pre)
    trk = MixerTrack(
        name=mname,
        track_type=ttype,
        format=fmt,
        index=idx,
        input_bus=in_bus,
        input_is_bus=bool(in_bus),
        output_bus=out_bus,
        volume_db=vol_db,
        pan_left=pan_l,
        pan_right=pan_r,
        stereo_balance=stereo_bal,
        is_muted=bool(ch.muted) or vca_mut,
        vca_offset_db=vca_off,
        inserts=inserts,
        sends=_build_cubase_sends(ch, ctx.uid_to_bus_id, ctx.name_to_bus_id, ctx.output_uids),
        slot_a_trim=pre_trim,
    )
    return trk, mname, in_bus


def _index_cubase_buses(sess: CprSession) -> tuple[dict[int, str], dict[str, str], set[int]]:
    uid_to_bus_id: dict[int, str] = {}
    name_to_bus_id: dict[str, str] = {}
    output_uids: set[int] = set()
    for ch in sess.channels:
        if ch.channel_type == "output":
            for uid in (ch.bus_uid, ch.output_bus_self_uid):
                if uid is not None and uid > 0:
                    output_uids.add(uid)
        elif ch.channel_type in ("group", "fx"):
            bid = f"__cubase_bus_{ch.bus_uid if ch.bus_uid is not None else ch.index}"
            if ch.bus_uid is not None and ch.bus_uid > 0:
                uid_to_bus_id[ch.bus_uid] = bid
            if ch.output_bus_self_uid is not None and ch.output_bus_self_uid > 0:
                uid_to_bus_id.setdefault(ch.output_bus_self_uid, bid)
            key = (ch.name or "").strip().lower()
            if key and key not in name_to_bus_id:
                name_to_bus_id[key] = bid
    return uid_to_bus_id, name_to_bus_id, output_uids


def _map_cubase_folders_to_mixer(
    sess: CprSession,
    name_by_index: Mapping[int, str],
) -> tuple[dict[str, str], dict[str, str]]:
    folder_id_to_name: dict[str, str] = {}
    folder_id_to_bus: dict[str, str] = {}
    for fdict in collect_cubase_assignable_folders(sess):
        fid = str(fdict["id"])
        ch_idx = fdict.get("bus_channel_index")
        bname = str(fdict.get("bus_name") or "")
        if isinstance(ch_idx, int) and ch_idx in name_by_index:
            folder_id_to_name[fid] = name_by_index[ch_idx]
        if bname:
            folder_id_to_bus[fid] = bname
    # Preserve lookup for legacy saved .spsession assignments targeting standalone group:* IDs.
    for ch in sess.channels:
        if ch.channel_type != "group":
            continue
        gid = f"group:{ch.index}"
        if ch.index in name_by_index:
            folder_id_to_name.setdefault(gid, name_by_index[ch.index])
        if ch.name:
            folder_id_to_bus.setdefault(gid, ch.name)
    return folder_id_to_name, folder_id_to_bus


def _build_cubase_master_track(sess: CprSession, idx: int) -> tuple[MixerTrack, CprChannel | None]:
    out_chs = [c for c in sess.channels if c.channel_type == "output"]
    master_ch = next((c for c in out_chs if c.name.strip().lower() == "stereo out"), None)
    if master_ch is None and out_chs:
        master_ch = out_chs[0]
    m_name = (master_ch.name.strip() if master_ch and master_ch.name.strip() else "Stereo Out")
    m_vol = (
        float(master_ch.volume_db)
        if (master_ch and master_ch.volume_db is not None and math.isfinite(master_ch.volume_db))
        else 0.0
    )
    m_inserts = tuple(
        MixerInsert(
            slot_index=ins.slot_index,
            plugin_name=ins.plugin_name,
            is_active=bool(ins.active),
            is_bypassed=bool(ins.bypassed or (master_ch.inserts_bypassed if master_ch else False)),
            plugin_identifier=ins.plugin_uid or "vst3",
        )
        for ins in (master_ch.inserts if master_ch else ())
        if not ins.post_fader
    )
    trk = MixerTrack(
        name=m_name,
        track_type="Master",
        format="Stereo",
        index=idx,
        input_bus=None,
        input_is_bus=False,
        output_bus=CUBASE_MAIN_BUS_ID,
        volume_db=m_vol,
        is_muted=bool(master_ch.muted) if master_ch else False,
        inserts=m_inserts,
    )
    return trk, master_ch


def cubase_trim_policy(*, apply_trim_gain: bool = True) -> TrimPolicyConfig | None:
    """Build the shared :class:`TrimPolicyConfig` for Cubase / Nuendo native Channel Pre-Gain."""
    if not apply_trim_gain:
        return None
    donor = cubase_pre_gain_trim_info(0.0)
    return TrimPolicyConfig(
        preferred_plugin_id=donor.plugin_id,
        preferred_plugin_label=donor.plugin_name,
        slot_label="Pre-Gain",
        next_slot_label="Slot 1",
        pre_slot_a=True,
        donor_by_format={"Mono": donor, "Stereo": donor},
    )


def cubase_to_mixer_session(
    sess: CprSession,
    *,
    sample_rate: int | None = None,
    apply_trim_gain: bool = True,
) -> CubaseMixerMap:
    """Convert a parsed ``cprlib.CprSession`` into a DAW-agnostic ``MixerSession``."""
    uid_to_bus_id, name_to_bus_id, output_uids = _index_cubase_buses(sess)
    vca_state = _compute_cubase_vca_chain_state(sess)
    linked_groups = frozenset(_collect_linked_folder_group_indices(sess))
    ctx = _CubaseMixerContext(
        linked_group_indices=linked_groups,
        uid_to_bus_id=uid_to_bus_id,
        name_to_bus_id=name_to_bus_id,
        output_uids=output_uids,
        vca_state=vca_state,
        apply_trim_gain=apply_trim_gain,
    )
    mixer_tracks: list[MixerTrack] = []
    idx_by_name: dict[str, int] = {}
    name_by_idx: dict[int, str] = {}
    raw_by_idx: dict[int, str] = {}
    bus_id_by_name: dict[str, str] = {}
    bus_uid_by_name: dict[str, int] = {}
    used_lc: set[str] = {"stereo out", "main", "master"}

    for ch in sess.channels:
        if ch.channel_type not in ("audio", "group", "fx"):
            continue
        trk, mname, in_bus = _cubase_channel_to_mixer_track(ch, len(mixer_tracks), ctx, used_lc)
        mixer_tracks.append(trk)
        idx_by_name[mname] = ch.index
        name_by_idx[ch.index] = mname
        raw_by_idx[ch.index] = ch.name
        if in_bus:
            bus_id_by_name[mname] = in_bus
        if ch.bus_uid is not None and ch.bus_uid > 0:
            bus_uid_by_name[mname] = ch.bus_uid

    master_trk, master_ch = _build_cubase_master_track(sess, len(mixer_tracks))
    mixer_tracks.append(master_trk)
    if master_ch is not None:
        idx_by_name[master_trk.name] = master_ch.index
        name_by_idx[master_ch.index] = master_trk.name
        raw_by_idx[master_ch.index] = master_ch.name

    folder_id_to_name, folder_id_to_bus = _map_cubase_folders_to_mixer(sess, name_by_idx)
    donor = cubase_pre_gain_trim_info(0.0)
    donor_map = {"Mono": donor, "Stereo": donor} if apply_trim_gain else None
    policy = cubase_trim_policy(apply_trim_gain=apply_trim_gain)
    raw_sr = sample_rate or sess.settings.sample_rate or sess.info.sample_rate or 48000
    eff_sr = int(round(float(raw_sr))) if float(raw_sr) > 0 else 48000
    pan_law = parse_cubase_pan_law_db(sess.settings.pan_law_code, sess.settings.pan_law_label)
    return CubaseMixerMap(
        mixer=MixerSession(
            sample_rate=eff_sr,
            tracks=tuple(mixer_tracks),
            donor_trim_by_format=donor_map,
            trim_policy=policy,
        ),
        channel_index_by_name=idx_by_name,
        channel_name_by_index=name_by_idx,
        raw_channel_name_by_index=raw_by_idx,
        bus_id_by_track_name=bus_id_by_name,
        bus_uid_by_track_name=bus_uid_by_name,
        folder_id_to_track_name=folder_id_to_name,
        folder_id_to_bus_name=folder_id_to_bus,
        pan_law_db=pan_law,
    )


def load_cubase_leaf_audio(filepath: str, plan: TrackStagingPlan) -> LeafAudioInput | None:
    """Load audio samples for offline Cubase / Nuendo Signal Flow simulation."""
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)
    except Exception as exc:
        log.warning("Could not read audio for Cubase signal flow (%s): %s", filepath, exc)
        return None
    return LeafAudioInput(
        samples=np.asarray(data, dtype=np.float32),
        samplerate=int(sr),
        clip_gain_db=plan.clip_gain_db,
        fader_db=plan.fader_db,
        baked_gain_db=plan.baked_gain_db,
        trim_gain_db=plan.trim_gain_db,
    )


def run_cubase_signal_flow(
    mmap: CubaseMixerMap,
    session: SessionContext,
    leaf_entries: Mapping[str, tuple[str, TrackStagingPlan]],
    leaf_gains: Mapping[str, tuple[float, float, float, float]],
    opts: CubaseStageOptions,
    *,
    leaf_tracks: Mapping[str, TrackContext] | None = None,
    strict_slot_a: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``CubaseMixerMap``."""
    limits = cubase_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_cubase_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
    eff_stage = bool(opts.stage_bus_faders and session.gain_staging_enabled)
    uses_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    allow_conv = (
        eff_mode == GAIN_MODE_CLIP_AND_FADER
        or (eff_mode == GAIN_MODE_TRIM_AND_FADER and opts.insert_track_trim and opts.apply_trim_gain)
    )
    attenuate_only = signal_flow_attenuate_only(eff_mode, gain_staging_mode=gs_mode)
    from ..signal_flow import (
        build_session_leaf_metadata,
        extract_session_leaf_metadata,
        extract_session_phase3_specs,
    )

    if leaf_tracks is not None:
        leaf_meta, anchor_leaf = build_session_leaf_metadata(session, leaf_tracks, uses_trim=uses_trim)
    else:
        leaf_meta, anchor_leaf = extract_session_leaf_metadata(session, leaf_gains, uses_trim=uses_trim)
    stem_taps, strict_groups, dry_null_specs = extract_session_phase3_specs(session)
    leaf_sigs = leaf_file_signatures_from_entries(leaf_entries)
    leaf_filepaths = {k: fp for k, (fp, _pl) in leaf_entries.items() if fp} if leaf_sigs is not None else {}
    return build_signal_flow(
        mmap.mixer,
        None,
        dict(session.config),
        host_limits=limits,
        pan_law_db=float(mmap.pan_law_db),
        pan_law_compensated=False,
        stage_bus_faders=eff_stage,
        attenuate_only=attenuate_only,
        strict_slot_a=strict_slot_a,
        allow_leaf_convergence=allow_conv,
        leaf_loader=lambda nm: (
            load_cubase_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
        ),
        leaf_gains=dict(leaf_gains),
        leaf_file_signatures=leaf_sigs,
        leaf_filepaths=leaf_filepaths,
        bus_fader_overrides=opts.bus_fader_overrides,
        bus_outlier_overrides=opts.bus_outlier_overrides,
        leaf_metadata=leaf_meta,
        named_anchor_leaf=anchor_leaf,
        stem_print_taps=stem_taps or None,
        strict_groups=strict_groups or None,
        dry_null_specs=dry_null_specs or None,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
