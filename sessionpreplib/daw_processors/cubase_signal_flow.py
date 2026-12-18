"""Cubase / Nuendo (``.cpr``) signal-flow DAG adapter, config schema, and staging resolver."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    HostGainLimits,
    LeafAudioInput,
    MixerInsert,
    MixerSend,
    MixerSession,
    MixerTrack,
    SignalFlowGraph,
    TrackStagingPlan,
    TrimPluginInfo,
    build_signal_flow,
    resolve_effective_gain_mode,
    resolve_track_staging,
    signal_flow_attenuate_only,
)
from ..strip_silence import (
    STRIP_ALL_SILENT_KEEP_WHOLE,
    STRIP_ALL_SILENT_SKIP_EMPTY,
    STRIP_REF_POST_GAIN,
    STRIP_REF_RAW,
    STRIP_SCOPE_ALL_TRACKS,
    STRIP_SCOPE_GROUP_OPT_IN,
    STRIP_SCOPE_OFF,
    ResolvedTrackStrip,
    StripSilenceParams,
    default_group_strip_silence,
    resolve_track_strip_decision,
)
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
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
)

CLIP_GAIN_CUBASE_MODES: frozenset[str] = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})


def normalize_cubase_gain_mode(value: str | None) -> str:
    """Normalize Cubase / Nuendo gain-staging mode."""
    raw = (value or GAIN_MODE_CLIP_AND_FADER).strip().lower()
    if raw == "event_gain_and_fader":
        return GAIN_MODE_CLIP_AND_FADER
    if raw in ("event_gain_only", "event_gain_unity"):
        return GAIN_MODE_CLIP_UNITY
    return raw if raw in VALID_CUBASE_GAIN_MODES else GAIN_MODE_CLIP_AND_FADER


def effective_cubase_insert_track_trim(gain_mode: str | None, insert_track_trim: bool) -> bool:
    """Return whether Cubase audio tracks should receive Channel Strip Pre-Gain for *gain_mode*."""
    mode = normalize_cubase_gain_mode(gain_mode)
    return bool(insert_track_trim) or mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)


_CUBASE_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="cubase_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in zero-template 'Blank Cubase / Nuendo Project' target that synthesizes "
            "a complete 64-bit .cpr project from scratch with linked Folder + Group Channel pairs "
            "auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="cubase_gain_mode",
        type=str,
        default=GAIN_MODE_CLIP_AND_FADER,
        label="Gain Staging Mode",
        description=(
            "How Peak-Capped RMS gain staging is applied to Cubase / Nuendo audio tracks. "
            "Default uses native Event Volume Clip Gain + Inverse Track Fader "
            "(zero plugins on audio tracks, exact mix balance preservation)."
        ),
        choices=list(VALID_CUBASE_GAIN_MODES),
        choice_labels={
            GAIN_MODE_CLIP_AND_FADER: "Clip Gain + Inverse Fader",
            GAIN_MODE_CLIP_UNITY: "Clip Gain Only (Unity Fader)",
            GAIN_MODE_TRIM_AND_FADER: "Pre-Gain + Inverse Fader",
            GAIN_MODE_TRIM_UNITY: "Pre-Gain Only (Unity Fader)",
            GAIN_MODE_FADER_ONLY: "Fader Only",
            GAIN_MODE_NONE: "None (0 dB)",
        },
    ),
    ParamSpec(
        key="cubase_insert_track_trim",
        type=bool,
        default=False,
        label="Apply Pre-Gain on Audio Tracks",
        description=(
            "Enable built-in Channel Strip Pre-Gain (±48.0 dB, pre-Slot 1, zero insert slots) "
            "on newly created audio tracks. Carries calibrated track gain in Pre-Gain gain modes "
            "(Pre-Gain + Inverse Fader / Pre-Gain Only); in Clip Gain modes, Event Volume Clip Gain "
            "carries track gain and Pre-Gain stays at 0.0 dB."
        ),
    ),
    ParamSpec(
        key="cubase_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Pre-Gain (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into Channel Strip Pre-Gain on active Group "
            "Channels (and audio tracks when enabled). Uncheck to leave Pre-Gain at unity 0.0 dB."
        ),
    ),
    ParamSpec(
        key="cubase_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Group Bus Faders",
        description=(
            "Compute and apply Signal Flow gain staging to active Cubase / Nuendo Group Channels "
            "in the main summing tree using Channel Strip Pre-Gain and inverse bus faders "
            "(FX sends and Direct Routing parallel destinations are excluded from main summing)."
        ),
    ),
    ParamSpec(
        key="cubase_auto_route_folders",
        type=bool,
        default=True,
        label="Auto-route Tracks to Folder Group Bus",
        description=(
            "Automatically route each added audio track's output to its assigned folder's linked "
            "Group Channel (or nearest enclosing linked Group Channel for nested plain folders)."
        ),
    ),
    ParamSpec(
        key="cubase_remove_empty_folders",
        type=bool,
        default=True,
        label="Remove Empty Folders, Unused Buses & VCAs",
        description=(
            "Prune unassigned template Folder Tracks, their linked Group Channels, cascading "
            "downstream Group buses left with zero surviving feeders, and unused VCA faders on "
            "export while preserving FX return folders and active routing."
        ),
    ),
    ParamSpec(
        key="cubase_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Map SessionPrep group colors to the nearest project UColorSet palette slot in Mix "
            "Template mode, or synthesize exact RGB UColorSet entries in Blank Project mode."
        ),
    ),
)

_CUBASE_STRIP_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="cubase_strip_scope",
        type=str,
        default=STRIP_SCOPE_GROUP_OPT_IN,
        label="Strip Silence Scope",
        description=(
            "Choose which Cubase / Nuendo audio tracks receive non-destructive Strip Silence "
            "audio event subclips during project creation."
        ),
        choices=[STRIP_SCOPE_OFF, STRIP_SCOPE_GROUP_OPT_IN, STRIP_SCOPE_ALL_TRACKS],
        choice_labels={
            STRIP_SCOPE_OFF: "Off",
            STRIP_SCOPE_GROUP_OPT_IN: "Opt-in by group (per-track override)",
            STRIP_SCOPE_ALL_TRACKS: "All tracks (per-track override)",
        },
    ),
    ParamSpec(
        key="cubase_strip_threshold_db",
        type=float,
        default=-60.0,
        min=-96.0,
        max=-12.0,
        label="Strip Threshold (dB)",
        description="Signal level below which silence gaps are candidates for stripping.",
    ),
    ParamSpec(
        key="cubase_strip_min_duration_ms",
        type=int,
        default=1500,
        min=100,
        max=10000,
        label="Min Strip Duration (ms)",
        description="Minimum continuous silence duration required before splitting into subclips.",
    ),
    ParamSpec(
        key="cubase_strip_start_pad_ms",
        type=int,
        default=25,
        min=0,
        max=500,
        label="Clip Start Pad (ms)",
        description="Pre-roll padding kept before each detected audio event.",
    ),
    ParamSpec(
        key="cubase_strip_end_pad_ms",
        type=int,
        default=100,
        min=0,
        max=2000,
        label="Clip End Pad (ms)",
        description="Tail padding kept after each detected audio event.",
    ),
    ParamSpec(
        key="cubase_strip_micro_fade_ms",
        type=float,
        default=3.0,
        min=0.0,
        max=50.0,
        label="Boundary Micro-Fade (ms)",
        description="Non-destructive linear Fade In / Fade Out duration (ms) on stripped audio events.",
    ),
    ParamSpec(
        key="cubase_strip_detection_ref",
        type=str,
        default=STRIP_REF_RAW,
        label="Detection Reference",
        description="Measure silence against raw source audio or post-Clip-Gain / post-Pre-Gain level.",
        choices=[STRIP_REF_RAW, STRIP_REF_POST_GAIN],
        choice_labels={
            STRIP_REF_RAW: "Raw source audio (pre-Clip Gain)",
            STRIP_REF_POST_GAIN: "Post-gain audio (after Clip Gain / Pre-Gain)",
        },
    ),
    ParamSpec(
        key="cubase_strip_all_silent_policy",
        type=str,
        default=STRIP_ALL_SILENT_KEEP_WHOLE,
        label="If Entire Track Is Below Threshold",
        description="Safety behavior when no sample on a track exceeds the strip threshold.",
        choices=[STRIP_ALL_SILENT_KEEP_WHOLE, STRIP_ALL_SILENT_SKIP_EMPTY],
        choice_labels={
            STRIP_ALL_SILENT_KEEP_WHOLE: "Keep whole clip untouched + warn",
            STRIP_ALL_SILENT_SKIP_EMPTY: "Create empty track (no audio events)",
        },
    ),
)


def cubase_config_params() -> list[ParamSpec]:
    """Return Cubase / Nuendo gain-staging, Pre-Gain, routing, and color ParamSpecs."""
    return list(_CUBASE_CONFIG_PARAMS)


def cubase_strip_silence_config_params() -> list[ParamSpec]:
    """Return Cubase / Nuendo non-destructive Strip Silence ParamSpecs."""
    return list(_CUBASE_STRIP_PARAMS)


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
    fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB
    bus_fader_overrides: dict[str, float] | None = None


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


def _compute_cubase_vca_chain_state(sess: CprSession) -> dict[int, tuple[float, bool]]:
    """Compute cumulative ``(offset_db, muted)`` for every channel controlled by VCA faders."""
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


def collect_cubase_assignable_folders(sess: CprSession) -> list[dict[str, Any]]:
    """Return Phase 3 assignable Folder Tracks (plain & linked Group) plus standalone Group Channels."""
    ch_by_idx = {ch.index: ch for ch in sess.channels}
    ch_by_uid = {ch.bus_uid: ch for ch in sess.channels if ch.bus_uid is not None and ch.bus_uid > 0}
    trk_by_idx = {t.index: t for t in sess.tracks}
    folders: list[dict[str, Any]] = []
    bound_group_indices: set[int] = set()
    used_fids: set[str] = set()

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

    for ch in sess.channels:
        if ch.channel_type != "group" or ch.index in bound_group_indices:
            continue
        folders.append({
            "id": _next_unique_fid(f"group:{ch.index}", used_fids),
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
    # Only expose Pre-Gain as a stageable Slot A trim when apply_trim_gain is enabled
    # so the shared solver does not stage/overwrite bus Pre-Gain when the user opted out.
    pre_trim: TrimPluginInfo | None = None
    if (
        ctx.apply_trim_gain
        and ttype in ("RoutingFolder", "Aux")
        and ch.pre_gain_db is not None
        and math.isfinite(ch.pre_gain_db)
        and abs(ch.pre_gain_db) >= 0.05
    ):
        pre_trim = cubase_pre_gain_trim_info(ch.pre_gain_db)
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
    raw_sr = sample_rate or sess.settings.sample_rate or sess.info.sample_rate or 48000
    eff_sr = int(round(float(raw_sr))) if float(raw_sr) > 0 else 48000
    pan_law = parse_cubase_pan_law_db(sess.settings.pan_law_code, sess.settings.pan_law_label)
    return CubaseMixerMap(
        mixer=MixerSession(sample_rate=eff_sr, tracks=tuple(mixer_tracks), donor_trim_by_format=donor_map),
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
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``CubaseMixerMap``."""
    limits = cubase_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_cubase_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
    eff_stage = bool(opts.stage_bus_faders and session.gain_staging_enabled)
    allow_conv = eff_stage and (
        eff_mode == GAIN_MODE_CLIP_AND_FADER
        or (
            eff_mode == GAIN_MODE_TRIM_AND_FADER
            and effective_cubase_insert_track_trim(eff_mode, opts.insert_track_trim)
            and opts.apply_trim_gain
        )
    )
    attenuate_only = signal_flow_attenuate_only(eff_mode, gain_staging_mode=gs_mode)
    return build_signal_flow(
        mmap.mixer,
        None,
        dict(session.config),
        host_limits=limits,
        pan_law_db=float(mmap.pan_law_db),
        pan_law_compensated=False,
        stage_bus_faders=eff_stage,
        attenuate_only=attenuate_only,
        strict_slot_a=False,
        allow_leaf_convergence=allow_conv,
        leaf_loader=lambda nm: (
            load_cubase_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
        ),
        leaf_gains=dict(leaf_gains),
        bus_fader_overrides=opts.bus_fader_overrides,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
