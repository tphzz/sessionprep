"""Declarative, backend-agnostic Pro Tools session creation planner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
from typing import Any

from ..models import SessionContext, TrackContext
from ptxlib.lowlevel import closest_pt_color_index
from ..ptx import (
    AaxTrimAvailability,
    PtxSession,
    PtxSessionAudit,
    PtxSignalPathRef,
    PtxTrack,
    SignalFlowGraph,
)
from ..strip_silence import (
    STRIP_SCOPE_GROUP_OPT_IN,
    ResolvedTrackStrip,
    StripSilenceParams,
)
from .protools_ptx import (
    GAIN_MODE_CLIP_AND_FADER,
    EmptyTrackCleanupPlan,
    FolderGroupAction,
    ProToolsTrackStaging,
    has_template_trim_donor,
    plan_empty_folders_and_vcas,
    plan_folder_groups_and_vcas,
    resolve_protools_track_staging,
    resolve_protools_track_strip,
    resolve_protools_trim_availability,
)
from .protools_ptx_media import TargetAudioSpec, resolve_target_audio_spec
from .protools_ptx_preview import (
    apply_virtual_folder_groups,
    find_folder_track,
    load_preview_leaf,
    prune_preview_empty_branches,
    resolve_ancestor_routing_bus,
    unique_virtual_name,
)

_KNOWN_AUDIO_EXTENSIONS = frozenset({
    ".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg", ".w64", ".rf64", ".caf", ".sd2", ".mxf",
})


@dataclass(frozen=True)
class _PlannedTracksBundle:
    planned: list[PlannedAudioTrack]
    leaf_entries: dict[str, tuple[TrackContext, ProToolsTrackStaging]]
    leaf_gains: dict[str, tuple[float, float, float]]
    chosen_tracks: list[TrackContext]
    excluded: dict[str, str]
    warnings: list[str]


@dataclass(frozen=True)
class PlannedAudioTrack:
    """One planned Audio track to create inside a Pro Tools template folder."""

    entry_id: str
    track_name: str
    channels: int  # 1=Mono, 2=Stereo
    track_format: str  # "Mono" | "Stereo"
    parent_folder_name: str
    parent_folder_uuid: str
    output_bus_name: str | None
    output_bus_uuid_hex: str
    source_filepath: str
    staging: ProToolsTrackStaging
    color_index: int = 0xFFFE
    group_label: str = ""
    strip_decision: ResolvedTrackStrip | None = None


@dataclass(frozen=True)
class ProToolsCreationPlan:
    """Complete deterministic plan for creating a Pro Tools session (shared by PTSL and Offline PTX)."""

    ptxt_path: str
    session_name: str
    audio_spec: TargetAudioSpec
    tracks: tuple[PlannedAudioTrack, ...]
    source_audio_paths: tuple[str, ...]
    group_actions: tuple[FolderGroupAction, ...]
    cleanup_plan: EmptyTrackCleanupPlan
    template_audit: PtxSessionAudit
    signal_flow: SignalFlowGraph | None = None
    recommended_faders_db: dict[str, float] = field(default_factory=dict)
    recommended_slot_a_trims_db: dict[str, float] = field(default_factory=dict)
    replace_slot_a_trim_tracks: tuple[str, ...] = ()
    trim_plugin: str = "auto"
    allow_donorless_trim_synthesis: bool = True
    expand_folder_names: tuple[str, ...] = ()
    excluded_tracks: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def _resolve_group_color_index(group_name: str | None, session: SessionContext) -> int:
    if not group_name:
        return 0xFFFE
    gui_cfg = session.config.get("gui")
    if not isinstance(gui_cfg, dict):
        return 0xFFFE
    groups = gui_cfg.get("groups") or ()
    colors = gui_cfg.get("colors") or ()
    color_name = next(
        (g.get("color") for g in groups if isinstance(g, dict) and g.get("name") == group_name),
        None,
    )
    if not color_name:
        return 0xFFFE
    argb = next(
        (c.get("argb") for c in colors if isinstance(c, dict) and c.get("name") == color_name),
        None,
    )
    if not argb:
        return 0xFFFE
    idx = closest_pt_color_index(str(argb))
    return idx if idx is not None else 0xFFFE


def _ordered_entry_pairs(
    assignments: Mapping[str, str],
    track_order: Mapping[str, list[str]] | None,
) -> list[tuple[str, str]]:
    work: list[tuple[str, str]] = []
    seen: set[str] = set()
    for fid, ordered_ids in (track_order or {}).items():
        for eid in ordered_ids:
            if eid in assignments and assignments[eid] == fid and eid not in seen:
                work.append((eid, fid))
                seen.add(eid)
    for eid, fid in sorted(assignments.items()):
        if eid not in seen:
            work.append((eid, fid))
    return work


def _strip_known_audio_ext(name: str) -> str:
    stem, ext = os.path.splitext(name)
    if ext.lower() in _KNOWN_AUDIO_EXTENSIONS and stem.strip():
        return stem.strip()
    return name


@dataclass(frozen=True, slots=True)
class _TrackPlanOptions:
    auto_route: bool
    gain_mode: str
    fader_ceiling_db: float = 12.0
    apply_track_colors: bool = True
    strip_scope: str = STRIP_SCOPE_GROUP_OPT_IN
    strip_params: StripSilenceParams | None = None
    strip_overrides: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class _SignalFlowPlanOptions:
    gain_mode: str
    stage_bus_faders: bool
    pan_law_db: float
    bus_fader_overrides: Mapping[str, float] | None
    preferred_trim_plugin: str
    allow_donorless_synthesis: bool
    aax_availability: AaxTrimAvailability | None
    strict_slot_a: bool
    allow_missing_donor: bool
    progress_cb: Callable[[int, int, str], None] | None
    cancel_cb: Callable[[], bool] | None
    fader_ceiling_db: float = 12.0
    bus_outlier_overrides: Mapping[str, bool] | None = None


@dataclass(slots=True)
class _TrackPlanState:
    ptx: PtxSession
    session: SessionContext
    auto_route: bool
    apply_track_colors: bool
    used_names: set[str]
    warnings: list[str]


def _build_planned_track(
    state: _TrackPlanState,
    entry: Any,
    track: TrackContext,
    folder_trk: PtxTrack,
    staging: ProToolsTrackStaging,
    strip_decision: ResolvedTrackStrip | None = None,
) -> PlannedAudioTrack:
    ptx = state.ptx
    raw_bus = resolve_ancestor_routing_bus(ptx, folder_trk) if state.auto_route else None
    sp = ptx.signal_path_by_name(raw_bus) if raw_bus else None
    target_bus = raw_bus if (raw_bus and sp is not None and sp.uuid_hex) else None
    if state.auto_route and raw_bus and target_bus is None:
        state.warnings.append(
            f"Folder {folder_trk.name!r} input {raw_bus!r} is not an internal Pro Tools bus; {entry.daw_track_name!r} left unrouted."
        )
    elif state.auto_route and not raw_bus:
        state.warnings.append(
            f"Folder {folder_trk.name!r} has no ancestor Routing Folder bus; {entry.daw_track_name!r} left unrouted."
        )
    raw_name = (entry.daw_track_name or "").strip() or (track.filename or "").strip() or "Track"
    base_name = _strip_known_audio_ext(raw_name)
    tname = unique_virtual_name(base_name, state.used_names)
    fmt = "Stereo" if track.channels >= 2 else "Mono"
    main_out = PtxSignalPathRef(target_bus, "bus", sp.uuid_hex) if (target_bus and sp is not None) else None
    group_label = entry.group or track.group or ""
    ptx.tracks.append(
        PtxTrack(
            index=len(ptx.tracks), name=tname, track_type="Audio", format=fmt,
            uuid_hex="", uuid_braced="", parent_folder_name=folder_trk.name,
            parent_folder_uuid=folder_trk.uuid_braced, main_output=main_out, volume_db=staging.fader_db,
        )
    )
    return PlannedAudioTrack(
        entry_id=entry.entry_id, track_name=tname, channels=track.channels, track_format=fmt,
        parent_folder_name=folder_trk.name, parent_folder_uuid=folder_trk.uuid_braced,
        output_bus_name=target_bus, output_bus_uuid_hex=sp.uuid_hex if (target_bus and sp is not None) else "",
        source_filepath=staging.filepath, staging=staging,
        color_index=_resolve_group_color_index(group_label, state.session) if state.apply_track_colors else 0xFFFE,
        group_label=group_label,
        strip_decision=strip_decision,
    )


def _plan_audio_tracks(
    ptx: PtxSession,
    session: SessionContext,
    assignments: Mapping[str, str],
    folders: list[dict[str, Any]],
    track_order: Mapping[str, list[str]] | None,
    options: _TrackPlanOptions,
) -> _PlannedTracksBundle:
    if session.config.get("_use_processed") is True and session.prepare_state != "ready":
        raise ValueError("Prepared audio is out of date. Run Prepare again.")
    manifest_map = {e.entry_id: e for e in session.transfer_manifest}
    out_map = {t.filename: t for t in session.output_tracks}
    folder_lookup = {str(f.get("id", "")): f for f in folders}
    state = _TrackPlanState(
        ptx, session, options.auto_route, options.apply_track_colors,
        {t.name.lower() for t in ptx.tracks}, [],
    )
    base_strip = (options.strip_params or StripSilenceParams()).validated()

    planned: list[PlannedAudioTrack] = []
    leaf_entries: dict[str, tuple[TrackContext, ProToolsTrackStaging]] = {}
    leaf_gains: dict[str, tuple[float, float, float]] = {}
    chosen_tracks: list[TrackContext] = []
    excluded: dict[str, str] = {}

    for eid, fid in _ordered_entry_pairs(assignments, track_order):
        entry = manifest_map.get(eid)
        track = out_map.get(entry.output_filename) if entry else None
        folder_trk = find_folder_track(ptx, fid, folder_lookup)
        if (
            entry is None
            or track is None
            or folder_trk is None
            or folder_trk.track_type not in ("RoutingFolder", "BasicFolder")
        ):
            state.warnings.append(f"Skipped assignment {eid!r}: missing manifest entry, track, or template folder.")
            continue
        if track.channels < 1 or track.channels > 2:
            excluded[track.filename] = f"Unsupported channel count {track.channels}"
            continue
        try:
            staging = resolve_protools_track_staging(
                session, track, gain_mode=options.gain_mode, fader_ceiling_db=options.fader_ceiling_db,
            )
        except (ValueError, OSError) as exc:
            excluded[track.filename] = str(exc)
            continue
        group_label = entry.group or track.group or ""
        strip_dec = resolve_protools_track_strip(
            session, eid, group_label,
            scope=options.strip_scope, base_params=base_strip, strip_overrides=options.strip_overrides,
        )
        item = _build_planned_track(state, entry, track, folder_trk, staging, strip_dec)
        planned.append(item)
        leaf_entries[item.track_name.lower()] = (track, staging)
        leaf_gains[item.track_name] = (staging.clip_gain_db, staging.fader_db, staging.baked_gain_db)
        chosen_tracks.append(track)
    return _PlannedTracksBundle(planned, leaf_entries, leaf_gains, chosen_tracks, excluded, state.warnings)


def _reconcile_planned_leaf_gains(
    planned: list[PlannedAudioTrack],
    graph: SignalFlowGraph | None,
) -> list[PlannedAudioTrack]:
    """Propagate v13-solved leaf clip gain and fader back into PlannedAudioTrack staging."""
    if graph is None or graph.solver_mode != "v13":
        return planned
    nodes_lc = {k.lower(): v for k, v in graph.nodes.items()}
    updated: list[PlannedAudioTrack] = []
    for pt in planned:
        node = nodes_lc.get(pt.track_name.lower())
        if node is None or pt.staging.baked_gain_db != 0.0:
            updated.append(pt)
            continue
        new_cg = round(node.clip_gain_db, 2)
        new_fdr = round(node.recommended_fader_db, 1)
        if abs(new_cg - pt.staging.clip_gain_db) >= 1e-4 or abs(new_fdr - pt.staging.fader_db) >= 1e-4:
            updated.append(replace(pt, staging=replace(pt.staging, clip_gain_db=new_cg, fader_db=new_fdr)))
        else:
            updated.append(pt)
    return updated


def _collect_fader_targets(
    planned: list[PlannedAudioTrack], graph: SignalFlowGraph | None
) -> tuple[dict[str, float], dict[str, float]]:
    faders: dict[str, float] = {}
    for pt in planned:
        if abs(pt.staging.fader_db) >= 0.05:
            faders[pt.track_name] = round(pt.staging.fader_db, 1)
    if graph is None:
        return faders, {}
    is_v13 = graph.solver_mode == "v13"
    nodes_lc = {k.lower(): v for k, v in graph.nodes.items()}
    for pt in planned:
        node = nodes_lc.get(pt.track_name.lower())
        if node is None:
            continue
        rec = round(node.recommended_fader_db, 1)
        cur = round(pt.staging.fader_db, 1)
        eps = 1e-4 if (is_v13 and abs(pt.staging.baked_gain_db) < 1e-9) else 0.05
        if abs(graph.leaf_fader_shift_db) >= eps or abs(rec - cur) >= eps:
            faders[pt.track_name] = rec
    for bus_name, bus_db in graph.recommended_bus_faders().items():
        faders.setdefault(bus_name, bus_db)
    return faders, graph.recommended_slot_a_trims()


def _compute_plan_signal_flow(
    ptx: PtxSession,
    session: SessionContext,
    bundle: _PlannedTracksBundle,
    opts: _SignalFlowPlanOptions,
) -> SignalFlowGraph:
    from .protools_ptx import run_protools_signal_flow

    graph = run_protools_signal_flow(
        ptx, session, bundle.leaf_entries, bundle.leaf_gains,
        stage_bus_faders=opts.stage_bus_faders,
        pan_law_db=opts.pan_law_db,
        fader_ceiling_db=opts.fader_ceiling_db,
        strict_slot_a=opts.strict_slot_a,
        allow_missing_donor=opts.allow_missing_donor,
        leaf_loader=lambda name: load_preview_leaf(name, bundle.leaf_entries, bundle.excluded),
        bus_fader_overrides=opts.bus_fader_overrides,
        bus_outlier_overrides=opts.bus_outlier_overrides,
        preferred_trim_plugin=opts.preferred_trim_plugin,
        allow_donorless_synthesis=opts.allow_donorless_synthesis,
        aax_availability=opts.aax_availability,
        progress_cb=opts.progress_cb,
        cancel_cb=opts.cancel_cb,
    )
    graph.excluded_tracks = dict(bundle.excluded)
    return graph


def _plan_groups_and_cleanup(
    ptx: PtxSession,
    created_names: list[str],
    *,
    auto_group_folders: bool,
    link_template_vcas: bool,
    group_type: str,
    remove_unused_aux_tracks: bool,
) -> tuple[list[FolderGroupAction], EmptyTrackCleanupPlan]:
    group_actions: list[FolderGroupAction] = []
    if auto_group_folders and created_names:
        group_actions = plan_folder_groups_and_vcas(
            ptx, created_names, link_vcas=link_template_vcas, group_type=group_type,
        )
        apply_virtual_folder_groups(
            ptx, created_names, link_template_vcas=link_template_vcas, group_type=group_type,
        )
    if not remove_unused_aux_tracks:
        return group_actions, EmptyTrackCleanupPlan((), (), {}, ())
    cleanup_plan = plan_empty_folders_and_vcas(ptx, remove_unused_aux_tracks=True)
    prune_preview_empty_branches(ptx, remove_unused_aux_tracks=True, plan=cleanup_plan)
    return group_actions, cleanup_plan


def _norm_uuid_key(value: str) -> str:
    return value.strip().strip("{}").replace("-", "").lower()


def _collect_expand_routing_folders(
    ptx: PtxSession,
    cleanup_plan: EmptyTrackCleanupPlan,
) -> tuple[str, ...]:
    """Return surviving RoutingFolder names (plus any enclosing BasicFolder ancestors) to expand."""
    deleted_lc = {t.name.lower() for t in cleanup_plan.empty_folders}
    by_uuid = {
        _norm_uuid_key(t.uuid_hex or t.uuid_braced): t
        for t in ptx.tracks
        if (t.uuid_hex or t.uuid_braced)
    }
    target_ids: set[int] = set()
    for trk in ptx.tracks:
        if trk.track_type != "RoutingFolder" or trk.name.lower() in deleted_lc:
            continue
        cur: PtxTrack | None = trk
        visited: set[int] = set()
        while cur is not None and id(cur) not in visited:
            visited.add(id(cur))
            if cur.track_type in ("RoutingFolder", "BasicFolder") and cur.name.lower() not in deleted_lc:
                target_ids.add(id(cur))
            parent_key = _norm_uuid_key(cur.parent_folder_uuid) if cur.parent_folder_uuid else ""
            cur = by_uuid.get(parent_key) if parent_key else None
    seen_lc: set[str] = set()
    names: list[str] = []
    for trk in ptx.tracks:
        if trk.track_type not in ("RoutingFolder", "BasicFolder") or id(trk) not in target_ids:
            continue
        name_lc = trk.name.lower()
        if name_lc not in seen_lc:
            seen_lc.add(name_lc)
            names.append(trk.name)
    return tuple(names)


def build_protools_creation_plan(
    ptxt_path: str | Path,
    session: SessionContext,
    assignments: Mapping[str, str],
    folders: list[dict[str, Any]],
    *,
    track_order: Mapping[str, list[str]] | None = None,
    auto_route: bool = True,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    trim_plugin: str = "auto",
    auto_group_folders: bool = True,
    link_template_vcas: bool = True,
    group_type: str = "Mix/Edit",
    stage_bus_faders: bool = True,
    pan_law_db: float = -3.0,
    fader_ceiling_db: float = 12.0,
    remove_unused_aux_tracks: bool = True,
    apply_track_colors: bool = True,
    bus_fader_overrides: Mapping[str, float] | None = None,
    bus_outlier_overrides: Mapping[str, bool] | None = None,
    aax_availability: AaxTrimAvailability | None = None,
    strip_scope: str = STRIP_SCOPE_GROUP_OPT_IN,
    strip_params: StripSilenceParams | None = None,
    strip_overrides: Mapping[str, Any] | None = None,
    compute_signal_flow: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> ProToolsCreationPlan:
    """Build a complete deterministic Pro Tools creation plan directly from a ``.ptxt`` template."""
    ptx = PtxSession.from_file(ptxt_path)
    if 0x2519 not in ptx.chunk_map:
        raise ValueError(f"Pro Tools template lacks 0x2519 track metadata: {ptxt_path}")
    audit = ptx.audit()
    resolved_trim, allow_synth, avail, trim_warn = resolve_protools_trim_availability(
        trim_plugin, aax_availability=aax_availability,
    )
    if trim_warn and has_template_trim_donor(ptx, resolved_trim):
        trim_warn = None
    bundle = _plan_audio_tracks(
        ptx, session, assignments, folders, track_order,
        _TrackPlanOptions(
            auto_route, gain_mode, fader_ceiling_db, apply_track_colors,
            strip_scope, strip_params, strip_overrides,
        ),
    )
    warnings = list(bundle.warnings) + ([trim_warn] if trim_warn else [])
    audio_spec = resolve_target_audio_spec(
        bundle.chosen_tracks, template_sample_rate=ptx.info.sample_rate, template_bit_depth=ptx.info.bit_depth,
    )
    group_actions, cleanup_plan = _plan_groups_and_cleanup(
        ptx, [pt.track_name for pt in bundle.planned],
        auto_group_folders=auto_group_folders, link_template_vcas=link_template_vcas,
        group_type=group_type, remove_unused_aux_tracks=remove_unused_aux_tracks,
    )
    sf_opts = _SignalFlowPlanOptions(
        gain_mode=gain_mode, stage_bus_faders=stage_bus_faders, pan_law_db=pan_law_db,
        bus_fader_overrides=bus_fader_overrides, preferred_trim_plugin=resolved_trim,
        allow_donorless_synthesis=allow_synth, aax_availability=avail,
        strict_slot_a=True, allow_missing_donor=False,
        progress_cb=progress_cb, cancel_cb=cancel_cb,
        fader_ceiling_db=fader_ceiling_db,
        bus_outlier_overrides=bus_outlier_overrides,
    )
    graph = _compute_plan_signal_flow(ptx, session, bundle, sf_opts) if (compute_signal_flow and bundle.leaf_entries) else None
    final_planned = _reconcile_planned_leaf_gains(bundle.planned, graph)
    faders, trims = _collect_fader_targets(final_planned, graph)
    return ProToolsCreationPlan(
        ptxt_path=str(ptxt_path), session_name=(session.project_name or "").strip() or "Session",
        audio_spec=audio_spec, tracks=tuple(final_planned),
        source_audio_paths=tuple(dict.fromkeys(pt.source_filepath for pt in bundle.planned)),
        group_actions=tuple(group_actions), cleanup_plan=cleanup_plan, template_audit=audit,
        signal_flow=graph, recommended_faders_db=faders, recommended_slot_a_trims_db=trims,
        replace_slot_a_trim_tracks=(graph.replace_slot_a_trim_tracks() if graph is not None else ()),
        trim_plugin=resolved_trim, allow_donorless_trim_synthesis=allow_synth,
        expand_folder_names=_collect_expand_routing_folders(ptx, cleanup_plan),
        excluded_tracks=bundle.excluded, warnings=tuple(warnings),
    )
