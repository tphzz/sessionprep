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
from ..signal_flow import resolve_effective_gain_mode, signal_flow_attenuate_only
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
    ProToolsTrackStaging,
    _find_folder_vca,
    log_ptx_audit_caveats,
    plan_empty_folders_and_vcas,
    plan_folder_groups_and_vcas,
    resolve_protools_track_staging,
    resolve_protools_trim_availability,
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


def _trace_output_chain(ptx: PtxSession, start: PtxTrack, max_hops: int = 4) -> str:
    by_input: dict[str, PtxTrack] = {}
    for trk in ptx.tracks:
        if trk.track_type in ("RoutingFolder", "Aux") and trk.input_path:
            by_input.setdefault(trk.input_path.name.lower(), trk)
    chain: list[str] = []
    cur: PtxTrack | None = start
    seen: set[str] = {start.name.lower()}
    for _ in range(max_hops):
        if cur is None or cur.main_output is None:
            break
        nxt = by_input.get(cur.main_output.name.lower())
        if nxt is None or nxt.name.lower() in seen:
            break
        seen.add(nxt.name.lower())
        chain.append(nxt.name)
        cur = nxt
    return ("→ " + " → ".join(chain)) if chain else ""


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


def prune_preview_empty_branches(ptx: PtxSession, *, remove_unused_aux_tracks: bool) -> None:
    """Mirror Create's empty-folder/VCA/orphaned-Aux cleanup on the in-memory preview session."""
    plan = plan_empty_folders_and_vcas(ptx, remove_unused_aux_tracks=remove_unused_aux_tracks)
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
