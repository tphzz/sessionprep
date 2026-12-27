"""DAWproject file-based DAW processor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import io
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
from threading import RLock
from functools import wraps
import zipfile
from typing import Any

from ..daw_processor import DawProcessor, StageProgress
from ..file_io import atomic_writer
from ..models import DawCommand, DawCommandResult, DawprojectDawState, ParamSpec, SessionContext, TrackContext
from ..signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    TRACK_GAIN_METHOD_TRIM,
    LeafAudioInput,
    SignalFlowGraph,
    TrackStagingPlan,
    resolve_effective_gain_mode,
)
from ..strip_silence import (
    STRIP_SCOPE_GROUP_OPT_IN,
    StripPeakEnvelope,
    StripSilenceParams,
    StripSilenceResult,
    compute_peak_envelopes_parallel,
    compute_strip_regions_for_file,
    compute_strip_regions_from_envelope,
)
from .dawproject_blank import (
    BLANK_DAWPROJECT_DISPLAY_NAME,
    BLANK_DAWPROJECT_INSTANCE_ID,
    build_blank_dawproject_bytes,
    build_blank_dawproject_folders,
)
from .dawproject_signal_flow import (
    DawprojectTemplateAudit,
    audit_dawproject_template,
    dawproject_config_params,
    dawproject_strip_silence_config_params,
    dawproject_xml_to_mixer_session,
    is_cubase_synthetic_io_folder,
    is_cubase_template_app,
    normalize_dawproject_channel_order_xml,
    normalize_dawproject_trim_plugin,
    patch_dawproject_channel_volumes_xml,
    prune_dawproject_orphans_xml,
    read_dawproject_project_xml,
    resolve_dawproject_track_staging,
    resolve_dawproject_track_strip,
    run_dawproject_signal_flow,
    strip_known_audio_ext as _strip_known_audio_ext,
)
from .dawproject_vst3 import (
    insert_vst3_trim_slot1_xml,
    patch_vst3_trim_slot1_xml,
    replace_vst3_trim_slot1_xml,
    resolve_vst3_trim_donor,
)
from .project_io import DestinationCheckSpec, validate_project_destination


log = logging.getLogger(__name__)


def _sanitize_dp_ceiling(value: Any, *, default: float = 6.0) -> float:
    """Coerce *value* to a finite DAWproject fader ceiling within ``0.0..48.0 dB``."""
    if isinstance(value, bool):
        return default
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(fval):
        return default
    return max(0.0, min(48.0, fval))
_model_registry_lock = RLock()


def _dedup_against_template(base_name: str, template_names_lc: set[str]) -> str:
    """Disambiguate *base_name* only when it collides with a pre-existing template track name."""
    low = base_name.strip().lower()
    if not low or low not in template_names_lc:
        return base_name
    n = 2
    while f"{base_name}_{n}".lower() in template_names_lc:
        n += 1
    resolved = f"{base_name}_{n}"
    template_names_lc.add(resolved.lower())
    return resolved


def _build_metadata_xml(source: zipfile.ZipFile, project_name: str) -> bytes | None:
    """Ensure ``metadata.xml`` carries ``<Title>`` when absent/empty, preserving existing template metadata."""
    from lxml import etree

    title_text = (project_name or "").strip()
    names_lc = {m.replace("\\", "/").lower(): m for m in source.namelist()}
    existing_member = names_lc.get("metadata.xml")
    if existing_member is None:
        meta = etree.Element("MetaData")
        if title_text:
            t_el = etree.SubElement(meta, "Title")
            t_el.text = title_text
        return etree.tostring(meta, xml_declaration=True, encoding="UTF-8")
    if not title_text:
        return None
    try:
        meta = etree.fromstring(source.read(existing_member))
    except Exception:
        return None
    existing_title = meta.find("Title")
    if existing_title is not None and (existing_title.text or "").strip():
        return None
    if existing_title is None:
        existing_title = etree.Element("Title")
        meta.insert(0, existing_title)
    existing_title.text = title_text
    return etree.tostring(meta, xml_declaration=True, encoding="UTF-8")


def _with_model_registry(method):
    """The file-format library shares its object IDs across project instances."""
    @wraps(method)
    def locked(*args, **kwargs):
        with _model_registry_lock:
            return method(*args, **kwargs)
    return locked


def _is_folder_track(track) -> bool:
    """Return True when *track* is a DAWproject folder (``contentType`` includes ``tracks``)."""
    from dawproject import ContentType, Track

    if not isinstance(track, Track):
        return False
    for ct in getattr(track, "content_type", ()):
        if isinstance(ct, ContentType) and ct == ContentType.TRACKS:
            return True
        if not isinstance(ct, ContentType):
            try:
                if ContentType(ct) == ContentType.TRACKS:
                    return True
            except ValueError:
                pass
    return False


def _load_template_project(template: zipfile.ZipFile):
    """Parse ``project.xml`` after reserving all existing numeric ``id<N>`` attributes."""
    from dawproject import Project, Referenceable
    from lxml import etree

    root = etree.fromstring(read_dawproject_project_xml(template))
    Referenceable.reset_id()
    reserved = (n[2:] for n in root.xpath("//@id") if n.startswith("id") and n[2:].isdecimal())
    Referenceable.ID = max(map(int, reserved), default=-1) + 1
    project = Project.from_xml(root)
    return root, project


def _index_structure_elements(root, project) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map deserialized Track and Channel IDs back to their original XML elements."""
    from dawproject import Channel, Track

    folders: dict[str, Any] = {}
    channels: dict[str, Any] = {}

    def walk(elements, tracks):
        for element, track in zip(elements, tracks, strict=True):
            folders[track.id] = element
            if track.channel is not None:
                ch_elem = element.find("Channel")
                if ch_elem is not None:
                    channels[track.channel.id] = ch_elem
            walk(element.findall("Track"), [t for t in track.tracks if isinstance(t, Track)])

    walk(root.findall("Structure/Track"), [t for t in project.structure if isinstance(t, Track)])
    for ch_elem, ch in zip(
        root.findall("Structure/Channel"),
        [c for c in project.structure if isinstance(c, Channel)],
        strict=True,
    ):
        channels[ch.id] = ch_elem
    return folders, channels


def _copy_zip_member(source: zipfile.ZipFile, archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> None:
    """Copy a template archive member using a fresh ``ZipInfo`` (no stale extra/header state)."""
    dt = member.date_time
    if dt[0] < 1980:
        dt = (1980, 1, 1, 0, 0, 0)
    elif dt[0] > 2107:
        dt = (2107, 12, 31, 23, 59, 58)
    info = zipfile.ZipInfo(member.filename, date_time=dt)
    info.compress_type = member.compress_type
    info.external_attr = member.external_attr
    info.comment = member.comment
    info.file_size = member.file_size
    with source.open(member) as old, archive.open(info, "w") as new:
        shutil.copyfileobj(old, new)


def _is_folder_xml_element(elem: Any) -> bool:
    """Return True when an XML ``<Track>`` element is a folder track (``tracks`` contentType)."""
    raw = (elem.get("contentType") or "").replace(" ", ",")
    return any(tok.strip().lower() == "tracks" for tok in raw.split(","))


def _prune_dawproject_orphans(root: Any, *, remove_unused_buses: bool) -> tuple[list[str], list[str], list[str]]:
    """Iteratively prune empty folders, orphaned submix channels, and dead VCA tracks to a fixed point."""
    return prune_dawproject_orphans_xml(root, remove_unused_buses=remove_unused_buses)


def _make_lxml_element(tag: str, attrib: dict[str, str] | None = None) -> Any:
    from lxml import etree

    return etree.Element(tag, attrib or {})


def _next_xml_id_factory(root: Any) -> Any:
    existing = [int(n[2:]) for n in root.xpath("//@id") if n.startswith("id") and n[2:].isdecimal()]
    counter = [max(existing, default=-1) + 1]

    def _alloc() -> str:
        val = f"id{counter[0]}"
        counter[0] += 1
        return val

    return _alloc


def _load_transfer_leaf_audio(track: TrackContext, plan: TrackStagingPlan) -> LeafAudioInput | None:
    import numpy as np
    import soundfile as sf

    same_src = track.audio_data is not None and (
        os.path.normcase(os.path.realpath(plan.filepath))
        == os.path.normcase(os.path.realpath(track.filepath))
    )
    if same_src and track.audio_data is not None:
        return LeafAudioInput(
            np.asarray(track.audio_data, dtype=np.float64),
            track.samplerate,
            clip_gain_db=plan.clip_gain_db,
            fader_db=plan.fader_db,
            baked_gain_db=plan.baked_gain_db,
            trim_gain_db=plan.trim_gain_db,
        )
    try:
        samples, sr = sf.read(plan.filepath, dtype="float64", always_2d=False)
    except Exception as exc:
        log.warning("Could not read audio for DAWproject signal-flow summing (%s): %s", plan.filepath, exc)
        return None
    return LeafAudioInput(
        np.asarray(samples, dtype=np.float64),
        int(sr),
        clip_gain_db=plan.clip_gain_db,
        fader_db=plan.fader_db,
        baked_gain_db=plan.baked_gain_db,
        trim_gain_db=plan.trim_gain_db,
    )


@dataclass(slots=True)
class _DawprojectPatchTelemetry:
    """Granular Slot 1 Trim and fader changes recorded during archive save."""

    leaf_trims: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    bus_trims: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    patched_faders: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _ArchivePatchState:
    next_id: Any
    used_members: set[str]
    state_counter: list[int]
    extra_blobs: dict[str, bytes]
    telemetry: _DawprojectPatchTelemetry | None = None


def _insert_leaf_vst3_trims(
    root: Any,
    leaf_xml_records: list[tuple[str, Any, TrackContext, TrackStagingPlan, str]],
    donors: tuple[Any, ...],
    patch_state: _ArchivePatchState,
    *,
    apply_trim_gain: bool,
    trim_plugin: str = "auto",
) -> dict[str, TrackStagingPlan]:
    """Insert Slot 1 VST3 trims onto leaf audio tracks; fail-closed leaf faders if gain patch fails."""
    pref = normalize_dawproject_trim_plugin(trim_plugin)
    plan_overrides: dict[str, TrackStagingPlan] = {}
    reset_vols: dict[str, float] = {}
    for tname, trk_el, _tc, plan, fmt in leaf_xml_records:
        ch_el = trk_el.find("Channel")
        if ch_el is None:
            continue
        cid = (ch_el.get("id") or "").strip()
        need_gain = apply_trim_gain and abs(plan.trim_gain_db) >= 0.05
        donor = resolve_vst3_trim_donor(
            donors, fmt, require_calibrated=need_gain, preferred_plugin_id=pref,
        )
        gain_applied = False
        if donor is not None:
            meta = insert_vst3_trim_slot1_xml(
                ch_el, donor, make_element=_make_lxml_element, next_xml_id=patch_state.next_id,
                used_members=patch_state.used_members, state_counter=patch_state.state_counter,
                extra_archive_blobs=patch_state.extra_blobs, apply_gain_db=plan.trim_gain_db if need_gain else None,
            )
            gain_applied = bool(meta.get("gain_applied"))
            if patch_state.telemetry is not None:
                patch_state.telemetry.leaf_trims.append((tname, meta))
        if need_gain and not gain_applied and abs(plan.baked_gain_db) < 1e-9:
            log.warning("VST3 Trim gain patch skipped/failed on leaf %r; resetting fader to 0.0 dB.", cid)
            if cid:
                reset_vols[cid] = 0.0
                plan_overrides[cid] = TrackStagingPlan(
                    filepath=plan.filepath, clip_gain_db=0.0, trim_gain_db=0.0,
                    fader_db=0.0, baked_gain_db=0.0, prepared_fader_db=plan.prepared_fader_db,
                )
    if reset_vols:
        patch_dawproject_channel_volumes_xml(
            root, reset_vols, make_element=_make_lxml_element, next_xml_id=patch_state.next_id,
        )
    return plan_overrides


def _patch_graph_bus_trims(
    root: Any,
    graph: SignalFlowGraph,
    mmap: Any,
    read_member: Any,
    patch_state: _ArchivePatchState,
    *,
    trim_plugin: str = "auto",
) -> set[str]:
    """Patch or auto-insert calibrated Slot 1 VST3 trims on staged busses; return failed channel IDs."""
    pref = normalize_dawproject_trim_plugin(trim_plugin)
    rec_trims = graph.recommended_slot_a_trims()
    if not rec_trims:
        return set()
    by_cid = {(ch.get("id") or "").strip(): ch for ch in root.iter("Channel") if (ch.get("id") or "").strip()}
    failed_cids: set[str] = set()
    for bus_name, target_db in rec_trims.items():
        cid = mmap.channel_id_by_node.get(bus_name)
        node = graph.nodes.get(bus_name)
        ch_el = by_cid.get(cid) if cid else None
        if not cid or node is None or ch_el is None:
            if cid:
                failed_cids.add(cid)
            continue
        if node.slot_a_trim_auto_insert or node.slot_a_trim_replace:
            donor = resolve_vst3_trim_donor(
                mmap.donors, node.format, require_calibrated=True, preferred_plugin_id=pref,
            )
            if donor is None:
                log.warning("No calibrated VST3 donor (%s) to insert Slot 1 Trim on bus %r.", pref, bus_name)
                failed_cids.add(cid)
                continue
            fn = replace_vst3_trim_slot1_xml if node.slot_a_trim_replace else insert_vst3_trim_slot1_xml
            meta = fn(
                ch_el, donor, make_element=_make_lxml_element, next_xml_id=patch_state.next_id,
                used_members=patch_state.used_members, state_counter=patch_state.state_counter,
                extra_archive_blobs=patch_state.extra_blobs, apply_gain_db=target_db,
            )
            if not meta.get("gain_applied"):
                failed_cids.add(cid)
            elif patch_state.telemetry is not None:
                patch_state.telemetry.bus_trims.append((bus_name, {
                    **meta,
                    "auto_inserted": node.slot_a_trim_auto_insert,
                    "replaced": node.slot_a_trim_replaced_plugin or "",
                }))
        elif not patch_vst3_trim_slot1_xml(
            ch_el, target_db, read_member, make_element=_make_lxml_element,
            next_xml_id=patch_state.next_id, used_members=patch_state.used_members,
            state_counter=patch_state.state_counter, extra_archive_blobs=patch_state.extra_blobs,
        ):
            log.warning("Could not patch Slot 1 VST3 Trim on bus %r; skipping compensating fader.", bus_name)
            failed_cids.add(cid)
        elif patch_state.telemetry is not None:
            patch_state.telemetry.bus_trims.append((bus_name, {
                "plugin": node.slot_a_trim_plugin or "",
                "target_db": round(float(target_db), 1),
                "gain_applied": True,
                "auto_inserted": False,
            }))
    return failed_cids


def _make_gain_points_element(lin_str: str) -> Any:
    pts = _make_lxml_element("Points", {"unit": "linear"})
    pts.append(_make_lxml_element("Target", {"expression": "gain"}))
    pts.append(_make_lxml_element("RealPoint", {"time": "0.0", "value": lin_str, "interpolation": "linear"}))
    return pts


def _patch_one_inner_clip_gain(inner_clip: Any, lin_str: str) -> None:
    updated_existing = False
    for pts in inner_clip.iter("Points"):
        tgt = pts.find("Target")
        if tgt is not None and (tgt.get("expression") or "").strip() == "gain":
            rps = pts.findall("RealPoint")
            if rps:
                for rp in rps:
                    rp.set("value", lin_str)
            else:
                pts.append(_make_lxml_element("RealPoint", {"time": "0.0", "value": lin_str, "interpolation": "linear"}))
            updated_existing = True
    if updated_existing:
        return
    inner_lanes = inner_clip.find("Lanes")
    if inner_lanes is not None:
        inner_lanes.append(_make_gain_points_element(lin_str))
        return
    audio_el = inner_clip.find("Audio")
    if audio_el is not None:
        idx = list(inner_clip).index(audio_el)
        inner_clip.remove(audio_el)
        wrapped = _make_lxml_element("Lanes")
        wrapped.append(audio_el)
        wrapped.append(_make_gain_points_element(lin_str))
        inner_clip.insert(idx, wrapped)


def _patch_dawproject_leaf_clip_gain_xml(root: Any, track_id: str, clip_gain_db: float) -> None:
    if not track_id:
        return
    lin_str = f"{10.0 ** (clip_gain_db / 20.0):.6f}"
    for lanes in root.iter("Lanes"):
        if (lanes.get("track") or "").strip() != track_id:
            continue
        inner_clips = [
            cl for cl in lanes.iter("Clip")
            if cl.find("Audio") is not None or cl.find("Lanes") is not None
        ]
        if inner_clips:
            for cl in inner_clips:
                _patch_one_inner_clip_gain(cl, lin_str)
        else:
            for pts in lanes.iter("Points"):
                tgt = pts.find("Target")
                if tgt is not None and (tgt.get("expression") or "").strip() == "gain":
                    for rp in pts.findall("RealPoint"):
                        rp.set("value", lin_str)


def _sync_dawproject_v13_command_log(
    results: list[DawCommandResult],
    graph: SignalFlowGraph,
    session: SessionContext | None = None,
) -> None:
    """Update DAWproject command log entries with final v13-solved leaf faders and clip gains."""
    if graph.solver_mode != "v13":
        return
    nodes_lc = {k.lower(): v for k, v in graph.nodes.items()}
    eid_to_node: dict[str, Any] = {}
    if session is not None:
        for entry in getattr(session, "transfer_manifest", ()):
            eid_lc = str(getattr(entry, "entry_id", "") or "").lower()
            if not eid_lc:
                continue
            for cand in (
                str(getattr(entry, "daw_track_name", "") or "").strip(),
                os.path.splitext(str(getattr(entry, "daw_track_name", "") or "").strip())[0],
                str(getattr(entry, "output_filename", "") or "").strip(),
                os.path.splitext(str(getattr(entry, "output_filename", "") or "").strip())[0],
            ):
                if cand and cand.lower() in nodes_lc:
                    eid_to_node[eid_lc] = nodes_lc[cand.lower()]
                    break
    for res in results:
        cmd = res.command
        if not res.success or cmd.command_type not in ("add_track", "set_clip_gain"):
            continue
        t_lc = cmd.target.lower()
        nd = eid_to_node.get(t_lc) or nodes_lc.get(t_lc) or nodes_lc.get(os.path.splitext(t_lc)[0])
        if nd is None:
            continue
        if cmd.command_type == "add_track" and "fader_db" in cmd.params:
            cmd.params["fader_db"] = round(nd.recommended_fader_db, 1)
        elif cmd.command_type == "set_clip_gain" and "clip_gain_db" in cmd.params:
            cmd.params["clip_gain_db"] = round(nd.clip_gain_db, 1)


def _patch_graph_leaf_pre_gains(
    root: Any,
    graph: SignalFlowGraph,
    mmap: Any,
    leaf_xml_records: list[tuple[str, Any, TrackContext, TrackStagingPlan, str]],
    plan_overrides: Mapping[str, TrackStagingPlan],
    read_member: Any,
    patch_state: _ArchivePatchState,
    mode_flags: tuple[bool, bool, bool],
) -> set[str]:
    insert_trim, apply_trim_gain, allow_leaf_convergence = mode_flags
    failed_cids: set[str] = set()
    if graph.solver_mode != "v13" or not allow_leaf_convergence:
        return failed_cids
    eps = 1e-4
    for _tname, trk_el, _tc, plan, _fmt in leaf_xml_records:
        ch_el = trk_el.find("Channel")
        cid = (ch_el.get("id") or "").strip() if ch_el is not None else ""
        nm = mmap.node_by_channel_id.get(cid) if cid else None
        node = graph.nodes.get(nm) if nm else None
        if node is None or ch_el is None:
            continue
        eff_plan = plan_overrides.get(cid, plan)
        if insert_trim and apply_trim_gain and abs(node.leaf_trim_db - eff_plan.trim_gain_db) >= eps:
            if not patch_vst3_trim_slot1_xml(
                ch_el, node.leaf_trim_db, read_member, make_element=_make_lxml_element,
                next_xml_id=patch_state.next_id, used_members=patch_state.used_members,
                state_counter=patch_state.state_counter, extra_archive_blobs=patch_state.extra_blobs,
            ):
                log.warning("Could not patch Slot 1 VST3 Trim on leaf %r; skipping compensating fader.", nm)
                failed_cids.add(cid)
        elif (
            (not insert_trim)
            and abs(eff_plan.baked_gain_db) < 1e-9
            and abs(eff_plan.prepared_fader_db) < 1e-9
            and abs(node.clip_gain_db - eff_plan.clip_gain_db) >= eps
        ):
            _patch_dawproject_leaf_clip_gain_xml(root, (trk_el.get("id") or "").strip(), node.clip_gain_db)
    return failed_cids


def _patch_graph_channel_volumes(
    root: Any,
    graph: SignalFlowGraph,
    mmap: Any,
    leaf_cids: list[str],
    next_id: Any,
    *,
    leaf_entries: Mapping[str, tuple[TrackContext, TrackStagingPlan]] | None = None,
    skip_cids: set[str] | None = None,
    allow_leaf_convergence: bool = True,
    telemetry: _DawprojectPatchTelemetry | None = None,
) -> None:
    blocked = skip_cids or set()
    vols_to_patch: dict[str, float] = {}
    is_v13_active = graph.solver_mode == "v13" and allow_leaf_convergence
    for cid in leaf_cids:
        if cid in blocked:
            continue
        nm = mmap.node_by_channel_id.get(cid)
        if nm and nm in graph.nodes:
            rec_fdr = round(graph.nodes[nm].recommended_fader_db, 1)
            plan_pair = leaf_entries.get(nm.lower()) if leaf_entries else None
            eff_plan = plan_pair[1] if plan_pair is not None else None
            orig_fdr = float(eff_plan.fader_db) if eff_plan is not None else None
            is_baked = eff_plan is not None and (
                abs(eff_plan.baked_gain_db) > 1e-9 or abs(eff_plan.prepared_fader_db) > 1e-9
            )
            eps = 1e-4 if (is_v13_active and not is_baked) else 0.05
            changed = (orig_fdr is None) or (abs(rec_fdr - orig_fdr) >= eps)
            if changed and (
                (is_v13_active and not is_baked)
                or abs(graph.leaf_fader_shift_db) >= 0.05
            ):
                vols_to_patch[cid] = rec_fdr
    for bus_name, bus_db in graph.recommended_bus_faders().items():
        cid = mmap.channel_id_by_node.get(bus_name)
        if cid and cid not in blocked and cid not in vols_to_patch:
            vols_to_patch[cid] = bus_db
    if vols_to_patch:
        patched = patch_dawproject_channel_volumes_xml(
            root, vols_to_patch, make_element=_make_lxml_element, next_xml_id=next_id,
        )
        if telemetry is not None:
            for cid, fader_db in patched.items():
                nm = mmap.node_by_channel_id.get(cid, cid)
                telemetry.patched_faders[nm] = fader_db


def _collect_leaf_signal_flow_inputs(
    leaf_xml_records: list[tuple[str, Any, TrackContext, TrackStagingPlan, str]],
    plan_overrides: dict[str, TrackStagingPlan],
    mmap: Any,
) -> tuple[list[str], dict[str, tuple[TrackContext, TrackStagingPlan]], dict[str, tuple[float, float, float, float]]]:
    leaf_cids: list[str] = []
    leaf_entries: dict[str, tuple[TrackContext, TrackStagingPlan]] = {}
    leaf_gains: dict[str, tuple[float, float, float, float]] = {}
    for _tname, trk_el, tc, plan, _fmt in leaf_xml_records:
        ch_el = trk_el.find("Channel")
        cid = (ch_el.get("id") or "").strip() if ch_el is not None else ""
        eff_plan = plan_overrides.get(cid, plan)
        node_name = mmap.node_by_channel_id.get(cid) if cid else None
        if cid and node_name:
            leaf_cids.append(cid)
            leaf_entries[node_name.lower()] = (tc, eff_plan)
            leaf_gains[node_name] = (eff_plan.clip_gain_db, eff_plan.fader_db, eff_plan.baked_gain_db, eff_plan.trim_gain_db)
    return leaf_cids, leaf_entries, leaf_gains


@dataclass(frozen=True, slots=True)
class _DawprojectStageOptions:
    gain_mode: str = GAIN_MODE_TRIM_AND_FADER
    insert_track_trim: bool = True
    trim_plugin: str = "auto"
    apply_trim_gain: bool = True
    stage_bus_faders: bool = True
    pan_law_db: float = -3.0
    remove_unused_buses: bool = True
    fader_ceiling_db: float = 6.0
    bus_fader_overrides: dict[str, float] | None = None
    bus_outlier_overrides: dict[str, bool] | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> _DawprojectStageOptions:
        opts = raw or {}
        overrides = opts.get("bus_fader_overrides")
        bus_out_ovr = opts.get("bus_outlier_overrides")
        return cls(
            gain_mode=str(opts.get("gain_mode", GAIN_MODE_TRIM_AND_FADER)),
            insert_track_trim=bool(opts.get("insert_track_trim", True)),
            trim_plugin=str(opts.get("trim_plugin", "auto") or "auto"),
            apply_trim_gain=bool(opts.get("apply_trim_gain", True)),
            stage_bus_faders=bool(opts.get("stage_bus_faders", True)),
            pan_law_db=float(opts.get("pan_law_db", -3.0)),
            remove_unused_buses=bool(opts.get("remove_unused_buses", True)),
            fader_ceiling_db=float(opts.get("fader_ceiling_db", 6.0)),
            bus_fader_overrides=overrides if isinstance(overrides, dict) else None,
            bus_outlier_overrides=bus_out_ovr if isinstance(bus_out_ovr, dict) else None,
        )


def _apply_signal_flow_and_trims(
    source: zipfile.ZipFile,
    root: Any,
    session: SessionContext,
    leaf_xml_records: list[tuple[str, Any, TrackContext, TrackStagingPlan, str]],
    opts: _DawprojectStageOptions,
    used_members: set[str],
    extra_blobs: dict[str, bytes],
    *,
    telemetry: _DawprojectPatchTelemetry | None = None,
    progress: StageProgress | None = None,
) -> SignalFlowGraph | None:
    """Insert Slot 1 VST3 trims on leaves/busses, run signal-flow DAG, and patch staged channel volumes."""
    if not leaf_xml_records:
        return None
    pref = normalize_dawproject_trim_plugin(opts.trim_plugin)
    names_lc = {m.replace("\\", "/").lower(): m for m in source.namelist()}

    def _read_member(rel: str) -> bytes | None:
        norm = rel.replace("\\", "/").lower()
        for ek, eb in extra_blobs.items():
            if ek.replace("\\", "/").lower() == norm:
                return eb
        actual = names_lc.get(norm)
        return source.read(actual) if actual else None

    next_id = _next_xml_id_factory(root)
    patch_state = _ArchivePatchState(next_id, used_members, [0], extra_blobs, telemetry)
    mmap = dawproject_xml_to_mixer_session(
        root, _read_member, apply_trim_gain=opts.apply_trim_gain, preferred_trim_plugin=pref,
    )
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(
        opts.gain_mode, gain_staging_mode=gs_mode, default_method=TRACK_GAIN_METHOD_TRIM,
    )
    eff_insert_trim = bool(opts.insert_track_trim) and eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    plan_overrides = (
        _insert_leaf_vst3_trims(
            root, leaf_xml_records, mmap.donors, patch_state, apply_trim_gain=opts.apply_trim_gain, trim_plugin=pref,
        )
        if eff_insert_trim
        else {}
    )
    leaf_cids, leaf_entries, leaf_gains = _collect_leaf_signal_flow_inputs(leaf_xml_records, plan_overrides, mmap)
    sf_cb = progress.sub_callback(0.36, 0.64, prefix="Computing Signal Flow: ") if progress is not None else None
    graph = run_dawproject_signal_flow(
        mmap.mixer, mmap.donors, session, leaf_entries, leaf_gains,
        gain_mode=opts.gain_mode, insert_track_trim=opts.insert_track_trim, trim_plugin=pref,
        apply_trim_gain=opts.apply_trim_gain, stage_bus_faders=opts.stage_bus_faders,
        pan_law_db=opts.pan_law_db, fader_ceiling_db=opts.fader_ceiling_db, strict_slot_a=True,
        leaf_loader=lambda nm: _load_transfer_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None,
        bus_fader_overrides=opts.bus_fader_overrides, bus_outlier_overrides=opts.bus_outlier_overrides,
        progress_cb=sf_cb,
    )
    if progress is not None:
        progress.emit(0.65, "Applying bus trims and faders\u2026")
    allow_leaf_conv = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_CLIP_AND_FADER)
    failed_bus_cids = _patch_graph_bus_trims(root, graph, mmap, _read_member, patch_state, trim_plugin=pref) if opts.apply_trim_gain else set()
    failed_leaf_cids = _patch_graph_leaf_pre_gains(
        root, graph, mmap, leaf_xml_records, plan_overrides, _read_member, patch_state,
        (eff_insert_trim, opts.apply_trim_gain, allow_leaf_conv),
    )
    _patch_graph_channel_volumes(
        root, graph, mmap, leaf_cids, next_id,
        leaf_entries=leaf_entries, skip_cids=(failed_bus_cids | failed_leaf_cids),
        allow_leaf_convergence=allow_leaf_conv, telemetry=telemetry,
    )
    return graph


def _write_dawproject_archive(
    stream: Any,
    source: zipfile.ZipFile,
    root: Any,
    extra_blobs: dict[str, bytes],
    embedded_files: list[tuple[str, str]],
    *,
    metadata_bytes: bytes | None = None,
    progress: StageProgress | None = None,
) -> None:
    from lxml import etree

    extra_lc = {p.replace("\\", "/").lower() for p in extra_blobs}
    with zipfile.ZipFile(stream, "w", allowZip64=True, strict_timestamps=False) as archive:
        archive.comment = source.comment
        archive.writestr(
            "project.xml",
            etree.tostring(root, xml_declaration=True, encoding="UTF-8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        if metadata_bytes is not None:
            archive.writestr("metadata.xml", metadata_bytes, compress_type=zipfile.ZIP_DEFLATED)
        elif "metadata.xml" not in {m.replace("\\", "/").lower() for m in source.namelist()}:
            archive.writestr("metadata.xml", "<MetaData/>", compress_type=zipfile.ZIP_DEFLATED)
        for member in source.infolist():
            norm = member.filename.replace("\\", "/").lower()
            if norm == "project.xml" or norm in extra_lc or (metadata_bytes is not None and norm == "metadata.xml"):
                continue
            _copy_zip_member(source, archive, member)
        for blob_path, blob_bytes in extra_blobs.items():
            archive.writestr(blob_path, blob_bytes, compress_type=zipfile.ZIP_DEFLATED)
        total_emb = max(1, len(embedded_files))
        for idx, (src_filepath, arcname) in enumerate(embedded_files):
            if progress is not None:
                progress.step(0.68, 0.98, idx, total_emb, f"Embedding audio ({idx + 1}/{total_emb}): {Path(src_filepath).name}\u2026")
            archive.write(src_filepath, arcname=arcname, compress_type=zipfile.ZIP_STORED)


@dataclass(frozen=True, slots=True)
class _TemplateSaveSpec:
    output_path: Path
    project: Any
    additions: list[Any]
    embedded_files: list[tuple[str, str]]
    replace_existing: bool
    session: SessionContext | None = None
    stage_options: _DawprojectStageOptions | None = None
    used_members: set[str] | None = None
    telemetry: _DawprojectPatchTelemetry | None = None
    progress: StageProgress | None = None


def _save_template(
    source: zipfile.ZipFile,
    root: Any,
    spec: _TemplateSaveSpec,
) -> tuple[list[str], list[str], list[str], SignalFlowGraph | None]:
    """Append new tracks, prune empty folders/buses, apply VST3 trims/signal flow, and write ZIP."""
    from lxml import etree

    template = Path(source.filename or "")
    opts = spec.stage_options or _DawprojectStageOptions()
    members_seen = spec.used_members if spec.used_members is not None else {m.replace("\\", "/").lower() for m in source.namelist()}
    extra_blobs: dict[str, bytes] = {}
    with atomic_writer(spec.output_path, binary=True, replace_existing=spec.replace_existing) as stream:
        for item in root.iterfind(".//*[@path]"):
            path = item.get("path")
            if (item.get("external") in ("true", "1") and path and "://" not in path
                    and not Path(path).is_absolute() and not PureWindowsPath(path).is_absolute()):
                item.set("path", (template.parent / path).resolve().as_posix())

        folders, channels = _index_structure_elements(root, spec.project)
        arrangement = root.find("Arrangement")
        if arrangement is None:
            arrangement = etree.Element("Arrangement")
            root.insert(root.index(root.find("Structure")) + 1, arrangement)
        lanes = arrangement.find("Lanes")
        if lanes is None:
            lanes = etree.Element("Lanes", timeUnit="seconds")
            arrangement.insert(0, lanes)

        leaf_xml_records: list[tuple[str, Any, TrackContext, TrackStagingPlan, str]] = []
        for folder, track, lane, dest_channel, out_tc, plan in spec.additions:
            element = folders[folder.id]
            if dest_channel is not None and dest_channel.id in channels:
                channels[dest_channel.id].set("id", dest_channel.id)
            trk_el = track.to_xml()
            element.append(trk_el)
            lane_el = lane.to_xml()
            for outer_clip in lane_el.findall("./Clips/Clip"):
                outer_clip.set("enable", "true")
            lanes.append(lane_el)
            fmt = "Stereo" if (out_tc.channels and out_tc.channels >= 2) else "Mono"
            leaf_xml_records.append((track.name or "", trk_el, out_tc, plan, fmt))

        removed_folders, removed_buses, removed_vcas = _prune_dawproject_orphans(
            root, remove_unused_buses=opts.remove_unused_buses,
        )
        graph: SignalFlowGraph | None = None
        if spec.session is not None and leaf_xml_records:
            graph = _apply_signal_flow_and_trims(
                source, root, spec.session, leaf_xml_records, opts, members_seen, extra_blobs,
                telemetry=spec.telemetry, progress=spec.progress,
            )
        normalize_dawproject_channel_order_xml(root)
        project_name = str(getattr(spec.session, "project_name", "") or "") if spec.session is not None else ""
        meta_bytes = _build_metadata_xml(source, project_name)
        _write_dawproject_archive(
            stream, source, root, extra_blobs, spec.embedded_files,
            metadata_bytes=meta_bytes, progress=spec.progress,
        )
    return removed_folders, removed_buses, removed_vcas, graph


def _allocate_archive_audio_path(
    source_path: str,
    used_members: set[str],
    embedded_by_source: dict[str, str],
) -> tuple[str, bool]:
    """Return ``(archive_path, needs_write)`` inside ``audio/`` without collisions."""
    key = os.path.normcase(os.path.realpath(source_path))
    existing = embedded_by_source.get(key)
    if existing is not None:
        return existing, False
    base = (Path(source_path).name or "audio.wav").replace("\\", "_")
    stem, ext = os.path.splitext(base)
    candidate = f"audio/{base}"
    suffix = 2
    while candidate.lower() in used_members:
        candidate = f"audio/{stem}_{suffix}{ext}"
        suffix += 1
    used_members.add(candidate.lower())
    embedded_by_source[key] = candidate
    return candidate, True


def _find_master_channel(root, project) -> Any:
    """Return the template's main output master channel (Cubase standalone or Bitwig Track)."""
    from dawproject import Channel, MixerRole, Track

    _, channel_elements = _index_structure_elements(root, project)
    targeted_ids = set(root.xpath("//Channel/@destination"))
    candidates: list[Any] = []
    for item in getattr(project, "structure", ()):
        if isinstance(item, Channel):
            ch = item
        elif isinstance(item, Track) and not _is_folder_track(item) and item.channel is not None:
            ch = item.channel
        else:
            continue
        role = getattr(ch, "role", None)
        if role != MixerRole.MASTER and str(role) != "master":
            continue
        ch_elem = channel_elements.get(ch.id)
        if getattr(ch, "destination", None) is not None or (ch_elem is not None and ch_elem.get("destination")):
            continue
        candidates.append(ch)
    for ch in candidates:
        if getattr(ch, "id", None) in targeted_ids:
            return ch
    return candidates[0] if candidates else None


def _resolve_channel_destination(folder_track, folder_parent_map: dict[str, Any], master_channel) -> Any:
    """Resolve routing target: folder bus → nearest ancestor routing folder → master bus."""
    current = folder_track
    while current is not None:
        if getattr(current, "channel", None) is not None:
            return current.channel
        current = folder_parent_map.get(current.id)
    return master_channel


def _db_to_linear(db: float) -> float:
    """Convert decibels to linear gain (0 dB → 1.0)."""
    return math.pow(10.0, db / 20.0)


@dataclass(frozen=True, slots=True)
class _NestedClipSpec:
    """Parameters for building a 2-level nested DAWproject audio clip."""

    archive_audio_path: str
    sr: float
    audio_channels: int
    full_duration_sec: float
    clip_time: float
    clip_duration: float
    name: str
    color: str | None = None
    fade_in_sec: float | None = None
    fade_out_sec: float | None = None
    clip_gain_db: float = 0.0


def _build_nested_audio_clip(spec: _NestedClipSpec) -> Any:
    """Build a live-verified 2-level nested ``<Clip><Clips><Clip>`` for Cubase 16 & Bitwig 6."""
    from dawproject import (
        Audio, AutomationTarget, Clip, Clips, ExpressionType,
        FileReference, Interpolation, Lanes, Points, RealPoint, TimeUnit, Unit,
    )

    audio = Audio(
        time_unit=TimeUnit.SECONDS,
        file=FileReference(path=spec.archive_audio_path, external=False),
        sample_rate=int(round(spec.sr)),
        channels=spec.audio_channels,
        duration=spec.full_duration_sec,
    )
    inner_content: Any = audio
    if math.isfinite(spec.clip_gain_db) and abs(spec.clip_gain_db) >= 0.05:
        pts = Points(
            target=AutomationTarget(expression=ExpressionType.GAIN),
            unit=Unit.LINEAR,
            points=[RealPoint(time=0.0, value=_db_to_linear(spec.clip_gain_db), interpolation=Interpolation.LINEAR)],
        )
        inner_content = Lanes(lanes=[audio, pts])
    inner_clip = Clip(
        content=inner_content,
        time=0.0,
        duration=spec.full_duration_sec,
        content_time_unit=TimeUnit.SECONDS,
        play_start=0.0,
        play_stop=spec.full_duration_sec,
    )
    fade_unit = TimeUnit.SECONDS if (spec.fade_in_sec is not None or spec.fade_out_sec is not None) else None
    return Clip(
        content=Clips(clips=[inner_clip]),
        time=spec.clip_time,
        duration=spec.clip_duration,
        play_start=spec.clip_time,
        fade_time_unit=fade_unit,
        fade_in_time=spec.fade_in_sec,
        fade_out_time=spec.fade_out_sec,
        name=spec.name,
        color=spec.color,
    )


def _argb_to_rgb_hex(argb: str) -> str | None:
    """Convert an ARGB hex string (e.g. 'FF3399CC') to '#rrggbb'."""
    argb = argb.lstrip("#")
    if len(argb) == 8:
        return f"#{argb[2:]}"
    if len(argb) == 6:
        return f"#{argb}"
    return None


class DawProjectDawProcessor(DawProcessor):
    """DAW processor that writes .dawproject files.

    DAWproject is an open interchange format for DAW sessions.
    This processor generates .dawproject files from the session state
    rather than communicating with a running DAW instance.

    Each configured template becomes a separate instance with its own
    ``id`` and ``name``, created via :meth:`create_instances`.
    """

    id = "dawproject"
    name = "DAWproject"
    fader_ceiling_db: float = 6.0
    output_kind: str = "file"
    output_file_filter: str = "DAWproject (*.dawproject);;All Files (*)"
    output_dialog_title: str = "Save DAWproject"

    @property
    def is_blank_project(self) -> bool:
        return self._is_blank_project

    @property
    def template_identity(self) -> tuple[str, ...]:
        if self._is_blank_project:
            return ("dawproject", "__blank__")
        return ("dawproject", self._template_name, self._template_path)

    @property
    def template_path(self) -> str:
        return self._template_path

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + dawproject_config_params() + dawproject_strip_silence_config_params()

    def __init__(
        self,
        *,
        instance_index: int | None = None,
        template_name: str = "",
        template_path: str = "",
        template_fader_ceiling_db: float = 6.0,
        is_blank_project: bool = False,
    ):
        self._instance_index = instance_index
        self._is_blank_project = bool(is_blank_project)
        self._template_name = BLANK_DAWPROJECT_DISPLAY_NAME if self._is_blank_project else template_name
        self._template_path = "" if self._is_blank_project else template_path
        self._project_dir: str = ""
        self._strip_scope: str = STRIP_SCOPE_GROUP_OPT_IN
        self._strip_params: StripSilenceParams = StripSilenceParams()
        safe_ceiling = _sanitize_dp_ceiling(template_fader_ceiling_db)
        if self._is_blank_project:
            self.id = BLANK_DAWPROJECT_INSTANCE_ID
            self.name = f"DAWproject \u2013 {BLANK_DAWPROJECT_DISPLAY_NAME}"
            self.fader_ceiling_db = safe_ceiling
        elif instance_index is not None:
            self.id = f"dawproject_{instance_index}"
            self.name = f"DAWproject \u2013 {template_name}"
            self.fader_ceiling_db = safe_ceiling

    # ── Factory ────────────────────────────────────────────────────────

    @classmethod
    def create_instances(
        cls, flat_config: dict[str, Any],
    ) -> list[DawProjectDawProcessor]:
        """Create one processor instance per configured template plus optional Blank DAWproject."""
        templates = flat_config.get("dawproject_templates", [])
        instances: list[DawProjectDawProcessor] = []
        if isinstance(templates, list):
            for idx, tpl in enumerate(templates):
                if not isinstance(tpl, dict):
                    continue
                name = str(tpl.get("name", "") or "").strip()
                path = str(tpl.get("template_path", "") or "").strip()
                ceiling = _sanitize_dp_ceiling(tpl.get("fader_ceiling_db", 6.0))
                if not name or not path:
                    continue
                instances.append(cls(
                    instance_index=idx,
                    template_name=name,
                    template_path=path,
                    template_fader_ceiling_db=ceiling,
                ))
        if flat_config.get("dawproject_enable_blank_project", True):
            instances.append(cls(is_blank_project=True, template_fader_ceiling_db=6.0))
        return instances

    # ── Config ─────────────────────────────────────────────────────────

    def configure(self, config: dict[str, Any]) -> None:
        # For template instances the enabled toggle is governed by the
        # base dawproject_enabled key.
        saved = config.get(f"{self.id}_enabled")
        if saved is None:
            config[f"{self.id}_enabled"] = config.get("dawproject_enabled", True)
        super().configure(config)
        self._strip_scope = str(
            config.get("dawproject_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN
        )
        self._strip_params = StripSilenceParams.from_mapping(config, prefix="dawproject_strip_")
        self._apply_track_colors: bool = bool(config.get("dawproject_apply_track_colors", True))

    # ── Lifecycle ──────────────────────────────────────────────────────

    def check_connectivity(self) -> tuple[bool, str]:
        if self._is_blank_project:
            pdir = self._project_dir.strip()
            if pdir and os.path.exists(pdir) and not os.path.isdir(pdir):
                return False, f"DAWproject 'Project directory' is not a folder: {pdir}"
            return True, "Blank DAWproject ready"
        audit = audit_dawproject_template(self._template_path, insert_track_trim=False, apply_trim_gain=False)
        if not audit.is_valid:
            return False, audit.errors[0] if audit.errors else "Invalid DAWproject template."
        return True, f"Template OK: {os.path.basename(self._template_path)}"

    def audit_template(
        self,
        session: SessionContext | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> DawprojectTemplateAudit:
        """Audit the configured ``.dawproject`` template against optional *session* assignments."""
        cfg = config if config is not None else ((session.config or {}) if session is not None else {})
        rates: list[int] = []
        channels: list[int] = []
        if session is not None:
            dp_state = session.daw_state.get(self.id, {})
            assignments = dp_state.get("assignments") or {}
            out_map = {t.filename: t for t in session.output_tracks}
            for entry in session.transfer_manifest:
                if entry.entry_id in assignments:
                    tc = out_map.get(entry.output_filename)
                    if tc is not None:
                        if tc.samplerate and tc.samplerate > 0:
                            rates.append(int(tc.samplerate))
                        if tc.channels and tc.channels > 0:
                            channels.append(int(tc.channels))
        raw_method = cfg.get("dawproject_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("dawproject_gain_mode")
        eff_gain_mode = resolve_effective_gain_mode(
            raw_method,
            gain_staging_mode=session.effective_gain_staging_mode() if session is not None else None,
            default_method=TRACK_GAIN_METHOD_TRIM,
        )
        eff_insert_trim = eff_gain_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
        return audit_dawproject_template(
            self._template_path,
            trim_plugin=normalize_dawproject_trim_plugin(cfg.get("dawproject_trim_plugin")),
            gain_mode=eff_gain_mode,
            insert_track_trim=eff_insert_trim,
            apply_trim_gain=bool(cfg.get("dawproject_apply_trim_gain", True)),
            track_sample_rates=tuple(rates),
            track_channel_counts=tuple(channels),
            is_blank_project=self._is_blank_project,
        )

    @_with_model_registry
    def fetch(
        self,
        session: SessionContext,
        *,
        ignore_cache: bool = False,
    ) -> SessionContext:
        if self._is_blank_project:
            folders = build_blank_dawproject_folders(session)
        else:
            try:
                import dawproject as _dp  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "dawproject package not installed. "
                    "Install SessionPrep with its gui extra."
                ) from exc

            with zipfile.ZipFile(self._template_path) as template:
                root, project = _load_template_project(template)

            folders = []
            self._walk_structure(
                project.structure,
                folders,
                parent_id=None,
                counter=[0],
                is_cubase_app=is_cubase_template_app(root),
            )

        # Preserve existing assignments, track order, and bus overrides where IDs still match
        dp_state = session.daw_state.get(self.id, {})
        old_assignments: dict[str, str] = dp_state.get("assignments", {})
        valid_ids = {f["id"] for f in folders}
        assignments = {
            fname: fid for fname, fid in old_assignments.items()
            if fid in valid_ids
        }
        old_order: dict[str, list[str]] = dp_state.get("track_order", {})
        track_order = {
            fid: [eid for eid in eids if assignments.get(eid) == fid]
            for fid, eids in old_order.items()
            if fid in valid_ids
        }
        track_order = {fid: eids for fid, eids in track_order.items() if eids}

        new_state: DawprojectDawState = {
            "folders": folders,
            "assignments": assignments,
        }
        if track_order:
            new_state["track_order"] = track_order
        if isinstance(dp_state.get("bus_fader_overrides"), dict) and dp_state["bus_fader_overrides"]:
            new_state["bus_fader_overrides"] = dict(dp_state["bus_fader_overrides"])
        if isinstance(dp_state.get("bus_outlier_overrides"), dict) and dp_state["bus_outlier_overrides"]:
            new_state["bus_outlier_overrides"] = dict(dp_state["bus_outlier_overrides"])
        if isinstance(dp_state.get("strip_overrides"), dict) and dp_state["strip_overrides"]:
            new_state["strip_overrides"] = dict(dp_state["strip_overrides"])
        session.daw_state[self.id] = dict(new_state)
        return session

    def _walk_structure(
        self,
        tracks: list,
        folders: list[dict[str, Any]],
        parent_id: str | None,
        counter: list[int],
        *,
        is_cubase_app: bool = False,
    ) -> None:
        """Recursively collect assignable folder tracks from the project structure."""
        for track in tracks:
            if not _is_folder_track(track):
                continue
            if is_cubase_synthetic_io_folder(
                track.name,
                parent_id=parent_id,
                has_channel=track.channel is not None,
                has_children=bool(track.tracks),
                is_cubase_app=is_cubase_app,
            ):
                continue
            folder_type = "routing" if track.channel else "basic"
            folders.append({
                "id": track.id,
                "name": track.name or "(unnamed)",
                "folder_type": folder_type,
                "index": counter[0],
                "parent_id": parent_id,
            })
            counter[0] += 1
            self._walk_structure(
                track.tracks,
                folders,
                parent_id=track.id,
                counter=counter,
                is_cubase_app=is_cubase_app,
            )

    def _safe_project_stem(self, session: SessionContext) -> str:
        safe_name = (
            session.project_name
            if getattr(session, "project_name", "")
            else (self._template_name or self.name or "dawproject")
        )
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in safe_name).strip() or "dawproject"

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute ``<parent_dir>/<ProjectName>.dawproject``."""
        base = parent_dir.strip()
        filename = f"{self._safe_project_stem(session)}.dawproject"
        return os.path.join(base, filename) if base else filename

    def default_output_path(self, session: SessionContext) -> str:
        """Compute the default ``.dawproject`` output path (pure, Qt-free)."""
        base_dir = self._project_dir.strip()
        if not base_dir:
            source_dir = session.config.get("_source_dir", "")
            output_folder = session.config.get("_output_folder", "sp_02_prepared")
            base_dir = os.path.join(source_dir, output_folder) if source_dir else ""
        return self.output_path_in_dir(base_dir, session)

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        if not (output_path or "").strip():
            return None
        dest = Path(output_path)
        return validate_project_destination(DestinationCheckSpec(
            output_path=dest,
            project_root=dest,
            output_kind="file",
            daw_label="DAWproject",
            template_path=self._template_path,
            is_blank_project=self._is_blank_project,
            replace_existing=replace_existing,
            session=session,
        ))

    @_with_model_registry
    def transfer(
        self,
        session: SessionContext,
        output_path: str,
        progress_cb=None,
        close_when_done: bool = True,
    ) -> list[DawCommandResult]:
        if not session.daw_state.get(self.id, {}).get("assignments"):
            return []
        try:
            import dawproject as _dp  # noqa: F401
        except ImportError:
            return [DawCommandResult(
                command=DawCommand("transfer", "", {}),
                success=False,
                error="dawproject package not installed",
            )]

        replace_existing = not session.config.get("_batch_transfer", False)
        dest_err = self.validate_output_destination(session, output_path, replace_existing=replace_existing)
        if dest_err:
            return [DawCommandResult(
                command=DawCommand("save_project", output_path, {}),
                success=False,
                error=dest_err,
            )]

        try:
            if self._is_blank_project:
                dp_state = session.daw_state.get(self.id, {})
                apply_colors = bool(
                    (session.config or {}).get(
                        "dawproject_apply_track_colors", getattr(self, "_apply_track_colors", True)
                    )
                )
                raw_blank = build_blank_dawproject_bytes(
                    session,
                    list(dp_state.get("folders") or ()),
                    project_name=session.project_name,
                    apply_track_colors=apply_colors,
                )
                template = zipfile.ZipFile(io.BytesIO(raw_blank))
            else:
                template = zipfile.ZipFile(self._template_path)
        except (OSError, zipfile.BadZipFile) as exc:
            return [DawCommandResult(DawCommand("load_template", "", {}), False, str(exc))]
        with template:
            try:
                root, project = _load_template_project(template)
            except Exception as exc:
                return [DawCommandResult(DawCommand("load_template", "", {}), False, f"Failed to load template: {exc}")]
            return self._add_tracks(session, output_path, progress_cb, template, root, project)

    @staticmethod
    def _ordered_assignments(assignments: dict[str, str], track_order: dict[str, list[str]]) -> list[tuple[str, str]]:
        work: list[tuple[str, str]] = []
        seen: set[str] = set()
        for fid, ordered_names in track_order.items():
            for eid in ordered_names:
                if eid not in seen and assignments.get(eid) == fid:
                    work.append((eid, fid))
                    seen.add(eid)
        for eid, fid in sorted(assignments.items()):
            if eid not in seen:
                work.append((eid, fid))
        return work

    def _effective_strip_settings(
        self, session: SessionContext,
    ) -> tuple[str, StripSilenceParams, dict[str, Any] | None]:
        cfg = session.config or {}
        scope = str(cfg.get("dawproject_strip_scope", self._strip_scope) or STRIP_SCOPE_GROUP_OPT_IN)
        merged_strip = {f"dawproject_strip_{k}": v for k, v in self._strip_params.to_dict().items()}
        for key, val in cfg.items():
            if isinstance(key, str) and key.startswith("dawproject_strip_"):
                merged_strip[key] = val
        params = StripSilenceParams.from_mapping(merged_strip, prefix="dawproject_strip_")
        dp_state = session.daw_state.get(self.id, {})
        raw_ov = dp_state.get("strip_overrides")
        return scope, params, raw_ov if isinstance(raw_ov, dict) else None

    @staticmethod
    def _build_track_clips(
        track_name: str,
        track_color: str | None,
        out_tc: TrackContext,
        audio_channels: int,
        archive_audio_path: str | None,
        strip_res: StripSilenceResult | None,
        *,
        clip_gain_db: float = 0.0,
    ) -> list[Any]:
        if archive_audio_path is None:
            return []
        sr = float(out_tc.samplerate) if out_tc.samplerate and out_tc.samplerate > 0 else 48000.0
        full_dur = float(out_tc.duration_sec) if out_tc.duration_sec > 0 else (
            float(out_tc.total_samples) / sr if out_tc.total_samples > 0 else 0.0
        )
        if strip_res is not None:
            if not strip_res.regions:
                return []
            whole = (
                len(strip_res.regions) == 1
                and strip_res.regions[0].start_sample == 0
                and strip_res.regions[0].end_sample == strip_res.total_samples
            )
            if not whole:
                clips: list[Any] = []
                multi = len(strip_res.regions) > 1
                for idx, reg in enumerate(strip_res.regions, 1):
                    t_start = reg.start_sample / sr
                    dur = reg.length_samples / sr
                    fade_in = (reg.fade_in_samples / sr) if reg.fade_in_samples > 0 else None
                    fade_out = (reg.fade_out_samples / sr) if reg.fade_out_samples > 0 else None
                    clips.append(_build_nested_audio_clip(_NestedClipSpec(
                        archive_audio_path=archive_audio_path,
                        sr=sr,
                        audio_channels=audio_channels,
                        full_duration_sec=full_dur,
                        clip_time=t_start,
                        clip_duration=dur,
                        name=f"{track_name}-{idx:02d}" if multi else track_name,
                        color=track_color,
                        fade_in_sec=fade_in,
                        fade_out_sec=fade_out,
                        clip_gain_db=clip_gain_db,
                    )))
                return clips

        return [_build_nested_audio_clip(_NestedClipSpec(
            archive_audio_path=archive_audio_path,
            sr=sr,
            audio_channels=audio_channels,
            full_duration_sec=full_dur,
            clip_time=0.0,
            clip_duration=full_dur,
            name=track_name,
            color=track_color,
            clip_gain_db=clip_gain_db,
        ))]

    def _build_track_addition(
        self,
        session: SessionContext,
        folder_track: Any,
        dest_channel: Any,
        entry: Any,
        out_tc: TrackContext,
        plan: TrackStagingPlan,
        archive_audio_path: str | None,
        *,
        strip_res: StripSilenceResult | None = None,
        template_track_names_lc: set[str] | None = None,
    ):
        from dawproject import (
            BoolParameter, Channel, Clips, ContentType,
            Lanes, MixerRole, RealParameter, TimeUnit, Track, Unit,
        )

        raw_name = (entry.daw_track_name or "").strip() or (out_tc.filename or "").strip() or "Track"
        base_name = _strip_known_audio_ext(raw_name)
        track_name = (
            _dedup_against_template(base_name, template_track_names_lc)
            if template_track_names_lc is not None
            else base_name
        )
        track_color = self._resolve_track_color(entry.group, session)
        volume = _db_to_linear(plan.fader_db)
        audio_channels = out_tc.channels if (out_tc.channels and out_tc.channels > 0) else 2
        if audio_channels > 2:
            log.warning(
                "DAWproject track %r has %d channels (>2); embedding exact audioChannels while "
                "signal-flow summing approximates as Stereo.",
                track_name,
                audio_channels,
            )
        channel = Channel(
            role=MixerRole.REGULAR,
            audio_channels=audio_channels,
            name=track_name,
            color=track_color,
            destination=dest_channel,
            mute=BoolParameter(value=False, name="Mute"),
            pan=RealParameter(value=0.5, unit=Unit.NORMALIZED, min_value=0.0, max_value=1.0, name="Pan"),
            volume=RealParameter(
                value=volume, unit=Unit.LINEAR, min_value=0.0, max_value=max(2.0, volume), name="Volume",
            ),
        )
        new_track = Track(
            name=track_name,
            color=track_color,
            content_type={ContentType.AUDIO},
            loaded=True,
            channel=channel,
        )
        clips = self._build_track_clips(
            track_name, track_color, out_tc, audio_channels, archive_audio_path, strip_res,
            clip_gain_db=plan.clip_gain_db,
        )
        track_lane = Lanes(track=new_track, time_unit=TimeUnit.SECONDS, lanes=[Clips(clips=clips)])
        return track_name, (folder_track, new_track, track_lane, dest_channel, out_tc, plan)

    def _stage_options_from_session(self, session: SessionContext) -> dict[str, Any]:
        cfg = session.config or {}
        dp_state = session.daw_state.get(self.id, {})
        overrides = dp_state.get("bus_fader_overrides")
        bus_out_ovr = dp_state.get("bus_outlier_overrides")
        raw_method = cfg.get("dawproject_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("dawproject_gain_mode")
        eff_mode = resolve_effective_gain_mode(
            raw_method,
            gain_staging_mode=session.effective_gain_staging_mode(),
            default_method=TRACK_GAIN_METHOD_TRIM,
        )
        return {
            "gain_mode": eff_mode,
            "insert_track_trim": eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY),
            "trim_plugin": normalize_dawproject_trim_plugin(cfg.get("dawproject_trim_plugin")),
            "apply_trim_gain": bool(cfg.get("dawproject_apply_trim_gain", True)),
            "stage_bus_faders": bool(cfg.get("dawproject_stage_bus_faders", True)),
            "pan_law_db": float(cfg.get("dawproject_pan_law_db", -3.0)),
            "remove_unused_buses": bool(cfg.get("dawproject_remove_unused_buses", True)),
            "fader_ceiling_db": float(self.fader_ceiling_db),
            "bus_fader_overrides": overrides if isinstance(overrides, dict) else None,
            "bus_outlier_overrides": bus_out_ovr if isinstance(bus_out_ovr, dict) else None,
        }

    def _save_dawproject_output(
        self,
        session: SessionContext,
        template: zipfile.ZipFile,
        root: Any,
        save_spec: _TemplateSaveSpec,
        results: list[DawCommandResult],
    ) -> None:
        output_path = str(save_spec.output_path)
        try:
            path = save_spec.output_path
            if template.filename is not None and path.resolve() == Path(template.filename).resolve():
                raise ValueError("Choose a different output path to preserve the DAWproject template.")
            path.parent.mkdir(parents=True, exist_ok=True)
            telemetry = save_spec.telemetry or _DawprojectPatchTelemetry()
            eff_spec = save_spec if save_spec.telemetry is not None else replace(save_spec, telemetry=telemetry)
            removed_folders, removed_buses, removed_vcas, graph = _save_template(template, root, eff_spec)
            if save_spec.progress is not None:
                save_spec.progress.emit(1.0, f"Saved {path.name}")
            if graph is not None:
                sf_dict = graph.to_dict()
                from .export_readback import attach_export_readback_to_signal_flow

                eff_ins = bool(
                    save_spec.stage_options is not None
                    and save_spec.stage_options.insert_track_trim
                    and save_spec.stage_options.apply_trim_gain
                )
                attach_export_readback_to_signal_flow(
                    "dawproject", str(path), sf_dict, leaf_uses_trim=eff_ins,
                )
                session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict
                _sync_dawproject_v13_command_log(results, graph, session)
            for tname, info in telemetry.leaf_trims:
                results.append(DawCommandResult(DawCommand("set_slot_a_trim", tname, {
                    "plugin": info.get("plugin"), "trim_db": info.get("target_db", 0.0),
                    "gain_applied": bool(info.get("gain_applied")), "scope": "track",
                }), True))
            for bname, info in telemetry.bus_trims:
                results.append(DawCommandResult(DawCommand("set_slot_a_trim", bname, {
                    "plugin": info.get("plugin"), "trim_db": info.get("target_db", 0.0),
                    "gain_applied": bool(info.get("gain_applied")),
                    "auto_inserted": bool(info.get("auto_inserted", False)), "scope": "bus",
                }), True))
            for node_name, fader_db in telemetry.patched_faders.items():
                results.append(DawCommandResult(DawCommand("set_fader", node_name, {"fader_db": fader_db}), True))
            for fname in removed_folders:
                results.append(DawCommandResult(DawCommand("remove_empty_folder", fname, {}), True))
            for bname in removed_buses:
                results.append(DawCommandResult(DawCommand("remove_unused_bus", bname, {}), True))
            for vname in removed_vcas:
                results.append(DawCommandResult(DawCommand("remove_unused_vca", vname, {}), True))
            results.append(DawCommandResult(DawCommand("save_project", output_path, {}), True))
            log.info("DAWproject saved to %s", output_path)
        except Exception as exc:
            for result in results:
                if result.success:
                    result.success = False
                    result.error = "Track could not be published because the project save failed."
            results.append(DawCommandResult(DawCommand("save_project", output_path, {}), False, f"Failed to save: {exc}"))

    @staticmethod
    def _resolve_leaf_trim_capability(
        template: zipfile.ZipFile,
        root: Any,
        opts: dict[str, Any],
    ) -> dict[str, tuple[float, float]]:
        """Verify upfront per-format (Mono/Stereo) calibrated leaf Trim gain bounds."""
        if not (opts["apply_trim_gain"] and opts["insert_track_trim"]):
            return {}
        names_lc = {m.replace("\\", "/").lower(): m for m in template.namelist()}

        def _read_member(rel: str) -> bytes | None:
            actual = names_lc.get(rel.replace("\\", "/").lower())
            return template.read(actual) if actual else None

        pref = normalize_dawproject_trim_plugin(opts.get("trim_plugin"))
        mmap = dawproject_xml_to_mixer_session(
            root, _read_member, apply_trim_gain=True, preferred_trim_plugin=pref,
        )
        bounds: dict[str, tuple[float, float]] = {}
        for fmt in ("Mono", "Stereo"):
            donor = resolve_vst3_trim_donor(
                mmap.donors, fmt, require_calibrated=True, preferred_plugin_id=pref,
            )
            if donor is not None:
                bounds[fmt] = (donor.trim_info.min_db, donor.trim_info.max_db)
        return bounds

    def _resolve_track_strip_result(
        self,
        session: SessionContext,
        entry: Any,
        out_tc: TrackContext,
        plan: TrackStagingPlan,
        envelopes: Mapping[str, StripPeakEnvelope],
    ) -> StripSilenceResult | None:
        scope, base_params, strip_overrides = self._effective_strip_settings(session)
        group_label = entry.group or out_tc.group or ""
        dec = resolve_dawproject_track_strip(
            session, entry.entry_id, group_label,
            scope=scope, base_params=base_params, strip_overrides=strip_overrides,
        )
        if not dec.enabled:
            return None
        pre_gain_db = plan.trim_gain_db + plan.clip_gain_db
        env = envelopes.get(plan.filepath)
        if env is not None:
            res = compute_strip_regions_from_envelope(env, dec.params, gain_db=pre_gain_db)
        else:
            res = compute_strip_regions_for_file(plan.filepath, dec.params, gain_db=pre_gain_db)
        if res.all_below_threshold and res.kept_whole_fallback:
            log.warning(
                "DAWproject Strip Silence: '%s' is entirely below threshold; keeping whole clip untouched.",
                entry.daw_track_name,
            )
        return res

    def _precompute_strip_envelopes(
        self,
        session: SessionContext,
        prepared_work: list[tuple[str, str, Any, dict[str, Any], Any, TrackContext, TrackStagingPlan]],
    ) -> dict[str, StripPeakEnvelope]:
        scope, base_params, strip_overrides = self._effective_strip_settings(session)
        paths: list[str] = []
        for eid, _fid, _ft, _fd, entry, out_tc, plan in prepared_work:
            group_label = entry.group or out_tc.group or ""
            dec = resolve_dawproject_track_strip(
                session, eid, group_label,
                scope=scope, base_params=base_params, strip_overrides=strip_overrides,
            )
            if dec.enabled and plan.filepath and os.path.isfile(plan.filepath):
                paths.append(plan.filepath)
        return compute_peak_envelopes_parallel(paths, ignore_errors=True) if paths else {}

    def _prepare_transfer_work(
        self,
        session: SessionContext,
        work: list[tuple[str, str]],
        folder_track_map: dict[str, Any],
        folder_dict_map: dict[str, Any],
        opts: dict[str, Any],
        leaf_trim_bounds: Mapping[str, tuple[float, float]],
        results: list[DawCommandResult],
    ) -> list[tuple[str, str, Any, dict[str, Any], Any, TrackContext, TrackStagingPlan]]:
        manifest_map = {e.entry_id: e for e in session.transfer_manifest}
        out_track_map = {t.filename: t for t in session.output_tracks}
        prepared: list[tuple[str, str, Any, dict[str, Any], Any, TrackContext, TrackStagingPlan]] = []
        for eid, fid in work:
            folder_track, folder_dict, entry = folder_track_map.get(fid), folder_dict_map.get(fid), manifest_map.get(eid)
            out_tc = out_track_map.get(entry.output_filename) if entry else None
            if not folder_track or not folder_dict or not entry or not out_tc:
                results.append(DawCommandResult(
                    DawCommand("add_track", eid, {"folder_id": fid}), False,
                    f"Folder, manifest entry, or output track not found: {fid} / {eid}",
                ))
                continue
            fmt = "Stereo" if (out_tc.channels and out_tc.channels >= 2) else "Mono"
            bounds = leaf_trim_bounds.get(fmt)
            try:
                plan = resolve_dawproject_track_staging(
                    session, out_tc,
                    gain_mode=opts["gain_mode"],
                    apply_trim_gain=bounds is not None,
                    fader_ceiling_db=opts["fader_ceiling_db"],
                    leaf_trim_min_db=bounds[0] if bounds is not None else None,
                    leaf_trim_max_db=bounds[1] if bounds is not None else None,
                )
            except ValueError as exc:
                results.append(DawCommandResult(DawCommand("add_track", eid, {"folder_id": fid}), False, str(exc)))
                continue
            prepared.append((eid, fid, folder_track, folder_dict, entry, out_tc, plan))
        return prepared

    @staticmethod
    def _record_track_transfer_results(
        results: list[DawCommandResult],
        eid: str,
        track_name: str,
        folder_name: str,
        plan: TrackStagingPlan,
        strip_res: StripSilenceResult | None,
    ) -> None:
        results.append(DawCommandResult(
            DawCommand("add_track", eid, {"folder": folder_name, "fader_db": plan.fader_db}), True,
        ))
        has_clips = strip_res is None or bool(strip_res.regions)
        if has_clips and abs(plan.clip_gain_db) >= 0.05:
            results.append(DawCommandResult(
                DawCommand("set_clip_gain", track_name, {"clip_gain_db": round(plan.clip_gain_db, 1)}), True,
            ))
        if strip_res is not None:
            results.append(DawCommandResult(
                DawCommand("strip_silence", track_name, {
                    "clips": len(strip_res.regions),
                    "stripped_pct": round(strip_res.stripped_ratio * 100.0, 1),
                    "all_below_threshold": strip_res.all_below_threshold,
                    "kept_whole_fallback": strip_res.kept_whole_fallback,
                }),
                True,
            ))

    def _add_tracks(self, session, output_path, progress_cb, template, root, project):
        dp_state = session.daw_state.get(self.id, {})
        opts = self._stage_options_from_session(session)
        leaf_trim_bounds = self._resolve_leaf_trim_capability(template, root, opts)
        folder_track_map: dict[str, Any] = {}
        folder_parent_map: dict[str, Any] = {}
        self._build_folder_map(project.structure, folder_track_map, folder_parent_map)
        master_channel = _find_master_channel(root, project)
        folder_dict_map = {f["id"]: f for f in dp_state.get("folders", [])}
        used_members = {m.replace("\\", "/").lower() for m in template.namelist()}
        template_track_names_lc = {
            str(t.get("name") or "").strip().lower()
            for t in root.findall(".//Structure//Track")
            if not _is_folder_xml_element(t) and (t.get("name") or "").strip()
        }
        embedded_by_source: dict[str, str] = {}
        embedded_files: list[tuple[str, str]] = []

        work = self._ordered_assignments(dp_state.get("assignments", {}), dp_state.get("track_order", {}))
        total = max(1, len(work))
        progress = StageProgress(progress_cb)
        progress.emit(0.02, "Preparing DAWproject tracks\u2026")

        results: list[DawCommandResult] = []
        prepared_work = self._prepare_transfer_work(
            session, work, folder_track_map, folder_dict_map, opts, leaf_trim_bounds, results,
        )
        progress.emit(0.08, "Computing Strip Silence envelopes\u2026")
        envelopes = self._precompute_strip_envelopes(session, prepared_work)
        additions = []
        for step, (eid, _fid, folder_track, folder_dict, entry, out_tc, plan) in enumerate(prepared_work):
            try:
                strip_res = self._resolve_track_strip_result(session, entry, out_tc, plan, envelopes)
            except (OSError, RuntimeError, ValueError) as exc:
                log.warning("DAWproject Strip Silence failed for '%s': %s", eid, exc)
                results.append(DawCommandResult(
                    DawCommand("add_track", eid, {"folder": folder_dict.get("name", "")}),
                    False,
                    f"Strip Silence failed: {exc}",
                ))
                continue
            arcname: str | None = None
            if strip_res is None or strip_res.regions:
                arcname, needs_write = _allocate_archive_audio_path(plan.filepath, used_members, embedded_by_source)
                if needs_write:
                    embedded_files.append((plan.filepath, arcname))
            dest_channel = _resolve_channel_destination(folder_track, folder_parent_map, master_channel)
            log.debug("%s: file=%s -> %s, trim=%+.2f dB, fader=%+.2f dB", eid, plan.filepath, arcname, plan.trim_gain_db, plan.fader_db)
            track_name, addition = self._build_track_addition(
                session, folder_track, dest_channel, entry, out_tc, plan, arcname,
                strip_res=strip_res, template_track_names_lc=template_track_names_lc,
            )
            additions.append(addition)
            self._record_track_transfer_results(
                results, eid, track_name, str(folder_dict.get("name", "")), plan, strip_res,
            )
            progress.step(0.12, 0.35, step + 1, total, f"Added {track_name} ({step + 1}/{total})")

        if not (results and not any(result.success for result in results)):
            save_spec = _TemplateSaveSpec(
                output_path=Path(output_path),
                project=project,
                additions=additions,
                embedded_files=embedded_files,
                replace_existing=not session.config.get("_batch_transfer", False),
                session=session,
                stage_options=_DawprojectStageOptions.from_mapping(opts),
                used_members=used_members,
                telemetry=_DawprojectPatchTelemetry(),
                progress=progress,
            )
            self._save_dawproject_output(session, template, root, save_spec, results)
        session.daw_command_log.extend(results)
        return results

    def _build_folder_map(
        self,
        tracks: list,
        folder_map: dict[str, Any],
        parent_map: dict[str, Any] | None = None,
        parent: Any = None,
    ) -> None:
        """Recursively build folder ID → Track and folder ID → parent Track mappings."""
        for track in tracks:
            if _is_folder_track(track):
                folder_map[track.id] = track
                if parent_map is not None and parent is not None:
                    parent_map[track.id] = parent
                self._build_folder_map(track.tracks, folder_map, parent_map, parent=track)

    def _resolve_track_color(
        self, group_name: str | None, session: SessionContext,
    ) -> str | None:
        """Return ``#rrggbb`` for the track's group color, or ``None``."""
        if not bool(
            (session.config or {}).get(
                "dawproject_apply_track_colors", getattr(self, "_apply_track_colors", True)
            )
        ):
            return None
        if not group_name:
            return None
        groups = session.config.get("gui", {}).get("groups", [])
        color_name: str | None = None
        for g in groups:
            if g.get("name") == group_name:
                color_name = g.get("color")
                break
        if not color_name:
            return None
        colors = session.config.get("gui", {}).get("colors", [])
        for c in colors:
            if c.get("name") == color_name:
                argb = c.get("argb")
                if argb:
                    return _argb_to_rgb_hex(argb)
        return None

    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        return []

    def execute_commands(
        self, session: SessionContext, commands: list[DawCommand],
    ) -> list[DawCommandResult]:
        return []
