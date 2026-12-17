"""REAPER ``.rpp`` signal-flow DAG adapter, config schema, and offline preview."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import logging
import math
import os
from typing import Any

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
from .reaper_rpp import (
    ReaperPanLaw,
    RppChunk,
    RppTrackNode,
    extract_folder_tree,
    parse_auxrecv_audio_line,
    project_pan_law,
    project_samplerate,
    reaper_amp_to_db,
    track_mainsend,
    track_name,
    track_pan_law,
    track_volpan,
)
from .reaper_trim import (
    JSFX_VOLUME_MAX_DB,
    JSFX_VOLUME_MIN_DB,
    REAPER_TRIM_PLUGIN_LABELS,
    ReaperVst3Donor,
    VALID_REAPER_TRIM_PLUGINS,
    collect_reaper_vst3_donors,
    inspect_reaper_slot1_trim,
    parse_fxchain_entries,
    resolve_reaper_trim_donor,
)

log = logging.getLogger(__name__)

VALID_REAPER_GAIN_MODES = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
)

ITEM_GAIN_REAPER_MODES = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})

REAPER_MASTER_BUS_ID = "__reaper_master__"


def normalize_reaper_gain_mode(value: str | None) -> str:
    """Normalize REAPER gain-staging mode (accepting ``item_gain_*`` aliases)."""
    raw = (value or GAIN_MODE_CLIP_AND_FADER).strip().lower()
    if raw == "item_gain_and_fader":
        return GAIN_MODE_CLIP_AND_FADER
    if raw in ("item_gain_only", "item_gain_unity"):
        return GAIN_MODE_CLIP_UNITY
    return raw if raw in VALID_REAPER_GAIN_MODES else GAIN_MODE_CLIP_AND_FADER


_REAPER_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="reaper_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Project Choice",
        description=(
            "Expose a built-in 'Blank REAPER Project' target that requires no .rpp template "
            "and automatically creates top-level REAPER Folder Tracks from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="reaper_gain_mode",
        type=str,
        default=GAIN_MODE_CLIP_AND_FADER,
        label="Gain Staging Mode",
        description=(
            "How Peak-Capped RMS gain staging is applied to REAPER audio tracks. "
            "Default uses native Item Gain (VOLPAN) + Inverse Track Fader (zero third-party plugins)."
        ),
        choices=list(VALID_REAPER_GAIN_MODES),
        choice_labels={
            GAIN_MODE_CLIP_AND_FADER: "Item Gain + Inverse Fader",
            GAIN_MODE_CLIP_UNITY: "Item Gain Only (Unity Fader)",
            GAIN_MODE_TRIM_AND_FADER: "Slot 1 Trim + Inverse Fader",
            GAIN_MODE_TRIM_UNITY: "Slot 1 Trim Only (Unity Fader)",
            GAIN_MODE_FADER_ONLY: "Fader Only",
            GAIN_MODE_NONE: "None (0 dB)",
        },
    ),
    ParamSpec(
        key="reaper_insert_track_trim",
        type=bool,
        default=False,
        label="Insert Trim on Audio Tracks (Slot 1)",
        description=(
            "Insert a Slot 1 Trim plugin on newly created REAPER audio tracks. "
            "Leave unchecked for native Item Gain mode; enable for Slot 1 Trim workflows."
        ),
    ),
    ParamSpec(
        key="reaper_trim_plugin",
        type=str,
        default="jsfx_volume",
        label="Trim Plugin (Slot 1 / Bus)",
        description=(
            "Plugin used for Slot 1 Bus Trim (and optional Track Slot 1 Trim). "
            "Built-in JSFX utility/volume works in every REAPER installation with zero third-party plugins."
        ),
        choices=list(VALID_REAPER_TRIM_PLUGINS),
        choice_labels=dict(REAPER_TRIM_PLUGIN_LABELS),
    ),
    ParamSpec(
        key="reaper_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Inserted Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS trim gain into Slot 1 Bus Trim (and Track Trim "
            "when Slot 1 Trim mode is active). Uncheck to insert Trim plugins at unity 0.0 dB."
        ),
    ),
    ParamSpec(
        key="reaper_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Folder & Submix Bus Faders",
        description=(
            "Compute and apply Signal Flow gain staging to active REAPER folder and submix buses "
            "using Slot 1 Trim and inverse bus faders."
        ),
    ),
    ParamSpec(
        key="reaper_pan_law_db",
        type=float,
        default=0.0,
        min=-6.0,
        max=0.0,
        label="Signal-Flow Pan Law (dB)",
        description=(
            "Fallback stereo pan law for REAPER Signal Flow calculations when the .rpp template "
            "does not specify PANLAW. Declared project PANLAW (including gain-compensated boost "
            "pans) and per-track VOLPAN overrides are honored automatically."
        ),
    ),
    ParamSpec(
        key="reaper_remove_empty_folders",
        type=bool,
        default=True,
        label="Remove Empty Folders & Orphaned Buses",
        description=(
            "Automatically prune unassigned template folder tracks and orphaned submix buses "
            "while keeping ISBUS nesting balanced and AUXRECV send indices remapped."
        ),
    ),
    ParamSpec(
        key="reaper_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Write SessionPrep group colors onto newly created REAPER audio tracks and "
            "Blank Project folder tracks via PEAKCOL."
        ),
    ),
)

_REAPER_STRIP_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="reaper_strip_scope",
        type=str,
        default=STRIP_SCOPE_GROUP_OPT_IN,
        label="Strip Silence Scope",
        description=(
            "Choose which tracks receive non-destructive Strip Silence (<ITEM> subclips) "
            "during REAPER project creation."
        ),
        choices=[STRIP_SCOPE_OFF, STRIP_SCOPE_GROUP_OPT_IN, STRIP_SCOPE_ALL_TRACKS],
        choice_labels={
            STRIP_SCOPE_OFF: "Off",
            STRIP_SCOPE_GROUP_OPT_IN: "Opt-in by group (per-track override)",
            STRIP_SCOPE_ALL_TRACKS: "All tracks (per-track override)",
        },
    ),
    ParamSpec(
        key="reaper_strip_threshold_db",
        type=float,
        default=-60.0,
        min=-96.0,
        max=-12.0,
        label="Strip Threshold (dB)",
        description="Signal level below which silence gaps are candidates for stripping.",
    ),
    ParamSpec(
        key="reaper_strip_min_duration_ms",
        type=int,
        default=1500,
        min=100,
        max=10000,
        label="Min Strip Duration (ms)",
        description="Minimum continuous silence duration required before splitting into subclips.",
    ),
    ParamSpec(
        key="reaper_strip_start_pad_ms",
        type=int,
        default=25,
        min=0,
        max=500,
        label="Clip Start Pad (ms)",
        description="Pre-roll padding kept before each detected audio event.",
    ),
    ParamSpec(
        key="reaper_strip_end_pad_ms",
        type=int,
        default=100,
        min=0,
        max=2000,
        label="Clip End Pad (ms)",
        description="Tail padding kept after each detected audio event.",
    ),
    ParamSpec(
        key="reaper_strip_micro_fade_ms",
        type=float,
        default=3.0,
        min=0.0,
        max=50.0,
        label="Boundary Micro-Fade (ms)",
        description="Non-destructive FADEIN/FADEOUT duration written onto each stripped item boundary.",
    ),
    ParamSpec(
        key="reaper_strip_detection_ref",
        type=str,
        default=STRIP_REF_RAW,
        label="Detection Reference",
        description="Measure silence against raw source audio or post-Item-Gain / post-Trim level.",
        choices=[STRIP_REF_RAW, STRIP_REF_POST_GAIN],
        choice_labels={
            STRIP_REF_RAW: "Raw source audio (pre-Item Gain)",
            STRIP_REF_POST_GAIN: "Post-gain audio (after Item Gain / Slot 1 Trim)",
        },
    ),
    ParamSpec(
        key="reaper_strip_all_silent_policy",
        type=str,
        default=STRIP_ALL_SILENT_KEEP_WHOLE,
        label="If Entire Track Is Below Threshold",
        description="Safety behavior when no sample on a track exceeds the strip threshold.",
        choices=[STRIP_ALL_SILENT_KEEP_WHOLE, STRIP_ALL_SILENT_SKIP_EMPTY],
        choice_labels={
            STRIP_ALL_SILENT_KEEP_WHOLE: "Keep whole clip untouched + warn",
            STRIP_ALL_SILENT_SKIP_EMPTY: "Create empty track (no items)",
        },
    ),
)


def reaper_config_params() -> list[ParamSpec]:
    """Return REAPER gain-staging, JSFX/VST3 Trim, and folder/bus cleanup ParamSpecs."""
    return list(_REAPER_CONFIG_PARAMS)


def reaper_strip_silence_config_params() -> list[ParamSpec]:
    """Return REAPER non-destructive Strip Silence ParamSpecs."""
    return list(_REAPER_STRIP_PARAMS)


def reaper_host_limits(
    fader_ceiling_db: float = 12.0,
    *,
    leaf_trim_min_db: float | None = None,
    leaf_trim_max_db: float | None = None,
) -> HostGainLimits:
    """Build REAPER ``HostGainLimits`` with per-template fader ceiling and Trim bounds."""
    return HostGainLimits(
        fader_min_db=-144.0,
        fader_max_db=float(fader_ceiling_db),
        clip_gain_min_db=-144.0,
        clip_gain_max_db=24.0,
        leaf_trim_min_db=JSFX_VOLUME_MIN_DB if leaf_trim_min_db is None else float(leaf_trim_min_db),
        leaf_trim_max_db=JSFX_VOLUME_MAX_DB if leaf_trim_max_db is None else float(leaf_trim_max_db),
        leaf_shift_floor_db=-136.0,
        parallel_inf_db=-140.0,
    )


def resolve_reaper_track_staging(
    session: SessionContext,
    track: TrackContext,
    *,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = 12.0,
    leaf_trim_min_db: float | None = None,
    leaf_trim_max_db: float | None = None,
) -> TrackStagingPlan:
    """Resolve transfer media path and REAPER Item Gain / Slot 1 Trim / Fader plan."""
    eff_mode = resolve_effective_gain_mode(
        normalize_reaper_gain_mode(gain_mode),
        gain_staging_mode=session.effective_gain_staging_mode(),
    )
    limits = reaper_host_limits(
        fader_ceiling_db,
        leaf_trim_min_db=leaf_trim_min_db,
        leaf_trim_max_db=leaf_trim_max_db,
    )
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
    return plan


def resolve_reaper_track_strip(
    session: SessionContext,
    entry_id: str,
    group_name: str,
    *,
    scope: str,
    base_params: StripSilenceParams,
    strip_overrides: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective Strip Silence settings for one REAPER transfer track."""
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


@dataclass
class ReaperMixerMap:
    """Mapping between a REAPER ``.rpp`` AST and its extracted ``MixerSession``."""

    mixer: MixerSession
    track_chunk_by_name: dict[str, RppChunk] = field(default_factory=dict)
    track_uid_by_name: dict[str, str] = field(default_factory=dict)
    bus_id_by_track_name: dict[str, str] = field(default_factory=dict)
    donors: dict[str, ReaperVst3Donor] = field(default_factory=dict)
    template_pan_law_db: float | None = None
    template_pan_law: ReaperPanLaw | None = None
    vca_notes_by_name: dict[str, str] = field(default_factory=dict)


def _track_is_muted(track: RppChunk) -> bool:
    line = track.find_line("MUTESOLO")
    if line is None or len(line.tokens) < 2:
        return False
    return line.tokens[1] != "0"


def _parse_group_flag_masks(tokens: list[str]) -> tuple[int, int]:
    """Extract VCA ``(lead_mask, follow_mask)`` from REAPER 7 fields (21/22) or legacy (1/2)."""
    l_pos, f_pos = (21, 22) if len(tokens) >= 23 else (1, 2)
    lead = 0
    follow = 0
    if l_pos < len(tokens):
        try:
            lead = max(0, int(tokens[l_pos]))
        except ValueError:
            lead = 0
    if f_pos < len(tokens):
        try:
            follow = max(0, int(tokens[f_pos]))
        except ValueError:
            follow = 0
    return lead, follow


def _parse_vca_info(tracks: list[RppChunk]) -> tuple[dict[int, str], dict[int, float]]:
    """Parse VCA lead/follow labels and cumulative VCA fader dB offsets from ``GROUP_FLAGS``."""
    lead_by_bit: dict[int, list[tuple[str, float, bool]]] = {}
    follow_bits_by_idx: dict[int, int] = {}
    for idx, trk in enumerate(tracks):
        line = trk.find_line("GROUP_FLAGS")
        if line is None or len(line.tokens) < 3:
            continue
        vol_lead, vol_follow = _parse_group_flag_masks(line.tokens)
        if vol_lead > 0:
            fader_db, _pan = track_volpan(trk)
            muted = _track_is_muted(trk)
            lname = track_name(trk)
            for bit in range(32):
                if vol_lead & (1 << bit):
                    lead_by_bit.setdefault(bit, []).append((lname or f"VCA-{bit + 1}", fader_db, muted))
        if vol_follow > 0:
            follow_bits_by_idx[idx] = vol_follow
    notes: dict[int, str] = {}
    offsets: dict[int, float] = {}
    for idx, mask in follow_bits_by_idx.items():
        matched_names: list[str] = []
        total_offset = 0.0
        any_muted = False
        for bit in range(32):
            if (mask & (1 << bit)) and bit in lead_by_bit:
                for lname, fdb, muted in lead_by_bit[bit]:
                    if lname not in matched_names:
                        matched_names.append(lname)
                    if muted or fdb <= -149.0:
                        any_muted = True
                    elif math.isfinite(fdb):
                        total_offset += fdb
        if matched_names:
            notes[idx] = ", ".join(matched_names)
            offsets[idx] = -150.0 if any_muted else round(total_offset, 2)
    return notes, offsets


def _unique_mixer_name(base: str, used: set[str], fallback_idx: int) -> str:
    clean = base.strip() or f"Track {fallback_idx + 1}"
    if clean.lower() == "master":
        clean = f"{clean} (Track {fallback_idx + 1})"
    candidate = clean
    suffix = 2
    while candidate.lower() in used:
        candidate = f"{clean} ({suffix})"
        suffix += 1
    used.add(candidate.lower())
    return candidate


def _collect_parent_uids(nodes: list[RppTrackNode], parent_uid: str | None, out: dict[str, str | None]) -> None:
    for node in nodes:
        out[node.uid] = parent_uid
        _collect_parent_uids(node.children, node.uid, out)


def _collect_auxrecvs(
    tracks: list[RppChunk],
    bus_id_by_idx: dict[int, str],
) -> tuple[dict[int, list[MixerSend]], set[int]]:
    """Map source index -> main-bus ``MixerSend`` list and return main-bus receiving indices."""
    sends_by_src: dict[int, list[MixerSend]] = {}
    receiving_indices: set[int] = set()
    track_count = len(tracks)
    for dst_idx, trk in enumerate(tracks):
        dst_bus = bus_id_by_idx[dst_idx]
        for line in trk.find_lines("AUXRECV"):
            parsed = parse_auxrecv_audio_line(line, track_count)
            if parsed is None:
                continue
            src_idx, mode, vol, muted = parsed
            receiving_indices.add(dst_idx)
            sends_by_src.setdefault(src_idx, []).append(MixerSend(
                destination_bus=dst_bus,
                slot=f"Send {len(sends_by_src.get(src_idx, [])) + 1}",
                volume_db=reaper_amp_to_db(vol),
                is_muted=muted,
                is_pre_fader=mode in (1, 3),
            ))
    return sends_by_src, receiving_indices


@dataclass(frozen=True)
class _ReaperTrackMeta:
    idx: int
    name: str
    track_type: str
    bus_id: str
    output_bus: str | None
    parent_folder: str
    vca_offset_db: float = 0.0
    apply_trim_gain: bool = True


def _build_mixer_track(
    trk: RppChunk,
    meta: _ReaperTrackMeta,
    sends: list[MixerSend],
) -> MixerTrack:
    fader_db, pan = track_volpan(trk)
    fx_entries = parse_fxchain_entries(trk.find_chunk("FXCHAIN"))
    inserts = tuple(
        MixerInsert(
            slot_index=e.slot_index,
            plugin_name=e.plugin_name,
            is_active=not e.is_offline,
            is_bypassed=e.is_bypassed,
            plugin_identifier=e.plugin_kind,
        )
        for e in fx_entries
    )
    fmt = "Stereo"
    if meta.track_type == "Audio" and trk.find_chunk("ITEM") is not None:
        ch_line = trk.find_line("NCHAN")
        if ch_line is not None and len(ch_line.tokens) > 1 and ch_line.tokens[1] == "1":
            fmt = "Mono"
    # Signal-flow pan_stereo expects None/None for stereo unity passthrough and [-100, +100] for mono pan.
    pan_left = round(pan * 100.0, 2) if fmt == "Mono" else None
    slot1 = inspect_reaper_slot1_trim(trk) if meta.apply_trim_gain else None
    if slot1 is not None and (not slot1.is_active or slot1.is_bypassed or not slot1.is_clean_donor):
        slot1 = None
    trk_pan = track_pan_law(trk)
    return MixerTrack(
        name=meta.name,
        track_type=meta.track_type,
        format=fmt,
        index=meta.idx,
        input_bus=meta.bus_id if meta.track_type in ("RoutingFolder", "Aux") else None,
        input_is_bus=meta.track_type in ("RoutingFolder", "Aux"),
        output_bus=meta.output_bus,
        parent_folder=meta.parent_folder,
        volume_db=fader_db,
        pan_left=pan_left,
        pan_right=None,
        is_muted=_track_is_muted(trk),
        vca_offset_db=meta.vca_offset_db,
        inserts=inserts,
        sends=tuple(sends),
        slot_a_trim=slot1,
        pan_law_db=trk_pan.depth_db if trk_pan is not None else None,
        pan_law_compensated=trk_pan.compensated if trk_pan is not None else None,
    )


@dataclass(frozen=True)
class ReaperStageOptions:
    """Bundled REAPER gain-staging, Slot 1 Trim, and Signal Flow solver options."""

    gain_mode: str = GAIN_MODE_CLIP_AND_FADER
    insert_track_trim: bool = False
    trim_plugin: str = "jsfx_volume"
    apply_trim_gain: bool = True
    stage_bus_faders: bool = True
    pan_law_db: float = 0.0
    remove_empty_folders: bool = True
    apply_track_colors: bool = True
    fader_ceiling_db: float = 12.0
    bus_fader_overrides: dict[str, float] | None = None


def _flatten_tree_in_order(nodes: list[RppTrackNode]) -> list[RppTrackNode]:
    out: list[RppTrackNode] = []
    for nd in nodes:
        out.append(nd)
        out.extend(_flatten_tree_in_order(nd.children))
    return out


def _index_rpp_tracks(
    flat_nodes: list[RppTrackNode],
) -> tuple[dict[str, int], dict[int, str], dict[int, str]]:
    uid_to_idx = {nd.uid: i for i, nd in enumerate(flat_nodes)}
    used_names: set[str] = {"master"}
    name_by_idx: dict[int, str] = {}
    bus_id_by_idx: dict[int, str] = {}
    for idx, nd in enumerate(flat_nodes):
        name_by_idx[idx] = _unique_mixer_name(track_name(nd.chunk), used_names, idx)
        bus_id_by_idx[idx] = f"__reaper_bus_{nd.uid}"
    return uid_to_idx, name_by_idx, bus_id_by_idx


def _resolve_mainsend_output(
    nd: RppTrackNode,
    p_idx: int | None,
    bus_id_by_idx: dict[int, str],
    sends: list[MixerSend],
    live_bus_ids: set[str],
) -> tuple[str | None, float]:
    """Return ``(output_bus, extra_post_fader_db)`` for *nd* (promoting MAINSEND 0 post-fader send).

    When a REAPER bus has ``MAINSEND 0`` and sends at unity to both parked ``-inf dB`` parallel
    auxes (e.g. ``RYT-PA``) and a live main submix bus (e.g. ``ALLDRM``), prefer an active,
    unmuted, non-parked destination bus so parked parallel sends never hijack the main output.
    """
    if track_mainsend(nd.chunk):
        return (bus_id_by_idx[p_idx] if p_idx is not None else REAPER_MASTER_BUS_ID), 0.0
    post_active = [
        (si, s)
        for si, s in enumerate(sends)
        if not s.is_muted
        and not s.is_pre_fader
        and (s.volume_db is None or s.volume_db > -140.0)
    ]
    if not post_active:
        return None, 0.0
    primary_idx = next(
        (si for si, s in post_active if abs(s.volume_db or 0.0) < 0.1 and s.destination_bus in live_bus_ids),
        None,
    )
    if primary_idx is None:
        primary_idx = next((si for si, s in post_active if s.destination_bus in live_bus_ids), None)
    if primary_idx is None:
        primary_idx = next((si for si, s in post_active if abs(s.volume_db or 0.0) < 0.1), None)
    if primary_idx is None:
        primary_idx = post_active[0][0]
    promoted = sends.pop(primary_idx)
    send_db = float(promoted.volume_db) if promoted.volume_db is not None and math.isfinite(promoted.volume_db) else 0.0
    return promoted.destination_bus, send_db


def rpp_to_mixer_session(
    root: RppChunk,
    *,
    preferred_trim_plugin: str = "jsfx_volume",
    apply_trim_gain: bool = True,
) -> ReaperMixerMap:
    """Convert a parsed ``<REAPER_PROJECT>`` AST into a DAW-agnostic ``MixerSession``."""
    tracks = root.find_chunks("TRACK")
    tree = extract_folder_tree(tracks)
    parent_uid_by_uid: dict[str, str | None] = {}
    _collect_parent_uids(tree, None, parent_uid_by_uid)
    flat_nodes = _flatten_tree_in_order(tree)
    uid_to_idx, name_by_idx, bus_id_by_idx = _index_rpp_tracks(flat_nodes)
    sends_by_src, receiving_indices = _collect_auxrecvs(tracks, bus_id_by_idx)
    vca_by_idx, vca_offset_by_idx = _parse_vca_info(tracks)
    donors = collect_reaper_vst3_donors(root)
    _pid, _donor, resolved_trim = resolve_reaper_trim_donor(donors, preferred_trim_plugin)
    donor_map = {"Mono": resolved_trim, "Stereo": resolved_trim} if (apply_trim_gain and resolved_trim) else None

    mixer_tracks: list[MixerTrack] = []
    chunk_by_name: dict[str, RppChunk] = {}
    uid_by_name: dict[str, str] = {}
    bus_by_name: dict[str, str] = {}
    vca_by_name: dict[str, str] = {}

    live_bus_ids = {
        bus_id_by_idx[i]
        for i, nd in enumerate(flat_nodes)
        if not _track_is_muted(nd.chunk)
        and track_volpan(nd.chunk)[0] > -140.0
        and (track_mainsend(nd.chunk) or bool(sends_by_src.get(i)))
    }
    for idx, nd in enumerate(flat_nodes):
        nm = name_by_idx[idx]
        p_uid = parent_uid_by_uid.get(nd.uid)
        p_idx = uid_to_idx.get(p_uid) if p_uid is not None else None
        is_folder = bool(nd.children or nd.was_folder)
        has_items = nd.chunk.find_chunk("ITEM") is not None
        ttype = "RoutingFolder" if is_folder else ("Aux" if (idx in receiving_indices and not has_items) else "Audio")
        sends = list(sends_by_src.get(idx, []))
        out_bus, extra_send_db = _resolve_mainsend_output(nd, p_idx, bus_id_by_idx, sends, live_bus_ids)
        vca_off = round(vca_offset_by_idx.get(idx, 0.0) + extra_send_db, 2)
        meta = _ReaperTrackMeta(
            idx=idx,
            name=nm,
            track_type=ttype,
            bus_id=bus_id_by_idx[idx],
            output_bus=out_bus,
            parent_folder=name_by_idx[p_idx] if p_idx is not None else "",
            vca_offset_db=vca_off,
            apply_trim_gain=apply_trim_gain,
        )
        mixer_tracks.append(_build_mixer_track(nd.chunk, meta, sends))
        chunk_by_name[nm], uid_by_name[nm], bus_by_name[nm] = nd.chunk, nd.uid, bus_id_by_idx[idx]
        if idx in vca_by_idx:
            vca_by_name[nm] = vca_by_idx[idx]

    mixer_tracks.append(MixerTrack(
        name="Master", track_type="Master", format="Stereo", index=len(mixer_tracks),
        input_bus=None, input_is_bus=False, output_bus=REAPER_MASTER_BUS_ID, volume_db=0.0,
    ))
    proj_pan = project_pan_law(root)
    return ReaperMixerMap(
        mixer=MixerSession(sample_rate=project_samplerate(root), tracks=tuple(mixer_tracks), donor_trim_by_format=donor_map),
        track_chunk_by_name=chunk_by_name,
        track_uid_by_name=uid_by_name,
        bus_id_by_track_name=bus_by_name,
        donors=donors,
        template_pan_law_db=proj_pan.depth_db if proj_pan is not None else None,
        template_pan_law=proj_pan,
        vca_notes_by_name=vca_by_name,
    )


def load_reaper_leaf_audio(
    filepath: str,
    plan: TrackStagingPlan,
) -> LeafAudioInput | None:
    """Load audio samples for offline REAPER Signal Flow simulation."""
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)
    except Exception as exc:
        log.warning("Could not read audio for REAPER signal flow (%s): %s", filepath, exc)
        return None
    return LeafAudioInput(
        samples=np.asarray(data, dtype=np.float32),
        samplerate=int(sr),
        clip_gain_db=plan.clip_gain_db,
        fader_db=plan.fader_db,
        baked_gain_db=plan.baked_gain_db,
        trim_gain_db=plan.trim_gain_db,
    )


def run_reaper_signal_flow(
    mmap: ReaperMixerMap,
    session: SessionContext,
    leaf_entries: Mapping[str, tuple[str, TrackStagingPlan]],
    leaf_gains: Mapping[str, tuple[float, float, float, float]],
    opts: ReaperStageOptions,
    *,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``ReaperMixerMap``."""
    if mmap.template_pan_law is not None:
        eff_pan = mmap.template_pan_law.depth_db
        eff_comp = mmap.template_pan_law.compensated
    elif mmap.template_pan_law_db is not None:
        eff_pan = mmap.template_pan_law_db
        eff_comp = False
    else:
        eff_pan = float(opts.pan_law_db)
        eff_comp = False
    donor_info = (mmap.mixer.donor_trim_by_format or {}).get("Stereo")
    limits = reaper_host_limits(
        opts.fader_ceiling_db,
        leaf_trim_min_db=donor_info.min_db if donor_info else None,
        leaf_trim_max_db=donor_info.max_db if donor_info else None,
    )
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_reaper_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
    eff_stage = bool(opts.stage_bus_faders and session.gain_staging_enabled)
    allow_conv = eff_stage and (
        eff_mode == GAIN_MODE_CLIP_AND_FADER
        or (eff_mode == GAIN_MODE_TRIM_AND_FADER and opts.insert_track_trim and opts.apply_trim_gain and donor_info is not None)
    )
    attenuate_only = signal_flow_attenuate_only(eff_mode, gain_staging_mode=gs_mode)
    return build_signal_flow(
        mmap.mixer,
        None,
        dict(session.config),
        host_limits=limits,
        pan_law_db=eff_pan,
        pan_law_compensated=eff_comp,
        stage_bus_faders=eff_stage,
        attenuate_only=attenuate_only,
        strict_slot_a=False,
        allow_leaf_convergence=allow_conv,
        leaf_loader=lambda nm: (
            load_reaper_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
        ),
        leaf_gains=dict(leaf_gains),
        bus_fader_overrides=opts.bus_fader_overrides,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
