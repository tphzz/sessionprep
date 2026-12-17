"""Fender Studio Pro ``.song`` signal-flow DAG adapter, config schema, and staging resolver."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import logging
import math
import os
from typing import Any

import numpy as np
import soundfile as sf
import songlib
from songlib.constants import MIXTOOL_CLASS_ID
from songlib.lowlevel import db_from_gain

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
from .studiopro_audit import STUDIOPRO_DEFAULT_PAN_LAW_DB, STUDIOPRO_FADER_MAX_DB

log = logging.getLogger(__name__)

STUDIOPRO_FADER_MIN_DB = -144.0
STUDIOPRO_CLIP_GAIN_MIN_DB = -96.0
STUDIOPRO_CLIP_GAIN_MAX_DB = 24.0
STUDIOPRO_TRIM_MIN_DB = -24.0
STUDIOPRO_TRIM_MAX_DB = 24.0
STUDIOPRO_MAIN_BUS_ID = "__studiopro_main__"

TRIM_PLUGIN_INPUT_FX = "input_fx"
TRIM_PLUGIN_MIXTOOL = "mixtool"
VALID_STUDIOPRO_TRIM_PLUGINS: tuple[str, ...] = (
    TRIM_PLUGIN_INPUT_FX,
    TRIM_PLUGIN_MIXTOOL,
)
STUDIOPRO_TRIM_PLUGIN_LABELS: dict[str, str] = {
    TRIM_PLUGIN_INPUT_FX: "Channel Input Trim (Built-in InputFX)",
    TRIM_PLUGIN_MIXTOOL: "PreSonus Mixtool (Slot 1, Built-in)",
}

VALID_STUDIOPRO_GAIN_MODES: tuple[str, ...] = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
)

CLIP_GAIN_STUDIOPRO_MODES: frozenset[str] = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})

_BUS_CHANNEL_KINDS: frozenset[str] = frozenset({"AudioGroupChannel", "BusChannel"})
_FX_CHANNEL_KINDS: frozenset[str] = frozenset({"AudioEffectChannel", "FXChannel"})
_VCA_CHANNEL_KINDS: frozenset[str] = frozenset({"AudioVCAChannel", "VCAChannel"})
_AUDIO_LEAF_KINDS: frozenset[str] = frozenset({"AudioTrackChannel", "AudioSynthChannel", "InstrumentChannel"})


def normalize_studiopro_gain_mode(value: str | None) -> str:
    """Normalize Fender Studio Pro gain-staging mode."""
    raw = (value or GAIN_MODE_CLIP_AND_FADER).strip().lower()
    if raw == "event_gain_and_fader":
        return GAIN_MODE_CLIP_AND_FADER
    if raw in ("event_gain_only", "event_gain_unity"):
        return GAIN_MODE_CLIP_UNITY
    return raw if raw in VALID_STUDIOPRO_GAIN_MODES else GAIN_MODE_CLIP_AND_FADER


def normalize_studiopro_trim_plugin(value: str | None) -> str:
    """Normalize Fender Studio Pro pre-insert trim mechanism (``input_fx`` | ``mixtool``)."""
    raw = (value or TRIM_PLUGIN_INPUT_FX).strip().lower()
    return raw if raw in VALID_STUDIOPRO_TRIM_PLUGINS else TRIM_PLUGIN_INPUT_FX


def effective_studiopro_insert_track_trim(gain_mode: str | None, insert_track_trim: bool) -> bool:
    """Return whether Studio Pro audio tracks should receive Pre-Insert Trim for *gain_mode*."""
    mode = normalize_studiopro_gain_mode(gain_mode)
    return bool(insert_track_trim) or mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)


_STUDIOPRO_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="studiopro_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Fender Studio Pro Project",
        description=(
            "Expose a built-in zero-template 'Blank Fender Studio Pro Project' target that synthesizes "
            "a complete .song archive from scratch with Bus Folders auto-created from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="studiopro_gain_mode",
        type=str,
        default=GAIN_MODE_CLIP_AND_FADER,
        label="Gain Staging Mode",
        description=(
            "How Peak-Capped RMS gain staging is applied to Fender Studio Pro audio tracks. "
            "Default uses native Clip Gain (AudioEvent volumeCurve) + Inverse Track Fader "
            "(zero plugins on audio tracks, exact mix balance preservation)."
        ),
        choices=list(VALID_STUDIOPRO_GAIN_MODES),
        choice_labels={
            GAIN_MODE_CLIP_AND_FADER: "Clip Gain + Inverse Fader",
            GAIN_MODE_CLIP_UNITY: "Clip Gain Only (Unity Fader)",
            GAIN_MODE_TRIM_AND_FADER: "Pre-Insert Trim + Inverse Fader",
            GAIN_MODE_TRIM_UNITY: "Pre-Insert Trim Only (Unity Fader)",
            GAIN_MODE_FADER_ONLY: "Fader Only",
            GAIN_MODE_NONE: "None (0 dB)",
        },
    ),
    ParamSpec(
        key="studiopro_insert_track_trim",
        type=bool,
        default=False,
        label="Apply Pre-Insert Trim on Audio Tracks",
        description=(
            "Use Channel Input Trim or Slot 1 Mixtool on newly created audio tracks instead of "
            "plugin-free Clip Gain. Enabled automatically when selecting a Pre-Insert Trim gain mode."
        ),
    ),
    ParamSpec(
        key="studiopro_trim_plugin",
        type=str,
        default=TRIM_PLUGIN_INPUT_FX,
        label="Pre-Insert Trim Mechanism (Bus / Track)",
        description=(
            "Built-in trim stage used for Signal Flow bus calibration (and audio tracks in Pre-Insert Trim mode). "
            "Channel Input Trim uses Studio Pro's native pre-insert InputFX gain (zero insert slots consumed); "
            "Mixtool inserts or updates stock PreSonus Mixtool in Slot 1."
        ),
        choices=list(VALID_STUDIOPRO_TRIM_PLUGINS),
        choice_labels=dict(STUDIOPRO_TRIM_PLUGIN_LABELS),
    ),
    ParamSpec(
        key="studiopro_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Pre-Insert Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into bus (and optional track) pre-insert trim. "
            "Uncheck to leave trim at unity 0.0 dB."
        ),
    ),
    ParamSpec(
        key="studiopro_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Bus Folder & Group Bus Faders",
        description=(
            "Compute and apply Signal Flow gain staging to active Fender Studio Pro Bus Folders "
            "and Group buses in the main summing tree using pre-insert trim and inverse bus faders "
            "(FX sends are excluded from linear main summing)."
        ),
    ),
    ParamSpec(
        key="studiopro_auto_route_folders",
        type=bool,
        default=True,
        label="Auto-route Tracks to Folder Bus",
        description=(
            "Automatically route each added audio track's output to its assigned Bus Folder "
            "(or nearest enclosing Bus Folder for nested plain folders)."
        ),
    ),
    ParamSpec(
        key="studiopro_remove_empty_folders",
        type=bool,
        default=True,
        label="Remove Empty Folders, Unused Buses & VCAs",
        description=(
            "Prune unassigned template Folder Tracks, their unused linked Bus Channels, and "
            "orphaned VCA masters after populating tracks."
        ),
    ),
    ParamSpec(
        key="studiopro_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Write SessionPrep group RGB colors (converted to Studio Pro AABBGGRR) onto created "
            "audio tracks and Blank Project Bus Folders."
        ),
    ),
)

_STUDIOPRO_STRIP_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="studiopro_strip_scope",
        type=str,
        default=STRIP_SCOPE_GROUP_OPT_IN,
        label="Strip Silence Scope",
        description=(
            "Choose which Fender Studio Pro audio tracks receive non-destructive Strip Silence "
            "AudioEvent subclips during song creation."
        ),
        choices=[STRIP_SCOPE_OFF, STRIP_SCOPE_GROUP_OPT_IN, STRIP_SCOPE_ALL_TRACKS],
        choice_labels={
            STRIP_SCOPE_OFF: "Off",
            STRIP_SCOPE_GROUP_OPT_IN: "Opt-in by group (per-track override)",
            STRIP_SCOPE_ALL_TRACKS: "All tracks (per-track override)",
        },
    ),
    ParamSpec(
        key="studiopro_strip_threshold_db",
        type=float,
        default=-60.0,
        min=-96.0,
        max=-12.0,
        label="Strip Threshold (dB)",
        description="Signal level below which silence gaps are candidates for stripping.",
    ),
    ParamSpec(
        key="studiopro_strip_min_duration_ms",
        type=int,
        default=1500,
        min=100,
        max=10000,
        label="Min Strip Duration (ms)",
        description="Minimum continuous silence duration required before splitting into subclips.",
    ),
    ParamSpec(
        key="studiopro_strip_start_pad_ms",
        type=int,
        default=25,
        min=0,
        max=500,
        label="Clip Start Pad (ms)",
        description="Pre-roll padding kept before each detected audio event.",
    ),
    ParamSpec(
        key="studiopro_strip_end_pad_ms",
        type=int,
        default=100,
        min=0,
        max=2000,
        label="Clip End Pad (ms)",
        description="Tail padding kept after each detected audio event.",
    ),
    ParamSpec(
        key="studiopro_strip_micro_fade_ms",
        type=float,
        default=3.0,
        min=0.0,
        max=50.0,
        label="Boundary Micro-Fade (ms)",
        description="Non-destructive AudioEvent volumeCurve Fade In / Fade Out duration (ms).",
    ),
    ParamSpec(
        key="studiopro_strip_detection_ref",
        type=str,
        default=STRIP_REF_RAW,
        label="Detection Reference",
        description="Measure silence against raw source audio or post-Clip-Gain / post-Trim level.",
        choices=[STRIP_REF_RAW, STRIP_REF_POST_GAIN],
        choice_labels={
            STRIP_REF_RAW: "Raw source audio (pre-Clip Gain)",
            STRIP_REF_POST_GAIN: "Post-gain audio (after Clip Gain / Pre-Insert Trim)",
        },
    ),
    ParamSpec(
        key="studiopro_strip_all_silent_policy",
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


def studiopro_config_params() -> list[ParamSpec]:
    """Return Fender Studio Pro gain-staging, pre-insert trim, and cleanup ParamSpecs."""
    return list(_STUDIOPRO_CONFIG_PARAMS)


def studiopro_strip_silence_config_params() -> list[ParamSpec]:
    """Return Fender Studio Pro non-destructive Strip Silence ParamSpecs."""
    return list(_STUDIOPRO_STRIP_PARAMS)


def studiopro_host_limits(fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB) -> HostGainLimits:
    """Build Fender Studio Pro ``HostGainLimits`` with per-template fader ceiling (up to +10.0 dB)."""
    ceiling = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else STUDIOPRO_FADER_MAX_DB
    return HostGainLimits(
        fader_min_db=STUDIOPRO_FADER_MIN_DB,
        fader_max_db=max(0.0, min(STUDIOPRO_FADER_MAX_DB, ceiling)),
        clip_gain_min_db=STUDIOPRO_CLIP_GAIN_MIN_DB,
        clip_gain_max_db=STUDIOPRO_CLIP_GAIN_MAX_DB,
        leaf_trim_min_db=STUDIOPRO_TRIM_MIN_DB,
        leaf_trim_max_db=STUDIOPRO_TRIM_MAX_DB,
        leaf_shift_floor_db=-136.0,
        parallel_inf_db=-140.0,
    )


def studiopro_donor_trim_info(trim_plugin: str = TRIM_PLUGIN_INPUT_FX) -> TrimPluginInfo:
    """Return the built-in Studio Pro pre-insert trim descriptor (InputFX or Slot 1 Mixtool)."""
    norm = normalize_studiopro_trim_plugin(trim_plugin)
    if norm == TRIM_PLUGIN_MIXTOOL:
        return TrimPluginInfo(
            plugin_id="studiopro:mixtool",
            plugin_name="Mixtool",
            gain_db=0.0,
            min_db=STUDIOPRO_TRIM_MIN_DB,
            max_db=STUDIOPRO_TRIM_MAX_DB,
            is_active=True,
            is_bypassed=False,
            is_clean_donor=True,
            precision_decimals=1,
        )
    return TrimPluginInfo(
        plugin_id="studiopro:input_fx",
        plugin_name="Channel Input Trim",
        gain_db=0.0,
        min_db=STUDIOPRO_TRIM_MIN_DB,
        max_db=STUDIOPRO_TRIM_MAX_DB,
        is_active=True,
        is_bypassed=False,
        is_clean_donor=True,
        precision_decimals=1,
        pre_slot_a=True,
    )


def resolve_studiopro_track_staging(
    session: SessionContext,
    track: TrackContext,
    *,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB,
) -> TrackStagingPlan:
    """Resolve transfer media path and Studio Pro Clip Gain / Pre-Insert Trim / Fader plan."""
    eff_mode = resolve_effective_gain_mode(
        normalize_studiopro_gain_mode(gain_mode),
        gain_staging_mode=session.effective_gain_staging_mode(),
    )
    limits = studiopro_host_limits(fader_ceiling_db)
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


def resolve_studiopro_track_strip(
    session: SessionContext,
    entry_id: str,
    group_name: str,
    *,
    scope: str,
    base_params: StripSilenceParams,
    strip_overrides: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective Strip Silence settings for one Fender Studio Pro transfer track."""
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
class StudioProStageOptions:
    """Bundled Fender Studio Pro gain-staging, trim, routing, and Signal Flow solver options."""

    gain_mode: str = GAIN_MODE_CLIP_AND_FADER
    insert_track_trim: bool = False
    trim_plugin: str = TRIM_PLUGIN_INPUT_FX
    apply_trim_gain: bool = True
    stage_bus_faders: bool = True
    auto_route_folders: bool = True
    remove_empty_folders: bool = True
    apply_track_colors: bool = True
    fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB
    bus_fader_overrides: dict[str, float] | None = None


@dataclass
class StudioProMixerMap:
    """Mapping between a parsed ``songlib.SongSession`` and its ``MixerSession``."""

    mixer: MixerSession
    channel_uid_by_name: dict[str, str] = field(default_factory=dict)
    channel_name_by_uid: dict[str, str] = field(default_factory=dict)
    bus_id_by_track_name: dict[str, str] = field(default_factory=dict)
    folder_id_to_track_name: dict[str, str] = field(default_factory=dict)
    folder_id_to_bus_name: dict[str, str] = field(default_factory=dict)
    folder_vca_by_id: dict[str, tuple[float, bool]] = field(default_factory=dict)
    pan_law_db: float = STUDIOPRO_DEFAULT_PAN_LAW_DB


def inspect_studiopro_slot1_mixtool(ch: songlib.SongChannel) -> TrimPluginInfo | None:
    """Inspect Slot 1 pre-fader insert on *ch* for a clean stock ``Mixtool``."""
    slot1 = next((ins for ins in ch.inserts if not ins.post_fader and ins.slot_index == 0), None)
    if slot1 is None:
        return None
    is_mixtool = (
        (slot1.class_id or "").upper() == MIXTOOL_CLASS_ID.upper()
        or slot1.name.strip().lower() == "mixtool"
    )
    if not is_mixtool:
        return None
    params = slot1.parameters or {}
    clean = not slot1.bypassed
    for flag_key in ("phaseflipleft", "phaseflipright", "dcblock", "channelflip", "mstransform"):
        raw = params.get(flag_key)
        if raw not in (None, 0, "0", False, 0.0):
            clean = False
    raw_gain = params.get("gain", 1.0)
    gain_db = 0.0
    try:
        lin = float(raw_gain)
        db_val = db_from_gain(lin) if (math.isfinite(lin) and lin > 0.0) else None
        if db_val is not None and math.isfinite(db_val):
            gain_db = round(float(db_val), 4)
        else:
            clean = False
    except (TypeError, ValueError):
        clean = False
    return TrimPluginInfo(
        plugin_id="studiopro:mixtool",
        plugin_name="Mixtool",
        gain_db=gain_db,
        min_db=STUDIOPRO_TRIM_MIN_DB,
        max_db=STUDIOPRO_TRIM_MAX_DB,
        is_active=True,
        is_bypassed=bool(slot1.bypassed),
        is_clean_donor=clean,
        precision_decimals=1,
    )


def _compute_vca_chain_state(song: songlib.SongSession) -> dict[str, tuple[float, bool]]:
    """Compute cumulative ``(offset_db, muted)`` for every channel controlled by VCAs."""
    vca_by_uid: dict[str, songlib.SongChannel] = {}
    vca_by_name: dict[str, songlib.SongChannel] = {}
    for ch in song.channels:
        if ch.kind in _VCA_CHANNEL_KINDS:
            if ch.uid:
                vca_by_uid[ch.uid.lower()] = ch
            lbl = (ch.label or ch.name or "").strip().lower()
            if lbl:
                vca_by_name[lbl] = ch

    def _resolve_vca(uid_ref: str | None, name_ref: str | None) -> songlib.SongChannel | None:
        if uid_ref:
            found = vca_by_uid.get(uid_ref.lower())
            if found is not None:
                return found
        if name_ref:
            return vca_by_name.get(name_ref.strip().lower())
        return None

    def _walk(ch: songlib.SongChannel) -> tuple[float, bool]:
        total_db = 0.0
        muted = False
        visited: set[str] = set()
        cur = _resolve_vca(ch.vca_parent_id, ch.vca_parent)
        while cur is not None:
            key = (cur.uid or cur.label or cur.name).lower()
            if key in visited:
                break
            visited.add(key)
            vdb = cur.volume_db
            if cur.muted or vdb is None or not math.isfinite(vdb) or vdb <= STUDIOPRO_FADER_MIN_DB:
                muted = True
            else:
                total_db += float(vdb)
            cur = _resolve_vca(cur.vca_parent_id, cur.vca_parent)
        return round(total_db, 4), muted

    result: dict[str, tuple[float, bool]] = {}
    for ch in song.channels:
        if ch.uid:
            result[ch.uid.lower()] = _walk(ch)
    return result


def collect_studiopro_assignable_folders(song: songlib.SongSession) -> list[dict[str, Any]]:
    """Return Phase 3 assignable Folder Tracks (plain & bus-linked) plus standalone Group Buses."""
    ch_by_uid = {ch.uid.lower(): ch for ch in song.channels if ch.uid}
    folder_tracks = [t for t in song.tracks if t.tag == "FolderTrack"]
    folder_by_tid = {t.track_id.lower(): t for t in folder_tracks if t.track_id}

    def _nearest_bus(trk: songlib.SongTrack) -> songlib.SongChannel | None:
        cur: songlib.SongTrack | None = trk
        visited: set[str] = set()
        while cur is not None:
            if cur.channel_id:
                ch = ch_by_uid.get(cur.channel_id.lower())
                if ch is not None and ch.kind in _BUS_CHANNEL_KINDS:
                    return ch
            pf = cur.parent_folder_id
            if not pf or pf.lower() in visited:
                break
            visited.add(pf.lower())
            cur = folder_by_tid.get(pf.lower())
        return None

    folders: list[dict[str, Any]] = []
    bound_bus_uids: set[str] = set()
    for idx, trk in enumerate(folder_tracks):
        fid = f"folder:{trk.track_id or trk.index}"
        direct_bus = ch_by_uid.get(trk.channel_id.lower()) if trk.channel_id else None
        if direct_bus is not None and direct_bus.uid:
            bound_bus_uids.add(direct_bus.uid.lower())
        eff_bus = _nearest_bus(trk)
        parent_id: str | None = None
        if trk.parent_folder_id and trk.parent_folder_id.lower() in folder_by_tid:
            p_trk = folder_by_tid[trk.parent_folder_id.lower()]
            parent_id = f"folder:{p_trk.track_id or p_trk.index}"
        folders.append({
            "id": fid,
            "name": trk.name or f"Folder {idx + 1}",
            "folder_type": "routing" if direct_bus is not None else "basic",
            "index": idx,
            "parent_id": parent_id,
            "track_id": trk.track_id or "",
            "bus_channel_uid": eff_bus.uid if eff_bus is not None else "",
            "bus_name": (eff_bus.label or eff_bus.name) if eff_bus is not None else "",
            "has_direct_bus": direct_bus is not None,
            "color": trk.color or "",
        })

    for ch in song.channels:
        if ch.kind not in _BUS_CHANNEL_KINDS:
            continue
        if ch.uid and ch.uid.lower() in bound_bus_uids:
            continue
        bname = (ch.label or ch.name or f"Bus {ch.index + 1}").strip()
        folders.append({
            "id": f"bus:{ch.uid or ch.index}",
            "name": bname,
            "folder_type": "aux",
            "index": len(folders),
            "parent_id": None,
            "track_id": "",
            "bus_channel_uid": ch.uid or "",
            "bus_name": bname,
            "has_direct_bus": True,
            "color": ch.color or "",
        })
    return folders


def _unique_name(base: str, used_lc: set[str], fallback: str) -> str:
    clean = (base or "").strip() or fallback
    if clean.lower() in ("main", "master"):
        clean = f"{clean} ({fallback})"
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
    return cand


def _resolve_pan_pair(ch: songlib.SongChannel, fmt: str) -> tuple[float | None, float | None, float | None]:
    if fmt == "Mono":
        pan_val = float(ch.pan) if (ch.pan is not None and math.isfinite(ch.pan)) else 0.0
        return round(max(-100.0, min(100.0, pan_val * 100.0)), 2), None, None
    if (
        ch.pan_stereo_mode == 1
        and ch.pan is not None
        and ch.pan_right is not None
        and math.isfinite(ch.pan)
        and math.isfinite(ch.pan_right)
    ):
        pl = round(max(-100.0, min(100.0, float(ch.pan) * 100.0)), 2)
        pr = round(max(-100.0, min(100.0, float(ch.pan_right) * 100.0)), 2)
        return pl, pr, None
    if ch.pan_stereo_mode == 0 and ch.pan is not None and math.isfinite(ch.pan) and abs(ch.pan) > 1e-4:
        bal = round(max(-100.0, min(100.0, float(ch.pan) * 100.0)), 2)
        return None, None, bal
    return None, None, None


def _resolve_bus_id_for_dest(
    dest_id: str | None,
    dest_name: str | None,
    uid_to_bus_id: Mapping[str, str],
    name_to_bus_id: Mapping[str, str],
    main_uids: set[str],
) -> str | None:
    if dest_id:
        base_uid = dest_id.split("/", 1)[0].strip().lower()
        if base_uid in main_uids:
            return STUDIOPRO_MAIN_BUS_ID
        found = uid_to_bus_id.get(base_uid)
        if found:
            return found
    if dest_name:
        key = dest_name.strip().lower()
        if key in ("main", "master"):
            return STUDIOPRO_MAIN_BUS_ID
        return name_to_bus_id.get(key)
    return None


def _build_channel_sends(
    ch: songlib.SongChannel,
    uid_to_bus_id: Mapping[str, str],
    name_to_bus_id: Mapping[str, str],
    main_uids: set[str],
) -> tuple[MixerSend, ...]:
    out: list[MixerSend] = []
    for idx, snd in enumerate(ch.sends, 1):
        if snd.is_sidechain:
            continue
        dst = _resolve_bus_id_for_dest(
            snd.destination_id, snd.destination_name, uid_to_bus_id, name_to_bus_id, main_uids
        )
        if not dst:
            continue
        vol = float(snd.level_db) if (snd.level_db is not None and math.isfinite(snd.level_db)) else -144.0
        out.append(MixerSend(
            destination_bus=dst,
            slot=snd.slot_name or f"Send {idx}",
            volume_db=vol,
            is_muted=bool(snd.bypassed),
            is_pre_fader=bool(snd.pre_fader),
        ))
    return tuple(out)


def _channel_slot1_trim(
    ch: songlib.SongChannel,
    ttype: str,
    *,
    trim_plugin: str,
    apply_trim_gain: bool,
) -> TrimPluginInfo | None:
    if not apply_trim_gain or ttype not in ("RoutingFolder", "Aux"):
        return None
    if normalize_studiopro_trim_plugin(trim_plugin) == TRIM_PLUGIN_INPUT_FX:
        if ch.input_gain_db is not None and math.isfinite(ch.input_gain_db) and abs(ch.input_gain_db) >= 0.05:
            return TrimPluginInfo(
                plugin_id="studiopro:input_fx",
                plugin_name="Channel Input Trim",
                gain_db=round(float(ch.input_gain_db), 4),
                min_db=STUDIOPRO_TRIM_MIN_DB,
                max_db=STUDIOPRO_TRIM_MAX_DB,
                is_active=True,
                is_bypassed=False,
                is_clean_donor=True,
                precision_decimals=1,
                pre_slot_a=True,
            )
        return None
    info = inspect_studiopro_slot1_mixtool(ch)
    if info is None:
        return None
    if info.is_bypassed:
        return info
    if not info.is_active or not info.is_clean_donor:
        return None
    return info


@dataclass(frozen=True)
class _SongMixerContext:
    folder_by_ch_uid: Mapping[str, songlib.SongTrack]
    uid_to_bus_id: Mapping[str, str]
    name_to_bus_id: Mapping[str, str]
    main_uids: set[str]
    vca_state: Mapping[str, tuple[float, bool]]
    trim_plugin: str
    apply_trim_gain: bool


def _channel_to_mixer_track(
    ch: songlib.SongChannel,
    idx: int,
    ctx: _SongMixerContext,
    used_lc: set[str],
) -> tuple[MixerTrack, str, str | None]:
    is_bus = ch.kind in _BUS_CHANNEL_KINDS
    is_fx = ch.kind in _FX_CHANNEL_KINDS
    uid_lc = (ch.uid or "").lower()
    linked_folder = ctx.folder_by_ch_uid.get(uid_lc) if uid_lc else None
    ttype = "RoutingFolder" if (is_bus and linked_folder is not None) else ("Aux" if (is_bus or is_fx) else "Audio")
    raw_name = (linked_folder.name if linked_folder is not None else "") or ch.label or ch.name or f"Channel {idx + 1}"
    mname = _unique_name(raw_name, used_lc, f"Ch {idx + 1}")
    fmt = "Mono" if (ch.format or "").strip().lower() == "mono" else "Stereo"
    vol_db = float(ch.volume_db) if (ch.volume_db is not None and math.isfinite(ch.volume_db)) else -144.0
    pan_l, pan_r, stereo_bal = _resolve_pan_pair(ch, fmt)
    vca_off, vca_mut = ctx.vca_state.get(uid_lc, (0.0, False))
    in_bus = ctx.uid_to_bus_id.get(uid_lc) if ttype in ("RoutingFolder", "Aux") else None
    out_bus = _resolve_bus_id_for_dest(
        ch.output_id, ch.output_name, ctx.uid_to_bus_id, ctx.name_to_bus_id, ctx.main_uids
    )
    inserts = tuple(
        MixerInsert(
            slot_index=ins.slot_index,
            plugin_name=ins.name,
            is_active=True,
            is_bypassed=bool(ins.bypassed),
            plugin_identifier=ins.class_id or ins.plugin_format,
        )
        for ins in ch.inserts
        if not ins.post_fader
    )
    slot1 = _channel_slot1_trim(ch, ttype, trim_plugin=ctx.trim_plugin, apply_trim_gain=ctx.apply_trim_gain)
    trk = MixerTrack(
        name=mname,
        track_type=ttype,
        format=fmt,
        index=idx,
        input_bus=in_bus,
        input_is_bus=bool(in_bus),
        output_bus=out_bus or STUDIOPRO_MAIN_BUS_ID,
        volume_db=vol_db,
        pan_left=pan_l,
        pan_right=pan_r,
        stereo_balance=stereo_bal,
        is_muted=bool(ch.muted) or vca_mut,
        vca_offset_db=vca_off,
        inserts=inserts,
        sends=_build_channel_sends(ch, ctx.uid_to_bus_id, ctx.name_to_bus_id, ctx.main_uids),
        slot_a_trim=slot1,
    )
    return trk, mname, in_bus


def _index_studiopro_buses(
    song: songlib.SongSession,
) -> tuple[dict[str, str], dict[str, str], set[str], dict[str, songlib.SongTrack]]:
    uid_to_bus_id: dict[str, str] = {}
    name_to_bus_id: dict[str, str] = {}
    main_uids: set[str] = set()
    for ch in song.channels:
        if ch.kind == "AudioOutputChannel":
            if ch.uid:
                main_uids.add(ch.uid.lower())
        elif ch.kind in _BUS_CHANNEL_KINDS or ch.kind in _FX_CHANNEL_KINDS:
            bid = f"__studiopro_bus_{ch.uid or ch.index}"
            if ch.uid:
                uid_to_bus_id[ch.uid.lower()] = bid
            for key in (ch.label, ch.name):
                if key and key.strip().lower() not in name_to_bus_id:
                    name_to_bus_id[key.strip().lower()] = bid
    folder_by_ch_uid = {
        t.channel_id.lower(): t for t in song.tracks if t.tag == "FolderTrack" and t.channel_id
    }
    return uid_to_bus_id, name_to_bus_id, main_uids, folder_by_ch_uid


def _map_assignable_folders_to_mixer(
    song: songlib.SongSession,
    uid_to_mixer_name: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    folder_id_to_name: dict[str, str] = {}
    folder_id_to_bus: dict[str, str] = {}
    for fdict in collect_studiopro_assignable_folders(song):
        fid = str(fdict["id"])
        buid = str(fdict.get("bus_channel_uid") or "").lower()
        bname = str(fdict.get("bus_name") or "")
        if buid and buid in uid_to_mixer_name:
            folder_id_to_name[fid] = uid_to_mixer_name[buid]
        if bname:
            folder_id_to_bus[fid] = bname
    return folder_id_to_name, folder_id_to_bus


def studiopro_to_mixer_session(
    song: songlib.SongSession,
    *,
    sample_rate: int | None = None,
    trim_plugin: str = TRIM_PLUGIN_INPUT_FX,
    apply_trim_gain: bool = True,
) -> StudioProMixerMap:
    """Convert a parsed ``songlib.SongSession`` into a DAW-agnostic ``MixerSession``."""
    uid_to_bus_id, name_to_bus_id, main_uids, folder_by_ch_uid = _index_studiopro_buses(song)
    vca_state = _compute_vca_chain_state(song)
    ctx = _SongMixerContext(
        folder_by_ch_uid=folder_by_ch_uid,
        uid_to_bus_id=uid_to_bus_id,
        name_to_bus_id=name_to_bus_id,
        main_uids=main_uids,
        vca_state=vca_state,
        trim_plugin=normalize_studiopro_trim_plugin(trim_plugin),
        apply_trim_gain=apply_trim_gain,
    )
    mixer_tracks: list[MixerTrack] = []
    uid_by_name: dict[str, str] = {}
    name_by_uid: dict[str, str] = {}
    bus_id_by_name: dict[str, str] = {}
    used_lc: set[str] = {"main", "master"}

    for ch in song.channels:
        if ch.kind not in (*_AUDIO_LEAF_KINDS, *_BUS_CHANNEL_KINDS, *_FX_CHANNEL_KINDS):
            continue
        trk, mname, in_bus = _channel_to_mixer_track(ch, len(mixer_tracks), ctx, used_lc)
        mixer_tracks.append(trk)
        if ch.uid:
            uid_by_name[mname] = ch.uid
            name_by_uid[ch.uid.lower()] = mname
        if in_bus:
            bus_id_by_name[mname] = in_bus

    main_ch = next((c for c in song.channels if c.kind == "AudioOutputChannel"), None)
    main_vol = float(main_ch.volume_db) if (main_ch and main_ch.volume_db is not None and math.isfinite(main_ch.volume_db)) else 0.0
    main_inserts = tuple(
        MixerInsert(ins.slot_index, ins.name, True, bool(ins.bypassed), ins.class_id or ins.plugin_format)
        for ins in (main_ch.inserts if main_ch else ())
        if not ins.post_fader
    )
    mixer_tracks.append(MixerTrack(
        name="Main",
        track_type="Master",
        format="Stereo",
        index=len(mixer_tracks),
        input_bus=None,
        input_is_bus=False,
        output_bus=STUDIOPRO_MAIN_BUS_ID,
        volume_db=main_vol,
        is_muted=bool(main_ch.muted) if main_ch else False,
        inserts=main_inserts,
    ))
    if main_ch and main_ch.uid:
        uid_by_name["Main"] = main_ch.uid
        name_by_uid[main_ch.uid.lower()] = "Main"

    folder_id_to_name, folder_id_to_bus = _map_assignable_folders_to_mixer(song, name_by_uid)
    donor = studiopro_donor_trim_info(ctx.trim_plugin)
    donor_map = {"Mono": donor, "Stereo": donor} if apply_trim_gain else None
    eff_sr = int(sample_rate) if (sample_rate and sample_rate > 0) else int(song.info.sample_rate or 48000)
    pan_law = float(song.info.pan_law_db) if song.info.pan_law_db is not None else STUDIOPRO_DEFAULT_PAN_LAW_DB
    return StudioProMixerMap(
        mixer=MixerSession(sample_rate=eff_sr, tracks=tuple(mixer_tracks), donor_trim_by_format=donor_map),
        channel_uid_by_name=uid_by_name,
        channel_name_by_uid=name_by_uid,
        bus_id_by_track_name=bus_id_by_name,
        folder_id_to_track_name=folder_id_to_name,
        folder_id_to_bus_name=folder_id_to_bus,
        pan_law_db=pan_law,
    )


def load_studiopro_leaf_audio(filepath: str, plan: TrackStagingPlan) -> LeafAudioInput | None:
    """Load audio samples for offline Fender Studio Pro Signal Flow simulation."""
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)
    except Exception as exc:
        log.warning("Could not read audio for Studio Pro signal flow (%s): %s", filepath, exc)
        return None
    return LeafAudioInput(
        samples=np.asarray(data, dtype=np.float32),
        samplerate=int(sr),
        clip_gain_db=plan.clip_gain_db,
        fader_db=plan.fader_db,
        baked_gain_db=plan.baked_gain_db,
        trim_gain_db=plan.trim_gain_db,
    )


def run_studiopro_signal_flow(
    mmap: StudioProMixerMap,
    session: SessionContext,
    leaf_entries: Mapping[str, tuple[str, TrackStagingPlan]],
    leaf_gains: Mapping[str, tuple[float, float, float, float]],
    opts: StudioProStageOptions,
    *,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``StudioProMixerMap``."""
    limits = studiopro_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_studiopro_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
    eff_stage = bool(opts.stage_bus_faders and session.gain_staging_enabled)
    allow_conv = eff_stage and (
        eff_mode == GAIN_MODE_CLIP_AND_FADER
        or (
            eff_mode == GAIN_MODE_TRIM_AND_FADER
            and effective_studiopro_insert_track_trim(eff_mode, opts.insert_track_trim)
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
            load_studiopro_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
        ),
        leaf_gains=dict(leaf_gains),
        bus_fader_overrides=opts.bus_fader_overrides,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
