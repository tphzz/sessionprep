"""Fender Studio Pro ``.song`` signal-flow DAG adapter, config schema, and staging resolver."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
import logging
import math
import os
import re
from typing import Any

import numpy as np
import soundfile as sf
import songlib
from songlib.constants import MIXTOOL_CLASS_ID
from songlib.lowlevel import db_from_gain, extract_xml_attr, find_balanced_blocks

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
    Slot1Inspection,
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
from .config_specs import (
    STUDIOPRO_TRIM_PLUGIN_LABELS as STUDIOPRO_TRIM_PLUGIN_LABELS,
    TRIM_PLUGIN_INPUT_FX as TRIM_PLUGIN_INPUT_FX,
    TRIM_PLUGIN_MIXTOOL as TRIM_PLUGIN_MIXTOOL,
    VALID_STUDIOPRO_TRIM_PLUGINS as VALID_STUDIOPRO_TRIM_PLUGINS,
    studiopro_core_config_params,
)
from .studiopro_audit import STUDIOPRO_DEFAULT_PAN_LAW_DB, STUDIOPRO_FADER_MAX_DB

log = logging.getLogger(__name__)

STUDIOPRO_FADER_MIN_DB = -144.0
STUDIOPRO_CLIP_GAIN_MIN_DB = -96.0
STUDIOPRO_CLIP_GAIN_MAX_DB = 24.0
STUDIOPRO_TRIM_MIN_DB = -24.0
STUDIOPRO_TRIM_MAX_DB = 24.0
STUDIOPRO_MAIN_BUS_ID = "__studiopro_main__"

VALID_STUDIOPRO_GAIN_MODES: tuple[str, ...] = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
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
_AUTO_PARAM_UID_RE = re.compile(r"param:///AudioMixer/(\{[0-9A-Fa-f-]+\})/")


def normalize_studiopro_gain_mode(value: str | None) -> str:
    """Normalize Fender Studio Pro track gain method or legacy gain-mode string."""
    method = normalize_track_gain_method(value, default=TRACK_GAIN_METHOD_CLIP)
    return GAIN_MODE_TRIM_AND_FADER if method == TRACK_GAIN_METHOD_TRIM else GAIN_MODE_CLIP_AND_FADER


def normalize_studiopro_trim_plugin(value: str | None) -> str:
    """Normalize Fender Studio Pro pre-insert trim mechanism (``input_fx`` | ``mixtool``)."""
    raw = (value or TRIM_PLUGIN_INPUT_FX).strip().lower()
    return raw if raw in VALID_STUDIOPRO_TRIM_PLUGINS else TRIM_PLUGIN_INPUT_FX


def studiopro_config_params() -> list[ParamSpec]:
    """Return Fender Studio Pro gain-staging, pre-insert trim, and cleanup ParamSpecs."""
    return studiopro_core_config_params()


def studiopro_strip_silence_config_params() -> list[ParamSpec]:
    """Return Fender Studio Pro non-destructive Strip Silence ParamSpecs."""
    return build_strip_silence_params("studiopro_strip_")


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
    link_template_vcas: bool = True
    fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB
    bus_fader_overrides: dict[str, float] | None = None
    bus_outlier_overrides: dict[str, bool] | None = None


@dataclass(frozen=True)
class StudioProFolderVcaBinding:
    """Validated mapping from an assignable Studio Pro folder to an unlinked template leaf VCA."""

    vca_uid: str
    vca_name: str
    vca_lookup_name: str = ""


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
    """Inspect Slot 1 pre-fader insert on *ch* for stock ``Mixtool`` (clean or dirty, active or disabled/bypassed)."""
    slot1 = next((ins for ins in ch.inserts if not ins.post_fader and ins.slot_index == 0), None)
    if slot1 is None:
        return None
    is_mixtool = (
        (slot1.class_id or "").upper() == MIXTOOL_CLASS_ID.upper()
        or slot1.name.strip().lower() == "mixtool"
    )
    if not is_mixtool:
        return None
    if slot1.preset_missing or not slot1.preset_path:
        return None
    params = slot1.parameters or {}
    clean = (not slot1.bypassed) and (not slot1.disabled)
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
            return None
    except (TypeError, ValueError):
        return None
    return TrimPluginInfo(
        plugin_id="studiopro:mixtool",
        plugin_name="Mixtool",
        gain_db=gain_db,
        min_db=STUDIOPRO_TRIM_MIN_DB,
        max_db=STUDIOPRO_TRIM_MAX_DB,
        is_active=not bool(slot1.disabled),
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
        return _resolve_studiopro_vca_ref(uid_ref, name_ref, vca_by_uid, vca_by_name)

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


def studiopro_vca_effective_state(
    song: songlib.SongSession,
    vca_uid: str,
    *,
    vca_chain_state: Mapping[str, tuple[float, bool]] | None = None,
) -> tuple[float, bool]:
    """Return cumulative ``(offset_db, muted)`` for a leaf track slaved to *vca_uid*."""
    target_lc = (vca_uid or "").strip().lower()
    if not target_lc:
        return 0.0, False
    vca = next((c for c in song.channels if c.kind in _VCA_CHANNEL_KINDS and c.uid and c.uid.lower() == target_lc), None)
    if vca is None:
        return 0.0, False
    chain = _compute_vca_chain_state(song) if vca_chain_state is None else vca_chain_state
    parent_db, parent_muted = chain.get(target_lc, (0.0, False))
    vdb = vca.volume_db
    if vca.muted or vdb is None or not math.isfinite(vdb) or vdb <= STUDIOPRO_FADER_MIN_DB or parent_muted:
        return 0.0, True
    return round(float(vdb) + float(parent_db), 4), False


@dataclass(frozen=True)
class _StudioProVcaIndex:
    ch_by_uid: Mapping[str, songlib.SongChannel]
    ch_by_name: Mapping[str, songlib.SongChannel]
    vca_by_uid: Mapping[str, songlib.SongChannel]
    vca_by_name: Mapping[str, songlib.SongChannel]
    vca_key_counts: Mapping[str, int]
    controlled_channels: Mapping[str, tuple[songlib.SongChannel, ...]]
    folder_child_ch_uids: Mapping[str, frozenset[str]]
    auto_vcas_by_folder: Mapping[str, tuple[str, ...]]


def _extract_studiopro_folder_auto_vcas(song_xml: str, vca_uids_lc: set[str]) -> dict[str, tuple[str, ...]]:
    """Map lowercase ``FolderTrack`` IDs to ordered unique VCA UIDs targeted by child ``AutomationTrack``s."""
    by_folder: dict[str, list[str]] = {}
    for s, e, ot in find_balanced_blocks(song_xml, "AutomationTrack"):
        pf = (extract_xml_attr(ot, "parentFolder") or "").strip().lower()
        if not pf:
            continue
        bucket = by_folder.setdefault(pf, [])
        for m in _AUTO_PARAM_UID_RE.finditer(song_xml[s:e]):
            uid_lc = m.group(1).lower()
            if uid_lc in vca_uids_lc and uid_lc not in bucket:
                bucket.append(uid_lc)
    return {k: tuple(v) for k, v in by_folder.items() if v}


def _resolve_studiopro_vca_ref(
    uid_ref: str | None,
    name_ref: str | None,
    vca_by_uid: Mapping[str, songlib.SongChannel],
    vca_by_name: Mapping[str, songlib.SongChannel],
) -> songlib.SongChannel | None:
    if uid_ref:
        hit = vca_by_uid.get(uid_ref.split("/", 1)[0].strip().lower())
        if hit is not None:
            return hit
    if name_ref:
        return vca_by_name.get(name_ref.strip().lower())
    return None


def _build_studiopro_vca_index(song: songlib.SongSession, song_xml: str | None) -> _StudioProVcaIndex:
    ch_by_uid: dict[str, songlib.SongChannel] = {}
    ch_by_name: dict[str, songlib.SongChannel] = {}
    vca_by_uid: dict[str, songlib.SongChannel] = {}
    vca_by_name: dict[str, songlib.SongChannel] = {}
    vca_key_counts: dict[str, int] = {}
    for ch in song.channels:
        if ch.uid:
            ch_by_uid[ch.uid.lower()] = ch
        for raw_k in (ch.label, ch.name):
            k = (raw_k or "").strip().lower()
            if k and ch.kind not in _VCA_CHANNEL_KINDS:
                ch_by_name.setdefault(k, ch)
        if ch.kind in _VCA_CHANNEL_KINDS and ch.uid:
            vca_by_uid[ch.uid.lower()] = ch
            keys = {(raw_k or "").strip().lower() for raw_k in (ch.label, ch.name) if (raw_k or "").strip()}
            for k in keys:
                vca_by_name.setdefault(k, ch)
                vca_key_counts[k] = vca_key_counts.get(k, 0) + 1

    controlled: dict[str, list[songlib.SongChannel]] = {}
    for ch in song.channels:
        if not (ch.vca_parent_id or ch.vca_parent):
            continue
        parent_vca = _resolve_studiopro_vca_ref(ch.vca_parent_id, ch.vca_parent, vca_by_uid, vca_by_name)
        if parent_vca is not None and parent_vca.uid:
            controlled.setdefault(parent_vca.uid.lower(), []).append(ch)

    child_ch: dict[str, set[str]] = {}
    for trk in song.tracks:
        if trk.tag in ("MediaTrack", "SynthTrack", "InstrumentTrack") and trk.parent_folder_id and trk.channel_id:
            child_ch.setdefault(trk.parent_folder_id.lower(), set()).add(trk.channel_id.lower())

    auto_vcas = _extract_studiopro_folder_auto_vcas(song_xml, set(vca_by_uid)) if song_xml else {}
    return _StudioProVcaIndex(
        ch_by_uid=ch_by_uid,
        ch_by_name=ch_by_name,
        vca_by_uid=vca_by_uid,
        vca_by_name=vca_by_name,
        vca_key_counts=vca_key_counts,
        controlled_channels={k: tuple(v) for k, v in controlled.items()},
        folder_child_ch_uids={k: frozenset(v) for k, v in child_ch.items()},
        auto_vcas_by_folder=auto_vcas,
    )


def _studiopro_vca_ancestors(start_uid_lc: str, idx: _StudioProVcaIndex) -> set[str]:
    ancestors: set[str] = set()
    cur = idx.vca_by_uid.get(start_uid_lc)
    while cur is not None and cur.uid:
        uid_lc = cur.uid.lower()
        if uid_lc in ancestors:
            break
        ancestors.add(uid_lc)
        cur = _resolve_studiopro_vca_ref(cur.vca_parent_id, cur.vca_parent, idx.vca_by_uid, idx.vca_by_name)
    return ancestors


def _studiopro_bus_chain_vca_uids(start_bus_uid_lc: str, idx: _StudioProVcaIndex) -> set[str]:
    vcas: set[str] = set()
    visited: set[str] = set()
    cur = idx.ch_by_uid.get(start_bus_uid_lc)
    while cur is not None and cur.uid:
        uid_lc = cur.uid.lower()
        if uid_lc in visited or cur.kind == "AudioOutputChannel":
            break
        visited.add(uid_lc)
        v_parent = _resolve_studiopro_vca_ref(cur.vca_parent_id, cur.vca_parent, idx.vca_by_uid, idx.vca_by_name)
        if v_parent is not None and v_parent.uid:
            vcas.update(_studiopro_vca_ancestors(v_parent.uid.lower(), idx))
        nxt: songlib.SongChannel | None = None
        if cur.output_id:
            nxt = idx.ch_by_uid.get(cur.output_id.split("/", 1)[0].strip().lower())
        if nxt is None and cur.output_name:
            nxt = idx.ch_by_name.get(cur.output_name.strip().lower())
        cur = nxt
    return vcas


def _studiopro_candidate_vca(fdict: Mapping[str, Any], idx: _StudioProVcaIndex) -> songlib.SongChannel | None:
    tid_lc = str(fdict.get("track_id") or "").strip().lower()
    if tid_lc:
        auto_cands = idx.auto_vcas_by_folder.get(tid_lc, ())
        if len(auto_cands) == 1:
            return idx.vca_by_uid.get(auto_cands[0])
        if len(auto_cands) > 1:
            return None
    fname_lc = str(fdict.get("name") or "").strip().lower()
    if not fname_lc:
        return None
    for pat in (f"{fname_lc}-vca", f"{fname_lc} vca", f"{fname_lc}_vca"):
        if idx.vca_key_counts.get(pat, 0) == 1 and pat in idx.vca_by_name:
            return idx.vca_by_name[pat]
    return None


def discover_studiopro_folder_vcas(
    song: songlib.SongSession,
    song_xml: str | None = None,
    *,
    auto_route_folders: bool = True,
) -> dict[str, StudioProFolderVcaBinding]:
    """Pair assignable Studio Pro folders with clean, unlinked template leaf VCA channels."""
    idx = _build_studiopro_vca_index(song, song_xml)
    if not idx.vca_by_uid:
        return {}
    bindings: dict[str, StudioProFolderVcaBinding] = {}
    claimed_uids: set[str] = set()
    for fdict in collect_studiopro_assignable_folders(song):
        vca = _studiopro_candidate_vca(fdict, idx)
        if vca is None or not vca.uid:
            continue
        v_uid_lc = vca.uid.lower()
        if v_uid_lc in claimed_uids:
            continue
        raw_vca_name = vca.label if (vca.label or "").strip() else (vca.name or "")
        vca_name = raw_vca_name.strip()
        if not vca_name or idx.vca_key_counts.get(vca_name.lower(), 0) != 1:
            continue
        tid_lc = str(fdict.get("track_id") or "").strip().lower()
        folder_children = idx.folder_child_ch_uids.get(tid_lc, frozenset())
        existing = idx.controlled_channels.get(v_uid_lc, ())
        if any(
            (ch.kind not in _AUDIO_LEAF_KINDS) or ((ch.uid or "").lower() not in folder_children)
            for ch in existing
        ):
            continue
        bus_uid_lc = str(fdict.get("bus_channel_uid") or "").strip().lower()
        if auto_route_folders and bus_uid_lc:
            if _studiopro_vca_ancestors(v_uid_lc, idx) & _studiopro_bus_chain_vca_uids(bus_uid_lc, idx):
                continue
        claimed_uids.add(v_uid_lc)
        bindings[str(fdict["id"])] = StudioProFolderVcaBinding(
            vca_uid=vca.uid, vca_name=vca_name, vca_lookup_name=raw_vca_name,
        )
    return bindings


def collect_studiopro_assignable_folders(
    song: songlib.SongSession,
    *,
    preserve_bus_ids: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Return assignable Folder Tracks, falling back to standalone Group Buses when folderless or preserved."""
    ch_by_uid = {ch.uid.lower(): ch for ch in song.channels if ch.uid}
    folder_tracks = [t for t in song.tracks if t.tag == "FolderTrack"]
    folder_by_tid = {t.track_id.lower(): t for t in folder_tracks if t.track_id}
    preserved = frozenset(preserve_bus_ids)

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

    include_all_buses = not folders
    if include_all_buses or preserved:
        for ch in song.channels:
            if ch.kind not in _BUS_CHANNEL_KINDS:
                continue
            if ch.uid and ch.uid.lower() in bound_bus_uids:
                continue
            bid = f"bus:{ch.uid or ch.index}"
            if not include_all_buses and bid not in preserved:
                continue
            bname = (ch.label or ch.name or f"Bus {ch.index + 1}").strip()
            folders.append({
                "id": bid,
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


def _channel_slot1_trim_and_inspection(
    ch: songlib.SongChannel,
    ttype: str,
    *,
    trim_plugin: str,
    apply_trim_gain: bool,
) -> tuple[TrimPluginInfo | None, Slot1Inspection | None]:
    if not apply_trim_gain or ttype not in ("RoutingFolder", "Aux"):
        return None, None
    norm_trim = normalize_studiopro_trim_plugin(trim_plugin)
    if norm_trim == TRIM_PLUGIN_INPUT_FX:
        raw_in = (
            float(ch.input_gain_db)
            if (ch.input_gain_db is not None and math.isfinite(ch.input_gain_db))
            else 0.0
        )
        info = TrimPluginInfo(
            plugin_id="studiopro:input_fx",
            plugin_name="Channel Input Trim",
            gain_db=round(raw_in, 4),
            min_db=STUDIOPRO_TRIM_MIN_DB,
            max_db=STUDIOPRO_TRIM_MAX_DB,
            is_active=True,
            is_bypassed=False,
            is_clean_donor=True,
            precision_decimals=1,
            pre_slot_a=True,
        )
        return info, Slot1Inspection(
            status="native_pre_slot_a",
            plugin_id=info.plugin_id,
            plugin_name=info.plugin_name,
            trim_info=info,
        )
    mixtool_info = inspect_studiopro_slot1_mixtool(ch)
    if mixtool_info is not None:
        return mixtool_info, Slot1Inspection(
            status="supported_trim",
            plugin_id=mixtool_info.plugin_id,
            plugin_name=mixtool_info.plugin_name,
            trim_info=mixtool_info,
        )
    slot1 = next((ins for ins in ch.inserts if not ins.post_fader and ins.slot_index == 0), None)
    if slot1 is None:
        return None, Slot1Inspection(status="empty")
    is_mixtool = (
        (slot1.class_id or "").upper() == MIXTOOL_CLASS_ID.upper()
        or slot1.name.strip().lower() == "mixtool"
    )
    if is_mixtool:
        return None, Slot1Inspection(
            status="unpatchable_trim",
            plugin_id="studiopro:mixtool",
            plugin_name="Mixtool",
            detail_reason="Mixtool preset file is missing or unreadable in the .song archive",
        )
    return None, Slot1Inspection(
        status="occupied_other",
        plugin_id=slot1.class_id or slot1.plugin_format,
        plugin_name=slot1.name or slot1.class_id or "unknown plugin",
    )


def studiopro_trim_policy(
    trim_plugin: str,
    *,
    apply_trim_gain: bool = True,
) -> TrimPolicyConfig | None:
    """Build the shared :class:`TrimPolicyConfig` for Fender Studio Pro."""
    if not apply_trim_gain:
        return None
    norm = normalize_studiopro_trim_plugin(trim_plugin)
    donor = studiopro_donor_trim_info(norm)
    dmap = {"Mono": donor, "Stereo": donor}
    if norm == TRIM_PLUGIN_INPUT_FX:
        return TrimPolicyConfig(
            preferred_plugin_id=donor.plugin_id,
            preferred_plugin_label=donor.plugin_name,
            slot_label="InputFX",
            next_slot_label="Slot 1",
            pre_slot_a=True,
            donor_by_format=dmap,
        )
    return TrimPolicyConfig(
        preferred_plugin_id=donor.plugin_id,
        preferred_plugin_label=donor.plugin_name,
        slot_label="Slot 1",
        next_slot_label="Slot 2",
        pre_slot_a=False,
        donor_by_format=dmap,
        alternative_hint="switch Pre-Insert Trim to 'Channel Input Trim (InputFX)'",
    )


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
            is_active=not bool(ins.disabled),
            is_bypassed=bool(ins.bypassed),
            plugin_identifier=ins.class_id or ins.plugin_format,
        )
        for ins in ch.inserts
        if not ins.post_fader
    )
    slot1, slot1_insp = _channel_slot1_trim_and_inspection(
        ch, ttype, trim_plugin=ctx.trim_plugin, apply_trim_gain=ctx.apply_trim_gain,
    )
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
        slot_a_inspection=slot1_insp,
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
    # Preserve lookup for legacy saved .spsession assignments targeting standalone bus:* IDs.
    for ch in song.channels:
        if ch.kind not in _BUS_CHANNEL_KINDS:
            continue
        bid = f"bus:{ch.uid or ch.index}"
        if ch.uid and ch.uid.lower() in uid_to_mixer_name:
            folder_id_to_name.setdefault(bid, uid_to_mixer_name[ch.uid.lower()])
        bname = (ch.label or ch.name or "").strip()
        if bname:
            folder_id_to_bus.setdefault(bid, bname)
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
        MixerInsert(ins.slot_index, ins.name, not bool(ins.disabled), bool(ins.bypassed), ins.class_id or ins.plugin_format)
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
    policy = studiopro_trim_policy(ctx.trim_plugin, apply_trim_gain=apply_trim_gain)
    eff_sr = int(sample_rate) if (sample_rate and sample_rate > 0) else int(song.info.sample_rate or 48000)
    pan_law = float(song.info.pan_law_db) if song.info.pan_law_db is not None else STUDIOPRO_DEFAULT_PAN_LAW_DB
    return StudioProMixerMap(
        mixer=MixerSession(
            sample_rate=eff_sr,
            tracks=tuple(mixer_tracks),
            donor_trim_by_format=donor_map,
            trim_policy=policy,
        ),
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
    leaf_tracks: Mapping[str, TrackContext] | None = None,
    strict_slot_a: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``StudioProMixerMap``."""
    limits = studiopro_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_studiopro_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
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
            load_studiopro_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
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
