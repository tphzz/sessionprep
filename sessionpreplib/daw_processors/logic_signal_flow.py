"""Logic Pro ``.logicx`` signal-flow DAG adapter, config schema, and staging resolver."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import logging
import math
import os
import struct
from typing import Any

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
    LOGIC_DEFAULT_PAN_LAW_DB as LOGIC_DEFAULT_PAN_LAW_DB,
    logic_core_config_params,
)
from .logic_audit import LogicPanLaw, read_logic_pan_law

log = logging.getLogger(__name__)

LOGIC_FADER_MIN_DB = -96.0
LOGIC_FADER_MAX_DB = 6.0
LOGIC_GAIN_PLUGIN_MIN_DB = -96.0
LOGIC_GAIN_PLUGIN_MAX_DB = 24.0
LOGIC_REGION_GAIN_MIN_DB = -30.0
LOGIC_REGION_GAIN_MAX_DB = 30.0
LOGIC_REGION_GAIN_STEP_DB = 0.1
LOGIC_STEREO_OUT_BUS_ID = "__logic_stereo_out__"
LOGIC_GAIN_PLUGIN_NAME = "Utility -> Gain"
_LOGIC_GAIN_TYPE_ID = 183
_LOGIC_GAIN_VARIANT = 815
_LOGIC_GAIN_FLOAT_COUNT = 10
_LOGIC_GAIN_INDEX_GAIN = 5
_LOGIC_GAIN_INDEX_OPAQUE = 0

VALID_LOGIC_GAIN_MODES = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    GAIN_MODE_NONE,
)

REGION_GAIN_LOGIC_MODES = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})

_NEUTRAL_GAIN_FLOATS_CACHE: tuple[float, ...] | None = None


def normalize_logic_gain_mode(value: str | None) -> str:
    """Normalize Logic Pro track gain method or legacy gain-mode string (accepting ``region_gain_*`` aliases)."""
    method = normalize_track_gain_method(value, default=TRACK_GAIN_METHOD_CLIP)
    return GAIN_MODE_TRIM_AND_FADER if method == TRACK_GAIN_METHOD_TRIM else GAIN_MODE_CLIP_AND_FADER


def logic_config_params() -> list[ParamSpec]:
    """Return Logic Pro gain-staging, Utility -> Gain, and stack cleanup ParamSpecs."""
    return logic_core_config_params()


def logic_strip_silence_config_params() -> list[ParamSpec]:
    """Return Logic Pro non-destructive Strip Silence ParamSpecs."""
    return build_strip_silence_params("logic_strip_")


def logic_host_limits(fader_ceiling_db: float = LOGIC_FADER_MAX_DB) -> HostGainLimits:
    """Build Logic Pro ``HostGainLimits`` with per-template fader ceiling."""
    ceiling = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else LOGIC_FADER_MAX_DB
    return HostGainLimits(
        fader_min_db=LOGIC_FADER_MIN_DB,
        fader_max_db=max(0.0, min(LOGIC_FADER_MAX_DB, ceiling)),
        clip_gain_min_db=LOGIC_REGION_GAIN_MIN_DB,
        clip_gain_max_db=LOGIC_REGION_GAIN_MAX_DB,
        leaf_trim_min_db=LOGIC_GAIN_PLUGIN_MIN_DB,
        leaf_trim_max_db=LOGIC_GAIN_PLUGIN_MAX_DB,
        leaf_shift_floor_db=-96.0,
        parallel_inf_db=-95.0,
    )


def logic_donor_trim_info() -> TrimPluginInfo:
    """Return the built-in Apple Utility -> Gain Slot 1 trim capability descriptor."""
    return TrimPluginInfo(
        plugin_id="logic:gain:183",
        plugin_name=LOGIC_GAIN_PLUGIN_NAME,
        gain_db=0.0,
        min_db=LOGIC_GAIN_PLUGIN_MIN_DB,
        max_db=LOGIC_GAIN_PLUGIN_MAX_DB,
        is_active=True,
        is_bypassed=False,
        is_clean_donor=True,
        precision_decimals=1,
    )


def _opt_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _is_active_norm_track(session: SessionContext, track: TrackContext) -> bool:
    """Return True when *track* actively participates in Peak-Capped RMS normalization."""
    from ..audio_utils import INACTIVE_NORMALIZATION_CLASSIFICATIONS

    if not bool(session.config.get("bimodal_normalize_enabled", True)):
        return False
    if track.status != "OK" or "bimodal_normalize" in track.processor_skip:
        return False
    pr = track.processor_results.get("bimodal_normalize")
    return pr is not None and not pr.error and pr.classification not in INACTIVE_NORMALIZATION_CLASSIFICATIONS


def _quantize_logic_rg(val: float, *, mode: str = "nearest") -> float:
    """Quantize *val* to Logic Pro's 0.1 dB Region Gain grid within ``[-30.0, +30.0] dB``."""
    if not math.isfinite(val):
        return 0.0
    scaled = float(val) * 10.0
    if mode == "floor":
        tenths = math.floor(scaled + 1e-9)
    elif mode == "ceil":
        tenths = math.ceil(scaled - 1e-9)
    else:
        tenths = round(scaled)
    lo = int(round(LOGIC_REGION_GAIN_MIN_DB * 10.0))
    hi = int(round(LOGIC_REGION_GAIN_MAX_DB * 10.0))
    return round(max(lo, min(hi, tenths)) / 10.0, 1) + 0.0


def _rg_cap_from_levels(
    det_pk: float | None,
    src_tp: float | None,
    det_rms: float | None,
    *,
    tgt_pk: float,
    tgt_rms: float,
    tp_missing: bool = False,
) -> float:
    from ..processors.peak_capped_rms import TRUE_PEAK_CHECK_THRESHOLD_DB

    caps: list[float] = [0.0]
    if det_pk is not None:
        if src_tp is not None and not tp_missing:
            caps.append(min(-2.0, tgt_pk + 4.0) - det_pk)
            caps.append(-1.0 - src_tp)
        else:
            caps.append(min(TRUE_PEAK_CHECK_THRESHOLD_DB, tgt_pk + 0.5) - det_pk)
            if src_tp is not None:
                caps.append(-1.0 - src_tp)
    if det_rms is not None:
        caps.append((tgt_rms + 3.0) - det_rms)
    return _quantize_logic_rg(min(caps), mode="floor")


def _single_track_relaxed_rg_cap(track: TrackContext, *, require_relaxed: bool = True) -> float | None:
    """Return strict 0.1 dB Region Gain upper bound for one track, else None."""
    pr = track.processor_results.get("bimodal_normalize")
    if pr is None or pr.classification in ("Silent", "Error", "Unknown"):
        return None
    data = pr.data if isinstance(pr.data, Mapping) else {}
    relaxed = _opt_finite_float(data.get("outlier_relaxed_db")) or 0.0
    if require_relaxed and relaxed <= 1e-9:
        return None
    tgt_pk = _opt_finite_float(data.get("target_peak"))
    tgt_rms = _opt_finite_float(data.get("target_rms"))
    return _rg_cap_from_levels(
        _opt_finite_float(data.get("detected_peak_db")),
        _opt_finite_float(data.get("source_true_peak_db")),
        _opt_finite_float(data.get("detected_rms_db")),
        tgt_pk=-6.0 if tgt_pk is None else tgt_pk,
        tgt_rms=-18.0 if tgt_rms is None else tgt_rms,
    )


def _resolve_logic_rg_active_members(
    session: SessionContext,
    track: TrackContext,
    by_name: Mapping[str, TrackContext],
    entry: Any,
    *,
    is_output_track: bool,
) -> list[TrackContext]:
    """Resolve live active normalization source tracks for *track* (avoiding stale output_tracks metadata)."""
    if is_output_track:
        live_sources: list[TrackContext] = []
        seen_src: set[int] = set()
        if entry is not None:
            for s in (getattr(entry, "sources", None) or ()):
                st = by_name.get(getattr(s, "input_filename", ""))
                if st is not None and id(st) not in seen_src:
                    seen_src.add(id(st))
                    live_sources.append(st)
        elif track.filename in by_name:
            live_sources.append(by_name[track.filename])
        if live_sources:
            return [st for st in live_sources if _is_active_norm_track(session, st)]
    return [track] if _is_active_norm_track(session, track) else []


def _logic_relaxed_rg_cap(session: SessionContext, track: TrackContext) -> float | None:
    """Return shared minimum 0.1 dB Region Gain cap across active *track*, routed outputs, and linked siblings."""
    from ..gain_staging import compute_routed_channel_envelopes, entry_needs_routed_envelope

    if not _is_active_norm_track(session, track):
        return None
    by_name = {t.filename: t for t in session.tracks if t.status == "OK"}
    is_output_track = any(ot is track for ot in (session.output_tracks or ()))
    topo_entries = getattr(getattr(session, "topology", None), "entries", None) or ()
    entry = (
        next((e for e in topo_entries if getattr(e, "output_filename", None) == track.filename), None)
        if is_output_track
        else None
    )
    active_members = _resolve_logic_rg_active_members(
        session, track, by_name, entry, is_output_track=is_output_track,
    )
    if not active_members:
        return None

    linked_groups = session.config.get("_gain_linked_groups")
    active_groups = {
        m.group for m in active_members
        if m.group and (linked_groups is None or m.group in linked_groups)
    }
    linked_siblings: list[TrackContext] = []
    seen_ids = {id(m) for m in active_members}
    if active_groups:
        for sibling in session.tracks:
            if id(sibling) not in seen_ids and sibling.group in active_groups and _is_active_norm_track(session, sibling):
                seen_ids.add(id(sibling))
                linked_siblings.append(sibling)

    any_relaxed = any(
        (_opt_finite_float((pr.data if isinstance(pr.data, Mapping) else {}).get("outlier_relaxed_db")) or 0.0) > 1e-9
        for m in (*active_members, *linked_siblings)
        for pr in (m.processor_results.get("bimodal_normalize"),)
        if pr is not None
    )
    if not any_relaxed:
        return None

    caps: list[float] = []
    if entry is not None and entry_needs_routed_envelope(entry):
        pr = track.processor_results.get("bimodal_normalize")
        data = pr.data if (pr is not None and isinstance(pr.data, Mapping)) else {}
        tgt_pk = _opt_finite_float(data.get("target_peak"))
        tgt_rms = _opt_finite_float(data.get("target_rms"))
        for env in compute_routed_channel_envelopes(entry, by_name):
            caps.append(_rg_cap_from_levels(
                env.peak_db, env.true_peak_db, env.rms_db,
                tgt_pk=-6.0 if tgt_pk is None else tgt_pk,
                tgt_rms=-18.0 if tgt_rms is None else tgt_rms,
                tp_missing=env.true_peak_missing,
            ))
        for sib in linked_siblings:
            c = _single_track_relaxed_rg_cap(sib, require_relaxed=False)
            if c is not None:
                caps.append(c)
    else:
        for m in (*active_members, *linked_siblings):
            c = _single_track_relaxed_rg_cap(m, require_relaxed=False)
            if c is not None:
                caps.append(c)
    return min(caps) if caps else None


def _resolve_logic_region_gain_plan(
    session: SessionContext,
    track: TrackContext,
    plan: TrackStagingPlan,
    eff_mode: str,
    limits: HostGainLimits,
) -> TrackStagingPlan:
    safe_cap = _logic_relaxed_rg_cap(session, track)
    upper = safe_cap if safe_cap is not None else LOGIC_REGION_GAIN_MAX_DB
    q_rg = min(upper, _quantize_logic_rg(plan.clip_gain_db))
    if eff_mode == GAIN_MODE_CLIP_AND_FADER:
        target_net = plan.clip_gain_db + plan.fader_db
        raw_fader = target_net - q_rg
        if raw_fader > limits.fader_max_db:
            needed = _quantize_logic_rg(target_net - limits.fader_max_db, mode="ceil")
            q_rg = min(upper, needed)
            raw_fader = target_net - q_rg
        elif raw_fader < limits.fader_min_db:
            q_rg = min(upper, _quantize_logic_rg(target_net - limits.fader_min_db, mode="floor"))
            raw_fader = target_net - q_rg
        fader = round(max(limits.fader_min_db, min(limits.fader_max_db, raw_fader)), 4)
    else:
        fader = 0.0
    return TrackStagingPlan(
        filepath=plan.filepath,
        clip_gain_db=q_rg + 0.0,
        trim_gain_db=0.0,
        fader_db=fader + 0.0,
        baked_gain_db=plan.baked_gain_db,
        prepared_fader_db=plan.prepared_fader_db,
    )


def resolve_logic_track_staging(
    session: SessionContext,
    track: TrackContext,
    *,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = LOGIC_FADER_MAX_DB,
) -> TrackStagingPlan:
    """Resolve transfer media path and Logic Pro Region Gain / Slot 1 Gain / Fader plan.

    In Region Gain modes (``clip_gain_and_fader`` / ``clip_gain_unity``), Logic Pro stores
    Region Gain in 0.1 dB steps (``-30.0..+30.0 dB``). Preserves session-level rebalance
    shifts and named anchors in ``plan.fader_db`` by absorbing only the quantization residual
    and bounding pre-insert gain whenever the fader would otherwise exceed host limits, while
    guaranteeing relaxed outliers never round up past pre-insert peak/true-peak safety ceilings.
    """
    eff_mode = resolve_effective_gain_mode(
        normalize_logic_gain_mode(gain_mode),
        gain_staging_mode=session.effective_gain_staging_mode(),
    )
    limits = logic_host_limits(fader_ceiling_db)
    plan = resolve_track_staging(session, track, eff_mode, limits=limits)
    if eff_mode in REGION_GAIN_LOGIC_MODES and abs(plan.baked_gain_db) < 1e-9:
        return _resolve_logic_region_gain_plan(session, track, plan, eff_mode, limits)
    if not apply_trim_gain and abs(plan.baked_gain_db) < 1e-9 and abs(plan.trim_gain_db) > 1e-9:
        return TrackStagingPlan(
            filepath=plan.filepath,
            clip_gain_db=0.0,
            trim_gain_db=0.0,
            fader_db=0.0,
            baked_gain_db=plan.baked_gain_db,
            prepared_fader_db=plan.prepared_fader_db,
        )
    if eff_mode == GAIN_MODE_TRIM_AND_FADER and abs(plan.baked_gain_db) < 1e-9:
        target_net = plan.trim_gain_db + plan.fader_db
        trim, fader = plan.trim_gain_db, plan.fader_db
        if fader > limits.fader_max_db:
            trim = max(limits.leaf_trim_min_db, min(limits.leaf_trim_max_db, target_net - limits.fader_max_db))
            fader = max(limits.fader_min_db, min(limits.fader_max_db, target_net - trim))
        elif fader < limits.fader_min_db:
            trim = max(limits.leaf_trim_min_db, min(limits.leaf_trim_max_db, target_net - limits.fader_min_db))
            fader = max(limits.fader_min_db, min(limits.fader_max_db, target_net - trim))
        return TrackStagingPlan(
            filepath=plan.filepath,
            clip_gain_db=0.0,
            trim_gain_db=round(trim, 4) + 0.0,
            fader_db=round(fader, 4) + 0.0,
            baked_gain_db=plan.baked_gain_db,
            prepared_fader_db=plan.prepared_fader_db,
        )
    return plan


def resolve_logic_track_strip(
    session: SessionContext,
    entry_id: str,
    group_name: str,
    *,
    scope: str,
    base_params: StripSilenceParams,
    strip_overrides: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective Strip Silence settings for one Logic Pro transfer track."""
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
class LogicStageOptions:
    """Bundled Logic Pro gain-staging, Slot 1 Utility -> Gain, and Signal Flow solver options."""

    gain_mode: str = GAIN_MODE_CLIP_AND_FADER
    insert_track_trim: bool = False
    apply_trim_gain: bool = True
    stage_bus_faders: bool = True
    pan_law_db: float = LOGIC_DEFAULT_PAN_LAW_DB
    hide_unused_stacks: bool = True
    apply_track_colors: bool = True
    fader_ceiling_db: float = LOGIC_FADER_MAX_DB
    bus_fader_overrides: dict[str, float] | None = None
    bus_outlier_overrides: dict[str, bool] | None = None


@dataclass
class LogicMixerMap:
    """Mapping between a Logic Pro ``ProjectData`` image and its extracted ``MixerSession``."""

    mixer: MixerSession
    owner_by_track_name: dict[str, int] = field(default_factory=dict)
    object_id_by_track_name: dict[str, int] = field(default_factory=dict)
    bus_id_by_track_name: dict[str, str] = field(default_factory=dict)
    owner_to_track_name: dict[int, str] = field(default_factory=dict)
    folder_id_to_track_name: dict[str, str] = field(default_factory=dict)
    folder_vca_by_id: dict[str, tuple[float, bool]] = field(default_factory=dict)
    pan_law: LogicPanLaw | None = None


def _neutral_gain_donor_floats() -> tuple[float, ...]:
    global _NEUTRAL_GAIN_FLOATS_CACHE
    if _NEUTRAL_GAIN_FLOATS_CACHE is not None:
        return _NEUTRAL_GAIN_FLOATS_CACHE
    try:
        from logicxkit.logic._binary import find_blocks
        from logicxkit.logic.services.mixer.plugin_library import find_donor, load_library
        from logicxkit.utils.data import data_dirs

        donors = load_library(data_dirs("donors"))
        donor = find_donor(donors, "Gain", width=2, version=5)
        blocks = find_blocks(donor.raw)
        if blocks:
            off = blocks[0][0] + 12
            vals = struct.unpack_from(f"<{_LOGIC_GAIN_FLOAT_COUNT}f", donor.raw, off)
            _NEUTRAL_GAIN_FLOATS_CACHE = tuple(float(v) for v in vals)
            return _NEUTRAL_GAIN_FLOATS_CACHE
    except Exception:
        pass
    return ()


def inspect_logic_slot1_gain(
    data: bytes,
    owner: int,
    *,
    automated_slot1_objects: set[int] | None = None,
    object_id: int | None = None,
) -> TrimPluginInfo | None:
    """Inspect Slot 1 on *owner* for a clean Apple ``Utility -> Gain`` insert.

    Returns ``None`` if Slot 1 is empty or holds another plugin. Marks ``is_clean_donor=False``
    if bypassed, automated on Slot 1, non-zero Balance, or any unmapped switch (Phase Left/Right,
    Swap L/R, Make Mono) differs from the neutral donor block.
    """
    from logicxkit.logic.services.mixer.plugin_params import decode_payload, load_tables
    from logicxkit.logic.services.mixer.plugins import plugin_identity
    from logicxkit.logic.services.mixer.slots import slot_bypassed
    from logicxkit.logic.services.mixer.transplant import slot_at
    from logicxkit.logic.services.stream.stream import HEADER

    rec = slot_at(data, owner, 1)
    if rec is None:
        return None
    payload = rec.raw[HEADER:]
    ident = plugin_identity(payload)
    if ident != ("native", _LOGIC_GAIN_TYPE_ID):
        return None
    tables = load_tables()
    table = tables.get((_LOGIC_GAIN_TYPE_ID, _LOGIC_GAIN_VARIANT)) or tables.get(_LOGIC_GAIN_TYPE_ID)
    if table is None:
        return None
    try:
        decoded = decode_payload(table, payload)
    except Exception:
        return None
    raw_gain = decoded.get("Gain")
    if not isinstance(raw_gain, (int, float)) or not math.isfinite(float(raw_gain)):
        return None
    raw_bal = decoded.get("Balance", 0.0)
    bal_clean = isinstance(raw_bal, (int, float)) and abs(float(raw_bal)) < 1e-3
    bypassed = bool(slot_bypassed(rec.raw))
    automated = object_id is not None and bool(automated_slot1_objects and object_id in automated_slot1_objects)
    switches_clean = _gain_switches_neutral(payload)
    clean = (not bypassed) and (not automated) and bal_clean and switches_clean
    return TrimPluginInfo(
        plugin_id="logic:gain:183",
        plugin_name=LOGIC_GAIN_PLUGIN_NAME,
        gain_db=round(float(raw_gain), 4),
        min_db=LOGIC_GAIN_PLUGIN_MIN_DB,
        max_db=LOGIC_GAIN_PLUGIN_MAX_DB,
        is_active=True,
        is_bypassed=bypassed,
        is_clean_donor=clean,
        precision_decimals=1,
    )


def _gain_switches_neutral(payload: bytes) -> bool:
    """Verify non-Gain float words (Balance, Phase L/R, Swap L/R, Make Mono) match neutral donor."""
    from logicxkit.logic._binary import find_blocks

    ref = _neutral_gain_donor_floats()
    if not ref:
        return False
    blocks = find_blocks(payload)
    if not blocks:
        return False
    off = blocks[0][0] + 12
    if off + _LOGIC_GAIN_FLOAT_COUNT * 4 > len(payload):
        return False
    cur = struct.unpack_from(f"<{_LOGIC_GAIN_FLOAT_COUNT}f", payload, off)
    for idx in range(_LOGIC_GAIN_FLOAT_COUNT):
        if idx in (_LOGIC_GAIN_INDEX_OPAQUE, _LOGIC_GAIN_INDEX_GAIN):
            continue
        if not math.isfinite(cur[idx]) or abs(cur[idx] - ref[idx]) > 1e-4:
            return False
    return True


def _automated_slot1_objects(data: bytes) -> set[int]:
    """Return ``track_object`` IDs that carry automation targeting insert Slot 1."""
    from logicxkit.logic.services.regions.automation import read_automation

    result: set[int] = set()
    try:
        autos = read_automation(data)
    except Exception:
        return result
    for auto in autos:
        for lane in auto.lanes:
            if lane.slot == 1 and lane.points:
                result.add(int(auto.track_object))
                break
    return result


def _channel_inserts_for_owner(data: bytes, owner: int) -> tuple[MixerInsert, ...]:
    from logicxkit.logic.services.mixer.plugins import plugin_identity
    from logicxkit.logic.services.mixer.slots import slot_bypassed
    from logicxkit.logic.services.mixer.transplant import channel_slots, slot_position
    from logicxkit.logic.services.stream.stream import HEADER

    inserts: list[MixerInsert] = []
    for rec in channel_slots(data, owner):
        pos = slot_position(data, rec)
        ident = plugin_identity(rec.raw[HEADER:])
        if ident == ("native", _LOGIC_GAIN_TYPE_ID):
            pname = LOGIC_GAIN_PLUGIN_NAME
        else:
            pname = str(ident[-1]) if isinstance(ident, tuple) and ident else (str(ident) if ident else f"Slot {pos}")
        inserts.append(
            MixerInsert(
                slot_index=max(0, pos - 1),
                plugin_name=pname,
                is_active=True,
                is_bypassed=bool(slot_bypassed(rec.raw)),
                plugin_identifier=str(ident) if ident else "",
            )
        )
    return tuple(inserts)


def _unique_name(base: str, used_lc: set[str], fallback: str) -> str:
    clean = (base or "").strip() or fallback
    if clean.lower() in ("stereo out", "output 1-2", "master"):
        clean = f"{clean} ({fallback})"
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
    return cand


def _resolve_output_bus(
    out_label: str | None,
    bus_label_to_id: Mapping[str, str],
) -> str | None:
    if not out_label:
        return None
    if out_label in ("Output 1-2", "Stereo Out"):
        return LOGIC_STEREO_OUT_BUS_ID
    return bus_label_to_id.get(out_label)


def _build_sends_for_owner(
    owner_sends: list[Any],
    bus_label_to_id: Mapping[str, str],
) -> tuple[MixerSend, ...]:
    from logicxkit.logic.services.mixer.levels import position_db

    out: list[MixerSend] = []
    for idx, snd in enumerate(owner_sends, 1):
        dst_id = bus_label_to_id.get(f"Bus {snd.bus}")
        if not dst_id:
            continue
        lvl_db = position_db(float(snd.level_exact)) if snd.level_exact > 0 else None
        out.append(
            MixerSend(
                destination_bus=dst_id,
                slot=f"Send {idx}",
                volume_db=lvl_db if lvl_db is not None else -144.0,
                is_muted=bool(snd.bypassed),
                is_pre_fader=str(snd.mode).lower().startswith("pre"),
            )
        )
    return tuple(out)


def _parse_logic_levels(level_entry: Mapping[str, Any] | None, *, fmt: str) -> tuple[float, float | None, bool]:
    if not level_entry:
        return 0.0, (0.0 if fmt == "Mono" else None), False
    fdb = level_entry.get("fader_db")
    vol_db = float(fdb) if isinstance(fdb, (int, float)) and math.isfinite(float(fdb)) else -144.0
    muted = bool(level_entry.get("mute", False))
    pan_left: float | None = None
    if fmt == "Mono":
        pan_disp = float(level_entry.get("pan_display", 0))
        scale = 64.0 if pan_disp < 0 else 63.0
        pan_left = round(max(-100.0, min(100.0, (pan_disp / scale) * 100.0)), 2)
    return vol_db, pan_left, muted


def _compute_folder_vca_state(
    stacks: list[Any],
    tracks: list[dict[str, Any]],
    lvls: Mapping[int, dict[str, Any]],
) -> tuple[dict[int, tuple[float, bool]], dict[str, tuple[float, bool]]]:
    """Compute cumulative Folder Stack (Sub N) VCA offset/mute per member oid and folder_id."""
    key_to_oid = {int(t["key"]): int(t["object_id"]) for t in tracks}
    stack_by_oid = {int(st.object_id): st for st in stacks}
    direct_parent: dict[int, int] = {}
    for st in sorted(stacks, key=lambda s: int(getattr(s, "depth", 0))):
        st_oid = int(st.object_id)
        for m_key, _m_name in st.members:
            m_oid = key_to_oid.get(int(m_key))
            if m_oid is not None and m_oid != st_oid:
                direct_parent[m_oid] = st_oid

    def _walk_vca(start_stack_oid: int | None) -> tuple[float, bool]:
        offset_db = 0.0
        muted = False
        visited: set[int] = set()
        cur_oid = start_stack_oid
        while cur_oid is not None and cur_oid not in visited:
            visited.add(cur_oid)
            st = stack_by_oid.get(cur_oid)
            if st is None:
                break
            if st.kind == "folder" and st.owner is not None:
                v_db, _p, v_mut = _parse_logic_levels(lvls.get(int(st.owner)), fmt="Stereo")
                if v_mut or v_db <= LOGIC_FADER_MIN_DB:
                    muted = True
                else:
                    offset_db += v_db
            cur_oid = int(st.parent) if st.parent is not None else None
        return round(offset_db, 4), muted

    by_oid = {oid: _walk_vca(p_oid) for oid, p_oid in direct_parent.items()}
    by_folder_id = {f"stack:{int(st.object_id)}": _walk_vca(int(st.object_id)) for st in stacks}
    return by_oid, by_folder_id


@dataclass(frozen=True)
class _LogicParseContext:
    data: bytes
    chans: Mapping[int, Any]
    in_lbls: Mapping[int, str | None]
    out_lbls: Mapping[int, str | None]
    lvls: Mapping[int, dict[str, Any]]
    sends_map: Mapping[int, list[Any]]
    auto_slot1: set[int]
    stack_by_oid: Mapping[int, Any]
    oid_by_owner: Mapping[int, int]
    name_by_oid: Mapping[int, str]
    bus_label_to_id: Mapping[str, str]
    vca_by_oid: Mapping[int, tuple[float, bool]]
    off_oids: frozenset[int]
    apply_trim_gain: bool


def _inspect_logic_slot1(
    ctx: _LogicParseContext,
    owner: int,
    oid: int | None,
    inserts: tuple[MixerInsert, ...],
) -> tuple[TrimPluginInfo | None, Slot1Inspection | None]:
    if not ctx.apply_trim_gain:
        return None, None
    slot1 = inspect_logic_slot1_gain(
        ctx.data, owner, automated_slot1_objects=ctx.auto_slot1, object_id=oid,
    )
    automated = oid is not None and oid in ctx.auto_slot1
    if slot1 is not None:
        if automated:
            return None, Slot1Inspection(
                status="unpatchable_trim",
                plugin_id=slot1.plugin_id,
                plugin_name=slot1.plugin_name,
                detail_reason="Slot 1 automation lane is present and would override static Gain",
            )
        return slot1, Slot1Inspection(
            status="supported_trim",
            plugin_id=slot1.plugin_id,
            plugin_name=slot1.plugin_name,
            trim_info=slot1,
        )
    slot0 = next((ins for ins in inserts if ins.slot_index == 0), None)
    if slot0 is None:
        return None, Slot1Inspection(status="empty")
    return None, Slot1Inspection(
        status="occupied_other",
        plugin_id=slot0.plugin_identifier,
        plugin_name=slot0.plugin_name or slot0.plugin_identifier or "unknown plugin",
    )


def _build_logic_mixer_track(
    ctx: _LogicParseContext,
    ow: int,
    idx: int,
    used_lc: set[str],
) -> tuple[MixerTrack, str, int | None, str | None, str | None]:
    ch = ctx.chans[ow]
    oid = ctx.oid_by_owner.get(ow)
    st = ctx.stack_by_oid.get(oid) if oid is not None else None
    raw_name = (st.name if st else (ctx.name_by_oid.get(oid) if oid is not None else "")) or ch.label
    mname = _unique_name(raw_name, used_lc, ch.label)
    is_stack = st is not None and st.kind == "summing"
    is_aux = ch.label.startswith("Aux ")
    ttype = "RoutingFolder" if is_stack else ("Aux" if is_aux else "Audio")
    in_lbl = ctx.in_lbls.get(ow)
    in_bus = ctx.bus_label_to_id.get(in_lbl) if in_lbl else None
    out_bus = _resolve_output_bus(ctx.out_lbls.get(ow), ctx.bus_label_to_id)
    fmt = "Stereo" if (is_stack or is_aux or ch.stereo_input) else "Mono"
    vol_db, pan_left, muted = _parse_logic_levels(ctx.lvls.get(ow), fmt=fmt)
    vca_off, vca_muted = ctx.vca_by_oid.get(oid, (0.0, False)) if oid is not None else (0.0, False)
    inserts = _channel_inserts_for_owner(ctx.data, ow)
    slot1, slot1_insp = _inspect_logic_slot1(ctx, ow, oid, inserts)
    trk = MixerTrack(
        name=mname,
        track_type=ttype,
        format=fmt,
        index=idx,
        input_bus=in_bus if ttype in ("RoutingFolder", "Aux") else None,
        input_is_bus=bool(in_bus and ttype in ("RoutingFolder", "Aux")),
        output_bus=out_bus,
        volume_db=vol_db,
        pan_left=pan_left,
        pan_right=None,
        is_muted=muted or vca_muted,
        is_inactive=(oid is not None and oid in ctx.off_oids),
        vca_offset_db=vca_off,
        inserts=inserts,
        sends=_build_sends_for_owner(ctx.sends_map.get(ow, []), ctx.bus_label_to_id),
        slot_a_trim=slot1,
        slot_a_inspection=slot1_insp,
    )
    folder_id = f"stack:{st.object_id}" if st is not None else (f"aux:{ow}" if is_aux else None)
    return trk, mname, oid, in_bus, folder_id


def _index_logic_identities(
    tracks: list[dict[str, Any]],
    objs: Mapping[int, Any],
    bmap: Mapping[int, int],
    chans: Mapping[int, Any],
    in_lbls: Mapping[int, str | None],
) -> tuple[dict[int, int], dict[int, str], dict[str, str]]:
    oid_by_owner: dict[int, int] = {}
    name_by_oid: dict[int, str] = {}
    for trk in tracks:
        oid = int(trk["object_id"])
        name_by_oid[oid] = str(trk.get("name") or "")
        ow = bmap.get(oid)
        if ow is not None and ow not in oid_by_owner:
            oid_by_owner[ow] = oid
    for oid, env in objs.items():
        ow = bmap.get(oid)
        if ow is not None and ow not in oid_by_owner:
            oid_by_owner[ow] = oid
        if oid not in name_by_oid and env.name:
            name_by_oid[oid] = str(env.name)
    bus_label_to_id: dict[str, str] = {}
    for ch in chans.values():
        if ch.label.startswith("Bus "):
            bus_label_to_id[ch.label] = f"__logic_bus_{ch.label.replace(' ', '_')}"
    for lbl in in_lbls.values():
        if lbl and lbl.startswith("Bus ") and lbl not in bus_label_to_id:
            bus_label_to_id[lbl] = f"__logic_bus_{lbl.replace(' ', '_')}"
    return oid_by_owner, name_by_oid, bus_label_to_id


def _build_stereo_out_track(ctx: _LogicParseContext, idx: int) -> tuple[MixerTrack, int | None]:
    """Populate the ``Stereo Out`` Master track from Logic's real ``Output 1-2`` strip."""
    out_owner = next(
        (ow for ow, ch in ctx.chans.items() if ch.label in ("Output 1-2", "Stereo Out")),
        None,
    )
    if out_owner is None:
        return (
            MixerTrack(
                name="Stereo Out",
                track_type="Master",
                format="Stereo",
                index=idx,
                input_bus=None,
                input_is_bus=False,
                output_bus=LOGIC_STEREO_OUT_BUS_ID,
                volume_db=0.0,
            ),
            None,
        )
    vol_db, _pan, muted = _parse_logic_levels(ctx.lvls.get(out_owner), fmt="Stereo")
    oid = ctx.oid_by_owner.get(out_owner)
    inserts = _channel_inserts_for_owner(ctx.data, out_owner)
    slot1, slot1_insp = _inspect_logic_slot1(ctx, out_owner, oid, inserts)
    return (
        MixerTrack(
            name="Stereo Out",
            track_type="Master",
            format="Stereo",
            index=idx,
            input_bus=None,
            input_is_bus=False,
            output_bus=LOGIC_STEREO_OUT_BUS_ID,
            volume_db=vol_db,
            is_muted=muted,
            inserts=inserts,
            slot_a_trim=slot1,
            slot_a_inspection=slot1_insp,
        ),
        out_owner,
    )


def _map_nested_folder_stacks(
    stacks: list[Any],
    folder_id_to_name: dict[str, str],
) -> None:
    """Map Folder Stacks (``BasicFolder``) to their enclosing Summing Stack name if nested."""
    stack_by_oid = {int(st.object_id): st for st in stacks}
    for st in stacks:
        fid = f"stack:{int(st.object_id)}"
        if fid in folder_id_to_name or st.kind == "summing":
            continue
        cur = stack_by_oid.get(int(st.parent)) if st.parent is not None else None
        visited: set[int] = {int(st.object_id)}
        while cur is not None and int(cur.object_id) not in visited:
            visited.add(int(cur.object_id))
            parent_fid = f"stack:{int(cur.object_id)}"
            if parent_fid in folder_id_to_name:
                folder_id_to_name[fid] = folder_id_to_name[parent_fid]
                break
            cur = stack_by_oid.get(int(cur.parent)) if cur.parent is not None else None


def _build_logic_trim_policy(
    apply_trim_gain: bool,
) -> tuple[dict[str, TrimPluginInfo] | None, TrimPolicyConfig | None]:
    """Build the donor map and unified ``TrimPolicyConfig`` for a Logic Pro session."""
    if not apply_trim_gain:
        return None, None
    donor_info = logic_donor_trim_info()
    donor_map = {"Mono": donor_info, "Stereo": donor_info}
    policy = TrimPolicyConfig(
        preferred_plugin_id=donor_info.plugin_id,
        preferred_plugin_label=LOGIC_GAIN_PLUGIN_NAME,
        slot_label="Slot 1",
        next_slot_label="Slot 2",
        pre_slot_a=False,
        donor_by_format=donor_map,
    )
    return donor_map, policy


def _build_logic_parse_context(
    data: bytes,
    apply_trim_gain: bool,
    track_count: int | None,
) -> tuple[_LogicParseContext, list[dict[str, Any]], list[Any], dict[int, int], dict[str, tuple[float, bool]]]:
    """Read Logic mixer/arrange tables into a ``_LogicParseContext`` bundle."""
    from logicxkit.logic.services.arrange.environment import channel_objects
    from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels, channels, input_labels, output_labels
    from logicxkit.logic.services.mixer.levels import read_levels
    from logicxkit.logic.services.mixer.sends import read_sends

    chans = channels(data)
    bmap = bound_channels(data)
    in_lbls = input_labels(data)
    lvls = read_levels(data)
    tracks = read_tracks(data, track_count)
    stacks = read_stacks(data, track_count)
    oid_by_owner, name_by_oid, bus_label_to_id = _index_logic_identities(
        tracks, channel_objects(data), bmap, chans, in_lbls
    )
    vca_by_oid, folder_vca_by_id = _compute_folder_vca_state(stacks, tracks, lvls)
    ctx = _LogicParseContext(
        data=data, chans=chans, in_lbls=in_lbls, out_lbls=output_labels(data),
        lvls=lvls, sends_map=read_sends(data), auto_slot1=_automated_slot1_objects(data),
        stack_by_oid={int(st.object_id): st for st in stacks},
        oid_by_owner=oid_by_owner, name_by_oid=name_by_oid, bus_label_to_id=bus_label_to_id,
        vca_by_oid=vca_by_oid,
        off_oids=frozenset(int(t["object_id"]) for t in tracks if t.get("on") is False),
        apply_trim_gain=apply_trim_gain,
    )
    return ctx, tracks, stacks, bmap, folder_vca_by_id


def logic_to_mixer_session(
    data: bytes,
    *,
    sample_rate: int = 48000,
    apply_trim_gain: bool = True,
    track_count: int | None = None,
) -> LogicMixerMap:
    """Convert a Logic Pro ``ProjectData`` binary image into a DAW-agnostic ``MixerSession``."""
    ctx, tracks, stacks, bmap, folder_vca_by_id = _build_logic_parse_context(data, apply_trim_gain, track_count)
    mixer_tracks: list[MixerTrack] = []
    owner_by_name: dict[str, int] = {}
    oid_by_name: dict[str, int] = {}
    bus_id_by_name: dict[str, str] = {}
    owner_to_name: dict[int, str] = {}
    folder_id_to_name: dict[str, str] = {}
    used_lc: set[str] = {"stereo out", "master"}

    for idx, ow in enumerate(_ordered_mixer_owners(ctx.chans, tracks, bmap)):
        trk, mname, oid, in_bus, folder_id = _build_logic_mixer_track(ctx, ow, idx, used_lc)
        mixer_tracks.append(trk)
        owner_by_name[mname] = ow
        owner_to_name[ow] = mname
        if oid is not None:
            oid_by_name[mname] = oid
        if in_bus:
            bus_id_by_name[mname] = in_bus
        if folder_id:
            folder_id_to_name[folder_id] = mname

    _map_nested_folder_stacks(stacks, folder_id_to_name)
    stereo_out, out_owner = _build_stereo_out_track(ctx, len(mixer_tracks))
    mixer_tracks.append(stereo_out)
    if out_owner is not None:
        owner_by_name["Stereo Out"] = out_owner
        owner_to_name[out_owner] = "Stereo Out"
        if out_owner in ctx.oid_by_owner:
            oid_by_name["Stereo Out"] = ctx.oid_by_owner[out_owner]

    donor_map, trim_policy = _build_logic_trim_policy(apply_trim_gain)
    return LogicMixerMap(
        mixer=MixerSession(
            sample_rate=sample_rate,
            tracks=tuple(mixer_tracks),
            donor_trim_by_format=donor_map,
            trim_policy=trim_policy,
        ),
        owner_by_track_name=owner_by_name,
        object_id_by_track_name=oid_by_name,
        bus_id_by_track_name=bus_id_by_name,
        owner_to_track_name=owner_to_name,
        folder_id_to_track_name=folder_id_to_name,
        folder_vca_by_id=folder_vca_by_id,
        pan_law=read_logic_pan_law(data),
    )


def _ordered_mixer_owners(
    chans: Mapping[int, Any],
    tracks: list[dict[str, Any]],
    bmap: Mapping[int, int],
) -> list[int]:
    """Return active Audio and Aux strip owners (excluding Output 1-2, Bus, Inst, Master)."""
    seen: set[int] = set()
    ordered: list[int] = []
    for trk in tracks:
        ow = bmap.get(int(trk["object_id"]))
        if ow is None or ow in seen or ow not in chans:
            continue
        lbl = chans[ow].label
        if lbl.startswith("Aux ") or lbl.startswith("Audio "):
            ordered.append(ow)
            seen.add(ow)
    for ow in sorted(chans):
        if ow in seen:
            continue
        ch = chans[ow]
        if ch.in_use and ch.label.startswith("Aux "):
            ordered.append(ow)
            seen.add(ow)
    return ordered


def load_logic_leaf_audio(filepath: str, plan: TrackStagingPlan) -> LeafAudioInput | None:
    """Load audio samples for offline Logic Pro Signal Flow simulation."""
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)
    except Exception as exc:
        log.warning("Could not read audio for Logic Pro signal flow (%s): %s", filepath, exc)
        return None
    return LeafAudioInput(
        samples=np.asarray(data, dtype=np.float32),
        samplerate=int(sr),
        clip_gain_db=plan.clip_gain_db,
        fader_db=plan.fader_db,
        baked_gain_db=plan.baked_gain_db,
        trim_gain_db=plan.trim_gain_db,
    )


def run_logic_signal_flow(
    mmap: LogicMixerMap,
    session: SessionContext,
    leaf_entries: Mapping[str, tuple[str, TrackStagingPlan]],
    leaf_gains: Mapping[str, tuple[float, float, float, float]],
    opts: LogicStageOptions,
    *,
    leaf_tracks: Mapping[str, TrackContext] | None = None,
    strict_slot_a: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``LogicMixerMap``."""
    limits = logic_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_logic_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
    eff_stage = bool(opts.stage_bus_faders and session.gain_staging_enabled)
    uses_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    allow_conv = (
        eff_mode == GAIN_MODE_CLIP_AND_FADER
        or (eff_mode == GAIN_MODE_TRIM_AND_FADER and opts.insert_track_trim and opts.apply_trim_gain)
    )
    attenuate_only = signal_flow_attenuate_only(eff_mode, gain_staging_mode=gs_mode)
    if mmap.pan_law is not None:
        eff_pan_db = mmap.pan_law.depth_db
        eff_pan_comp = mmap.pan_law.compensated
    else:
        eff_pan_db = float(opts.pan_law_db)
        eff_pan_comp = False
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
    leaf_q = LOGIC_REGION_GAIN_STEP_DB if eff_mode == GAIN_MODE_CLIP_AND_FADER else 0.0
    return build_signal_flow(
        mmap.mixer,
        None,
        dict(session.config),
        host_limits=limits,
        pan_law_db=eff_pan_db,
        pan_law_compensated=eff_pan_comp,
        stage_bus_faders=eff_stage,
        attenuate_only=attenuate_only,
        strict_slot_a=strict_slot_a,
        allow_leaf_convergence=allow_conv,
        leaf_loader=lambda nm: (
            load_logic_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
        ),
        leaf_gains=dict(leaf_gains),
        leaf_file_signatures=leaf_sigs,
        leaf_filepaths=leaf_filepaths,
        bus_fader_overrides=opts.bus_fader_overrides,
        bus_outlier_overrides=opts.bus_outlier_overrides,
        leaf_metadata=leaf_meta,
        leaf_quant_step_db=leaf_q,
        named_anchor_leaf=anchor_leaf,
        stem_print_taps=stem_taps or None,
        strict_groups=strict_groups or None,
        dry_null_specs=dry_null_specs or None,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
