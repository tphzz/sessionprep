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
from .logic_audit import LogicPanLaw, read_logic_pan_law

log = logging.getLogger(__name__)

LOGIC_FADER_MIN_DB = -96.0
LOGIC_FADER_MAX_DB = 6.0
LOGIC_GAIN_PLUGIN_MIN_DB = -96.0
LOGIC_GAIN_PLUGIN_MAX_DB = 24.0
LOGIC_REGION_GAIN_MIN_DB = -30.0
LOGIC_REGION_GAIN_MAX_DB = 30.0
LOGIC_DEFAULT_PAN_LAW_DB = -3.0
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
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
)

REGION_GAIN_LOGIC_MODES = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})

_NEUTRAL_GAIN_FLOATS_CACHE: tuple[float, ...] | None = None


def normalize_logic_gain_mode(value: str | None) -> str:
    """Normalize Logic Pro gain-staging mode (accepting ``region_gain_*`` aliases)."""
    raw = (value or GAIN_MODE_CLIP_AND_FADER).strip().lower()
    if raw == "region_gain_and_fader":
        return GAIN_MODE_CLIP_AND_FADER
    if raw in ("region_gain_only", "region_gain_unity"):
        return GAIN_MODE_CLIP_UNITY
    return raw if raw in VALID_LOGIC_GAIN_MODES else GAIN_MODE_CLIP_AND_FADER


_LOGIC_CONFIG_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="logic_enable_blank_project",
        type=bool,
        default=True,
        label="Enable Blank Logic Pro Project",
        description=(
            "Expose a built-in 'Blank Logic Pro Project' target using SessionPrep's bundled "
            "blank .logicx seed that automatically creates Summing Track Stacks from active SessionPrep groups."
        ),
    ),
    ParamSpec(
        key="logic_gain_mode",
        type=str,
        default=GAIN_MODE_CLIP_AND_FADER,
        label="Gain Staging Mode",
        description=(
            "How Peak-Capped RMS gain staging is applied to Logic Pro audio tracks. "
            "Default uses native Region Gain (integer 1 dB steps) + exact Inverse Track Fader "
            "(0.00 dB mix balance drift, zero plugins on audio tracks)."
        ),
        choices=list(VALID_LOGIC_GAIN_MODES),
        choice_labels={
            GAIN_MODE_CLIP_AND_FADER: "Region Gain (1 dB) + Inverse Fader",
            GAIN_MODE_CLIP_UNITY: "Region Gain Only (Unity Fader)",
            GAIN_MODE_TRIM_AND_FADER: "Slot 1 Utility -> Gain + Inverse Fader",
            GAIN_MODE_TRIM_UNITY: "Slot 1 Utility -> Gain Only (Unity Fader)",
            GAIN_MODE_FADER_ONLY: "Fader Only",
            GAIN_MODE_NONE: "None (0 dB)",
        },
    ),
    ParamSpec(
        key="logic_insert_track_trim",
        type=bool,
        default=False,
        label="Insert Trim on Audio Tracks (Slot 1)",
        description=(
            "Insert Apple's built-in Utility -> Gain in Slot 1 on newly created Logic Pro audio tracks. "
            "Leave unchecked for native Region Gain mode; enable for Slot 1 Trim workflows."
        ),
    ),
    ParamSpec(
        key="logic_apply_trim_gain",
        type=bool,
        default=True,
        label="Apply Gain to Inserted Trim (Bus / Track)",
        description=(
            "Write calibrated Peak-Capped RMS gain into Slot 1 Utility -> Gain on Summing Stacks / Auxes "
            "(and audio tracks when Slot 1 Trim mode is active). Uncheck to insert Utility -> Gain at unity 0.0 dB."
        ),
    ),
    ParamSpec(
        key="logic_stage_bus_faders",
        type=bool,
        default=True,
        label="Stage Summing Stack & Aux Bus Faders",
        description=(
            "Compute and apply Signal Flow gain staging to active Logic Pro Summing Track Stacks and "
            "Aux buses using built-in Slot 1 Utility -> Gain and inverse bus faders."
        ),
    ),
    ParamSpec(
        key="logic_pan_law_db",
        type=float,
        default=LOGIC_DEFAULT_PAN_LAW_DB,
        min=-6.0,
        max=0.0,
        label="Fallback Signal-Flow Pan Law (dB)",
        description=(
            "Fallback mono-to-stereo pan law used by Logic Pro Signal Flow only if the "
            ".logicx project's declared Pan Law cannot be read from ProjectData (otherwise "
            "SessionPrep honors the project's exact declared Pan Law, including compensated modes)."
        ),
    ),
    ParamSpec(
        key="logic_hide_unused_stacks",
        type=bool,
        default=True,
        label="Hide & Power Off Unused Stacks",
        description=(
            "Hide unused template Track Stacks and their empty placeholders from Logic's Tracks area "
            "and switch their Track Power off to save CPU while keeping template routing intact."
        ),
    ),
    ParamSpec(
        key="logic_apply_track_colors",
        type=bool,
        default=True,
        label="Apply Track Colors from SessionPrep Groups",
        description=(
            "Map SessionPrep group colors to Logic Pro's calibrated 96-swatch palette on created "
            "audio tracks and Blank Project Summing Stacks."
        ),
    ),
)

_LOGIC_STRIP_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="logic_strip_scope",
        type=str,
        default=STRIP_SCOPE_GROUP_OPT_IN,
        label="Strip Silence Scope",
        description=(
            "Choose which tracks receive non-destructive Strip Silence audio subclips "
            "during Logic Pro project creation."
        ),
        choices=[STRIP_SCOPE_OFF, STRIP_SCOPE_GROUP_OPT_IN, STRIP_SCOPE_ALL_TRACKS],
        choice_labels={
            STRIP_SCOPE_OFF: "Off",
            STRIP_SCOPE_GROUP_OPT_IN: "Opt-in by group (per-track override)",
            STRIP_SCOPE_ALL_TRACKS: "All tracks (per-track override)",
        },
    ),
    ParamSpec(
        key="logic_strip_threshold_db",
        type=float,
        default=-60.0,
        min=-96.0,
        max=-12.0,
        label="Strip Threshold (dB)",
        description="Signal level below which silence gaps are candidates for stripping.",
    ),
    ParamSpec(
        key="logic_strip_min_duration_ms",
        type=int,
        default=1500,
        min=100,
        max=10000,
        label="Min Strip Duration (ms)",
        description="Minimum continuous silence duration required before splitting into subclips.",
    ),
    ParamSpec(
        key="logic_strip_start_pad_ms",
        type=int,
        default=25,
        min=0,
        max=500,
        label="Clip Start Pad (ms)",
        description="Pre-roll padding kept before each detected audio event.",
    ),
    ParamSpec(
        key="logic_strip_end_pad_ms",
        type=int,
        default=100,
        min=0,
        max=2000,
        label="Clip End Pad (ms)",
        description="Tail padding kept after each detected audio event.",
    ),
    ParamSpec(
        key="logic_strip_micro_fade_ms",
        type=float,
        default=3.0,
        min=0.0,
        max=50.0,
        label="Boundary Micro-Fade (ms)",
        description="Non-destructive region Fade In / Fade Out duration (ms) applied to stripped subclips.",
    ),
    ParamSpec(
        key="logic_strip_detection_ref",
        type=str,
        default=STRIP_REF_RAW,
        label="Detection Reference",
        description="Measure silence against raw source audio or post-Region-Gain / post-Trim level.",
        choices=[STRIP_REF_RAW, STRIP_REF_POST_GAIN],
        choice_labels={
            STRIP_REF_RAW: "Raw source audio (pre-Region Gain)",
            STRIP_REF_POST_GAIN: "Post-gain audio (after Region Gain / Slot 1 Trim)",
        },
    ),
    ParamSpec(
        key="logic_strip_all_silent_policy",
        type=str,
        default=STRIP_ALL_SILENT_KEEP_WHOLE,
        label="If Entire Track Is Below Threshold",
        description="Safety behavior when no sample on a track exceeds the strip threshold.",
        choices=[STRIP_ALL_SILENT_KEEP_WHOLE, STRIP_ALL_SILENT_SKIP_EMPTY],
        choice_labels={
            STRIP_ALL_SILENT_KEEP_WHOLE: "Keep whole clip untouched + warn",
            STRIP_ALL_SILENT_SKIP_EMPTY: "Create empty track (no regions)",
        },
    ),
)


def logic_config_params() -> list[ParamSpec]:
    """Return Logic Pro gain-staging, Utility -> Gain, and stack cleanup ParamSpecs."""
    return list(_LOGIC_CONFIG_PARAMS)


def logic_strip_silence_config_params() -> list[ParamSpec]:
    """Return Logic Pro non-destructive Strip Silence ParamSpecs."""
    return list(_LOGIC_STRIP_PARAMS)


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
    Region Gain in integer 1 dB steps (``-30..+30 dB``). Preserves session-level rebalance
    shifts and named anchors in ``plan.fader_db`` by absorbing only the quantization residual
    and bounding pre-insert gain whenever the fader would otherwise exceed host limits so
    per-track and bus-sum rough-mix balance stays at 0.00 dB drift.
    """
    eff_mode = resolve_effective_gain_mode(
        normalize_logic_gain_mode(gain_mode),
        gain_staging_mode=session.effective_gain_staging_mode(),
    )
    limits = logic_host_limits(fader_ceiling_db)
    plan = resolve_track_staging(session, track, eff_mode, limits=limits)
    if eff_mode in REGION_GAIN_LOGIC_MODES and abs(plan.baked_gain_db) < 1e-9:
        int_rg = max(int(LOGIC_REGION_GAIN_MIN_DB), min(int(LOGIC_REGION_GAIN_MAX_DB), round(plan.clip_gain_db)))
        if eff_mode == GAIN_MODE_CLIP_AND_FADER:
            target_net = plan.clip_gain_db + plan.fader_db
            raw_fader = target_net - float(int_rg)
            if raw_fader > limits.fader_max_db:
                int_rg = max(
                    int(LOGIC_REGION_GAIN_MIN_DB),
                    min(int(LOGIC_REGION_GAIN_MAX_DB), math.ceil(target_net - limits.fader_max_db)),
                )
                raw_fader = target_net - float(int_rg)
            elif raw_fader < limits.fader_min_db:
                int_rg = max(
                    int(LOGIC_REGION_GAIN_MIN_DB),
                    min(int(LOGIC_REGION_GAIN_MAX_DB), math.floor(target_net - limits.fader_min_db)),
                )
                raw_fader = target_net - float(int_rg)
            fader = round(max(limits.fader_min_db, min(limits.fader_max_db, raw_fader)), 4)
        else:
            fader = 0.0
        return TrackStagingPlan(
            filepath=plan.filepath,
            clip_gain_db=float(int_rg),
            trim_gain_db=0.0,
            fader_db=fader + 0.0,
            baked_gain_db=plan.baked_gain_db,
            prepared_fader_db=plan.prepared_fader_db,
        )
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
    apply_trim_gain: bool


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
    slot1 = (
        inspect_logic_slot1_gain(ctx.data, ow, automated_slot1_objects=ctx.auto_slot1, object_id=oid)
        if ctx.apply_trim_gain
        else None
    )
    if slot1 is not None and (not slot1.is_active or slot1.is_bypassed or not slot1.is_clean_donor):
        slot1 = None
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
        vca_offset_db=vca_off,
        inserts=_channel_inserts_for_owner(ctx.data, ow),
        sends=_build_sends_for_owner(ctx.sends_map.get(ow, []), ctx.bus_label_to_id),
        slot_a_trim=slot1,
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
    slot1 = (
        inspect_logic_slot1_gain(ctx.data, out_owner, automated_slot1_objects=ctx.auto_slot1, object_id=oid)
        if ctx.apply_trim_gain
        else None
    )
    if slot1 is not None and (not slot1.is_active or slot1.is_bypassed or not slot1.is_clean_donor):
        slot1 = None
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
            inserts=_channel_inserts_for_owner(ctx.data, out_owner),
            slot_a_trim=slot1,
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


def logic_to_mixer_session(
    data: bytes,
    *,
    sample_rate: int = 48000,
    apply_trim_gain: bool = True,
    track_count: int | None = None,
) -> LogicMixerMap:
    """Convert a Logic Pro ``ProjectData`` binary image into a DAW-agnostic ``MixerSession``."""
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
        data=data,
        chans=chans,
        in_lbls=in_lbls,
        out_lbls=output_labels(data),
        lvls=lvls,
        sends_map=read_sends(data),
        auto_slot1=_automated_slot1_objects(data),
        stack_by_oid={int(st.object_id): st for st in stacks},
        oid_by_owner=oid_by_owner,
        name_by_oid=name_by_oid,
        bus_label_to_id=bus_label_to_id,
        vca_by_oid=vca_by_oid,
        apply_trim_gain=apply_trim_gain,
    )
    mixer_tracks: list[MixerTrack] = []
    owner_by_name: dict[str, int] = {}
    oid_by_name: dict[str, int] = {}
    bus_id_by_name: dict[str, str] = {}
    owner_to_name: dict[int, str] = {}
    folder_id_to_name: dict[str, str] = {}
    used_lc: set[str] = {"stereo out", "master"}

    for idx, ow in enumerate(_ordered_mixer_owners(chans, tracks, bmap)):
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
        if out_owner in oid_by_owner:
            oid_by_name["Stereo Out"] = oid_by_owner[out_owner]

    donor_info = logic_donor_trim_info()
    donor_map = {"Mono": donor_info, "Stereo": donor_info} if apply_trim_gain else None
    return LogicMixerMap(
        mixer=MixerSession(sample_rate=sample_rate, tracks=tuple(mixer_tracks), donor_trim_by_format=donor_map),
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
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on a ``LogicMixerMap``."""
    limits = logic_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_logic_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
    eff_stage = bool(opts.stage_bus_faders and session.gain_staging_enabled)
    allow_conv = eff_stage and (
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
    return build_signal_flow(
        mmap.mixer,
        None,
        dict(session.config),
        host_limits=limits,
        pan_law_db=eff_pan_db,
        pan_law_compensated=eff_pan_comp,
        stage_bus_faders=eff_stage,
        attenuate_only=attenuate_only,
        strict_slot_a=False,
        allow_leaf_convergence=allow_conv,
        leaf_loader=lambda nm: (
            load_logic_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
        ),
        leaf_gains=dict(leaf_gains),
        bus_fader_overrides=opts.bus_fader_overrides,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
