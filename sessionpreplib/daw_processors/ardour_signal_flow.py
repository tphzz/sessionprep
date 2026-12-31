"""Ardour 7/8/9 signal-flow DAG adapter, assignable bus/group collector, and staging resolver."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
import logging
import math
import os
from typing import Any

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
from .ardour_audit import (
    ARDOUR_DEFAULT_FADER_CEILING_DB,
    ARDOUR_DEFAULT_PAN_LAW_DB,
    ARDOUR_FADER_MAX_DB,
    ARDOUR_FADER_MIN_DB,
    ARDOUR_REGION_GAIN_MAX_DB,
    ARDOUR_REGION_GAIN_MIN_DB,
    ARDOUR_TRIM_MAX_DB,
    ARDOUR_TRIM_MIN_DB,
)
from .ardour_xml import ArdourRoute, ArdourSession
from .config_specs import ardour_core_config_params

log = logging.getLogger(__name__)

ARDOUR_MAIN_BUS_ID = "__ardour_master__"

REGION_GAIN_ARDOUR_MODES: tuple[str, ...] = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
)

VALID_ARDOUR_GAIN_MODES: tuple[str, ...] = (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    GAIN_MODE_NONE,
)


def normalize_ardour_gain_mode(value: str | None) -> str:
    """Normalize Ardour track gain method string into canonical SessionPrep gain mode."""
    method = normalize_track_gain_method(value, default=TRACK_GAIN_METHOD_CLIP)
    return GAIN_MODE_TRIM_AND_FADER if method == TRACK_GAIN_METHOD_TRIM else GAIN_MODE_CLIP_AND_FADER


def ardour_config_params() -> list[ParamSpec]:
    """Return Ardour gain-staging, routing, cleanup, and color ParamSpecs."""
    return ardour_core_config_params()


def ardour_strip_silence_config_params() -> list[ParamSpec]:
    """Return Ardour non-destructive Strip Silence ParamSpecs."""
    return build_strip_silence_params("ardour_strip_")


def ardour_host_limits(fader_ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB) -> HostGainLimits:
    """Build Ardour ``HostGainLimits`` with per-template fader ceiling (default +6.0 dB, up to +12.0 dB)."""
    ceiling = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else ARDOUR_DEFAULT_FADER_CEILING_DB
    return HostGainLimits(
        fader_min_db=ARDOUR_FADER_MIN_DB,
        fader_max_db=max(0.0, min(ARDOUR_FADER_MAX_DB, ceiling)),
        clip_gain_min_db=ARDOUR_REGION_GAIN_MIN_DB,
        clip_gain_max_db=ARDOUR_REGION_GAIN_MAX_DB,
        leaf_trim_min_db=ARDOUR_TRIM_MIN_DB,
        leaf_trim_max_db=ARDOUR_TRIM_MAX_DB,
        leaf_shift_floor_db=-136.0,
        parallel_inf_db=-140.0,
    )


def ardour_input_trim_info(gain_db: float = 0.0, *, is_active: bool = True) -> TrimPluginInfo:
    """Return Ardour's built-in pre-insert Input Trim descriptor (``-20.0 .. +20.0 dB``, pre-Slot 1)."""
    return TrimPluginInfo(
        plugin_id="ardour:trim",
        plugin_name="Input Trim",
        gain_db=round(float(gain_db), 4),
        min_db=ARDOUR_TRIM_MIN_DB,
        max_db=ARDOUR_TRIM_MAX_DB,
        is_active=bool(is_active),
        is_bypassed=False,
        is_clean_donor=True,
        precision_decimals=1,
        pre_slot_a=True,
    )


def ardour_trim_policy(*, apply_trim_gain: bool = True) -> TrimPolicyConfig | None:
    """Build the shared :class:`TrimPolicyConfig` for Ardour's built-in pre-insert Input Trim."""
    if not apply_trim_gain:
        return None
    donor = ardour_input_trim_info(0.0)
    return TrimPolicyConfig(
        preferred_plugin_id=donor.plugin_id,
        preferred_plugin_label=donor.plugin_name,
        slot_label="Input Trim",
        next_slot_label="Slot 1",
        pre_slot_a=True,
        donor_by_format={"Mono": donor, "Stereo": donor},
    )


def resolve_ardour_track_staging(
    session: SessionContext,
    track: TrackContext,
    *,
    gain_mode: str = GAIN_MODE_CLIP_AND_FADER,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB,
) -> TrackStagingPlan:
    """Resolve transfer media path and Ardour Region Gain / Input Trim / Fader staging plan."""
    eff_mode = resolve_effective_gain_mode(
        normalize_ardour_gain_mode(gain_mode),
        gain_staging_mode=session.effective_gain_staging_mode(),
    )
    limits = ardour_host_limits(fader_ceiling_db)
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


def resolve_ardour_track_strip(
    session: SessionContext,
    entry_id: str,
    group_name: str,
    *,
    scope: str,
    base_params: StripSilenceParams,
    strip_overrides: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective Strip Silence settings for one Ardour transfer track."""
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
class ArdourStageOptions:
    """Bundled Ardour gain-staging, routing, cleanup, and Signal Flow solver options."""

    gain_mode: str = GAIN_MODE_CLIP_AND_FADER
    insert_track_trim: bool = False
    apply_trim_gain: bool = True
    stage_bus_faders: bool = True
    auto_route_folders: bool = True
    remove_empty_folders: bool = True
    apply_track_colors: bool = True
    link_template_vcas: bool = True
    fader_ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB
    bus_fader_overrides: dict[str, float] | None = None
    bus_outlier_overrides: dict[str, bool] | None = None


@dataclass
class ArdourMixerMap:
    """Mapping between a parsed ``ArdourSession`` and its DAW-agnostic ``MixerSession``."""

    mixer: MixerSession
    route_id_by_name: dict[str, str] = field(default_factory=dict)
    route_name_by_id: dict[str, str] = field(default_factory=dict)
    raw_route_name_by_id: dict[str, str] = field(default_factory=dict)
    bus_id_by_track_name: dict[str, str] = field(default_factory=dict)
    folder_id_to_track_name: dict[str, str] = field(default_factory=dict)
    folder_id_to_bus_name: dict[str, str] = field(default_factory=dict)
    pan_law_db: float = ARDOUR_DEFAULT_PAN_LAW_DB


# ── Bus & RouteGroup Classification ────────────────────────────────────


def _bus_feeder_sets(sess: ArdourSession) -> tuple[set[str], set[str], set[str]]:
    """Return ``(bus_fed_by_bus, bus_fed_by_main, bus_fed_by_send)`` as sets of route IDs."""
    bus_by_name_lc = {r.name.strip().lower(): r.route_id for r in sess.routes if r.is_audio_bus}
    bus_ids = {r.route_id for r in sess.routes if r.is_audio_bus}
    fed_by_bus: set[str] = set()
    fed_by_main: set[str] = set()
    fed_by_send: set[str] = set()
    for r in sess.routes:
        if r.is_master or r.is_special:
            continue
        for tgt_name in r.output_targets:
            tgt_id = bus_by_name_lc.get(tgt_name.strip().lower())
            if tgt_id and tgt_id != r.route_id:
                fed_by_main.add(tgt_id)
                if r.is_audio_bus:
                    fed_by_bus.add(tgt_id)
        for snd in r.sends:
            if snd.target_route_id in bus_ids and snd.target_route_id != r.route_id:
                fed_by_send.add(snd.target_route_id)
    return fed_by_bus, fed_by_main, fed_by_send


def classify_ardour_buses(sess: ArdourSession) -> tuple[set[str], set[str], set[str]]:
    """Classify AudioBus route IDs into ``(primary_ids, downstream_ids, fx_ids)``."""
    fed_by_bus, fed_by_main, fed_by_send = _bus_feeder_sets(sess)
    claimed_by_rg = {
        rg.subgroup_bus_id
        for rg in sess.route_groups
        if rg.subgroup_bus_id
    }
    primary: set[str] = set()
    downstream: set[str] = set()
    fx_buses: set[str] = set()
    for r in sess.routes:
        if not r.is_audio_bus:
            continue
        rid = r.route_id
        if rid in claimed_by_rg:
            primary.add(rid)
        elif rid in fed_by_send and rid not in fed_by_main:
            fx_buses.add(rid)
        elif rid in fed_by_bus:
            downstream.add(rid)
        else:
            primary.add(rid)
    return primary, downstream, fx_buses


def _top_level_folder_dict(master_name: str) -> dict[str, Any]:
    return {
        "id": "top_level",
        "name": f"Top Level ({master_name})",
        "folder_type": "basic",
        "index": 0,
        "parent_id": None,
        "route_group_id": "",
        "route_group_name": "",
        "bus_route_id": "",
        "bus_name": "",
        "has_direct_bus": False,
        "output_bus_name": master_name,
        "vca_number": 0,
        "color": "",
    }


def _primary_output_label(route: ArdourRoute | None, master_name: str) -> str:
    if route is None:
        return master_name
    if route.output_targets:
        return route.output_targets[0]
    return master_name


def collect_ardour_assignable_folders(
    sess: ArdourSession,
    *,
    preserve_bus_ids: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Return assignable Ardour RouteGroups and primary AudioBuses (falling back to Top Level)."""
    master = sess.master_route()
    master_name = master.name if master is not None else "Master"
    bus_by_id = {r.route_id: r for r in sess.routes if r.is_audio_bus}
    primary_ids, _downstream_ids, fx_ids = classify_ardour_buses(sess)
    preserved = frozenset(preserve_bus_ids)

    folders: list[dict[str, Any]] = []
    claimed_bus_ids: set[str] = set()
    for rg in sess.route_groups:
        sub_bus = bus_by_id.get(rg.subgroup_bus_id) if rg.subgroup_bus_id else None
        if sub_bus is not None:
            claimed_bus_ids.add(sub_bus.route_id)
        folders.append({
            "id": f"group:{rg.group_id}",
            "name": rg.name or (sub_bus.name if sub_bus is not None else f"Group {rg.group_id}"),
            "folder_type": "routing" if sub_bus is not None else "basic",
            "index": len(folders),
            "parent_id": None,
            "route_group_id": rg.group_id,
            "route_group_name": rg.name,
            "bus_route_id": sub_bus.route_id if sub_bus is not None else "",
            "bus_name": sub_bus.name if sub_bus is not None else "",
            "has_direct_bus": sub_bus is not None,
            "output_bus_name": _primary_output_label(sub_bus, master_name),
            "vca_number": rg.group_master_number,
            "color": rg.color_hex or (sub_bus.color_hex if sub_bus is not None else ""),
        })

    ordered_buses = sorted((r for r in sess.routes if r.is_audio_bus), key=lambda r: r.order)
    for bus in ordered_buses:
        if bus.route_id in claimed_bus_ids:
            continue
        bid = f"bus:{bus.route_id}"
        if bus.route_id not in primary_ids and bid not in preserved:
            continue
        if bus.route_id in fx_ids and bid not in preserved:
            continue
        folders.append({
            "id": bid,
            "name": bus.name or f"Bus {bus.route_id}",
            "folder_type": "routing",
            "index": len(folders),
            "parent_id": None,
            "route_group_id": "",
            "route_group_name": "",
            "bus_route_id": bus.route_id,
            "bus_name": bus.name,
            "has_direct_bus": True,
            "output_bus_name": _primary_output_label(bus, master_name),
            "vca_number": bus.vca_master_numbers[0] if bus.vca_master_numbers else 0,
            "color": bus.color_hex,
        })

    if not folders:
        folders.append(_top_level_folder_dict(master_name))
    return folders


# ── MixerSession Conversion ────────────────────────────────────────────


def compute_ardour_vca_chain_state(sess: ArdourSession) -> dict[int, tuple[float, bool]]:
    """Compute cumulative ``(offset_db, muted)`` for each VCA number across cascading VCA masters."""
    vca_by_num = {v.number: v for v in sess.vcas}

    def _walk(num: int) -> tuple[float, bool]:
        total_db = 0.0
        muted = False
        visited: set[int] = set()
        stack = [num]
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in vca_by_num:
                continue
            visited.add(cur)
            vca = vca_by_num[cur]
            if vca.muted or not math.isfinite(vca.gain_db) or vca.gain_db <= ARDOUR_FADER_MIN_DB:
                muted = True
            else:
                total_db += float(vca.gain_db)
            stack.extend(vca.master_numbers)
        return round(total_db, 4), muted

    return {v.number: _walk(v.number) for v in sess.vcas}


_compute_ardour_vca_chain_state = compute_ardour_vca_chain_state


def ardour_bus_chain_vca_numbers(sess: ArdourSession, start_bus_route_id: str) -> frozenset[int]:
    """Return all VCA numbers (direct + cascading super-VCAs) slaving *start_bus_route_id* or its downstream buses."""
    if not start_bus_route_id:
        return frozenset()
    bus_by_id = {r.route_id: r for r in sess.routes if r.is_audio_bus}
    bus_by_name_lc = {r.name.strip().lower(): r for r in sess.routes if r.is_audio_bus and r.name.strip()}
    vca_by_num = {v.number: v for v in sess.vcas}
    direct_vcas: set[int] = set()
    visited_buses: set[str] = set()
    queue = [start_bus_route_id]
    while queue:
        bid = queue.pop()
        if bid in visited_buses or bid not in bus_by_id:
            continue
        visited_buses.add(bid)
        bus = bus_by_id[bid]
        direct_vcas.update(bus.vca_master_numbers)
        for tname in bus.output_targets:
            nxt = bus_by_name_lc.get(tname.strip().lower())
            if nxt is not None and nxt.route_id not in visited_buses:
                queue.append(nxt.route_id)
    all_vcas: set[int] = set()
    vstack = list(direct_vcas)
    while vstack:
        vn = vstack.pop()
        if vn in all_vcas or vn <= 0:
            continue
        all_vcas.add(vn)
        vobj = vca_by_num.get(vn)
        if vobj is not None:
            vstack.extend(vobj.master_numbers)
    return frozenset(all_vcas)


def _route_vca_state(
    route: ArdourRoute,
    vca_state: Mapping[int, tuple[float, bool]],
) -> tuple[float, bool]:
    total_db = 0.0
    muted = False
    for num in route.vca_master_numbers:
        off, mut = vca_state.get(num, (0.0, False))
        total_db += off
        muted = muted or mut
    return round(total_db, 4), muted


def _resolve_ardour_pan(route: ArdourRoute, fmt: str) -> tuple[float | None, float | None, float | None]:
    if route.panner_bypassed:
        return None, None, None
    az = max(0.0, min(1.0, float(route.pan_azimuth)))
    if fmt == "Mono":
        return round((az - 0.5) * 200.0, 2), None, None
    p_lc = route.panner_uri.lower()
    if "2in2out" in p_lc or "equal power" in p_lc:
        w = max(-1.0, min(1.0, float(route.pan_width)))
        left = max(0.0, min(1.0, az - 0.5 * w))
        right = max(0.0, min(1.0, az + 0.5 * w))
        return round((left - 0.5) * 200.0, 2), round((right - 0.5) * 200.0, 2), None
    if abs(az - 0.5) > 1e-4:
        return None, None, round((az - 0.5) * 200.0, 2)
    return None, None, None


def _unique_mixer_name(base: str, used_lc: set[str], fallback: str) -> str:
    clean = (base or "").strip() or fallback
    if clean.lower() == "master":
        clean = f"{clean} ({fallback})"
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
    return cand


@dataclass(frozen=True)
class _ArdourMixerCtx:
    master_name_lc: str
    bus_id_by_route_id: Mapping[str, str]
    bus_id_by_name_lc: Mapping[str, str]
    primary_bus_ids: frozenset[str]
    vca_state: Mapping[int, tuple[float, bool]]
    apply_trim_gain: bool


def _resolve_route_output_bus(route: ArdourRoute, ctx: _ArdourMixerCtx) -> str | None:
    for tgt in route.output_targets:
        low = tgt.strip().lower()
        if low == ctx.master_name_lc or low == "master":
            return ARDOUR_MAIN_BUS_ID
        bid = ctx.bus_id_by_name_lc.get(low)
        if bid:
            return bid
    return None


def _route_to_mixer_track(
    route: ArdourRoute,
    idx: int,
    ctx: _ArdourMixerCtx,
    used_lc: set[str],
) -> tuple[MixerTrack, str, str | None]:
    if route.is_audio_bus:
        ttype = "RoutingFolder" if route.route_id in ctx.primary_bus_ids else "Aux"
    else:
        ttype = "Audio"
    mname = _unique_mixer_name(route.name, used_lc, f"Route {route.route_id}")
    in_ch = route.input_audio_channels
    fmt = "Mono" if in_ch == 1 else "Stereo"
    pan_l, pan_r, stereo_bal = _resolve_ardour_pan(route, fmt)
    vca_off, vca_mut = _route_vca_state(route, ctx.vca_state)
    in_bus = ctx.bus_id_by_route_id.get(route.route_id) if route.is_audio_bus else None
    out_bus = _resolve_route_output_bus(route, ctx)
    inserts = tuple(
        MixerInsert(
            slot_index=p.slot_index,
            plugin_name=p.name or p.proc_type,
            is_active=p.active,
            is_bypassed=not p.active,
            plugin_identifier=p.plugin_unique_id or p.proc_type,
        )
        for p in route.processors
        if p.is_plugin and p.pre_fader
    )
    sends = tuple(
        MixerSend(
            destination_bus=ctx.bus_id_by_route_id[s.target_route_id],
            slot=f"Send {si + 1}",
            volume_db=s.gain_db if s.gain_db is not None else ARDOUR_FADER_MIN_DB,
            is_muted=not s.active,
            is_pre_fader=s.pre_fader,
        )
        for si, s in enumerate(route.sends)
        if s.target_route_id in ctx.bus_id_by_route_id
    )
    pre_trim = (
        ardour_input_trim_info(route.trim_db, is_active=route.trim_active)
        if (ctx.apply_trim_gain and route.is_audio_bus)
        else None
    )
    trk = MixerTrack(
        name=mname,
        track_type=ttype,
        format=fmt,
        index=idx,
        input_bus=in_bus,
        input_is_bus=bool(in_bus),
        output_bus=out_bus,
        volume_db=route.fader_db,
        pan_left=pan_l,
        pan_right=pan_r,
        stereo_balance=stereo_bal,
        is_muted=route.muted or vca_mut,
        is_inactive=not route.active,
        vca_offset_db=vca_off,
        inserts=inserts,
        sends=sends,
        slot_a_trim=pre_trim,
    )
    return trk, mname, in_bus


def _build_master_mixer_track(master: ArdourRoute | None, idx: int) -> MixerTrack:
    m_name = master.name if (master is not None and master.name) else "Master"
    inserts = tuple(
        MixerInsert(
            slot_index=p.slot_index,
            plugin_name=p.name or p.proc_type,
            is_active=p.active,
            is_bypassed=not p.active,
            plugin_identifier=p.plugin_unique_id or p.proc_type,
        )
        for p in (master.processors if master is not None else ())
        if p.is_plugin and p.pre_fader
    )
    return MixerTrack(
        name=m_name,
        track_type="Master",
        format="Stereo",
        index=idx,
        input_bus=None,
        input_is_bus=False,
        output_bus=ARDOUR_MAIN_BUS_ID,
        volume_db=master.fader_db if master is not None else 0.0,
        is_muted=master.muted if master is not None else False,
        inserts=inserts,
    )


def _map_folders_to_mixer(
    sess: ArdourSession,
    name_by_rid: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    fid_to_mname: dict[str, str] = {}
    fid_to_bname: dict[str, str] = {}
    for fdict in collect_ardour_assignable_folders(sess):
        fid = str(fdict["id"])
        brid = str(fdict.get("bus_route_id") or "")
        bname = str(fdict.get("bus_name") or "")
        if brid and brid in name_by_rid:
            fid_to_mname[fid] = name_by_rid[brid]
        if bname:
            fid_to_bname[fid] = bname
    for r in sess.routes:
        if r.is_audio_bus and r.route_id in name_by_rid:
            fid_to_mname.setdefault(f"bus:{r.route_id}", name_by_rid[r.route_id])
            fid_to_bname.setdefault(f"bus:{r.route_id}", r.name)
    return fid_to_mname, fid_to_bname


def ardour_to_mixer_session(
    sess: ArdourSession,
    *,
    sample_rate: int | None = None,
    apply_trim_gain: bool = True,
) -> ArdourMixerMap:
    """Convert a parsed ``ArdourSession`` into a DAW-agnostic ``MixerSession``."""
    master = sess.master_route()
    master_name_lc = (master.name if master is not None else "Master").strip().lower()
    primary_ids, _downstream_ids, _fx_ids = classify_ardour_buses(sess)
    bus_id_by_rid = {r.route_id: f"__ardour_bus_{r.route_id}" for r in sess.routes if r.is_audio_bus}
    bus_id_by_name_lc = {
        r.name.strip().lower(): bus_id_by_rid[r.route_id]
        for r in sess.routes
        if r.is_audio_bus and r.name.strip()
    }
    ctx = _ArdourMixerCtx(
        master_name_lc=master_name_lc,
        bus_id_by_route_id=bus_id_by_rid,
        bus_id_by_name_lc=bus_id_by_name_lc,
        primary_bus_ids=frozenset(primary_ids),
        vca_state=_compute_ardour_vca_chain_state(sess),
        apply_trim_gain=apply_trim_gain,
    )
    tracks: list[MixerTrack] = []
    rid_by_name: dict[str, str] = {}
    name_by_rid: dict[str, str] = {}
    raw_by_rid: dict[str, str] = {}
    bus_id_by_mname: dict[str, str] = {}
    used_lc: set[str] = {master_name_lc, "master"}

    for route in sorted(sess.routes, key=lambda r: r.order):
        if route.is_master or route.is_special or not (route.is_audio_track or route.is_audio_bus):
            continue
        trk, mname, in_bus = _route_to_mixer_track(route, len(tracks), ctx, used_lc)
        tracks.append(trk)
        rid_by_name[mname] = route.route_id
        name_by_rid[route.route_id] = mname
        raw_by_rid[route.route_id] = route.name
        if in_bus:
            bus_id_by_mname[mname] = in_bus

    master_trk = _build_master_mixer_track(master, len(tracks))
    tracks.append(master_trk)
    if master is not None:
        rid_by_name[master_trk.name] = master.route_id
        name_by_rid[master.route_id] = master_trk.name
        raw_by_rid[master.route_id] = master.name

    fid_to_mname, fid_to_bname = _map_folders_to_mixer(sess, name_by_rid)
    donor = ardour_input_trim_info(0.0)
    donor_map = {"Mono": donor, "Stereo": donor} if apply_trim_gain else None
    policy = ardour_trim_policy(apply_trim_gain=apply_trim_gain)
    eff_sr = int(sample_rate) if (sample_rate and int(sample_rate) > 0) else sess.info.sample_rate
    return ArdourMixerMap(
        mixer=MixerSession(
            sample_rate=eff_sr,
            tracks=tuple(tracks),
            donor_trim_by_format=donor_map,
            trim_policy=policy,
        ),
        route_id_by_name=rid_by_name,
        route_name_by_id=name_by_rid,
        raw_route_name_by_id=raw_by_rid,
        bus_id_by_track_name=bus_id_by_mname,
        folder_id_to_track_name=fid_to_mname,
        folder_id_to_bus_name=fid_to_bname,
        pan_law_db=ARDOUR_DEFAULT_PAN_LAW_DB,
    )


def load_ardour_leaf_audio(filepath: str, plan: TrackStagingPlan) -> LeafAudioInput | None:
    """Load audio samples for offline Ardour Signal Flow simulation."""
    if not filepath or not os.path.isfile(filepath):
        return None
    import numpy as np
    import soundfile as sf

    try:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)
    except Exception as exc:
        log.warning("Could not read audio for Ardour signal flow (%s): %s", filepath, exc)
        return None
    return LeafAudioInput(
        samples=np.asarray(data, dtype=np.float32),
        samplerate=int(sr),
        clip_gain_db=plan.clip_gain_db,
        fader_db=plan.fader_db,
        baked_gain_db=plan.baked_gain_db,
        trim_gain_db=plan.trim_gain_db,
    )


def run_ardour_signal_flow(
    mmap: ArdourMixerMap,
    session: SessionContext,
    leaf_entries: Mapping[str, tuple[str, TrackStagingPlan]],
    leaf_gains: Mapping[str, tuple[float, float, float, float]],
    opts: ArdourStageOptions,
    *,
    leaf_tracks: Mapping[str, TrackContext] | None = None,
    strict_slot_a: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Run the shared signal-flow solver on an ``ArdourMixerMap``."""
    limits = ardour_host_limits(opts.fader_ceiling_db)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(normalize_ardour_gain_mode(opts.gain_mode), gain_staging_mode=gs_mode)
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
        leaf_file_signatures_from_entries,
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
            load_ardour_leaf_audio(*leaf_entries[nm.lower()]) if nm.lower() in leaf_entries else None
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
