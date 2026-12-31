"""DAW-agnostic signal-flow DAG reconstruction, exact time-domain summing, and recursive bus staging."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
import logging
import math
import os
from typing import Any

import numpy as np

from ..audio import NOISE_FLOOR_PEAK_DB, compute_peak_capped_gain
from ..fader_taper import HEADROOM_MODE_AUTO_BALANCED, normalize_headroom_mode
from .analysis import validate_signal_flow_balance
from .cache import (
    build_signal_flow_cache_key,
    get_cached_signal_flow,
    store_cached_signal_flow,
)
from .dry_null import StrictPhaseGroupSpec
from .streaming import StreamingAnalysisBudget
from .v13_runner import V13RunnerInput, build_placement_config, run_v13_signal_flow
from .math import (
    MAX_FLOAT64_DB,
    ScaledContrib,
    accumulate_scaled_chunked,
    clamp_baked_gain,
    clamp_clip_gain,
    clamp_fader_db,
    clamp_leaf_trim_gain,
    compute_bus_target_fader,
    compute_unconstrained_bus_gain,
    contrib_adapted_status,
    db_to_lin,
    empty_like_format,
    measure_buffer,
    normalize_track_buffer,
    pan_gains,
    resample_if_needed,
    round_opt,
)
from .models import (
    AUDIO_TRACK_TYPES,
    MIN_SIGNAL_DB,
    PROTOOLS_GAIN_LIMITS,
    HostGainLimits,
    LeafAudioInput,
    MixerSession,
    MixerTrack,
    SignalFlowEdge,
    SignalFlowGraph,
    SignalFlowNode,
    TrimPluginInfo,
)
from .trim_codecs import norm_zero, select_preferred_trim_donor
from .trim_policy import (
    TrimPolicyConfig,
    default_trim_policy_for_session,
    evaluate_bus_slot1_trim,
    format_blocked_buses_error,
    has_non_trim_inserts,
    inspect_track_slot1,
)

log = logging.getLogger(__name__)

_CONVERGENCE_TOL_DB = 0.15
_MAX_CONVERGENCE_PASSES = 4
_MAX_DAG_WORKERS = 4
_EMPTY_F64 = np.zeros(0, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _LeafBaseEval:
    """Cached raw leaf buffer and scalar gains/levels reused across convergence passes."""

    clip_gain_db: float
    fader_db: float
    baked_gain_db: float
    trim_gain_db: float
    buf: np.ndarray
    peak_db: float | None
    rms_db: float | None
    cls_label: str
    err: str | None


@dataclass(frozen=True, slots=True)
class _ScaledSignal:
    """Zero-copy deferred-gain audio carrier with exact known linear/dB levels."""

    buf: np.ndarray
    scale: float
    peak_db: float | None
    rms_db: float | None
    cls_label: str = "Silent"
    err: str | None = None
    mono_pan: tuple[float, float] | None = None

    @property
    def is_audible(self) -> bool:
        return (
            self.buf.shape[0] > 0
            and self.scale > 0.0
            and self.peak_db is not None
            and self.peak_db > MIN_SIGNAL_DB
        )


_EMPTY_SIGNAL = _ScaledSignal(_EMPTY_F64, 0.0, None, None)


@dataclass(frozen=True, slots=True)
class _IncomingContrib:
    """One active incoming edge payload awaiting bus evaluation."""

    source_name: str
    signal: _ScaledSignal
    send_db: float
    send_lin: float
    src_trk: MixerTrack
    pan_law_db: float
    pan_law_comp: bool
    edge_index: int = 0


@dataclass(frozen=True, slots=True)
class _SolverContext:
    """Immutable run-wide configuration, topology sets, and callbacks for signal-flow DAG evaluation."""

    order: list[str]
    audio_tracks: dict[str, MixerTrack]
    outgoing: dict[str, list[SignalFlowEdge]]
    leaf_map: dict[str, LeafAudioInput]
    gains_map: dict[str, tuple[float, ...]]
    overrides_map: dict[str, float]
    session_sr: int
    pan_law_db: float
    target_peak_db: float
    target_rms_db: float
    stage_bus_faders: bool
    attenuate_only: bool
    max_bus_fader_db: float
    max_gain_db: float
    downstream_trim_nodes: set[str]
    terminal_nodes: set[str]
    post_terminal_nodes: set[str]
    has_template_trims: bool
    trim_policy: TrimPolicyConfig
    cfg: Mapping[str, Any]
    leaf_loader: Callable[[str], LeafAudioInput | None] | None
    progress_cb: Callable[[int, int, str], None] | None
    cancel_cb: Callable[[], bool] | None
    strict_slot_a: bool = True
    allow_leaf_convergence: bool = False
    pan_law_compensated: bool = False
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS


def _build_routing_edges(
    mixer: MixerSession,
    *,
    include_sends: bool = False,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> tuple[dict[str, MixerTrack], list[SignalFlowEdge]]:
    audio_tracks = {t.name: t for t in mixer.tracks if t.track_type in AUDIO_TRACK_TYPES}
    receivers_by_bus: dict[str, list[MixerTrack]] = {}
    masters_by_output: dict[str, list[MixerTrack]] = {}
    for trk in audio_tracks.values():
        if trk.track_type == "Master" and trk.output_bus:
            masters_by_output.setdefault(trk.output_bus.lower(), []).append(trk)
        elif trk.input_bus and trk.input_is_bus:
            receivers_by_bus.setdefault(trk.input_bus.lower(), []).append(trk)

    edges: list[SignalFlowEdge] = []
    for trk in audio_tracks.values():
        if trk.track_type == "Master":
            continue
        if trk.output_bus:
            bus_key = trk.output_bus.lower()
            for dst in (*receivers_by_bus.get(bus_key, ()), *masters_by_output.get(bus_key, ())):
                if dst.name != trk.name:
                    edges.append(SignalFlowEdge(trk.name, dst.name, trk.output_bus, kind="main"))
        if include_sends:
            for snd in trk.sends:
                if snd.is_muted or (snd.volume_db is not None and snd.volume_db <= limits.parallel_inf_db):
                    continue
                for dst in receivers_by_bus.get(snd.destination_bus.lower(), ()):
                    if dst.name != trk.name:
                        edges.append(
                            SignalFlowEdge(
                                trk.name, dst.name, snd.destination_bus,
                                kind="send", send_slot=snd.slot, send_volume_db=snd.volume_db,
                                is_pre_fader=snd.is_pre_fader,
                            )
                        )
    return audio_tracks, edges


def _topological_sort(track_names: list[str], edges: list[SignalFlowEdge]) -> tuple[list[str], list[list[str]]]:
    in_deg = {name: 0 for name in track_names}
    adj: dict[str, list[str]] = {name: [] for name in track_names}
    for edge in edges:
        if edge.source in in_deg and edge.target in in_deg:
            adj[edge.source].append(edge.target)
            in_deg[edge.target] += 1
    queue = deque(name for name in track_names if in_deg[name] == 0)
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    remaining = [name for name in track_names if in_deg[name] > 0]
    return order, ([remaining] if remaining else [])


def _is_active_stageable_bus(trk: MixerTrack, limits: HostGainLimits = PROTOOLS_GAIN_LIMITS) -> bool:
    return (
        trk.track_type in ("RoutingFolder", "Aux")
        and not trk.is_inactive
        and not trk.is_muted
        and (trk.volume_db is None or trk.volume_db > limits.parallel_inf_db)
    )


def _has_usable_slot_a_trim(
    trk: MixerTrack,
    policy: TrimPolicyConfig,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> bool:
    if not _is_active_stageable_bus(trk, limits):
        return False
    insp = inspect_track_slot1(trk, policy)
    if insp.status == "native_pre_slot_a":
        return insp.trim_info is not None
    return insp.status == "supported_trim" and insp.trim_info is not None


def _bfs_active_nodes(
    start: str,
    main_adj: Mapping[str, list[str]],
    audio_tracks: Mapping[str, MixerTrack],
    stop_set: set[str] | None = None,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> set[str]:
    visited: set[str] = {start}
    hits: set[str] = set()
    queue: deque[str] = deque(main_adj[start])
    while queue:
        nxt = queue.popleft()
        if nxt in visited:
            continue
        visited.add(nxt)
        trk = audio_tracks[nxt]
        if trk.is_inactive or trk.is_muted:
            continue
        if trk.track_type in ("RoutingFolder", "Aux") and not _is_active_stageable_bus(trk, limits):
            continue
        hits.add(nxt)
        if stop_set is not None and nxt in stop_set:
            continue
        queue.extend(main_adj[nxt])
    return hits


def _effective_leaf_fader_db(
    name: str,
    trk: MixerTrack,
    leaf_map: Mapping[str, LeafAudioInput],
    gains_map: Mapping[str, tuple[float, ...]],
) -> float:
    lk = name.lower()
    if lk in leaf_map:
        return _safe_finite_db(leaf_map[lk].fader_db, 0.0)
    meta = gains_map.get(lk)
    if meta is not None and len(meta) >= 2:
        return _safe_finite_db(meta[1], 0.0)
    return _safe_finite_db(trk.volume_db, 0.0)


def _leaf_reaches_live_output(
    leaf: str,
    raw_main_adj: Mapping[str, list[str]],
    audio_tracks: Mapping[str, MixerTrack],
    limits: HostGainLimits,
) -> bool:
    """Return True when *leaf* has an active main-routing path to Master or an external output."""
    if not audio_tracks[leaf].output_bus:
        return False
    if not raw_main_adj[leaf]:
        return True
    visited: set[str] = {leaf}
    queue: deque[str] = deque(raw_main_adj[leaf])
    while queue:
        nxt = queue.popleft()
        if nxt in visited:
            continue
        visited.add(nxt)
        trk = audio_tracks[nxt]
        if trk.is_inactive or trk.is_muted:
            continue
        if trk.track_type == "Master":
            return True
        if trk.track_type in ("RoutingFolder", "Aux") and not _is_active_stageable_bus(trk, limits):
            continue
        if not raw_main_adj[nxt]:
            if trk.output_bus:
                return True
            continue
        queue.extend(raw_main_adj[nxt])
    return False


def _active_main_leaf_names(
    audio_tracks: Mapping[str, MixerTrack],
    edges: list[SignalFlowEdge],
    leaf_map: Mapping[str, LeafAudioInput],
    gains_map: Mapping[str, tuple[float, ...]],
    limits: HostGainLimits,
) -> set[str]:
    """Return active, unmuted, non-parked main-routed leaf names reaching a live mixer output."""
    raw_main_adj: dict[str, list[str]] = {name: [] for name in audio_tracks}
    for edge in edges:
        if edge.kind == "main" and edge.source in raw_main_adj and edge.target in audio_tracks:
            raw_main_adj[edge.source].append(edge.target)
    has_explicit_leaves = bool(leaf_map or gains_map)
    return {
        name for name, trk in audio_tracks.items()
        if trk.track_type in ("Audio", "Instrument")
        and not trk.is_inactive
        and not trk.is_muted
        and bool(trk.output_bus)
        and _effective_leaf_fader_db(name, trk, leaf_map, gains_map) > limits.parallel_inf_db
        and (not has_explicit_leaves or name.lower() in leaf_map or name.lower() in gains_map)
        and _leaf_reaches_live_output(name, raw_main_adj, audio_tracks, limits)
    }


def _dominates_active_leaves(
    candidate: str,
    active_leaves: set[str],
    main_adj: Mapping[str, list[str]],
    audio_tracks: Mapping[str, MixerTrack],
    limits: HostGainLimits,
) -> bool:
    """Return True when *candidate* sits downstream of every active main-routed leaf."""
    if not active_leaves:
        return True
    return all(
        candidate in _bfs_active_nodes(leaf, main_adj, audio_tracks, limits=limits)
        for leaf in active_leaves
    )


def _elect_terminal_nodes(
    audio_tracks: Mapping[str, MixerTrack],
    main_adj: Mapping[str, list[str]],
    main_in_deg: Mapping[str, int],
    trim_nodes: set[str],
    policy: TrimPolicyConfig,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
    *,
    has_trim_capability: bool = False,
    active_leaves: set[str] | None = None,
) -> set[str]:
    raw_downstream_trim = {
        name for name in audio_tracks
        if bool(_bfs_active_nodes(name, main_adj, audio_tracks, limits=limits) & (trim_nodes - {name}))
    }
    leaf_reachable: set[str] | None = None
    if active_leaves:
        leaf_reachable = set()
        for leaf in active_leaves:
            leaf_reachable.update(_bfs_active_nodes(leaf, main_adj, audio_tracks, limits=limits))
    conv_nodes = {
        name for name, trk in audio_tracks.items()
        if _is_active_stageable_bus(trk, limits)
        and main_in_deg[name] >= 2
        and (leaf_reachable is None or name in leaf_reachable)
    }
    candidates: set[str] = set()
    for name in conv_nodes:
        if _bfs_active_nodes(name, main_adj, audio_tracks, limits=limits) & (conv_nodes - {name}):
            continue
        if name in trim_nodes or name not in raw_downstream_trim:
            candidates.add(name)
        else:
            candidates.update(_bfs_active_nodes(name, main_adj, audio_tracks, trim_nodes, limits=limits) & trim_nodes)
    if not candidates and (trim_nodes or has_trim_capability):
        stageable = {
            name for name, trk in audio_tracks.items()
            if _is_active_stageable_bus(trk, limits)
            and main_in_deg[name] >= 1
            and (leaf_reachable is None or name in leaf_reachable)
        }
        eligible = {
            name for name in stageable
            if name in trim_nodes
            or inspect_track_slot1(audio_tracks[name], policy).status in ("native_pre_slot_a", "empty")
        } or stageable
        sinks = {
            name for name in eligible
            if not any(nxt in eligible for nxt in main_adj[name])
        }
        candidates = {
            name for name in sinks
            if not any(name in _bfs_active_nodes(other, main_adj, audio_tracks, limits=limits) for other in sinks - {name})
        }
    if active_leaves:
        candidates = {
            cand for cand in candidates
            if _dominates_active_leaves(cand, active_leaves, main_adj, audio_tracks, limits)
        }
    return candidates if len(candidates) == 1 else set()


def _analyze_trim_topology(
    audio_tracks: dict[str, MixerTrack],
    edges: list[SignalFlowEdge],
    policy: TrimPolicyConfig,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
    *,
    active_leaves: set[str] | None = None,
) -> tuple[set[str], set[str], set[str], bool]:
    """Return ``(has_downstream_trim, terminal_nodes, post_terminal_nodes, has_trim_capability)``."""
    main_in_deg: dict[str, int] = {name: 0 for name in audio_tracks}
    main_adj: dict[str, list[str]] = {name: [] for name in audio_tracks}
    for edge in edges:
        if edge.kind == "main" and edge.source in main_adj and edge.target in main_in_deg:
            src_trk = audio_tracks[edge.source]
            if src_trk.is_inactive or src_trk.is_muted:
                continue
            if src_trk.track_type in ("RoutingFolder", "Aux") and not _is_active_stageable_bus(src_trk, limits):
                continue
            main_adj[edge.source].append(edge.target)
            main_in_deg[edge.target] += 1

    trim_nodes = {name for name, trk in audio_tracks.items() if _has_usable_slot_a_trim(trk, policy, limits)}
    has_trim_capability = bool(trim_nodes) or bool(policy.donor_by_format)
    terminal_nodes = _elect_terminal_nodes(
        audio_tracks, main_adj, main_in_deg, trim_nodes, policy, limits,
        has_trim_capability=has_trim_capability, active_leaves=active_leaves,
    )
    post_terminal_nodes = {
        nxt for term in terminal_nodes
        for nxt in _bfs_active_nodes(term, main_adj, audio_tracks, limits=limits)
        if nxt not in terminal_nodes
    }
    effective_trim = set(trim_nodes)
    if has_trim_capability:
        for name, trk in audio_tracks.items():
            if not _is_active_stageable_bus(trk, limits) or name in post_terminal_nodes:
                continue
            if name in terminal_nodes or (
                trk.track_type in ("Aux", "RoutingFolder") and has_non_trim_inserts(trk, policy)
            ):
                effective_trim.add(name)
    has_downstream_trim = {
        name for name in audio_tracks
        if bool(_bfs_active_nodes(name, main_adj, audio_tracks, limits=limits) & (effective_trim - {name}))
    }
    return has_downstream_trim, terminal_nodes, post_terminal_nodes, has_trim_capability


def _bus_requires_slot_a_trim(trk: MixerTrack, ctx: _SolverContext) -> bool:
    if not ctx.has_template_trims or trk.name in ctx.post_terminal_nodes or trk.track_type not in ("RoutingFolder", "Aux"):
        return False
    return trk.name in ctx.terminal_nodes or has_non_trim_inserts(trk, ctx.trim_policy)


def _resolve_bus_slot_a_trim(
    trk: MixerTrack,
    node: SignalFlowNode,
    needed_trim_db: float,
    ctx: _SolverContext,
) -> TrimPluginInfo | None:
    """Apply the shared :mod:`trim_policy` evaluator to *trk* and populate *node* trim fields."""
    decision = evaluate_bus_slot1_trim(
        trk,
        ctx.trim_policy,
        is_terminal=(trk.name in ctx.terminal_nodes),
        is_post_terminal=(trk.name in ctx.post_terminal_nodes),
        needed_trim_db=needed_trim_db,
        has_trim_capability=ctx.has_template_trims,
    )
    if decision.action == "skip":
        return None
    if decision.action == "blocked":
        node.slot_a_blocked_error = decision.blocked_reason
        return None
    trim_info = decision.trim_info
    if trim_info is None:
        return None
    node.slot_a_trim_id = trim_info.plugin_id
    node.slot_a_trim_plugin = trim_info.plugin_name
    node.slot_a_trim_auto_insert = decision.auto_insert
    node.slot_a_trim_replace = decision.replace_existing
    node.slot_a_trim_replaced_plugin = decision.replaced_plugin_name or None
    node.slot_a_trim_min_db = trim_info.min_db
    node.slot_a_trim_max_db = trim_info.max_db
    node.slot_a_trim_precision = max(1, int(trim_info.precision_decimals))
    return trim_info


def _quantize_slot_a_trim(raw_db: float, trim_spec: TrimPluginInfo) -> float:
    raw = float(raw_db)
    if not math.isfinite(raw):
        return 0.0
    clamped = max(trim_spec.min_db, min(trim_spec.max_db, raw))
    if trim_spec.quantize_db is not None:
        q = float(trim_spec.quantize_db(clamped))
        if not math.isfinite(q):
            q = clamped
        return norm_zero(max(trim_spec.min_db, min(trim_spec.max_db, q)))
    return norm_zero(round(clamped, max(1, int(trim_spec.precision_decimals))))


def _should_stage_fader_only_bus(
    node: SignalFlowNode,
    active_feeders: int,
    *,
    has_downstream_trim: bool,
    is_terminal: bool,
    has_template_trims: bool = False,
) -> bool:
    if has_downstream_trim or has_template_trims:
        return False
    if is_terminal and active_feeders >= 1 and node.track_type in ("RoutingFolder", "Aux"):
        return True
    if node.track_type == "RoutingFolder":
        return active_feeders >= 1
    if node.track_type == "Aux":
        return active_feeders >= 2
    return False


def _apply_fader_override(
    auto_fader_db: float,
    bus_override_db: float | None,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> tuple[float, bool]:
    if bus_override_db is not None and math.isfinite(bus_override_db):
        ovr = norm_zero(round(max(limits.fader_min_db, min(limits.fader_max_db, float(bus_override_db))), 1))
        return ovr, abs(ovr - auto_fader_db) >= 0.05
    return auto_fader_db, False


def _apply_trim_staging(
    node: SignalFlowNode,
    trim_spec: TrimPluginInfo,
    raw: float,
    base_fader: float,
    ctx: _SolverContext,
    *,
    carry_db: float = 0.0,
) -> float:
    limits = ctx.limits
    is_terminal = node.track_name in ctx.terminal_nodes
    bus_override_db = ctx.overrides_map.get(node.track_name.lower())
    active_tpl = node.template_trim_db if node.slot_a_trim_active else 0.0
    node.staged = True
    node.trim_clamped_excess_db = 0.0
    out_carry = carry_db
    if ctx.attenuate_only and not is_terminal:
        target_trim = _quantize_slot_a_trim(raw, trim_spec)
        fader_floor = min(base_fader, limits.leaf_shift_floor_db)
        unc_fader = base_fader + active_tpl - target_trim - carry_db
        auto_fader = norm_zero(round(max(fader_floor, min(limits.fader_max_db, unc_fader)), 1))
        if unc_fader > limits.fader_max_db or unc_fader < fader_floor:
            auto_trim = _quantize_slot_a_trim(base_fader + active_tpl - auto_fader - carry_db, trim_spec)
        else:
            auto_trim = target_trim
        if unc_fader > limits.fader_max_db or raw < trim_spec.min_db:
            node.trim_clamped_excess_db = round(max(0.0, auto_trim - raw), 2)
        node.staging_strategy = "trim_and_fader"
        out_carry = round(carry_db + (auto_trim - active_tpl) + (auto_fader - base_fader), 4)
    elif ctx.attenuate_only and is_terminal:
        auto_trim = _quantize_slot_a_trim(min(active_tpl, raw), trim_spec)
        auto_fader = base_fader
        node.staging_strategy = "trim_only"
        out_carry = 0.0
    else:
        auto_trim = _quantize_slot_a_trim(raw, trim_spec)
        auto_fader = base_fader
        node.staging_strategy = "trim_only"
        out_carry = 0.0
    node.auto_trim_db = auto_trim
    node.recommended_trim_db = auto_trim
    node.auto_fader_db = auto_fader
    node.recommended_fader_db, node.is_overridden = _apply_fader_override(auto_fader, bus_override_db, limits)
    node.net_gain_delta_db = norm_zero(
        round((node.recommended_trim_db - active_tpl) + (node.recommended_fader_db - base_fader), 2)
    )
    return 0.0 if node.is_overridden else out_carry


def _compute_needed_trim_db(
    raw: float,
    base_fader: float,
    active_tpl: float,
    ctx: _SolverContext,
    *,
    is_terminal: bool,
) -> float:
    if ctx.attenuate_only and is_terminal:
        return norm_zero(round(min(active_tpl, raw) - active_tpl, 1))
    if ctx.attenuate_only:
        fader_floor = min(base_fader, ctx.limits.leaf_shift_floor_db)
        bounded = max(
            base_fader + active_tpl - ctx.limits.fader_max_db,
            min(base_fader + active_tpl - fader_floor, raw),
        )
        return norm_zero(round(bounded - active_tpl, 1))
    return norm_zero(round(raw - active_tpl, 1))


def _plan_bus_node_staging(
    trk: MixerTrack,
    node: SignalFlowNode,
    pre_in_pk: float | None,
    pre_in_rms: float | None,
    ctx: _SolverContext,
    *,
    carry_db: float = 0.0,
) -> float:
    is_terminal = trk.name in ctx.terminal_nodes
    is_post_terminal = trk.name in ctx.post_terminal_nodes
    if (
        not ctx.stage_bus_faders
        or is_post_terminal
        or node.is_muted
        or node.is_inactive
        or node.is_parallel_parked
        or node.non_finite_error
        or pre_in_pk is None
        or pre_in_pk <= NOISE_FLOOR_PEAK_DB
    ):
        return carry_db
    active_feeders = len(node.upstream_tracks)
    raw = compute_unconstrained_bus_gain(
        pre_in_pk, pre_in_rms, ctx.target_peak_db, ctx.target_rms_db, max_gain_db=ctx.max_gain_db,
    )
    base_fader = norm_zero(round(node.template_fader_db, 1))
    active_tpl = node.template_trim_db if node.slot_a_trim_active else 0.0
    needed_trim = _compute_needed_trim_db(raw, base_fader, active_tpl, ctx, is_terminal=is_terminal)
    trim_spec = _resolve_bus_slot_a_trim(trk, node, needed_trim, ctx) if active_feeders >= 1 else None
    if trim_spec is not None:
        return _apply_trim_staging(node, trim_spec, raw, base_fader, ctx, carry_db=carry_db)
    if node.slot_a_blocked_error or _bus_requires_slot_a_trim(trk, ctx):
        return carry_db
    if _should_stage_fader_only_bus(
        node, active_feeders,
        has_downstream_trim=(trk.name in ctx.downstream_trim_nodes),
        is_terminal=is_terminal,
        has_template_trims=ctx.has_template_trims,
    ):
        node.staged = True
        node.staging_strategy = "fader_only"
        auto_db = norm_zero(compute_bus_target_fader(
            pre_in_pk, pre_in_rms, ctx.target_peak_db, ctx.target_rms_db,
            attenuate_only=ctx.attenuate_only, max_fader_db=ctx.max_bus_fader_db,
            base_fader_db=base_fader, max_gain_db=ctx.max_gain_db, limits=ctx.limits,
        ))
        node.auto_fader_db = auto_db
        bus_ovr = ctx.overrides_map.get(trk.name.lower())
        node.recommended_fader_db, node.is_overridden = _apply_fader_override(auto_db, bus_ovr, ctx.limits)
        node.net_gain_delta_db = norm_zero(round(node.recommended_fader_db - base_fader, 2))
    return carry_db


def _safe_finite_db(val: float | None, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _make_initial_node(
    trk: MixerTrack,
    leaf_meta: tuple[float, ...] | None,
    *,
    is_terminal: bool = False,
    is_post_terminal: bool = False,
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> SignalFlowNode:
    tpl_vol = _safe_finite_db(trk.volume_db, 0.0)
    tpl_fader = max(limits.fader_min_db, min(limits.fader_max_db, tpl_vol))
    eff_fader = clamp_fader_db(leaf_meta[1], limits) if (leaf_meta is not None and len(leaf_meta) >= 2) else tpl_fader
    eff_clip = round(clamp_clip_gain(leaf_meta[0], limits), 2) if (leaf_meta is not None and len(leaf_meta) >= 1) else 0.0
    eff_baked = round(clamp_baked_gain(leaf_meta[2]), 2) if (leaf_meta is not None and len(leaf_meta) >= 3) else 0.0
    eff_ltrim = round(clamp_leaf_trim_gain(leaf_meta[3], limits), 2) if (leaf_meta is not None and len(leaf_meta) >= 4) else 0.0
    active_ins = [ins.plugin_name or ins.plugin_identifier for ins in trk.inserts if ins.is_active and not ins.is_bypassed]
    trim = trk.slot_a_trim
    prec = max(1, int(trim.precision_decimals)) if trim else 1
    trim_gain = round(_safe_finite_db(trim.gain_db, 0.0), prec) if trim else 0.0
    vca_off = round(_safe_finite_db(trk.vca_offset_db, 0.0), 2)
    return SignalFlowNode(
        track_name=trk.name,
        track_type=trk.track_type,
        format=trk.format,
        input_bus=trk.input_bus,
        output_bus=trk.output_bus,
        parent_folder=trk.parent_folder or None,
        active_inserts=active_ins,
        is_muted=trk.is_muted,
        is_inactive=trk.is_inactive,
        is_parallel_parked=(eff_fader <= limits.parallel_inf_db),
        baked_gain_db=eff_baked,
        clip_gain_db=eff_clip,
        leaf_trim_db=eff_ltrim,
        slot_a_trim_id=trim.plugin_id if trim else None,
        slot_a_trim_plugin=trim.plugin_name if trim else None,
        slot_a_trim_active=bool(trim and trim.is_active and not trim.is_bypassed),
        slot_a_trim_bypassed=bool(trim and trim.is_bypassed),
        slot_a_trim_min_db=trim.min_db if trim else None,
        slot_a_trim_max_db=trim.max_db if trim else None,
        slot_a_trim_precision=prec,
        is_terminal=is_terminal,
        is_post_terminal=is_post_terminal,
        template_trim_db=trim_gain,
        recommended_trim_db=trim_gain,
        template_fader_db=eff_fader,
        vca_offset_db=vca_off,
        recommended_fader_db=eff_fader,
    )


def _classify_shifted_levels(
    peak_db: float | None,
    rms_db: float | None,
    ctx: _SolverContext,
) -> tuple[float | None, float | None, str, str | None]:
    if peak_db is None or not math.isfinite(peak_db):
        return None, None, "Silent", None
    eff_rms = rms_db if (rms_db is not None and math.isfinite(rms_db)) else float("-inf")
    gov, _g, _cl = compute_peak_capped_gain(peak_db, eff_rms, ctx.target_peak_db, ctx.target_rms_db)
    if gov == "Silent":
        return None, None, "Silent", None
    if gov == "NoiseFloor":
        return peak_db, (eff_rms if math.isfinite(eff_rms) else None), "Noise Floor", None
    return peak_db, (eff_rms if math.isfinite(eff_rms) else None), gov, gov


def _load_and_measure_leaf_base(
    trk: MixerTrack,
    leaf_opt: LeafAudioInput | None,
    name: str,
    ctx: _SolverContext,
) -> _LeafBaseEval | None:
    """Load, normalize, resample, and measure one raw leaf buffer (pure worker function)."""
    leaf = leaf_opt if leaf_opt is not None else (ctx.leaf_loader(name) if ctx.leaf_loader is not None else None)
    if leaf is None:
        return None
    is_mono = trk.format == "Mono"
    norm = normalize_track_buffer(leaf.samples, is_mono)
    if norm is None:
        log.warning("Signal-flow DAG skipped non-finite audio on track %r", trk.name)
        return _LeafBaseEval(
            leaf.clip_gain_db, leaf.fader_db, leaf.baked_gain_db, leaf.trim_gain_db,
            empty_like_format(is_mono), None, None, "Error", "Non-finite samples in leaf audio",
        )
    base_buf = resample_if_needed(norm, leaf.samplerate, ctx.session_sr)
    pk, rms, cls_label, _gov, err = measure_buffer(
        base_buf, ctx.session_sr, None, ctx.cfg, ctx.target_peak_db, ctx.target_rms_db,
    )
    return _LeafBaseEval(
        leaf.clip_gain_db, leaf.fader_db, leaf.baked_gain_db, leaf.trim_gain_db,
        base_buf, pk, rms, cls_label, err,
    )


def _apply_leaf_eval(
    node: SignalFlowNode,
    base: _LeafBaseEval,
    ctx: _SolverContext,
    *,
    leaf_fader_shift_db: float = 0.0,
) -> tuple[_ScaledSignal, _ScaledSignal]:
    """Apply leaf clip/trim/fader gains analytically without copying the sample buffer."""
    if base.err:
        node.classification, node.non_finite_error = "Error", base.err
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL
    eff_clip = clamp_clip_gain(base.clip_gain_db, ctx.limits)
    eff_ltrim = clamp_leaf_trim_gain(base.trim_gain_db, ctx.limits)
    pre_gain_db = max(-200.0, min(200.0, eff_clip + eff_ltrim))
    pre_gain_lin = db_to_lin(pre_gain_db, ctx.limits)
    if base.peak_db is not None and base.cls_label != "Silent":
        node.pre_insert_peak_db = round_opt(base.peak_db)
        node.pre_insert_rms_db = round_opt(base.rms_db)
    else:
        node.pre_insert_peak_db = None
        node.pre_insert_rms_db = None
    if base.peak_db is not None and pre_gain_lin > 0.0:
        raw_pk = base.peak_db + pre_gain_db
        if not math.isfinite(raw_pk) or raw_pk > MAX_FLOAT64_DB:
            node.classification, node.non_finite_error = "Error", "Non-finite samples after leaf pre-gain scaling"
            return _EMPTY_SIGNAL, _EMPTY_SIGNAL
        raw_rms = (base.rms_db + pre_gain_db) if base.rms_db is not None else None
        pre_pk, pre_rms, cls_label, gov = _classify_shifted_levels(raw_pk, raw_rms, ctx)
    else:
        pre_pk, pre_rms, cls_label, gov = None, None, "Silent", None

    node.pre_fader_peak_db, node.pre_fader_rms_db = round_opt(pre_pk), round_opt(pre_rms)
    node.classification, node.governing, node.is_transient = cls_label, gov, (gov == "Peak")
    node.non_finite_error = None
    eff_fader = clamp_fader_db(base.fader_db + leaf_fader_shift_db, ctx.limits)
    node.baked_gain_db = round(clamp_baked_gain(base.baked_gain_db), 2)
    node.clip_gain_db, node.leaf_trim_db = round(eff_clip, 2), round(eff_ltrim, 2)
    node.recommended_fader_db = eff_fader
    node.net_gain_delta_db = norm_zero(
        round(node.baked_gain_db + node.clip_gain_db + node.leaf_trim_db + eff_fader, 2)
    )
    if node.is_muted or node.is_inactive:
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL
    pre_sig = (
        _ScaledSignal(base.buf, pre_gain_lin, pre_pk, pre_rms, cls_label)
        if (pre_pk is not None and pre_pk > MIN_SIGNAL_DB and pre_gain_lin > 0.0)
        else _EMPTY_SIGNAL
    )
    total_db = eff_fader + node.vca_offset_db
    post_gain = db_to_lin(total_db, ctx.limits)
    if post_gain <= 0.0 or not pre_sig.is_audible or pre_pk is None:
        return pre_sig, _EMPTY_SIGNAL
    post_pk = pre_pk + total_db
    if not math.isfinite(post_pk) or post_pk > MAX_FLOAT64_DB:
        node.classification, node.non_finite_error = "Error", "Non-finite samples after leaf fader scaling"
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL
    if post_pk <= MIN_SIGNAL_DB:
        return pre_sig, _EMPTY_SIGNAL
    post_rms = (pre_rms + total_db) if pre_rms is not None else None
    node.post_fader_peak_db, node.post_fader_rms_db = round_opt(post_pk), round_opt(post_rms)
    return pre_sig, _ScaledSignal(base.buf, pre_gain_lin * post_gain, post_pk, post_rms, cls_label)


def _has_non_identity_stereo_pan(trk: MixerTrack) -> bool:
    if trk.format == "Mono":
        return False
    has_bal = trk.stereo_balance is not None and math.isfinite(trk.stereo_balance) and abs(trk.stereo_balance) >= 1e-6
    return (
        has_bal
        or (trk.pan_left is not None and trk.pan_left != -100)
        or (trk.pan_right is not None and trk.pan_right != 100)
    )


def _measure_panned_bus_post(
    trk: MixerTrack,
    node: SignalFlowNode,
    post_sig: _ScaledSignal,
    ctx: _SolverContext,
) -> _ScaledSignal:
    trk_pan_db, trk_pan_comp = _effective_track_pan_law(trk, ctx)
    panned_post = accumulate_scaled_chunked(
        (ScaledContrib(post_sig.buf, post_sig.scale, trk, trk_pan_db, trk_pan_comp, post_sig.mono_pan),),
        trk,
    )
    m_pk, m_rms, m_cls, _, m_err = measure_buffer(
        panned_post, ctx.session_sr, None, ctx.cfg, ctx.target_peak_db, ctx.target_rms_db,
    )
    if m_err:
        node.classification, node.non_finite_error = "Error", m_err
        return _EMPTY_SIGNAL
    node.post_fader_peak_db, node.post_fader_rms_db = round_opt(m_pk), round_opt(m_rms)
    if m_pk is None or m_pk <= MIN_SIGNAL_DB or m_cls == "Silent":
        return _EMPTY_SIGNAL
    return post_sig


def _apply_bus_trim_and_post_fader(
    trk: MixerTrack,
    node: SignalFlowNode,
    in_sig: _ScaledSignal,
    ctx: _SolverContext,
) -> tuple[_ScaledSignal, _ScaledSignal]:
    if node.staged and node.staging_strategy in ("trim_and_fader", "trim_only"):
        eff_trim_db = node.recommended_trim_db
    elif trk.slot_a_trim is not None and trk.slot_a_trim.is_active and not trk.slot_a_trim.is_bypassed:
        eff_trim_db = _safe_finite_db(trk.slot_a_trim.gain_db, 0.0)
    else:
        eff_trim_db = 0.0

    trim_lin = db_to_lin(eff_trim_db, ctx.limits)
    pre_in_pk, pre_in_rms = in_sig.peak_db, in_sig.rms_db
    if trim_lin <= 0.0 or in_sig.buf.shape[0] == 0 or in_sig.scale <= 0.0 or pre_in_pk is None:
        post_trim_sig = _EMPTY_SIGNAL
        node.pre_fader_peak_db, node.pre_fader_rms_db = None, None
    else:
        pt_pk, pt_scale = pre_in_pk + eff_trim_db, in_sig.scale * trim_lin
        if not math.isfinite(pt_pk) or not math.isfinite(pt_scale) or pt_pk > MAX_FLOAT64_DB:
            node.classification, node.non_finite_error = "Error", "Non-finite samples after bus trim scaling"
            return _EMPTY_SIGNAL, _EMPTY_SIGNAL
        pt_rms = (pre_in_rms + eff_trim_db) if pre_in_rms is not None else None
        node.pre_fader_peak_db, node.pre_fader_rms_db = round_opt(pt_pk), round_opt(pt_rms)
        post_trim_sig = (
            _ScaledSignal(in_sig.buf, pt_scale, pt_pk, pt_rms, in_sig.cls_label, None, in_sig.mono_pan)
            if pt_pk > MIN_SIGNAL_DB else _EMPTY_SIGNAL
        )

    if node.is_muted or node.is_inactive:
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL
    total_db = node.recommended_fader_db + node.vca_offset_db
    post_gain = db_to_lin(total_db, ctx.limits)
    if post_gain <= 0.0 or not post_trim_sig.is_audible or post_trim_sig.peak_db is None:
        return post_trim_sig, _EMPTY_SIGNAL
    post_pk, post_scale = post_trim_sig.peak_db + total_db, post_trim_sig.scale * post_gain
    if not math.isfinite(post_pk) or not math.isfinite(post_scale) or post_pk > MAX_FLOAT64_DB:
        node.classification, node.non_finite_error = "Error", "Non-finite samples after bus fader scaling"
        return post_trim_sig, _EMPTY_SIGNAL
    if post_pk <= MIN_SIGNAL_DB:
        return post_trim_sig, _EMPTY_SIGNAL
    post_rms = (post_trim_sig.rms_db + total_db) if post_trim_sig.rms_db is not None else None
    post_sig = _ScaledSignal(
        post_trim_sig.buf, post_scale, post_pk, post_rms,
        post_trim_sig.cls_label, None, post_trim_sig.mono_pan,
    )
    if _has_non_identity_stereo_pan(trk):
        return post_trim_sig, _measure_panned_bus_post(trk, node, post_sig, ctx)
    node.post_fader_peak_db, node.post_fader_rms_db = round_opt(post_pk), round_opt(post_rms)
    return post_trim_sig, post_sig


def _try_single_feeder_bypass(
    c: _IncomingContrib,
    dst_trk: MixerTrack,
    ctx: _SolverContext,
) -> tuple[_ScaledSignal, str | None] | None:
    """Analytically compute exact bus input levels for a single-feeder bus without summing."""
    sig = c.signal
    if not sig.is_audible or sig.peak_db is None:
        return _EMPTY_SIGNAL, None
    dst_mono = dst_trk.format == "Mono"
    src_raw_mono = sig.buf.ndim == 1 and sig.mono_pan is None
    if not src_raw_mono and dst_mono:
        return None
    if src_raw_mono and dst_mono:
        in_pk = sig.peak_db + c.send_db
        in_rms = (sig.rms_db + c.send_db) if sig.rms_db is not None else None
        in_scale, in_mpan = sig.scale * c.send_lin, None
    elif src_raw_mono and not dst_mono:
        gl, gr = pan_gains(c.src_trk.pan_left, c.pan_law_db, compensated=c.pan_law_comp)
        peak_f = max(abs(gl), abs(gr))
        if peak_f <= 0.0:
            return _EMPTY_SIGNAL, None
        stereo_mode = str(ctx.cfg.get("stereo_mode", "avg"))
        pwr_f = (gl * gl + gr * gr) * (1.0 if stereo_mode == "sum" else 0.5)
        in_pk = sig.peak_db + c.send_db + 20.0 * math.log10(peak_f)
        in_rms = (sig.rms_db + c.send_db + 10.0 * math.log10(pwr_f)) if (sig.rms_db is not None and pwr_f > 0.0) else None
        in_scale, in_mpan = sig.scale * c.send_lin, (gl, gr)
    else:
        if _has_non_identity_stereo_pan(c.src_trk):
            return None
        in_pk = sig.peak_db + c.send_db
        in_rms = (sig.rms_db + c.send_db) if sig.rms_db is not None else None
        in_scale, in_mpan = sig.scale * c.send_lin, sig.mono_pan
    if not math.isfinite(in_pk) or not math.isfinite(in_scale) or in_pk > MAX_FLOAT64_DB:
        return _ScaledSignal(_EMPTY_F64, 0.0, None, None, "Error", "Non-finite samples in single-feeder bus scaling"), None
    if in_pk <= MIN_SIGNAL_DB or in_scale <= 0.0:
        return _EMPTY_SIGNAL, None
    c_pk, c_rms, cls_label, gov = _classify_shifted_levels(in_pk, in_rms, ctx)
    return _ScaledSignal(sig.buf, in_scale, c_pk, c_rms, cls_label, None, in_mpan), gov


def _sum_and_measure_bus_inputs(
    contribs: list[_IncomingContrib],
    dst_trk: MixerTrack,
    ctx: _SolverContext,
) -> tuple[_ScaledSignal, str | None, list[str]]:
    """Fuse-sum incoming contributions in chunks and measure bus input (pure worker function)."""
    scaled_items: list[ScaledContrib] = []
    audible_sources: list[str] = []
    for c in contribs:
        sc = ScaledContrib(c.signal.buf, c.signal.scale * c.send_lin, c.src_trk, c.pan_law_db, c.pan_law_comp, c.signal.mono_pan)
        mp = c.signal.mono_pan
        mp_pk = max(abs(mp[0]), abs(mp[1])) if mp is not None else 1.0
        src_raw_pk = (
            c.signal.peak_db - 20.0 * math.log10(c.signal.scale) - (20.0 * math.log10(mp_pk) if mp is not None else 0.0)
            if (c.signal.peak_db is not None and c.signal.scale > 0.0 and mp_pk > 0.0)
            else None
        )
        is_aud, is_fin = contrib_adapted_status(sc, dst_trk, src_peak_db=src_raw_pk)
        if not is_fin:
            return _ScaledSignal(_EMPTY_F64, 0.0, None, None, "Error", "Non-finite samples in signal-flow buffer"), None, audible_sources
        if not is_aud:
            continue
        scaled_items.append(sc)
        if c.source_name not in audible_sources:
            audible_sources.append(c.source_name)
    if not scaled_items:
        return _EMPTY_SIGNAL, None, []
    acc = accumulate_scaled_chunked(scaled_items, dst_trk)
    pk, rms, cls_label, gov, err = measure_buffer(
        acc, ctx.session_sr, None, ctx.cfg, ctx.target_peak_db, ctx.target_rms_db,
    )
    if err:
        return _ScaledSignal(_EMPTY_F64, 0.0, None, None, "Error", err), None, audible_sources
    return _ScaledSignal(acc, 1.0, pk, rms, cls_label), gov, audible_sources


def _finalize_bus_node(
    trk: MixerTrack,
    node: SignalFlowNode,
    in_sig: _ScaledSignal,
    gov: str | None,
    ctx: _SolverContext,
    *,
    carry_db: float = 0.0,
) -> tuple[_ScaledSignal, _ScaledSignal, float]:
    if in_sig.err:
        node.classification, node.non_finite_error, node.governing = "Error", in_sig.err, None
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL, carry_db
    if not in_sig.is_audible and in_sig.peak_db is None:
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL, carry_db
    node.pre_insert_peak_db, node.pre_insert_rms_db = round_opt(in_sig.peak_db), round_opt(in_sig.rms_db)
    node.classification, node.is_transient = in_sig.cls_label, (gov == "Peak")
    node.non_finite_error = None
    out_carry = _plan_bus_node_staging(trk, node, in_sig.peak_db, in_sig.rms_db, ctx, carry_db=carry_db)
    node.governing = gov if node.staged else None
    pre_sig, post_sig = _apply_bus_trim_and_post_fader(trk, node, in_sig, ctx)
    return pre_sig, post_sig, out_carry


def _effective_track_pan_law(trk: MixerTrack, ctx: _SolverContext) -> tuple[float, bool]:
    law_db = (
        float(trk.pan_law_db)
        if trk.pan_law_db is not None and math.isfinite(float(trk.pan_law_db))
        else ctx.pan_law_db
    )
    comp = ctx.pan_law_compensated if trk.pan_law_compensated is None else bool(trk.pan_law_compensated)
    return law_db, comp


def _deliver_outgoing(
    source_name: str,
    pre_sig: _ScaledSignal,
    post_sig: _ScaledSignal,
    pending_contribs: dict[str, list[_IncomingContrib]],
    in_deg: dict[str, int],
    ctx: _SolverContext,
) -> list[str]:
    """Queue audible outgoing contributions and return targets whose in-degree just hit zero."""
    src_trk = ctx.audio_tracks[source_name]
    trk_pan_db, trk_pan_comp = _effective_track_pan_law(src_trk, ctx)
    newly_ready: list[str] = []
    for edge_idx, edge in enumerate(ctx.outgoing[source_name]):
        target = edge.target
        if target not in in_deg:
            continue
        if edge.kind == "main":
            sig, send_db, send_lin = post_sig, 0.0, 1.0
        else:
            sig = pre_sig if edge.is_pre_fader else post_sig
            send_db = float(edge.send_volume_db or 0.0)
            send_lin = db_to_lin(send_db, ctx.limits)
        if sig.is_audible and send_lin > 0.0 and sig.peak_db is not None and (sig.peak_db + send_db) > MIN_SIGNAL_DB:
            pending_contribs[target].append(
                _IncomingContrib(source_name, sig, send_db, send_lin, src_trk, trk_pan_db, trk_pan_comp, edge_idx)
            )
        in_deg[target] -= 1
        if in_deg[target] == 0:
            newly_ready.append(target)
    return newly_ready


def _record_upstream_sources(
    node: SignalFlowNode,
    sources: list[str],
    order_rank: Mapping[str, int],
) -> None:
    ordered = sorted(set(sources), key=lambda s: order_rank.get(s, 0))
    for s in ordered:
        if s not in node.upstream_tracks:
            node.upstream_tracks.append(s)


def _node_is_leaf(name: str, ctx: _SolverContext) -> bool:
    lk = name.lower()
    return lk in ctx.leaf_map or (ctx.leaf_loader is not None and lk in ctx.gains_map)


def _build_kahn_state(
    ctx: _SolverContext,
) -> tuple[dict[str, int], dict[str, int], dict[str, list[_IncomingContrib]], deque[str]]:
    order_rank = {name: idx for idx, name in enumerate(ctx.order)}
    in_deg = {name: 0 for name in ctx.order}
    for src in ctx.order:
        for edge in ctx.outgoing[src]:
            if edge.target in in_deg:
                in_deg[edge.target] += 1
    pending: dict[str, list[_IncomingContrib]] = {name: [] for name in ctx.order}
    ready: deque[str] = deque(name for name in ctx.order if in_deg[name] == 0)
    return order_rank, in_deg, pending, ready


def _should_use_thread_pool(
    ctx: _SolverContext,
    leaf_eval_cache: dict[str, _LeafBaseEval | None] | None,
) -> bool:
    workers = min(_MAX_DAG_WORKERS, os.cpu_count() or 1)
    if workers <= 1:
        return False
    uncached_leaves = sum(
        1 for nm in ctx.order
        if _node_is_leaf(nm, ctx) and (leaf_eval_cache is None or nm.lower() not in leaf_eval_cache)
    )
    return uncached_leaves >= 2 or len(ctx.order) >= 8


def _resolve_bus_inline(
    name: str,
    contribs: list[_IncomingContrib],
    nodes: dict[str, SignalFlowNode],
    carry_out: dict[str, float],
    order_rank: Mapping[str, int],
    ctx: _SolverContext,
) -> tuple[_ScaledSignal, _ScaledSignal] | None:
    """Resolve empty or single-feeder bypass bus inline; return ``None`` if heavy sum is needed."""
    trk, node = ctx.audio_tracks[name], nodes[name]
    if not contribs:
        carry_out[name] = 0.0
        return _EMPTY_SIGNAL, _EMPTY_SIGNAL
    if len(contribs) == 1:
        bypass = _try_single_feeder_bypass(contribs[0], trk, ctx)
        if bypass is not None:
            in_sig, gov = bypass
            if in_sig.is_audible:
                _record_upstream_sources(node, [contribs[0].source_name], order_rank)
            in_carries = [carry_out.get(u, 0.0) for u in node.upstream_tracks]
            in_carry = (sum(in_carries) / len(in_carries)) if in_carries else 0.0
            pre_sig, post_sig, out_carry = _finalize_bus_node(trk, node, in_sig, gov, ctx, carry_db=in_carry)
            carry_out[name] = out_carry
            return pre_sig, post_sig
    return None


class _DagTraversalRunner:
    """Single-coordinator dynamic Kahn scheduler driving an optional ThreadPoolExecutor."""

    def __init__(
        self,
        nodes: dict[str, SignalFlowNode],
        ctx: _SolverContext,
        *,
        leaf_fader_shift_db: float,
        leaf_eval_cache: dict[str, _LeafBaseEval | None] | None,
        report_progress: bool,
    ) -> None:
        self.nodes = nodes
        self.ctx = ctx
        self.leaf_fader_shift_db = leaf_fader_shift_db
        self.leaf_eval_cache = leaf_eval_cache
        self.report_progress = report_progress
        self.order_rank, self.in_deg, self.pending, self.ready = _build_kahn_state(ctx)
        self.carry_out: dict[str, float] = {}
        self.total = len(ctx.order)
        self.done = 0
        self.had_missing_leaf = False
        self.in_flight: dict[Future[Any], tuple[str, str, list[_IncomingContrib] | None]] = {}

    def _finish_node(self, name: str, pre_sig: _ScaledSignal, post_sig: _ScaledSignal) -> None:
        self.done += 1
        if self.report_progress and self.ctx.progress_cb is not None:
            self.ctx.progress_cb(self.done, self.total, name)
        for nxt in _deliver_outgoing(name, pre_sig, post_sig, self.pending, self.in_deg, self.ctx):
            self.ready.append(nxt)

    def _complete_leaf(self, name: str, base: _LeafBaseEval | None) -> None:
        if base is None or base.err:
            self.had_missing_leaf = True
        if self.leaf_eval_cache is not None:
            self.leaf_eval_cache[name.lower()] = base
        self.carry_out[name] = 0.0
        pre_sig, post_sig = (
            _apply_leaf_eval(self.nodes[name], base, self.ctx, leaf_fader_shift_db=self.leaf_fader_shift_db)
            if base is not None else (_EMPTY_SIGNAL, _EMPTY_SIGNAL)
        )
        self._finish_node(name, pre_sig, post_sig)

    def _complete_bus(self, name: str, in_sig: _ScaledSignal, gov: str | None, srcs: list[str]) -> None:
        trk, node = self.ctx.audio_tracks[name], self.nodes[name]
        _record_upstream_sources(node, srcs, self.order_rank)
        in_carries = [self.carry_out.get(u, 0.0) for u in node.upstream_tracks]
        in_carry = (sum(in_carries) / len(in_carries)) if in_carries else 0.0
        pre_sig, post_sig, out_carry = _finalize_bus_node(trk, node, in_sig, gov, self.ctx, carry_db=in_carry)
        self.carry_out[name] = out_carry
        self._finish_node(name, pre_sig, post_sig)

    def _dispatch_ready(self, pool: ThreadPoolExecutor | None) -> None:
        while self.ready:
            if self.ctx.cancel_cb is not None and self.ctx.cancel_cb():
                raise InterruptedError("Signal-flow computation cancelled.")
            name = self.ready.popleft()
            trk, lk = self.ctx.audio_tracks[name], name.lower()
            if _node_is_leaf(name, self.ctx):
                if self.leaf_eval_cache is not None and lk in self.leaf_eval_cache:
                    self._complete_leaf(name, self.leaf_eval_cache[lk])
                elif pool is not None:
                    leaf_fut: Future[Any] = pool.submit(_load_and_measure_leaf_base, trk, self.ctx.leaf_map.get(lk), name, self.ctx)
                    self.in_flight[leaf_fut] = ("leaf", name, None)
                else:
                    self._complete_leaf(name, _load_and_measure_leaf_base(trk, self.ctx.leaf_map.get(lk), name, self.ctx))
            else:
                contribs = self.pending.pop(name, [])
                if len(contribs) > 1:
                    contribs.sort(key=lambda c: (self.order_rank.get(c.source_name, 0), c.edge_index))
                inline = _resolve_bus_inline(name, contribs, self.nodes, self.carry_out, self.order_rank, self.ctx)
                if inline is not None:
                    contribs.clear()
                    self._finish_node(name, inline[0], inline[1])
                elif pool is not None:
                    bus_fut: Future[Any] = pool.submit(_sum_and_measure_bus_inputs, contribs, trk, self.ctx)
                    self.in_flight[bus_fut] = ("bus", name, contribs)
                else:
                    in_sig, gov, srcs = _sum_and_measure_bus_inputs(contribs, trk, self.ctx)
                    contribs.clear()
                    self._complete_bus(name, in_sig, gov, srcs)

    def run(self) -> None:
        use_pool = _should_use_thread_pool(self.ctx, self.leaf_eval_cache)
        pool = ThreadPoolExecutor(max_workers=min(_MAX_DAG_WORKERS, os.cpu_count() or 1)) if use_pool else None
        try:
            self._dispatch_ready(pool)
            while self.in_flight:
                completed, _ = wait(self.in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in completed:
                    kind, name, contribs = self.in_flight.pop(fut)
                    if self.ctx.cancel_cb is not None and self.ctx.cancel_cb():
                        raise InterruptedError("Signal-flow computation cancelled.")
                    if kind == "leaf":
                        self._complete_leaf(name, fut.result())
                    else:
                        in_sig, gov, srcs = fut.result()
                        if contribs is not None:
                            contribs.clear()
                        self._complete_bus(name, in_sig, gov, srcs)
                self._dispatch_ready(pool)
        except BaseException:
            for fut in self.in_flight:
                fut.cancel()
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)


def _run_dag_traversal(
    nodes: dict[str, SignalFlowNode],
    ctx: _SolverContext,
    *,
    leaf_fader_shift_db: float = 0.0,
    leaf_eval_cache: dict[str, _LeafBaseEval | None] | None = None,
    report_progress: bool = True,
) -> bool:
    runner = _DagTraversalRunner(
        nodes, ctx, leaf_fader_shift_db=leaf_fader_shift_db,
        leaf_eval_cache=leaf_eval_cache, report_progress=report_progress,
    )
    runner.run()
    return runner.had_missing_leaf


def _compute_next_leaf_shift_step(
    nodes: Mapping[str, SignalFlowNode],
    limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
) -> float:
    """Return additional negative leaf-fader shift step (dB > 0) to relieve clamped intermediate busses."""
    if any(n.slot_a_blocked_error for n in nodes.values()):
        return 0.0
    max_excess = max((n.trim_clamped_excess_db for n in nodes.values() if not n.is_overridden), default=0.0)
    if max_excess <= _CONVERGENCE_TOL_DB:
        return 0.0
    margins: list[float] = []
    for n in nodes.values():
        if (
            n.track_type not in ("Audio", "Instrument")
            or n.post_fader_peak_db is None
            or n.is_muted
            or n.is_inactive
            or n.is_parallel_parked
            or n.vca_offset_db <= limits.parallel_inf_db
        ):
            continue
        fader_margin = min(n.recommended_fader_db, n.recommended_fader_db + n.vca_offset_db) - limits.leaf_shift_floor_db
        level_margin = n.post_fader_peak_db - (MIN_SIGNAL_DB + 1.0)
        margins.append(min(fader_margin, level_margin))
    if not margins:
        return 0.0
    max_safe_step = max(0.0, round(min(margins), 1))
    step = round(min(max_excess, max_safe_step), 1)
    return step if step >= 0.1 else 0.0


def _parse_overrides_map(bus_fader_overrides: Mapping[str, float] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in (bus_fader_overrides or {}).items():
        if not isinstance(k, str) or v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            out[k.lower()] = fv
    return out


def _init_signal_flow_nodes(
    ctx: _SolverContext,
    leaf_fader_shift_db: float,
) -> dict[str, SignalFlowNode]:
    nodes: dict[str, SignalFlowNode] = {}
    for name, trk in ctx.audio_tracks.items():
        lk = name.lower()
        if lk in ctx.leaf_map:
            inp = ctx.leaf_map[lk]
            meta: tuple[float, ...] | None = (
                inp.clip_gain_db, inp.fader_db, inp.baked_gain_db, inp.trim_gain_db,
            )
        else:
            meta = ctx.gains_map.get(lk)
        if meta is not None and abs(leaf_fader_shift_db) >= 0.05:
            clip = meta[0] if len(meta) >= 1 else 0.0
            fdr = meta[1] if len(meta) >= 2 else 0.0
            baked = meta[2] if len(meta) >= 3 else 0.0
            ltrim = meta[3] if len(meta) >= 4 else 0.0
            meta = (clip, fdr + leaf_fader_shift_db, baked, ltrim)
        nodes[name] = _make_initial_node(
            trk, meta, is_terminal=(name in ctx.terminal_nodes),
            is_post_terminal=(name in ctx.post_terminal_nodes), limits=ctx.limits,
        )
    return nodes


def _resolve_donor_trims(
    mixer: MixerSession,
    audio_tracks: Mapping[str, MixerTrack],
) -> dict[str, TrimPluginInfo]:
    if mixer.trim_policy is not None and mixer.trim_policy.donor_by_format:
        return dict(mixer.trim_policy.donor_by_format)
    if mixer.donor_trim_by_format is not None:
        return dict(mixer.donor_trim_by_format)
    pref = mixer.trim_policy.preferred_plugin_id if mixer.trim_policy is not None else "auto"
    active_tracks = [t for t in mixer.tracks if not t.is_inactive]
    donor_trim_by_format: dict[str, TrimPluginInfo] = {}
    for fmt in {t.format for t in audio_tracks.values()}:
        donor = select_preferred_trim_donor(active_tracks, fmt, preferred_plugin_id=pref)
        if donor is not None and donor.slot_a_trim is not None:
            donor_trim_by_format[fmt] = donor.slot_a_trim
    return donor_trim_by_format


def _solve_with_convergence(ctx: _SolverContext) -> tuple[dict[str, SignalFlowNode], float, int, bool]:
    can_converge = ctx.allow_leaf_convergence and ctx.stage_bus_faders and ctx.attenuate_only
    leaf_eval_cache: dict[str, _LeafBaseEval | None] | None = {} if can_converge else None
    leaf_shift_db, passes, nodes, had_missing = 0.0, 0, {}, False
    while True:
        passes += 1
        nodes = _init_signal_flow_nodes(ctx, leaf_shift_db)
        had_missing = _run_dag_traversal(
            nodes, ctx,
            leaf_fader_shift_db=leaf_shift_db,
            leaf_eval_cache=leaf_eval_cache,
            report_progress=(passes == 1),
        ) or had_missing
        if not can_converge or passes >= _MAX_CONVERGENCE_PASSES:
            break
        step = _compute_next_leaf_shift_step(nodes, ctx.limits)
        if step < 0.1:
            break
        leaf_shift_db = round(leaf_shift_db - step, 1)
    return nodes, leaf_shift_db, passes, had_missing


def _compute_cache_key(
    mixer: MixerSession,
    edges: list[SignalFlowEdge],
    gains_map: Mapping[str, tuple[float, ...]],
    leaf_file_signatures: Mapping[str, tuple[str, int, int] | None] | None,
    overrides_map: Mapping[str, float],
    cfg: Mapping[str, Any],
    opts: tuple[HostGainLimits, float, bool, bool, bool, bool, bool],
    extra_fingerprint: Mapping[str, Any] | None = None,
) -> str | None:
    if leaf_file_signatures is None:
        return None
    limits, pan_law, pan_comp, stage_buses, att_only, inc_sends, allow_conv = opts
    return build_signal_flow_cache_key(
        mixer, edges, gains_map, leaf_file_signatures, overrides_map, cfg,
        host_limits=limits, eff_pan_law=pan_law, pan_law_compensated=pan_comp,
        stage_bus_faders=stage_buses, attenuate_only=att_only,
        include_sends=inc_sends, allow_leaf_convergence=allow_conv,
        extra_fingerprint=extra_fingerprint,
    )


@dataclass(frozen=True, slots=True)
class _SolverBuildOptions:
    leaf_map: dict[str, LeafAudioInput]
    gains_map: dict[str, tuple[float, ...]]
    overrides_map: dict[str, float]
    session_sr: int
    eff_pan_law: float
    pan_law_compensated: bool
    host_limits: HostGainLimits
    stage_bus_faders: bool
    attenuate_only: bool
    strict_slot_a: bool
    allow_leaf_convergence: bool
    leaf_loader: Callable[[str], LeafAudioInput | None] | None
    progress_cb: Callable[[int, int, str], None] | None
    cancel_cb: Callable[[], bool] | None


def _build_solver_context(
    mixer: MixerSession,
    audio_tracks: dict[str, MixerTrack],
    edges: list[SignalFlowEdge],
    order: list[str],
    cfg: dict[str, Any],
    opts: _SolverBuildOptions,
) -> _SolverContext:
    outgoing: dict[str, list[SignalFlowEdge]] = {name: [] for name in audio_tracks}
    for edge in edges:
        outgoing[edge.source].append(edge)
    trim_policy = default_trim_policy_for_session(mixer, _resolve_donor_trims(mixer, audio_tracks))
    active_leaves = _active_main_leaf_names(audio_tracks, edges, opts.leaf_map, opts.gains_map, opts.host_limits)
    downstream_trim, terminal, post_terminal, has_trims = _analyze_trim_topology(
        audio_tracks, edges, trim_policy, limits=opts.host_limits, active_leaves=active_leaves,
    )
    return _SolverContext(
        order=order, audio_tracks=audio_tracks, outgoing=outgoing,
        leaf_map=opts.leaf_map, gains_map=opts.gains_map, overrides_map=opts.overrides_map,
        session_sr=opts.session_sr, pan_law_db=opts.eff_pan_law,
        target_peak_db=float(cfg.get("target_peak", -6.0)),
        target_rms_db=float(cfg.get("target_rms", -18.0)),
        stage_bus_faders=opts.stage_bus_faders, attenuate_only=opts.attenuate_only,
        max_bus_fader_db=max(0.0, opts.host_limits.fader_max_db - max(0.0, float(cfg.get("fader_headroom_db", 8.0)))),
        max_gain_db=float(cfg.get("max_gain_db", 24.0)),
        downstream_trim_nodes=downstream_trim, terminal_nodes=terminal, post_terminal_nodes=post_terminal,
        has_template_trims=has_trims, trim_policy=trim_policy,
        cfg=cfg, leaf_loader=opts.leaf_loader,
        progress_cb=opts.progress_cb, cancel_cb=opts.cancel_cb,
        strict_slot_a=opts.strict_slot_a, allow_leaf_convergence=opts.allow_leaf_convergence,
        pan_law_compensated=opts.pan_law_compensated, limits=opts.host_limits,
    )


def _parse_bus_outlier_overrides(raw: Mapping[str, bool] | None) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for k, v in (raw or {}).items():
        if isinstance(k, str) and isinstance(v, bool):
            out[k] = v
    return out


@dataclass(frozen=True, slots=True)
class _V13DispatchOpts:
    leaf_metadata: Mapping[str, Mapping[str, Any]] | None = None
    bus_outlier_overrides: Mapping[str, bool] = ()  # type: ignore[assignment]
    stem_print_taps: Sequence[tuple[str, str, float] | tuple[str, str, float, float | None]] = ()
    strict_groups: Sequence[tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None]] = ()
    dry_null_specs: Sequence[StrictPhaseGroupSpec] = ()
    leaf_filepaths: Mapping[str, str] | None = None
    streaming_budget: StreamingAnalysisBudget | None = None
    leaf_quant_step_db: float = 0.0
    fader_step_db: float = 0.1
    named_anchor_leaf: str | None = None
    include_sends: bool = False
    leaf_file_signatures: Mapping[str, tuple[str, int, int] | None] | None = None


def _build_v13_placement_extras(
    out: Any,
    sd: Any,
    leaf_metadata: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    return {
        "feasible": out.feasible, "max_balance_spread_db": out.path_report.max_spread_db,
        "dry_output_verified": out.dry_output_verified,
        "dry_output_peak_db": out.dry_output_peak_db, "dry_output_true_peak_db": out.dry_output_true_peak_db,
        "true_peak_unverified": out.true_peak_unverified, "ride_room_reduced": out.ride_room_reduced,
        "max_ride_room_shortfall_db": out.max_ride_room_shortfall_db,
        "reduced_allowance_disclosed": out.reduced_allowance_disclosed,
        "optional_cuts_split": out.optional_cuts_split,
        "cut_potentials": out.cut_potentials, "cut_labels": out.cut_labels,
        "taper_health": out.taper_health,
        "post_headroom_enabled": out.post_headroom_enabled,
        "post_max_peak_db": out.post_max_peak_db,
        "post_headroom_bindings": out.post_headroom_bindings,
        "path_witnesses": {nm: {"min_path": list(w[0]), "max_path": list(w[1])} for nm, w in out.path_report.witness_paths.items()},
        "conflict_diagnostics": list(out.conflict_diagnostics),
        "cancellation_silent_nodes": list(out.cancellation_silent_nodes),
        "stem_print_results": list(out.stem_print_results),
        "strict_group_results": list(out.strict_group_results),
        "dry_null_results": list(out.dry_null_results),
        "has_neutral_leaf_metadata": any(
            bool(m.get("has_intrinsic", "intrinsic_gain_db" in m)) for m in (leaf_metadata or {}).values()
        ),
        "streaming_diagnostics": (
            {
                "block_frames": sd.block_frames, "max_working_bytes": sd.max_working_bytes,
                "effective_workers": sd.effective_workers,
                "peak_live_blocks": sd.peak_live_blocks, "peak_working_bytes": sd.peak_working_bytes,
                "total_frames_processed": sd.total_frames_processed,
                "replay_count": sd.replay_count, "budget_exceeded": sd.budget_exceeded,
                "meter_version": sd.meter_version,
            }
            if sd is not None else None
        ),
    }


def _run_v13_dispatch(
    ctx: _SolverContext,
    edges: list[SignalFlowEdge],
    cfg: Mapping[str, Any],
    v13_opts: _V13DispatchOpts,
) -> tuple[dict[str, SignalFlowNode], float, bool, dict[str, Any], dict[str, Any]]:
    nodes = _init_signal_flow_nodes(ctx, 0.0)
    eff_q = v13_opts.leaf_quant_step_db if v13_opts.leaf_quant_step_db > 0.0 else float(cfg.get("_clip_gain_quant_margin_db", 0.0) or 0.0)
    strict_by_id: dict[str, tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None]] = {}
    for g in v13_opts.strict_groups:
        strict_by_id[g[0]] = g
    for spec in v13_opts.dry_null_specs:
        strict_by_id[spec.group_id] = (spec.group_id, tuple(spec.members), spec.comparison_tap or None)
    all_strict = list(strict_by_id.values())
    p_cfg = build_placement_config(
        cfg,
        stage_bus_faders=ctx.stage_bus_faders, attenuate_only=ctx.attenuate_only,
        lock_leaves=(not ctx.allow_leaf_convergence),
        leaf_quant_step_db=eff_q, fader_step_db=v13_opts.fader_step_db,
        named_anchor_leaf=v13_opts.named_anchor_leaf,
        bus_fader_overrides=ctx.overrides_map, bus_outlier_overrides=v13_opts.bus_outlier_overrides,
        stem_print_taps=v13_opts.stem_print_taps, strict_groups=all_strict,
    )
    runner_in = V13RunnerInput(
        order=ctx.order, edges=edges, audio_tracks=ctx.audio_tracks, nodes=nodes,
        leaf_map=ctx.leaf_map, gains_map=ctx.gains_map, leaf_metadata=v13_opts.leaf_metadata or {},
        session_sr=ctx.session_sr, pan_law_db=ctx.pan_law_db, pan_law_comp=ctx.pan_law_compensated,
        limits=ctx.limits, trim_policy=ctx.trim_policy,
        terminal_nodes=ctx.terminal_nodes, post_terminal_nodes=ctx.post_terminal_nodes,
        has_trim_capability=ctx.has_template_trims, placement_cfg=p_cfg, cfg=cfg,
        leaf_loader=ctx.leaf_loader, leaf_filepaths=dict(v13_opts.leaf_filepaths or {}),
        leaf_file_signatures=dict(v13_opts.leaf_file_signatures) if v13_opts.leaf_file_signatures is not None else None,
        dry_null_specs=tuple(v13_opts.dry_null_specs), streaming_budget=v13_opts.streaming_budget,
        include_sends=v13_opts.include_sends,
        progress_cb=ctx.progress_cb, cancel_cb=ctx.cancel_cb,
    )
    res = run_v13_signal_flow(runner_in)
    out = res.outcome
    extras = _build_v13_placement_extras(out, res.streaming_diagnostics, v13_opts.leaf_metadata)
    gmeta: dict[str, Any] = {
        "cut_potentials": out.cut_potentials, "cut_labels": out.cut_labels,
        "cut_members": out.cut_members, "optional_cuts_split": out.optional_cuts_split,
        "headroom_mode": p_cfg.headroom_mode, "strict_bus_relaxation": p_cfg.strict_bus_relaxation,
        "post_headroom_enabled": out.post_headroom_enabled,
        "post_max_peak_db": out.post_max_peak_db,
        "post_headroom_bindings": out.post_headroom_bindings,
    }
    return nodes, out.leaf_cut_shift_db, res.had_missing_leaf, extras, gmeta


def _assemble_graph(
    mixer: MixerSession,
    ctx: _SolverContext,
    edges: list[SignalFlowEdge],
    cycles: list[list[str]],
    cfg: Mapping[str, Any],
    solver_mode: str,
    v13_opts: _V13DispatchOpts,
) -> tuple[SignalFlowGraph, bool]:
    use_v13 = ctx.attenuate_only and solver_mode == "v13"
    if use_v13:
        nodes, leaf_shift_db, had_missing, extras, gmeta = _run_v13_dispatch(ctx, edges, cfg, v13_opts)
        passes = 1
    else:
        nodes, leaf_shift_db, passes, had_missing = _solve_with_convergence(ctx)
        raw_pm = cfg.get("fader_post_max_peak_db", -1.0)
        try:
            pm_f = float(raw_pm)
        except (TypeError, ValueError):
            pm_f = -1.0
        pm_clamped = max(-24.0, min(0.0, pm_f)) if math.isfinite(pm_f) else -1.0
        extras, gmeta = {}, {
            "cut_potentials": {}, "cut_labels": {}, "cut_members": {}, "optional_cuts_split": False,
            "headroom_mode": normalize_headroom_mode(cfg.get("fader_headroom_mode", HEADROOM_MODE_AUTO_BALANCED)),
            "strict_bus_relaxation": bool(cfg.get("fader_strict_bus_relaxation", False)),
            "post_headroom_enabled": bool(cfg.get("fader_post_headroom_enabled", True)),
            "post_max_peak_db": pm_clamped,
            "post_headroom_bindings": {},
        }
    blocked = {name: n.slot_a_blocked_error for name, n in nodes.items() if n.slot_a_blocked_error}
    val_rep = validate_signal_flow_balance(
        mixer, nodes, edges, attenuate_only=ctx.attenuate_only, stage_bus_faders=ctx.stage_bus_faders,
        passes=passes, leaf_fader_shift_db=leaf_shift_db, parallel_inf_db=ctx.limits.parallel_inf_db,
        slot_label=ctx.trim_policy.slot_label, solver_mode=solver_mode,
        headroom_mode=str(gmeta["headroom_mode"]), placement_extras=extras or None,
    )
    graph = SignalFlowGraph(
        ctx.session_sr, ctx.target_peak_db, ctx.target_rms_db, ctx.pan_law_db, str(cfg.get("dbfs_convention", "standard")),
        ctx.order, nodes, edges, cycles, {}, round(leaf_shift_db, 2), blocked, val_rep.to_dict(),
        pan_law_compensated=ctx.pan_law_compensated, slot_label=ctx.trim_policy.slot_label,
        cut_potentials=gmeta["cut_potentials"], cut_labels=gmeta["cut_labels"],
        cut_members=gmeta["cut_members"], optional_cuts_split=bool(gmeta["optional_cuts_split"]),
        solver_mode=solver_mode, headroom_mode=str(gmeta["headroom_mode"]),
        strict_bus_relaxation=bool(gmeta["strict_bus_relaxation"]),
        post_headroom_enabled=bool(gmeta["post_headroom_enabled"]),
        post_max_peak_db=float(gmeta["post_max_peak_db"]),
        post_headroom_bindings=dict(gmeta["post_headroom_bindings"]),
        bus_outlier_overrides=dict(v13_opts.bus_outlier_overrides),
    )
    return graph, had_missing


def _v13_cache_extra_fingerprint(v13_opts: _V13DispatchOpts) -> dict[str, Any]:
    return {
        "bus_out": sorted(v13_opts.bus_outlier_overrides.items()),
        "leaf_meta": sorted((k.lower(), sorted(v.items())) for k, v in (v13_opts.leaf_metadata or {}).items()),
        "taps": list(v13_opts.stem_print_taps),
        "strict": [(g[0], list(g[1]), g[2] if len(g) >= 3 else None) for g in v13_opts.strict_groups],
        "dry_null": [
            (s.group_id, s.comparison_tap, list(s.members), s.limits.max_residual_peak_db, s.limits.max_residual_rms_db, s.limits.max_relative_energy_db)
            for s in v13_opts.dry_null_specs
        ],
        "lq": round(float(v13_opts.leaf_quant_step_db), 4),
        "fs": round(float(v13_opts.fader_step_db), 4),
        "anc": v13_opts.named_anchor_leaf,
    }


def build_signal_flow(
    mixer: MixerSession,
    leaf_audio: Mapping[str, LeafAudioInput] | None = None,
    config: Mapping[str, Any] | None = None,
    *,
    host_limits: HostGainLimits = PROTOOLS_GAIN_LIMITS,
    pan_law_db: float | None = None,
    pan_law_compensated: bool = False,
    stage_bus_faders: bool = True,
    attenuate_only: bool = False,
    include_sends: bool = False,
    strict_slot_a: bool = True,
    allow_missing_donor: bool = False,
    allow_leaf_convergence: bool = False,
    leaf_loader: Callable[[str], LeafAudioInput | None] | None = None,
    leaf_gains: Mapping[str, tuple[float, ...]] | None = None,
    leaf_file_signatures: Mapping[str, tuple[str, int, int] | None] | None = None,
    bus_fader_overrides: Mapping[str, float] | None = None,
    bus_outlier_overrides: Mapping[str, bool] | None = None,
    leaf_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    stem_print_taps: Sequence[tuple[str, str, float] | tuple[str, str, float, float | None]] | None = None,
    strict_groups: Sequence[tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None]] | None = None,
    dry_null_specs: Sequence[StrictPhaseGroupSpec] | None = None,
    leaf_filepaths: Mapping[str, str] | None = None,
    streaming_budget: StreamingAnalysisBudget | None = None,
    leaf_quant_step_db: float = 0.0,
    fader_step_db: float = 0.1,
    named_anchor_leaf: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Reconstruct a DAW signal-flow DAG, sum audio in float64, and stage bus trims/faders."""
    del allow_missing_donor
    cfg = dict(config or {})
    eff_pan_law = float(pan_law_db) if pan_law_db is not None else float(cfg.get("pan_law_db", cfg.get("protools_pan_law_db", -3.0)))
    leaf_map = {k.lower(): v for k, v in (leaf_audio or {}).items()}
    gains_map = {k.lower(): v for k, v in (leaf_gains or {}).items()}
    overrides_map = _parse_overrides_map(bus_fader_overrides)
    solver_mode = str(cfg.get("_rebalance_solver_mode", "v13")).strip().lower()
    if solver_mode not in ("v13", "legacy_p100", "legacy_v12"):
        solver_mode = "v13"
    session_sr = mixer.sample_rate if mixer.sample_rate > 0 else next((i.samplerate for i in leaf_map.values() if i.samplerate > 0), 48000)
    audio_tracks, edges = _build_routing_edges(mixer, include_sends=include_sends, limits=host_limits)
    order, cycles = _topological_sort(list(audio_tracks), edges)
    v13_opts = _V13DispatchOpts(
        leaf_metadata=leaf_metadata, bus_outlier_overrides=_parse_bus_outlier_overrides(bus_outlier_overrides),
        stem_print_taps=tuple(stem_print_taps or ()), strict_groups=tuple(strict_groups or ()),
        dry_null_specs=tuple(dry_null_specs or ()), leaf_filepaths=leaf_filepaths,
        streaming_budget=streaming_budget,
        leaf_quant_step_db=leaf_quant_step_db, fader_step_db=fader_step_db, named_anchor_leaf=named_anchor_leaf,
        include_sends=include_sends, leaf_file_signatures=leaf_file_signatures,
    )
    cache_key = None if (leaf_map or streaming_budget is not None) else _compute_cache_key(
        mixer, edges, gains_map, leaf_file_signatures, overrides_map, cfg,
        (host_limits, eff_pan_law, pan_law_compensated, stage_bus_faders, attenuate_only, include_sends, allow_leaf_convergence),
        extra_fingerprint=_v13_cache_extra_fingerprint(v13_opts),
    )
    if cache_key is not None and (cached := get_cached_signal_flow(cache_key)) is not None:
        if progress_cb is not None:
            progress_cb(len(order), len(order), "Cached")
        if strict_slot_a and cached.blocked_nodes:
            raise ValueError(format_blocked_buses_error(cached.blocked_nodes, slot_label=cached.slot_label))
        return cached
    build_opts = _SolverBuildOptions(
        leaf_map=leaf_map, gains_map=gains_map, overrides_map=overrides_map,
        session_sr=session_sr, eff_pan_law=eff_pan_law, pan_law_compensated=pan_law_compensated,
        host_limits=host_limits, stage_bus_faders=stage_bus_faders, attenuate_only=attenuate_only,
        strict_slot_a=strict_slot_a, allow_leaf_convergence=allow_leaf_convergence,
        leaf_loader=leaf_loader, progress_cb=progress_cb, cancel_cb=cancel_cb,
    )
    ctx = _build_solver_context(mixer, audio_tracks, edges, order, cfg, build_opts)
    graph, had_missing = _assemble_graph(mixer, ctx, edges, cycles, cfg, solver_mode, v13_opts)
    if cache_key is not None and not had_missing and not any(n.non_finite_error for n in graph.nodes.values()):
        store_cached_signal_flow(cache_key, graph)
    if strict_slot_a and graph.blocked_nodes:
        raise ValueError(format_blocked_buses_error(graph.blocked_nodes, slot_label=ctx.trim_policy.slot_label))
    return graph
