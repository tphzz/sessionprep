"""DAW-agnostic balance validation, path tracing, and semantic-tier DAG layout for Signal Flow."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import math
from typing import Any

_PARALLEL_INF_DB = -140.0
_BALANCE_TOL_DB = 0.15
_V13_BALANCE_TOL_DB = 0.10
DRY_OUTPUT_SCOPE_NOTE = (
    "Covers the checked dry routes and print taps. "
    "Later plugin processing and FX returns can still cause clipping."
)

COLUMN_TITLES: tuple[str, ...] = (
    "AUDIO TRACKS",
    "ROUTING FOLDERS",
    "SUBGROUP AUXES",
    "STEM AUXES",
    "MIX BUS CHAIN",
    "MASTER",
)
COLUMN_WIDTHS: tuple[int, ...] = (172, 148, 184, 184, 198, 160)
COLUMN_GAP_X = 34
ROW_GAP_Y = 16
CANVAS_PAD_X = 16
CANVAS_PAD_Y = 38


@dataclass(frozen=True)
class PreFaderSendCaveat:
    """Active pre-fader send whose level shifts relative to post-fader main due to gain staging."""

    source: str
    destination: str
    slot: str
    shift_db: float


@dataclass
class BalanceValidationReport:
    """Formal mathematical verification of rough-mix balance and solver convergence."""

    status: str = "verified"  # verified | converged_shifted | override_drift | caveat | unconverged | blocked | error
    converged: bool = True
    passes: int = 1
    leaf_fader_shift_db: float = 0.0
    global_path_delta_db: float | None = None
    max_balance_spread_db: float = 0.0
    active_leaf_count: int = 0
    staged_bus_count: int = 0
    unsimulated_insert_busses: list[str] = field(default_factory=list)
    unsimulated_insert_count: int = 0
    track_path_deltas: dict[str, float] = field(default_factory=dict)
    bus_net_deltas: dict[str, float] = field(default_factory=dict)
    overridden_busses: dict[str, float] = field(default_factory=dict)
    clamped_busses: dict[str, float] = field(default_factory=dict)
    blocked_busses: dict[str, str] = field(default_factory=dict)
    non_finite_nodes: dict[str, str] = field(default_factory=dict)
    pre_fader_send_caveats: list[PreFaderSendCaveat] = field(default_factory=list)
    summary: str = ""
    # Schema v13 dry-balance, dry-output, cut, taper-health, and Phase 3 verification diagnostics
    solver_mode: str = "v13"
    headroom_mode: str = "auto_balanced"
    dry_balance_verified: bool = False
    dry_output_verified: bool | None = None
    dry_output_peak_db: float | None = None
    dry_output_true_peak_db: float | None = None
    dry_output_scope_note: str = DRY_OUTPUT_SCOPE_NOTE
    true_peak_unverified: bool = False
    ride_room_reduced: bool = False
    max_ride_room_shortfall_db: float = 0.0
    reduced_allowance_disclosed: bool = False
    optional_cuts_split: bool = False
    cut_count: int = 0
    cut_potentials: dict[str, float] = field(default_factory=dict)
    cut_labels: dict[str, str] = field(default_factory=dict)
    taper_health: dict[str, Any] = field(default_factory=dict)
    path_witnesses: dict[str, Any] = field(default_factory=dict)
    conflict_diagnostics: list[str] = field(default_factory=list)
    cancellation_silent_nodes: list[str] = field(default_factory=list)
    stem_print_results: list[dict[str, Any]] = field(default_factory=list)
    strict_group_results: list[dict[str, Any]] = field(default_factory=list)
    dry_null_results: list[dict[str, Any]] = field(default_factory=list)
    verification_boundary: str = "plan"
    streaming_diagnostics: dict[str, Any] | None = None
    post_headroom_enabled: bool = True
    post_max_peak_db: float = -1.0
    post_headroom_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    output_blocked_buses: list[str] = field(default_factory=list)
    output_blocked_reasons: dict[str, str] = field(default_factory=dict)
    output_blocked_leaf_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphLayoutNode:
    """Positioned node card in the semantic-tier Signal Flow DAG view."""

    name: str
    column: int
    role: str  # leaf | folder | bus | terminal | exempt | master | blocked
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class GraphLayoutEdge:
    """Directed routing edge between two positioned DAG nodes."""

    source: str
    target: str
    bus_name: str
    kind: str = "main"
    is_pre_fader: bool = False
    is_intra_column: bool = False


@dataclass(frozen=True)
class SignalFlowGraphLayout:
    """Complete pure-Python layout geometry for rendering the Signal Flow DAG."""

    columns: list[tuple[int, str, float, float]]
    nodes: dict[str, GraphLayoutNode]
    edges: list[GraphLayoutEdge]
    canvas_width: float
    canvas_height: float


@dataclass(frozen=True)
class PathTraceResult:
    """Upstream/downstream highlight set and algebraic path equation for a selected node."""

    selected_node: str
    representative_leaf: str | None
    highlighted_nodes: frozenset[str]
    highlighted_edges: frozenset[tuple[str, str]]
    path_nodes: tuple[str, ...]
    total_delta_db: float | None
    equation_text: str


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_nodes_and_edges(graph: Any) -> tuple[dict[str, Any], list[Any], list[str]]:
    nodes = _get(graph, "nodes") or {}
    edges = list(_get(graph, "edges") or ())
    order = list(_get(graph, "topological_order") or nodes.keys())
    return dict(nodes), edges, order


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _fmt_signed(val: float, *, explicit_zero: bool = False) -> str:
    v = 0.0 if abs(val) < 0.05 else round(float(val), 1)
    if v == 0.0:
        return "+0.0" if explicit_zero else "0.0"
    return f"+{v:.1f}" if v > 0 else f"{v:.1f}"


def _active_template_trim_db(node: Any) -> float:
    return _safe_float(_get(node, "template_trim_db", 0.0)) if _get(node, "slot_a_trim_active", False) else 0.0


def _is_active_node(node: Any) -> bool:
    return not _get(node, "is_muted") and not _get(node, "is_inactive") and not _get(node, "is_parallel_parked")


def _send_destination_name(snd: Any) -> str:
    dest_bus = getattr(snd, "destination_bus", None)
    if isinstance(dest_bus, str) and dest_bus:
        return dest_bus
    dest_ref = getattr(snd, "destination", None)
    return str(getattr(dest_ref, "name", "") or "") if dest_ref is not None else ""


def _scan_pre_fader_send_caveats(
    session_like: Any,
    nodes: Mapping[str, Any],
    *,
    parallel_inf_db: float = _PARALLEL_INF_DB,
) -> list[PreFaderSendCaveat]:
    """Find active pre-fader sends whose level shifts relative to post-fader main (even when include_sends=False)."""
    caveats: list[PreFaderSendCaveat] = []
    for trk in getattr(session_like, "tracks", ()):
        node = nodes.get(trk.name)
        if node is None or not _is_active_node(node):
            continue
        ttype = str(_get(node, "track_type", ""))
        if ttype in ("Audio", "Instrument"):
            if _get(node, "pre_fader_peak_db") is None:
                continue
            shift_db = round(-_safe_float(_get(node, "recommended_fader_db", 0.0)), 1)
        elif _get(node, "staging_strategy") in ("trim_and_fader", "trim_only"):
            shift_db = round(_safe_float(_get(node, "recommended_trim_db", 0.0)) - _active_template_trim_db(node), 1)
        else:
            continue
        if abs(shift_db) < 0.05:
            continue
        for snd in getattr(trk, "sends", ()):
            if not snd.is_pre_fader or snd.is_muted:
                continue
            if snd.volume_db is not None and snd.volume_db <= parallel_inf_db:
                continue
            dest = _send_destination_name(snd)
            if dest:
                caveats.append(PreFaderSendCaveat(trk.name, dest, snd.slot, shift_db))
    return caveats


def _main_outgoing_map(edges: list[Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for edge in edges:
        if _get(edge, "kind", "main") == "main":
            out.setdefault(str(_get(edge, "source")), []).append(str(_get(edge, "target")))
    return out


def _leaf_total_delta(node: Any) -> float:
    return (
        _safe_float(_get(node, "baked_gain_db", 0.0))
        + _safe_float(_get(node, "clip_gain_db", 0.0))
        + _safe_float(_get(node, "leaf_trim_db", 0.0))
        + _safe_float(_get(node, "recommended_fader_db", 0.0))
    )


def _has_disconnected_output(node: Any) -> bool:
    if _get(node, "track_type") == "Master":
        return False
    if isinstance(node, Mapping):
        return "output_bus" in node and not node.get("output_bus")
    return not _get(node, "output_bus")


def _trace_leaf_path_and_sink(
    leaf_name: str,
    nodes: Mapping[str, Any],
    main_out: Mapping[str, list[str]],
) -> tuple[float, str] | None:
    leaf = nodes[leaf_name]
    if not _is_active_node(leaf) or _get(leaf, "post_fader_peak_db") is None:
        return None
    if _has_disconnected_output(leaf):
        return None
    total = _leaf_total_delta(leaf)
    visited: set[str] = {leaf_name}
    cur = leaf_name
    while True:
        raw_nxts = [n for n in main_out.get(cur, ()) if n in nodes and n not in visited]
        if not raw_nxts:
            if cur != leaf_name and _has_disconnected_output(nodes[cur]):
                return None
            break
        active_nxts = [n for n in raw_nxts if _is_active_node(nodes[n])]
        if not active_nxts:
            return None
        nxt = active_nxts[0]
        visited.add(nxt)
        total += _safe_float(_get(nodes[nxt], "net_gain_delta_db", 0.0))
        cur = nxt
    cur_nd = nodes[cur]
    sink_key = (
        f"master:{cur}"
        if str(_get(cur_nd, "track_type", "")) == "Master"
        else f"out:{str(_get(cur_nd, 'output_bus', '') or cur)}"
    )
    return round(total, 2), sink_key


def _trace_leaf_path_delta(
    leaf_name: str,
    nodes: Mapping[str, Any],
    main_out: Mapping[str, list[str]],
) -> float | None:
    res = _trace_leaf_path_and_sink(leaf_name, nodes, main_out)
    return res[0] if res is not None else None


def _realized_spread_by_sink(
    nodes: Mapping[str, Any],
    main_out: Mapping[str, list[str]],
    track_deltas: Mapping[str, float],
) -> float:
    by_sink: dict[str, list[float]] = {}
    for name, delta in track_deltas.items():
        if not math.isfinite(delta):
            continue
        traced = _trace_leaf_path_and_sink(name, nodes, main_out)
        sink_key = traced[1] if traced is not None else "__default__"
        by_sink.setdefault(sink_key, []).append(delta)
    return round(
        max((max(g) - min(g) for g in by_sink.values() if len(g) >= 2), default=0.0),
        3,
    )


def _node_block_reason(node: Any) -> str:
    if _get(node, "is_inactive"):
        return "inactive"
    if _get(node, "is_muted"):
        return "muted"
    if _get(node, "is_parallel_parked"):
        return "parked at -\u221e dB"
    return ""


def _find_output_blocking_buses(
    nodes: Mapping[str, Any],
    main_out: Mapping[str, list[str]],
) -> tuple[list[str], dict[str, str], int]:
    """Identify muted/inactive/parked downstream buses ONLY when >0 audible tracks exist yet 0 reach live output."""
    audible_leaves = [
        nm for nm, nd in nodes.items()
        if str(_get(nd, "track_type", "")) in ("Audio", "Instrument")
        and _is_active_node(nd)
        and not _has_disconnected_output(nd)
        and any(
            _get(nd, k) is not None
            for k in ("post_fader_peak_db", "pre_fader_peak_db", "pre_insert_peak_db")
        )
    ]
    if not audible_leaves:
        return [], {}, 0
    blocked_reasons: dict[str, str] = {}
    for leaf in audible_leaves:
        queue: deque[str] = deque([leaf])
        visited: set[str] = {leaf}
        while queue:
            cur = queue.popleft()
            raw_nxts = [n for n in main_out.get(cur, ()) if n in nodes]
            if not raw_nxts:
                if not _has_disconnected_output(nodes[cur]):
                    return [], {}, 0
                continue
            for nxt in raw_nxts:
                if not _is_active_node(nodes[nxt]):
                    blocked_reasons.setdefault(nxt, _node_block_reason(nodes[nxt]))
                elif nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    if not blocked_reasons:
        return [], {}, 0
    ordered = [nm for nm in nodes if nm in blocked_reasons]
    return ordered, {nm: blocked_reasons[nm] for nm in ordered}, len(audible_leaves)


def _format_output_blocked_summary(rep: BalanceValidationReport) -> str:
    buses = rep.output_blocked_buses
    reasons = {rep.output_blocked_reasons.get(b, "") for b in buses if rep.output_blocked_reasons.get(b)}
    if reasons == {"parked at -\u221e dB"}:
        reason_lbl = "-\u221e dB parked"
    elif reasons == {"muted"}:
        reason_lbl = "muted"
    elif reasons == {"inactive"}:
        reason_lbl = "inactive"
    else:
        reason_lbl = "muted/parked"
    preview = ", ".join(buses[:4]) + (f" (+{len(buses) - 4} more)" if len(buses) > 4 else "")
    bus_word = "bus" if len(buses) == 1 else "busses"
    trk_word = "track" if rep.output_blocked_leaf_count == 1 else "tracks"
    return f"0 of {rep.output_blocked_leaf_count} {trk_word} reach output \u2014 blocked by {reason_lbl} {bus_word}: {preview}"


def _format_validation_summary(
    rep: BalanceValidationReport,
    *,
    attenuate_only: bool,
    stage_bus_faders: bool = True,
    slot_label: str = "Slot A",
) -> str:
    if rep.status == "error" and rep.non_finite_nodes:
        first, err = next(iter(rep.non_finite_nodes.items()))
        extra = f" (+{len(rep.non_finite_nodes) - 1} more)" if len(rep.non_finite_nodes) > 1 else ""
        return f"Non-finite audio quarantined on {first}{extra}: {err}"
    if rep.status == "blocked":
        first, err = next(iter(rep.blocked_busses.items()))
        short_err = err.split(":", 1)[-1].strip() if ":" in err else err
        extra = f" (+{len(rep.blocked_busses) - 1} more)" if len(rep.blocked_busses) > 1 else ""
        return f"{slot_label} blocked on {first}{extra}: {short_err}"
    if rep.status == "override_drift":
        names = ", ".join(f"{k} {_fmt_signed(v)} dB" for k, v in list(rep.overridden_busses.items())[:2])
        return f"Balance shifted by override ({names} \u00b7 spread {rep.max_balance_spread_db:.1f} dB)"
    if rep.status == "unconverged":
        if rep.clamped_busses:
            first, exc = next(iter(rep.clamped_busses.items()))
            return (
                f"Could not converge {first} within fader limits "
                f"(+{exc:.1f} dB above target \u00b7 balance preserved \u00b1{rep.max_balance_spread_db:.1f} dB)"
            )
        return f"Balance spread {rep.max_balance_spread_db:.1f} dB across {rep.active_leaf_count} tracks"
    if rep.status == "caveat":
        if rep.output_blocked_buses:
            return _format_output_blocked_summary(rep)
        n = len(rep.pre_fader_send_caveats)
        return f"Main balance verified (\u00b1{rep.max_balance_spread_db:.1f} dB) \u00b7 {n} pre-fader send{'s' if n != 1 else ''} shifted by gain staging"
    if rep.status == "converged_shifted":
        return (
            f"Balance converged via {_fmt_signed(rep.leaf_fader_shift_db)} dB global leaf fader shift "
            f"(Pass {rep.passes} \u00b7 \u00b1{rep.max_balance_spread_db:.1f} dB)"
        )
    if not attenuate_only:
        if not stage_bus_faders and rep.staged_bus_count == 0:
            return "Gain staging off (0 busses staged)"
        return f"Unity-fader staging active ({rep.staged_bus_count} busses staged)"
    delta_txt = f"Global path \u0394: {_fmt_signed(rep.global_path_delta_db)} dB" if rep.global_path_delta_db is not None else "No active leaves"
    return (
        f"File-level balance verified (\u00b1{rep.max_balance_spread_db:.1f} dB across {rep.active_leaf_count} tracks) "
        f"\u00b7 {delta_txt} \u00b7 {rep.staged_bus_count} staged busses"
    )


def _collect_validation_metrics(
    nodes: Mapping[str, Any],
    main_out: Mapping[str, list[str]],
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, str],
    dict[str, str],
    list[str],
    int,
    int,
]:
    track_deltas: dict[str, float] = {}
    bus_deltas: dict[str, float] = {}
    overridden: dict[str, float] = {}
    clamped: dict[str, float] = {}
    blocked: dict[str, str] = {}
    non_finite: dict[str, str] = {}
    unsim_ins: list[str] = []
    unsim_count = 0
    staged_count = 0
    for name, node in nodes.items():
        ttype = str(_get(node, "track_type", ""))
        if _get(node, "non_finite_error"):
            non_finite[name] = str(_get(node, "non_finite_error"))
        if _get(node, "slot_a_blocked_error"):
            blocked[name] = str(_get(node, "slot_a_blocked_error"))
        if ttype in ("Audio", "Instrument"):
            if not _get(node, "is_balance_excluded", False):
                delta = _trace_leaf_path_delta(name, nodes, main_out)
                if delta is not None:
                    track_deltas[name] = delta
            continue
        if _get(node, "staged"):
            staged_count += 1
            bus_deltas[name] = round(_safe_float(_get(node, "net_gain_delta_db", 0.0)), 2)
        if _get(node, "is_overridden"):
            overridden[name] = round(
                _safe_float(_get(node, "recommended_fader_db", 0.0)) - _safe_float(_get(node, "auto_fader_db", 0.0)), 1,
            )
        exc = _safe_float(_get(node, "trim_clamped_excess_db", 0.0))
        if exc > _BALANCE_TOL_DB and not _get(node, "is_overridden"):
            clamped[name] = round(exc, 2)
        trim_names = {
            nm for nm in (_get(node, "slot_a_trim_plugin"), _get(node, "slot_a_trim_replaced_plugin")) if nm
        }
        raw_ins = list(_get(node, "active_inserts") or ())
        non_trim_ins = raw_ins[1:] if (trim_names and raw_ins and raw_ins[0] in trim_names) else raw_ins
        if non_trim_ins and _get(node, "pre_fader_peak_db") is not None and _is_active_node(node):
            unsim_ins.append(name)
            unsim_count += len(non_trim_ins)
    return track_deltas, bus_deltas, overridden, clamped, blocked, non_finite, unsim_ins, unsim_count, staged_count


def _apply_placement_extras(
    rep: BalanceValidationReport,
    ex: Mapping[str, Any],
    *,
    dry_bal_ok: bool,
    solver_mode: str,
    headroom_mode: str,
) -> None:
    cut_pots = dict(ex.get("cut_potentials") or {})
    rep.solver_mode = solver_mode
    rep.headroom_mode = headroom_mode
    rep.dry_balance_verified = dry_bal_ok
    rep.dry_output_verified = (
        bool(ex["dry_output_verified"]) if "dry_output_verified" in ex else None
    )
    rep.dry_output_peak_db = ex.get("dry_output_peak_db")
    rep.dry_output_true_peak_db = ex.get("dry_output_true_peak_db")
    rep.dry_output_scope_note = DRY_OUTPUT_SCOPE_NOTE
    rep.true_peak_unverified = bool(ex.get("true_peak_unverified", False))
    rep.ride_room_reduced = bool(ex.get("ride_room_reduced", False))
    rep.max_ride_room_shortfall_db = float(ex.get("max_ride_room_shortfall_db", 0.0))
    rep.reduced_allowance_disclosed = bool(ex.get("reduced_allowance_disclosed", False))
    rep.optional_cuts_split = bool(ex.get("optional_cuts_split", False))
    rep.cut_count = len(cut_pots)
    rep.cut_potentials = cut_pots
    rep.cut_labels = dict(ex.get("cut_labels") or {})
    rep.taper_health = dict(ex.get("taper_health") or {})
    rep.path_witnesses = dict(ex.get("path_witnesses") or {})
    rep.conflict_diagnostics = list(ex.get("conflict_diagnostics") or ())
    rep.cancellation_silent_nodes = list(ex.get("cancellation_silent_nodes") or ())
    rep.stem_print_results = list(ex.get("stem_print_results") or ())
    rep.strict_group_results = list(ex.get("strict_group_results") or ())
    rep.dry_null_results = list(ex.get("dry_null_results") or ())
    rep.verification_boundary = str(ex.get("verification_boundary", "plan"))
    rep.streaming_diagnostics = dict(ex["streaming_diagnostics"]) if isinstance(ex.get("streaming_diagnostics"), Mapping) else None
    rep.post_headroom_enabled = bool(ex.get("post_headroom_enabled", True))
    try:
        pm_val = float(ex.get("post_max_peak_db", -1.0))
    except (TypeError, ValueError):
        pm_val = -1.0
    rep.post_max_peak_db = max(-24.0, min(0.0, pm_val)) if math.isfinite(pm_val) else -1.0
    raw_phb = ex.get("post_headroom_bindings")
    rep.post_headroom_bindings = (
        {str(k): dict(v) for k, v in raw_phb.items() if isinstance(v, Mapping)}
        if isinstance(raw_phb, Mapping) else {}
    )


def _resolve_balance_status(
    *,
    has_non_finite: bool,
    has_blocked: bool,
    has_unconverged_err: bool,
    has_out_blocked: bool,
    has_overridden: bool,
    has_spread_err: bool,
    has_caveats: bool,
    leaf_fader_shift_db: float,
) -> tuple[str, bool]:
    if has_non_finite:
        return "error", False
    if has_blocked:
        return "blocked", False
    if has_unconverged_err:
        return "unconverged", False
    if has_out_blocked:
        return "caveat", True
    if has_overridden:
        return "override_drift", True
    if has_spread_err:
        return "unconverged", False
    if has_caveats:
        return "caveat", True
    if abs(leaf_fader_shift_db) >= 0.05:
        return "converged_shifted", True
    return "verified", True


def validate_signal_flow_balance(
    session_like: Any,
    nodes: Mapping[str, Any],
    edges: list[Any],
    *,
    attenuate_only: bool,
    stage_bus_faders: bool = True,
    passes: int = 1,
    leaf_fader_shift_db: float = 0.0,
    parallel_inf_db: float = _PARALLEL_INF_DB,
    slot_label: str = "Slot A",
    solver_mode: str = "v13",
    headroom_mode: str = "auto_balanced",
    placement_extras: Mapping[str, Any] | None = None,
) -> BalanceValidationReport:
    """Compute formal balance-preservation and convergence diagnostics for a SignalFlowGraph."""
    main_out = _main_outgoing_map(edges)
    track_deltas, bus_deltas, overridden, clamped, blocked, non_finite, unsim_ins, unsim_count, staged_count = (
        _collect_validation_metrics(nodes, main_out)
    )
    vals = [v for v in track_deltas.values() if math.isfinite(v)]
    ex = dict(placement_extras or {})
    realized_spread = _realized_spread_by_sink(nodes, main_out, track_deltas)
    ext_spread = ex.get("max_balance_spread_db")
    if ext_spread is not None and math.isfinite(float(ext_spread)):
        use_realized = bool(ex.get("has_neutral_leaf_metadata")) and not overridden
        spread = round(max(float(ext_spread), realized_spread if use_realized else float(ext_spread)), 3)
    else:
        spread = round(realized_spread, 2)
    global_delta = round(sorted(vals)[len(vals) // 2], 2) if vals else None
    caveats = _scan_pre_fader_send_caveats(session_like, nodes, parallel_inf_db=parallel_inf_db)
    tol_db = _V13_BALANCE_TOL_DB if solver_mode == "v13" else _BALANCE_TOL_DB
    dry_out_ok = bool(ex.get("dry_output_verified", True)) if "dry_output_verified" in ex else True
    has_dry_signal = bool(vals) or (ex.get("dry_output_peak_db") is not None)
    out_blk_buses, out_blk_reasons, out_blk_leaves = (
        _find_output_blocking_buses(nodes, main_out) if not vals else ([], {}, 0)
    )
    unconv_err = bool(
        clamped or not bool(ex.get("feasible", True)) or ex.get("conflict_diagnostics")
        or (solver_mode == "v13" and attenuate_only and has_dry_signal and not dry_out_ok)
    )
    status, converged = _resolve_balance_status(
        has_non_finite=bool(non_finite), has_blocked=bool(blocked),
        has_unconverged_err=unconv_err, has_out_blocked=bool(out_blk_buses),
        has_overridden=bool(overridden), has_spread_err=bool(attenuate_only and spread > tol_db + 1e-9),
        has_caveats=bool(caveats), leaf_fader_shift_db=leaf_fader_shift_db,
    )
    dry_bal_ok = bool(
        attenuate_only and converged and not non_finite and not blocked
        and not overridden and not out_blk_buses and spread <= tol_db + 1e-9
    )
    rep = BalanceValidationReport(
        status=status, converged=converged, passes=passes,
        leaf_fader_shift_db=round(leaf_fader_shift_db, 2), global_path_delta_db=global_delta,
        max_balance_spread_db=spread, active_leaf_count=len(vals), staged_bus_count=staged_count,
        unsimulated_insert_busses=unsim_ins, unsimulated_insert_count=unsim_count,
        track_path_deltas=track_deltas, bus_net_deltas=bus_deltas,
        overridden_busses=overridden, clamped_busses=clamped, blocked_busses=blocked,
        non_finite_nodes=non_finite, pre_fader_send_caveats=caveats,
        output_blocked_buses=out_blk_buses, output_blocked_reasons=out_blk_reasons,
        output_blocked_leaf_count=out_blk_leaves,
    )
    _apply_placement_extras(rep, ex, dry_bal_ok=dry_bal_ok, solver_mode=solver_mode, headroom_mode=headroom_mode)
    if (
        rep.dry_output_verified is False
        and rep.dry_output_peak_db is None
        and rep.active_leaf_count == 0
        and not rep.conflict_diagnostics
        and not rep.true_peak_unverified
    ):
        rep.dry_output_verified = None
    rep.summary = _format_validation_summary(
        rep, attenuate_only=attenuate_only, stage_bus_faders=stage_bus_faders, slot_label=slot_label,
    )
    return rep


def _classify_graph_column(
    name: str,
    node: Any,
    main_in: Mapping[str, list[str]],
    nodes: Mapping[str, Any],
) -> tuple[int, str]:
    ttype = str(_get(node, "track_type", ""))
    feeders = main_in.get(name, ())
    has_aux_feeder = any(_get(nodes.get(src), "track_type") == "Aux" for src in feeders)
    if _get(node, "slot_a_blocked_error"):
        if _get(node, "is_terminal") or _get(node, "is_post_terminal"):
            col = 4
        elif ttype == "RoutingFolder":
            col = 1
        else:
            col = 3 if has_aux_feeder else 2
        return col, "blocked"
    if ttype in ("Audio", "Instrument"):
        return 0, "leaf"
    if ttype == "RoutingFolder":
        return 1, ("bus" if _get(node, "staged") else "folder")
    if ttype == "Master":
        return 5, "master"
    if _get(node, "is_terminal"):
        return 4, "terminal"
    if _get(node, "is_post_terminal"):
        return 4, "exempt"
    col = 3 if has_aux_feeder else 2
    return col, ("bus" if _get(node, "staged") else "folder")


def _card_height_for_role(role: str) -> float:
    return {
        "leaf": 92.0,
        "folder": 72.0,
        "bus": 108.0,
        "terminal": 114.0,
        "blocked": 114.0,
        "exempt": 72.0,
        "master": 88.0,
    }.get(role, 88.0)


def _is_node_visible_in_graph(node: Any, *, active_only: bool) -> bool:
    if not active_only:
        return True
    if _get(node, "slot_a_blocked_error") or _get(node, "non_finite_error"):
        return True
    if _get(node, "is_inactive") or _get(node, "is_parallel_parked"):
        return False
    return _get(node, "pre_fader_peak_db") is not None or _get(node, "pre_insert_peak_db") is not None


def _place_column_nodes(
    col: int,
    col_x_pos: float,
    entries: list[tuple[str, str]],
    vis_edges: list[Any],
    node_col: Mapping[str, int],
    main_in: Mapping[str, list[str]],
    order_rank: Mapping[str, int],
    placed: dict[str, GraphLayoutNode],
) -> float:
    intra_parents: dict[str, list[str]] = {}
    for e in vis_edges:
        s, d = str(_get(e, "source")), str(_get(e, "target"))
        if node_col.get(s) == col and node_col.get(d) == col and s != d:
            intra_parents.setdefault(d, []).append(s)

    def _intra_depth(nm: str, seen: frozenset[str] = frozenset()) -> int:
        ps = [p for p in intra_parents.get(nm, ()) if p not in seen]
        return 0 if not ps else 1 + max(_intra_depth(p, seen | {nm}) for p in ps)

    depths = {nm: _intra_depth(nm) for nm, _ in entries}

    def _sort_key(item: tuple[str, str]) -> tuple[int, float, int]:
        nm = item[0]
        ups = [placed[s].y + placed[s].height * 0.5 for s in main_in.get(nm, ()) if s in placed and node_col.get(s) != col]
        bary = sum(ups) / len(ups) if ups else float(order_rank.get(nm, 0) * 100)
        return (depths[nm], bary, order_rank.get(nm, 0))

    entries.sort(key=_sort_key)
    cur_y = float(CANVAS_PAD_Y)
    w = float(COLUMN_WIDTHS[col])
    for nm, role in entries:
        h = _card_height_for_role(role)
        ups = [placed[s].y + placed[s].height * 0.5 for s in main_in.get(nm, ()) if s in placed and node_col.get(s) != col]
        if ups and depths[nm] == 0:
            cur_y = max(cur_y, (sum(ups) / len(ups)) - h * 0.5)
        placed[nm] = GraphLayoutNode(nm, col, role, col_x_pos, round(cur_y, 1), w, h)
        cur_y += h + ROW_GAP_Y
    return cur_y


def compute_signal_flow_graph_layout(
    graph: Any,
    *,
    active_only: bool = True,
) -> SignalFlowGraphLayout:
    """Compute semantic-tier column coordinates with barycenter vertical ordering."""
    nodes, edges, order = _extract_nodes_and_edges(graph)
    order_rank = {name: idx for idx, name in enumerate(order)}
    visible = {name for name, n in nodes.items() if _is_node_visible_in_graph(n, active_only=active_only)}
    main_in: dict[str, list[str]] = {n: [] for n in visible}
    vis_edges: list[Any] = []
    for e in edges:
        src, dst = str(_get(e, "source")), str(_get(e, "target"))
        if src in visible and dst in visible:
            vis_edges.append(e)
            if _get(e, "kind", "main") == "main":
                main_in[dst].append(src)

    by_col: dict[int, list[tuple[str, str]]] = {}
    node_col: dict[str, int] = {}
    for name in order:
        if name in visible:
            col, role = _classify_graph_column(name, nodes[name], main_in, nodes)
            by_col.setdefault(col, []).append((name, role))
            node_col[name] = col

    active_cols = sorted(by_col)
    columns_meta: list[tuple[int, str, float, float]] = []
    placed: dict[str, GraphLayoutNode] = {}
    cur_x = float(CANVAS_PAD_X)
    max_y = float(CANVAS_PAD_Y + 120)
    for col in active_cols:
        w = float(COLUMN_WIDTHS[col])
        columns_meta.append((col, COLUMN_TITLES[col], cur_x, w))
        max_y = max(max_y, _place_column_nodes(col, cur_x, by_col[col], vis_edges, node_col, main_in, order_rank, placed))
        cur_x += w + COLUMN_GAP_X

    layout_edges = [
        GraphLayoutEdge(
            source=str(_get(e, "source")),
            target=str(_get(e, "target")),
            bus_name=str(_get(e, "bus_name", "")),
            kind=str(_get(e, "kind", "main")),
            is_pre_fader=bool(_get(e, "is_pre_fader", False)),
            is_intra_column=(node_col.get(str(_get(e, "source"))) == node_col.get(str(_get(e, "target")))),
        )
        for e in vis_edges
        if str(_get(e, "source")) in placed and str(_get(e, "target")) in placed
    ]
    return SignalFlowGraphLayout(
        columns=columns_meta,
        nodes=placed,
        edges=layout_edges,
        canvas_width=max(320.0, cur_x - COLUMN_GAP_X + CANVAS_PAD_X),
        canvas_height=max(240.0, max_y + 12.0),
    )


def _format_node_equation_step(name: str, node: Any, *, leaf_pre_label: str = "CG") -> str:
    if _get(node, "slot_a_blocked_error"):
        return f"{name} (BLOCKED)"
    ttype = str(_get(node, "track_type", ""))
    if ttype in ("Audio", "Instrument"):
        baked = _safe_float(_get(node, "baked_gain_db", 0.0))
        cg = _safe_float(_get(node, "clip_gain_db", 0.0))
        ltrim = _safe_float(_get(node, "leaf_trim_db", 0.0))
        fdr = _safe_float(_get(node, "recommended_fader_db", 0.0))
        tot = baked + cg + ltrim + fdr
        if abs(baked) >= 0.05 and abs(cg) < 0.05 and abs(ltrim) < 0.05:
            return f"{name} ({_fmt_signed(baked)} baked {_fmt_signed(fdr, explicit_zero=True)} Fdr = {_fmt_signed(tot)})"
        if abs(ltrim) >= 0.05 and abs(cg) < 0.05 and abs(baked) < 0.05:
            return f"{name} ({_fmt_signed(ltrim)} Trim {_fmt_signed(fdr, explicit_zero=True)} Fdr = {_fmt_signed(tot)})"
        cg_lbl = leaf_pre_label if leaf_pre_label in ("CG", "IG", "RG") else "CG"
        if abs(ltrim) >= 0.05:
            parts: list[str] = []
            if abs(baked) >= 0.05:
                parts.append(f"{_fmt_signed(baked)} baked")
            if abs(cg) >= 0.05:
                parts.append(f"{_fmt_signed(cg)} {cg_lbl}")
            parts.append(f"{_fmt_signed(ltrim)} Trim")
            parts.append(f"{_fmt_signed(fdr, explicit_zero=True)} Fdr")
            return f"{name} ({' '.join(parts)} = {_fmt_signed(tot)})"
        if leaf_pre_label != "CG" and abs(cg) < 0.05:
            return f"{name} ({_fmt_signed(ltrim)} {leaf_pre_label} {_fmt_signed(fdr, explicit_zero=True)} Fdr = {_fmt_signed(tot)})"
        return f"{name} ({_fmt_signed(cg)} {cg_lbl} {_fmt_signed(fdr, explicit_zero=True)} Fdr = {_fmt_signed(tot)})"
    if ttype == "Master":
        return name
    strat = str(_get(node, "staging_strategy", "none"))
    tr_del = _safe_float(_get(node, "recommended_trim_db", 0.0)) - _active_template_trim_db(node)
    f_del = _safe_float(_get(node, "recommended_fader_db", 0.0)) - _safe_float(_get(node, "template_fader_db", 0.0))
    if strat == "trim_and_fader":
        return f"{name} ({_fmt_signed(tr_del)}{_fmt_signed(f_del, explicit_zero=True)})"
    if strat == "trim_only":
        return f"{name} ({_fmt_signed(tr_del)}{_fmt_signed(f_del, explicit_zero=True)})" if abs(f_del) >= 0.05 else f"{name} ({_fmt_signed(tr_del)})"
    if strat == "fader_only":
        return f"{name} ({_fmt_signed(f_del)})"
    return f"{name} (0)"


def _bfs_highlight_sets(
    selected_node: str,
    main_in: Mapping[str, list[str]],
    main_out: Mapping[str, list[str]],
) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    hi_nodes: set[str] = {selected_node}
    hi_edges: set[tuple[str, str]] = set()
    for adj, is_up in ((main_in, True), (main_out, False)):
        q: deque[str] = deque([selected_node])
        while q:
            cur = q.popleft()
            for nb in adj.get(cur, ()):
                hi_edges.add((nb, cur) if is_up else (cur, nb))
                if nb not in hi_nodes:
                    hi_nodes.add(nb)
                    q.append(nb)
    return frozenset(hi_nodes), frozenset(hi_edges)


def trace_signal_flow_path(
    graph: Any,
    selected_node: str,
    *,
    leaf_pre_label: str = "CG",
) -> PathTraceResult:
    """Trace upstream feeders + downstream main chain for *selected_node* and format its equation."""
    nodes, edges, _order = _extract_nodes_and_edges(graph)
    if selected_node not in nodes:
        return PathTraceResult(selected_node, None, frozenset(), frozenset(), (), None, "")
    main_in: dict[str, list[str]] = {}
    main_out: dict[str, list[str]] = {}
    for e in edges:
        if _get(e, "kind", "main") != "main":
            continue
        s, d = str(_get(e, "source")), str(_get(e, "target"))
        if s in nodes and d in nodes:
            main_out.setdefault(s, []).append(d)
            main_in.setdefault(d, []).append(s)

    hi_nodes, hi_edges = _bfs_highlight_sets(selected_node, main_in, main_out)

    up_chain: list[str] = [selected_node]
    seen_up: set[str] = {selected_node}
    cur = selected_node
    while True:
        srcs = [
            s for s in main_in.get(cur, ())
            if s not in seen_up and _get(nodes[s], "pre_fader_peak_db") is not None and _is_active_node(nodes[s])
        ]
        if not srcs:
            break
        cur = srcs[0]
        seen_up.add(cur)
        up_chain.append(cur)
    up_chain.reverse()

    dn_chain: list[str] = []
    seen_dn: set[str] = set(up_chain)
    cur = selected_node
    while True:
        raw_dsts = [d for d in main_out.get(cur, ()) if d not in seen_dn]
        if not raw_dsts:
            break
        active_dsts = [d for d in raw_dsts if _is_active_node(nodes[d])]
        cur = active_dsts[0] if active_dsts else raw_dsts[0]
        seen_dn.add(cur)
        dn_chain.append(cur)

    full_chain = tuple(up_chain + dn_chain)
    rep_leaf = full_chain[0] if _get(nodes[full_chain[0]], "track_type") in ("Audio", "Instrument") else None
    total_delta: float | None = None
    if rep_leaf is not None:
        total = _leaf_total_delta(nodes[rep_leaf])
        for nm in full_chain[1:]:
            total += _safe_float(_get(nodes[nm], "net_gain_delta_db", 0.0))
        total_delta = round(total, 2)

    eq = " \u2192 ".join(
        _format_node_equation_step(nm, nodes[nm], leaf_pre_label=leaf_pre_label) for nm in full_chain
    )
    return PathTraceResult(
        selected_node=selected_node,
        representative_leaf=rep_leaf,
        highlighted_nodes=hi_nodes,
        highlighted_edges=hi_edges,
        path_nodes=full_chain,
        total_delta_db=total_delta,
        equation_text=eq,
    )
