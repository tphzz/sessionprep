"""DAW-agnostic template topology model and deterministic liveness/pruning evaluator.

Extracts a pure, immutable graph representation (:class:`DawTemplateSnapshot`)
once per template file (cached via :mod:`.template_audit_cache`) and evaluates
live track assignments, cleanup toggles, FX/parallel preservation, full
untruncated output chains, and cascading orphan-bus / VCA fates in ``< 1 ms``
with zero audio I/O or GUI dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Literal

MASTER_NODE_ID = "__master__"

NodeKind = Literal[
    "routing_folder",
    "basic_folder",
    "fx_folder",
    "bus",
    "fx_bus",
    "vca",
]

NodeFate = Literal[
    "active",
    "active_parallel",
    "preserved_fx",
    "pruned_empty",
    "pruned_orphan",
    "hidden_powered_off",
    "preserved_kept",
]

FOLDER_NODE_KINDS: frozenset[str] = frozenset({"routing_folder", "basic_folder", "fx_folder"})
BUS_NODE_KINDS: frozenset[str] = frozenset({"bus", "fx_bus"})


@dataclass(frozen=True)
class DawTemplateNode:
    """Immutable template graph node representing a folder, bus/aux, FX return, or VCA."""

    node_id: str
    name: str
    node_kind: NodeKind
    parent_id: str | None = None
    input_bus: str | None = None
    resolved_routing_target: str | None = None
    resolved_routing_label: str | None = None
    main_output_target: str | None = None
    active_send_targets: tuple[str, ...] = ()
    parked_send_targets: tuple[str, ...] = ()
    vca_track: str | None = None
    vca_controlled_ids: tuple[str, ...] = ()
    vca_folder_binding_ids: tuple[str, ...] = ()
    vca_track_is_conditional: bool = False
    has_preexisting_content: bool = False
    is_arrange_row: bool = True
    is_parallel_parked: bool = False
    is_prunable: bool = True
    is_blank_auto: bool = False
    raw_folder_type: str = ""
    bus_name: str = ""
    role_label: str = ""
    extra_meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DawTemplateSnapshot:
    """Cached, immutable structural snapshot of a DAW template (or blank session)."""

    daw_mode: str
    template_path: str
    master_name: str
    nodes_by_id: Mapping[str, DawTemplateNode]
    nodes_by_name: Mapping[str, DawTemplateNode]
    ordered_folder_ids: tuple[str, ...]
    ordered_bus_ids: tuple[str, ...]
    ordered_vca_ids: tuple[str, ...] = ()
    is_blank_project: bool = False
    supports_deletion: bool = True
    donor_plugin_name: str | None = None
    has_calibrated_donor: bool = False
    donor_min_db: float | None = None
    donor_max_db: float | None = None
    calibrated_bounds_by_format: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    audit: Any = None

    def lookup_node(self, node_id: str, name: str = "") -> DawTemplateNode | None:
        """Look up a node by canonical *node_id* or case-insensitive *name* fallback."""
        if node_id:
            hit = self.nodes_by_id.get(node_id)
            if hit is not None:
                return hit
        if name:
            return self.nodes_by_name.get(name.strip().lower())
        return None


@dataclass(frozen=True)
class DawNodePlan:
    """Evaluated routing chain, live/pruned feeders, and deterministic export fate for one node."""

    node_id: str
    name: str
    node_kind: NodeKind
    fate: NodeFate
    fate_reason: str
    output_chain: tuple[str, ...]
    output_chain_text: str
    live_feeders: tuple[str, ...] = ()
    pruned_feeders: tuple[str, ...] = ()
    pruned_downstream_buses: tuple[str, ...] = ()
    pruned_vcas: tuple[str, ...] = ()
    assigned_track_count: int = 0


@dataclass(frozen=True)
class DawTemplateTopology:
    """Evaluated deterministic export plan for a :class:`DawTemplateSnapshot`."""

    snapshot: DawTemplateSnapshot
    cleanup_enabled: bool
    auto_route_enabled: bool
    plans_by_id: Mapping[str, DawNodePlan]
    plans_by_name: Mapping[str, DawNodePlan]
    empty_folders_pruned: tuple[str, ...] = ()
    orphan_buses_pruned: tuple[str, ...] = ()
    orphan_vcas_pruned: tuple[str, ...] = ()
    hidden_stacks: tuple[str, ...] = ()
    hidden_auxes: tuple[str, ...] = ()
    kept_mixer_only_auxes: tuple[str, ...] = ()
    preserved_fx_nodes: tuple[str, ...] = ()
    active_parallel_buses: tuple[str, ...] = ()

    def lookup_plan(self, node_id: str, name: str = "") -> DawNodePlan | None:
        """Look up an evaluated node plan by *node_id* or case-insensitive *name*."""
        if node_id:
            hit = self.plans_by_id.get(node_id)
            if hit is not None:
                return hit
        if name:
            return self.plans_by_name.get(name.strip().lower())
        return None

    @property
    def template_path(self) -> str:
        return self.snapshot.template_path

    @property
    def donor_plugin_name(self) -> str | None:
        return self.snapshot.donor_plugin_name

    @property
    def has_calibrated_donor(self) -> bool:
        return self.snapshot.has_calibrated_donor

    @property
    def donor_min_db(self) -> float | None:
        return self.snapshot.donor_min_db

    @property
    def donor_max_db(self) -> float | None:
        return self.snapshot.donor_max_db

    @property
    def calibrated_bounds_by_format(self) -> Mapping[str, tuple[float, float]]:
        return self.snapshot.calibrated_bounds_by_format

    def downstream_active_count(self, *, exclude_ids: AbstractSet[str] = frozenset()) -> int:
        """Count live downstream bus/aux nodes (active, parallel, or FX returns)."""
        active_fates = {"active", "active_parallel", "preserved_fx"}
        return sum(
            1
            for bid in self.snapshot.ordered_bus_ids
            if bid not in exclude_ids
            and bid in self.plans_by_id
            and self.plans_by_id[bid].fate in active_fates
        )

    def downstream_pruned_or_hidden_count(self, *, exclude_ids: AbstractSet[str] = frozenset()) -> int:
        """Count downstream bus/aux nodes that will be pruned or hidden/powered off on export."""
        drop_fates = {"pruned_orphan", "pruned_empty", "hidden_powered_off"}
        return sum(
            1
            for bid in self.snapshot.ordered_bus_ids
            if bid not in exclude_ids
            and bid in self.plans_by_id
            and self.plans_by_id[bid].fate in drop_fates
        )

    def downstream_section_label(self, *, exclude_ids: AbstractSet[str] = frozenset()) -> str:
        """Return consistent collapsible header text for the ``Downstream Buses & Auxes`` section."""
        visible_ids = [bid for bid in self.snapshot.ordered_bus_ids if bid not in exclude_ids]
        total = len(visible_ids)
        if total == 0:
            return "Downstream Buses & Auxes (0)"
        if not self.cleanup_enabled:
            return f"Downstream Buses & Auxes ({total} kept \u00b7 cleanup off)"
        active_n = self.downstream_active_count(exclude_ids=exclude_ids)
        dropped_n = self.downstream_pruned_or_hidden_count(exclude_ids=exclude_ids)
        kept_ids = [
            bid for bid in visible_ids
            if bid in self.plans_by_id and self.plans_by_id[bid].fate == "preserved_kept"
        ]
        if not self.snapshot.supports_deletion:
            mixer_only = set(self.kept_mixer_only_auxes)
            mixer_only_n = sum(1 for bid in kept_ids if self.plans_by_id[bid].name in mixer_only)
            other_kept_n = len(kept_ids) - mixer_only_n
            parts = [f"{active_n} active"]
            if dropped_n:
                parts.append(f"{dropped_n} hidden")
            if mixer_only_n:
                parts.append(f"{mixer_only_n} mixer-only")
            if other_kept_n:
                parts.append(f"{other_kept_n} kept")
            return f"Downstream Buses & Auxes ({' \u00b7 '.join(parts)})"
        parts = [f"{active_n} active", f"{dropped_n} pruned"]
        if kept_ids:
            parts.append(f"{len(kept_ids)} kept")
        return f"Downstream Buses & Auxes ({' \u00b7 '.join(parts)})"

    def summary_cleanup_token(self) -> str:
        """Return compact Phase 3 summary-strip token (e.g. ``Prune: 18F · 8B · 18V``)."""
        if self.snapshot.is_blank_project:
            return ""
        if not self.snapshot.supports_deletion:
            if not self.cleanup_enabled:
                return "Hide: Off"
            parts: list[str] = []
            if self.hidden_stacks:
                parts.append(f"{len(self.hidden_stacks)} stack{'s' if len(self.hidden_stacks) != 1 else ''}")
            if self.hidden_auxes:
                parts.append(f"{len(self.hidden_auxes)} aux{'es' if len(self.hidden_auxes) != 1 else ''}")
            return f"Hide: {' \u00b7 '.join(parts)}" if parts else "Hide: None"
        if not self.cleanup_enabled:
            return "Prune: Off"
        parts = []
        if self.empty_folders_pruned:
            parts.append(f"{len(self.empty_folders_pruned)}F")
        if self.orphan_buses_pruned:
            parts.append(f"{len(self.orphan_buses_pruned)}B")
        if self.orphan_vcas_pruned:
            parts.append(f"{len(self.orphan_vcas_pruned)}V")
        return f"Prune: {' \u00b7 '.join(parts)}" if parts else "Prune: None"

    def _deletion_tooltip_lines(self) -> list[str]:
        lines: list[str] = []
        if self.empty_folders_pruned:
            lines.append(
                f"Empty folders ({len(self.empty_folders_pruned)}): {', '.join(self.empty_folders_pruned)}"
            )
        if self.orphan_buses_pruned:
            lines.append(
                f"Orphan buses ({len(self.orphan_buses_pruned)}): {', '.join(self.orphan_buses_pruned)}"
            )
        if self.orphan_vcas_pruned:
            lines.append(
                f"Orphan VCAs ({len(self.orphan_vcas_pruned)}): {', '.join(self.orphan_vcas_pruned)}"
            )
        return lines

    def _hide_tooltip_lines(self) -> list[str]:
        lines: list[str] = []
        if self.hidden_stacks:
            lines.append(f"Hidden & powered-off stacks ({len(self.hidden_stacks)}): {', '.join(self.hidden_stacks)}")
        if self.hidden_auxes:
            lines.append(f"Hidden arrange Auxes ({len(self.hidden_auxes)}): {', '.join(self.hidden_auxes)}")
        if self.kept_mixer_only_auxes:
            lines.append(
                f"Mixer-only Auxes kept intact ({len(self.kept_mixer_only_auxes)}): "
                f"{', '.join(self.kept_mixer_only_auxes)}"
            )
        return lines

    def summary_cleanup_tooltip(self) -> str:
        """Return structured multi-line tooltip detailing pruned/hidden and preserved FX nodes."""
        if self.snapshot.is_blank_project:
            return ""
        if not self.cleanup_enabled:
            if not self.snapshot.supports_deletion:
                return "Clean Up Unused Template Tracks is Off (unused stacks and arrange Auxes kept)."
            return "Clean Up Unused Template Tracks is Off (empty folders, orphaned buses, and VCAs kept)."
        lines = self._deletion_tooltip_lines() if self.snapshot.supports_deletion else self._hide_tooltip_lines()
        if self.preserved_fx_nodes:
            lines.append(f"Preserved FX ({len(self.preserved_fx_nodes)}): {', '.join(self.preserved_fx_nodes)}")
        if self.active_parallel_buses:
            lines.append(
                f"Active parallel ({len(self.active_parallel_buses)}): {', '.join(self.active_parallel_buses)}"
            )
        return "\n".join(lines) if lines else "No unused folders, buses, or VCAs to clean up."


def _build_template_feeders(snapshot: DawTemplateSnapshot) -> dict[str, set[str]]:
    """Map each node_id to non-VCA template node IDs that feed it via output, send, or nesting."""
    feeders: dict[str, set[str]] = {nid: set() for nid in snapshot.nodes_by_id}
    for nid, node in snapshot.nodes_by_id.items():
        if node.node_kind == "vca":
            continue
        if node.main_output_target and node.main_output_target in feeders:
            feeders[node.main_output_target].add(nid)
        for tgt in node.active_send_targets:
            if tgt in feeders:
                feeders[tgt].add(nid)
        if node.parent_id and node.parent_id in feeders:
            feeders[node.parent_id].add(nid)
        if (
            node.node_kind == "basic_folder"
            and node.main_output_target is None
            and node.resolved_routing_target
            and node.resolved_routing_target in feeders
        ):
            feeders[node.resolved_routing_target].add(nid)
    return feeders


def _resolve_assigned_counts(
    snapshot: DawTemplateSnapshot,
    assignments: Mapping[str, str],
    folder_name_by_id: Mapping[str, str] | None,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _entry_id, raw_fid in assignments.items():
        if not raw_fid:
            continue
        fid = str(raw_fid)
        node = snapshot.nodes_by_id.get(fid)
        if node is None and folder_name_by_id:
            fname = folder_name_by_id.get(fid, "")
            if fname:
                node = snapshot.nodes_by_name.get(fname.strip().lower())
        if node is not None:
            counts[node.node_id] = counts.get(node.node_id, 0) + 1
    return counts


def _collect_fx_node_ids(
    snapshot: DawTemplateSnapshot,
    template_feeders: Mapping[str, set[str]],
) -> set[str]:
    """Identify FX folders, FX returns, and pure-FX downstream submix buses."""
    fx_ids: set[str] = {
        nid for nid, nd in snapshot.nodes_by_id.items() if nd.node_kind in ("fx_folder", "fx_bus")
    }
    changed = True
    while changed:
        changed = False
        for nid in list(fx_ids):
            nd = snapshot.nodes_by_id[nid]
            if nd.parent_id and nd.parent_id in snapshot.nodes_by_id and nd.parent_id not in fx_ids:
                if snapshot.nodes_by_id[nd.parent_id].node_kind in FOLDER_NODE_KINDS:
                    fx_ids.add(nd.parent_id)
                    changed = True
        for nid, nd in snapshot.nodes_by_id.items():
            if nid in fx_ids or nd.node_kind != "bus" or nd.is_parallel_parked:
                continue
            feeds = template_feeders.get(nid)
            if feeds and all(f in fx_ids for f in feeds):
                fx_ids.add(nid)
                changed = True
    return fx_ids


def _trace_output_chain(snapshot: DawTemplateSnapshot, node: DawTemplateNode) -> tuple[str, ...]:
    """Trace the full untruncated, cycle-safe output chain from *node* to the master output."""
    if node.node_kind == "vca":
        return ()
    chain: list[str] = []
    seen: set[str] = {node.node_id}
    cur_target: str | None
    if node.node_kind == "basic_folder" and node.main_output_target is None:
        cur_target = node.resolved_routing_target
    else:
        cur_target = node.main_output_target

    while cur_target:
        if cur_target == MASTER_NODE_ID:
            chain.append(snapshot.master_name)
            break
        if cur_target in seen:
            break
        nxt = snapshot.nodes_by_id.get(cur_target)
        if nxt is None:
            chain.append(cur_target)
            break
        seen.add(cur_target)
        chain.append(nxt.name)
        cur_target = nxt.main_output_target
    return tuple(chain)


def _propagate_liveness(
    snapshot: DawTemplateSnapshot,
    assigned_counts: Mapping[str, int],
    fx_ids: set[str],
    template_feeders: Mapping[str, set[str]],
    *,
    link_template_vcas: bool = True,
) -> set[str]:
    """Compute least-fixed-point live node set across outputs, active sends, nesting, and VCAs."""
    live: set[str] = set(fx_ids)
    for nid, nd in snapshot.nodes_by_id.items():
        if assigned_counts.get(nid, 0) > 0:
            live.add(nid)
        elif nd.has_preexisting_content:
            live.add(nid)
        elif nd.node_kind in FOLDER_NODE_KINDS and not nd.is_prunable:
            live.add(nid)
        elif nd.node_kind == "vca" and not nd.is_prunable:
            live.add(nid)
        elif nd.node_kind == "bus" and not template_feeders.get(nid) and not nd.is_prunable:
            live.add(nid)

    vca_nodes = [nd for nd in snapshot.nodes_by_id.values() if nd.node_kind == "vca"]
    changed = True
    while changed:
        changed = False
        for nid in list(live):
            nd = snapshot.nodes_by_id[nid]
            targets: list[str | None] = [nd.parent_id]
            if nd.node_kind != "vca":
                targets.append(nd.main_output_target)
                targets.extend(nd.active_send_targets)
                if nd.node_kind == "basic_folder" and nd.resolved_routing_target:
                    targets.append(nd.resolved_routing_target)
            for tgt in targets:
                if tgt and tgt in snapshot.nodes_by_id and tgt not in live:
                    live.add(tgt)
                    changed = True
        for vca in vca_nodes:
            if vca.node_id in live:
                continue
            static_live = any(
                cid in live or cid not in snapshot.nodes_by_id
                for cid in vca.vca_controlled_ids
            )
            cond_live = False
            if link_template_vcas and vca.vca_folder_binding_ids:
                if snapshot.daw_mode == "ardour":
                    cond_live = any(cid in live for cid in vca.vca_folder_binding_ids)
                else:
                    cond_live = any(assigned_counts.get(cid, 0) > 0 for cid in vca.vca_folder_binding_ids)
            if static_live or cond_live:
                live.add(vca.node_id)
                changed = True
    return live


def _classify_node_fate(
    node: DawTemplateNode,
    *,
    is_live: bool,
    is_fx: bool,
    has_template_feeders: bool,
    snapshot: DawTemplateSnapshot,
    cleanup_enabled: bool,
    live_feeder_names: tuple[str, ...],
) -> tuple[NodeFate, str]:
    if is_fx:
        if node.node_kind == "fx_folder":
            return "preserved_fx", "Template FX folder (always preserved)"
        if node.node_kind == "fx_bus":
            return "preserved_fx", "Template FX return (always preserved)"
        return "preserved_fx", "FX submix bus (always preserved)"

    if node.node_kind == "bus" and node.is_parallel_parked:
        if is_live:
            return "active_parallel", "Parked parallel bus fed by surviving sends"
        if not has_template_feeders:
            return "active_parallel", "Parked parallel bus (preserved)"

    if is_live:
        if node.node_kind in FOLDER_NODE_KINDS and node.has_preexisting_content:
            return "active", "Contains pre-existing template tracks"
        if live_feeder_names:
            return "active", f"Fed by {', '.join(live_feeder_names[:4])}"
        return "active", "Active"

    if node.node_kind == "bus" and not has_template_feeders:
        return "preserved_kept", "No upstream template feeders (kept)"

    if not cleanup_enabled:
        return "preserved_kept", "Kept (cleanup disabled)"

    if snapshot.is_blank_project:
        return "pruned_empty", "Empty group (omitted on export)"

    if not snapshot.supports_deletion:
        if node.is_arrange_row:
            return "hidden_powered_off", "Unused — hidden & powered off on export"
        return "preserved_kept", "Mixer-only Aux (kept in Logic mixer)"

    if node.node_kind in FOLDER_NODE_KINDS:
        return "pruned_empty", "Empty folder (pruned on export)"
    if node.node_kind == "vca":
        return "pruned_orphan", "Unused VCA (pruned on export)"
    return "pruned_orphan", "Orphaned downstream bus (pruned on export)"


def _compute_pruned_cascades(
    snapshot: DawTemplateSnapshot,
    fates_by_id: Mapping[str, NodeFate],
    vca_by_controlled: Mapping[str, list[str]],
    *,
    link_template_vcas: bool = True,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Compute downstream orphaned buses and VCAs removed alongside each pruned/hidden node."""
    drop_fates = {"pruned_empty", "pruned_orphan", "hidden_powered_off"}
    downstream_map: dict[str, tuple[str, ...]] = {}
    vca_map: dict[str, tuple[str, ...]] = {}
    for nid, nd in snapshot.nodes_by_id.items():
        if fates_by_id.get(nid) not in drop_fates:
            continue
        buses: list[str] = []
        seen: set[str] = {nid}
        cur = nd.main_output_target if nd.node_kind != "basic_folder" else nd.resolved_routing_target
        while cur and cur != MASTER_NODE_ID and cur not in seen:
            seen.add(cur)
            tgt = snapshot.nodes_by_id.get(cur)
            if tgt is None:
                break
            if tgt.node_kind in BUS_NODE_KINDS and fates_by_id.get(cur) in drop_fates:
                buses.append(tgt.name)
            cur = tgt.main_output_target
        downstream_map[nid] = tuple(buses)

        vcas: list[str] = []
        for vid in vca_by_controlled.get(nid, ()):
            if fates_by_id.get(vid) in drop_fates:
                vname = snapshot.nodes_by_id[vid].name
                if vname not in vcas:
                    vcas.append(vname)
        if nd.vca_track and not vcas and (link_template_vcas or not nd.vca_track_is_conditional):
            vnode = snapshot.nodes_by_name.get(nd.vca_track.strip().lower())
            if vnode is not None and vnode.node_kind == "vca" and fates_by_id.get(vnode.node_id) in drop_fates:
                vcas.append(vnode.name)
        vca_map[nid] = tuple(vcas)
    return downstream_map, vca_map


def _index_vca_controllers(
    snapshot: DawTemplateSnapshot,
    *,
    link_template_vcas: bool = True,
) -> dict[str, list[str]]:
    by_controlled: dict[str, list[str]] = {}
    for nid, nd in snapshot.nodes_by_id.items():
        if nd.node_kind != "vca":
            continue
        controlled = (
            nd.vca_controlled_ids + nd.vca_folder_binding_ids
            if link_template_vcas
            else nd.vca_controlled_ids
        )
        for cid in controlled:
            by_controlled.setdefault(cid, []).append(nid)
    return by_controlled


def _ordered_summary_names(
    ids: tuple[str, ...],
    plans_by_id: Mapping[str, DawNodePlan],
    target_fates: set[str],
) -> tuple[str, ...]:
    return tuple(
        plans_by_id[nid].name
        for nid in ids
        if nid in plans_by_id and plans_by_id[nid].fate in target_fates
    )


def _evaluate_all_fates(
    snapshot: DawTemplateSnapshot,
    template_feeders: Mapping[str, set[str]],
    live_ids: set[str],
    fx_ids: set[str],
    *,
    cleanup_enabled: bool,
) -> tuple[dict[str, NodeFate], dict[str, str], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    fates: dict[str, NodeFate] = {}
    reasons: dict[str, str] = {}
    live_f: dict[str, tuple[str, ...]] = {}
    pruned_f: dict[str, tuple[str, ...]] = {}
    for nid, nd in snapshot.nodes_by_id.items():
        feeds = template_feeders.get(nid, set())
        l_names = tuple(snapshot.nodes_by_id[f].name for f in sorted(feeds) if f in live_ids and f in snapshot.nodes_by_id)
        p_names = tuple(snapshot.nodes_by_id[f].name for f in sorted(feeds) if f not in live_ids and f in snapshot.nodes_by_id)
        live_f[nid] = l_names
        pruned_f[nid] = p_names
        fates[nid], reasons[nid] = _classify_node_fate(
            nd, is_live=(nid in live_ids), is_fx=(nid in fx_ids), has_template_feeders=bool(feeds),
            snapshot=snapshot, cleanup_enabled=cleanup_enabled, live_feeder_names=l_names,
        )
    return fates, reasons, live_f, pruned_f


def _build_node_plans(
    snapshot: DawTemplateSnapshot,
    assigned_counts: Mapping[str, int],
    template_feeders: Mapping[str, set[str]],
    live_ids: set[str],
    fx_ids: set[str],
    *,
    cleanup_enabled: bool,
    link_template_vcas: bool = True,
) -> tuple[dict[str, DawNodePlan], dict[str, DawNodePlan]]:
    fates_by_id, reasons_by_id, live_feeders_by_id, pruned_feeders_by_id = _evaluate_all_fates(
        snapshot, template_feeders, live_ids, fx_ids, cleanup_enabled=cleanup_enabled,
    )
    casc_buses, casc_vcas = _compute_pruned_cascades(
        snapshot,
        fates_by_id,
        _index_vca_controllers(snapshot, link_template_vcas=link_template_vcas),
        link_template_vcas=link_template_vcas,
    )
    plans_by_id: dict[str, DawNodePlan] = {}
    plans_by_name: dict[str, DawNodePlan] = {}
    for nid, nd in snapshot.nodes_by_id.items():
        chain = _trace_output_chain(snapshot, nd)
        plan = DawNodePlan(
            node_id=nid, name=nd.name, node_kind=nd.node_kind,
            fate=fates_by_id[nid], fate_reason=reasons_by_id[nid],
            output_chain=chain, output_chain_text=("\u2192 " + " \u2192 ".join(chain)) if chain else "",
            live_feeders=live_feeders_by_id[nid], pruned_feeders=pruned_feeders_by_id[nid],
            pruned_downstream_buses=casc_buses.get(nid, ()), pruned_vcas=casc_vcas.get(nid, ()),
            assigned_track_count=assigned_counts.get(nid, 0),
        )
        plans_by_id[nid] = plan
        if nd.node_kind in FOLDER_NODE_KINDS:
            plans_by_name[nd.name.strip().lower()] = plan
        else:
            plans_by_name.setdefault(nd.name.strip().lower(), plan)
    return plans_by_id, plans_by_name


def evaluate_template_topology(
    snapshot: DawTemplateSnapshot,
    assignments: Mapping[str, str],
    *,
    cleanup_enabled: bool = True,
    auto_route_enabled: bool = True,
    link_template_vcas: bool = True,
    folder_name_by_id: Mapping[str, str] | None = None,
) -> DawTemplateTopology:
    """Evaluate deterministic routing chains and pruning/hiding fates for *snapshot* in ``< 1 ms``."""
    template_feeders = _build_template_feeders(snapshot)
    assigned_counts = _resolve_assigned_counts(snapshot, assignments, folder_name_by_id)
    fx_ids = _collect_fx_node_ids(snapshot, template_feeders)
    live_ids = _propagate_liveness(
        snapshot, assigned_counts, fx_ids, template_feeders, link_template_vcas=link_template_vcas,
    )
    plans_by_id, plans_by_name = _build_node_plans(
        snapshot,
        assigned_counts,
        template_feeders,
        live_ids,
        fx_ids,
        cleanup_enabled=cleanup_enabled,
        link_template_vcas=link_template_vcas,
    )
    kept_mixer_auxes = tuple(
        plans_by_id[nid].name
        for nid in snapshot.ordered_bus_ids
        if nid in plans_by_id
        and plans_by_id[nid].fate == "preserved_kept"
        and not snapshot.nodes_by_id[nid].is_arrange_row
        and nid not in live_ids
    )
    return DawTemplateTopology(
        snapshot=snapshot,
        cleanup_enabled=cleanup_enabled,
        auto_route_enabled=auto_route_enabled,
        plans_by_id=plans_by_id,
        plans_by_name=plans_by_name,
        empty_folders_pruned=_ordered_summary_names(snapshot.ordered_folder_ids, plans_by_id, {"pruned_empty"}),
        orphan_buses_pruned=_ordered_summary_names(snapshot.ordered_bus_ids, plans_by_id, {"pruned_orphan"}),
        orphan_vcas_pruned=_ordered_summary_names(snapshot.ordered_vca_ids, plans_by_id, {"pruned_orphan"}),
        hidden_stacks=_ordered_summary_names(snapshot.ordered_folder_ids, plans_by_id, {"hidden_powered_off"}),
        hidden_auxes=_ordered_summary_names(snapshot.ordered_bus_ids, plans_by_id, {"hidden_powered_off"}),
        kept_mixer_only_auxes=kept_mixer_auxes,
        preserved_fx_nodes=_ordered_summary_names(
            (*snapshot.ordered_folder_ids, *snapshot.ordered_bus_ids), plans_by_id, {"preserved_fx"}
        ),
        active_parallel_buses=_ordered_summary_names(snapshot.ordered_bus_ids, plans_by_id, {"active_parallel"}),
    )


def build_blank_topology_snapshot(
    daw_mode: str,
    master_name: str,
    folders: Sequence[Mapping[str, Any]],
    *,
    supports_deletion: bool = True,
    donor_plugin_name: str | None = None,
    has_calibrated_donor: bool = False,
    donor_min_db: float | None = None,
    donor_max_db: float | None = None,
    calibrated_bounds_by_format: Mapping[str, tuple[float, float]] | None = None,
) -> DawTemplateSnapshot:
    """Build a uniform :class:`DawTemplateSnapshot` for any DAW's Blank Project mode."""
    nodes_by_id: dict[str, DawTemplateNode] = {}
    nodes_by_name: dict[str, DawTemplateNode] = {}
    ordered_folder_ids: list[str] = []
    for fdict in folders:
        fid = str(fdict.get("id") or "")
        fname = str(fdict.get("name") or fid or "(unnamed)")
        if not fid:
            continue
        ftype = str(fdict.get("folder_type") or "routing")
        nkind: NodeKind = "basic_folder" if ftype == "basic" else "routing_folder"
        node = DawTemplateNode(
            node_id=fid,
            name=fname,
            node_kind=nkind,
            parent_id=str(fdict["parent_id"]) if fdict.get("parent_id") else None,
            input_bus=fname if nkind == "routing_folder" else None,
            resolved_routing_target=fid if nkind == "routing_folder" else MASTER_NODE_ID,
            resolved_routing_label=fname if nkind == "routing_folder" else master_name,
            main_output_target=MASTER_NODE_ID,
            is_blank_auto=True,
            raw_folder_type=ftype,
            bus_name=str(fdict.get("bus_name") or (fname if nkind == "routing_folder" else "")),
        )
        nodes_by_id[fid] = node
        nodes_by_name.setdefault(fname.strip().lower(), node)
        ordered_folder_ids.append(fid)
    return DawTemplateSnapshot(
        daw_mode=daw_mode,
        template_path="",
        master_name=master_name,
        nodes_by_id=nodes_by_id,
        nodes_by_name=nodes_by_name,
        ordered_folder_ids=tuple(ordered_folder_ids),
        ordered_bus_ids=(),
        is_blank_project=True,
        supports_deletion=supports_deletion,
        donor_plugin_name=donor_plugin_name,
        has_calibrated_donor=has_calibrated_donor,
        donor_min_db=donor_min_db,
        donor_max_db=donor_max_db,
        calibrated_bounds_by_format=dict(calibrated_bounds_by_format or {}),
    )
