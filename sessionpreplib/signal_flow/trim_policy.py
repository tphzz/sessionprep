"""Shared DAW-agnostic Pre-Insert Trim policy, slot inspection, and diagnostics.

Every DAW adapter builds a :class:`TrimPolicyConfig` (and optional per-track
:class:`Slot1Inspection`) and hands them to the signal-flow solver so all six
DAW processors share identical auto-insert, in-place patch, explicit-plugin
replacement, and unrelated-plugin blocking semantics.
"""

from __future__ import annotations

from collections.abc import Mapping

from .models import (
    MixerInsert,
    MixerSession,
    MixerTrack,
    Slot1Action,
    Slot1Inspection,
    Slot1Status,
    Slot1TrimDecision,
    TrimPluginInfo,
    TrimPolicyConfig,
)

__all__ = [
    "Slot1Action",
    "Slot1Inspection",
    "Slot1Status",
    "Slot1TrimDecision",
    "TrimPolicyConfig",
    "default_trim_policy_for_session",
    "evaluate_bus_slot1_trim",
    "format_blocked_buses_error",
    "format_slot1_blocked_message",
    "has_active_non_trim_inserts",
    "has_non_trim_inserts",
    "inspect_track_slot1",
    "matches_preferred_trim",
]


def default_trim_policy_for_session(
    mixer: MixerSession,
    donor_by_format: Mapping[str, TrimPluginInfo],
) -> TrimPolicyConfig:
    """Return ``mixer.trim_policy`` when present, else synthesize a compatible default."""
    if mixer.trim_policy is not None:
        if mixer.trim_policy.donor_by_format or not donor_by_format:
            return mixer.trim_policy
        return TrimPolicyConfig(
            preferred_plugin_id=mixer.trim_policy.preferred_plugin_id,
            preferred_plugin_label=mixer.trim_policy.preferred_plugin_label,
            slot_label=mixer.trim_policy.slot_label,
            next_slot_label=mixer.trim_policy.next_slot_label,
            pre_slot_a=mixer.trim_policy.pre_slot_a,
            donor_by_format=dict(donor_by_format),
            auto_choice_label=mixer.trim_policy.auto_choice_label,
            alternative_hint=mixer.trim_policy.alternative_hint,
            compatible_existing_ids=mixer.trim_policy.compatible_existing_ids,
        )
    is_pre = any(d.pre_slot_a for d in donor_by_format.values())
    return TrimPolicyConfig(
        preferred_plugin_id="auto",
        slot_label="Slot A",
        next_slot_label="Slot B",
        pre_slot_a=is_pre,
        donor_by_format=dict(donor_by_format),
    )


def _slot_zero_insert(trk: MixerTrack) -> MixerInsert | None:
    return next((ins for ins in trk.inserts if ins.slot_index == 0), None)


def inspect_track_slot1(trk: MixerTrack, policy: TrimPolicyConfig) -> Slot1Inspection:
    """Inspect *trk*'s pre-insert / Slot A (Slot 1) state using adapter metadata or generic fields."""
    if policy.pre_slot_a:
        donor = policy.donor_for_format(trk.format)
        info = trk.slot_a_trim if (trk.slot_a_trim is not None and trk.slot_a_trim.pre_slot_a) else donor
        return Slot1Inspection(
            status="native_pre_slot_a",
            plugin_id=info.plugin_id if info else policy.preferred_plugin_id,
            plugin_name=info.plugin_name if info else policy.preferred_plugin_label,
            trim_info=info,
        )
    if trk.slot_a_inspection is not None:
        return trk.slot_a_inspection
    if trk.slot_a_trim is not None:
        return Slot1Inspection(
            status="supported_trim",
            plugin_id=trk.slot_a_trim.plugin_id,
            plugin_name=trk.slot_a_trim.plugin_name,
            trim_info=trk.slot_a_trim,
        )
    slot0 = _slot_zero_insert(trk)
    if slot0 is None:
        return Slot1Inspection(status="empty")
    plug = slot0.plugin_name or slot0.plugin_identifier or "unknown plugin"
    return Slot1Inspection(
        status="occupied_other",
        plugin_id=slot0.plugin_identifier,
        plugin_name=plug,
    )


def has_non_trim_inserts(trk: MixerTrack, policy: TrimPolicyConfig) -> bool:
    """Return True when *trk* has any pre-fader insert other than a supported Slot A/1 trim.

    Includes powered-off and bypassed template inserts (standard mix-template chains
    saved offline until engaged during mixing) so pre-insert gain staging calibrates
    their operating level rather than skipping the bus.
    """
    insp = inspect_track_slot1(trk, policy)
    slot0_is_supported_trim = insp.status == "supported_trim"
    for ins in trk.inserts:
        if ins.slot_index == 0 and slot0_is_supported_trim:
            continue
        return True
    return False


def has_active_non_trim_inserts(trk: MixerTrack, policy: TrimPolicyConfig) -> bool:
    """Return True when *trk* has any active, unbypassed insert other than a supported Slot A/1 trim."""
    insp = inspect_track_slot1(trk, policy)
    slot0_is_supported_trim = insp.status == "supported_trim"
    for ins in trk.inserts:
        if not ins.is_active or ins.is_bypassed:
            continue
        if ins.slot_index == 0 and slot0_is_supported_trim:
            continue
        return True
    return False


def matches_preferred_trim(existing_plugin_id: str, policy: TrimPolicyConfig) -> bool:
    """Return True when *existing_plugin_id* matches *policy* (``auto`` accepts any supported trim)."""
    if policy.is_auto:
        return True
    pref = (policy.preferred_plugin_id or "auto").strip().lower()
    cur = (existing_plugin_id or "").strip().lower()
    if not cur:
        return False
    if cur == pref:
        return True
    compat = policy.compatible_existing_ids.get(pref)
    return bool(compat and cur in {c.lower() for c in compat})


def format_slot1_blocked_message(
    bus_name: str,
    insp: Slot1Inspection,
    policy: TrimPolicyConfig,
    *,
    track_format: str = "Stereo",
    code: str = "occupied_other",
) -> str:
    """Build a clear, actionable human remediation message for a blocked Slot A/1 bus."""
    slot = policy.slot_label
    nxt = policy.next_slot_label
    alt_suffix = f", {policy.alternative_hint}" if policy.alternative_hint else ""
    if code == "occupied_other":
        plug = insp.plugin_name or "unknown plugin"
        detail = f" ({insp.detail_reason})" if insp.detail_reason else ""
        return (
            f"Cannot apply {slot} gain staging on bus {bus_name!r}: Insert {slot} is occupied by "
            f"unrelated plugin {plug!r}{detail}. Move {plug!r} to {nxt} (or later){alt_suffix}, "
            "or disable Stage Mix Buses (Signal Flow)."
        )
    if code == "unpatchable_trim":
        plug = insp.plugin_name or "Trim plugin"
        reason = insp.detail_reason or "its state could not be validated safely"
        return (
            f"Cannot apply {slot} gain staging on bus {bus_name!r}: Insert {slot} plugin {plug!r} "
            f"cannot be patched safely ({reason}). Reset or replace it in {slot}{alt_suffix}, "
            "or disable Stage Mix Buses (Signal Flow)."
        )
    pref_lbl = policy.preferred_plugin_label or policy.preferred_plugin_id or "Trim"
    auto_hint = f" or switch Pre-Insert Trim to '{policy.auto_choice_label}'" if policy.auto_choice_label else ""
    return (
        f"Cannot auto-insert {slot} Trim ({pref_lbl}) on {track_format} bus {bus_name!r}: "
        f"no calibrated {track_format} {pref_lbl} donor is available in this template"
        f"{auto_hint}{alt_suffix}."
    )


def format_blocked_buses_error(
    blocked: Mapping[str, str],
    *,
    slot_label: str = "Slot A",
) -> str:
    """Format all blocked buses into a single clear error message for strict export refusal."""
    if not blocked:
        return ""
    if len(blocked) == 1:
        return next(iter(blocked.values()))
    lines = [
        f"Cannot export session: {slot_label} pre-insert gain staging is blocked on {len(blocked)} bus(es):"
    ]
    for bus_name, reason in blocked.items():
        lines.append(f"  - {bus_name}: {reason}")
    return "\n".join(lines)


def _decide_replacement(
    trk: MixerTrack,
    insp: Slot1Inspection,
    policy: TrimPolicyConfig,
) -> Slot1TrimDecision:
    donor = policy.donor_for_format(trk.format)
    if donor is None:
        return Slot1TrimDecision(
            action="blocked",
            blocked_code="missing_donor",
            blocked_reason=format_slot1_blocked_message(
                trk.name, insp, policy, track_format=trk.format, code="missing_donor",
            ),
        )
    return Slot1TrimDecision(
        action="replace_existing",
        trim_info=donor,
        auto_insert=False,
        replace_existing=True,
        replaced_plugin_name=insp.plugin_name or insp.plugin_id,
    )


def evaluate_bus_slot1_trim(
    trk: MixerTrack,
    policy: TrimPolicyConfig,
    *,
    is_terminal: bool,
    is_post_terminal: bool,
    needed_trim_db: float,
    has_trim_capability: bool = True,
) -> Slot1TrimDecision:
    """Evaluate how *trk*'s pre-insert trim should be handled during bus staging.

    Applies the unified 6-DAW policy identically across Routing Folders,
    intermediate Auxes, and terminal mix buses while exempting post-terminal chains.
    """
    if is_post_terminal or trk.track_type not in ("RoutingFolder", "Aux"):
        return Slot1TrimDecision(action="skip")
    insp = inspect_track_slot1(trk, policy)
    if insp.status == "native_pre_slot_a":
        if not has_trim_capability or insp.trim_info is None:
            return Slot1TrimDecision(action="skip")
        return Slot1TrimDecision(action="use_existing", trim_info=insp.trim_info)

    if insp.status == "supported_trim" and insp.trim_info is not None:
        if matches_preferred_trim(insp.plugin_id, policy):
            return Slot1TrimDecision(action="use_existing", trim_info=insp.trim_info)
        return _decide_replacement(trk, insp, policy)

    requires = has_trim_capability and (is_terminal or has_non_trim_inserts(trk, policy))
    if insp.status == "unpatchable_trim":
        if requires and insp.plugin_id and not matches_preferred_trim(insp.plugin_id, policy):
            return _decide_replacement(trk, insp, policy)
        if not requires or abs(needed_trim_db) < 0.05:
            return Slot1TrimDecision(action="skip")
        return Slot1TrimDecision(
            action="blocked",
            blocked_code="unpatchable_trim",
            blocked_reason=format_slot1_blocked_message(
                trk.name, insp, policy, track_format=trk.format, code="unpatchable_trim",
            ),
        )

    if not requires or abs(needed_trim_db) < 0.05:
        return Slot1TrimDecision(action="skip")

    if insp.status == "occupied_other":
        return Slot1TrimDecision(
            action="blocked",
            blocked_code="occupied_other",
            blocked_reason=format_slot1_blocked_message(
                trk.name, insp, policy, track_format=trk.format, code="occupied_other",
            ),
        )

    donor = policy.donor_for_format(trk.format)
    if donor is None:
        return Slot1TrimDecision(
            action="blocked",
            blocked_code="missing_donor",
            blocked_reason=format_slot1_blocked_message(
                trk.name, insp, policy, track_format=trk.format, code="missing_donor",
            ),
        )
    return Slot1TrimDecision(action="auto_insert", trim_info=donor, auto_insert=True)
