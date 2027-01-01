"""Pro Tools ``.ptx`` adapter for SessionPrep's DAW-agnostic signal-flow DAG engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

from ..signal_flow import (
    PROTOOLS_GAIN_LIMITS,
    LeafAudioInput,
    MixerInsert,
    MixerSend,
    MixerSession,
    MixerTrack,
    SignalFlowEdge,
    SignalFlowGraph,
    SignalFlowNode,
    Slot1Inspection,
    TrimPluginInfo,
    TrimPolicyConfig,
    build_signal_flow,
    pan_gains,
    protools_host_limits,
)
from ..signal_flow.trim_codecs import select_preferred_trim_donor
from ptxlib import (
    AaxTrimAvailability,
    PtxSession,
    PtxTrack,
    SlotATrimInfo,
    vcas_for_track,
)
from ptxlib._core.plugin_trim_reader import (
    avid_trim_db_to_step,
    avid_trim_step_to_db,
    build_synthetic_slot_a_trim_info,
)

__all__ = [
    "LeafAudioInput",
    "SignalFlowEdge",
    "SignalFlowGraph",
    "SignalFlowNode",
    "build_annotated_signal_flow",
    "pan_gains",
    "ptx_to_mixer_session",
]


def _quantize_avid_trim_db(db: float) -> float:
    return avid_trim_step_to_db(avid_trim_db_to_step(db))


def _resolve_vca_offset_db(ptx: PtxSession, track: PtxTrack) -> float:
    """Recursively accumulate active Pro Tools VCA attenuation dB controlling *track* (cycle-safe)."""
    total_db = 0.0
    for vca in vcas_for_track(ptx, track):
        if vca.is_muted or (vca.volume_db is not None and vca.volume_db <= PROTOOLS_GAIN_LIMITS.parallel_inf_db):
            return PROTOOLS_GAIN_LIMITS.fader_min_db
        total_db += float(vca.volume_db or 0.0)
    return total_db


def _adapt_slot_a_trim(trim: SlotATrimInfo | None) -> TrimPluginInfo | None:
    if trim is None:
        return None
    is_avid = trim.plugin_id == "trim"
    return TrimPluginInfo(
        plugin_id=trim.plugin_id,
        plugin_name=trim.plugin_name,
        gain_db=trim.gain_db,
        min_db=trim.min_db,
        max_db=trim.max_db,
        is_active=trim.is_active,
        is_bypassed=trim.is_bypassed,
        is_clean_donor=trim.is_clean_donor,
        precision_decimals=2 if is_avid else 1,
        quantize_db=_quantize_avid_trim_db if is_avid else None,
    )


_PROTOOLS_TRIM_LABELS: dict[str, str] = {
    "auto": "Auto (Template / Avid Trim)",
    "trim": "Avid Trim",
    "trackcontrol": "DMG Audio TrackControl",
    "protility": "Process.Audio Protility",
}


def _infer_ptx_trim_plugin_id(plugin_name: str, fourcc: str) -> str:
    fcc = (fourcc or "").lower()
    nm = (plugin_name or "").strip().lower()
    if fcc.startswith("dmga/trct/") or nm == "trackcontrol":
        return "trackcontrol"
    if fcc.startswith("digi/trim/") or nm == "trim":
        return "trim"
    if fcc.startswith("prau/prty/") or nm == "protility":
        return "protility"
    return ""


def _inspect_ptx_slot_a(trk: PtxTrack, adapted_trim: TrimPluginInfo | None) -> Slot1Inspection:
    if adapted_trim is not None:
        return Slot1Inspection(
            status="supported_trim",
            plugin_id=adapted_trim.plugin_id,
            plugin_name=adapted_trim.plugin_name,
            trim_info=adapted_trim,
        )
    slot0 = next((ins for ins in trk.inserts if ins.slot_index == 0), None)
    if slot0 is None:
        return Slot1Inspection(status="empty")
    inferred = _infer_ptx_trim_plugin_id(slot0.plugin_name, slot0.fourcc)
    if inferred:
        return Slot1Inspection(
            status="unpatchable_trim",
            plugin_id=inferred,
            plugin_name=slot0.plugin_name or slot0.fourcc or inferred,
            detail_reason="unsupported channel format, multi-mono, or non-default switch state (+12 dB/Mute/Phase)",
        )
    return Slot1Inspection(
        status="occupied_other",
        plugin_id=slot0.fourcc,
        plugin_name=slot0.plugin_name or slot0.fourcc or "unknown plugin",
    )


def _resolve_ptx_donor_trims_by_format(
    tracks: list[MixerTrack],
    *,
    preferred_trim_plugin: str,
    allow_donorless_synthesis: bool,
) -> dict[str, TrimPluginInfo]:
    pref = (preferred_trim_plugin or "auto").strip().lower()
    active_tracks = [t for t in tracks if not t.is_inactive]
    by_fmt: dict[str, TrimPluginInfo] = {}
    for fmt in ("Mono", "Stereo"):
        donor = select_preferred_trim_donor(active_tracks, fmt, preferred_plugin_id=pref)
        if donor is not None and donor.slot_a_trim is not None:
            by_fmt[fmt] = donor.slot_a_trim
            continue
        if not allow_donorless_synthesis:
            continue
        synth_pid = "trim" if pref == "auto" else pref
        info = build_synthetic_slot_a_trim_info(synth_pid, fmt)
        adapted = _adapt_slot_a_trim(info)
        if adapted is not None:
            by_fmt[fmt] = adapted
    return by_fmt


def ptx_to_mixer_session(
    ptx: PtxSession,
    *,
    preferred_trim_plugin: str = "auto",
    allow_donorless_synthesis: bool = False,
    aax_availability: AaxTrimAvailability | None = None,
) -> MixerSession:
    """Adapt a parsed Pro Tools :class:`PtxSession` into a DAW-agnostic :class:`MixerSession`."""
    del aax_availability
    pref = (preferred_trim_plugin or "auto").strip().lower()
    tracks: list[MixerTrack] = []
    for trk in ptx.tracks:
        inserts = tuple(
            MixerInsert(
                slot_index=ins.slot_index,
                plugin_name=ins.plugin_name,
                is_active=ins.is_active,
                is_bypassed=ins.is_bypassed,
                plugin_identifier=ins.fourcc,
            )
            for ins in trk.inserts
        )
        sends = tuple(
            MixerSend(
                destination_bus=snd.destination.name if snd.destination else "",
                slot=snd.slot,
                volume_db=snd.volume_db,
                is_muted=snd.is_muted,
                is_pre_fader=snd.is_pre_fader,
            )
            for snd in trk.sends
            if snd.destination and snd.destination.name
        )
        adapted_trim = _adapt_slot_a_trim(trk.slot_a_trim)
        tracks.append(
            MixerTrack(
                name=trk.name,
                track_type=trk.track_type,
                format=trk.format,
                index=trk.index,
                input_bus=trk.input_path.name if trk.input_path else None,
                input_is_bus=bool(trk.input_path and trk.input_path.kind == "bus"),
                output_bus=trk.main_output.name if trk.main_output else None,
                parent_folder=trk.parent_folder_name,
                volume_db=trk.volume_db,
                pan_left=trk.pan_left,
                pan_right=trk.pan_right,
                is_muted=trk.is_muted,
                is_inactive=trk.is_inactive,
                vca_offset_db=_resolve_vca_offset_db(ptx, trk),
                inserts=inserts,
                sends=sends,
                slot_a_trim=adapted_trim,
                slot_a_inspection=_inspect_ptx_slot_a(trk, adapted_trim),
            )
        )
    donor_by_fmt = _resolve_ptx_donor_trims_by_format(
        tracks,
        preferred_trim_plugin=pref,
        allow_donorless_synthesis=allow_donorless_synthesis,
    )
    trim_policy = TrimPolicyConfig(
        preferred_plugin_id=pref,
        preferred_plugin_label=_PROTOOLS_TRIM_LABELS.get(pref, pref),
        slot_label="Slot A",
        next_slot_label="Slot B",
        pre_slot_a=False,
        donor_by_format=donor_by_fmt,
        auto_choice_label=_PROTOOLS_TRIM_LABELS["auto"],
    )
    return MixerSession(
        sample_rate=ptx.info.sample_rate or 0,
        tracks=tuple(tracks),
        donor_trim_by_format=donor_by_fmt or None,
        trim_policy=trim_policy,
    )


def build_annotated_signal_flow(
    ptx: PtxSession,
    leaf_audio: Mapping[str, LeafAudioInput] | None = None,
    config: Mapping[str, Any] | None = None,
    *,
    stage_bus_faders: bool = True,
    attenuate_only: bool = False,
    include_sends: bool = False,
    strict_slot_a: bool = True,
    allow_missing_donor: bool = False,
    allow_leaf_convergence: bool = False,
    leaf_loader: Callable[[str], LeafAudioInput | None] | None = None,
    leaf_gains: Mapping[str, tuple[float, ...]] | None = None,
    leaf_file_signatures: Mapping[str, tuple[str, int, int] | None] | None = None,
    leaf_filepaths: Mapping[str, str] | None = None,
    bus_fader_overrides: Mapping[str, float] | None = None,
    bus_outlier_overrides: Mapping[str, bool] | None = None,
    leaf_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    named_anchor_leaf: str | None = None,
    stem_print_taps: tuple[tuple[str, str, float] | tuple[str, str, float, float | None], ...] | None = None,
    strict_groups: tuple[tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], str | None], ...] | None = None,
    dry_null_specs: tuple[Any, ...] | None = None,
    preferred_trim_plugin: str = "auto",
    allow_donorless_synthesis: bool = False,
    aax_availability: AaxTrimAvailability | None = None,
    fader_ceiling_db: float = 12.0,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Reconstruct the Pro Tools signal-flow DAG, sum audio in float64, and stage bus faders."""
    mixer = ptx_to_mixer_session(
        ptx,
        preferred_trim_plugin=preferred_trim_plugin,
        allow_donorless_synthesis=allow_donorless_synthesis,
        aax_availability=aax_availability,
    )
    cfg = dict(config or {})
    declared_pan = ptx.info.pan_depth_db
    pan_law_db = (
        float(declared_pan)
        if declared_pan is not None and math.isfinite(float(declared_pan))
        else float(cfg.get("protools_pan_law_db", -3.0))
    )
    return build_signal_flow(
        mixer,
        leaf_audio=leaf_audio,
        config=cfg,
        host_limits=protools_host_limits(fader_ceiling_db),
        pan_law_db=pan_law_db,
        stage_bus_faders=stage_bus_faders,
        attenuate_only=attenuate_only,
        include_sends=include_sends,
        strict_slot_a=strict_slot_a,
        allow_missing_donor=allow_missing_donor,
        allow_leaf_convergence=allow_leaf_convergence,
        leaf_loader=leaf_loader,
        leaf_gains=leaf_gains,
        leaf_file_signatures=leaf_file_signatures,
        leaf_filepaths=leaf_filepaths,
        bus_fader_overrides=bus_fader_overrides,
        bus_outlier_overrides=bus_outlier_overrides,
        leaf_metadata=leaf_metadata,
        named_anchor_leaf=named_anchor_leaf,
        stem_print_taps=stem_print_taps,
        strict_groups=strict_groups,
        dry_null_specs=dry_null_specs,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
