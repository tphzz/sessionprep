"""DAWproject XML signal-flow adapter, offline template preview, and bus XML patching.

Uses Python standard-library XML + ZIP primitives so offline topology inspection,
signal-flow preview, and XML-level channel patching work cleanly without requiring
``dawproject-py`` at import time and remain compatible with both ``xml.etree.ElementTree``
and ``lxml.etree`` elements.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import io
import logging
import math
import os
from pathlib import Path
import re
from typing import Any
from xml.etree import ElementTree as ET
import zipfile
import zlib

import numpy as np
import soundfile as sf

from ..models import ParamSpec, SessionContext, TrackContext
from ..signal_flow import (
    DAWPROJECT_GAIN_LIMITS,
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
    DAWPROJECT_TRIM_PLUGIN_LABELS as DAWPROJECT_TRIM_PLUGIN_LABELS,
    VALID_DAWPROJECT_TRIM_PLUGINS as VALID_DAWPROJECT_TRIM_PLUGINS,
    dawproject_core_config_params,
)
from .dawproject_vst3 import (
    Vst3TrimDonor,
    has_calibrated_vst3_trim_donor,
    inspect_vst3_slot1_trim,
    resolve_vst3_trim_donor,
)

log = logging.getLogger(__name__)

VALID_DAWPROJECT_GAIN_MODES = (
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_NONE,
)

CLIP_GAIN_DAWPROJECT_MODES = frozenset({
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
})

_CHANNEL_XSD_CHILD_ORDER: dict[str, int] = {
    "Devices": 0,
    "Mute": 1,
    "Pan": 2,
    "Sends": 3,
    "Volume": 4,
}

_DEVICE_BASE_XSD_CHILD_ORDER: dict[str, int] = {
    "Parameters": 0,
    "Enabled": 1,
    "State": 2,
}

_XSD_CHILD_ORDER_BY_PARENT: dict[str, dict[str, int]] = {
    "Channel": _CHANNEL_XSD_CHILD_ORDER,
    "Send": {"Enable": 0, "Pan": 1, "Volume": 2},
    "Device": _DEVICE_BASE_XSD_CHILD_ORDER,
    "Vst2Plugin": _DEVICE_BASE_XSD_CHILD_ORDER,
    "Vst3Plugin": _DEVICE_BASE_XSD_CHILD_ORDER,
    "ClapPlugin": _DEVICE_BASE_XSD_CHILD_ORDER,
    "AuPlugin": _DEVICE_BASE_XSD_CHILD_ORDER,
    "BuiltinDevice": _DEVICE_BASE_XSD_CHILD_ORDER,
    "Equalizer": {
        **_DEVICE_BASE_XSD_CHILD_ORDER,
        "Band": 3,
        "InputGain": 4,
        "OutputGain": 5,
    },
    "Band": {"Freq": 0, "Gain": 1, "Q": 2, "Enabled": 3},
    "Compressor": {
        **_DEVICE_BASE_XSD_CHILD_ORDER,
        "Attack": 3,
        "AutoMakeup": 4,
        "InputGain": 5,
        "OutputGain": 6,
        "Ratio": 7,
        "Release": 8,
        "Threshold": 9,
    },
    "NoiseGate": {
        **_DEVICE_BASE_XSD_CHILD_ORDER,
        "Attack": 3,
        "Range": 4,
        "Ratio": 5,
        "Release": 6,
        "Threshold": 7,
    },
    "Limiter": {
        **_DEVICE_BASE_XSD_CHILD_ORDER,
        "Attack": 3,
        "InputGain": 4,
        "OutputGain": 5,
        "Release": 6,
        "Threshold": 7,
    },
}

def normalize_dawproject_trim_plugin(value: str | None) -> str:
    pid = (value or "auto").strip().lower()
    return pid if pid in VALID_DAWPROJECT_TRIM_PLUGINS else "auto"


def dawproject_config_params() -> list[ParamSpec]:
    """Return DAWproject blank-project, gain-staging, VST3 Trim, and signal-flow bus parameters."""
    return dawproject_core_config_params()


def dawproject_strip_silence_config_params() -> list[ParamSpec]:
    """Return conservative DAWproject Strip Silence (non-destructive subclip) parameters."""
    return build_strip_silence_params("dawproject_strip_")


def resolve_dawproject_group_strip_opt_in(group_name: str | None, session: SessionContext) -> bool:
    """Return whether *group_name* is opted in to Strip Silence in *session*'s active groups."""
    if not group_name:
        return False
    gui_cfg = session.config.get("gui")
    groups = gui_cfg.get("groups", []) if isinstance(gui_cfg, dict) else []
    target_lc = group_name.strip().lower()
    for g in groups:
        if isinstance(g, dict) and str(g.get("name", "")).strip().lower() == target_lc:
            if "strip_silence" in g:
                return bool(g["strip_silence"])
            return default_group_strip_silence(group_name, is_new_group=False)
    return default_group_strip_silence(group_name, is_new_group=False)


def resolve_dawproject_track_strip(
    session: SessionContext,
    entry_id: str,
    group_name: str | None,
    *,
    scope: str,
    base_params: StripSilenceParams,
    strip_overrides: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective Strip Silence settings for one Phase 3 DAWproject track entry."""
    override = strip_overrides.get(entry_id) if isinstance(strip_overrides, Mapping) else None
    group_opt_in = resolve_dawproject_group_strip_opt_in(group_name, session)
    return resolve_track_strip_decision(
        scope=scope,
        group_opt_in=group_opt_in,
        base_params=base_params,
        override=override if isinstance(override, Mapping) else None,
    )


@dataclass(frozen=True)
class DawProjectFolderMeta:
    """Resolved offline routing metadata for one DAWproject template folder."""

    folder_id: str
    folder_name: str
    folder_type: str  # "routing" | "basic"
    bus_channel_id: str | None
    bus_channel_name: str | None
    resolved_routing_channel_id: str | None
    output_chain: str
    resolved_routing_channel_name: str | None = None


_KNOWN_AUDIO_EXTENSIONS = frozenset({
    ".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg", ".w64", ".rf64", ".caf", ".sd2", ".mxf",
})


def strip_known_audio_ext(name: str) -> str:
    """Strip a known audio file extension while preserving dotted track names like ``Kick 1.5``."""
    stem, ext = os.path.splitext(name)
    if ext.lower() in _KNOWN_AUDIO_EXTENSIONS and stem.strip():
        return stem.strip()
    return name


def is_cubase_template_app(root: Any) -> bool:
    """Return True when ``<Application name="...">`` identifies Steinberg Cubase or Nuendo."""
    app_el = root.find("Application") if root is not None else None
    if app_el is None:
        return False
    app_name = str(app_el.get("name") or "").strip().lower()
    return app_name.startswith("cubase") or app_name.startswith("nuendo")


_FX_FOLDER_NAME_RE = re.compile(r"^(?:fx[\s_-]*|fx(?:rv|dly|mod)|reverb|delay|effects?)\b", re.IGNORECASE)


def is_dawproject_fx_folder_name(name: str) -> bool:
    """Return True for canonical FX folder names when Cubase flattens effect channels on export."""
    clean = (name or "").strip()
    if not clean:
        return False
    low = clean.lower()
    if low in ("fx", "fxrv", "fxdly", "fxmod", "allfx"):
        return True
    return bool(_FX_FOLDER_NAME_RE.match(clean))


def is_cubase_synthetic_io_folder(
    name: str | None,
    *,
    parent_id: str | None,
    has_channel: bool,
    has_children: bool,
    is_cubase_app: bool,
) -> bool:
    """Return True for Cubase's empty synthetic top-level ``Input/Output`` folder track."""
    return (
        is_cubase_app
        and parent_id is None
        and not has_channel
        and not has_children
        and (name or "").strip().lower() == "input/output"
    )


def normalize_dawproject_channel_order_xml(root: Any) -> int:
    """Reorder ``<Channel>``, ``<Send>``, and device children into strict ``DAWProject.xsd`` 1.0 order.

    Returns the number of parent elements reordered. Non-element nodes (such as XML
    comments) are preserved safely without raising on callable ``.tag`` attributes.
    """
    reordered = 0
    for parent_el in list(root.iter()):
        if not isinstance(getattr(parent_el, "tag", None), str):
            continue
        order_map = _XSD_CHILD_ORDER_BY_PARENT.get(_local_tag(parent_el.tag))
        if order_map is None:
            continue
        children = list(parent_el)
        if len(children) < 2:
            continue
        elem_ranks = [
            order_map.get(_local_tag(c.tag), 99)
            for c in children
            if isinstance(getattr(c, "tag", None), str)
        ]
        if elem_ranks == sorted(elem_ranks):
            continue
        indexed = list(enumerate(children))
        indexed.sort(
            key=lambda pair: (
                order_map.get(_local_tag(pair[1].tag), 99)
                if isinstance(getattr(pair[1], "tag", None), str)
                else 100,
                pair[0],
            )
        )
        for child in children:
            parent_el.remove(child)
        for _orig_idx, child in indexed:
            parent_el.append(child)
        reordered += 1
    return reordered


def read_dawproject_project_xml(zf: zipfile.ZipFile) -> bytes:
    """Read ``project.xml`` case-insensitively from a ``.dawproject`` archive."""
    names_lc = {m.replace("\\", "/").lower(): m for m in zf.namelist()}
    member = names_lc.get("project.xml")
    if member is None:
        raise KeyError("Template ZIP missing project.xml.")
    return zf.read(member)


@dataclass(frozen=True)
class DawProjectTopologySummary:
    """Parsed offline ``.dawproject`` template folder metadata indexed by ID and lowercase name."""

    template_path: str
    by_id: dict[str, DawProjectFolderMeta] = field(default_factory=dict)
    by_name: dict[str, DawProjectFolderMeta] = field(default_factory=dict)
    donor_plugin_name: str | None = None
    has_calibrated_donor: bool = False
    donor_min_db: float | None = None
    donor_max_db: float | None = None
    calibrated_bounds_by_format: dict[str, tuple[float, float]] = field(default_factory=dict)

    def lookup(self, folder_id: str, folder_name: str) -> DawProjectFolderMeta | None:
        return self.by_id.get(folder_id) or self.by_name.get(folder_name.lower())


@dataclass(frozen=True)
class DawprojectTemplateAudit:
    """Pre-export integrity and compatibility audit for a ``.dawproject`` template."""

    template_path: str
    is_valid: bool
    sample_rate: int | None = None
    folder_count: int = 0
    has_master_channel: bool = False
    external_ref_count: int = 0
    donor_plugin_name: str | None = None
    has_calibrated_donor: bool = False
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    is_blank_project: bool = False


@dataclass
class DawProjectMixerMap:
    """Parsed DAWproject mixer snapshot plus XML-to-node lookup tables for patching."""

    mixer: MixerSession
    channel_id_by_node: dict[str, str]
    node_by_channel_id: dict[str, str]
    master_channel_id: str | None
    donors: tuple[Vst3TrimDonor, ...]
    sample_rate: int
    has_explicit_sample_rate: bool = True


def dawproject_host_limits(
    fader_ceiling_db: float = 6.0,
    *,
    leaf_trim_min_db: float | None = None,
    leaf_trim_max_db: float | None = None,
) -> HostGainLimits:
    """Return :class:`HostGainLimits` calibrated to *fader_ceiling_db* (default ``+6.0 dB``)."""
    if isinstance(fader_ceiling_db, bool):
        ceil = 6.0
    else:
        try:
            raw_ceil = float(fader_ceiling_db)
            ceil = raw_ceil if math.isfinite(raw_ceil) else 6.0
        except (TypeError, ValueError, OverflowError):
            ceil = 6.0
    lt_min = (
        float(leaf_trim_min_db)
        if (leaf_trim_min_db is not None and math.isfinite(float(leaf_trim_min_db)))
        else DAWPROJECT_GAIN_LIMITS.leaf_trim_min_db
    )
    lt_max = (
        float(leaf_trim_max_db)
        if (leaf_trim_max_db is not None and math.isfinite(float(leaf_trim_max_db)))
        else DAWPROJECT_GAIN_LIMITS.leaf_trim_max_db
    )
    return HostGainLimits(
        fader_min_db=DAWPROJECT_GAIN_LIMITS.fader_min_db,
        fader_max_db=max(0.0, min(48.0, ceil)),
        clip_gain_min_db=DAWPROJECT_GAIN_LIMITS.clip_gain_min_db,
        clip_gain_max_db=DAWPROJECT_GAIN_LIMITS.clip_gain_max_db,
        leaf_trim_min_db=lt_min,
        leaf_trim_max_db=lt_max,
        leaf_shift_floor_db=DAWPROJECT_GAIN_LIMITS.leaf_shift_floor_db,
        parallel_inf_db=DAWPROJECT_GAIN_LIMITS.parallel_inf_db,
    )


def resolve_dawproject_track_staging(
    session: SessionContext,
    track: TrackContext,
    *,
    gain_mode: str = GAIN_MODE_TRIM_AND_FADER,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = 6.0,
    leaf_trim_min_db: float | None = None,
    leaf_trim_max_db: float | None = None,
) -> TrackStagingPlan:
    """Resolve DAWproject transfer media, Slot 1 Trim / Clip Gain, and Track Fader dB.

    When *apply_trim_gain* is ``False`` (unity-insert mode) on un-normalized audio in trim modes,
    pre-insert Trim and inverse Fader both remain ``0.0 dB`` so rough-mix balance is never
    inverted without the matching pre-insert gain. On prepared (gain-baked) audio,
    Track Fader carries ``prepared_fader_db`` in balance-preserving modes.
    """
    mode = resolve_effective_gain_mode(
        gain_mode,
        gain_staging_mode=session.effective_gain_staging_mode(),
        default_method=TRACK_GAIN_METHOD_TRIM,
    )
    limits = dawproject_host_limits(
        fader_ceiling_db, leaf_trim_min_db=leaf_trim_min_db, leaf_trim_max_db=leaf_trim_max_db,
    )
    plan = resolve_track_staging(session, track, mode, limits=limits, default_method=TRACK_GAIN_METHOD_TRIM)
    if not apply_trim_gain and abs(plan.baked_gain_db) < 1e-9 and abs(plan.trim_gain_db) > 1e-9:
        return TrackStagingPlan(
            filepath=plan.filepath,
            clip_gain_db=0.0,
            trim_gain_db=0.0,
            fader_db=0.0,
            baked_gain_db=0.0,
            prepared_fader_db=plan.prepared_fader_db,
        )
    if mode in (GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_TRIM_AND_FADER) and abs(plan.baked_gain_db) < 1e-9 and abs(plan.prepared_fader_db) < 1e-9:
        is_clip = mode == GAIN_MODE_CLIP_AND_FADER
        pre_gain = plan.clip_gain_db if is_clip else plan.trim_gain_db
        if abs(pre_gain) > 1e-9:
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


def _local_tag(tag: Any) -> str:
    text = str(tag or "")
    return text.rsplit("}", 1)[-1] if "}" in text else text


def _is_folder_elem(elem: Any) -> bool:
    raw = (elem.get("contentType") or "").replace(" ", ",")
    return any(tok.strip().lower() == "tracks" for tok in raw.split(","))


def _parse_volume_db(vol_elem: Any) -> float:
    if vol_elem is None:
        return 0.0
    raw = vol_elem.get("value")
    if raw is None:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(val):
        return 0.0
    unit = (vol_elem.get("unit") or "linear").strip().lower()
    if unit == "decibel":
        return max(-144.0, min(48.0, val))
    if val <= 0.0:
        return -144.0
    return max(-144.0, min(48.0, 20.0 * math.log10(val)))


def _parse_pan(pan_elem: Any) -> float | None:
    if pan_elem is None:
        return None
    raw = pan_elem.get("value")
    if raw is None:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    lo_s, hi_s = pan_elem.get("min"), pan_elem.get("max")
    try:
        lo = float(lo_s) if lo_s is not None else 0.0
        hi = float(hi_s) if hi_s is not None else 1.0
    except ValueError:
        lo, hi = 0.0, 1.0
    if hi <= lo:
        return 0.0
    norm = max(0.0, min(1.0, (val - lo) / (hi - lo)))
    return round((norm - 0.5) * 200.0, 2)


def _xml_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    low = val.strip().lower()
    if low in ("true", "1"):
        return True
    if low in ("false", "0"):
        return False
    return default


def _collect_raw_channels(root: Any) -> list[tuple[Any | None, Any, str, str]]:
    """Return ``(track_elem_or_None, channel_elem, parent_folder_name, synthetic_id)`` in structure order."""
    structure = root.find("Structure")
    if structure is None:
        return []
    out: list[tuple[Any | None, Any, str, str]] = []
    syn_idx = [0]

    def _next_syn(ch_el: Any) -> str:
        cid = (ch_el.get("id") or "").strip()
        if cid:
            return cid
        syn_idx[0] += 1
        return f"__dp_ch_{syn_idx[0]}"

    def _walk_track(trk_el: Any, parent_name: str) -> None:
        ch_el = trk_el.find("Channel")
        if ch_el is not None:
            out.append((trk_el, ch_el, parent_name, _next_syn(ch_el)))
        my_name = str(trk_el.get("name") or "") if _is_folder_elem(trk_el) else parent_name
        for child in trk_el.findall("Track"):
            _walk_track(child, my_name)

    for child in list(structure):
        tag = _local_tag(child.tag)
        if tag == "Track":
            _walk_track(child, "")
        elif tag == "Channel":
            out.append((None, child, "", _next_syn(child)))
    return out


def _identify_master_channel_id(
    entries: list[tuple[Any | None, Any, str, str]],
) -> str | None:
    targeted = {
        (ch.get("destination") or "").strip()
        for _, ch, _, _ in entries
        if (ch.get("destination") or "").strip()
    }
    candidates: list[str] = []
    for trk_el, ch_el, _, cid in entries:
        if trk_el is not None and _is_folder_elem(trk_el):
            continue
        role = (ch_el.get("role") or "").strip().lower()
        dest = (ch_el.get("destination") or "").strip()
        if role == "master" and not dest:
            candidates.append(cid)
    for cid in candidates:
        if cid in targeted:
            return cid
    return candidates[0] if candidates else None


def _is_active_builtin_equalizer(dev_el: Any) -> bool:
    """Return True when a built-in DAWproject ``<Equalizer>`` actively alters audio (non-flat)."""
    if not _xml_bool(dev_el.get("loaded"), True):
        return False
    en_el = dev_el.find("Enabled")
    if en_el is not None and not _xml_bool(en_el.get("value"), True):
        return False
    for gain_tag in ("InputGain", "OutputGain"):
        gel = dev_el.find(gain_tag)
        if gel is not None:
            try:
                if abs(float(gel.get("value") or 0.0)) >= 0.05:
                    return True
            except ValueError:
                pass
    for band in dev_el.findall("Band"):
        b_en = band.find("Enabled")
        if b_en is not None and not _xml_bool(b_en.get("value"), True):
            continue
        b_type = (band.get("type") or "").strip().lower()
        if b_type in ("highpass", "lowpass", "bandpass", "notch"):
            return True
        g_el = band.find("Gain")
        if g_el is not None:
            try:
                if abs(float(g_el.get("value") or 0.0)) >= 0.05:
                    return True
            except ValueError:
                pass
    return False


def _inspect_dawproject_slot1_device(
    dev_el: Any | None,
    donor: Vst3TrimDonor | None,
) -> Slot1Inspection:
    if dev_el is None:
        return Slot1Inspection(status="empty")
    tag = _local_tag(dev_el.tag)
    dev_name = str(dev_el.get("deviceName") or dev_el.get("name") or tag)
    dev_id = str(dev_el.get("deviceID") or "")
    if donor is not None:
        if donor.is_calibrated and donor.has_valid_state:
            return Slot1Inspection(
                status="supported_trim",
                plugin_id=donor.plugin_id,
                plugin_name=donor.plugin_name,
                trim_info=donor.trim_info,
            )
        return Slot1Inspection(
            status="unpatchable_trim",
            plugin_id=donor.plugin_id,
            plugin_name=donor.plugin_name,
            detail_reason="missing, external, or uncalibrated .vstpreset state",
        )
    if tag == "Vst2Plugin":
        return Slot1Inspection(
            status="occupied_other",
            plugin_id=dev_id,
            plugin_name=dev_name,
            detail_reason="legacy VST2 plugin; only VST3 Trim plugins are supported",
        )
    return Slot1Inspection(status="occupied_other", plugin_id=dev_id, plugin_name=dev_name)


def _parse_channel_devices(
    ch_el: Any,
    read_member: Callable[[str], bytes | None],
    *,
    track_format: str,
    cid: str,
    idx: int,
) -> tuple[tuple[MixerInsert, ...], Vst3TrimDonor | None, Slot1Inspection]:
    devices_el = ch_el.find("Devices")
    if devices_el is None:
        return (), None, Slot1Inspection(status="empty")
    inserts: list[MixerInsert] = []
    donor: Vst3TrimDonor | None = None
    first_plugin_el: Any | None = None
    device_elems = [el for el in devices_el if isinstance(getattr(el, "tag", None), str)]
    plug_slot_i = 0
    for dev_el in device_elems:
        tag = _local_tag(dev_el.tag)
        if tag == "Equalizer":
            if _is_active_builtin_equalizer(dev_el):
                inserts.append(
                    MixerInsert(
                        slot_index=max(1, plug_slot_i + 1),
                        plugin_name=str(dev_el.get("deviceName") or dev_el.get("name") or "EQ"),
                        is_active=True,
                        is_bypassed=False,
                        plugin_identifier=str(dev_el.get("deviceID") or ""),
                    )
                )
            continue
        dev_name = str(dev_el.get("deviceName") or dev_el.get("name") or tag)
        dev_id = str(dev_el.get("deviceID") or "")
        loaded = _xml_bool(dev_el.get("loaded"), True)
        en_el = dev_el.find("Enabled")
        enabled = _xml_bool(en_el.get("value"), True) if en_el is not None else True
        if plug_slot_i == 0:
            first_plugin_el = dev_el
            donor = inspect_vst3_slot1_trim(
                dev_el, read_member, track_format=track_format, source_channel_id=cid, source_index=idx,
            )
        slot_bypassed = (not enabled) or (plug_slot_i == 0 and donor is not None and donor.trim_info.is_bypassed)
        inserts.append(
            MixerInsert(
                slot_index=plug_slot_i,
                plugin_name=dev_name,
                is_active=loaded,
                is_bypassed=slot_bypassed,
                plugin_identifier=dev_id,
            )
        )
        plug_slot_i += 1
    insp = _inspect_dawproject_slot1_device(first_plugin_el, donor)
    return tuple(inserts), donor, insp


def _parse_channel_sends(ch_el: Any) -> tuple[MixerSend, ...]:
    sends_el = ch_el.find("Sends")
    if sends_el is None:
        return ()
    sends: list[MixerSend] = []
    for s_idx, snd_el in enumerate(sends_el.findall("Send"), 1):
        dest = (snd_el.get("destination") or "").strip()
        if not dest:
            continue
        en_el = snd_el.find("Enable")
        enabled = _xml_bool(en_el.get("value"), True) if en_el is not None else True
        stype = (snd_el.get("type") or "post").strip().lower()
        vol_db = _parse_volume_db(snd_el.find("Volume"))
        slot = str(snd_el.get("name") or f"Send {s_idx}")
        sends.append(
            MixerSend(
                destination_bus=dest,
                slot=slot,
                volume_db=vol_db,
                is_muted=not enabled,
                is_pre_fader=(stype == "pre"),
            )
        )
    return tuple(sends)


def _detect_optional_template_sample_rate(root: Any) -> int | None:
    for audio_el in root.iter("Audio"):
        sr_s = audio_el.get("sampleRate")
        if sr_s:
            try:
                sr = int(float(sr_s))
                if sr > 0:
                    return sr
            except ValueError:
                pass
    return None


def _detect_template_sample_rate(root: Any) -> int:
    return _detect_optional_template_sample_rate(root) or 48000


def _classify_channel_track_type(
    trk_el: Any | None,
    ch_el: Any,
    cid: str,
    master_cid: str | None,
) -> str | None:
    role = (ch_el.get("role") or "regular").strip().lower()
    if role == "vca":
        return None
    if cid == master_cid:
        return "Master"
    if trk_el is not None and _is_folder_elem(trk_el):
        return "RoutingFolder"
    if role in ("submix", "effect"):
        return "Aux"
    if role == "master":
        # Unreferenced secondary hardware output (e.g., Cubase AIO 5/6)
        return None if not (ch_el.get("destination") or "").strip() else "Aux"
    return "Audio" if trk_el is not None else "Aux"


def _unique_node_name(base: str, used_lc: set[str], suffix: str) -> str:
    name = base.strip() or suffix
    if name.lower() not in used_lc:
        used_lc.add(name.lower())
        return name
    cand = f"{name} ({suffix})"
    if cand.lower() not in used_lc:
        used_lc.add(cand.lower())
        return cand
    n = 2
    while f"{name}_{n}".lower() in used_lc:
        n += 1
    out = f"{name}_{n}"
    used_lc.add(out.lower())
    return out


def _build_mixer_track_from_xml(
    idx: int,
    trk_el: Any | None,
    ch_el: Any,
    parent_name: str,
    cid: str,
    master_cid: str | None,
    used_names: set[str],
    reader: Callable[[str], bytes | None],
    *,
    apply_trim_gain: bool,
) -> tuple[MixerTrack, Vst3TrimDonor | None] | None:
    ttype = _classify_channel_track_type(trk_el, ch_el, cid, master_cid)
    if ttype is None:
        return None
    raw_name = (trk_el.get("name") if trk_el is not None else None) or ch_el.get("name") or cid
    suffix = "Bus" if trk_el is None else ("Track" if ttype == "Audio" else cid)
    node_name = _unique_node_name(str(raw_name), used_names, suffix)
    ch_count_s = ch_el.get("audioChannels")
    try:
        ch_count = int(ch_count_s) if ch_count_s is not None else 2
    except ValueError:
        ch_count = 2
    fmt = "Mono" if ch_count == 1 else "Stereo"
    dest = (ch_el.get("destination") or "").strip()
    in_bus: str | None
    out_bus: str | None
    if ttype == "Master":
        in_bus, out_bus = None, cid
    else:
        in_bus = cid if ttype in ("RoutingFolder", "Aux") else None
        out_bus = dest or master_cid
    mute_el = ch_el.find("Mute")
    inserts, donor, slot1_insp = _parse_channel_devices(ch_el, reader, track_format=fmt, cid=cid, idx=idx)
    track = MixerTrack(
        name=node_name,
        track_type=ttype,
        format=fmt,
        index=idx,
        input_bus=in_bus,
        input_is_bus=bool(in_bus),
        output_bus=out_bus,
        parent_folder=parent_name,
        volume_db=_parse_volume_db(ch_el.find("Volume")),
        pan_left=_parse_pan(ch_el.find("Pan")) if fmt == "Mono" else None,
        pan_right=None,
        is_muted=_xml_bool(mute_el.get("value"), False) if mute_el is not None else False,
        is_inactive=not _xml_bool(trk_el.get("loaded"), True) if trk_el is not None else False,
        vca_offset_db=0.0,
        inserts=inserts,
        sends=_parse_channel_sends(ch_el),
        slot_a_trim=donor.trim_info if (donor is not None and apply_trim_gain and donor.is_calibrated) else None,
        slot_a_inspection=slot1_insp if apply_trim_gain else None,
    )
    return track, donor


def dawproject_xml_to_mixer_session(
    root: Any,
    read_member: Callable[[str], bytes | None] | None = None,
    *,
    apply_trim_gain: bool = True,
    preferred_trim_plugin: str = "auto",
) -> DawProjectMixerMap:
    """Adapt a DAWproject ``project.xml`` element tree into a DAW-agnostic :class:`MixerSession`."""
    pref = normalize_dawproject_trim_plugin(preferred_trim_plugin)
    reader = read_member or (lambda _p: None)
    raw_entries = _collect_raw_channels(root)
    master_cid = _identify_master_channel_id(raw_entries)
    explicit_sr = _detect_optional_template_sample_rate(root)
    sample_rate = explicit_sr or 48000

    tracks: list[MixerTrack] = []
    donors: list[Vst3TrimDonor] = []
    ch_id_by_node: dict[str, str] = {}
    node_by_ch_id: dict[str, str] = {}
    used_names: set[str] = set()

    for idx, (trk_el, ch_el, parent_name, cid) in enumerate(raw_entries):
        built = _build_mixer_track_from_xml(
            idx, trk_el, ch_el, parent_name, cid, master_cid, used_names, reader,
            apply_trim_gain=apply_trim_gain,
        )
        if built is None:
            continue
        track, donor = built
        if donor is not None:
            donors.append(donor)
        tracks.append(track)
        ch_id_by_node[track.name] = cid
        node_by_ch_id[cid] = track.name

    donor_by_fmt: dict[str, Any] | None = None
    if apply_trim_gain:
        donor_by_fmt = {}
        for fmt in ("Mono", "Stereo"):
            chosen = resolve_vst3_trim_donor(
                donors, fmt, require_calibrated=True, preferred_plugin_id=pref,
            )
            if chosen is not None:
                donor_by_fmt[fmt] = chosen.trim_info
    trim_policy = (
        TrimPolicyConfig(
            preferred_plugin_id=pref,
            preferred_plugin_label=DAWPROJECT_TRIM_PLUGIN_LABELS.get(pref, pref),
            slot_label="Slot 1",
            next_slot_label="Slot 2",
            pre_slot_a=False,
            donor_by_format=donor_by_fmt or {},
            auto_choice_label=DAWPROJECT_TRIM_PLUGIN_LABELS["auto"],
        )
        if apply_trim_gain
        else None
    )

    mixer = MixerSession(
        sample_rate=sample_rate,
        tracks=tuple(tracks),
        donor_trim_by_format=donor_by_fmt or None,
        trim_policy=trim_policy,
    )
    return DawProjectMixerMap(
        mixer=mixer,
        channel_id_by_node=ch_id_by_node,
        node_by_channel_id=node_by_ch_id,
        master_channel_id=master_cid,
        donors=tuple(donors),
        sample_rate=sample_rate,
        has_explicit_sample_rate=explicit_sr is not None,
    )


def _format_output_chain(
    start_cid: str | None,
    ch_meta: Mapping[str, tuple[str, str | None]],
    master_cid: str | None,
) -> str:
    if not start_cid:
        return ""
    parts: list[str] = []
    seen: set[str] = set()
    cur: str | None = start_cid
    while cur and cur not in seen:
        seen.add(cur)
        name, nxt = ch_meta.get(cur, (cur, None))
        parts.append(name)
        if cur == master_cid:
            break
        cur = nxt or master_cid
    return " \u2192 ".join(parts)


@dataclass(frozen=True, slots=True)
class _TopologyWalkContext:
    raw_entries: list[tuple[Any | None, Any, str, str]]
    ch_meta: dict[str, tuple[str, str | None]]
    master_cid: str | None
    is_cubase: bool
    by_id: dict[str, DawProjectFolderMeta]
    by_name: dict[str, DawProjectFolderMeta]


def _walk_topology_folders(
    elem: Any,
    ancestor_cid: str | None,
    ctx: _TopologyWalkContext,
    *,
    is_top_level: bool,
) -> None:
    for trk in elem.findall("Track"):
        if not _is_folder_elem(trk):
            continue
        fid = str(trk.get("id") or "")
        fname = str(trk.get("name") or "(unnamed)")
        ch_el = trk.find("Channel")
        if is_cubase_synthetic_io_folder(
            fname,
            parent_id=None if is_top_level else "parent",
            has_channel=ch_el is not None,
            has_children=bool(trk.findall("Track")),
            is_cubase_app=ctx.is_cubase,
        ):
            continue
        own_cid = (ch_el.get("id") or "").strip() if ch_el is not None else None
        if ch_el is not None and not own_cid:
            for t_el, c_el, _, syn_cid in ctx.raw_entries:
                if t_el is trk and c_el is ch_el:
                    own_cid = syn_cid
                    break
        resolved_cid = own_cid or ancestor_cid or ctx.master_cid
        bus_name = ctx.ch_meta[own_cid][0] if (own_cid and own_cid in ctx.ch_meta) else None
        resolved_name = ctx.ch_meta[resolved_cid][0] if (resolved_cid and resolved_cid in ctx.ch_meta) else bus_name
        chain_start = ctx.ch_meta[own_cid][1] if (own_cid and own_cid in ctx.ch_meta) else resolved_cid
        if own_cid and chain_start is None:
            chain_start = ctx.master_cid
        meta = DawProjectFolderMeta(
            folder_id=fid,
            folder_name=fname,
            folder_type="routing" if ch_el is not None else "basic",
            bus_channel_id=own_cid,
            bus_channel_name=bus_name,
            resolved_routing_channel_id=resolved_cid,
            output_chain=_format_output_chain(chain_start, ctx.ch_meta, ctx.master_cid),
            resolved_routing_channel_name=resolved_name,
        )
        if fid:
            ctx.by_id[fid] = meta
        ctx.by_name.setdefault(fname.lower(), meta)
        _walk_topology_folders(trk, own_cid or ancestor_cid, ctx, is_top_level=False)


def _inspect_topology_from_root(
    root: Any,
    mmap: DawProjectMixerMap,
    template_path: str | Path,
    *,
    preferred_trim_plugin: str = "auto",
) -> DawProjectTopologySummary:
    raw_entries = _collect_raw_channels(root)
    ch_meta: dict[str, tuple[str, str | None]] = {}
    for trk_el, ch_el, _, cid in raw_entries:
        cname = str(
            (trk_el.get("name") if trk_el is not None else None) or ch_el.get("name") or cid
        )
        dest = (ch_el.get("destination") or "").strip() or None
        ch_meta[cid] = (cname, dest)

    by_id: dict[str, DawProjectFolderMeta] = {}
    by_name: dict[str, DawProjectFolderMeta] = {}
    structure = root.find("Structure")
    if structure is not None:
        walk_ctx = _TopologyWalkContext(
            raw_entries=raw_entries,
            ch_meta=ch_meta,
            master_cid=mmap.master_channel_id,
            is_cubase=is_cubase_template_app(root),
            by_id=by_id,
            by_name=by_name,
        )
        _walk_topology_folders(structure, None, walk_ctx, is_top_level=True)
    pref = normalize_dawproject_trim_plugin(preferred_trim_plugin)
    best_donor = (
        resolve_vst3_trim_donor(mmap.donors, "Stereo", require_calibrated=False, preferred_plugin_id=pref)
        or resolve_vst3_trim_donor(mmap.donors, "Mono", require_calibrated=False, preferred_plugin_id=pref)
    )
    cal_bounds = calibrated_vst3_donor_bounds(mmap.donors, preferred_plugin_id=pref)
    cal_donor = (
        resolve_vst3_trim_donor(mmap.donors, "Stereo", require_calibrated=True, preferred_plugin_id=pref)
        or resolve_vst3_trim_donor(mmap.donors, "Mono", require_calibrated=True, preferred_plugin_id=pref)
    )
    return DawProjectTopologySummary(
        template_path=str(template_path),
        by_id=by_id,
        by_name=by_name,
        donor_plugin_name=best_donor.plugin_name if best_donor else None,
        has_calibrated_donor=cal_donor is not None,
        donor_min_db=cal_donor.trim_info.min_db if cal_donor is not None else None,
        donor_max_db=cal_donor.trim_info.max_db if cal_donor is not None else None,
        calibrated_bounds_by_format=cal_bounds,
    )


@dataclass(frozen=True, slots=True)
class _AuditCheckOptions:
    pref: str
    gain_mode: str
    insert_track_trim: bool
    apply_trim_gain: bool
    tpl_sr: int | None
    track_sample_rates: tuple[int, ...]
    track_channel_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _DawProjectAuditSnapshot:
    tpl_sr: int | None
    folder_count: int
    has_master_channel: bool
    external_ref_count: int
    is_cubase_app: bool
    donor_plugin_name: str | None
    has_calibrated_donor: bool


def _collect_audit_warnings(
    snap: _DawProjectAuditSnapshot,
    opts: _AuditCheckOptions,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if not snap.has_master_channel:
        warnings.append(
            "Template has no main Master output channel; tracks outside routing folders may remain unrouted."
        )
    if opts.tpl_sr is not None and opts.track_sample_rates:
        mismatched = sorted({sr for sr in opts.track_sample_rates if sr > 0 and sr != opts.tpl_sr})
        if mismatched:
            rates_txt = ", ".join(f"{r} Hz" for r in mismatched)
            warnings.append(
                f"Sample-rate mismatch: template audio is {opts.tpl_sr} Hz while assigned tracks use {rates_txt}."
            )
    if snap.external_ref_count > 0:
        warnings.append(
            f"Template references {snap.external_ref_count} external file(s); relative paths will be rebased on export."
        )
    if opts.gain_mode in CLIP_GAIN_DAWPROJECT_MODES and snap.is_cubase_app:
        warnings.append(
            "Cubase/Nuendo template with Clip Gain mode: Cubase ignores DAWproject clip-gain lanes on import "
            "(use Slot 1 VST3 Trim (cross-DAW) for cross-DAW gain staging)."
        )
    trim_mode_active = opts.gain_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    if opts.insert_track_trim or (opts.apply_trim_gain and trim_mode_active):
        if opts.pref == "auto" and opts.insert_track_trim and snap.donor_plugin_name is None:
            warnings.append(
                "No VST3 Trim donor in template (VST2 excluded) \u2014 select TrackControl/Protility to synthesize or add a template donor."
            )
        elif opts.apply_trim_gain and trim_mode_active and not snap.has_calibrated_donor:
            warnings.append(
                "Template has no calibrated VST3 Trim donor; leaf tracks will stay at unity (0.0 dB) to protect balance."
            )
    multi_n = sum(1 for ch in opts.track_channel_counts if ch > 2)
    if multi_n > 0:
        warnings.append(
            f"{multi_n} assigned track(s) exceed 2 channels (>2ch); exact audioChannels will be embedded "
            "while signal-flow summing approximates as Stereo."
        )
    return tuple(warnings)


def _load_dawproject_audit_snapshot(
    path: Path,
    pref: str,
) -> tuple[_DawProjectAuditSnapshot | None, str | None]:
    from .template_audit_cache import (
        file_stat_signature,
        get_cached_template_snapshot,
        store_cached_template_snapshot,
    )

    sig = file_stat_signature(path)
    cache_key = (sig, pref) if sig is not None else None
    if cache_key is not None:
        cached = get_cached_template_snapshot("dawproject", cache_key)
        if isinstance(cached, _DawProjectAuditSnapshot):
            return cached, None
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names_lc = {m.replace("\\", "/").lower(): m for m in zf.namelist()}
            try:
                proj_bytes = read_dawproject_project_xml(zf)
            except KeyError:
                return None, "Template ZIP missing project.xml."
            root = ET.fromstring(proj_bytes)

            def _read_member(rel: str) -> bytes | None:
                actual = names_lc.get(rel.replace("\\", "/").lower())
                return zf.read(actual) if actual else None

            mmap = dawproject_xml_to_mixer_session(
                root, _read_member, apply_trim_gain=True, preferred_trim_plugin=pref,
            )
            topo = _inspect_topology_from_root(root, mmap, path, preferred_trim_plugin=pref)
            if cache_key is not None:
                _warm_dawproject_topology_snapshot(root, path, _read_member, pref, cache_key)
    except (OSError, zipfile.BadZipFile, ET.ParseError, zlib.error, RuntimeError, NotImplementedError, ValueError) as exc:
        return None, f"Invalid DAWproject template: {exc}"

    ext_count = sum(1 for item in root.iterfind(".//*[@path]") if item.get("external") in ("true", "1"))
    snap = _DawProjectAuditSnapshot(
        tpl_sr=_detect_optional_template_sample_rate(root),
        folder_count=len(topo.by_id),
        has_master_channel=mmap.master_channel_id is not None,
        external_ref_count=ext_count,
        is_cubase_app=is_cubase_template_app(root),
        donor_plugin_name=topo.donor_plugin_name,
        has_calibrated_donor=topo.has_calibrated_donor,
    )
    if cache_key is not None:
        store_cached_template_snapshot("dawproject", cache_key, snap)
    return snap, None


def _warm_dawproject_topology_snapshot(
    root: ET.Element,
    path: Path,
    read_member: Callable[[str], bytes | None],
    pref: str,
    cache_key: tuple[tuple[str, int, int], str],
) -> None:
    """Populate the shared topology snapshot cache from an already-parsed DAWproject XML root."""
    from .template_audit_cache import warm_topology_snapshot_from_parsed

    warm_topology_snapshot_from_parsed(
        "dawproject", "dawproject_topo", cache_key, root, path, read_member=read_member, trim_plugin=pref,
    )


def _audit_blank_dawproject(
    *,
    pref: str,
    mode: str,
    insert_track_trim: bool,
    apply_trim_gain: bool,
    track_channel_counts: tuple[int, ...],
) -> DawprojectTemplateAudit:
    del mode, insert_track_trim, apply_trim_gain
    warnings: list[str] = []
    chosen = resolve_vst3_trim_donor((), "Stereo", require_calibrated=True, preferred_plugin_id=pref)
    has_cal = chosen is not None
    donor_name = chosen.plugin_name if chosen is not None else None
    multi_n = sum(1 for ch in track_channel_counts if ch > 2)
    if multi_n > 0:
        warnings.append(
            f"{multi_n} assigned track(s) exceed 2 channels (>2ch); exact audioChannels will be embedded "
            "while signal-flow summing approximates as Stereo."
        )
    return DawprojectTemplateAudit(
        template_path="",
        is_valid=True,
        sample_rate=None,
        folder_count=0,
        has_master_channel=True,
        external_ref_count=0,
        donor_plugin_name=donor_name,
        has_calibrated_donor=has_cal,
        warnings=tuple(warnings),
        is_blank_project=True,
    )


def audit_dawproject_template(
    template_path: str | Path,
    *,
    trim_plugin: str = "auto",
    gain_mode: str = GAIN_MODE_TRIM_AND_FADER,
    insert_track_trim: bool = True,
    apply_trim_gain: bool = True,
    track_sample_rates: tuple[int, ...] = (),
    track_channel_counts: tuple[int, ...] = (),
    is_blank_project: bool = False,
) -> DawprojectTemplateAudit:
    """Inspect a ``.dawproject`` template (or blank project) offline and return structured readiness results."""
    pref = normalize_dawproject_trim_plugin(trim_plugin)
    if gain_mode in VALID_DAWPROJECT_GAIN_MODES:
        mode = gain_mode
    else:
        method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_TRIM)
        mode = GAIN_MODE_CLIP_AND_FADER if method == TRACK_GAIN_METHOD_CLIP else GAIN_MODE_TRIM_AND_FADER
    eff_insert_trim = bool(insert_track_trim) and mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    if is_blank_project:
        return _audit_blank_dawproject(
            pref=pref,
            mode=mode,
            insert_track_trim=eff_insert_trim,
            apply_trim_gain=apply_trim_gain,
            track_channel_counts=track_channel_counts,
        )
    path_str = str(template_path or "").strip()
    if not path_str:
        return DawprojectTemplateAudit("", is_valid=False, errors=("No DAWproject template file configured.",))
    path = Path(path_str)
    if not path.is_file():
        return DawprojectTemplateAudit(path_str, is_valid=False, errors=(f"Template not found: {path_str}",))
    snap, err = _load_dawproject_audit_snapshot(path, pref)
    if snap is None:
        return DawprojectTemplateAudit(path_str, is_valid=False, errors=(err or "Invalid DAWproject template.",))

    warnings = _collect_audit_warnings(
        snap,
        _AuditCheckOptions(
            pref=pref,
            gain_mode=mode,
            insert_track_trim=eff_insert_trim,
            apply_trim_gain=apply_trim_gain,
            tpl_sr=snap.tpl_sr,
            track_sample_rates=track_sample_rates,
            track_channel_counts=track_channel_counts,
        ),
    )
    return DawprojectTemplateAudit(
        template_path=path_str,
        is_valid=True,
        sample_rate=snap.tpl_sr,
        folder_count=snap.folder_count,
        has_master_channel=snap.has_master_channel,
        external_ref_count=snap.external_ref_count,
        donor_plugin_name=snap.donor_plugin_name,
        has_calibrated_donor=snap.has_calibrated_donor,
        warnings=warnings,
    )


def inspect_dawproject_template_topology(
    template_path: str | Path,
    *,
    trim_plugin: str = "auto",
) -> DawProjectTopologySummary:
    """Parse a ``.dawproject`` template ZIP offline and return per-folder routing metadata."""
    pref = normalize_dawproject_trim_plugin(trim_plugin)
    path = Path(template_path)
    with zipfile.ZipFile(path, "r") as zf:
        root = ET.fromstring(read_dawproject_project_xml(zf))
        names_lc = {m.replace("\\", "/").lower(): m for m in zf.namelist()}

        def _read_member(rel: str) -> bytes | None:
            actual = names_lc.get(rel.replace("\\", "/").lower())
            return zf.read(actual) if actual else None

        mmap = dawproject_xml_to_mixer_session(
            root, _read_member, apply_trim_gain=True, preferred_trim_plugin=pref,
        )
    return _inspect_topology_from_root(root, mmap, path, preferred_trim_plugin=pref)


def _expand_param_bounds(vol_el: Any, val: float, *, fmt: str) -> None:
    for attr, cmp_gt in (("min", False), ("max", True)):
        raw = vol_el.get(attr)
        if raw is None:
            continue
        try:
            cur = float(raw)
        except ValueError:
            continue
        if (cmp_gt and val > cur) or (not cmp_gt and val < cur):
            vol_el.set(attr, fmt.format(val))


def patch_dawproject_channel_volumes_xml(
    root: Any,
    channel_volumes_db: Mapping[str, float],
    *,
    make_element: Callable[..., Any],
    next_xml_id: Callable[[], str],
) -> dict[str, float]:
    """Patch ``<Volume>`` on matching ``<Channel id="...">`` nodes in *root*."""
    if not channel_volumes_db:
        return {}
    by_cid: dict[str, Any] = {}
    for ch in root.iter("Channel"):
        cid = (ch.get("id") or "").strip()
        if cid:
            by_cid[cid] = ch
    patched: dict[str, float] = {}
    for cid, db_val in channel_volumes_db.items():
        if not math.isfinite(float(db_val)):
            continue
        ch_el = by_cid.get(cid)
        if ch_el is None:
            log.warning("Skipping DAWproject volume patch for unaddressed/synthetic channel %r", cid)
            continue
        vol_el = ch_el.find("Volume")
        if vol_el is None:
            vol_el = make_element("Volume", {"id": next_xml_id(), "unit": "linear", "min": "0.0", "max": "2.0"})
            ch_el.append(vol_el)
        unit = (vol_el.get("unit") or "linear").strip().lower()
        if unit == "decibel":
            val_db = round(float(db_val), 2)
            vol_el.set("value", f"{val_db:.2f}")
            _expand_param_bounds(vol_el, val_db, fmt="{:.2f}")
        else:
            lin = 0.0 if float(db_val) <= -144.0 else math.pow(10.0, float(db_val) / 20.0)
            vol_el.set("value", f"{lin:.6f}")
            _expand_param_bounds(vol_el, lin, fmt="{:.6f}")
        patched[cid] = round(float(db_val), 1)
    return patched


def _collect_submix_dependents(
    root: Any,
    subtree_ids: set[str],
    parent_map: dict[Any, Any],
) -> list[Any]:
    dep_nodes: list[Any] = []
    seen: set[Any] = set()
    for el in root.iter():
        if el.get("track") in subtree_ids and el not in seen:
            dep_nodes.append(el)
            seen.add(el)
        if _local_tag(getattr(el, "tag", "")) == "Target" and el.get("parameter") in subtree_ids:
            owner = parent_map.get(el)
            if owner is not None and owner not in seen:
                dep_nodes.append(owner)
                seen.add(owner)
    return dep_nodes


def _send_is_enabled(send_el: Any) -> bool:
    en_el = send_el.find("Enable")
    return _xml_bool(en_el.get("value"), True) if en_el is not None else True


def _collect_xml_ids(elem: Any) -> set[str]:
    return {eid for el in elem.iter() if (eid := (el.get("id") or "").strip())}


def _is_vca_track_elem(elem: Any) -> bool:
    if _is_folder_elem(elem):
        return False
    ch = elem.find("Channel")
    return ch is not None and (ch.get("role") or "").strip().lower() == "vca"


def _has_external_submix_refs(
    root: Any,
    ch_el: Any,
    dep_nodes: list[Any],
    all_removed_ids: set[str],
) -> bool:
    if not all_removed_ids:
        return False
    excluded = set(ch_el.iter())
    for dep in dep_nodes:
        excluded.update(dep.iter())
    for el in root.iter():
        if el in excluded:
            continue
        tag = _local_tag(getattr(el, "tag", ""))
        is_vca_ch = tag == "Channel" and (el.get("role") or "").strip().lower() == "vca"
        is_disabled_send = tag == "Send" and not _send_is_enabled(el)
        for attr in ("destination", "reference", "track", "parameter"):
            if attr == "destination" and (is_vca_ch or is_disabled_send):
                continue
            if el.get(attr) in all_removed_ids:
                return True
    return False


def _strip_dangling_disabled_sends(
    root: Any,
    dead_ids: set[str],
    parent_map: dict[Any, Any],
) -> None:
    """Remove disabled ``<Send>`` elements referencing deleted IDs (plus any dependent automation)."""
    if not dead_ids:
        return
    to_remove = [
        el for el in root.iter()
        if _local_tag(getattr(el, "tag", "")) == "Send"
        and not _send_is_enabled(el)
        and (el.get("destination") or "").strip() in dead_ids
    ]
    for snd in to_remove:
        parent = parent_map.get(snd)
        if parent is None:
            continue
        snd_ids = _collect_xml_ids(snd)
        deps = _collect_submix_dependents(root, snd_ids, parent_map)
        try:
            parent.remove(snd)
        except ValueError:
            continue
        _remove_xml_nodes_and_empty_scenes(deps, parent_map)


def _collect_outgoing_destinations(elem: Any) -> set[str]:
    dests: set[str] = set()
    for ch in elem.iter("Channel"):
        if (ch.get("role") or "").strip().lower() == "vca":
            continue
        dest = (ch.get("destination") or "").strip()
        if dest:
            dests.add(dest)
    for snd in elem.iter("Send"):
        if _send_is_enabled(snd):
            sdest = (snd.get("destination") or "").strip()
            if sdest:
                dests.add(sdest)
    return dests


def _remove_xml_nodes_and_empty_scenes(nodes: list[Any], parent_map: dict[Any, Any]) -> None:
    scenes_to_check: list[Any] = []
    for node in nodes:
        parent = parent_map.get(node)
        if parent is None:
            continue
        try:
            parent.remove(node)
        except ValueError:
            continue
        if _local_tag(getattr(parent, "tag", "")) == "Scene":
            scenes_to_check.append(parent)
    for scene in scenes_to_check:
        if len(scene) == 0:
            sp = parent_map.get(scene)
            if sp is not None:
                try:
                    sp.remove(scene)
                except ValueError:
                    pass


def _iter_submix_candidates(structure: Any) -> list[tuple[Any, Any]]:
    """Return ``(removable_elem, channel_elem)`` for standalone and track-wrapped submixes."""
    out: list[tuple[Any, Any]] = [
        (ch_el, ch_el)
        for ch_el in list(structure.findall("Channel"))
        if (ch_el.get("role") or "").strip().lower() == "submix"
    ]
    for trk_el in list(structure.iter("Track")):
        if _is_folder_elem(trk_el) or trk_el.findall("Track"):
            continue
        ch_el = trk_el.find("Channel")
        if ch_el is not None and (ch_el.get("role") or "").strip().lower() == "submix":
            out.append((trk_el, ch_el))
    return out


def prune_orphaned_submix_channels_xml(
    root: Any,
    previously_fed_destinations: set[str],
) -> list[str]:
    """Remove standalone and track-wrapped ``role='submix'`` buses orphaned by empty folder cleanup.

    Protects effect returns, master channels, channels referenced externally via
    ``@destination`` / ``@reference`` / ``@track`` / ``@parameter``, and channels never fed
    by a removed folder/submix. Cleans dependent timeline automation nodes and emptied ``<Scene>``s.
    """
    structure = root.find("Structure")
    if structure is None or not previously_fed_destinations:
        return []
    removed_names: list[str] = []
    candidate_ids = set(previously_fed_destinations)
    changed = True
    while changed:
        changed = False
        parent_map = {child: parent for parent in root.iter() for child in parent}
        for elem, ch_el in _iter_submix_candidates(structure):
            parent = parent_map.get(elem)
            cid = (ch_el.get("id") or "").strip()
            if parent is None or not cid or cid not in candidate_ids:
                continue
            subtree_ids = _collect_xml_ids(elem)
            dep_nodes = _collect_submix_dependents(root, subtree_ids, parent_map)
            all_removed_ids = set(subtree_ids)
            for dep in dep_nodes:
                all_removed_ids.update(_collect_xml_ids(dep))
            if _has_external_submix_refs(root, elem, dep_nodes, all_removed_ids):
                continue
            candidate_ids.update(_collect_outgoing_destinations(elem))
            name = (elem.get("name") if elem is not ch_el else None) or ch_el.get("name") or cid
            parent.remove(elem)
            _remove_xml_nodes_and_empty_scenes(dep_nodes, parent_map)
            _strip_dangling_disabled_sends(root, all_removed_ids, parent_map)
            removed_names.append(str(name))
            changed = True
    return removed_names


@dataclass(frozen=True, slots=True)
class _DawprojectFxPruneCtx:
    is_cubase_app: bool
    has_top_effects: bool
    effect_dest_cids: frozenset[str]


def _build_fx_prune_ctx(root: Any, structure: Any) -> _DawprojectFxPruneCtx:
    has_top_fx = any((ch.get("role") or "").strip().lower() == "effect" for ch in structure.findall("Channel"))
    fx_dests = frozenset(
        dest for ch in structure.iter("Channel")
        if (ch.get("role") or "").strip().lower() == "effect" and (dest := (ch.get("destination") or "").strip())
    )
    return _DawprojectFxPruneCtx(is_cubase_template_app(root), has_top_fx, fx_dests)


def _is_protected_fx_folder(elem: Any, fx_ctx: _DawprojectFxPruneCtx) -> bool:
    for ch in elem.iter("Channel"):
        if (ch.get("role") or "").strip().lower() == "effect":
            return True
    own_ch = elem.find("Channel")
    own_cid = (own_ch.get("id") or "").strip() if own_ch is not None else ""
    if own_cid and own_cid in fx_ctx.effect_dest_cids:
        return True
    return (
        fx_ctx.is_cubase_app
        and fx_ctx.has_top_effects
        and not elem.findall("Track")
        and is_dawproject_fx_folder_name(str(elem.get("name") or ""))
    )


def _is_prunable_vca_only_folder_xml(
    elem: Any,
    child_tracks: list[Any],
    other_folder_names: set[str],
    *,
    surviving_ids: set[str],
    protected_organizers: set[Any],
) -> bool:
    if not child_tracks:
        return True
    if elem in protected_organizers:
        return False
    if elem.find("Channel") is None:
        if len(child_tracks) > 1:
            return False
        subtree_ids = _collect_xml_ids(elem)
        for vca in child_tracks:
            ch = vca.find("Channel")
            dest = (ch.get("destination") or "").strip() if ch is not None else ""
            if dest and dest in surviving_ids and dest not in subtree_ids:
                return False
    folder_low = (elem.get("name") or "").strip().lower()
    for vca in child_tracks:
        vlow = (vca.get("name") or "").strip().lower()
        for other in other_folder_names:
            if other and other != folder_low and vlow in (f"{other}-vca", f"{other} vca", f"{other}_vca"):
                return False
    return True


def _prune_empty_folders_xml(
    root: Any,
    fx_ctx: _DawprojectFxPruneCtx,
    protected_organizers: set[Any],
    populated_folder_ids: frozenset[str],
) -> tuple[list[str], set[str]]:
    structure = root.find("Structure")
    if structure is None:
        return [], set()
    removed_names: list[str] = []
    removed_dests: set[str] = set()
    changed = True
    while changed:
        changed = False
        parent_map = {child: parent for parent in root.iter() for child in parent}
        all_folders = [el for el in structure.iter("Track") if el in parent_map and _is_folder_elem(el)]
        surviving_ids = _collect_xml_ids(structure)
        for elem in reversed(all_folders):
            parent = parent_map.get(elem)
            if parent is None:
                continue
            if (elem.get("id") or "").strip() in populated_folder_ids or _is_protected_fx_folder(elem, fx_ctx):
                continue
            child_tracks = elem.findall("Track")
            if any(not _is_vca_track_elem(c) for c in child_tracks):
                continue
            other_names = {(f.get("name") or "").strip().lower() for f in all_folders if f is not elem and f in parent_map}
            if not _is_prunable_vca_only_folder_xml(
                elem, child_tracks, other_names, surviving_ids=surviving_ids, protected_organizers=protected_organizers,
            ):
                continue
            subtree_ids = _collect_xml_ids(elem)
            dep_nodes = _collect_submix_dependents(root, subtree_ids, parent_map)
            all_removed = set(subtree_ids)
            for dep in dep_nodes:
                all_removed.update(_collect_xml_ids(dep))
            if _has_external_submix_refs(root, elem, dep_nodes, all_removed):
                continue
            removed_dests.update(_collect_outgoing_destinations(elem))
            parent.remove(elem)
            del parent_map[elem]
            _remove_xml_nodes_and_empty_scenes(dep_nodes, parent_map)
            _strip_dangling_disabled_sends(root, all_removed, parent_map)
            surviving_ids -= subtree_ids
            removed_names.append(str(elem.get("name") or elem.get("id") or "(unnamed)"))
            changed = True
    return removed_names, removed_dests


def _prune_orphaned_vcas_xml(root: Any, removed_channel_ids: set[str]) -> list[str]:
    structure = root.find("Structure")
    if structure is None or not removed_channel_ids:
        return []
    dead_ids = set(removed_channel_ids)
    removed_names: list[str] = []
    changed = True
    while changed:
        changed = False
        parent_map = {child: parent for parent in root.iter() for child in parent}
        candidates: list[tuple[Any, Any]] = [
            (trk, trk.find("Channel"))
            for trk in list(structure.iter("Track"))
            if trk in parent_map and _is_vca_track_elem(trk)
        ] + [
            (ch, ch)
            for ch in list(structure.findall("Channel"))
            if ch in parent_map and (ch.get("role") or "").strip().lower() == "vca"
        ]
        for elem, ch in candidates:
            parent = parent_map.get(elem)
            if parent is None or ch is None:
                continue
            dest = (ch.get("destination") or "").strip()
            if not dest or dest not in dead_ids:
                continue
            subtree_ids = _collect_xml_ids(elem)
            dep_nodes = _collect_submix_dependents(root, subtree_ids, parent_map)
            all_removed = set(subtree_ids)
            for dep in dep_nodes:
                all_removed.update(_collect_xml_ids(dep))
            if _has_external_submix_refs(root, elem, dep_nodes, all_removed):
                ch.attrib.pop("destination", None)
                continue
            parent.remove(elem)
            del parent_map[elem]
            _remove_xml_nodes_and_empty_scenes(dep_nodes, parent_map)
            dead_ids.update(all_removed)
            removed_names.append(str(elem.get("name") or elem.get("id") or "(unnamed)"))
            changed = True
    for ch in structure.iter("Channel"):
        if (ch.get("role") or "").strip().lower() == "vca" and (ch.get("destination") or "").strip() in dead_ids:
            ch.attrib.pop("destination", None)
    return removed_names


def prune_dawproject_orphans_xml(
    root: Any,
    *,
    remove_unused_buses: bool = True,
    populated_folder_ids: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Iteratively prune empty folders, orphaned submix buses, and dead VCA tracks to a fixed point.

    When *remove_unused_buses* is ``False``, no folders, buses, or VCAs are pruned.
    Preserves template FX folders (including Cubase-flattened FX folders) and FX return buses.
    Works identically on both ``xml.etree.ElementTree`` and ``lxml.etree`` element trees.
    """
    structure = root.find("Structure")
    if structure is None or not remove_unused_buses:
        return [], [], []
    fx_ctx = _build_fx_prune_ctx(root, structure)
    pop_fids = frozenset(populated_folder_ids or ())
    removed_folders: list[str] = []
    removed_buses: list[str] = []
    removed_vcas: list[str] = []
    protected_organizers: set[Any] = set()
    all_removed_ids: set[str] = set()
    all_removed_dests: set[str] = set()
    first_pass = True
    changed = True
    while changed:
        changed = False
        ids_before = _collect_xml_ids(root)
        rf, r_dests = _prune_empty_folders_xml(root, fx_ctx, protected_organizers, pop_fids)
        if first_pass:
            protected_organizers = {
                el for el in structure.iter("Track")
                if _is_folder_elem(el) and el.findall("Track") and all(_is_vca_track_elem(c) for c in el.findall("Track"))
            }
            first_pass = False
        if rf:
            removed_folders.extend(rf)
            all_removed_dests.update(r_dests)
            changed = True
        if all_removed_dests:
            rb = prune_orphaned_submix_channels_xml(root, all_removed_dests)
            if rb:
                removed_buses.extend(rb)
                changed = True
        ids_after = _collect_xml_ids(root)
        all_removed_ids |= (ids_before - ids_after)
        rv = _prune_orphaned_vcas_xml(root, all_removed_ids)
        if rv:
            removed_vcas.extend(rv)
            all_removed_ids |= (ids_after - _collect_xml_ids(root))
            changed = True
    return removed_folders, removed_buses, removed_vcas


def _load_preview_leaf(
    track_name: str,
    leaf_entries: Mapping[str, tuple[TrackContext, TrackStagingPlan]],
    excluded: dict[str, str],
) -> LeafAudioInput | None:
    pair = leaf_entries.get(track_name.lower())
    if pair is None:
        return None
    track, plan = pair
    same_src = track.audio_data is not None and (
        os.path.normcase(os.path.realpath(plan.filepath))
        == os.path.normcase(os.path.realpath(track.filepath))
    )
    if same_src and track.audio_data is not None:
        arr = np.asarray(track.audio_data, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            excluded[track.filename] = "Non-finite samples (NaN/Inf)"
            return None
        return LeafAudioInput(arr, track.samplerate, plan.clip_gain_db, plan.fader_db, plan.baked_gain_db, plan.trim_gain_db)
    try:
        samples, sr = sf.read(plan.filepath, dtype="float64", always_2d=False)
        arr = np.asarray(samples, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            excluded[track.filename] = "Non-finite samples (NaN/Inf)"
            return None
        return LeafAudioInput(arr, int(sr), plan.clip_gain_db, plan.fader_db, plan.baked_gain_db, plan.trim_gain_db)
    except Exception as exc:
        excluded[track.filename] = str(exc)
        return None


@dataclass(frozen=True, slots=True)
class _PreviewLeafOptions:
    gain_mode: str
    apply_trim_gain: bool
    fader_ceiling_db: float
    leaf_trim_min_db: float | None
    leaf_trim_max_db: float | None
    leaf_trim_bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)


def _inject_virtual_preview_leaves(
    mmap: DawProjectMixerMap,
    topo: DawProjectTopologySummary,
    session: SessionContext,
    assignments: Mapping[str, str],
    folders: list[dict[str, Any]],
    opts: _PreviewLeafOptions,
    excluded: dict[str, str],
) -> tuple[MixerSession, dict[str, tuple[TrackContext, TrackStagingPlan]], dict[str, tuple[float, float, float, float]]]:
    if session.config.get("_use_processed") is True and session.prepare_state != "ready":
        raise ValueError("Prepared audio is out of date. Run Prepare again.")
    out_map = {t.filename: t for t in session.output_tracks}
    folder_lookup = {str(f.get("id", "")): f for f in folders}
    used_lc = {t.name.lower() for t in mmap.mixer.tracks}
    extra_tracks: list[MixerTrack] = []
    leaf_entries: dict[str, tuple[TrackContext, TrackStagingPlan]] = {}
    leaf_gains: dict[str, tuple[float, float, float, float]] = {}

    for entry in session.transfer_manifest:
        fid = assignments.get(entry.entry_id)
        track = out_map.get(entry.output_filename) if fid else None
        if not fid or track is None:
            continue
        fdict = folder_lookup.get(str(fid), {})
        fmeta = topo.lookup(str(fid), str(fdict.get("name", "")))
        dest_cid = fmeta.resolved_routing_channel_id if fmeta else mmap.master_channel_id
        fmt = "Stereo" if track.channels >= 2 else "Mono"
        fmt_bounds = opts.leaf_trim_bounds.get(fmt)
        eff_apply = (fmt_bounds is not None) if opts.leaf_trim_bounds else opts.apply_trim_gain
        lt_min = fmt_bounds[0] if fmt_bounds is not None else opts.leaf_trim_min_db
        lt_max = fmt_bounds[1] if fmt_bounds is not None else opts.leaf_trim_max_db
        try:
            plan = resolve_dawproject_track_staging(
                session, track, gain_mode=opts.gain_mode, apply_trim_gain=eff_apply,
                fader_ceiling_db=opts.fader_ceiling_db,
                leaf_trim_min_db=lt_min,
                leaf_trim_max_db=lt_max,
            )
        except (ValueError, OSError) as exc:
            excluded[track.filename] = str(exc)
            continue
        vname = _unique_node_name(strip_known_audio_ext(entry.daw_track_name), used_lc, "Track")
        extra_tracks.append(
            MixerTrack(
                name=vname,
                track_type="Audio",
                format=fmt,
                index=len(mmap.mixer.tracks) + len(extra_tracks),
                input_bus=None,
                input_is_bus=False,
                output_bus=dest_cid,
                parent_folder=fmeta.folder_name if fmeta else "",
                volume_db=plan.fader_db,
            )
        )
        leaf_entries[vname.lower()] = (track, plan)
        leaf_gains[vname] = (plan.clip_gain_db, plan.fader_db, plan.baked_gain_db, plan.trim_gain_db)

    eff_sr = mmap.mixer.sample_rate
    if not mmap.has_explicit_sample_rate:
        first_sr = next(
            (int(tc.samplerate) for tc, _pl in leaf_entries.values() if tc.samplerate and tc.samplerate > 0),
            0,
        )
        if first_sr > 0:
            eff_sr = first_sr
    combined = MixerSession(
        sample_rate=eff_sr,
        tracks=mmap.mixer.tracks + tuple(extra_tracks),
        donor_trim_by_format=mmap.mixer.donor_trim_by_format,
        trim_policy=mmap.mixer.trim_policy,
    )
    return combined, leaf_entries, leaf_gains


def calibrated_vst3_donor_bounds(
    donors: tuple[Vst3TrimDonor, ...],
    *,
    preferred_plugin_id: str = "auto",
    allow_synthesize: bool = True,
) -> dict[str, tuple[float, float]]:
    """Return per-format (``Mono``/``Stereo``) calibrated VST3 trim gain bounds."""
    bounds: dict[str, tuple[float, float]] = {}
    for fmt in ("Mono", "Stereo"):
        cd = resolve_vst3_trim_donor(
            donors,
            fmt,
            require_calibrated=True,
            preferred_plugin_id=preferred_plugin_id,
            allow_synthesize=allow_synthesize,
        )
        if cd is not None:
            bounds[fmt] = (cd.trim_info.min_db, cd.trim_info.max_db)
    return bounds


def inspect_blank_dawproject_topology(
    session: SessionContext,
    folders: list[dict[str, Any]],
    *,
    trim_plugin: str = "auto",
) -> DawProjectTopologySummary:
    """Build per-folder routing metadata for a synthesized Blank DAWproject without touching disk."""
    from .dawproject_blank import build_blank_dawproject_bytes

    pref = normalize_dawproject_trim_plugin(trim_plugin)
    raw = build_blank_dawproject_bytes(session, folders)
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        root = ET.fromstring(read_dawproject_project_xml(zf))
        mmap = dawproject_xml_to_mixer_session(
            root, lambda _rel: None, apply_trim_gain=True, preferred_trim_plugin=pref,
        )
    return _inspect_topology_from_root(root, mmap, Path("<blank>"), preferred_trim_plugin=pref)


def _load_preview_dawproject(
    template_path: str | Path | None,
    session: SessionContext,
    folders: list[dict[str, Any]],
    *,
    is_blank_project: bool,
    apply_trim_gain: bool,
    preferred_trim_plugin: str,
    remove_unused_buses: bool = True,
    populated_folder_ids: set[str] | None = None,
) -> tuple[DawProjectMixerMap, DawProjectTopologySummary]:
    if is_blank_project:
        from .dawproject_blank import build_blank_dawproject_bytes

        raw = build_blank_dawproject_bytes(session, folders)
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            root = ET.fromstring(read_dawproject_project_xml(zf))
            if remove_unused_buses and populated_folder_ids:
                prune_dawproject_orphans_xml(
                    root, remove_unused_buses=True, populated_folder_ids=populated_folder_ids,
                )
            mmap = dawproject_xml_to_mixer_session(
                root, lambda _rel: None, apply_trim_gain=apply_trim_gain, preferred_trim_plugin=preferred_trim_plugin,
            )
        return mmap, _inspect_topology_from_root(root, mmap, Path("<blank>"), preferred_trim_plugin=preferred_trim_plugin)

    if template_path is None:
        raise ValueError("DAWproject template path is required when is_blank_project is False.")
    path = Path(template_path)
    with zipfile.ZipFile(path, "r") as zf:
        root = ET.fromstring(read_dawproject_project_xml(zf))
        if remove_unused_buses and populated_folder_ids:
            prune_dawproject_orphans_xml(
                root, remove_unused_buses=True, populated_folder_ids=populated_folder_ids,
            )
        names_lc = {m.replace("\\", "/").lower(): m for m in zf.namelist()}

        def _read_member(rel: str) -> bytes | None:
            actual = names_lc.get(rel.replace("\\", "/").lower())
            return zf.read(actual) if actual else None

        mmap = dawproject_xml_to_mixer_session(
            root, _read_member, apply_trim_gain=apply_trim_gain, preferred_trim_plugin=preferred_trim_plugin,
        )
    return mmap, _inspect_topology_from_root(root, mmap, path, preferred_trim_plugin=preferred_trim_plugin)


def run_dawproject_signal_flow(
    mixer: MixerSession,
    donors: tuple[Vst3TrimDonor, ...],
    session: SessionContext,
    leaf_entries: Mapping[str, tuple[TrackContext, TrackStagingPlan]],
    leaf_gains: Mapping[str, tuple[float, float, float, float]],
    *,
    gain_mode: str = GAIN_MODE_TRIM_AND_FADER,
    insert_track_trim: bool = True,
    trim_plugin: str = "auto",
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    pan_law_db: float = -3.0,
    fader_ceiling_db: float = 6.0,
    strict_slot_a: bool = False,
    leaf_loader: Callable[[str], LeafAudioInput | None] | None = None,
    bus_fader_overrides: Mapping[str, float] | None = None,
    bus_outlier_overrides: Mapping[str, bool] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Shared DAWproject signal-flow solver entry point used by both preview and export."""
    pref = normalize_dawproject_trim_plugin(trim_plugin)
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(
        gain_mode, gain_staging_mode=gs_mode, default_method=TRACK_GAIN_METHOD_TRIM,
    )
    eff_insert_trim = bool(insert_track_trim) and eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    cal_bounds = (
        calibrated_vst3_donor_bounds(donors, preferred_plugin_id=pref)
        if (apply_trim_gain and eff_insert_trim)
        else {}
    )
    st_bounds = cal_bounds.get("Stereo") or next(iter(cal_bounds.values()), None)
    lt_min, lt_max = st_bounds if st_bounds is not None else (None, None)
    limits = dawproject_host_limits(fader_ceiling_db, leaf_trim_min_db=lt_min, leaf_trim_max_db=lt_max)
    eff_stage_buses = bool(stage_bus_faders and session.gain_staging_enabled)
    uses_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    from ..signal_flow import build_session_leaf_metadata, extract_session_phase3_specs

    leaf_tracks = {k: tc for k, (tc, _pl) in leaf_entries.items()}
    leaf_meta, anchor_leaf = build_session_leaf_metadata(session, leaf_tracks, uses_trim=uses_trim)
    stem_taps, strict_groups, dry_null_specs = extract_session_phase3_specs(session)
    has_trim_conv = (
        apply_trim_gain and eff_insert_trim and eff_mode == GAIN_MODE_TRIM_AND_FADER
        and has_calibrated_vst3_trim_donor(donors, preferred_plugin_id=pref)
    )
    allow_convergence = (eff_mode == GAIN_MODE_CLIP_AND_FADER or has_trim_conv) and any(
        m.get("has_intrinsic") for m in leaf_meta.values()
    )
    leaf_sigs = leaf_file_signatures_from_entries(leaf_entries)
    leaf_filepaths = {k: pl.filepath for k, (_tc, pl) in leaf_entries.items() if pl.filepath} if leaf_sigs is not None else {}
    return build_signal_flow(
        mixer, None, dict(session.config),
        host_limits=limits, pan_law_db=pan_law_db, stage_bus_faders=eff_stage_buses,
        attenuate_only=signal_flow_attenuate_only(eff_mode, gain_staging_mode=gs_mode),
        strict_slot_a=strict_slot_a, allow_leaf_convergence=allow_convergence,
        leaf_loader=leaf_loader, leaf_gains=dict(leaf_gains),
        leaf_file_signatures=leaf_sigs,
        leaf_filepaths=leaf_filepaths,
        bus_fader_overrides=bus_fader_overrides, bus_outlier_overrides=bus_outlier_overrides,
        leaf_metadata=leaf_meta, named_anchor_leaf=anchor_leaf,
        stem_print_taps=stem_taps or None,
        strict_groups=strict_groups or None,
        dry_null_specs=dry_null_specs or None,
        progress_cb=progress_cb, cancel_cb=cancel_cb,
    )


def preview_dawproject_signal_flow(
    template_path: str | Path | None,
    session: SessionContext,
    assignments: Mapping[str, str],
    folders: list[dict[str, Any]],
    *,
    gain_mode: str = GAIN_MODE_TRIM_AND_FADER,
    insert_track_trim: bool = True,
    trim_plugin: str = "auto",
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    pan_law_db: float = -3.0,
    fader_ceiling_db: float = 6.0,
    is_blank_project: bool = False,
    remove_unused_buses: bool = True,
    bus_fader_overrides: Mapping[str, float] | None = None,
    bus_outlier_overrides: Mapping[str, bool] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> SignalFlowGraph:
    """Compute an offline annotated DAWproject signal-flow preview from a ``.dawproject`` or blank session."""
    pref = normalize_dawproject_trim_plugin(trim_plugin)
    pop_fids = {str(fid) for fid in assignments.values() if fid}
    mmap, topo = _load_preview_dawproject(
        template_path, session, folders,
        is_blank_project=is_blank_project,
        apply_trim_gain=apply_trim_gain,
        preferred_trim_plugin=pref,
        remove_unused_buses=remove_unused_buses,
        populated_folder_ids=pop_fids,
    )
    gs_mode = session.effective_gain_staging_mode()
    eff_mode = resolve_effective_gain_mode(
        gain_mode, gain_staging_mode=gs_mode, default_method=TRACK_GAIN_METHOD_TRIM,
    )
    eff_insert_trim = bool(insert_track_trim) and eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
    cal_bounds = calibrated_vst3_donor_bounds(mmap.donors, preferred_plugin_id=pref) if (apply_trim_gain and eff_insert_trim) else {}
    st_bounds = cal_bounds.get("Stereo") or next(iter(cal_bounds.values()), None)
    lt_min, lt_max = st_bounds if st_bounds is not None else (None, None)

    excluded: dict[str, str] = {}
    mixer, leaf_entries, leaf_gains = _inject_virtual_preview_leaves(
        mmap, topo, session, assignments, folders,
        _PreviewLeafOptions(
            gain_mode=eff_mode, apply_trim_gain=bool(cal_bounds),
            fader_ceiling_db=fader_ceiling_db, leaf_trim_min_db=lt_min, leaf_trim_max_db=lt_max,
            leaf_trim_bounds=cal_bounds,
        ),
        excluded,
    )
    graph = run_dawproject_signal_flow(
        mixer, mmap.donors, session, leaf_entries, leaf_gains,
        gain_mode=gain_mode, insert_track_trim=insert_track_trim, trim_plugin=pref,
        apply_trim_gain=apply_trim_gain, stage_bus_faders=stage_bus_faders,
        pan_law_db=pan_law_db, fader_ceiling_db=fader_ceiling_db, strict_slot_a=False,
        leaf_loader=lambda name: _load_preview_leaf(name, leaf_entries, excluded),
        bus_fader_overrides=bus_fader_overrides, bus_outlier_overrides=bus_outlier_overrides,
        progress_cb=progress_cb, cancel_cb=cancel_cb,
    )
    graph.excluded_tracks = excluded
    return graph
