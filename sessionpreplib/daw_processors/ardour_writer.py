"""Ardour 7/8/9 XML mutation, WAV staging, orphan pruning, mixer patching, and atomic publish helpers."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

from ..strip_silence import StripSilenceResult
from .ardour_xml import (
    ARDOUR_DEFAULT_FADER_CEILING_DB,
    ARDOUR_FADER_MAX_DB,
    ARDOUR_FADER_MIN_DB,
    ARDOUR_REGION_GAIN_MAX_DB,
    ARDOUR_REGION_GAIN_MIN_DB,
    ARDOUR_TRIM_MAX_DB,
    ARDOUR_TRIM_MIN_DB,
    DEFAULT_ARDOUR_SESSION_VERSION,
    SUPERCLOCK_TICKS_PER_SECOND,
    ArdourIdAllocator,
    db_to_linear_ardour,
    format_timecnt,
    format_timepos,
    hex_color_to_ardour_rgba,
    parse_ardour_xml,
    samples_to_superclock,
    serialize_ardour_xml,
    verify_ardour_xml,
)
from .audio_src import convert_and_write_wav, verify_float_wav_finite
from .project_io import cleanup_dir_safe as cleanup_dir_safe, commit_project_dir_atomic

log = logging.getLogger(__name__)

_SAFE_WAV_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.")
_STANDARD_WAV_SUBTYPES: frozenset[str] = frozenset({"PCM_16", "PCM_24", "PCM_32", "FLOAT"})
_SUBTYPE_TO_FMT: dict[str, tuple[int, bool]] = {
    "PCM_16": (16, False),
    "PCM_24": (24, False),
    "PCM_32": (32, True),
    "FLOAT": (32, True),
    "DOUBLE": (32, True),
}
_ARDOUR_STANDARD_SUBDIRS: tuple[str, ...] = ("analysis", "dead", "export", "externals", "peaks", "plugins")


@dataclass(frozen=True)
class StagedArdourWav:
    """Metadata for one WAV staged into ``interchange/<session>/audiofiles/``."""

    filename: str
    staged_path: Path
    channels: int
    frames: int
    sample_rate: int
    src_sample_rate: int
    bit_depth: int
    is_float: bool
    converted: bool
    clipped_peak: float = 0.0


@dataclass(frozen=True)
class ArdourTrackSpec:
    """Specification for creating one Ardour ``AudioTrack`` with sources, regions, and routing."""

    name: str
    staged_wav: StagedArdourWav | None
    channels: int
    target_bus_name: str
    target_bus_route_id: str = ""
    route_group_id: str = ""
    route_group_name: str = ""
    vca_number: int = 0
    region_gain_db: float = 0.0
    trim_db: float = 0.0
    fader_db: float = 0.0
    color_hex: str | None = None
    strip_res: StripSilenceResult | None = None


@dataclass(frozen=True)
class ArdourPruneResult:
    """Summary of unassigned template buses, RouteGroups, and VCAs pruned on export."""

    buses_removed: tuple[str, ...] = ()
    groups_removed: tuple[str, ...] = ()
    vcas_removed: tuple[str, ...] = ()

    @property
    def total_removed(self) -> int:
        return len(self.buses_removed) + len(self.groups_removed) + len(self.vcas_removed)


# ── Clamping & WAV Staging ─────────────────────────────────────────────


def clamp_ardour_region_gain_db(gain_db: float) -> float:
    """Clamp AudioRegion scale-amplitude gain into ``[-96.0, +24.0]`` dB."""
    if not math.isfinite(gain_db) or abs(gain_db) < 0.05:
        return 0.0
    return round(max(ARDOUR_REGION_GAIN_MIN_DB, min(ARDOUR_REGION_GAIN_MAX_DB, float(gain_db))), 4) + 0.0


def clamp_ardour_trim_db(trim_db: float) -> float:
    """Clamp built-in Input Trim into Ardour's ``[-20.0, +20.0]`` dB range."""
    val = float(trim_db) if math.isfinite(trim_db) else 0.0
    return round(max(ARDOUR_TRIM_MIN_DB, min(ARDOUR_TRIM_MAX_DB, val)), 4) + 0.0


def clamp_ardour_fader_db(fader_db: float, *, ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB) -> float:
    """Clamp route Amp fader dB into ``[-144.0, ceiling_db]`` (up to ``+12.0 dB``)."""
    hi = max(0.0, min(ARDOUR_FADER_MAX_DB, float(ceiling_db)))
    val = float(fader_db) if math.isfinite(fader_db) else ARDOUR_FADER_MIN_DB
    return round(max(ARDOUR_FADER_MIN_DB, min(hi, val)), 4) + 0.0


def _is_standard_wav(path: Path, fmt: str, subtype: str) -> bool:
    if fmt.upper() != "WAV" or subtype.upper() not in _STANDARD_WAV_SUBTYPES:
        return False
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
        return len(hdr) == 12 and hdr[:4] in (b"RIFF", b"RF64") and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def _unique_wav_name(src_path: Path, used_names_lc: set[str]) -> str:
    clean = "".join(c if c in _SAFE_WAV_CHARS else "_" for c in src_path.stem).strip(" .") or "Audio"
    clean = clean[:110].strip(" .") or "Audio"
    cand = f"{clean}.wav"
    suffix = 2
    while cand.lower() in used_names_lc:
        cand = f"{clean}_{suffix}.wav"
        suffix += 1
    used_names_lc.add(cand.lower())
    return cand


def stage_ardour_wav(
    src_path: Path,
    audiofiles_dir: Path,
    *,
    target_sr: int,
    target_bit_depth: int = 24,
    target_is_float: bool = False,
    used_names_lc: set[str],
    staged_by_src: dict[str, StagedArdourWav],
) -> StagedArdourWav:
    """Copy or polyphase-resample *src_path* into ``interchange/<name>/audiofiles/``."""
    import soundfile as sf

    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_path}")
    src_key = os.path.normcase(os.path.realpath(str(src_path)))
    cached = staged_by_src.get(src_key)
    if cached is not None:
        return cached
    info = sf.info(src_path)
    if info.frames <= 0:
        raise ValueError(f"Audio file is empty (0 frames): {src_path.name}")
    if info.channels < 1 or info.channels > 2:
        raise ValueError(f"Ardour audio track expects mono or stereo WAV, got {info.channels} ch: {src_path.name}")
    src_sr, src_sub = int(info.samplerate), str(info.subtype).upper()
    cand = _unique_wav_name(src_path, used_names_lc)
    audiofiles_dir.mkdir(parents=True, exist_ok=True)
    staged_dst = audiofiles_dir / cand

    if src_sr == int(target_sr) and _is_standard_wav(src_path, str(info.format), src_sub):
        if src_sub in ("FLOAT", "DOUBLE"):
            verify_float_wav_finite(src_path)
        shutil.copy2(src_path, staged_dst)
        bd, is_flt = _SUBTYPE_TO_FMT.get(src_sub, (24, False))
        res = StagedArdourWav(
            filename=cand, staged_path=staged_dst, channels=int(info.channels), frames=int(info.frames),
            sample_rate=src_sr, src_sample_rate=src_sr, bit_depth=bd, is_float=is_flt, converted=False,
        )
    else:
        if target_is_float or src_sub in ("FLOAT", "DOUBLE"):
            out_bd, out_sub, out_flt = 32, "FLOAT", True
        elif target_bit_depth <= 16:
            out_bd, out_sub, out_flt = 16, "PCM_16", False
        else:
            out_bd, out_sub, out_flt = 24, "PCM_24", False
        clip_peaks: list[float] = []
        ch, frames = convert_and_write_wav(
            src_path, staged_dst, target_sr=int(target_sr), bit_depth=out_bd, wav_subtype=out_sub, clip_peaks=clip_peaks
        )
        res = StagedArdourWav(
            filename=cand, staged_path=staged_dst, channels=ch, frames=frames,
            sample_rate=int(target_sr), src_sample_rate=src_sr, bit_depth=out_bd,
            is_float=out_flt, converted=True, clipped_peak=max(clip_peaks, default=0.0),
        )
    staged_by_src[src_key] = res
    return res


# ── XML Element Builders (AudioBus, AudioTrack, Sources, Regions) ──────


def _ensure_child(root: ET.Element, tag: str) -> ET.Element:
    found = root.find(tag)
    return found if found is not None else ET.SubElement(root, tag)


def _next_presentation_order(root: ET.Element) -> int:
    max_ord = 0
    for pi in root.iter("PresentationInfo"):
        try:
            max_ord = max(max_ord, int(pi.get("order") or "0"))
        except ValueError:
            pass
    return max_ord + 1


def _is_bus_or_master_route_el(r_el: ET.Element) -> bool:
    pi = r_el.find("PresentationInfo")
    if pi is None:
        return False
    flags = {tok.strip() for tok in (pi.get("flags") or "").split(",") if tok.strip()}
    return bool(flags & {"AudioBus", "MasterOut"})


def _wire_bidirectional_output(
    root: ET.Element,
    src_io_out: ET.Element,
    src_name: str,
    target_bus_name: str,
    *,
    target_bus_route_id: str = "",
) -> None:
    """Connect *src_io_out* ports to *target_bus_name* (preferring *target_bus_route_id*) and mirror back."""
    routes_el = root.find("Routes")
    target_route: ET.Element | None = None
    if routes_el is not None:
        bus_routes = [r for r in routes_el.findall("Route") if _is_bus_or_master_route_el(r)]
        if target_bus_route_id:
            target_route = next((r for r in bus_routes if (r.get("id") or "") == target_bus_route_id), None)
        if target_route is None:
            tgt_lc = target_bus_name.strip().lower()
            target_route = next((r for r in bus_routes if (r.get("name") or "").strip().lower() == tgt_lc), None)
        if target_route is None:
            for r_el in bus_routes:
                pi = r_el.find("PresentationInfo")
                if pi is not None and "MasterOut" in (pi.get("flags") or ""):
                    target_route = r_el
                    break
    if target_route is None:
        return
    resolved_tgt = (target_route.get("name") or target_bus_name).strip()
    tgt_in_ports = [
        p for io_el in target_route.findall("IO")
        if io_el.get("direction") == "Input"
        for p in io_el.findall("Port")
        if (p.get("type") or "audio").lower() == "audio"
    ]
    src_out_ports = [p for p in src_io_out.findall("Port") if (p.get("type") or "audio").lower() == "audio"]
    n_pairs = min(len(src_out_ports), len(tgt_in_ports))
    for i in range(n_pairs):
        tgt_pname = (tgt_in_ports[i].get("name") or f"{resolved_tgt}/audio_in {i + 1}").strip()
        src_pname = (src_out_ports[i].get("name") or f"{src_name}/audio_out {i + 1}").strip()
        ET.SubElement(src_out_ports[i], "Connection", {"other": tgt_pname})
        ET.SubElement(tgt_in_ports[i], "Connection", {"other": src_pname})


def _append_common_route_controls(
    route: ET.Element,
    alloc: ArdourIdAllocator,
    *,
    is_track: bool,
    in_channels: int,
    name: str,
) -> ET.Element:
    ET.SubElement(
        route, "Controllable",
        {"name": "solo", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0",
         "self-solo": "0", "soloed-by-upstream": "0", "soloed-by-downstream": "0"},
    )
    ET.SubElement(route, "Controllable", {"name": "solo-iso", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0", "solo-isolated": "0"})
    ET.SubElement(route, "Controllable", {"name": "solo-safe", "id": alloc.next_id(), "flags": "Toggle", "value": "0", "solo-safe": "0"})
    io_in = ET.SubElement(route, "IO", {"name": name, "id": alloc.next_id(), "direction": "Input", "default-type": "audio"})
    for ch_i in range(1, max(1, in_channels) + 1):
        ET.SubElement(io_in, "Port", {"name": f"{name}/audio_in {ch_i}", "type": "audio", "direction": "Input"})
    io_out = ET.SubElement(route, "IO", {"name": name, "id": alloc.next_id(), "direction": "Output", "default-type": "audio"})
    for ch_i in (1, 2):
        ET.SubElement(io_out, "Port", {"name": f"{name}/audio_out {ch_i}", "type": "audio", "direction": "Output"})
    ET.SubElement(route, "MuteMaster", {"mute-point": "PostFader,Listen,Main,SurroundSend", "muted": "0"})
    ET.SubElement(route, "Controllable", {"name": "mute", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0"})
    ET.SubElement(route, "Controllable", {"name": "phase", "id": alloc.next_id(), "flags": "Toggle", "value": "0", "phase-invert": "0" * max(1, in_channels)})
    auto = ET.SubElement(route, "Automation")
    auto_ids = ("solo", "solo-iso", "solo-safe", "mute", "rec-enable", "rec-safe", "phase", "monitor") if is_track else ("solo", "solo-iso", "solo-safe", "mute", "phase")
    for aid in auto_ids:
        ET.SubElement(auto, "AutomationList", {
            "automation-id": aid, "id": alloc.next_id(), "interpolation-style": "Discrete",
            "time-domain": "AudioTime", "state": "Off",
        })
    pan = ET.SubElement(route, "Pannable")
    for cname, cval in (("pan-azimuth", "0.5"), ("pan-width", "0"), ("pan-elevation", "0"), ("pan-frontback", "0"), ("pan-lfe", "0")):
        ET.SubElement(pan, "Controllable", {"name": cname, "id": alloc.next_id(), "flags": "", "value": cval})
    p_auto = ET.SubElement(pan, "Automation")
    for cname in ("pan-azimuth", "pan-elevation", "pan-width", "pan-frontback", "pan-lfe"):
        ET.SubElement(p_auto, "AutomationList", {
            "automation-id": cname, "id": alloc.next_id(), "interpolation-style": "Linear",
            "time-domain": "AudioTime", "state": "Off",
        })
    return io_out


def _append_route_dsp_processors(
    route: ET.Element,
    alloc: ArdourIdAllocator,
    *,
    name: str,
    is_track: bool,
    trim_db: float = 0.0,
    fader_db: float = 0.0,
) -> None:
    if is_track:
        ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": f"recorder:{name}", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "diskwriter", "record-safe": "0"})
        ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": f"player:{name}", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "diskreader"})
    else:
        ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Return", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "intreturn"})
    ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Polarity", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "polarity"})
    trim_lin = db_to_linear_ardour(clamp_ardour_trim_db(trim_db))
    p_trim = ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Amp", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "trim"})
    t_auto = ET.SubElement(p_trim, "Automation")
    ET.SubElement(t_auto, "AutomationList", {"automation-id": "trim", "id": alloc.next_id(), "interpolation-style": "Logarithmic", "time-domain": "AudioTime", "state": "Off"})
    ET.SubElement(p_trim, "Controllable", {"name": "trimcontrol", "id": alloc.next_id(), "flags": "GainLike", "value": f"{trim_lin:.12g}"})
    fader_lin = db_to_linear_ardour(fader_db)
    p_amp = ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Amp", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "amp"})
    a_auto = ET.SubElement(p_amp, "Automation")
    ET.SubElement(a_auto, "AutomationList", {"automation-id": "gain", "id": alloc.next_id(), "interpolation-style": "Exponential", "time-domain": "AudioTime", "state": "Off"})
    ET.SubElement(p_amp, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "flags": "GainLike", "value": f"{fader_lin:.12g}"})
    ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": f"meter-{name}", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "meter"})
    p_out = ET.SubElement(route, "Processor", {
        "id": alloc.next_id(), "name": name, "active": "1", "user-latency": "0", "use-user-latency": "0",
        "own-input": "1", "own-output": "0", "output": name, "type": "main-outs", "role": "Main",
    })
    ET.SubElement(p_out, "PannerShell", {"bypassed": "0", "user-panner": "", "linked-to-route": "1"})


def add_ardour_bus_and_group(
    root: ET.Element,
    alloc: ArdourIdAllocator,
    name: str,
    *,
    target_bus_name: str = "Master",
    color_hex: str | None = None,
) -> tuple[str, str]:
    """Create a stereo ``AudioBus`` plus linked ``RouteGroup`` (``subgroup-bus``) and return ``(bus_id, group_id)``."""
    routes_el = _ensure_child(root, "Routes")
    bus_id = alloc.next_id()
    order = _next_presentation_order(root)
    rgba = hex_color_to_ardour_rgba(color_hex)
    route = ET.SubElement(routes_el, "Route", {
        "version": str(DEFAULT_ARDOUR_SESSION_VERSION), "id": bus_id, "name": name,
        "default-type": "audio", "strict-io": "0", "active": "1",
        "denormal-protection": "0", "meter-point": "MeterPostFader",
        "disk-io-point": "DiskIOPreFader", "meter-type": "MeterPeak",
    })
    ET.SubElement(route, "PresentationInfo", {"order": str(order), "flags": "AudioBus,OrderSet", "color": str(rgba)})
    io_out = _append_common_route_controls(route, alloc, is_track=False, in_channels=2, name=name)
    _wire_bidirectional_output(root, io_out, name, target_bus_name)
    _append_route_dsp_processors(route, alloc, name=name, is_track=False)
    ET.SubElement(route, "Slavable")
    ET.SubElement(route, "ScaleProvider", {"key-enforcement": ""})

    rgs_el = _ensure_child(root, "RouteGroups")
    rg_id = alloc.next_id()
    ET.SubElement(rgs_el, "RouteGroup", {
        "id": rg_id, "rgba": str(rgba), "used-to-share-gain": "0",
        "subgroup-bus": bus_id, "name": name, "hidden": "0", "active": "1",
        "relative": "1", "gain": "1", "mute": "1", "solo": "1",
        "recenable": "1", "select": "1", "route-active": "1", "color": "1",
        "monitoring": "1", "group-master-number": "0", "routes": "",
    })
    return bus_id, rg_id


def _normalize_strip_spans_samples(
    strip_res: StripSilenceResult,
    staged: StagedArdourWav,
) -> list[tuple[int, int, int, int]]:
    """Convert Strip Silence regions into merged ``(start_samp, end_samp, fi_samp, fo_samp)`` at project SR."""
    ratio = float(staged.sample_rate) / float(staged.src_sample_rate or staged.sample_rate)
    total = staged.frames
    raw: list[tuple[int, int, int, int]] = []
    for reg in strip_res.regions:
        s = max(0, min(total, int(round(reg.start_sample * ratio))))
        e = max(s, min(total, int(round(reg.end_sample * ratio))))
        if e - s < max(1, int(round(0.001 * staged.sample_rate))):
            continue
        fi = max(0, int(round(reg.fade_in_samples * ratio))) if reg.fade_in_samples > 0 else 0
        fo = max(0, int(round(reg.fade_out_samples * ratio))) if reg.fade_out_samples > 0 else 0
        raw.append((s, e, fi, fo))
    merged: list[tuple[int, int, int, int]] = []
    for s, e, fi, fo in sorted(raw):
        if merged and s <= merged[-1][1]:
            ps, pe, pfi, pfo = merged[-1]
            if e > pe:
                merged[-1] = (ps, e, pfi, fo)
            elif e == pe:
                merged[-1] = (ps, pe, pfi, max(pfo, fo))
        else:
            merged.append((s, e, fi, fo))
    return merged


def _ensure_wav_sources(
    root: ET.Element,
    alloc: ArdourIdAllocator,
    staged: StagedArdourWav,
    source_ids_by_file: dict[str, tuple[str, ...]],
    sps: int,
) -> tuple[str, ...]:
    existing = source_ids_by_file.get(staged.filename)
    if existing is not None:
        return existing
    sources_el = _ensure_child(root, "Sources")
    regions_el = _ensure_child(root, "Regions")
    ids: list[str] = []
    for ch in range(staged.channels):
        sid = alloc.next_id()
        ET.SubElement(sources_el, "Source", {
            "name": staged.filename, "take-id": "", "type": "audio", "flags": "",
            "id": sid, "channel": str(ch), "origin": staged.filename, "gain": "1",
        })
        ids.append(sid)
    dur_sc = samples_to_superclock(staged.frames, staged.sample_rate, sps=sps)
    wf_attrs: dict[str, str] = {
        "name": Path(staged.filename).stem, "muted": "0", "opaque": "1", "locked": "0",
        "video-locked": "0", "automatic": "0", "whole-file": "1", "import": "1",
        "external": "0", "sync-marked": "0", "left-of-split": "0", "right-of-split": "0",
        "hidden": "0", "position-locked": "0", "valid-transients": "0",
        "start": "a0", "length": format_timecnt(dur_sc, 0), "sync-position": "a0",
        "ancestral-start": "a0", "ancestral-length": "a0@a0", "stretch": "1", "shift": "1",
        "layering-index": "0", "envelope-active": "0", "default-fade-in": "1", "default-fade-out": "1",
        "fade-in-active": "1", "fade-out-active": "1", "fade-before-fx": "0", "scale-amplitude": "1",
        "id": alloc.next_id(), "type": "audio", "first-edit": "nothing", "channels": str(staged.channels),
    }
    for ch_i, sid in enumerate(ids):
        wf_attrs[f"source-{ch_i}"] = sid
        wf_attrs[f"master-source-{ch_i}"] = sid
    ET.SubElement(regions_el, "Region", wf_attrs)
    result = tuple(ids)
    source_ids_by_file[staged.filename] = result
    return result


@dataclass(frozen=True)
class _PlacedRegionSpec:
    region_name: str
    source_ids: tuple[str, ...]
    start_sc: int
    dur_sc: int
    scale_amp: float
    fi_sc: int = 0
    fo_sc: int = 0


def _append_placed_region(
    playlist_el: ET.Element,
    alloc: ArdourIdAllocator,
    reg: _PlacedRegionSpec,
) -> None:
    attrs: dict[str, str] = {
        "name": reg.region_name, "muted": "0", "opaque": "1", "locked": "0",
        "video-locked": "0", "automatic": "0", "whole-file": "0", "import": "0",
        "external": "0", "sync-marked": "0", "left-of-split": "0", "right-of-split": "0",
        "hidden": "0", "position-locked": "0", "valid-transients": "0",
        "start": format_timepos(reg.start_sc),
        "length": format_timecnt(reg.dur_sc, reg.start_sc),
        "sync-position": format_timepos(reg.start_sc),
        "ancestral-start": "a0", "ancestral-length": "a0@a0", "stretch": "1", "shift": "1",
        "layering-index": "0", "envelope-active": "0",
        "default-fade-in": "0" if reg.fi_sc > 0 else "1",
        "default-fade-out": "0" if reg.fo_sc > 0 else "1",
        "fade-in-active": "1", "fade-out-active": "1", "fade-before-fx": "0",
        "scale-amplitude": f"{reg.scale_amp:.12g}",
        "id": alloc.next_id(), "type": "audio", "first-edit": "nothing",
        "channels": str(len(reg.source_ids)),
    }
    for ch_i, sid in enumerate(reg.source_ids):
        attrs[f"source-{ch_i}"] = sid
        attrs[f"master-source-{ch_i}"] = sid
    reg_el = ET.SubElement(playlist_el, "Region", attrs)
    ET.SubElement(reg_el, "Envelope", {"default": "yes"})
    if reg.fi_sc > 0:
        fi_el = ET.SubElement(reg_el, "FadeIn")
        al = ET.SubElement(fi_el, "AutomationList", {
            "automation-id": "fadein", "id": alloc.next_id(),
            "interpolation-style": "Curved", "time-domain": "AudioTime", "state": "Off",
        })
        ev = ET.SubElement(al, "events")
        ev.text = f"a0 0\n{format_timepos(reg.fi_sc)} 1\n"
    else:
        ET.SubElement(reg_el, "FadeIn", {"default": "yes"})
    if reg.fo_sc > 0:
        fo_el = ET.SubElement(reg_el, "FadeOut")
        al = ET.SubElement(fo_el, "AutomationList", {
            "automation-id": "fadeout", "id": alloc.next_id(),
            "interpolation-style": "Curved", "time-domain": "AudioTime", "state": "Off",
        })
        ev = ET.SubElement(al, "events")
        ev.text = f"a0 1\n{format_timepos(reg.fo_sc)} 0\n"
    else:
        ET.SubElement(reg_el, "FadeOut", {"default": "yes"})


def _populate_playlist_regions(
    root: ET.Element,
    playlist_el: ET.Element,
    alloc: ArdourIdAllocator,
    spec: ArdourTrackSpec,
    source_ids_by_file: dict[str, tuple[str, ...]],
    sps: int,
) -> tuple[int, int]:
    """Emit placed region(s) onto *playlist_el* and return ``(clip_count, max_end_sc)``."""
    staged = spec.staged_wav
    if staged is None:
        return 0, 0
    if spec.strip_res is not None and not spec.strip_res.regions:
        return 0, 0
    source_ids = _ensure_wav_sources(root, alloc, staged, source_ids_by_file, sps)
    scale_amp = db_to_linear_ardour(clamp_ardour_region_gain_db(spec.region_gain_db))

    use_spans = False
    spans: list[tuple[int, int, int, int]] = []
    if spec.strip_res is not None:
        whole = bool(spec.strip_res.kept_whole_fallback) or (
            len(spec.strip_res.regions) == 1
            and spec.strip_res.regions[0].start_sample == 0
            and spec.strip_res.regions[0].end_sample >= spec.strip_res.total_samples
            and spec.strip_res.regions[0].fade_in_samples == 0
            and spec.strip_res.regions[0].fade_out_samples == 0
        )
        if not whole:
            spans = _normalize_strip_spans_samples(spec.strip_res, staged)
            use_spans = bool(spans)

    if use_spans:
        multi = len(spans) > 1
        max_end = 0
        for idx, (s, e, fi, fo) in enumerate(spans, 1):
            dur_s = max(1, e - s)
            half = dur_s // 2
            s_sc = samples_to_superclock(s, staged.sample_rate, sps=sps)
            d_sc = samples_to_superclock(dur_s, staged.sample_rate, sps=sps)
            fi_sc = samples_to_superclock(min(fi, half), staged.sample_rate, sps=sps) if fi > 0 else 0
            fo_sc = samples_to_superclock(min(fo, half), staged.sample_rate, sps=sps) if fo > 0 else 0
            rname = f"{spec.name}-{idx:02d}" if multi else spec.name
            _append_placed_region(
                playlist_el,
                alloc,
                _PlacedRegionSpec(rname, source_ids, s_sc, d_sc, scale_amp, fi_sc, fo_sc),
            )
            max_end = max(max_end, s_sc + d_sc)
        return len(spans), max_end

    dur_sc = samples_to_superclock(staged.frames, staged.sample_rate, sps=sps)
    _append_placed_region(
        playlist_el,
        alloc,
        _PlacedRegionSpec(f"{spec.name}.1", source_ids, 0, dur_sc, scale_amp),
    )
    return 1, dur_sc


def add_ardour_audio_track(
    root: ET.Element,
    alloc: ArdourIdAllocator,
    spec: ArdourTrackSpec,
    source_ids_by_file: dict[str, tuple[str, ...]],
    *,
    sps: int = SUPERCLOCK_TICKS_PER_SECOND,
) -> tuple[str, int, int]:
    """Append an ``AudioTrack`` ``<Route>`` and ``<Playlist>``; return ``(route_id, clips, max_end_sc)``."""
    routes_el = _ensure_child(root, "Routes")
    playlists_el = _ensure_child(root, "Playlists")
    route_id = alloc.next_id()
    pl_id = alloc.next_id()
    order = _next_presentation_order(root)
    rgba = hex_color_to_ardour_rgba(spec.color_hex)
    in_ch = max(1, min(2, int(spec.channels)))

    attrs = {
        "version": str(DEFAULT_ARDOUR_SESSION_VERSION), "id": route_id, "name": spec.name,
        "default-type": "audio", "strict-io": "0", "active": "1",
        "denormal-protection": "0", "meter-point": "MeterPostFader",
        "disk-io-point": "DiskIOPreFader", "meter-type": "MeterPeak",
        "audio-playlist": pl_id, "alignment-choice": "Automatic", "mode": "Normal",
    }
    if spec.route_group_name:
        attrs["route-group"] = spec.route_group_name
    route = ET.SubElement(routes_el, "Route", attrs)
    ET.SubElement(route, "PresentationInfo", {"order": str(order), "flags": "AudioTrack,OrderSet", "color": str(rgba)})
    io_out = _append_common_route_controls(route, alloc, is_track=True, in_channels=in_ch, name=spec.name)
    _wire_bidirectional_output(
        root, io_out, spec.name, spec.target_bus_name, target_bus_route_id=spec.target_bus_route_id
    )
    _append_route_dsp_processors(
        route, alloc, name=spec.name, is_track=True, trim_db=spec.trim_db, fader_db=spec.fader_db,
    )
    slav = ET.SubElement(route, "Slavable")
    if spec.vca_number > 0:
        ET.SubElement(slav, "Master", {"number": str(spec.vca_number)})
    ET.SubElement(route, "ScaleProvider", {"key-enforcement": ""})
    ET.SubElement(route, "Controllable", {"name": "monitor", "id": alloc.next_id(), "flags": "RealTime", "value": "0", "monitoring": ""})
    ET.SubElement(route, "Controllable", {"name": "rec-safe", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0"})
    ET.SubElement(route, "Controllable", {"name": "rec-enable", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0"})

    pl_el = ET.SubElement(playlists_el, "Playlist", {
        "id": pl_id, "name": f"{spec.name}.1", "type": "audio", "orig-track-id": route_id,
        "pgroup-id": "", "shared-with-ids": "", "frozen": "0", "combine-ops": "0",
    })
    clips, max_end = _populate_playlist_regions(root, pl_el, alloc, spec, source_ids_by_file, sps)

    if spec.route_group_id:
        rgs_el = root.find("RouteGroups")
        if rgs_el is not None:
            for rg in rgs_el.findall("RouteGroup"):
                if rg.get("id") == spec.route_group_id:
                    cur = [tok for tok in (rg.get("routes") or "").split() if tok]
                    if route_id not in cur:
                        cur.append(route_id)
                    rg.set("routes", " ".join(cur) + " ")
                    break
    return route_id, clips, max_end


def update_ardour_session_range(root: ET.Element, max_end_sc: int) -> None:
    """Extend an existing ``IsSessionRange`` location if *max_end_sc* exceeds its end."""
    if max_end_sc <= 0:
        return
    locs = root.find("Locations")
    if locs is None:
        return
    for loc in locs.findall("Location"):
        if "IsSessionRange" not in (loc.get("flags") or ""):
            continue
        cur_end_raw = (loc.get("end") or "a0").strip()
        cur_end = int(cur_end_raw[1:]) if cur_end_raw.startswith(("a", "A")) and cur_end_raw[1:].isdigit() else 0
        if max_end_sc > cur_end:
            loc.set("end", format_timepos(max_end_sc))


# ── Graph-Aware Orphan Pruning ─────────────────────────────────────────


def _port_owner_prefix(other: str) -> str:
    if "/audio_" in other:
        return other.rsplit("/audio_", 1)[0].strip().lower()
    if "/" in other:
        return other.rsplit("/", 1)[0].strip().lower()
    return ""


_SPECIAL_UNORDERED_FLAGS: frozenset[str] = frozenset({
    "MonitorOut",
    "Auditioner",
    "SurroundMaster",
    "FoldbackBus",
})


def _presentation_flags(el: ET.Element) -> set[str]:
    pi = el.find("PresentationInfo")
    if pi is None:
        return set()
    return {tok.strip() for tok in (pi.get("flags") or "").split(",") if tok.strip()}


def _presentation_order(el: ET.Element, fallback: int) -> int:
    pi = el.find("PresentationInfo")
    if pi is None:
        return fallback
    raw = (pi.get("order") or "").strip()
    try:
        return int(raw) if raw else fallback
    except ValueError:
        return fallback


def _infer_route_default_flag(r_el: ET.Element) -> str:
    if r_el.get("audio-playlist"):
        return "AudioTrack"
    if r_el.get("midi-playlist"):
        return "MidiTrack"
    if (r_el.get("default-type") or "").strip().lower() == "midi":
        return "MidiBus"
    return "AudioBus"


def _set_presentation_order(el: ET.Element, order: int, *, default_flag: str) -> None:
    pi = el.find("PresentationInfo")
    if pi is None:
        ET.SubElement(el, "PresentationInfo", {"order": str(order), "flags": f"{default_flag},OrderSet", "color": "0"})
        return
    pi.set("order", str(order))
    flags = [tok.strip() for tok in (pi.get("flags") or "").split(",") if tok.strip()]
    if "OrderSet" not in flags:
        flags.append("OrderSet")
    pi.set("flags", ",".join(flags))


def _contiguous_subgroup_anchors(
    root: ET.Element,
    existing_normal: Sequence[ET.Element],
) -> dict[str, str]:
    """Map each RouteGroup ``subgroup-bus`` ID to its last contiguous existing member (or itself)."""
    members_by_sub: dict[str, set[str]] = {}
    rgs_el = root.find("RouteGroups")
    if rgs_el is not None:
        for rg_el in rgs_el.findall("RouteGroup"):
            sub_id = (rg_el.get("subgroup-bus") or "").strip()
            if not sub_id:
                continue
            members = {tok for tok in (rg_el.get("routes") or "").split() if tok}
            if members:
                members_by_sub.setdefault(sub_id, set()).update(members)
    anchors: dict[str, str] = {}
    for idx, r_el in enumerate(existing_normal):
        rid = (r_el.get("id") or "").strip()
        sub_members = members_by_sub.get(rid)
        if not sub_members:
            continue
        anchor_id = rid
        j = idx + 1
        while j < len(existing_normal) and (existing_normal[j].get("id") or "").strip() in sub_members:
            anchor_id = (existing_normal[j].get("id") or "").strip() or anchor_id
            j += 1
        anchors[rid] = anchor_id
    return anchors


def _group_unanchored_routes(unanchored: Sequence[ET.Element]) -> list[ET.Element]:
    """Keep unanchored tracks sharing the same ``route-group`` contiguous in first-seen order."""
    grouped: dict[str, list[ET.Element]] = {}
    group_order: list[str] = []
    ungrouped: list[ET.Element] = []
    for r_el in unanchored:
        rg_name = (r_el.get("route-group") or "").strip()
        if not rg_name:
            ungrouped.append(r_el)
            continue
        key = rg_name.casefold()
        if key not in grouped:
            grouped[key] = []
            group_order.append(key)
        grouped[key].append(r_el)
    out: list[ET.Element] = []
    for key in group_order:
        out.extend(grouped[key])
    out.extend(ungrouped)
    return out


def _compact_vca_presentation_orders(root: ET.Element, start_order: int) -> None:
    vm = root.find("VCAManager")
    if vm is None:
        return
    other_children = [c for c in list(vm) if c.tag != "VCA"]
    vca_indexed = [
        (_presentation_order(v_el, idx), idx, v_el)
        for idx, v_el in enumerate(vm.findall("VCA"))
    ]
    vca_indexed.sort(key=lambda item: (item[0], item[1]))
    ordered_vcas = [item[2] for item in vca_indexed]
    vm[:] = other_children + ordered_vcas
    for v_offset, v_el in enumerate(ordered_vcas):
        _set_presentation_order(v_el, start_order + v_offset, default_flag="VCA")


def normalize_ardour_strip_order(
    root: ET.Element,
    *,
    inserted_anchor_by_route_id: Mapping[str, str] | None = None,
    master_at_end: bool = True,
) -> None:
    """Place inserted AudioTracks after their folder bus, move Master as requested, and compact orders."""
    routes_el = root.find("Routes")
    if routes_el is None:
        return
    other_children = [c for c in list(routes_el) if c.tag != "Route"]
    inserted_anchors = dict(inserted_anchor_by_route_id or {})
    special_routes: list[ET.Element] = []
    master_routes: list[tuple[int, int, ET.Element]] = []
    existing_indexed: list[tuple[int, int, ET.Element]] = []
    inserted_by_id: dict[str, ET.Element] = {}
    for xml_idx, r_el in enumerate(routes_el.findall("Route")):
        flags = _presentation_flags(r_el)
        rid = (r_el.get("id") or "").strip()
        if flags & _SPECIAL_UNORDERED_FLAGS:
            special_routes.append(r_el)
        elif "MasterOut" in flags:
            master_routes.append((_presentation_order(r_el, xml_idx), xml_idx, r_el))
        elif rid and rid in inserted_anchors:
            inserted_by_id[rid] = r_el
        else:
            existing_indexed.append((_presentation_order(r_el, xml_idx), xml_idx, r_el))

    existing_indexed.sort(key=lambda item: (item[0], item[1]))
    master_routes.sort(key=lambda item: (item[0], item[1]))
    existing_normal = [item[2] for item in existing_indexed]
    existing_ids = {(r.get("id") or "").strip() for r in existing_normal}
    effective_anchor = _contiguous_subgroup_anchors(root, existing_normal)

    bucket_after: dict[str, list[ET.Element]] = {}
    unanchored: list[ET.Element] = []
    for rid, raw_anchor in inserted_anchors.items():
        ins_el = inserted_by_id.get(rid)
        if ins_el is None:
            continue
        target_id = effective_anchor.get(raw_anchor, raw_anchor)
        if target_id and target_id in existing_ids:
            bucket_after.setdefault(target_id, []).append(ins_el)
        else:
            unanchored.append(ins_el)

    ordered_normal: list[ET.Element] = []
    for r_el in existing_normal:
        ordered_normal.append(r_el)
        rid = (r_el.get("id") or "").strip()
        if rid in bucket_after:
            ordered_normal.extend(bucket_after[rid])
    ordered_normal.extend(_group_unanchored_routes(unanchored))

    masters = [item[2] for item in master_routes]
    final_routes = (ordered_normal + masters) if master_at_end else (masters + ordered_normal)
    routes_el[:] = other_children + final_routes + special_routes
    for order_idx, r_el in enumerate(final_routes):
        _set_presentation_order(r_el, order_idx, default_flag=_infer_route_default_flag(r_el))
    _compact_vca_presentation_orders(root, len(final_routes))


def _remove_connections_for_routes(
    root: ET.Element,
    removed_owners_lc: set[str],
    removed_ids: set[str],
    removed_ports_lc: set[str] | None = None,
) -> None:
    routes_el = root.find("Routes")
    if routes_el is None:
        return
    ports_lc = removed_ports_lc or set()
    for r_el in routes_el.findall("Route"):
        for io_el in r_el.findall(".//IO"):
            for port in io_el.findall("Port"):
                for conn in list(port.findall("Connection")):
                    other = (conn.get("other") or "").strip()
                    owner = _port_owner_prefix(other)
                    if (other and other.lower() in ports_lc) or (owner and owner in removed_owners_lc):
                        port.remove(conn)
        for proc in list(r_el.findall("Processor")):
            if (proc.get("type") or "").strip().lower() == "intsend" and (proc.get("target") or "") in removed_ids:
                r_el.remove(proc)


def _collect_live_bus_ids(
    root: ET.Element,
    *,
    preserve_bus_ids: Collection[str] = (),
) -> tuple[dict[str, str], set[str]]:
    """Return ``(bus_name_by_id, live_bus_ids)`` via forward reachability from tracks, preserved buses, and FX returns."""
    sess = parse_ardour_xml(serialize_ardour_xml(root))
    bus_by_id = {r.route_id: r for r in sess.routes if r.is_audio_bus}
    bus_id_by_name_lc = {r.name.strip().lower(): r.route_id for r in sess.routes if r.is_audio_bus}
    fed_by_main: set[str] = set()
    fed_by_send: set[str] = set()
    for route in sess.routes:
        if route.is_master or route.is_special:
            continue
        for tname in route.output_targets:
            tid = bus_id_by_name_lc.get(tname.strip().lower())
            if tid and tid != route.route_id:
                fed_by_main.add(tid)
        for snd in route.sends:
            if snd.target_route_id in bus_by_id and snd.target_route_id != route.route_id:
                fed_by_send.add(snd.target_route_id)

    live_buses: set[str] = {bid for bid in bus_by_id if bid in fed_by_send and bid not in fed_by_main}
    live_buses.update(bid for bid in preserve_bus_ids if bid in bus_by_id)
    queue: list[str] = list(live_buses)
    for trk in sess.routes:
        if trk.is_audio_bus or trk.is_master or trk.is_special:
            continue
        for tname in trk.output_targets:
            tid = bus_id_by_name_lc.get(tname.strip().lower())
            if tid and tid not in live_buses:
                live_buses.add(tid)
                queue.append(tid)
        for snd in trk.sends:
            if snd.target_route_id in bus_by_id and snd.target_route_id not in live_buses:
                live_buses.add(snd.target_route_id)
                queue.append(snd.target_route_id)
    while queue:
        cur = queue.pop()
        bus_route = bus_by_id.get(cur)
        if bus_route is None:
            continue
        for tname in bus_route.output_targets:
            tid = bus_id_by_name_lc.get(tname.strip().lower())
            if tid and tid not in live_buses:
                live_buses.add(tid)
                queue.append(tid)
        for snd in bus_route.sends:
            if snd.target_route_id in bus_by_id and snd.target_route_id not in live_buses:
                live_buses.add(snd.target_route_id)
                queue.append(snd.target_route_id)
    return {bid: r.name for bid, r in bus_by_id.items()}, live_buses


def _prune_empty_route_groups(root: ET.Element, surviving_rids: set[str]) -> tuple[str, ...]:
    removed: list[str] = []
    rgs_el = root.find("RouteGroups")
    if rgs_el is None:
        return ()
    for rg_el in list(rgs_el.findall("RouteGroup")):
        members = [tok for tok in (rg_el.get("routes") or "").split() if tok in surviving_rids]
        sub_id = (rg_el.get("subgroup-bus") or "").strip()
        has_live_sub = bool(sub_id and sub_id in surviving_rids)
        if not members and not has_live_sub:
            removed.append((rg_el.get("name") or rg_el.get("id") or "").strip())
            rgs_el.remove(rg_el)
        else:
            rg_el.set("routes", (" ".join(members) + " ") if members else "")
            if sub_id and not has_live_sub:
                rg_el.attrib.pop("subgroup-bus", None)
    return tuple(removed)


def _slavable_master_nums(el: ET.Element) -> list[int]:
    slav = el.find("Slavable")
    if slav is None:
        return []
    return [
        int(m.get("number") or "0")
        for m in slav.findall("Master")
        if (m.get("number") or "").isdigit()
    ]


def detach_unslaved_route_group_vcas(
    root: ET.Element,
    route_group_ids: Collection[str] | None = None,
) -> None:
    """Clear ``group-master-number`` to ``0`` on unslaved RouteGroups (all groups if ``route_group_ids is None``)."""
    target_ids = (
        {str(gid).strip() for gid in route_group_ids if str(gid).strip()}
        if route_group_ids is not None
        else None
    )
    rgs_el = root.find("RouteGroups")
    routes_el = root.find("Routes")
    if rgs_el is None or (target_ids is not None and not target_ids):
        return
    slaved_nums_by_rid: dict[str, set[int]] = {}
    if routes_el is not None:
        for r_el in routes_el.findall("Route"):
            rid = (r_el.get("id") or "").strip()
            if rid:
                slaved_nums_by_rid[rid] = {n for n in _slavable_master_nums(r_el) if n > 0}
    for rg_el in rgs_el.findall("RouteGroup"):
        rg_id = (rg_el.get("id") or "").strip()
        if target_ids is not None and rg_id not in target_ids:
            continue
        raw_n = (rg_el.get("group-master-number") or "").strip()
        vnum = int(raw_n) if raw_n.isdigit() else 0
        if vnum <= 0:
            continue
        check_rids = [tok for tok in (rg_el.get("routes") or "").split() if tok]
        sub_id = (rg_el.get("subgroup-bus") or "").strip()
        if sub_id:
            check_rids.append(sub_id)
        if not any(vnum in slaved_nums_by_rid.get(rid, ()) for rid in check_rids):
            rg_el.set("group-master-number", "0")


def _prune_unused_vcas(root: ET.Element) -> tuple[str, ...]:
    used_vca_nums: set[int] = set()
    routes_el = root.find("Routes")
    if routes_el is not None:
        for r_el in routes_el.findall("Route"):
            used_vca_nums.update(n for n in _slavable_master_nums(r_el) if n > 0)
    rgs_el = root.find("RouteGroups")
    if rgs_el is not None:
        for rg_el in rgs_el.findall("RouteGroup"):
            raw = rg_el.get("group-master-number") or ""
            if raw.isdigit() and int(raw) > 0:
                used_vca_nums.add(int(raw))
    vm = root.find("VCAManager")
    if vm is None:
        return ()
    vca_els = list(vm.findall("VCA"))
    vca_masters = {
        int(vel.get("number") or "0"): _slavable_master_nums(vel)
        for vel in vca_els
        if (vel.get("number") or "").isdigit()
    }
    changed = True
    while changed:
        changed = False
        for vn in list(used_vca_nums):
            for parent_v in vca_masters.get(vn, ()):
                if parent_v > 0 and parent_v not in used_vca_nums:
                    used_vca_nums.add(parent_v)
                    changed = True
    removed: list[str] = []
    for vel in vca_els:
        raw_n = vel.get("number") or ""
        vnum = int(raw_n) if raw_n.isdigit() else 0
        if vnum > 0 and vnum not in used_vca_nums:
            removed.append((vel.get("name") or f"VCA {vnum}").strip())
            vm.remove(vel)
    return tuple(removed)


def prune_ardour_template_orphans(
    root: ET.Element,
    *,
    preserve_bus_ids: Collection[str] = (),
) -> ArdourPruneResult:
    """Prune unassigned template AudioBuses, empty RouteGroups, and unused VCAs iteratively."""
    bus_name_by_id, live_buses = _collect_live_bus_ids(root, preserve_bus_ids=preserve_bus_ids)
    drop_bus_ids = {bid for bid in bus_name_by_id if bid not in live_buses}
    drop_bus_names = tuple(bus_name_by_id[bid] for bid in drop_bus_ids)
    drop_bus_names_lc = {bus_name_by_id[bid].strip().lower() for bid in drop_bus_ids}

    routes_el = root.find("Routes")
    removed_owners_lc = {n for n in drop_bus_names_lc if n}
    removed_ports_lc: set[str] = set()
    if routes_el is not None and drop_bus_ids:
        for r_el in list(routes_el.findall("Route")):
            if (r_el.get("id") or "") in drop_bus_ids:
                for io_el in r_el.findall(".//IO"):
                    io_nm = (io_el.get("name") or "").strip().lower()
                    if io_nm:
                        removed_owners_lc.add(io_nm)
                    for p_el in io_el.findall("Port"):
                        p_nm = (p_el.get("name") or "").strip().lower()
                        if p_nm:
                            removed_ports_lc.add(p_nm)
                routes_el.remove(r_el)
        _remove_connections_for_routes(root, removed_owners_lc, drop_bus_ids, removed_ports_lc)

    surviving_rids = {(r.get("id") or "") for r in (routes_el.findall("Route") if routes_el is not None else ())}
    groups_removed = _prune_empty_route_groups(root, surviving_rids)
    vcas_removed = _prune_unused_vcas(root)
    return ArdourPruneResult(
        buses_removed=drop_bus_names,
        groups_removed=groups_removed,
        vcas_removed=vcas_removed,
    )


# ── Single-Pass Bus & Leaf Gain Staging Patcher ────────────────────────


def _patch_route_processor_gain(route_el: ET.Element, proc_type: str, ctrl_name: str, db_val: float, *, activate: bool = False) -> bool:
    for proc in route_el.findall("Processor"):
        if (proc.get("type") or "").strip().lower() != proc_type:
            continue
        if activate:
            proc.set("active", "1")
        for ctrl in proc.findall("Controllable"):
            if (ctrl.get("name") or "").strip() == ctrl_name:
                val_str = f"{db_to_linear_ardour(db_val):.12g}"
                ctrl.set("value", val_str)
                masters = ctrl.find("masters")
                if masters is not None:
                    for m_el in masters.findall("master"):
                        if m_el.get("val-ctrl") is not None:
                            m_el.set("val-ctrl", val_str)
                return True
    return False


def _patch_ardour_leaf_region_gains(root: ET.Element, route_el: ET.Element, region_gain_db: float) -> None:
    """Update ``scale-amplitude`` on all ``<Region>`` children of *route_el*'s playlist."""
    pls = root.find("Playlists")
    if pls is None:
        return
    pl_id = (route_el.get("audio-playlist") or "").strip()
    route_id = (route_el.get("id") or "").strip()
    pl_name = (route_el.get("playlist") or "").strip()
    if not (pl_id or route_id or pl_name):
        return
    scale_str = f"{db_to_linear_ardour(clamp_ardour_region_gain_db(region_gain_db)):.12g}"
    for pl in pls.findall("Playlist"):
        matched = (
            (bool(pl_id) and (pl.get("id") or "").strip() == pl_id)
            or (bool(route_id) and (pl.get("orig-track-id") or "").strip() == route_id)
            or (bool(pl_name) and (pl.get("name") or "").strip() == pl_name)
        )
        if matched:
            for reg in pl.findall("Region"):
                reg.set("scale-amplitude", scale_str)


def apply_ardour_bus_and_leaf_staging(
    root: ET.Element,
    *,
    route_id_by_name: Mapping[str, str],
    recommended_trims: Mapping[str, float],
    recommended_faders: Mapping[str, float],
    leaf_fader_updates: Mapping[str, float],
    leaf_trim_updates: Mapping[str, float] | None = None,
    leaf_region_gain_updates: Mapping[str, float] | None = None,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB,
    current_routes: Mapping[str, tuple[float, bool, float]] | None = None,
) -> tuple[list[tuple[str, float, bool, str]], list[tuple[str, float]]]:
    """Patch bus Input Trim, bus Amp faders, and leaf pre-gains/faders directly on *root*."""
    routes_el = root.find("Routes")
    if routes_el is None:
        return [], []
    by_rid = {(r.get("id") or ""): r for r in routes_el.findall("Route")}
    cur_map = current_routes or {}
    trim_log: list[tuple[str, float, bool, str]] = []
    fader_log: list[tuple[str, float]] = []

    for bname, raw_trim in recommended_trims.items():
        rid = route_id_by_name.get(bname)
        r_el = by_rid.get(rid) if rid else None
        if r_el is None or rid is None:
            continue
        trim_db = clamp_ardour_trim_db(raw_trim) if apply_trim_gain else 0.0
        cur_trim, cur_active, _cur_fdr = cur_map.get(rid, (0.0, True, 0.0))
        if cur_active and abs(trim_db - cur_trim) < 1e-4:
            trim_log.append((bname, trim_db, True, "Input Trim"))
            continue
        ok = _patch_route_processor_gain(r_el, "trim", "trimcontrol", trim_db, activate=True)
        trim_log.append((bname, trim_db, ok, "Input Trim"))

    for bname, raw_fader in recommended_faders.items():
        rid = route_id_by_name.get(bname)
        r_el = by_rid.get(rid) if rid else None
        if r_el is None or rid is None:
            continue
        fdb = clamp_ardour_fader_db(raw_fader, ceiling_db=fader_ceiling_db)
        _ct, _ca, cur_fdr = cur_map.get(rid, (0.0, True, 0.0))
        if abs(fdb - cur_fdr) >= 1e-4 and _patch_route_processor_gain(r_el, "amp", "gaincontrol", fdb):
            fader_log.append((bname, fdb))

    failed_leaf_rids: set[str] = set()
    for rid, raw_trim in (leaf_trim_updates or {}).items():
        r_el = by_rid.get(rid)
        if r_el is not None:
            if not _patch_route_processor_gain(r_el, "trim", "trimcontrol", clamp_ardour_trim_db(raw_trim), activate=True):
                failed_leaf_rids.add(rid)

    for rid, raw_rg in (leaf_region_gain_updates or {}).items():
        r_el = by_rid.get(rid)
        if r_el is not None:
            _patch_ardour_leaf_region_gains(root, r_el, raw_rg)

    for rid, raw_fader in leaf_fader_updates.items():
        if rid in failed_leaf_rids:
            continue
        r_el = by_rid.get(rid)
        if r_el is None:
            continue
        fdb = clamp_ardour_fader_db(raw_fader, ceiling_db=fader_ceiling_db)
        _ct, _ca, cur_fdr = cur_map.get(rid, (0.0, True, 0.0))
        if abs(fdb - cur_fdr) >= 1e-4:
            _patch_route_processor_gain(r_el, "amp", "gaincontrol", fdb)

    return trim_log, fader_log


# ── Validation, Directory Layout & Atomic Publish ──────────────────────


def ensure_ardour_session_dirs(session_dir: Path, interchange_subdir: str) -> Path:
    """Create standard Ardour session directories and return ``interchange/<subdir>/audiofiles``."""
    session_dir.mkdir(parents=True, exist_ok=True)
    for sub in _ARDOUR_STANDARD_SUBDIRS:
        (session_dir / sub).mkdir(exist_ok=True)
    audiofiles_dir = session_dir / "interchange" / interchange_subdir / "audiofiles"
    audiofiles_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "interchange" / interchange_subdir / "midifiles").mkdir(parents=True, exist_ok=True)
    return audiofiles_dir


def finalize_ardour_xml_bytes(root: ET.Element, alloc: ArdourIdAllocator) -> bytes:
    """Sync ID counters, serialize XML, and validate round-trip parseability before publish."""
    alloc.sync_to_root(root)
    xml_bytes = serialize_ardour_xml(root)
    verify_ardour_xml(xml_bytes, is_template=False)
    return xml_bytes


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path* atomically via sibling temporary file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".sp_tmp")
    try:
        tmp.write_bytes(data)
        os.replace(str(tmp), str(path))
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def commit_ardour_project_atomic(
    staged_dir: Path,
    dest_dir: Path,
    *,
    replace_existing: bool = True,
) -> None:
    """Publish staged Ardour project folder atomically with rollback protection."""
    commit_project_dir_atomic(
        staged_dir,
        dest_dir,
        replace_existing=replace_existing,
        daw_label="Ardour",
        file_collision_error=ValueError,
    )
