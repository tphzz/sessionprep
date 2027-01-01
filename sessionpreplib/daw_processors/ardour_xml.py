"""Pure-Python stdlib XML parser, validator, ID allocator, and blank synthesizer for Ardour 7/8/9 sessions.

Supports ``.ardour`` session files and ``.template`` session templates using the
``version="7000+"`` Temporal superclock schema (Ardour 7, 8, and 9). Rejects legacy
Ardour ``<= 6`` sessions and Harrison Mixbus sessions cleanly. Zero third-party
dependencies so configuration and offline template auditing remain instantaneous.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
import uuid
from xml.etree import ElementTree as ET

SUPERCLOCK_TICKS_PER_SECOND = 282_240_000
MIN_SUPPORTED_ARDOUR_VERSION = 7000
DEFAULT_ARDOUR_SESSION_VERSION = 7004
MAX_ARDOUR_FILE_BYTES = 64 * 1024 * 1024
ARDOUR_DEFAULT_PAN_LAW_DB = -3.0
ARDOUR_TRIM_MIN_DB = -20.0
ARDOUR_TRIM_MAX_DB = 20.0
ARDOUR_TRIM_MIN_LINEAR = 0.1
ARDOUR_TRIM_MAX_LINEAR = 10.0
ARDOUR_FADER_MIN_DB = -144.0
ARDOUR_FADER_MAX_DB = 12.0
ARDOUR_DEFAULT_FADER_CEILING_DB = 6.0
ARDOUR_REGION_GAIN_MIN_DB = -96.0
ARDOUR_REGION_GAIN_MAX_DB = 24.0

_PLUGIN_PROCESSOR_TYPES: frozenset[str] = frozenset({
    "lv2", "vst", "vst3", "lxvst", "macvst", "ladspa", "audiounit", "luaproc", "clap",
})
_SPECIAL_ROUTE_FLAGS: frozenset[str] = frozenset({"MonitorOut", "Auditioner", "FoldbackBus"})
_MIXBUS_FLAGS: frozenset[str] = frozenset({"Mixbus", "MixbusEditorHidden"})
_LEGAL_DIR_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_DTD_OR_ENTITY_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_FORMAT_STR_MAP: dict[str, tuple[int, bool]] = {
    "formatfloat": (32, True),
    "formatint24": (24, False),
    "formatint16": (16, False),
}


class ArdourXmlError(ValueError):
    """Base error for corrupt or invalid Ardour session/template XML."""


class ArdourUnsupportedVersionError(ArdourXmlError):
    """Raised when an Ardour session uses a legacy schema below version 7000."""


class ArdourMixbusUnsupportedError(ArdourXmlError):
    """Raised when a session or template belongs to Harrison Mixbus."""


# ── Unit, Temporal & Color Codecs ──────────────────────────────────────


def samples_to_superclock(
    samples: int,
    sample_rate: int,
    *,
    sps: int = SUPERCLOCK_TICKS_PER_SECOND,
) -> int:
    """Convert an audio sample count into exact Temporal superclock ticks."""
    sr = max(1, int(sample_rate))
    n = max(0, int(samples))
    if sps % sr == 0:
        return n * (sps // sr)
    return int(round((n * sps) / float(sr)))


def superclock_to_samples(
    sc: int,
    sample_rate: int,
    *,
    sps: int = SUPERCLOCK_TICKS_PER_SECOND,
) -> int:
    """Convert Temporal superclock ticks back to integer audio samples."""
    sr = max(1, int(sample_rate))
    val = max(0, int(sc))
    if sps % sr == 0:
        return int(round(val / (sps // sr)))
    return int(round((val * sr) / float(sps)))


def parse_temporal_pos(
    raw: str | None,
    *,
    sample_rate: int = 48000,
    sps: int = SUPERCLOCK_TICKS_PER_SECOND,
) -> int:
    """Parse an Ardour ``timepos_t`` attribute (``a<sc>`` or legacy integer samples) to superclocks."""
    text = (raw or "").strip()
    if not text:
        return 0
    if text[0] in ("a", "A"):
        try:
            return max(0, int(text[1:]))
        except ValueError:
            return 0
    if text[0] in ("b", "B"):
        return 0
    try:
        return samples_to_superclock(int(text), sample_rate, sps=sps)
    except ValueError:
        return 0


def parse_temporal_cnt(
    raw: str | None,
    *,
    sample_rate: int = 48000,
    sps: int = SUPERCLOCK_TICKS_PER_SECOND,
) -> tuple[int, int]:
    """Parse an Ardour ``timecnt_t`` attribute (``a<dur>@a<pos>``) into ``(dur_sc, pos_sc)``."""
    text = (raw or "").strip()
    if not text:
        return 0, 0
    if "@" in text:
        dur_part, pos_part = text.split("@", 1)
        return (
            parse_temporal_pos(dur_part, sample_rate=sample_rate, sps=sps),
            parse_temporal_pos(pos_part, sample_rate=sample_rate, sps=sps),
        )
    return parse_temporal_pos(text, sample_rate=sample_rate, sps=sps), 0


def format_timepos(sc: int) -> str:
    """Serialize superclocks as an audio-domain ``timepos_t`` (``a<sc>``)."""
    return f"a{max(0, int(sc))}"


def format_timecnt(dur_sc: int, pos_sc: int = 0) -> str:
    """Serialize superclock duration and timeline position as ``a<dur>@a<pos>``."""
    return f"a{max(0, int(dur_sc))}@a{max(0, int(pos_sc))}"


def linear_to_db_ardour(value: float, *, floor_db: float = ARDOUR_FADER_MIN_DB) -> float:
    """Convert Ardour linear amplitude gain to dB (``<= 0`` maps to *floor_db*)."""
    if not math.isfinite(value) or value <= 1e-12:
        return floor_db
    return max(floor_db, 20.0 * math.log10(value))


def db_to_linear_ardour(db: float, *, floor_db: float = ARDOUR_FADER_MIN_DB) -> float:
    """Convert gain in dB to Ardour linear amplitude (``<= floor_db`` maps to ``0.0``)."""
    if not math.isfinite(db) or db <= floor_db:
        return 0.0
    return 10.0 ** (float(db) / 20.0)


def hex_color_to_ardour_rgba(rgb_hex: str | None) -> int:
    """Convert ``#RRGGBB`` (or ``#AARRGGBB``) into Ardour's 32-bit unsigned decimal RGBA."""
    s = (rgb_hex or "").strip().lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) != 6 or not all(c in "0123456789abcdefABCDEF" for c in s):
        return 0
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return (r << 24) | (g << 16) | (b << 8) | 0xFF


def ardour_rgba_to_hex(rgba: int | None) -> str:
    """Convert Ardour 32-bit unsigned decimal RGBA to ``#rrggbb`` (empty string if unset)."""
    if rgba is None or rgba <= 0:
        return ""
    r = (int(rgba) >> 24) & 0xFF
    g = (int(rgba) >> 16) & 0xFF
    b = (int(rgba) >> 8) & 0xFF
    return f"#{r:02x}{g:02x}{b:02x}"


def legalize_ardour_dir_name(name: str) -> str:
    """Sanitize a session name into Ardour's safe ``interchange/<name>/`` directory name."""
    cleaned = _LEGAL_DIR_RE.sub("_", (name or "").strip()).strip(" .")
    return cleaned or "session"


def _xml_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


def _xml_int(raw: str | None, default: int = 0) -> int:
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _xml_float(raw: str | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) else default
    except ValueError:
        return default


# ── Parsed Immutable Data Models ───────────────────────────────────────


@dataclass(frozen=True)
class ArdourSessionInfo:
    """Top-level metadata parsed from ``<Session>`` and ``<Config>``."""

    version: int
    name: str
    sample_rate: int
    is_template: bool
    created_with: str
    modified_with: str
    is_mixbus: bool
    superclocks_per_second: int = SUPERCLOCK_TICKS_PER_SECOND
    bit_depth: int = 32
    is_float: bool = True
    id_counter: int = 1
    rg_counter: int = 0
    name_counter: int = 1
    event_counter: int = 0
    vca_counter: int = 1
    session_range_is_free: bool = True


@dataclass(frozen=True)
class ArdourSource:
    """One ``<Source>`` audio file entry inside ``<Sources>``."""

    source_id: str
    name: str
    origin: str
    channel: int
    source_type: str = "audio"


@dataclass(frozen=True)
class ArdourProcessor:
    """One ``<Processor>`` entry on an Ardour ``<Route>``."""

    proc_id: str
    name: str
    proc_type: str
    active: bool
    role: str = ""
    target_route_id: str = ""
    gain_linear: float | None = None
    gain_db: float | None = None
    pre_fader: bool = False
    plugin_unique_id: str = ""
    is_plugin: bool = False
    slot_index: int = -1


@dataclass(frozen=True)
class ArdourPort:
    """One ``<Port>`` child inside a route's input or output ``<IO>``."""

    name: str
    port_type: str
    direction: str
    connections: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArdourRoute:
    """Parsed read-only view of one ``<Route>`` (AudioTrack, AudioBus, Master, etc.)."""

    route_id: str
    name: str
    default_type: str
    active: bool
    order: int
    flags: frozenset[str]
    color_rgba: int
    color_hex: str
    route_group_name: str
    audio_playlist_id: str
    input_ports: tuple[ArdourPort, ...]
    output_ports: tuple[ArdourPort, ...]
    output_targets: tuple[str, ...]
    muted: bool
    trim_db: float
    trim_active: bool
    trim_proc_id: str
    fader_db: float
    fader_proc_id: str
    pan_azimuth: float
    pan_width: float
    panner_uri: str
    panner_bypassed: bool
    processors: tuple[ArdourProcessor, ...]
    sends: tuple[ArdourProcessor, ...]
    vca_master_numbers: tuple[int, ...]
    is_audio_track: bool
    is_audio_bus: bool
    is_master: bool
    is_special: bool
    is_hidden: bool

    @property
    def input_audio_channels(self) -> int:
        return sum(1 for p in self.input_ports if p.port_type == "audio")

    @property
    def output_audio_channels(self) -> int:
        return sum(1 for p in self.output_ports if p.port_type == "audio")


@dataclass(frozen=True)
class ArdourRouteGroup:
    """Parsed read-only view of one ``<RouteGroup>`` inside ``<RouteGroups>``."""

    group_id: str
    name: str
    rgba: int
    color_hex: str
    active: bool
    hidden: bool
    subgroup_bus_id: str
    group_master_number: int
    route_ids: tuple[str, ...]


@dataclass(frozen=True)
class ArdourVca:
    """Parsed read-only view of one ``<VCA>`` inside ``<VCAManager>``."""

    number: int
    name: str
    order: int
    color_rgba: int
    gain_db: float
    muted: bool
    master_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArdourSession:
    """Complete parsed Ardour session snapshot plus its mutable ``ElementTree`` root."""

    info: ArdourSessionInfo
    sources: tuple[ArdourSource, ...]
    routes: tuple[ArdourRoute, ...]
    route_groups: tuple[ArdourRouteGroup, ...]
    vcas: tuple[ArdourVca, ...]
    playlist_region_counts: Mapping[str, int]
    root: ET.Element

    def master_route(self) -> ArdourRoute | None:
        return next((r for r in self.routes if r.is_master), None)

    def route_by_id(self, route_id: str) -> ArdourRoute | None:
        return next((r for r in self.routes if r.route_id == route_id), None)

    def route_by_name(self, name: str) -> ArdourRoute | None:
        low = name.strip().lower()
        return next((r for r in self.routes if r.name.strip().lower() == low), None)


# ── XML Parsing & Verification ─────────────────────────────────────────


def _parse_flags(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(tok.strip() for tok in raw.split(",") if tok.strip())


def _detect_mixbus(root: ET.Element, created_with: str, modified_with: str) -> bool:
    if "mixbus" in created_with.lower() or "mixbus" in modified_with.lower():
        return True
    for pi in root.iter("PresentationInfo"):
        if _parse_flags(pi.get("flags")) & _MIXBUS_FLAGS:
            return True
    return False


def _parse_session_info(root: ET.Element, *, is_template: bool) -> ArdourSessionInfo:
    if root.tag != "Session":
        raise ArdourXmlError(f"Expected <Session> root element, found <{root.tag}>.")
    version = _xml_int(root.get("version"), 0)
    if version < MIN_SUPPORTED_ARDOUR_VERSION:
        raise ArdourUnsupportedVersionError(
            f"Unsupported Ardour session schema version {version} (Ardour 7/8/9 version >= 7000 required)."
        )
    pv = root.find("ProgramVersion")
    created_with = (pv.get("created-with") or "").strip() if pv is not None else ""
    modified_with = (pv.get("modified-with") or "").strip() if pv is not None else ""
    is_mixbus = _detect_mixbus(root, created_with, modified_with)
    if is_mixbus:
        raise ArdourMixbusUnsupportedError(
            "Harrison Mixbus sessions and templates are not supported by the Ardour processor."
        )
    tmap = root.find("TempoMap")
    sps = _xml_int(tmap.get("superclocks-per-second"), SUPERCLOCK_TICKS_PER_SECOND) if tmap is not None else SUPERCLOCK_TICKS_PER_SECOND
    if sps <= 0:
        sps = SUPERCLOCK_TICKS_PER_SECOND

    bd, is_flt = 32, True
    cfg = root.find("Config")
    if cfg is not None:
        for opt in cfg.findall("Option"):
            if opt.get("name") == "native-file-data-format":
                fmt_key = (opt.get("value") or "").strip().lower()
                bd, is_flt = _FORMAT_STR_MAP.get(fmt_key, (32, True))
                break

    raw_sr = root.get("sample-rate")
    inferred_tpl = is_template or (raw_sr is None and root.get("name") is None)
    sr = _xml_int(raw_sr, 48000) if raw_sr is not None else 48000
    return ArdourSessionInfo(
        version=version,
        name=(root.get("name") or "").strip(),
        sample_rate=sr if sr > 0 else 48000,
        is_template=inferred_tpl,
        created_with=created_with,
        modified_with=modified_with,
        is_mixbus=False,
        superclocks_per_second=sps,
        bit_depth=bd,
        is_float=is_flt,
        id_counter=max(1, _xml_int(root.get("id-counter"), 1)),
        rg_counter=max(0, _xml_int(root.get("rg-counter"), 0)),
        name_counter=max(1, _xml_int(root.get("name-counter"), 1)),
        event_counter=max(0, _xml_int(root.get("event-counter"), 0)),
        vca_counter=max(1, _xml_int(root.get("vca-counter"), 1)),
        session_range_is_free=_xml_bool(root.get("session-range-is-free"), True),
    )


def _extract_route_target_from_port(other: str) -> str | None:
    if not other or ":" in other:
        return None
    if "/audio_in" not in other:
        return None
    target = other.split("/audio_in", 1)[0].strip()
    return target or None


def _parse_io_ports(route_el: ET.Element, direction: str) -> tuple[tuple[ArdourPort, ...], tuple[str, ...]]:
    ports: list[ArdourPort] = []
    targets: list[str] = []
    seen_targets: set[str] = set()
    for io_el in route_el.findall("IO"):
        if (io_el.get("direction") or "").strip() != direction:
            continue
        for p_el in io_el.findall("Port"):
            conns = tuple(
                (c.get("other") or "").strip()
                for c in p_el.findall("Connection")
                if (c.get("other") or "").strip()
            )
            ports.append(ArdourPort(
                name=(p_el.get("name") or "").strip(),
                port_type=(p_el.get("type") or "audio").strip().lower(),
                direction=direction,
                connections=conns,
            ))
            if direction == "Output":
                for other in conns:
                    tgt = _extract_route_target_from_port(other)
                    if tgt and tgt.lower() not in seen_targets:
                        seen_targets.add(tgt.lower())
                        targets.append(tgt)
    return tuple(ports), tuple(targets)


def _find_controllable_value(parent: ET.Element, name: str, default: float) -> float:
    for ctrl in parent.findall("Controllable"):
        if (ctrl.get("name") or "").strip() == name:
            return _xml_float(ctrl.get("value"), default)
    return default


def _parse_route_processors(
    route_el: ET.Element,
) -> tuple[
    tuple[ArdourProcessor, ...],
    tuple[ArdourProcessor, ...],
    float,
    bool,
    str,
    float,
    str,
    str,
    bool,
]:
    procs: list[ArdourProcessor] = []
    sends: list[ArdourProcessor] = []
    trim_db, trim_active, trim_id = 0.0, False, ""
    fader_db, fader_id = 0.0, ""
    panner_uri, panner_bypassed = "", False
    seen_amp = False
    plugin_slot = 0

    for p_el in route_el.findall("Processor"):
        ptype = (p_el.get("type") or "").strip().lower()
        pid = (p_el.get("id") or "").strip()
        pname = (p_el.get("name") or "").strip()
        active = _xml_bool(p_el.get("active"), True)
        role = (p_el.get("role") or "").strip()
        is_plugin = ptype in _PLUGIN_PROCESSOR_TYPES
        slot = plugin_slot if is_plugin else -1
        if is_plugin:
            plugin_slot += 1

        gain_lin: float | None = None
        gain_db: float | None = None
        if ptype == "trim":
            gain_lin = _find_controllable_value(p_el, "trimcontrol", 1.0)
            gain_db = linear_to_db_ardour(gain_lin, floor_db=ARDOUR_TRIM_MIN_DB)
            trim_db, trim_active, trim_id = gain_db, active, pid
        elif ptype == "amp":
            seen_amp = True
            gain_lin = _find_controllable_value(p_el, "gaincontrol", 1.0)
            gain_db = linear_to_db_ardour(gain_lin)
            fader_db, fader_id = gain_db, pid
        elif ptype == "intsend":
            gain_lin = _find_controllable_value(p_el, "gaincontrol", 0.0)
            gain_db = linear_to_db_ardour(gain_lin)
        elif ptype == "main-outs":
            ps = p_el.find("PannerShell")
            if ps is not None:
                panner_bypassed = _xml_bool(ps.get("bypassed"), False)
                panner_el = ps.find("Panner")
                panner_uri = (
                    (panner_el.get("uri") or "").strip() if panner_el is not None else ""
                ) or (
                    (panner_el.get("type") or "").strip() if panner_el is not None else ""
                ) or (ps.get("user-panner") or "").strip()

        proc = ArdourProcessor(
            proc_id=pid, name=pname, proc_type=ptype, active=active, role=role,
            target_route_id=(p_el.get("target") or "").strip(),
            gain_linear=gain_lin, gain_db=gain_db, pre_fader=not seen_amp,
            plugin_unique_id=(p_el.get("unique-id") or "").strip(),
            is_plugin=is_plugin, slot_index=slot,
        )
        procs.append(proc)
        if ptype == "intsend" and proc.target_route_id:
            sends.append(proc)

    return tuple(procs), tuple(sends), trim_db, trim_active, trim_id, fader_db, fader_id, panner_uri, panner_bypassed


def _parse_slavable_masters(el: ET.Element) -> tuple[int, ...]:
    slav = el.find("Slavable")
    if slav is None:
        return ()
    nums: list[int] = []
    for m in slav.findall("Master"):
        num = _xml_int(m.get("number"), 0)
        if num > 0 and num not in nums:
            nums.append(num)
    return tuple(nums)


def _parse_route(route_el: ET.Element, fallback_order: int) -> ArdourRoute:
    pi = route_el.find("PresentationInfo")
    flags = _parse_flags(pi.get("flags")) if pi is not None else frozenset()
    order = _xml_int(pi.get("order"), fallback_order) if pi is not None else fallback_order
    color_rgba = _xml_int(pi.get("color"), 0) if pi is not None else 0
    in_ports, _ = _parse_io_ports(route_el, "Input")
    out_ports, out_targets = _parse_io_ports(route_el, "Output")

    mute_el = route_el.find("MuteMaster")
    muted = _xml_bool(mute_el.get("muted"), False) if mute_el is not None else False
    if not muted:
        muted = _find_controllable_value(route_el, "mute", 0.0) >= 0.5

    pan_az, pan_w = 0.5, 1.0
    pannable = route_el.find("Pannable")
    if pannable is not None:
        pan_az = _find_controllable_value(pannable, "pan-azimuth", 0.5)
        pan_w = _find_controllable_value(pannable, "pan-width", 1.0)

    procs, sends, trim_db, trim_act, trim_id, fader_db, fader_id, pan_uri, pan_byp = _parse_route_processors(route_el)
    is_master = "MasterOut" in flags
    is_special = bool(flags & _SPECIAL_ROUTE_FLAGS)
    is_track = "AudioTrack" in flags or bool(route_el.get("audio-playlist"))
    is_bus = ("AudioBus" in flags) and not is_master and not is_special and not is_track
    return ArdourRoute(
        route_id=(route_el.get("id") or "").strip(),
        name=(route_el.get("name") or "").strip(),
        default_type=(route_el.get("default-type") or "audio").strip().lower(),
        active=_xml_bool(route_el.get("active"), True),
        order=order, flags=flags, color_rgba=color_rgba, color_hex=ardour_rgba_to_hex(color_rgba),
        route_group_name=(route_el.get("route-group") or "").strip(),
        audio_playlist_id=(route_el.get("audio-playlist") or "").strip(),
        input_ports=in_ports, output_ports=out_ports, output_targets=out_targets,
        muted=muted, trim_db=trim_db, trim_active=trim_act, trim_proc_id=trim_id,
        fader_db=fader_db, fader_proc_id=fader_id,
        pan_azimuth=pan_az, pan_width=pan_w, panner_uri=pan_uri, panner_bypassed=pan_byp,
        processors=procs, sends=sends, vca_master_numbers=_parse_slavable_masters(route_el),
        is_audio_track=is_track, is_audio_bus=is_bus, is_master=is_master,
        is_special=is_special, is_hidden="Hidden" in flags,
    )


def _parse_sources(root: ET.Element) -> tuple[ArdourSource, ...]:
    srcs_el = root.find("Sources")
    if srcs_el is None:
        return ()
    out: list[ArdourSource] = []
    for el in srcs_el.findall("Source"):
        out.append(ArdourSource(
            source_id=(el.get("id") or "").strip(),
            name=(el.get("name") or "").strip(),
            origin=(el.get("origin") or "").strip(),
            channel=_xml_int(el.get("channel"), 0),
            source_type=(el.get("type") or "audio").strip().lower(),
        ))
    return tuple(out)


def _parse_route_groups(root: ET.Element) -> tuple[ArdourRouteGroup, ...]:
    rgs_el = root.find("RouteGroups")
    if rgs_el is None:
        return ()
    out: list[ArdourRouteGroup] = []
    for el in rgs_el.findall("RouteGroup"):
        rgba = _xml_int(el.get("rgba"), 0)
        r_ids = tuple(tok for tok in (el.get("routes") or "").split() if tok)
        out.append(ArdourRouteGroup(
            group_id=(el.get("id") or "").strip(),
            name=(el.get("name") or "").strip(),
            rgba=rgba,
            color_hex=ardour_rgba_to_hex(rgba),
            active=_xml_bool(el.get("active"), True),
            hidden=_xml_bool(el.get("hidden"), False),
            subgroup_bus_id=(el.get("subgroup-bus") or "").strip(),
            group_master_number=_xml_int(el.get("group-master-number"), 0),
            route_ids=r_ids,
        ))
    return tuple(out)


def _parse_vcas(root: ET.Element) -> tuple[ArdourVca, ...]:
    vm = root.find("VCAManager")
    if vm is None:
        return ()
    out: list[ArdourVca] = []
    for idx, el in enumerate(vm.findall("VCA")):
        pi = el.find("PresentationInfo")
        order = _xml_int(pi.get("order"), idx) if pi is not None else idx
        rgba = _xml_int(pi.get("color"), 0) if pi is not None else 0
        gain_lin = _find_controllable_value(el, "gaincontrol", 1.0)
        muted = _find_controllable_value(el, "mute", 0.0) >= 0.5
        out.append(ArdourVca(
            number=_xml_int(el.get("number"), idx + 1),
            name=(el.get("name") or f"VCA {idx + 1}").strip(),
            order=order,
            color_rgba=rgba,
            gain_db=linear_to_db_ardour(gain_lin),
            muted=muted,
            master_numbers=_parse_slavable_masters(el),
        ))
    return tuple(out)


def _parse_playlist_region_counts(root: ET.Element) -> dict[str, int]:
    pls_el = root.find("Playlists")
    if pls_el is None:
        return {}
    counts: dict[str, int] = {}
    for pl in pls_el.findall("Playlist"):
        pid = (pl.get("id") or "").strip()
        if pid:
            counts[pid] = len(pl.findall("Region"))
    return counts


def parse_ardour_xml(xml_bytes: bytes, *, is_template: bool = False) -> ArdourSession:
    """Parse and validate Ardour 7/8/9 ``.ardour`` or ``.template`` XML bytes."""
    if not xml_bytes or not xml_bytes.strip():
        raise ArdourXmlError("Ardour XML file is empty.")
    if len(xml_bytes) > MAX_ARDOUR_FILE_BYTES:
        raise ArdourXmlError(
            f"Ardour XML file exceeds the {MAX_ARDOUR_FILE_BYTES // (1024 * 1024)} MiB safety limit."
        )
    if _DTD_OR_ENTITY_RE.search(xml_bytes):
        raise ArdourXmlError("Ardour XML must not contain DTD or ENTITY declarations.")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ArdourXmlError(f"Invalid Ardour XML syntax: {exc}") from exc
    info = _parse_session_info(root, is_template=is_template)
    routes_el = root.find("Routes")
    routes = tuple(
        _parse_route(r_el, idx)
        for idx, r_el in enumerate(routes_el.findall("Route") if routes_el is not None else ())
    )
    return ArdourSession(
        info=info,
        sources=_parse_sources(root),
        routes=routes,
        route_groups=_parse_route_groups(root),
        vcas=_parse_vcas(root),
        playlist_region_counts=_parse_playlist_region_counts(root),
        root=root,
    )


def parse_ardour_file(path: str | Path) -> ArdourSession:
    """Read and parse an Ardour ``.ardour`` or ``.template`` file from disk."""
    p = Path(path)
    if p.stat().st_size > MAX_ARDOUR_FILE_BYTES:
        raise ArdourXmlError(
            f"Ardour XML file exceeds the {MAX_ARDOUR_FILE_BYTES // (1024 * 1024)} MiB safety limit."
        )
    is_tpl = p.suffix.lower() == ".template"
    return parse_ardour_xml(p.read_bytes(), is_template=is_tpl)


def verify_ardour_xml(xml_bytes: bytes, *, is_template: bool = False) -> ArdourSessionInfo:
    """Validate Ardour XML well-formedness, schema version ``>= 7000``, and non-Mixbus status."""
    return parse_ardour_xml(xml_bytes, is_template=is_template).info


def serialize_ardour_xml(root: ET.Element) -> bytes:
    """Serialize a mutated Ardour ``<Session>`` tree to UTF-8 XML bytes with declaration."""
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return body if body.endswith(b"\n") else body + b"\n"


# ── Monotonic ID Allocator ─────────────────────────────────────────────


class ArdourIdAllocator:
    """Monotonic PBD::ID allocator initialized strictly above all existing XML IDs."""

    def __init__(self, root: ET.Element) -> None:
        max_id = _xml_int(root.get("id-counter"), 1)
        for el in root.iter():
            for attr in ("id", "audio-playlist", "orig-track-id", "source-0", "source-1", "subgroup-bus"):
                val = _xml_int(el.get(attr), 0)
                if val > max_id:
                    max_id = val
        self._next_id = max_id + 1
        self.rg_counter = max(0, _xml_int(root.get("rg-counter"), 0))
        self.name_counter = max(1, _xml_int(root.get("name-counter"), 1))
        self.event_counter = max(0, _xml_int(root.get("event-counter"), 0))
        max_vca = _xml_int(root.get("vca-counter"), 1)
        vm = root.find("VCAManager")
        if vm is not None:
            for v in vm.findall("VCA"):
                max_vca = max(max_vca, _xml_int(v.get("number"), 0) + 1)
        self.vca_counter = max(1, max_vca)

    def next_id(self) -> str:
        val = self._next_id
        self._next_id += 1
        return str(val)

    def sync_to_root(self, root: ET.Element) -> None:
        root.set("id-counter", str(self._next_id))
        root.set("rg-counter", str(self.rg_counter))
        root.set("name-counter", str(self.name_counter))
        root.set("event-counter", str(self.event_counter))
        root.set("vca-counter", str(self.vca_counter))


# ── Zero-Donor Blank Session Synthesizer ───────────────────────────────


_BLANK_CONFIG_OPTIONS: tuple[tuple[str, str], ...] = (
    ("use-region-fades", "1"),
    ("use-transport-fades", "1"),
    ("use-monitor-fades", "1"),
    ("native-file-header-format", "RF64_WAV"),
    ("auto-play", "0"),
    ("auto-return", "0"),
    ("auto-input", "1"),
    ("triggerbox-overrides-disk-monitoring", "1"),
    ("cue-behavior", "FollowCues"),
    ("punch-in", "0"),
    ("punch-out", "0"),
    ("count-in", "0"),
    ("session-monitoring", ""),
    ("record-mode", "RecLayered"),
    ("draw-opaque-midi-regions", "0"),
    ("subframes-per-frame", "100"),
    ("timecode-format", "timecode_30"),
    ("minitimeline-span", "120"),
    ("raid-path", ""),
    ("audio-search-path", ""),
    ("midi-search-path", ""),
    ("track-name-number", "0"),
    ("track-name-take", "1"),
    ("take-name", "Take1"),
    ("jack-time-master", "1"),
    ("use-video-sync", "0"),
    ("video-pullup", "0"),
    ("external-sync", "0"),
    ("insert-merge-policy", "InsertMergeRelax"),
    ("timecode-offset", "0"),
    ("timecode-offset-negative", "1"),
    ("slave-timecode-offset", " 00:00:00:00"),
    ("timecode-generator-offset", " 00:00:00:00"),
    ("midi-copy-is-fork", "1"),
    ("tracks-follow-session-time", "0"),
    ("realtime-export", "0"),
    ("use-surround-master", "0"),
    ("use-video-file-fps", "0"),
    ("videotimeline-pullup", "1"),
    ("wave-amplitude-zoom", "0"),
    ("wave-zoom-factor", "2"),
    ("show-summary", "1"),
    ("show-vertical-summary", "0"),
    ("show-group-tabs", "1"),
    ("show-region-fades", "1"),
    ("show-master-bus-comment-on-load", "0"),
    ("default-time-domain", "BeatTime"),
)


def _ardour_native_data_format(bit_depth: int, is_float: bool) -> str:
    if is_float or bit_depth >= 32:
        return "FormatFloat"
    if bit_depth <= 16:
        return "FormatInt16"
    return "FormatInt24"


def _add_pannable_xml(parent: ET.Element, alloc: ArdourIdAllocator, *, pan_width: str = "0") -> None:
    pan = ET.SubElement(parent, "Pannable")
    pan_ctrls = [
        ("pan-azimuth", "0.5"),
        ("pan-width", pan_width),
        ("pan-elevation", "0"),
        ("pan-frontback", "0"),
        ("pan-lfe", "0"),
    ]
    for cname, cval in pan_ctrls:
        ET.SubElement(pan, "Controllable", {"name": cname, "id": alloc.next_id(), "flags": "", "value": cval})
    auto = ET.SubElement(pan, "Automation")
    for cname in ("pan-azimuth", "pan-elevation", "pan-width", "pan-frontback", "pan-lfe"):
        ET.SubElement(
            auto,
            "AutomationList",
            {
                "automation-id": cname,
                "id": alloc.next_id(),
                "interpolation-style": "Linear",
                "time-domain": "AudioTime",
                "state": "Off",
            },
        )


def _build_master_route_xml(alloc: ArdourIdAllocator) -> ET.Element:
    r_id = alloc.next_id()
    route = ET.Element(
        "Route",
        {
            "version": str(DEFAULT_ARDOUR_SESSION_VERSION),
            "id": r_id,
            "name": "Master",
            "default-type": "audio",
            "strict-io": "1",
            "volume-applies-to-output": "1",
            "active": "1",
            "denormal-protection": "0",
            "meter-point": "MeterOutput",
            "disk-io-point": "DiskIOPreFader",
            "meter-type": "MeterK14",
        },
    )
    ET.SubElement(route, "PresentationInfo", {"order": "0", "flags": "MasterOut,OrderSet", "color": "0"})
    ET.SubElement(
        route, "Controllable",
        {"name": "solo", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0",
         "self-solo": "0", "soloed-by-upstream": "0", "soloed-by-downstream": "0"},
    )
    ET.SubElement(
        route, "Controllable",
        {"name": "solo-iso", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0", "solo-isolated": "0"},
    )
    ET.SubElement(
        route, "Controllable",
        {"name": "solo-safe", "id": alloc.next_id(), "flags": "Toggle", "value": "0", "solo-safe": "0"},
    )
    io_in = ET.SubElement(route, "IO", {"name": "Master", "id": alloc.next_id(), "direction": "Input", "default-type": "audio"})
    ET.SubElement(io_in, "Port", {"name": "Master/audio_in 1", "type": "audio", "direction": "Input"})
    ET.SubElement(io_in, "Port", {"name": "Master/audio_in 2", "type": "audio", "direction": "Input"})
    io_out = ET.SubElement(route, "IO", {"name": "Master", "id": alloc.next_id(), "direction": "Output", "default-type": "audio"})
    for ch_idx in (1, 2):
        p_out = ET.SubElement(io_out, "Port", {"name": f"Master/audio_out {ch_idx}", "type": "audio", "direction": "Output"})
        ET.SubElement(p_out, "ExtConnection", {"for": "JACK"})
        ET.SubElement(p_out, "ExtConnection", {"for": "JACK", "other": f"system:playback_{ch_idx}"})
    ET.SubElement(route, "MuteMaster", {"mute-point": "PostFader,Listen,Main,SurroundSend", "muted": "0"})
    ET.SubElement(route, "Controllable", {"name": "mute", "id": alloc.next_id(), "flags": "Toggle,RealTime", "value": "0"})
    ET.SubElement(route, "Controllable", {"name": "phase", "id": alloc.next_id(), "flags": "Toggle", "value": "0", "phase-invert": "00"})
    ET.SubElement(route, "Controllable", {"name": "mastervolume", "id": alloc.next_id(), "flags": "GainLike,NotAutomatable", "value": "1"})
    auto = ET.SubElement(route, "Automation")
    for aid in ("solo", "solo-iso", "solo-safe", "mute", "phase"):
        ET.SubElement(auto, "AutomationList", {
            "automation-id": aid, "id": alloc.next_id(), "interpolation-style": "Discrete",
            "time-domain": "AudioTime", "state": "Off",
        })
    _add_pannable_xml(route, alloc, pan_width="0")
    ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Polarity", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "polarity"})
    p_trim = ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Amp", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "trim"})
    t_auto = ET.SubElement(p_trim, "Automation")
    ET.SubElement(t_auto, "AutomationList", {"automation-id": "trim", "id": alloc.next_id(), "interpolation-style": "Logarithmic", "time-domain": "AudioTime", "state": "Off"})
    ET.SubElement(p_trim, "Controllable", {"name": "trimcontrol", "id": alloc.next_id(), "flags": "GainLike", "value": "1"})
    p_amp = ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "Amp", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "amp"})
    a_auto = ET.SubElement(p_amp, "Automation")
    ET.SubElement(a_auto, "AutomationList", {"automation-id": "gain", "id": alloc.next_id(), "interpolation-style": "Exponential", "time-domain": "AudioTime", "state": "Off"})
    ET.SubElement(p_amp, "Controllable", {"name": "gaincontrol", "id": alloc.next_id(), "flags": "GainLike", "value": "1"})
    p_out_proc = ET.SubElement(route, "Processor", {
        "id": alloc.next_id(), "name": "Master", "active": "1", "user-latency": "0", "use-user-latency": "0",
        "own-input": "1", "own-output": "0", "output": "Master", "type": "main-outs", "role": "Main",
    })
    ET.SubElement(p_out_proc, "PannerShell", {"bypassed": "0", "user-panner": "", "linked-to-route": "1"})
    ET.SubElement(route, "Processor", {"id": alloc.next_id(), "name": "meter-Master", "active": "1", "user-latency": "0", "use-user-latency": "0", "type": "meter"})
    ET.SubElement(route, "Slavable")
    ET.SubElement(route, "ScaleProvider", {"key-enforcement": ""})
    return route


def update_ardour_sample_format(root: ET.Element, bit_depth: int, is_float: bool) -> None:
    """Update or insert ``<Config><Option name="native-file-data-format"/>`` on *root*."""
    fmt_val = _ardour_native_data_format(bit_depth, is_float)
    cfg = root.find("Config")
    if cfg is None:
        cfg = ET.SubElement(root, "Config")
    for opt in cfg.findall("Option"):
        if (opt.get("name") or "").strip() == "native-file-data-format":
            opt.set("value", fmt_val)
            return
    ET.SubElement(cfg, "Option", {"name": "native-file-data-format", "value": fmt_val})


def build_blank_ardour_xml(
    project_name: str,
    sample_rate: int = 48000,
    *,
    bit_depth: int = 24,
    is_float: bool = False,
) -> bytes:
    """Synthesize a minimal valid Ardour 7/8/9 ``.ardour`` XML session from scratch (zero-donor)."""
    sr = int(sample_rate) if int(sample_rate) > 0 else 48000
    root = ET.Element(
        "Session",
        {
            "version": str(DEFAULT_ARDOUR_SESSION_VERSION),
            "sample-rate": str(sr),
            "name": (project_name or "session").strip() or "session",
            "uuid": str(uuid.uuid4()),
            "session-range-is-free": "1",
            "id-counter": "20",
            "rg-counter": "0",
            "name-counter": "1",
            "event-counter": "0",
            "vca-counter": "1",
        },
    )
    alloc = ArdourIdAllocator(root)
    ET.SubElement(root, "ProgramVersion", {"created-with": "Ardour 8.0", "modified-with": "Ardour 8.0"})
    ET.SubElement(root, "EngineState")
    cfg = ET.SubElement(root, "Config")
    ET.SubElement(cfg, "Option", {"name": "native-file-data-format", "value": _ardour_native_data_format(bit_depth, is_float)})
    for opt_name, opt_val in _BLANK_CONFIG_OPTIONS:
        ET.SubElement(cfg, "Option", {"name": opt_name, "value": opt_val})
    ET.SubElement(root, "Metadata")
    ET.SubElement(root, "Sources")
    ET.SubElement(root, "TriggerBindings")
    ET.SubElement(root, "Regions")
    ET.SubElement(root, "Selection")
    ET.SubElement(root, "Locations")
    ET.SubElement(root, "Bundles")
    ET.SubElement(root, "VCAManager")
    routes = ET.SubElement(root, "Routes")
    routes.append(_build_master_route_xml(alloc))
    ET.SubElement(root, "Playlists")
    ET.SubElement(root, "UnusedPlaylists")
    ET.SubElement(root, "RouteGroups")
    speakers = ET.SubElement(root, "Speakers")
    ET.SubElement(speakers, "Speaker", {"azimuth": "240", "elevation": "0", "distance": "1"})
    ET.SubElement(speakers, "Speaker", {"azimuth": "120", "elevation": "0", "distance": "1"})
    tmap = ET.SubElement(root, "TempoMap", {"superclocks-per-second": str(SUPERCLOCK_TICKS_PER_SECOND)})
    tempos = ET.SubElement(tmap, "Tempos")
    ET.SubElement(tempos, "Tempo", {
        "npm": "120", "enpm": "120", "note-type": "4", "type": "Constant",
        "locked-to-meter": "0", "continuing": "0", "active": "1",
        "sclock": "0", "quarters": "0:0", "bbt": "1|1|0", "omega": "0",
    })
    meters = ET.SubElement(tmap, "Meters")
    ET.SubElement(meters, "Meter", {"note-value": "4", "divisions-per-bar": "4", "sclock": "0", "quarters": "0:0", "bbt": "1|1|0"})
    ET.SubElement(tmap, "MusicTimes")
    ET.SubElement(root, "ControlProtocols")
    ET.SubElement(root, "IOPlugins")
    alloc.sync_to_root(root)
    return serialize_ardour_xml(root)
