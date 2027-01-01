"""Pure-Python VST3 ``.vstpreset`` parser/writer and DAWproject Slot 1 Trim donor helper.

Supports VST3 plugins only (VST2 is intentionally excluded as legacy).
Matches verified cross-DAW Trim plugins (DMG Audio ``TrackControl`` and Process.Audio
``Protility``) from existing ``.dawproject`` template donors, clones their exact
``<Vst3Plugin>`` XML metadata and ``.vstpreset`` state blob into Slot 1 of newly
created tracks or busses, and provides a safe gain-patching hook for calibrated
``Comp`` chunk codecs (``DGCT`` zlib-JSON and JUCE ``VC2!`` XML).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
import math
import struct
from typing import Any
import zlib

from ..signal_flow.models import TrimPluginInfo
from ..signal_flow.trim_codecs import (
    MAX_PLUGIN_PAYLOAD_BYTES,
    PROTILITY_MAX_DB,
    PROTILITY_MIN_DB,
    TRACKCONTROL_MAX_DB,
    TRACKCONTROL_MIN_DB,
    TRIM_PLUGIN_TIE_ORDER,
    decode_trackcontrol_dgct_zip,
    extract_trackcontrol_state,
    norm_zero,
    patch_protility_vc2_xml,
    patch_trackcontrol_dgct_zip,
    read_protility_vc2_state,
    trackcontrol_db_to_norm,
)

_VST3_MAGIC = b"VST3"
_VST3_LIST_MAGIC = b"List"
_VST3_HEADER_SIZE = 48
_VST3_ENTRY_SIZE = 20
_MAX_VSTPRESET_BYTES = MAX_PLUGIN_PAYLOAD_BYTES * 2


@dataclass(frozen=True)
class Vst3TrimSpec:
    """Identity and gain range for a supported VST3 Slot 1 Trim plugin."""

    plugin_id: str
    display_name: str
    name_tokens: tuple[str, ...]
    vendor_tokens: tuple[str, ...]
    min_db: float
    max_db: float
    device_ids: tuple[str, ...] = ()


VST3_TRIM_SPECS: tuple[Vst3TrimSpec, ...] = (
    Vst3TrimSpec(
        plugin_id="trackcontrol",
        display_name="TrackControl",
        name_tokens=("trackcontrol",),
        vendor_tokens=("dmg audio", "dmgaudio", "dmga"),
        min_db=TRACKCONTROL_MIN_DB,
        max_db=TRACKCONTROL_MAX_DB,
        device_ids=("56534544475443547261636B436F6E74",),
    ),
    Vst3TrimSpec(
        plugin_id="protility",
        display_name="Protility",
        name_tokens=("protility",),
        vendor_tokens=("process.audio", "process audio", "prau"),
        min_db=PROTILITY_MIN_DB,
        max_db=PROTILITY_MAX_DB,
        device_ids=("ABCDEF019182FAEB5072417550725479",),
    ),
)


@dataclass(frozen=True)
class VstPresetChunk:
    """One named binary chunk (e.g. ``b'Comp'``, ``b'Cont'``, ``b'Info'``) inside a ``.vstpreset``."""

    chunk_id: bytes
    data: bytes


@dataclass(frozen=True)
class VstPresetData:
    """Parsed Steinberg ``.vstpreset`` binary container."""

    version: int
    class_id: str
    chunks: tuple[VstPresetChunk, ...]


@dataclass(frozen=True)
class Vst3TrimDonor:
    """VST3 Trim plugin template donor extracted from a ``.dawproject`` archive."""

    plugin_id: str
    plugin_name: str
    device_id: str
    device_vendor: str
    plugin_version: str
    device_role: str
    track_format: str
    state_path: str
    state_bytes: bytes | None
    trim_info: TrimPluginInfo
    source_channel_id: str
    source_index: int = 0
    device_name: str = ""
    is_calibrated: bool = False
    has_valid_state: bool = False


def _local_tag(tag: Any) -> str:
    text = str(tag or "")
    return text.rsplit("}", 1)[-1] if "}" in text else text


def parse_vstpreset(raw: bytes) -> VstPresetData:
    """Parse a Steinberg ``.vstpreset`` binary stream, raising ``ValueError`` on malformed input."""
    if len(raw) < _VST3_HEADER_SIZE or len(raw) > _MAX_VSTPRESET_BYTES:
        raise ValueError("Invalid .vstpreset size.")
    if raw[:4] != _VST3_MAGIC:
        raise ValueError("Missing 'VST3' magic header in .vstpreset.")
    version = struct.unpack_from("<i", raw, 4)[0]
    try:
        class_id = raw[8:40].decode("ascii").rstrip("\x00 ")
    except UnicodeDecodeError as exc:
        raise ValueError("Non-ASCII VST3 class ID in .vstpreset header.") from exc
    list_offset = struct.unpack_from("<q", raw, 40)[0]
    if list_offset < _VST3_HEADER_SIZE or list_offset + 8 > len(raw):
        raise ValueError("VST3 chunk list offset out of bounds.")
    if raw[list_offset : list_offset + 4] != _VST3_LIST_MAGIC:
        raise ValueError("Missing 'List' chunk directory in .vstpreset.")
    count = struct.unpack_from("<i", raw, list_offset + 4)[0]
    if count < 0 or list_offset + 8 + count * _VST3_ENTRY_SIZE > len(raw):
        raise ValueError("VST3 chunk list entry count out of bounds.")
    chunks: list[VstPresetChunk] = []
    pos = list_offset + 8
    total_chunk_bytes = 0
    for _ in range(count):
        cid = raw[pos : pos + 4]
        offset, length = struct.unpack_from("<qq", raw, pos + 4)
        pos += _VST3_ENTRY_SIZE
        if offset < _VST3_HEADER_SIZE or length < 0 or offset + length > len(raw):
            raise ValueError(f"VST3 chunk {cid!r} bounds out of range.")
        total_chunk_bytes += length
        if total_chunk_bytes > _MAX_VSTPRESET_BYTES:
            raise ValueError("VST3 preset cumulative chunk size exceeds limit.")
        chunks.append(VstPresetChunk(chunk_id=cid, data=raw[offset : offset + length]))
    return VstPresetData(version=version, class_id=class_id, chunks=tuple(chunks))


def build_vstpreset(preset: VstPresetData) -> bytes:
    """Serialize *preset* into a valid Steinberg ``.vstpreset`` binary stream."""
    cid_bytes = preset.class_id.encode("ascii")[:32].ljust(32, b"\x00")
    data_parts: list[bytes] = []
    entries: list[tuple[bytes, int, int]] = []
    cursor = _VST3_HEADER_SIZE
    for ch in preset.chunks:
        if len(ch.chunk_id) != 4:
            raise ValueError(f"VST3 chunk ID must be 4 bytes, got {ch.chunk_id!r}.")
        entries.append((ch.chunk_id, cursor, len(ch.data)))
        data_parts.append(ch.data)
        cursor += len(ch.data)
    header = _VST3_MAGIC + struct.pack("<i", preset.version) + cid_bytes + struct.pack("<q", cursor)
    list_hdr = _VST3_LIST_MAGIC + struct.pack("<i", len(entries))
    list_body = b"".join(cid + struct.pack("<qq", off, ln) for cid, off, ln in entries)
    return header + b"".join(data_parts) + list_hdr + list_body


def extract_vstpreset_chunk(preset: VstPresetData, chunk_id: bytes = b"Comp") -> bytes | None:
    """Return payload bytes for *chunk_id* (default ``b'Comp'``), or ``None`` if absent."""
    for ch in preset.chunks:
        if ch.chunk_id == chunk_id:
            return ch.data
    return None


def replace_vstpreset_chunk(preset: VstPresetData, chunk_id: bytes, new_data: bytes) -> VstPresetData:
    """Return a copy of *preset* with *chunk_id* replaced by *new_data* (raises if absent)."""
    replaced = False
    out: list[VstPresetChunk] = []
    for ch in preset.chunks:
        if ch.chunk_id == chunk_id and not replaced:
            out.append(VstPresetChunk(chunk_id=chunk_id, data=new_data))
            replaced = True
        else:
            out.append(ch)
    if not replaced:
        raise ValueError(f"VST3 preset missing required {chunk_id!r} chunk.")
    return VstPresetData(version=preset.version, class_id=preset.class_id, chunks=tuple(out))


def _normalize_device_id(device_id: str) -> str:
    return (device_id or "").replace("-", "").strip().upper()


def match_vst3_trim_spec(
    device_name: str,
    device_vendor: str = "",
    *,
    device_id: str = "",
) -> Vst3TrimSpec | None:
    """Match a ``<Vst3Plugin>`` by verified VST3 class ID or known Trim plugin name and vendor."""
    norm_id = _normalize_device_id(device_id)
    if norm_id:
        for spec in VST3_TRIM_SPECS:
            if any(_normalize_device_id(cid) == norm_id for cid in spec.device_ids):
                return spec
    name_low = (device_name or "").strip().lower()
    if not name_low:
        return None
    vendor_low = (device_vendor or "").strip().lower()
    for spec in VST3_TRIM_SPECS:
        if any(tok in name_low for tok in spec.name_tokens):
            if not vendor_low or any(v in vendor_low for v in spec.vendor_tokens):
                return spec
    return None


def _has_trailing_zlib_bytes(compressed: bytes) -> bool:
    """Return True when *compressed* is malformed or has unexpected bytes trailing the zlib stream."""
    decomp = zlib.decompressobj()
    try:
        out = decomp.decompress(compressed, MAX_PLUGIN_PAYLOAD_BYTES + 1)
    except zlib.error:
        return True
    if len(out) > MAX_PLUGIN_PAYLOAD_BYTES or not decomp.eof:
        return True
    return bool(decomp.unused_data)


def _find_trackcontrol_zip_offset(comp_data: bytes) -> int:
    """Locate ``b'ZIP '`` in raw VST3 TrackControl ``Comp`` chunks (offset 0) or ``DGCT``-wrapped blobs."""
    if comp_data.startswith(b"ZIP "):
        return 0
    dgct = comp_data.find(b"DGCT")
    return comp_data.find(b"ZIP ", dgct) if dgct != -1 else -1


def _decode_comp_trim_state(plugin_id: str, comp_data: bytes) -> tuple[float, bool, bool] | None:
    """Inspect a VST3 ``Comp`` chunk for TrackControl (raw/DGCT ``ZIP ``) or Protility (``VC2!`` XML).

    Returns ``(gain_db, is_clean, state_is_bypassed)`` or ``None`` if unrecognized/uncalibrated.
    """
    if plugin_id == "trackcontrol":
        zpos = _find_trackcontrol_zip_offset(comp_data)
        if zpos != -1 and zpos + 4 < len(comp_data):
            zslice = comp_data[zpos + 4 :]
            if _has_trailing_zlib_bytes(zslice):
                return None
            try:
                js, _trailing = decode_trackcontrol_dgct_zip(zslice)
                return extract_trackcontrol_state(js)
            except Exception:
                return None
    elif plugin_id == "protility":
        vc2 = comp_data.find(b"VC2!")
        if vc2 != -1 and vc2 + 8 <= len(comp_data):
            xml_len = struct.unpack_from("<I", comp_data, vc2 + 4)[0]
            xml_start = vc2 + 8
            if xml_start + xml_len <= len(comp_data):
                return read_protility_vc2_state(comp_data[xml_start : xml_start + xml_len])
    return None


def patch_vst3_trim_preset(raw_preset: bytes, plugin_id: str, gain_db: float) -> bytes | None:
    """Patch a calibrated VST3 ``.vstpreset`` ``Comp`` chunk to *gain_db*, or return ``None`` if uncalibrated."""
    if isinstance(gain_db, bool) or not math.isfinite(float(gain_db)):
        raise ValueError(f"Non-finite VST3 Trim gain: {gain_db!r}")
    preset = parse_vstpreset(raw_preset)
    comp = extract_vstpreset_chunk(preset, b"Comp")
    if comp is None:
        return None
    if plugin_id == "trackcontrol":
        zpos = _find_trackcontrol_zip_offset(comp)
        if zpos == -1 or zpos + 4 >= len(comp):
            return None
        zslice = comp[zpos + 4 :]
        if _has_trailing_zlib_bytes(zslice):
            return None
        try:
            new_zip, _norm = patch_trackcontrol_dgct_zip(zslice, gain_db)
        except (ValueError, zlib.error, UnicodeDecodeError):
            return None
        new_comp = comp[: zpos + 4] + new_zip
        return build_vstpreset(replace_vstpreset_chunk(preset, b"Comp", new_comp))
    if plugin_id == "protility":
        vc2 = comp.find(b"VC2!")
        if vc2 == -1 or vc2 + 8 > len(comp):
            return None
        old_len = struct.unpack_from("<I", comp, vc2 + 4)[0]
        xml_start = vc2 + 8
        if xml_start + old_len > len(comp):
            return None
        new_xml = patch_protility_vc2_xml(comp[xml_start : xml_start + old_len], gain_db)
        new_comp = comp[: vc2 + 4] + struct.pack("<I", len(new_xml)) + new_xml + comp[xml_start + old_len :]
        return build_vstpreset(replace_vstpreset_chunk(preset, b"Comp", new_comp))
    return None


@dataclass(frozen=True)
class _StateInspection:
    """Decoded inspection result for a ``<Vst3Plugin><State/>`` preset blob."""

    state_path: str
    state_bytes: bytes | None
    gain_db: float = 0.0
    is_clean: bool = False
    is_bypassed: bool = False
    is_calibrated: bool = False
    has_valid_state: bool = True


def _xml_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    low = val.strip().lower()
    if low in ("true", "1"):
        return True
    if low in ("false", "0"):
        return False
    return default


def _inspect_state_blob(
    state_el: Any,
    plugin_id: str,
    read_member: Callable[[str], bytes | None],
) -> _StateInspection:
    """Inspect a ``<State>`` XML node and its embedded ``.vstpreset`` ``Comp`` chunk."""
    if state_el is None:
        return _StateInspection("", None, has_valid_state=True)
    state_path = str(state_el.get("path") or "").strip()
    if _xml_bool(state_el.get("external"), False):
        return _StateInspection(state_path, None, has_valid_state=False)
    raw_blob = read_member(state_path) if state_path else None
    if raw_blob is None:
        return _StateInspection(state_path, None, has_valid_state=False)
    try:
        preset = parse_vstpreset(raw_blob)
    except ValueError:
        return _StateInspection(state_path, None, has_valid_state=False)
    comp = extract_vstpreset_chunk(preset, b"Comp")
    decoded = _decode_comp_trim_state(plugin_id, comp) if comp is not None else None
    if decoded is not None:
        return _StateInspection(
            state_path=state_path,
            state_bytes=raw_blob,
            gain_db=decoded[0],
            is_clean=decoded[1],
            is_bypassed=decoded[2],
            is_calibrated=True,
            has_valid_state=True,
        )
    return _StateInspection(state_path, raw_blob, has_valid_state=True)


def inspect_vst3_slot1_trim(
    device_elem: Any,
    read_member: Callable[[str], bytes | None],
    *,
    track_format: str = "Stereo",
    source_channel_id: str = "",
    source_index: int = 0,
) -> Vst3TrimDonor | None:
    """Validate a Slot 1 ``<Vst3Plugin>`` XML node as a supported Trim plugin (VST3 only)."""
    if not isinstance(getattr(device_elem, "tag", None), str):
        return None
    if _local_tag(device_elem.tag) != "Vst3Plugin":
        return None
    orig_dev_name = str(device_elem.get("deviceName") or "").strip()
    dev_name = orig_dev_name or str(device_elem.get("name") or "")
    dev_vendor = str(device_elem.get("deviceVendor") or "")
    device_id = str(device_elem.get("deviceID") or "").strip()
    spec = match_vst3_trim_spec(dev_name, dev_vendor, device_id=device_id)
    if spec is None:
        return None
    is_loaded = _xml_bool(device_elem.get("loaded"), True)
    enabled_el = device_elem.find("Enabled")
    is_enabled = _xml_bool(enabled_el.get("value"), True) if enabled_el is not None else True

    state = _inspect_state_blob(device_elem.find("State"), spec.plugin_id, read_member)
    is_bypassed = (not is_enabled) or state.is_bypassed
    is_clean = bool(device_id) and state.is_calibrated and state.is_clean
    trim_info = TrimPluginInfo(
        plugin_id=spec.plugin_id,
        plugin_name=spec.display_name,
        gain_db=state.gain_db,
        min_db=spec.min_db,
        max_db=spec.max_db,
        is_active=is_loaded and not is_bypassed,
        is_bypassed=is_bypassed,
        is_clean_donor=is_clean,
        precision_decimals=1,
    )
    return Vst3TrimDonor(
        plugin_id=spec.plugin_id,
        plugin_name=spec.display_name,
        device_id=device_id,
        device_vendor=dev_vendor,
        plugin_version=str(device_elem.get("pluginVersion") or ""),
        device_role=str(device_elem.get("deviceRole") or "audioFX"),
        track_format=track_format,
        state_path=state.state_path,
        state_bytes=state.state_bytes,
        trim_info=trim_info,
        source_channel_id=source_channel_id,
        source_index=source_index,
        device_name=orig_dev_name or spec.display_name,
        is_calibrated=state.is_calibrated,
        has_valid_state=state.has_valid_state,
    )


_TRACKCONTROL_VST3_CLASS_ID = "56534544475443547261636B436F6E74"
_PROTILITY_VST3_CLASS_ID = "ABCDEF019182FAEB5072417550725479"
_JUCE_PRIVATE_DATA_TRAILER = (b"\x00" * 17) + b"JUCEPrivateData"
_PROTILITY_VST3_XML_TEMPLATE = (
    '<?xml version="1.0" encoding="UTF-8"?> '
    '<Protility USER_PRESET="0" PRESET_MODIFIED="{modified}" version="1">'
    '<HIDDEN><PARAM id="BALANCE_LAW" value="0"/><PARAM id="PAN_LAW" value="1"/></HIDDEN>'
    '<Protility>'
    '<PARAM id="BASS_MONO_ENABLED" value="0.0"/><PARAM id="BASS_MONO_FREQ" value="10.0"/>'
    '<PARAM id="DUAL_PAN_L" value="-100.0"/><PARAM id="DUAL_PAN_R" value="100.0"/>'
    '<PARAM id="GAIN" value="{gain}"/><PARAM id="GAIN_L" value="0.0"/>'
    '<PARAM id="GAIN_MODE" value="0.0"/><PARAM id="GAIN_R" value="0.0"/>'
    '<PARAM id="HP_ENABLED" value="0.0"/><PARAM id="HP_FREQ" value="10.0"/>'
    '<PARAM id="HP_SLOPE" value="1.0"/><PARAM id="MID_GAIN" value="100.0"/>'
    '<PARAM id="MONO_MODE" value="0.0"/><PARAM id="PAN" value="0.0"/>'
    '<PARAM id="PAN_MODE" value="0.0"/><PARAM id="PHASE_INVERT_L" value="0.0"/>'
    '<PARAM id="PHASE_INVERT_LINK" value="1.0"/><PARAM id="PHASE_INVERT_R" value="0.0"/>'
    '<PARAM id="PHASE_SHIFT" value="10.0"/><PARAM id="PHASE_SHIFT_ENABLED" value="0.0"/>'
    '<PARAM id="SIDE_GAIN" value="100.0"/><PARAM id="STEREO_MODE" value="0.0"/>'
    '<PARAM id="TIMING_ENABLED" value="0.0"/><PARAM id="TIMING_LINK" value="1.0"/>'
    '<PARAM id="TIMING_MS_L" value="0.0"/><PARAM id="TIMING_MS_R" value="0.0"/>'
    '<PARAM id="TIMING_SAMPLES_L" value="0.0"/><PARAM id="TIMING_SAMPLES_R" value="0.0"/>'
    '<PARAM id="TIMING_TYPE" value="0.0"/><PARAM id="TRIM" value="100.0"/>'
    '<PARAM id="WIDTH" value="100.0"/><PARAM id="WIDTH_ENABLED" value="1.0"/>'
    '<PARAM id="WIDTH_MODE" value="0.0"/>'
    '</Protility>'
    '<NOT_IN_PRESETS><PARAM id="BYPASS" value="0.0"/></NOT_IN_PRESETS>'
    '<NOT_IN_PRESETS_HIDDEN><PARAM id="MID_SIDE_MODE" value="0"/></NOT_IN_PRESETS_HIDDEN>'
    '</Protility>'
)


def synthesize_trackcontrol_vstpreset(gain_db: float = 0.0) -> bytes:
    """Synthesize a cross-DAW verified DMG Audio TrackControl VST3 ``.vstpreset`` blob."""
    if isinstance(gain_db, bool) or not math.isfinite(float(gain_db)):
        raise ValueError(f"Non-finite TrackControl gain: {gain_db!r}")
    clamped = max(TRACKCONTROL_MIN_DB, min(TRACKCONTROL_MAX_DB, float(gain_db)))
    params: Any = "default" if abs(clamped) < 1e-9 else {"kOpGain": round(trackcontrol_db_to_norm(clamped), 10)}
    obj = {
        "presets": [{"parameters": params, "name": "-"}],
        "ab": [{"parameters": params}],
        "settings": {
            "uimode": 0,
            "zoomState": 0,
            "freeWidth": 559,
            "freeHeight": 480,
            "grZoomed": False,
            "currentAB": 0,
            "lastAB": 1,
        },
        "v102": True,
    }
    comp = b"ZIP " + zlib.compress(json.dumps(obj, indent="\t", allow_nan=False).encode() + b"\x00")
    preset = VstPresetData(
        version=1,
        class_id=_TRACKCONTROL_VST3_CLASS_ID,
        chunks=(VstPresetChunk(b"Comp", comp), VstPresetChunk(b"Cont", b"")),
    )
    return build_vstpreset(preset)


def synthesize_protility_vstpreset(gain_db: float = 0.0) -> bytes:
    """Synthesize a cross-DAW verified Process.Audio Protility VST3 ``.vstpreset`` blob."""
    if isinstance(gain_db, bool) or not math.isfinite(float(gain_db)):
        raise ValueError(f"Non-finite Protility gain: {gain_db!r}")
    clamped = norm_zero(round(max(PROTILITY_MIN_DB, min(PROTILITY_MAX_DB, float(gain_db))), 1))
    modified = "1" if abs(clamped) >= 1e-9 else "0"
    xml_bytes = _PROTILITY_VST3_XML_TEMPLATE.format(modified=modified, gain=f"{clamped:.1f}").encode()
    comp = b"VC2!" + struct.pack("<I", len(xml_bytes)) + xml_bytes + _JUCE_PRIVATE_DATA_TRAILER
    preset = VstPresetData(
        version=1,
        class_id=_PROTILITY_VST3_CLASS_ID,
        chunks=(VstPresetChunk(b"Comp", comp), VstPresetChunk(b"Cont", b"")),
    )
    return build_vstpreset(preset)


def synthesize_vst3_trim_donor(plugin_id: str, track_format: str = "Stereo") -> Vst3TrimDonor | None:
    """Create a synthetic calibrated VST3 Trim donor for explicit ``trackcontrol`` or ``protility`` choices."""
    pid = (plugin_id or "").strip().lower()
    spec = next((s for s in VST3_TRIM_SPECS if s.plugin_id == pid), None)
    if spec is None or not spec.device_ids:
        return None
    if pid == "trackcontrol":
        state_bytes = synthesize_trackcontrol_vstpreset(0.0)
    elif pid == "protility":
        state_bytes = synthesize_protility_vstpreset(0.0)
    else:
        return None
    trim_info = TrimPluginInfo(
        plugin_id=spec.plugin_id,
        plugin_name=spec.display_name,
        gain_db=0.0,
        min_db=spec.min_db,
        max_db=spec.max_db,
        is_active=True,
        is_bypassed=False,
        is_clean_donor=True,
        precision_decimals=1,
    )
    return Vst3TrimDonor(
        plugin_id=spec.plugin_id,
        plugin_name=spec.display_name,
        device_id=spec.device_ids[0],
        device_vendor="",
        plugin_version="",
        device_role="audioFX",
        track_format=track_format,
        state_path="",
        state_bytes=state_bytes,
        trim_info=trim_info,
        source_channel_id="",
        source_index=-1,
        device_name=spec.display_name,
        is_calibrated=True,
        has_valid_state=True,
    )


def resolve_vst3_trim_donor(
    donors: Iterable[Vst3TrimDonor],
    track_format: str,
    *,
    require_calibrated: bool = False,
    preferred_plugin_id: str = "auto",
    allow_synthesize: bool = True,
) -> Vst3TrimDonor | None:
    """Select a template VST3 donor, falling back to verified synthesis (TrackControl for ``auto``)."""
    chosen = select_vst3_trim_donor(
        donors,
        track_format,
        require_calibrated=require_calibrated,
        preferred_plugin_id=preferred_plugin_id,
    )
    if chosen is not None or not allow_synthesize:
        return chosen
    pref = (preferred_plugin_id or "auto").strip().lower()
    synth_pid = "trackcontrol" if pref == "auto" else pref
    return synthesize_vst3_trim_donor(synth_pid, track_format)


def has_calibrated_vst3_trim_donor(
    donors: Iterable[Vst3TrimDonor],
    *,
    preferred_plugin_id: str = "auto",
    allow_synthesize: bool = True,
) -> bool:
    """Return True when a verified clean, calibrated VST3 Trim donor (or explicit synth) is available."""
    return resolve_vst3_trim_donor(
        donors,
        "Stereo",
        require_calibrated=True,
        preferred_plugin_id=preferred_plugin_id,
        allow_synthesize=allow_synthesize,
    ) is not None


def select_vst3_trim_donor(
    donors: Iterable[Vst3TrimDonor],
    track_format: str,
    *,
    require_calibrated: bool = False,
    preferred_plugin_id: str = "auto",
) -> Vst3TrimDonor | None:
    """Select the cleanest VST3 Trim donor, preferring *track_format* then channel-agnostic fallback.

    When *preferred_plugin_id* is not ``'auto'``, strictly restricts candidates to that plugin ID.
    When *require_calibrated* is ``True``, only verified clean calibrated donors are eligible.
    When ``False`` (Phase 1 unity insert), verified clean donors are preferred and uncalibrated
    valid-state template donors serve as a fallback (dirty calibrated donors remain excluded).
    """
    pref = (preferred_plugin_id or "auto").strip().lower()
    all_donors = list(donors)
    eligible = [
        d for d in all_donors
        if d.device_id and d.has_valid_state
        and (pref == "auto" or d.plugin_id == pref)
        and (
            (d.is_calibrated and d.trim_info.is_clean_donor)
            if require_calibrated
            else (d.trim_info.is_clean_donor if d.is_calibrated else True)
        )
    ]
    if not eligible:
        return None
    counts: dict[str, int] = {}
    for d in all_donors:
        counts[d.plugin_id] = counts.get(d.plugin_id, 0) + 1
    avail_pids = {d.plugin_id for d in eligible}
    best_pid = min(
        avail_pids,
        key=lambda pid: (-counts.get(pid, 0), TRIM_PLUGIN_TIE_ORDER.get(pid, 99), pid),
    )
    matching = [d for d in eligible if d.plugin_id == best_pid]
    matching.sort(
        key=lambda d: (
            not d.is_calibrated,
            d.track_format != track_format,
            d.state_bytes is None,
            d.trim_info.is_bypassed,
            abs(d.trim_info.gain_db) >= 0.05,
            d.source_index,
        )
    )
    return matching[0]


def allocate_plugin_state_path(
    plugin_id: str,
    used_members: set[str],
    counter: list[int],
) -> str:
    """Allocate a unique ``plugins/<plugin_id>_<N>.vstpreset`` archive path."""
    while True:
        counter[0] += 1
        candidate = f"plugins/{plugin_id}_{counter[0]}.vstpreset"
        if candidate.lower() not in used_members:
            used_members.add(candidate.lower())
            return candidate


def insert_vst3_trim_slot1_xml(
    channel_elem: Any,
    donor: Vst3TrimDonor,
    *,
    make_element: Callable[..., Any],
    next_xml_id: Callable[[], str],
    used_members: set[str],
    state_counter: list[int],
    extra_archive_blobs: dict[str, bytes],
    apply_gain_db: float | None = None,
) -> dict[str, Any]:
    """Insert a cloned VST3 Trim ``<Vst3Plugin>`` into Slot 1 of *channel_elem* (XSD-ordered).

    When *apply_gain_db* is ``None``, writes the pristine donor ``.vstpreset`` unchanged when it is
    already an active unity (``0.0 dB``) preset, or resets calibrated bypassed / non-zero donors to
    active ``0.0 dB`` unity so fresh tracks never inherit a bypassed or pre-gained state.
    """
    if apply_gain_db is not None and (isinstance(apply_gain_db, bool) or not math.isfinite(float(apply_gain_db))):
        raise ValueError(f"Non-finite VST3 Trim gain: {apply_gain_db!r}")
    devices_el = channel_elem.find("Devices")
    if devices_el is None:
        devices_el = make_element("Devices")
        channel_elem.insert(0, devices_el)

    attrs: dict[str, str] = {
        "id": next_xml_id(),
        "name": donor.plugin_name,
        "deviceID": donor.device_id,
        "deviceName": donor.device_name or donor.plugin_name,
        "deviceRole": donor.device_role or "audioFX",
        "loaded": "true",
    }
    if donor.device_vendor:
        attrs["deviceVendor"] = donor.device_vendor
    if donor.plugin_version:
        attrs["pluginVersion"] = donor.plugin_version

    plugin_el = make_element("Vst3Plugin", attrs)
    enabled_el = make_element("Enabled", {"id": next_xml_id(), "value": "true"})
    plugin_el.append(enabled_el)

    patched_gain = False
    state_arcname = ""
    if donor.state_bytes is not None:
        blob: bytes | None = donor.state_bytes
        if apply_gain_db is not None:
            try:
                patched = patch_vst3_trim_preset(donor.state_bytes, donor.plugin_id, apply_gain_db)
            except ValueError:
                patched, blob = None, None
            if patched is not None:
                blob = patched
                patched_gain = True
            elif donor.is_calibrated and (donor.trim_info.is_bypassed or abs(donor.trim_info.gain_db) >= 0.05):
                blob = None
        elif donor.is_calibrated and (donor.trim_info.is_bypassed or abs(donor.trim_info.gain_db) >= 0.05):
            try:
                blob = patch_vst3_trim_preset(donor.state_bytes, donor.plugin_id, 0.0)
            except ValueError:
                blob = None
        if blob is not None:
            state_arcname = allocate_plugin_state_path(donor.plugin_id, used_members, state_counter)
            extra_archive_blobs[state_arcname] = blob
            plugin_el.append(make_element("State", {"path": state_arcname}))

    devices_el.insert(0, plugin_el)
    return {
        "plugin": donor.plugin_name,
        "device_id": donor.device_id,
        "state_path": state_arcname,
        "gain_applied": patched_gain,
        "target_db": round(float(apply_gain_db), 1) if (apply_gain_db is not None and patched_gain) else 0.0,
    }


def _first_non_eq_device(devices_el: Any) -> Any | None:
    """Return the first non-``<Equalizer>`` element inside ``<Devices>``, or ``None``."""
    return next(
        (
            el for el in devices_el
            if isinstance(getattr(el, "tag", None), str) and _local_tag(el.tag) != "Equalizer"
        ),
        None,
    )


def replace_vst3_trim_slot1_xml(
    channel_elem: Any,
    donor: Vst3TrimDonor,
    *,
    make_element: Callable[..., Any],
    next_xml_id: Callable[[], str],
    used_members: set[str],
    state_counter: list[int],
    extra_archive_blobs: dict[str, bytes],
    apply_gain_db: float,
) -> dict[str, Any]:
    """Replace an existing Slot 1 ``<Vst3Plugin>`` Trim on *channel_elem* with *donor*."""
    devices_el = channel_elem.find("Devices")
    if devices_el is not None:
        first_non_eq = _first_non_eq_device(devices_el)
        if first_non_eq is not None and _local_tag(first_non_eq.tag) == "Vst3Plugin":
            dev_name = str(first_non_eq.get("deviceName") or first_non_eq.get("name") or "")
            spec = match_vst3_trim_spec(
                dev_name,
                str(first_non_eq.get("deviceVendor") or ""),
                device_id=str(first_non_eq.get("deviceID") or ""),
            )
            if spec is not None:
                devices_el.remove(first_non_eq)
    return insert_vst3_trim_slot1_xml(
        channel_elem,
        donor,
        make_element=make_element,
        next_xml_id=next_xml_id,
        used_members=used_members,
        state_counter=state_counter,
        extra_archive_blobs=extra_archive_blobs,
        apply_gain_db=apply_gain_db,
    )


def patch_vst3_trim_slot1_xml(
    channel_elem: Any,
    target_db: float,
    read_member: Callable[[str], bytes | None],
    *,
    make_element: Callable[..., Any],
    next_xml_id: Callable[[], str],
    used_members: set[str],
    state_counter: list[int],
    extra_archive_blobs: dict[str, bytes],
) -> bool:
    """Patch an existing Slot 1 ``<Vst3Plugin>`` Trim on *channel_elem* to *target_db*.

    Allocates a fresh ``plugins/<id>_<N>.vstpreset`` member and updates ``<State path="..."/>``
    so shared template presets are never clobbered and duplicate ZIP entries cannot occur.
    """
    devices_el = channel_elem.find("Devices")
    if devices_el is None:
        return False
    plugin_el = _first_non_eq_device(devices_el)
    if plugin_el is None or _local_tag(plugin_el.tag) != "Vst3Plugin":
        return False
    dev_name = str(plugin_el.get("deviceName") or plugin_el.get("name") or "")
    spec = match_vst3_trim_spec(
        dev_name,
        str(plugin_el.get("deviceVendor") or ""),
        device_id=str(plugin_el.get("deviceID") or ""),
    )
    if spec is None:
        return False
    state_el = plugin_el.find("State")
    if state_el is None or _xml_bool(state_el.get("external"), False):
        return False
    state_path = str(state_el.get("path") or "").strip()
    raw_blob = read_member(state_path) if state_path else None
    if raw_blob is None:
        return False
    try:
        patched = patch_vst3_trim_preset(raw_blob, spec.plugin_id, target_db)
    except ValueError:
        return False
    if patched is None:
        return False
    new_arcname = allocate_plugin_state_path(spec.plugin_id, used_members, state_counter)
    extra_archive_blobs[new_arcname] = patched
    state_el.set("path", new_arcname)
    plugin_el.set("loaded", "true")
    enabled_el = plugin_el.find("Enabled")
    if enabled_el is None:
        params_el = plugin_el.find("Parameters")
        insert_idx = list(plugin_el).index(params_el) + 1 if params_el is not None else 0
        plugin_el.insert(insert_idx, make_element("Enabled", {"id": next_xml_id(), "value": "true"}))
    else:
        enabled_el.set("value", "true")
    return True
