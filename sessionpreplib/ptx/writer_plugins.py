"""Blob-free Pro Tools AAX plugin registry (``0x1017``) and Insert Slot (``0x2616``) builders.

Synthesizes verified ``0x1017`` plugin registry entries, structured ``0x2616``/``0x2615``/``0x2613``
insert chunks (zero binary blobs), and calibrated ``0x1038`` parameter payloads for SessionPrep's
supported Slot A gain-trim plugins (Avid ``Trim``, DMG Audio ``TrackControl``, and Process.Audio
``Protility``).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import struct
from typing import Any
import zlib

from ..signal_flow.trim_codecs import (
    PROTILITY_CLEAN_DEFAULTS,
    PROTILITY_MAX_DB,
    PROTILITY_MIN_DB,
    norm_zero,
    protility_db_to_norm,
    trackcontrol_db_to_norm,
)
from .codec import iter_top_chunks, shift_index_0002
from .models import PtxCorruptFileError, PtxValidationError, SlotATrimInfo
from .plugin_trim_reader import (
    _AVID_OFF_I32,
    SLOT_A_TRIM_SPECS,
    _avid_trim_step_to_i32,
    build_synthetic_slot_a_trim_info,
)
from .writer_index import build_index_0002_from_scratch
from .writer_primitives import build_zchunk, encode_lp_str, parse_index_0002, replace_index_0002_chunk


def find_top_chunk_offset(buf: bytes | bytearray, chunk_id: int) -> int:
    """Return the byte offset of the active (last) top-level Z-chunk *chunk_id*, or -1."""
    for ch in reversed(iter_top_chunks(bytes(buf), strict=True)):
        if ch.tag == chunk_id:
            return ch.offset
    return -1


def fourcc_to_u32(fourcc: str) -> int:
    """Convert a 4-character Latin-1 FourCC (e.g. ``'DMGA'``) into Pro Tools's ``uint32`` ID."""
    raw = fourcc.encode("latin1")
    if len(raw) != 4:
        raise PtxValidationError(f"FourCC must be 4 bytes, got {fourcc!r}")
    return int(struct.unpack(">I", raw)[0])


def build_plugin_registry_entry_1017(
    pi_name: str,
    manufacturer_id_num: int,
    product_id_num: int,
    plugin_id_num: int,
    effect_id: str,
    *,
    num_inputs: int,
    num_outputs: int,
    stem_in: int,
    stem_out: int,
    plugin_type: int = 3,
    is_stock_avid: bool = False,
    sidechain_flag: int = 0,
) -> bytes:
    """Serialize a canonical ``0x1017`` (v9) AAX plugin registry entry."""
    flags4 = b"\x00\x00\x00\x00" if is_stock_avid else b"\x01\x01\x01\x01"
    body = (
        bytes([plugin_type & 0xFF])
        + encode_lp_str(pi_name)
        + struct.pack("<III", manufacturer_id_num & 0xFFFFFFFF, product_id_num & 0xFFFFFFFF, plugin_id_num & 0xFFFFFFFF)
        + bytes([num_inputs & 0xFF, stem_in & 0xFF, num_outputs & 0xFF, stem_out & 0xFF, sidechain_flag & 0xFF, 0, 0])
        + encode_lp_str(effect_id)
        + flags4
        + struct.pack("<II", num_inputs, num_outputs)
    )
    return build_zchunk(0x1017, body, version=9)


def _aax_state_subchunk(
    mfr: bytes,
    prod: bytes,
    typ: bytes,
    chunk_4cc: bytes,
    flags: int,
    label: bytes,
    payload: bytes,
) -> bytes:
    header = struct.pack(">I", flags) + mfr + prod + typ + chunk_4cc + label.ljust(32, b"\x00")[:32]
    return struct.pack(">I", 4 + len(header) + len(payload)) + header + payload


def _wrap_1038_inner(inner: bytes) -> bytes:
    return build_zchunk(0x1038, struct.pack("<II", 1, len(inner)) + inner + b"\x00\x00\x00\x00", version=2)


def build_avid_trim_1038(step: int) -> bytes:
    """Build a canonical 93-byte Avid ``Trim`` (``Digi/Trim/TR11``) ``0x1038`` state chunk."""
    raw_i32 = _avid_trim_step_to_i32(step)
    payload = struct.pack(">iiii", raw_i32, _AVID_OFF_I32, _AVID_OFF_I32, _AVID_OFF_I32)
    return _wrap_1038_inner(_aax_state_subchunk(b"Digi", b"Trim", b"TR11", b"All ", 2, b"", payload))


def build_trackcontrol_1038(track_format: str, gain_db: float) -> bytes:
    """Build a clean DMG Audio ``TrackControl`` ``0x1038`` state chunk for Mono or Stereo."""
    if track_format not in ("Mono", "Stereo"):
        raise PtxValidationError(f"TrackControl 0x1038 only supports Mono/Stereo, got {track_format!r}")
    if not math.isfinite(gain_db):
        raise PtxValidationError(f"TrackControl gain_db must be finite, got {gain_db!r}")
    typ = b"RTMN" if track_format == "Mono" else b"RTST"
    norm = trackcontrol_db_to_norm(gain_db)
    elck_payload = b"\x01\x01\x01\x01" + b"d_2dl \x00\x00" + struct.pack(">d", norm)
    elck = _aax_state_subchunk(b"DMGA", b"TrCt", typ, b"elck", 0xFFFFFFFF, b"Complete Controls State", elck_payload)
    params: str | dict[str, float] = "default" if abs(gain_db) < 1e-6 else {"kOpGain": round(norm, 10)}
    js = {
        "presets": [{"parameters": params, "name": "-"}],
        "ab": [{"parameters": params}, {"parameters": "default"}],
        "settings": {"currentAB": 0},
        "v102": True,
    }
    dgct_payload = b"ZIP " + zlib.compress((json.dumps(js, indent="\t") + " ").encode())
    dgct = _aax_state_subchunk(b"DMGA", b"TrCt", typ, b"DGCT", 0, b"Plugin Chunk", dgct_payload)
    return _wrap_1038_inner(elck + dgct)


def build_protility_1038(track_format: str, gain_db: float) -> bytes:
    """Build a clean Process.Audio ``Protility`` ``0x1038`` state chunk for Mono or Stereo."""
    if track_format not in ("Mono", "Stereo"):
        raise PtxValidationError(f"Protility 0x1038 only supports Mono/Stereo, got {track_format!r}")
    if not math.isfinite(gain_db):
        raise PtxValidationError(f"Protility gain_db must be finite, got {gain_db!r}")
    typ = b"jcbb" if track_format == "Mono" else b"jccc"
    norm = protility_db_to_norm(gain_db)
    elck_payload = b"\x01\x01\x01\x01" + b"d_GAIN\x00\x00" + struct.pack(">d", norm)
    elck = _aax_state_subchunk(b"PrAu", b"PrTy", typ, b"elck", 0xFFFFFFFF, b"Complete Controls State", elck_payload)
    clamped = norm_zero(max(PROTILITY_MIN_DB, min(PROTILITY_MAX_DB, float(gain_db))))
    mod = "1" if abs(clamped) >= 1e-6 else "0"
    default_params = "".join(f'<PARAM id="{k}" value="{v:.1f}"/>' for k, v in PROTILITY_CLEAN_DEFAULTS.items())
    slot_a = f'<Protility><PARAM id="GAIN" value="{clamped:.1f}"/>{default_params}</Protility>'
    slot_b = f'<Protility><PARAM id="GAIN" value="0.0"/>{default_params}</Protility>'
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?> <Protility activeSlot="A" version="1">'
        f'<slotA USER_PRESET="0" PRESET_MODIFIED="{mod}" version="1">{slot_a}</slotA>'
        f'<slotB USER_PRESET="1" PRESET_MODIFIED="0" version="1">{slot_b}</slotB>'
        "</Protility>\x00"
    ).encode()
    juce = _aax_state_subchunk(b"PrAu", b"PrTy", typ, b"juce", 0, b"", b"VC2!" + struct.pack("<I", len(xml)) + xml)
    return _wrap_1038_inner(elck + juce)


def build_aax_insert_2616(
    plugin_index: int,
    state_1038: bytes | None = None,
    *,
    is_active: bool = True,
    is_bypassed: bool = False,
    sidechain_260e: bytes | None = None,
    multi_mono: bool = False,
    auto_lanes_260f: tuple[bytes, ...] | list[bytes] = (),
) -> bytes:
    """Build a 100% structured Pro Tools ``0x2616`` (or ``0x2617`` multi-mono) insert slot chunk."""
    if not (0 <= plugin_index <= 0xFFFF):
        raise PtxValidationError(f"Plugin index out of u16 range: {plugin_index!r}")
    c1038 = state_1038 if state_1038 is not None else build_zchunk(0x1038, struct.pack("<II", 0, 0), version=2)
    act = 1 if is_active else 0
    sc_260e = (
        sidechain_260e
        if sidechain_260e is not None
        else build_zchunk(
            0x260E,
            b"\xff\xff\x01\x01" + (b"\x00" * 38) + (b"\xff" * 8) + b"\x00" + (b"\xff" * 4) + b"\x00\x0c\x00\x00",
            version=9,
        )
    )
    tail_398 = (
        bytes([act, 0x00, 0xFF, 0xFF])
        + sc_260e
        + bytes([act]) + (b"\x00" * 6) + b"\x0f"
        + (b"\x00" * 55) + bytes([act]) + (b"\x00" * 3) + b"\x0f"
        + (b"\x00" * 31) + b"\x06" + (b"\x00" * 13) + b"\x06"
        + (b"\x00" * 13) + b"\x01\x00\x00" + (b"\x01" * 64) + (b"\x00" * 64)
        + b"\x10" + (b"\x00" * 33) + b"\x10" + (b"\x00" * 33)
    )
    c2613 = build_zchunk(0x2613, b"\xff\xff" + c1038 + tail_398, version=10)
    c2615 = build_zchunk(
        0x2615,
        build_zchunk(0x2626, b"", version=1) + struct.pack("<H", plugin_index) + c2613,
        version=1,
    )
    c2614 = build_zchunk(0x2614, struct.pack("<I", len(auto_lanes_260f)) + b"".join(auto_lanes_260f), version=1)
    c2616 = build_zchunk(0x2616, c2615 + bytes([1 if is_bypassed else 0]) + c2614, version=1)
    if multi_mono:
        return build_zchunk(0x2617, c2616 + b"\x02", version=1)
    return c2616


def synthetic_trim_info_and_1017(plugin_id: str, track_format: str) -> tuple[SlotATrimInfo, bytes]:
    """Return ``(SlotATrimInfo, raw_0x1017)`` for donor-free synthesis of a supported trim plugin."""
    pid = plugin_id.strip().lower()
    spec = next((s for s in SLOT_A_TRIM_SPECS if s.plugin_id == pid), None)
    if spec is None:
        raise PtxValidationError(f"Unsupported donor-free Slot A Trim plugin ID: {plugin_id!r}")
    if track_format not in ("Mono", "Stereo"):
        raise PtxValidationError(f"Donor-free Slot A Trim only supports Mono/Stereo, got {track_format!r}")
    type_4cc = spec.type_4ccs[0] if (track_format == "Mono" or len(spec.type_4ccs) == 1) else spec.type_4ccs[1]
    # Avid Trim (TR11) uses 1-in/1-out mono stem format in 0x1017 even on stereo tracks.
    ch = 1 if (pid == "trim" or track_format == "Mono") else 2
    stem = 0 if ch == 1 else 1
    entry_1017 = build_plugin_registry_entry_1017(
        spec.display_name,
        fourcc_to_u32(spec.manufacturer_4cc),
        fourcc_to_u32(spec.product_4cc),
        fourcc_to_u32(type_4cc),
        spec.bundle_ids[0],
        num_inputs=ch,
        num_outputs=ch,
        stem_in=stem,
        stem_out=stem,
        is_stock_avid=(spec.manufacturer_4cc == "Digi"),
    )
    info = build_synthetic_slot_a_trim_info(pid, track_format)
    return info, entry_1017


def register_1017_in_buffer(
    buf: bytearray,
    session_plugins: Sequence[Any],
    mfr: str,
    prod: str,
    typ: str,
    bundle: str,
    entry_1017: bytes,
) -> tuple[int, bool]:
    """Atomically ensure ``(mfr, prod, typ, bundle)`` exists in ``0x1018``; return ``(index, mutated)``."""
    for pinfo in session_plugins:
        if (
            pinfo.manufacturer_4cc == mfr
            and pinfo.product_4cc == prod
            and pinfo.type_4cc == typ
            and (not pinfo.bundle_id or not bundle or pinfo.bundle_id == bundle)
        ):
            return int(pinfo.index), False

    c1018_off = find_top_chunk_offset(buf, 0x1018)
    if c1018_off >= 0:
        old_sz = struct.unpack_from("<I", buf, c1018_off + 3)[0]
        c1018_end = c1018_off + 7 + old_sz
        if old_sz < 6 or c1018_off + 13 > len(buf) or c1018_end > len(buf):
            raise PtxCorruptFileError("Truncated 0x1018 plugin registry chunk.")
        old_cnt = struct.unpack_from("<I", buf, c1018_off + 9)[0]
        snapshot = bytes(buf)
        try:
            struct.pack_into("<I", buf, c1018_off + 9, old_cnt + 1)
            struct.pack_into("<I", buf, c1018_off + 3, old_sz + len(entry_1017))
            buf[c1018_end:c1018_end] = entry_1017
            shift_index_0002(buf, c1018_end, len(entry_1017))
        except Exception:
            buf[:] = snapshot
            raise
        return old_cnt, True

    ins_off = find_top_chunk_offset(buf, 0x2603)
    if ins_off < 0:
        ins_off = find_top_chunk_offset(buf, 0x2624)
    if ins_off < 0:
        raise PtxCorruptFileError("Session missing 0x2603/0x2624 mixer chunk.")
    new_1018 = build_zchunk(0x1018, struct.pack("<I", 1) + entry_1017, version=1)
    has_idx = parse_index_0002(bytes(buf)) is not None
    snapshot = bytes(buf)
    try:
        buf[ins_off:ins_off] = new_1018
        if has_idx:
            replace_index_0002_chunk(buf, build_index_0002_from_scratch(bytes(buf)))
    except Exception:
        buf[:] = snapshot
        raise
    return 0, True


def ensure_plugin_registered_1018(
    buf: bytearray,
    session: Any,
    trim_info: SlotATrimInfo,
    entry_1017: bytes,
    extra_registered: dict[tuple[str, str], int],
) -> int:
    """Ensure *trim_info*'s ``0x1017`` entry exists in ``0x1018`` and return its 0-based index."""
    key = (trim_info.fourcc, trim_info.bundle_id)
    if key in extra_registered:
        return extra_registered[key]
    mfr, prod, typ = trim_info.fourcc.split("/")
    idx, _mutated = register_1017_in_buffer(
        buf, session.plugins, mfr, prod, typ, trim_info.bundle_id, entry_1017,
    )
    extra_registered[key] = idx
    return idx
