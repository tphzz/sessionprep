"""Clean-room binary serializers for MIDI (``0x2000``/``0x2634``/``0x1058``), Clip Loops (``0x242B``),
Clip Groups (``0x262B``), and Centered/Post Crossfades (``0x262F``).

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import secrets
import struct

from .models import (
    TICKS_PER_QUARTER,
    UUID_PREFIX,
    ZERO_TICKS,
    PtxClipLoop,
    PtxMidiControlLane,
    PtxMidiNote,
    PtxMidiSysEx,
    PtxValidationError,
)
from .writer_primitives import build_zchunk, encode_lp_str, generate_ptx_uuid

_CTRL_ORDER: dict[int, int] = {1: 0, 2: 1, 4: 2, 3: 3, 5: 4}


def _u40(val: int) -> bytes:
    if isinstance(val, bool) or not (0 <= val < (1 << 40)):
        raise PtxValidationError(f"u40 value out of range (0..2^40-1): {val}")
    return struct.pack("<Q", val)[:5]


def _min_varint_width(val: int) -> int:
    for w in (1, 2, 3, 4, 5):
        if val < (1 << (8 * w)):
            return w
    return 6


def _nibble_width(val: int) -> int:
    if val == 0:
        return 0
    if val < (1 << 24):
        return 3
    if val < (1 << 32):
        return 4
    return 5


def _require_uint(val: int, label: str, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= max_val):
        raise PtxValidationError(f"{label} must be in 0..{max_val}, got {val!r}")
    return val


def serialize_clip_loop_242b(loop: PtxClipLoop) -> bytes:
    """Serialize a ``0x242B`` (v2) clip-loop block for audio or MIDI placements."""
    _require_uint(loop.mode, "loop.mode", 0xFF)
    _require_uint(loop.bars, "loop.bars", 0xFFFF_FFFF)
    _require_uint(loop.beats, "loop.beats", 0xFFFF_FFFF)
    _require_uint(loop.ticks, "loop.ticks", 0xFFFF_FFFF)
    _require_uint(loop.count, "loop.count", 0xFFFF_FFFF)
    _require_uint(loop.trim_samples, "loop.trim_samples", (1 << 56) - 1)
    _require_uint(loop.iteration_samples, "loop.iteration_samples", (1 << 56) - 1)
    u_flag = 0x40 if loop.is_ticks else 0x00
    body = (
        bytes([loop.mode & 0xFF])
        + (b"\x00" * 10)
        + struct.pack("<IIIII", loop.bars, loop.beats, loop.ticks, 0, loop.count)
        + struct.pack("<Q", loop.trim_samples)[:7] + bytes([u_flag])
        + struct.pack("<Q", loop.iteration_samples)[:7] + bytes([u_flag])
        + (b"\x00" * 10)
    )
    return build_zchunk(0x242B, body, version=2)


def _encode_mdnlb(notes: Sequence[PtxMidiNote], base: int) -> bytes:
    n = len(notes)
    s1 = bytearray()
    s2 = bytearray()
    for note in notes:
        pitch = _require_uint(note.pitch, "MIDI note pitch", 127)
        vel = _require_uint(note.velocity, "MIDI note velocity", 127)
        tick = _require_uint(note.tick, "MIDI note tick", (1 << 40) - 1)
        dur = _require_uint(note.duration_ticks, "MIDI note duration_ticks", (1 << 40) - 1)
        s1.extend(_u40(base + tick))
        s1.extend(bytes([0x00, 0x00, 0x40, pitch & 0x7F]))
        s1.extend(_u40(max(1, dur)))
        s1.extend(bytes([0x00, 0x00, 0x40, vel & 0x7F, 64]))
        s1.extend(struct.pack("<dd", 2.0, 2.0))
        s2.append(pitch & 0x7F)
        s2.extend(_u40(max(1, dur)))
        s2.extend(bytes([0x00, 0x00, 0x40, vel & 0x7F, 64]))
    nlb_body = (
        struct.pack("<I", n) + bytes(s1)
        + struct.pack("<II", n, 11) + bytes(s2)
        + struct.pack("<I", n) + b"\x03\x00\x12\x00\x00\x00" + (b"\x00" * (18 * n))
    )
    return b"MdNLB\x03\x00" + struct.pack("<I", len(nlb_body)) + nlb_body


def _encode_mdcds_all(control_lanes: Sequence[PtxMidiControlLane], base: int) -> bytes:
    sorted_lanes = sorted(control_lanes, key=lambda c: (_CTRL_ORDER.get(c.lane_type_code, 9), c.controller_number))
    sets = bytearray()
    for lane in sorted_lanes:
        cd = bytearray(struct.pack("<I", len(lane.events)))
        for ev in lane.events:
            tick = _require_uint(ev.tick, "MIDI control event tick", (1 << 40) - 1)
            if isinstance(ev.value, bool) or not isinstance(ev.value, int):
                raise PtxValidationError(f"MIDI control event value must be an int, got {ev.value!r}")
            ival = ev.value
            if not (-0x8000_0000 <= ival <= 0x7FFF_FFFF):
                raise PtxValidationError(f"MIDI control event value out of i32 range: {ival}")
            cd.extend(_u40(base + tick))
            cd.extend(b"\x00\x00\x40")
            cd.extend(struct.pack("<i", ival))
        ss = bytes([lane.lane_type_code & 0xFF, lane.controller_number & 0xFF, 0, 0, 0, 0, 0, 0xFF, 0xFF]) + (b"\x00" * 16)
        cds_body = (
            b"Mdss\x01\x00" + struct.pack("<I", len(ss)) + ss
            + b"MdCD\x01\x00" + struct.pack("<I", len(cd)) + bytes(cd)
        )
        sets.extend(b"MdCDS\x02\x00" + struct.pack("<I", len(cds_body)) + cds_body)
    return struct.pack("<I", len(sorted_lanes)) + bytes(sets)


def _encode_mdtel(sysex: Sequence[PtxMidiSysEx], base: int) -> bytes:
    tel = bytearray(struct.pack("<I", len(sysex)))
    for sx in sysex:
        tick = _require_uint(sx.tick, "MIDI SysEx tick", (1 << 40) - 1)
        pay = bytes(sx.data)
        tel.extend(_u40(base + tick))
        tel.extend(b"\x00\x00\x40\x01\x00")
        tel.extend(struct.pack("<I", len(pay) + 5))
        tel.append(0x00)
        tel.extend(struct.pack("<I", len(pay)))
        tel.extend(pay)
    return (
        b"MdES\x01\x00" + struct.pack("<I", 11 + len(tel))
        + b"MdTEL\x01\x00" + struct.pack("<I", len(tel)) + bytes(tel)
    )


def serialize_midi_chunk_2000(
    notes: Sequence[PtxMidiNote] = (),
    control_lanes: Sequence[PtxMidiControlLane] = (),
    sysex: Sequence[PtxMidiSysEx] = (),
    *,
    chunk_id8: bytes | None = None,
    plain: bool = False,
) -> bytes:
    """Serialize one ``MdChun`` record (notes, PB/CC/Prog+Bank/AT, SysEx) for ``0x2000``."""
    base = 0 if plain else ZERO_TICKS
    cid8 = chunk_id8 if chunk_id8 is not None else secrets.token_bytes(8)
    if len(cid8) != 8:
        raise PtxValidationError(f"chunk_id8 must be 8 bytes, got {len(cid8)}")
    body = (
        _encode_mdnlb(notes, base)
        + _encode_mdcds_all(control_lanes, base)
        + _encode_mdtel(sysex, base)
        + UUID_PREFIX + cid8 + b"\x01"
    )
    return b"MdChun\x01\x00" + struct.pack("<I", len(body)) + body


def serialize_midi_clip_2633(
    name: str,
    length_ticks: int,
    chunk_index: int,
    *,
    clip_uuid16: bytes | None = None,
) -> bytes:
    """Serialize a ``0x2633`` MIDI clip descriptor (wrapping ``0x2628``) for ``0x2634``."""
    if isinstance(length_ticks, bool) or not isinstance(length_ticks, int) or not (0 < length_ticks < (1 << 40)):
        raise PtxValidationError(f"MIDI clip length_ticks must be in 1..{(1 << 40) - 1}, got {length_ticks!r}")
    _require_uint(chunk_index, "MIDI clip chunk_index", 0xFFFF_FFFF)
    cid = clip_uuid16 if clip_uuid16 is not None else generate_ptx_uuid()
    wl = max(1, _nibble_width(length_ticks))
    d28 = (
        encode_lp_str(name)
        + bytes([0, 1, wl << 4, 0, 0])
        + struct.pack("<Q", length_ticks)[:wl]
        + b"\xfe\xff\x00\x00\x00\x00\xff\xff\x04\x00\x04\x00"
        + (b"\x00" * 21)
        + b"\xff\xff\xff\xff\x00\x00"
        + cid
    )
    r28 = build_zchunk(0x2628, d28, version=5)
    return build_zchunk(0x2633, r28 + struct.pack("<I", chunk_index), version=1)


def serialize_midi_placement_1056(
    clip_index: int,
    start_tick: int,
    *,
    is_muted: bool = False,
    is_ticks: bool = True,
    clip_loop: PtxClipLoop | None = None,
) -> bytes:
    """Serialize a ``0x1056`` -> ``0x104F`` MIDI placement entry for ``0x1057``."""
    _require_uint(clip_index, "MIDI placement clip_index", 0xFFFF)
    _require_uint(start_tick, "MIDI placement start_tick", (1 << 40) - 1 - (ZERO_TICKS if is_ticks else 0))
    pos_val = (ZERO_TICKS + start_tick) if is_ticks else start_tick
    body = bytearray(bytes([1 if is_muted else 0, 0]) + struct.pack("<H", clip_index) + b"\x00\x00\x00")
    body.extend(_u40(pos_val))
    body.extend(bytes([0, 0, 0x40 if is_ticks else 0, 3, 0xFE, 0xFF, 0, 1 if clip_loop is not None else 0]))
    if clip_loop is not None:
        body.extend(serialize_clip_loop_242b(clip_loop))
    body.extend(b"\x01\x00" + (b"\xff" * 8) + (b"\x00" * 5))
    return build_zchunk(0x1056, build_zchunk(0x104F, bytes(body), version=10), version=1)


def serialize_centered_fade_262f(
    fade_type: str,
    length_samples: int,
    *,
    slope: str = "equal_power",
    pre_roll_samples: int = 0,
) -> bytes:
    """Serialize a ``0x262F`` fade-in, variable-width fade-out, or ``32B``/``34B`` crossfade."""
    if isinstance(length_samples, bool) or not (0 < length_samples < (1 << 24)):
        raise PtxValidationError(f"Fade length_samples must be in 1..16777215, got {length_samples}")
    if isinstance(pre_roll_samples, bool) or not (0 <= pre_roll_samples < (1 << 24)):
        raise PtxValidationError(f"Fade pre_roll_samples out of range: {pre_roll_samples}")
    slope_b = 2 if slope.strip().lower() == "equal_gain" else 1
    kind = fade_type.strip().lower()
    if kind == "out":
        w = 1 if length_samples < 256 else (2 if length_samples < 65536 else 3)
        lb = struct.pack("<Q", length_samples)[:w]
        d = (b"\x00" * 5) + bytes([(w << 4) | w, 0, 0]) + lb + lb + bytes([2, slope_b]) + (b"\x00" * 13)
        return build_zchunk(0x262F, d, version=2)
    if kind == "crossfade" and pre_roll_samples > 0:
        w1 = max(2, _nibble_width(pre_roll_samples))
        w2 = max(2, _nibble_width(length_samples))
        d = (
            (b"\x00" * 5) + bytes([(w1 << 4) | w2, 0, 0])
            + struct.pack("<Q", pre_roll_samples)[:w1]
            + struct.pack("<Q", length_samples)[:w2]
            + bytes([1, slope_b]) + (b"\x00" * 20)
        )
        return build_zchunk(0x262F, d, version=2)
    tcode = 1 if kind == "crossfade" else 3
    extra_zeros = 20 if kind == "crossfade" else 10
    d = b"\x00\x00\x00\x00\x00\x30\x00\x00" + struct.pack("<Q", length_samples)[:3] + bytes([tcode, slope_b]) + (b"\x00" * extra_zeros)
    return build_zchunk(0x262F, d, version=2)


def serialize_clip_group_262b(
    name: str,
    *,
    start_pos: int,
    length_pos: int,
    member_playlist_index: int,
    group_id: int,
    channel_index: int = 0,
    is_ticks: bool = False,
    bpm: float = 120.0,
) -> bytes:
    """Serialize a ``0x262B`` clip-group region descriptor (for ``0x262C``)."""
    _require_uint(start_pos, "start_pos", (1 << 48) - 1)
    _require_uint(length_pos, "length_pos", (1 << 48) - 1)
    if length_pos <= 0:
        raise PtxValidationError(f"Clip group length_pos must be > 0, got {length_pos}")
    _require_uint(member_playlist_index, "member_playlist_index", 0xFFFF_FFFF)
    _require_uint(group_id, "group_id", 0xFFFF_FFFF)
    _require_uint(channel_index, "channel_index", 0xFFFF)
    if isinstance(bpm, bool) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
        raise PtxValidationError(f"Clip group bpm must be finite and > 0, got {bpm!r}")
    cid = generate_ptx_uuid()
    if is_ticks:
        vals = (ZERO_TICKS, length_pos, start_pos, start_pos)
        ws = [_min_varint_width(v) for v in vals]
        head = (
            encode_lp_str(name) + bytes([0, (ws[0] << 4) | 1, ws[1] << 4, (ws[2] << 4) | ws[3], 8])
            + b"".join(struct.pack("<Q", v)[:w] for v, w in zip(vals, ws))
            + (b"\xff" * 8) + b"\xfe\xff\x00\x00\x00\x00\xff\xff\x04\x00\x04\x00\x01\x00\x00\x00"
        )
        post26 = (
            struct.pack("<Q", ZERO_TICKS + start_pos)[:7] + b"\x40" + (b"\xff" * 4)
            + struct.pack("<IIII", 0, member_playlist_index, 0, 1)
            + struct.pack("<QdQ", ZERO_TICKS, bpm, TICKS_PER_QUARTER)
            + struct.pack("<Q", ZERO_TICKS)[:7] + b"\x40"
            + struct.pack("<Q", ZERO_TICKS + length_pos)[:7] + b"\x40"
            + struct.pack("<Q", ZERO_TICKS + start_pos + length_pos)[:7] + b"\x40"
            + (b"\xff" * 4) + (b"\x00" * 9)
        )
        ver28 = 4
    else:
        vals2 = (ZERO_TICKS, length_pos)
        ws2 = [_min_varint_width(v) for v in vals2]
        head = (
            encode_lp_str(name) + bytes([0, ws2[0] << 4, ws2[1] << 4, 0, 8])
            + b"".join(struct.pack("<Q", v)[:w] for v, w in zip(vals2, ws2))
            + (b"\xff" * 8) + b"\xfe\xff\x00\x00\x00\x00\xff\xff\x04\x00\x04\x00\x01\x00\x00\x00"
        )
        post26 = (
            (b"\x00" * 8) + (b"\xff" * 4)
            + struct.pack("<IIII", 0, member_playlist_index, 0, 0)
            + struct.pack("<QQI", ZERO_TICKS, ZERO_TICKS + length_pos, min(length_pos, 0xFFFF_FFFF))
            + (b"\x00" * 4) + (b"\xff" * 4) + (b"\x00" * 9)
        )
        ver28 = 5
    b2523 = build_zchunk(0x2523, build_zchunk(0x2526, b"\x00" * 12, version=2) + post26, version=9)
    r28 = build_zchunk(0x2628, head + b2523 + (b"\x00" * 17) + (b"\xff" * 4) + b"\x00\x00" + cid, version=ver28)
    d262b = r28 + struct.pack("<I", group_id) + struct.pack(">HH", channel_index, channel_index) + b"\x00"
    return build_zchunk(0x262B, d262b, version=1)
