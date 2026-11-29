"""Pure Layer-2 Pro Tools ``.ptx`` timing, meter, key-signature, pull, and transport chunk serializers.

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import re
import struct

from .models import (
    AUDIO_PULL_CODE_MAP,
    FPS_CODE_MAP,
    RC_BASE_MAP as RC_BASE_MAP,
    RECORD_MODE_MAP,
    TICKS_PER_QUARTER,
    ZERO_TICKS,
    PtxKeySignature,
    PtxMeterEvent,
    PtxTempoEvent,
    PtxValidationError,
)
from .writer_primitives import build_zchunk, encode_lp_str, generate_ptx_uuid

_MAX_TICK_U64 = 0xFFFF_FFFF_FFFF_FFFF - ZERO_TICKS
_MAX_TICK_U56 = ((1 << 56) - 1) - ZERO_TICKS
_STRICT_TC_RE = re.compile(r"^([0-9]{2}):([0-9]{2}):([0-9]{2})[:;]([0-9]{2})$")


def _validate_tick(tick: int, *, max_tick: int, label: str) -> int:
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0 or tick > max_tick:
        raise PtxValidationError(f"{label} tick out of valid range 0..{max_tick}: {tick!r}")
    return tick


def compute_start_frames_204d(fps_code: int, start_timecode: str) -> tuple[int, int]:
    """Compute ``(sf, sf2)`` for ``0x204D`` from an ``FPS_CODE_MAP`` code and ``HH:MM:SS[:;]FF``."""
    if isinstance(fps_code, bool) or not isinstance(fps_code, int) or fps_code not in FPS_CODE_MAP:
        raise PtxValidationError(f"Unsupported fps_code for 0x204D: {fps_code!r}")
    m = _STRICT_TC_RE.match(str(start_timecode).strip())
    if not m:
        raise PtxValidationError(f"Invalid start_timecode (expected HH:MM:SS:FF): {start_timecode!r}")
    rc_base = RC_BASE_MAP.get(fps_code, fps_code)
    hh, mm, ss, ff = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    fps_nom = FPS_CODE_MAP[rc_base][1]
    scale = max(1, FPS_CODE_MAP[fps_code][1] // fps_nom)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59 and 0 <= ff < fps_nom * scale):
        raise PtxValidationError(f"start_timecode out of valid range for {FPS_CODE_MAP[fps_code][2]}: {start_timecode!r}")
    eff_ff = ff // scale
    total = (hh * 3600 + mm * 60 + ss) * fps_nom + eff_ff
    sf = max(0, total - 2 * ((hh * 60 + mm) - (hh * 60 + mm) // 10)) if rc_base in (5, 8) else total
    sf2 = sf * 4 if rc_base in (5, 8) else sf
    if sf > 0xFFFF_FFFF or sf2 > 0xFFFF_FFFF:
        raise PtxValidationError(f"start_timecode exceeds u32 frame limit: {start_timecode!r}")
    return sf, sf2


def patch_204d_fps_in_buffer(
    buf: bytearray,
    c204d_offset: int,
    c204d_len: int,
    fps_code: int,
    *,
    recompute_tc: str | None = None,
) -> None:
    """Patch frame-rate fields (and optional recomputed ``sf/sf2``) in-place inside ``0x204D``."""
    if isinstance(fps_code, bool) or not isinstance(fps_code, int) or fps_code not in FPS_CODE_MAP:
        raise PtxValidationError(f"Unsupported fps_code for 0x204D: {fps_code!r}")
    sf_pair = compute_start_frames_204d(fps_code, recompute_tc) if recompute_tc else None
    body_off = c204d_offset + 9
    body_len = c204d_len - 9
    rc_base = RC_BASE_MAP.get(fps_code, fps_code)
    struct.pack_into("<I", buf, body_off, rc_base)
    if body_len >= 25:
        struct.pack_into("<I", buf, body_off + 21, rc_base)
    if sf_pair is not None and body_len >= 13:
        struct.pack_into("<I", buf, body_off + 9, sf_pair[0])
    q = 40
    if body_len >= 44:
        ln1 = struct.unpack_from("<I", buf, body_off + 25)[0]
        q = (29 + ln1) if (0 < ln1 <= 32 and 29 + ln1 + 4 <= body_len) else 40
        struct.pack_into("<I", buf, body_off + q, fps_code)
        if sf_pair is not None and q + 8 <= body_len:
            struct.pack_into("<I", buf, body_off + q + 4, sf_pair[1])
        if q + 12 <= body_len:
            struct.pack_into("<I", buf, body_off + q + 8, fps_code)
    sep = ord(";") if FPS_CODE_MAP[fps_code][3] else ord(":")
    for tc_off in (29, q + 16):
        if (
            body_len >= tc_off + 11
            and struct.unpack_from("<I", buf, body_off + tc_off - 4)[0] == 11
            and buf[body_off + tc_off + 8] in (ord(":"), ord(";"))
        ):
            buf[body_off + tc_off + 8] = sep


def _build_map_identity_2619(name: bytes, uuid16: bytes) -> bytes:
    body = (
        struct.pack("<I", len(name)) + name
        + b"\x00\x00" + struct.pack("<I", 1) + b"\x00"
        + uuid16[4:] + uuid16
        + (b"\x00" * 8) + b"\x01" + (b"\x00" * 36)
        + build_zchunk(0x4301, b"\x00" * 32, version=1)
        + uuid16 + b"\x00\x00"
    )
    return build_zchunk(0x2619, body, version=9)


def build_tempo_chunk_2028(
    events: Sequence[PtxTempoEvent],
    *,
    sample_rate: int = 48000,
) -> bytes:
    """Build a structured ``0x2028`` (v3) Tempo Map Z-chunk."""
    pts = sorted(events, key=lambda e: e.tick) if events else [PtxTempoEvent(0, 120.0)]
    recs = bytearray()
    for idx, pt in enumerate(pts):
        if isinstance(pt.bpm, bool) or not isinstance(pt.bpm, (int, float)) or not math.isfinite(float(pt.bpm)) or not (1.0 <= float(pt.bpm) <= 1000.0):
            raise PtxValidationError(f"Tempo BPM out of valid range 1..1000: {pt.bpm!r}")
        tick = _validate_tick(pt.tick, max_tick=_MAX_TICK_U64, label="Tempo event")
        is_first = 1 if idx == 0 else 0
        recs.extend(b"Const\x01\x00" + struct.pack("<I", 46))
        recs.extend(b"TMS\x01\x00" + struct.pack("<I", 20))
        recs.append(0)
        recs.extend(struct.pack("<I", is_first))
        recs.extend(b"\x00" * 5)
        recs.extend(struct.pack("<Q", ZERO_TICKS + tick))
        recs.extend(bytes([0, is_first]))
        recs.extend(struct.pack("<d", float(pt.bpm)))
        recs.extend(struct.pack("<I", TICKS_PER_QUARTER))
        recs.extend(b"\x00" * 9)
    pay = (
        b"Tempo\x02\x00"
        + struct.pack("<III", 4 + 61 * len(pts), len(pts), 0)
        + bytes(recs)
        + (b"\x00" * 5)
        + struct.pack("<d", float(sample_rate))
    )
    return build_zchunk(0x2028, pay, version=3)


def build_meter_chunk_2029(events: Sequence[PtxMeterEvent]) -> bytes:
    """Build a structured ``0x2029`` (v1) Meter Map Z-chunk."""
    pts = sorted(events, key=lambda e: e.tick) if events else [PtxMeterEvent(0, 4, 4, bar=1)]
    recs = bytearray()
    tail = bytearray()
    for mp in pts:
        if (
            isinstance(mp.numerator, bool) or not isinstance(mp.numerator, int) or not (1 <= mp.numerator <= 0xFFFF_FFFF)
            or isinstance(mp.denominator, bool) or not isinstance(mp.denominator, int) or not (1 <= mp.denominator <= 0xFFFF_FFFF)
            or isinstance(mp.bar, bool) or not isinstance(mp.bar, int) or not (1 <= mp.bar <= 0xFFFF_FFFF)
        ):
            raise PtxValidationError(f"Invalid meter event: {mp!r}")
        tick = _validate_tick(mp.tick, max_tick=_MAX_TICK_U64, label="Meter event")
        bar_num = mp.bar
        recs.extend(struct.pack("<QIIIHHIII", ZERO_TICKS + tick, bar_num, mp.numerator, mp.denominator, 1, 3, 0, 2, 3))
        tail.extend(struct.pack("<IIQ", bar_num, 1, 0))
    pay = (
        b"Meter\x02\x00"
        + struct.pack("<II", 12 + 52 * len(pts), len(pts))
        + bytes(recs) + bytes(tail)
        + struct.pack("<Q", ZERO_TICKS)
    )
    return build_zchunk(0x2029, pay, version=1)


def build_keysig_chunks(events: Sequence[PtxKeySignature]) -> tuple[bytes, bytes]:
    """Build ``(chunk_0x271b, chunk_0x2433)`` for the Pro Tools Key Signature ruler."""
    pts = sorted(events, key=lambda e: e.tick)
    d33 = bytearray(struct.pack("<I", len(pts)))
    for ks in pts:
        if isinstance(ks.sharps, bool) or not isinstance(ks.sharps, int) or not (-7 <= ks.sharps <= 7):
            raise PtxValidationError(f"Invalid key signature event: {ks!r}")
        tick = _validate_tick(ks.tick, max_tick=_MAX_TICK_U56, label="Key signature event")
        tick_raw = struct.pack("<Q", ZERO_TICKS + tick)[:7]
        d32 = tick_raw + bytes([0, 1 if ks.is_major else 0, 1 if ks.sharps >= 0 else 0, abs(ks.sharps)])
        d33.extend(build_zchunk(0x2432, d32, version=1))
    b2433 = build_zchunk(0x2433, bytes(d33), version=1)
    b271b = build_zchunk(0x271B, _build_map_identity_2619(b"Key Signature", generate_ptx_uuid()) + b2433, version=1)
    return b271b, b2433


def build_pull_chunk_2023(pull_code: int) -> bytes:
    """Build a structured ``0x2023`` (v23) audio/video pull & score-setup chunk."""
    if isinstance(pull_code, bool) or not isinstance(pull_code, int) or pull_code not in AUDIO_PULL_CODE_MAP:
        raise PtxValidationError(f"Unsupported pull_code: {pull_code!r}")
    head = bytearray(111)
    head[0:3] = b"\x01\x50\x1e"
    head[11] = 0x40
    head[13:18] = b"\x01\x03\x00\x01\x01"
    head[26] = 0x40
    head[34:36] = b"\x40\x01"
    head[44:50] = b"\x01\x05\x00\x00\x01\x01"
    head[53] = 0x01
    head[55:57] = b"\xa6\x0e"
    struct.pack_into("<H", head, 62, pull_code)
    head[71] = 0x01
    head[87] = 0x04
    head[104:107] = b"\x01\x01\x01"
    head[109] = 0x01
    c2434 = build_zchunk(0x2434, b"\x04\x00\x00\x00\x00\x00\x00\x3c\x00", version=1)
    d35 = (
        encode_lp_str("Title") + encode_lp_str("Composer") + (b"\x00" * 8)
        + struct.pack("<If4f", 1, 6.0, 15.0, 15.0, 15.0, 15.0)
        + b"\x01\x01\x01\x01" + struct.pack("<ff", 5.5, 9.25) + (b"\x00" * 8) + b"\x01\x01"
    )
    c2435 = build_zchunk(0x2435, d35, version=4)
    c2005_x3 = build_zchunk(0x2005, b"\x00" * 8, version=1) * 3
    return build_zchunk(0x2023, bytes(head) + c2434 + b"\x01" + c2435 + b"\xfa\x00" + c2005_x3 + b"\x00\x01\x01\x01", version=23)


def build_transport_chunk_2058(*, loop_playback: bool = False, record_mode: int = 0) -> bytes:
    """Build a structured ``0x2058`` (v57) transport & record-mode chunk."""
    if isinstance(record_mode, bool) or not isinstance(record_mode, int) or record_mode not in RECORD_MODE_MAP:
        raise PtxValidationError(f"Unsupported record_mode code: {record_mode!r}")
    d = bytearray(289)
    for idx, val in (
        (0, 1), (1, 1), (3, 1), (4, 1), (6, 1), (12, 60), (14, 0xEE), (15, 0xFF),
        (20, 2), (25, 1), (26, 1 if loop_playback else 0), (28, 1), (29, 1), (30, 1),
        (32, record_mode), (33, 1), (35, 1), (36, 10), (38, 5), (48, record_mode),
        (58, 32), (59, 3), (62, 1), (64, record_mode),
    ):
        d[idx] = val
    return build_zchunk(0x2058, bytes(d), version=57)
