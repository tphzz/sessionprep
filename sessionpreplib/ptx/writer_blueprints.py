"""Structured Pro Tools ``.ptx`` chunk serializers for offline session writing (zero binary blobs)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import struct
import uuid

from .models import PtxAutomationPoint, PtxValidationError
from .writer_chunks import (
    serialize_audio_desc_1001,
    serialize_clip_core_2628_dims,
    serialize_playlist_1014,
)
from .writer_primitives import build_zchunk, encode_auto_curve_260a, encode_lp_str

_PAN_MONO: tuple[int, ...] = (0, 0, 100, 100, 100, 100, 100, 0, 0, 100, 100, 100, 100, 100, 0, 0)
_PAN_STEREO_MAIN: tuple[int, ...] = (-100, -100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 0, 0)
_PAN_STEREO_SEND: tuple[int, ...] = (-100, -100, 100, 100, 100, 100, 100, -100, -100, 100, 100, 100, 100, 100, 0, 0)

_AUTO_PAN_BANK_MONO: tuple[int, ...] = (0, 0, 100, 100, 100, 100, 100, 100, 0, 0, 1, 0, 0, 0)
_AUTO_PAN_BANK_STEREO_L: tuple[int, ...] = (-100, -100, 100, 100, 100, 100, 100, 100, 0, 0, 1, 0, 0, 0)
_AUTO_PAN_BANK_STEREO_R: tuple[int, ...] = (100, 100, 100, 100, 100, 100, 100, 100, 0, 0, 1, 0, 0, 0)

_DEFAULT_TRACK_HEIGHT_PX = 0x61  # Pro Tools Medium track height (97 px)
_DEFAULT_COLOR_SENTINEL = bytes.fromhex("efffdfbf")
_DEFAULT_LFE_CURVE_RAW = -1440  # -144.0 dB (-inf) default LFE automation curve value

TRACK_TYPE_TO_251A: dict[str, tuple[int, bool]] = {
    "Audio": (0, False),
    "Midi": (1, False),
    "Aux": (2, False),
    "RoutingFolder": (2, True),
    "Master": (5, False),
    "Instrument": (7, False),
    "Vca": (9, False),
    "BasicFolder": (11, True),
}

# Verified Pro Tools format -> (legacy_width, mid_width, ext_width, channel_count).
TRACK_FORMAT_CODES: dict[str, tuple[int, int, int, int]] = {
    "mono": (0x00, 0x00, 0x00, 1),
    "stereo": (0x01, 0x01, 0x01, 2),
    "lcr": (0x02, 0x02, 0x02, 3),
    "quad": (0x03, 0x03, 0x03, 4),
    "lcrs": (0x04, 0x04, 0x04, 4),
    "5.0": (0x05, 0x05, 0x05, 5),
    "5.1": (0x06, 0x06, 0x06, 6),
    "7.0": (0x0D, 0x0D, 0x0D, 7),
    "7.1": (0x0E, 0x0E, 0x0E, 8),
    "7.1.2": (0x0E, 0x11, 0x11, 10),
    "7.1.4": (0x0A, 0x0E, 0x1E, 12),
}


def resolve_track_format_codes(channels: int | None, track_format: str | None = None) -> tuple[int, int, int, int]:
    """Return ``(legacy_w, mid_w, ext_w, channel_count)`` for a track format or channel count."""
    if channels is not None and isinstance(channels, bool):
        raise PtxValidationError(f"Invalid channel count: {channels!r}")
    if track_format is not None:
        entry = TRACK_FORMAT_CODES.get(track_format.strip().lower())
        if entry is None:
            raise PtxValidationError(f"Unsupported Pro Tools track_format: {track_format!r}")
        if channels is not None and channels != entry[3]:
            raise PtxValidationError(
                f"channels={channels} conflicts with track_format={track_format!r} (expected {entry[3]})"
            )
        return entry
    if channels is None or channels == 2:
        return TRACK_FORMAT_CODES["stereo"]
    if channels == 1:
        return TRACK_FORMAT_CODES["mono"]
    raise PtxValidationError(f"Specify track_format explicitly for channel count {channels!r}")


@dataclass(frozen=True)
class OutputBusSpec:
    """Resolved Main Output bus specification for an Audio mixer strip."""

    ptsl_index: int
    uuid16: bytes
    name: str
    channel_count: int = 2
    parent_uuid16: bytes | None = None


def _check_bytes_len(data: bytes, expected: int, name: str) -> None:
    if len(data) != expected:
        raise PtxValidationError(f"{name} must be {expected} bytes, got {len(data)}")


def _check_uint(value: int, max_val: int, name: str) -> None:
    if isinstance(value, bool) or not (0 <= value <= max_val):
        raise PtxValidationError(f"{name} out of range 0..{max_val}: {value!r}")


# ── Small UI state Z-chunks (used by 0x2589 and 0x200B) ──────────────


def _z_2037() -> bytes:
    return build_zchunk(0x2037, b"", version=1)


def _z_2038(flag: int = 0) -> bytes:
    return build_zchunk(0x2038, _z_2037() + bytes([flag]), version=1)


def _z_203a(val: int = 0x0101) -> bytes:
    return build_zchunk(0x203A, _z_2037() + struct.pack("<H", val), version=2)


def _z_203b(val: int = 1) -> bytes:
    return build_zchunk(0x203B, _z_2037() + struct.pack("<I", val), version=1)


def _z_2580(lane_chunk: bytes | None = None) -> bytes:
    lane = _z_203b(1) if lane_chunk is None else lane_chunk
    gap = struct.pack("<HHIHI", 0xFFFF, 0, 0xFFFF, 0, 0xFFFF_FFFF)
    return build_zchunk(0x2580, b"\x00" + lane + gap + lane + b"\x00\xff\xff", version=5)


def build_audio_ui_entry_2589(
    *,
    track_index: int = 0,
    is_visible: bool = True,
    height_px: int = _DEFAULT_TRACK_HEIGHT_PX,
    is_folder_open: bool = True,
    track_type: str = "Audio",
) -> bytes:
    """Build a canonical ``0x2589`` (v11) per-track UI state entry (waveform/notes/volume by track type)."""
    _check_uint(track_index, 0xFFFF, "track_index")
    _check_uint(height_px, 0xFFFF, "height_px")
    if not isinstance(track_type, str):
        raise PtxValidationError(f"track_type must be a string, got {track_type!r}")
    closed_b = 0 if is_folder_open else 1
    hid_b = 0 if is_visible else 1
    tt_norm = track_type.strip().lower()
    if tt_norm == "audio":
        view_chunk, anchor_chunk, c2580 = _z_2038(0), _z_2038(0), _z_2580()
    elif tt_norm in ("midi", "instrument"):
        view_chunk, anchor_chunk, c2580 = _z_203a(0x0101), _z_203a(0x0101), _z_2580(_z_203a(0x0303))
    else:
        view_chunk, anchor_chunk, c2580 = _z_203b(1), _z_2038(0), _z_2580()
    body = (
        struct.pack("<HHH", track_index, 1 if is_visible else 0, height_px)
        + view_chunk
        + b"\x00" + struct.pack("<IHHHH", 2, 0x3D09, 0, 0, 0x0017)
        + view_chunk
        + b"\x00" + struct.pack("<H", 0x3D09) + b"\x00" + struct.pack("<d", 0.5) + (b"\x00" * 18) + struct.pack("<I", 1)
        + c2580
        + struct.pack("<dIi", -1.0, 0, -1)
        + anchor_chunk
        + view_chunk
        + view_chunk
        + anchor_chunk
        + bytes([hid_b, closed_b, hid_b, 0, 0, 0]) + struct.pack("<H", height_px)
    )
    return build_zchunk(0x2589, body, version=11)


# ── Output bus and mixer strip (0x261C) structured builders ───────────


def build_output_bus_260e(
    bus_ptsl_index: int,
    bus_uuid16: bytes,
    bus_name: str,
    *,
    parent_uuid16: bytes | None = None,
    is_active: bool = True,
    stem_code: int | None = None,
) -> bytes:
    """Serialize a Pro Tools ``0x260E`` (v9) Main Output or Send destination bus descriptor."""
    _check_bytes_len(bus_uuid16, 16, "bus_uuid16")
    _check_uint(bus_ptsl_index, 0xFFFE, "bus_ptsl_index")
    is_subpath = parent_uuid16 is not None
    if parent_uuid16 is not None:
        _check_bytes_len(parent_uuid16, 16, "parent_uuid16")
        if parent_uuid16 == b"\x00" * 16:
            raise PtxValidationError("parent_uuid16 must be non-zero for subpaths (use None for primary paths)")
    bus_id = bus_ptsl_index + 1
    parent_bytes = parent_uuid16 if parent_uuid16 is not None else (b"\x00" * 16)
    st = (0 if is_subpath else 1) if stem_code is None else (stem_code & 0xFF)
    act_b = 1 if is_active else 0
    sub_flags = bytes([st, st])
    tail_flags = bytes([0x00, 0x0C, st, 0x00])
    body = (
        struct.pack("<H", bus_id)
        + bytes([act_b, act_b])
        + bus_uuid16
        + parent_bytes
        + encode_lp_str(bus_name)
        + sub_flags + struct.pack("<q", -1) + b"\x00" + struct.pack("<i", -1) + tail_flags
    )
    return build_zchunk(0x260E, body, version=9)


def build_signal_path_2602(
    name: str,
    bus_uuid16: bytes,
    channel_indices: Sequence[int],
    *,
    track_format: str = "Stereo",
    is_mapped_to_output: bool = False,
    parent_io_index: int = 0xFFFF,
    parent_uuid16: bytes | None = None,
    is_active: bool = True,
) -> bytes:
    """Serialize a clean-room ``0x2602`` (v14) signal path (bus or subpath) with ``0x2601`` (v1).

    Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
    """
    _check_bytes_len(bus_uuid16, 16, "bus_uuid16")
    if parent_uuid16 is not None:
        _check_bytes_len(parent_uuid16, 16, "parent_uuid16")
    _lw, _mw, ext_w, expected_ch = resolve_track_format_codes(None, track_format)
    if len(channel_indices) != expected_ch:
        raise PtxValidationError(
            f"Signal path {name!r} ({track_format}) expects {expected_ch} channel indices, got {len(channel_indices)}"
        )
    fmt_b = ext_w & 0xFF
    p_uuid = parent_uuid16 if parent_uuid16 is not None else (b"\x00" * 16)
    c2601 = build_zchunk(0x2601, struct.pack("<I", 0), version=1)
    path_tail = (
        bytes([0xFF, 0x00, fmt_b, 0, 0, 0, 0, 0, 0, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, fmt_b])
        + (b"\x00" * 6)
        + b"\xFE\xFF"
    )
    body = (
        bytes([0x02, fmt_b])
        + encode_lp_str(name)
        + struct.pack("<I", len(channel_indices))
        + struct.pack(f"<{len(channel_indices)}H", *channel_indices)
        + struct.pack("<H", parent_io_index & 0xFFFF)
        + bytes([1 if is_active else 0, 1 if is_mapped_to_output else 0])
        + bus_uuid16
        + p_uuid
        + c2601
        + path_tail
    )
    return build_zchunk(0x2602, body, version=14)


def _serialize_dsp_1029(
    *,
    post_byte: int,
    level_tenths: int,
    is_muted: bool,
    pans: Sequence[int],
) -> bytes:
    """Serialize ``0x1029`` (v14) mixer DSP initial + live state block."""
    state_block = struct.pack("<iii16i", level_tenths, 1 if is_muted else 0, -1440, *pans)
    body = (
        bytes([post_byte])
        + state_block
        + b"\x00\x00"
        + struct.pack("<ii", 100, 100)
        + state_block
        + (b"\x00" * 8)
        + struct.pack("<II", 1, 1) + (b"\x00" * 40)
        + struct.pack("<II", 1, 1) + (b"\x00" * 32)
        + b"\x01\x01" + (b"\x00" * 10)
        + struct.pack("<ii", 50, 50)
    )
    return build_zchunk(0x1029, body, version=14)


def _build_send_dsp_1029(
    *,
    is_stereo_track: bool,
    is_stereo_bus: bool,
    level_tenths: int,
    is_muted: bool,
    is_pre_fader: bool,
    pan_left: int,
    pan_right: int,
) -> bytes:
    """Serialize ``0x1029`` (v14) mixer DSP state for a populated send slot with aligned initial + live blocks."""
    pans = list(_PAN_STEREO_SEND if (is_stereo_track or is_stereo_bus) else _PAN_MONO)
    if is_stereo_track:
        pans[0] = pans[1] = pan_left
        pans[7] = pans[8] = pan_right
    elif is_stereo_bus:
        pans[0] = pans[1] = pan_left
    return _serialize_dsp_1029(
        post_byte=0 if is_pre_fader else 1,
        level_tenths=level_tenths,
        is_muted=is_muted,
        pans=pans,
    )


def _build_panner_bank_260c(
    first_points: Sequence[PtxAutomationPoint], *, timebase: str = "Samples",
) -> bytes:
    v0 = int(round(first_points[0].value)) if first_points else 0
    defaults = (v0, v0, 100, 100, 100, 100, 100, 100, 0, 0, 1, 0, 0, 0)
    parts: list[bytes] = []
    for idx, val in enumerate(defaults):
        pts = first_points if (idx == 0 and first_points) else [PtxAutomationPoint(0, float(val))]
        parts.append(b"\x01" + encode_auto_curve_260a(pts, timebase=timebase))
    return build_zchunk(0x260C, b"".join(parts), version=2)


def build_populated_send_260d(
    bus: OutputBusSpec,
    *,
    is_stereo_track: bool,
    level_db: float = 0.0,
    is_pre_fader: bool = False,
    is_muted: bool = False,
    is_active: bool = True,
    pan_left: int | None = None,
    pan_right: int | None = None,
    timebase: str = "Samples",
    volume_points: Sequence[PtxAutomationPoint] | None = None,
    mute_points: Sequence[PtxAutomationPoint] | None = None,
    pan_left_points: Sequence[PtxAutomationPoint] | None = None,
    pan_right_points: Sequence[PtxAutomationPoint] | None = None,
) -> bytes:
    """Serialize a populated mixer send ``0x260D`` (v6) targeting *bus*.

    Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
    """
    if isinstance(level_db, bool) or not isinstance(level_db, (int, float)) or not math.isfinite(float(level_db)):
        raise PtxValidationError(f"Send level_db must be finite, got {level_db!r}")
    for plbl, pval in (("pan_left", pan_left), ("pan_right", pan_right)):
        if pval is not None and (isinstance(pval, bool) or not isinstance(pval, (int, float)) or not math.isfinite(float(pval))):
            raise PtxValidationError(f"Send {plbl} must be a finite integer, got {pval!r}")
    is_stereo_bus = bus.channel_count >= 2
    p_l = (-100 if is_stereo_track else 0) if pan_left is None else max(-100, min(100, int(pan_left)))
    p_r = (100 if is_stereo_track else 0) if pan_right is None else max(-100, min(100, int(pan_right)))
    vol_pts = list(volume_points) if volume_points else [PtxAutomationPoint(0, round(max(-144.0, min(12.0, float(level_db))) * 10.0))]
    mute_pts = list(mute_points) if mute_points else [PtxAutomationPoint(0, 1.0 if is_muted else 0.0)]
    pl_pts = list(pan_left_points) if pan_left_points else [PtxAutomationPoint(0, float(p_l))]
    pr_pts = list(pan_right_points) if pan_right_points else [PtxAutomationPoint(0, float(p_r))]
    t0 = int(round(vol_pts[0].value))
    m0 = bool(round(mute_pts[0].value))
    c1029 = _build_send_dsp_1029(
        is_stereo_track=is_stereo_track, is_stereo_bus=is_stereo_bus,
        level_tenths=t0, is_muted=m0, is_pre_fader=is_pre_fader,
        pan_left=int(round(pl_pts[0].value)), pan_right=int(round(pr_pts[0].value)),
    )
    c260e = build_output_bus_260e(
        bus.ptsl_index, bus.uuid16, bus.name,
        parent_uuid16=bus.parent_uuid16, is_active=is_active,
        stem_code=1 if is_stereo_bus else 0,
    )
    empty_pan = build_zchunk(0x260C, b"\x00" * 14, version=2)
    pan1 = _build_panner_bank_260c(pl_pts, timebase=timebase) if is_stereo_bus else empty_pan
    pan2 = _build_panner_bank_260c(pr_pts, timebase=timebase) if (is_stereo_bus and is_stereo_track) else empty_pan
    c485a = build_zchunk(0x485A, b"\x00\x00\x00\x00\x01", version=2)
    body = (
        c1029
        + struct.pack("<H", 1) + c260e
        + b"\x01" + encode_auto_curve_260a(vol_pts, timebase=timebase)
        + b"\x01" + encode_auto_curve_260a(mute_pts, timebase=timebase)
        + b"\x00"
        + pan1 + pan2
        + (b"\x00" * 9)
        + c485a
    )
    return build_zchunk(0x260D, body, version=6)


def build_empty_send_260d(*, is_stereo: bool) -> bytes:
    """Serialize an empty mixer send slot ``0x260D`` (v6)."""
    return _build_empty_send_260d(is_stereo=is_stereo)


def _build_auto_curve_260a(value: int, *, ticks_timebase: bool = False) -> bytes:
    """Serialize a single-breakpoint ``0x260A`` (v1) automation parameter curve at time 0."""
    tb = "Ticks" if ticks_timebase else "Samples"
    return encode_auto_curve_260a([PtxAutomationPoint(0, float(value))], timebase=tb)


def _build_pan_bank_260c(values: Sequence[int], *, ticks_timebase: bool = False) -> bytes:
    tb = "Ticks" if ticks_timebase else "Samples"
    return build_zchunk(
        0x260C,
        b"".join(b"\x01" + encode_auto_curve_260a([PtxAutomationPoint(0, float(v))], timebase=tb) for v in values),
        version=2,
    )


def _build_mixer_dsp_1029(*, is_stereo: bool, is_send: bool, is_muted: bool = False) -> bytes:
    """Serialize ``0x1029`` (v14) mixer DSP initial + live state (volume, LFE, pan array, mute, divergence)."""
    pans = _PAN_MONO if not is_stereo else (_PAN_STEREO_SEND if is_send else _PAN_STEREO_MAIN)
    return _serialize_dsp_1029(post_byte=1, level_tenths=0, is_muted=is_muted, pans=pans)


def _build_main_channel_260d(
    *, is_stereo: bool, output_bus_260e: bytes | None, is_master: bool = False, ticks_timebase: bool = False,
) -> bytes:
    c1029 = _build_mixer_dsp_1029(is_stereo=is_stereo, is_send=False)
    out_block = (struct.pack("<H", 1) + output_bus_260e) if output_bus_260e else struct.pack("<H", 0)
    if is_master:
        scalars = b"\x01" + _build_auto_curve_260a(0, ticks_timebase=ticks_timebase) + b"\x00\x00"
        empty_pan = build_zchunk(0x260C, b"\x00" * 14, version=2)
        pan_l, pan_r = empty_pan, empty_pan
    else:
        scalars = (
            b"\x01" + _build_auto_curve_260a(0, ticks_timebase=ticks_timebase)  # main volume (0.0 dB)
            + b"\x01" + _build_auto_curve_260a(0, ticks_timebase=ticks_timebase)  # mute (off)
            + b"\x01" + _build_auto_curve_260a(_DEFAULT_LFE_CURVE_RAW, ticks_timebase=ticks_timebase)  # LFE (-144 dB)
        )
        pan_l = _build_pan_bank_260c(_AUTO_PAN_BANK_STEREO_L if is_stereo else _AUTO_PAN_BANK_MONO, ticks_timebase=ticks_timebase)
        pan_r = _build_pan_bank_260c(_AUTO_PAN_BANK_STEREO_R if is_stereo else _AUTO_PAN_BANK_MONO, ticks_timebase=ticks_timebase)
    c485a = build_zchunk(0x485A, b"\x00\x00\x00\x00\x00", version=2)
    body = c1029 + out_block + scalars + pan_l + pan_r + b"\x01" + _build_auto_curve_260a(0, ticks_timebase=ticks_timebase) + (b"\x00" * 8) + c485a
    return build_zchunk(0x260D, body, version=6)


def _build_empty_send_260d(*, is_stereo: bool) -> bytes:
    c1029 = _build_mixer_dsp_1029(is_stereo=is_stereo, is_send=True)
    empty_260c = build_zchunk(0x260C, b"\x00" * 14, version=2)
    c485a = build_zchunk(0x485A, b"\x00\x00\x00\x00\x01", version=2)
    return build_zchunk(0x260D, c1029 + (b"\x00" * 5) + empty_260c + empty_260c + (b"\x00" * 9) + c485a, version=6)


def _build_track_identity_2619(
    track_name: str, track_uuid16: bytes, *, tail2: bytes = b"\x00\x00",
) -> bytes:
    c4301 = build_zchunk(0x4301, b"\x00" * 32, version=1)
    b2619 = (
        encode_lp_str(track_name)
        + b"\x01\x00\x01"
        + track_uuid16
        + track_uuid16
        + (b"\x00" * 8) + b"\x01" + (b"\x00" * 36)
        + c4301
        + track_uuid16
        + tail2
    )
    return build_zchunk(0x2619, b2619, version=9)


def _build_track_identity_102d(
    track_name: str, track_uuid16: bytes, *, is_folder: bool = False,
) -> bytes:
    c2619 = _build_track_identity_2619(track_name, track_uuid16, tail2=b"\x00\x01" if is_folder else b"\x00\x00")
    return build_zchunk(0x102D, c2619 + b"\x00\x01\x00\x00\x00\x01\x00", version=3)


def _build_empty_inserts_2627(slot_count: int = 11) -> bytes:
    empty_slot = build_zchunk(0x2625, build_zchunk(0x2626, b"", version=1), version=1)
    return build_zchunk(0x2627, struct.pack("<H", slot_count) + empty_slot * slot_count, version=1)


def build_output_mirror_4856(output_buses_260e: Sequence[bytes]) -> bytes:
    """Build ``0x4856`` (v4) output mirror container supporting 0, 1, or multiple outputs."""
    prefix = (b"\x00" * 8) + struct.pack("<I", 1) + (b"\x00" * 8) + struct.pack("<Ii", 1, -1)
    if not output_buses_260e:
        mid = struct.pack("<I", 1) + (b"\x00" * 5) + struct.pack("<IiI", 1, -1, 0)
        return build_zchunk(0x4856, prefix + struct.pack("<I", 0) + mid + b"\x01", version=4)
    c485e = build_zchunk(0x485E, struct.pack("<HH", 2, 2) + b"\x00\x00\x00", version=2)
    count = len(output_buses_260e)
    mid = struct.pack("<HHI", 2, 2, 1) + (b"\x00" * 5) + struct.pack("<IiI", 1, -1, count)
    body = prefix + struct.pack("<I", count) + b"".join(output_buses_260e) + mid + (c485e * count) + b"\x01"
    return build_zchunk(0x4856, body, version=4)


def _build_output_mirror_4856(output_bus_260e: bytes | None, *, bus_channels: int = 2) -> bytes:
    del bus_channels  # Pro Tools always writes (2, 2) in 0x4856/0x485E even for mono busses (live-verified).
    return build_output_mirror_4856([output_bus_260e] if output_bus_260e is not None else [])


def _build_track_view_200b(
    *,
    color_index: int,
    view_mode_id: int = 4,
    track_ordinal_1based: int = 0,
) -> bytes:
    c2103 = build_zchunk(0x2103, b"", version=1)
    c2104 = build_zchunk(
        0x2104,
        c2103
        + _DEFAULT_COLOR_SENTINEL * 2 + struct.pack("<III", 50, 0, 0)
        + _DEFAULT_COLOR_SENTINEL + struct.pack("<I", 50),
        version=2,
    )
    c2434 = build_zchunk(0x2434, struct.pack("<I", view_mode_id) + b"\x00\x00\x00\x3c\x00", version=1)
    b2015 = (
        _z_2038(0)
        + bytes([0, 1]) + struct.pack("<IH", 0, 0x005C) + (b"\x00" * 5) + struct.pack("<d", 0.5) + b"\x01"
        + c2104
        + b"\x01" + struct.pack("<HH", color_index, 1)
        + struct.pack("<IBI", 2, 1, _DEFAULT_TRACK_HEIGHT_PX)
        + struct.pack("<IH", 2, 0x3D09) + (b"\x00" * 11) + struct.pack("<I", 7) + (b"\x00" * 4) + b"\x01"
        + c2434
        + struct.pack("<I", track_ordinal_1based)
        + _z_2038(0)
        + b"\x00" + struct.pack("<I", 1)
        + _z_2580()
        + struct.pack("<II", 0, 0)
    )
    c2015 = build_zchunk(0x2015, b2015, version=21)
    b200a = (
        c2015 + b"\x00\x00"
        + _z_2038(0)
        + b"\x13\x00\x00" + struct.pack("<H", 0x3D09) + b"\x00" + struct.pack("<Hi", 0x0017, -1)
        + _z_2038(0)
        + struct.pack("<I", 2)
        + _z_2038(0)
        + _z_2038(0)
    )
    return build_zchunk(0x200B, build_zchunk(0x200A, b200a, version=10) + (b"\x00" * 25), version=10)


def _resolve_output_bus_260e(
    output_bus: OutputBusSpec | tuple[int, bytes, str] | None,
) -> tuple[bytes | None, int]:
    if isinstance(output_bus, OutputBusSpec):
        return (
            build_output_bus_260e(
                output_bus.ptsl_index,
                output_bus.uuid16,
                output_bus.name,
                parent_uuid16=output_bus.parent_uuid16,
            ),
            output_bus.channel_count,
        )
    if output_bus is not None:
        return build_output_bus_260e(*output_bus), 2
    return None, 2


def _build_mixer_core_261b(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    output_bus: OutputBusSpec | tuple[int, bytes, str] | None,
    *,
    id_base: int,
    include_sends: bool = True,
    is_folder: bool = False,
    track_format: str | None = None,
    send_uuids16: Sequence[bytes] | None = None,
) -> bytes:
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    legacy_w, mid_w, ext_w, resolved_ch = resolve_track_format_codes(channels, track_format)
    _check_uint(id_base, 0xFFFF_FFF5, "id_base")
    is_stereo = resolved_ch >= 2
    out_260e, bus_ch = _resolve_output_bus_260e(output_bus)
    send_ids = tuple(send_uuids16) if send_uuids16 is not None else tuple(uuid.uuid4().bytes_le for _ in range(10))
    if len(send_ids) != 10 or any(len(u) != 16 for u in send_ids):
        raise PtxValidationError("send_uuids16 must contain ten 16-byte UUIDs")

    if include_sends:
        send_260d = _build_empty_send_260d(is_stereo=is_stereo)
        sends_blob = bytearray(struct.pack("<I", 10))
        for slot_idx in range(10):
            if slot_idx > 0:
                sends_blob.extend(struct.pack("<H", slot_idx))
            sends_blob.extend(send_260d)
        sends_section = bytes(sends_blob)
    else:
        sends_section = struct.pack("<H", 0)

    ctrl_and_sends = (
        b"\x01\x01" + struct.pack("<H", 10) + struct.pack("<10I", *(id_base + i for i in range(10)))
        + struct.pack("<II", 0, 8) + (b"\x00" * 28)
        + struct.pack("<I", 0xFFFF_FFFF) + b"\x00\xff\x7f"
        + struct.pack("<H", 10) + b"".join(send_ids)
        + bytes([0, mid_w, 0, 0, 1, 0, ext_w]) + (b"\x00" * 21)
    )
    b261b = (
        _build_track_identity_102d(track_name, track_uuid16, is_folder=is_folder)
        + bytes([legacy_w, 0xFF, 0xFF, 1])  # width_flag, 0xFFFF, active=1
        + _build_empty_inserts_2627(11)
        + _build_main_channel_260d(is_stereo=is_stereo, output_bus_260e=out_260e, is_master=(not include_sends))
        + sends_section
        + ctrl_and_sends
        + _build_output_mirror_4856(out_260e, bus_channels=bus_ch)
    )
    return build_zchunk(0x261B, b261b, version=15)


def _build_non_audio_view_container(
    outer_tag: int,
    *,
    color_index: int,
    track_ordinal_1based: int,
    use_compact_stubs: bool = False,
    after_2015_flag: int = 1,
) -> bytes:
    """Build ``0x200D`` (Aux/RF), ``0x200C`` (Master), or ``0x2515`` (Vca) view chunk."""
    stub = _z_2038(0) if use_compact_stubs else _z_203b(1)
    c2434 = build_zchunk(0x2434, struct.pack("<I", 4) + b"\x00\x00\x00\x3c\x00", version=1)
    b2015 = (
        stub
        + b"\x00\x01" + struct.pack("<IH", 0, 0x005C) + (b"\x00" * 5) + struct.pack("<d", 0.5) + b"\x00"
        + b"\x01" + struct.pack("<HH", color_index, 1)
        + struct.pack("<IBI", 0x3D09, 1, _DEFAULT_TRACK_HEIGHT_PX)
        + struct.pack("<IH", 2, 0x3D09) + (b"\x00" * 11) + struct.pack("<I", 7) + (b"\x00" * 4) + b"\x01"
        + c2434
        + struct.pack("<I", track_ordinal_1based)
        + stub
        + b"\x00" + struct.pack("<I", 1)
        + _z_2580()
        + struct.pack("<II", 0, 0)
    )
    c2015 = build_zchunk(0x2015, b2015, version=21)
    b200a = (
        c2015 + bytes([after_2015_flag, 0])
        + stub
        + b"\x13\x00\x00" + struct.pack("<H", 0x3D09) + b"\x00" + struct.pack("<Hi", 0x0017, -1)
        + _z_2038(0)
        + struct.pack("<I", 2)
        + stub
        + _z_2038(0)
    )
    return build_zchunk(outer_tag, build_zchunk(0x200A, b200a, version=10), version=1)


def build_audio_mixer_strip_261c(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    output_bus: OutputBusSpec | tuple[int, bytes, str] | None,
    *,
    track_ordinal_1based: int,
    id_base: int,
    playlist_index: int = 0,
    color_index: int = 0xFFFE,
    track_format: str | None = None,
    send_uuids16: Sequence[bytes] | None = None,
) -> bytes:
    """Synthesize a complete ``0x261C`` Audio track mixer strip (Mono, Stereo, or Surround)."""
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(playlist_index, 0xFFFF, "playlist_index")
    _check_uint(color_index, 0xFFFF, "color_index")
    _lw, _mw, _ew, resolved_ch = resolve_track_format_codes(channels, track_format)
    c261b = _build_mixer_core_261b(
        track_name, track_uuid16, resolved_ch, output_bus,
        id_base=id_base, include_sends=True, is_folder=False,
        track_format=track_format, send_uuids16=send_uuids16,
    )
    c200b = _build_track_view_200b(
        color_index=color_index, track_ordinal_1based=track_ordinal_1based,
    )
    mid_gap = struct.pack("<IHHHH", playlist_index, 1, playlist_index, 0, 0xFFFF)
    tail = (b"\x00" * 17) + struct.pack("<I", playlist_index) + b"\x01" + (b"\x00" * 14) + b"\x01"
    return build_zchunk(0x261C, c261b + mid_gap + c200b + tail, version=6)


def build_aux_or_rf_mixer_strip_261e(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    output_bus: OutputBusSpec | tuple[int, bytes, str] | None,
    *,
    is_routing_folder: bool = False,
    track_ordinal_1based: int,
    id_base: int,
    color_index: int = 0xFFFE,
    track_format: str | None = None,
    send_uuids16: Sequence[bytes] | None = None,
) -> bytes:
    """Synthesize a complete ``0x261E`` Aux Input or Routing Folder mixer strip (Mono, Stereo, or Surround)."""
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(color_index, 0xFFFF, "color_index")
    _lw, _mw, _ew, resolved_ch = resolve_track_format_codes(channels, track_format)
    c261b = _build_mixer_core_261b(
        track_name, track_uuid16, resolved_ch, output_bus,
        id_base=id_base, include_sends=True, is_folder=is_routing_folder,
        track_format=track_format, send_uuids16=send_uuids16,
    )
    c200d = _build_non_audio_view_container(
        0x200D,
        color_index=color_index,
        track_ordinal_1based=track_ordinal_1based,
        use_compact_stubs=is_routing_folder,
        after_2015_flag=0 if is_routing_folder else 1,
    )
    return build_zchunk(0x261E, c261b + c200d, version=1)


def build_master_mixer_strip_261d(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    output_bus: OutputBusSpec | tuple[int, bytes, str] | None,
    *,
    track_ordinal_1based: int,
    id_base: int,
    color_index: int = 0xFFFE,
    track_format: str | None = None,
    send_uuids16: Sequence[bytes] | None = None,
) -> bytes:
    """Synthesize a complete ``0x261D`` Master Fader mixer strip (Mono, Stereo, or Surround)."""
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(color_index, 0xFFFF, "color_index")
    _lw, _mw, _ew, resolved_ch = resolve_track_format_codes(channels, track_format)
    c261b = _build_mixer_core_261b(
        track_name, track_uuid16, resolved_ch, output_bus,
        id_base=id_base, include_sends=False,
        track_format=track_format, send_uuids16=send_uuids16,
    )
    c200c = _build_non_audio_view_container(
        0x200C,
        color_index=color_index,
        track_ordinal_1based=track_ordinal_1based,
        use_compact_stubs=False,
        after_2015_flag=1,
    )
    return build_zchunk(0x261D, c261b + c200c, version=1)


def build_vca_mixer_strip_261f(
    track_name: str,
    track_uuid16: bytes,
    *,
    track_ordinal_1based: int,
    color_index: int = 0xFFFE,
) -> bytes:
    """Synthesize a complete ``0x261F`` VCA Master mixer strip (v3)."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(color_index, 0xFFFF, "color_index")
    c102d = _build_track_identity_102d(track_name, track_uuid16)
    c2515 = _build_non_audio_view_container(
        0x2515,
        color_index=color_index,
        track_ordinal_1based=track_ordinal_1based,
        use_compact_stubs=False,
        after_2015_flag=0,
    )
    c2514 = build_zchunk(0x2514, b"\x00" * 33, version=9)
    curves = b"".join(b"\x01" + _build_auto_curve_260a(0) for _ in range(3))
    c2610 = build_zchunk(0x2610, c2514 + curves + b"\x00\x00", version=3)
    body = c102d + c2515 + b"\x01\x01\x00\x00\x00\x00" + c2610 + (b"\x00" * 5)
    return build_zchunk(0x261F, body, version=3)


def build_basic_folder_mixer_strip_263b(
    track_name: str,
    track_uuid16: bytes,
    *,
    track_ordinal_1based: int,
    color_index: int = 0xFFFE,
) -> bytes:
    """Synthesize a complete ``0x263B`` Basic Folder mixer strip (v5)."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(color_index, 0xFFFF, "color_index")
    c2619 = _build_track_identity_2619(track_name, track_uuid16, tail2=b"\x00\x01")
    c2434 = build_zchunk(0x2434, struct.pack("<I", 4) + b"\x00\x00\x00\x3c\x00", version=1)
    b2015 = (
        _z_2038(0)
        + b"\x00\x01" + struct.pack("<IH", 0, 0x005C) + (b"\x00" * 5) + struct.pack("<d", 0.5) + b"\x00\x00"
        + struct.pack("<HHIBI", color_index, 1, 0x3D09, 1, _DEFAULT_TRACK_HEIGHT_PX)
        + struct.pack("<IH", 2, 0x3D09) + (b"\x00" * 11) + struct.pack("<I", 7) + (b"\x00" * 4) + b"\x01"
        + c2434
        + struct.pack("<I", track_ordinal_1based)
        + _z_2038(0)
        + (b"\x00" * 9) + struct.pack("<I", 0)
    )
    c2015 = build_zchunk(0x2015, b2015, version=21)
    b200a = (
        c2015 + b"\x00\x00"
        + _z_2037()
        + struct.pack("<HiHi", 0x0013, -1, 0x0013, -1)
        + _z_2037()
        + (b"\x00" * 4)
        + _z_2037()
        + _z_2037()
    )
    c4701 = build_zchunk(0x4701, build_zchunk(0x200A, b200a, version=10), version=2)
    return build_zchunk(0x263B, c2619 + b"\x01\x00\x00" + c4701 + b"\x00", version=5)


def _build_midi_control_2611(*, is_instrument: bool) -> bytes:
    b2036 = (
        bytes([0x60]) + (b"\x00" * 7) + bytes([0x40]) + (b"\x00" * 7)
        + bytes([0x80, 0xFF, 0x00, 0xC0, 1 if is_instrument else 0, 0x00, 0x60])
        + (b"\x00" * 44)
    )
    c2036 = build_zchunk(0x2036, b2036, version=7)
    return build_zchunk(0x2611, c2036 + b"\x01" + _build_auto_curve_260a(0, ticks_timebase=True), version=1)


def _build_midi_view_2010(*, color_index: int, track_ordinal_1based: int) -> bytes:
    c2434 = build_zchunk(0x2434, struct.pack("<I", 4) + b"\x00\x00\x00\x3c\x00", version=1)
    c2580 = _z_2580(_z_203a(0x0303))
    b2015 = (
        _z_203a(0x0101)
        + b"\x00\x01" + struct.pack("<IH", 0, 0x005C) + (b"\x00" * 5) + struct.pack("<d", 33.0 / 62.0) + b"\x00"
        + b"\x02" + struct.pack("<HH", color_index, 1)
        + struct.pack("<IBI", 0xC350, 1, _DEFAULT_TRACK_HEIGHT_PX)
        + struct.pack("<II", 2, 0xC350) + (b"\x00" * 9) + struct.pack("<I", 7) + (b"\x00" * 4) + b"\x01"
        + c2434
        + struct.pack("<I", track_ordinal_1based)
        + _z_203a(0x0101)
        + b"\x00" + struct.pack("<I", 1)
        + c2580
        + struct.pack("<II", 0, 0)
    )
    c2015 = build_zchunk(0x2015, b2015, version=21)
    b200a = (
        c2015 + b"\x00\x00"
        + _z_203a(0x0101)
        + b"\x13\x00\x00" + struct.pack("<H", 0x3D09) + b"\x00" + struct.pack("<Hi", 0x0017, -1)
        + _z_203a(0x0101)
        + struct.pack("<I", 2)
        + _z_203a(0x0101)
        + _z_203a(0x0101)
    )
    tail = struct.pack("<IHHddB", 0, 1, 0x4060, -1.0, -1.0, 0) + struct.pack("<I", 0xFFFF_FFFF)
    return build_zchunk(0x2010, build_zchunk(0x200A, b200a, version=10) + tail, version=5)


def build_midi_track_1057(track_name: str, midi_uuid16: bytes) -> bytes:
    """Build one ``0x1058`` -> ``0x1057`` (v4) MIDI / Instrument playlist entry."""
    _check_bytes_len(midi_uuid16, 16, "midi_uuid16")
    c103d_body = (
        bytes([0x45]) + (b"\x00" * 3)
        + struct.pack("<dd", 240_000.0, 120_000.0)
        + struct.pack("<III", 5, 3, 2)
        + (b"\x00" * 8) + struct.pack("<I", 100)
        + (b"\x00" * 4) + struct.pack("<I", 100) + (b"\x00" * 7)
    )
    c103d = build_zchunk(0x103D, c103d_body, version=4)
    b2502 = (
        b"\x01\x01\x00\x01" + c103d
        + struct.pack("<BBHH", 1, 0, 100, 100) + (b"\x00" * 5) + b"\x01\x00"
        + struct.pack("<H", 0x0EA6) + (b"\x00" * 5) + struct.pack("<HB", 0x03C0, 0)
        + (b"\x00" * 7) + struct.pack("<HH", 1, 100) + b"\x00" + struct.pack("<H", 1000)
        + (b"\x00" * 8) + struct.pack("<HB", 0xAA32, 5) + (b"\x00" * 4)
        + struct.pack("<II", 1, 1) + (b"\x00" * 10) + struct.pack("<IH", 100, 1)
        + b"\x7f\x00\x00\x00\x00\x3c\x00\x00"
    )
    c2502 = build_zchunk(0x2502, b2502, version=2)
    return build_zchunk(0x1057, encode_lp_str(track_name) + (b"\x00" * 4) + c2502 + b"\x02" + midi_uuid16, version=4)


def build_midi_mixer_strip_2620(
    track_name: str,
    track_uuid16: bytes,
    *,
    track_ordinal_1based: int,
    midi_index: int = 0,
    color_index: int = 0xFFFE,
) -> bytes:
    """Synthesize a complete ``0x2620`` (v8) MIDI track mixer strip cleanly from structured subchunks."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(midi_index, 0xFFFF, "midi_index")
    _check_uint(color_index, 0xFFFF, "color_index")
    c102d = _build_track_identity_102d(track_name, track_uuid16)
    c2611 = _build_midi_control_2611(is_instrument=False)
    c2010 = _build_midi_view_2010(color_index=color_index, track_ordinal_1based=track_ordinal_1based)
    c206f = build_zchunk(0x206F, struct.pack("<I", 1), version=2)
    gap13 = struct.pack("<IIIB", midi_index, 1, midi_index, 1)
    tail23 = b"\x01" + struct.pack("<I", midi_index) + b"\x01" + (b"\x00" * 17)
    return build_zchunk(0x2620, c102d + gap13 + c2611 + c2010 + (b"\x00" * 8) + c206f + tail23, version=8)


def build_instrument_mixer_strip_2621(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    output_bus: OutputBusSpec | tuple[int, bytes, str] | None,
    *,
    track_ordinal_1based: int,
    id_base: int,
    midi_index: int,
    color_index: int = 0xFFFE,
    send_uuids16: Sequence[bytes] | None = None,
) -> bytes:
    """Synthesize a complete ``0x2621`` (v17) Instrument track mixer strip (Mono or Stereo)."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    if isinstance(channels, bool) or channels not in (1, 2):
        raise PtxValidationError(f"Instrument track channels must be 1 or 2, got {channels!r}")
    _check_uint(track_ordinal_1based, 0xFFFF_FFFF, "track_ordinal_1based")
    _check_uint(id_base, 0xFFFF_FFF5, "id_base")
    _check_uint(midi_index, 0xFFFF, "midi_index")
    _check_uint(color_index, 0xFFFF, "color_index")
    is_stereo = channels == 2
    ch_b = 1 if is_stereo else 0
    out_260e, bus_ch = _resolve_output_bus_260e(output_bus)
    send_ids = tuple(send_uuids16) if send_uuids16 is not None else tuple(uuid.uuid4().bytes_le for _ in range(10))
    if len(send_ids) != 10 or any(len(u) != 16 for u in send_ids):
        raise PtxValidationError("send_uuids16 must contain ten 16-byte UUIDs")

    send_260d = _build_empty_send_260d(is_stereo=is_stereo)
    sends_blob = bytearray(struct.pack("<I", 10))
    for slot_idx in range(10):
        if slot_idx > 0:
            sends_blob.extend(struct.pack("<H", slot_idx))
        sends_blob.extend(send_260d)

    ctrl63 = (
        b"\x01\x01" + struct.pack("<H", 10) + struct.pack("<10I", *(id_base + i for i in range(10)))
        + (b"\x00" * 8)
        + struct.pack("<IHHHB", midi_index, 1, midi_index, 0, 1)
    )
    sends_uuid_block = (
        (b"\x00" * 28) + struct.pack("<I", 0xFFFF_FFFF) + b"\x00\x00\xff\x7f"
        + struct.pack("<H", 10) + b"".join(send_ids)
        + bytes([ch_b, 1 if not is_stereo else 2, 0, 0, 0, 1, 0, ch_b]) + (b"\x00" * 29)
    )
    body = (
        _build_track_identity_102d(track_name, track_uuid16)
        + bytes([ch_b, 0xFF, 0xFF, 1])
        + _build_empty_inserts_2627(11)
        + _build_main_channel_260d(is_stereo=is_stereo, output_bus_260e=out_260e, ticks_timebase=True)
        + bytes(sends_blob)
        + ctrl63
        + _build_midi_view_2010(color_index=color_index, track_ordinal_1based=track_ordinal_1based)
        + (b"\x00" * 8)
        + build_zchunk(0x206F, struct.pack("<I", 1), version=2)
        + _build_midi_control_2611(is_instrument=True)
        + sends_uuid_block
        + _build_output_mirror_4856(out_260e, bus_channels=bus_ch)
        + b"\x00\x00"
    )
    return build_zchunk(0x2621, body, version=17)


# ── Track directory, playlists, audio files, clips, volumes ──────────


def build_track_summary_2519(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    visible_order_1based: int,
    *,
    track_type: str = "Audio",
    track_format: str | None = None,
) -> bytes:
    """Build one track summary row for Table 1 of ``0x2519``."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    _check_uint(visible_order_1based, 0xFFFF, "visible_order_1based")
    tinfo = TRACK_TYPE_TO_251A.get(track_type)
    if tinfo is None:
        raise PtxValidationError(f"Unsupported track_type for 0x2519: {track_type!r}")
    type_code, _is_folder = tinfo
    if track_type in ("Vca", "BasicFolder", "Midi"):
        legacy_w = 0
    else:
        legacy_w, _mw, _ew, _ch = resolve_track_format_codes(channels, track_format)
    return (
        struct.pack("<H", type_code)
        + encode_lp_str(track_name)
        + bytes([legacy_w, 0])
        + track_uuid16
        + struct.pack("<HB", visible_order_1based, 0)
    )


def build_track_entry_251a(
    track_name: str,
    track_uuid16: bytes,
    channels: int,
    visible_order_1based: int,
    *,
    color_index: int = 0xFFFE,
    has_clips: bool = True,
    track_type: str = "Audio",
    track_format: str | None = None,
) -> bytes:
    """Build one ``0x251A`` (v10) track directory entry for Pass 1 & Pass 2 of ``0x2519``."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    _check_uint(visible_order_1based, 0xFFFF, "visible_order_1based")
    _check_uint(color_index, 0xFFFF, "color_index")
    tinfo = TRACK_TYPE_TO_251A.get(track_type)
    if tinfo is None:
        raise PtxValidationError(f"Unsupported track_type for 0x251A: {track_type!r}")
    type_code, is_folder = tinfo
    if track_type in ("Vca", "BasicFolder", "Midi"):
        legacy_w = mid_w = ext_w = 0
    else:
        legacy_w, mid_w, ext_w, _ch = resolve_track_format_codes(channels, track_format)
    clips_b = 1 if (track_type == "Audio" and has_clips) else 0
    c4420 = build_zchunk(0x4420, b"\x00\x00", version=1)
    body = (
        struct.pack("<H", type_code)
        + encode_lp_str(track_name)
        + bytes([legacy_w, 0])
        + track_uuid16
        + struct.pack("<H", visible_order_1based)
        + (b"\x00" * 4)
        + track_uuid16
        + bytes([mid_w, 0])
        + c4420
        + bytes([1 if is_folder else 0, 0, ext_w, 0, 1, 1, clips_b, 0, 0])
        + struct.pack("<H", color_index)
    )
    return build_zchunk(0x251A, body, version=10)


def build_track_uuid_entry_210b(
    track_name: str,
    track_uuid16: bytes,
    *,
    type_code: int = 0,
) -> bytes:
    """Build one ``0x210B`` (v1) entry inside ``0x2107``."""
    _check_bytes_len(track_uuid16, 16, "track_uuid16")
    _check_uint(type_code, 0xFF, "type_code")
    body = bytes([0, 0, 0, type_code]) + encode_lp_str(track_name) + track_uuid16 + (b"\x00" * 16)
    return build_zchunk(0x210B, body, version=1)


def build_playlist_1014_v9(
    playlist_name: str,
    lane_indices: Sequence[int],
    playlist_uuid16: bytes,
    *,
    is_stereo: bool = False,
    track_format: str | None = None,
) -> bytes:
    """Build a Pro Tools v12+ ``0x1014`` (v9) playlist entry (Mono, Stereo, or Surround)."""
    channels_arg = None if track_format is not None else (2 if is_stereo else 1)
    _lw, _mw, ext_w, expected_lanes = resolve_track_format_codes(channels_arg, track_format)
    if len(lane_indices) != expected_lanes:
        raise PtxValidationError(
            f"Expected {expected_lanes} lane index(es) for format {track_format or ('Stereo' if is_stereo else 'Mono')}, got {len(lane_indices)}"
        )
    return serialize_playlist_1014(
        playlist_name, lane_indices, playlist_uuid16, format_code=ext_w, version=9,
    )


def build_audio_file_entry_1003(
    sample_rate: int,
    channels: int,
    bit_depth: int,
    length_samples: int,
    *,
    file_id8: bytes,
    smpte_umid32: bytes,
    filetime_u64: int,
    tree_node_index: int,
) -> bytes:
    """Build a ``0x1004`` -> ``0x1003`` (v9) WAV audio file descriptor with BWF/UMID linkage."""
    _check_bytes_len(file_id8, 8, "file_id8")
    _check_bytes_len(smpte_umid32, 32, "smpte_umid32")
    _check_uint(filetime_u64, 0xFFFF_FFFF_FFFF_FFFF, "filetime_u64")
    _check_uint(tree_node_index, 0xFFFF_FFFF, "tree_node_index")
    tail16 = b"\x00\x00\x00\x00\x00\x00\x00\x2a" + file_id8
    c1001 = serialize_audio_desc_1001(
        sample_rate, channels, bit_depth, length_samples,
        format_code=0x03, tail16=tail16, version=2,
    )
    c1033 = build_zchunk(0x1033, b"", version=2)
    c4301 = build_zchunk(0x4301, b"\x00" * 32, version=1)
    guid16 = uuid.uuid4().bytes_le
    ch_flag = 1 if channels >= 2 else 0
    b2106 = (
        (b"\x00" * 29)
        + struct.pack("<Q", filetime_u64)
        + b"\x01\x00\x2c\x00"
        + (b"\x00" * 51)
        + struct.pack("<Q", filetime_u64)
        + b"\x00\x00\x00"
        + struct.pack("<I", ch_flag)
        + (b"\x00" * 15)
        + guid16
        + c4301
        + (b"\x00" * 17)
        + bytes([ch_flag])
        + smpte_umid32
        + (b"\x00" * 7)
        + struct.pack("<I", ch_flag)
        + (b"\x00" * 4)
    )
    c2106 = build_zchunk(0x2106, b2106, version=38)
    return build_zchunk(
        0x1003,
        struct.pack("<I", tree_node_index) + c1001 + c1033 + c2106 + b"\x00\x00\x00\x00",
        version=9,
    )


def _build_clip_mdchun_trailer_4403() -> bytes:
    """Build the default empty ``0x4403`` + ``MdChun`` (``MdNLB``/``MdES``/``MdTEL``) clip metadata header.

    ``MdChun``'s 32-bit size spans its child sub-records plus the 17-byte ``pt_uuid16 + 0x01`` tail that
    immediately follows this header inside ``0x2629``.
    """
    c1000 = build_zchunk(0x1000, b"\x00" * 18, version=0)
    c4403 = build_zchunk(0x4403, c1000 + b"\x00", version=1)
    md_nlb_body = (b"\x00" * 8) + struct.pack("<IIHH", 0x0B, 0, 3, 0x12) + (b"\x00" * 2)
    md_nlb = b"MdNLB" + struct.pack("<HI", 3, len(md_nlb_body)) + md_nlb_body
    md_tel = b"MdTEL" + struct.pack("<HI", 1, 4) + (b"\x00" * 4)
    md_es = b"MdES" + struct.pack("<HI", 1, len(md_tel)) + md_tel
    md_chun_body = md_nlb + (b"\x00" * 4) + md_es
    return c4403 + b"\x00\x00\x01\x00\x7f" + b"MdChun" + struct.pack("<HI", 1, len(md_chun_body) + 17) + md_chun_body


def build_whole_file_clip_2629(
    clip_name: str,
    length_samples: int,
    *,
    audio_file_index: int,
    channel_index: int,
    clip_guid16: bytes,
    pt_uuid16: bytes,
    color_index: int = 0xFFFE,
    start_sample: int = 0,
    sync_point_samples: int = 0,
    orig_timestamp: int = 0,
    user_timestamp: int = 0,
) -> bytes:
    """Build a ``0x262A`` -> ``0x2629`` (v11) whole-file or sub-clip audio descriptor."""
    _check_bytes_len(clip_guid16, 16, "clip_guid16")
    _check_bytes_len(pt_uuid16, 16, "pt_uuid16")
    _check_uint(audio_file_index, 0xFFFF_FFFF, "audio_file_index")
    _check_uint(channel_index, 0xFFFF, "channel_index")
    _check_uint(color_index, 0xFFFF, "color_index")
    b2628 = (
        encode_lp_str(clip_name)
        + serialize_clip_core_2628_dims(
            start_sample,
            length_samples,
            sync_point_samples,
            orig_timestamp=orig_timestamp,
            user_timestamp=user_timestamp,
        )
        + struct.pack("<H", color_index)
        + struct.pack("<IHHH", 0, 0xFFFF, 4, 4)
        + (b"\x00" * 21)
        + struct.pack("<IH", 0xFFFF_FFFF, 0)
        + clip_guid16
    )
    c2628 = build_zchunk(0x2628, b2628, version=5)
    after_2628 = (
        struct.pack("<IHff", audio_file_index, channel_index, 1.0, 1.0)
        + (b"\x00" * 8)
        + b"\xff"
        + clip_guid16
        + (b"\x00" * 9)
    )
    body = (
        c2628
        + after_2628
        + _build_clip_mdchun_trailer_4403()
        + pt_uuid16
        + b"\x01"
        + struct.pack("<II", audio_file_index, 0)
    )
    return build_zchunk(0x2629, body, version=11)


def build_volume_entry_0f3c(
    volume_serial_u32: int,
    volume_label: str,
    root_path: str,
) -> bytes:
    """Build one ``0x0F3C`` (v1) volume descriptor entry for ``0x0F3D``."""
    _check_uint(volume_serial_u32, 0xFFFF_FFFF, "volume_serial_u32")
    return build_zchunk(
        0x0F3C,
        encode_lp_str(volume_label) + struct.pack("<I", volume_serial_u32) + encode_lp_str(root_path),
        version=1,
    )


def build_volume_table_0f3d(
    volume_serial_u32: int,
    volume_label: str,
    root_path: str,
) -> bytes:
    """Build a top-level ``0x0F3D`` volume table containing one ``0x0F3C`` entry."""
    return build_zchunk(0x0F3D, struct.pack("<I", 1) + build_volume_entry_0f3c(volume_serial_u32, volume_label, root_path), version=1)
