"""100% blob-free, donorless Pro Tools ``.ptx`` / ``.ptxt`` skeleton synthesizer.

Constructs a minimal ~28-chunk clean-room Pro Tools session or template from scratch
without requiring any external donor ``.ptxt`` file, paired with the deterministic 2-pass
``build_index_0002_from_scratch()`` directory builder.

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Sequence
import base64
import secrets
import struct
from typing import Literal
import zlib

from .codec import encrypt_ptx, find_zchunk_offset, normalize_ptx_uuid16, read_zchunk_at, resize_zchunk_ancestors, validate_index_0002
from .models import (
    PTX_MAGIC,
    VALID_PROTOOLS_BIT_DEPTHS,
    VALID_PROTOOLS_SAMPLE_RATES,
    PtxBusRequest,
    PtxCorruptFileError,
    PtxKeySignature,
    PtxMeterEvent,
    PtxTempoEvent,
    PtxValidationError,
)
from .units import parse_fps_code
from .writer_blueprints import build_signal_path_2602, resolve_track_format_codes
from .writer_index import build_index_0002_from_scratch
from .writer_primitives import build_zchunk, encode_lp_str, generate_ptx_uuid, serialize_index_0002
from .writer_timing import (
    RC_BASE_MAP,
    build_keysig_chunks,
    build_meter_chunk_2029,
    build_pull_chunk_2023,
    build_tempo_chunk_2028,
    build_transport_chunk_2058,
    compute_start_frames_204d,
)

_ID_MARK = b"\x2a\x00\x00\x00"


def build_session_format_1028(
    *,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    audio_format: str = "WAV",
    is_interleaved: bool = True,
) -> bytes:
    """Build a clean-room ``0x1028`` (v10) session audio format Z-chunk."""
    if sample_rate not in VALID_PROTOOLS_SAMPLE_RATES:
        raise PtxValidationError(f"Unsupported sample_rate: {sample_rate}")
    if bit_depth not in VALID_PROTOOLS_BIT_DEPTHS:
        raise PtxValidationError(f"Unsupported bit_depth: {bit_depth}")
    fmt_u = audio_format.strip().upper()
    if fmt_u not in ("WAV", "WAVE", "BWF", "AIFF", "AIF"):
        raise PtxValidationError(f"Unsupported audio_format: {audio_format!r}")
    is_aiff = fmt_u in ("AIFF", "AIF")
    is_float = bit_depth == 32
    stored_bd = 24 if is_float else bit_depth
    fl = 1 if is_float else 0
    body = (
        bytes([4 if is_aiff else 3, stored_bd])
        + struct.pack("<I", sample_rate)
        + (b"\x00" * 5)
        + b"\x02"
        + struct.pack("<I", 0)
        + (b"\x00" * 5)
        + bytes([2, 2, fl, 1 if is_interleaved else 0])
        + struct.pack("<I", bit_depth)
        + b"\x00\x00"
    )
    return build_zchunk(0x1028, body, version=10)


def build_product_info_0003(
    *,
    product_name: str = "Pro Tools",
    version: str = "2026.11.0",
    os_name: str = "Windows",
) -> bytes:
    """Build a clean-room ``0x0003`` (v4) Pro Tools product metadata Z-chunk."""
    parts = [int(p) for p in version.split(".")[:3] if p.isdigit()]
    maj = parts[0] % 100 if len(parts) > 0 else 26
    minor = parts[1] if len(parts) > 1 else 11
    patch = parts[2] if len(parts) > 2 else 0
    creator_id = secrets.token_bytes(8)
    body = (
        b"\x06"
        + encode_lp_str(product_name)
        + struct.pack("<4I", 3, maj, minor, patch)
        + encode_lp_str(version)
        + b"\x01" + encode_lp_str("Release")
        + b"\x00" + encode_lp_str("Pro Tools Session File")
        + b"\x06\x00" + encode_lp_str(os_name)
        + (b"\x00" * 4) + struct.pack("<I", 5) + b"\x00"
        + _ID_MARK + creator_id
    )
    return build_zchunk(0x0003, body, version=4)


def build_timecode_204d(
    *,
    fps_code: int = 1,
    start_timecode: str = "01:00:00:00",
    session_length: str = "24:00:00:00",
) -> bytes:
    """Build a clean-room ``0x204D`` (v5) timecode & session start Z-chunk."""
    rc = parse_fps_code(fps_code)
    rc_base = RC_BASE_MAP.get(rc, rc)
    sf, sf2 = compute_start_frames_204d(rc, start_timecode)
    body = (
        struct.pack("<I", rc_base)
        + (b"\x00" * 5)
        + struct.pack("<I", sf)
        + (b"\x00" * 4)
        + struct.pack("<II", 1, rc_base)
        + encode_lp_str(session_length)
        + struct.pack("<III", rc, sf2, rc)
        + encode_lp_str(start_timecode)
    )
    return build_zchunk(0x204D, body, version=5)


def build_edit_mode_2024(edit_mode: int = 3) -> bytes:
    """Build a clean-room ``0x2024`` (v6) edit mode & grid strings Z-chunk."""
    grid_strs = (
        (0, "    0| 0| 060"), (1, "   0:00.001"), (2, "00:00:00:00.01"),
        (3, "     0+00.01"), (4, "          1"),
    )
    f3e = bytearray(struct.pack("<I", len(grid_strs)))
    for idx, s in grid_strs:
        f3e.append(idx)
        f3e.extend(encode_lp_str(s))
    body = struct.pack("<I", edit_mode) + b"\x01\x00" + build_zchunk(0x0F3E, bytes(f3e), version=1) + b"\x00"
    return build_zchunk(0x2024, body, version=6)


def build_edit_tool_2056(*, edit_mode: int = 3, edit_tool: int = 4, smart_tool: bool = False) -> bytes:
    """Build a clean-room ``0x2056`` (v6) edit tool & smart-tool Z-chunk."""
    d = bytearray(41)
    d[0] = 1 if smart_tool else 0
    struct.pack_into("<III", d, 9, 4, edit_tool, edit_mode)
    struct.pack_into("<IIH", d, 31, 2, 1, 0x0050)
    return build_zchunk(0x2056, bytes(d), version=6)


def build_minimal_2603_io(
    *,
    main_out_name: str = "Out 1-2",
    buses: Sequence[PtxBusRequest] = (),
    io_preset: Literal["stereo", "5.1"] = "stereo",
) -> bytes:
    """Build a portable clean-room ``0x2603`` (v2) signal-path table (no ``0x1022`` needed)."""
    entries: list[bytes] = []
    main_u16 = generate_ptx_uuid()
    if io_preset == "5.1":
        entries.append(
            build_signal_path_2602(
                main_out_name, main_u16, [1, 2, 3, 4, 5, 6],
                track_format="5.1", is_mapped_to_output=True,
            )
        )
        ch_cursor = 8
    else:
        entries.append(
            build_signal_path_2602(
                main_out_name, main_u16, [1, 2],
                track_format="Stereo", is_mapped_to_output=True,
            )
        )
        base_out = main_out_name.rsplit(" ", 1)[0] if " " in main_out_name else main_out_name
        for i in (1, 2):
            entries.append(
                build_signal_path_2602(
                    f"{base_out} {i}", generate_ptx_uuid(), [i],
                    track_format="Mono", is_mapped_to_output=False,
                    parent_io_index=1, parent_uuid16=main_u16,
                )
            )
        ch_cursor = 4

    for req in buses:
        _lw, _mw, _ew, nch = resolve_track_format_codes(None, req.track_format)
        bus_u16 = normalize_ptx_uuid16(req.uuid_hex) if req.uuid_hex else generate_ptx_uuid()
        ch_list = list(range(ch_cursor, ch_cursor + nch))
        parent_io = len(entries) + 1
        entries.append(build_signal_path_2602(req.name, bus_u16, ch_list, track_format=req.track_format))
        if req.create_subpaths and nch == 2:
            for suffix, ch_num in (("L", ch_list[0]), ("R", ch_list[1])):
                entries.append(
                    build_signal_path_2602(
                        f"{req.name}.{suffix}", generate_ptx_uuid(), [ch_num],
                        track_format="Mono", parent_io_index=parent_io, parent_uuid16=bus_u16,
                    )
                )
        ch_cursor += nch
    return build_zchunk(0x2603, struct.pack("<I", len(entries)) + b"".join(entries), version=2)


def build_default_202b_all_group(track_count: int = 0) -> bytes:
    """Build a canonical ``0x202B`` (v4) group table containing the standard ``<ALL>`` group."""
    members = struct.pack(f"<{track_count}H", *range(track_count)) if track_count > 0 else b""
    e8e = bytearray(62)
    e8e[0] = e8e[1] = e8e[8] = 1
    d = (
        encode_lp_str("<ALL>")
        + b"\x02"
        + struct.pack("<I", 0xFFFF_FFFF)
        + b"\x00\x00"
        + struct.pack("<I", track_count) + members
        + b"\xfe\xff"
        + struct.pack("<II", 0x0001_8010, 0)
        + b"\xff\xff"
        + build_zchunk(0x258E, bytes(e8e), version=5)
    )
    g_all = build_zchunk(0x202A, d, version=5)
    body = struct.pack("<I", 1) + g_all + struct.pack("<I", 1) + g_all + b"\x00\x00"
    return build_zchunk(0x202B, body, version=4)


def build_empty_2519() -> bytes:
    """Build an empty ``0x2519`` (v9) track directory matching canonical Pro Tools structure."""
    c251c_all = b"".join(
        build_zchunk(0x251C, struct.pack("<I", i) + b"\x00\x00\x00" + struct.pack("<I", i), version=2)
        for i in range(5)
    )
    tail = (
        b"\x00\x00" + struct.pack("<I", 24) + (b"\x00" * 6)
        + build_zchunk(0x2716, b"\x00" * 4, version=1)
        + build_zchunk(0x4422, b"\x00\x00", version=1)
        + build_zchunk(0x4420, b"\x00\x00", version=1)
        + build_zchunk(0x251B, struct.pack("<I", 5) + c251c_all, version=1)
        + build_zchunk(0x483D, b"\x00\x00", version=1)
    )
    body = b"\x01\x00" + (b"\x00" * 12) + struct.pack("<II", 0, 0) + tail
    return build_zchunk(0x2519, body, version=9)


def build_empty_2107() -> bytes:
    """Build an empty ``0x2107`` (v5) track UUID directory."""
    return build_zchunk(0x2107, (b"\x00" * 8) + b"\x01" + struct.pack("<I", 0), version=5)


def _derive_xor_delta_from_seed(xor_value: int) -> int:
    for i in range(256):
        if ((i * 11) & 0xFF) == (xor_value & 0xFF):
            return (-i) & 0xFF
    return 0


def assemble_ptx_buffer_from_chunks(
    chunks: Sequence[bytes], *, xor_seed: int = 0x53,
) -> tuple[bytearray, int, int]:
    """Assemble top-level Z-chunks into a 2-pass validated decrypted ``(data, xor_delta, k0)`` tuple."""
    body = b"".join(chunks)
    seed_byte = xor_seed & 0xFF
    header = PTX_MAGIC + bytes([0x00, 0x05, seed_byte])
    dir_pos = len(header) + 11 + len(body)
    root = b"\x5a\x01\x00\x04\x00\x00\x00" + struct.pack("<I", dir_pos)
    plain_pass1 = header + root + body + build_zchunk(0x0002, b"", version=2)
    index = build_index_0002_from_scratch(plain_pass1)
    plain_final = header + root + body + serialize_index_0002(index)
    if not validate_index_0002(plain_final):
        raise PtxCorruptFileError("Assembled donorless .ptx failed validate_index_0002")
    delta = _derive_xor_delta_from_seed(seed_byte)
    return bytearray(plain_final), delta, 0


_DEFAULT_EMPTY_2587_ZLIB_B64 = (
    "eNqdVL9rFEEU/t7u7f3YzY+LISgW5yosRE7CbBIVU8hBcuEuGI3JYbF1ogZMCHJ2NlaCpha8Wv8DsRQt7UUEGysrC8t0"
    "+s3M3mYXLiq+25n33sybb957894lgvMe8DRKXJyhcDsCfACzj/b7u/0HO9sXqUBIcCgkgoELPI8SBxeob0YuKM5QnArP"
    "cl7kOKgAb119TJ9oYI98K5Iv1Pb08prYLcME2xR/qMHO0f16683g46vP12ZaU0Bmg4wtiXVFhH5c4cJhVOc8D1QhC9yC"
    "OBAXUoJ4kDLEh1QgNQitA+AqcJlYlzSY76SByfENX43kI08M7xRZpYMRJENBg/ECrHdXumF7pdu7tTlGdflGdyNsr662"
    "l3tbGaALjXWzkyKvd/bvPewPxxD1xM01KbrAVJT1S+T8Syp4rWEifCjlLGdftjyMUwhJ6rH+5hdVYBfUklJzsVITVJVW"
    "zBfPKTWWnghV0+jBUCfxgGfcDUdN05jGaf7wSQF8+QOygkc2zg6Nn+kCXKDwJCruv28BkybDvlsqV2uBNy4Tk/WkjCYX"
    "74SZYSkdbuG4k6Zzw5avg3dkd0O77GQmdmb9I402NulRKpceHXs+PbHOWC49cdPo+n6TlgyLQPH/YXkWSynt3S9SoeZG"
    "UdaXznFfVjmf4/hZAxpe3riB79C9eUJR/+Em7YzuN0haf4cWxLTWCxRay9Bu1s3/1lCFoFzz2LmOwV+o0BQWMwnY+0Av"
    "kiOy66XhH4z28ptVfH+UL6KL4zcwXXLs"
)


def build_empty_ui_state_2587() -> bytes:
    """Build a canonical 0-track Pro Tools ``0x2587`` Edit/Mix window UI-state container."""
    return zlib.decompress(base64.b64decode(_DEFAULT_EMPTY_2587_ZLIB_B64))


def build_ui_state_2587_for_tracks(entries_2589: Sequence[bytes]) -> bytes:
    """Populate a canonical ``0x2587`` UI-state chunk with *entries_2589* (one ``0x2589`` per track)."""
    raw = bytearray(build_empty_ui_state_2587())
    if not entries_2589:
        return bytes(raw)
    c2551_off = find_zchunk_offset(raw, 0x2551, 9)
    c258b_off = find_zchunk_offset(raw, 0x258B, c2551_off + 9)
    c258a_off = find_zchunk_offset(raw, 0x258A, c258b_off + 9)
    _t81, _r81, after_81 = read_zchunk_at(bytes(raw), c258a_off + 9, expected_tag=0x2581)
    blob = b"".join(entries_2589)
    struct.pack_into("<I", raw, after_81, len(entries_2589))
    raw[after_81 + 4 : after_81 + 4] = blob
    resize_zchunk_ancestors(raw, (c258a_off, c258b_off, c2551_off, 0), len(blob))
    return bytes(raw)


def create_blank_ptx_decrypted(
    *,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    audio_format: str = "WAV",
    is_interleaved: bool = True,
    fps_code: int = 1,
    start_timecode: str = "01:00:00:00",
    session_length: str = "24:00:00:00",
    tempo_bpm: float = 120.0,
    meter: tuple[int, int] = (4, 4),
    key_signatures: Sequence[PtxKeySignature] = (),
    pull_code: int | None = None,
    main_out_name: str = "Out 1-2",
    buses: Sequence[PtxBusRequest] = (),
    io_preset: Literal["stereo", "5.1"] = "stereo",
    loop_playback: bool = False,
    record_mode: int = 0,
    xor_seed: int = 0x53,
) -> tuple[bytearray, int, int]:
    """Synthesize a validated decrypted blank ``.ptx`` buffer tuple ``(data, xor_delta, k0)``."""
    b2028 = build_tempo_chunk_2028([PtxTempoEvent(0, tempo_bpm)], sample_rate=sample_rate)
    b2029 = build_meter_chunk_2029([PtxMeterEvent(0, meter[0], meter[1], bar=1)])
    t_uid, m_uid = generate_ptx_uuid(), generate_ptx_uuid()
    b2718 = build_zchunk(
        0x2718,
        build_zchunk(0x2619, encode_lp_str("Tempo") + b"\x00\x00" + struct.pack("<I", 1) + b"\x00" + t_uid[4:] + t_uid + (b"\x00" * 8) + b"\x01" + (b"\x00" * 36) + build_zchunk(0x4301, b"\x00" * 32, version=1) + t_uid + b"\x00\x00", version=9)
        + b2028 + struct.pack("<d", float(tempo_bpm)) + b"\x01\x05\x00",
        version=2,
    )
    b2719 = build_zchunk(
        0x2719,
        build_zchunk(0x2619, encode_lp_str("Meter") + b"\x00\x00" + struct.pack("<I", 1) + b"\x00" + m_uid[4:] + m_uid + (b"\x00" * 8) + b"\x01" + (b"\x00" * 36) + build_zchunk(0x4301, b"\x00" * 32, version=1) + m_uid + b"\x00\x00", version=9)
        + b2029,
        version=1,
    )
    empty_u32 = struct.pack("<I", 0)
    empty_103a = build_zchunk(0x103A, empty_u32, version=1)
    chunks: list[bytes] = [
        build_empty_2519(),
        build_session_format_1028(sample_rate=sample_rate, bit_depth=bit_depth, audio_format=audio_format, is_interleaved=is_interleaved),
        build_zchunk(0x0F3D, empty_u32, version=1),
        build_zchunk(0x1004, empty_u32 + empty_103a + empty_u32 + empty_103a, version=3),
        build_transport_chunk_2058(loop_playback=loop_playback, record_mode=record_mode),
        build_edit_tool_2056(),
        build_edit_mode_2024(),
        build_zchunk(0x2637, empty_u32, version=1),
        build_zchunk(0x262C, b"\x00" * 8, version=1),
        build_zchunk(0x2632, empty_u32, version=1),
        build_zchunk(0x262A, empty_u32, version=1),
        build_zchunk(0x2630, empty_u32, version=1),
        build_zchunk(0x262E, empty_u32, version=1),
        build_minimal_2603_io(main_out_name=main_out_name, buses=buses, io_preset=io_preset),
        build_zchunk(0x2000, empty_u32, version=1),
    ]
    if pull_code is not None:
        chunks.append(build_pull_chunk_2023(pull_code))
    chunks.extend([
        build_timecode_204d(fps_code=fps_code, start_timecode=start_timecode, session_length=session_length),
        build_zchunk(0x2634, empty_u32, version=1),
        b2718, b2028, b2719, b2029,
    ])
    if key_signatures:
        b271b, b2433 = build_keysig_chunks(key_signatures)
        chunks.extend([b271b, b2433])
    chunks.extend([
        build_zchunk(0x1054, empty_u32 + build_zchunk(0x4828, empty_u32, version=2), version=2),
        build_zchunk(0x1015, empty_u32 + build_zchunk(0x4829, empty_u32, version=2), version=2),
        build_zchunk(0x1058, empty_u32, version=1),
        build_zchunk(0x210C, empty_u32, version=1),
        build_empty_2107(),
        build_zchunk(0x2624, empty_u32, version=1),
        build_default_202b_all_group(0),
        build_zchunk(0x2030, empty_u32 + (b"\x00" * 8), version=5),
        build_empty_ui_state_2587(), build_product_info_0003(),
    ])
    return assemble_ptx_buffer_from_chunks(chunks, xor_seed=xor_seed)


def create_blank_ptx_bytes(
    *,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    audio_format: str = "WAV",
    is_interleaved: bool = True,
    fps_code: int = 1,
    start_timecode: str = "01:00:00:00",
    session_length: str = "24:00:00:00",
    tempo_bpm: float = 120.0,
    meter: tuple[int, int] = (4, 4),
    key_signatures: Sequence[PtxKeySignature] = (),
    pull_code: int | None = None,
    main_out_name: str = "Out 1-2",
    buses: Sequence[PtxBusRequest] = (),
    io_preset: Literal["stereo", "5.1"] = "stereo",
    loop_playback: bool = False,
    record_mode: int = 0,
    xor_seed: int | None = None,
    xor_delta: int = 0x53,
) -> bytes:
    """Synthesize a complete, valid, donor-free blank ``.ptx`` / ``.ptxt`` buffer from scratch."""
    seed = xor_seed if xor_seed is not None else xor_delta
    plain_buf, delta, k0 = create_blank_ptx_decrypted(
        sample_rate=sample_rate, bit_depth=bit_depth, audio_format=audio_format,
        is_interleaved=is_interleaved, fps_code=fps_code, start_timecode=start_timecode,
        session_length=session_length, tempo_bpm=tempo_bpm, meter=meter,
        key_signatures=key_signatures, pull_code=pull_code, main_out_name=main_out_name,
        buses=buses, io_preset=io_preset, loop_playback=loop_playback,
        record_mode=record_mode, xor_seed=seed,
    )
    return encrypt_ptx(bytes(plain_buf), delta, k0=k0)
