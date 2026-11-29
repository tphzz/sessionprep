"""Validated Pro Tools ``.ptx`` timing, meter, key-signature, pull, and transport patchers.

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Sequence
import struct
from typing import Any

from ._document import PtxBuffer, atomic_ptx_buffer, run_validated_bytes_patch
from .codec import find_zchunk_offset, iter_top_chunks, splice_top_chunk
from .models import (
    AUDIO_PULL_CODE_MAP,
    FPS_CODE_MAP,
    RECORD_MODE_MAP,
    PtxKeySignature,
    PtxMeterEvent,
    PtxTempoEvent,
    PtxValidationError,
)
from .units import (
    KeySpec,
    PullSpec,
    parse_fps_code,
    parse_key_signature,
    parse_pull_code,
    parse_record_mode_code,
)
from .writer_chunks import patch_session_audio_format_1028_decrypted
from .writer_index import apply_inserted_top_chunk_index_0002
from .writer_primitives import build_zchunk, parse_index_0002
from .writer_timing import (
    build_keysig_chunks as build_keysig_chunks,
    build_meter_chunk_2029 as build_meter_chunk_2029,
    build_pull_chunk_2023 as build_pull_chunk_2023,
    build_tempo_chunk_2028 as build_tempo_chunk_2028,
    build_transport_chunk_2058 as build_transport_chunk_2058,
    patch_204d_fps_in_buffer,
)


def _top_chunk_map(buf: bytearray) -> dict[int, Any]:
    return {c.tag: c for c in iter_top_chunks(bytes(buf), strict=True)}


def _insert_or_replace_top_chunk(ptx_buf: PtxBuffer, tag: int, new_chunk: bytes, *, before_tag: int = 0x2624) -> None:
    cmap = _top_chunk_map(ptx_buf.data)
    if tag in cmap:
        splice_top_chunk(ptx_buf.data, tag, new_chunk)
        return
    tpl_idx = parse_index_0002(bytes(ptx_buf.data))
    anchor = cmap.get(before_tag) or cmap.get(0x0002)
    if anchor is None:
        if tpl_idx is not None:
            raise PtxValidationError(f"Cannot insert chunk 0x{tag:04x}: no anchor chunk found")
        ptx_buf.data.extend(new_chunk)
        return
    ins_off = anchor.offset
    ptx_buf.data[ins_off:ins_off] = new_chunk
    if tpl_idx is not None:
        apply_inserted_top_chunk_index_0002(ptx_buf.data, tpl_idx, tag, new_chunk)


def patch_tempo_map_on_buffer(
    ptx_buf: PtxBuffer,
    events: Sequence[PtxTempoEvent],
    *,
    conductor_enabled: bool | None = None,
) -> dict[str, Any]:
    """Replace the ``0x2028`` (and enclosing ``0x2718`` if present) tempo map on *ptx_buf*."""
    if not events:
        raise PtxValidationError("Tempo map requires at least one PtxTempoEvent")
    sorted_evs = sorted(events, key=lambda e: e.tick)
    sr = ptx_buf.session.info.sample_rate or 48000
    new_2028 = build_tempo_chunk_2028(sorted_evs, sample_rate=sr)
    with atomic_ptx_buffer(ptx_buf):
        _insert_or_replace_top_chunk(ptx_buf, 0x2028, new_2028, before_tag=0x1054)
        c2718 = _top_chunk_map(ptx_buf.data).get(0x2718)
        if c2718 is not None:
            sub_rel = find_zchunk_offset(c2718.raw, 0x2028, 9)
            if sub_rel != -1:
                sub_sz = struct.unpack_from("<I", c2718.raw, sub_rel + 3)[0]
                tail = bytearray(c2718.raw[sub_rel + 7 + sub_sz :])
                if len(tail) >= 8:
                    struct.pack_into("<d", tail, 0, float(sorted_evs[0].bpm))
                if conductor_enabled is not None and len(tail) >= 9:
                    tail[8] = 1 if conductor_enabled else 0
                rebuilt = build_zchunk(0x2718, c2718.raw[9:sub_rel] + new_2028 + bytes(tail), version=c2718.version)
                splice_top_chunk(ptx_buf.data, 0x2718, rebuilt)
        ptx_buf.invalidate()
    return {"event_count": len(sorted_evs), "initial_bpm": float(sorted_evs[0].bpm), "conductor_enabled": conductor_enabled}


def patch_tempo_map(
    ptx_raw: bytes, events: Sequence[PtxTempoEvent], *, conductor_enabled: bool | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Replace the tempo map in a ``.ptx`` session."""
    return run_validated_bytes_patch(
        ptx_raw, lambda buf: patch_tempo_map_on_buffer(buf, events, conductor_enabled=conductor_enabled),
    )


def patch_meter_map_on_buffer(ptx_buf: PtxBuffer, events: Sequence[PtxMeterEvent]) -> dict[str, Any]:
    """Replace the ``0x2029`` (and enclosing ``0x2719`` if present) meter map on *ptx_buf*."""
    if not events:
        raise PtxValidationError("Meter map requires at least one PtxMeterEvent")
    sorted_evs = sorted(events, key=lambda e: e.tick)
    new_2029 = build_meter_chunk_2029(sorted_evs)
    with atomic_ptx_buffer(ptx_buf):
        _insert_or_replace_top_chunk(ptx_buf, 0x2029, new_2029, before_tag=0x1054)
        c2719 = _top_chunk_map(ptx_buf.data).get(0x2719)
        if c2719 is not None:
            sub_rel = find_zchunk_offset(c2719.raw, 0x2029, 9)
            if sub_rel != -1:
                sub_sz = struct.unpack_from("<I", c2719.raw, sub_rel + 3)[0]
                rebuilt = build_zchunk(
                    0x2719,
                    c2719.raw[9:sub_rel] + new_2029 + c2719.raw[sub_rel + 7 + sub_sz :],
                    version=c2719.version,
                )
                splice_top_chunk(ptx_buf.data, 0x2719, rebuilt)
        ptx_buf.invalidate()
    return {"event_count": len(sorted_evs), "initial_meter": f"{sorted_evs[0].numerator}/{sorted_evs[0].denominator}"}


def patch_meter_map(ptx_raw: bytes, events: Sequence[PtxMeterEvent]) -> tuple[bytes, dict[str, Any]]:
    """Replace the meter map in a ``.ptx`` session."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_meter_map_on_buffer(buf, events))


def patch_key_signatures_on_buffer(
    ptx_buf: PtxBuffer,
    events: Sequence[PtxKeySignature | tuple[int, KeySpec]],
) -> dict[str, Any]:
    """Set Key Signature ruler events (``0x271B`` + top-level ``0x2433``)."""
    resolved: list[PtxKeySignature] = []
    for item in events:
        if isinstance(item, PtxKeySignature):
            resolved.append(item)
        else:
            tick, spec = item
            if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
                raise PtxValidationError(f"Key signature tick must be a non-negative int, got {tick!r}")
            sharps, is_major = parse_key_signature(spec)
            resolved.append(PtxKeySignature(tick=tick, is_major=is_major, sharps=sharps))
    b271b, b2433 = build_keysig_chunks(resolved)
    with atomic_ptx_buffer(ptx_buf):
        _insert_or_replace_top_chunk(ptx_buf, 0x2433, b2433, before_tag=0x1054)
        _insert_or_replace_top_chunk(ptx_buf, 0x271B, b271b, before_tag=0x2433)
        ptx_buf.invalidate()
    return {"event_count": len(resolved), "keys": [ks.key_name for ks in resolved]}


def patch_key_signatures(
    ptx_raw: bytes, events: Sequence[PtxKeySignature | tuple[int, KeySpec]],
) -> tuple[bytes, dict[str, Any]]:
    """Set Key Signature ruler events in a ``.ptx`` session."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_key_signatures_on_buffer(buf, events))


def patch_timeline_transport_on_buffer(
    ptx_buf: PtxBuffer,
    *,
    fps: int | str | float | None = None,
    pull: PullSpec | None = None,
    loop_playback: bool | None = None,
    record_mode: str | int | None = None,
) -> dict[str, Any]:
    """Atomically patch ``0x204D`` frame-rate code, ``0x2023`` pull factor, and ``0x2058`` transport/record mode."""
    fps_code = parse_fps_code(fps) if fps is not None else None
    pcode = parse_pull_code(pull) if pull is not None else None
    rec_code = parse_record_mode_code(record_mode) if record_mode is not None else ptx_buf.session.info.record_mode_code
    changes: dict[str, Any] = {}
    with atomic_ptx_buffer(ptx_buf):
        if fps_code is not None:
            c204d = ptx_buf.session.chunk_map.get(0x204D)
            if c204d is not None and len(c204d.raw) >= 13:
                patch_204d_fps_in_buffer(
                    ptx_buf.data, c204d.offset, len(c204d.raw), fps_code,
                    recompute_tc=ptx_buf.session.info.start_timecode or None,
                )
                changes["fps_code"] = fps_code
                changes["frame_rate_label"] = FPS_CODE_MAP[fps_code][2]
        if pcode is not None:
            c2023 = ptx_buf.session.chunk_map.get(0x2023)
            if c2023 is not None and len(c2023.raw) >= 73:
                struct.pack_into("<H", ptx_buf.data, c2023.offset + 9 + 62, pcode)
            else:
                _insert_or_replace_top_chunk(ptx_buf, 0x2023, build_pull_chunk_2023(pcode), before_tag=0x204D)
                ptx_buf.invalidate()
            patch_session_audio_format_1028_decrypted(ptx_buf.data, audio_pull_rate=AUDIO_PULL_CODE_MAP[pcode])
            ptx_buf.invalidate()
            changes["pull_code"] = pcode
            changes["pull_label"] = AUDIO_PULL_CODE_MAP[pcode]
        if loop_playback is not None or record_mode is not None:
            lp_val = ptx_buf.session.info.loop_playback if loop_playback is None else bool(loop_playback)
            c2058 = ptx_buf.session.chunk_map.get(0x2058)
            if c2058 is not None and len(c2058.raw) >= 74:
                ptx_buf.data[c2058.offset + 9 + 26] = 1 if lp_val else 0
                for off in (32, 48, 64):
                    ptx_buf.data[c2058.offset + 9 + off] = rec_code
            else:
                _insert_or_replace_top_chunk(
                    ptx_buf, 0x2058, build_transport_chunk_2058(loop_playback=lp_val, record_mode=rec_code), before_tag=0x2637,
                )
            changes["loop_playback"] = lp_val
            changes["record_mode"] = RECORD_MODE_MAP.get(rec_code, f"Unknown({rec_code})")
        ptx_buf.invalidate()
    return changes


def patch_timeline_transport(
    ptx_raw: bytes,
    *,
    fps: int | str | float | None = None,
    pull: PullSpec | None = None,
    loop_playback: bool | None = None,
    record_mode: str | int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Patch session frame rate, pull factor, and transport/record mode."""
    return run_validated_bytes_patch(
        ptx_raw,
        lambda buf: patch_timeline_transport_on_buffer(
            buf, fps=fps, pull=pull, loop_playback=loop_playback, record_mode=record_mode,
        ),
    )
