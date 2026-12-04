"""Validated Pro Tools ``.ptx`` MIDI clip patchers (add MIDI clips with notes/CC/PB/ProgBank/SysEx, empty track).

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

import struct
from typing import Any

from ._document import PtxBuffer, atomic_ptx_buffer, resolve_track, run_validated_bytes_patch
from .codec import find_subchunk_spans, iter_top_chunks, read_lp_str, resize_zchunk_ancestors, shift_index_0002, splice_top_chunk
from .models import (
    PtxCorruptFileError,
    PtxMidiClipRequest,
    PtxNotFoundError,
    PtxValidationError,
    TrackRef,
)
from .writer_midi import serialize_midi_chunk_2000, serialize_midi_clip_2633, serialize_midi_placement_1056
from .writer_primitives import build_zchunk


def _resolve_midi_track_name(ptx_buf: PtxBuffer, ref: TrackRef) -> str:
    return resolve_track(ptx_buf, ref, expected_types=("Midi", "Instrument")).name


def _find_1057_for_track(c1058_raw: bytes, track_name: str) -> tuple[int, bytes]:
    for rel, raw in find_subchunk_spans(c1058_raw, 0x1057):
        nm, _ = read_lp_str(raw, 9, max_len=256)
        if nm == track_name:
            return rel, raw
    raise PtxNotFoundError(f"No 0x1057 MIDI playlist found in 0x1058 for track {track_name!r}")


def _find_top_chunk(buf: bytearray, tag: int):
    return next((c for c in reversed(iter_top_chunks(bytes(buf), strict=True)) if c.tag == tag), None)


def _append_midi_chunk_2000(ptx_buf: PtxBuffer, mdchun: bytes) -> int:
    c2000 = _find_top_chunk(ptx_buf.data, 0x2000)
    if c2000 is None or len(c2000.raw) < 13:
        raise PtxCorruptFileError("Missing or truncated 0x2000 MIDI data chunk")
    old_cnt = struct.unpack_from("<I", c2000.raw, 9)[0]
    new_2000 = build_zchunk(0x2000, struct.pack("<I", old_cnt + 1) + c2000.raw[13:] + mdchun, version=c2000.version)
    splice_top_chunk(ptx_buf.data, 0x2000, new_2000)
    return old_cnt


def _append_midi_clip_2634(ptx_buf: PtxBuffer, c2633: bytes) -> int:
    c2634 = _find_top_chunk(ptx_buf.data, 0x2634)
    if c2634 is None or len(c2634.raw) < 13:
        raise PtxCorruptFileError("Missing or truncated 0x2634 MIDI clips chunk")
    old_cnt = struct.unpack_from("<I", c2634.raw, 9)[0]
    new_2634 = build_zchunk(0x2634, struct.pack("<I", old_cnt + 1) + c2634.raw[13:] + c2633, version=c2634.version)
    splice_top_chunk(ptx_buf.data, 0x2634, new_2634)
    return old_cnt


def patch_add_midi_clip_on_buffer(ptx_buf: PtxBuffer, req: PtxMidiClipRequest) -> dict[str, Any]:
    """Append a synthesized MIDI clip (notes, controllers, SysEx, optional loop) to a MIDI/Instrument track."""
    track_name = _resolve_midi_track_name(ptx_buf, req.track_name)
    if (
        isinstance(req.start_tick, bool) or not isinstance(req.start_tick, int) or req.start_tick < 0
        or isinstance(req.length_ticks, bool) or not isinstance(req.length_ticks, int) or req.length_ticks <= 0
    ):
        raise PtxValidationError(f"Invalid MIDI clip range: start={req.start_tick!r}, length={req.length_ticks!r}")
    # Validate all required chunks BEFORE mutating ptx_buf.data.
    cmap = ptx_buf.session.chunk_map
    if (c2000 := cmap.get(0x2000)) is None or len(c2000.raw) < 13:
        raise PtxCorruptFileError("Missing or truncated 0x2000 MIDI data chunk")
    if (c2634 := cmap.get(0x2634)) is None or len(c2634.raw) < 13:
        raise PtxCorruptFileError("Missing or truncated 0x2634 MIDI clips chunk")
    c1058_pre = cmap.get(0x1058)
    if c1058_pre is None:
        raise PtxCorruptFileError("Missing 0x1058 MIDI playlists chunk")
    _rel57_pre, raw57_pre = _find_1057_for_track(c1058_pre.raw, track_name)
    _nm_pre, after_pre = read_lp_str(raw57_pre, 9, max_len=256)
    if after_pre + 4 > len(raw57_pre):
        raise PtxCorruptFileError(f"Truncated 0x1057 MIDI playlist for track {track_name!r}")

    mdchun = serialize_midi_chunk_2000(req.notes, req.control_lanes, req.sysex, plain=False)
    snapshot = bytes(ptx_buf.data)
    try:
        chunk_idx = _append_midi_chunk_2000(ptx_buf, mdchun)
        c2633 = serialize_midi_clip_2633(req.name, req.length_ticks, chunk_idx)
        clip_idx = _append_midi_clip_2634(ptx_buf, c2633)

        c1058 = _find_top_chunk(ptx_buf.data, 0x1058)
        if c1058 is None:
            raise PtxCorruptFileError("Missing 0x1058 MIDI playlists chunk")
        rel57, raw57 = _find_1057_for_track(c1058.raw, track_name)
        _nm, after_name = read_lp_str(raw57, 9, max_len=256)
        old_ecnt = struct.unpack_from("<I", raw57, after_name)[0]
        p56_spans = find_subchunk_spans(raw57, 0x1056, after_name + 4)
        new_1056 = serialize_midi_placement_1056(
            clip_idx, req.start_tick, is_muted=req.is_muted, is_ticks=True, clip_loop=req.clip_loop,
        )
        all_1056 = [raw for _, raw in p56_spans] + [new_1056]
        all_1056.sort(key=lambda r: (struct.unpack_from("<Q", r, 25)[0] & 0x00FF_FFFF_FFFF_FFFF) if len(r) >= 33 else 0)
        start_rel = p56_spans[0][0] if p56_spans else (after_name + 4)
        end_rel = (p56_spans[-1][0] + len(p56_spans[-1][1])) if p56_spans else (after_name + 4)
        abs57 = c1058.offset + rel57
        struct.pack_into("<I", ptx_buf.data, abs57 + after_name, old_ecnt + 1)
        new_blob = b"".join(all_1056)
        delta = len(new_blob) - (end_rel - start_rel)
        ptx_buf.data[abs57 + start_rel : abs57 + end_rel] = new_blob
        resize_zchunk_ancestors(ptx_buf.data, [c1058.offset, abs57], delta)
        shift_index_0002(ptx_buf.data, abs57 + end_rel, delta)
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    ptx_buf.invalidate()
    return {"track": track_name, "clip_name": req.name, "clip_index": clip_idx, "chunk_index": chunk_idx}


def patch_add_midi_clip(ptx_raw: bytes, req: PtxMidiClipRequest) -> tuple[bytes, dict[str, Any]]:
    """Add a MIDI clip with notes, controllers, and SysEx to a ``.ptx`` session."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_add_midi_clip_on_buffer(buf, req))


def patch_empty_midi_track_on_buffer(ptx_buf: PtxBuffer, track_ref: TrackRef) -> dict[str, Any]:
    """Remove all MIDI clip placements from a MIDI or Instrument track's ``0x1057`` playlist."""
    track_name = _resolve_midi_track_name(ptx_buf, track_ref)
    c1058 = ptx_buf.session.chunk_map.get(0x1058)
    if c1058 is None:
        raise PtxCorruptFileError("Missing 0x1058 MIDI playlists chunk")
    rel57, raw57 = _find_1057_for_track(c1058.raw, track_name)
    _nm, after_name = read_lp_str(raw57, 9, max_len=256)
    p56_spans = find_subchunk_spans(raw57, 0x1056, after_name + 4)
    if not p56_spans:
        return {"track": track_name, "removed": 0}
    start_rel = p56_spans[0][0]
    end_rel = p56_spans[-1][0] + len(p56_spans[-1][1])
    abs57 = c1058.offset + rel57
    with atomic_ptx_buffer(ptx_buf):
        struct.pack_into("<I", ptx_buf.data, abs57 + after_name, 0)
        delta = -(end_rel - start_rel)
        del ptx_buf.data[abs57 + start_rel : abs57 + end_rel]
        resize_zchunk_ancestors(ptx_buf.data, [c1058.offset, abs57], delta)
        shift_index_0002(ptx_buf.data, abs57 + end_rel, delta)
        ptx_buf.invalidate()
    return {"track": track_name, "removed": len(p56_spans)}


def patch_empty_midi_track(ptx_raw: bytes, track_ref: TrackRef) -> tuple[bytes, dict[str, Any]]:
    """Clear all MIDI placements from a MIDI/Instrument track."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_empty_midi_track_on_buffer(buf, track_ref))
