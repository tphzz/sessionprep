"""Validated Pro Tools ``.ptx`` clip timeline editing, loops, sync points, clip groups, and playlists.

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import struct
from typing import Any

from ._document import PtxBuffer, assemble_top_chunks, resolve_track
from .codec import find_subchunk_spans, read_lp_str, resize_zchunk_ancestors, shift_index_0002, splice_top_chunk
from .models import (
    TICK_MASK_56,
    TRACK_FORMAT_NAME_TO_CODE,
    ZERO_TICKS,
    PtxClipLoop,
    PtxCorruptFileError,
    PtxNotFoundError,
    PtxTrack,
    PtxValidationError,
    TrackRef,
)
from .writer_chunks import (
    serialize_clip_core_2628_dims,
    serialize_lane_1052,
    serialize_placement_104f,
    serialize_playlist_1014,
)
from .writer_index import build_index_0002_from_scratch
from .writer_midi import serialize_clip_group_262b, serialize_clip_loop_242b
from .writer_primitives import build_zchunk, encode_lp_str, generate_ptx_uuid, replace_index_0002_chunk


def _resolve_audio_track(ptx_buf: PtxBuffer, ref: TrackRef) -> PtxTrack:
    return resolve_track(ptx_buf, ref, expected_types=("Audio",))


def _track_lane_indices(ptx_buf: PtxBuffer, trk: PtxTrack) -> list[int]:
    for pl in ptx_buf.session.playlists:
        if pl.name == trk.name and not pl.is_alternate and pl.lane_indices:
            return list(pl.lane_indices)
    raise PtxNotFoundError(f"No primary 0x1015 playlist found for Audio track {trk.name!r}")


def _lane_1052_spans(c1054_raw: bytes) -> list[tuple[int, bytes]]:
    return find_subchunk_spans(c1054_raw, 0x1052)


def _require_1054_lanes(ptx_buf: PtxBuffer, lane_idxs: Sequence[int]) -> tuple[int, list[tuple[int, bytes]]]:
    c1054 = ptx_buf.session.chunk_map.get(0x1054)
    if c1054 is None:
        raise PtxCorruptFileError("Missing 0x1054 audio lanes chunk")
    lanes = _lane_1052_spans(c1054.raw)
    for lidx in lane_idxs:
        if not (0 <= lidx < len(lanes)):
            raise PtxCorruptFileError(f"Lane index {lidx} out of range (0..{len(lanes) - 1})")
    return c1054.offset, lanes


def _entry_start_sample(raw_1050: bytes) -> int:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    if not s4f or len(s4f[0][1]) < 24:
        return 0
    return int(struct.unpack_from("<Q", s4f[0][1], 16)[0] & TICK_MASK_56)


def _entry_is_fade(raw_1050: bytes) -> bool:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    if not s4f:
        return False
    end4f = s4f[0][0] + len(s4f[0][1])
    return end4f < len(raw_1050) and raw_1050[end4f] == 1


def _entry_is_compound(raw_1050: bytes) -> bool:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    return bool(s4f and len(s4f[0][1]) >= 28 and s4f[0][1][27] == 1)


def _entry_clip_index(raw_1050: bytes) -> int | None:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    if not s4f or len(s4f[0][1]) < 13:
        return None
    return int(struct.unpack_from("<I", s4f[0][1], 9)[0])


def _fade_belongs_to_clip(
    ent: bytes, pos: int, clip_start: int, clip_len: int, fade_types: Mapping[int, str],
) -> bool:
    if clip_len <= 0:
        return pos == clip_start
    if clip_start <= pos < clip_start + clip_len:
        return True
    if pos == clip_start + clip_len:
        fidx = _entry_clip_index(ent)
        return fidx is not None and fade_types.get(fidx) == "out"
    return False


def _rebuild_lane_1052(lane_raw: bytes, new_entries: Sequence[bytes]) -> bytes:
    """Replace all ``0x1050`` entries inside a ``0x1052`` lane, preserving name & trailer."""
    ver = struct.unpack_from("<H", lane_raw, 1)[0]
    name, after_name = read_lp_str(lane_raw, 9, max_len=256)
    spans = find_subchunk_spans(lane_raw, 0x1050, after_name + 4)
    tail = lane_raw[spans[-1][0] + len(spans[-1][1]) :] if spans else lane_raw[after_name + 4 :]
    ordered = sorted(new_entries, key=_entry_start_sample)
    body = encode_lp_str(name) + struct.pack("<I", len(ordered)) + b"".join(ordered) + tail
    return build_zchunk(0x1052, body, version=ver)


def _apply_lane_replacements_atomic(
    ptx_buf: PtxBuffer,
    c1054_off: int,
    lanes: list[tuple[int, bytes]],
    updates: Sequence[tuple[int, bytes]],
) -> None:
    """Atomically splice updated ``0x1052`` lanes in descending index order (single parse/invalidate)."""
    if not updates:
        return
    snapshot = bytes(ptx_buf.data)
    try:
        for lidx, new_lane in sorted(updates, key=lambda x: x[0], reverse=True):
            rel, old_raw = lanes[lidx]
            abs_start = c1054_off + rel
            abs_end = abs_start + len(old_raw)
            delta = len(new_lane) - len(old_raw)
            ptx_buf.data[abs_start:abs_end] = new_lane
            if delta != 0:
                resize_zchunk_ancestors(ptx_buf.data, [c1054_off], delta)
                shift_index_0002(ptx_buf.data, abs_end, delta)
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    ptx_buf.invalidate()


def _update_104f_start(raw_1050: bytes, new_start_sample: int) -> bytes:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    if not s4f:
        return raw_1050
    buf = bytearray(raw_1050)
    r4f = s4f[0][0]
    hi_byte = buf[r4f + 23]
    val = (new_start_sample & TICK_MASK_56) | (hi_byte << 56)
    struct.pack_into("<Q", buf, r4f + 16, val)
    return bytes(buf)


def _attach_loop_to_1050(raw_1050: bytes, loop: PtxClipLoop | None) -> bytes:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    if not s4f or len(s4f[0][1]) < 30:
        raise PtxCorruptFileError("Malformed 0x1050 placement entry")
    r4f, b4f = s4f[0]
    ver4f = struct.unpack_from("<H", b4f, 1)[0]
    prefix = b4f[9:28]  # up through is_group byte (27)
    old_lp = find_subchunk_spans(b4f, 0x242B, 28)
    tail = b4f[old_lp[0][0] + len(old_lp[0][1]) :] if old_lp else b4f[29:]
    if loop is not None:
        new_4f = build_zchunk(0x104F, prefix + b"\x01" + serialize_clip_loop_242b(loop) + tail, version=ver4f)
    else:
        new_4f = build_zchunk(0x104F, prefix + b"\x00" + tail, version=ver4f)
    ver50 = struct.unpack_from("<H", raw_1050, 1)[0]
    return build_zchunk(0x1050, raw_1050[9:r4f] + new_4f + raw_1050[r4f + len(b4f) :], version=ver50)


def patch_clip_loop_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, start_sample: int, loop: PtxClipLoop | None,
) -> dict[str, Any]:
    """Attach or clear a ``0x242B`` clip loop on the audio clip starting at *start_sample*."""
    trk = _resolve_audio_track(ptx_buf, track_ref)
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
    matched = 0
    updates: list[tuple[int, bytes]] = []
    for lidx in lane_idxs:
        entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
        updated: list[bytes] = []
        for ent in entries:
            if not _entry_is_fade(ent) and _entry_start_sample(ent) == start_sample:
                updated.append(_attach_loop_to_1050(ent, loop))
                matched += 1
            else:
                updated.append(ent)
        updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], updated)))
    if matched == 0:
        raise PtxNotFoundError(f"No clip at sample {start_sample} on track {trk.name!r}")
    _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
    return {"track": trk.name, "start_sample": start_sample, "loop": loop is not None}


def _rebuild_2628_dims(
    b28: bytes, start_smp: int, sync_smp: int, len_smp: int, orig_ts: int, user_ts: int,
) -> bytes:
    if len(b28) < 18:
        raise PtxCorruptFileError("Truncated 0x2628 clip core chunk")
    ver = struct.unpack_from("<H", b28, 1)[0]
    name, after_name = read_lp_str(b28, 9, max_len=256)
    if after_name + 5 > len(b28):
        raise PtxCorruptFileError(f"Truncated 0x2628 dimension header for clip {name!r}")
    ob = (b28[after_name + 1] >> 4) & 0x0F
    lb = (b28[after_name + 2] >> 4) & 0x0F
    sb = b28[after_name + 2] & 0x0F
    otb = (b28[after_name + 3] >> 4) & 0x0F
    utb = b28[after_name + 3] & 0x0F
    old_end = after_name + 5 + ob + sb + lb + otb + utb
    if old_end > len(b28):
        raise PtxCorruptFileError(f"Truncated 0x2628 dimensions payload for clip {name!r}")
    dims = serialize_clip_core_2628_dims(start_smp, len_smp, sync_smp, orig_timestamp=orig_ts, user_timestamp=user_ts)
    return build_zchunk(0x2628, encode_lp_str(name) + dims + b28[old_end:], version=ver)


def patch_set_sync_point_on_buffer(
    ptx_buf: PtxBuffer, clip_index: int, sync_offset_samples: int,
) -> dict[str, Any]:
    """Set (or clear with ``0``) the multi-width sync point offset on clip *clip_index* in ``0x262A``."""
    if isinstance(sync_offset_samples, bool) or sync_offset_samples < 0:
        raise PtxValidationError(f"sync_offset_samples must be >= 0, got {sync_offset_samples}")
    c262a = ptx_buf.session.chunk_map.get(0x262A)
    if c262a is None:
        raise PtxCorruptFileError("Missing 0x262A clips chunk")
    spans29 = find_subchunk_spans(c262a.raw, 0x2629)
    if not (0 <= clip_index < len(spans29)) or not (0 <= clip_index < len(ptx_buf.session.clips)):
        raise PtxNotFoundError(f"Clip index {clip_index} out of range (0..{len(spans29) - 1})")
    rel29, raw29 = spans29[clip_index]
    s28 = find_subchunk_spans(raw29, 0x2628)
    if not s28:
        raise PtxCorruptFileError(f"Clip {clip_index} missing 0x2628 core")
    rel28, b28 = s28[0]
    clip = ptx_buf.session.clips[clip_index]
    if sync_offset_samples > clip.length_samples and clip.length_samples > 0:
        raise PtxValidationError(f"sync_offset_samples ({sync_offset_samples}) exceeds clip length ({clip.length_samples})")
    new_b28 = _rebuild_2628_dims(b28, clip.start_sample, sync_offset_samples, clip.length_samples, clip.original_timestamp_samples, clip.user_timestamp_samples)
    abs29 = c262a.offset + rel29
    abs28 = abs29 + rel28
    delta = len(new_b28) - len(b28)
    snapshot = bytes(ptx_buf.data)
    try:
        ptx_buf.data[abs28 : abs28 + len(b28)] = new_b28
        if delta != 0:
            resize_zchunk_ancestors(ptx_buf.data, [c262a.offset, abs29], delta)
            shift_index_0002(ptx_buf.data, abs28 + len(b28), delta)
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    ptx_buf.invalidate()
    return {"clip_index": clip_index, "sync_point_samples": sync_offset_samples}


def patch_move_clip_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, from_sample: int, to_sample: int,
) -> dict[str, Any]:
    """Move a clip placement (and attached fades) from *from_sample* to *to_sample*, sorting chronologically."""
    if isinstance(to_sample, bool) or not isinstance(to_sample, int) or not (0 <= to_sample <= TICK_MASK_56):
        raise PtxValidationError(f"Target sample must be in 0..{TICK_MASK_56}, got {to_sample!r}")
    trk = _resolve_audio_track(ptx_buf, track_ref)
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
    clip_len = next((c.length_samples for c in trk.clips if c.start_sample == from_sample), 0)
    fade_types = {f.index: f.fade_type for f in ptx_buf.session.fades}
    shift = to_sample - from_sample
    matched = 0
    updates: list[tuple[int, bytes]] = []
    for lidx in lane_idxs:
        entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
        new_entries: list[bytes] = []
        for ent in entries:
            pos = _entry_start_sample(ent)
            if not _entry_is_fade(ent) and pos == from_sample:
                new_entries.append(_update_104f_start(ent, to_sample))
                matched += 1
            elif _entry_is_fade(ent) and _fade_belongs_to_clip(ent, pos, from_sample, clip_len, fade_types):
                new_entries.append(_update_104f_start(ent, max(0, pos + shift)))
            else:
                new_entries.append(ent)
        updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], new_entries)))
    if matched == 0:
        raise PtxNotFoundError(f"No clip at sample {from_sample} on track {trk.name!r}")
    _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
    return {"track": trk.name, "from_sample": from_sample, "to_sample": to_sample}


def patch_delete_clip_on_buffer(ptx_buf: PtxBuffer, track_ref: TrackRef, start_sample: int) -> dict[str, Any]:
    """Remove clip placement (+ attached fades) at *start_sample*, retaining its region in ``0x262A``."""
    trk = _resolve_audio_track(ptx_buf, track_ref)
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
    clip_len = next((c.length_samples for c in trk.clips if c.start_sample == start_sample), 0)
    fade_types = {f.index: f.fade_type for f in ptx_buf.session.fades}
    removed = 0
    updates: list[tuple[int, bytes]] = []
    for lidx in lane_idxs:
        entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
        kept: list[bytes] = []
        for ent in entries:
            pos = _entry_start_sample(ent)
            if not _entry_is_fade(ent) and pos == start_sample:
                removed += 1
            elif _entry_is_fade(ent) and _fade_belongs_to_clip(ent, pos, start_sample, clip_len, fade_types):
                continue
            else:
                kept.append(ent)
        updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], kept)))
    if removed == 0:
        raise PtxNotFoundError(f"No clip at sample {start_sample} on track {trk.name!r}")
    _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
    return {"track": trk.name, "start_sample": start_sample, "removed": removed}


def patch_place_clip_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, from_sample: int, to_sample: int,
) -> dict[str, Any]:
    """Duplicate an existing clip placement at *from_sample* onto *to_sample* on the same track."""
    if isinstance(to_sample, bool) or not isinstance(to_sample, int) or not (0 <= to_sample <= TICK_MASK_56):
        raise PtxValidationError(f"Target sample must be in 0..{TICK_MASK_56}, got {to_sample!r}")
    trk = _resolve_audio_track(ptx_buf, track_ref)
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
    placed = 0
    updates: list[tuple[int, bytes]] = []
    for lidx in lane_idxs:
        entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
        dups = [_update_104f_start(ent, to_sample) for ent in entries if not _entry_is_fade(ent) and _entry_start_sample(ent) == from_sample]
        if dups:
            placed += len(dups)
            updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], [*entries, *dups])))
    if placed == 0:
        raise PtxNotFoundError(f"No clip at sample {from_sample} on track {trk.name!r}")
    _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
    return {"track": trk.name, "from_sample": from_sample, "to_sample": to_sample}


def _clip_reference_counts(ptx_buf: PtxBuffer) -> dict[int, int]:
    counts: dict[int, int] = {}
    c1054 = ptx_buf.session.chunk_map.get(0x1054)
    if c1054 is not None:
        for _, lane_raw in _lane_1052_spans(c1054.raw):
            for _, ent in find_subchunk_spans(lane_raw, 0x1050):
                if _entry_is_fade(ent):
                    continue
                s4f = find_subchunk_spans(ent, 0x104F)
                if s4f and len(s4f[0][1]) >= 28 and s4f[0][1][27] == 0:
                    cidx = int(struct.unpack_from("<I", s4f[0][1], 11)[0])
                    counts[cidx] = counts.get(cidx, 0) + 1
    for comp in ptx_buf.session.compound_clips:
        for mem in comp.members:
            counts[mem.clip_index] = counts.get(mem.clip_index, 0) + 1
    return counts


def _replace_104f_clip_index(raw_1050: bytes, new_clip_idx: int) -> bytes:
    s4f = find_subchunk_spans(raw_1050, 0x104F)
    if not s4f:
        return raw_1050
    buf = bytearray(raw_1050)
    struct.pack_into("<I", buf, s4f[0][0] + 11, new_clip_idx)
    return bytes(buf)


def _apply_2629_trim(
    ptx_buf: PtxBuffer, clip_idx: int, new_src: int, new_sync: int, new_len: int, *, clone: bool,
) -> int:
    c262a = ptx_buf.session.chunk_map.get(0x262A)
    if c262a is None or len(c262a.raw) < 13:
        raise PtxCorruptFileError("Missing or truncated 0x262A clips chunk")
    spans29 = find_subchunk_spans(c262a.raw, 0x2629)
    if not (0 <= clip_idx < len(spans29)) or not (0 <= clip_idx < len(ptx_buf.session.clips)):
        raise PtxCorruptFileError(f"Clip index {clip_idx} out of range in 0x262A")
    clip = ptx_buf.session.clips[clip_idx]
    rel29, raw29 = spans29[clip_idx]
    s28 = find_subchunk_spans(raw29, 0x2628)
    if not s28:
        raise PtxCorruptFileError(f"Clip {clip_idx} missing 0x2628 core")
    rel28, b28 = s28[0]
    new_b28 = _rebuild_2628_dims(b28, new_src, new_sync, new_len, clip.original_timestamp_samples, clip.user_timestamp_samples)
    if clone:
        old_cnt = struct.unpack_from("<I", c262a.raw, 9)[0]
        ver29 = struct.unpack_from("<H", raw29, 1)[0]
        b28_ver = struct.unpack_from("<H", b28, 1)[0]
        tail = raw29[rel28 + len(b28) :]
        if b28_ver >= 5 and len(new_b28) >= 25 and len(b28) >= 25:
            old_guid = b28[-16:]
            new_guid = generate_ptx_uuid()
            new_b28 = new_b28[:-16] + new_guid
            if len(tail) >= 39 and tail[23:39] == old_guid:
                tail = tail[:23] + new_guid + tail[39:]
        cloned_29 = build_zchunk(0x2629, raw29[9:rel28] + new_b28 + tail, version=ver29)
        last_rel, last_raw = spans29[-1]
        ins_pos = c262a.offset + last_rel + len(last_raw)
        struct.pack_into("<I", ptx_buf.data, c262a.offset + 9, old_cnt + 1)
        ptx_buf.data[ins_pos:ins_pos] = cloned_29
        resize_zchunk_ancestors(ptx_buf.data, [c262a.offset], len(cloned_29))
        shift_index_0002(ptx_buf.data, ins_pos, len(cloned_29))
        ptx_buf.invalidate()
        return old_cnt
    abs29 = c262a.offset + rel29
    abs28 = abs29 + rel28
    delta = len(new_b28) - len(b28)
    ptx_buf.data[abs28 : abs28 + len(b28)] = new_b28
    if delta != 0:
        resize_zchunk_ancestors(ptx_buf.data, [c262a.offset, abs29], delta)
        shift_index_0002(ptx_buf.data, abs28 + len(b28), delta)
    ptx_buf.invalidate()
    return clip_idx


def _validate_trim_targets(
    ptx_buf: PtxBuffer, trk: PtxTrack, start_sample: int, new_start_sample: int, new_end_sample: int,
) -> list[tuple[int, int, int]]:
    plcs = [c for c in trk.clips if c.start_sample == start_sample]
    if not plcs:
        raise PtxNotFoundError(f"No clip at sample {start_sample} on track {trk.name!r}")
    if any(p.is_compound for p in plcs):
        raise PtxValidationError("Cannot trim a compound clip group directly; dissolve it first")
    head_delta = new_start_sample - start_sample
    new_len = new_end_sample - new_start_sample
    af_map = {af.index: af for af in ptx_buf.session.audio_files}
    plan: list[tuple[int, int, int]] = []
    for plc_idx in sorted({p.clip_index for p in plcs}, reverse=True):
        if not (0 <= plc_idx < len(ptx_buf.session.clips)):
            raise PtxCorruptFileError(f"Clip index {plc_idx} out of range")
        clip = ptx_buf.session.clips[plc_idx]
        new_src = clip.start_sample + head_delta
        if new_src < 0:
            raise PtxValidationError(f"Trim exceeds audio file start for clip {clip.name!r}")
        af = af_map.get(clip.audio_file_index) if clip.audio_file_index is not None else None
        if af is not None and af.length_samples > 0 and new_src + new_len > af.length_samples:
            raise PtxValidationError(f"Trim exceeds audio file length ({af.length_samples}) for clip {clip.name!r}")
        new_sync = min(new_len, max(0, clip.sync_point_samples - head_delta)) if clip.sync_point_samples > 0 else 0
        plan.append((plc_idx, new_src, new_sync))
    return plan


def patch_trim_clip_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, start_sample: int, new_start_sample: int, new_end_sample: int,
) -> dict[str, Any]:
    """Trim an audio clip placement to ``[new_start_sample, new_end_sample)`` (cloning shared clips)."""
    if (
        isinstance(new_start_sample, bool) or not isinstance(new_start_sample, int)
        or isinstance(new_end_sample, bool) or not isinstance(new_end_sample, int)
        or new_start_sample < 0 or new_end_sample <= new_start_sample or new_end_sample > TICK_MASK_56
    ):
        raise PtxValidationError(f"Invalid trim range [{new_start_sample!r}, {new_end_sample!r})")
    trk = _resolve_audio_track(ptx_buf, track_ref)
    plan = _validate_trim_targets(ptx_buf, trk, start_sample, new_start_sample, new_end_sample)
    new_len = new_end_sample - new_start_sample
    ref_counts = _clip_reference_counts(ptx_buf)
    snapshot = bytes(ptx_buf.data)
    try:
        remapped: dict[int, int] = {}
        for plc_idx, new_src, new_sync in plan:
            out_idx = _apply_2629_trim(ptx_buf, plc_idx, new_src, new_sync, new_len, clone=(ref_counts.get(plc_idx, 0) > 1))
            if out_idx != plc_idx:
                remapped[plc_idx] = out_idx
        if remapped:
            lane_idxs = _track_lane_indices(ptx_buf, _resolve_audio_track(ptx_buf, trk.name))
            c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
            updates: list[tuple[int, bytes]] = []
            for lidx in lane_idxs:
                entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
                upd = []
                for ent in entries:
                    if not _entry_is_fade(ent) and _entry_start_sample(ent) == start_sample:
                        s4f = find_subchunk_spans(ent, 0x104F)
                        old_i = struct.unpack_from("<I", s4f[0][1], 11)[0] if s4f else -1
                        upd.append(_replace_104f_clip_index(ent, remapped[old_i]) if old_i in remapped else ent)
                    else:
                        upd.append(ent)
                updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], upd)))
            _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
        if new_start_sample != start_sample:
            patch_move_clip_on_buffer(ptx_buf, trk.name, start_sample, new_start_sample)
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    return {"track": trk.name, "new_start_sample": new_start_sample, "new_end_sample": new_end_sample}


def patch_split_clip_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, start_sample: int, split_at_sample: int,
) -> dict[str, Any]:
    """Split an audio clip starting at *start_sample* into left & right clips at *split_at_sample*."""
    if isinstance(split_at_sample, bool) or not isinstance(split_at_sample, int):
        raise PtxValidationError(f"split_at_sample must be an int, got {split_at_sample!r}")
    trk = _resolve_audio_track(ptx_buf, track_ref)
    plcs = [c for c in trk.clips if c.start_sample == start_sample]
    if not plcs:
        raise PtxNotFoundError(f"No clip at sample {start_sample} on track {trk.name!r}")
    if any(p.is_compound for p in plcs):
        raise PtxValidationError("Cannot split a compound clip group directly; dissolve it first")
    orig_len = plcs[0].length_samples
    if not (start_sample < split_at_sample < start_sample + orig_len):
        raise PtxValidationError(f"split_at_sample ({split_at_sample}) must lie strictly inside ({start_sample}, {start_sample + orig_len})")
    left_len = split_at_sample - start_sample
    right_len = (start_sample + orig_len) - split_at_sample
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    plc_meta = {p.channel: (p.flags, p.color_index, p.is_muted, p.is_time_locked, p.is_edit_locked) for p in plcs}

    snapshot = bytes(ptx_buf.data)
    try:
        new_right_indices: dict[int, int] = {}
        for ch_plc in sorted(plcs, key=lambda p: p.channel):
            if not (0 <= ch_plc.clip_index < len(ptx_buf.session.clips)):
                raise PtxCorruptFileError(f"Clip index {ch_plc.clip_index} out of range")
            clip = ptx_buf.session.clips[ch_plc.clip_index]
            new_right_indices[ch_plc.channel] = _apply_2629_trim(
                ptx_buf, ch_plc.clip_index, clip.start_sample + left_len, 0, right_len, clone=True,
            )
        patch_trim_clip_on_buffer(ptx_buf, trk.name, start_sample, start_sample, split_at_sample)
        c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
        updates: list[tuple[int, bytes]] = []
        for ch_i, lidx in enumerate(lane_idxs):
            r_idx = new_right_indices.get(ch_i)
            if r_idx is None:
                continue
            entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
            fl, cidx, muted, tlock, elock = plc_meta.get(ch_i, (3, 0xFFFE, False, False, False))
            r4f = serialize_placement_104f(
                r_idx, split_at_sample, flags=fl or 3, color_index=cidx,
                is_muted=muted, is_time_locked=tlock, is_edit_locked=elock,
            )
            entries.append(build_zchunk(0x1050, r4f + b"\x00\x01\x01", version=3))
            updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], entries)))
        _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    return {"track": trk.name, "split_at_sample": split_at_sample, "right_clip_indices": new_right_indices}


def patch_add_playlist_on_buffer(ptx_buf: PtxBuffer, track_ref: TrackRef, playlist_name: str) -> dict[str, Any]:
    """Append a new empty alternate playlist (``0x1014`` + ``0x1052`` lanes) for an Audio track."""
    if not playlist_name.strip():
        raise PtxValidationError("playlist_name cannot be empty")
    trk = _resolve_audio_track(ptx_buf, track_ref)
    c1054 = ptx_buf.session.chunk_map.get(0x1054)
    c1015 = ptx_buf.session.chunk_map.get(0x1015)
    if c1054 is None or c1015 is None or len(c1054.raw) < 13 or len(c1015.raw) < 13:
        raise PtxCorruptFileError("Missing or truncated 0x1054 or 0x1015 playlist chunks")
    has_idx = 0x0002 in ptx_buf.session.chunk_map
    old_lane_cnt = struct.unpack_from("<I", c1054.raw, 9)[0]
    new_lane_idxs = list(range(old_lane_cnt, old_lane_cnt + trk.channel_count))
    new_lanes = b"".join(serialize_lane_1052(playlist_name, ()) for _ in range(trk.channel_count))
    old_pl_cnt = struct.unpack_from("<I", c1015.raw, 9)[0]
    fmt_code = TRACK_FORMAT_NAME_TO_CODE.get(trk.format.lower(), (1 if trk.channel_count >= 2 else 0, trk.channel_count))[0]
    c1014 = serialize_playlist_1014(playlist_name, new_lane_idxs, generate_ptx_uuid(), format_code=fmt_code)

    t4829 = find_subchunk_spans(c1015.raw, 0x4829)
    ins15 = c1015.offset + (t4829[0][0] if t4829 else 7 + c1015.size)
    t4828 = find_subchunk_spans(c1054.raw, 0x4828)
    ins54 = c1054.offset + (t4828[0][0] if t4828 else 7 + c1054.size)

    ops = sorted(
        [(ins15, c1015.offset, old_pl_cnt + 1, c1014), (ins54, c1054.offset, old_lane_cnt + trk.channel_count, new_lanes)],
        key=lambda x: x[0],
        reverse=True,
    )
    snapshot = bytes(ptx_buf.data)
    try:
        for ins_pos, parent_off, new_cnt, payload in ops:
            struct.pack_into("<I", ptx_buf.data, parent_off + 9, new_cnt)
            ptx_buf.data[ins_pos:ins_pos] = payload
            resize_zchunk_ancestors(ptx_buf.data, [parent_off], len(payload))
        if has_idx:
            replace_index_0002_chunk(ptx_buf.data, build_index_0002_from_scratch(bytes(ptx_buf.data)))
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    ptx_buf.invalidate()
    return {"track": trk.name, "playlist_name": playlist_name, "playlist_index": old_pl_cnt, "lane_indices": new_lane_idxs}


def patch_fix_anonymous_playlists_on_buffer(ptx_buf: PtxBuffer) -> dict[str, Any]:
    """Fill anonymous (empty-name) ``0x1052`` lanes using their owning ``0x1014`` playlist name."""
    c1054 = ptx_buf.session.chunk_map.get(0x1054)
    if c1054 is None:
        return {"fixed": 0}
    lane_owner: dict[int, str] = {}
    for pl in ptx_buf.session.playlists:
        for lidx in pl.lane_indices:
            if pl.name:
                lane_owner.setdefault(lidx, pl.name)
    lanes = _lane_1052_spans(c1054.raw)
    updates: list[tuple[int, bytes]] = []
    for lidx, (_, lane_raw) in enumerate(lanes):
        nm, after = read_lp_str(lane_raw, 9, max_len=256)
        if not nm and lidx in lane_owner:
            ver = struct.unpack_from("<H", lane_raw, 1)[0]
            updates.append((lidx, build_zchunk(0x1052, encode_lp_str(lane_owner[lidx]) + lane_raw[after:], version=ver)))
    if updates:
        _apply_lane_replacements_atomic(ptx_buf, c1054.offset, lanes, updates)
    return {"fixed": len(updates)}


def _upsert_2428_member_lanes(ptx_buf: PtxBuffer, member_lanes: Sequence[bytes], group_name: str) -> tuple[int, int]:
    cmap = ptx_buf.session.chunk_map
    has_idx = 0x0002 in cmap
    c2428, c2424, c2426 = cmap.get(0x2428), cmap.get(0x2424), cmap.get(0x2426)

    existing_lanes = [raw for _, raw in find_subchunk_spans(c2428.raw, 0x1052)] if c2428 is not None else []
    mpl_base = len(existing_lanes)
    all_lanes = [*existing_lanes, *member_lanes]
    inner_54 = build_zchunk(
        0x1054,
        struct.pack("<I", len(all_lanes)) + b"".join(all_lanes) + build_zchunk(0x4828, b"\x00\x00\x00\x00", version=2),
        version=2,
    )
    new_2428 = build_zchunk(0x2428, inner_54, version=c2428.version if c2428 is not None else 1)

    old_2423 = [raw for _, raw in find_subchunk_spans(c2424.raw, 0x2423)] if c2424 is not None else []
    pt_gid = len(old_2423)
    b2423 = build_zchunk(0x2423, struct.pack("<I", pt_gid) + encode_lp_str(group_name) + (b"\x00" * 5), version=4)
    new_2424 = build_zchunk(0x2424, struct.pack("<I", pt_gid + 1) + b"".join(old_2423) + b2423, version=1)

    old_2425 = [raw for _, raw in find_subchunk_spans(c2426.raw, 0x2425)] if c2426 is not None else []
    b2425_body = (
        struct.pack("<I", 1) + (b"\x00" * 5) + struct.pack("<I", 2)
        + encode_lp_str("SessionPrep") + encode_lp_str("ClipGroup") + generate_ptx_uuid()[:4] + (b"\x00" * 6)
    )
    b2425 = build_zchunk(0x2425, b2425_body, version=2)
    new_2426 = build_zchunk(0x2426, struct.pack("<I", len(old_2425) + 1) + b"".join(old_2425) + b2425, version=1)

    replacements: dict[int, bytes] = {}
    insertions: list[tuple[int, bytes, tuple[int, ...]]] = []
    for tag, existing, payload in ((0x2428, c2428, new_2428), (0x2424, c2424, new_2424), (0x2426, c2426, new_2426)):
        if existing is not None:
            replacements[tag] = payload
        else:
            insertions.append((tag, payload, (0x202B, 0x2624)))

    new_buf = assemble_top_chunks(bytes(ptx_buf.data), replacements, insertions=tuple(insertions))
    if has_idx:
        replace_index_0002_chunk(new_buf, build_index_0002_from_scratch(bytes(new_buf)))
    ptx_buf.replace_data(new_buf)
    return mpl_base, pt_gid


def patch_create_clip_group_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, start_sample: int, end_sample: int, group_name: str,
) -> dict[str, Any]:
    """Bundle placements within ``[start_sample, end_sample)`` on *track_ref* into a Clip Group (``0x262C``/``0x2428``)."""
    if not group_name.strip() or end_sample <= start_sample:
        raise PtxValidationError("Invalid clip group name or sample range")
    trk = _resolve_audio_track(ptx_buf, track_ref)
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    _, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
    if ptx_buf.session.chunk_map.get(0x262C) is None:
        raise PtxCorruptFileError("Missing 0x262C clip-groups chunk")
    member_lanes: list[bytes] = []
    remaining_per_lane: dict[int, list[bytes]] = {}
    for lidx in lane_idxs:
        entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
        inside = [e for e in entries if start_sample <= _entry_start_sample(e) < end_sample]
        outside = [e for e in entries if not (start_sample <= _entry_start_sample(e) < end_sample)]
        if not inside:
            raise PtxNotFoundError(f"No placements inside [{start_sample}, {end_sample}) on track {trk.name!r}")
        rebased = [_update_104f_start(e, ZERO_TICKS + (_entry_start_sample(e) - start_sample)) for e in inside]
        member_lanes.append(
            build_zchunk(0x1052, encode_lp_str("?") + struct.pack("<I", len(rebased)) + b"".join(rebased) + b"\x01\x00", version=3)
        )
        remaining_per_lane[lidx] = outside

    snapshot = bytes(ptx_buf.data)
    try:
        mpl_base, pt_gid = _upsert_2428_member_lanes(ptx_buf, member_lanes, group_name)
        c262c = ptx_buf.session.chunk_map[0x262C]
        existing_grps = [raw for _, raw in find_subchunk_spans(c262c.raw, 0x262B)]
        old_gc = len(existing_grps)
        grp_blocks = [
            serialize_clip_group_262b(
                group_name, start_pos=start_sample, length_pos=end_sample - start_sample,
                member_playlist_index=mpl_base + ch_i, group_id=pt_gid, channel_index=ch_i,
            )
            for ch_i in range(len(lane_idxs))
        ]
        new_262c = build_zchunk(
            0x262C,
            struct.pack("<I", old_gc + len(grp_blocks)) + b"".join(existing_grps) + b"".join(grp_blocks) + b"\x00\x00\x00\x00",
            version=c262c.version,
        )
        splice_top_chunk(ptx_buf.data, 0x262C, new_262c)
        ptx_buf.invalidate()

        c1054_off, lanes_after = _require_1054_lanes(ptx_buf, lane_idxs)
        updates: list[tuple[int, bytes]] = []
        for ch_i, lidx in enumerate(lane_idxs):
            grp_plc = build_zchunk(0x1050, serialize_placement_104f(old_gc + ch_i, start_sample, is_compound=True) + b"\x00\x01\x01", version=3)
            updates.append((lidx, _rebuild_lane_1052(lanes_after[lidx][1], [*remaining_per_lane[lidx], grp_plc])))
        _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes_after, updates)
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise
    return {"track": trk.name, "group_name": group_name, "group_index": old_gc}


def patch_dissolve_clip_group_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, group_name_or_start: str | int,
) -> dict[str, Any]:
    """Dissolve a clip group on *track_ref*, rebasing its ``0x2428`` member placements back onto the track."""
    trk = _resolve_audio_track(ptx_buf, track_ref)
    target = next(
        (
            c for c in trk.clips
            if c.is_compound and (
                (isinstance(group_name_or_start, int) and not isinstance(group_name_or_start, bool) and c.start_sample == group_name_or_start)
                or (isinstance(group_name_or_start, str) and c.clip_name == group_name_or_start)
            )
        ),
        None,
    )
    if target is None:
        raise PtxNotFoundError(f"Clip group {group_name_or_start!r} not found on track {trk.name!r}")
    c2428 = ptx_buf.session.chunk_map.get(0x2428)
    if c2428 is None:
        raise PtxCorruptFileError("Missing 0x2428 clip-group member playlists chunk")
    member_lanes_all = find_subchunk_spans(c2428.raw, 0x1052)
    lane_idxs = _track_lane_indices(ptx_buf, trk)
    c1054_off, lanes = _require_1054_lanes(ptx_buf, lane_idxs)
    comp = ptx_buf.session.compound_clips[target.clip_index] if target.clip_index < len(ptx_buf.session.compound_clips) else None
    base_mpl = comp.member_playlist_index if (comp and comp.member_playlist_index is not None) else target.clip_index
    rebased_count = 0
    updates: list[tuple[int, bytes]] = []
    for ch_i, lidx in enumerate(lane_idxs):
        entries = [raw for _, raw in find_subchunk_spans(lanes[lidx][1], 0x1050)]
        kept = [
            e for e in entries
            if not (not _entry_is_fade(e) and _entry_is_compound(e) and _entry_start_sample(e) == target.start_sample)
        ]
        mpl_i = base_mpl + ch_i
        if 0 <= mpl_i < len(member_lanes_all):
            members = [raw for _, raw in find_subchunk_spans(member_lanes_all[mpl_i][1], 0x1050)]
            rebased = [
                _update_104f_start(
                    m,
                    ((p - ZERO_TICKS) if (p := _entry_start_sample(m)) >= ZERO_TICKS else p) + target.start_sample,
                )
                for m in members
            ]
            rebased_count += len(rebased)
            kept.extend(rebased)
        updates.append((lidx, _rebuild_lane_1052(lanes[lidx][1], kept)))
    _apply_lane_replacements_atomic(ptx_buf, c1054_off, lanes, updates)
    return {"track": trk.name, "dissolved": target.clip_name, "restored_placements": rebased_count}
