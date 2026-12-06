"""Session-level ``.ptx`` patchers: audio format, timecode, UI/transport state, and memory locations/markers."""

from __future__ import annotations

from dataclasses import asdict
import struct
from typing import Any

from ._document import PtxBuffer, assemble_top_chunks, atomic_ptx_buffer, run_validated_bytes_patch
from .codec import (
    find_zchunk_offset,
    parse_chunk_tree,
    splice_top_chunk,
    walk_sequential_zchunks,
)
from .models import (
    PtxCorruptFileError,
    PtxNotFoundError,
    PtxSessionSettings,
    PtxValidationError,
    TrackRef,
)
from .parser import PtxSession
from .patch_timing import patch_timeline_transport_on_buffer
from .writer_chunks import (
    patch_session_audio_format_1028_decrypted,
    patch_session_timecode_204d_decrypted,
    patch_session_ui_state_decrypted,
    serialize_marker_2077,
)
from .writer_index import apply_inserted_top_chunk_index_0002, apply_rebuilt_index_0002
from .writer_primitives import build_zchunk, parse_index_0002

_AUDIO_FIELDS = (
    "sample_rate", "bit_depth", "audio_format", "is_interleaved", "audio_pull_rate", "video_pull_rate",
)
_TC_FIELDS = ("fps_code", "start_frames", "feet_frames_rate", "session_length")
_UI_FIELDS = (
    "main_counter_format", "sub_counter_format", "edit_mode", "grid_relative",
    "edit_tool", "smart_tool_enabled", "pre_roll_enabled", "pre_roll_samples",
    "post_roll_enabled", "post_roll_samples", "timeline_in_sample", "timeline_out_sample",
)


def _merge_session_settings(
    settings: PtxSessionSettings | None,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = asdict(settings) if settings is not None else {}
    for k, v in overrides.items():
        if v is not None:
            merged[k] = v
    return merged


def patch_session_settings_on_buffer(
    ptx_buf: PtxBuffer,
    settings: PtxSessionSettings | None = None,
    *,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    audio_format: str | None = None,
    is_interleaved: bool | None = None,
    audio_pull_rate: str | None = None,
    video_pull_rate: str | None = None,
    fps_code: int | None = None,
    start_frames: int | None = None,
    feet_frames_rate: str | None = None,
    session_length: str | None = None,
    main_counter_format: str | None = None,
    sub_counter_format: str | None = None,
    edit_mode: str | None = None,
    grid_relative: bool | None = None,
    edit_tool: str | None = None,
    smart_tool_enabled: bool | None = None,
    pre_roll_enabled: bool | None = None,
    pre_roll_samples: int | None = None,
    post_roll_enabled: bool | None = None,
    post_roll_samples: int | None = None,
    timeline_in_sample: int | None = None,
    timeline_out_sample: int | None = None,
    pull_code: int | None = None,
    loop_playback: bool | None = None,
    record_mode: str | int | None = None,
) -> dict[str, Any]:
    """Patch ``0x1028``, ``0x204D``, ``0x2023``, ``0x2058``, and UI settings in-place on *ptx_buf*."""
    merged = _merge_session_settings(
        settings,
        {
            "sample_rate": sample_rate, "bit_depth": bit_depth, "audio_format": audio_format,
            "is_interleaved": is_interleaved, "audio_pull_rate": audio_pull_rate,
            "video_pull_rate": video_pull_rate, "fps_code": fps_code, "start_frames": start_frames,
            "feet_frames_rate": feet_frames_rate, "session_length": session_length,
            "main_counter_format": main_counter_format, "sub_counter_format": sub_counter_format,
            "edit_mode": edit_mode, "grid_relative": grid_relative, "edit_tool": edit_tool,
            "smart_tool_enabled": smart_tool_enabled, "pre_roll_enabled": pre_roll_enabled,
            "pre_roll_samples": pre_roll_samples, "post_roll_enabled": post_roll_enabled,
            "post_roll_samples": post_roll_samples, "timeline_in_sample": timeline_in_sample,
            "timeline_out_sample": timeline_out_sample, "pull_code": pull_code,
            "loop_playback": loop_playback, "record_mode": record_mode,
        },
    )
    changes: dict[str, Any] = {}
    with atomic_ptx_buffer(ptx_buf):
        audio_kw = {k: merged.get(k) for k in _AUDIO_FIELDS}
        if any(v is not None for v in audio_kw.values()):
            patch_session_audio_format_1028_decrypted(ptx_buf.data, **audio_kw)
            changes.update({k: v for k, v in audio_kw.items() if v is not None})
        tc_kw = {k: merged.get(k) for k in _TC_FIELDS}
        if any(v is not None for v in tc_kw.values()):
            patch_session_timecode_204d_decrypted(ptx_buf.data, **tc_kw)
            changes.update({k: v for k, v in tc_kw.items() if v is not None})
        ui_kw = {k: merged.get(k) for k in _UI_FIELDS}
        if any(v is not None for v in ui_kw.values()):
            applied = patch_session_ui_state_decrypted(ptx_buf.data, **ui_kw)
            changes.update({k: v for k, v in ui_kw.items() if v is not None and k in applied})
        if changes:
            ptx_buf.invalidate()
        tr_pull = merged.get("pull_code")
        tr_loop = merged.get("loop_playback")
        tr_rec = merged.get("record_mode")
        if any(v is not None for v in (tr_pull, tr_loop, tr_rec)):
            tr_res = patch_timeline_transport_on_buffer(
                ptx_buf, pull=tr_pull, loop_playback=tr_loop, record_mode=tr_rec,
            )
            changes.update(tr_res)
    return changes


def patch_session_settings(
    ptx_raw: bytes,
    settings: PtxSessionSettings | None = None,
    *,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    audio_format: str | None = None,
    is_interleaved: bool | None = None,
    audio_pull_rate: str | None = None,
    video_pull_rate: str | None = None,
    fps_code: int | None = None,
    start_frames: int | None = None,
    feet_frames_rate: str | None = None,
    session_length: str | None = None,
    main_counter_format: str | None = None,
    sub_counter_format: str | None = None,
    edit_mode: str | None = None,
    grid_relative: bool | None = None,
    edit_tool: str | None = None,
    smart_tool_enabled: bool | None = None,
    pre_roll_enabled: bool | None = None,
    pre_roll_samples: int | None = None,
    post_roll_enabled: bool | None = None,
    post_roll_samples: int | None = None,
    timeline_in_sample: int | None = None,
    timeline_out_sample: int | None = None,
    pull_code: int | None = None,
    loop_playback: bool | None = None,
    record_mode: str | int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Patch ``0x1028``, ``0x204D``, ``0x2023``, ``0x2058``, and UI settings in place."""
    return run_validated_bytes_patch(
        ptx_raw,
        lambda buf: patch_session_settings_on_buffer(
            buf, settings,
            sample_rate=sample_rate, bit_depth=bit_depth, audio_format=audio_format,
            is_interleaved=is_interleaved, audio_pull_rate=audio_pull_rate,
            video_pull_rate=video_pull_rate, fps_code=fps_code, start_frames=start_frames,
            feet_frames_rate=feet_frames_rate, session_length=session_length,
            main_counter_format=main_counter_format, sub_counter_format=sub_counter_format,
            edit_mode=edit_mode, grid_relative=grid_relative, edit_tool=edit_tool,
            smart_tool_enabled=smart_tool_enabled, pre_roll_enabled=pre_roll_enabled,
            pre_roll_samples=pre_roll_samples, post_roll_enabled=post_roll_enabled,
            post_roll_samples=post_roll_samples, timeline_in_sample=timeline_in_sample,
            timeline_out_sample=timeline_out_sample, pull_code=pull_code,
            loop_playback=loop_playback, record_mode=record_mode,
        ),
    )


def _split_2030_markers(c2030_raw: bytes) -> tuple[int, list[bytes], bytes]:
    if len(c2030_raw) < 13:
        raise PtxCorruptFileError("Truncated 0x2030 markers chunk in .ptx")
    ver = struct.unpack_from("<H", c2030_raw, 1)[0]
    cnt = struct.unpack_from("<I", c2030_raw, 9)[0]
    items, end_pos = walk_sequential_zchunks(c2030_raw, 13, cnt, expected_tag=0x2077)
    trailer = c2030_raw[end_pos:] if end_pos < len(c2030_raw) else (b"\x00" * 8)
    return ver, items, trailer


def _build_2030_chunk(items: list[bytes], version: int = 5, trailer: bytes = b"\x00" * 8) -> bytes:
    return build_zchunk(0x2030, struct.pack("<I", len(items)) + b"".join(items) + trailer, version=version)


def _resolve_marker_target(
    session: PtxSession,
    number: int | None,
    track: TrackRef | None,
) -> tuple[int, int, str]:
    used_nums = {m.number for m in session.markers}
    if number is None:
        resolved_num = next((n for n in range(1, 1000) if n not in used_nums), None)
        if resolved_num is None:
            raise PtxValidationError("All 999 Pro Tools memory location numbers are in use")
    else:
        if isinstance(number, bool):
            raise PtxValidationError(f"Invalid marker number: {number!r}")
        if number in used_nums:
            raise PtxValidationError(f"Memory location number {number} already exists in session")
        resolved_num = number
    if track is None:
        return resolved_num, -1, ""
    if isinstance(track, bool):
        raise PtxValidationError(f"Invalid marker track reference: {track!r}")
    if isinstance(track, int):
        if not (0 <= track < len(session.tracks)):
            raise PtxNotFoundError(f"Marker track index {track} out of range")
        return resolved_num, track, session.tracks[track].name
    trk = session.track_by_name(str(track))
    if trk is None:
        raise PtxNotFoundError(f"Track {track!r} not found in .ptx session")
    return resolved_num, trk.index, trk.name


def patch_add_marker_on_buffer(
    ptx_buf: PtxBuffer,
    name: str,
    start_pos: int,
    *,
    number: int | None = None,
    end_pos: int | None = None,
    reference: str = "Absolute",
    time_properties: str = "Marker",
    comments: str = "",
    color_index: int = 0,
    color_rgb: tuple[int, int, int] | None = None,
    track: TrackRef | None = None,
    zoom_settings: bool = False,
    pre_post_roll_times: bool = False,
    track_visibility: bool = False,
    track_heights: bool = False,
    group_enables: bool = False,
    window_configuration: bool = False,
) -> dict[str, Any]:
    """Add a Memory Location / Marker to ``0x2030`` in-place on *ptx_buf* (synthesizing ``0x2030`` if absent)."""
    session = ptx_buf.session
    resolved_num, track_idx, track_name = _resolve_marker_target(session, number, track)
    new_2077 = serialize_marker_2077(
        resolved_num, name, start_pos,
        end_pos=end_pos, reference=reference, time_properties=time_properties,
        comments=comments, color_index=color_index, color_rgb=color_rgb, track_index=track_idx,
        zoom_settings=zoom_settings, pre_post_roll_times=pre_post_roll_times,
        track_visibility=track_visibility, track_heights=track_heights,
        group_enables=group_enables, window_configuration=window_configuration,
    )
    c2030 = session.chunk_map.get(0x2030)
    if c2030 is not None:
        ver, items, trailer = _split_2030_markers(c2030.raw)
        items.append(new_2077)
        splice_top_chunk(ptx_buf.data, 0x2030, _build_2030_chunk(items, version=ver, trailer=trailer))
    else:
        old_dec = bytes(ptx_buf.data)
        template_idx = parse_index_0002(old_dec) if 0x0002 in session.chunk_map else None
        new_2030 = _build_2030_chunk([new_2077], version=5, trailer=b"\x00" * 8)
        new_buf = assemble_top_chunks(old_dec, {}, insertions=((0x2030, new_2030, (0x271A, 0x2505, 0x2066)),))
        if template_idx is not None:
            apply_inserted_top_chunk_index_0002(new_buf, template_idx, 0x2030, new_2030)
        ptx_buf.replace_data(new_buf)
    ptx_buf.invalidate()
    return {
        "action": "add_marker", "number": resolved_num, "name": name,
        "location": "Track" if track_idx >= 0 else "MainRuler", "track_name": track_name,
    }


def patch_add_marker(
    ptx_raw: bytes,
    name: str,
    start_pos: int,
    *,
    number: int | None = None,
    end_pos: int | None = None,
    reference: str = "Absolute",
    time_properties: str = "Marker",
    comments: str = "",
    color_index: int = 0,
    color_rgb: tuple[int, int, int] | None = None,
    track: TrackRef | None = None,
    zoom_settings: bool = False,
    pre_post_roll_times: bool = False,
    track_visibility: bool = False,
    track_heights: bool = False,
    group_enables: bool = False,
    window_configuration: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Add a Memory Location / Marker to ``0x2030`` (Main Ruler or Track marker)."""
    return run_validated_bytes_patch(
        ptx_raw,
        lambda buf: patch_add_marker_on_buffer(
            buf, name, start_pos,
            number=number, end_pos=end_pos, reference=reference, time_properties=time_properties,
            comments=comments, color_index=color_index, color_rgb=color_rgb, track=track,
            zoom_settings=zoom_settings, pre_post_roll_times=pre_post_roll_times,
            track_visibility=track_visibility, track_heights=track_heights,
            group_enables=group_enables, window_configuration=window_configuration,
        ),
    )


def patch_delete_marker_on_buffer(ptx_buf: PtxBuffer, number: int) -> dict[str, Any]:
    """Delete an existing Memory Location / Marker by its 1-based number in-place on *ptx_buf*."""
    if isinstance(number, bool):
        raise PtxValidationError(f"Invalid marker number: {number!r}")
    session = ptx_buf.session
    c2030 = session.chunk_map.get(0x2030)
    if c2030 is None:
        raise PtxNotFoundError(f"Marker #{number} not found in .ptx session")
    ver, items, trailer = _split_2030_markers(c2030.raw)
    kept: list[bytes] = []
    removed = False
    for it in items:
        if len(it) >= 11 and struct.unpack_from("<H", it, 9)[0] == number:
            removed = True
        else:
            kept.append(it)
    if not removed:
        raise PtxNotFoundError(f"Marker #{number} not found in .ptx session")
    splice_top_chunk(ptx_buf.data, 0x2030, _build_2030_chunk(kept, version=ver, trailer=trailer))
    ptx_buf.invalidate()
    return {"action": "delete_marker", "number": number}


def patch_delete_marker(ptx_raw: bytes, number: int) -> tuple[bytes, dict[str, Any]]:
    """Delete an existing Memory Location / Marker by its 1-based number from ``0x2030``."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_delete_marker_on_buffer(buf, number))


def _validate_window_view_args(
    active_window: str | None,
    edit_scroll_y: int | None,
) -> tuple[str | None, int | None]:
    canon_win: str | None = None
    if active_window is not None:
        key = active_window.strip().lower()
        if key == "edit":
            canon_win = "Edit"
        elif key == "mix":
            canon_win = "Mix"
        else:
            raise PtxValidationError(f"Unsupported active_window {active_window!r} (expected 'Edit' or 'Mix')")
    if edit_scroll_y is not None:
        if isinstance(edit_scroll_y, bool) or not isinstance(edit_scroll_y, int) or not (0 <= edit_scroll_y <= 0xFFFF_FFFF):
            raise PtxValidationError(f"edit_scroll_y must be an int in 0..4294967295, got {edit_scroll_y!r}")
    return canon_win, edit_scroll_y


def _patch_2581_scroll(
    buf: bytearray,
    edit_scroll_y: int,
    *,
    start_off: int = 9,
    end_off: int | None = None,
) -> tuple[bool, int | None, bool]:
    """Patch Edit vertical scroll inside ``0x258b -> 0x258a -> 0x2581``; return ``(patched, delta_56, has_trailer)``."""
    limit = len(buf) if end_off is None else min(len(buf), end_off)
    p8a = find_zchunk_offset(buf, 0x258A, start_off, limit)
    if p8a < 0 or p8a + 7 > limit:
        return False, None, False
    end8a = min(limit, p8a + 7 + struct.unpack_from("<I", buf, p8a + 3)[0])
    p81 = find_zchunk_offset(buf, 0x2581, p8a + 9, end8a)
    if p81 < 0 or p81 + 17 > end8a:
        return False, None, False
    end81 = p81 + 7 + struct.unpack_from("<I", buf, p81 + 3)[0]
    if end81 > end8a:
        return False, None, False
    struct.pack_into("<I", buf, p81 + 13, edit_scroll_y)
    p56 = find_zchunk_offset(buf, 0x2056, p81 + 9, end81)
    delta_56 = (p56 - p81 - 9) if p56 >= 0 else None
    has_trailer = False
    if p56 >= 0:
        p66 = find_zchunk_offset(buf, 0x2066, p56 + 9, end81)
        if p66 >= 0 and p66 + 7 <= end81:
            end66 = p66 + 7 + struct.unpack_from("<I", buf, p66 + 3)[0]
            if end66 + 13 <= end81:
                struct.pack_into("<I", buf, end66 + 9, edit_scroll_y)
                has_trailer = True
    return True, delta_56, has_trailer


def _patch_2587_window_view(
    c2587_raw: bytes,
    active_window: str | None,
    edit_scroll_y: int | None,
) -> tuple[bytes, int | None, bool, bool, dict[str, Any]]:
    """Patch ``0x2587 -> 0x2551`` window Z-order and ``0x2581`` vertical scroll."""
    top51 = parse_chunk_tree(c2587_raw, start=9)
    c51 = next((n for n in top51 if n.tag == 0x2551), None)
    if c51 is None or not c51.children:
        return c2587_raw, None, False, False, {}
    first_off = c51.children[0].offset
    c51_end = c51.offset + 7 + c51.size
    if first_off < c51.offset + 13 or c51_end > len(c2587_raw):
        return c2587_raw, None, False, False, {}
    wcount = struct.unpack_from("<I", c2587_raw, first_off - 4)[0]
    if wcount <= 0 or wcount > 32:
        return c2587_raw, None, False, False, {}
    windows, end_w = walk_sequential_zchunks(c2587_raw, first_off, wcount, limit=c51_end)
    mutated = [bytearray(w) for w in windows]
    delta_56: int | None = None
    has_trailer = False
    applied: dict[str, Any] = {}
    edit_idx = next((i for i, w in enumerate(mutated) if struct.unpack_from("<H", w, 7)[0] == 0x258B), None)
    if edit_scroll_y is not None and edit_idx is not None:
        patched, delta_56, has_trailer = _patch_2581_scroll(mutated[edit_idx], edit_scroll_y)
        if patched:
            applied["edit_scroll_y"] = edit_scroll_y
    reordered = False
    if active_window is not None:
        target_idx = (
            edit_idx
            if active_window == "Edit"
            else next(
                (i for i, w in enumerate(mutated)
                 if struct.unpack_from("<H", w, 7)[0] == 0x2552 and len(w) >= 11 and struct.unpack_from("<H", w, 9)[0] == 2),
                None,
            )
        )
        if target_idx is not None:
            applied["active_window"] = active_window
            if target_idx != 0:
                mutated = [mutated[target_idx]] + [w for i, w in enumerate(mutated) if i != target_idx]
                reordered = True
    out = bytearray(c2587_raw)
    out[first_off:end_w] = b"".join(mutated)
    return bytes(out), delta_56, reordered, has_trailer, applied


def _find_2016_embedded_2581_start(
    b16: bytes | bytearray,
    p56_16: int,
    delta_56: int | None,
    top_scroll: int | None,
) -> int | None:
    if delta_56 is not None and delta_56 >= 22 and p56_16 - delta_56 >= 9:
        cand = p56_16 - delta_56
        if struct.unpack_from("<I", b16, cand + 18)[0] == delta_56 - 22:
            return cand
    for ruler_count in range(0, 65):
        cand = p56_16 - (22 + ruler_count)
        if cand < 9 or cand + 22 > len(b16):
            continue
        if struct.unpack_from("<I", b16, cand + 18)[0] != ruler_count:
            continue
        if top_scroll is None or struct.unpack_from("<I", b16, cand + 4)[0] == top_scroll:
            return cand
    return None


def _patch_2016_embedded_scroll(
    b16: bytearray,
    edit_scroll_y: int,
    delta_56: int | None,
    top_scroll: int | None,
    has_trailer: bool,
) -> bool:
    """Patch embedded ``0x2581`` scroll mirror inside ``0x2016`` (preferring structured ``0x258B->0x258A->0x2581``)."""
    p8b = find_zchunk_offset(b16, 0x258B, 9)
    if p8b >= 0 and p8b + 7 <= len(b16):
        end8b = min(len(b16), p8b + 7 + struct.unpack_from("<I", b16, p8b + 3)[0])
        patched, _, _ = _patch_2581_scroll(b16, edit_scroll_y, start_off=p8b + 9, end_off=end8b)
        return patched
    p56_16 = find_zchunk_offset(b16, 0x2056, 9)
    if p56_16 < 0:
        return False
    patched_any = False
    emb_start = _find_2016_embedded_2581_start(b16, p56_16, delta_56, top_scroll)
    if emb_start is not None and emb_start + 8 <= len(b16):
        struct.pack_into("<I", b16, emb_start + 4, edit_scroll_y)
        patched_any = True
    p66_16 = find_zchunk_offset(b16, 0x2066, p56_16 + 9)
    if p66_16 >= 0 and p66_16 + 7 <= len(b16):
        end66_16 = p66_16 + 7 + struct.unpack_from("<I", b16, p66_16 + 3)[0]
        if end66_16 + 13 <= len(b16) and (
            has_trailer or (top_scroll is not None and struct.unpack_from("<I", b16, end66_16 + 9)[0] == top_scroll)
        ):
            struct.pack_into("<I", b16, end66_16 + 9, edit_scroll_y)
            patched_any = True
    return patched_any


def _patch_2016_window_view(
    c2016_raw: bytes,
    active_window: str | None,
    edit_scroll_y: int | None,
    delta_56: int | None,
    has_trailer: bool,
) -> tuple[bytes, dict[str, Any]]:
    """Patch mirrored active window flag and Edit vertical scroll fields in ``0x2016``."""
    b16 = bytearray(c2016_raw)
    applied: dict[str, Any] = {}
    if active_window is not None and len(b16) > 135:
        b16[135] = 1 if active_window == "Edit" else 0
        applied["active_window"] = active_window
    if edit_scroll_y is not None:
        top_scroll: int | None = None
        p11 = find_zchunk_offset(b16, 0x2011, 9)
        if p11 >= 0 and p11 + 7 <= len(b16):
            end11 = p11 + 7 + struct.unpack_from("<I", b16, p11 + 3)[0]
            if end11 + 8 <= len(b16):
                top_scroll = struct.unpack_from("<I", b16, end11 + 4)[0]
                struct.pack_into("<I", b16, end11 + 4, edit_scroll_y)
                applied["edit_scroll_y"] = edit_scroll_y
        if _patch_2016_embedded_scroll(b16, edit_scroll_y, delta_56, top_scroll, has_trailer):
            applied["edit_scroll_y"] = edit_scroll_y
    return bytes(b16), applied


def patch_window_view_on_buffer(
    ptx_buf: PtxBuffer,
    *,
    active_window: str | None = None,
    edit_scroll_y: int | None = None,
) -> dict[str, Any]:
    """Patch initial active window (``'Edit'`` / ``'Mix'``) and Edit vertical scroll on *ptx_buf*."""
    canon_win, scroll_y = _validate_window_view_args(active_window, edit_scroll_y)
    if canon_win is None and scroll_y is None:
        return {}
    session = ptx_buf.session
    c2587 = session.chunk_map.get(0x2587)
    c2016 = session.chunk_map.get(0x2016)
    changes: dict[str, Any] = {}
    with atomic_ptx_buffer(ptx_buf):
        old_dec = bytes(ptx_buf.data)
        template_idx = parse_index_0002(old_dec)
        delta_56: int | None = None
        reordered = False
        has_trailer = False
        mutated = False
        app87: dict[str, Any] = {}
        if c2587 is not None:
            new_87, delta_56, reordered, has_trailer, app87 = _patch_2587_window_view(
                c2587.raw, canon_win, scroll_y,
            )
            changes.update(app87)
            if new_87 != c2587.raw:
                splice_top_chunk(ptx_buf.data, 0x2587, new_87)
                mutated = True
        if c2016 is not None:
            win_for_16 = canon_win if (c2587 is None or "active_window" in app87) else None
            new_16, app16 = _patch_2016_window_view(
                c2016.raw, win_for_16, scroll_y, delta_56, has_trailer,
            )
            changes.update(app16)
            if new_16 != c2016.raw:
                splice_top_chunk(ptx_buf.data, 0x2016, new_16)
                mutated = True
        if reordered and template_idx is not None:
            apply_rebuilt_index_0002(ptx_buf.data, template_idx, old_dec)
            mutated = True
        if mutated:
            ptx_buf.invalidate()
    return changes


def patch_window_view(
    ptx_raw: bytes,
    *,
    active_window: str | None = None,
    edit_scroll_y: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Patch initial active window (``'Edit'`` / ``'Mix'``) and Edit vertical scroll in ``.ptx`` bytes."""
    return run_validated_bytes_patch(
        ptx_raw,
        lambda buf: patch_window_view_on_buffer(
            buf, active_window=active_window, edit_scroll_y=edit_scroll_y,
        ),
    )
