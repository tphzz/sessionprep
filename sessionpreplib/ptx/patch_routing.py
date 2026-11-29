"""Validated Pro Tools ``.ptx`` routing patchers (busses, bus rename, track I/O, sends, user delay, folder & track removal).

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import struct
from typing import Any

from ._document import (
    PtxBuffer,
    assemble_top_chunks,
    atomic_ptx_buffer,
    find_audio_strip_container,
    iter_mixer_strips,
    locate_261b_delay_offset,
    locate_261b_input_slot,
    resolve_strip_audio_container,
    resolve_track,
    run_validated_bytes_patch,
    splice_nested,
)
from .codec import (
    find_subchunk_spans,
    find_zchunk_offset,
    normalize_ptx_uuid16,
    read_lp_str,
    splice_top_chunk,
)
from .models import (
    SEND_SLOTS,
    PtxBusRequest,
    PtxCorruptFileError,
    PtxNotFoundError,
    PtxSendPatch,
    PtxSendRequest,
    PtxSignalPath,
    PtxTrack,
    PtxValidationError,
    TrackRef,
)
from .units import parse_slot_index
from .writer_blueprints import (
    OutputBusSpec,
    build_empty_send_260d,
    build_output_bus_260e,
    build_output_mirror_4856,
    build_populated_send_260d,
    build_signal_path_2602,
    resolve_track_format_codes,
)
from .writer_index import build_index_0002_from_scratch
from .writer_media_mutations import (
    mutate_1015_and_1054_media,
    mutate_1058_midi_tracks,
    plan_existing_media_survival,
    plan_existing_midi_survival,
)
from .writer_primitives import (
    encode_lp_str,
    generate_ptx_uuid,
    parse_index_0002,
    replace_index_0002_chunk,
    serialize_folder_tree_210c,
)
from .writer_track_mutations import (
    TrackSlotOp,
    mutate_202b_groups_for_track_map,
    mutate_2030_markers_for_track_map,
    mutate_210c_folders,
    mutate_2107_tracks,
    mutate_2519_tracks,
    mutate_2587_ui_state,
    mutate_2624_mixer,
)

_UNSET: Any = object()


def _resolve_signal_path(ptx_buf: PtxBuffer, name_or_uuid: str) -> PtxSignalPath:
    sess = ptx_buf.session
    sp = sess.signal_path_by_name(name_or_uuid)
    if sp is not None:
        return sp
    low = name_or_uuid.strip().lower().replace("-", "").strip("{}")
    for cand in sess.signal_paths:
        if cand.uuid_hex.lower() == low:
            return cand
    raise PtxNotFoundError(f"Signal path {name_or_uuid!r} not found in .ptx session")


def _to_output_bus_spec(ptx_buf: PtxBuffer, sp: PtxSignalPath) -> OutputBusSpec:
    paths_2603 = [p for p in ptx_buf.session.signal_paths if p.source_chunk == "0x2603"]
    ptsl_idx = next((i for i, p in enumerate(paths_2603) if p.uuid_hex == sp.uuid_hex), sp.index)
    parent_u16 = normalize_ptx_uuid16(sp.parent_uuid_hex) if sp.parent_uuid_hex and len(sp.parent_uuid_hex) == 32 else None
    return OutputBusSpec(
        ptsl_index=ptsl_idx,
        uuid16=normalize_ptx_uuid16(sp.uuid_hex),
        name=sp.name,
        channel_count=sp.channel_count,
        parent_uuid16=parent_u16,
    )


def _stem_code_for_channels(channels: int) -> int:
    if channels <= 1:
        return 0
    if channels == 2:
        return 1
    return {3: 2, 4: 4, 5: 6, 6: 7, 7: 11, 8: 12, 10: 15, 12: 16}.get(channels, 1)


def patch_add_buses_on_buffer(
    ptx_buf: PtxBuffer,
    buses: Sequence[PtxBusRequest],
) -> list[dict[str, Any]]:
    """Append one or more internal Pro Tools busses (plus optional L/R subpaths) into ``0x2603``."""
    if not buses:
        raise PtxValidationError("buses must be a non-empty sequence of PtxBusRequest")
    sess = ptx_buf.session
    c2603 = sess.chunk_map.get(0x2603)
    if c2603 is None or c2603.offset + 13 > len(ptx_buf.data):
        raise PtxCorruptFileError("Missing or truncated 0x2603 signal-paths chunk")

    existing_names = {p.name for p in sess.signal_paths if p.source_chunk == "0x2603"}
    max_ch = max((max(p.bus_channels, default=0) for p in sess.signal_paths if p.source_chunk == "0x2603"), default=3)
    ch_cursor = max(4, max_ch + 1)
    old_cnt = struct.unpack_from("<I", ptx_buf.data, c2603.offset + 9)[0]
    new_chunks: list[bytes] = []
    added: list[dict[str, Any]] = []
    running_idx = old_cnt

    for req in buses:
        if not req.name.strip():
            raise PtxValidationError("Bus name cannot be empty")
        if req.name in existing_names:
            raise PtxValidationError(f"Signal path {req.name!r} already exists in 0x2603")
        _lw, _mw, _ew, nch = resolve_track_format_codes(None, req.track_format)
        bus_u16 = normalize_ptx_uuid16(req.uuid_hex) if req.uuid_hex else generate_ptx_uuid()
        ch_list = list(range(ch_cursor, ch_cursor + nch))
        new_chunks.append(build_signal_path_2602(req.name, bus_u16, ch_list, track_format=req.track_format))
        parent_io = running_idx + 1
        running_idx += 1
        existing_names.add(req.name)
        sub_names: list[str] = []
        if req.create_subpaths and nch == 2:
            for suffix, ch_num in (("L", ch_list[0]), ("R", ch_list[1])):
                sub_name = f"{req.name}.{suffix}"
                if sub_name in existing_names:
                    raise PtxValidationError(f"Signal path subpath {sub_name!r} already exists in 0x2603")
                new_chunks.append(
                    build_signal_path_2602(
                        sub_name, generate_ptx_uuid(), [ch_num],
                        track_format="Mono", parent_io_index=parent_io, parent_uuid16=bus_u16,
                    )
                )
                existing_names.add(sub_name)
                sub_names.append(sub_name)
                running_idx += 1
        ch_cursor += nch
        added.append({"name": req.name, "format": req.track_format, "channels": ch_list, "subpaths": sub_names})

    insert_pos = c2603.offset + 7 + c2603.size
    payload = b"".join(new_chunks)
    with atomic_ptx_buffer(ptx_buf):
        struct.pack_into("<I", ptx_buf.data, c2603.offset + 9, old_cnt + len(new_chunks))
        splice_nested(ptx_buf.data, insert_pos, insert_pos, payload, (c2603.offset,))
        ptx_buf.invalidate()
    return added


def patch_add_buses(ptx_raw: bytes, buses: Sequence[PtxBusRequest]) -> tuple[bytes, list[dict[str, Any]]]:
    """Append internal busses into ``0x2603`` and return ``(patched_bytes, summary)``."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_add_buses_on_buffer(buf, buses))


def _replace_lp_str_in_chunk(
    buf: bytearray, chunk_off: int, old_str: str, new_str: str, ancestors: Sequence[int],
) -> int:
    sz = struct.unpack_from("<I", buf, chunk_off + 3)[0]
    tag = struct.unpack_from("<H", buf, chunk_off + 7)[0]
    chunk_end = chunk_off + 7 + sz
    needle = encode_lp_str(old_str)
    repl = encode_lp_str(new_str)
    if tag == 0x2602:
        # 0x2602 signal path name sits at body offset 2 (chunk_off + 11, right after kind/format bytes)
        if chunk_off + 11 + len(needle) <= chunk_end and bytes(buf[chunk_off + 11 : chunk_off + 11 + len(needle)]) == needle:
            splice_nested(buf, chunk_off + 11, chunk_off + 11 + len(needle), repl, ancestors)
            return 1
        return 0
    # 0x260E bus ref: bus name sits right after UUID_PREFIX (16B) or at validated LP string offset
    count = 0
    search_end = chunk_end
    while True:
        pos = buf.rfind(needle, chunk_off + 9, search_end)
        if pos == -1:
            break
        splice_nested(buf, pos, pos + len(needle), repl, ancestors)
        count += 1
        search_end = pos
    return count


def _rename_single_bus_pair(ptx_buf: PtxBuffer, old_name: str, new_name: str) -> int:
    hits = 0
    c2624 = ptx_buf.session.chunk_map.get(0x2624)
    if c2624 is not None:
        strips = list(iter_mixer_strips(ptx_buf.data, c2624.offset))
        for span in reversed(strips):
            hits += _rename_bus_in_strip(ptx_buf.data, c2624.offset, span.tag, span.offset, span.end, old_name, new_name)
        if hits:
            ptx_buf.invalidate()
    c2603 = ptx_buf.session.chunk_map.get(0x2603)
    if c2603 is not None:
        raw_2603 = bytes(ptx_buf.data[c2603.offset : c2603.offset + 7 + c2603.size])
        for rel, _ in reversed(find_subchunk_spans(raw_2603, 0x2602)):
            hits += _replace_lp_str_in_chunk(
                ptx_buf.data, c2603.offset + rel, old_name, new_name, (c2603.offset, c2603.offset + rel),
            )
    ptx_buf.invalidate()
    return hits


def patch_rename_bus_on_buffer(ptx_buf: PtxBuffer, old_name: str, new_name: str) -> dict[str, Any]:
    """Atomically rename a bus (and its ``<old_name>.<ch>`` mono subpaths) across ``0x2603`` and tracks."""
    if not old_name.strip() or not new_name.strip():
        raise PtxValidationError("Both old_name and new_name must be non-empty")
    target = _resolve_signal_path(ptx_buf, old_name)
    src_name = target.name
    if src_name == new_name:
        return {"old_name": src_name, "new_name": new_name, "occurrences": 0}
    pairs: list[tuple[str, str]] = [(src_name, new_name)]
    seen_sub: set[str] = {src_name}
    prefix = f"{src_name}."
    for sp in ptx_buf.session.signal_paths:
        if sp.source_chunk == "0x2603" and sp.kind == target.kind and sp.name.startswith(prefix) and sp.name not in seen_sub:
            seen_sub.add(sp.name)
            pairs.append((sp.name, f"{new_name}{sp.name[len(src_name):]}"))
    for _src, dst in pairs:
        if ptx_buf.session.signal_path_by_name(dst) is not None:
            raise PtxValidationError(f"Signal path {dst!r} already exists")

    hits = 0
    with atomic_ptx_buffer(ptx_buf):
        for src, dst in pairs:
            hits += _rename_single_bus_pair(ptx_buf, src, dst)
    return {"old_name": src_name, "new_name": new_name, "occurrences": hits, "renamed_subpaths": [dst for _, dst in pairs[1:]]}


def _rename_bus_in_strip(
    buf: bytearray, c2624_off: int, strip_tag: int, strip_off: int, strip_end: int, old_name: str, new_name: str,
) -> int:
    blk = bytes(buf[strip_off:strip_end])
    resolved = resolve_strip_audio_container(blk, strip_tag, strip_off, c2624_off)
    if resolved is None:
        return 0
    base_anc, b_off, b_raw = resolved
    hits = 0
    # 1) 0x4856 output mirror (highest offset)
    for rel48, raw48 in reversed(find_subchunk_spans(b_raw, 0x4856)):
        for rel_e, _ in reversed(find_subchunk_spans(raw48, 0x260E)):
            e_off = b_off + rel48 + rel_e
            hits += _replace_lp_str_in_chunk(buf, e_off, old_name, new_name, (*base_anc, b_off + rel48, e_off))
    # 2) Input bus name right after user_delay + u32(8) (0x261B strips)
    b_cur = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    in_loc = locate_261b_input_slot(b_cur)
    if in_loc is not None:
        in_name_rel, _ = in_loc
        cur_nm, _ = read_lp_str(b_cur, in_name_rel, max_len=256)
        if cur_nm == old_name:
            old_lp = encode_lp_str(old_name)
            new_lp = encode_lp_str(new_name)
            splice_nested(buf, b_off + in_name_rel, b_off + in_name_rel + len(old_lp), new_lp, base_anc)
            hits += 1
    # 3) Main + Send 0x260D -> 0x260E
    b_cur = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    for rel_d, raw_d in reversed(find_subchunk_spans(b_cur, 0x260D)):
        for rel_e, _ in reversed(find_subchunk_spans(raw_d, 0x260E)):
            e_off = b_off + rel_d + rel_e
            hits += _replace_lp_str_in_chunk(buf, e_off, old_name, new_name, (*base_anc, b_off + rel_d, e_off))
    # 4) Insert sidechain 0x2627 -> (0x2617 ->) 0x2616 -> 0x2615 -> 0x2613 -> 0x260E
    b_cur = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    for rel_r, raw_r in reversed(find_subchunk_spans(b_cur, 0x2627)):
        r_off = b_off + rel_r
        hits += _rename_bus_in_insert_rack(buf, (*base_anc, r_off), r_off, raw_r, old_name, new_name)
    return hits


def _rename_bus_in_insert_rack(
    buf: bytearray, rack_anc: tuple[int, ...], r_off: int, raw_r: bytes, old_name: str, new_name: str,
) -> int:
    slots: list[tuple[int, int, bytes]] = []
    pos = 11 if (len(raw_r) > 11 and raw_r[11] == 0x5A) else 9
    while pos + 9 <= len(raw_r) and raw_r[pos] == 0x5A:
        csz = struct.unpack_from("<I", raw_r, pos + 3)[0]
        tag = struct.unpack_from("<H", raw_r, pos + 7)[0]
        end = pos + 7 + csz
        if csz < 2 or end > len(raw_r):
            break
        if tag in (0x2616, 0x2617):
            slots.append((pos, tag, raw_r[pos:end]))
        pos = end
    hits = 0
    for rel_s, tag_s, raw_s in reversed(slots):
        s_off = r_off + rel_s
        inner = find_subchunk_spans(raw_s, 0x2616) if tag_s == 0x2617 else [(0, raw_s)]
        for rel_16, raw_16 in reversed(inner):
            off_16 = s_off + rel_16
            anc_16 = (*rack_anc, s_off, off_16) if tag_s == 0x2617 else (*rack_anc, off_16)
            for rel_15, raw_15 in reversed(find_subchunk_spans(raw_16, 0x2615)):
                off_15 = off_16 + rel_15
                for rel_13, raw_13 in reversed(find_subchunk_spans(raw_15, 0x2613)):
                    off_13 = off_15 + rel_13
                    for rel_e, _ in reversed(find_subchunk_spans(raw_13, 0x260E)):
                        e_off = off_13 + rel_e
                        hits += _replace_lp_str_in_chunk(buf, e_off, old_name, new_name, (*anc_16, off_15, off_13, e_off))
    return hits


def patch_rename_bus(ptx_raw: bytes, old_name: str, new_name: str) -> tuple[bytes, dict[str, Any]]:
    """Rename a bus across ``0x2603`` and all track references."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_rename_bus_on_buffer(buf, old_name, new_name))


def patch_track_user_delay_on_buffer(
    ptx_buf: PtxBuffer,
    track_delays_samples: Mapping[str, int],
) -> dict[str, int]:
    """Atomically patch signed ``i32`` user delay compensation in samples on one or more tracks."""
    if not track_delays_samples:
        raise PtxValidationError("track_delays_samples must be non-empty")
    planned: list[tuple[str, int, int]] = []
    for ref, delay in track_delays_samples.items():
        if isinstance(delay, bool) or not isinstance(delay, int) or not (-0x8000_0000 <= delay <= 0x7FFF_FFFF):
            raise PtxValidationError(f"User delay for {ref!r} out of i32 range: {delay!r}")
        trk = resolve_track(ptx_buf, ref)
        _anc, cont_off, cont_raw, _tag = find_audio_strip_container(ptx_buf, trk)
        d_rel = locate_261b_delay_offset(cont_raw)
        if d_rel is None:
            raise PtxValidationError(f"Track {trk.name!r} ({trk.track_type}) has no writable user_delay slot")
        planned.append((trk.name, cont_off + d_rel, delay))
    results: dict[str, int] = {}
    with atomic_ptx_buffer(ptx_buf):
        for name, abs_off, val in planned:
            struct.pack_into("<i", ptx_buf.data, abs_off, val)
            results[name] = val
        ptx_buf.invalidate()
    return results


def patch_track_user_delay(
    ptx_raw: bytes, track_delays_samples: Mapping[str, int],
) -> tuple[bytes, dict[str, int]]:
    """Patch signed ``i32`` track user delay in samples."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_track_user_delay_on_buffer(buf, track_delays_samples))


def patch_track_io_on_buffer(
    ptx_buf: PtxBuffer,
    track_ref: TrackRef,
    *,
    input_bus: str | None = _UNSET,
    output_bus: str | None = _UNSET,
    additional_outputs: Sequence[str] | None = _UNSET,
) -> dict[str, Any]:
    """Assign or clear track Input bus and/or Main Output bus(es) (including multi-output)."""
    trk = resolve_track(ptx_buf, track_ref)
    cont_anc, cont_off, cont_raw, strip_tag = find_audio_strip_container(ptx_buf, trk)
    # Pre-resolve and validate all buses before mutating buffer
    out_specs: list[OutputBusSpec] | None = None
    if output_bus is not _UNSET or additional_outputs is not _UNSET:
        out_specs = _resolve_output_specs_for_patch(ptx_buf, trk, output_bus, additional_outputs)
    in_spec: OutputBusSpec | None = None
    do_input = input_bus is not _UNSET
    if do_input:
        if strip_tag == 0x2621 or locate_261b_input_slot(cont_raw) is None:
            raise PtxValidationError(f"Track {trk.name!r} ({trk.track_type}) does not support audio input bus routing")
        in_spec = _to_output_bus_spec(ptx_buf, _resolve_signal_path(ptx_buf, input_bus)) if input_bus else None

    summary: dict[str, Any] = {"track": trk.name}
    with atomic_ptx_buffer(ptx_buf):
        if out_specs is not None:
            _apply_track_outputs(ptx_buf.data, cont_anc, cont_off, out_specs)
            summary["outputs"] = [sp.name for sp in out_specs]
        if do_input:
            _apply_track_input(ptx_buf.data, cont_anc, cont_off, in_spec)
            summary["input"] = in_spec.name if in_spec else None
        ptx_buf.invalidate()
    return summary


def _resolve_output_specs_for_patch(
    ptx_buf: PtxBuffer,
    trk: PtxTrack,
    output_bus: str | None,
    additional_outputs: Sequence[str] | None,
) -> list[OutputBusSpec]:
    names: list[str] = []
    if output_bus is _UNSET:
        if trk.main_output and trk.main_output.name:
            names.append(trk.main_output.name)
    elif output_bus is not None:
        names.append(output_bus)
    if additional_outputs is _UNSET:
        names.extend(ref.name for ref in trk.additional_outputs if ref.name)
    elif additional_outputs is not None:
        names.extend(additional_outputs)
    return [_to_output_bus_spec(ptx_buf, _resolve_signal_path(ptx_buf, nm)) for nm in names]


def _apply_track_outputs(
    buf: bytearray, base_anc: tuple[int, ...], b_off: int, out_specs: Sequence[OutputBusSpec],
) -> None:
    out_chunks = [
        build_output_bus_260e(
            sp.ptsl_index, sp.uuid16, sp.name,
            parent_uuid16=sp.parent_uuid16, stem_code=_stem_code_for_channels(sp.channel_count),
        )
        for sp in out_specs
    ]
    # 1) Update 0x4856 mirror (higher offset first)
    b_raw = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    s4856 = find_subchunk_spans(b_raw, 0x4856)
    if s4856:
        r48, raw48 = s4856[-1]
        splice_nested(buf, b_off + r48, b_off + r48 + len(raw48), build_output_mirror_4856(out_chunks), base_anc)
    # 2) Update main 0x260D output list
    b_raw = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    d_spans = find_subchunk_spans(b_raw, 0x260D)
    if not d_spans:
        raise PtxCorruptFileError("Missing main 0x260D strip inside audio mixer container")
    d0_off = b_off + d_spans[0][0]
    d0 = d_spans[0][1]
    s1029 = find_subchunk_spans(d0, 0x1029)
    if not s1029:
        raise PtxCorruptFileError("Missing 0x1029 inside main 0x260D")
    out_start = s1029[0][0] + len(s1029[0][1])
    if out_start + 2 > len(d0):
        raise PtxCorruptFileError("Truncated 0x260E output count inside main 0x260D")
    old_out_cnt = struct.unpack_from("<H", d0, out_start)[0]
    cur = out_start + 2
    for _ in range(old_out_cnt):
        if cur + 9 > len(d0) or d0[cur] != 0x5A:
            raise PtxCorruptFileError("Malformed 0x260E list inside main 0x260D")
        csz = struct.unpack_from("<I", d0, cur + 3)[0]
        if csz < 2 or cur + 7 + csz > len(d0):
            raise PtxCorruptFileError("Truncated 0x260E entry inside main 0x260D")
        cur += 7 + csz
    repl = struct.pack("<H", len(out_chunks)) + b"".join(out_chunks)
    splice_nested(buf, d0_off + out_start, d0_off + cur, repl, (*base_anc, d0_off))


def _apply_track_input(
    buf: bytearray, base_anc: tuple[int, ...], b_off: int, in_spec: OutputBusSpec | None,
) -> None:
    b_raw = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    loc = locate_261b_input_slot(b_raw)
    if loc is None:
        raise PtxCorruptFileError("Could not locate 0x261B input bus slot")
    name_rel, slot_end = loc
    if in_spec is not None:
        slot_bytes = encode_lp_str(in_spec.name) + in_spec.uuid16 + bytes([0, 2])
        raw_idx = (in_spec.ptsl_index + 1) & 0xFFFF
    else:
        slot_bytes = encode_lp_str("") + (b"\x00" * 16) + bytes([0, 0])
        raw_idx = 0xFFFF
    splice_nested(buf, b_off + name_rel, b_off + slot_end, slot_bytes, base_anc)
    b_raw2 = bytes(buf[b_off : b_off + 7 + struct.unpack_from("<I", buf, b_off + 3)[0]])
    p27 = find_zchunk_offset(b_raw2, 0x2627, 9)
    if p27 >= 3:
        struct.pack_into("<H", buf, b_off + p27 - 3, raw_idx)


def patch_track_io(
    ptx_raw: bytes,
    track_ref: TrackRef,
    *,
    input_bus: str | None = _UNSET,
    output_bus: str | None = _UNSET,
    additional_outputs: Sequence[str] | None = _UNSET,
) -> tuple[bytes, dict[str, Any]]:
    """Assign or clear track Input and/or Main Output bus(es)."""
    return run_validated_bytes_patch(
        ptx_raw,
        lambda buf: patch_track_io_on_buffer(
            buf, track_ref, input_bus=input_bus, output_bus=output_bus, additional_outputs=additional_outputs,
        ),
    )


def patch_track_sends_on_buffer(
    ptx_buf: PtxBuffer,
    track_ref: TrackRef,
    slot: str | int,
    spec: PtxSendRequest | PtxSendPatch | None,
    *,
    overwrite_automation: bool = False,
) -> dict[str, Any]:
    """Create, update, or remove a mixer Send on Slot ``A..J`` of *track_ref*."""
    trk = resolve_track(ptx_buf, track_ref)
    slot_idx = parse_slot_index(slot, max_slots=10)
    cont_anc, cont_off, cont_raw, _tag = find_audio_strip_container(ptx_buf, trk)
    d_spans = find_subchunk_spans(cont_raw, 0x260D)
    if len(d_spans) <= slot_idx + 1:
        raise PtxValidationError(f"Track {trk.name!r} does not have send slot {SEND_SLOTS[slot_idx]}")
    send_rel, send_raw = d_spans[slot_idx + 1]
    is_stereo_track = trk.channel_count >= 2

    existing = trk.send_by_slot(slot_idx)
    if not overwrite_automation and existing is not None:
        for lane in (existing.volume_automation, existing.mute_automation, existing.pan_left_automation, existing.pan_right_automation):
            if lane is not None and lane.is_automated:
                raise PtxValidationError(
                    f"Track {trk.name!r} send {SEND_SLOTS[slot_idx]} has multi-point {lane.parameter} automation; "
                    "pass overwrite_automation=True to replace"
                )

    if spec is None:
        repl = build_empty_send_260d(is_stereo=is_stereo_track)
        splice_nested(ptx_buf.data, cont_off + send_rel, cont_off + send_rel + len(send_raw), repl, cont_anc)
        ptx_buf.invalidate()
        return {"track": trk.name, "slot": SEND_SLOTS[slot_idx], "action": "cleared"}

    if isinstance(spec, PtxSendRequest):
        bus_name, level_db, is_pre = spec.bus_name, spec.level_db, spec.is_pre_fader
        is_muted, is_active = spec.is_muted, not spec.is_inactive
        pan_l, pan_r = spec.pan_left, spec.pan_right
    else:
        bus_name = spec.bus_name if spec.bus_name is not None else (existing.destination.name if existing else "")
        if not bus_name:
            raise PtxValidationError(f"Send slot {SEND_SLOTS[slot_idx]} on {trk.name!r} is empty; specify bus_name")
        level_db = spec.level_db if spec.level_db is not None else (existing.volume_db if existing and existing.volume_db is not None else 0.0)
        is_pre = spec.is_pre_fader if spec.is_pre_fader is not None else (existing.is_pre_fader if existing else False)
        is_muted = spec.is_muted if spec.is_muted is not None else (existing.is_muted if existing else False)
        is_active = (not spec.is_inactive) if spec.is_inactive is not None else (existing.is_active if existing else True)
        pan_l = spec.pan_left if spec.pan_left is not None else (existing.pan_left if existing else None)
        pan_r = spec.pan_right if spec.pan_right is not None else (existing.pan_right if existing else None)

    bus_spec = _to_output_bus_spec(ptx_buf, _resolve_signal_path(ptx_buf, bus_name))
    repl = build_populated_send_260d(
        bus_spec, is_stereo_track=is_stereo_track, level_db=level_db,
        is_pre_fader=is_pre, is_muted=is_muted, is_active=is_active,
        pan_left=pan_l, pan_right=pan_r, timebase=trk.timebase,
    )
    splice_nested(ptx_buf.data, cont_off + send_rel, cont_off + send_rel + len(send_raw), repl, cont_anc)
    ptx_buf.invalidate()
    return {"track": trk.name, "slot": SEND_SLOTS[slot_idx], "bus": bus_spec.name, "level_db": level_db, "pre_fader": is_pre}


def patch_track_sends(
    ptx_raw: bytes,
    track_ref: TrackRef,
    slot: str | int,
    spec: PtxSendRequest | PtxSendPatch | None,
    *,
    overwrite_automation: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Create, update, or clear a mixer send slot."""
    return run_validated_bytes_patch(
        ptx_raw, lambda buf: patch_track_sends_on_buffer(buf, track_ref, slot, spec, overwrite_automation=overwrite_automation),
    )


def _reparent_210c_child(c210c_raw: bytes, child_u16: bytes, new_parent_u16: bytes | None) -> bytes:
    """Detach *child_u16* from its current parent folder (preserving its own children if it is a folder) and attach under *new_parent_u16*."""
    if len(c210c_raw) < 13 or c210c_raw[0] != 0x5A:
        raise PtxCorruptFileError("Truncated 0x210C folder hierarchy chunk")
    ver = struct.unpack_from("<H", c210c_raw, 1)[0]
    fcnt = struct.unpack_from("<I", c210c_raw, 9)[0]
    pos = 13
    folders: list[tuple[bytes, list[bytes]]] = []
    seen_parents: set[bytes] = set()
    for _ in range(fcnt):
        if pos + 21 > len(c210c_raw):
            raise PtxCorruptFileError("Truncated 0x210C folder entry")
        f_uuid = c210c_raw[pos + 1 : pos + 17]
        ccnt = struct.unpack_from("<I", c210c_raw, pos + 17)[0]
        pos += 21
        if ccnt > (len(c210c_raw) - pos) // 17:
            raise PtxCorruptFileError(f"0x210C child count {ccnt} exceeds bounds")
        children: list[bytes] = []
        for _ in range(ccnt):
            c_uuid = c210c_raw[pos + 1 : pos + 17]
            pos += 17
            if c_uuid != child_u16:
                children.append(c_uuid)
        if new_parent_u16 is not None and f_uuid == new_parent_u16:
            children.append(child_u16)
        seen_parents.add(f_uuid)
        folders.append((f_uuid, children))
    if new_parent_u16 is not None and new_parent_u16 not in seen_parents:
        folders.append((new_parent_u16, [child_u16]))
    return serialize_folder_tree_210c(folders, version=ver)


def patch_set_track_folder_on_buffer(
    ptx_buf: PtxBuffer, track_ref: TrackRef, folder_name: str | None,
) -> dict[str, Any]:
    """Reparent an existing track into *folder_name* (or top-level when ``None``) via ``0x210C``."""
    trk = resolve_track(ptx_buf, track_ref)
    trk_u16 = normalize_ptx_uuid16(trk.uuid_hex)
    trk_ids = {trk.uuid_hex, trk.uuid_braced}
    target_u16: bytes | None = None
    if folder_name is not None:
        folder = resolve_track(ptx_buf, folder_name)
        if not folder.is_folder:
            raise PtxValidationError(f"Track {folder.name!r} is not a folder ({folder.track_type})")
        if folder.uuid_hex == trk.uuid_hex:
            raise PtxValidationError(f"Cannot place folder {trk.name!r} inside itself")
        cur = folder
        visited: set[str] = {folder.uuid_hex}
        while cur.parent_folder_uuid:
            if cur.parent_folder_uuid in trk_ids:
                raise PtxValidationError(f"Folder cycle detected placing {trk.name!r} inside {folder.name!r}")
            nxt = ptx_buf.session.track_by_uuid(cur.parent_folder_uuid)
            if nxt is None or nxt.uuid_hex in visited:
                break
            visited.add(nxt.uuid_hex)
            cur = nxt
        target_u16 = normalize_ptx_uuid16(folder.uuid_hex)

    c210c = ptx_buf.session.chunk_map.get(0x210C)
    if c210c is None:
        raise PtxCorruptFileError("Missing 0x210C folder hierarchy chunk")
    updated = _reparent_210c_child(c210c.raw, trk_u16, target_u16)
    splice_top_chunk(ptx_buf.data, 0x210C, updated)
    ptx_buf.invalidate()
    return {"track": trk.name, "folder": folder_name}


def patch_set_track_folder(
    ptx_raw: bytes, track_ref: TrackRef, folder_name: str | None,
) -> tuple[bytes, dict[str, Any]]:
    """Reparent an existing track into or out of a folder."""
    return run_validated_bytes_patch(ptx_raw, lambda buf: patch_set_track_folder_on_buffer(buf, track_ref, folder_name))


def patch_remove_tracks_on_buffer(
    ptx_buf: PtxBuffer,
    track_refs: Sequence[TrackRef],
    *,
    cascade_folder_children: bool = False,
) -> list[str]:
    """Remove tracks cleanly across ``0x2519``, ``0x2107``, ``0x210C``, ``0x2587``, ``0x2624``, ``0x202B``, ``0x2030``."""
    if not track_refs:
        raise PtxValidationError("track_refs must be non-empty")
    sess = ptx_buf.session
    to_remove: set[int] = {resolve_track(ptx_buf, r).index for r in track_refs}
    if cascade_folder_children:
        changed = True
        while changed:
            changed = False
            rem_uuids = {sess.tracks[i].uuid_braced for i in to_remove} | {sess.tracks[i].uuid_hex for i in to_remove}
            for trk in sess.tracks:
                if trk.index not in to_remove and trk.parent_folder_uuid in rem_uuids:
                    to_remove.add(trk.index)
                    changed = True
    else:
        rem_uuids = {sess.tracks[i].uuid_braced for i in to_remove} | {sess.tracks[i].uuid_hex for i in to_remove}
        for trk in sess.tracks:
            if trk.index not in to_remove and trk.parent_folder_uuid in rem_uuids:
                raise PtxValidationError(
                    f"Cannot remove folder containing {trk.name!r}; pass cascade_folder_children=True"
                )

    layout = [TrackSlotOp(old_index=t.index) for t in sess.tracks if t.index not in to_remove]
    old_to_new = {op.old_index: new_i for new_i, op in enumerate(layout) if op.old_index is not None}
    deleted_uuids = {bytes.fromhex(sess.tracks[i].uuid_hex) for i in to_remove}
    removed_names = [sess.tracks[i].name for i in sorted(to_remove)]

    replacements: dict[int, bytes] = {}
    deleted_indices = sorted(to_remove)
    c2624 = sess.chunk_map.get(0x2624)
    old_pl_map: Mapping[int, int] | None = None
    old_midi_map: Mapping[int, int] | None = None
    if c2624 is not None:
        c1015, c1054 = sess.chunk_map.get(0x1015), sess.chunk_map.get(0x1054)
        if c1015 is not None and c1054 is not None:
            survival = plan_existing_media_survival(
                c1015.raw, c1054.raw, removed_names, c2624_raw=c2624.raw, deleted_old_indices=deleted_indices,
            )
            replacements[0x1015], replacements[0x1054] = mutate_1015_and_1054_media(
                c1015.raw, c1054.raw, (), survival=survival,
            )
            old_pl_map = survival.old_playlist_to_new
        if (c1058 := sess.chunk_map.get(0x1058)) is not None:
            midi_surv = plan_existing_midi_survival(c1058.raw, c2624.raw, deleted_indices)
            replacements[0x1058] = mutate_1058_midi_tracks(c1058.raw, (), midi_survival=midi_surv)
            old_midi_map = midi_surv.old_midi_to_new
    if (c := sess.chunk_map.get(0x2519)) is not None:
        replacements[0x2519] = mutate_2519_tracks(c.raw, layout, expected_old_count=len(sess.tracks))
    if (c := sess.chunk_map.get(0x2107)) is not None:
        replacements[0x2107] = mutate_2107_tracks(c.raw, layout, expected_old_count=len(sess.tracks))
    if (c := sess.chunk_map.get(0x210C)) is not None:
        replacements[0x210C] = mutate_210c_folders(c.raw, {}, deleted_uuids)
    if (c := sess.chunk_map.get(0x2587)) is not None:
        replacements[0x2587] = mutate_2587_ui_state(c.raw, layout, expected_old_count=len(sess.tracks))
    if c2624 is not None:
        replacements[0x2624] = mutate_2624_mixer(
            c2624.raw, layout, expected_old_count=len(sess.tracks),
            old_playlist_to_new=old_pl_map, old_midi_to_new=old_midi_map,
        )
    if (c := sess.chunk_map.get(0x202B)) is not None:
        replacements[0x202B] = mutate_202b_groups_for_track_map(c.raw, old_to_new, len(layout))
    if (c := sess.chunk_map.get(0x2030)) is not None:
        replacements[0x2030] = mutate_2030_markers_for_track_map(c.raw, old_to_new)

    out = assemble_top_chunks(bytes(ptx_buf.data), replacements)
    if parse_index_0002(bytes(out)) is not None:
        replace_index_0002_chunk(out, build_index_0002_from_scratch(bytes(out)))
    ptx_buf.replace_data(out)
    return removed_names


def patch_remove_tracks(
    ptx_raw: bytes,
    track_refs: Sequence[TrackRef],
    *,
    cascade_folder_children: bool = False,
) -> tuple[bytes, list[str]]:
    """Remove tracks cleanly from a ``.ptx`` session."""
    return run_validated_bytes_patch(
        ptx_raw,
        lambda buf: patch_remove_tracks_on_buffer(buf, track_refs, cascade_folder_children=cascade_folder_children),
        allow_track_count_change=True,
    )
