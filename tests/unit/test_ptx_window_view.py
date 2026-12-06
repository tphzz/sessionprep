"""Unit tests for Pro Tools .ptx initial active window (Edit/Mix) and Edit vertical scroll APIs."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processors.protools_ptx import apply_post_close_ptx_patches
from sessionpreplib.daw_processors.protools_ptx_offline import execute_offline_ptx_creation
from sessionpreplib.daw_processors.protools_ptx_plan import build_protools_creation_plan
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionpreplib.ptx import (
    OfflinePtxWriteRequest,
    PtxSession,
    PtxSessionBuilder,
    PtxValidationError,
    patch_window_view,
    write_offline_ptx_session,
)
from sessionpreplib.ptx.codec import (
    decrypt_ptx,
    encrypt_ptx,
    find_zchunk_offset,
    iter_top_chunks,
    parse_chunk_tree,
    validate_index_0002,
)
from sessionpreplib.ptx.lowlevel import (
    build_zchunk,
    parse_index_0002,
)
from sessionpreplib.ptx.writer_index import apply_inserted_top_chunk_index_0002


def _build_synthetic_2016_from_2587(c2587_raw: bytes, *, active_edit: bool, scroll_y: int) -> bytes:
    """Build a realistic ``0x2016`` chunk mirroring ``0x2587``'s ``0x2581`` body."""
    c51 = parse_chunk_tree(c2587_raw, start=9)[0]
    c8b = next(ch for ch in c51.children if ch.tag == 0x258B)
    c8a = next(ch for ch in c8b.children if ch.tag == 0x258A)
    c81 = next(ch for ch in c8a.children if ch.tag == 0x2581)
    c2011 = build_zchunk(0x2011, b"\x00" * 19, version=2)  # 28 B -> ends at rel 37
    body = bytearray(c2011)
    body.extend(b"\x00" * 4)
    body.extend(struct.pack("<I", scroll_y))  # rel 41
    body.extend(b"\x00" * (135 - 9 - len(body)))
    body.append(1 if active_edit else 0)  # rel 135
    body.extend(b"\x00" * 120)
    emb = bytearray(c81.body)
    struct.pack_into("<I", emb, 4, scroll_y)
    p56 = find_zchunk_offset(c81.raw, 0x2056, 9)
    p66 = find_zchunk_offset(c81.raw, 0x2066, p56 + 9) if p56 >= 0 else -1
    if p66 >= 0:
        end66_body = (p66 + 7 + struct.unpack_from("<I", c81.raw, p66 + 3)[0]) - 9
        if end66_body + 13 <= len(emb):
            struct.pack_into("<I", emb, end66_body + 9, scroll_y)
    body.extend(emb)
    body.extend(b"\x00" * 24)
    return build_zchunk(0x2016, bytes(body), version=36)


def _inject_chunk_2016(ptx_bytes: bytes, *, active_edit: bool, scroll_y: int) -> bytes:
    dec, delta = decrypt_ptx(ptx_bytes)
    chunks = iter_top_chunks(dec, strict=True)
    c2587 = next(c for c in chunks if c.tag == 0x2587)
    c2016 = _build_synthetic_2016_from_2587(c2587.raw, active_edit=active_edit, scroll_y=scroll_y)
    template_idx = parse_index_0002(dec)
    assert template_idx is not None
    idx_chunk = next(c for c in reversed(chunks) if c.tag == 0x0002)
    buf = bytearray(dec)
    buf[idx_chunk.offset:idx_chunk.offset] = c2016
    apply_inserted_top_chunk_index_0002(buf, template_idx, 0x2016, c2016)
    return encrypt_ptx(bytes(buf), delta)


def _make_base_session_bytes() -> bytes:
    builder = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    builder.add_audio_track("Kick", format="Mono")
    builder.add_audio_track("Snare", format="Mono")
    return builder.to_bytes()


def test_window_view_roundtrip_mix_to_edit_and_scroll_with_0002_validation() -> None:
    base = _make_base_session_bytes()
    s0 = PtxSession.from_bytes(base)
    assert s0.info.active_window == "Edit"
    assert s0.info.edit_scroll_y == 0

    # Switch to Mix front and non-zero Edit scroll
    mix_bytes, res_mix = patch_window_view(base, active_window="Mix", edit_scroll_y=4464)
    assert res_mix == {"edit_scroll_y": 4464, "active_window": "Mix"}
    dec_mix, _ = decrypt_ptx(mix_bytes)
    assert validate_index_0002(dec_mix)
    s_mix = PtxSession.from_bytes(mix_bytes)
    assert s_mix.info.active_window == "Mix"
    assert s_mix.info.edit_scroll_y == 4464

    # Switch back to Edit front at Track #1 (scroll_y = 0)
    edit_bytes, res_edit = patch_window_view(mix_bytes, active_window="Edit", edit_scroll_y=0)
    assert res_edit == {"edit_scroll_y": 0, "active_window": "Edit"}
    dec_edit, _ = decrypt_ptx(edit_bytes)
    assert validate_index_0002(dec_edit)
    s_edit = PtxSession.from_bytes(edit_bytes)
    assert s_edit.info.active_window == "Edit"
    assert s_edit.info.edit_scroll_y == 0


def test_window_view_patches_both_2587_and_2016_mirrors_consistently() -> None:
    base = _inject_chunk_2016(_make_base_session_bytes(), active_edit=True, scroll_y=0)
    mix_bytes, _ = patch_window_view(base, active_window="Mix", edit_scroll_y=3713)

    # Verify both 0x2587 and all 3 scroll mirrors + active flag in 0x2016
    dec_mix, _ = decrypt_ptx(mix_bytes)
    assert validate_index_0002(dec_mix)
    c16_mix = next(c for c in iter_top_chunks(dec_mix, strict=True) if c.tag == 0x2016).raw
    assert c16_mix[135] == 0
    assert struct.unpack_from("<I", c16_mix, 41)[0] == 3713

    # Edit via SessionEditor back to Edit front + scroll 0
    sess = PtxSession.from_bytes(mix_bytes)
    with sess.edit() as ed:
        ed.set_window_view(active_window="edit", edit_scroll_y=0)
        restored = ed.to_bytes()

    dec_rest, _ = decrypt_ptx(restored)
    assert validate_index_0002(dec_rest)
    s_rest = PtxSession.from_bytes(restored)
    assert s_rest.info.active_window == "Edit"
    assert s_rest.info.edit_scroll_y == 0
    c16_rest = next(c for c in iter_top_chunks(dec_rest, strict=True) if c.tag == 0x2016).raw
    assert c16_rest[135] == 1
    assert struct.unpack_from("<I", c16_rest, 41)[0] == 0
    p56 = find_zchunk_offset(c16_rest, 0x2056, 9)
    assert p56 >= 0
    p66 = find_zchunk_offset(c16_rest, 0x2066, p56 + 9)
    assert p66 >= 0
    end66 = p66 + 7 + struct.unpack_from("<I", c16_rest, p66 + 3)[0]
    assert struct.unpack_from("<I", c16_rest, end66 + 9)[0] == 0


def test_window_view_works_on_2016_only_session_without_2587() -> None:
    with_16 = _inject_chunk_2016(_make_base_session_bytes(), active_edit=False, scroll_y=2048)
    dec, delta = decrypt_ptx(with_16)
    chunks = iter_top_chunks(dec, strict=True)
    # Strip 0x2587 and 0x0002 to simulate a minimal 0x2016-only session
    stripped = bytearray(dec[:0x1F])
    struct.pack_into("<I", stripped, 0x1B, 0)
    for ch in chunks:
        if ch.tag not in (0x2587, 0x0002):
            stripped.extend(ch.raw)
    raw = encrypt_ptx(bytes(stripped), delta)

    s0 = PtxSession.from_bytes(raw)
    assert s0.info.active_window == "Mix"
    assert s0.info.edit_scroll_y == 2048

    patched, res = patch_window_view(raw, active_window="Edit", edit_scroll_y=0)
    assert res == {"active_window": "Edit", "edit_scroll_y": 0}
    s1 = PtxSession.from_bytes(patched)
    assert s1.info.active_window == "Edit"
    assert s1.info.edit_scroll_y == 0


def test_window_view_validation_errors_and_noop() -> None:
    base = _make_base_session_bytes()
    out, res = patch_window_view(base)
    assert out == base and res == {}

    with pytest.raises(PtxValidationError, match="active_window"):
        patch_window_view(base, active_window="Transport")
    with pytest.raises(PtxValidationError, match="edit_scroll_y"):
        patch_window_view(base, edit_scroll_y=-1)
    with pytest.raises(PtxValidationError, match="edit_scroll_y"):
        patch_window_view(base, edit_scroll_y=True)
    with pytest.raises(PtxValidationError, match="edit_scroll_y"):
        patch_window_view(base, edit_scroll_y=0x1_0000_0000)


def test_offline_ptx_writer_and_post_close_patch_default_to_edit_top(tmp_path: Path) -> None:
    builder = PtxSessionBuilder(sample_rate=48000, bit_depth=24)
    builder.add_folder("DRUMS", routing=True, format="Stereo")
    template_bytes = _inject_chunk_2016(builder.to_bytes(), active_edit=True, scroll_y=0)
    mix_scrolled, _ = patch_window_view(template_bytes, active_window="Mix", edit_scroll_y=4464)
    ptxt = tmp_path / "MixTemplate.ptxt"
    ptxt.write_bytes(mix_scrolled)
    pre = PtxSession.from_file(ptxt)
    assert pre.info.active_window == "Mix" and pre.info.edit_scroll_y == 4464

    # 1. Direct OfflinePtxWriteRequest with active_window="Edit", edit_scroll_y=0
    out_ptx = tmp_path / "SessionOut.ptx"
    write_offline_ptx_session(
        OfflinePtxWriteRequest(
            ptxt_path=ptxt,
            output_ptx_path=out_ptx,
            session_dir=tmp_path,
            active_window="Edit",
            edit_scroll_y=0,
        )
    )
    parsed = PtxSession.from_file(out_ptx)
    assert parsed.info.active_window == "Edit"
    assert parsed.info.edit_scroll_y == 0

    # 2. Full SessionPrep offline pipeline defaults to Edit + scroll 0
    wav = tmp_path / "Kick.wav"
    sf.write(wav, np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_24")
    tc = TrackContext("Kick.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
    sess = SessionContext(
        tracks=[tc],
        output_tracks=[tc],
        config={},
        project_name="Demo",
        transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
    )
    rf = pre.track_by_name("DRUMS")
    assert rf is not None
    plan = build_protools_creation_plan(
        ptxt,
        sess,
        {"Kick.wav": rf.uuid_braced},
        [{"id": rf.uuid_braced, "name": "DRUMS"}],
        compute_signal_flow=False,
    )
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir()
    created = execute_offline_ptx_creation(plan, proj_dir)
    s_offline = PtxSession.from_file(created.write_result.ptx_path)
    assert s_offline.info.active_window == "Edit"
    assert s_offline.info.edit_scroll_y == 0

    # 3. PTSL Hybrid apply_post_close_ptx_patches defaults to Edit + scroll 0
    hybrid_ptx = tmp_path / "Hybrid.ptx"
    hybrid_ptx.write_bytes(mix_scrolled)
    orig_hybrid, summary = apply_post_close_ptx_patches(hybrid_ptx)
    assert orig_hybrid == mix_scrolled
    assert summary["session_settings"].get("active_window") == "Edit"
    assert summary["session_settings"].get("edit_scroll_y") == 0
    s_hyb = PtxSession.from_file(hybrid_ptx)
    assert s_hyb.info.active_window == "Edit"
    assert s_hyb.info.edit_scroll_y == 0


def _inject_indexed_2586_sibling(ptx_bytes: bytes) -> bytes:
    """Insert an indexed ``0x2586`` MIDI Editor sibling window into ``0x2587 -> 0x2551`` and ``0x0002``."""
    from sessionpreplib.ptx.writer_index import apply_rebuilt_index_0002
    from sessionpreplib.ptx.writer_primitives import (
        PtxIndexEntry,
        PtxIndexOccurrence,
        PtxIndexPathStep,
        replace_index_0002_chunk,
    )

    dec, delta = decrypt_ptx(ptx_bytes)
    c87 = next(c for c in iter_top_chunks(dec, strict=True) if c.tag == 0x2587)
    c51 = parse_chunk_tree(c87.raw, start=9)[0]
    first_off = c51.children[0].offset
    c51_end = c51.offset + 7 + c51.size
    wcount = struct.unpack_from("<I", c87.raw, first_off - 4)[0]
    from sessionpreplib.ptx.codec import walk_sequential_zchunks

    windows, end_w = walk_sequential_zchunks(c87.raw, first_off, wcount, limit=c51_end)
    c2056 = build_zchunk(0x2056, b"\x00" * 41, version=6)
    c2581 = build_zchunk(0x2581, b"\x00" * 22 + c2056, version=3)
    c2583 = build_zchunk(0x2583, c2581, version=1)
    c2586 = build_zchunk(0x2586, c2583, version=1)

    # Rebuild 0x2551 and 0x2587 with [windows[0], c2586, *windows[1:]]
    new_windows = [windows[0], c2586, *windows[1:]]
    new_51_body = bytearray(c87.raw[c51.offset + 9 : first_off - 4])
    new_51_body.extend(struct.pack("<I", len(new_windows)))
    new_51_body.extend(b"".join(new_windows))
    new_51_body.extend(c87.raw[end_w:c51_end])
    new_51 = build_zchunk(0x2551, bytes(new_51_body), version=c51.version)
    new_87 = build_zchunk(0x2587, new_51 + c87.raw[c51_end:], version=c87.version)

    buf = bytearray(dec)
    old_idx = parse_index_0002(dec)
    assert old_idx is not None
    from sessionpreplib.ptx.codec import splice_top_chunk

    splice_top_chunk(buf, 0x2587, new_87)
    apply_rebuilt_index_0002(buf, old_idx, dec)
    # Register (0x2587, 0x2551, 0x2586, 0x2583, 0x2581, 0x2056) in 0x0002
    new_dec = bytes(buf)
    c87_new = next(c for c in iter_top_chunks(new_dec, strict=True) if c.tag == 0x2587)
    p51 = c87_new.offset + 9
    p86 = c87_new.offset + find_zchunk_offset(c87_new.raw, 0x2586, 9)
    p83 = p86 + 9
    p81 = p83 + 9
    p56 = p81 + 9 + 22
    cur_idx = parse_index_0002(new_dec)
    assert cur_idx is not None
    z5, z6 = b"\x00" * 5, b"\x00" * 6
    cur_idx.entries.append(
        PtxIndexEntry(
            path=[
                PtxIndexPathStep(0x2587, -1, z5),
                PtxIndexPathStep(0x2551, c87_new.offset, z5),
                PtxIndexPathStep(0x2586, p51, z5),
                PtxIndexPathStep(0x2583, p86, z5),
                PtxIndexPathStep(0x2581, p83, z5),
                PtxIndexPathStep(0x2056, p81, z5),
            ],
            occurrences=[PtxIndexOccurrence(1, (p56,), z6)],
        )
    )
    replace_index_0002_chunk(buf, cur_idx)
    assert validate_index_0002(bytes(buf))
    return encrypt_ptx(bytes(buf), delta)


def test_window_view_three_window_reorder_with_indexed_sibling_and_simultaneous_track_add(tmp_path: Path) -> None:
    three_win = _inject_indexed_2586_sibling(_make_base_session_bytes())
    # [Edit, 0x2586, Mix] -> [Mix, Edit, 0x2586]
    mix_front, _ = patch_window_view(three_win, active_window="Mix", edit_scroll_y=3200)
    dec_mix, _ = decrypt_ptx(mix_front)
    assert validate_index_0002(dec_mix)
    s_mix = PtxSession.from_bytes(mix_front)
    assert s_mix.info.active_window == "Mix" and s_mix.info.edit_scroll_y == 3200

    # [Mix, Edit, 0x2586] -> [Edit, Mix, 0x2586]
    edit_front, _ = patch_window_view(mix_front, active_window="Edit", edit_scroll_y=0)
    dec_edit, _ = decrypt_ptx(edit_front)
    assert validate_index_0002(dec_edit)
    s_edit = PtxSession.from_bytes(edit_front)
    assert s_edit.info.active_window == "Edit" and s_edit.info.edit_scroll_y == 0

    # Simultaneous 0x258A resize (adding a new track) + 0x258B reorder with indexed 0x2586 sibling
    ptxt = tmp_path / "ThreeWinMix.ptxt"
    ptxt.write_bytes(mix_front)
    out_ptx = tmp_path / "ThreeWinOut.ptx"
    from sessionpreplib.ptx import OfflineNonAudioTrackRequest

    write_offline_ptx_session(
        OfflinePtxWriteRequest(
            ptxt_path=ptxt,
            output_ptx_path=out_ptx,
            session_dir=tmp_path,
            extra_tracks=(OfflineNonAudioTrackRequest(track_name="Aux1", track_type="Aux", track_format="Stereo"),),
            active_window="Edit",
            edit_scroll_y=0,
        )
    )
    dec_out, _ = decrypt_ptx(out_ptx.read_bytes())
    assert validate_index_0002(dec_out)
    s_out = PtxSession.from_file(out_ptx)
    assert s_out.info.active_window == "Edit" and s_out.info.edit_scroll_y == 0


def test_window_view_missing_subchunks_and_docked_editor_do_not_corrupt() -> None:
    base = _make_base_session_bytes()
    dec, delta = decrypt_ptx(base)
    c87 = next(c for c in iter_top_chunks(dec, strict=True) if c.tag == 0x2587)

    # Build a realistic 0x2016 containing a docked 0x2553->0x2583->0x2581(0x2056) BEFORE 0x258A->0x2581
    docked_marker = 0x11223344
    docked_2056 = build_zchunk(0x2056, b"\x00" * 41, version=6)
    docked_2581 = build_zchunk(0x2581, struct.pack("<II", 0, docked_marker) + b"\x00" * 14 + docked_2056, version=3)
    docked_2583 = build_zchunk(0x2583, docked_2581, version=1)
    docked_2553 = build_zchunk(0x2553, docked_2583, version=30)

    c51 = parse_chunk_tree(c87.raw, start=9)[0]
    orig_8b = next(ch for ch in c51.children if ch.tag == 0x258B)
    orig_8a = next(ch for ch in orig_8b.children if ch.tag == 0x258A)
    orig_81 = next(ch for ch in orig_8a.children if ch.tag == 0x2581)
    real_81 = bytearray(orig_81.raw)
    struct.pack_into("<I", real_81, 13, 2500)
    real_8a = build_zchunk(0x258A, bytes(real_81), version=2)
    emb_8b = build_zchunk(0x258B, docked_2553 + real_8a, version=1)
    c2011 = build_zchunk(0x2011, b"\x00" * 19, version=2)
    b16 = bytearray(c2011 + b"\x00" * 4 + struct.pack("<I", 2500))
    b16.extend(b"\x00" * (135 - 9 - len(b16)))
    b16.append(1)
    b16.extend(b"\x00" * 80)
    b16.extend(emb_8b)
    c2016 = build_zchunk(0x2016, bytes(b16), version=36)

    # Strip 0x2587 & 0x0002 so 0x2016 path is exercised directly
    stripped = bytearray(dec[:0x1F])
    struct.pack_into("<I", stripped, 0x1B, 0)
    for ch in iter_top_chunks(dec, strict=True):
        if ch.tag not in (0x2587, 0x0002):
            stripped.extend(ch.raw)
    stripped.extend(c2016)
    raw = encrypt_ptx(bytes(stripped), delta)

    patched, _ = patch_window_view(raw, edit_scroll_y=0)
    pdec, _ = decrypt_ptx(patched)
    c16_after = next(c for c in iter_top_chunks(pdec, strict=True) if c.tag == 0x2016).raw
    # Docked editor 0x2581 must remain completely untouched while 0x258A->0x2581 becomes 0
    assert struct.pack("<I", docked_marker) in c16_after
    assert PtxSession.from_bytes(patched).info.edit_scroll_y == 0

    # Verify missing 0x258A inside 0x258B parses as edit_scroll_y=None (never garbage!)
    no_8a_8b = build_zchunk(0x258B, docked_2553, version=1)
    no_8a_51 = build_zchunk(0x2551, b"\x00" * 25 + struct.pack("<I", 1) + no_8a_8b, version=3)
    no_8a_87 = build_zchunk(0x2587, no_8a_51, version=1)
    buf2 = bytearray(dec[:0x1F])
    struct.pack_into("<I", buf2, 0x1B, 0)
    for ch in iter_top_chunks(dec, strict=True):
        if ch.tag not in (0x2587, 0x0002):
            buf2.extend(ch.raw)
    buf2.extend(no_8a_87)
    raw_no_8a = encrypt_ptx(bytes(buf2), delta)
    assert PtxSession.from_bytes(raw_no_8a).info.edit_scroll_y is None
    out_no_8a, res_no_8a = patch_window_view(raw_no_8a, edit_scroll_y=123)
    assert "edit_scroll_y" not in res_no_8a
    dec_no_8a, _ = decrypt_ptx(out_no_8a)
    assert struct.pack("<I", docked_marker) in dec_no_8a


def test_window_view_missing_mix_window_keeps_2587_and_2016_consistent_and_upfront_validation(tmp_path: Path) -> None:
    base = _inject_chunk_2016(_make_base_session_bytes(), active_edit=True, scroll_y=0)
    dec, delta = decrypt_ptx(base)
    c87 = next(c for c in iter_top_chunks(dec, strict=True) if c.tag == 0x2587)
    c51 = parse_chunk_tree(c87.raw, start=9)[0]
    first_off = c51.children[0].offset
    edit_only = next(ch for ch in c51.children if ch.tag == 0x258B)
    # Build 0x2587 with ONLY Edit window (no 0x2552 Mix window)
    new_51_body = bytearray(c87.raw[c51.offset + 9 : first_off - 4])
    new_51_body.extend(struct.pack("<I", 1))
    new_51_body.extend(edit_only.raw)
    new_51 = build_zchunk(0x2551, bytes(new_51_body), version=c51.version)
    new_87 = build_zchunk(0x2587, new_51, version=c87.version)
    stripped = bytearray(dec[:0x1F])
    struct.pack_into("<I", stripped, 0x1B, 0)
    for ch in iter_top_chunks(dec, strict=True):
        if ch.tag == 0x0002:
            continue
        stripped.extend(new_87 if ch.tag == 0x2587 else ch.raw)
    raw = encrypt_ptx(bytes(stripped), delta)

    patched, res = patch_window_view(raw, active_window="Mix", edit_scroll_y=500)
    assert "active_window" not in res and res.get("edit_scroll_y") == 500
    pdec, _ = decrypt_ptx(patched)
    c16_after = next(c for c in iter_top_chunks(pdec, strict=True) if c.tag == 0x2016).raw
    assert c16_after[135] == 1  # Stays consistent with 0x2587 (Edit)
    assert PtxSession.from_bytes(patched).info.active_window == "Edit"

    # Upfront validate_write_request rejects invalid active_window / edit_scroll_y
    from sessionpreplib.ptx.writer_specs import validate_write_request

    sess = PtxSession.from_bytes(base)
    with pytest.raises(PtxValidationError, match="active_window"):
        validate_write_request(sess, OfflinePtxWriteRequest(active_window="Invalid"))  # type: ignore[arg-type]
    with pytest.raises(PtxValidationError, match="edit_scroll_y"):
        validate_write_request(sess, OfflinePtxWriteRequest(edit_scroll_y=-5))
