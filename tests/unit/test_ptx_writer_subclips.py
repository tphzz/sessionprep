"""Unit tests for multi-subclip, batch micro-fade, and 0-clip support in the offline .ptx writer."""

from __future__ import annotations

from pathlib import Path

import pytest

from sessionpreplib.ptx import (
    AudioFileWriteSpec,
    OfflineAudioTrackRequest,
    OfflineClipSpec,
    OfflineFadeRequest,
    OfflinePtxWriteRequest,
    PtxSession,
    PtxValidationError,
    build_offline_ptx_bytes,
    decrypt_ptx,
    validate_index_0002,
)
from tests.unit.test_ptx_writer import _build_clean_template_ptxt


def _audio_spec(filename: str, channels: int = 1, length_samples: int = 480000) -> AudioFileWriteSpec:
    return AudioFileWriteSpec(
        filename=filename,
        sample_rate=48000,
        channels=channels,
        bit_depth=24,
        length_samples=length_samples,
        file_id8=b"\x11\x22\x33\x44\x55\x66\x77\x88",
        smpte_umid32=bytes(range(32)),
        filetime_u64=133800000000000000,
    )


def _build_subclip_request(tpl: bytes) -> OfflinePtxWriteRequest:
    kik_uuid = PtxSession.from_bytes(tpl).track_by_name("KIK").uuid_braced
    vox_uuid = PtxSession.from_bytes(tpl).track_by_name("VOX").uuid_braced
    return OfflinePtxWriteRequest(
        session_dir=Path("."),
        sample_rate=48000,
        bit_depth=24,
        audio_files=(
            _audio_spec("Snare_Top.wav", channels=1, length_samples=480000),
            _audio_spec("Vox_Dbl.wav", channels=2, length_samples=480000),
        ),
        tracks=(
            OfflineAudioTrackRequest(
                track_name="Snare_Top", channels=1,
                parent_folder_uuid_hex=kik_uuid, output_bus_name="KIK",
                parent_clip_base_name="Snare_Top",
                clips=(
                    OfflineClipSpec(0, "Snare_Top-01", 24000, timeline_start_sample=48000, source_start_sample=48000),
                    OfflineClipSpec(0, "Snare_Top-02", 36000, timeline_start_sample=192000, source_start_sample=192000),
                    OfflineClipSpec(0, "Snare_Top-03", 12000, timeline_start_sample=360000, source_start_sample=360000),
                ),
            ),
            OfflineAudioTrackRequest(
                track_name="Vox_Dbl", channels=2,
                parent_folder_uuid_hex=vox_uuid, output_bus_name="VOX",
                parent_clip_base_name="Vox_Dbl",
                clips=(
                    OfflineClipSpec(1, "Vox_Dbl-01", 48000, timeline_start_sample=96000, source_start_sample=96000),
                    OfflineClipSpec(1, "Vox_Dbl-02", 48000, timeline_start_sample=288000, source_start_sample=288000),
                ),
            ),
        ),
        clip_gains_db={"Snare_Top": 4.0, "Vox_Dbl": -3.5},
        fades=(
            OfflineFadeRequest("Snare_Top", "in", 48000, 144),
            OfflineFadeRequest("Snare_Top", "out", 48000 + 24000 - 144, 144),
            OfflineFadeRequest("Vox_Dbl", "in", 96000, 144),
            OfflineFadeRequest("Vox_Dbl", "out", 96000 + 48000 - 144, 144),
        ),
    )


def test_offline_ptx_writer_emits_mono_and_stereo_subclips_with_parent_clip_gain_and_fades():
    tpl = _build_clean_template_ptxt()
    out_bytes, res = build_offline_ptx_bytes(tpl, _build_subclip_request(tpl))
    ptx = PtxSession.from_bytes(out_bytes)
    dec, _ = decrypt_ptx(out_bytes)
    assert validate_index_0002(dec)

    assert len(ptx.clips) == 10
    clip_names = [c.name for c in ptx.clips]
    assert {"Snare_Top", "Snare_Top-01", "Snare_Top-02", "Snare_Top-03"} <= set(clip_names)
    assert {"Vox_Dbl.L", "Vox_Dbl.R", "Vox_Dbl-01.L", "Vox_Dbl-02.R"} <= set(clip_names)

    snare = ptx.track_by_name("Snare_Top")
    assert snare is not None and len(snare.clips) == 3
    assert [
        (pl.start_sample, ptx.clips[pl.clip_index].start_sample, pl.length_samples)
        for pl in snare.clips
    ] == [(48000, 48000, 24000), (192000, 192000, 36000), (360000, 360000, 12000)]
    for pl in snare.clips:
        assert ptx.clips[pl.clip_index].gain_db == pytest.approx(4.0, abs=0.05)

    vox = ptx.track_by_name("Vox_Dbl")
    assert vox is not None and len(vox.clips) == 4
    for pl in vox.clips:
        assert ptx.clips[pl.clip_index].gain_db == pytest.approx(-3.5, abs=0.05)

    assert len(ptx.fades) == 4
    assert res.patch_summary["clip_gains"]["Snare_Top"]["clip_count"] == 3
    assert res.patch_summary["clip_gains"]["Vox_Dbl"]["clip_count"] == 4


def test_offline_ptx_writer_allows_zero_clip_track_with_clip_gain_guard():
    tpl = _build_clean_template_ptxt()
    kik_folder_uuid = PtxSession.from_bytes(tpl).track_by_name("KIK").uuid_braced

    req = OfflinePtxWriteRequest(
        session_dir=Path("."),
        sample_rate=48000,
        bit_depth=24,
        audio_files=(_audio_spec("Empty_Track.wav", channels=1, length_samples=48000),),
        tracks=(
            OfflineAudioTrackRequest(
                track_name="Empty_Track",
                channels=1,
                parent_folder_uuid_hex=kik_folder_uuid,
                output_bus_name="KIK",
            ),
        ),
        clip_gains_db={"Empty_Track": 6.0},
    )

    out_bytes, res = build_offline_ptx_bytes(tpl, req)
    ptx = PtxSession.from_bytes(out_bytes)
    trk = ptx.track_by_name("Empty_Track")
    assert trk is not None and len(trk.clips) == 0
    assert res.patch_summary["clip_gains"]["Empty_Track"]["clip_count"] == 0


def test_offline_ptx_writer_rejects_overlapping_or_out_of_order_subclips():
    tpl = _build_clean_template_ptxt()
    kik_folder_uuid = PtxSession.from_bytes(tpl).track_by_name("KIK").uuid_braced

    req = OfflinePtxWriteRequest(
        session_dir=Path("."),
        sample_rate=48000,
        bit_depth=24,
        audio_files=(_audio_spec("Overlap.wav", channels=1, length_samples=480000),),
        tracks=(
            OfflineAudioTrackRequest(
                track_name="Overlap",
                channels=1,
                parent_folder_uuid_hex=kik_folder_uuid,
                clips=(
                    OfflineClipSpec(0, "Overlap-01", 50000, timeline_start_sample=10000, source_start_sample=10000),
                    OfflineClipSpec(0, "Overlap-02", 20000, timeline_start_sample=40000, source_start_sample=40000),
                ),
            ),
        ),
    )

    with pytest.raises(PtxValidationError, match="sorted and non-overlapping"):
        build_offline_ptx_bytes(tpl, req)


def test_offline_ptx_and_patcher_deselect_all_tracks():
    import struct
    from sessionpreplib.ptx import (
        OfflineNonAudioTrackRequest,
        PtxPatchBuilder,
        patch_deselect_all_tracks,
    )
    from sessionpreplib.ptx._document import iter_mixer_strips
    from sessionpreplib.ptx.codec import decrypt_ptx, encrypt_ptx, find_subchunk_spans, iter_top_chunks

    tpl = _build_clean_template_ptxt()
    kik_folder_uuid = PtxSession.from_bytes(tpl).track_by_name("KIK").uuid_braced
    seed_req = OfflinePtxWriteRequest(
        session_dir=Path("."),
        sample_rate=48000,
        bit_depth=24,
        audio_files=(
            _audio_spec("MonoStem.wav", channels=1, length_samples=48000),
            _audio_spec("StereoStem.wav", channels=2, length_samples=48000),
        ),
        tracks=(
            OfflineAudioTrackRequest(
                track_name="MonoStem", channels=1, parent_folder_uuid_hex=kik_folder_uuid,
                audio_file_index=0, length_samples=48000, clip_base_name="MonoStem",
            ),
            OfflineAudioTrackRequest(
                track_name="StereoStem", channels=2, parent_folder_uuid_hex=kik_folder_uuid,
                audio_file_index=1, length_samples=48000, clip_base_name="StereoStem",
            ),
        ),
        extra_tracks=(
            OfflineNonAudioTrackRequest(track_name="NewAux", track_type="Aux", channels=2),
            OfflineNonAudioTrackRequest(track_name="NewRF", track_type="RoutingFolder", channels=2),
            OfflineNonAudioTrackRequest(track_name="NewBF", track_type="BasicFolder"),
            OfflineNonAudioTrackRequest(track_name="NewVca", track_type="Vca"),
            OfflineNonAudioTrackRequest(track_name="NewMst", track_type="Master", channels=2),
        ),
    )
    seed_bytes, _ = build_offline_ptx_bytes(tpl, seed_req)
    assert all(not t.is_selected for t in PtxSession.from_bytes(seed_bytes).tracks)

    # Mark every strip that has a 0x2015 view block as selected (b15[fend]=1, b15[-4]=1).
    dec, meta = decrypt_ptx(seed_bytes)
    buf = bytearray(dec)
    c2624 = next(c for c in iter_top_chunks(dec) if c.tag == 0x2624)
    marked = 0
    for st in iter_mixer_strips(buf, c2624.offset):
        blk = bytes(buf[st.offset : st.end])
        spans = find_subchunk_spans(blk, 0x2015)
        if not spans:
            continue
        p15, b15 = spans[-1]
        fend = 16 + struct.unpack_from("<I", b15, 12)[0]
        buf[st.offset + p15 + fend] = 1
        buf[st.offset + p15 + len(b15) - 4] = 1
        marked += 1
    assert marked == 7
    selected_tpl = encrypt_ptx(bytes(buf), meta)
    assert sum(1 for t in PtxSession.from_bytes(selected_tpl).tracks if t.is_selected) == 7

    desel_bytes, count = patch_deselect_all_tracks(selected_tpl)
    assert count == 7
    assert all(not t.is_selected for t in PtxSession.from_bytes(desel_bytes).tracks)

    built_bytes, summary = PtxPatchBuilder.from_bytes(selected_tpl).deselect_all_tracks().build()
    assert summary["deselected_tracks"] == 7
    assert all(not t.is_selected for t in PtxSession.from_bytes(built_bytes).tracks)

    # Inheriting a template with selected tracks still yields 100% deselected output from build_offline_ptx_bytes.
    rebuilt_bytes, _ = build_offline_ptx_bytes(
        selected_tpl,
        OfflinePtxWriteRequest(
            session_dir=Path("."), sample_rate=48000, bit_depth=24,
            audio_files=(_audio_spec("Extra.wav", channels=2, length_samples=48000),),
            tracks=(
                OfflineAudioTrackRequest(
                    track_name="Extra", channels=2, parent_folder_uuid_hex=kik_folder_uuid,
                    audio_file_index=0, length_samples=48000, clip_base_name="Extra",
                ),
            ),
        ),
    )
    assert all(not t.is_selected for t in PtxSession.from_bytes(rebuilt_bytes).tracks)


def test_safe_2015_primary_offset_guards_short_old_and_nonzero_u32():
    import struct
    from sessionpreplib.ptx.patch_tracks import _safe_2015_primary_offset
    from sessionpreplib.ptx.writer_primitives import build_zchunk

    sub_2038 = build_zchunk(0x2038, build_zchunk(0x2037, b"", version=1) + b"\x00", version=1)
    fend = 9 + len(sub_2038)

    # Short 0x2015 where len - 4 would collide with fend+1 (visibility byte): must return None.
    short_b15 = build_zchunk(0x2015, sub_2038 + b"\x01\x01\x00\x00\x00", version=21)
    assert _safe_2015_primary_offset(short_b15, fend) is None

    # Older 0x2015 version (< 21): must not touch trailing u32.
    old_b15 = build_zchunk(0x2015, sub_2038 + b"\x00\x01" + (b"\x00" * 16) + struct.pack("<I", 1), version=18)
    assert _safe_2015_primary_offset(old_b15, fend) is None

    # Unrelated u32 with LSB==1 (0x00010001): must not be treated as primary-selected flag.
    non1_b15 = build_zchunk(0x2015, sub_2038 + b"\x00\x01" + (b"\x00" * 16) + struct.pack("<I", 0x00010001), version=21)
    assert _safe_2015_primary_offset(non1_b15, fend) is None

    # Valid v21 0x2015 with trailing u32 == 1 past fend+8 and past inner subchunks: returns len-4.
    ok_b15 = build_zchunk(0x2015, sub_2038 + b"\x00\x01" + (b"\x00" * 16) + struct.pack("<I", 1), version=21)
    assert _safe_2015_primary_offset(ok_b15, fend) == len(ok_b15) - 4
