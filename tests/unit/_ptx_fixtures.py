"""Shared synthetic PTX binary fixture builders for SessionPrep Pro Tools integration tests."""


from __future__ import annotations


import json
from pathlib import Path
import struct
import zlib


import numpy as np
import soundfile as sf


from ptxlib import decrypt_ptx, encrypt_ptx, validate_index_0002
from ptxlib.codec import find_subchunks, find_zchunk_offset, iter_top_chunks, parse_chunk_tree
from ptxlib.lowlevel import (
    PtxIndex0002,
    PtxIndexEntry,
    PtxIndexOccurrence,
    PtxIndexPathStep,
    apply_rebuilt_index_0002,
    build_zchunk,
    encode_lp_str,
    parse_index_0002,
    serialize_folder_tree_210c,
    serialize_index_0002,
)
from ptxlib.models import PTX_MAGIC, UUID_PREFIX
from ptxlib.plugin_trim import avid_trim_db_to_step
from ptxlib.writer_blueprints import (
    build_audio_ui_entry_2589,
    build_track_uuid_entry_210b,
)
from ptxlib.writer_chunks import serialize_directory_tree_103a
from ptxlib.writer_index import apply_inserted_top_chunk_index_0002


# --- Core synthetic builders ---


def _zchunk(tag: int, body: bytes, version: int = 1, *, ver: int | None = None) -> bytes:
    v = ver if ver is not None else version
    return struct.pack("<BHIH", 0x5A, v, len(body) + 2, tag) + body


def _lp(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _uuid(seed: int) -> bytes:
    return UUID_PREFIX + struct.pack(">II", 0x1000_0000 + seed, 0x2000_0000 + seed)


def _sp_entry(name: str, kind: int, is_stereo: bool, uid: bytes, tag: int = 0x2602) -> bytes:
    chs = [1, 2] if is_stereo else [1]
    body = (
        bytes([kind, 1 if is_stereo else 0])
        + _lp(name)
        + struct.pack(f"<I{len(chs)}H", len(chs), *chs)
        + struct.pack("<HBB", 0xFFFF, 1, 0)
        + uid
        + (b"\x00" * 16 if tag == 0x2602 else b"")
    )
    return _zchunk(tag, body, version=2)


def _track_251a(name: str, type_code: int, uid: bytes, *, is_folder: bool = False, is_stereo: bool = True) -> bytes:
    tail = bytearray(15)
    tail[-11] = 1 if is_folder else 0
    tail[-7] = 1  # visible
    tail[-6] = 1  # active
    struct.pack_into("<H", tail, len(tail) - 2, 0xFFFE)
    body = bytes([type_code, 0]) + _lp(name) + bytes([1 if is_stereo else 0]) + uid + bytes(tail)
    return _zchunk(0x251A, body, version=9)


def _chunk_260a(value: int) -> bytes:
    # 39-byte real single-point 0x260A: 9-byte Z-header + 28-byte 0x46 curve + 2-byte tail
    body = struct.pack("<HHIHII", 0x4601, 1, 20, 0, 1, 2) + struct.pack("<Qhh", 0, value, 0)
    return _zchunk(0x260A, body, version=1)


def _chunk_1029(vol_tenths: int, *, post_fader: bool = True) -> bytes:
    body = bytearray(100)
    body[0] = 1 if post_fader else 0
    struct.pack_into("<i", body, 1, vol_tenths)
    struct.pack_into("<i", body, 87, vol_tenths)
    return _zchunk(0x1029, bytes(body), version=1)


def _mixer_track_261e(uid: bytes, input_uid: bytes | None, output_uid: bytes, vol_db: float = 0.0) -> bytes:
    val = int(round(vol_db * 10.0))
    d0 = _zchunk(
        0x260D,
        _zchunk(0x260E, b"\x00\x00\x00\x01" + output_uid)
        + _chunk_1029(val)
        + _chunk_260a(val)
        + _chunk_260a(0),
    )
    pre_input = (input_uid if input_uid else b"") + _zchunk(0x4856, b"\x00" * 8)
    body = uid + pre_input + d0 + (b"\x00" * 40)
    return _zchunk(0x261E, body, version=1)


def _mixer_vca_261f(
    uid: bytes, vol_db: float = 0.0, group_name: str = "", group_id: int = 0, *, active_flag: int | None = None
) -> bytes:
    val = int(round(vol_db * 10.0))
    flag = (1 if group_name else 0) if active_flag is None else active_flag
    s2610 = _zchunk(0x2610, _chunk_260a(val) + _chunk_260a(0))
    body = uid + bytes([flag]) + struct.pack("<I", group_id) + s2610 + _lp(group_name) + b"\x00"
    return _zchunk(0x261F, body, version=1)


def _mixer_audio_261c(
    uid: bytes,
    hw_input_name: str | None,
    hw_input_uid: bytes | None,
    output_uid: bytes,
    vol_db: float = 0.0,
) -> bytes:
    val = int(round(vol_db * 10.0))
    d0 = _zchunk(
        0x260D,
        _zchunk(0x260E, b"\x00\x00\x00\x01" + output_uid)
        + _chunk_1029(val)
        + _chunk_260a(val)
        + _chunk_260a(0),
    )
    s485a = _zchunk(0x485A, b"\x00\x00\x00\x00\x01", version=2)
    in_slot = (_lp(hw_input_name) + hw_input_uid) if (hw_input_name and hw_input_uid) else (b"\x00" * 20)
    pre_input = (
        s485a
        + b"\x01\x01\x0a\x00"
        + (b"\x00" * 40)
        + b"\x00\x00\x00\x00\x08\x00\x00\x00\x00"
        + in_slot
        + (b"\x00" * 7)
        + b"\xff\xff\xff\xff\x00\xff\x7f\x0a\x00"
        + _zchunk(0x4856, b"\x00" * 8)
    )
    inner_261b = _zchunk(0x261B, uid + pre_input + d0, version=15)
    body = inner_261b + _zchunk(0x2038, b"\x00" * 16, version=1) + (b"\x00" * 24)
    return _zchunk(0x261C, body, version=6)


def _io_1021(name: str, kind: int, is_stereo: bool, uid: bytes) -> bytes:
    ch_cnt = 2 if is_stereo else 1
    body = bytes([kind, 1 if is_stereo else 0]) + _lp(name) + struct.pack("<I", ch_cnt) + (b"\x00\x00" * ch_cnt) + struct.pack("<HB", 0xFFFF, 1) + uid
    return _zchunk(0x1021, body, version=1)


def _clip_2629(name: str, file_idx: int, ch_idx: int, gain_lin: float, clip_uid: bytes) -> bytes:
    b28_body = _lp(name) + b"\x00\x00\x00\x00\x00" + struct.pack("<i", -1) + b"\x00\x00" + clip_uid
    b28 = _zchunk(0x2628, b28_body, version=5)
    body = b28 + struct.pack("<IHf", file_idx, ch_idx, gain_lin)
    return _zchunk(0x2629, body, version=1)


def _build_synthetic_ptx(*, xor_delta: int = 0x50) -> bytes:
    """Build a valid minimal encrypted ``.ptx`` with folder, audio tracks, VCA, clips, and ``0x0002`` index."""
    bus_out_uid, bus_kik_uid, hw_in_uid = _uuid(1), _uuid(2), _uuid(3)
    rf_uid, kick_uid, snare_uid, vca_uid = _uuid(10), _uuid(11), _uuid(12), _uuid(13)

    c0003 = _zchunk(0x0003, b"Pro Tools Studio\x00\x002026.11.1\x00\x00Release\x00\x00Session\x00\x00Windows\x00")
    c1028 = _zchunk(0x1028, bytes([3, 24]) + struct.pack("<I", 48000))
    c1022 = _zchunk(0x1022, struct.pack("<I", 1) + _io_1021("AIO Analog 1-2", 0, True, hw_in_uid), version=1)
    c2603 = _zchunk(
        0x2603,
        struct.pack("<I", 2)
        + _sp_entry("Main Out", 1, True, bus_out_uid)
        + _sp_entry("KIK", 2, True, bus_kik_uid),
        version=2,
    )
    c2519 = _zchunk(
        0x2519,
        _track_251a("KIK", 2, rf_uid, is_folder=True)
        + _track_251a("Kick", 0, kick_uid, is_stereo=False)
        + _track_251a("Snare", 0, snare_uid, is_stereo=True)
        + _track_251a("KIK-VCA", 9, vca_uid, is_stereo=False),
        version=9,
    )
    c210c = _zchunk(
        0x210C,
        struct.pack("<I", 1) + b"\x00" + rf_uid + struct.pack("<I", 2) + b"\x00" + kick_uid + b"\x00" + vca_uid,
    )
    c2624 = _zchunk(
        0x2624,
        struct.pack("<I", 4)
        + _mixer_track_261e(rf_uid, bus_kik_uid, bus_out_uid, 0.0)
        + _mixer_audio_261c(kick_uid, "AIO Analog 1-2", hw_in_uid, bus_out_uid, 0.0)
        + _mixer_audio_261c(snare_uid, "AIO Analog 1-2", hw_in_uid, bus_out_uid, 0.0)
        + _mixer_vca_261f(vca_uid, 0.0),
    )
    c202b = _zchunk(0x202B, struct.pack("<II", 0, 0) + b"\x00\x00", version=4)
    c2637 = _zchunk(0x2637, struct.pack("<I", 0), version=1)
    c262a = _zchunk(
        0x262A,
        _clip_2629("Kick_01", 0, 0, 1.0, _uuid(100))
        + _clip_2629("Snare_01.L", 1, 0, 1.0, _uuid(101))
        + _clip_2629("Snare_01.R", 1, 1, 1.0, _uuid(102)),
    )
    lane0 = _zchunk(0x1052, _lp("Kick") + _zchunk(0x104F, b"\x00\x00" + struct.pack("<I", 0) + b"\x00" + struct.pack("<Q", 0) + b"\x00" + struct.pack("<H", 0)))
    lane1 = _zchunk(0x1052, _lp("Snare.L") + _zchunk(0x104F, b"\x00\x00" + struct.pack("<I", 1) + b"\x00" + struct.pack("<Q", 0) + b"\x00" + struct.pack("<H", 0)))
    lane2 = _zchunk(0x1052, _lp("Snare.R") + _zchunk(0x104F, b"\x00\x00" + struct.pack("<I", 2) + b"\x00" + struct.pack("<Q", 0) + b"\x00" + struct.pack("<H", 0)))
    c1054 = _zchunk(0x1054, lane0 + lane1 + lane2)
    pl_kick = _zchunk(0x1014, _lp("Kick") + b"\x00" + struct.pack("<IH", 1, 0) + _uuid(200))
    pl_snare = _zchunk(0x1014, _lp("Snare") + b"\x00" + struct.pack("<IHH", 2, 1, 2) + _uuid(201))
    c1015 = _zchunk(0x1015, pl_kick + pl_snare)

    # Pad a chunk so the file spans >= 3 4KB blocks (testing rolling XOR key recovery)
    pad = _zchunk(0x7FFE, b"\x00" * 9000)
    top_chunks = [c0003, c1028, c1022, c2603, c2519, c210c, c2624, c202b, c2637, c262a, c1054, c1015, pad]

    # Assemble header + chunks + valid 0x0002 offset directory pointing at c202b & pad
    out = bytearray(PTX_MAGIC + b"\x00\x05\x90")
    out.extend(struct.pack("<BHII", 0x5A, 1, 4, 0))  # 11-byte root chunk ending at 0x1F
    assert len(out) == 0x1F
    offsets: list[int] = []
    for chunk in top_chunks:
        offsets.append(len(out))
        out.extend(chunk)
    idx_off = len(out)
    struct.pack_into("<I", out, 0x1B, idx_off)
    # Build valid 0x0002 referencing c2624, internal 0x261C/0x4856/0x260D subchunks inside c2624, c202b, and pad
    c2624_off = offsets[6]
    c2624_raw = top_chunks[6]
    sub_offs: list[int] = [c2624_off]
    for sub in find_subchunks(c2624_raw, 0x261C):
        rel = c2624_raw.find(sub)
        sub_offs.append(c2624_off + rel)
        s4856 = find_subchunks(sub, 0x4856)
        if s4856:
            sub_offs.append(c2624_off + rel + sub.find(s4856[0]))
    sub_offs.extend([offsets[7], offsets[-1]])
    idx_body = (
        struct.pack("<II", 1, 0)  # entry_count=1, depth=0
        + struct.pack("<I", 1)  # occ_cnt=1
        + struct.pack("<BHH", 0, 4 * len(sub_offs), len(sub_offs))
        + struct.pack(f"<{len(sub_offs)}I", *sub_offs)
        + b"\x00" * 6
    )
    out.extend(_zchunk(0x0002, idx_body, version=2))
    return encrypt_ptx(bytes(out), xor_delta, k0=0)


# --- Slot A Trim synthetic builders ---


def _lp_str(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<I", len(raw)) + raw


def _aax_subchunk(mfr: bytes, prod: bytes, typ: bytes, c4cc: bytes, flags: int, name: bytes, payload: bytes) -> bytes:
    header = struct.pack(">I", flags) + mfr + prod + typ + c4cc + name.ljust(32, b"\x00")[:32]
    total = 4 + len(header) + len(payload)
    return struct.pack(">I", total) + header + payload


def _build_1038_trackcontrol(
    typ: bytes = b"RTST",
    gain_db: float = 0.0,
    *,
    extra_param: bool = False,
    current_ab: int = 0,
    multi_preset: bool = False,
) -> bytes:
    norm = struct.unpack("<f", struct.pack("<f", (gain_db + 200.0) / 218.0))[0]
    elck_payload = b"\x01\x01\x01\x01" + b"d_2dl \x00\x00" + struct.pack(">d", norm)
    elck = _aax_subchunk(b"DMGA", b"TrCt", typ, b"elck", 0xFFFFFFFF, b"Complete Controls State", elck_payload)
    params: str | dict[str, float]
    if abs(gain_db) < 1e-6 and not extra_param:
        params = "default"
    else:
        params = {"kOpGain": round(norm, 10)}
        if extra_param:
            params["kWidth"] = 0.75
    ab_slots: list[dict[str, object]] = [{"parameters": "default"}, {"parameters": "default"}]
    ab_slots[current_ab] = {"parameters": params}
    presets = [{"parameters": params, "name": "-"}]
    if multi_preset:
        presets.append({"parameters": {"kOpGain": 0.5}, "name": "SavedPreset"})
    js = {"presets": presets, "ab": ab_slots, "settings": {"currentAB": current_ab}, "v102": True}
    dgct_payload = b"ZIP " + zlib.compress((json.dumps(js, indent="\t") + " ").encode("utf-8"))
    dgct = _aax_subchunk(b"DMGA", b"TrCt", typ, b"DGCT", 0, b"Plugin Chunk", dgct_payload)
    inner = elck + dgct
    return _zchunk(0x1038, struct.pack("<II", 1, len(inner)) + inner + b"\x00\x00\x00\x00", ver=2)


def _build_1038_trim(gain_db: float = 0.0, *, flag3: int = -0x80000000) -> bytes:
    step = avid_trim_db_to_step(gain_db)
    raw_i32 = 0x7FFFFFFE if step >= 1023 else (((step << 22) | (step << 12) | (step << 2)) - 0x80000000)
    payload = struct.pack(">iiii", raw_i32, -0x80000000, -0x80000000, flag3)
    all_ch = _aax_subchunk(b"Digi", b"Trim", b"TR11", b"All ", 2, b"", payload)
    return _zchunk(0x1038, struct.pack("<II", 1, len(all_ch)) + all_ch + b"\x00\x00\x00\x00", ver=2)


def _build_1038_protility(typ: bytes = b"jccc", gain_db: float = 0.0, *, active_slot: str = "A") -> bytes:
    norm = struct.unpack("<f", struct.pack("<f", (gain_db + 60.0) / 84.0))[0]
    elck_payload = b"\x01\x01\x01\x01" + b"d_GAIN\x00\x00" + struct.pack(">d", norm)
    elck = _aax_subchunk(b"PrAu", b"PrTy", typ, b"elck", 0xFFFFFFFF, b"Complete Controls State", elck_payload)
    a_val = f"{gain_db:.1f}" if active_slot == "A" else "-2.0"
    b_val = f"{gain_db:.1f}" if active_slot == "B" else "0.0"
    xml = (
        f'<?xml version="1.0" encoding="UTF-8"?> <Protility activeSlot="{active_slot}" version="1">'
        f'<slotA USER_PRESET="0" PRESET_MODIFIED="0" version="1">'
        f'<Protility><PARAM id="GAIN" value="{a_val}"/><PARAM id="WIDTH" value="100.0"/></Protility></slotA>'
        f'<slotB USER_PRESET="1" PRESET_MODIFIED="0" version="1">'
        f'<Protility><PARAM id="GAIN" value="{b_val}"/><PARAM id="WIDTH" value="100.0"/></Protility></slotB>'
        f'</Protility>\x00'
    ).encode()
    juce = _aax_subchunk(b"PrAu", b"PrTy", typ, b"juce", 0, b"", b"VC2!" + struct.pack("<I", len(xml)) + xml)
    inner = elck + juce
    return _zchunk(0x1038, struct.pack("<II", 1, len(inner)) + inner + b"\x00\x00\x00\x00", ver=2)


def _build_1038_non_trim() -> bytes:
    dummy = _aax_subchunk(b"FabF", b"FQ4p", b"FQ4S", b"FFPs", 0, b"State", b"FFBS\x00\x00\x00\x00")
    return _zchunk(0x1038, struct.pack("<II", 1, len(dummy)) + dummy + b"\x00\x00\x00\x00", ver=2)


def _slot_2616(plug_idx: int, c1038: bytes, *, is_active: bool = True, is_bypassed: bool = False) -> bytes:
    c2626 = _zchunk(0x2626, b"\x00\x00\x00\x00")
    c260e = _zchunk(0x260E, b"\x00" * 16)
    act_byte = b"\x01" if is_active else b"\x00"
    c2613 = _zchunk(0x2613, c1038 + act_byte + b"\x00\xff\xff" + c260e + act_byte + b"\x00\x00", ver=10)
    byp_byte = b"\x01" if is_bypassed else b"\x00"
    c2615 = _zchunk(0x2615, c2626 + struct.pack("<H", plug_idx) + c2613)
    return _zchunk(0x2616, c2615 + byp_byte + b"\x00\x00")


def _slot_2625_empty() -> bytes:
    return _zchunk(0x2625, _zchunk(0x2626, b""))


def _wrap_slots(slots: list[bytes]) -> bytes:
    return _zchunk(0x261B, _zchunk(0x2627, struct.pack("<H", len(slots)) + b"".join(slots)), ver=15)


def _plugin_entry_1017(name: str, mfr: str, prod: str, typ: str, bundle: str) -> bytes:
    body = b"\x00" + _lp_str(name) + f"{mfr[::-1]}{prod[::-1]}{typ[::-1]}".encode("latin1") + b"\x00" * 4 + _lp_str(bundle)
    return _zchunk(0x1017, body)


def _build_plugin_trim_ptx(
    *, k0: int = 0, slot_overrides: dict[int, bytes] | None = None, decoy_in_blk0: bytes = b"", k1_mono: bool = False,
) -> bytes:
    from tests.unit.test_ptx_signal_flow import _build_console_ptx

    dec, xd = decrypt_ptx(_build_console_ptx(k1_mono=k1_mono))
    plugins = [
        _plugin_entry_1017("TrackControl", "DMGA", "TrCt", "RTST", "com.dmgaudio.TrackControl.aax"),
        _plugin_entry_1017("TrackControl", "DMGA", "TrCt", "RTMN", "com.dmgaudio.TrackControl.aax"),
        _plugin_entry_1017("Trim", "Digi", "Trim", "TR11", "com.avid.aax.trim"),
        _plugin_entry_1017("Protility", "PrAu", "PrTy", "jccc", "com.Process.Audio.Protility"),
        _plugin_entry_1017("Protility", "PrAu", "PrTy", "jcbb", "com.Process.Audio.Protility"),
        _plugin_entry_1017("FabFilter Pro-Q 4", "FabF", "FQ4p", "FQ4S", "com.fabfilter.Pro-Q.4"),
    ]
    c1018 = _zchunk(0x1018, struct.pack("<I", len(plugins)) + b"".join(plugins))
    chunks = list(iter_top_chunks(dec))
    c2624 = next(c for c in chunks if c.tag == 0x2624)
    c_body = c2624.raw
    tcount = struct.unpack_from("<I", c_body, 9)[0]
    default_wrappers = {
        0: _wrap_slots([_slot_2616(0, _build_1038_trackcontrol(b"RTST", 0.0, extra_param=True), is_active=False)]),
        2: _wrap_slots([_slot_2616(0, _build_1038_trackcontrol(b"RTST", -6.0), is_active=True, is_bypassed=True)]),
        3: _wrap_slots([_slot_2616(2, _build_1038_trim(-6.0), is_active=True)]),
        4: _wrap_slots([_slot_2616(3, _build_1038_protility(b"jccc", 0.0), is_active=True)]),
        5: _wrap_slots([_slot_2616(5, _build_1038_non_trim(), is_active=True)]),
    }
    wrappers = slot_overrides if slot_overrides is not None else default_wrappers
    pos, new_blocks = 13, []
    for ti in range(tcount):
        csz = struct.unpack_from("<I", c_body, pos + 3)[0]
        blk_ba = bytearray(c_body[pos : pos + 7 + csz])
        pos += 7 + csz
        extra = (decoy_in_blk0 if ti == 0 else b"") + wrappers.get(ti, b"")
        if extra:
            blk_ba.extend(extra)
            struct.pack_into("<I", blk_ba, 3, struct.unpack_from("<I", blk_ba, 3)[0] + len(extra))
        new_blocks.append(bytes(blk_ba))
    new_c2624 = _zchunk(0x2624, struct.pack("<I", tcount) + b"".join(new_blocks))
    out = bytearray(dec[:0x1F])
    offsets: list[int] = []
    for ch in chunks:
        if ch.tag == 0x0002:
            continue
        for raw_ch in ([c1018, new_c2624] if ch.tag == 0x2624 else [ch.raw]):
            offsets.append(len(out))
            out.extend(raw_ch)
    idx_body = struct.pack("<III", 1, 0, 1) + struct.pack("<BHH", 0, 4, 1) + struct.pack("<I", offsets[-1]) + b"\x00" * 6
    idx_off = len(out)
    out.extend(_zchunk(0x0002, idx_body, ver=2))
    struct.pack_into("<I", out, 0x1B, idx_off)
    validate_index_0002(bytes(out))
    return encrypt_ptx(bytes(out), xd, k0=k0)


# --- Writer template & WAV helpers ---


def _write_wav(path: Path, sr: int, channels: int, frames: int = 4800) -> Path:
    t = np.arange(frames, dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    data = sig if channels == 1 else np.column_stack([sig, 0.5 * sig])
    sf.write(path, data, sr, format="WAV", subtype="PCM_24")
    return path


def _build_251a_template_track(
    name: str, type_code: int, uid: bytes, visible_ord: int, *, is_stereo: bool = True, is_folder: bool = False,
) -> bytes:
    st = 1 if is_stereo else 0
    c4420 = build_zchunk(0x4420, b"\x00\x00", version=1)
    body = (
        struct.pack("<H", type_code)
        + encode_lp_str(name)
        + bytes([st, 0])
        + uid
        + struct.pack("<H", visible_ord)
        + (b"\x00" * 4)
        + uid
        + bytes([st, 0])
        + c4420
        + bytes([1 if is_folder else 0, 0, st, 0, 1, 1, 0, 0, 0])
        + struct.pack("<H", 0xFFFE)
    )
    return build_zchunk(0x251A, body, version=10)


def _build_group_202a(
    name: str,
    members: list[int],
    id_num: int,
    *,
    vca_index: int = 0xFFFF,
    is_edit_active: bool = False,
    is_mix_active: bool = False,
) -> bytes:
    m_bytes = struct.pack(f"<{len(members)}H", *members) if members else b""
    tail = bytes.fromhex("feff1080010000000000") + struct.pack("<H", vca_index)
    body = (
        encode_lp_str(name)
        + struct.pack("<BiBB", 2, id_num, int(is_edit_active), int(is_mix_active))
        + struct.pack("<I", len(members))
        + m_bytes
        + tail
        + build_zchunk(0x258E, b"\x01\x01" + b"\x00" * 60, version=5)
    )
    return build_zchunk(0x202A, body, version=5)


def _build_clean_template_ptxt(
    *,
    include_0f3d: bool = True,
    include_2587: bool = True,
    include_empty_basic_folder: bool = False,
    cnt_a_values: tuple[int, ...] = (),
    with_preexisting_vca_group: bool = False,
) -> bytes:
    """Build a realistic self-contained clean .ptxt template with full 0x0002 entries."""
    bus_out, bus_kik, bus_vox = _uuid(1), _uuid(2), _uuid(3)
    kik_uid, kik_vca_uid, vox_uid, vox_vca_uid, empty_bf_uid = _uuid(10), _uuid(11), _uuid(12), _uuid(13), _uuid(14)
    tracks = [
        ("KIK", 2, kik_uid, True, True),
        ("KIK-VCA", 9, kik_vca_uid, False, False),
        ("VOX", 2, vox_uid, True, True),
        ("VOX-VCA", 9, vox_vca_uid, False, False),
    ]
    if include_empty_basic_folder:
        tracks.append(("EmptyBasic", 11, empty_bf_uid, False, True))

    c0003 = _zchunk(0x0003, b"Pro Tools Studio\x00\x002026.11.2\x00\x00Release\x00\x00Session\x00\x00Windows\x00")
    c1028 = _zchunk(0x1028, bytes([3, 24]) + struct.pack("<I", 48000) + b"\x00" * 16, version=10)
    c0f3d = _zchunk(0x0F3D, struct.pack("<I", 0), version=1)
    c1004 = _zchunk(0x1004, struct.pack("<I", 0) + serialize_directory_tree_103a([]) + b"\x00\x00\x00\x00" + serialize_directory_tree_103a([]), version=3)
    c2603 = _zchunk(
        0x2603,
        struct.pack("<I", 3) + _sp_entry("Main Out", 1, True, bus_out) + _sp_entry("KIK", 2, True, bus_kik) + _sp_entry("VOX", 3, True, bus_vox),
        version=2,
    )
    rows = [
        struct.pack("<H", tc) + encode_lp_str(nm) + bytes([1 if st else 0, 0]) + uid + struct.pack("<HB", idx, 0)
        for idx, (nm, tc, uid, st, _fl) in enumerate(tracks, start=1)
    ]
    p251a = [
        _build_251a_template_track(nm, tc, uid, idx, is_stereo=st, is_folder=fl)
        for idx, (nm, tc, uid, st, fl) in enumerate(tracks, start=1)
    ]
    cnt_le = struct.pack("<I", len(tracks))
    c251c = build_zchunk(0x251C, b"\x00" * 11, version=2)
    extra_a = struct.pack(f"<{len(cnt_a_values)}H", *cnt_a_values) if cnt_a_values else b""
    c2519_body = (
        struct.pack("<HIII", 1, 0, 0, len(cnt_a_values)) + extra_a + cnt_le + b"".join(rows)
        + b"".join(p251a) + cnt_le + b"".join(p251a)
        + b"\x00\x01\x18\x00" + b"\x00" * 8
        + build_zchunk(0x2716, b"\x00\x00\x00\x00", version=1)
        + build_zchunk(0x251B, struct.pack("<I", 1) + c251c, version=1)
    )
    c2519 = build_zchunk(0x2519, c2519_body, version=9)
    c2107 = build_zchunk(
        0x2107,
        b"\x00" * 8 + b"\x01" + cnt_le + b"".join(
            build_track_uuid_entry_210b(nm, uid, type_code=tc) for nm, tc, uid, _, _ in tracks
        ),
        version=5,
    )
    # Note: EmptyBasic is intentionally omitted from 0x210C (as Pro Tools does for empty folders).
    c210c = serialize_folder_tree_210c([(kik_uid, [kik_vca_uid]), (vox_uid, [vox_vca_uid])])
    c258a = build_zchunk(
        0x258A,
        build_zchunk(0x2581, b"\x00" * 8, version=3)
        + cnt_le
        + b"".join(
            build_audio_ui_entry_2589(track_index=i, track_type=("Audio" if tc == 0 else "Aux"))
            for i, (_nm, tc, _uid, _a, _b) in enumerate(tracks)
        ),
        version=2,
    )
    c2587 = build_zchunk(0x2587, build_zchunk(0x2551, build_zchunk(0x258B, c258a, version=1), version=3), version=1)
    strips = [
        _mixer_track_261e(kik_uid, bus_kik, bus_out, 0.0),
        _mixer_vca_261f(kik_vca_uid, 0.0),
        _mixer_track_261e(vox_uid, bus_vox, bus_out, 0.0),
        _mixer_vca_261f(vox_vca_uid, 0.0),
    ]
    if include_empty_basic_folder:
        strips.append(_mixer_track_261e(empty_bf_uid, None, bus_out, 0.0))
    c2624 = build_zchunk(0x2624, cnt_le + b"".join(strips), version=1)

    edit_groups = [
        _build_group_202a("<ALL>", list(range(len(tracks))), -1),
        _build_group_202a("ALL-VCA", [1, 3], 1, vca_index=(3 if with_preexisting_vca_group else 0xFFFF)),
    ]
    mix_groups: list[bytes] = []
    if with_preexisting_vca_group:
        # Seed KIK-PRE as active in BOTH edit & mix lists so offline add_members proves deactivation!
        kik_pre = _build_group_202a("KIK-PRE", [0], 2, vca_index=1, is_edit_active=True, is_mix_active=True)
        edit_groups.append(kik_pre)
        mix_groups.append(kik_pre)
    c202b = build_zchunk(
        0x202B,
        struct.pack("<I", len(edit_groups)) + b"".join(edit_groups)
        + struct.pack("<I", len(mix_groups)) + b"".join(mix_groups) + b"\x00\x00",
        version=4,
    )
    c1054 = build_zchunk(0x1054, struct.pack("<I", 0) + build_zchunk(0x4828, b"\x00\x00\x00\x00", version=2), version=2)
    c1015 = build_zchunk(0x1015, struct.pack("<I", 0) + build_zchunk(0x4829, b"\x00\x00\x00\x00", version=2), version=2)
    c262a = build_zchunk(0x262A, struct.pack("<I", 0), version=1)
    c2637 = build_zchunk(0x2637, struct.pack("<I", 0), version=1)
    c7ffe_a = build_zchunk(0x7FFE, b"\x01\x02\x03\x04", version=1)
    c7ffe_b = build_zchunk(0x7FFE, b"\x05\x06\x07\x08", version=1)

    out = bytearray(PTX_MAGIC + b"\x00\x05\x40")
    out.extend(struct.pack("<BHII", 0x5A, 1, 4, 0))
    chunks = [c1028, c7ffe_a, c2519]
    if include_0f3d:
        chunks.append(c0f3d)
    chunks.extend([c1004, c1054, c1015, c2624, c262a, c2637, c2603, c202b, c2107, c210c])
    if include_2587:
        chunks.append(c2587)
    chunks.extend([c7ffe_b, c0003])

    offs: dict[int, list[int]] = {}
    for ch in chunks:
        tag = struct.unpack_from("<H", ch, 7)[0]
        offs.setdefault(tag, []).append(len(out))
        out.extend(ch)

    o2519 = offs[0x2519][0]
    m_n = b"\x01" + struct.pack("<I", len(tracks))
    idx_entries = [
        PtxIndexEntry([PtxIndexPathStep(0x0003, -1)], [PtxIndexOccurrence(1, (offs[0x0003][0],))]),
        PtxIndexEntry([PtxIndexPathStep(0x7FFE, -1)], [PtxIndexOccurrence(1, (offs[0x7FFE][0],))]),
        PtxIndexEntry([PtxIndexPathStep(0x7FFE, -1)], [PtxIndexOccurrence(1, (offs[0x7FFE][1],))]),
        PtxIndexEntry([PtxIndexPathStep(0x1004, -1)], [PtxIndexOccurrence(1, (offs[0x1004][0],))]),
        PtxIndexEntry([PtxIndexPathStep(0x1015, -1, b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (offs[0x1015][0],))]),
        PtxIndexEntry([PtxIndexPathStep(0x1015, -1, b"\x01\x00\x00\x00\x00"), PtxIndexPathStep(0x4829, offs[0x1015][0], b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (offs[0x1015][0] + 13,))]),
        PtxIndexEntry([PtxIndexPathStep(0x1054, -1, b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (offs[0x1054][0],))]),
        PtxIndexEntry([PtxIndexPathStep(0x1054, -1, b"\x01\x00\x00\x00\x00"), PtxIndexPathStep(0x4828, offs[0x1054][0], b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (offs[0x1054][0] + 13,))]),
        PtxIndexEntry([PtxIndexPathStep(0x2519, -1, b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (o2519,))]),
        PtxIndexEntry([PtxIndexPathStep(0x2519, -1), PtxIndexPathStep(0x251A, o2519)], [PtxIndexOccurrence(1, (o2519,))]),
        PtxIndexEntry([PtxIndexPathStep(0x2519, -1, m_n), PtxIndexPathStep(0x2716, o2519)], [PtxIndexOccurrence(1, (o2519,))]),
        PtxIndexEntry([PtxIndexPathStep(0x2519, -1, m_n), PtxIndexPathStep(0x251B, o2519, b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (o2519,))]),
        PtxIndexEntry([PtxIndexPathStep(0x2519, -1, m_n), PtxIndexPathStep(0x251B, o2519, b"\x01\x01\x00\x00\x00"), PtxIndexPathStep(0x251C, o2519)], [PtxIndexOccurrence(1, (o2519,))]),
        PtxIndexEntry([PtxIndexPathStep(0x2624, -1, b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (offs[0x2624][0],))]),
        PtxIndexEntry([PtxIndexPathStep(0x262A, -1)], [PtxIndexOccurrence(1, (offs[0x262A][0],))]),
    ]
    if include_0f3d:
        idx_entries.insert(1, PtxIndexEntry([PtxIndexPathStep(0x0F3D, -1, b"\x01\x00\x00\x00\x00")], [PtxIndexOccurrence(1, (offs[0x0F3D][0],))]))
    struct.pack_into("<I", out, 0x1B, len(out))
    out.extend(serialize_index_0002(PtxIndex0002(version=2, entries=idx_entries)))
    base = bytes(out)
    idx0 = parse_index_0002(base)
    assert idx0 is not None
    apply_rebuilt_index_0002(out, idx0, base)
    return encrypt_ptx(bytes(out), 0x40)


# --- Window view chunk 0x2016 helpers ---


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


