"""Shared decrypted ``.ptx`` working buffer and deduplicated binary traversal primitives."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import struct
from typing import Any, ClassVar, Self

from .codec import (
    decrypt_ptx,
    encrypt_ptx,
    find_subchunk_spans,
    iter_top_chunks,
    parse_control_curve,
    resize_zchunk_ancestors,
    shift_index_0002,
    validate_index_0002,
)
from .models import (
    SEND_SLOTS,
    UUID_PREFIX,
    PtxChunk,
    PtxCorruptFileError,
    PtxNotFoundError,
    PtxTrack,
    PtxValidationError,
    TrackRef,
)
from .parser import PtxSession

UNSET: Any = object()


@dataclass(frozen=True)
class MixerStripSpan:
    """Bounds and identity of one mixer strip inside ``0x2624``."""

    index: int
    tag: int
    offset: int
    end: int
    uuid16: bytes | None


def iter_mixer_strips(buf: bytes | bytearray, c2624_offset: int) -> Iterator[MixerStripSpan]:
    """Yield every validated Z-chunk mixer strip inside ``0x2624`` starting at *c2624_offset*."""
    if c2624_offset < 0 or c2624_offset + 13 > len(buf) or buf[c2624_offset] != 0x5A:
        raise PtxCorruptFileError(f"Missing or truncated 0x2624 mixer chunk at 0x{c2624_offset:x}")
    sz_all = struct.unpack_from("<I", buf, c2624_offset + 3)[0]
    chunk_end = min(len(buf), c2624_offset + 7 + sz_all)
    tcount = struct.unpack_from("<I", buf, c2624_offset + 9)[0]
    pos = c2624_offset + 13
    for idx in range(tcount):
        if pos + 9 > chunk_end or buf[pos] != 0x5A:
            break
        sz = struct.unpack_from("<I", buf, pos + 3)[0]
        tag = struct.unpack_from("<H", buf, pos + 7)[0]
        blk_end = pos + 7 + sz
        if sz < 2 or blk_end > chunk_end:
            break
        head_end = min(blk_end, pos + 256)
        uoff = buf.find(UUID_PREFIX, pos, head_end)
        u16 = bytes(buf[uoff : uoff + 16]) if (uoff != -1 and uoff + 16 <= blk_end) else None
        yield MixerStripSpan(index=idx, tag=tag, offset=pos, end=blk_end, uuid16=u16)
        pos = blk_end


def patch_static_0x260a_curve(
    buf: bytearray,
    curve_abs_off: int,
    curve_bytes: bytes,
    value_i16: int,
    *,
    param_label: str,
) -> int:
    """Patch a single-point ``i16`` ``0x260A`` control curve in-place and return its previous raw i16 value.

    Refuses to corrupt multi-point automation curves or non-2-byte control curves.
    """
    parsed = parse_control_curve(curve_bytes, 9)
    if parsed is None:
        raise PtxCorruptFileError(f"{param_label}: unreadable 0x260A control curve")
    _tb, pts, _end = parsed
    if len(pts) != 1:
        raise PtxValidationError(
            f"{param_label}: refuses to overwrite multi-point automation ({len(pts)} breakpoints)"
        )
    vsize = struct.unpack_from("<H", curve_bytes, 23)[0]
    if vsize != 2 or len(curve_bytes) < 37:
        raise PtxCorruptFileError(f"{param_label}: unsupported 0x260A value width ({vsize})")
    val_off = curve_abs_off + 35
    prev_raw = struct.unpack_from("<h", buf, val_off)[0]
    struct.pack_into("<h", buf, val_off, value_i16)
    return int(prev_raw)


def assemble_top_chunks(
    dec_base: bytes,
    replacements: Mapping[int, bytes],
    *,
    insertions: Sequence[tuple[int, bytes, tuple[int, ...]]] = (),
) -> bytearray:
    """Rebuild top-level decrypted ``.ptx`` bytes with chunk replacements and canonical insertions.

    Each tuple in *insertions* is ``(tag, chunk_raw, after_tags)``; if *tag* is not already present
    in *dec_base*, *chunk_raw* is inserted immediately after the last present tag in *after_tags*,
    or directly before ``0x0002`` if none of *after_tags* exist.
    """
    chunks = iter_top_chunks(dec_base, strict=True)
    last_idx_by_tag: dict[int, int] = {ch.tag: idx for idx, ch in enumerate(chunks)}
    after_buckets: dict[int, list[bytes]] = {}
    before_0002: list[bytes] = []
    for tag, raw, after_tags in insertions:
        if tag in last_idx_by_tag:
            continue
        anchor_idx = next((last_idx_by_tag[a] for a in reversed(after_tags) if a in last_idx_by_tag), None)
        if anchor_idx is not None:
            after_buckets.setdefault(anchor_idx, []).append(raw)
        else:
            before_0002.append(raw)

    parts: list[bytes] = [dec_base[:0x1F]]
    inserted_tail = False
    for idx, ch in enumerate(chunks):
        if ch.tag == 0x0002 and before_0002 and not inserted_tail:
            parts.extend(before_0002)
            inserted_tail = True
        if ch.tag in replacements and idx == last_idx_by_tag[ch.tag]:
            parts.append(replacements[ch.tag])
        else:
            parts.append(ch.raw)
        if idx in after_buckets:
            parts.extend(after_buckets.pop(idx))
    if before_0002 and not inserted_tail:
        parts.extend(before_0002)
    return bytearray(b"".join(parts))


_DEFAULT_ALLOWED_ADDED_TAGS: frozenset[int] = frozenset({
    0x1018, 0x1058, 0x2000, 0x2023, 0x2028, 0x2029, 0x2030, 0x2058,
    0x210C, 0x2424, 0x2426, 0x2428, 0x2433, 0x2587, 0x262C, 0x2630, 0x2634, 0x2637, 0x271B,
})


def validate_decrypted_ptx_pair(
    orig_dec: bytes,
    orig_delta: int,
    new_dec: bytes,
    new_delta: int,
    *,
    allowed_added_tags: frozenset[int] = _DEFAULT_ALLOWED_ADDED_TAGS,
    allow_track_count_change: bool = False,
    orig_session: PtxSession | None = None,
) -> PtxSession:
    """Strictly verify structural integrity, ``0x0002`` validity, track count, and parser warnings."""
    orig_chunks: list[PtxChunk] = iter_top_chunks(orig_dec, strict=True)
    new_chunks: list[PtxChunk] = iter_top_chunks(new_dec, strict=True)
    orig_counts = Counter(c.tag for c in orig_chunks)
    new_counts = Counter(c.tag for c in new_chunks)
    missing_tags = set((orig_counts - new_counts).keys())
    extra_tags = {
        t for t, cnt in (new_counts - orig_counts).items()
        if (t not in allowed_added_tags) or (t in orig_counts) or cnt > 1
    }
    if missing_tags or extra_tags:
        raise PtxCorruptFileError(
            f"Patched .ptx top-level chunk tags changed: missing={missing_tags}, extra={extra_tags}"
        )
    orig_has_0002 = 0x0002 in orig_counts
    new_has_0002 = 0x0002 in new_counts
    if (orig_has_0002 or new_has_0002) and not validate_index_0002(new_dec):
        raise PtxCorruptFileError("Patched .ptx lost valid 0x0002 chunk offset index")
    if not new_has_0002 and len(new_dec) >= 0x1F and struct.unpack_from("<I", new_dec, 0x1B)[0] != 0:
        raise PtxCorruptFileError("Indexless patched .ptx has non-zero 0x1B directory offset")
    base_sess = orig_session if orig_session is not None else PtxSession(orig_dec, xor_delta=orig_delta)
    new_sess = PtxSession(new_dec, xor_delta=new_delta)
    if not allow_track_count_change and len(base_sess.tracks) != len(new_sess.tracks):
        raise PtxCorruptFileError(
            f"Patched .ptx track count changed ({len(base_sess.tracks)} -> {len(new_sess.tracks)})"
        )
    base_warn_counts = Counter(base_sess.warnings)
    new_warn_counts = Counter(new_sess.warnings)
    extra_warnings = list((new_warn_counts - base_warn_counts).elements())
    if extra_warnings:
        raise PtxCorruptFileError(f"Patched .ptx introduced new parser warnings: {extra_warnings}")
    return new_sess


class PtxBuffer:
    """Mutable decrypted ``.ptx`` buffer with lazy cached ``PtxSession`` for single-pass patching."""

    _default_session_cls: ClassVar[type[PtxSession]] = PtxSession

    def __init__(
        self,
        data: bytearray,
        xor_delta: int,
        k0: int,
        *,
        session: PtxSession | None = None,
        session_cls: type[PtxSession] | None = None,
    ) -> None:
        self.data = data
        self.xor_delta = xor_delta
        self.k0 = k0
        self._session: PtxSession | None = session
        self._session_cls: type[PtxSession] = (
            session_cls
            if session_cls is not None
            else (type(session) if session is not None else type(self)._default_session_cls)
        )

    @classmethod
    def from_encrypted(cls, raw_ptx: bytes) -> Self:
        """Decrypt *raw_ptx* once into a mutable ``PtxBuffer``."""
        dec, delta = decrypt_ptx(raw_ptx)
        k0 = raw_ptx[0x14] ^ 0x5A
        return cls(bytearray(dec), delta, k0)

    def to_encrypted(self) -> bytes:
        """Re-encrypt the current decrypted buffer preserving original ``xor_delta`` and ``k0``."""
        return encrypt_ptx(bytes(self.data), self.xor_delta, k0=self.k0)

    @property
    def session(self) -> PtxSession:
        """Return a lazily parsed ``PtxSession`` view of the current decrypted buffer."""
        if self._session is None:
            self._session = self._session_cls(bytes(self.data), xor_delta=self.xor_delta, k0=self.k0)
        return self._session

    def invalidate(self) -> None:
        """Invalidate the cached ``PtxSession`` after mutating ``self.data``."""
        self._session = None

    def replace_data(self, new_data: bytearray) -> None:
        """Replace ``self.data`` with *new_data* and invalidate the cached session."""
        self.data = new_data
        self._session = None


_DSP_1029_FIELD_OFFSETS: dict[str, tuple[int, int]] = {
    "volume": (10, 96),
    "level": (10, 96),
    "mute": (14, 100),
    "lfe": (18, 104),
    "pan": (22, 108),
    "pan_left": (22, 108),
    "pan_right": (50, 136),
    "pan2": (50, 136),
}


def write_1029_state_field(
    buf: bytearray,
    p1029_off: int,
    p1029_len: int,
    field: str,
    value: int,
) -> int | None:
    """Write an initial + live ``<i`` field into ``0x1029`` at exact aligned byte offsets."""
    pair = _DSP_1029_FIELD_OFFSETS.get(field)
    if pair is None:
        return None
    init_rel, live_rel = pair
    if live_rel + 4 > p1029_len or p1029_off + live_rel + 4 > len(buf):
        return None
    val = (1 if value else 0) if field == "mute" else int(value)
    prev = int(struct.unpack_from("<i", buf, p1029_off + init_rel)[0])
    struct.pack_into("<i", buf, p1029_off + init_rel, val)
    struct.pack_into("<i", buf, p1029_off + live_rel, val)
    return prev


def resolve_track(
    ptx_buf: PtxBuffer,
    ref: TrackRef,
    *,
    expected_types: tuple[str, ...] | None = None,
) -> PtxTrack:
    """Resolve a track by name or 0-based index on *ptx_buf*, enforcing optional *expected_types*."""
    sess = ptx_buf.session
    if isinstance(ref, int) and not isinstance(ref, bool):
        if 0 <= ref < len(sess.tracks):
            trk = sess.tracks[ref]
        else:
            raise PtxNotFoundError(f"Track index {ref} out of range (0..{len(sess.tracks) - 1})")
    else:
        found = sess.track_by_name(str(ref))
        if found is None:
            raise PtxNotFoundError(f"Track {ref!r} not found in .ptx session")
        trk = found
    if expected_types is not None and trk.track_type not in expected_types:
        allowed = "/".join(expected_types)
        raise PtxValidationError(f"Track {trk.name!r} is {trk.track_type}, expected {allowed}")
    return trk


@contextmanager
def atomic_ptx_buffer(ptx_buf: PtxBuffer) -> Iterator[None]:
    """Snapshot *ptx_buf* before a multi-step mutation and roll back completely on exception."""
    snapshot = bytes(ptx_buf.data)
    try:
        yield
    except Exception:
        ptx_buf.replace_data(bytearray(snapshot))
        raise


def run_validated_bytes_patch[R](
    ptx_raw: bytes,
    fn: Callable[[PtxBuffer], R],
    *,
    allow_track_count_change: bool = False,
) -> tuple[bytes, R]:
    """Decrypt *ptx_raw*, run *fn(ptx_buf)*, validate structural integrity, and re-encrypt."""
    ptx_buf = PtxBuffer.from_encrypted(ptx_raw)
    orig_dec = bytes(ptx_buf.data)
    orig_session = ptx_buf.session
    result = fn(ptx_buf)
    validate_decrypted_ptx_pair(
        orig_dec, ptx_buf.xor_delta, bytes(ptx_buf.data), ptx_buf.xor_delta,
        allow_track_count_change=allow_track_count_change,
        orig_session=orig_session,
    )
    return ptx_buf.to_encrypted(), result


def find_track_strip_span(ptx_buf: PtxBuffer, trk: PtxTrack) -> tuple[int, MixerStripSpan]:
    """Return ``(c2624_offset, MixerStripSpan)`` for *trk* in ``0x2624``."""
    c2624 = ptx_buf.session.chunk_map.get(0x2624)
    if c2624 is None:
        raise PtxCorruptFileError("Missing 0x2624 mixer chunk")
    target = bytes.fromhex(trk.uuid_hex)
    for span in iter_mixer_strips(ptx_buf.data, c2624.offset):
        if span.uuid16 == target:
            return c2624.offset, span
    raise PtxCorruptFileError(f"Could not locate mixer strip for track {trk.name!r}")


def resolve_strip_audio_container(
    blk: bytes, strip_tag: int, strip_off: int, c2624_off: int,
) -> tuple[tuple[int, ...], int, bytes] | None:
    """Return ``(ancestors, container_off, container_raw)`` for a ``0x261B`` or Instrument ``0x2621`` strip."""
    s261b = find_subchunk_spans(blk, 0x261B)
    if s261b:
        b_off = strip_off + s261b[0][0]
        return (c2624_off, strip_off, b_off), b_off, s261b[0][1]
    if strip_tag == 0x2621:
        return (c2624_off, strip_off), strip_off, blk
    return None


def locate_261b_delay_offset(c261b_raw: bytes) -> int | None:
    """Return relative byte offset of signed ``i32`` ``user_delay`` inside a ``0x261B`` container."""
    d_spans = find_subchunk_spans(c261b_raw, 0x260D)
    if not d_spans:
        return None
    after = d_spans[-1][0] + len(d_spans[-1][1])
    if after + 52 <= len(c261b_raw) and c261b_raw[after : after + 4] == b"\x01\x01\x0a\x00":
        if struct.unpack_from("<I", c261b_raw, after + 48)[0] == 8:
            return after + 44
    return None


def locate_261b_input_slot(c261b_raw: bytes) -> tuple[int, int] | None:
    """Return ``(name_rel, slot_end)`` for the post-``0x260D`` input slot inside ``0x261B``."""
    delay_rel = locate_261b_delay_offset(c261b_raw)
    if delay_rel is None:
        return None
    name_rel = delay_rel + 9  # 4B user_delay + 4B u32(8) + 1B 0
    if name_rel + 4 > len(c261b_raw):
        return None
    nlen = struct.unpack_from("<I", c261b_raw, name_rel)[0]
    slot_end = name_rel + 4 + nlen + 16 + 2
    if nlen > 256 or slot_end > len(c261b_raw):
        return None
    return name_rel, slot_end


def find_audio_strip_container(
    ptx_buf: PtxBuffer, trk: PtxTrack,
) -> tuple[tuple[int, ...], int, bytes, int]:
    """Return ``(ancestors, container_off, container_raw, strip_tag)`` for audio-capable strips.

    Supports both ``0x261B``-wrapped strips (Audio, Aux, RoutingFolder, Master) and direct
    ``0x2621`` Instrument strips (which embed ``0x2627``/``0x260D``/``0x4856`` without ``0x261B``).
    """
    c2624_off, span = find_track_strip_span(ptx_buf, trk)
    blk = bytes(ptx_buf.data[span.offset : span.end])
    resolved = resolve_strip_audio_container(blk, span.tag, span.offset, c2624_off)
    if resolved is not None:
        anc, cont_off, cont_raw = resolved
        return anc, cont_off, cont_raw, span.tag
    raise PtxValidationError(f"Track {trk.name!r} ({trk.track_type}) has no audio mixer strip (0x261B/0x2621)")


def find_insert_slot_span(
    ptx_buf: PtxBuffer, trk: PtxTrack, slot_idx: int,
) -> tuple[tuple[int, ...], int, int, int]:
    """Return ``(ancestors, slot_start, slot_end, slot_tag)`` for insert *slot_idx* (0..9)."""
    cont_anc, cont_off, cont_raw, _strip_tag = find_audio_strip_container(ptx_buf, trk)
    s2627 = find_subchunk_spans(cont_raw, 0x2627)
    if not s2627:
        raise PtxCorruptFileError(f"Track {trk.name!r} missing 0x2627 insert rack")
    r_off = cont_off + s2627[0][0]
    r_raw = s2627[0][1]
    pos = 11 if (len(r_raw) > 11 and r_raw[11] == 0x5A) else 9
    for idx in range(11):
        if pos + 9 > len(r_raw) or r_raw[pos] != 0x5A:
            break
        csz = struct.unpack_from("<I", r_raw, pos + 3)[0]
        tag = struct.unpack_from("<H", r_raw, pos + 7)[0]
        end = pos + 7 + csz
        if csz < 2 or end > len(r_raw):
            break
        if idx == slot_idx:
            return (*cont_anc, r_off), r_off + pos, r_off + end, tag
        pos = end
    raise PtxNotFoundError(f"Could not locate insert slot {SEND_SLOTS[slot_idx]} on {trk.name!r}")


def splice_nested(
    buf: bytearray,
    start: int,
    end: int,
    repl: bytes,
    ancestors: Sequence[int],
    *,
    shift_index: bool = True,
) -> None:
    """Atomically splice *repl* into ``buf[start:end]``, resizing *ancestors* and shifting ``0x0002``."""
    if isinstance(start, bool) or isinstance(end, bool) or not (0 <= start <= end <= len(buf)):
        raise PtxValidationError(f"Invalid splice range [{start}:{end}] for buffer of length {len(buf)}")
    delta = len(repl) - (end - start)
    snapshot = bytes(buf)
    try:
        buf[start:end] = repl
        if delta != 0:
            resize_zchunk_ancestors(buf, list(ancestors), delta)
            if shift_index:
                shift_index_0002(buf, end, delta)
    except Exception:
        buf[:] = snapshot
        raise
