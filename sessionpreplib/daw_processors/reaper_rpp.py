"""Pure-Python lossless REAPER (``.rpp``) AST parser, serializer, and ISBUS folder tree."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import uuid

MIN_REAPER_DB: float = -150.0
MAX_REAPER_DB: float = 200.0
REAPER_ZERO_AMP_FLOOR: float = 10.0 ** (MIN_REAPER_DB / 20.0)

REAPER_MAX_TRACK_GROUPS: int = 64
REAPER_GF_MUTE_LEAD: int = 5
REAPER_GF_MUTE_FOLLOW: int = 6
REAPER_GF_SOLO_LEAD: int = 7
REAPER_GF_SOLO_FOLLOW: int = 8
REAPER_GF_VCA_LEAD: int = 21
REAPER_GF_VCA_FOLLOW: int = 22
_REAPER_GF_FIELD_COUNT: int = 22
_REAPER_GF_LEAD_TO_FOLLOW: dict[int, int] = {
    1: 2,
    3: 4,
    5: 6,
    7: 8,
    9: 10,
    11: 12,
    13: 14,
    18: 19,
    21: 22,
}


@dataclass
class RppLine:
    """Single non-chunk line inside an RPP chunk, preserved verbatim unless edited."""

    raw: str

    @property
    def tokens(self) -> list[str]:
        return tokenize_rpp_line(self.raw)

    @property
    def keyword(self) -> str:
        toks = self.tokens
        return toks[0] if toks else ""


@dataclass
class RppChunk:
    """Nested ``<TAG ...> ... >`` RPP chunk preserving child order verbatim."""

    tag: str
    args: list[str] = field(default_factory=list)
    children: list[RppLine | RppChunk] = field(default_factory=list)
    raw_header: str | None = None

    def find_line(self, keyword: str) -> RppLine | None:
        for child in self.children:
            if isinstance(child, RppLine) and child.keyword == keyword:
                return child
        return None

    def find_lines(self, keyword: str) -> list[RppLine]:
        return [c for c in self.children if isinstance(c, RppLine) and c.keyword == keyword]

    def find_chunk(self, tag: str) -> RppChunk | None:
        for child in self.children:
            if isinstance(child, RppChunk) and child.tag == tag:
                return child
        return None

    def find_chunks(self, tag: str) -> list[RppChunk]:
        return [c for c in self.children if isinstance(c, RppChunk) and c.tag == tag]

    def set_line(self, keyword: str, tokens: list[str]) -> RppLine:
        """Update the first matching line in-place or append a new formatted line."""
        formatted = format_rpp_tokens([keyword, *tokens])
        existing = self.find_line(keyword)
        if existing is not None:
            existing.raw = formatted
            return existing
        line = RppLine(formatted)
        self.children.append(line)
        return line


@dataclass
class RppTrackNode:
    """Hierarchical node for a ``<TRACK>`` inside REAPER's positional ISBUS tree."""

    uid: str
    chunk: RppChunk
    children: list[RppTrackNode] = field(default_factory=list)
    was_folder: bool = False


def new_reaper_guid() -> str:
    """Return an uppercase braced REAPER GUID string ``{XXXXXXXX-...}``."""
    return "{" + str(uuid.uuid4()).upper() + "}"


def quote_rpp_token(value: str) -> str:
    """Quote a token following REAPER's ``"`` / ``'`` / `` ` `` rules."""
    if not value:
        return '""'
    needs_quote = any(ch in value for ch in (" ", "\t", '"', "'", "`")) or value.startswith(("<", ">"))
    if not needs_quote:
        return value
    if '"' not in value:
        return f'"{value}"'
    if "'" not in value:
        return f"'{value}'"
    if "`" not in value:
        return f"`{value}`"
    escaped = value.replace("`", "'")
    return f"`{escaped}`"


def format_rpp_tokens(tokens: list[str]) -> str:
    """Format a token list as a single REAPER RPP line."""
    return " ".join(quote_rpp_token(tok) for tok in tokens)


def tokenize_rpp_line(line: str) -> list[str]:
    """Tokenize a single RPP line respecting REAPER's three quote delimiters."""
    s = line.strip()
    tokens: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i] in (" ", "\t"):
            i += 1
        if i >= n:
            break
        if s[i] in ('"', "'", "`"):
            quote = s[i]
            i += 1
            start = i
            while i < n and s[i] != quote:
                i += 1
            tokens.append(s[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and s[i] not in (" ", "\t"):
                i += 1
            tokens.append(s[start:i])
    return tokens


def db_to_reaper_amp(db: float) -> float:
    """Convert dB gain to REAPER linear amplitude (``<= -150 dB`` maps to ``0.0``)."""
    if isinstance(db, bool):
        return 0.0
    val = float(db)
    if not math.isfinite(val) or val <= MIN_REAPER_DB:
        return 0.0
    return float(10.0 ** (min(MAX_REAPER_DB, val) / 20.0))


def reaper_amp_to_db(amp: float) -> float:
    """Convert REAPER linear amplitude to dB (``<= 0`` clamps to ``MIN_REAPER_DB``)."""
    if isinstance(amp, bool):
        return MIN_REAPER_DB
    val = float(amp)
    if not math.isfinite(val) or val <= REAPER_ZERO_AMP_FLOOR:
        return MIN_REAPER_DB
    return float(20.0 * math.log10(val))


def hex_color_to_peakcol(hex_rgb: str) -> int | None:
    """Convert ``#rrggbb`` into REAPER ``PEAKCOL`` (``0x01BBGGRR``)."""
    raw = (hex_rgb or "").strip().lstrip("#")
    if len(raw) != 6:
        return None
    try:
        r = int(raw[0:2], 16)
        g = int(raw[2:4], 16)
        b = int(raw[4:6], 16)
    except ValueError:
        return None
    return 0x01000000 | (b << 16) | (g << 8) | r


def parse_rpp(text: str) -> RppChunk:
    """Parse a full ``.rpp`` text document into a root ``<REAPER_PROJECT>`` chunk."""
    clean = text.lstrip("\ufeff")
    stack: list[RppChunk] = []
    root: RppChunk | None = None
    for line_no, raw_line in enumerate(clean.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("<"):
            toks = tokenize_rpp_line(stripped[1:])
            if not toks:
                raise ValueError(f"Line {line_no}: empty RPP chunk header '<'.")
            chunk = RppChunk(tag=toks[0], args=toks[1:], raw_header=stripped)
            if stack:
                stack[-1].children.append(chunk)
            else:
                if root is not None:
                    raise ValueError(f"Line {line_no}: unexpected second root chunk '<{chunk.tag}>'.")
                root = chunk
            stack.append(chunk)
        elif stripped == ">":
            if not stack:
                raise ValueError(f"Line {line_no}: unexpected closing '>'.")
            stack.pop()
        else:
            if not stack:
                raise ValueError(f"Line {line_no}: content outside root chunk.")
            stack[-1].children.append(RppLine(stripped))
    if stack:
        raise ValueError(f"Unclosed RPP chunk '<{stack[-1].tag}>' at end of file.")
    if root is None or root.tag != "REAPER_PROJECT":
        raise ValueError("Missing <REAPER_PROJECT> root chunk.")
    return root


def _emit_chunk(chunk: RppChunk, depth: int, out: list[str]) -> None:
    indent = "  " * depth
    if chunk.raw_header is not None:
        out.append(f"{indent}{chunk.raw_header}")
    elif chunk.args:
        out.append(f"{indent}<{format_rpp_tokens([chunk.tag, *chunk.args])}")
    else:
        out.append(f"{indent}<{chunk.tag}")
    child_indent = "  " * (depth + 1)
    for child in chunk.children:
        if isinstance(child, RppChunk):
            _emit_chunk(child, depth + 1, out)
        else:
            out.append(f"{child_indent}{child.raw}")
    out.append(f"{indent}>")


def serialize_rpp(root: RppChunk) -> str:
    """Serialize an ``RppChunk`` tree back into REAPER ``.rpp`` text."""
    lines: list[str] = []
    _emit_chunk(root, 0, lines)
    return "\n".join(lines) + "\n"


def track_name(track: RppChunk) -> str:
    """Return a ``<TRACK>`` chunk's display name (or empty string)."""
    line = track.find_line("NAME")
    if line is None:
        return ""
    toks = line.tokens
    return toks[1] if len(toks) > 1 else ""


def track_guid(track: RppChunk, fallback_idx: int = 0) -> str:
    """Return a ``<TRACK>`` chunk's ``TRACKID`` GUID or a deterministic fallback."""
    line = track.find_line("TRACKID")
    if line is not None and len(line.tokens) > 1 and line.tokens[1]:
        return line.tokens[1]
    return f"__track_{fallback_idx}"


def track_isbus(track: RppChunk) -> tuple[int, int]:
    """Return ``(mode, delta)`` parsed from a ``<TRACK>`` chunk's ``ISBUS`` line."""
    line = track.find_line("ISBUS")
    if line is None:
        return (0, 0)
    toks = line.tokens
    try:
        mode = int(toks[1]) if len(toks) > 1 else 0
        delta = int(toks[2]) if len(toks) > 2 else 0
    except ValueError as exc:
        raise ValueError(f"Malformed ISBUS line on track '{track_name(track)}': {line.raw}") from exc
    return (mode, delta)


def track_volpan(track: RppChunk) -> tuple[float, float]:
    """Return ``(fader_db, pan)`` from a ``<TRACK>`` chunk's ``VOLPAN`` line."""
    line = track.find_line("VOLPAN")
    if line is None:
        return (0.0, 0.0)
    toks = line.tokens
    try:
        amp = float(toks[1]) if len(toks) > 1 else 1.0
        pan = float(toks[2]) if len(toks) > 2 else 0.0
    except ValueError:
        return (0.0, 0.0)
    safe_pan = max(-1.0, min(1.0, pan)) if math.isfinite(pan) else 0.0
    return (reaper_amp_to_db(amp), safe_pan)


def set_track_fader_db(track: RppChunk, fader_db: float) -> None:
    """Set a ``<TRACK>`` chunk's ``VOLPAN`` volume field while preserving remaining fields."""
    amp_str = f"{db_to_reaper_amp(fader_db):.14f}"
    line = track.find_line("VOLPAN")
    if line is None:
        track.set_line("VOLPAN", [amp_str, "0", "-1", "-1", "1"])
        return
    toks = line.tokens
    rest = toks[2:] if len(toks) > 2 else ["0", "-1", "-1", "1"]
    line.raw = format_rpp_tokens(["VOLPAN", amp_str, *rest])


def track_mainsend(track: RppChunk) -> bool:
    """Return True when ``MAINSEND`` sends to the parent folder / Master."""
    line = track.find_line("MAINSEND")
    if line is None or len(line.tokens) < 2:
        return True
    return line.tokens[1] != "0"


def project_samplerate(root: RppChunk) -> int:
    """Return integer ``SAMPLERATE`` from ``<REAPER_PROJECT>`` (default 48000)."""
    line = root.find_line("SAMPLERATE")
    if line is None or len(line.tokens) < 2:
        return 48000
    try:
        raw = float(line.tokens[1])
    except ValueError:
        return 48000
    if not math.isfinite(raw) or raw <= 0.0:
        return 48000
    return int(raw)


MAX_REAPER_PAN_LAW_DB = 24.0


@dataclass(frozen=True)
class ReaperPanLaw:
    """Decoded REAPER project or track pan law (depth in dB + gain compensation)."""

    depth_db: float
    compensated: bool = False
    label: str = "0.0 dB"


def decode_reaper_pan_law(amp: float) -> ReaperPanLaw | None:
    """Decode a REAPER linear ``PANLAW`` amplitude into ``(depth_db, compensated)``.

    REAPER stores ``1.0`` for ``0.0 dB``, ``0 < amp < 1.0`` for standard center attenuation
    (e.g. ``0.7079...`` = ``-3.0 dB``), and ``amp > 1.0`` for Gain Compensation / boost pans
    (e.g. ``1.4125...`` = ``-3.0 dB compensated``, ``2.0`` = ``-6.0 dB compensated``).
    Non-positive, boolean, non-finite, or out-of-range (>24 dB) amplitudes (including ``-1`` on
    tracks meaning *inherit project default*) return ``None``.
    """
    if isinstance(amp, bool) or not math.isfinite(amp) or amp <= 0.0:
        return None
    raw_db = 20.0 * math.log10(amp)
    if not math.isfinite(raw_db) or abs(raw_db) > MAX_REAPER_PAN_LAW_DB:
        return None
    rounded = round(raw_db, 2)
    if abs(rounded) < 0.05:
        return ReaperPanLaw(0.0, False, "0.0 dB")
    if rounded < 0.0:
        return ReaperPanLaw(rounded, False, f"{rounded:.1f} dB")
    depth = -rounded
    return ReaperPanLaw(depth, True, f"{depth:.1f} dB compensated")


def project_pan_law(root: RppChunk) -> ReaperPanLaw | None:
    """Return decoded project ``PANLAW`` from ``<REAPER_PROJECT>``, or ``None`` if absent."""
    line = root.find_line("PANLAW")
    if line is None or len(line.tokens) < 2:
        return None
    try:
        amp = float(line.tokens[1])
    except ValueError:
        return None
    return decode_reaper_pan_law(amp)


def project_pan_law_db(root: RppChunk) -> float | None:
    """Return project ``PANLAW`` depth in dB from ``<REAPER_PROJECT>``, or ``None`` if absent."""
    law = project_pan_law(root)
    return law.depth_db if law is not None else None


def track_pan_law(track: RppChunk) -> ReaperPanLaw | None:
    """Return per-track pan-law override from ``<TRACK>`` ``VOLPAN`` token 3, or ``None`` if inherited."""
    line = track.find_line("VOLPAN")
    if line is None or len(line.tokens) < 4:
        return None
    try:
        amp = float(line.tokens[3])
    except ValueError:
        return None
    return decode_reaper_pan_law(amp)


def extract_folder_tree(tracks: list[RppChunk]) -> list[RppTrackNode]:
    """Convert flat ``<TRACK>`` chunks into a validated ISBUS folder hierarchy."""
    roots: list[RppTrackNode] = []
    stack: list[RppTrackNode] = []
    seen_uids: set[str] = set()
    for idx, trk in enumerate(tracks):
        uid = track_guid(trk, idx)
        while uid in seen_uids:
            uid = f"{uid}_{idx}"
        seen_uids.add(uid)
        mode, delta = track_isbus(trk)
        node = RppTrackNode(uid=uid, chunk=trk, was_folder=(mode == 1 and delta > 0))
        if stack:
            stack[-1].children.append(node)
        else:
            roots.append(node)
        if mode == 1 and delta > 0:
            if delta != 1:
                raise ValueError(f"Unsupported ISBUS open delta {delta} on track '{track_name(trk)}'.")
            stack.append(node)
        elif mode == 2:
            close_count = -delta if delta < 0 else 1
            if close_count > len(stack):
                raise ValueError(
                    f"Unbalanced ISBUS close ({delta}) on track '{track_name(trk)}' at folder depth {len(stack)}."
                )
            for _ in range(close_count):
                stack.pop()
        elif mode != 0:
            raise ValueError(f"Invalid ISBUS mode {mode} on track '{track_name(trk)}'.")
    if stack:
        raise ValueError(f"Unclosed ISBUS folder '{track_name(stack[-1].chunk)}' at end of project.")
    return roots


def _flatten_nodes(
    nodes: list[RppTrackNode],
    trailing_closes: int,
    out: list[tuple[RppTrackNode, int, int]],
) -> None:
    for idx, node in enumerate(nodes):
        is_last = idx == len(nodes) - 1
        closes_here = trailing_closes if is_last else 0
        if node.children:
            out.append((node, 1, 1))
            _flatten_nodes(node.children, closes_here + 1, out)
        elif closes_here > 0:
            out.append((node, 2, -closes_here))
        else:
            out.append((node, 0, 0))


def flatten_folder_tree(roots: list[RppTrackNode]) -> list[RppTrackNode]:
    """Flatten an ``RppTrackNode`` tree back to ``<TRACK>`` order with balanced ``ISBUS``."""
    entries: list[tuple[RppTrackNode, int, int]] = []
    _flatten_nodes(roots, 0, entries)
    depth = 0
    flat: list[RppTrackNode] = []
    for node, mode, delta in entries:
        if mode == 1:
            depth += delta
        elif mode == 2:
            depth += delta
        if depth < 0:
            raise ValueError(f"Internal ISBUS depth underflow on track '{track_name(node.chunk)}'.")
        node.chunk.set_line("ISBUS", [str(mode), str(delta)])
        flat.append(node)
    if depth != 0:
        raise ValueError(f"Internal ISBUS depth mismatch at EOF ({depth}).")
    return flat


def remap_auxrecv_indices(
    old_uid_by_index: dict[int, str],
    flat_nodes: list[RppTrackNode],
) -> None:
    """Remap all ``AUXRECV <src_idx>`` lines after track insertions, reordering, or pruning."""
    new_index_by_uid = {node.uid: idx for idx, node in enumerate(flat_nodes)}
    for node in flat_nodes:
        updated_children: list[RppLine | RppChunk] = []
        for child in node.chunk.children:
            if isinstance(child, RppLine) and child.keyword == "AUXRECV":
                toks = child.tokens
                if len(toks) >= 2:
                    try:
                        old_src = int(toks[1])
                    except ValueError:
                        updated_children.append(child)
                        continue
                    src_uid = old_uid_by_index.get(old_src)
                    if src_uid is None or src_uid not in new_index_by_uid:
                        continue
                    new_src = new_index_by_uid[src_uid]
                    child.raw = format_rpp_tokens(["AUXRECV", str(new_src), *toks[2:]])
            updated_children.append(child)
        node.chunk.children = updated_children


def replace_project_tracks(root: RppChunk, new_tracks: list[RppChunk]) -> None:
    """Replace all ``<TRACK>`` children in ``<REAPER_PROJECT>`` preserving surrounding chunks."""
    first_track_idx: int | None = None
    kept: list[RppLine | RppChunk] = []
    for child in root.children:
        if isinstance(child, RppChunk) and child.tag == "TRACK":
            if first_track_idx is None:
                first_track_idx = len(kept)
            continue
        kept.append(child)
    insert_at = first_track_idx if first_track_idx is not None else len(kept)
    root.children = [*kept[:insert_at], *new_tracks, *kept[insert_at:]]


def _parse_rpp_channel_field(token: str) -> int | None:
    head = token.split(":", 1)[0].strip()
    try:
        return int(head)
    except ValueError:
        return None


def parse_auxrecv_audio_line(line: RppLine, track_count: int) -> tuple[int, int, float, bool] | None:
    """Parse a main-bus (ch 1/2) audio ``AUXRECV`` line; return ``None`` for MIDI/sidechain."""
    toks = line.tokens
    if len(toks) < 6:
        return None
    try:
        src_idx = int(toks[1])
        mode = int(toks[2])
        vol = float(toks[3])
        muted = int(toks[5]) != 0
    except ValueError:
        return None
    if src_idx < 0 or src_idx >= track_count or not math.isfinite(vol):
        return None
    if len(toks) > 8:
        src_ch = _parse_rpp_channel_field(toks[8])
        if src_ch is not None and src_ch < 0:
            return None
    if len(toks) > 9:
        dst_ch = _parse_rpp_channel_field(toks[9])
        if dst_ch is not None and (dst_ch < 0 or (dst_ch & 0x3FF) != 0):
            return None
    return (src_idx, mode, vol, muted)


def _parse_group_flag_int(tokens: list[str], pos: int) -> int:
    if pos < 0 or pos >= len(tokens):
        return 0
    try:
        val = int(tokens[pos])
    except ValueError:
        return 0
    return (val & 0xFFFFFFFF) if (-0x80000000 <= val <= 0xFFFFFFFF and val != 0) else 0


def _is_legacy_short_vca_line(tokens: list[str]) -> bool:
    return len(tokens) == 9 and all(t == "0" for t in tokens[3:])


def _read_group_line_vca_masks(
    line: RppLine | None,
    *,
    allow_legacy_short: bool = False,
) -> tuple[int, int]:
    if line is None:
        return 0, 0
    toks = line.tokens
    if len(toks) >= 22:
        return _parse_group_flag_int(toks, REAPER_GF_VCA_LEAD), _parse_group_flag_int(toks, REAPER_GF_VCA_FOLLOW)
    if allow_legacy_short and _is_legacy_short_vca_line(toks):
        return _parse_group_flag_int(toks, 1), _parse_group_flag_int(toks, 2)
    return 0, 0


def read_track_vca_masks(track: RppChunk) -> tuple[int, int]:
    """Return 64-bit ``(vca_lead_mask, vca_follow_mask)`` across ``GROUP_FLAGS`` & ``GROUP_FLAGS_HIGH``."""
    lead_lo, follow_lo = _read_group_line_vca_masks(track.find_line("GROUP_FLAGS"), allow_legacy_short=True)
    lead_hi, follow_hi = _read_group_line_vca_masks(track.find_line("GROUP_FLAGS_HIGH"), allow_legacy_short=False)
    return lead_lo | (lead_hi << 32), follow_lo | (follow_hi << 32)


def read_track_all_group_bits(track: RppChunk) -> int:
    """Return 64-bit bitmask of all group slots referenced by any field in ``GROUP_FLAGS*``."""
    mask = 0
    for keyword, shift in (("GROUP_FLAGS", 0), ("GROUP_FLAGS_HIGH", 32)):
        line = track.find_line(keyword)
        if line is None:
            continue
        toks = line.tokens
        for pos in range(1, len(toks)):
            mask |= _parse_group_flag_int(toks, pos) << shift
    return mask


def read_track_lead_fields_for_group(track: RppChunk, group_idx: int) -> tuple[int, ...]:
    """Return 1-based lead field indices set for *group_idx* (``0..63``) on *track*."""
    if not (0 <= group_idx < REAPER_MAX_TRACK_GROUPS):
        return ()
    keyword = "GROUP_FLAGS" if group_idx < 32 else "GROUP_FLAGS_HIGH"
    bit = 1 << (group_idx % 32)
    line = track.find_line(keyword)
    if line is None:
        return ()
    toks = line.tokens
    if len(toks) < 22:
        if group_idx < 32 and _is_legacy_short_vca_line(toks) and (_parse_group_flag_int(toks, 1) & bit):
            return (1,)
        return ()
    return tuple(
        lead_pos for lead_pos in _REAPER_GF_LEAD_TO_FOLLOW if (_parse_group_flag_int(toks, lead_pos) & bit)
    )


def follow_fields_for_lead_fields(lead_fields: tuple[int, ...]) -> tuple[int, ...]:
    """Map 1-based lead field positions to their matching follow field positions."""
    return tuple(_REAPER_GF_LEAD_TO_FOLLOW[pos] for pos in lead_fields if pos in _REAPER_GF_LEAD_TO_FOLLOW)


def _set_track_header_line(track: RppChunk, keyword: str, tokens: list[str]) -> RppLine:
    formatted = format_rpp_tokens([keyword, *tokens])
    existing = track.find_line(keyword)
    if existing is not None:
        existing.raw = formatted
        return existing
    line = RppLine(formatted)
    for idx, child in enumerate(track.children):
        if isinstance(child, RppChunk):
            track.children.insert(idx, line)
            return line
    track.children.append(line)
    return line


def set_track_group_field_bits(
    track: RppChunk,
    group_idx: int,
    field_indices: tuple[int, ...],
) -> None:
    """Set bit *group_idx* (``0..63``) on 1-based *field_indices* in ``GROUP_FLAGS`` / ``GROUP_FLAGS_HIGH``."""
    if not (0 <= group_idx < REAPER_MAX_TRACK_GROUPS):
        raise ValueError(f"REAPER group index out of range 0..63: {group_idx}")
    if not field_indices:
        return
    keyword = "GROUP_FLAGS" if group_idx < 32 else "GROUP_FLAGS_HIGH"
    bit = 1 << (group_idx % 32)
    existing = track.find_line(keyword)
    toks = existing.tokens if existing is not None else []
    needed = max(_REAPER_GF_FIELD_COUNT, max(field_indices), max(0, len(toks) - 1))
    fields = [_parse_group_flag_int(toks, pos) for pos in range(1, needed + 1)]
    for fidx in field_indices:
        if fidx >= 1:
            fields[fidx - 1] |= bit
    while len(fields) > 1 and fields[-1] == 0:
        fields.pop()
    _set_track_header_line(track, keyword, [str(v) for v in fields])


def read_project_group_names(root: RppChunk) -> dict[int, str]:
    """Return ``{group_idx: name}`` from ``GROUP_NAME`` lines in ``<REAPER_PROJECT>``."""
    out: dict[int, str] = {}
    for ln in root.find_lines("GROUP_NAME"):
        toks = ln.tokens
        if len(toks) >= 2:
            try:
                gidx = int(toks[1])
            except ValueError:
                continue
            if 0 <= gidx < REAPER_MAX_TRACK_GROUPS:
                out[gidx] = toks[2] if len(toks) >= 3 else ""
    return out


def set_project_group_name(root: RppChunk, group_idx: int, name: str) -> None:
    """Update or insert ``GROUP_NAME <group_idx> <name>`` in ``<REAPER_PROJECT>``."""
    if not (0 <= group_idx < REAPER_MAX_TRACK_GROUPS):
        raise ValueError(f"REAPER group index out of range 0..63: {group_idx}")
    formatted = format_rpp_tokens(["GROUP_NAME", str(group_idx), name])
    last_group_pos: int | None = None
    fallback_pos: int | None = None
    for idx, child in enumerate(root.children):
        if isinstance(child, RppLine):
            toks = child.tokens
            if toks and toks[0] == "GROUP_NAME":
                if len(toks) >= 2 and toks[1] == str(group_idx):
                    child.raw = formatted
                    return
                last_group_pos = idx
            elif toks and toks[0] in ("PLAYRATE", "TEMPO"):
                fallback_pos = idx
        elif isinstance(child, RppChunk) and child.tag == "TRACK" and fallback_pos is None:
            fallback_pos = idx - 1
    insert_at = (last_group_pos + 1) if last_group_pos is not None else ((fallback_pos + 1) if fallback_pos is not None else 0)
    root.children.insert(max(0, insert_at), RppLine(formatted))


def remove_project_group_name(root: RppChunk, group_idx: int) -> bool:
    """Remove ``GROUP_NAME <group_idx>`` lines from ``<REAPER_PROJECT>``; return True if removed."""
    removed = False
    kept: list[RppLine | RppChunk] = []
    target = str(group_idx)
    for child in root.children:
        if isinstance(child, RppLine):
            toks = child.tokens
            if len(toks) >= 2 and toks[0] == "GROUP_NAME" and toks[1] == target:
                removed = True
                continue
        kept.append(child)
    if removed:
        root.children = kept
    return removed


def collect_raw_auxrecv_uid_sets(
    flat_nodes: list[RppTrackNode],
    uid_by_index: dict[int, str] | None = None,
) -> tuple[set[str], set[str]]:
    """Return ``(incoming_uids, outgoing_uids)`` across ALL ``AUXRECV`` lines (audio, sidechain, MIDI)."""
    idx_map = uid_by_index if uid_by_index is not None else {i: nd.uid for i, nd in enumerate(flat_nodes)}
    incoming: set[str] = set()
    outgoing: set[str] = set()
    for nd in flat_nodes:
        for ln in nd.chunk.find_lines("AUXRECV"):
            toks = ln.tokens
            if len(toks) < 2:
                continue
            try:
                src_idx = int(toks[1])
            except ValueError:
                continue
            src_uid = idx_map.get(src_idx)
            if src_uid is not None:
                incoming.add(nd.uid)
                outgoing.add(src_uid)
    return incoming, outgoing


def _track_has_fx_plugins(track: RppChunk) -> bool:
    for tag in ("FXCHAIN", "FXCHAIN_REC"):
        fx = track.find_chunk(tag)
        if fx is not None and any(isinstance(child, RppChunk) for child in fx.children):
            return True
    return False


def is_pure_vca_control_track(
    node: RppTrackNode,
    *,
    incoming_uids: set[str],
    outgoing_uids: set[str],
) -> bool:
    """Return True if *node* is structurally a pure VCA control track (zero name matching)."""
    if node.was_folder or node.children:
        return False
    if node.chunk.find_chunk("ITEM") is not None or _track_has_fx_plugins(node.chunk):
        return False
    if node.chunk.find_line("HWOUT") is not None:
        return False
    if node.uid in incoming_uids or node.uid in outgoing_uids:
        return False
    lead_mask, follow_mask = read_track_vca_masks(node.chunk)
    return (lead_mask != 0) or (follow_mask != 0)


def _is_vca_lead_track(track: RppChunk) -> bool:
    lead_mask, _follow_mask = read_track_vca_masks(track)
    return lead_mask != 0


def _index_tree_preorder(nodes: list[RppTrackNode], counter: list[int], out: dict[str, int]) -> None:
    for nd in nodes:
        out[nd.uid] = counter[0]
        counter[0] += 1
        _index_tree_preorder(nd.children, counter, out)


def collect_reaper_assignable_folders(
    tracks: list[RppChunk],
    tree: list[RppTrackNode],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Collect assignable REAPER template folders (``ISBUS 1 1`` folders + empty entry-point bus tracks).

    REAPER resets ``ISBUS`` to ``0 0`` on any folder track that has zero children when a template
    is saved empty.  Entry-point bus tracks (no ``<ITEM>``, no incoming audio ``AUXRECV``, and at
    least one outgoing main-bus audio ``AUXRECV``) are therefore recognized as assignable folders
    that become ``ISBUS 1 1`` folders once tracks are placed inside them.
    """
    n_tracks = len(tracks)
    incoming: set[int] = set()
    outgoing: set[int] = set()
    for dst_i, trk in enumerate(tracks):
        for ln in trk.find_lines("AUXRECV"):
            parsed = parse_auxrecv_audio_line(ln, n_tracks)
            if parsed is not None:
                incoming.add(dst_i)
                outgoing.add(parsed[0])

    idx_by_uid: dict[str, int] = {}
    _index_tree_preorder(tree, [0], idx_by_uid)

    folders: list[dict[str, Any]] = []
    empty_entry_uids: set[str] = set()
    counter = [0]

    def _walk(nodes: list[RppTrackNode], parent_id: str | None) -> None:
        for nd in nodes:
            idx = idx_by_uid.get(nd.uid, -1)
            is_isbus_folder = nd.was_folder or bool(nd.children)
            is_empty_entry = (
                not is_isbus_folder
                and nd.chunk.find_chunk("ITEM") is None
                and idx not in incoming
                and idx in outgoing
            )
            if is_isbus_folder or is_empty_entry:
                if is_empty_entry:
                    empty_entry_uids.add(nd.uid)
                folders.append({
                    "id": nd.uid,
                    "name": track_name(nd.chunk) or "(unnamed)",
                    "folder_type": "routing",
                    "index": counter[0],
                    "parent_id": parent_id,
                })
                counter[0] += 1
                _walk(nd.children, nd.uid)

    _walk(tree, None)

    if not folders:
        # Fallback for minimal flat templates without ISBUS folders or downstream AUXRECV buses.
        for nd in tree:
            idx = idx_by_uid.get(nd.uid, -1)
            nm = track_name(nd.chunk).strip()
            if nm and nd.chunk.find_chunk("ITEM") is None and idx not in incoming and not _is_vca_lead_track(nd.chunk):
                empty_entry_uids.add(nd.uid)
                folders.append({
                    "id": nd.uid,
                    "name": nm,
                    "folder_type": "routing",
                    "index": counter[0],
                    "parent_id": None,
                })
                counter[0] += 1

    return folders, empty_entry_uids
