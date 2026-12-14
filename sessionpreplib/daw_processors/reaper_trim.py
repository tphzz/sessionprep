"""REAPER Slot 1 Trim support: built-in JSFX ``utility/volume`` and optional VST3 donors."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import math
import struct
from typing import Any
import zlib

from ..signal_flow.models import TrimPluginInfo
from ..signal_flow.trim_codecs import (
    MAX_PLUGIN_PAYLOAD_BYTES,
    PROTILITY_MAX_DB,
    PROTILITY_MIN_DB,
    TRACKCONTROL_MAX_DB,
    TRACKCONTROL_MIN_DB,
    decode_trackcontrol_dgct_zip,
    extract_trackcontrol_state,
    patch_protility_vc2_xml,
    patch_trackcontrol_dgct_zip,
    read_protility_vc2_state,
)
from .reaper_rpp import RppChunk, RppLine, new_reaper_guid

JSFX_VOLUME_EFFECT = "utility/volume"
JSFX_VOLUME_DISPLAY = "JS: Volume Adjustment"
JSFX_VOLUME_MIN_DB = -150.0
JSFX_VOLUME_MAX_DB = 24.0
JSFX_VOLUME_CEILING_DB = 150.0
JSFX_VOLUME_PAN_MIN_DB = -60.0
JSFX_VOLUME_PAN_MAX_DB = 12.0
_JSFX_SLIDER_SLOTS = 64
# Cockos utility/volume computes 2^(slider1/6) instead of 10^(slider1/20);
# pre-scaling slider1 by 6 / (20 * log10(2)) yields exact dB gain (< 0.0001 dB error).
_JSFX_VOL_DB_TO_SLIDER = 6.0 / (20.0 * math.log10(2.0))

VALID_REAPER_TRIM_PLUGINS = ("jsfx_volume", "auto", "trackcontrol", "protility")
REAPER_TRIM_PLUGIN_LABELS: dict[str, str] = {
    "jsfx_volume": "JSFX utility/volume (built-in)",
    "auto": "Auto (Template VST3 / JSFX)",
    "trackcontrol": "DMG Audio TrackControl (VST3)",
    "protility": "Process.Audio Protility (VST3)",
}


@dataclass(frozen=True)
class ReaperFxEntry:
    """Single plugin entry parsed from a REAPER ``<FXCHAIN>`` chunk."""

    slot_index: int
    plugin_chunk: RppChunk
    plugin_kind: str  # "JS" | "VST" | "AU" | "CLAP" | "DX"
    plugin_name: str
    is_bypassed: bool
    is_offline: bool
    start_idx: int
    end_idx: int


@dataclass(frozen=True)
class ReaperVst3Donor:
    """Template VST3 Trim donor chunk extracted from a REAPER ``.rpp`` template."""

    plugin_id: str  # "trackcontrol" | "protility"
    plugin_name: str
    vst_header_args: tuple[str, ...]
    raw_lines: tuple[str, ...]
    trim_info: TrimPluginInfo


def _finite_clamped_db(gain_db: float, min_db: float, max_db: float) -> float | None:
    if isinstance(gain_db, bool):
        return None
    try:
        val = float(gain_db)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return max(min_db, min(max_db, val))


def normalize_reaper_trim_plugin(value: str | None) -> str:
    """Normalize REAPER Slot 1 trim plugin preference key."""
    pid = (value or "jsfx_volume").strip().lower()
    if pid in ("jsfx", "utility/volume", "jsfx_volume"):
        return "jsfx_volume"
    if pid in ("trackcontrol", "trackcontrol_vst3"):
        return "trackcontrol"
    if pid in ("protility", "protility_vst3"):
        return "protility"
    if pid == "auto":
        return "auto"
    return "jsfx_volume"


def jsfx_volume_trim_info(
    gain_db: float = 0.0,
    *,
    is_active: bool = True,
    is_bypassed: bool = False,
) -> TrimPluginInfo:
    """Return a calibrated ``TrimPluginInfo`` for built-in JSFX ``utility/volume``."""
    return TrimPluginInfo(
        plugin_id="jsfx_volume",
        plugin_name=JSFX_VOLUME_DISPLAY,
        gain_db=round(float(gain_db), 2),
        min_db=JSFX_VOLUME_MIN_DB,
        max_db=JSFX_VOLUME_MAX_DB,
        is_active=is_active,
        is_bypassed=is_bypassed,
        is_clean_donor=True,
        precision_decimals=2,
        quantize_db=lambda db: round(float(db), 2),
    )


def build_jsfx_volume_nodes(gain_db: float) -> list[RppLine | RppChunk]:
    """Build the complete ``<FXCHAIN>`` child sequence for Slot 1 JSFX ``utility/volume``."""
    clamped = _finite_clamped_db(gain_db, JSFX_VOLUME_MIN_DB, JSFX_VOLUME_MAX_DB)
    if clamped is None:
        raise ValueError(f"Non-finite JSFX Trim gain: {gain_db!r}")
    slider1 = clamped * _JSFX_VOL_DB_TO_SLIDER
    sliders = [f"{slider1:.6f}", f"{JSFX_VOLUME_CEILING_DB:.6f}", *("-" for _ in range(_JSFX_SLIDER_SLOTS - 2))]
    js_chunk = RppChunk(
        tag="JS",
        args=[JSFX_VOLUME_EFFECT, JSFX_VOLUME_DISPLAY],
        children=[RppLine(" ".join(sliders))],
    )
    return [
        RppLine("BYPASS 0 0 0"),
        js_chunk,
        RppLine("FLOATPOS 0 0 0 0"),
        RppLine(f"FXID {new_reaper_guid()}"),
        RppLine("WAK 0 0"),
    ]


def _jsfx_volume_kind(chunk: RppChunk) -> str | None:
    if chunk.tag != "JS" or not chunk.args:
        return None
    effect_path = chunk.args[0].replace("\\", "/").strip().lower()
    if effect_path == "utility/volume":
        return "volume"
    if effect_path in ("utility/volume_pan", "utility/volume_pan_sample_accurate_auto"):
        return "volume_pan"
    return None


def _is_zero_or_default_slider(tokens: list[str], index: int) -> bool:
    if index >= len(tokens) or tokens[index] == "-":
        return True
    try:
        val = float(tokens[index])
    except ValueError:
        return False
    return math.isfinite(val) and abs(val) < 0.05


def read_jsfx_volume_gain_db(chunk: RppChunk) -> float | None:
    """Parse Slider 1 gain (dB) from ``utility/volume`` or clean ``utility/volume_pan``."""
    kind = _jsfx_volume_kind(chunk)
    if kind is None:
        return None
    for child in chunk.children:
        if isinstance(child, RppLine) and child.tokens:
            toks = child.tokens
            if kind == "volume_pan":
                # Slider 2 is Pan and Slider 3 is Pan Law (both alter L/R balance or center level).
                if not (_is_zero_or_default_slider(toks, 1) and _is_zero_or_default_slider(toks, 2)):
                    return None
            if toks[0] == "-":
                return round(6.0 / _JSFX_VOL_DB_TO_SLIDER, 2) if kind == "volume" else 0.0
            try:
                val = float(toks[0])
            except ValueError:
                return None
            if not math.isfinite(val):
                return None
            actual_db = val / _JSFX_VOL_DB_TO_SLIDER if kind == "volume" else val
            return round(actual_db, 2)
    return None


def patch_jsfx_volume_chunk(chunk: RppChunk, gain_db: float) -> bool:
    """Patch Slider 1 gain (dB) on ``utility/volume`` or clean ``utility/volume_pan``."""
    kind = _jsfx_volume_kind(chunk)
    if kind is None:
        return False
    if kind == "volume_pan":
        if read_jsfx_volume_gain_db(chunk) is None:
            return False
        clamped = _finite_clamped_db(gain_db, JSFX_VOLUME_PAN_MIN_DB, JSFX_VOLUME_PAN_MAX_DB)
        if clamped is None:
            return False
        for child in chunk.children:
            if isinstance(child, RppLine) and child.tokens:
                toks = list(child.tokens)
                toks[0] = f"{clamped:.6f}"
                child.raw = " ".join(toks)
                return True
        return False

    clamped = _finite_clamped_db(gain_db, JSFX_VOLUME_MIN_DB, JSFX_VOLUME_MAX_DB)
    if clamped is None:
        return False
    slider1 = clamped * _JSFX_VOL_DB_TO_SLIDER
    for child in chunk.children:
        if isinstance(child, RppLine) and child.tokens:
            toks = list(child.tokens)
            toks[0] = f"{slider1:.6f}"
            if len(toks) > 1:
                # Always override Slider 2 (Max Volume) even when "-" (default 0 dBFS hard clipper).
                toks[1] = f"{JSFX_VOLUME_CEILING_DB:.6f}"
            else:
                toks.append(f"{JSFX_VOLUME_CEILING_DB:.6f}")
            child.raw = " ".join(toks)
            return True
    sliders = [f"{slider1:.6f}", f"{JSFX_VOLUME_CEILING_DB:.6f}", *("-" for _ in range(_JSFX_SLIDER_SLOTS - 2))]
    chunk.children.insert(0, RppLine(" ".join(sliders)))
    return True


def _identify_vst3_trim_plugin(chunk: RppChunk) -> str | None:
    if chunk.tag != "VST" or not chunk.args:
        return None
    label = " ".join(chunk.args[:2]).lower()
    if "vst3:" not in label:
        return None
    if "trackcontrol" in label:
        return "trackcontrol"
    if "protility" in label:
        return "protility"
    return None


def _split_unpadded_b64_segment(seg: list[str]) -> list[list[str]]:
    if len(seg) <= 1:
        return [seg] if seg else []
    widths = [len(ln) for ln in seg]
    if len(set(widths[:-1])) == 1 and widths[-1] <= widths[0]:
        return [seg]
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in seg:
        if len(ln) == 128:
            cur.append(ln)
        elif cur:
            cur.append(ln)
            blocks.append(cur)
            cur = []
        else:
            blocks.append([ln])
    if cur:
        blocks.append(cur)
    return blocks


def _split_vst_b64_blocks(chunk: RppChunk) -> list[list[str]]:
    """Split a REAPER ``<VST>`` chunk's Base64 payload lines into distinct Base64 blocks."""
    raw_lines = [c.raw.strip() for c in chunk.children if isinstance(c, RppLine) and c.raw.strip()]
    if not raw_lines:
        return []
    blocks: list[list[str]] = []
    seg: list[str] = []
    for ln in raw_lines:
        seg.append(ln)
        if ln.endswith("="):
            blocks.extend(_split_unpadded_b64_segment(seg))
            seg = []
    if seg:
        blocks.extend(_split_unpadded_b64_segment(seg))
    return blocks


def _has_trailing_zlib_bytes(compressed: bytes) -> bool:
    decomp = zlib.decompressobj()
    try:
        out = decomp.decompress(compressed, MAX_PLUGIN_PAYLOAD_BYTES + 1)
    except zlib.error:
        return True
    if len(out) > MAX_PLUGIN_PAYLOAD_BYTES or not decomp.eof:
        return True
    return bool(decomp.unused_data)


def _find_trackcontrol_zip(comp_data: bytes) -> int:
    if comp_data.startswith(b"ZIP "):
        return 0
    dgct = comp_data.find(b"DGCT")
    return comp_data.find(b"ZIP ", dgct) if dgct != -1 else -1


def _decode_comp_trim_state(
    plugin_id: str,
    comp_data: bytes,
    *,
    strict_exact: bool = False,
) -> tuple[float, bool, bool] | None:
    """Return ``(gain_db, is_clean, state_is_bypassed)`` from VST3 ``IComponent`` bytes."""
    if plugin_id == "trackcontrol":
        if strict_exact and not comp_data.startswith((b"DGCT", b"ZIP ")):
            return None
        zpos = _find_trackcontrol_zip(comp_data)
        if zpos == -1 or zpos + 4 >= len(comp_data):
            return None
        zslice = comp_data[zpos + 4 :]
        if _has_trailing_zlib_bytes(zslice):
            return None
        try:
            js, _trailing = decode_trackcontrol_dgct_zip(zslice)
            return extract_trackcontrol_state(js)
        except Exception:
            return None
    if plugin_id == "protility":
        if strict_exact and not comp_data.startswith(b"VC2!"):
            return None
        vc2 = 0 if strict_exact else comp_data.find(b"VC2!")
        if vc2 == -1 or vc2 + 8 > len(comp_data):
            return None
        xml_len = struct.unpack_from("<I", comp_data, vc2 + 4)[0]
        xml_start = vc2 + 8
        if xml_start + xml_len > len(comp_data):
            return None
        if strict_exact and xml_start + xml_len != len(comp_data):
            return None
        try:
            return read_protility_vc2_state(comp_data[xml_start : xml_start + xml_len])
        except Exception:
            return None
    return None


def _unpack_reaper_vst3_block(raw: bytes) -> tuple[str, bytes, bytes]:
    """Unpack REAPER VST3 state block framing into ``(layout, comp_bytes, tail_bytes)``."""
    if len(raw) >= 4:
        s0 = struct.unpack_from("<I", raw, 0)[0]
        if 4 + s0 == len(raw):
            return ("len_comp", raw[4:], b"")
        if 4 + s0 + 4 <= len(raw):
            s1 = struct.unpack_from("<I", raw, 4 + s0)[0]
            if 4 + s0 + 4 + s1 == len(raw):
                return ("len_comp_len_ctrl", raw[4 : 4 + s0], raw[4 + s0 :])
    if len(raw) >= 8:
        s0, s1 = struct.unpack_from("<II", raw, 0)
        if s0 > 0 and 8 + s0 + s1 == len(raw):
            return ("len_len_comp_ctrl", raw[8 : 8 + s0], raw[8 + s0 :])
    return ("raw", raw, b"")


def _repack_reaper_vst3_block(layout: str, new_comp: bytes, tail: bytes) -> bytes:
    if layout == "len_comp":
        return struct.pack("<I", len(new_comp)) + new_comp
    if layout == "len_comp_len_ctrl":
        return struct.pack("<I", len(new_comp)) + new_comp + tail
    if layout == "len_len_comp_ctrl":
        return struct.pack("<II", len(new_comp), len(tail)) + new_comp + tail
    return new_comp


def _locate_vst3_state_block(
    plugin_id: str,
    chunk: RppChunk,
) -> tuple[list[list[str]], int, str, bytes, bytes, tuple[float, bool, bool]] | None:
    blocks = _split_vst_b64_blocks(chunk)
    for idx, blk in enumerate(blocks):
        try:
            raw = base64.b64decode("".join(blk), validate=True)
        except Exception:
            continue
        layout, comp, tail = _unpack_reaper_vst3_block(raw)
        state = _decode_comp_trim_state(plugin_id, comp, strict_exact=(layout == "raw"))
        if state is not None:
            return blocks, idx, layout, comp, tail, state
    return None


def _patch_comp_trim_bytes(
    plugin_id: str,
    comp: bytes,
    gain_db: float,
    *,
    strict_exact: bool = False,
) -> bytes | None:
    if plugin_id == "trackcontrol":
        clamped = _finite_clamped_db(gain_db, TRACKCONTROL_MIN_DB, TRACKCONTROL_MAX_DB)
        if clamped is None or (strict_exact and not comp.startswith((b"DGCT", b"ZIP "))):
            return None
        zpos = _find_trackcontrol_zip(comp)
        if zpos == -1 or zpos + 4 >= len(comp):
            return None
        zslice = comp[zpos + 4 :]
        if _has_trailing_zlib_bytes(zslice):
            return None
        try:
            new_zip, _norm = patch_trackcontrol_dgct_zip(zslice, clamped)
        except Exception:
            return None
        return comp[: zpos + 4] + new_zip
    if plugin_id == "protility":
        clamped = _finite_clamped_db(gain_db, PROTILITY_MIN_DB, PROTILITY_MAX_DB)
        if clamped is None or (strict_exact and not comp.startswith(b"VC2!")):
            return None
        vc2 = 0 if strict_exact else comp.find(b"VC2!")
        if vc2 == -1 or vc2 + 8 > len(comp):
            return None
        old_len = struct.unpack_from("<I", comp, vc2 + 4)[0]
        xml_start = vc2 + 8
        if xml_start + old_len > len(comp) or (strict_exact and xml_start + old_len != len(comp)):
            return None
        try:
            new_xml = patch_protility_vc2_xml(comp[xml_start : xml_start + old_len], clamped)
        except Exception:
            return None
        return comp[: vc2 + 4] + struct.pack("<I", len(new_xml)) + new_xml + comp[xml_start + old_len :]
    return None


def _patch_vst3_trim_chunk(plugin_id: str, chunk: RppChunk, gain_db: float) -> bool:
    located = _locate_vst3_state_block(plugin_id, chunk)
    if located is None:
        return False
    blocks, blk_idx, layout, comp, tail, _state = located
    new_comp = _patch_comp_trim_bytes(plugin_id, comp, gain_db, strict_exact=(layout == "raw"))
    if new_comp is None:
        return False
    repacked = _repack_reaper_vst3_block(layout, new_comp, tail)
    encoded = base64.b64encode(repacked).decode("ascii")
    blocks[blk_idx] = [encoded[i : i + 128] for i in range(0, len(encoded), 128)]
    chunk.children = [RppLine(ln) for blk in blocks for ln in blk]
    return True


def parse_fxchain_entries(fxchain: RppChunk | None) -> list[ReaperFxEntry]:
    """Parse ordered FX entries (and their bypass/offline flags) from ``<FXCHAIN>``."""
    if fxchain is None:
        return []
    entries: list[ReaperFxEntry] = []
    plugin_tags = frozenset({"JS", "VST", "AU", "CLAP", "DX"})
    children = fxchain.children
    i = 0
    while i < len(children):
        child = children[i]
        if isinstance(child, RppChunk) and child.tag in plugin_tags:
            start = i
            is_bypassed = False
            is_offline = False
            prev_node = children[i - 1] if i > 0 else None
            if isinstance(prev_node, RppLine) and prev_node.keyword == "BYPASS":
                start = i - 1
                btoks = prev_node.tokens
                is_bypassed = len(btoks) > 1 and btoks[1] == "1"
                is_offline = len(btoks) > 2 and btoks[2] == "1"
            end = i + 1
            while end < len(children):
                nxt = children[end]
                if isinstance(nxt, RppChunk) and nxt.tag in plugin_tags:
                    break
                if isinstance(nxt, RppLine) and nxt.keyword == "BYPASS":
                    break
                end += 1
            name = (
                child.args[1] if child.tag == "JS" and len(child.args) > 1 else
                child.args[0] if child.args else child.tag
            )
            entries.append(ReaperFxEntry(
                slot_index=len(entries),
                plugin_chunk=child,
                plugin_kind=child.tag,
                plugin_name=name,
                is_bypassed=is_bypassed,
                is_offline=is_offline,
                start_idx=start,
                end_idx=end,
            ))
            i = end
        else:
            i += 1
    return entries


def inspect_reaper_slot1_trim(track: RppChunk) -> TrimPluginInfo | None:
    """Inspect Slot 1 of *track*'s ``<FXCHAIN>`` for JSFX ``utility/volume`` or calibrated VST3 Trim."""
    entries = parse_fxchain_entries(track.find_chunk("FXCHAIN"))
    if not entries:
        return None
    first = entries[0]
    js_kind = _jsfx_volume_kind(first.plugin_chunk)
    if js_kind is not None:
        gain = read_jsfx_volume_gain_db(first.plugin_chunk)
        if gain is not None:
            is_eff_bypassed = first.is_bypassed or first.is_offline
            if js_kind == "volume_pan":
                return TrimPluginInfo(
                    plugin_id="jsfx_volume_pan",
                    plugin_name=first.plugin_name,
                    gain_db=round(gain, 2),
                    min_db=JSFX_VOLUME_PAN_MIN_DB,
                    max_db=JSFX_VOLUME_PAN_MAX_DB,
                    is_active=not first.is_offline,
                    is_bypassed=is_eff_bypassed,
                    is_clean_donor=True,
                    precision_decimals=2,
                    quantize_db=lambda db: round(float(db), 2),
                )
            return jsfx_volume_trim_info(
                gain, is_active=not first.is_offline, is_bypassed=is_eff_bypassed,
            )
    vst_id = _identify_vst3_trim_plugin(first.plugin_chunk)
    if vst_id is not None:
        located = _locate_vst3_state_block(vst_id, first.plugin_chunk)
        if located is not None:
            gain, is_clean, state_bypassed = located[5]
            min_db, max_db = (
                (TRACKCONTROL_MIN_DB, TRACKCONTROL_MAX_DB)
                if vst_id == "trackcontrol"
                else (PROTILITY_MIN_DB, PROTILITY_MAX_DB)
            )
            return TrimPluginInfo(
                plugin_id=vst_id,
                plugin_name=first.plugin_name,
                gain_db=round(gain, 2),
                min_db=min_db,
                max_db=max_db,
                is_active=not first.is_offline,
                is_bypassed=first.is_bypassed or first.is_offline or state_bypassed,
                is_clean_donor=is_clean,
                precision_decimals=2,
            )
    return None


def collect_reaper_vst3_donors(root: RppChunk) -> dict[str, ReaperVst3Donor]:
    """Scan all ``<TRACK>`` FX chains in *root* for clean TrackControl/Protility VST3 donors."""
    donors: dict[str, ReaperVst3Donor] = {}
    for trk in root.find_chunks("TRACK"):
        for entry in parse_fxchain_entries(trk.find_chunk("FXCHAIN")):
            if entry.is_offline:
                continue
            vst_id = _identify_vst3_trim_plugin(entry.plugin_chunk)
            if vst_id is None or vst_id in donors:
                continue
            located = _locate_vst3_state_block(vst_id, entry.plugin_chunk)
            if located is None:
                continue
            _gain, is_clean, state_bypassed = located[5]
            if not is_clean or state_bypassed:
                continue
            min_db, max_db = (
                (TRACKCONTROL_MIN_DB, TRACKCONTROL_MAX_DB)
                if vst_id == "trackcontrol"
                else (PROTILITY_MIN_DB, PROTILITY_MAX_DB)
            )
            raw_lines = tuple(c.raw for c in entry.plugin_chunk.children if isinstance(c, RppLine))
            info = TrimPluginInfo(
                plugin_id=vst_id,
                plugin_name=entry.plugin_name,
                gain_db=0.0,
                min_db=min_db,
                max_db=max_db,
                is_active=True,
                is_bypassed=False,
                is_clean_donor=True,
                precision_decimals=2,
            )
            donors[vst_id] = ReaperVst3Donor(
                plugin_id=vst_id,
                plugin_name=entry.plugin_name,
                vst_header_args=tuple(entry.plugin_chunk.args),
                raw_lines=raw_lines,
                trim_info=info,
            )
    return donors


def resolve_reaper_trim_donor(
    donors: dict[str, ReaperVst3Donor],
    preferred: str,
) -> tuple[str, ReaperVst3Donor | None, TrimPluginInfo | None]:
    """Resolve effective Slot 1 Trim plugin (``jsfx_volume`` or template VST3 donor)."""
    pref = normalize_reaper_trim_plugin(preferred)
    if pref == "jsfx_volume":
        return ("jsfx_volume", None, jsfx_volume_trim_info())
    if pref in ("trackcontrol", "protility"):
        donor = donors.get(pref)
        return (pref, donor, donor.trim_info if donor is not None else None)
    for pid in ("trackcontrol", "protility"):
        if pid in donors:
            return (pid, donors[pid], donors[pid].trim_info)
    return ("jsfx_volume", None, jsfx_volume_trim_info())


def _ensure_fxchain(track: RppChunk) -> RppChunk:
    fxchain = track.find_chunk("FXCHAIN")
    if fxchain is None:
        fxchain = RppChunk(
            tag="FXCHAIN",
            children=[
                RppLine("WNDRECT 0 0 0 0"),
                RppLine("SHOW 0"),
                RppLine("LASTSEL 0"),
                RppLine("DOCKED 0"),
            ],
        )
        track.children.append(fxchain)
    return fxchain


def _fx_insert_position(fxchain: RppChunk) -> int:
    entries = parse_fxchain_entries(fxchain)
    if entries:
        return entries[0].start_idx
    return len(fxchain.children)


def apply_reaper_slot1_trim(
    track: RppChunk,
    gain_db: float,
    *,
    preferred_plugin: str = "jsfx_volume",
    donors: dict[str, ReaperVst3Donor] | None = None,
) -> dict[str, Any]:
    """Patch existing Slot 1 Trim or insert a calibrated Slot 1 JSFX/VST3 Trim on *track*."""
    if isinstance(gain_db, bool) or not math.isfinite(float(gain_db)):
        return {"plugin": preferred_plugin, "target_db": 0.0, "gain_applied": False, "auto_inserted": False}
    target_db = float(gain_db)
    fxchain = _ensure_fxchain(track)
    entries = parse_fxchain_entries(fxchain)
    if entries:
        first = entries[0]
        if not first.is_offline and not first.is_bypassed:
            if _jsfx_volume_kind(first.plugin_chunk) is not None and patch_jsfx_volume_chunk(first.plugin_chunk, target_db):
                return {"plugin": first.plugin_name, "target_db": round(target_db, 2), "gain_applied": True, "auto_inserted": False}
            vst_id = _identify_vst3_trim_plugin(first.plugin_chunk)
            if vst_id is not None:
                located = _locate_vst3_state_block(vst_id, first.plugin_chunk)
                if located is not None:
                    _gain, is_clean, state_bypassed = located[5]
                    if is_clean and not state_bypassed and _patch_vst3_trim_chunk(vst_id, first.plugin_chunk, target_db):
                        return {"plugin": first.plugin_name, "target_db": round(target_db, 2), "gain_applied": True, "auto_inserted": False}

    plugin_id, donor, _info = resolve_reaper_trim_donor(donors or {}, preferred_plugin)
    pos = _fx_insert_position(fxchain)
    if donor is not None and plugin_id in ("trackcontrol", "protility"):
        vst_chunk = RppChunk(
            tag="VST",
            args=list(donor.vst_header_args),
            children=[RppLine(line) for line in donor.raw_lines],
        )
        if _patch_vst3_trim_chunk(plugin_id, vst_chunk, target_db):
            nodes: list[RppLine | RppChunk] = [
                RppLine("BYPASS 0 0 0"),
                vst_chunk,
                RppLine("FLOATPOS 0 0 0 0"),
                RppLine(f"FXID {new_reaper_guid()}"),
                RppLine("WAK 0 0"),
            ]
            fxchain.children[pos:pos] = nodes
            return {"plugin": donor.plugin_name, "target_db": round(target_db, 2), "gain_applied": True, "auto_inserted": True}

    if plugin_id in ("trackcontrol", "protility"):
        return {"plugin": plugin_id, "target_db": round(target_db, 2), "gain_applied": False, "auto_inserted": False}

    js_nodes = build_jsfx_volume_nodes(target_db)
    fxchain.children[pos:pos] = js_nodes
    return {"plugin": JSFX_VOLUME_DISPLAY, "target_db": round(target_db, 2), "gain_applied": True, "auto_inserted": True}


def format_rpp_fx_summary(track: RppChunk) -> list[str]:
    """Return active (non-bypassed, non-offline) plugin names on *track*."""
    return [
        entry.plugin_name
        for entry in parse_fxchain_entries(track.find_chunk("FXCHAIN"))
        if not entry.is_bypassed and not entry.is_offline
    ]
