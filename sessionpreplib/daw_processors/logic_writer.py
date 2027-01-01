"""Low-level binary ``logicxkit`` mutation helpers for Logic Pro (``.logicx``) projects.

All functions operate on immutable ``ProjectData`` bytes and return updated bytes,
keeping track creation, placeholder reuse, Slot 1 ``Utility -> Gain`` insertion/patching,
audio spotting, Strip Silence slicing, and atomic bundle staging cleanly separated from
``LogicDawProcessor`` orchestration.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import plistlib
import shutil
import struct
import unicodedata
from typing import Any

import soundfile as sf

from ..strip_silence import StripSilenceResult
from .audio_src import convert_and_write_wav
from .project_io import cleanup_dir_safe as cleanup_dir_safe, commit_project_dir_atomic
from .logic_audit import (
    GNOS_BASE_44100_WORD,
    GNOS_BASE_48000_WORD,
    GNOS_SR_BASE_OFFSET,
    GNOS_SR_FLAGS_MASK,
    GNOS_SR_FLAGS_OFFSET,
    GNOS_SR_MULT_OFFSET,
    VALID_LOGIC_SAMPLE_RATES,
)
from .logic_signal_flow import (
    LOGIC_FADER_MAX_DB,
    LOGIC_FADER_MIN_DB,
    LOGIC_GAIN_PLUGIN_MAX_DB,
    LOGIC_GAIN_PLUGIN_MIN_DB,
    LOGIC_REGION_GAIN_MAX_DB,
    LOGIC_REGION_GAIN_MIN_DB,
    inspect_logic_slot1_gain,
)

log = logging.getLogger(__name__)

_LOGIC_GAIN_TYPE_ID = 183
_LOGIC_GAIN_VARIANT = 815
_SAFE_WAV_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.")

_SR_TO_GNOS_FIELDS: dict[int, tuple[int, int, int]] = {
    44100: (GNOS_BASE_44100_WORD, 1, 0),
    48000: (GNOS_BASE_48000_WORD, 1, 0),
    88200: (GNOS_BASE_44100_WORD, 2, 1),
    96000: (GNOS_BASE_48000_WORD, 2, 1),
    176400: (GNOS_BASE_44100_WORD, 4, 2),
    192000: (GNOS_BASE_48000_WORD, 4, 2),
}


def set_logic_project_samplerate(data: bytes, target_sr: int) -> bytes:
    """Patch Logic Pro's binary ``gnoS`` sample-rate fields to *target_sr*."""
    from logicxkit.logic.services.stream.stream import project_records, reassemble
    from logicxkit.logic.services.stream.validate import validate_project

    sr = int(target_sr)
    if sr not in _SR_TO_GNOS_FIELDS:
        raise ValueError(f"Unsupported Logic Pro sample rate {target_sr} (expected one of {VALID_LOGIC_SAMPLE_RATES}).")
    base_word, mult, shift = _SR_TO_GNOS_FIELDS[sr]
    patched = False
    out: list[bytes] = []
    for rec in project_records(data):
        if rec.tag == b"gnoS" and not patched:
            if len(rec.raw) <= GNOS_SR_FLAGS_OFFSET:
                raise ValueError("Logic Pro gnoS song header is too short to patch sample rate.")
            buf = bytearray(rec.raw)
            struct.pack_into("<HH", buf, GNOS_SR_BASE_OFFSET, base_word, base_word)
            buf[GNOS_SR_MULT_OFFSET] = mult
            buf[GNOS_SR_FLAGS_OFFSET] = (buf[GNOS_SR_FLAGS_OFFSET] & ~GNOS_SR_FLAGS_MASK) | (shift << 3)
            out.append(bytes(buf))
            patched = True
        else:
            out.append(rec.raw)
    if not patched:
        raise ValueError("Logic Pro ProjectData is missing its gnoS song header.")
    result = reassemble(data, out)
    problems = validate_project(result)
    if problems:
        raise RuntimeError(f"Sample-rate patch failed ProjectData validation: {'; '.join(problems[:3])}")
    return result


def update_logic_metadata_samplerate(meta_plist: Path, target_sr: int) -> None:
    """Update ``SampleRate`` inside ``Alternatives/<alt>/MetaData.plist`` when present."""
    if not meta_plist.is_file():
        return
    with meta_plist.open("rb") as fh:
        meta = plistlib.load(fh)
    if isinstance(meta, dict):
        meta["SampleRate"] = int(target_sr)
        meta_plist.write_bytes(plistlib.dumps(meta, fmt=plistlib.FMT_XML))


def compute_samples_per_tick(data: bytes, sample_rate: int) -> float:
    """Compute Logic Pro ``samples_per_tick`` from project tempo and sample rate."""
    from logicxkit.logic.services.regions.region_locate import samples_per_tick
    from logicxkit.logic.services.song.tempo import project_tempo

    bpm, _ = project_tempo(data)
    eff_bpm = float(bpm) if (isinstance(bpm, (int, float)) and bpm > 0) else 120.0
    sr = float(sample_rate) if sample_rate > 0 else 48000.0
    return float(samples_per_tick((60.0 / eff_bpm) * sr))


def load_gain_donor_and_table(data: bytes, *, stereo: bool) -> tuple[Any, Any]:
    """Load Logic's built-in Apple ``Utility -> Gain`` donor and parameter table."""
    from logicxkit.logic.services.mixer.plugin_library import find_donor, load_library
    from logicxkit.logic.services.mixer.plugin_params import load_tables
    from logicxkit.logic.services.mixer.slot_width import MONO, STEREO
    from logicxkit.logic.services.mixer.transplant import slot_class_version
    from logicxkit.utils.data import data_dirs

    donors = load_library(data_dirs("donors"))
    if not donors:
        raise RuntimeError("logicxkit donor library is missing built-in Apple Utility -> Gain.")
    version = slot_class_version(data)
    donor = find_donor(donors, "Gain", width=STEREO if stereo else MONO, version=version)
    tables = load_tables()
    table = tables.get((_LOGIC_GAIN_TYPE_ID, _LOGIC_GAIN_VARIANT)) or tables.get(_LOGIC_GAIN_TYPE_ID)
    if table is None:
        raise RuntimeError("logicxkit parameter table (183, 815) for Utility -> Gain is missing.")
    return donor, table


def apply_slot1_utility_gain(
    data: bytes,
    owner: int,
    gain_db: float,
    *,
    stereo: bool,
    automated_slot1_objects: set[int] | None = None,
    object_id: int | None = None,
) -> tuple[bytes, bool]:
    """Insert or update built-in Slot 1 ``Utility -> Gain`` on *owner*.

    Returns ``(updated_data, applied)``. Activates/unbypasses and patches Gain
    in place while preserving non-gain settings; never overwrites a non-Gain or
    automated Slot 1 plugin.
    """
    from logicxkit.logic.services.mixer.add_plugin import add_plugin
    from logicxkit.logic.services.mixer.plugin_params import set_by_name
    from logicxkit.logic.services.mixer.slots import set_slot_bypass
    from logicxkit.logic.services.mixer.transplant import slot_at
    from logicxkit.logic.services.stream.stream import HEADER, project_records, reassemble

    raw_val = float(gain_db)
    safe_val = raw_val if math.isfinite(raw_val) else 0.0
    clamped = max(LOGIC_GAIN_PLUGIN_MIN_DB, min(LOGIC_GAIN_PLUGIN_MAX_DB, safe_val))
    donor, table = load_gain_donor_and_table(data, stereo=stereo)
    existing = slot_at(data, owner, 1)
    if existing is None:
        updated, _meta = add_plugin(
            data,
            owner,
            donor.raw,
            at=1,
            id_offsets=donor.id_offsets,
            type_id=donor.type_id,
            settings={"Gain": round(clamped, 4)},
            table=table,
        )
        return updated, True

    info = inspect_logic_slot1_gain(
        data, owner, automated_slot1_objects=automated_slot1_objects, object_id=object_id
    )
    automated = object_id is not None and bool(automated_slot1_objects and object_id in automated_slot1_objects)
    if info is None or automated:
        return data, False

    new_payload = set_by_name(table, existing.raw[HEADER:], {"Gain": round(clamped, 4)})
    patched_rec = set_slot_bypass(existing.raw[:HEADER] + new_payload, False)
    out = [
        patched_rec
        if (r.owner == existing.owner and r.key == existing.key and r.raw == existing.raw)
        else r.raw
        for r in project_records(data)
    ]
    return reassemble(data, out), True


def set_channel_fader_db(
    data: bytes,
    owner: int,
    fader_db: float,
    *,
    ceiling_db: float = LOGIC_FADER_MAX_DB,
) -> bytes:
    """Write a continuous float fader dB value onto channel *owner*."""
    from logicxkit.logic.services.mixer.levels import fader_word, set_levels

    hi = min(LOGIC_FADER_MAX_DB, float(ceiling_db))
    val = float(fader_db) if math.isfinite(fader_db) else LOGIC_FADER_MIN_DB
    clamped = max(LOGIC_FADER_MIN_DB, min(hi, val))
    updated, _changed = set_levels(data, {owner: {"fader_fixed": fader_word(clamped)}})
    return updated


def find_clean_placeholder_oids(
    data: bytes,
    member_oids: list[int],
    *,
    track_count: int | None = None,
) -> list[int]:
    """Identify clean empty placeholder audio tracks inside a Summing Stack.

    A track is considered a reusable placeholder only if it is an ``Audio`` strip
    carrying zero audio regions, zero MIDI regions, zero automation lanes,
    zero plugin inserts, and zero sends.
    """
    from logicxkit.logic.services.midi.midi import read_midi
    from logicxkit.logic.services.mixer.binding import bound_channels, channels
    from logicxkit.logic.services.mixer.levels import read_levels
    from logicxkit.logic.services.mixer.sends import read_sends
    from logicxkit.logic.services.mixer.transplant import channel_slots
    from logicxkit.logic.services.regions.audio_regions import read_audio_regions
    from logicxkit.logic.services.regions.automation import read_automation

    chans = channels(data)
    bmap = bound_channels(data)
    lvls = read_levels(data)
    sends_map = read_sends(data)
    audio_oids = {int(r.object_id) for r in read_audio_regions(data, track_count)}
    midi_oids = {int(r.object_id) for r in read_midi(data, track_count)}
    auto_oids = {int(a.track_object) for a in read_automation(data, track_count) if a.lanes}

    placeholders: list[int] = []
    for oid in member_oids:
        ow = bmap.get(oid)
        if ow is None or ow not in chans or not chans[ow].label.startswith("Audio "):
            continue
        if bool((lvls.get(ow) or {}).get("mute", False)):
            continue
        if oid in audio_oids or oid in midi_oids or oid in auto_oids:
            continue
        if channel_slots(data, ow) or sends_map.get(ow):
            continue
        placeholders.append(oid)
    return placeholders


def reuse_audio_track(
    data: bytes,
    object_id: int,
    *,
    name: str,
    stereo: bool,
    colour: int | None = None,
) -> tuple[bytes, int]:
    """Rename, reset neutral mixer/visibility/power flags, set width, and color a placeholder."""
    from logicxkit.logic.services.arrange.environment import rename_track, set_colour
    from logicxkit.logic.services.arrange.track_flags import set_hidden, set_power
    from logicxkit.logic.services.mixer.binding import bound_channels, channels
    from logicxkit.logic.services.mixer.channel_width import with_channel_io
    from logicxkit.logic.services.mixer.levels import fader_word, set_levels

    data = rename_track(data, object_id, name)
    data = set_hidden(data, object_id, False)
    data = set_power(data, object_id, True)
    if colour is not None:
        data = set_colour(data, object_id, colour)
    owner = bound_channels(data)[object_id]
    ch = channels(data).get(owner)
    if ch is not None and bool(ch.stereo_input) != bool(stereo):
        data = with_channel_io(data, owner, stereo_input=bool(stereo))
    data, _changed = set_levels(data, {owner: {"fader_fixed": fader_word(0.0), "pan": 64}})
    return data, owner


def seed_used_media_names(data: bytes, media_dir: Path) -> set[str]:
    """Collect NFD-normalized lowercased filenames already present in *media_dir* or *ProjectData*."""
    from logicxkit.logic.services.regions.audio_regions import read_audio_files

    used: set[str] = set()
    if media_dir.is_dir():
        for child in media_dir.iterdir():
            if child.is_file():
                used.add(unicodedata.normalize("NFD", child.name).lower())
    try:
        for af in read_audio_files(data):
            if af.name:
                used.add(unicodedata.normalize("NFD", str(af.name)).lower())
    except Exception:
        pass
    return used


@dataclass(frozen=True)
class StagedLogicWav:
    """Metadata for a PCM WAV staged for ``logicxkit.add_audio_region``."""

    path: Path
    channels: int
    frames: int
    src_sr: int
    converted: bool
    clipped_peak: float = 0.0


def _is_standard_pcm_wav(path: Path, info: sf._SoundFileInfo) -> bool:
    if str(info.format).upper() != "WAV":
        return False
    if str(info.subtype).upper() not in ("PCM_16", "PCM_24"):
        return False
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
        return len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def stage_logic_wav_for_import(
    src_path: Path,
    staging_wav_dir: Path,
    *,
    target_sr: int,
    used_nfd_lc: set[str],
) -> StagedLogicWav:
    """Prepare a PCM WAV at *target_sr* with a unique NFD filename for ``add_audio_region``."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_path}")
    info = sf.info(src_path)
    if info.frames <= 0:
        raise ValueError(f"Audio file is empty (0 frames): {src_path.name}")
    if info.channels < 1 or info.channels > 2:
        raise ValueError(f"Logic Pro audio track expects mono or stereo WAV, got {info.channels} ch: {src_path.name}")
    src_sr = int(info.samplerate)

    clean_stem = "".join(c if c in _SAFE_WAV_CHARS else "_" for c in src_path.stem).strip(" .") or "Audio"
    clean_stem = clean_stem[:110].strip(" .") or "Audio"
    cand = f"{clean_stem}.wav"
    suffix = 2
    while unicodedata.normalize("NFD", cand).lower() in used_nfd_lc:
        cand = f"{clean_stem}_{suffix}.wav"
        suffix += 1
    used_nfd_lc.add(unicodedata.normalize("NFD", cand).lower())
    dst = staging_wav_dir / cand

    needs_convert = (src_sr != int(target_sr)) or not _is_standard_pcm_wav(src_path, info)
    if not needs_convert:
        shutil.copyfile(src_path, dst)
        return StagedLogicWav(dst, int(info.channels), int(info.frames), src_sr, False, 0.0)
    clip_peaks: list[float] = []
    ch, frames = convert_and_write_wav(
        src_path, dst, target_sr=int(target_sr), bit_depth=24, wav_subtype="PCM_24", clip_peaks=clip_peaks
    )
    return StagedLogicWav(dst, ch, frames, src_sr, True, max(clip_peaks, default=0.0))


def _find_listed_region_number(
    data: bytes,
    track_name: str,
    *,
    min_start: int = 0,
    prefer_last: bool = True,
    track_count: int | None = None,
) -> int:
    from logicxkit.logic.services.regions.region_locate import listed

    matches = [
        idx
        for idx, loc in enumerate(listed(data, track_count), 1)
        if loc.region.track == track_name and int(loc.region.start) >= min_start
    ]
    if not matches:
        raise RuntimeError(f"Audio region on track {track_name!r} not found after spotting.")
    return matches[-1] if prefer_last else matches[0]


def _clamp_span_to_frames(
    t_start: int,
    t_end: int,
    *,
    bar_one: int,
    spt: float,
    total_frames: int,
) -> tuple[int, int]:
    """Clamp tick span so ``round((t_start - bar_one) * spt) + round((t_end - t_start) * spt) <= total_frames``."""
    t_start = max(bar_one, t_start)
    t_end = max(t_start + 1, t_end)
    while t_end > t_start + 1 and (round((t_start - bar_one) * spt) + round((t_end - t_start) * spt) > total_frames):
        t_end -= 1
    while t_start > bar_one and (round((t_start - bar_one) * spt) + round((t_end - t_start) * spt) > total_frames):
        t_start -= 1
        t_end = max(t_start + 1, t_end - 1)
    return t_start, t_end


def _normalize_strip_spans(
    strip_res: StripSilenceResult,
    *,
    bar_one: int,
    spt: float,
    src_sr: int,
    project_sr: int,
    total_frames: int,
) -> list[tuple[int, int, int, int]]:
    """Convert sample-domain Strip Silence regions into merged non-overlapping Logic tick spans."""
    ratio = float(project_sr) / float(src_sr) if src_sr > 0 else 1.0
    max_tick = bar_one + max(1, math.floor(total_frames / spt))
    raw_spans: list[tuple[int, int, int, int]] = []
    for reg in strip_res.regions:
        s_proj = int(round(reg.start_sample * ratio))
        e_proj = int(round(reg.end_sample * ratio))
        t_start = max(bar_one, min(max_tick - 1, bar_one + int(round(s_proj / spt))))
        t_end = max(t_start + 1, min(max_tick, bar_one + int(round(e_proj / spt))))
        t_start, t_end = _clamp_span_to_frames(t_start, t_end, bar_one=bar_one, spt=spt, total_frames=total_frames)
        fi_ms = int(round((reg.fade_in_samples / float(src_sr)) * 1000.0)) if (src_sr > 0 and reg.fade_in_samples > 0) else 0
        fo_ms = int(round((reg.fade_out_samples / float(src_sr)) * 1000.0)) if (src_sr > 0 and reg.fade_out_samples > 0) else 0
        raw_spans.append((t_start, t_end, max(0, fi_ms), max(0, fo_ms)))
    merged: list[tuple[int, int, int, int]] = []
    for t_start, t_end, fi_ms, fo_ms in sorted(raw_spans):
        if merged and t_start <= merged[-1][1]:
            p_s, p_e, p_fi, _p_fo = merged[-1]
            c_s, c_e = _clamp_span_to_frames(p_s, max(p_e, t_end), bar_one=bar_one, spt=spt, total_frames=total_frames)
            merged[-1] = (c_s, c_e, p_fi, fo_ms)
        else:
            merged.append((t_start, t_end, fi_ms, fo_ms))
    return merged


_LOGIC_RG_TENTHS_AT = 48
_LOGIC_RG_WHOLE_AT = 52
_LOGIC_RG_TENTHS_MASK = 0x1F


def encode_logic_region_gain_bytes(gain_db: float) -> tuple[int, int]:
    """Encode Logic Pro Region Gain (``-30.0..+30.0 dB``, 0.1 dB steps) to ``(byte52_whole, low5_tenths)``."""
    val = 0.0 if not math.isfinite(gain_db) else float(gain_db)
    clamped = max(LOGIC_REGION_GAIN_MIN_DB, min(LOGIC_REGION_GAIN_MAX_DB, val))
    tenths = int(round(clamped * 10.0))
    whole = -(abs(tenths) // 10) if tenths < 0 else (tenths // 10)
    rem = tenths - 10 * whole
    return whole & 0xFF, rem & _LOGIC_RG_TENTHS_MASK


def decode_logic_region_gain_bytes(byte48: int, byte52: int) -> float:
    """Decode Logic Pro Region Gain in dB (0.1 dB resolution) from entry offsets ``+48`` and ``+52``."""
    whole = byte52 - 256 if byte52 > 127 else byte52
    raw5 = byte48 & _LOGIC_RG_TENTHS_MASK
    rem = raw5 - 32 if raw5 > 15 else raw5
    return round((10 * whole + rem) / 10.0, 1) + 0.0


def _song_container_payload(
    records: list[Any],
    track_count: int | None,
) -> tuple[Any, bytes]:
    from logicxkit.logic.services.arrange.tracklist import arrange_run
    from logicxkit.logic.services.regions.regions import song_container
    from logicxkit.logic.services.stream.stream import HEADER

    song = song_container(records, arrange_run(records, track_count))
    if song is None:
        raise ValueError("no song container")
    return song, records[song.end].raw[HEADER:]


def _rewrite_region_gains_at_offsets(
    data: bytes,
    offsets: list[int],
    region_gain_db: float,
    *,
    track_count: int | None = None,
) -> bytes:
    from logicxkit.logic.services.regions.regions import ENTRY
    from logicxkit.logic.services.stream.recbuild import rec
    from logicxkit.logic.services.stream.stream import project_records, reassemble
    from logicxkit.logic.services.stream.validate import require_valid

    whole_b, rem_bits = encode_logic_region_gain_bytes(region_gain_db)
    records = project_records(data)
    song, payload = _song_container_payload(records, track_count)
    buf = bytearray(payload)
    for at in offsets:
        if at < 0 or at + ENTRY > len(buf):
            raise ValueError(f"audio region entry offset {at} out of bounds")
        buf[at + _LOGIC_RG_TENTHS_AT] = (buf[at + _LOGIC_RG_TENTHS_AT] & ~_LOGIC_RG_TENTHS_MASK) | rem_bits
        buf[at + _LOGIC_RG_WHOLE_AT] = whole_b
    out = [r.raw for r in records]
    out[song.end] = rec(b"qSvE", records[song.end].raw, bytes(buf))
    result = reassemble(data, out)
    require_valid(result)
    return result


def set_logic_region_gain_db(
    data: bytes,
    number: int,
    region_gain_db: float,
    *,
    track_count: int | None = None,
) -> bytes:
    """Write Logic Pro Region Gain (0.1 dB steps, ``-30.0..+30.0 dB``) into audio region *number*."""
    from logicxkit.logic.services.regions.region_locate import located

    loc = located(data, number, track_count)
    if loc.audio is None:
        raise ValueError(f"region {number} is not an audio region")
    return _rewrite_region_gains_at_offsets(data, [loc.audio.at], region_gain_db, track_count=track_count)


def read_logic_audio_region_gains_db(
    data: bytes,
    *,
    track_count: int | None = None,
) -> list[tuple[int, str, float]]:
    """Return ``[(object_id, track_name, gain_db), ...]`` decoded directly from audio region entry bytes."""
    from logicxkit.logic.services.regions.audio_regions import read_audio_regions
    from logicxkit.logic.services.regions.regions import ENTRY
    from logicxkit.logic.services.stream.stream import project_records

    regs = read_audio_regions(data, track_count)
    if not regs:
        return []
    records = project_records(data)
    _song, payload = _song_container_payload(records, track_count)
    out: list[tuple[int, str, float]] = []
    for reg in regs:
        at = reg.at
        if at < 0 or at + ENTRY > len(payload):
            raise ValueError(f"audio region entry offset {at} out of bounds")
        gain_db = decode_logic_region_gain_bytes(
            payload[at + _LOGIC_RG_TENTHS_AT], payload[at + _LOGIC_RG_WHOLE_AT],
        )
        out.append((int(reg.object_id), str(getattr(reg, "track", "") or ""), gain_db))
    return out


def patch_track_regions_gain_db(
    data: bytes,
    track_name: str,
    region_gain_db: float,
    *,
    object_id: int | None = None,
    track_count: int | None = None,
) -> bytes:
    """Update Region Gain (0.1 dB steps) across all audio regions placed on *track_name* (or exact *object_id*)."""
    from logicxkit.logic.services.regions.audio_regions import read_audio_regions

    offsets = [
        reg.at
        for reg in read_audio_regions(data, track_count)
        if (object_id is not None and reg.object_id == object_id)
        or (object_id is None and reg.track == track_name)
    ]
    if not offsets:
        return data
    return _rewrite_region_gains_at_offsets(data, offsets, region_gain_db, track_count=track_count)


def _style_region(
    data: bytes,
    region_num: int,
    *,
    region_gain_db: float,
    colour: int | None,
    fade_in_ms: int = 0,
    fade_out_ms: int = 0,
    region_ms: int | None = None,
    track_count: int | None = None,
) -> bytes:
    from logicxkit.logic.services.regions.fades import Fade
    from logicxkit.logic.services.regions.region_edit import set_fade
    from logicxkit.logic.services.regions.region_params_write import set_colour

    if abs(region_gain_db) >= 0.05:
        data = set_logic_region_gain_db(data, region_num, region_gain_db, track_count=track_count)
    if colour is not None:
        data = set_colour(data, region_num, colour, track_count=track_count)
    if fade_in_ms > 0 or fade_out_ms > 0:
        if region_ms is not None and region_ms <= 0:
            return data
        fade = Fade(in_ms=fade_in_ms, out_ms=fade_out_ms)
        if region_ms is not None:
            fade = fade.fitted(int(region_ms))
        if fade.in_ms > 0 or fade.out_ms > 0:
            data = set_fade(data, region_num, fade, track_count=track_count, validate=False)
    return data


@dataclass(frozen=True)
class LogicRegionSpotSpec:
    """Bundled arguments for spotting and optionally Strip-Silencing a WAV onto a Logic track."""

    track_name: str
    staged_wav: Path
    media_dir: Path
    project_sr: int
    src_sr: int
    total_frames: int
    region_gain_db: float = 0.0
    colour: int | None = None
    strip_res: StripSilenceResult | None = None


def _trim_and_style_strip_span(
    data: bytes,
    spec: LogicRegionSpotSpec,
    span: tuple[int, int, int, int],
    *,
    next_start: int | None,
    spt: float,
    track_count: int | None,
) -> bytes:
    """Split (when followed by another span), frame-safely trim, and style one subclip."""
    from logicxkit.logic.services.regions.region_edit import split_region, trim_region
    from logicxkit.logic.services.regions.region_locate import located

    t_start, t_end, fi_ms, fo_ms = span
    cur_num = _find_listed_region_number(data, spec.track_name, prefer_last=True, track_count=track_count)
    if next_start is not None:
        cur_loc = located(data, cur_num, track_count)
        cur_off = cur_loc.audio.offset if cur_loc.audio else 0
        if next_start > cur_loc.region.start and cur_off + round((next_start - cur_loc.region.start) * spt) < spec.total_frames:
            data = split_region(data, cur_num, next_start, spt=spt, track_count=track_count, validate=False)
            cur_num = _find_piece_for_span(data, spec.track_name, t_start, next_start, track_count=track_count)
    piece_loc = located(data, cur_num, track_count)
    piece_off = piece_loc.audio.offset if piece_loc.audio else 0
    piece_start = int(piece_loc.region.start)
    eff_start = max(piece_start, t_start)
    t_len = max(1, t_end - eff_start)
    eff_off = piece_off + round((eff_start - piece_start) * spt)
    while t_len > 1 and eff_off + round(t_len * spt) > spec.total_frames:
        t_len -= 1
    while eff_start > piece_start and eff_off + round(t_len * spt) > spec.total_frames:
        eff_start -= 1
        eff_off = piece_off + round((eff_start - piece_start) * spt)
    data = trim_region(
        data, cur_num, start=eff_start, length=t_len, spt=spt, track_count=track_count, validate=False
    )
    reg_frames = max(1, round(t_len * spt))
    region_ms = int(math.floor((reg_frames / float(spec.project_sr)) * 1000.0))
    return _style_region(
        data,
        cur_num,
        region_gain_db=spec.region_gain_db,
        colour=spec.colour,
        fade_in_ms=fi_ms,
        fade_out_ms=fo_ms,
        region_ms=region_ms,
        track_count=track_count,
    )


def spot_and_strip_audio_region(
    data: bytes,
    spec: LogicRegionSpotSpec,
    *,
    track_count: int | None = None,
) -> tuple[bytes, int]:
    """Spot ``spec.staged_wav`` onto ``spec.track_name`` at Bar 1 and apply Strip Silence slicing.

    Returns ``(updated_data, regions_created)``.
    """
    from logicxkit.logic.services.regions.audio_write import add_audio_region
    from logicxkit.logic.services.song.events import BAR_ONE

    if spec.strip_res is not None and not spec.strip_res.regions:
        return data, 0

    data, _info = add_audio_region(
        data,
        track=spec.track_name,
        start=BAR_ONE,
        wav=spec.staged_wav,
        media_folder=spec.media_dir,
        name=spec.track_name,
        rate=spec.project_sr,
        track_count=track_count,
    )
    whole_clip = spec.strip_res is None or (
        len(spec.strip_res.regions) == 1
        and spec.strip_res.regions[0].start_sample == 0
        and spec.strip_res.regions[0].end_sample == spec.strip_res.total_samples
    )
    if whole_clip or spec.strip_res is None:
        num = _find_listed_region_number(data, spec.track_name, track_count=track_count)
        data = _style_region(data, num, region_gain_db=spec.region_gain_db, colour=spec.colour, track_count=track_count)
        return data, 1

    spt = compute_samples_per_tick(data, spec.project_sr)
    spans = _normalize_strip_spans(
        spec.strip_res,
        bar_one=BAR_ONE,
        spt=spt,
        src_sr=spec.src_sr,
        project_sr=spec.project_sr,
        total_frames=spec.total_frames,
    )
    if not spans:
        num = _find_listed_region_number(data, spec.track_name, track_count=track_count)
        data = _style_region(data, num, region_gain_db=spec.region_gain_db, colour=spec.colour, track_count=track_count)
        return data, 1

    for idx, span in enumerate(spans):
        next_start = spans[idx + 1][0] if idx + 1 < len(spans) else None
        data = _trim_and_style_strip_span(data, spec, span, next_start=next_start, spt=spt, track_count=track_count)
    return data, len(spans)


def _find_piece_for_span(
    data: bytes,
    track_name: str,
    t_start: int,
    next_start: int,
    *,
    track_count: int | None = None,
) -> int:
    from logicxkit.logic.services.regions.region_locate import listed

    best = -1
    for idx, loc in enumerate(listed(data, track_count), 1):
        if loc.region.track == track_name and int(loc.region.start) <= t_start and int(loc.region.start) < next_start:
            best = idx
    if best < 0:
        raise RuntimeError(f"Could not locate split piece on track {track_name!r} for tick {t_start}.")
    return best


def hide_and_power_off_tracks(
    data: bytes,
    object_ids: list[int],
    *,
    track_count: int | None = None,
) -> bytes:
    """Hide and power off unused template Track Stacks and empty placeholders."""
    from logicxkit.logic.services.arrange.track_flags import set_hidden, set_power

    for oid in object_ids:
        data = set_hidden(data, oid, True, track_count=track_count)
        data = set_power(data, oid, False, track_count=track_count)
    return data


def commit_logicx_bundle_atomic(
    staged_bundle: Path,
    dest_bundle: Path,
    *,
    replace_existing: bool,
) -> None:
    """Atomically replace *dest_bundle* with *staged_bundle* using same-filesystem ``os.replace``."""
    commit_project_dir_atomic(
        staged_bundle,
        dest_bundle,
        replace_existing=replace_existing,
        daw_label="Logic Pro",
        file_collision_error=IsADirectoryError,
    )


def collect_logic_assignable_folders(
    data: bytes,
    *,
    track_count: int | None = None,
) -> list[dict[str, Any]]:
    """Collect Track Stacks (Summing / Folder) or fallback Mixer Auxes for Phase 3 Fetch."""
    from logicxkit.logic.services.arrange.environment import channel_objects
    from logicxkit.logic.services.arrange.stacks import read_stacks
    from logicxkit.logic.services.mixer.binding import bound_channels, channels

    stacks = read_stacks(data, track_count)
    if stacks:
        folders: list[dict[str, Any]] = []
        for st in stacks:
            parent_id = f"stack:{st.parent}" if st.parent is not None else None
            folders.append({
                "id": f"stack:{st.object_id}",
                "name": st.name,
                "parent_id": parent_id,
                "folder_type": "RoutingFolder" if st.kind == "summing" else "BasicFolder",
                "object_id": int(st.object_id),
                "owner": int(st.owner) if st.owner is not None else None,
            })
        return folders

    # Fallback: templates without Track Stacks expose active named Aux buses
    chans = channels(data)
    bmap = bound_channels(data)
    objs = channel_objects(data)
    name_by_owner: dict[int, str] = {}
    for oid, env in objs.items():
        ow = bmap.get(oid)
        if ow is not None and env.name:
            name_by_owner[ow] = str(env.name)
    aux_folders: list[dict[str, Any]] = []
    for ow in sorted(chans):
        ch = chans[ow]
        if ch.in_use and ch.label.startswith("Aux "):
            aux_folders.append({
                "id": f"aux:{ow}",
                "name": name_by_owner.get(ow) or ch.label,
                "parent_id": None,
                "folder_type": "Aux",
                "object_id": None,
                "owner": int(ow),
            })
    return aux_folders


def apply_bus_signal_flow_to_data(
    data: bytes,
    mmap_owners: Mapping[str, int],
    mmap_oids: Mapping[str, int],
    rec_trims: Mapping[str, float],
    rec_faders: Mapping[str, float],
    *,
    apply_trim_gain: bool,
    fader_ceiling_db: float,
    auto_slot1: set[int],
) -> tuple[bytes, set[str], list[tuple[str, float, bool]], list[tuple[str, float]]]:
    """Write calibrated Slot 1 ``Utility -> Gain`` and bus faders onto active buses.

    Returns ``(updated_data, failed_bus_names, trim_log, fader_log)``. Never boosts a bus
    fader if its paired Slot 1 Trim insertion/update failed.
    """
    failed_buses: set[str] = set()
    trim_log: list[tuple[str, float, bool]] = []
    fader_log: list[tuple[str, float]] = []

    if apply_trim_gain:
        for bname, trim_db in rec_trims.items():
            owner = mmap_owners.get(bname)
            if owner is None:
                continue
            oid = mmap_oids.get(bname)
            data, applied = apply_slot1_utility_gain(
                data,
                owner,
                float(trim_db),
                stereo=True,
                automated_slot1_objects=auto_slot1,
                object_id=oid,
            )
            if not applied:
                failed_buses.add(bname)
            trim_log.append((bname, float(trim_db), applied))

    for bname, fader_db in rec_faders.items():
        if bname in failed_buses:
            continue
        owner = mmap_owners.get(bname)
        if owner is None:
            continue
        data = set_channel_fader_db(data, owner, float(fader_db), ceiling_db=fader_ceiling_db)
        fader_log.append((bname, float(fader_db)))
    return data, failed_buses, trim_log, fader_log
