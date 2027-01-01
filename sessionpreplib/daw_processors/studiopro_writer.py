"""Offline ``songlib`` media staging, clip building, Mixtool/InputFX patching, and atomic output helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import shutil

import soundfile as sf
import songlib
from songlib.constants import MIXTOOL_CLASS_ID
from songlib.lowlevel import (
    SongBuffer,
    build_mixtool_fxpreset_bytes,
    extract_xml_attr,
    find_balanced_blocks,
    format_s1_float32,
    gain_from_db,
    replace_spans,
    set_xml_attr,
    verify_song_archive,
)

from ..strip_silence import StripSilenceResult
from .audio_src import convert_and_write_wav, verify_float_wav_finite
from .project_io import (
    canonical_project_path,
    cleanup_dir_safe as cleanup_dir_safe,
    commit_project_dir_atomic,
)
from .studiopro_audit import STUDIOPRO_FADER_MAX_DB
from .studiopro_signal_flow import (
    STUDIOPRO_CLIP_GAIN_MAX_DB,
    STUDIOPRO_CLIP_GAIN_MIN_DB,
    STUDIOPRO_FADER_MIN_DB,
    STUDIOPRO_TRIM_MAX_DB,
    STUDIOPRO_TRIM_MIN_DB,
    TRIM_PLUGIN_INPUT_FX,
    inspect_studiopro_slot1_mixtool,
    normalize_studiopro_trim_plugin,
)

log = logging.getLogger(__name__)

_SAFE_WAV_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.")
_STANDARD_WAV_SUBTYPES: frozenset[str] = frozenset({"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"})
_SUBTYPE_TO_BITS: dict[str, int] = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}
_FOLDER_OPEN_RE = re.compile(r"<FolderTrack\b[^>]*>")
_ROOT_ATTRS_RE = re.compile(r"<Attributes\b[^>]*\bx:id=[\"']Root[\"'][^>]*>")
_TIMEZONE_RE = re.compile(r"<TimeZone\b[^>]*>")
_MARKER_EV_RE = re.compile(r"<MarkerEvent\b[^>]*>")
_META_LEN_RE = re.compile(r"<Attribute\b[^>]*\bid=[\"']Media:Length[\"'][^>]*>")
_UID_TAG_RE = re.compile(r"<UID\b[^>]*\bx:id=[\"']uniqueID[\"'][^>]*>")
_DEST_CONN_RE = re.compile(r"<Connection\b[^>]*\bx:id=[\"']destination[\"'][^>]*>")
_PRESETS_TAG_RE = re.compile(r"<Attributes\b[^>]*\bx:id=[\"']Presets[\"'][^>]*>")
_AUTO_PARAM_UID_RE = re.compile(r"param:///AudioMixer/(\{[0-9A-Fa-f-]+\})/")
_AUTO_ENV_URL_RE = re.compile(r"url=[\"']media:///(Envelopes/[^\"']+)[\"']")
_KEEP_FOLDER_SENTINEL_RE = re.compile(r"\s*<MediaTrack\b[^>]*name=[\"']__sp_keep_folder__[\"'][^>]*/>\r?\n?")
_VCA_CHANNEL_KINDS: frozenset[str] = frozenset({"AudioVCAChannel", "VCAChannel"})
_PROTECTED_AUTO_CHANNEL_KINDS: frozenset[str] = frozenset({
    "AudioEffectChannel",
    "FXChannel",
    "AudioOutputChannel",
    "AudioTrackChannel",
    "SynthChannel",
    "InstrumentChannel",
})
_CHANNEL_TAGS: tuple[str, ...] = (
    "AudioTrackChannel",
    "AudioGroupChannel",
    "BusChannel",
    "AudioEffectChannel",
    "FXChannel",
)


@dataclass(frozen=True)
class StagedStudioProWav:
    """Metadata for a WAV file staged into ``<Project>/Media/``."""

    rel_path: str
    staged_path: Path
    final_path: Path
    channels: int
    frames: int
    sample_rate: int
    src_sample_rate: int
    bit_depth: int
    converted: bool
    clipped_peak: float = 0.0


def _is_standard_studiopro_wav(path: Path, info: sf._SoundFileInfo) -> bool:
    if str(info.format).upper() != "WAV":
        return False
    if str(info.subtype).upper() not in _STANDARD_WAV_SUBTYPES:
        return False
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
        return len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def _resolve_converted_wav_format(src_subtype: str, target_bit_depth: int | None) -> tuple[int, str]:
    if src_subtype in ("FLOAT", "DOUBLE") or (target_bit_depth is not None and target_bit_depth >= 32):
        return 32, "FLOAT"
    if target_bit_depth == 16:
        return 16, "PCM_16"
    return 24, "PCM_24"


def _unique_media_wav_name(src_path: Path, used_names_lc: set[str]) -> str:
    clean_stem = "".join(c if c in _SAFE_WAV_CHARS else "_" for c in src_path.stem).strip(" .") or "Audio"
    clean_stem = clean_stem[:110].strip(" .") or "Audio"
    cand = f"{clean_stem}.wav"
    suffix = 2
    while cand.lower() in used_names_lc:
        cand = f"{clean_stem}_{suffix}.wav"
        suffix += 1
    used_names_lc.add(cand.lower())
    return cand


def stage_studiopro_wav(
    src_path: Path,
    staged_media_dir: Path,
    final_media_dir: Path,
    *,
    target_sr: int,
    target_bit_depth: int | None = None,
    used_names_lc: set[str],
    staged_by_src: dict[str, StagedStudioProWav],
) -> StagedStudioProWav:
    """Copy or polyphase-resample *src_path* into ``Media/`` (deduplicating N:1 references)."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_path}")
    src_key = os.path.normcase(os.path.realpath(str(src_path)))
    cached = staged_by_src.get(src_key)
    if cached is not None:
        return cached
    info = sf.info(src_path)
    if info.frames <= 0:
        raise ValueError(f"Audio file is empty (0 frames): {src_path.name}")
    if info.channels < 1 or info.channels > 2:
        raise ValueError(
            f"Fender Studio Pro audio track expects mono or stereo WAV, got {info.channels} ch: {src_path.name}"
        )
    src_sr, src_sub = int(info.samplerate), str(info.subtype).upper()
    cand = _unique_media_wav_name(src_path, used_names_lc)
    staged_media_dir.mkdir(parents=True, exist_ok=True)
    staged_dst, final_dst, rel_path = staged_media_dir / cand, final_media_dir / cand, f"Media/{cand}"

    if (src_sr == int(target_sr)) and _is_standard_studiopro_wav(src_path, info):
        if src_sub in ("FLOAT", "DOUBLE"):
            verify_float_wav_finite(src_path)
        shutil.copy2(src_path, staged_dst)
        res = StagedStudioProWav(
            rel_path=rel_path, staged_path=staged_dst, final_path=final_dst,
            channels=int(info.channels), frames=int(info.frames), sample_rate=src_sr,
            src_sample_rate=src_sr, bit_depth=_SUBTYPE_TO_BITS.get(src_sub, 24), converted=False,
        )
    else:
        out_bd, out_sub = _resolve_converted_wav_format(src_sub, target_bit_depth)
        clip_peaks: list[float] = []
        ch, frames = convert_and_write_wav(
            src_path, staged_dst, target_sr=int(target_sr), bit_depth=out_bd, wav_subtype=out_sub, clip_peaks=clip_peaks
        )
        res = StagedStudioProWav(
            rel_path=rel_path, staged_path=staged_dst, final_path=final_dst,
            channels=ch, frames=frames, sample_rate=int(target_sr), src_sample_rate=src_sr,
            bit_depth=out_bd, converted=True, clipped_peak=max(clip_peaks, default=0.0),
        )
    staged_by_src[src_key] = res
    return res


def _clamp_clip_gain_db(gain_db: float) -> float | None:
    if not math.isfinite(gain_db) or abs(gain_db) < 0.05:
        return None
    return round(max(STUDIOPRO_CLIP_GAIN_MIN_DB, min(STUDIOPRO_CLIP_GAIN_MAX_DB, float(gain_db))), 4)


def _normalize_strip_spans_seconds(
    strip_res: StripSilenceResult,
    staged: StagedStudioProWav,
) -> list[tuple[float, float, float, float]]:
    """Convert sample-domain Strip Silence regions into merged ``(start_s, end_s, fi_s, fo_s)`` spans."""
    src_sr = float(staged.src_sample_rate) if staged.src_sample_rate > 0 else float(staged.sample_rate)
    total_dur = staged.frames / float(staged.sample_rate)
    if total_dur <= 0.0:
        return []
    raw: list[tuple[float, float, float, float]] = []
    for reg in strip_res.regions:
        s_sec = max(0.0, min(total_dur, reg.start_sample / src_sr))
        e_sec = max(s_sec, min(total_dur, reg.end_sample / src_sr))
        if e_sec - s_sec < 1e-4:
            continue
        fi_s = max(0.0, reg.fade_in_samples / src_sr) if reg.fade_in_samples > 0 else 0.0
        fo_s = max(0.0, reg.fade_out_samples / src_sr) if reg.fade_out_samples > 0 else 0.0
        raw.append((s_sec, e_sec, fi_s, fo_s))
    merged: list[tuple[float, float, float, float]] = []
    for s_sec, e_sec, fi_s, fo_s in sorted(raw):
        if merged and s_sec <= merged[-1][1] + 1e-5:
            p_s, p_e, p_fi, p_fo = merged[-1]
            if e_sec > p_e:
                merged[-1] = (p_s, e_sec, p_fi, fo_s)
            elif e_sec == p_e:
                merged[-1] = (p_s, p_e, p_fi, max(p_fo, fo_s))
        else:
            merged.append((s_sec, e_sec, fi_s, fo_s))
    return merged


def build_studiopro_clip_specs(
    track_name: str,
    staged: StagedStudioProWav,
    *,
    clip_gain_db: float = 0.0,
    strip_res: StripSilenceResult | None = None,
) -> tuple[songlib.SongClipSpec, ...]:
    """Build one whole-file or multi-subclip ``SongClipSpec`` tuple for a Studio Pro audio track."""
    file_path = canonical_project_path(
        staged.final_path.parent.parent, staged.final_path.parent.name, staged.final_path.name
    ).as_posix()
    total_dur = staged.frames / float(staged.sample_rate)
    eff_gain = _clamp_clip_gain_db(clip_gain_db)

    if strip_res is not None:
        if not strip_res.regions:
            return ()
        whole = bool(strip_res.kept_whole_fallback) or (
            len(strip_res.regions) == 1
            and strip_res.regions[0].start_sample == 0
            and strip_res.regions[0].end_sample >= strip_res.total_samples
            and strip_res.regions[0].fade_in_samples == 0
            and strip_res.regions[0].fade_out_samples == 0
        )
        if not whole:
            spans = _normalize_strip_spans_seconds(strip_res, staged)
            if spans:
                multi = len(spans) > 1
                specs: list[songlib.SongClipSpec] = []
                for idx, (s_sec, e_sec, fi_s, fo_s) in enumerate(spans, 1):
                    dur = max(1e-4, e_sec - s_sec)
                    half = dur * 0.5
                    cname = f"{track_name}-{idx:02d}" if multi else track_name
                    specs.append(songlib.SongClipSpec(
                        name=cname,
                        file_path=file_path,
                        start_seconds=round(s_sec, 6),
                        length_seconds=round(dur, 6),
                        offset_seconds=round(s_sec, 6),
                        sample_rate=staged.sample_rate,
                        bit_depth=staged.bit_depth,
                        channels=staged.channels,
                        frame_count=staged.frames,
                        gain_db=eff_gain,
                        fade_in_seconds=round(min(fi_s, half), 6) if fi_s > 1e-6 else None,
                        fade_out_seconds=round(min(fo_s, half), 6) if fo_s > 1e-6 else None,
                    ))
                return tuple(specs)

    return (
        songlib.SongClipSpec(
            name=track_name,
            file_path=file_path,
            start_seconds=0.0,
            length_seconds=round(total_dur, 6),
            offset_seconds=0.0,
            sample_rate=staged.sample_rate,
            bit_depth=staged.bit_depth,
            channels=staged.channels,
            frame_count=staged.frames,
            gain_db=eff_gain,
        ),
    )


def build_mixtool_insert_spec(gain_db: float = 0.0, *, bypassed: bool = False) -> songlib.SongInsertSpec:
    """Create a calibrated PreSonus ``Mixtool`` ``SongInsertSpec`` (clamped to ``-24..+24 dB``)."""
    safe = float(gain_db) if math.isfinite(gain_db) else 0.0
    clamped = round(max(STUDIOPRO_TRIM_MIN_DB, min(STUDIOPRO_TRIM_MAX_DB, safe)), 4)
    return songlib.SongInsertSpec(
        name="Mixtool",
        class_id=MIXTOOL_CLASS_ID,
        bypassed=bypassed,
        preset_type="fxpreset",
        category="AudioEffect",
        sub_category="(Native)/Tool",
        preset_bytes=build_mixtool_fxpreset_bytes(gain_db=clamped),
    )


def clamp_studiopro_fader_db(fader_db: float, *, ceiling_db: float = STUDIOPRO_FADER_MAX_DB) -> float:
    """Clamp fader dB into Fender Studio Pro's valid ``[-144.0, +10.0]`` range."""
    hi = max(0.0, min(STUDIOPRO_FADER_MAX_DB, float(ceiling_db)))
    val = float(fader_db) if math.isfinite(fader_db) else STUDIOPRO_FADER_MIN_DB
    return round(max(STUDIOPRO_FADER_MIN_DB, min(hi, val)), 4) + 0.0


def clamp_studiopro_trim_db(trim_db: float) -> float:
    """Clamp trim dB into Fender Studio Pro's ``[-24.0, +24.0]`` InputFX / Mixtool range."""
    val = float(trim_db) if math.isfinite(trim_db) else 0.0
    return round(max(STUDIOPRO_TRIM_MIN_DB, min(STUDIOPRO_TRIM_MAX_DB, val)), 4) + 0.0


def rename_folder_tracks_by_id(song_bytes: bytes, id_to_name: Mapping[str, str]) -> bytes:
    """Surgically rename ``FolderTrack`` elements in ``Song/song.xml`` by exact ``trackID``."""
    if not id_to_name:
        return song_bytes
    buf = SongBuffer.from_bytes(song_bytes)
    if not buf.has_entry("Song/song.xml"):
        return song_bytes
    xml_text = buf.read_text("Song/song.xml")
    lookup = {k.lower(): v for k, v in id_to_name.items() if k}
    edits: list[tuple[int, int, str]] = []
    for m in _FOLDER_OPEN_RE.finditer(xml_text):
        ot = m.group(0)
        tid = (extract_xml_attr(ot, "trackID") or "").lower()
        if tid in lookup:
            edits.append((m.start(), m.end(), set_xml_attr(ot, "name", lookup[tid])))
    if not edits:
        return song_bytes
    buf.write_text("Song/song.xml", replace_spans(xml_text, edits))
    return buf.to_bytes()


def rename_channels_by_uid(song_bytes: bytes, uid_to_names: Mapping[str, tuple[str, str]]) -> bytes:
    """Surgically update ``name`` and ``label`` on mixer channels in ``Devices/audiomixer.xml`` by UID."""
    if not uid_to_names:
        return song_bytes
    buf = SongBuffer.from_bytes(song_bytes)
    if not buf.has_entry("Devices/audiomixer.xml"):
        return song_bytes
    xml_text = buf.read_text("Devices/audiomixer.xml")
    lookup = {k.lower(): v for k, v in uid_to_names.items() if k}
    edits: list[tuple[int, int, str]] = []
    for tag in _CHANNEL_TAGS:
        for s, e, ot in find_balanced_blocks(xml_text, tag):
            uid_m = _UID_TAG_RE.search(xml_text[s:e])
            ch_uid = (extract_xml_attr(uid_m.group(0), "uid") or "").lower() if uid_m else ""
            if ch_uid not in lookup:
                continue
            new_name, new_label = lookup[ch_uid]
            new_ot = set_xml_attr(set_xml_attr(ot, "name", new_name), "label", new_label)
            edits.append((s, s + len(ot), new_ot))
    if not edits:
        return song_bytes
    buf.write_text("Devices/audiomixer.xml", replace_spans(xml_text, edits))
    return buf.to_bytes()


def _protected_automation_folder_ids(song: songlib.SongSession, song_xml: str) -> set[str]:
    """Return ``FolderTrack`` IDs holding ``AutomationTrack`` lanes targeting FX/output/audio channels."""
    protected_ch_uids = {
        c.uid.lower() for c in song.channels if c.uid and c.kind in _PROTECTED_AUTO_CHANNEL_KINDS
    }
    protected: set[str] = set()
    for s, e, ot in find_balanced_blocks(song_xml, "AutomationTrack"):
        pf = extract_xml_attr(ot, "parentFolder")
        if not pf:
            continue
        targets = {m.group(1).lower() for m in _AUTO_PARAM_UID_RE.finditer(song_xml[s:e])}
        if targets & protected_ch_uids:
            protected.add(pf)
    return protected


def _inject_folder_keep_sentinels(song_bytes: bytes, folder_ids: set[str]) -> bytes:
    if not folder_ids:
        return song_bytes
    buf = SongBuffer.from_bytes(song_bytes)
    if not buf.has_entry("Song/song.xml"):
        return song_bytes
    xml_text = buf.read_text("Song/song.xml")
    idx = xml_text.rfind("</List>")
    if idx < 0:
        return song_bytes
    tags = "".join(f'\t\t\t<MediaTrack name="__sp_keep_folder__" parentFolder="{fid}"/>\r\n' for fid in sorted(folder_ids))
    buf.write_text("Song/song.xml", xml_text[:idx] + tags + xml_text[idx:])
    return buf.to_bytes()


def _cleanup_post_prune_automation(song_bytes: bytes) -> bytes:
    """Strip temporary keep-sentinels and remove ``AutomationTrack``s targeting pruned channels."""
    buf = SongBuffer.from_bytes(song_bytes)
    if not buf.has_entry("Song/song.xml"):
        return song_bytes
    xml_text = _KEEP_FOLDER_SENTINEL_RE.sub("", buf.read_text("Song/song.xml"))
    parsed = songlib.SongSession.from_bytes(song_bytes)
    live_ch_uids = {c.uid.lower() for c in parsed.channels if c.uid}
    live_folder_ids = {t.track_id for t in parsed.tracks if t.tag == "FolderTrack" and t.track_id}

    edits: list[tuple[int, int, str]] = []
    drop_env_paths: set[str] = set()
    keep_env_paths: set[str] = set()
    for s, e, ot in find_balanced_blocks(xml_text, "AutomationTrack"):
        blk = xml_text[s:e]
        targets = {m.group(1).lower() for m in _AUTO_PARAM_UID_RE.finditer(blk)}
        envs = {m.group(1) for m in _AUTO_ENV_URL_RE.finditer(blk)}
        if targets and not (targets & live_ch_uids):
            line_s = xml_text.rfind("\n", 0, s) + 1
            line_e = e + 2 if xml_text[e : e + 2] == "\r\n" else (e + 1 if xml_text[e : e + 1] == "\n" else e)
            edits.append((line_s, line_e, ""))
            drop_env_paths.update(envs)
            continue
        keep_env_paths.update(envs)
        pf = extract_xml_attr(ot, "parentFolder")
        if pf and pf not in live_folder_ids:
            edits.append((s, s + len(ot), set_xml_attr(ot, "parentFolder", None)))

    if edits:
        xml_text = replace_spans(xml_text, edits)
    buf.write_text("Song/song.xml", xml_text)
    for env_path in drop_env_paths - keep_env_paths:
        if buf.has_entry(env_path):
            buf.remove_entry(env_path)
    return buf.to_bytes()


def prune_empty_folders_buses_and_vcas_exact(song_bytes: bytes) -> tuple[bytes, int, int, int]:
    """Prune empty folders, cascading orphan buses (exact-UID safe on duplicate names), and unused VCAs."""
    song = songlib.SongSession.from_bytes(song_bytes)
    bus_chs = [c for c in song.channels if c.kind in ("AudioGroupChannel", "BusChannel") and c.uid]
    counts: dict[str, int] = {}
    for ch in bus_chs:
        key = (ch.label or ch.name or "").strip().lower()
        counts[key] = counts.get(key, 0) + 1
    sentinels: dict[str, tuple[str, str]] = {}
    originals: dict[str, tuple[str, str]] = {}
    for idx, ch in enumerate(bus_chs):
        lbl = (ch.label or ch.name or "").strip()
        if counts.get(lbl.lower(), 0) > 1 and ch.uid:
            sent = f"__sp_bus_{idx}_{ch.uid}__"
            sentinels[ch.uid.lower()] = (sent, sent)
            originals[ch.uid.lower()] = (ch.name or lbl, ch.label or lbl)
    buf0 = SongBuffer.from_bytes(song_bytes)
    protected_fids = (
        _protected_automation_folder_ids(song, buf0.read_text("Song/song.xml"))
        if buf0.has_entry("Song/song.xml")
        else set()
    )
    work_bytes = rename_channels_by_uid(song_bytes, sentinels) if sentinels else song_bytes
    work_bytes = _inject_folder_keep_sentinels(work_bytes, protected_fids)
    ed = songlib.SongSessionEditor.from_bytes(work_bytes)
    ed.prune_orphans(prune_unused_buses=True, prune_unused_vcas=True)
    res = ed.to_result(verify=False)
    cleaned = _cleanup_post_prune_automation(res.output_bytes)
    restored = rename_channels_by_uid(cleaned, originals) if originals else cleaned
    return (
        restored,
        int(res.summary.get("folders_pruned", 0)),
        int(res.summary.get("buses_pruned", 0)),
        int(res.summary.get("vcas_pruned", 0)),
    )


def prune_empty_folders_and_vcas_exact(song_bytes: bytes) -> tuple[bytes, int, int]:
    """Prune empty folders, cascading orphan buses, and unused VCAs (legacy 3-tuple wrapper)."""
    restored, folders_pruned, _buses_pruned, vcas_pruned = prune_empty_folders_buses_and_vcas_exact(song_bytes)
    return restored, folders_pruned, vcas_pruned


def retarget_channel_destinations_by_uid(
    song_bytes: bytes,
    channel_dest_map: Mapping[str, tuple[str, str]],
) -> bytes:
    """Surgically retarget ``AudioTrackChannel`` output ``Connection`` elements by exact UID."""
    if not channel_dest_map:
        return song_bytes
    buf = SongBuffer.from_bytes(song_bytes)
    if not buf.has_entry("Devices/audiomixer.xml"):
        return song_bytes
    xml_text = buf.read_text("Devices/audiomixer.xml")
    lookup = {k.lower(): v for k, v in channel_dest_map.items() if k}
    edits: list[tuple[int, int, str]] = []
    for s, e, _ot in find_balanced_blocks(xml_text, "AudioTrackChannel"):
        blk = xml_text[s:e]
        uid_m = _UID_TAG_RE.search(blk)
        ch_uid = (extract_xml_attr(uid_m.group(0), "uid") or "").lower() if uid_m else ""
        if ch_uid not in lookup:
            continue
        sends_pos = blk.find('x:id="Sends"')
        head = blk if sends_pos < 0 else blk[:sends_pos]
        conn_m = _DEST_CONN_RE.search(head)
        if conn_m is None:
            continue
        dst_uid, dst_name = lookup[ch_uid]
        new_tag = set_xml_attr(conn_m.group(0), "objectID", f"{dst_uid}/Input")
        new_tag = set_xml_attr(new_tag, "friendlyName", dst_name)
        edits.append((s + conn_m.start(), s + conn_m.end(), new_tag))
    if not edits:
        return song_bytes
    buf.write_text("Devices/audiomixer.xml", replace_spans(xml_text, edits))
    return buf.to_bytes()


def _parse_float_attr(tag: str, attr: str) -> float:
    raw = extract_xml_attr(tag, attr)
    if not raw:
        return 0.0
    try:
        val = float(raw)
        return val if math.isfinite(val) else 0.0
    except ValueError:
        return 0.0


def extend_song_length_seconds(
    song_bytes: bytes,
    min_length_seconds: float,
    *,
    tempo_bpm: float = 120.0,
) -> bytes:
    """Extend ``Song/song.xml`` (Root length, TimeZone, End marker) and ``metainfo.xml`` if shorter."""
    if not math.isfinite(min_length_seconds) or min_length_seconds <= 0.0:
        return song_bytes
    target_sec = round(float(min_length_seconds), 2)
    safe_bpm = float(tempo_bpm) if (math.isfinite(tempo_bpm) and tempo_bpm > 0.0) else 120.0
    target_beats = max(4.0, round(target_sec * safe_bpm / 60.0, 4))
    buf = SongBuffer.from_bytes(song_bytes)
    changed = False
    if buf.has_entry("Song/song.xml"):
        xml_text = buf.read_text("Song/song.xml")
        edits: list[tuple[int, int, str]] = []
        root_m = _ROOT_ATTRS_RE.search(xml_text)
        if root_m and _parse_float_attr(root_m.group(0), "length") < target_sec:
            edits.append((root_m.start(), root_m.end(), set_xml_attr(root_m.group(0), "length", f"{target_sec:g}")))
        for tz_m in _TIMEZONE_RE.finditer(xml_text):
            if _parse_float_attr(tz_m.group(0), "end") < target_sec + 16.0:
                edits.append((tz_m.start(), tz_m.end(), set_xml_attr(tz_m.group(0), "end", f"{target_sec + 16.0:g}")))
        for mk_m in _MARKER_EV_RE.finditer(xml_text):
            tag = mk_m.group(0)
            if extract_xml_attr(tag, "markerType") == "3" or (extract_xml_attr(tag, "name") or "") == "End":
                if _parse_float_attr(tag, "start") < target_beats:
                    edits.append((mk_m.start(), mk_m.end(), set_xml_attr(tag, "start", f"{target_beats:g}")))
        if edits:
            buf.write_text("Song/song.xml", replace_spans(xml_text, edits))
            changed = True
    if buf.has_entry("metainfo.xml"):
        meta_text = buf.read_text("metainfo.xml")
        meta_m = _META_LEN_RE.search(meta_text)
        if meta_m and _parse_float_attr(meta_m.group(0), "value") < target_sec:
            new_tag = set_xml_attr(meta_m.group(0), "value", f"{target_sec:g}")
            buf.write_text("metainfo.xml", replace_spans(meta_text, [(meta_m.start(), meta_m.end(), new_tag)]))
            changed = True
    return buf.to_bytes() if changed else song_bytes


def _mark_slot1_presets_dirty(buf: SongBuffer, channel_uids_lc: set[str]) -> None:
    if not channel_uids_lc or not buf.has_entry("Devices/audiomixer.xml"):
        return
    xml_text = buf.read_text("Devices/audiomixer.xml")
    edits: list[tuple[int, int, str]] = []
    for tag in _CHANNEL_TAGS:
        for s, e, _ot in find_balanced_blocks(xml_text, tag):
            blk = xml_text[s:e]
            uid_m = _UID_TAG_RE.search(blk)
            ch_uid = (extract_xml_attr(uid_m.group(0), "uid") or "").lower() if uid_m else ""
            if ch_uid not in channel_uids_lc:
                continue
            for ins_s, ins_e, ins_ot in find_balanced_blocks(blk, "Attributes"):
                if extract_xml_attr(ins_ot, "x:id") != "Inserts" or ins_ot.endswith("/>"):
                    continue
                inner_off = len(ins_ot)
                ins_inner = blk[ins_s + inner_off : ins_e]
                for fx_s, fx_e, fx_ot in find_balanced_blocks(ins_inner, "Attributes"):
                    if (extract_xml_attr(fx_ot, "name") or "").upper() != "FX01":
                        continue
                    pm = _PRESETS_TAG_RE.search(ins_inner[fx_s:fx_e])
                    if pm is not None:
                        abs_s = s + ins_s + inner_off + fx_s + pm.start()
                        abs_e = s + ins_s + inner_off + fx_s + pm.end()
                        edits.append((abs_s, abs_e, set_xml_attr(pm.group(0), "dirty", "1")))
                    break
                break
    if edits:
        buf.write_text("Devices/audiomixer.xml", replace_spans(xml_text, edits))


_PARAM_DATA_TAG_RE = re.compile(r"<Attributes\b[^>]*\bx:id=[\"']ParameterData[\"'][^>]*>")


def _patch_mixtool_fxpreset_gain_only(existing_bytes: bytes, trim_db: float) -> bytes:
    """Update only ``gain`` inside an existing Mixtool ``.fxpreset``, preserving Phase/DC/MS switches."""
    clamped = clamp_studiopro_trim_db(trim_db)
    try:
        text = existing_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return build_mixtool_fxpreset_bytes(gain_db=clamped)
    m = _PARAM_DATA_TAG_RE.search(text)
    if m is None:
        return build_mixtool_fxpreset_bytes(gain_db=clamped)
    gain_s = format_s1_float32(gain_from_db(clamped))
    new_tag = set_xml_attr(m.group(0), "gain", gain_s)
    return (text[: m.start()] + new_tag + text[m.end() :]).encode("utf-8")


def _update_existing_mixtool_presets(
    song_bytes: bytes,
    preset_updates: Mapping[str, float],
    dirty_channel_uids_lc: set[str],
) -> bytes:
    """Update existing Slot 1 ``Mixtool`` ``.fxpreset`` entries inside *song_bytes* in-place."""
    if not preset_updates:
        return song_bytes
    buf = SongBuffer.from_bytes(song_bytes)
    for preset_path, trim_db in preset_updates.items():
        if buf.has_entry(preset_path):
            existing = buf.read_bytes(preset_path)
            buf.write_bytes(preset_path, _patch_mixtool_fxpreset_gain_only(existing, trim_db))
    _mark_slot1_presets_dirty(buf, dirty_channel_uids_lc)
    return buf.to_bytes()


@dataclass
class _BusTrimStagingState:
    src_buf: SongBuffer
    editor: songlib.SongSessionEditor
    preset_updates: dict[str, float]
    claimed_presets_lc: set[str]
    dirty_mixtool_uids: set[str]
    failed_bus_names: set[str]
    trim_log: list[tuple[str, float, bool, str]]
    any_editor_ops: bool = False


def _stage_one_bus_trim(
    bname: str,
    uid: str,
    ch: songlib.SongChannel,
    trim_db: float,
    norm_trim: str,
    state: _BusTrimStagingState,
) -> None:
    if norm_trim == TRIM_PLUGIN_INPUT_FX:
        state.editor.channel_by_uid(uid).set_input_gain_db(trim_db)
        state.any_editor_ops = True
        state.trim_log.append((bname, trim_db, True, "Channel Input Trim"))
        return
    slot1 = next((ins for ins in ch.inserts if not ins.post_fader and ins.slot_index == 0), None)
    if slot1 is None:
        state.editor.channel_by_uid(uid).inject_mixtool_trim(gain_db=trim_db)
        state.any_editor_ops = True
        state.trim_log.append((bname, trim_db, True, "Mixtool"))
        return
    info = inspect_studiopro_slot1_mixtool(ch)
    ppath = slot1.preset_path or ""
    can_update = (
        info is not None
        and bool(ppath)
        and state.src_buf.has_entry(ppath)
        and ppath.lower() not in state.claimed_presets_lc
    )
    if can_update:
        state.claimed_presets_lc.add(ppath.lower())
        state.preset_updates[ppath] = trim_db
        state.dirty_mixtool_uids.add(uid.lower())
        slot_name = slot1.slot_name or "FX01"
        if slot1.bypassed:
            state.editor.channel_by_uid(uid).set_insert_bypass(slot_name, False)
            state.any_editor_ops = True
        if slot1.disabled:
            state.editor.channel_by_uid(uid).set_insert_disabled(slot_name, False)
            state.any_editor_ops = True
        state.trim_log.append((bname, trim_db, True, "Mixtool"))
    else:
        state.failed_bus_names.add(bname)
        state.trim_log.append((bname, trim_db, False, "Mixtool"))


_CHANNEL_ID_TAG_RE = re.compile(r"<UID\b[^>]*\bx:id=[\"']channelID[\"'][^>]*>")
_VOLUME_CURVE_TAG_RE = re.compile(r"<Attributes\b[^>]*\bx:id=[\"']volumeCurve[\"'][^>]*/?>")


def _patch_one_audio_event_gain(eblk: str, clamped_cg: float | None, lvl_str: str) -> str:
    vc_m = _VOLUME_CURVE_TAG_RE.search(eblk)
    if vc_m is not None:
        return eblk[: vc_m.start()] + set_xml_attr(vc_m.group(0), "level", lvl_str) + eblk[vc_m.end() :]
    if clamped_cg is None:
        return eblk
    stripped = eblk.rstrip()
    vc_elem = f'<Attributes x:id="volumeCurve" level="{lvl_str}" />'
    if stripped.endswith("/>"):
        open_hdr = re.sub(r"\s*/>$", ">", stripped)
        return f"{open_hdr}\r\n\t\t\t\t\t\t{vc_elem}\r\n\t\t\t\t\t</AudioEvent>"
    close_idx = eblk.rfind("</AudioEvent>")
    if close_idx >= 0:
        return f"{eblk[:close_idx]}\t\t\t\t\t\t{vc_elem}\r\n\t\t\t\t\t{eblk[close_idx:]}"
    return eblk


def _patch_studiopro_leaf_clip_gains(
    song_bytes: bytes,
    leaf_clip_gains: Mapping[str, float],
) -> bytes:
    """Patch ``volumeCurve/@level`` on ``AudioEvent`` elements of updated Studio Pro audio tracks."""
    if not leaf_clip_gains:
        return song_bytes
    buf = SongBuffer.from_bytes(song_bytes)
    if not buf.has_entry("Song/song.xml"):
        return song_bytes
    text = buf.read_text("Song/song.xml")
    lookup_lc = {k.lower(): v for k, v in leaf_clip_gains.items() if k}
    spans: list[tuple[int, int, str]] = []
    for s, e, ot in find_balanced_blocks(text, "MediaTrack"):
        blk = text[s:e]
        cid_m = _CHANNEL_ID_TAG_RE.search(blk)
        ch_uid = (extract_xml_attr(cid_m.group(0), "uid") or "").lower() if cid_m else ""
        tname = extract_xml_attr(ot, "name") or ""
        if ch_uid and ch_uid in lookup_lc:
            target_db = lookup_lc[ch_uid]
        elif tname in leaf_clip_gains:
            target_db = leaf_clip_gains[tname]
        else:
            continue
        clamped_cg = _clamp_clip_gain_db(target_db)
        lvl_str = format_s1_float32(gain_from_db(clamped_cg if clamped_cg is not None else 0.0))
        ev_spans: list[tuple[int, int, str]] = []
        for es, ee, _eot in find_balanced_blocks(blk, "AudioEvent"):
            eblk = blk[es:ee]
            patched_ev = _patch_one_audio_event_gain(eblk, clamped_cg, lvl_str)
            if patched_ev != eblk:
                ev_spans.append((es, ee, patched_ev))
        if ev_spans:
            spans.append((s, e, replace_spans(blk, ev_spans)))
    if not spans:
        return song_bytes
    buf.write_text("Song/song.xml", replace_spans(text, spans))
    return buf.to_bytes()


def apply_studiopro_bus_and_leaf_staging(
    song_bytes: bytes,
    song: songlib.SongSession,
    uid_by_track_name: Mapping[str, str],
    *,
    recommended_trims: Mapping[str, float],
    recommended_faders: Mapping[str, float],
    leaf_fader_updates: Mapping[str, float],
    leaf_trim_updates: Mapping[str, float] | None = None,
    leaf_clip_gains: Mapping[str, float] | None = None,
    trim_plugin: str = TRIM_PLUGIN_INPUT_FX,
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB,
) -> tuple[bytes, list[tuple[str, float, bool, str]], list[tuple[str, float]]]:
    """Apply Signal Flow bus trims, bus faders, and leaf pre-gains/faders to *song_bytes*."""
    ch_by_uid = {ch.uid.lower(): ch for ch in song.channels if ch.uid}
    norm_trim = normalize_studiopro_trim_plugin(trim_plugin)
    state = _BusTrimStagingState(
        src_buf=SongBuffer.from_bytes(song_bytes),
        editor=songlib.SongSessionEditor.from_bytes(song_bytes),
        preset_updates={},
        claimed_presets_lc=set(),
        dirty_mixtool_uids=set(),
        failed_bus_names=set(),
        trim_log=[],
    )
    fader_log: list[tuple[str, float]] = []

    for bname, raw_trim in recommended_trims.items():
        uid = uid_by_track_name.get(bname)
        ch = ch_by_uid.get(uid.lower()) if uid else None
        if uid is not None and ch is not None:
            trim_db = clamp_studiopro_trim_db(raw_trim) if apply_trim_gain else 0.0
            _stage_one_bus_trim(bname, uid, ch, trim_db, norm_trim, state)

    bus_trim_count = len(state.trim_log)
    failed_leaf_uids: set[str] = set()
    for uid, raw_trim in (leaf_trim_updates or {}).items():
        ch = ch_by_uid.get(uid.lower())
        if ch is None:
            failed_leaf_uids.add(uid)
            continue
        lkey = f"__leaf__:{uid}"
        _stage_one_bus_trim(lkey, uid, ch, clamp_studiopro_trim_db(raw_trim), norm_trim, state)
        if lkey in state.failed_bus_names:
            failed_leaf_uids.add(uid)

    for bname, raw_fader in recommended_faders.items():
        if bname in state.failed_bus_names:
            continue
        uid = uid_by_track_name.get(bname)
        if not uid:
            continue
        fdb = clamp_studiopro_fader_db(raw_fader, ceiling_db=fader_ceiling_db)
        state.editor.channel_by_uid(uid).set_volume_db(fdb)
        state.any_editor_ops = True
        fader_log.append((bname, fdb))

    for uid, raw_fader in leaf_fader_updates.items():
        if uid in failed_leaf_uids:
            continue
        fdb = clamp_studiopro_fader_db(raw_fader, ceiling_db=fader_ceiling_db)
        state.editor.channel_by_uid(uid).set_volume_db(fdb)
        state.any_editor_ops = True

    updated = state.editor.to_bytes(verify=True) if state.any_editor_ops else song_bytes
    if state.preset_updates:
        updated = _update_existing_mixtool_presets(updated, state.preset_updates, state.dirty_mixtool_uids)
    if leaf_clip_gains:
        updated = _patch_studiopro_leaf_clip_gains(updated, leaf_clip_gains)
    return updated, state.trim_log[:bus_trim_count], fader_log


def finalize_studiopro_song_bytes(song_bytes: bytes) -> bytes:
    """Reset Arrange view to Track #1 / Bar 1 (Console closed) and verify archive integrity."""
    editor = songlib.SongSessionEditor.from_bytes(song_bytes)
    editor.reset_arrange_view_top(selected_track=0, close_console=True, reset_transport=True)
    final_bytes = editor.to_bytes(verify=True)
    check = verify_song_archive(final_bytes)
    if not check.is_valid:
        preview = "; ".join(check.errors[:3]) or "archive verification failed"
        raise RuntimeError(f"Generated Fender Studio Pro .song failed validation: {preview}")
    return final_bytes


def commit_studiopro_project_atomic(
    staged_project_dir: Path,
    dest_project_dir: Path,
    *,
    replace_existing: bool = True,
) -> None:
    """Atomically publish *staged_project_dir* to *dest_project_dir* with rollback on failure."""
    commit_project_dir_atomic(
        staged_project_dir,
        dest_project_dir,
        replace_existing=replace_existing,
        daw_label="Fender Studio Pro",
    )
