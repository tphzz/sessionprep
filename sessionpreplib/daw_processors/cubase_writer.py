"""Offline ``cprlib`` media staging, event building, Pre-Gain/fader patching, and atomic output helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import shutil

from cprlib import (
    ChannelMixerPatch,
    CprColorEntry,
    CprCorruptFileError,
    CprError,
    CprNotFoundError,
    CprSession,
    OfflineAudioEventSpec,
    patch_channel_pre_gain,
    patch_channel_volume,
    patch_channels_mixer,
    patch_event_gain,
    patch_mixer_scroll,
    set_window_view,
    verify_cpr_container,
)
import soundfile as sf

from ..strip_silence import StripSilenceResult
from .audio_src import convert_and_write_wav, verify_float_wav_finite
from .project_io import (
    canonical_project_path,
    cleanup_dir_safe as cleanup_dir_safe,
    commit_project_dir_atomic,
)
from .cubase_audit import CUBASE_DEFAULT_FADER_CEILING_DB, CUBASE_FADER_MAX_DB, CUBASE_FADER_MIN_DB
from .cubase_signal_flow import (
    CUBASE_CLIP_GAIN_MAX_DB,
    CUBASE_CLIP_GAIN_MIN_DB,
    CUBASE_PRE_GAIN_MAX_DB,
    CUBASE_PRE_GAIN_MIN_DB,
)

log = logging.getLogger(__name__)

_SAFE_WAV_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.")
_STANDARD_WAV_SUBTYPES: frozenset[str] = frozenset({"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"})
_SUBTYPE_TO_FMT: dict[str, tuple[int, bool]] = {
    "PCM_16": (16, False),
    "PCM_24": (24, False),
    "PCM_32": (32, False),
    "FLOAT": (32, True),
    "DOUBLE": (64, True),
}

DEFAULT_CUBASE_PALETTE: tuple[tuple[str, int], ...] = (
    ("Color 1", 0xFFE53636),
    ("Color 2", 0xFFE57836),
    ("Color 3", 0xFFE5BA36),
    ("Color 4", 0xFFCCE536),
    ("Color 5", 0xFF8BE536),
    ("Color 6", 0xFF4AE536),
    ("Color 7", 0xFF36E565),
    ("Color 8", 0xFF36E5A7),
    ("Color 9", 0xFF36E5E5),
    ("Color 10", 0xFF36A7E5),
    ("Color 11", 0xFF3665E5),
    ("Color 12", 0xFF4A36E5),
    ("Color 13", 0xFF8B36E5),
    ("Color 14", 0xFFCC36E5),
    ("Color 15", 0xFFE536BA),
    ("Color 16", 0xFFE53678),
)


@dataclass(frozen=True)
class StagedCubaseWav:
    """Metadata for a WAV file staged into ``<Project>/Audio/``."""

    rel_path: str
    staged_path: Path
    final_path: Path
    channels: int
    frames: int
    sample_rate: int
    src_sample_rate: int
    bit_depth: int
    is_float: bool
    converted: bool
    clipped_peak: float = 0.0


def _is_standard_cubase_wav(path: Path, info: sf._SoundFileInfo) -> bool:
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


def _resolve_converted_wav_format(
    src_subtype: str,
    target_bit_depth: int | None,
    target_is_float: bool,
) -> tuple[int, str, bool]:
    if target_is_float or src_subtype in ("FLOAT", "DOUBLE"):
        if target_bit_depth == 64 and src_subtype == "DOUBLE":
            return 64, "DOUBLE", True
        return 32, "FLOAT", True
    if target_bit_depth == 16:
        return 16, "PCM_16", False
    if target_bit_depth == 32:
        return 32, "FLOAT", True
    return 24, "PCM_24", False


def _unique_audio_wav_name(src_path: Path, used_names_lc: set[str]) -> str:
    clean_stem = "".join(c if c in _SAFE_WAV_CHARS else "_" for c in src_path.stem).strip(" .") or "Audio"
    clean_stem = clean_stem[:110].strip(" .") or "Audio"
    cand = f"{clean_stem}.wav"
    suffix = 2
    while cand.lower() in used_names_lc:
        cand = f"{clean_stem}_{suffix}.wav"
        suffix += 1
    used_names_lc.add(cand.lower())
    return cand


def stage_cubase_wav(
    src_path: Path,
    staged_audio_dir: Path,
    final_audio_dir: Path,
    *,
    target_sr: int,
    target_bit_depth: int | None = None,
    target_is_float: bool = False,
    used_names_lc: set[str],
    staged_by_src: dict[str, StagedCubaseWav],
) -> StagedCubaseWav:
    """Copy or polyphase-resample *src_path* into ``Audio/`` (deduplicating N:1 references)."""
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
            f"Cubase / Nuendo audio track expects mono or stereo WAV, got {info.channels} ch: {src_path.name}"
        )
    src_sr, src_sub = int(info.samplerate), str(info.subtype).upper()
    cand = _unique_audio_wav_name(src_path, used_names_lc)
    staged_audio_dir.mkdir(parents=True, exist_ok=True)
    staged_dst, final_dst, rel_path = staged_audio_dir / cand, final_audio_dir / cand, f"Audio/{cand}"

    if src_sr == int(target_sr) and _is_standard_cubase_wav(src_path, info):
        if src_sub in ("FLOAT", "DOUBLE"):
            verify_float_wav_finite(src_path)
        shutil.copy2(src_path, staged_dst)
        bd, is_flt = _SUBTYPE_TO_FMT.get(src_sub, (24, False))
        res = StagedCubaseWav(
            rel_path=rel_path, staged_path=staged_dst, final_path=final_dst,
            channels=int(info.channels), frames=int(info.frames), sample_rate=src_sr,
            src_sample_rate=src_sr, bit_depth=bd, is_float=is_flt, converted=False,
        )
    else:
        out_bd, out_sub, out_flt = _resolve_converted_wav_format(src_sub, target_bit_depth, target_is_float)
        clip_peaks: list[float] = []
        ch, frames = convert_and_write_wav(
            src_path, staged_dst, target_sr=int(target_sr), bit_depth=out_bd, wav_subtype=out_sub, clip_peaks=clip_peaks
        )
        res = StagedCubaseWav(
            rel_path=rel_path, staged_path=staged_dst, final_path=final_dst,
            channels=ch, frames=frames, sample_rate=int(target_sr), src_sample_rate=src_sr,
            bit_depth=out_bd, is_float=out_flt, converted=True, clipped_peak=max(clip_peaks, default=0.0),
        )
    staged_by_src[src_key] = res
    return res


def clamp_cubase_clip_gain_db(gain_db: float) -> float:
    """Clamp Event Volume Clip Gain into Cubase's ``[-96.0, +24.0]`` range."""
    if not math.isfinite(gain_db) or abs(gain_db) < 0.05:
        return 0.0
    return round(max(CUBASE_CLIP_GAIN_MIN_DB, min(CUBASE_CLIP_GAIN_MAX_DB, float(gain_db))), 4) + 0.0


def clamp_cubase_pre_gain_db(trim_db: float) -> float:
    """Clamp Channel Strip Pre-Gain into ``[-48.0, +48.0]`` dB."""
    val = float(trim_db) if math.isfinite(trim_db) else 0.0
    return round(max(CUBASE_PRE_GAIN_MIN_DB, min(CUBASE_PRE_GAIN_MAX_DB, val)), 4) + 0.0


def clamp_cubase_fader_db(fader_db: float, *, ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB) -> float:
    """Clamp fader dB into Cubase's valid ``[-144.0, ceiling_db]`` range (up to ``+12.0 dB``)."""
    hi = max(0.0, min(CUBASE_FADER_MAX_DB, float(ceiling_db)))
    val = float(fader_db) if math.isfinite(fader_db) else CUBASE_FADER_MIN_DB
    return round(max(CUBASE_FADER_MIN_DB, min(hi, val)), 4) + 0.0


def _normalize_strip_spans_seconds(
    strip_res: StripSilenceResult,
    staged: StagedCubaseWav,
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


def build_cubase_event_specs(
    track_name: str,
    staged: StagedCubaseWav,
    *,
    clip_gain_db: float = 0.0,
    strip_res: StripSilenceResult | None = None,
) -> tuple[OfflineAudioEventSpec, ...]:
    """Build one whole-file or multi-subclip ``OfflineAudioEventSpec`` tuple for a Cubase audio track."""
    wav_dir_str = str(canonical_project_path(staged.final_path.parent.parent, staged.final_path.parent.name))
    total_dur = staged.frames / float(staged.sample_rate)
    eff_gain = clamp_cubase_clip_gain_db(clip_gain_db)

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
                specs: list[OfflineAudioEventSpec] = []
                for idx, (s_sec, e_sec, fi_s, fo_s) in enumerate(spans, 1):
                    dur = max(1e-4, e_sec - s_sec)
                    half = dur * 0.5
                    ev_name = f"{track_name}-{idx:02d}" if multi else track_name
                    specs.append(OfflineAudioEventSpec(
                        wav_path=staged.staged_path,
                        clip_name=staged.staged_path.stem,
                        event_name=ev_name,
                        start_sec=round(s_sec, 6),
                        length_sec=round(dur, 6),
                        offset_sec=round(s_sec, 6),
                        gain_db=eff_gain,
                        fade_in_ms=round(min(fi_s, half) * 1000.0, 4) if fi_s > 1e-6 else None,
                        fade_out_ms=round(min(fo_s, half) * 1000.0, 4) if fo_s > 1e-6 else None,
                        frames=staged.frames,
                        sample_rate=float(staged.sample_rate),
                        bit_depth=staged.bit_depth,
                        channels=staged.channels,
                        wav_dir=wav_dir_str,
                    ))
                return tuple(specs)

    return (
        OfflineAudioEventSpec(
            wav_path=staged.staged_path,
            clip_name=staged.staged_path.stem,
            event_name=track_name,
            start_sec=0.0,
            length_sec=round(total_dur, 6),
            offset_sec=0.0,
            gain_db=eff_gain,
            frames=staged.frames,
            sample_rate=float(staged.sample_rate),
            bit_depth=staged.bit_depth,
            channels=staged.channels,
            wav_dir=wav_dir_str,
        ),
    )


def rgb_hex_to_argb_u32(rgb_hex: str) -> int | None:
    """Convert ``#RRGGBB`` (or ``#AARRGGBB``) into a Cubase ``0xFFRRGGBB`` u32 color integer."""
    s = (rgb_hex or "").strip().lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) != 6 or not all(c in "0123456789abcdefABCDEF" for c in s):
        return None
    return 0xFF000000 | int(s, 16)


def _rgb_tuple(rgb_hex: str) -> tuple[int, int, int] | None:
    u32 = rgb_hex_to_argb_u32(rgb_hex)
    if u32 is None:
        return None
    return (u32 >> 16) & 0xFF, (u32 >> 8) & 0xFF, u32 & 0xFF


def nearest_cubase_color_index(rgb_hex: str | None, palette: Sequence[CprColorEntry]) -> int | None:
    """Return the nearest ``UColorSet`` palette slot index for *rgb_hex* (Euclidean RGB distance)."""
    if not rgb_hex or not palette:
        return None
    target = _rgb_tuple(rgb_hex)
    if target is None:
        return None
    tr, tg, tb = target
    best_idx: int | None = None
    best_dist = 10**9
    for entry in palette:
        rgb = _rgb_tuple(entry.rgb_hex)
        if rgb is None:
            continue
        dr, dg, db = tr - rgb[0], tg - rgb[1], tb - rgb[2]
        dist = dr * dr + dg * dg + db * db
        if dist < best_dist:
            best_dist = dist
            best_idx = entry.index
    return best_idx


def _collect_cubase_mixer_updates(
    channel_index_by_name: Mapping[str, int],
    raw_name_by_index: Mapping[int, str],
    recommended_trims: Mapping[str, float],
    recommended_faders: Mapping[str, float],
    leaf_fader_updates: Mapping[int, float],
    *,
    apply_trim_gain: bool,
    fader_ceiling_db: float,
    cur_map: Mapping[int, tuple[float | None, float | None]],
) -> tuple[
    list[tuple[str, int, str, float, bool]],
    list[tuple[str, int, str, float, bool]],
    list[tuple[int, str, float]],
]:
    trim_ops: list[tuple[str, int, str, float, bool]] = []
    for bname, raw_trim in recommended_trims.items():
        ch_idx = channel_index_by_name.get(bname)
        raw_name = raw_name_by_index.get(ch_idx) if ch_idx is not None else None
        if ch_idx is None or not raw_name:
            continue
        trim_db = clamp_cubase_pre_gain_db(raw_trim) if apply_trim_gain else 0.0
        cur_pre = cur_map.get(ch_idx, (None, None))[0]
        cur_pre_val = 0.0 if cur_pre is None else float(cur_pre)
        needs_write = not (ch_idx in cur_map and math.isfinite(cur_pre_val) and abs(trim_db - cur_pre_val) < 1e-4)
        trim_ops.append((bname, ch_idx, raw_name, trim_db, needs_write))

    bus_fader_ops: list[tuple[str, int, str, float, bool]] = []
    for bname, raw_fader in recommended_faders.items():
        ch_idx = channel_index_by_name.get(bname)
        raw_name = raw_name_by_index.get(ch_idx) if ch_idx is not None else None
        if ch_idx is None or not raw_name:
            continue
        fdb = clamp_cubase_fader_db(raw_fader, ceiling_db=fader_ceiling_db)
        cur_vol = cur_map.get(ch_idx, (None, None))[1]
        needs_write = cur_vol is None or not math.isfinite(cur_vol) or abs(fdb - float(cur_vol)) >= 1e-4
        bus_fader_ops.append((bname, ch_idx, raw_name, fdb, needs_write))

    leaf_ops: list[tuple[int, str, float]] = []
    for ch_idx, raw_fader in leaf_fader_updates.items():
        raw_name = raw_name_by_index.get(ch_idx)
        if not raw_name:
            continue
        fdb = clamp_cubase_fader_db(raw_fader, ceiling_db=fader_ceiling_db)
        cur_vol = cur_map.get(ch_idx, (None, None))[1]
        if cur_vol is None or not math.isfinite(cur_vol) or abs(fdb - float(cur_vol)) >= 1e-4:
            leaf_ops.append((ch_idx, raw_name, fdb))

    return trim_ops, bus_fader_ops, leaf_ops


def _try_batch_cubase_mixer_patches(
    data: bytes,
    trim_ops: Sequence[tuple[str, int, str, float, bool]],
    bus_fader_ops: Sequence[tuple[str, int, str, float, bool]],
    leaf_ops: Sequence[tuple[int, str, float]],
) -> bytes | None:
    """Apply all mixer scalar writes in one ``cprlib.patch_channels_mixer`` pass."""
    by_idx: dict[int, tuple[str, float | None, float | None]] = {}
    for _bname, ch_idx, raw_name, trim_db, needs_write in trim_ops:
        if needs_write:
            by_idx[ch_idx] = (raw_name, trim_db, None)
    for _bname, ch_idx, raw_name, fdb, needs_write in bus_fader_ops:
        if needs_write:
            prev = by_idx.get(ch_idx)
            by_idx[ch_idx] = (raw_name, prev[1] if prev else None, fdb)
    for ch_idx, raw_name, fdb in leaf_ops:
        prev = by_idx.get(ch_idx)
        by_idx[ch_idx] = (raw_name, prev[1] if prev else None, fdb)
    if not by_idx:
        return data
    patches = [
        ChannelMixerPatch(channel_name=raw_name, channel_index=ch_idx, pre_gain_db=pre_db, volume_db=vol_db)
        for ch_idx, (raw_name, pre_db, vol_db) in by_idx.items()
    ]
    try:
        return bytes(patch_channels_mixer(data, patches))
    except Exception as exc:
        log.debug("Batch Cubase mixer patch fell back to per-channel patching: %s", exc)
        return None


def _patch_cubase_leaf_clip_gains(
    data: bytes,
    leaf_event_gains: Sequence[tuple[str, int | None, int, float]],
) -> bytes:
    """Patch Event Volume Clip Gain across all placed events of updated v13 Cubase audio tracks."""
    out = data
    for track_name, track_index, clip_count, gain_db in leaf_event_gains:
        clamped = clamp_cubase_clip_gain_db(gain_db)
        for ev_idx in range(max(0, int(clip_count))):
            try:
                out = patch_event_gain(out, track_name, ev_idx, clamped, track_index=track_index)
            except Exception as exc:
                log.warning("Could not update Event Volume on Cubase track '%s' event %d: %s", track_name, ev_idx, exc)
                break
    return out


def apply_cubase_bus_and_leaf_staging(
    cpr_bytes: bytes,
    *,
    channel_index_by_name: Mapping[str, int],
    raw_name_by_index: Mapping[int, str],
    recommended_trims: Mapping[str, float],
    recommended_faders: Mapping[str, float],
    leaf_fader_updates: Mapping[int, float],
    leaf_trim_updates: Mapping[int, float] | None = None,
    leaf_event_gains: Sequence[tuple[str, int | None, int, float]] = (),
    apply_trim_gain: bool = True,
    fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB,
    current_channels: Mapping[int, tuple[float | None, float | None]] | None = None,
) -> tuple[bytes, list[tuple[str, float, bool, str]], list[tuple[str, float]]]:
    """Apply Signal Flow bus Pre-Gain, bus faders, and leaf pre-gains/faders in-place."""
    trim_ops, bus_fader_ops, leaf_ops = _collect_cubase_mixer_updates(
        channel_index_by_name, raw_name_by_index, recommended_trims, recommended_faders, leaf_fader_updates,
        apply_trim_gain=apply_trim_gain, fader_ceiling_db=fader_ceiling_db, cur_map=current_channels or {},
    )
    for ch_idx, raw_trim in (leaf_trim_updates or {}).items():
        rn = raw_name_by_index.get(ch_idx)
        if rn:
            trim_ops.append((rn, ch_idx, rn, clamp_cubase_pre_gain_db(raw_trim), True))
    batched = _try_batch_cubase_mixer_patches(cpr_bytes, trim_ops, bus_fader_ops, leaf_ops)
    if batched is not None:
        if leaf_event_gains:
            batched = _patch_cubase_leaf_clip_gains(batched, leaf_event_gains)
        trim_log = [(bname, trim_db, True, "Channel Pre-Gain") for bname, _i, _rn, trim_db, _nw in trim_ops if bname in recommended_trims]
        fader_log = [(bname, fdb) for bname, _i, _rn, fdb, _nw in bus_fader_ops]
        return batched, trim_log, fader_log

    data = cpr_bytes
    trim_log = []
    fader_log = []
    failed_buses: set[str] = set()
    failed_leaf_idxs: set[int] = set()
    for bname, ch_idx, raw_name, trim_db, needs_write in trim_ops:
        is_bus = bname in recommended_trims
        if not needs_write:
            if is_bus:
                trim_log.append((bname, trim_db, True, "Channel Pre-Gain"))
            continue
        try:
            data = patch_channel_pre_gain(data, raw_name, trim_db, channel_index=ch_idx)
            if is_bus:
                trim_log.append((bname, trim_db, True, "Channel Pre-Gain"))
        except Exception as exc:
            log.warning("Could not patch Pre-Gain on Cubase channel '%s' (idx %d): %s", bname, ch_idx, exc)
            if is_bus:
                failed_buses.add(bname)
                trim_log.append((bname, trim_db, False, "Channel Pre-Gain"))
            else:
                failed_leaf_idxs.add(ch_idx)
    for bname, ch_idx, raw_name, fdb, needs_write in bus_fader_ops:
        if bname in failed_buses:
            continue
        if needs_write:
            data = patch_channel_volume(data, raw_name, fdb, channel_index=ch_idx)
        fader_log.append((bname, fdb))
    for ch_idx, raw_name, fdb in leaf_ops:
        if ch_idx in failed_leaf_idxs:
            continue
        data = patch_channel_volume(data, raw_name, fdb, channel_index=ch_idx)
    if leaf_event_gains:
        data = _patch_cubase_leaf_clip_gains(data, leaf_event_gains)
    return data, trim_log, fader_log


def _reset_mixer_scroll_best_effort(cpr_bytes: bytes) -> bytes:
    """Best-effort MixConsole horizontal & vertical scroll reset when full window-view patching is unavailable."""
    try:
        return patch_mixer_scroll(cpr_bytes, horizontal_scroll=0, vertical_scroll=0)
    except CprCorruptFileError as mx_exc:
        log.warning("Skipping Cubase MixConsole scroll reset due to non-standard Devices data: %s", mx_exc)
    except CprError as mx_exc:
        log.debug("Skipping Cubase MixConsole scroll reset: %s", mx_exc)
    return cpr_bytes


def finalize_cubase_cpr_bytes(cpr_bytes: bytes) -> bytes:
    """Reset Project Window & MixConsole view (closed, leftmost scroll) and validate container + session parse."""
    out = cpr_bytes
    try:
        out = set_window_view(
            out,
            view="project",
            vertical_scroll=0,
            zoom_left=0.0,
            deselect_tracks=True,
            close_mixer=True,
            mixer_horizontal_scroll=0,
            mixer_vertical_scroll=0,
        )
    except CprCorruptFileError as exc:
        log.warning("Skipping Cubase window-view reset due to non-standard layout data: %s", exc)
        out = _reset_mixer_scroll_best_effort(out)
    except CprNotFoundError as exc:
        if "Zoom Left" in str(exc):
            log.debug("Primary Cubase window-view reset fell back without zoom_left: %s", exc)
            try:
                out = set_window_view(
                    out,
                    view="project",
                    vertical_scroll=0,
                    zoom_left=None,
                    deselect_tracks=True,
                    close_mixer=True,
                    mixer_horizontal_scroll=0,
                    mixer_vertical_scroll=0,
                )
            except CprCorruptFileError as exc2:
                log.warning("Skipping Cubase window-view reset due to non-standard layout data: %s", exc2)
                out = _reset_mixer_scroll_best_effort(out)
            except CprError as exc2:
                log.debug("Skipping Cubase window-view reset after zoom_left fallback: %s", exc2)
                out = _reset_mixer_scroll_best_effort(out)
        else:
            log.debug("Skipping Cubase window-view reset (template lacks WindowLayouts): %s", exc)
            out = _reset_mixer_scroll_best_effort(out)
    except CprError as exc:
        log.debug("Skipping Cubase window-view reset: %s", exc)
        out = _reset_mixer_scroll_best_effort(out)
    check = verify_cpr_container(out, allow_legacy=False)
    if not check.ok:
        preview = "; ".join(check.errors[:3]) or "container verification failed"
        raise RuntimeError(f"Generated Cubase / Nuendo .cpr failed validation: {preview}")
    CprSession.from_bytes(out, allow_legacy=False)
    return out


def commit_cubase_project_atomic(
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
        daw_label="Cubase / Nuendo",
    )
