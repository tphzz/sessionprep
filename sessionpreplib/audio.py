from __future__ import annotations

import fnmatch
import math
import os
import re
import sys
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from typing import Any

import numpy as np
import soundfile as sf

from .models import TrackContext
from .paths import DEFAULT_STEREO_WINDOW_MS
from .chunks import chunk_ids as _chunk_ids


# Supported audio file extensions (lowercase, with leading dot)
AUDIO_EXTENSIONS = ('.wav', '.aif', '.aiff')


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

AES17_OFFSET = 10.0 * math.log10(2.0)  # dB offset: 20 * log10(sqrt(2)) ≈ 3.010299956639812
NOISE_FLOOR_PEAK_DB = -70.0
TIE_BREAK_EPS_DB = 1e-9
INACTIVE_NORMALIZATION_CLASSIFICATIONS = frozenset(
    {"Skip", "Silent", "Noise Floor", "Error", "Unknown"}
)


def migrate_legacy_override(value: str | None) -> str | None:
    """Map legacy v7 classification_override values to Peak-Capped RMS modes.

    ``"Transient"`` -> ``"Peak"``, ``"Sustained"`` -> ``None`` (Auto),
    ``"Skip"`` -> ``"Skip"``; current modes ``"Peak"``, ``"RMS"``, ``None`` pass through.
    """
    if value is None or value == "" or value == "Auto":
        return None
    if value == "Transient":
        return "Peak"
    if value == "Sustained":
        return None
    if value in ("Peak", "RMS", "Skip"):
        return value
    return None


def legacy_patterns_to_regex(raw: str | list[str] | None) -> str:
    """Translate legacy substring/glob/suffix tokens into a single regex string."""
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    parts: list[str] = []
    for item in raw:
        tok = str(item).strip()
        if not tok:
            continue
        if "*" in tok or "?" in tok:
            translated = fnmatch.translate(tok)
            parts.append(rf"\A{translated}" if not translated.startswith(r"\A") else translated)
        elif tok.endswith("$") and len(tok) > 1:
            parts.append(rf"\A{re.escape(tok[:-1])}(?:\.(?:wav|aiff?))?\Z")
        else:
            parts.append(re.escape(tok))
    return "|".join(parts)


def parse_rms_anchor_override(
    override: str | None,
    default_mode: str = "percentile",
    default_percentile: float = 95.0,
) -> tuple[str, float]:
    """Safely resolve a per-track ``rms_anchor_override`` string to ``(mode, percentile)``."""
    if not isinstance(override, str) or not override.strip():
        return default_mode, float(default_percentile)
    token = override.strip().lower()
    if token == "max":
        return "max", float(default_percentile)
    if token.startswith("p") and len(token) > 1:
        try:
            pct = float(token[1:])
        except ValueError:
            return default_mode, float(default_percentile)
        if math.isfinite(pct) and 0.0 < pct <= 100.0:
            return "percentile", pct
    return default_mode, float(default_percentile)


def compute_peak_capped_gain(
    peak_db: float,
    rms_db: float,
    target_peak_db: float,
    target_rms_db: float,
    *,
    max_gain_db: float = 24.0,
    mode: str = "Auto",
) -> tuple[str, float, bool]:
    """Pure Peak-Capped RMS gain decision shared by track and bus staging.

    Returns ``(governing, clamped_gain_db, boost_clamped)`` where *governing* is
    ``"Peak"``, ``"RMS"``, ``"NoiseFloor"``, or ``"Silent"``.
    """
    if not math.isfinite(peak_db):
        return "Silent", 0.0, False
    if peak_db <= NOISE_FLOOR_PEAK_DB or (mode != "Peak" and not math.isfinite(rms_db)):
        return "NoiseFloor", 0.0, False
    g_pk = target_peak_db - peak_db
    g_rms = target_rms_db - rms_db if math.isfinite(rms_db) else g_pk
    if mode == "Peak":
        governing, raw = "Peak", g_pk
    elif mode == "RMS":
        governing, raw = "RMS", g_rms
    elif g_pk <= g_rms + TIE_BREAK_EPS_DB:
        governing, raw = "Peak", g_pk
    else:
        governing, raw = "RMS", g_rms
    cap = float(max_gain_db)
    return governing, min(raw, cap), raw > cap


def db_to_linear(db: float) -> float:
    return 10 ** (db / 20.0)


def linear_to_db(linear: float) -> float:
    if linear <= 0:
        return float(-np.inf)
    return float(20 * np.log10(linear))


def dbfs_offset(config: dict) -> float:
    """Return the dBFS offset for the configured convention.

    Standard → 0.0; AES17 → +3.0103 dB.
    """
    return AES17_OFFSET if config.get("dbfs_convention") == "aes17" else 0.0


def format_duration(samples: int, samplerate: int) -> str:
    if samplerate <= 0:
        return "00:00.000"
    seconds = samples / samplerate
    m = int(seconds // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{m:02d}:{s:02d}.{ms:03d}"


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

_SUBTYPE_MAP = {
    'PCM_16': '16-bit',
    'PCM_24': '24-bit',
    'PCM_32': '32-bit',
    'FLOAT': '32-bit Float',
    'DOUBLE': '64-bit Float',
}


if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [(key, ctypes.c_int64) for key in
                    ("creation", "access", "write", "change")] + [("attributes", wintypes.DWORD)]


class SourceChangedError(ValueError):
    """A source no longer matches the audio being read or its saved analysis."""


def file_revision(path: str, stat: os.stat_result, *, allow_digest: bool = True) -> str | None:
    """Detect replacements and rewrites that preserve the WAV size and mtime."""
    if sys.platform == "win32":
        with open(path, "rb") as stream:
            info = _FileBasicInfo()
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            if ctypes.windll.kernel32.GetFileInformationByHandleEx(
                    handle, 0, ctypes.byref(info), ctypes.sizeof(info)) and info.change:
                changed = info.change
            else:
                # Some remote filesystems provide no change timestamp.
                return file_digest(stream, "sha256").hexdigest() if allow_digest else None
    else:
        changed = stat.st_ctime_ns
    return f"{stat.st_dev}:{stat.st_ino}:{changed}"


def sample_digest(data: np.ndarray) -> str:
    """Identify both the sample values and their channel interpretation."""
    pcm = np.ascontiguousarray(data)
    return f"{pcm.dtype.str}:{pcm.shape}:{sha256(pcm).hexdigest()}"


def discover_track(filepath: str) -> TrackContext:
    """Read audio file metadata without loading audio data.

    Returns a TrackContext with filename, filepath, channels, samplerate,
    total_samples, bitdepth, subtype, duration_sec populated.
    ``audio_data`` is left as ``None``.
    """
    stat = os.stat(filepath)
    info = sf.info(filepath)
    return TrackContext(
        filename=os.path.basename(filepath),
        filepath=filepath,
        audio_data=None,
        samplerate=info.samplerate,
        channels=info.channels,
        total_samples=info.frames,
        bitdepth=_SUBTYPE_MAP.get(info.subtype, info.subtype),
        subtype=info.subtype,
        duration_sec=info.duration,
        source_file_signature=(stat.st_size, stat.st_mtime_ns),
        source_file_revision=file_revision(filepath, stat, allow_digest=False),
    )


def load_track(filepath: str) -> TrackContext:
    """Read an audio file (WAV/AIFF) and return a fully populated TrackContext."""
    stat = os.stat(filepath)
    revision = file_revision(filepath, stat)
    signature = (stat.st_size, stat.st_mtime_ns)
    try:
        with sf.SoundFile(filepath) as stream:
            samplerate, subtype = stream.samplerate, stream.subtype
            data = stream.read(dtype='float64')
    finally:
        # A replacement can make the decoder fail before it returns any samples.
        latest = os.stat(filepath)
        if signature != (latest.st_size, latest.st_mtime_ns) or revision != file_revision(filepath, latest):
            raise SourceChangedError("Source changed while it was being read. Reanalyze this source.")
    channels = 1 if data.ndim == 1 else data.shape[1]
    try:
        cids = _chunk_ids(filepath)
    except (ValueError, OSError):
        cids = []
    return TrackContext(
        filename=os.path.basename(filepath),
        filepath=filepath,
        audio_data=data,
        samplerate=samplerate,
        channels=channels,
        total_samples=len(data),
        bitdepth=_SUBTYPE_MAP.get(subtype, subtype),
        subtype=subtype,
        duration_sec=len(data) / samplerate,
        chunk_ids=cids,
        source_file_signature=signature,
        source_file_revision=revision,
        source_sample_digest=sample_digest(data),
    )


def discover_audio_files(
    root_dir: str,
    recursive: bool = False,
    skip_folders: set[str] | None = None,
) -> list[str]:
    """Return a sorted list of audio file paths relative to *root_dir*.

    When *recursive* is ``False``, returns bare filenames (flat listing).
    When ``True``, walks subdirectories (symlinks are **not** followed)
    and returns forward-slash–separated relative paths such as
    ``"drums/01_Kick.wav"``.

    Directories whose name appears in *skip_folders* are pruned from the
    walk (e.g. ``{"sp_01_tracklayout", "sp_02_prepared"}``).
    """
    from .utils import protools_sort_key

    skip = skip_folders or set()
    result: list[str] = []

    if not recursive:
        for fname in os.listdir(root_dir):
            if fname.lower().endswith(AUDIO_EXTENSIONS):
                result.append(fname)
    else:
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
            # Prune skipped directories in-place so os.walk won't descend
            dirnames[:] = [
                d for d in dirnames if d not in skip
            ]
            for fname in filenames:
                if fname.lower().endswith(AUDIO_EXTENSIONS):
                    rel = os.path.relpath(
                        os.path.join(dirpath, fname), root_dir)
                    # Normalise to forward slashes for cross-platform keys
                    result.append(rel.replace("\\", "/"))

    result.sort(key=protools_sort_key)
    return result


def write_track(track: TrackContext, output_path: str) -> None:
    """Write track audio_data to WAV, preserving original subtype."""
    sf.write(output_path, track.audio_data, track.samplerate, subtype=track.subtype)


# ---------------------------------------------------------------------------
# Cached helpers — expensive computations stored on TrackContext._cache
# ---------------------------------------------------------------------------

def get_peak(track: TrackContext) -> float:
    """Peak linear amplitude. Cached."""
    if "peak_linear" not in track._cache:
        if track.audio_data is not None and track.audio_data.size > 0:
            track._cache["peak_linear"] = float(np.max(np.abs(track.audio_data)))
        else:
            track._cache["peak_linear"] = 0.0
    return track._cache["peak_linear"]


def get_peak_db(track: TrackContext) -> float:
    """Peak in dBFS. Cached."""
    if "peak_db" not in track._cache:
        track._cache["peak_db"] = linear_to_db(get_peak(track))
    return track._cache["peak_db"]


def is_silent(track: TrackContext) -> bool:
    """True if the file is absolute silence (peak == 0)."""
    peak = get_peak(track)
    validate_analysis_level(peak, track.total_samples)
    return peak == 0.0


def validate_analysis_level(peak: float, samples: int) -> None:
    """Require finite samples and room to square windowed spectral sums in DOUBLE."""
    if not math.isfinite(peak):
        raise ValueError("Source contains non-finite samples")
    if samples and peak > math.sqrt(np.finfo(np.float64).max) / samples:
        raise ValueError("Source level exceeds the finite range for analysis. Lower the source level.")


def squared_sample_prefix(samples: np.ndarray) -> np.ndarray:
    """Cumulative channel energy with a zero prefix for arbitrary RMS windows."""
    prefix = np.empty(len(samples) + 1, dtype=np.float64)
    prefix[0] = 0
    np.square(samples, dtype=np.float64, out=prefix[1:])
    np.cumsum(prefix[1:], out=prefix[1:])
    return prefix


def max_momentary_rms(prefixes: list[np.ndarray], window: int) -> tuple[int, float, float]:
    """Center sample, dBFS and linear maximum of the channel-averaged RMS."""
    if not prefixes or window <= 0 or len(prefixes[0]) < 2:
        return -1, float("-inf"), 0.0
    window = min(window, len(prefixes[0]) - 1)
    energy = (prefixes[0][window:] - prefixes[0][:-window]) / len(prefixes)
    for prefix in prefixes[1:]:
        energy += (prefix[window:] - prefix[:-window]) / len(prefixes)
    start = int(np.argmax(energy))
    rms = float(np.sqrt(energy[start] / window))
    return start + window // 2, 20 * np.log10(rms) if rms else float("-inf"), rms


def block_window_sums(power: np.ndarray, window_samples: int) -> np.ndarray:
    """Sliding window sums via block-wise suffix+prefix accumulation (no cumsum cancellation)."""
    if window_samples < 1:
        raise ValueError(f"window_samples must be >= 1, got {window_samples}")
    if len(power) <= window_samples:
        return np.array([float(np.sum(power, dtype=np.float64))], dtype=np.float64)
    count = len(power) - window_samples + 1
    out = np.empty(count, dtype=np.float64)
    batch = window_samples * max(1, 65536 // window_samples)
    for start in range(0, count, batch):
        chunk = power[start:start + batch + window_samples]
        padding = -len(chunk) % window_samples
        blocks = (np.pad(chunk, (0, padding)) if padding else chunk).reshape(-1, window_samples)
        sums = np.cumsum(blocks[:, ::-1], axis=1, dtype=np.float64)[:, ::-1]
        sums[:-1, 1:] += np.cumsum(blocks[1:, :-1], axis=1, dtype=np.float64)
        end = min(start + batch, count)
        out[start:end] = sums.ravel()[:end - start]
    return out


def get_rms_window_means(
    track: TrackContext,
    window_ms: int,
    stereo_mode: str,
) -> np.ndarray:
    """Momentary unweighted RMS window means via cancellation-free block sums. Cached."""
    key = f"rms_window_means_{window_ms}_{stereo_mode}"
    if key not in track._cache:
        data = track.audio_data
        assert data is not None
        samplerate = track.samplerate

        f64 = np.asarray(data, dtype=np.float64)
        if f64.ndim > 1 and f64.shape[1] > 1:
            if stereo_mode == "sum":
                squared = np.einsum("ij,ij->i", f64, f64)
            else:  # avg
                squared = np.einsum("ij,ij->i", f64, f64) / f64.shape[1]
        else:
            flat = f64.reshape(-1)
            squared = np.square(flat)

        window_samples = max(1, round(window_ms * samplerate / 1000))

        if len(squared) <= window_samples:
            window_means = np.array([float(np.mean(squared))], dtype=np.float64) if squared.size else np.zeros(0, dtype=np.float64)
        else:
            window_means = block_window_sums(squared, window_samples) / window_samples

        track._cache[key] = window_means
        track._cache[f"window_samples_{window_ms}"] = window_samples
    return track._cache[key]


def get_window_samples(track: TrackContext, window_ms: int) -> int:
    """Number of samples per RMS window. Cached as side-effect of get_rms_window_means."""
    key = f"window_samples_{window_ms}"
    if key not in track._cache:
        track._cache[key] = max(1, round(window_ms * track.samplerate / 1000))
    return track._cache[key]


def get_gated_rms_data(
    track: TrackContext,
    window_ms: int,
    stereo_mode: str,
    gate_relative_db: float,
) -> dict[str, Any]:
    """Gated RMS analysis data. Returns active_means, active_mask, max_window_db, window_means."""
    key = f"gated_rms_{window_ms}_{stereo_mode}_{gate_relative_db}"
    if key not in track._cache:
        window_means = get_rms_window_means(track, window_ms, stereo_mode)
        if window_means.size and not np.all(np.isfinite(window_means)):
            raise ValueError("Source contains non-finite samples")
        max_mean = float(np.max(window_means)) if window_means.size else 0.0
        if max_mean <= 0.0:
            track._cache[key] = {
                "active_means": np.zeros(0, dtype=np.float64),
                "active_mask": np.zeros(window_means.shape, dtype=bool),
                "max_window_db": float("-inf"),
                "window_means": window_means,
            }
            return track._cache[key]
        floor = np.finfo(np.float64).tiny
        positive = window_means > 0.0
        window_rms_db = np.where(
            positive, 10.0 * np.log10(np.maximum(window_means, floor)), float("-inf"),
        )
        max_window_db = float(10.0 * math.log10(max_mean))
        gate_threshold_db = max_window_db - float(gate_relative_db)
        active_mask = window_rms_db >= gate_threshold_db
        active_means = window_means[active_mask] if active_mask.size else window_means
        if active_means.size == 0:
            active_means = window_means[positive]
            active_mask = positive

        track._cache[key] = {
            "active_means": active_means,
            "active_mask": active_mask,
            "max_window_db": max_window_db,
            "window_means": window_means,
        }
    return track._cache[key]


def resolve_rms_anchor(
    track: TrackContext,
    window_ms: int,
    stereo_mode: str,
    gate_relative_db: float,
    rms_anchor_mode: str,
    rms_percentile: float,
) -> dict[str, Any]:
    """Compute gated unweighted RMS anchor metrics for a track (cached per config)."""
    anchor_mode, percentile = parse_rms_anchor_override(
        getattr(track, "rms_anchor_override", None), rms_anchor_mode, rms_percentile,
    )

    key = f"rms_anchor_{window_ms}_{stereo_mode}_{gate_relative_db}_{anchor_mode}_{percentile:g}"
    if key not in track._cache:
        gated = get_gated_rms_data(track, window_ms, stereo_mode, gate_relative_db)
        active_means = gated["active_means"]
        max_mean = float(np.max(active_means)) if active_means.size else 0.0
        rms_max_db = float(linear_to_db(math.sqrt(max_mean))) if max_mean > 0.0 else float("-inf")
        if max_mean <= 0.0:
            anchor_mean = 0.0
            rms_anchor_db = float("-inf")
        else:
            anchor_mean = (
                max_mean if anchor_mode == "max"
                else float(np.percentile(active_means, percentile))
            )
            rms_anchor_db = float(linear_to_db(math.sqrt(anchor_mean))) if anchor_mean > 0.0 else float("-inf")
        anchor_label = "max" if anchor_mode == "max" else f"p{percentile:g}"
        n_samples = len(track.audio_data) if track.audio_data is not None else track.total_samples
        eff_win_ms = (
            min(float(window_ms), n_samples * 1000.0 / track.samplerate)
            if track.samplerate > 0 else float(window_ms)
        )
        track._cache[key] = {
            "rms_max_db": rms_max_db,
            "rms_anchor_mean": float(anchor_mean),
            "rms_anchor_db": rms_anchor_db,
            "rms_anchor_label": anchor_label,
            "rms_anchor_mode": anchor_mode,
            "effective_window_ms": eff_win_ms,
        }
    return track._cache[key]


def _scan_peak_range(data: np.ndarray, start: int, stop: int, block: int = 65536) -> tuple[float, int | None]:
    """Find max stereo-linked absolute sample and earliest index in ``[start, stop)``."""
    best_lin = 0.0
    best_idx: int | None = None
    for pos in range(start, stop, block):
        chunk = data[pos:min(pos + block, stop)]
        mag = np.max(np.abs(chunk), axis=1) if chunk.ndim > 1 else np.abs(chunk)
        if not np.all(np.isfinite(mag)):
            return float("nan"), None
        rel = int(np.argmax(mag))
        val = float(mag[rel])
        if val > best_lin:
            best_lin = val
            best_idx = pos + rel
    return best_lin, best_idx


def find_governing_and_next_peak(
    data: np.ndarray,
    samplerate: int,
    exclusion_ms: float = 100.0,
) -> dict[str, Any]:
    """Find global sample peak and next-highest distinct peak outside a ±exclusion_ms window.

    Returns ``next_peak_db = None`` when no non-zero sample lies outside
    ``±exclusion_ms`` of the governing peak (guaranteed for clips ``<= exclusion_ms``
    or centered peaks in ``<= 2 * exclusion_ms`` clips).
    """
    empty = {
        "peak_linear": 0.0, "peak_db": float("-inf"),
        "peak_sample": None, "peak_time_s": None,
        "next_peak_db": None, "next_peak_sample": None, "next_peak_time_s": None,
        "exclusion_ms": float(exclusion_ms),
    }
    if data.size == 0 or samplerate <= 0:
        return empty
    n_samples = len(data)
    peak_lin, peak_idx = _scan_peak_range(data, 0, n_samples)
    peak_db = linear_to_db(peak_lin) if math.isfinite(peak_lin) else float("nan")
    if peak_idx is None or peak_lin <= 0.0 or not math.isfinite(peak_lin):
        return {**empty, "peak_linear": peak_lin, "peak_db": peak_db}

    radius = max(1, round(exclusion_ms * samplerate / 1000.0))
    lo = max(0, peak_idx - radius)
    hi = min(n_samples, peak_idx + radius + 1)
    best_lin, best_idx = _scan_peak_range(data, 0, lo) if lo > 0 else (0.0, None)
    if hi < n_samples:
        r_lin, r_idx = _scan_peak_range(data, hi, n_samples)
        if not math.isfinite(r_lin):
            return {**empty, "peak_linear": float("nan"), "peak_db": float("nan")}
        if r_lin > best_lin:
            best_lin, best_idx = r_lin, r_idx

    next_db = linear_to_db(best_lin) if (best_idx is not None and best_lin > 0.0) else None
    next_time = (best_idx / float(samplerate)) if (next_db is not None and best_idx is not None) else None
    return {
        "peak_linear": peak_lin,
        "peak_db": peak_db,
        "peak_sample": peak_idx,
        "peak_time_s": peak_idx / float(samplerate),
        "next_peak_db": next_db,
        "next_peak_sample": best_idx if next_db is not None else None,
        "next_peak_time_s": next_time,
        "exclusion_ms": float(exclusion_ms),
    }


def _chunked_channel_true_peak(ch: np.ndarray, factor: int, chunk_size: int = 65536, pad: int = 64) -> float:
    """Compute oversampled peak of one 1-D channel in bounded-memory overlap-save blocks."""
    from scipy.signal import resample_poly

    n = len(ch)
    if n <= chunk_size + 2 * pad:
        return float(np.max(np.abs(resample_poly(ch, factor, 1))))
    max_tp = 0.0
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        ext_lo = max(0, start - pad)
        ext_hi = min(n, stop + pad)
        up = resample_poly(ch[ext_lo:ext_hi], factor, 1)
        trim_lo = (start - ext_lo) * factor
        trim_hi = len(up) - (ext_hi - stop) * factor
        blk_peak = float(np.max(np.abs(up[trim_lo:trim_hi])))
        if blk_peak > max_tp:
            max_tp = blk_peak
    return max_tp


def measure_true_peak_db(data: np.ndarray, samplerate: int) -> float:
    """Oversampled true peak (4x <=48k, 2x <192k, 1x >=192k) in dBTP.

    Uses bounded-memory overlap-save ``scipy.signal.resample_poly`` (Kaiser
    beta=5.0 polyphase FIR, 81 taps at 4x / 41 taps at 2x; oversampled rate
    always >= 192 kHz matching ITU-R BS.1770-4 Annex 2 rate floor).
    """
    if data.size == 0 or samplerate <= 0:
        return float("-inf")
    if not np.all(np.isfinite(data)):
        return float("nan")
    factor = 4 if samplerate <= 48000 else (2 if samplerate < 192000 else 1)
    if factor == 1 or len(data) < 2:
        return linear_to_db(float(np.max(np.abs(data))))
    channels = data.reshape(len(data), -1)
    max_tp = 0.0
    for ch_idx in range(channels.shape[1]):
        ch = np.asarray(channels[:, ch_idx], dtype=np.float64)
        ch_peak = _chunked_channel_true_peak(ch, factor)
        if ch_peak > max_tp:
            max_tp = ch_peak
    return linear_to_db(max_tp)


# ---------------------------------------------------------------------------
# Stereo helpers (cached)
# ---------------------------------------------------------------------------

def _channel_ac_rms(channel: np.ndarray, block_size: int) -> float:
    low, high = float(channel.min()), float(channel.max())
    if low == high:
        return 0.0
    # Work relative to the signal's range so a small ripple around a large
    # DC offset survives centering. A square wave at the threshold has
    # unit mean square at every file length.
    midpoint = low + (high - low) * 0.5
    scale = max(high - midpoint, midpoint - low)
    mean = 0.0
    sum_squares = 0.0
    for start in range(0, len(channel), block_size):
        block = np.subtract(channel[start:start + block_size], midpoint, dtype=np.float64)
        block /= scale
        block_mean = float(block.mean())
        block -= block_mean
        # Pool the two centered sums using their difference in means.
        weight = len(block) / (start + len(block))
        delta = block_mean - mean
        sum_squares += float(np.sum(np.square(block, out=block))) + delta**2 * start * weight
        mean += delta * weight
    return scale * math.sqrt(sum_squares / len(channel))


def stereo_layout_levels(track: TrackContext) -> tuple[float, float, float] | None:
    """Peak absolute L/R difference and DC-removed RMS of each complete channel.

    Both layout detectors can recommend discarding a channel. Share exact
    measurements and keep only the three scalar results in the track cache.
    """
    key = "stereo_layout_levels"
    if key not in track._cache:
        data = track.audio_data
        if data is None or data.ndim != 2 or data.shape[1] != 2 or not len(data):
            return None
        left, right = data.T
        max_difference = 0.0
        block_size = 65_536
        for start in range(0, len(data), block_size):
            block = data[start:start + block_size]
            difference = np.subtract(block[:, 0], block[:, 1], dtype=np.float64)
            max_difference = np.maximum(max_difference, np.max(np.abs(difference)))
        left_rms = _channel_ac_rms(left, block_size)
        right_rms = left_rms if max_difference == 0 else _channel_ac_rms(right, block_size)
        track._cache[key] = float(max_difference), left_rms, right_rms
    return track._cache[key]


def get_stereo_channels_subsampled(
    track: TrackContext,
    max_samples: int = 200000,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """
    Subsampled raw L/R channels (NOT DC-removed).
    Returns (l_raw, r_raw, step) or None for mono/invalid.
    """
    key = f"stereo_channels_subsampled_{max_samples}"
    if key not in track._cache:
        data = track.audio_data
        if data is not None and data.ndim > 1 and data.shape[1] == 2 and data.shape[0] > 1:
            l_full = data[:, 0].astype(np.float64)
            r_full = data[:, 1].astype(np.float64)
            step = max(1, int(l_full.size // max_samples))
            l_raw = l_full[::step]
            r_raw = r_full[::step]
            track._cache[key] = (l_raw, r_raw, step)
        else:
            track._cache[key] = None
    return track._cache[key]


def get_stereo_channels_dc_removed(
    track: TrackContext,
    max_samples: int = 200000,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """
    Subsampled DC-removed L/R channels.
    Returns (l, r, step) or None for mono/invalid.
    """
    key = f"stereo_channels_dc_removed_{max_samples}"
    if key not in track._cache:
        raw = get_stereo_channels_subsampled(track, max_samples)
        if raw is None:
            track._cache[key] = None
        else:
            l_raw, r_raw, step = raw
            left_ac = l_raw - np.mean(l_raw)
            right_ac = r_raw - np.mean(r_raw)
            track._cache[key] = (left_ac, right_ac, step)
    return track._cache[key]


def get_stereo_rms(
    track: TrackContext,
    max_samples: int = 200000,
) -> tuple[float, float, float, float] | None:
    """
    Per-channel RMS from DC-removed subsampled stereo.
    Returns (l_rms_lin, r_rms_lin, l_rms_db, r_rms_db) or None.
    """
    key = f"stereo_rms_{max_samples}"
    if key not in track._cache:
        dc_removed = get_stereo_channels_dc_removed(track, max_samples)
        if dc_removed is None:
            track._cache[key] = None
        else:
            left_ac, right_ac, _step = dc_removed
            l_rms_lin = float(np.sqrt(np.mean(left_ac ** 2)))
            r_rms_lin = float(np.sqrt(np.mean(right_ac ** 2)))
            l_rms_db = linear_to_db(l_rms_lin)
            r_rms_db = linear_to_db(r_rms_lin)
            track._cache[key] = (l_rms_lin, r_rms_lin, l_rms_db, r_rms_db)
    return track._cache[key]


# ---------------------------------------------------------------------------
# Stateless DSP functions
# ---------------------------------------------------------------------------

_INTEGER_SUBTYPE_RAILS: dict[str, tuple[float, float, float]] = {
    "PCM_U8": (127.0 / 128.0, -1.0, 1.0 / 128.0),
    "PCM_S8": (127.0 / 128.0, -1.0, 1.0 / 128.0),
    "PCM_16": (32767.0 / 32768.0, -1.0, 1.0 / 32768.0),
    "PCM_24": (8388607.0 / 8388608.0, -1.0, 1.0 / 8388608.0),
    "PCM_32": (2147483647.0 / 2147483648.0, -1.0, 1.0 / 2147483648.0),
}
_FLOAT_CAPABLE_SUBTYPES: frozenset[str] = frozenset({"FLOAT", "DOUBLE", "", "VORBIS", "OPUS", "MPEG_LAYER_III"})
_CLIP_NEAR_FULL_SCALE: float = 0.9999
_FLOAT_OVER_THRESHOLD: float = 1.0001
_CLIP_EXACT_ZERO_TOL: float = 1.0e-10
_FLOAT_FLAT_TOL: float = 4.5e-7
_PCM32_FLAT_TOL: float = 4.0e-7
_CLIP_SCAN_CHUNK: int = 1_048_576


@dataclass(frozen=True)
class ClippingAnalysis:
    """Structured clipping and unclipped floating-point headroom evidence."""

    clip_runs: int
    clip_ranges: list[tuple[int, int, int | None]]
    clip_channels: list[int]
    float_over_runs: int = 0
    float_over_ranges: list[tuple[int, int, int | None, float]] = field(default_factory=list)
    float_over_channels: list[int] = field(default_factory=list)
    float_over_peak_linear: float = 0.0


def _contiguous_runs(idx: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` runs of length ``>= min_len`` from sorted indices."""
    if idx.size < min_len:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = idx[np.r_[0, splits + 1]]
    ends = idx[np.r_[splits, idx.size - 1]]
    qualifying = np.flatnonzero(ends - starts + 1 >= min_len)
    return [(int(starts[i]), int(ends[i])) for i in qualifying]


def _chunked_nonfinite_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """Find contiguous non-finite sample runs in bounded memory."""
    runs: list[tuple[int, int]] = []
    for start in range(0, x.size, _CLIP_SCAN_CHUNK):
        blk = x[start : start + _CLIP_SCAN_CHUNK]
        bad = np.flatnonzero(~np.isfinite(blk))
        if not bad.size:
            continue
        for s, e in _contiguous_runs(bad, 1):
            gs, ge = start + s, start + e
            if runs and gs == runs[-1][1] + 1:
                runs[-1] = (runs[-1][0], ge)
            else:
                runs.append((gs, ge))
    return runs


def _chunked_threshold_runs(
    x: np.ndarray, sign: float, limit: float, min_len: int, *, strict: bool = False,
) -> list[tuple[int, int]]:
    """Find contiguous finite ``sign * x >= limit`` (or ``>``) runs in bounded memory."""
    runs: list[tuple[int, int]] = []
    for start in range(0, x.size, _CLIP_SCAN_CHUNK):
        blk = x[start : start + _CLIP_SCAN_CHUNK]
        if sign > 0.0:
            cond = (blk > limit) if strict else (blk >= limit)
        else:
            cond = (blk < -limit) if strict else (blk <= -limit)
        idx = np.flatnonzero(np.isfinite(blk) & cond)
        if not idx.size:
            continue
        for s, e in _contiguous_runs(idx, 1):
            gs, ge = start + s, start + e
            if runs and gs == runs[-1][1] + 1:
                runs[-1] = (runs[-1][0], ge)
            else:
                runs.append((gs, ge))
    return [r for r in runs if r[1] - r[0] + 1 >= min_len] if min_len > 1 else runs


def _flat_tolerances(subtype: str | None) -> tuple[float, float, float]:
    """Return ``(step_tol, span_tol, lsb)`` calibrated to subtype quantization and dither floors."""
    if subtype == "PCM_16":
        lsb = 1.0 / 32768.0
        return 2.05 * lsb, 2.05 * lsb, lsb
    if subtype == "PCM_24":
        lsb = 1.0 / 8388608.0
        return 2.05 * lsb, 2.05 * lsb, lsb
    if subtype == "PCM_32":
        return _PCM32_FLAT_TOL, _PCM32_FLAT_TOL, 1.0 / 2147483648.0
    return _FLOAT_FLAT_TOL, _FLOAT_FLAT_TOL, 1.0 / 16777216.0  # float32 ULP in [0.5, 1.0)


def _shoulder_slice(
    x: np.ndarray, sign: float, edge: int, direction: int, w: int, floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect up to *w* contiguous finite shoulder samples staying above *floor*."""
    n = x.size
    if direction < 0:
        lo = max(0, edge - w)
        seg = x[lo:edge] * sign
        if not seg.size:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        bad = np.flatnonzero(~np.isfinite(seg) | (seg < floor))
        if bad.size:
            cut = int(bad[-1]) + 1
            seg = seg[cut:]
            lo += cut
        return np.arange(lo, edge, dtype=np.float64), seg
    hi = min(n, edge + 1 + w)
    seg = x[edge + 1 : hi] * sign
    if not seg.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    bad = np.flatnonzero(~np.isfinite(seg) | (seg < floor))
    if bad.size:
        seg = seg[: int(bad[0])]
    return np.arange(edge + 1, edge + 1 + seg.size, dtype=np.float64), seg


def _exceeded_in_same_crest(
    x: np.ndarray, sign: float, s: int, e: int, peak: float, tol: float, scale: float,
) -> bool:
    """Return True if nearby samples in the same crest top exceed *peak* beyond *tol*."""
    w = max(8, e - s + 1)
    floor = peak - 0.01 * scale
    ceiling = peak + tol
    if s > 0:
        _, yl = _shoulder_slice(x, sign, s, -1, w, floor)
        if yl.size and bool(np.any(yl > ceiling)):
            return True
    if e < x.size - 1:
        _, yr = _shoulder_slice(x, sign, e, 1, w, floor)
        if yr.size and bool(np.any(yr > ceiling)):
            return True
    return False


def _fit_crest_poly(
    tn: np.ndarray, dy_out: np.ndarray, two_sided: bool,
) -> tuple[float, float, float, float] | None:
    """Fit ``c3*tn^3 + c2*tn^2 + c1*tn + c0`` (two-sided) or ``c2*tn^2 + c0`` (one-sided)."""
    t2 = tn * tn
    s0 = float(tn.size)
    s2 = float(np.sum(t2))
    s4 = float(np.sum(t2 * t2))
    b0 = float(np.sum(dy_out))
    b2 = float(np.sum(dy_out * t2))
    if two_sided:
        t3 = t2 * tn
        s1 = float(np.sum(tn))
        s3 = float(np.sum(t3))
        s5 = float(np.sum(t3 * t2))
        s6 = float(np.sum(t3 * t3))
        b1 = float(np.sum(dy_out * tn))
        b3 = float(np.sum(dy_out * t3))
        mat = np.array(
            [[s6, s5, s4, s3], [s5, s4, s3, s2], [s4, s3, s2, s1], [s3, s2, s1, s0]],
            dtype=np.float64,
        )
        try:
            sol = np.linalg.solve(mat, np.array([b3, b2, b1, b0], dtype=np.float64))
        except np.linalg.LinAlgError:
            return None
        c3, c2, c1, c0 = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])
        if not (math.isfinite(c3) and math.isfinite(c2) and math.isfinite(c1) and math.isfinite(c0)):
            return None
        return c3, c2, c1, c0
    det = s4 * s0 - s2 * s2
    if abs(det) <= 1e-24:
        return None
    return 0.0, (s0 * b2 - s2 * b0) / det, 0.0, (s4 * b0 - s2 * b2) / det


def _cubic_vertex_dy(
    c3: float, c2: float, c1: float, c0: float, two_sided: bool,
) -> float | None:
    """Return local maximum value of the fitted crest polynomial near ``tn = 0``, or ``None``."""
    if not two_sided:
        return c0 if c2 < -1e-18 else None
    if c2 >= -1e-18:
        return None
    if abs(c3) <= 1e-15:
        tv = -c1 / (2.0 * c2)
        return (c2 * tv * tv + c1 * tv + c0) if abs(tv) <= 1.25 else None
    disc = c2 * c2 - 3.0 * c3 * c1
    if disc < 0.0:
        return None
    tv = (-c2 - math.sqrt(disc)) / (3.0 * c3)
    if abs(tv) > 1.25 or (6.0 * c3 * tv + 2.0 * c2) >= -1e-18:
        return None
    return ((c3 * tv + c2) * tv + c1) * tv + c0


def _parabola_explains_crest(
    x: np.ndarray, sign: float, s: int, e: int, span: float, lsb: float, peak: float,
) -> bool:
    """Fit outer shoulders to a smooth crest polynomial and test whether ``[s, e]`` is unclipped."""
    length = e - s + 1
    has_l, has_r = s > 0, e < x.size - 1
    scale = max(1.0, peak)
    floor = peak - 0.05 * scale
    if (has_l and float(x[s - 1]) * sign < floor) or (has_r and float(x[e + 1]) * sign < floor):
        return False
    w = min(64, max(24, length))
    idx_l, yl = _shoulder_slice(x, sign, s, -1, w, floor) if has_l else (np.empty(0), np.empty(0))
    idx_r, yr = _shoulder_slice(x, sign, e, 1, w, floor) if has_r else (np.empty(0), np.empty(0))
    n_l, n_r = yl.size, yr.size
    two_sided = has_l and has_r
    if (two_sided and (n_l < 3 or n_r < 3)) or (not two_sided and max(n_l, n_r) < 5):
        return False
    center = 0.5 * (s + e) if two_sided else (float(s) if not has_l else float(e))
    t_out = np.concatenate((idx_l - center, idx_r - center))
    yl_n, yr_n = (yl - peak) / scale, (yr - peak) / scale
    dy_out = np.concatenate((yl_n, yr_n))
    span_n = span / scale
    if np.all(dy_out < -3.5 * lsb) and float(np.ptp(dy_out)) <= 0.5 * lsb:
        return False
    t_norm = max(1.0, float(np.max(np.abs(t_out))))
    tn = t_out / t_norm
    sol = _fit_crest_poly(tn, dy_out, two_sided)
    if sol is None:
        return False
    c3, c2, c1, c0 = sol
    pred_vertex_dy = _cubic_vertex_dy(c3, c2, c1, c0, two_sided)
    if pred_vertex_dy is None:
        return False
    pred_out = ((c3 * tn + c2) * tn + c1) * tn + c0
    res_out = dy_out - pred_out
    sigma_out = float(np.sqrt(np.mean(res_out * res_out)))
    d3_parts = [np.diff(arr, n=3) for arr in (yl_n, yr_n) if arr.size >= 4]
    if d3_parts:
        d3 = np.concatenate(d3_parts)
        noise_est = float(np.sqrt(np.mean(d3 * d3))) / math.sqrt(20.0)
        # Reject broadband HF mixes (> -66 dBFS) and implausible outer-to-inner variance collapse.
        max_ratio = (16.0 if span_n <= 0.25 * lsb else 45.0) if length == 3 else (12.0 if length == 4 else 6.0)
        if noise_est > 5.0e-4 or noise_est > max_ratio * max(span_n, lsb):
            return False
        if sigma_out > max(2.0 * lsb, 2.5 * noise_est + 0.5 * lsb):
            return False
        eff_sigma = min(sigma_out, max(noise_est, lsb))
    else:
        eff_sigma = sigma_out
    if pred_vertex_dy > max(1.5 * lsb, 2.5 * eff_sigma + 0.75 * span_n + 0.5 * lsb):
        return False
    t_in = (np.arange(s, e + 1, dtype=np.float64) - center) / t_norm
    pred_in = ((c3 * t_in + c2) * t_in + c1) * t_in + c0
    in_err = float(np.max(np.abs((x[s : e + 1] * sign - peak) / scale - pred_in)))
    return in_err <= max(1.5 * lsb, 3.5 * eff_sigma + span_n + 0.5 * lsb)


def _is_smooth_crest(
    x: np.ndarray, sign: float, s: int, e: int, span: float, lsb: float, step_tol: float,
) -> bool:
    """Reject monotonic drifts, shoulder stairsteps, and smooth parabolic waveform crests."""
    n = x.size
    seg = x[s : e + 1] * sign
    # L >= 6 strictly monotonic drift rejection: probability <= 1/360 on noise, 0 on 3-level TPDF.
    if seg.size >= 6:
        diffs = np.diff(seg)
        if bool(np.all(diffs > 0.0) or np.all(diffs < 0.0)):
            return True
    peak = float(np.max(seg))
    scale = max(1.0, peak)
    has_l, has_r = s > 0, e < n - 1
    if not has_l and not has_r:
        return False
    vl = float(x[s - 1]) * sign if has_l else -math.inf
    vr = float(x[e + 1]) * sign if has_r else -math.inf
    if (has_l and not math.isfinite(vl)) or (has_r and not math.isfinite(vr)):
        return False
    # Zero-allocation steep-cliff fast path avoids polynomial fitting on blatant hard clips.
    if has_l and has_r and min(peak - vl, peak - vr) > max(0.004 * scale, 12.0 * step_tol * scale):
        return False
    if _exceeded_in_same_crest(x, sign, s, e, peak, max(2.0 * step_tol, 2.5 * lsb) * scale, scale):
        return True
    if has_l and vl > peak + 0.25 * lsb * scale and (not has_r or vr < peak - 0.25 * lsb * scale):
        return True
    if has_r and vr > peak + 0.25 * lsb * scale and (not has_l or vl < peak - 0.25 * lsb * scale):
        return True
    return _parabola_explains_crest(x, sign, s, e, span, lsb, peak)


def _collect_peak_cap_runs(
    x: np.ndarray, sign: float, s: int, e: int, min_len: int, tol: float, lsb: float, step_tol: float,
) -> list[tuple[int, int]]:
    """Extract contiguous flat peak-cap sub-runs within *tol* of the local segment maximum."""
    seg = x[s : e + 1] * sign
    p_max = float(np.max(seg))
    out: list[tuple[int, int]] = []
    for zs, ze in _contiguous_runs(np.flatnonzero(seg >= p_max - tol), min_len):
        rs, re = s + zs, s + ze
        rseg = seg[zs : ze + 1]
        rspan = float(np.max(rseg) - np.min(rseg))
        if not _is_smooth_crest(x, sign, rs, re, rspan, lsb, step_tol):
            out.append((rs, re))
    return out


def _collect_tight_plateaus(
    x: np.ndarray, sign: float, s: int, e: int, min_len: int, lsb: float, step_tol: float,
) -> list[tuple[int, int]]:
    """Extract exact zero-slope plateaus inside ``[s, e]`` without per-sample Python loops."""
    seg = x[s : e + 1] * sign
    scale = max(1.0, float(np.max(seg)))
    tol = _CLIP_EXACT_ZERO_TOL * scale
    diffs = np.diff(seg)
    sub_starts = np.flatnonzero(np.abs(diffs) <= tol)
    out: list[tuple[int, int]] = []
    for zs, ze in _contiguous_runs(sub_starts, min_len - 1):
        rs, re = s + zs, s + ze + 1
        rseg = seg[zs : ze + 2]
        rspan = float(np.max(rseg) - np.min(rseg))
        if rspan <= tol:
            if not _is_smooth_crest(x, sign, rs, re, rspan, lsb, step_tol):
                out.append((rs, re))
        elif not (bool(np.all(diffs[zs : ze + 1] >= 0.0)) or bool(np.all(diffs[zs : ze + 1] <= 0.0))):
            out.extend(_collect_peak_cap_runs(x, sign, rs, re, min_len, tol, lsb, step_tol))
    return out


def _extract_sub_plateaus(
    x: np.ndarray, sign: float, s: int, e: int, min_len: int, span_tol: float, lsb: float, step_tol: float,
) -> list[tuple[int, int]]:
    """Extract stationary flat sub-runs when a wide candidate drifts beyond ``span_tol``."""
    seg = x[s : e + 1] * sign
    diffs = np.diff(seg)
    if bool(np.all(diffs >= 0.0)) or bool(np.all(diffs <= 0.0)):
        return _collect_tight_plateaus(x, sign, s, e, min_len, lsb, step_tol)
    scale = max(1.0, float(np.max(seg)))
    tol = max(lsb * 1.05, _CLIP_EXACT_ZERO_TOL) * scale
    span_cap = tol * 2.0
    sub_starts = np.flatnonzero(np.abs(diffs) <= tol)
    out: list[tuple[int, int]] = []
    for zs, ze in _contiguous_runs(sub_starts, min_len - 1):
        rs, re = s + zs, s + ze + 1
        rseg = seg[zs : ze + 2]
        rspan = float(np.max(rseg) - np.min(rseg))
        if rspan <= span_cap:
            if not _is_smooth_crest(x, sign, rs, re, rspan, lsb, step_tol):
                out.append((rs, re))
        else:
            tight = _collect_tight_plateaus(x, sign, rs, re, min_len, lsb, step_tol)
            if tight:
                out.extend(tight)
            else:
                out.extend(_collect_peak_cap_runs(x, sign, rs, re, min_len, span_tol * scale, lsb, step_tol))
    if not out:
        out.extend(_collect_peak_cap_runs(x, sign, s, e, min_len, span_tol * scale, lsb, step_tol))
    return out


def _chunked_flat_candidates(x: np.ndarray, sign: float, step_tol: float) -> list[tuple[int, int]]:
    """Scan *x* in bounded chunks for contiguous near-full-scale flat-step candidate runs."""
    n = x.size
    cand_runs: list[tuple[int, int]] = []
    for start in range(0, n, _CLIP_SCAN_CHUNK):
        blk = x[start : min(n, start + _CLIP_SCAN_CHUNK + 1)]
        cond = (blk >= _CLIP_NEAR_FULL_SCALE) if sign > 0.0 else (blk <= -_CLIP_NEAR_FULL_SCALE)
        idx = np.flatnonzero(np.isfinite(blk) & cond)
        if idx.size < 2:
            continue
        adj = np.diff(idx) == 1
        if not np.any(adj):
            continue
        li, ri = idx[:-1][adj], idx[1:][adj]
        a, b = blk[li] * sign, blk[ri] * sign
        fs = li[np.abs(b - a) <= step_tol * np.maximum(1.0, np.maximum(a, b))]
        if not fs.size:
            continue
        for ss, se in _contiguous_runs(fs, 1):
            gs, ge = start + ss, start + se + 1
            if cand_runs and gs <= cand_runs[-1][1]:
                cand_runs[-1] = (cand_runs[-1][0], max(cand_runs[-1][1], ge))
            else:
                cand_runs.append((gs, ge))
    return cand_runs


def _flat_polarity_runs(
    x: np.ndarray, sign: float, min_len: int, subtype: str | None,
) -> list[tuple[int, int]]:
    """Extract same-polarity flat-topped runs (``>= min_len`` samples) in bounded memory."""
    if x.size < min_len:
        return []
    step_tol, span_tol, lsb = _flat_tolerances(subtype)
    out: list[tuple[int, int]] = []
    for s, e in _chunked_flat_candidates(x, sign, step_tol):
        if e - s + 1 < min_len:
            continue
        seg = x[s : e + 1] * sign
        p_max = float(np.max(seg))
        span = p_max - float(np.min(seg))
        if span <= span_tol * max(1.0, p_max):
            if not _is_smooth_crest(x, sign, s, e, span, lsb, step_tol):
                out.append((s, e))
        else:
            out.extend(_extract_sub_plateaus(x, sign, s, e, min_len, span_tol, lsb, step_tol))
    return out


def _merge_sorted_runs(runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping inclusive ``(start, end)`` intervals."""
    if len(runs) <= 1:
        return runs
    runs.sort()
    merged = [runs[0]]
    for s, e in runs[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _float_single_sample_pins(x: np.ndarray, sign: float) -> list[tuple[int, int]]:
    """Find isolated full-scale touches on float audio, excluding smooth > 0 dBFS crossings."""
    runs: list[tuple[int, int]] = []
    for s, e in _chunked_threshold_runs(x, sign, _CLIP_NEAR_FULL_SCALE, 1):
        peak = float(np.max(x[s : e + 1])) if sign > 0.0 else float(-np.min(x[s : e + 1]))
        if peak <= _FLOAT_OVER_THRESHOLD:
            runs.append((s, e))
    return runs


def _channel_clip_runs(
    x: np.ndarray, threshold_count: int, subtype: str | None,
) -> list[tuple[int, int]]:
    """Return sorted inclusive clip runs for one channel in bounded memory."""
    if x.size == 0:
        return []
    runs = _chunked_nonfinite_runs(x)
    if subtype in {"PCM_U8", "PCM_S8"}:
        pos_rail, neg_rail, lsb = _INTEGER_SUBTYPE_RAILS[subtype]
        runs.extend(_chunked_threshold_runs(x, 1.0, pos_rail - 0.5 * lsb, threshold_count))
        runs.extend(_chunked_threshold_runs(x, -1.0, -neg_rail - 0.5 * lsb, threshold_count))
        runs.sort()
        return runs

    flat_min = max(2, threshold_count)
    runs.extend(_flat_polarity_runs(x, 1.0, flat_min, subtype))
    runs.extend(_flat_polarity_runs(x, -1.0, flat_min, subtype))
    if threshold_count <= 1:
        rails = _INTEGER_SUBTYPE_RAILS.get(subtype or "")
        if rails is not None:
            pos_rail, neg_rail, lsb = rails
            runs.extend(_chunked_threshold_runs(x, 1.0, pos_rail - 0.5 * lsb, 1))
            runs.extend(_chunked_threshold_runs(x, -1.0, -neg_rail - 0.5 * lsb, 1))
        else:
            runs.extend(_float_single_sample_pins(x, 1.0))
            runs.extend(_float_single_sample_pins(x, -1.0))
        return _merge_sorted_runs(runs)
    runs.sort()
    return runs


def _channel_polarity_overs(
    x: np.ndarray, sign: float, clip_runs: list[tuple[int, int]],
) -> tuple[list[tuple[int, int, float]], float]:
    """Find same-polarity finite ``|x| > 1.0001`` excursions not overlapping a clip run."""
    raw = _chunked_threshold_runs(x, sign, _FLOAT_OVER_THRESHOLD, 1, strict=True)
    if not raw:
        return [], 0.0
    kept: list[tuple[int, int, float]] = []
    max_pk = 0.0
    ci = 0
    n_clip = len(clip_runs)
    for s, e in raw:
        while ci < n_clip and clip_runs[ci][1] < s:
            ci += 1
        if ci < n_clip and clip_runs[ci][0] <= e:
            continue
        pk = float(np.max(x[s : e + 1])) if sign > 0.0 else float(-np.min(x[s : e + 1]))
        kept.append((s, e, pk))
        if pk > max_pk:
            max_pk = pk
    return kept, max_pk


def _channel_unclipped_float_overs(
    x: np.ndarray, clip_runs: list[tuple[int, int]],
) -> tuple[list[tuple[int, int, float]], float]:
    """Find finite ``|x| > 1.0001`` excursions per polarity in bounded memory."""
    if x.size == 0:
        return [], 0.0
    pos_clips = [(s, e) for s, e in clip_runs if float(x[s]) >= 0.0]
    neg_clips = [(s, e) for s, e in clip_runs if float(x[s]) < 0.0]
    pos_overs, pos_pk = _channel_polarity_overs(x, 1.0, pos_clips)
    neg_overs, neg_pk = _channel_polarity_overs(x, -1.0, neg_clips)
    if not pos_overs and not neg_overs:
        return [], 0.0
    combined = pos_overs + neg_overs
    combined.sort()
    return combined, max(pos_pk, neg_pk)


def analyze_clipping_and_overs(
    data: np.ndarray,
    threshold_count: int,
    max_ranges: int = 10,
    *,
    subtype: str | None = None,
) -> ClippingAnalysis:
    """Detect flat-topped digital rail clipping separately from unclipped float > 0 dBFS peaks."""
    min_len = max(1, int(threshold_count))
    cap = max(0, int(max_ranges))
    channels = data.T if data.ndim == 2 else (data,)
    float_capable = subtype is None or subtype in _FLOAT_CAPABLE_SUBTYPES

    clip_total = 0
    clip_channels: list[int] = []
    clip_ranges: list[tuple[int, int, int | None]] = []
    over_total = 0
    over_channels: list[int] = []
    over_ranges: list[tuple[int, int, int | None, float]] = []
    over_peak = 0.0

    for ch, raw_samples in enumerate(channels):
        x = np.asarray(raw_samples, dtype=np.float64)
        label = ch if len(channels) > 1 else None
        ch_clips = _channel_clip_runs(x, min_len, subtype)
        if ch_clips:
            clip_total += len(ch_clips)
            clip_channels.append(ch)
            for s, e in ch_clips[: max(0, cap - len(clip_ranges))]:
                clip_ranges.append((s, e, label))
        if float_capable:
            ch_overs, ch_pk = _channel_unclipped_float_overs(x, ch_clips)
            if ch_overs:
                over_total += len(ch_overs)
                over_channels.append(ch)
                if ch_pk > over_peak:
                    over_peak = ch_pk
                for s, e, pk in ch_overs[: max(0, cap - len(over_ranges))]:
                    over_ranges.append((s, e, label, pk))

    return ClippingAnalysis(
        clip_runs=clip_total,
        clip_ranges=clip_ranges,
        clip_channels=clip_channels,
        float_over_runs=over_total,
        float_over_ranges=over_ranges,
        float_over_channels=over_channels,
        float_over_peak_linear=over_peak,
    )


def detect_clipping_ranges(
    data: np.ndarray,
    threshold_count: int,
    max_ranges: int = 10,
    *,
    subtype: str | None = None,
) -> tuple[int, list[tuple[int, int, int | None]]]:
    """Return (count, ranges) where ranges are (start_sample, end_sample, channel).

    ``channel`` is an int (0-based) for multi-channel data or ``None`` for mono.
    """
    total, ranges, _channels = clipping_evidence(data, threshold_count, max_ranges, subtype=subtype)
    return total, ranges


def clipping_evidence(data: np.ndarray, threshold_count: int, max_ranges: int, *, subtype: str | None = None):
    """Measure all channels but materialize only the requested number of overlay locations."""
    res = analyze_clipping_and_overs(data, threshold_count, max_ranges, subtype=subtype)
    return res.clip_runs, res.clip_ranges, res.clip_channels


def _band_stop(length: int, samplerate: int, cutoff_hz: float) -> int:
    """First bin above the inclusive cutoff, compared in the user's Hz units."""
    return bisect_right(range(length // 2 + 1), cutoff_hz, key=lambda k: k * samplerate / length)


def _zoom_dft_low_bins(ac: np.ndarray, n: int, last: int) -> np.ndarray:
    """Evaluate low-frequency DFT bins [1..last] in cache-friendly parallel blocks."""
    from scipy.signal import ZoomFFT

    width = 32768
    transform = ZoomFFT(width, [1 / n, (last + 1) / n], m=last, fs=1)
    radians = -2j * np.pi * np.arange(1, last + 1) / n
    starts = list(range(0, n, width))

    def _accumulate(sub_starts: list[int]) -> np.ndarray:
        acc = np.zeros(last, dtype=np.complex128)
        for start in sub_starts:
            block = ac[start:start + width]
            if block.size < width:
                block = np.pad(block, (0, width - block.size))
            acc += transform(block) * np.exp(start * radians)
        return acc

    workers = min(8, os.cpu_count() or 1, len(starts))
    if workers > 1 and len(starts) >= 4:
        groups = [starts[i::workers] for i in range(workers)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            partials = list(pool.map(_accumulate, groups))
        bins = np.zeros(last, dtype=np.complex128)
        for part in partials:
            bins += part
    else:
        bins = _accumulate(starts)
    bins /= n
    return bins


def _whole_subsonic_ratio(ac: np.ndarray, samplerate: int, cutoff_hz: float, silence_rms: float) -> float:
    """Power in whole-record DFT bins through the cutoff, relative to all AC power."""
    n = len(ac)
    last = _band_stop(n, samplerate, cutoff_hz) - 1
    total = np.einsum("i,i->", ac, ac) / n
    if last < 1 or total == 0 or total < silence_rms**2:
        return -math.inf
    if last == n // 2:
        return 0.0

    from scipy import fft

    if n <= 262144 or fft.next_fast_len(n, real=True) == n or last > n // 16:
        bins = fft.rfft(ac, norm="forward")[1:last + 1]
    else:
        # An exact-length FFT of a multi-minute, prime-length stem can need
        # several times the source's memory. Evaluate only the low-frequency
        # DFT bins in bounded parallel blocks on the same whole-file frequency grid.
        bins = _zoom_dft_low_bins(ac, n, last)
    # The real signal's negative-frequency bins have the same energy. The
    # all-bin shortcut above already handles Nyquist and the excluded DC.
    band = 2 * np.vdot(bins, bins).real
    return min(0.0, 10 * (math.log10(band) - math.log10(total))) if band > 0 else -math.inf


@dataclass(frozen=True, slots=True)
class _SubsonicWindowSpec:
    nperseg: int
    hop_samples: int
    n_frames: int
    abs_gate_db: float
    silence_rms: float


def _windowed_subsonic_ratios(
    padded: np.ndarray,
    ac: np.ndarray,
    samplerate: int,
    cutoff_hz: float,
    spec: _SubsonicWindowSpec,
) -> list[tuple[int, int, float]]:
    """Compute per-window STFT subsonic ratios with silence and absolute-power gates."""
    original_size = ac.size
    nperseg, hop_samples, n_frames = spec.nperseg, spec.hop_samples, spec.n_frames
    abs_gate_db, silence_rms = spec.abs_gate_db, spec.silence_rms
    noverlap = nperseg - hop_samples
    nfft = 1 << (nperseg - 1).bit_length()

    # Gate on the real, DC-free samples contributing to each STFT frame.
    rms_arr = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop_samples
        e = min(s + nperseg, original_size)
        rms_arr[i] = np.sqrt(np.mean(ac[s:e] ** 2))

    from scipy.signal import stft as scipy_stft

    _f, _t, Zxx = scipy_stft(
        padded, fs=samplerate, nperseg=nperseg, nfft=nfft,
        noverlap=noverlap, window='hann', boundary=None,
    )
    power = np.abs(Zxx) ** 2
    power[[0, -1]] *= 0.5
    cutoff_bin = _band_stop(nfft, samplerate, cutoff_hz)

    band = np.sum(power[:cutoff_bin], axis=0)
    total = np.sum(power, axis=0)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = np.where(
            (band > 0) & (total > 0),
            10.0 * np.log10(band / total),
            -np.inf,
        )

    ratios[rms_arr < silence_rms] = -np.inf
    with np.errstate(divide='ignore', invalid='ignore'):
        rms_db = np.where(rms_arr > 0, 20.0 * np.log10(rms_arr), -200.0)
    abs_mask = np.isfinite(ratios) & ((rms_db + ratios) < abs_gate_db)
    ratios[abs_mask] = -np.inf

    return [
        (i * hop_samples, min(i * hop_samples + nperseg, original_size) - 1, float(ratios[i]))
        for i in range(n_frames)
    ]


def subsonic_stft_analysis(
    signal: np.ndarray,
    samplerate: int,
    cutoff_hz: float,
    *,
    window_ms: int = 500,
    hop_ms: int | None = None,
    abs_gate_db: float = -40.0,
    silence_rms: float = 1e-7,
    include_windows: bool = True,
    minimum_whole_ratio_db: float = -math.inf,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Whole-record AC band energy and local Hann-window spectral evidence.

    Returns ``(whole_file_ratio_db, per_window_ratios)`` where each per-window
    tuple is ``(sample_start, sample_end, ratio_db)``.
    """
    _NEG_INF = float(-np.inf)

    if signal.ndim != 1 or signal.size < 8 or samplerate <= 0:
        return _NEG_INF, []

    original_size = signal.size
    nperseg = max(8, int(samplerate * window_ms / 1000))
    hop_samples = min(nperseg, max(1, int(samplerate * (hop_ms or window_ms) / 1000)))

    # Pad signal so scipy.signal.stft (boundary=None) includes the tail.
    # Remove the channel's stationary bias before tapering or zero padding.
    n_frames = 1 + (max(0, original_size - nperseg) + hop_samples - 1) // hop_samples
    padded = np.zeros(nperseg + (n_frames - 1) * hop_samples, dtype=np.float64)
    ac = padded[:original_size]
    np.subtract(signal, signal[0], dtype=np.float64, out=ac)
    ac -= ac.mean()
    whole_ratio = _whole_subsonic_ratio(ac, samplerate, cutoff_hz, silence_rms)
    if not include_windows or whole_ratio < minimum_whole_ratio_db:
        return whole_ratio, []

    results = _windowed_subsonic_ratios(
        padded,
        ac,
        samplerate,
        cutoff_hz,
        _SubsonicWindowSpec(nperseg, hop_samples, n_frames, abs_gate_db, silence_rms),
    )
    return whole_ratio, results


# ---------------------------------------------------------------------------
# Windowed stereo correlation + mono folddown
# ---------------------------------------------------------------------------

def _centered_energy(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center and scale owned rows in place. Return their scaled norm² and log energy."""
    # Keep constant rows exactly silent and tiny fold residuals above underflow.
    rows -= rows[:, :1].copy()
    scale = np.maximum(rows.max(axis=1), -rows.min(axis=1))
    scale[scale == 0] = 1.0
    rows /= scale[:, None]
    rows -= rows.mean(axis=1, keepdims=True)
    power = np.einsum("ij,ij->i", rows, rows)
    with np.errstate(divide="ignore"):
        return power, np.log(power) + 2 * np.log(scale)


def _stereo_readings(left: np.ndarray, right: np.ndarray):
    """Measure each row independently over its real samples (no padding)."""
    # Fold before centering the channels. Separate centering can lose a real
    # residual, and forming the average here can underflow at a deep null.
    folded = np.add(left, right, dtype=np.float64)
    reference = folded[:, :1].copy()
    # TwoSum recovers the rounding residual of L+R. Remove the large
    # common DC term before adding the residual back. This preserves small
    # AC alongside a DC offset, as well as a deep null in the stereo fold.
    for start in range(0, folded.shape[1], 65536):
        sl = slice(start, start + 65536)
        high = folded[:, sl]
        left_blk, right_blk = left[:, sl], right[:, sl]
        virtual_r = high - left_blk
        low = (left_blk - (high - virtual_r)) + (right_blk - virtual_r)
        high -= reference
        high += low
    _, log_fold = _centered_energy(folded)
    del folded, high
    l_ac = left.astype(np.float64)
    r_ac = right.astype(np.float64)
    norm_l, log_l = _centered_energy(l_ac)
    norm_r, log_r = _centered_energy(r_ac)
    denom = np.sqrt(norm_l) * np.sqrt(norm_r)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.clip(np.einsum("ij,ij->i", l_ac, r_ac) / denom, -1, 1)
        log_stereo = np.logaddexp(log_l, log_r)
        loss = (10 / math.log(10)) * (log_stereo + math.log(2) - log_fold)
    loss = np.where(np.isneginf(log_stereo), 0.0, np.maximum(loss, 0.0))
    return corr, loss, np.maximum(log_l, log_r)


def _twosum_shifted_fold(
    l_blk: np.ndarray, r_blk: np.ndarray, ref: float, f0: float = 0.0
) -> np.ndarray:
    """Compute (L + R) - ref + low - f0 with TwoSum rounding-residual recovery."""
    high = np.add(l_blk, r_blk, dtype=np.float64)
    virtual_r = high - l_blk
    low = (l_blk - (high - virtual_r)) + (r_blk - virtual_r)
    high -= ref
    high += low
    if f0 != 0.0:
        high -= f0
    return high


def _accum_abs_peak(current: float, arr: np.ndarray) -> float:
    """Propagate max(|arr|) while preserving NaN and +Inf (matching np.maximum)."""
    return float(np.maximum(current, np.maximum(arr.max(), -arr.min())))


def _log_scaled_energy(power: float, scale: float) -> float:
    """Return log(power * scale**2) preserving NaN and mapping zero power to -inf."""
    if math.isnan(power) or math.isnan(scale):
        return math.nan
    return (math.log(power) + 2.0 * math.log(scale)) if power > 0.0 else -math.inf


def _whole_stereo_scales_and_means(
    left: np.ndarray,
    right: np.ndarray,
    refs: tuple[float, float, float, float],
    chunk: int = 65536,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute exact streaming peak scales and scaled means for whole-file stereo."""
    ref_l, ref_r, ref_f, f0 = refs
    n = left.size
    max_f = max_l = max_r = 0.0
    raw_f = raw_l = raw_r = 0.0
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        l_blk = np.asarray(left[sl], dtype=np.float64)
        r_blk = np.asarray(right[sl], dtype=np.float64)
        f_blk = _twosum_shifted_fold(l_blk, r_blk, ref_f, f0)
        max_f = _accum_abs_peak(max_f, f_blk)
        ls, rs = l_blk - ref_l, r_blk - ref_r
        max_l = _accum_abs_peak(max_l, ls)
        max_r = _accum_abs_peak(max_r, rs)
        raw_f += float(np.sum(f_blk))
        raw_l += float(np.sum(ls))
        raw_r += float(np.sum(rs))

    sf_v = math.nan if not math.isfinite(max_f) else (max_f if max_f > 0.0 else 1.0)
    sl_v = math.nan if not math.isfinite(max_l) else (max_l if max_l > 0.0 else 1.0)
    sr_v = math.nan if not math.isfinite(max_r) else (max_r if max_r > 0.0 else 1.0)
    need_f = math.isfinite(sf_v) and (sf_v > 1e100 or not math.isfinite(raw_f))
    need_l = math.isfinite(sl_v) and (sl_v > 1e100 or not math.isfinite(raw_l))
    need_r = math.isfinite(sr_v) and (sr_v > 1e100 or not math.isfinite(raw_r))
    if not (need_f or need_l or need_r):
        mean_f = math.nan if math.isnan(sf_v) else (raw_f / sf_v) / n
        mean_l = math.nan if math.isnan(sl_v) else (raw_l / sl_v) / n
        mean_r = math.nan if math.isnan(sr_v) else (raw_r / sr_v) / n
        return (sf_v, sl_v, sr_v), (mean_f, mean_l, mean_r)
    sum_f = sum_l = sum_r = 0.0
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        l_blk = np.asarray(left[sl], dtype=np.float64)
        r_blk = np.asarray(right[sl], dtype=np.float64)
        if need_f:
            sum_f += float(np.sum(_twosum_shifted_fold(l_blk, r_blk, ref_f, f0) / sf_v))
        if need_l:
            sum_l += float(np.sum((l_blk - ref_l) / sl_v))
        if need_r:
            sum_r += float(np.sum((r_blk - ref_r) / sr_v))
    mean_f = (sum_f / n) if need_f else (math.nan if math.isnan(sf_v) else (raw_f / sf_v) / n)
    mean_l = (sum_l / n) if need_l else (math.nan if math.isnan(sl_v) else (raw_l / sl_v) / n)
    mean_r = (sum_r / n) if need_r else (math.nan if math.isnan(sr_v) else (raw_r / sr_v) / n)
    return (sf_v, sl_v, sr_v), (mean_f, mean_l, mean_r)


def _whole_stereo_reading(left: np.ndarray, right: np.ndarray) -> tuple[float, float, float]:
    """Streaming TwoSum whole-track stereo correlation and mono loss (bounded memory)."""
    chunk = 65536
    ref_l = float(np.float64(left[0]))
    ref_r = float(np.float64(right[0]))
    with np.errstate(over="ignore", invalid="ignore"):
        ref_f = float(np.float64(ref_l) + np.float64(ref_r))
        f0 = float(_twosum_shifted_fold(np.asarray(left[:1], dtype=np.float64),
                                        np.asarray(right[:1], dtype=np.float64), ref_f)[0])
        refs = (ref_l, ref_r, ref_f, f0)
        (sf_v, sl_v, sr_v), (mean_f, mean_l, mean_r) = _whole_stereo_scales_and_means(
            left, right, refs, chunk
        )
        if math.isnan(sf_v) and math.isnan(sl_v) and math.isnan(sr_v):
            return math.nan, math.nan, math.nan
        pf = math.nan if math.isnan(sf_v) else 0.0
        pl = math.nan if math.isnan(sl_v) else 0.0
        pr = math.nan if math.isnan(sr_v) else 0.0
        dot_lr = math.nan if (math.isnan(sl_v) or math.isnan(sr_v)) else 0.0
        for start in range(0, left.size, chunk):
            sl = slice(start, start + chunk)
            l_blk = np.asarray(left[sl], dtype=np.float64)
            r_blk = np.asarray(right[sl], dtype=np.float64)
            if not math.isnan(sf_v):
                f_ac = _twosum_shifted_fold(l_blk, r_blk, ref_f, f0) / sf_v - mean_f
                pf += float(np.dot(f_ac, f_ac))
            l_ac = ((l_blk - ref_l) / sl_v - mean_l) if not math.isnan(sl_v) else None
            r_ac = ((r_blk - ref_r) / sr_v - mean_r) if not math.isnan(sr_v) else None
            if l_ac is not None:
                pl += float(np.dot(l_ac, l_ac))
            if r_ac is not None:
                pr += float(np.dot(r_ac, r_ac))
            if l_ac is not None and r_ac is not None:
                dot_lr += float(np.dot(l_ac, r_ac))

    with np.errstate(divide="ignore", invalid="ignore"):
        log_fold = _log_scaled_energy(pf, sf_v)
        log_l = _log_scaled_energy(pl, sl_v)
        log_r = _log_scaled_energy(pr, sr_v)
        denom = math.sqrt(pl) * math.sqrt(pr) if (pl >= 0.0 and pr >= 0.0) else math.nan
        corr = float(np.clip(dot_lr / denom, -1.0, 1.0)) if (math.isfinite(denom) and denom > 0.0) else math.nan
        log_stereo = float(np.logaddexp(log_l, log_r))
        if math.isnan(log_stereo) or math.isnan(log_fold):
            loss = math.nan
        elif math.isinf(log_stereo) and log_stereo < 0.0:
            loss = 0.0
        elif math.isinf(log_fold) and log_fold < 0.0:
            loss = math.inf
        else:
            loss = max(0.0, (10.0 / math.log(10.0)) * (log_stereo + math.log(2.0) - log_fold))
    return corr, loss, float(np.maximum(log_l, log_r))


def windowed_stereo_correlation(
    left: np.ndarray,
    right: np.ndarray,
    samplerate: int,
    window_ms: int = DEFAULT_STEREO_WINDOW_MS,
    silence_rms: float = 1e-7,
    *,
    include_windows: bool = True,
) -> tuple[float, float, list[tuple[int, int, float, float]]]:
    """Whole-file AC Pearson correlation and mono fold-down loss, plus local readings.

    Local windows have inclusive sample bounds and their own silence gate.
    Correlation is undefined when either channel has zero variance. Loss can
    still be measured on a hard-panned signal and is infinite at a full null.
    """
    if (left.ndim != 1 or right.ndim != 1 or not left.size
            or left.size != right.size or samplerate <= 0):
        return math.nan, 0.0, []

    if left.size > 131072:
        whole_corr, whole_loss, whole_log_e = _whole_stereo_reading(left, right)
        whole = (
            np.array([whole_corr], dtype=np.float64),
            np.array([whole_loss], dtype=np.float64),
            np.array([whole_log_e], dtype=np.float64),
        )
    else:
        whole = _stereo_readings(left[None, :], right[None, :])
        whole_corr, whole_loss = float(whole[0][0]), float(whole[1][0])
    results: list[tuple[int, int, float, float]] = []
    if not include_windows:
        return whole_corr, whole_loss, results

    width = max(8, int(samplerate * window_ms / 1000))
    start = 0
    while start < left.size:
        # Group equal-length windows. The final partial window uses only its real frames.
        size = min(width, left.size - start)
        count = min(max(1, 131072 // size), (left.size - start) // size)
        end = start + count * size
        if size == left.size:
            readings = whole
        else:
            readings = _stereo_readings(left[start:end].reshape(count, size),
                                        right[start:end].reshape(count, size))
        corr, loss, log_energy = readings
        gate = 2 * math.log(silence_rms) + math.log(size) if silence_rms > 0 else -math.inf
        for pos, c, db, energy in zip(range(start, end, size), corr, loss, log_energy):
            if energy < gate:
                c = db = math.nan
            results.append((pos, pos + size - 1, float(c), float(db)))
        start = end
    return whole_corr, whole_loss, results
