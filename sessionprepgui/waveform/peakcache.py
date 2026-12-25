"""Pre-computed peak mipmap cache for fast waveform rendering.

Builds a pyramid of per-channel min/max pairs at multiple resolutions
(like Cubase/Reaper peak files).  The renderer picks the mip level that
best matches the current zoom and downsamples to pixel width — avoiding
costly per-paint scans of raw sample arrays.

Binary ``.peaks`` format
------------------------
::

    Header (32 bytes):
      magic         4B   b"SPK1"
      version       u16  1
      channels      u16
      samplerate    u32
      total_samples u64
      source_mtime  u64  (source file mtime as integer ns for staleness)
      n_levels      u16
      reserved      2B

    Per level (repeated n_levels times):
      samples_per_bin  u32
      n_bins           u32
      data             n_bins × channels × 2 × float32  (min, max interleaved)
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from sessionpreplib.topology import TopologyEntry

# Samples-per-bin for each mip level (ascending = coarser)
MIP_BINS = (256, 1024, 4096, 16384)

_MAGIC = b"SPK1"
_VERSION = 1
_HEADER_SIZE = 32
_HEADER_FMT = "<4sHHIQQHxx"  # 4+2+2+4+8+8+2+2 = 32
_LEVEL_HEADER_FMT = "<II"     # samples_per_bin(4) + n_bins(4) = 8


@dataclass
class MipLevel:
    """One resolution level: per-channel min/max arrays."""
    samples_per_bin: int
    # Shape: (n_bins, channels, 2) — last dim is [min, max]
    data: np.ndarray  # float32


@dataclass
class PeakData:
    """Complete peak mipmap for one audio file."""
    channels: int
    samplerate: int
    total_samples: int
    source_mtime: int  # nanosecond mtime of the source file
    levels: list[MipLevel] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_peaks(
    audio_data: np.ndarray,
    samplerate: int,
    source_mtime: int = 0,
) -> PeakData:
    """Compute all mip levels from raw audio data.

    Parameters
    ----------
    audio_data : ndarray
        Shape ``(samples,)`` for mono or ``(samples, channels)``.
    samplerate : int
    source_mtime : int
        Nanosecond mtime of the source file (for staleness check).
    """
    import numpy as np

    if audio_data.ndim == 1:
        audio_data = audio_data[:, np.newaxis]

    n_samples, n_channels = audio_data.shape
    levels: list[MipLevel] = []

    # Reduce contiguous channels and include the last, possibly short, bin.
    channel_arrays = [np.ascontiguousarray(audio_data[:, c]) for c in range(n_channels)]

    for spb in MIP_BINS:
        if not n_samples or (spb > n_samples and spb != MIP_BINS[0]):
            break
        starts = np.arange(0, n_samples, spb)

        ch_data = []
        for c_array in channel_arrays:
            c_mins = np.minimum.reduceat(c_array, starts)
            c_maxs = np.maximum.reduceat(c_array, starts)
            ch_data.append(np.stack([c_mins, c_maxs], axis=-1))

        # Stack into (n_bins, channels, 2)
        data = np.stack(ch_data, axis=1).astype(np.float32)
        levels.append(MipLevel(samples_per_bin=spb, data=data))

    return PeakData(
        channels=n_channels,
        samplerate=samplerate,
        total_samples=n_samples,
        source_mtime=source_mtime,
        levels=levels,
    )


# ---------------------------------------------------------------------------
# Save / Load
# ---------------------------------------------------------------------------

def save_peaks(peak_data: PeakData, path: str) -> None:
    """Write a ``.peaks`` file to *path*."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        header = struct.pack(
            _HEADER_FMT,
            _MAGIC,
            _VERSION,
            peak_data.channels,
            peak_data.samplerate,
            peak_data.total_samples,
            peak_data.source_mtime,
            len(peak_data.levels),
        )
        f.write(header)
        for lvl in peak_data.levels:
            n_bins = lvl.data.shape[0]
            f.write(struct.pack(_LEVEL_HEADER_FMT, lvl.samples_per_bin, n_bins))
            f.write(lvl.data.tobytes())


def load_peaks(path: str, expected_mtime: int | None = None) -> PeakData | None:
    """Read a ``.peaks`` file.  Returns ``None`` if missing, corrupt, or stale.

    Parameters
    ----------
    path : str
        Path to the ``.peaks`` file.
    expected_mtime : int | None
        If given, the source file mtime (in ns).  If it doesn't match the
        stored mtime the cache is considered stale and ``None`` is returned.
    """
    if not os.path.isfile(path):
        return None
    import numpy as np

    try:
        with open(path, "rb") as f:
            raw_header = f.read(_HEADER_SIZE)
            if len(raw_header) < _HEADER_SIZE:
                return None
            (magic, version, channels, samplerate, total_samples,
             source_mtime, n_levels) = struct.unpack(_HEADER_FMT, raw_header)
            if magic != _MAGIC or version != _VERSION:
                return None
            if expected_mtime is not None and source_mtime != expected_mtime:
                return None

            levels: list[MipLevel] = []
            lvl_hdr_size = struct.calcsize(_LEVEL_HEADER_FMT)
            for _ in range(n_levels):
                lvl_hdr = f.read(lvl_hdr_size)
                if len(lvl_hdr) < lvl_hdr_size:
                    return None
                spb, n_bins = struct.unpack(_LEVEL_HEADER_FMT, lvl_hdr)
                data_size = n_bins * channels * 2 * 4  # float32
                raw_data = f.read(data_size)
                if len(raw_data) < data_size:
                    return None
                data = np.frombuffer(raw_data, dtype=np.float32).copy()
                data = data.reshape(n_bins, channels, 2)
                levels.append(MipLevel(samples_per_bin=spb, data=data))

            return PeakData(
                channels=channels,
                samplerate=samplerate,
                total_samples=total_samples,
                source_mtime=source_mtime,
                levels=levels,
            )
    except (OSError, struct.error, ValueError):
        return None


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def _select_mip_level(
    peak_data: PeakData,
    samples_per_pixel: float,
) -> MipLevel:
    """Return the best peak-cache level for the current view density."""
    best_level = peak_data.levels[0]
    for lvl in peak_data.levels:
        if lvl.samples_per_bin <= samples_per_pixel:
            best_level = lvl
        else:
            break
    return best_level


def query_peaks(
    peak_data: PeakData,
    view_start: int,
    view_end: int,
    width: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pick the best mip level and return per-channel ``(mins, maxs)`` arrays.

    Returns a list of ``(mins, maxs)`` tuples, one per channel, each array
    having length *width* (matching the pixel width of the draw area).

    Parameters
    ----------
    peak_data : PeakData
    view_start, view_end : int
        Sample range currently visible.
    width : int
        Pixel width of the waveform draw area.
    """
    import numpy as np

    view_len = view_end - view_start
    if view_len <= 0 or width <= 0 or not peak_data.levels:
        return [(np.zeros(width, dtype=np.float64),
                 np.zeros(width, dtype=np.float64))
                for _ in range(peak_data.channels)]

    # Choose the coarsest mip level that is still no wider than a pixel.
    # If the view is more detailed than the finest cached level, keep using
    # the finest level rather than falling back to the coarsest.
    samples_per_pixel = view_len / width
    best_level = _select_mip_level(peak_data, samples_per_pixel)

    spb = best_level.samples_per_bin
    n_bins = best_level.data.shape[0]

    result: list[tuple[np.ndarray, np.ndarray]] = []
    for ch in range(peak_data.channels):
        mins_out = np.zeros(width, dtype=np.float64)
        maxs_out = np.zeros(width, dtype=np.float64)

        for px in range(width):
            # Sample range for this pixel
            s0 = view_start + px * view_len // width
            s1 = view_start + (px + 1) * view_len // width
            # Map to bin range
            b0 = max(0, s0 // spb)
            b1 = min(n_bins, (s1 + spb - 1) // spb)
            if b0 >= b1:
                b0 = max(0, b1 - 1)
            if b0 < n_bins and b0 < b1:
                chunk = best_level.data[b0:b1, ch, :]  # (k, 2)
                mins_out[px] = chunk[:, 0].min()
                maxs_out[px] = chunk[:, 1].max()

        result.append((mins_out, maxs_out))

    return result


def query_peaks_fast(
    peak_data: PeakData,
    view_start: int,
    view_end: int,
    width: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Vectorised version of :func:`query_peaks` — no Python pixel loop.

    Returns the same ``[(mins, maxs), ...]`` per-channel list but uses
    NumPy reduceat for the inner loop, giving ~50-100× speedup on large views.
    """
    import numpy as np

    view_len = view_end - view_start
    if view_len <= 0 or width <= 0 or not peak_data.levels:
        return [(np.zeros(width, dtype=np.float64),
                 np.zeros(width, dtype=np.float64))
                for _ in range(peak_data.channels)]

    samples_per_pixel = view_len / width
    best_level = _select_mip_level(peak_data, samples_per_pixel)

    spb = best_level.samples_per_bin
    n_bins = best_level.data.shape[0]
    if n_bins <= 0:
        return [(np.zeros(width, dtype=np.float64),
                 np.zeros(width, dtype=np.float64))
                for _ in range(peak_data.channels)]

    # Compute bin edges for each pixel
    px_idx = np.arange(width, dtype=np.int64)
    pixel_start_samples = view_start + px_idx * view_len // width
    pixel_end_samples = view_start + (px_idx + 1) * view_len // width

    bin_starts = np.clip(pixel_start_samples // spb, 0, n_bins - 1).astype(np.intp)
    bin_ends = np.clip((pixel_end_samples + spb - 1) // spb, 1, n_bins).astype(np.intp)
    bin_ends = np.maximum(bin_ends, bin_starts + 1)

    # Vectorised min/max reduction across all channels simultaneously.
    # Because pixel_end[px] == pixel_start[px + 1], bin_ends[px] is either
    # reduceat's segment end or exactly one straddling bin past it.
    end_limit = int(bin_ends[-1])
    lvl = best_level.data[:end_limit]
    mins_2d = np.minimum.reduceat(lvl[:, :, 0], bin_starts, axis=0)
    maxs_2d = np.maximum.reduceat(lvl[:, :, 1], bin_starts, axis=0)

    r_end = np.empty(width, dtype=np.intp)
    if width > 1:
        r_end[:-1] = np.where(bin_starts[1:] > bin_starts[:-1], bin_starts[1:], bin_starts[:-1] + 1)
    r_end[-1] = end_limit

    extra = bin_ends > r_end
    if extra.any():
        extra_idx = bin_ends[extra] - 1
        mins_2d[extra] = np.minimum(mins_2d[extra], best_level.data[extra_idx, :, 0])
        maxs_2d[extra] = np.maximum(maxs_2d[extra], best_level.data[extra_idx, :, 1])

    mins_f64 = np.ascontiguousarray(mins_2d.T, dtype=np.float64)
    maxs_f64 = np.ascontiguousarray(maxs_2d.T, dtype=np.float64)
    return [(mins_f64[ch], maxs_f64[ch]) for ch in range(peak_data.channels)]


def get_source_mtime(filepath: str) -> int:
    """Return the source file mtime as integer nanoseconds."""
    try:
        return os.stat(filepath).st_mtime_ns
    except OSError:
        return 0


def peak_source_key(filepath: str | None) -> str | None:
    """Identify the actual audio file shared by cache producers and previews."""
    return os.path.normcase(os.path.abspath(filepath)) if filepath else None


def peaks_path_for(peaks_dir: str, filepath: str) -> str:
    """Use a relocatable source identity and keep the derived file inside the cache."""
    identity = os.path.normpath(filepath)
    if os.path.isabs(identity):
        try:
            identity = os.path.relpath(identity, os.path.dirname(peaks_dir))
        except ValueError:
            pass  # A shared cache on another Windows drive needs the absolute path.
    digest = hashlib.sha256(os.fsencode(os.path.normcase(identity))).hexdigest()
    # Older stem-only entries can refer to another file with the same mtime.
    return os.path.join(peaks_dir, "by-source", f"{digest}.peaks")


def _collect_single_target_routes(
    entry: TopologyEntry,
    source_peaks: dict[str, PeakData],
) -> tuple[dict[int, tuple[PeakData, int, float]], list[PeakData]] | None:
    """Map each output channel to a single ``(PeakData, src_ch, gain)`` route if exact."""
    out_ch = entry.output_channels
    if out_ch <= 0 or not entry.sources:
        return None

    used: list[PeakData] = []
    seen_names: set[str] = set()
    target_map: dict[int, tuple[PeakData, int, float]] = {}
    ref_sr: int | None = None
    ref_spbs: tuple[int, ...] | None = None

    for src in entry.sources:
        peaks = source_peaks.get(src.input_filename)
        if peaks is None or not peaks.levels:
            return None
        spbs = tuple(lvl.samples_per_bin for lvl in peaks.levels)
        if any(spb <= 0 for spb in spbs):
            return None
        if ref_sr is None:
            ref_sr, ref_spbs = peaks.samplerate, spbs
        elif peaks.samplerate != ref_sr or spbs != ref_spbs:
            return None
        if src.input_filename not in seen_names:
            seen_names.add(src.input_filename)
            used.append(peaks)
        for route in src.routes:
            gain = float(route.gain)
            if not math.isfinite(gain):
                return None
            if not 0 <= route.source_channel < peaks.channels:
                return None
            if not 0 <= route.target_channel < out_ch:
                return None
            if route.target_channel in target_map:
                return None  # Summed target channel cannot be derived from per-channel peaks.
            target_map[route.target_channel] = (peaks, route.source_channel, gain)

    return (target_map, used) if used else None


def compose_entry_peaks(
    entry: TopologyEntry,
    source_peaks: dict[str, PeakData],
) -> PeakData | None:
    """Derive exact ``PeakData`` for a non-summing ``TopologyEntry`` from cached source peaks."""
    collected = _collect_single_target_routes(entry, source_peaks)
    if collected is None:
        return None
    import numpy as np

    target_map, used = collected
    out_ch = entry.output_channels

    if (
        len(used) == 1
        and out_ch == used[0].channels
        and len(target_map) == out_ch
        and all(target_map[c] == (used[0], c, 1.0) for c in range(out_ch))
    ):
        return used[0]

    max_samples = max(p.total_samples for p in used)
    ref_levels = used[0].levels
    levels: list[MipLevel] = []
    for lvl_idx, ref_lvl in enumerate(ref_levels):
        spb = ref_lvl.samples_per_bin
        n_bins = max(p.levels[lvl_idx].data.shape[0] for p in used)
        data = np.zeros((n_bins, out_ch, 2), dtype=np.float32)
        for tgt_ch, (peaks, src_ch, gain) in target_map.items():
            src_lvl = peaks.levels[lvl_idx].data[:, src_ch, :]
            src_bins = src_lvl.shape[0]
            if gain == 1.0:
                data[:src_bins, tgt_ch, :] = src_lvl
            elif gain >= 0.0:
                data[:src_bins, tgt_ch, :] = src_lvl * np.float32(gain)
            else:
                g = np.float32(gain)
                data[:src_bins, tgt_ch, 0] = src_lvl[:, 1] * g
                data[:src_bins, tgt_ch, 1] = src_lvl[:, 0] * g
            if peaks.total_samples < max_samples and peaks.total_samples % spb != 0 and src_bins > 0:
                data[src_bins - 1, tgt_ch, 0] = min(data[src_bins - 1, tgt_ch, 0], np.float32(0.0))
                data[src_bins - 1, tgt_ch, 1] = max(data[src_bins - 1, tgt_ch, 1], np.float32(0.0))
        levels.append(MipLevel(samples_per_bin=spb, data=data))

    return PeakData(
        channels=out_ch,
        samplerate=used[0].samplerate,
        total_samples=max_samples,
        source_mtime=0,
        levels=levels,
    )


def _validate_multi_peak_sources(
    sources: list[tuple[PeakData, list[int] | None]],
) -> tuple[int, tuple[int, ...], int, list[tuple[PeakData, list[int]]]] | None:
    """Validate and normalize multi-track ``PeakData`` sources for stacking."""
    if not sources:
        return None
    ref_sr: int | None = None
    target_spbs: tuple[int, ...] = ()
    max_samples = 0
    normalized: list[tuple[PeakData, list[int]]] = []
    for peaks, ch_keep in sources:
        if peaks is None or not peaks.levels or peaks.channels <= 0:
            return None
        spbs = tuple(lvl.samples_per_bin for lvl in peaks.levels)
        if any(spb <= 0 for spb in spbs):
            return None
        if ref_sr is None:
            ref_sr, target_spbs = peaks.samplerate, spbs
        else:
            if peaks.samplerate != ref_sr:
                return None
            shorter = min(len(spbs), len(target_spbs))
            if spbs[:shorter] != target_spbs[:shorter]:
                return None
            if len(spbs) > len(target_spbs):
                target_spbs = spbs
        if ch_keep is None:
            indices = list(range(peaks.channels))
        elif not ch_keep or any(not 0 <= c < peaks.channels for c in ch_keep):
            return None
        else:
            indices = list(ch_keep)
        max_samples = max(max_samples, peaks.total_samples)
        normalized.append((peaks, indices))
    if ref_sr is None or not target_spbs:
        return None
    for peaks, _ in normalized:
        for lvl_idx in range(len(peaks.levels), len(target_spbs)):
            if peaks.total_samples > target_spbs[lvl_idx]:
                return None
    return ref_sr, target_spbs, max_samples, normalized


def compose_multi_peaks(
    sources: list[tuple[PeakData, list[int] | None]],
) -> PeakData | None:
    """Stack per-channel mipmaps from multiple cached ``PeakData`` objects.

    Supports channel subsets (*channels_to_keep*) and mixed durations (shorter
    tracks are zero-padded to the longest track, including coarser mip levels
    not present in short files).  Returns ``None`` if any source is incompatible.
    """
    validated = _validate_multi_peak_sources(sources)
    if validated is None:
        return None
    import numpy as np

    ref_sr, target_spbs, max_samples, normalized = validated
    if len(normalized) == 1 and normalized[0][1] == list(range(normalized[0][0].channels)):
        return normalized[0][0]

    total_channels = sum(len(indices) for _, indices in normalized)
    levels: list[MipLevel] = []
    for lvl_idx, spb in enumerate(target_spbs):
        n_bins = max(
            p.levels[lvl_idx].data.shape[0]
            for p, _ in normalized
            if lvl_idx < len(p.levels)
        )
        data = np.zeros((n_bins, total_channels, 2), dtype=np.float32)
        dst_ch = 0
        for peaks, indices in normalized:
            dst_end = dst_ch + len(indices)
            if lvl_idx < len(peaks.levels):
                src_lvl = peaks.levels[lvl_idx].data[:, indices, :]
                src_bins = src_lvl.shape[0]
                data[:src_bins, dst_ch:dst_end, :] = src_lvl
                if peaks.total_samples < max_samples and peaks.total_samples % spb != 0 and src_bins > 0:
                    data[src_bins - 1, dst_ch:dst_end, 0] = np.minimum(
                        data[src_bins - 1, dst_ch:dst_end, 0], np.float32(0.0)
                    )
                    data[src_bins - 1, dst_ch:dst_end, 1] = np.maximum(
                        data[src_bins - 1, dst_ch:dst_end, 1], np.float32(0.0)
                    )
            else:
                coarsest = peaks.levels[-1].data[:, indices, :]
                if coarsest.shape[0] > 0 and n_bins > 0:
                    b0_min = coarsest[:, :, 0].min(axis=0)
                    b0_max = coarsest[:, :, 1].max(axis=0)
                    if peaks.total_samples < max_samples and peaks.total_samples < spb:
                        b0_min = np.minimum(b0_min, np.float32(0.0))
                        b0_max = np.maximum(b0_max, np.float32(0.0))
                    data[0, dst_ch:dst_end, 0] = b0_min
                    data[0, dst_ch:dst_end, 1] = b0_max
            dst_ch = dst_end
        levels.append(MipLevel(samples_per_bin=spb, data=data))

    return PeakData(
        channels=total_channels,
        samplerate=ref_sr,
        total_samples=max_samples,
        source_mtime=0,
        levels=levels,
    )
