"""Pure-DSP Strip Silence engine for non-destructive DAW subclip placement.

Computes a compact channel-linked peak envelope (default 1 ms blocks) once per
audio track so interactive slider drags recompute kept subclip intervals in
<1 ms without re-reading WAV samples.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .models import ParamSpec

STRIP_SCOPE_OFF = "off"
STRIP_SCOPE_GROUP_OPT_IN = "group_opt_in"
STRIP_SCOPE_ALL_TRACKS = "all_tracks"
VALID_STRIP_SCOPES: frozenset[str] = frozenset({
    STRIP_SCOPE_OFF,
    STRIP_SCOPE_GROUP_OPT_IN,
    STRIP_SCOPE_ALL_TRACKS,
})

STRIP_REF_RAW = "raw"
STRIP_REF_POST_GAIN = "post_gain"
VALID_STRIP_REFS: frozenset[str] = frozenset({
    STRIP_REF_RAW,
    STRIP_REF_POST_GAIN,
})

STRIP_ALL_SILENT_KEEP_WHOLE = "keep_whole_warn"
STRIP_ALL_SILENT_SKIP_EMPTY = "skip_empty"
VALID_STRIP_ALL_SILENT: frozenset[str] = frozenset({
    STRIP_ALL_SILENT_KEEP_WHOLE,
    STRIP_ALL_SILENT_SKIP_EMPTY,
})

STRIP_OVERRIDE_FOLLOW = "follow_group"
STRIP_OVERRIDE_FORCE_ON = "force_on"
STRIP_OVERRIDE_FORCE_OFF = "force_off"
STRIP_OVERRIDE_CUSTOM = "custom"
VALID_STRIP_OVERRIDES: frozenset[str] = frozenset({
    STRIP_OVERRIDE_FOLLOW,
    STRIP_OVERRIDE_FORCE_ON,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_CUSTOM,
})

# Built-in conservative opt-in groups (spot mics & intermittent sources).
DEFAULT_STRIP_OPT_IN_GROUPS: frozenset[str] = frozenset({
    "kick",
    "snare",
    "toms",
    "vox",
    "bgs",
    "fx",
})


def _clamp_finite(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, num))


def default_group_strip_silence(group_name: str, *, is_new_group: bool = False) -> bool:
    """Return default Strip Silence opt-in for a group.

    Newly created user groups default to ``True``; existing built-in group names
    use the conservative opt-in table; unknown legacy groups default to ``False``.
    """
    if is_new_group:
        return True
    return group_name.strip().lower() in DEFAULT_STRIP_OPT_IN_GROUPS


@dataclass(frozen=True)
class StripSilenceParams:
    """Conservative Pro Tools-style Strip Silence parameters."""

    threshold_db: float = -60.0
    min_strip_duration_ms: float = 1500.0
    start_pad_ms: float = 25.0
    end_pad_ms: float = 100.0
    micro_fade_ms: float = 3.0
    detection_ref: str = STRIP_REF_RAW
    all_silent_policy: str = STRIP_ALL_SILENT_KEEP_WHOLE

    def validated(self) -> StripSilenceParams:
        """Return a copy with all fields clamped to safe valid ranges."""
        det_ref = self.detection_ref if self.detection_ref in VALID_STRIP_REFS else STRIP_REF_RAW
        policy = (
            self.all_silent_policy
            if self.all_silent_policy in VALID_STRIP_ALL_SILENT
            else STRIP_ALL_SILENT_KEEP_WHOLE
        )
        return StripSilenceParams(
            threshold_db=_clamp_finite(self.threshold_db, -60.0, -96.0, -6.0),
            min_strip_duration_ms=_clamp_finite(self.min_strip_duration_ms, 1500.0, 10.0, 10000.0),
            start_pad_ms=_clamp_finite(self.start_pad_ms, 25.0, 0.0, 2000.0),
            end_pad_ms=_clamp_finite(self.end_pad_ms, 100.0, 0.0, 5000.0),
            micro_fade_ms=_clamp_finite(self.micro_fade_ms, 3.0, 0.0, 50.0),
            detection_ref=det_ref,
            all_silent_policy=policy,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, prefix: str = "") -> StripSilenceParams:
        """Build validated parameters from a flat config or custom override mapping."""
        def _get(name: str, fallback: Any) -> Any:
            key = f"{prefix}{name}"
            return data.get(key, fallback)

        return cls(
            threshold_db=_get("threshold_db", -60.0),
            min_strip_duration_ms=_get("min_duration_ms", _get("min_strip_duration_ms", 1500.0)),
            start_pad_ms=_get("start_pad_ms", 25.0),
            end_pad_ms=_get("end_pad_ms", 100.0),
            micro_fade_ms=_get("micro_fade_ms", 3.0),
            detection_ref=str(_get("detection_ref", STRIP_REF_RAW) or STRIP_REF_RAW),
            all_silent_policy=str(
                _get("all_silent_policy", STRIP_ALL_SILENT_KEEP_WHOLE) or STRIP_ALL_SILENT_KEEP_WHOLE
            ),
        ).validated()

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters into a JSON-safe override dictionary."""
        v = self.validated()
        return {
            "threshold_db": v.threshold_db,
            "min_duration_ms": v.min_strip_duration_ms,
            "start_pad_ms": v.start_pad_ms,
            "end_pad_ms": v.end_pad_ms,
            "micro_fade_ms": v.micro_fade_ms,
            "detection_ref": v.detection_ref,
            "all_silent_policy": v.all_silent_policy,
        }


@dataclass(frozen=True)
class StripPeakEnvelope:
    """Compact channel-linked peak envelope for <1 ms live interval recomputation."""

    block_samples: int
    sample_rate: int
    total_samples: int
    block_peaks_linear: np.ndarray


@dataclass(frozen=True)
class StripRegion:
    """One kept non-destructive audio subclip region in exact file sample coordinates."""

    start_sample: int
    end_sample: int
    fade_in_samples: int = 0
    fade_out_samples: int = 0

    @property
    def length_samples(self) -> int:
        return self.end_sample - self.start_sample


@dataclass(frozen=True)
class StripSilenceResult:
    """Computed Strip Silence regions and summary metrics for one audio track."""

    regions: tuple[StripRegion, ...]
    total_samples: int
    kept_samples: int
    stripped_ratio: float
    all_below_threshold: bool
    kept_whole_fallback: bool


@dataclass(frozen=True)
class ResolvedTrackStrip:
    """Effective Strip Silence decision for one track after scope, group, and override resolution."""

    enabled: bool
    mode: str  # follow_group | force_on | force_off | custom
    group_opt_in: bool
    scope: str
    params: StripSilenceParams


_FLOAT32_MAX = float(np.finfo(np.float32).max)
_INTEGER_PCM_SUBTYPES: frozenset[str] = frozenset({
    "PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32",
    "ALAW", "ULAW", "IMA_ADPCM", "MS_ADPCM",
    "G721_32", "G723_24", "G723_40",
    "DWVW_12", "DWVW_16", "DWVW_24", "DWVW_N",
})


def _block_sample_count(sample_rate: int, block_ms: float) -> int:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if not math.isfinite(block_ms) or block_ms <= 0.0:
        raise ValueError(f"block_ms must be positive, got {block_ms}")
    return max(1, int(round(sample_rate * block_ms / 1000.0)))


def _chunk_block_peaks(
    chunk: np.ndarray,
    block_samples: int,
    *,
    in_place: bool = False,
    check_nonfinite: bool = True,
) -> np.ndarray:
    if chunk.size == 0:
        return np.empty(0, dtype=np.float32)
    if chunk.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D audio array, got shape {chunk.shape}")
    if in_place and chunk.dtype == np.float32 and chunk.flags.writeable:
        work = chunk
    else:
        work = np.array(chunk, dtype=np.float32, copy=True)
    if check_nonfinite:
        np.nan_to_num(work, copy=False, nan=0.0, posinf=_FLOAT32_MAX, neginf=_FLOAT32_MAX)
    np.abs(work, out=work)

    n = work.shape[0]
    n_full = n // block_samples
    rem = n % block_samples
    parts: list[np.ndarray] = []
    if n_full > 0:
        stride = block_samples * work.shape[1] if work.ndim == 2 else block_samples
        full_slice = work[: n_full * block_samples]
        if not full_slice.flags.c_contiguous:
            full_slice = np.ascontiguousarray(full_slice)
        parts.append(full_slice.reshape(n_full, stride).max(axis=1))
    if rem > 0:
        parts.append(np.array([float(work[n_full * block_samples :].max())], dtype=np.float32))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def compute_peak_envelope(
    audio: np.ndarray,
    sample_rate: int,
    *,
    block_ms: float = 1.0,
    chunk_blocks: int = 8192,
) -> StripPeakEnvelope:
    """Compute a channel-linked block peak envelope from normalized floating-point audio.

    *audio* must be a 1D ``(samples,)`` or 2D ``(samples, channels)`` floating-point
    array in normalized ``[-1.0, 1.0]`` scale (or ``>1.0`` for 32-bit float headroom).
    Slices input in bounded chunks so long high-sample-rate stems keep temporary RAM
    usage to a few megabytes.
    """
    block_samples = _block_sample_count(sample_rate, block_ms)
    arr = np.asarray(audio)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size == 0:
        return StripPeakEnvelope(block_samples, sample_rate, 0, np.empty(0, dtype=np.float32))
    total_samples = int(arr.shape[0])
    step = max(block_samples, block_samples * max(1, int(chunk_blocks)))
    peak_chunks = [_chunk_block_peaks(arr[i : i + step], block_samples) for i in range(0, total_samples, step)]
    peaks = np.concatenate(peak_chunks) if len(peak_chunks) > 1 else peak_chunks[0]
    return StripPeakEnvelope(
        block_samples=block_samples,
        sample_rate=sample_rate,
        total_samples=total_samples,
        block_peaks_linear=peaks,
    )


def compute_peak_envelope_for_file(
    path: str | Path,
    *,
    block_ms: float = 1.0,
    chunk_blocks: int = 8192,
) -> StripPeakEnvelope:
    """Stream an audio file in block-aligned chunks to compute its channel-linked peak envelope.

    Carries any short-read remainder (``< block_samples``) across reads so block indices
    always map strictly to ``b * block_samples`` with zero boundary drift.
    """
    with sf.SoundFile(str(path), mode="r") as f:
        sr = int(f.samplerate)
        check_nonfinite = str(getattr(f, "subtype", "") or "").upper() not in _INTEGER_PCM_SUBTYPES
        block_samples = _block_sample_count(sr, block_ms)
        read_frames = max(block_samples, block_samples * max(1, int(chunk_blocks)))
        peak_chunks: list[np.ndarray] = []
        carry: np.ndarray | None = None
        total_samples = 0
        while True:
            data = f.read(read_frames, dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                break
            total_samples += int(data.shape[0])
            buf = np.concatenate((carry, data), axis=0) if carry is not None else data
            n_full = buf.shape[0] // block_samples
            if n_full > 0:
                full_len = n_full * block_samples
                tail = buf[full_len:].copy() if full_len < buf.shape[0] else None
                peak_chunks.append(
                    _chunk_block_peaks(
                        buf[:full_len], block_samples, in_place=True, check_nonfinite=check_nonfinite,
                    )
                )
                carry = tail
            else:
                carry = buf
        if carry is not None and carry.shape[0] > 0:
            peak_chunks.append(
                _chunk_block_peaks(carry, block_samples, in_place=True, check_nonfinite=check_nonfinite)
            )
    peaks = np.concatenate(peak_chunks) if peak_chunks else np.empty(0, dtype=np.float32)
    return StripPeakEnvelope(
        block_samples=block_samples,
        sample_rate=sr,
        total_samples=total_samples,
        block_peaks_linear=peaks,
    )


def compute_peak_envelopes_parallel(
    paths: Sequence[str | Path],
    *,
    block_ms: float = 1.0,
    max_workers: int | None = None,
    ignore_errors: bool = False,
) -> dict[str, StripPeakEnvelope]:
    """Compute peak envelopes for multiple audio files concurrently via a thread pool.

    When *ignore_errors* is True, unreadable or corrupt files are omitted instead of
    aborting the batch so per-track callers can handle and report each failure cleanly.
    """
    unique: list[str] = list(dict.fromkeys(str(p) for p in paths if p))
    if not unique:
        return {}

    def _safe_one(p: str) -> StripPeakEnvelope | None:
        if not ignore_errors:
            return compute_peak_envelope_for_file(p, block_ms=block_ms)
        try:
            return compute_peak_envelope_for_file(p, block_ms=block_ms)
        except Exception:
            return None

    if len(unique) == 1:
        env = _safe_one(unique[0])
        return {unique[0]: env} if env is not None else {}
    workers = max_workers or min(8, max(2, os.cpu_count() or 4), len(unique))
    results: dict[str, StripPeakEnvelope] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, env in zip(unique, pool.map(_safe_one, unique)):
            if env is not None:
                results[key] = env
    return results


def _merge_and_fade_intervals(
    intervals: list[tuple[int, int]],
    total_samples: int,
    start_pad_samples: int,
    end_pad_samples: int,
    fade_samples: int,
) -> tuple[StripRegion, ...]:
    merged: list[list[int]] = []
    for raw_start, raw_end in intervals:
        s = max(0, raw_start - start_pad_samples)
        e = min(total_samples, raw_end + end_pad_samples)
        if s >= e:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    regions: list[StripRegion] = []
    for s, e in merged:
        length = e - s
        half = length // 2
        f_in = 0 if s == 0 else min(fade_samples, half)
        f_out = 0 if e == total_samples else min(fade_samples, half)
        regions.append(StripRegion(s, e, fade_in_samples=f_in, fade_out_samples=f_out))
    return tuple(regions)


def _active_block_mask(peaks: np.ndarray, params: StripSilenceParams, gain_db: float) -> np.ndarray:
    """Compute boolean active-block mask safely across extreme gains and NumPy 1.x/2.x."""
    if params.detection_ref == STRIP_REF_POST_GAIN:
        if math.isinf(gain_db) and gain_db < 0.0:
            return np.zeros(peaks.shape, dtype=bool)
        eff_gain_db = gain_db if math.isfinite(gain_db) else 0.0
    else:
        eff_gain_db = 0.0

    eff_thr_db = params.threshold_db - eff_gain_db
    if eff_thr_db > 760.0:
        return np.zeros(peaks.shape, dtype=bool)
    if eff_thr_db < -740.0:
        return peaks > np.float32(0.0)
    thr_f32 = np.float32(10.0 ** (eff_thr_db / 20.0))
    return (peaks > np.float32(0.0)) & (peaks >= thr_f32)


def _vectorized_bridged_intervals(
    active: np.ndarray,
    block_samples: int,
    total_samples: int,
    min_gap_samples: int,
) -> list[tuple[int, int]]:
    """Vectorized active-run extraction and inter-run gap bridging (<2 ms even on 150k chatter runs)."""
    changes = np.flatnonzero(active[1:] != active[:-1]) + 1
    if active[0]:
        run_starts = np.concatenate(([0], changes[1::2]))
        run_ends = np.concatenate((changes[0::2], [active.size])) if active[-1] else changes[0::2]
    else:
        run_starts = changes[0::2]
        run_ends = np.concatenate((changes[1::2], [active.size])) if active[-1] else changes[1::2]

    s_all = np.minimum(total_samples, run_starts * block_samples)
    e_all = np.minimum(total_samples, run_ends * block_samples)
    if s_all.size > 1:
        cut_idx = np.flatnonzero((s_all[1:] - e_all[:-1]) >= min_gap_samples)
        b_starts = np.concatenate((s_all[:1], s_all[cut_idx + 1]))
        b_ends = np.concatenate((e_all[cut_idx], e_all[-1:]))
    else:
        b_starts, b_ends = s_all, e_all
    return list(zip(b_starts.tolist(), b_ends.tolist()))


def compute_strip_regions_from_envelope(
    env: StripPeakEnvelope,
    params: StripSilenceParams,
    *,
    gain_db: float = 0.0,
) -> StripSilenceResult:
    """Compute kept subclip regions from a cached :class:`StripPeakEnvelope` (<1 ms typical).

    Matches Pro Tools Strip Silence semantics: ``min_strip_duration_ms`` bridges internal
    inter-phrase silent gaps, leading/trailing silence trims to ``start_pad_ms`` / ``end_pad_ms``,
    and unfiltered peak detection leaves DC-biased tracks above threshold untouched (fail-safe).
    """
    v = params.validated()
    total = env.total_samples
    if total < 0:
        raise ValueError(f"total_samples must be non-negative, got {total}")
    if total == 0 or env.block_peaks_linear.size == 0:
        return StripSilenceResult((), total, 0, 0.0, True, False)
    if env.block_samples <= 0 or env.sample_rate <= 0:
        raise ValueError(
            f"Envelope requires positive block_samples and sample_rate, "
            f"got block_samples={env.block_samples}, sample_rate={env.sample_rate}"
        )

    active = _active_block_mask(env.block_peaks_linear, v, gain_db)
    if not bool(np.any(active)):
        if v.all_silent_policy == STRIP_ALL_SILENT_KEEP_WHOLE:
            whole = (StripRegion(0, total, 0, 0),)
            return StripSilenceResult(whole, total, total, 0.0, True, True)
        return StripSilenceResult((), total, 0, 1.0, True, False)

    min_gap_samples = int(round(v.min_strip_duration_ms * env.sample_rate / 1000.0))
    bridged = _vectorized_bridged_intervals(active, env.block_samples, total, min_gap_samples)
    start_pad = int(round(v.start_pad_ms * env.sample_rate / 1000.0))
    end_pad = int(round(v.end_pad_ms * env.sample_rate / 1000.0))
    fade_smp = int(round(v.micro_fade_ms * env.sample_rate / 1000.0))
    regions = _merge_and_fade_intervals(bridged, total, start_pad, end_pad, fade_smp)
    kept = sum(r.length_samples for r in regions)
    ratio = max(0.0, min(1.0, 1.0 - (kept / float(total))))
    return StripSilenceResult(regions, total, kept, ratio, False, False)


def compute_strip_regions_for_file(
    path: str | Path,
    params: StripSilenceParams,
    *,
    gain_db: float = 0.0,
    block_ms: float = 1.0,
) -> StripSilenceResult:
    """Convenience helper computing Strip Silence regions directly from an audio file on disk."""
    env = compute_peak_envelope_for_file(path, block_ms=block_ms)
    return compute_strip_regions_from_envelope(env, params, gain_db=gain_db)


def resolve_track_strip_decision(
    *,
    scope: str,
    group_opt_in: bool,
    base_params: StripSilenceParams,
    override: Mapping[str, Any] | None = None,
) -> ResolvedTrackStrip:
    """Resolve effective per-track Strip Silence enabled state and parameters."""
    eff_scope = scope if scope in VALID_STRIP_SCOPES else STRIP_SCOPE_GROUP_OPT_IN
    validated_base = base_params.validated()
    raw_mode = str((override or {}).get("mode", STRIP_OVERRIDE_FOLLOW) or STRIP_OVERRIDE_FOLLOW)
    mode = raw_mode if raw_mode in VALID_STRIP_OVERRIDES else STRIP_OVERRIDE_FOLLOW

    if mode == STRIP_OVERRIDE_FORCE_OFF:
        return ResolvedTrackStrip(False, mode, group_opt_in, eff_scope, validated_base)
    if mode == STRIP_OVERRIDE_FORCE_ON:
        return ResolvedTrackStrip(True, mode, group_opt_in, eff_scope, validated_base)
    if mode == STRIP_OVERRIDE_CUSTOM:
        custom_map = (override or {}).get("params")
        merged = {**validated_base.to_dict(), **(custom_map if isinstance(custom_map, Mapping) else {})}
        return ResolvedTrackStrip(
            True, mode, group_opt_in, eff_scope, StripSilenceParams.from_mapping(merged)
        )

    if eff_scope == STRIP_SCOPE_OFF:
        enabled = False
    elif eff_scope == STRIP_SCOPE_ALL_TRACKS:
        enabled = True
    else:
        enabled = bool(group_opt_in)
    return ResolvedTrackStrip(enabled, STRIP_OVERRIDE_FOLLOW, group_opt_in, eff_scope, validated_base)


def merge_kept_regions(
    region_lists: Sequence[Sequence[StripRegion]],
) -> tuple[StripRegion, ...]:
    """Return sorted non-overlapping union of kept regions across multiple tracks.

    In multi-track Strip Silence monitoring, gaps outside this union are *shared gaps*
    where every selected track is simultaneously silent, so ``Skip`` and ``Stop``
    act strictly on shared gaps while individually stripped tracks are muted in the sum.
    """
    intervals: list[tuple[int, int]] = []
    for regions in region_lists:
        for reg in regions:
            if reg.end_sample > reg.start_sample:
                intervals.append((int(reg.start_sample), int(reg.end_sample)))
    if not intervals:
        return ()
    intervals.sort()
    merged: list[StripRegion] = []
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append(StripRegion(cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append(StripRegion(cur_s, cur_e))
    return tuple(merged)


_STRIP_SCOPE_LABELS = {
    STRIP_SCOPE_OFF: "Off",
    STRIP_SCOPE_GROUP_OPT_IN: "Opt-in by group (per-track override)",
    STRIP_SCOPE_ALL_TRACKS: "All audio tracks (per-track override)",
}
_STRIP_REF_LABELS = {
    STRIP_REF_RAW: "Raw source audio (pre-gain)",
    STRIP_REF_POST_GAIN: "Post-gain audio (after Track Gain)",
}
_STRIP_ALL_SILENT_LABELS = {
    STRIP_ALL_SILENT_KEEP_WHOLE: "Keep whole clip untouched + warn",
    STRIP_ALL_SILENT_SKIP_EMPTY: "Create empty track (no clips placed)",
}


def build_strip_silence_params(prefix: str) -> list[ParamSpec]:
    """Return the unified 8-parameter Strip Silence schema for any DAW processor."""
    return [
        ParamSpec(
            key=f"{prefix}scope", type=str, default=STRIP_SCOPE_GROUP_OPT_IN,
            choices=[STRIP_SCOPE_OFF, STRIP_SCOPE_GROUP_OPT_IN, STRIP_SCOPE_ALL_TRACKS],
            choice_labels=_STRIP_SCOPE_LABELS, label="Strip Silence Scope",
            description="Controls which audio tracks receive non-destructive Strip Silence subclip placement.",
        ),
        ParamSpec(
            key=f"{prefix}threshold_db", type=float, default=-60.0, min=-96.0, max=-6.0,
            widget_hint="slider", label="Strip Threshold (dB)",
            description="Peak level below which audio is treated as silence when creating non-destructive subclips.",
        ),
        ParamSpec(
            key=f"{prefix}min_duration_ms", type=int, default=1500, min=10, max=10000,
            widget_hint="slider", label="Min Strip Duration (ms)",
            description="Minimum silent gap duration between active phrases before splitting into separate subclips.",
        ),
        ParamSpec(
            key=f"{prefix}start_pad_ms", type=int, default=25, min=0, max=2000,
            widget_hint="slider", label="Clip Start Pad (ms)",
            description="Pre-roll margin added before each detected audio onset to preserve breath and attack transients.",
        ),
        ParamSpec(
            key=f"{prefix}end_pad_ms", type=int, default=100, min=0, max=5000,
            widget_hint="slider", label="Clip End Pad (ms)",
            description="Release margin added after each active phrase to protect natural decay and room tails.",
        ),
        ParamSpec(
            key=f"{prefix}micro_fade_ms", type=float, default=3.0, min=0.0, max=50.0,
            widget_hint="slider", label="Boundary Micro-Fade (ms)",
            description="Non-overlapping fade-in/fade-out length written on internal Strip Silence cut edges (0 disables).",
        ),
        ParamSpec(
            key=f"{prefix}detection_ref", type=str, default=STRIP_REF_RAW,
            choices=[STRIP_REF_RAW, STRIP_REF_POST_GAIN], choice_labels=_STRIP_REF_LABELS,
            label="Detection Reference",
            description="Whether Strip Threshold is evaluated against raw source peaks or post-Track Gain peaks.",
        ),
        ParamSpec(
            key=f"{prefix}all_silent_policy", type=str, default=STRIP_ALL_SILENT_KEEP_WHOLE,
            choices=[STRIP_ALL_SILENT_KEEP_WHOLE, STRIP_ALL_SILENT_SKIP_EMPTY],
            choice_labels=_STRIP_ALL_SILENT_LABELS, label="If Entire Track Is Below Threshold",
            description="Safety behavior when every block of an opted-in track falls below Strip Threshold.",
        ),
    ]
