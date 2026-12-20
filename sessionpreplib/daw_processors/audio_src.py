"""Shared streaming WAV conversion and polyphase sample-rate conversion (SRC) helpers.

Used by offline DAW media stagers (Pro Tools ``.ptx`` and Logic Pro ``.logicx``)
so sample-rate conversion, non-finite sample validation, and fixed-point clipping
guards remain single-source-of-truth across processors.
"""

from __future__ import annotations

import functools
import logging
import math
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

_STREAM_BLOCK_FRAMES = 65536
_SRC_STREAM_THRESHOLD = 4_000_000
_SRC_BLOCK_FRAMES = 524288
_SRC_OVERLAP_FRAMES = 4096
_SRC_KAISER_BETA = 14.0
_SRC_HALF_PHASES = 64
_SRC_CUTOFF_RATIO = 0.965


@functools.lru_cache(maxsize=32)
def _src_prototype_filter(up: int, down: int) -> np.ndarray:
    """Build a mastering-grade linear-phase Kaiser polyphase prototype filter.

    Normalized to unity DC gain (``scipy.signal.resample_poly`` scales a custom
    1-D window by ``up`` internally). Targets <= +/-0.05 dB passband flatness to
    20 kHz and <= -120 dBFS stopband rejection while keeping input half-length
    far below ``_SRC_OVERLAP_FRAMES``.
    """
    from scipy.signal import firwin

    max_rate = max(1, int(up), int(down))
    half_phases = _SRC_HALF_PHASES
    if max_rate > 512:
        half_phases = max(16, min(half_phases, 32768 // max_rate))
    max_in_half = _SRC_OVERLAP_FRAMES // 8
    max_half_phases = max(16, (max_in_half * max(1, int(up))) // max_rate)
    half_phases = min(half_phases, max_half_phases)
    taps = 2 * half_phases * max_rate + 1
    return np.asarray(
        firwin(taps, _SRC_CUTOFF_RATIO / max_rate, window=("kaiser", _SRC_KAISER_BETA)),
        dtype=np.float64,
    )

BIT_DEPTH_TO_SUBTYPE: dict[int, str] = {
    16: "PCM_16",
    24: "PCM_24",
    32: "FLOAT",
}

SUBTYPE_TO_BIT_DEPTH: dict[str, int] = {
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 32,
}


def verify_float_wav_finite(src: Path) -> None:
    """Validate that a floating-point audio file contains no NaN/Inf samples."""
    with sf.SoundFile(src, "r") as handle:
        while True:
            block = handle.read(_STREAM_BLOCK_FRAMES, dtype="float64", always_2d=False)
            if block.size == 0:
                break
            if not np.all(np.isfinite(block)):
                raise ValueError(f"Non-finite audio samples in {src.name}")


def _stream_convert_same_rate(
    src: Path,
    dst: Path,
    *,
    sample_rate: int,
    bit_depth: int,
    wav_subtype: str,
    channels: int,
    clip_peaks: list[float] | None = None,
) -> tuple[int, int]:
    total_frames = 0
    clipped_peak = 0.0
    with (
        sf.SoundFile(src, "r") as reader,
        sf.SoundFile(
            dst, "w", samplerate=sample_rate, channels=channels, format="WAV", subtype=wav_subtype
        ) as writer,
    ):
        while True:
            block = reader.read(_STREAM_BLOCK_FRAMES, dtype="float64", always_2d=True)
            if block.size == 0:
                break
            if not np.all(np.isfinite(block)):
                raise ValueError(f"Non-finite audio samples in {src.name}")
            if bit_depth in (16, 24):
                peak = float(np.max(np.abs(block)))
                if peak > 1.0:
                    clipped_peak = max(clipped_peak, peak)
                    block = np.clip(block, -1.0, 1.0)
            writer.write(block[:, 0] if channels == 1 else block)
            total_frames += int(block.shape[0])
    if clipped_peak > 1.0:
        if clip_peaks is not None:
            clip_peaks.append(clipped_peak)
        log.warning("Converted audio %s exceeded 0 dBFS (peak=%.4f); clipped to full scale.", src.name, clipped_peak)
    return channels, total_frames


def _stream_resample_wav(
    src: Path,
    dst: Path,
    *,
    target_sr: int,
    bit_depth: int,
    wav_subtype: str,
    src_sr: int,
    channels: int,
    clip_peaks: list[float] | None = None,
) -> tuple[int, int]:
    """Single-pass seek-free polyphase-aligned overlap-save resampler."""
    from scipy.signal import resample_poly

    divisor = math.gcd(target_sr, src_sr)
    up, down = target_sr // divisor, src_sr // divisor
    window = _src_prototype_filter(up, down)
    step = max(down, (_SRC_BLOCK_FRAMES // down) * down)
    overlap = ((_SRC_OVERLAP_FRAMES + down - 1) // down) * down
    total_out = 0
    clipped_peak = 0.0
    with (
        sf.SoundFile(src, "r") as reader,
        sf.SoundFile(
            dst, "w", samplerate=target_sr, channels=channels, format="WAV", subtype=wav_subtype
        ) as writer,
    ):
        buf = np.empty((0, channels), dtype=np.float64)
        buf_start = 0
        pos = 0
        eof = False
        while True:
            need = pos + step + overlap - (buf_start + int(buf.shape[0]))
            if need > 0 and not eof:
                raw = np.asarray(reader.read(need, dtype="float64", always_2d=True), dtype=np.float64)
                if raw.shape[0] < need:
                    eof = True
                if raw.size:
                    if not np.all(np.isfinite(raw)):
                        raise ValueError(f"Non-finite audio samples in {src.name}")
                    buf = raw if buf.shape[0] == 0 else np.concatenate((buf, raw), axis=0)
            avail_end = buf_start + int(buf.shape[0])
            if pos >= avail_end:
                break
            core_end = min(avail_end, pos + step)
            win_end = min(avail_end, core_end + overlap)
            resamp = resample_poly(buf[: win_end - buf_start], up, down, axis=0, window=window)
            out_s = ((pos - buf_start) // down) * up
            out_e = ((core_end - buf_start) * up + down - 1) // down
            chunk = resamp[out_s:out_e]
            if bit_depth in (16, 24) and chunk.size:
                peak = float(np.max(np.abs(chunk)))
                if peak > 1.0:
                    clipped_peak = max(clipped_peak, peak)
                    chunk = np.clip(chunk, -1.0, 1.0)
            writer.write(chunk[:, 0] if channels == 1 else chunk)
            total_out += int(chunk.shape[0])
            pos = core_end
            drop = max(0, pos - overlap - buf_start)
            if drop > 0:
                buf = buf[drop:]
                buf_start += drop
    if clipped_peak > 1.0:
        if clip_peaks is not None:
            clip_peaks.append(clipped_peak)
        log.warning("Resampled audio %s exceeded 0 dBFS (peak=%.4f); clipped to full scale.", src.name, clipped_peak)
    return channels, total_out


def convert_and_write_wav(
    src: Path,
    dst: Path,
    *,
    target_sr: int,
    bit_depth: int,
    wav_subtype: str | None = None,
    clip_peaks: list[float] | None = None,
) -> tuple[int, int]:
    """Convert and/or polyphase-resample *src* to a WAV file at *dst*.

    Returns ``(channels, length_samples)``. If *clip_peaks* is supplied and
    fixed-point conversion clamps samples above full scale, the linear peak
    amplitude (> 1.0) is appended to *clip_peaks*.
    """
    subtype = wav_subtype or BIT_DEPTH_TO_SUBTYPE.get(bit_depth, "PCM_24")
    info = sf.info(src)
    src_sr, channels = int(info.samplerate), int(info.channels)
    if src_sr == target_sr:
        return _stream_convert_same_rate(
            src,
            dst,
            sample_rate=target_sr,
            bit_depth=bit_depth,
            wav_subtype=subtype,
            channels=channels,
            clip_peaks=clip_peaks,
        )
    if int(info.frames) > _SRC_STREAM_THRESHOLD:
        return _stream_resample_wav(
            src,
            dst,
            target_sr=target_sr,
            bit_depth=bit_depth,
            wav_subtype=subtype,
            src_sr=src_sr,
            channels=channels,
            clip_peaks=clip_peaks,
        )
    samples, _sr = sf.read(src, dtype="float64", always_2d=True)
    arr = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite audio samples in {src.name}")
    from scipy.signal import resample_poly

    divisor = math.gcd(target_sr, src_sr)
    up, down = target_sr // divisor, src_sr // divisor
    arr = resample_poly(arr, up, down, axis=0, window=_src_prototype_filter(up, down))
    if bit_depth in (16, 24):
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            if clip_peaks is not None:
                clip_peaks.append(peak)
            log.warning("Resampled audio %s exceeded 0 dBFS (peak=%.4f); clipping to full scale.", src.name, peak)
            arr = np.clip(arr, -1.0, 1.0)
    out_data = arr[:, 0] if arr.shape[1] == 1 else arr
    sf.write(dst, out_data, target_sr, format="WAV", subtype=subtype)
    return int(arr.shape[1]), int(arr.shape[0])
