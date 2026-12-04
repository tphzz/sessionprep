"""Streaming RIFF/WAVE, RF64, and AIFF/AIFC header prober (stdlib-only, L1 utility)."""

from __future__ import annotations

import math
from pathlib import Path
import struct

_MAX_WAV_CHUNKS = 4096
_MAX_SEEK_OFFSET = (1 << 63) - 1


def _decode_ieee_extended80(raw10: bytes) -> float:
    """Decode an 80-bit big-endian IEEE 754 extended float (AIFF ``COMM`` sample rate)."""
    exp_sign, hi, lo = struct.unpack(">HII", raw10)
    sign = -1.0 if (exp_sign & 0x8000) else 1.0
    exp = exp_sign & 0x7FFF
    if exp == 0 and hi == 0 and lo == 0:
        return 0.0
    if exp == 0x7FFF:
        return float("nan")
    mantissa = ((hi << 32) | lo) / float(1 << 63)
    return sign * math.ldexp(mantissa, exp - 16383)


def probe_aiff_header(
    path: Path,
    *,
    max_chunks: int = _MAX_WAV_CHUNKS,
) -> tuple[int, int, int, int] | None:
    """Stream AIFF/AIFC ``FORM`` headers and return ``(sample_rate, channels, bit_depth, frames)``."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
            if len(hdr) < 12 or hdr[:4] != b"FORM" or hdr[8:12] not in (b"AIFF", b"AIFC"):
                return None
            for _ in range(max(1, max_chunks)):
                chdr = fh.read(8)
                if len(chdr) < 8:
                    break
                cid = chdr[:4]
                csz = struct.unpack_from(">I", chdr, 4)[0]
                pad = csz & 1
                if cid == b"COMM" and csz >= 18:
                    comm = fh.read(18)
                    if len(comm) < 18:
                        return None
                    ch, frames, bd = struct.unpack_from(">hIh", comm, 0)
                    sr_f = _decode_ieee_extended80(comm[8:18])
                    if not math.isfinite(sr_f) or sr_f <= 0 or sr_f > 10_000_000 or ch <= 0 or bd < 8 or bd > 64 or (bd % 8) != 0:
                        return None
                    return int(round(sr_f)), ch, bd, frames
                skip = csz + pad
                if skip > _MAX_SEEK_OFFSET:
                    return None
                fh.seek(skip, 1)
    except (OSError, ValueError, OverflowError):
        return None
    return None


def probe_wav_header(
    path: Path,
    *,
    max_chunks: int = _MAX_WAV_CHUNKS,
) -> tuple[int, int, int, int] | None:
    """Stream RIFF/WAVE or RF64 headers and return ``(sample_rate, channels, bit_depth, frames)``.

    Handles ``fmt `` appearing after ``data``, validates RF64 ``ds64`` presence when
    ``data`` reports ``0xFFFFFFFF``, bounds chunk iteration and seek offsets, and returns
    ``None`` on malformed headers or unsupported bit depths (``< 8`` bits).
    """
    try:
        with path.open("rb") as fh:
            riff_hdr = fh.read(12)
            if len(riff_hdr) < 12 or riff_hdr[:4] not in (b"RIFF", b"RF64") or riff_hdr[8:12] != b"WAVE":
                return None
            is_rf64 = riff_hdr[:4] == b"RF64"
            sr = ch = bd = 0
            data_bytes: int | None = None
            rf64_data_size: int | None = None
            seen_fmt = False
            for _ in range(max(1, max_chunks)):
                chdr = fh.read(8)
                if len(chdr) < 8:
                    break
                cid = chdr[:4]
                csz = struct.unpack_from("<I", chdr, 4)[0]
                pad = csz & 1
                if cid == b"ds64" and csz >= 28:
                    ds64 = fh.read(28)
                    if len(ds64) == 28:
                        cand_sz = struct.unpack_from("<Q", ds64, 8)[0]
                        if cand_sz > _MAX_SEEK_OFFSET:
                            return None
                        rf64_data_size = cand_sz
                    fh.seek(csz - len(ds64) + pad, 1)
                elif cid == b"fmt " and csz >= 16:
                    fmt = fh.read(16)
                    if len(fmt) == 16:
                        af, ch, sr, _br, _ba, bd = struct.unpack_from("<HHIIHH", fmt, 0)
                        if af not in (1, 3, 0xFFFE):
                            return None
                        seen_fmt = True
                    fh.seek(csz - len(fmt) + pad, 1)
                elif cid == b"data":
                    if csz == 0xFFFF_FFFF:
                        if not is_rf64 or rf64_data_size is None or rf64_data_size > _MAX_SEEK_OFFSET:
                            return None
                        data_bytes = rf64_data_size
                        skip_bytes = rf64_data_size + (rf64_data_size & 1)
                    else:
                        data_bytes = csz
                        skip_bytes = csz + pad
                    if seen_fmt:
                        break
                    if skip_bytes > _MAX_SEEK_OFFSET:
                        return None
                    fh.seek(skip_bytes, 1)
                else:
                    fh.seek(csz + pad, 1)
                if seen_fmt and data_bytes is not None:
                    break
    except (OSError, ValueError, OverflowError):
        return None
    if not seen_fmt or data_bytes is None or not (1 <= sr <= 10_000_000) or ch <= 0 or not (8 <= bd <= 64) or (bd % 8) != 0:
        return None
    frame_bytes = ch * (bd // 8)
    return sr, ch, bd, data_bytes // frame_bytes


def probe_audio_header(path: Path, *, max_chunks: int = _MAX_WAV_CHUNKS) -> tuple[int, int, int, int] | None:
    """Probe WAV/RF64/BWF or AIFF/AIFC headers and return ``(sample_rate, channels, bit_depth, frames)``."""
    ext = path.suffix.lower()
    if ext in (".aif", ".aiff", ".aifc"):
        return probe_aiff_header(path, max_chunks=max_chunks)
    return probe_wav_header(path, max_chunks=max_chunks)
