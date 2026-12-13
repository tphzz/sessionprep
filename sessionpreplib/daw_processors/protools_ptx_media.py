"""Offline Pro Tools session directory & ``Audio Files/`` media stager for pure ``.ptx`` creation."""

from __future__ import annotations

import ctypes
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import logging
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import struct
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

from ..models import TrackContext
from ptxlib.constants import VALID_PROTOOLS_SAMPLE_RATES

log = logging.getLogger(__name__)

_VALID_PROTOOLS_RATES = VALID_PROTOOLS_SAMPLE_RATES
_MAX_SAFE_NAME_LEN = 120
_STREAM_BLOCK_FRAMES = 65536
_SRC_STREAM_THRESHOLD = 4_000_000
_SRC_BLOCK_FRAMES = 524288
_SRC_OVERLAP_FRAMES = 4096

_BIT_DEPTH_TO_SUBTYPE: dict[int, str] = {
    16: "PCM_16",
    24: "PCM_24",
    32: "FLOAT",
}

_SUBTYPE_TO_BIT_DEPTH: dict[str, int] = {
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 32,
}

_SAFE_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')

_WIN_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


@dataclass(frozen=True)
class TargetAudioSpec:
    """Resolved Pro Tools session audio format for offline media staging."""

    sample_rate: int
    bit_depth: int  # 16, 24, or 32 (float)

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate, bool) or self.sample_rate not in _VALID_PROTOOLS_RATES:
            raise ValueError(f"Unsupported Pro Tools sample rate: {self.sample_rate}")
        if isinstance(self.bit_depth, bool) or self.bit_depth not in _BIT_DEPTH_TO_SUBTYPE:
            raise ValueError(f"Unsupported Pro Tools bit depth {self.bit_depth} (expected 16, 24, or 32)")

    @property
    def wav_subtype(self) -> str:
        return _BIT_DEPTH_TO_SUBTYPE[self.bit_depth]


@dataclass(frozen=True)
class StagedAudioFile:
    """Metadata for one WAV file staged into ``<session_dir>/Audio Files/``."""

    source_path: str
    dest_path: str
    filename: str
    relative_path: str  # POSIX relative path, e.g. "Audio Files/Kick.wav"
    sample_rate: int
    bit_depth: int
    channels: int
    length_samples: int
    converted: bool
    file_id8: bytes = b"\x00" * 8
    smpte_umid32: bytes = b"\x00" * 32
    filetime_u64: int = 0


@dataclass(frozen=True)
class StagedSessionDir:
    """Created Pro Tools session directory layout with staged audio files."""

    session_dir: Path
    audio_files_dir: Path
    ptx_path: Path
    spec: TargetAudioSpec
    staged_files: tuple[StagedAudioFile, ...]
    by_source_norm: dict[str, StagedAudioFile]

    def lookup(self, source_path: str | Path) -> StagedAudioFile | None:
        key = os.path.normcase(os.path.realpath(str(source_path)))
        return self.by_source_norm.get(key)


def resolve_target_audio_spec(
    tracks: Sequence[TrackContext],
    *,
    template_sample_rate: int | None = None,
    template_bit_depth: int | None = None,
) -> TargetAudioSpec:
    """Select the optimal Pro Tools sample rate and bit depth from *tracks* (with template fallback)."""
    rates = [t.samplerate for t in tracks if t.samplerate in _VALID_PROTOOLS_RATES]
    depths: list[int] = []
    for trk in tracks:
        bd = str(trk.bitdepth).upper()
        if "32" in bd or "64" in bd or "FLOAT" in bd or "DOUBLE" in bd:
            depths.append(32)
        elif "24" in bd:
            depths.append(24)
        elif "16" in bd:
            depths.append(16)
    preferred_sr = template_sample_rate if (template_sample_rate in _VALID_PROTOOLS_RATES) else None
    fallback_sr = preferred_sr if preferred_sr is not None else 48000
    fallback_depth = template_bit_depth if (template_bit_depth in _BIT_DEPTH_TO_SUBTYPE) else 24
    if rates:
        counts = Counter(rates)
        sr = max(counts, key=lambda r: (counts[r], r == preferred_sr, r))
    else:
        sr = fallback_sr
    depth = max(depths) if depths else fallback_depth
    return TargetAudioSpec(sample_rate=sr, bit_depth=depth)


def _is_windows_reserved_name(name: str) -> bool:
    return name.split(".", 1)[0].rstrip(" ").upper() in _WIN_RESERVED_NAMES


def _sanitize_wav_stem(source_path: Path) -> str:
    stem = _SAFE_NAME_RE.sub("_", source_path.stem).strip(" .")[:_MAX_SAFE_NAME_LEN].strip(" .")
    if not stem:
        return "Audio"
    if _is_windows_reserved_name(stem):
        if "." in stem:
            head, rest = stem.split(".", 1)
            return f"{head}_.{rest}"
        return f"{stem}_"
    return stem


def _validate_session_name(session_name: str) -> str:
    clean = session_name.strip()
    if (
        not clean
        or len(clean) > _MAX_SAFE_NAME_LEN
        or clean != clean.strip(" .")
        or clean.endswith(".")
        or clean in (".", "..")
        or _SAFE_NAME_RE.search(clean)
        or _is_windows_reserved_name(clean)
    ):
        raise ValueError(f"Invalid Pro Tools session name: {session_name!r}")
    return clean


def _unique_wav_filename(stem: str, used_lower: set[str]) -> str:
    cand = f"{stem}.wav"
    suffix = 2
    while cand.lower() in used_lower:
        cand = f"{stem}_{suffix}.wav"
        suffix += 1
    used_lower.add(cand.lower())
    return cand


def _needs_conversion(info: sf._SoundFileInfo, spec: TargetAudioSpec) -> bool:
    if str(info.format).upper() != "WAV":
        return True
    if int(info.samplerate) != spec.sample_rate:
        return True
    sub = str(info.subtype).upper()
    if _SUBTYPE_TO_BIT_DEPTH.get(sub) != spec.bit_depth:
        return True
    return spec.bit_depth == 32 and sub != "FLOAT"


def _verify_float_wav_finite(src: Path) -> None:
    with sf.SoundFile(src, "r") as handle:
        while True:
            block = handle.read(65536, dtype="float64", always_2d=False)
            if block.size == 0:
                break
            if not np.all(np.isfinite(block)):
                raise ValueError(f"Non-finite audio samples in {src.name}")


def _stream_convert_same_rate(src: Path, dst: Path, spec: TargetAudioSpec, channels: int) -> tuple[int, int]:
    total_frames = 0
    clipped_peak = 0.0
    with (
        sf.SoundFile(src, "r") as reader,
        sf.SoundFile(dst, "w", samplerate=spec.sample_rate, channels=channels, format="WAV", subtype=spec.wav_subtype) as writer,
    ):
        while True:
            block = reader.read(_STREAM_BLOCK_FRAMES, dtype="float64", always_2d=True)
            if block.size == 0:
                break
            if not np.all(np.isfinite(block)):
                raise ValueError(f"Non-finite audio samples in {src.name}")
            if spec.bit_depth in (16, 24):
                peak = float(np.max(np.abs(block)))
                if peak > 1.0:
                    clipped_peak = max(clipped_peak, peak)
                    block = np.clip(block, -1.0, 1.0)
            writer.write(block[:, 0] if channels == 1 else block)
            total_frames += int(block.shape[0])
    if clipped_peak > 1.0:
        log.warning("Converted audio %s exceeded 0 dBFS (peak=%.4f); clipped to full scale.", src.name, clipped_peak)
    return channels, total_frames


def _stream_resample_wav(src: Path, dst: Path, spec: TargetAudioSpec, src_sr: int, channels: int) -> tuple[int, int]:
    """Single-pass seek-free polyphase-aligned overlap-save resampler."""
    from scipy.signal import resample_poly

    divisor = math.gcd(spec.sample_rate, src_sr)
    up, down = spec.sample_rate // divisor, src_sr // divisor
    step = max(down, (_SRC_BLOCK_FRAMES // down) * down)
    overlap = ((_SRC_OVERLAP_FRAMES + down - 1) // down) * down
    total_out = 0
    clipped_peak = 0.0
    with (
        sf.SoundFile(src, "r") as reader,
        sf.SoundFile(dst, "w", samplerate=spec.sample_rate, channels=channels, format="WAV", subtype=spec.wav_subtype) as writer,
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
            resamp = resample_poly(buf[: win_end - buf_start], up, down, axis=0)
            out_s = ((pos - buf_start) // down) * up
            out_e = ((core_end - buf_start) * up + down - 1) // down
            chunk = resamp[out_s:out_e]
            if spec.bit_depth in (16, 24) and chunk.size:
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
        log.warning("Resampled audio %s exceeded 0 dBFS (peak=%.4f); clipped to full scale.", src.name, clipped_peak)
    return channels, total_out


def _convert_and_write_wav(src: Path, dst: Path, spec: TargetAudioSpec) -> tuple[int, int]:
    info = sf.info(src)
    src_sr, channels = int(info.samplerate), int(info.channels)
    if src_sr == spec.sample_rate:
        return _stream_convert_same_rate(src, dst, spec, channels)
    if int(info.frames) > _SRC_STREAM_THRESHOLD:
        return _stream_resample_wav(src, dst, spec, src_sr, channels)
    samples, _sr = sf.read(src, dtype="float64", always_2d=True)
    arr = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite audio samples in {src.name}")
    from scipy.signal import resample_poly

    divisor = math.gcd(spec.sample_rate, src_sr)
    arr = resample_poly(arr, spec.sample_rate // divisor, src_sr // divisor, axis=0)
    if spec.bit_depth in (16, 24):
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            log.warning("Resampled audio %s exceeded 0 dBFS (peak=%.4f); clipping to full scale.", src.name, peak)
            arr = np.clip(arr, -1.0, 1.0)
    out_data = arr[:, 0] if arr.shape[1] == 1 else arr
    sf.write(dst, out_data, spec.sample_rate, format="WAV", subtype=spec.wav_subtype)
    return int(arr.shape[1]), int(arr.shape[0])


_BWF_UMID_PREFIX = bytes.fromhex("060a2b340101010501010f1013000000")
_WIN_FILETIME_EPOCH_DIFF = 116444736000000000  # 100ns intervals between 1601-01-01 and 1970-01-01


def get_volume_info(path: str | Path) -> tuple[int, str]:
    """Return ``(volume_serial_u32, volume_label)`` for *path* (Windows API with safe fallback)."""
    resolved = Path(path).resolve()
    if sys.platform == "win32":
        try:
            root = str(resolved.anchor or resolved)
            vol_buf = ctypes.create_unicode_buffer(261)
            fs_buf = ctypes.create_unicode_buffer(261)
            serial = ctypes.c_ulong(0)
            max_comp = ctypes.c_ulong(0)
            flags = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetVolumeInformationW(
                ctypes.c_wchar_p(root),
                vol_buf, 261,
                ctypes.byref(serial), ctypes.byref(max_comp), ctypes.byref(flags),
                fs_buf, 261,
            )
            if ok:
                return int(serial.value), (vol_buf.value or "Volume")
        except Exception:
            pass
    return 0x53505250, "SessionPrep"


def _build_bwf_bext_payload(smpte_umid32: bytes) -> bytes:
    now = datetime.now(UTC)
    orig = b"SessionPrep".ljust(32, b"\x00")[:32]
    orig_ref = secrets.token_hex(16).encode("ascii")[:32]
    orig_date = now.strftime("%Y-%m-%d").encode("ascii")[:10]
    orig_time = now.strftime("%H:%M:%S").encode("ascii")[:8]
    return (
        (b"\x00" * 256)  # Description
        + orig
        + orig_ref
        + orig_date
        + orig_time
        + struct.pack("<QH", 0, 1)  # TimeReference=0, Version=1
        + smpte_umid32
        + (b"\x00" * 32)  # Extended UMID bytes (unused)
        + (b"\x00" * 190)  # Reserved
    )


_STRIP_RIFF_CHUNKS = frozenset({b"bext", b"umid", b"minf"})


def _scan_wav_riff_chunks(wav_path: Path) -> tuple[list[tuple[bytes, int, int]], bool]:
    """Scan RIFF/WAVE chunks and report ``(chunks[(id, offset, total_bytes)], needs_rewrite)``."""
    file_len = wav_path.stat().st_size
    with wav_path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[8:12] != b"WAVE":
            raise ValueError(f"Staged audio file is not a valid WAVE file: {wav_path.name}")
        if header[:4] == b"RF64":
            raise ValueError(f"RF64 (>4 GB) WAV files are not supported for offline .ptx UMID embedding: {wav_path.name}")
        if header[:4] != b"RIFF":
            raise ValueError(f"Unsupported WAVE container {header[:4]!r} in {wav_path.name}")
        riff_end = 8 + struct.unpack_from("<I", header, 4)[0]
        limit = min(file_len, riff_end)
        chunks: list[tuple[bytes, int, int]] = []
        needs_rewrite = file_len != riff_end
        pos = 12
        while pos + 8 <= limit:
            handle.seek(pos)
            ch_hdr = handle.read(8)
            if len(ch_hdr) < 8:
                break
            cid = ch_hdr[:4]
            csz = struct.unpack_from("<I", ch_hdr, 4)[0]
            total = 8 + csz + (csz & 1)
            if pos + 8 + csz > limit:
                raise ValueError(f"Truncated RIFF chunk {cid!r} in {wav_path.name}")
            if cid in _STRIP_RIFF_CHUNKS:
                needs_rewrite = True
            chunks.append((cid, pos, min(total, limit - pos)))
            pos += total
        if pos != limit:
            needs_rewrite = True
    chunk_ids = {cid for cid, _off, _tot in chunks}
    if b"fmt " not in chunk_ids or b"data" not in chunk_ids:
        raise ValueError(f"WAV file {wav_path.name} is missing required fmt/data RIFF chunks")
    return chunks, needs_rewrite


def _rewrite_wav_with_identity(
    wav_path: Path,
    chunks: list[tuple[bytes, int, int]],
    extra_chunks: bytes,
) -> None:
    kept = [(cid, off, total) for cid, off, total in chunks if cid not in _STRIP_RIFF_CHUNKS]
    kept_bytes = sum(total + (total & 1) for _, _, total in kept)
    new_riff_size = 4 + kept_bytes + len(extra_chunks)
    if new_riff_size > 0xFFFF_FFFF:
        raise ValueError(f"Staged WAV exceeds 4 GB RIFF limit after BWF/UMID embedding: {wav_path.name}")

    fd, tmp_name = tempfile.mkstemp(dir=str(wav_path.parent), prefix=".tmp_wav_", suffix=".wav")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, wav_path.open("rb") as src:
            dst.write(b"RIFF" + struct.pack("<I", new_riff_size) + b"WAVE")
            for _cid, off, total in kept:
                src.seek(off)
                remaining = total
                while remaining > 0:
                    buf = src.read(min(65536, remaining))
                    if not buf:
                        break
                    dst.write(buf)
                    remaining -= len(buf)
                if total & 1:
                    dst.write(b"\x00")
            dst.write(extra_chunks)
        os.replace(tmp_path, wav_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _embed_protools_wav_identity(wav_path: Path) -> tuple[bytes, bytes, int]:
    """Write fresh Pro Tools ``bext``, ``umid``, and ``minf`` RIFF chunks (stripping any stale copies)."""
    file_id8 = secrets.token_bytes(8)
    smpte_umid32 = _BWF_UMID_PREFIX + file_id8 + secrets.token_bytes(8)
    filetime_u64 = int(time.time() * 10_000_000) + _WIN_FILETIME_EPOCH_DIFF

    bext_body = _build_bwf_bext_payload(smpte_umid32)
    umid_body = b"\x00\x00\x00\x00\x00\x00\x00\x2a" + file_id8 + (b"\x00" * 8)
    minf_body = struct.pack("<QII", filetime_u64, 1, 0)
    extra = bytearray()
    for cid, body in ((b"bext", bext_body), (b"umid", umid_body), (b"minf", minf_body)):
        extra.extend(cid)
        extra.extend(struct.pack("<I", len(body)))
        extra.extend(body)
        if len(body) & 1:
            extra.append(0)

    chunks, needs_rewrite = _scan_wav_riff_chunks(wav_path)
    if needs_rewrite:
        _rewrite_wav_with_identity(wav_path, chunks, bytes(extra))
        return file_id8, smpte_umid32, filetime_u64

    file_len = wav_path.stat().st_size
    pad = file_len & 1
    new_total = file_len + pad + len(extra)
    if new_total - 8 > 0xFFFF_FFFF:
        raise ValueError(f"Staged WAV exceeds 4 GB RIFF limit after BWF/UMID embedding: {wav_path.name}")
    with wav_path.open("r+b") as handle:
        handle.seek(0, os.SEEK_END)
        if pad:
            handle.write(b"\x00")
        handle.write(extra)
        handle.seek(4)
        handle.write(struct.pack("<I", new_total - 8))
    return file_id8, smpte_umid32, filetime_u64


def _stage_single_audio_file(
    src: Path, audio_dir: Path, spec: TargetAudioSpec, used_lower: set[str]
) -> StagedAudioFile:
    if not src.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src}")
    info = sf.info(src)
    if info.frames <= 0:
        raise ValueError(f"Audio file is empty (0 frames): {src.name}")
    if info.channels < 1 or info.channels > 2:
        raise ValueError(f"Unsupported channel count {info.channels} in {src.name} (expected mono or stereo)")
    filename = _unique_wav_filename(_sanitize_wav_stem(src), used_lower)
    dst = audio_dir / filename
    if not _needs_conversion(info, spec):
        if str(info.subtype).upper() == "FLOAT":
            _verify_float_wav_finite(src)
        shutil.copyfile(src, dst)
        channels, length_samples, converted = int(info.channels), int(info.frames), False
    else:
        channels, length_samples = _convert_and_write_wav(src, dst, spec)
        converted = True
    file_id8, smpte_umid32, filetime_u64 = _embed_protools_wav_identity(dst)
    return StagedAudioFile(
        source_path=str(src),
        dest_path=str(dst),
        filename=filename,
        relative_path=f"Audio Files/{filename}",
        sample_rate=spec.sample_rate,
        bit_depth=spec.bit_depth,
        channels=channels,
        length_samples=length_samples,
        converted=converted,
        file_id8=file_id8,
        smpte_umid32=smpte_umid32,
        filetime_u64=filetime_u64,
    )


def _on_rmtree_exc(func, path: str, _exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except OSError:
        pass


def cleanup_staged_session_dir(session_dir: Path) -> None:
    """Remove a newly staged session directory on failure (never follows symlinks/junctions or masks errors)."""
    is_link = session_dir.is_symlink() or (hasattr(session_dir, "is_junction") and session_dir.is_junction())
    if session_dir.exists() and not is_link:
        try:
            shutil.rmtree(session_dir, onexc=_on_rmtree_exc)
        except OSError as exc:
            log.warning("Failed to clean up staged session directory %s: %s", session_dir, exc)


def stage_session_audio_files(
    project_dir: str | Path,
    session_name: str,
    source_paths: Sequence[str | Path],
    spec: TargetAudioSpec,
) -> StagedSessionDir:
    """Create ``<project_dir>/<session_name>/Audio Files/`` and stage deduplicated WAV assets.

    Atomically creates ``session_dir`` first (refusing pre-existing directories) and cleans up
    only a directory created by this call if staging fails.
    """
    clean_name = _validate_session_name(session_name)
    parent = Path(project_dir)
    if not parent.is_dir():
        raise FileNotFoundError(f"Pro Tools project directory does not exist: {parent}")

    session_dir = parent / clean_name
    session_dir.mkdir(parents=False, exist_ok=False)
    audio_dir = session_dir / "Audio Files"
    staged: list[StagedAudioFile] = []
    by_source_norm: dict[str, StagedAudioFile] = {}
    used_lower: set[str] = set()
    try:
        audio_dir.mkdir(parents=False, exist_ok=False)
        for raw_src in source_paths:
            src = Path(raw_src)
            norm_key = os.path.normcase(os.path.realpath(str(src)))
            if norm_key in by_source_norm:
                continue
            item = _stage_single_audio_file(src, audio_dir, spec, used_lower)
            staged.append(item)
            by_source_norm[norm_key] = item
    except BaseException:
        cleanup_staged_session_dir(session_dir)
        raise

    return StagedSessionDir(
        session_dir=session_dir,
        audio_files_dir=audio_dir,
        ptx_path=session_dir / f"{clean_name}.ptx",
        spec=spec,
        staged_files=tuple(staged),
        by_source_norm=by_source_norm,
    )
