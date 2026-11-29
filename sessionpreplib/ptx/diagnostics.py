"""Diagnostics, media relink preflight, ``0x0002`` directory verification, and session diff tools.

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
import struct
from typing import Any

from .codec import (
    decrypt_ptx,
    encrypt_ptx,
    is_safe_basename,
    is_unc_or_network_path,
    is_unsafe_local_path,
    iter_top_chunks,
    read_file_bounded,
    validate_index_0002,
)
from .models import (
    PtxAudioFile,
    PtxChunkDiff,
    PtxCorruptFileError,
    PtxDirectoryCheckResult,
    PtxRelinkIssue,
    PtxRelinkReport,
    PtxSessionDiff,
)
from .parser import PtxSession
from .wav_probe import probe_audio_header, probe_wav_header
from .writer_index import build_index_0002_from_scratch
from .writer_primitives import parse_index_0002, replace_index_0002_chunk, serialize_index_0002

# Backward-compatible internal aliases.
_probe_wav_header = probe_wav_header
_is_unc_or_network_path = is_unc_or_network_path
_is_safe_basename = is_safe_basename


def _is_within_dirs(candidate: Path, resolved_dirs: Sequence[Path]) -> bool:
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, ValueError):
        return False
    for root in resolved_dirs:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _find_audio_on_disk(
    af: PtxAudioFile,
    search_dirs: Sequence[Path],
    *,
    allow_external_paths: bool = False,
) -> Path | None:
    resolved_dirs: list[Path] = []
    for d in search_dirs:
        try:
            resolved_dirs.append(d.resolve(strict=False))
        except OSError:
            continue
    if af.path and not is_unsafe_local_path(af.path):
        p = Path(af.path)
        if (allow_external_paths or _is_within_dirs(p, resolved_dirs)) and _safe_is_file(p):
            return p
    if not _is_safe_basename(af.filename):
        return None
    for root in search_dirs:
        for cand in (root / af.filename, root / "Audio Files" / af.filename):
            if _is_within_dirs(cand, resolved_dirs) and _safe_is_file(cand):
                return cand
    return None


def relink_check(
    session_or_path: PtxSession | str | Path,
    search_dir: str | Path | None = None,
    *,
    search_dirs: Sequence[str | Path] = (),
    allow_external_paths: bool = False,
) -> PtxRelinkReport:
    """Verify audio files referenced by a ``.ptx`` session exist on disk and match format/clip bounds."""
    sess = session_or_path if isinstance(session_or_path, PtxSession) else PtxSession.open(session_or_path)
    dirs: list[Path] = []
    if search_dir is not None:
        dirs.append(Path(search_dir))
    dirs.extend(Path(d) for d in search_dirs)
    if sess.info.file_path:
        dirs.insert(0, Path(sess.info.file_path).parent)
    if sess.info.session_root and not is_unsafe_local_path(sess.info.session_root):
        cand_root = Path(sess.info.session_root)
        if allow_external_paths:
            dirs.append(cand_root)
        else:
            trusted_resolved: list[Path] = []
            for d in dirs:
                try:
                    trusted_resolved.append(d.resolve(strict=False))
                except OSError:
                    continue
            if _is_within_dirs(cand_root, trusted_resolved):
                dirs.append(cand_root)

    matched: dict[str, Path] = {}
    issues: list[PtxRelinkIssue] = []
    disk_frames: dict[int, int] = {}

    for af in sess.audio_files:
        found = _find_audio_on_disk(af, dirs, allow_external_paths=allow_external_paths)
        if found is None:
            issues.append(PtxRelinkIssue(af.filename, "missing", f"File {af.filename!r} not found in search dirs"))
            continue
        matched[af.filename] = found
        if found.suffix.lower() in (".wav", ".bwf", ".aif", ".aiff", ".aifc"):
            try:
                hdr = probe_audio_header(found)
            except OSError as exc:
                issues.append(PtxRelinkIssue(af.filename, "corrupt_audio", f"Could not read {found}: {exc}"))
                continue
            if hdr is None:
                issues.append(PtxRelinkIssue(af.filename, "corrupt_audio", f"Malformed audio header: {found}"))
                continue
            sr, ch, bd, frames = hdr
            disk_frames[af.index] = frames
            if af.sample_rate and sr != af.sample_rate:
                issues.append(PtxRelinkIssue(af.filename, "format_mismatch", f"Sample rate {sr} != session {af.sample_rate}"))
            if af.channels and ch != af.channels:
                issues.append(PtxRelinkIssue(af.filename, "format_mismatch", f"Channels {ch} != expected {af.channels}"))
            if af.bit_depth and bd != af.bit_depth:
                issues.append(PtxRelinkIssue(af.filename, "format_mismatch", f"Bit depth {bd} != expected {af.bit_depth}"))

    for clip in sess.clips:
        if clip.audio_file_index is not None and clip.audio_file_index in disk_frames:
            avail = disk_frames[clip.audio_file_index]
            if clip.start_sample + clip.length_samples > avail:
                issues.append(
                    PtxRelinkIssue(
                        clip.audio_file_name or clip.name,
                        "clip_out_of_bounds",
                        f"Clip {clip.name!r} [{clip.start_sample}..{clip.start_sample + clip.length_samples}) exceeds {avail} frames",
                    )
                )

    return PtxRelinkReport(
        ok=(len(issues) == 0),
        checked_files=len(sess.audio_files),
        matched_files=matched,
        issues=tuple(issues),
    )


def verify_directory_0002(raw_or_path: bytes | bytearray | str | Path) -> PtxDirectoryCheckResult:
    """Validate the stored ``0x0002`` offset index and compare it against a fresh from-scratch build."""
    raw = bytes(raw_or_path) if isinstance(raw_or_path, (bytes, bytearray)) else read_file_bounded(raw_or_path, label=".ptx file")
    dec, _delta = decrypt_ptx(raw)
    diffs: list[str] = []
    try:
        valid = validate_index_0002(dec)
    except PtxCorruptFileError as exc:
        valid = False
        diffs.append(str(exc))
    try:
        stored = parse_index_0002(dec)
    except PtxCorruptFileError as exc:
        valid = False
        stored = None
        diffs.append(str(exc))
    rebuilt = build_index_0002_from_scratch(dec)
    if stored is None:
        return PtxDirectoryCheckResult(False, False, 0, len(rebuilt.entries), (*diffs, "Missing or corrupt trailing 0x0002 chunk"))
    stored_bytes = serialize_index_0002(stored)
    rebuilt_bytes = serialize_index_0002(rebuilt)
    if stored_bytes != rebuilt_bytes:
        s_paths = {tuple(st.tag for st in e.path) for e in stored.entries}
        r_paths = {tuple(st.tag for st in e.path) for e in rebuilt.entries}
        for p in sorted(r_paths - s_paths):
            diffs.append(f"Missing in stored 0x0002: {[hex(t) for t in p]}")
        for p in sorted(s_paths - r_paths):
            diffs.append(f"Extra in stored 0x0002: {[hex(t) for t in p]}")
        if not diffs:
            diffs.append(f"Payload bytes differ ({len(stored_bytes)} B stored vs {len(rebuilt_bytes)} B rebuilt)")
    return PtxDirectoryCheckResult(
        is_valid=valid,
        is_exact=(valid and stored_bytes == rebuilt_bytes),
        stored_entry_count=len(stored.entries),
        rebuilt_entry_count=len(rebuilt.entries),
        differences=tuple(diffs),
    )


def rebuild_directory_0002(raw_or_path: bytes | bytearray | str | Path) -> bytes:
    """Rebuild (or append on indexless sessions) a ``.ptx`` buffer's trailing ``0x0002`` directory from scratch."""
    raw_bytes = bytes(raw_or_path) if isinstance(raw_or_path, (bytes, bytearray)) else read_file_bounded(raw_or_path, label=".ptx file")
    dec, delta = decrypt_ptx(raw_bytes)
    k0 = (raw_bytes[0x14] ^ 0x5A) if len(raw_bytes) > 0x14 else 0
    buf = bytearray(dec)
    rebuilt = build_index_0002_from_scratch(buf)
    if parse_index_0002(bytes(buf)) is not None:
        replace_index_0002_chunk(buf, rebuilt)
    else:
        idx_off = len(buf)
        buf.extend(serialize_index_0002(rebuilt))
        if len(buf) >= 0x1F:
            struct.pack_into("<I", buf, 0x1B, idx_off)
    if not validate_index_0002(bytes(buf)):
        raise PtxCorruptFileError("Rebuilt 0x0002 failed validate_index_0002")
    return encrypt_ptx(bytes(buf), delta, k0=k0)


def diff_ptx_chunks(raw_a: bytes | str | Path, raw_b: bytes | str | Path) -> list[PtxChunkDiff]:
    """Return top-level Z-chunk byte differences between two ``.ptx`` buffers or file paths."""
    bytes_a = bytes(raw_a) if isinstance(raw_a, (bytes, bytearray)) else read_file_bounded(raw_a, label=".ptx file")
    bytes_b = bytes(raw_b) if isinstance(raw_b, (bytes, bytearray)) else read_file_bounded(raw_b, label=".ptx file")
    dec_a, _ = decrypt_ptx(bytes(bytes_a))
    dec_b, _ = decrypt_ptx(bytes(bytes_b))
    map_a: dict[int, list[bytes]] = defaultdict(list)
    map_b: dict[int, list[bytes]] = defaultdict(list)
    for c in iter_top_chunks(dec_a, strict=True):
        map_a[c.tag].append(c.raw)
    for c in iter_top_chunks(dec_b, strict=True):
        map_b[c.tag].append(c.raw)
    diffs: list[PtxChunkDiff] = []
    for tag in sorted(set(map_a) | set(map_b)):
        a_list, b_list = map_a.get(tag), map_b.get(tag)
        if a_list is None and b_list is not None:
            b_sz = sum(len(x) for x in b_list)
            diffs.append(PtxChunkDiff(tag, "added", 0, b_sz, b_sz))
        elif b_list is None and a_list is not None:
            a_sz = sum(len(x) for x in a_list)
            diffs.append(PtxChunkDiff(tag, "removed", a_sz, 0, -a_sz))
        elif a_list is not None and b_list is not None and a_list != b_list:
            a_sz = sum(len(x) for x in a_list)
            b_sz = sum(len(x) for x in b_list)
            diffs.append(PtxChunkDiff(tag, "modified", a_sz, b_sz, b_sz - a_sz))
    return diffs


def diff_ptx_sessions(
    session_a: PtxSession | str | Path,
    session_b: PtxSession | str | Path,
) -> PtxSessionDiff:
    """Compute a structured high-level semantic diff between two Pro Tools sessions.

    Compares core session info, track mixer/routing/send/insert/clip summaries, ``0x2603`` bus names,
    marker names, and tempo/meter/key-signature rulers. Fine-grained track metadata, automation lanes,
    MIDI clips, and groups are outside this summary diff; use :func:`diff_ptx_chunks` for byte-level diffs.
    """
    sa = session_a if isinstance(session_a, PtxSession) else PtxSession.open(session_a)
    sb = session_b if isinstance(session_b, PtxSession) else PtxSession.open(session_b)

    info_changes: dict[str, tuple[Any, Any]] = {}
    for attr in ("sample_rate", "bit_depth", "audio_format_name", "frame_rate_label", "start_timecode", "pull_code", "loop_playback", "record_mode"):
        va, vb = getattr(sa.info, attr), getattr(sb.info, attr)
        if va != vb:
            info_changes[attr] = (va, vb)

    tr_a = {t.name: t for t in sa.tracks}
    tr_b = {t.name: t for t in sb.tracks}
    added_t = tuple(n for n in tr_b if n not in tr_a)
    removed_t = tuple(n for n in tr_a if n not in tr_b)
    changed_t: dict[str, dict[str, tuple[Any, Any]]] = {}
    for nm in tr_a:
        if nm not in tr_b:
            continue
        ta, tb = tr_a[nm], tr_b[nm]
        tdiff: dict[str, tuple[Any, Any]] = {}
        checks = (
            ("volume_db", ta.volume_db, tb.volume_db),
            ("is_muted", ta.is_muted, tb.is_muted),
            ("is_soloed", ta.is_soloed, tb.is_soloed),
            ("pan_left", ta.pan_left, tb.pan_left),
            ("pan_right", ta.pan_right, tb.pan_right),
            ("user_delay_samples", ta.user_delay_samples, tb.user_delay_samples),
            ("input", ta.input_path.name if ta.input_path else None, tb.input_path.name if tb.input_path else None),
            ("output", ta.main_output.name if ta.main_output else None, tb.main_output.name if tb.main_output else None),
            ("sends", [(s.slot, s.destination.name, s.volume_db) for s in ta.sends], [(s.slot, s.destination.name, s.volume_db) for s in tb.sends]),
            ("inserts", [(i.slot, i.plugin_name, i.is_bypassed, i.is_active) for i in ta.inserts], [(i.slot, i.plugin_name, i.is_bypassed, i.is_active) for i in tb.inserts]),
            ("clips", [(c.clip_name, c.start_sample, c.length_samples) for c in ta.clips], [(c.clip_name, c.start_sample, c.length_samples) for c in tb.clips]),
        )
        for k, va, vb in checks:
            if va != vb:
                tdiff[k] = (va, vb)
        if tdiff:
            changed_t[nm] = tdiff

    buses_a = {p.name for p in sa.signal_paths if p.source_chunk == "0x2603"}
    buses_b = {p.name for p in sb.signal_paths if p.source_chunk == "0x2603"}
    mk_a = {m.name for m in sa.markers}
    mk_b = {m.name for m in sb.markers}
    tempo_chg = [(e.tick, e.bpm) for e in sa.tempo_events] != [(e.tick, e.bpm) for e in sb.tempo_events]
    meter_chg = [(e.tick, e.numerator, e.denominator) for e in sa.meter_events] != [(e.tick, e.numerator, e.denominator) for e in sb.meter_events]
    ks_chg = [(k.tick, k.is_major, k.sharps) for k in sa.key_signatures] != [(k.tick, k.is_major, k.sharps) for k in sb.key_signatures]
    is_eq = not (info_changes or added_t or removed_t or changed_t or (buses_b - buses_a) or (buses_a - buses_b) or (mk_b - mk_a) or (mk_a - mk_b) or tempo_chg or meter_chg or ks_chg)
    return PtxSessionDiff(
        is_equal=is_eq,
        info_changes=info_changes,
        added_tracks=added_t,
        removed_tracks=removed_t,
        changed_tracks=changed_t,
        added_buses=tuple(sorted(buses_b - buses_a)),
        removed_buses=tuple(sorted(buses_a - buses_b)),
        added_markers=tuple(sorted(mk_b - mk_a)),
        removed_markers=tuple(sorted(mk_a - mk_b)),
        tempo_changed=tempo_chg,
        meter_changed=meter_chg,
        key_signatures_changed=ks_chg,
    )
