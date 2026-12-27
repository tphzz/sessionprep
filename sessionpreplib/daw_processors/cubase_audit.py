"""Offline audit and sample-rate / bit-depth resolution for Cubase / Nuendo (``.cpr``) projects."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re

import cprlib
from cprlib import (
    CprCorruptFileError,
    CprError,
    CprSession,
    CprUnsupportedVersionError,
    verify_cpr_container,
)

from .template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    store_cached_template_snapshot,
)

CUBASE_DEFAULT_PAN_LAW_DB = -3.0
CUBASE_DEFAULT_FADER_CEILING_DB = 6.0
CUBASE_FADER_MAX_DB = 12.0
CUBASE_FADER_MIN_DB = -144.0

VALID_CUBASE_SAMPLE_RATES: frozenset[int] = frozenset({
    44100, 48000, 88200, 96000, 176400, 192000, 352800, 384000,
})
VALID_CUBASE_INT_BIT_DEPTHS: frozenset[int] = frozenset({16, 24, 32})
VALID_CUBASE_FLOAT_BIT_DEPTHS: frozenset[int] = frozenset({32, 64})

_PAN_LAW_CODE_TO_DB: dict[int, float] = {
    1: -6.0,
    4: 0.0,
    6: -3.0,
}
_PAN_LAW_DB_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)


@dataclass(frozen=True)
class CubaseTemplateAudit:
    """Result of auditing a Cubase / Nuendo 12+ ``.cpr`` template (or Blank Project mode)."""

    template_path: str
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_blank_project: bool = False
    app_version: str = ""
    template_samplerate: int | None = None
    template_bit_depth: int | None = None
    template_is_float: bool = False
    effective_target_samplerate: int | None = None
    effective_target_bit_depth: int | None = None
    effective_target_is_float: bool = False
    has_existing_audio: bool = False
    pan_law_db: float = CUBASE_DEFAULT_PAN_LAW_DB
    pan_law_label: str = "Equal Power"
    track_count: int = 0
    folder_count: int = 0
    group_count: int = 0
    fx_count: int = 0
    vca_count: int = 0

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def parse_cubase_pan_law_db(
    pan_law_code: int | None,
    pan_law_label: str | None = None,
) -> float:
    """Resolve Cubase / Nuendo pan law attenuation in dB (default ``-3.0 dB`` Equal Power)."""
    if pan_law_code is not None and pan_law_code in _PAN_LAW_CODE_TO_DB:
        return _PAN_LAW_CODE_TO_DB[pan_law_code]
    if pan_law_label:
        low = pan_law_label.strip().lower()
        if "equal" in low:
            return -3.0
        m = _PAN_LAW_DB_RE.search(pan_law_label)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return CUBASE_DEFAULT_PAN_LAW_DB


def is_cubase_float_sample_format(sample_format: str | None) -> bool:
    """Return True if a ``CprSessionSettings.sample_format`` string denotes IEEE float PCM."""
    if not sample_format:
        return False
    low = sample_format.strip().lower()
    return low.startswith(("flt", "float")) or "float" in low


def resolve_target_cubase_samplerate(
    track_sample_rates: Sequence[int],
    *,
    template_sr: int,
    has_existing_audio: bool,
) -> int:
    """Choose the target Cubase / Nuendo sample rate without pitch-shifting existing template audio."""
    fallback = int(template_sr) if int(template_sr) in VALID_CUBASE_SAMPLE_RATES else 48000
    if has_existing_audio:
        return fallback
    valid = [int(r) for r in track_sample_rates if int(r) in VALID_CUBASE_SAMPLE_RATES]
    if not valid:
        return fallback
    counts = Counter(valid)
    return max(counts, key=lambda r: (counts[r], r))


def resolve_target_cubase_bit_depth(
    track_formats: Sequence[tuple[int, bool]],
    *,
    template_bit_depth: int,
    template_is_float: bool,
    has_existing_audio: bool,
    is_blank_project: bool = False,
) -> tuple[int, bool]:
    """Choose ``(bit_depth, is_float)`` while preserving floating-point template formats safely.

    Existing ``float32`` / ``float64`` templates are always preserved untouched because Cubase
    already accommodates floating-point audio natively without format conversion. Empty integer
    templates adapt across ``int16`` / ``int24`` / ``int32``; Blank Projects synthesize any valid
    integer (``16`` / ``24`` / ``32``) or float (``32`` / ``64``) format directly.
    """
    valid_tpl_set = VALID_CUBASE_FLOAT_BIT_DEPTHS if template_is_float else VALID_CUBASE_INT_BIT_DEPTHS
    fallback_bd = int(template_bit_depth) if int(template_bit_depth) in valid_tpl_set else (32 if template_is_float else 24)
    if not is_blank_project:
        if has_existing_audio or template_is_float:
            return fallback_bd, bool(template_is_float)
        valid_ints = [int(bd) for bd, flt in track_formats if not flt and int(bd) in VALID_CUBASE_INT_BIT_DEPTHS]
        if not valid_ints:
            return fallback_bd, False
        counts = Counter(valid_ints)
        return max(counts, key=lambda b: (counts[b], b)), False

    valid_pairs = [
        (int(bd), bool(flt))
        for bd, flt in track_formats
        if (bool(flt) and int(bd) in VALID_CUBASE_FLOAT_BIT_DEPTHS)
        or (not bool(flt) and int(bd) in VALID_CUBASE_INT_BIT_DEPTHS)
    ]
    if not valid_pairs:
        return fallback_bd, bool(template_is_float)
    pair_counts = Counter(valid_pairs)
    return max(pair_counts, key=lambda p: (pair_counts[p], 1 if p[1] else 0, p[0]))


def cpr_has_existing_audio(sess: CprSession) -> bool:
    """Return True if *sess* already contains audio timeline events or registered pool clips."""
    if any(t.events for t in sess.tracks if t.track_type == "audio"):
        return True
    return bool(sess.pool_clips)


def _count_non_system_folders(nodes: Sequence[cprlib.CprFolderNode]) -> int:
    total = 0
    for node in nodes:
        if node.is_system:
            continue
        total += 1 + _count_non_system_folders(node.children)
    return total


def _collect_folder_naming_warnings(sess: CprSession) -> list[str]:
    warnings: list[str] = []
    slash_names: list[str] = []
    dup_paths: list[str] = []
    seen_paths: set[tuple[str, ...]] = set()

    def _walk(nodes: Sequence[cprlib.CprFolderNode]) -> None:
        for node in nodes:
            if node.is_system:
                continue
            if "/" in (node.name or ""):
                slash_names.append(node.name)
            path_cf = tuple(p.strip().casefold() for p in node.folder_path)
            if path_cf in seen_paths:
                dup_paths.append("/".join(node.folder_path))
            else:
                seen_paths.add(path_cf)
            _walk(node.children)

    _walk(sess.folders)
    if slash_names:
        sample = ", ".join(repr(n) for n in slash_names[:4])
        warnings.append(
            f"Folder name contains '/' ({sample}) — '/' is reserved for nested folder paths and may fail during export."
        )
    if dup_paths:
        sample = ", ".join(repr(p) for p in dup_paths[:4])
        warnings.append(
            f"Duplicate template folder path detected ({sample}) — rename duplicate folders in Cubase for unambiguous placement."
        )
    if _count_non_system_folders(sess.folders) == 0 and not any(ch.channel_type == "group" for ch in sess.channels):
        warnings.append(
            "Template has no user Folder Tracks or Group Channels — assigned tracks will be placed at Top Level and routed to Stereo Out."
        )
    return warnings


@dataclass(frozen=True)
class _CubaseTemplateSnapshot:
    """Immutable file-level metadata extracted from a validated ``.cpr`` template."""

    app_version: str
    tpl_sr: int
    tpl_bd: int
    tpl_flt: bool
    has_existing_audio: bool
    pan_law_db: float
    pan_law_label: str
    track_count: int
    folder_count: int
    group_count: int
    fx_count: int
    vca_count: int
    static_warnings: tuple[str, ...]


def _collect_static_template_warnings(sess: CprSession) -> tuple[str, ...]:
    warnings: list[str] = []
    summing_buses = [
        ch.name
        for ch in sess.channels
        if ch.channel_type in ("group", "fx")
        and ch.direct_routing is not None
        and ch.direct_routing.summing_mode
        and not ch.direct_routing.bypassed
        and sum(1 for sl in ch.direct_routing.slots if sl.enabled and (sl.destination_uid or sl.destination_name)) >= 2
    ]
    if summing_buses:
        sample = ", ".join(summing_buses[:4])
        more = f" (+{len(summing_buses) - 4} more)" if len(summing_buses) > 4 else ""
        warnings.append(
            f"Direct Routing Summing Mode is active on {sample}{more} — parallel destinations "
            "outside the primary bus output are excluded from linear main bus summing in Signal Flow."
        )
    wide_buses = [
        ch.name
        for ch in sess.channels
        if ch.channel_type in ("group", "fx", "output") and ch.channel_width > 2
    ]
    if wide_buses:
        sample = ", ".join(wide_buses[:4])
        more = f" (+{len(wide_buses) - 4} more)" if len(wide_buses) > 4 else ""
        warnings.append(
            f"Multi-channel (>2 ch) bus width detected on {sample}{more} — Signal Flow simulates "
            "those buses with stereo summing."
        )
    warnings.extend(_collect_folder_naming_warnings(sess))
    return tuple(warnings)


def _collect_session_warnings(
    snap: _CubaseTemplateSnapshot,
    *,
    target_sr: int,
    track_sample_rates: tuple[int, ...],
    track_channel_counts: tuple[int, ...],
) -> list[str]:
    warnings: list[str] = []
    mismatched = sorted({int(r) for r in track_sample_rates if r > 0 and int(r) != target_sr})
    if mismatched:
        rates_str = ", ".join(f"{r} Hz" for r in mismatched)
        if snap.has_existing_audio:
            warnings.append(
                f"Sample-rate mismatch: template contains existing audio at {snap.tpl_sr} Hz while "
                f"assigned tracks use {rates_str} (staged WAVs in Audio/ will be resampled to {snap.tpl_sr} Hz)."
            )
        else:
            warnings.append(
                f"Mixed/non-standard track sample rates: Cubase project will run at {target_sr} Hz; "
                f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
            )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); offline Cubase / Nuendo "
            "audio tracks support mono (1 ch) or stereo (2 ch) WAVs."
        )
    warnings.extend(snap.static_warnings)
    return warnings


def _audit_blank_project(
    track_sample_rates: tuple[int, ...],
    track_formats: tuple[tuple[int, bool], ...],
    track_channel_counts: tuple[int, ...],
) -> CubaseTemplateAudit:
    target_sr = resolve_target_cubase_samplerate(
        track_sample_rates, template_sr=48000, has_existing_audio=False
    )
    target_bd, target_flt = resolve_target_cubase_bit_depth(
        track_formats,
        template_bit_depth=24,
        template_is_float=False,
        has_existing_audio=False,
        is_blank_project=True,
    )
    warnings: list[str] = []
    mismatched = sorted({int(r) for r in track_sample_rates if r > 0 and int(r) != target_sr})
    if mismatched:
        rates_str = ", ".join(f"{r} Hz" for r in mismatched)
        warnings.append(
            f"Mixed/non-standard track sample rates: Blank Cubase project will run at {target_sr} Hz; "
            f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
        )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); offline Cubase / Nuendo "
            "audio tracks support mono (1 ch) or stereo (2 ch) WAVs."
        )
    return CubaseTemplateAudit(
        template_path="",
        is_valid=True,
        warnings=tuple(warnings),
        is_blank_project=True,
        app_version="Cubase 12+ (Zero-Donor)",
        template_samplerate=target_sr,
        template_bit_depth=target_bd,
        template_is_float=target_flt,
        effective_target_samplerate=target_sr,
        effective_target_bit_depth=target_bd,
        effective_target_is_float=target_flt,
        has_existing_audio=False,
        pan_law_db=CUBASE_DEFAULT_PAN_LAW_DB,
        pan_law_label="Equal Power",
    )


def _validate_template_cpr(path: Path) -> tuple[CprSession | None, list[str]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, [f"Could not read Cubase / Nuendo .cpr template: {exc}"]
    try:
        check = verify_cpr_container(raw, allow_legacy=False)
    except CprUnsupportedVersionError:
        return None, [
            "Legacy pre-Cubase 12 RIFF .cpr format is not supported; re-save the template in Cubase/Nuendo 12 or later."
        ]
    except (CprCorruptFileError, CprError, ValueError) as exc:
        return None, [f"Invalid Cubase / Nuendo .cpr container: {exc}"]
    if not check.ok:
        errs = list(check.errors) if check.errors else [f"Invalid .cpr container: {path.name}"]
        return None, errs
    try:
        sess = CprSession.from_bytes(raw, allow_legacy=False, source_path=path)
    except CprUnsupportedVersionError:
        return None, [
            "Legacy pre-Cubase 12 RIFF .cpr format is not supported; re-save the template in Cubase/Nuendo 12 or later."
        ]
    except Exception as exc:
        return None, [f"Could not parse Cubase / Nuendo .cpr template: {exc}"]
    errors: list[str] = []
    if not sess.header.is_64bit:
        errors.append("Cubase / Nuendo template must use 64-bit RIF2 format (Cubase/Nuendo 12+).")
    if not any(ch.channel_type == "output" for ch in sess.channels):
        errors.append("Template has no Stereo Out / output bus channel.")
    return sess, errors


def _load_cubase_template_snapshot(path: Path) -> tuple[_CubaseTemplateSnapshot | None, list[str]]:
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("cubase", sig)
        if isinstance(cached, _CubaseTemplateSnapshot):
            return cached, []

    sess, errors = _validate_template_cpr(path)
    if sess is None or errors:
        return None, errors

    raw_sr = sess.settings.sample_rate or sess.info.sample_rate or 48000
    tpl_sr = int(round(float(raw_sr))) if float(raw_sr) > 0 else 48000
    tpl_flt = is_cubase_float_sample_format(sess.settings.sample_format)
    tpl_bd = int(sess.settings.bit_depth) if (sess.settings.bit_depth and sess.settings.bit_depth > 0) else (32 if tpl_flt else 24)
    pan_law_db = parse_cubase_pan_law_db(sess.settings.pan_law_code, sess.settings.pan_law_label)
    pan_law_lbl = sess.settings.pan_law_label or f"{pan_law_db:g} dB"
    app_ver = sess.header.app_version_info.display if sess.header.app_version_info else (sess.header.app_version or "")
    snap = _CubaseTemplateSnapshot(
        app_version=app_ver,
        tpl_sr=tpl_sr,
        tpl_bd=tpl_bd,
        tpl_flt=tpl_flt,
        has_existing_audio=cpr_has_existing_audio(sess),
        pan_law_db=pan_law_db,
        pan_law_label=pan_law_lbl,
        track_count=len(sess.tracks),
        folder_count=_count_non_system_folders(sess.folders),
        group_count=sum(1 for c in sess.channels if c.channel_type == "group"),
        fx_count=sum(1 for c in sess.channels if c.channel_type == "fx"),
        vca_count=sum(1 for c in sess.channels if c.channel_type == "vca"),
        static_warnings=_collect_static_template_warnings(sess),
    )
    if sig is not None:
        store_cached_template_snapshot("cubase", sig, snap)
        _warm_cubase_topology_snapshot(sess, path, sig)
    return snap, []


def _warm_cubase_topology_snapshot(sess: CprSession, path: Path, sig: tuple[str, int, int]) -> None:
    """Populate the shared topology snapshot cache from an already-parsed ``CprSession``."""
    from .template_audit_cache import warm_topology_snapshot_from_parsed

    warm_topology_snapshot_from_parsed("cubase", "cubase_topo", sig, sess, path)


def audit_cubase_template(
    template_path: str,
    *,
    is_blank_project: bool = False,
    track_sample_rates: tuple[int, ...] = (),
    track_formats: tuple[tuple[int, bool], ...] = (),
    track_channel_counts: tuple[int, ...] = (),
) -> CubaseTemplateAudit:
    """Audit a Cubase / Nuendo 12+ ``.cpr`` template (or Blank Project mode) offline."""
    if is_blank_project:
        return _audit_blank_project(track_sample_rates, track_formats, track_channel_counts)

    raw_path = (template_path or "").strip()
    if not raw_path:
        return CubaseTemplateAudit("", False, errors=("No Cubase / Nuendo .cpr template path configured.",))
    path = Path(raw_path)
    if not path.is_file():
        return CubaseTemplateAudit(raw_path, False, errors=(f"Cubase / Nuendo template not found: {raw_path}",))
    if path.suffix.lower() != ".cpr":
        return CubaseTemplateAudit(
            raw_path,
            False,
            errors=(f"Expected a .cpr Cubase / Nuendo file, got: {os.path.basename(raw_path)}",),
        )

    snap, errors = _load_cubase_template_snapshot(path)
    if snap is None or errors:
        return CubaseTemplateAudit(raw_path, False, errors=tuple(errors))

    target_sr = resolve_target_cubase_samplerate(
        track_sample_rates, template_sr=snap.tpl_sr, has_existing_audio=snap.has_existing_audio
    )
    target_bd, target_flt = resolve_target_cubase_bit_depth(
        track_formats,
        template_bit_depth=snap.tpl_bd,
        template_is_float=snap.tpl_flt,
        has_existing_audio=snap.has_existing_audio,
        is_blank_project=False,
    )
    warnings = _collect_session_warnings(
        snap,
        target_sr=target_sr,
        track_sample_rates=track_sample_rates,
        track_channel_counts=track_channel_counts,
    )
    return CubaseTemplateAudit(
        template_path=raw_path,
        is_valid=True,
        warnings=tuple(warnings),
        is_blank_project=False,
        app_version=snap.app_version,
        template_samplerate=snap.tpl_sr,
        template_bit_depth=snap.tpl_bd,
        template_is_float=snap.tpl_flt,
        effective_target_samplerate=target_sr,
        effective_target_bit_depth=target_bd,
        effective_target_is_float=target_flt,
        has_existing_audio=snap.has_existing_audio,
        pan_law_db=snap.pan_law_db,
        pan_law_label=snap.pan_law_label,
        track_count=snap.track_count,
        folder_count=snap.folder_count,
        group_count=snap.group_count,
        fx_count=snap.fx_count,
        vca_count=snap.vca_count,
    )
