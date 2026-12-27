"""Offline audit and multi-seed resolution for Logic Pro (``.logicx``) projects."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import plistlib
import struct
from typing import Any

SUPPORTED_LOGIC_FORMATS: tuple[int, ...] = (2513, 2514)
VALID_LOGIC_SAMPLE_RATES: tuple[int, ...] = (44100, 48000, 88200, 96000, 176400, 192000)

# Fixed offsets within Logic Pro's `gnoS` song-header record (raw record bytes including 36-byte header).
GNOS_PAN_LAW_OFFSET = 178
GNOS_SR_BASE_OFFSET = 322
GNOS_SR_MULT_OFFSET = 334
GNOS_SR_FLAGS_OFFSET = 335
GNOS_SR_FLAGS_MASK = 0x18

GNOS_BASE_44100_WORD = 0xE970
GNOS_BASE_48000_WORD = 0xF8AC

_SR_WORD_TO_BASE: dict[int, int] = {
    GNOS_BASE_44100_WORD: 44100,
    GNOS_BASE_48000_WORD: 48000,
}

_MULT_TO_SHIFT: dict[int, int] = {1: 0, 2: 1, 4: 2}


@dataclass(frozen=True)
class LogicPanLaw:
    """Decoded Logic Pro project Pan Law setting from ``gnoS[178]``."""

    code: int
    depth_db: float
    compensated: bool
    label: str


LOGIC_PAN_LAWS: dict[int, LogicPanLaw] = {
    0x00: LogicPanLaw(0x00, 0.0, False, "0 dB"),
    0x01: LogicPanLaw(0x01, -3.0, False, "-3 dB"),
    0x02: LogicPanLaw(0x02, -3.0, True, "-3 dB compensated"),
    0x03: LogicPanLaw(0x03, -4.5, False, "-4.5 dB"),
    0x04: LogicPanLaw(0x04, -4.5, True, "-4.5 dB compensated"),
    0x05: LogicPanLaw(0x05, -6.0, False, "-6 dB"),
    0x06: LogicPanLaw(0x06, -6.0, True, "-6 dB compensated"),
}

_FORMAT_LABELS: dict[int, str] = {
    2513: "Logic Pro 12.3.1 / 12.4 (format 2513)",
    2514: "Logic Pro 13.0+ (format 2514)",
}

# Candidate bundled blank seeds in preference order:
# a Logic 12 (format 2513) seed opens in both Logic 12 and Logic 13;
# Logic 13 (format 2514) ships bundled out of the box.
_BLANK_SEED_CANDIDATES: tuple[str, ...] = (
    "logicpro12_blank.logicx",
    "logicpro13_blank.logicx",
)


@dataclass(frozen=True)
class LogicTemplateAudit:
    """Result of auditing a Logic Pro ``.logicx`` template (or Blank Project seed)."""

    template_path: str
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_blank_project: bool = False
    format_word: int | None = None
    format_label: str = ""
    template_samplerate: int | None = None
    effective_target_samplerate: int | None = None
    has_existing_audio: bool = False
    detected_pan_law: LogicPanLaw | None = None
    track_count: int = 0
    stack_count: int = 0
    aux_count: int = 0

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def _find_gnos_raw(data: bytes) -> bytes | None:
    """Return the raw bytes of Logic Pro's ``gnoS`` song-header record, or ``None``."""
    try:
        from logicxkit.logic.services.stream.stream import project_records

        for rec in project_records(data):
            if rec.tag == b"gnoS":
                return rec.raw
    except Exception:
        return None
    return None


def read_logic_project_samplerate_from_data(data: bytes) -> int | None:
    """Decode the project sample rate directly from ``ProjectData``'s ``gnoS`` record."""
    raw = _find_gnos_raw(data)
    if raw is None or len(raw) <= GNOS_SR_FLAGS_OFFSET:
        return None
    w1, w2 = struct.unpack_from("<HH", raw, GNOS_SR_BASE_OFFSET)
    if w1 != w2:
        return None
    base = _SR_WORD_TO_BASE.get(w1)
    mult = int(raw[GNOS_SR_MULT_OFFSET])
    if base is None or mult not in _MULT_TO_SHIFT:
        return None
    shift = (int(raw[GNOS_SR_FLAGS_OFFSET]) & GNOS_SR_FLAGS_MASK) >> 3
    if shift != _MULT_TO_SHIFT[mult]:
        return None
    sr = base * mult
    return sr if sr in VALID_LOGIC_SAMPLE_RATES else None


def read_logic_pan_law(data: bytes) -> LogicPanLaw | None:
    """Decode Logic Pro's declared project Pan Law enum from ``gnoS[178]``."""
    raw = _find_gnos_raw(data)
    if raw is None or len(raw) <= GNOS_PAN_LAW_OFFSET:
        return None
    return LOGIC_PAN_LAWS.get(int(raw[GNOS_PAN_LAW_OFFSET]))


def resolve_target_logic_samplerate(
    track_sample_rates: Sequence[int],
    *,
    template_sr: int,
    has_existing_audio: bool,
) -> int:
    """Choose the optimal Logic Pro project sample rate from incoming tracks.

    Matches Pro Tools ``.ptx`` policy: when the template contains no pre-existing
    audio regions, selects the dominant Logic-supported sample rate among assigned
    tracks (breaking ties toward the highest rate) to avoid unnecessary resampling.
    When the template already contains audio regions, preserves *template_sr* so
    existing template audio is never varispeed-shifted.
    """
    fallback = int(template_sr) if int(template_sr) in VALID_LOGIC_SAMPLE_RATES else 48000
    if has_existing_audio:
        return fallback
    valid = [int(r) for r in track_sample_rates if int(r) in VALID_LOGIC_SAMPLE_RATES]
    if not valid:
        return fallback
    counts = Counter(valid)
    return max(counts, key=lambda r: (counts[r], r))


def logic_res_dir() -> Path:
    """Return the bundled ``sessionpreplib/res/`` directory path."""
    return Path(__file__).resolve().parent.parent / "res"


def resolve_blank_logic_seed(*, prefer_format: int | None = None) -> Path | None:
    """Locate the bundled blank ``.logicx`` seed bundle (supports multi-seed 2513/2514)."""
    res_dir = logic_res_dir()
    order: tuple[str, ...]
    if prefer_format == 2513:
        order = ("logicpro12_blank.logicx", "logicpro13_blank.logicx")
    elif prefer_format == 2514:
        order = ("logicpro13_blank.logicx", "logicpro12_blank.logicx")
    else:
        order = _BLANK_SEED_CANDIDATES
    for name in order:
        cand = res_dir / name
        if cand.is_dir() and (cand / "Alternatives").is_dir():
            return cand
    return None


def resolve_active_alternative(bundle_path: Path) -> tuple[str, list[str]]:
    """Resolve the active alternative directory name and all alternatives in *bundle_path*.

    Reads ``Resources/ProjectInformation.plist`` (``activeVariant`` / ``ActiveVariant``)
    when present and falls back to the first sorted alternative directory.
    """
    alt_dir = bundle_path / "Alternatives"
    alts = (
        sorted(p.name for p in alt_dir.iterdir() if p.is_dir() and (p / "ProjectData").is_file())
        if alt_dir.is_dir()
        else []
    )
    if not alts:
        raise FileNotFoundError(f"No valid Alternatives/<alt>/ProjectData in {bundle_path}")
    info_plist = bundle_path / "Resources" / "ProjectInformation.plist"
    if info_plist.is_file():
        try:
            with info_plist.open("rb") as fh:
                parsed = plistlib.load(fh)
            if isinstance(parsed, dict):
                raw = parsed.get("activeVariant")
                if raw is None:
                    raw = parsed.get("ActiveVariant")
                cand: str | None = None
                if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                    cand = f"{raw:03d}"
                elif isinstance(raw, str) and raw.strip():
                    s = raw.strip()
                    cand = f"{int(s):03d}" if s.isdigit() else s
                if cand and cand in alts:
                    return cand, alts
        except Exception:
            pass
    return alts[0], alts


def read_active_project_data(bundle_path: Path) -> tuple[bytes, str, list[str]]:
    """Load the active alternative's ``ProjectData`` bytes, returning ``(data, active_alt, alts)``."""
    active_alt, alts = resolve_active_alternative(bundle_path)
    data = (bundle_path / "Alternatives" / active_alt / "ProjectData").read_bytes()
    return data, active_alt, alts


def read_logic_metadata(bundle_path: Path, *, alternative: str | None = None) -> dict[str, Any]:
    """Read ``Alternatives/<active>/MetaData.plist`` from a ``.logicx`` bundle."""
    if alternative:
        alt = alternative
    else:
        try:
            alt, _alts = resolve_active_alternative(bundle_path)
        except Exception:
            alt = "000"
    meta_path = bundle_path / "Alternatives" / alt / "MetaData.plist"
    if not meta_path.is_file():
        return {}
    try:
        with meta_path.open("rb") as fh:
            parsed = plistlib.load(fh)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def logic_project_samplerate(
    bundle_path: Path,
    meta: dict[str, Any] | None = None,
    *,
    data: bytes | None = None,
    alternative: str | None = None,
) -> int:
    """Return the ``.logicx`` bundle's sample rate (preferring binary ``gnoS`` over ``MetaData.plist``)."""
    if data is not None:
        bin_sr = read_logic_project_samplerate_from_data(data)
        if bin_sr is not None:
            return bin_sr
    info = meta if meta is not None else read_logic_metadata(bundle_path, alternative=alternative)
    raw = info.get("SampleRate")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and int(raw) > 0:
        return int(raw)
    return 48000


def _collect_logic_warnings(
    *,
    tpl_sr: int,
    target_sr: int,
    has_existing_audio: bool,
    track_sample_rates: tuple[int, ...],
    track_channel_counts: tuple[int, ...],
    active_alt: str = "000",
    alternatives: tuple[str, ...] = (),
) -> list[str]:
    warnings: list[str] = []
    if len(alternatives) > 1:
        warnings.append(
            f"Template contains {len(alternatives)} Project Alternatives ({', '.join(alternatives)}); "
            f"SessionPrep will target active alternative '{active_alt}'."
        )
    mismatched = sorted({int(r) for r in track_sample_rates if r > 0 and int(r) != target_sr})
    if mismatched:
        rates_str = ", ".join(f"{r} Hz" for r in mismatched)
        if has_existing_audio:
            warnings.append(
                f"Sample-rate mismatch: template contains pre-existing audio at {tpl_sr} Hz while "
                f"assigned tracks use {rates_str} (staged WAVs in Media/Audio Files/ will be resampled to {tpl_sr} Hz)."
            )
        else:
            warnings.append(
                f"Mixed/non-standard track sample rates: Logic Pro project will run at {target_sr} Hz; "
                f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
            )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); Logic Pro audio "
            "strips created offline support mono (1 ch) or stereo (2 ch) WAVs."
        )
    return warnings


@dataclass(frozen=True)
class _BundleInspection:
    fmt: int | None
    label: str
    tpl_sr: int
    has_existing_audio: bool
    pan_law: LogicPanLaw | None
    track_count: int
    stack_count: int
    aux_count: int
    active_alt: str
    alternatives: tuple[str, ...]
    errors: tuple[str, ...]


def _validate_logic_bundle_data(
    bundle_path: Path,
    *,
    is_blank: bool,
) -> _BundleInspection:
    """Inspect binary format, integrity, Audio strip availability, stacks, and Stereo Out."""
    try:
        from logicxkit.logic.services.arrange.project_copy import find_project
        from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks
        from logicxkit.logic.services.mixer.binding import bound_channels, channels
        from logicxkit.logic.services.regions.audio_regions import read_audio_regions
        from logicxkit.logic.services.stream.validate import SAVED_BY, file_format, validate_project
    except ImportError:
        return _BundleInspection(
            None, "", 48000, False, None, 0, 0, 0, "000", (), ("logicxkit is not installed; Logic Pro export is unavailable.",)
        )

    try:
        proj = find_project(bundle_path)
        data, active_alt, alts = read_active_project_data(proj)
    except Exception as exc:
        return _BundleInspection(
            None, "", 48000, False, None, 0, 0, 0, "000", (), (f"Invalid Logic Pro .logicx bundle: {exc}",)
        )

    fmt = file_format(data)
    label = _FORMAT_LABELS.get(fmt, SAVED_BY.get(fmt, f"format {fmt}")) if fmt is not None else "unknown"
    errors: list[str] = []
    if fmt is None:
        errors.append("Unrecognized or corrupt Logic Pro ProjectData binary header.")
    elif fmt not in SUPPORTED_LOGIC_FORMATS:
        errors.append(
            f"Unsupported Logic Pro format {fmt} ({label}). "
            "Open and re-save this template in Logic Pro 12.3.1+ or 13.0+."
        )
    problems = validate_project(data)
    if problems:
        preview = "; ".join(problems[:3])
        errors.append(f"Logic Pro ProjectData integrity check failed ({len(problems)} issue(s)): {preview}")

    meta = read_logic_metadata(proj, alternative=active_alt)
    tpl_sr = logic_project_samplerate(proj, meta, data=data, alternative=active_alt)
    pan_law = read_logic_pan_law(data) if not errors else None
    chans = channels(data)
    bmap = bound_channels(data)
    has_stereo_out = any(c.label in ("Output 1-2", "Stereo Out") for c in chans.values())
    if not has_stereo_out:
        errors.append("Template has no Output 1-2 / Stereo Out channel strip.")
    has_audio_strip = any(
        ow in chans and chans[ow].label.startswith("Audio ") for ow in bmap.values()
    )
    if not errors and not has_audio_strip:
        errors.append("Template must contain at least one Audio track for offline track creation.")
    stacks = read_stacks(data) if not errors else []
    tracks = read_tracks(data) if not errors else []
    has_existing_audio = bool(read_audio_regions(data)) if not errors else False
    aux_count = sum(1 for c in chans.values() if c.in_use and c.label.startswith("Aux "))
    if not is_blank and not errors and not stacks and aux_count == 0:
        errors.append("Template has no Track Stacks or active Aux buses to assign tracks into.")
    if not is_blank and not errors:
        _warm_logic_topology_snapshot(data, bundle_path)
    return _BundleInspection(
        fmt, label, tpl_sr, has_existing_audio, pan_law, len(tracks), len(stacks), aux_count,
        active_alt, tuple(alts), tuple(errors),
    )


def _warm_logic_topology_snapshot(data: bytes, bundle_path: Path) -> None:
    """Populate the shared topology snapshot cache from already-read Logic ``ProjectData`` bytes."""
    from .template_audit_cache import logic_bundle_stat_signature, warm_topology_snapshot_from_parsed

    sig = logic_bundle_stat_signature(bundle_path)
    if sig is not None:
        warm_topology_snapshot_from_parsed("logic", "logic_topo", sig, data, bundle_path)


def _build_audit_from_inspection(
    template_path: str,
    insp: _BundleInspection,
    *,
    is_blank_project: bool,
    track_sample_rates: tuple[int, ...],
    track_channel_counts: tuple[int, ...],
) -> LogicTemplateAudit:
    target_sr = resolve_target_logic_samplerate(
        track_sample_rates, template_sr=insp.tpl_sr, has_existing_audio=insp.has_existing_audio
    )
    warnings = [] if insp.errors else _collect_logic_warnings(
        tpl_sr=insp.tpl_sr,
        target_sr=target_sr,
        has_existing_audio=insp.has_existing_audio,
        track_sample_rates=track_sample_rates,
        track_channel_counts=track_channel_counts,
        active_alt=insp.active_alt,
        alternatives=insp.alternatives,
    )
    return LogicTemplateAudit(
        template_path=template_path,
        is_valid=not insp.errors,
        errors=insp.errors,
        warnings=tuple(warnings),
        is_blank_project=is_blank_project,
        format_word=insp.fmt,
        format_label=insp.label,
        template_samplerate=insp.tpl_sr,
        effective_target_samplerate=target_sr,
        has_existing_audio=insp.has_existing_audio,
        detected_pan_law=insp.pan_law,
        track_count=insp.track_count,
        stack_count=insp.stack_count,
        aux_count=insp.aux_count,
    )


def _validate_logic_bundle_data_cached(
    bundle_path: Path,
    *,
    is_blank: bool,
) -> _BundleInspection:
    from .template_audit_cache import (
        get_cached_template_snapshot,
        logic_bundle_stat_signature,
        store_cached_template_snapshot,
    )

    sig = logic_bundle_stat_signature(bundle_path)
    cache_key = (is_blank, sig) if sig is not None else None
    if cache_key is not None:
        cached = get_cached_template_snapshot("logic", cache_key)
        if isinstance(cached, _BundleInspection):
            return cached
    insp = _validate_logic_bundle_data(bundle_path, is_blank=is_blank)
    if cache_key is not None and not insp.errors:
        store_cached_template_snapshot("logic", cache_key, insp)
    return insp


def audit_logic_template(
    template_path: str,
    *,
    is_blank_project: bool = False,
    gain_mode: str = "clip_gain_and_fader",
    track_sample_rates: tuple[int, ...] = (),
    track_channel_counts: tuple[int, ...] = (),
) -> LogicTemplateAudit:
    """Audit a Logic Pro ``.logicx`` template (or Blank Project seed) offline."""
    if is_blank_project:
        seed = resolve_blank_logic_seed()
        if seed is None:
            return LogicTemplateAudit(
                "", False, is_blank_project=True,
                errors=("Bundled blank Logic Pro seed (.logicx) was not found in sessionpreplib/res/.",),
            )
        insp = _validate_logic_bundle_data_cached(seed, is_blank=True)
        return _build_audit_from_inspection(
            str(seed), insp, is_blank_project=True,
            track_sample_rates=track_sample_rates, track_channel_counts=track_channel_counts,
        )

    raw_path = (template_path or "").strip()
    if not raw_path:
        return LogicTemplateAudit("", False, errors=("No Logic Pro .logicx template path configured.",))
    path = Path(raw_path)
    if not path.exists():
        return LogicTemplateAudit(raw_path, False, errors=(f"Logic Pro template not found: {raw_path}",))
    if path.suffix.lower() != ".logicx" or not path.is_dir():
        return LogicTemplateAudit(
            raw_path, False,
            errors=(f"Expected a .logicx Logic Pro project package directory, got: {os.path.basename(raw_path)}",),
        )
    insp = _validate_logic_bundle_data_cached(path, is_blank=False)
    return _build_audit_from_inspection(
        raw_path, insp, is_blank_project=False,
        track_sample_rates=track_sample_rates, track_channel_counts=track_channel_counts,
    )
