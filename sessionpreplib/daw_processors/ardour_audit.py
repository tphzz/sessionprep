"""Offline audit and sample-rate / bit-depth resolution for Ardour 7/8/9 (``.ardour`` / ``.template``)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .ardour_xml import (
    ARDOUR_DEFAULT_FADER_CEILING_DB,
    ARDOUR_DEFAULT_PAN_LAW_DB,
    ARDOUR_FADER_MAX_DB,
    ARDOUR_FADER_MIN_DB,
    ARDOUR_REGION_GAIN_MAX_DB,
    ARDOUR_REGION_GAIN_MIN_DB,
    ARDOUR_TRIM_MAX_DB,
    ARDOUR_TRIM_MIN_DB,
    MAX_ARDOUR_FILE_BYTES,
    ArdourMixbusUnsupportedError,
    ArdourSession,
    ArdourUnsupportedVersionError,
    ArdourXmlError,
    parse_ardour_xml,
)
from .template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    store_cached_template_snapshot,
)

__all__ = [
    "ARDOUR_DEFAULT_FADER_CEILING_DB",
    "ARDOUR_DEFAULT_PAN_LAW_DB",
    "ARDOUR_FADER_MAX_DB",
    "ARDOUR_FADER_MIN_DB",
    "ARDOUR_REGION_GAIN_MAX_DB",
    "ARDOUR_REGION_GAIN_MIN_DB",
    "ARDOUR_TRIM_MAX_DB",
    "ARDOUR_TRIM_MIN_DB",
    "VALID_ARDOUR_SAMPLE_RATES",
    "ArdourTemplateAudit",
    "ardour_has_existing_audio",
    "audit_ardour_template",
    "resolve_target_ardour_bit_depth",
    "resolve_target_ardour_samplerate",
]

VALID_ARDOUR_SAMPLE_RATES: frozenset[int] = frozenset({
    44100, 48000, 88200, 96000, 176400, 192000,
})
_VALID_INT_BIT_DEPTHS: frozenset[int] = frozenset({16, 24})
_VALID_FLOAT_BIT_DEPTHS: frozenset[int] = frozenset({32})
_VALID_TEMPLATE_EXTS: frozenset[str] = frozenset({".ardour", ".template"})


@dataclass(frozen=True)
class ArdourTemplateAudit:
    """Result of auditing an Ardour 7/8/9 ``.ardour`` / ``.template`` file (or Blank Project mode)."""

    template_path: str
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_blank_project: bool = False
    is_session_template: bool = False
    app_version: str = ""
    schema_version: int = 0
    template_samplerate: int | None = None
    template_bit_depth: int | None = None
    template_is_float: bool = True
    effective_target_samplerate: int | None = None
    effective_target_bit_depth: int | None = None
    effective_target_is_float: bool = True
    has_existing_audio: bool = False
    pan_law_db: float = ARDOUR_DEFAULT_PAN_LAW_DB
    pan_law_label: str = "Equal Power (-3.0 dB)"
    track_count: int = 0
    group_count: int = 0
    bus_count: int = 0
    vca_count: int = 0

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def ardour_has_existing_audio(sess: ArdourSession) -> bool:
    """Return True if *sess* already contains audio sources or populated audio playlists."""
    if any(src.source_type == "audio" for src in sess.sources):
        return True
    return any(cnt > 0 for cnt in sess.playlist_region_counts.values())


def resolve_target_ardour_samplerate(
    track_sample_rates: Sequence[int],
    *,
    template_sr: int,
    has_existing_audio: bool,
) -> int:
    """Choose the target Ardour sample rate without pitch-shifting existing template audio."""
    fallback = int(template_sr) if int(template_sr) in VALID_ARDOUR_SAMPLE_RATES else 48000
    if has_existing_audio:
        return fallback
    valid = [int(r) for r in track_sample_rates if int(r) in VALID_ARDOUR_SAMPLE_RATES]
    if not valid:
        return fallback
    counts = Counter(valid)
    return max(counts, key=lambda r: (counts[r], r))


def resolve_target_ardour_bit_depth(
    track_formats: Sequence[tuple[int, bool]],
    *,
    template_bit_depth: int,
    template_is_float: bool,
    has_existing_audio: bool,
    is_blank_project: bool = False,
) -> tuple[int, bool]:
    """Choose Ardour native audio format (16-bit PCM, 24-bit PCM, or 32-bit float)."""
    if not is_blank_project and (has_existing_audio or template_is_float):
        if template_is_float:
            return 32, True
        return (16 if int(template_bit_depth) == 16 else 24), False
    normalized: list[tuple[int, bool]] = []
    for bd, flt in track_formats:
        if flt or int(bd) >= 32:
            normalized.append((32, True))
        elif int(bd) in _VALID_INT_BIT_DEPTHS:
            normalized.append((int(bd), False))
    if not normalized:
        return (32, True) if template_is_float else ((16 if int(template_bit_depth) == 16 else 24), False)
    counts = Counter(normalized)
    return max(counts, key=lambda p: (counts[p], 1 if p[1] else 0, p[0]))


@dataclass(frozen=True)
class _ArdourTemplateSnapshot:
    app_version: str
    schema_version: int
    is_session_template: bool
    tpl_sr: int
    tpl_bd: int
    tpl_flt: bool
    has_existing_audio: bool
    track_count: int
    group_count: int
    bus_count: int
    vca_count: int
    static_warnings: tuple[str, ...]


def _duplicate_casefold_names(names: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for raw in names:
        key = raw.strip().casefold()
        if not key:
            continue
        if key in seen:
            dups.append(raw)
        else:
            seen.add(key)
    return dups


def _collect_static_warnings(sess: ArdourSession, path: Path) -> tuple[str, ...]:
    warnings: list[str] = []
    wide_buses = [
        r.name for r in sess.routes
        if (r.is_audio_bus or r.is_master) and max(r.input_audio_channels, r.output_audio_channels) > 2
    ]
    if wide_buses:
        sample = ", ".join(wide_buses[:4])
        more = f" (+{len(wide_buses) - 4} more)" if len(wide_buses) > 4 else ""
        warnings.append(
            f"Multi-channel (>2 ch) bus width detected on {sample}{more} — Signal Flow simulates "
            "those buses with stereo summing."
        )
    dup_buses = _duplicate_casefold_names([r.name for r in sess.routes if r.is_audio_bus])
    if dup_buses:
        sample = ", ".join(repr(n) for n in dup_buses[:4])
        warnings.append(
            f"Duplicate template AudioBus name detected ({sample}) — rename duplicate buses in Ardour "
            "for unambiguous routing."
        )
    dup_groups = _duplicate_casefold_names([rg.name for rg in sess.route_groups])
    if dup_groups:
        sample = ", ".join(repr(n) for n in dup_groups[:4])
        warnings.append(
            f"Duplicate template RouteGroup name detected ({sample}) — rename duplicate groups in Ardour "
            "for unambiguous routing."
        )
    has_assignable = any(r.is_audio_bus for r in sess.routes) or bool(sess.route_groups)
    if not has_assignable:
        warnings.append(
            "Template has no AudioBuses or RouteGroups — assigned tracks will be placed at Top Level "
            "and routed to Master."
        )
    if sess.info.is_template:
        sibling_plugins = path.parent / "plugins"
        try:
            has_plugins = sibling_plugins.is_dir() and any(sibling_plugins.iterdir())
        except OSError:
            has_plugins = False
        if has_plugins:
            warnings.append(
                "Ardour session template includes external plugin state sidecars in plugins/ — "
                "sidecar plugin files will be copied into the exported session folder."
            )
    return tuple(warnings)


def _collect_session_warnings(
    snap: _ArdourTemplateSnapshot,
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
                f"assigned tracks use {rates_str} (staged WAVs in interchange/ will be resampled to {snap.tpl_sr} Hz)."
            )
        else:
            warnings.append(
                f"Mixed/non-standard track sample rates: Ardour session will run at {target_sr} Hz; "
                f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
            )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); offline Ardour audio tracks "
            "support mono (1 ch) or stereo (2 ch) WAVs."
        )
    warnings.extend(snap.static_warnings)
    return warnings


def _audit_blank_project(
    track_sample_rates: tuple[int, ...],
    track_formats: tuple[tuple[int, bool], ...],
    track_channel_counts: tuple[int, ...],
) -> ArdourTemplateAudit:
    target_sr = resolve_target_ardour_samplerate(
        track_sample_rates, template_sr=48000, has_existing_audio=False,
    )
    target_bd, target_flt = resolve_target_ardour_bit_depth(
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
            f"Mixed/non-standard track sample rates: Blank Ardour project will run at {target_sr} Hz; "
            f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
        )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); offline Ardour audio tracks "
            "support mono (1 ch) or stereo (2 ch) WAVs."
        )
    return ArdourTemplateAudit(
        template_path="",
        is_valid=True,
        warnings=tuple(warnings),
        is_blank_project=True,
        app_version="Ardour 7/8/9 (Zero-Donor)",
        schema_version=7004,
        template_samplerate=target_sr,
        template_bit_depth=target_bd,
        template_is_float=target_flt,
        effective_target_samplerate=target_sr,
        effective_target_bit_depth=target_bd,
        effective_target_is_float=target_flt,
        has_existing_audio=False,
    )


def _validate_ardour_file(path: Path) -> tuple[ArdourSession | None, list[str]]:
    try:
        if path.stat().st_size > MAX_ARDOUR_FILE_BYTES:
            return None, [
                f"Ardour session/template file exceeds the {MAX_ARDOUR_FILE_BYTES // (1024 * 1024)} MiB safety limit."
            ]
        raw = path.read_bytes()
    except OSError as exc:
        return None, [f"Could not read Ardour session/template file: {exc}"]
    try:
        sess = parse_ardour_xml(raw, is_template=(path.suffix.lower() == ".template"))
    except ArdourUnsupportedVersionError:
        return None, [
            "Legacy Ardour 6 or earlier session format (version < 7000) is not supported; "
            "re-save the session or template in Ardour 7, 8, or 9."
        ]
    except ArdourMixbusUnsupportedError:
        return None, [
            "Harrison Mixbus sessions and templates are not supported by the Ardour processor."
        ]
    except ArdourXmlError as exc:
        return None, [f"Invalid or corrupt Ardour XML file: {exc}"]
    if sess.master_route() is None:
        return None, [
            "Ardour template has no Master bus (MasterOut route) — add a stereo Master bus in Ardour."
        ]
    return sess, []


def _load_or_build_snapshot(path: Path) -> tuple[_ArdourTemplateSnapshot | None, list[str]]:
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("ardour", sig)
        if isinstance(cached, _ArdourTemplateSnapshot):
            return cached, []
    sess, errors = _validate_ardour_file(path)
    if errors or sess is None:
        return None, errors
    app_ver = sess.info.modified_with or sess.info.created_with or f"Ardour (v{sess.info.version})"
    snap = _ArdourTemplateSnapshot(
        app_version=app_ver,
        schema_version=sess.info.version,
        is_session_template=sess.info.is_template,
        tpl_sr=sess.info.sample_rate,
        tpl_bd=sess.info.bit_depth,
        tpl_flt=sess.info.is_float,
        has_existing_audio=ardour_has_existing_audio(sess),
        track_count=sum(1 for r in sess.routes if r.is_audio_track),
        group_count=len(sess.route_groups),
        bus_count=sum(1 for r in sess.routes if r.is_audio_bus),
        vca_count=len(sess.vcas),
        static_warnings=_collect_static_warnings(sess, path),
    )
    if sig is not None:
        store_cached_template_snapshot("ardour", sig, snap)
        _warm_ardour_topology_snapshot(sess, path, sig)
    return snap, []


def _warm_ardour_topology_snapshot(sess: ArdourSession, path: Path, sig: tuple[str, int, int]) -> None:
    """Populate the shared topology snapshot cache from an already-parsed ``ArdourSession``."""
    from .template_audit_cache import warm_topology_snapshot_from_parsed

    warm_topology_snapshot_from_parsed("ardour", "ardour_topo", sig, sess, path)


def audit_ardour_template(
    template_path: str | Path | None,
    *,
    is_blank_project: bool = False,
    track_sample_rates: tuple[int, ...] = (),
    track_formats: tuple[tuple[int, bool], ...] = (),
    track_channel_counts: tuple[int, ...] = (),
) -> ArdourTemplateAudit:
    """Validate an Ardour 7/8/9 ``.ardour`` / ``.template`` file (or Blank Project mode)."""
    if is_blank_project:
        return _audit_blank_project(track_sample_rates, track_formats, track_channel_counts)
    raw_path = str(template_path or "").strip()
    if not raw_path:
        return ArdourTemplateAudit("", False, errors=("No Ardour template file configured.",))
    path = Path(raw_path)
    if not path.is_file():
        return ArdourTemplateAudit(raw_path, False, errors=(f"Ardour template file not found: {raw_path}",))
    if path.suffix.lower() not in _VALID_TEMPLATE_EXTS:
        return ArdourTemplateAudit(
            raw_path, False,
            errors=(f"Expected an Ardour .ardour or .template file, got '{path.suffix or path.name}'.",),
        )
    snap, errors = _load_or_build_snapshot(path)
    if errors or snap is None:
        return ArdourTemplateAudit(raw_path, False, errors=tuple(errors))
    target_sr = resolve_target_ardour_samplerate(
        track_sample_rates, template_sr=snap.tpl_sr, has_existing_audio=snap.has_existing_audio,
    )
    target_bd, target_flt = resolve_target_ardour_bit_depth(
        track_formats,
        template_bit_depth=snap.tpl_bd,
        template_is_float=snap.tpl_flt,
        has_existing_audio=snap.has_existing_audio,
        is_blank_project=False,
    )
    warnings = _collect_session_warnings(
        snap, target_sr=target_sr,
        track_sample_rates=track_sample_rates,
        track_channel_counts=track_channel_counts,
    )
    return ArdourTemplateAudit(
        template_path=raw_path,
        is_valid=True,
        warnings=tuple(warnings),
        is_blank_project=False,
        is_session_template=snap.is_session_template,
        app_version=snap.app_version,
        schema_version=snap.schema_version,
        template_samplerate=snap.tpl_sr,
        template_bit_depth=snap.tpl_bd,
        template_is_float=snap.tpl_flt,
        effective_target_samplerate=target_sr,
        effective_target_bit_depth=target_bd,
        effective_target_is_float=target_flt,
        has_existing_audio=snap.has_existing_audio,
        track_count=snap.track_count,
        group_count=snap.group_count,
        bus_count=snap.bus_count,
        vca_count=snap.vca_count,
    )
