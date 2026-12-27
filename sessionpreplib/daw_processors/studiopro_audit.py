"""Offline audit and sample-rate / bit-depth resolution for Fender Studio Pro (``.song``) projects."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path

import songlib
from songlib.constants import MIXTOOL_CLASS_ID, VALID_SONG_BIT_DEPTHS, VALID_SONG_SAMPLE_RATES
from songlib.lowlevel import read_file_bounded

from .template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    store_cached_template_snapshot,
)

STUDIOPRO_DEFAULT_PAN_LAW_DB = -3.0
STUDIOPRO_FADER_MAX_DB = 10.0

_AUDIO_BUS_KINDS: frozenset[str] = frozenset({
    "AudioGroupChannel",
    "BusChannel",
    "AudioEffectChannel",
    "FXChannel",
})
_VCA_KINDS: frozenset[str] = frozenset({"AudioVCAChannel", "VCAChannel"})


@dataclass(frozen=True)
class StudioProTemplateAudit:
    """Result of auditing a Fender Studio Pro ``.song`` template (or Blank Project mode)."""

    template_path: str
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_blank_project: bool = False
    generator: str = ""
    template_samplerate: int | None = None
    template_bit_depth: int | None = None
    effective_target_samplerate: int | None = None
    effective_target_bit_depth: int | None = None
    has_existing_audio: bool = False
    pan_law_db: float = STUDIOPRO_DEFAULT_PAN_LAW_DB
    track_count: int = 0
    folder_count: int = 0
    bus_count: int = 0
    vca_count: int = 0

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def resolve_target_studiopro_samplerate(
    track_sample_rates: Sequence[int],
    *,
    template_sr: int,
    has_existing_audio: bool,
) -> int:
    """Choose the optimal Fender Studio Pro song sample rate from incoming tracks.

    Matches Pro Tools ``.ptx`` and Logic Pro ``.logicx`` policy: when the template
    contains no pre-existing audio events, selects the dominant valid Studio Pro
    sample rate among assigned tracks (breaking ties toward the highest rate) to
    avoid unnecessary resampling. When pre-existing audio is present, preserves
    *template_sr* so existing template clips are never pitch/speed-shifted.
    """
    fallback = int(template_sr) if int(template_sr) in VALID_SONG_SAMPLE_RATES else 48000
    if has_existing_audio:
        return fallback
    valid = [int(r) for r in track_sample_rates if int(r) in VALID_SONG_SAMPLE_RATES]
    if not valid:
        return fallback
    counts = Counter(valid)
    return max(counts, key=lambda r: (counts[r], r))


def resolve_target_studiopro_bit_depth(
    track_bit_depths: Sequence[int],
    *,
    template_bit_depth: int,
    has_existing_audio: bool,
) -> int:
    """Choose target Studio Pro song bit depth (16/24/32/64; defaulting to 24)."""
    fallback = int(template_bit_depth) if int(template_bit_depth) in VALID_SONG_BIT_DEPTHS else 24
    if has_existing_audio:
        return fallback
    valid = [int(b) for b in track_bit_depths if int(b) in VALID_SONG_BIT_DEPTHS]
    if not valid:
        return fallback
    counts = Counter(valid)
    return max(counts, key=lambda b: (counts[b], b))


def song_has_existing_audio(song: songlib.SongSession) -> bool:
    """Return True if *song* already contains audio timeline events or registered audio clips."""
    if any(trk.events for trk in song.tracks if trk.tag == "MediaTrack"):
        return True
    return bool(song.media)


def _is_patchable_slot1_mixtool(ch: songlib.SongChannel) -> bool:
    """Return True if Slot 1 pre-fader insert on *ch* is a patchable stock Mixtool."""
    slot1 = next((ins for ins in ch.inserts if not ins.post_fader and ins.slot_index == 0), None)
    if slot1 is None:
        return False
    if (slot1.class_id or "").upper() != MIXTOOL_CLASS_ID.upper() and slot1.name.lower() != "mixtool":
        return False
    return not slot1.preset_missing and bool(slot1.preset_path)


@dataclass(frozen=True)
class _StudioProTemplateSnapshot:
    """Immutable file-level metadata extracted from a validated ``.song`` template."""

    generator: str
    tpl_sr: int
    tpl_bd: int
    has_existing_audio: bool
    pan_law_db: float
    track_count: int
    folder_count: int
    bus_count: int
    vca_count: int
    blocked_slot1_buses: tuple[str, ...]


def _collect_template_warnings(
    snap: _StudioProTemplateSnapshot,
    *,
    target_sr: int,
    trim_plugin: str,
    stage_bus_faders: bool,
    track_sample_rates: tuple[int, ...],
    track_channel_counts: tuple[int, ...],
) -> list[str]:
    warnings: list[str] = []
    mismatched = sorted({int(r) for r in track_sample_rates if r > 0 and int(r) != target_sr})
    if mismatched:
        rates_str = ", ".join(f"{r} Hz" for r in mismatched)
        if snap.has_existing_audio:
            warnings.append(
                f"Sample-rate mismatch: template contains pre-existing audio at {snap.tpl_sr} Hz while "
                f"assigned tracks use {rates_str} (staged WAVs in Media/ will be resampled to {snap.tpl_sr} Hz)."
            )
        else:
            warnings.append(
                f"Mixed/non-standard track sample rates: Studio Pro song will run at {target_sr} Hz; "
                f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
            )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); Fender Studio Pro audio "
            "tracks created offline support mono (1 ch) or stereo (2 ch) WAVs."
        )
    if stage_bus_faders and trim_plugin == "mixtool" and snap.blocked_slot1_buses:
        sample = ", ".join(snap.blocked_slot1_buses[:4])
        more = f" (+{len(snap.blocked_slot1_buses) - 4} more)" if len(snap.blocked_slot1_buses) > 4 else ""
        warnings.append(
            f"Slot 1 is occupied by a non-Mixtool insert on bus(es): {sample}{more}. "
            "Switch Pre-Insert Trim to 'Channel Input Trim (Built-in)' or free Slot 1."
        )
    return warnings


def _audit_blank_project(
    track_sample_rates: tuple[int, ...],
    track_bit_depths: tuple[int, ...],
    track_channel_counts: tuple[int, ...],
) -> StudioProTemplateAudit:
    target_sr = resolve_target_studiopro_samplerate(
        track_sample_rates, template_sr=48000, has_existing_audio=False
    )
    target_bd = resolve_target_studiopro_bit_depth(
        track_bit_depths, template_bit_depth=24, has_existing_audio=False
    )
    warnings: list[str] = []
    mismatched = sorted({int(r) for r in track_sample_rates if r > 0 and int(r) != target_sr})
    if mismatched:
        rates_str = ", ".join(f"{r} Hz" for r in mismatched)
        warnings.append(
            f"Mixed/non-standard track sample rates: Blank Studio Pro song will run at {target_sr} Hz; "
            f"outlier tracks ({rates_str}) will be polyphase-resampled to {target_sr} Hz."
        )
    if any(int(ch) > 2 for ch in track_channel_counts):
        warnings.append(
            "One or more assigned tracks exceed stereo (>2 channels); Fender Studio Pro audio "
            "tracks created offline support mono (1 ch) or stereo (2 ch) WAVs."
        )
    return StudioProTemplateAudit(
        template_path="",
        is_valid=True,
        warnings=tuple(warnings),
        is_blank_project=True,
        generator="Studio Pro/8.2.2.115879",
        template_samplerate=target_sr,
        template_bit_depth=target_bd,
        effective_target_samplerate=target_sr,
        effective_target_bit_depth=target_bd,
        has_existing_audio=False,
        pan_law_db=STUDIOPRO_DEFAULT_PAN_LAW_DB,
    )


def _validate_template_song(path: Path) -> tuple[songlib.SongSession | None, list[str]]:
    # Read from disk once through songlib's local-path and max-size guards before
    # running archive CRC/member validation and XML parsing on the in-memory bytes.
    try:
        raw = read_file_bounded(path, label="Fender Studio Pro .song template")
    except (OSError, songlib.SongValidationError, songlib.SongCorruptFileError) as exc:
        return None, [f"Could not read Fender Studio Pro .song template: {exc}"]
    check = songlib.check_song_archive(raw)
    if not check.is_valid:
        errs = list(check.errors) if check.errors else [f"Invalid .song archive: {path.name}"]
        return None, errs
    try:
        song = songlib.SongSession.from_bytes(raw, source_path=str(path))
    except Exception as exc:
        return None, [f"Could not parse Fender Studio Pro .song template: {exc}"]
    errors: list[str] = []
    has_main = any(ch.kind == "AudioOutputChannel" for ch in song.channels)
    if not has_main:
        errors.append("Template has no Main AudioOutputChannel in Devices/audiomixer.xml.")
    folders = [t for t in song.tracks if t.tag == "FolderTrack"]
    buses = [c for c in song.channels if c.kind in ("AudioGroupChannel", "BusChannel")]
    if not folders and not buses:
        errors.append("Template has no Folder Tracks or Group Bus channels to assign tracks into.")
    return song, errors


def _load_studiopro_template_snapshot(
    path: Path,
) -> tuple[_StudioProTemplateSnapshot | None, list[str]]:
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("studiopro", sig)
        if isinstance(cached, _StudioProTemplateSnapshot):
            return cached, []

    song, errors = _validate_template_song(path)
    if song is None or errors:
        return None, errors

    tpl_sr = int(song.info.sample_rate) if (song.info.sample_rate and song.info.sample_rate > 0) else 48000
    tpl_bd = int(song.info.bit_depth) if (song.info.bit_depth and song.info.bit_depth > 0) else 24
    pan_law = float(song.info.pan_law_db) if song.info.pan_law_db is not None else STUDIOPRO_DEFAULT_PAN_LAW_DB
    blocked_buses = tuple(
        ch.label or ch.name
        for ch in song.channels
        if ch.kind in _AUDIO_BUS_KINDS
        and any(not ins.post_fader and ins.slot_index == 0 for ins in ch.inserts)
        and not _is_patchable_slot1_mixtool(ch)
    )
    snap = _StudioProTemplateSnapshot(
        generator=song.info.generator or "",
        tpl_sr=tpl_sr,
        tpl_bd=tpl_bd,
        has_existing_audio=song_has_existing_audio(song),
        pan_law_db=pan_law,
        track_count=len(song.tracks),
        folder_count=sum(1 for t in song.tracks if t.tag == "FolderTrack"),
        bus_count=sum(1 for c in song.channels if c.kind in _AUDIO_BUS_KINDS),
        vca_count=sum(1 for c in song.channels if c.kind in _VCA_KINDS),
        blocked_slot1_buses=blocked_buses,
    )
    if sig is not None:
        store_cached_template_snapshot("studiopro", sig, snap)
        _warm_studiopro_topology_snapshot(song, path, sig)
    return snap, []


def _warm_studiopro_topology_snapshot(song: object, path: Path, sig: tuple[str, int, int]) -> None:
    """Populate the shared topology snapshot cache from an already-parsed ``songlib.SongSession``."""
    from .template_audit_cache import warm_topology_snapshot_from_parsed

    warm_topology_snapshot_from_parsed("studiopro", "studiopro_topo", sig, song, path)


@dataclass(frozen=True)
class StudioProAuditRequest:
    """Bundled parameters for :func:`audit_studiopro_template`."""

    template_path: str
    is_blank_project: bool = False
    trim_plugin: str = "input_fx"
    stage_bus_faders: bool = True
    track_sample_rates: tuple[int, ...] = ()
    track_bit_depths: tuple[int, ...] = ()
    track_channel_counts: tuple[int, ...] = ()


def audit_studiopro_template(
    template_path: str,
    *,
    is_blank_project: bool = False,
    trim_plugin: str = "input_fx",
    stage_bus_faders: bool = True,
    track_sample_rates: tuple[int, ...] = (),
    track_bit_depths: tuple[int, ...] = (),
    track_channel_counts: tuple[int, ...] = (),
) -> StudioProTemplateAudit:
    """Audit a Fender Studio Pro ``.song`` template (or Blank Project mode) offline."""
    if is_blank_project:
        return _audit_blank_project(track_sample_rates, track_bit_depths, track_channel_counts)

    raw_path = (template_path or "").strip()
    if not raw_path:
        return StudioProTemplateAudit("", False, errors=("No Fender Studio Pro .song template path configured.",))
    path = Path(raw_path)
    if not path.is_file():
        return StudioProTemplateAudit(raw_path, False, errors=(f"Fender Studio Pro template not found: {raw_path}",))
    if path.suffix.lower() != ".song":
        return StudioProTemplateAudit(
            raw_path,
            False,
            errors=(f"Expected a .song Fender Studio Pro file, got: {os.path.basename(raw_path)}",),
        )

    snap, errors = _load_studiopro_template_snapshot(path)
    if snap is None or errors:
        return StudioProTemplateAudit(raw_path, False, errors=tuple(errors))

    target_sr = resolve_target_studiopro_samplerate(
        track_sample_rates, template_sr=snap.tpl_sr, has_existing_audio=snap.has_existing_audio
    )
    target_bd = resolve_target_studiopro_bit_depth(
        track_bit_depths, template_bit_depth=snap.tpl_bd, has_existing_audio=snap.has_existing_audio
    )
    warnings = _collect_template_warnings(
        snap,
        target_sr=target_sr,
        trim_plugin=(trim_plugin or "input_fx").strip().lower(),
        stage_bus_faders=stage_bus_faders,
        track_sample_rates=track_sample_rates,
        track_channel_counts=track_channel_counts,
    )
    return StudioProTemplateAudit(
        template_path=raw_path,
        is_valid=True,
        warnings=tuple(warnings),
        is_blank_project=False,
        generator=snap.generator,
        template_samplerate=snap.tpl_sr,
        template_bit_depth=snap.tpl_bd,
        effective_target_samplerate=target_sr,
        effective_target_bit_depth=target_bd,
        has_existing_audio=snap.has_existing_audio,
        pan_law_db=snap.pan_law_db,
        track_count=snap.track_count,
        folder_count=snap.folder_count,
        bus_count=snap.bus_count,
        vca_count=snap.vca_count,
    )
