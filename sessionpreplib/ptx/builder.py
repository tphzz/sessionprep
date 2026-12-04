"""Ergonomic zero-donor Pro Tools ``.ptx`` / ``.ptxt`` builder and declarative JSON spec I/O.

Usage::

    b = PtxSessionBuilder(sample_rate=48000, bit_depth=24, tempo=120.0, meter=(4, 4))
    drums_bus = b.add_bus("Drums", format="Stereo")
    drums_rf = b.add_folder("DRUMS", routing=True, format="Stereo", input=drums_bus, color="red")
    kick = b.add_audio_track("Kick", format="Mono", folder=drums_rf, output=drums_bus, volume_db=-2.0)
    kick.add_insert("A", "Trim", gain_db=-3.5)
    b.save("FromScratch.ptx")
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal
import uuid

from ._document import PtxBuffer
from .aax_catalog import AaxPluginCatalog, AaxPluginVariant
from .codec import atomic_write_bytes, is_unsafe_local_path, read_file_bounded
from .editor import BusHandle
from .models import (
    FPS_CODE_MAP,
    PtxBusRequest,
    PtxClipLoop,
    PtxGroupAttributes,
    PtxInsertRequest,
    PtxKeySignature,
    PtxMeterEvent,
    PtxMidiClipRequest,
    PtxMidiControlEvent,
    PtxMidiControlLane,
    PtxMidiNote,
    PtxMidiSysEx,
    PtxNotFoundError,
    PtxSendRequest,
    PtxSessionInfo,
    PtxTempoEvent,
    PtxTrackStatePatch,
    PtxValidationError,
)
from .patch_builder import PtxPatchBuilder
from .stock_plugins import StockPluginSpec
from .tfx_presets import AaxPresetLibrary, TfxPreset
from .timeline import PtxTimeline, TimelineOverrideProxy
from .units import (
    ColorSpec,
    FpsSpec,
    KeySpec,
    NoteSpec,
    PullSpec,
    SlotSpec,
    TimeSpec,
    _timecode_to_seconds,
    build_sequential_meter_events,
    format_key_signature,
    normalize_timebase,
    parse_color_index,
    parse_fps_code,
    parse_key_signature,
    parse_note_number,
    parse_pull_code,
    parse_record_mode_code,
    parse_time_to_samples,
    parse_time_to_ticks,
)
from .wav_probe import probe_audio_header
from .writer import (
    OfflineAudioTrackRequest,
    OfflineClipSpec,
    OfflineFadeRequest,
    OfflineGroupRequest,
    OfflineMarkerRequest,
    OfflineNonAudioTrackRequest,
    OfflinePtxWriteRequest,
    build_offline_ptx_buffer,
)
from .writer_blueprints import resolve_track_format_codes
from .writer_media_mutations import AudioFileWriteSpec
from .writer_skeleton import create_blank_ptx_decrypted


class _UnsetType:
    """Sentinel distinguishing omitted ``output=`` (default to ``main_out``) from explicit ``output=None``."""

    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET_BUS = _UnsetType()
OutputBusArg = BusHandle | str | None | _UnsetType


def _probe_disk_audio_spec(
    path: Path,
    *,
    default_sr: int,
    default_bd: int,
    default_ch: int,
    allow_missing: bool = False,
) -> AudioFileWriteSpec:
    if is_unsafe_local_path(path):
        raise PtxValidationError(f"Refusing to probe unsafe or network audio path: {path}")
    exists = path.is_file()
    if not exists:
        if not allow_missing:
            raise FileNotFoundError(f"Audio file not found: {path}")
        return AudioFileWriteSpec(
            filename=path.name, sample_rate=default_sr, channels=default_ch,
            bit_depth=default_bd, length_samples=max(1, default_sr),
            file_id8=uuid.uuid4().bytes[:8], smpte_umid32=b"\x00" * 32, filetime_u64=0,
        )
    try:
        hdr = probe_audio_header(path)
    except OSError as exc:
        if not allow_missing:
            raise PtxValidationError(f"Could not read audio file {path}: {exc}") from exc
        hdr = None
    if hdr is None and path.suffix.lower() in (".wav", ".bwf", ".aif", ".aiff", ".aifc") and not allow_missing:
        raise PtxValidationError(f"Malformed or unsupported audio header: {path}")
    sr, ch, bd, frames = hdr if hdr is not None else (default_sr, default_ch, default_bd, default_sr)
    filetime = (int(path.stat().st_mtime) + 11_644_473_600) * 10_000_000
    return AudioFileWriteSpec(
        filename=path.name, sample_rate=sr, channels=ch, bit_depth=bd,
        length_samples=max(1, frames), file_id8=uuid.uuid4().bytes[:8],
        smpte_umid32=b"\x00" * 32, filetime_u64=filetime,
    )


@dataclass(frozen=True, slots=True)
class _TrackInit:
    """Bundled track creation attributes for :meth:`PtxSessionBuilder._add_track`."""

    name: str
    track_type: str
    format: str = "Stereo"
    folder: TrackBuilder | str | None = None
    input: BusHandle | str | None = None
    output: OutputBusArg = _UNSET_BUS
    color: ColorSpec | None = None
    volume_db: float | None = None
    pan_left: int | None = None
    pan_right: int | None = None
    muted: bool = False
    soloed: bool = False
    solo_safe: bool = False
    hidden: bool = False
    inactive: bool = False
    folder_open: bool | None = None
    height: str | int | None = None
    user_delay: int = 0
    timebase: Literal["Samples", "Ticks"] = "Samples"
    timebase_explicit: bool = False


@dataclass
class _PlannedTrack:
    name: str
    track_type: str
    track_format: str
    channels: int
    folder_name: str | None = None
    input_bus: str | None = None
    output_bus: str | None | _UnsetType = _UNSET_BUS
    additional_outputs: list[str] = field(default_factory=list)
    color_index: int = 0xFFFE
    volume_db: float | None = None
    pan_left: int | None = None
    pan_right: int | None = None
    is_muted: bool = False
    is_soloed: bool = False
    is_solo_safe: bool = False
    is_hidden: bool = False
    is_inactive: bool = False
    is_folder_open: bool | None = None
    height: str | int | None = None
    user_delay_samples: int = 0
    timebase: Literal["Samples", "Ticks"] = "Samples"
    timebase_explicit: bool = False
    clips: list[OfflineClipSpec] = field(default_factory=list)
    clip_gains: list[tuple[int, float]] = field(default_factory=list)
    fades: list[OfflineFadeRequest] = field(default_factory=list)
    sends: list[PtxSendRequest] = field(default_factory=list)
    inserts: list[PtxInsertRequest] = field(default_factory=list)
    midi_clips: list[PtxMidiClipRequest] = field(default_factory=list)
    automation: list[tuple[str, list[tuple[int, float]], str | None]] = field(default_factory=list)
    send_automation: list[tuple[SlotSpec, str, list[tuple[int, float]], str | None]] = field(default_factory=list)
    plugin_automation: list[tuple[SlotSpec, str, list[tuple[int, float]], str | None, int, str | None]] = field(default_factory=list)
    playlists: list[str] = field(default_factory=list)


class TrackBuilder:
    """Fluent track handle returned by :class:`PtxSessionBuilder` ``add_*_track`` / ``add_folder``."""

    def __init__(self, builder: PtxSessionBuilder, planned: _PlannedTrack) -> None:
        self._builder = builder
        self._t = planned

    @property
    def name(self) -> str:
        return self._t.name

    def __str__(self) -> str:
        return self._t.name

    def __repr__(self) -> str:
        return f"TrackBuilder(name={self._t.name!r}, type={self._t.track_type!r}, format={self._t.track_format!r})"

    def set_volume(self, db: float) -> TrackBuilder:
        """Set static main-fader volume in dB."""
        if isinstance(db, bool) or not isinstance(db, (int, float)) or not math.isfinite(float(db)):
            raise PtxValidationError(f"Volume dB must be finite numeric, got {db!r}")
        self._t.volume_db = float(db)
        return self

    def set_pan(self, left: int, right: int | None = None) -> TrackBuilder:
        """Set static pan (``-100..+100``)."""
        if isinstance(left, bool) or not isinstance(left, int):
            raise PtxValidationError(f"Pan left must be an int, got {left!r}")
        if right is not None and (isinstance(right, bool) or not isinstance(right, int)):
            raise PtxValidationError(f"Pan right must be an int, got {right!r}")
        self._t.pan_left = left
        self._t.pan_right = right
        return self

    def set_mute(self, muted: bool = True) -> TrackBuilder:
        """Mute or unmute the track."""
        self._t.is_muted = bool(muted)
        return self

    def set_solo(self, soloed: bool = True) -> TrackBuilder:
        """Solo or unsolo the track."""
        self._t.is_soloed = bool(soloed)
        return self

    def set_solo_safe(self, solo_safe: bool = True) -> TrackBuilder:
        """Enable or disable Solo Safe on the track."""
        self._t.is_solo_safe = bool(solo_safe)
        return self

    def set_hidden(self, hidden: bool = True) -> TrackBuilder:
        """Hide or show the track."""
        self._t.is_hidden = bool(hidden)
        return self

    def set_inactive(self, inactive: bool = True) -> TrackBuilder:
        """Mark the track inactive or active."""
        self._t.is_inactive = bool(inactive)
        return self

    def set_color(self, color: ColorSpec) -> TrackBuilder:
        """Assign a track palette color."""
        self._t.color_index = parse_color_index(color)
        return self

    def set_height(self, height: str | int) -> TrackBuilder:
        """Set track height preset name or pixel value."""
        self._t.height = height
        return self

    def set_folder_open(self, is_open: bool = True) -> TrackBuilder:
        """Open or collapse a folder track."""
        self._t.is_folder_open = bool(is_open)
        return self

    def set_timebase(self, timebase: str) -> TrackBuilder:
        """Set track timebase to ``'Samples'`` or ``'Ticks'``."""
        self._t.timebase = normalize_timebase(timebase)
        self._t.timebase_explicit = True
        return self

    def set_folder(self, folder: TrackBuilder | str | None) -> TrackBuilder:
        """Place this track inside *folder* (or top-level when ``None``)."""
        self._t.folder_name = folder.name if isinstance(folder, TrackBuilder) else folder
        return self

    def set_user_delay(self, samples: int) -> TrackBuilder:
        """Set track user delay in samples."""
        if isinstance(samples, bool) or not isinstance(samples, int):
            raise PtxValidationError(f"user_delay samples must be an int, got {samples!r}")
        self._t.user_delay_samples = samples
        return self

    def set_input(self, bus: BusHandle | str | None) -> TrackBuilder:
        """Assign this track's input bus/path."""
        self._t.input_bus = bus.name if isinstance(bus, BusHandle) else bus
        return self

    def set_output(
        self, bus: BusHandle | str | None, *, additional: Sequence[BusHandle | str] | None = None,
    ) -> TrackBuilder:
        """Assign this track's output bus/path (pass ``None`` for No Output) and optional additional outputs."""
        self._t.output_bus = bus.name if isinstance(bus, BusHandle) else bus
        if additional is not None:
            self._t.additional_outputs = [b.name if isinstance(b, BusHandle) else str(b) for b in additional]
        elif bus is None:
            self._t.additional_outputs.clear()
        return self

    def add_clip(
        self,
        source: str | Path | AudioFileWriteSpec,
        *,
        at: TimeSpec = 0,
        length: TimeSpec | None = None,
        source_offset: TimeSpec = 0,
        clip_name: str | None = None,
        clip_gain_db: float | None = None,
        fade_in_ms: float | None = None,
        fade_out_ms: float | None = None,
        muted: bool = False,
        sync_point: TimeSpec = 0,
        color: ColorSpec | None = None,
        allow_missing: bool = False,
    ) -> TrackBuilder:
        """Place an audio clip on this Audio track (fails fast if file path is missing unless ``allow_missing=True``)."""
        if self._t.track_type != "Audio":
            raise PtxValidationError(f"add_clip() requires an Audio track, got {self._t.track_type}")
        af_spec = source if isinstance(source, AudioFileWriteSpec) else _probe_disk_audio_spec(
            Path(source), default_sr=self._builder.sample_rate, default_bd=self._builder.bit_depth,
            default_ch=self._t.channels, allow_missing=allow_missing,
        )
        af_idx = self._builder._register_audio_file(af_spec)
        start_smp = self._builder._to_samples(at)
        src_smp = self._builder._to_samples(source_offset, is_duration=True)
        len_smp = self._builder._to_samples(length, is_duration=True) if length is not None else max(1, af_spec.length_samples - src_smp)
        base_nm = clip_name or Path(af_spec.filename).stem
        self._t.clips.append(
            OfflineClipSpec(
                audio_file_index=af_idx, clip_base_name=base_nm, length_samples=len_smp,
                timeline_start_sample=start_smp, source_start_sample=src_smp,
                sync_point_samples=self._builder._to_samples(sync_point, is_duration=True),
                is_muted=muted, color_index=parse_color_index(color) if color is not None else 0xFFFE,
            )
        )
        if clip_gain_db is not None:
            if isinstance(clip_gain_db, bool) or not isinstance(clip_gain_db, (int, float)) or not math.isfinite(float(clip_gain_db)):
                raise PtxValidationError(f"clip_gain_db must be finite, got {clip_gain_db!r}")
            self._t.clip_gains.append((start_smp, float(clip_gain_db)))
        if fade_in_ms is not None:
            if isinstance(fade_in_ms, bool) or not isinstance(fade_in_ms, (int, float)) or not math.isfinite(float(fade_in_ms)) or fade_in_ms < 0:
                raise PtxValidationError(f"fade_in_ms must be finite and >= 0, got {fade_in_ms!r}")
            if fade_in_ms > 0:
                flen = max(1, int(round(float(fade_in_ms) * self._builder.sample_rate / 1000.0)))
                self._t.fades.append(OfflineFadeRequest(self.name, "in", start_smp, flen))
        if fade_out_ms is not None:
            if isinstance(fade_out_ms, bool) or not isinstance(fade_out_ms, (int, float)) or not math.isfinite(float(fade_out_ms)) or fade_out_ms < 0:
                raise PtxValidationError(f"fade_out_ms must be finite and >= 0, got {fade_out_ms!r}")
            if fade_out_ms > 0:
                flen = max(1, int(round(float(fade_out_ms) * self._builder.sample_rate / 1000.0)))
                self._t.fades.append(OfflineFadeRequest(self.name, "out", max(0, start_smp + len_smp - flen), flen))
        return self

    def add_midi_clip(
        self,
        name: str,
        *,
        at: TimeSpec = 0,
        length: TimeSpec = "4 bars",
        notes: Sequence[PtxMidiNote | tuple[TimeSpec, NoteSpec, TimeSpec, int]] = (),
        cc: Mapping[int, Sequence[tuple[TimeSpec, int]]] | None = None,
        pitch_bend: Sequence[tuple[TimeSpec, int]] = (),
        sysex: Sequence[tuple[TimeSpec, bytes]] = (),
        muted: bool = False,
        loop: PtxClipLoop | None = None,
    ) -> TrackBuilder:
        """Place a MIDI clip onto this MIDI or Instrument track."""
        if self._t.track_type not in ("Midi", "Instrument"):
            raise PtxValidationError(f"add_midi_clip() requires a Midi/Instrument track, got {self._t.track_type}")
        parsed_notes = tuple(
            n if isinstance(n, PtxMidiNote) else PtxMidiNote(
                self._builder._to_ticks(n[0]), parse_note_number(n[1]), self._builder._to_ticks(n[2], is_duration=True), int(n[3]),
            )
            for n in notes
        )
        lanes: list[PtxMidiControlLane] = []
        if pitch_bend:
            lanes.append(PtxMidiControlLane(1, "pitch_bend", 0, [PtxMidiControlEvent(self._builder._to_ticks(t), int(v)) for t, v in pitch_bend]))
        for cc_num, pts in (cc or {}).items():
            lanes.append(PtxMidiControlLane(2, "cc", int(cc_num), [PtxMidiControlEvent(self._builder._to_ticks(t), int(v)) for t, v in pts]))
        sx = tuple(PtxMidiSysEx(self._builder._to_ticks(t), bytes(d)) for t, d in sysex)
        self._t.midi_clips.append(
            PtxMidiClipRequest(
                track_name=self.name, name=name, start_tick=self._builder._to_ticks(at),
                length_ticks=self._builder._to_ticks(length, is_duration=True),
                notes=parsed_notes, control_lanes=tuple(lanes), sysex=sx, is_muted=muted, clip_loop=loop,
            )
        )
        return self

    def add_send(
        self, slot: SlotSpec, bus: BusHandle | str, *, db: float = 0.0, pre_fader: bool = False,
        muted: bool = False, inactive: bool = False, pan_left: int | None = None, pan_right: int | None = None,
    ) -> TrackBuilder:
        """Add a mixer send on Slot A..J."""
        bname = bus.name if isinstance(bus, BusHandle) else str(bus)
        self._t.sends.append(
            PtxSendRequest(
                self.name, slot, bname, level_db=db, is_pre_fader=pre_fader,
                is_muted=muted, is_inactive=inactive, pan_left=pan_left, pan_right=pan_right,
            )
        )
        return self

    def add_insert(
        self,
        slot: SlotSpec,
        plugin: str | StockPluginSpec | AaxPluginVariant,
        *,
        preset: str | Path | TfxPreset | None = None,
        params: Mapping[str, Any] | None = None,
        gain_db: float | None = None,
        sidechain_bus: BusHandle | str | None = None,
        multi_mono: bool = False,
        bypassed: bool = False,
        active: bool = True,
    ) -> TrackBuilder:
        """Add a stock Avid or locally cached AAX plugin insert on Slot A..J."""
        merged = dict(params or {})
        if gain_db is not None and "gain_db" not in merged:
            merged["gain_db"] = gain_db
        sc = sidechain_bus.name if isinstance(sidechain_bus, BusHandle) else sidechain_bus
        self._t.inserts.append(
            PtxInsertRequest(
                self.name, slot, plugin, preset=preset, params=merged or None,
                sidechain_bus=sc, is_bypassed=bypassed, is_active=active, multi_mono=multi_mono,
            )
        )
        return self

    set_send = add_send
    set_insert = add_insert

    def _resolve_auto_pos(self, points: Sequence[tuple[TimeSpec, float]], timebase: str | None) -> tuple[str, list[tuple[int, float]]]:
        tb = normalize_timebase(timebase) if timebase is not None else self._t.timebase
        pts = [(self._builder._to_ticks(t) if tb == "Ticks" else self._builder._to_samples(t), float(v)) for t, v in points]
        return tb, pts

    def automate_volume(self, points: Sequence[tuple[TimeSpec, float]], *, timebase: str | None = None) -> TrackBuilder:
        """Add a multi-point track volume automation lane."""
        tb, pts = self._resolve_auto_pos(points, timebase)
        self._t.automation.append(("volume", pts, tb))
        return self

    def automate_mute(self, points: Sequence[tuple[TimeSpec, bool | int]], *, timebase: str | None = None) -> TrackBuilder:
        """Add a multi-point track mute automation lane."""
        tb = normalize_timebase(timebase) if timebase is not None else self._t.timebase
        pts = [(self._builder._to_ticks(t) if tb == "Ticks" else self._builder._to_samples(t), 1.0 if v else 0.0) for t, v in points]
        self._t.automation.append(("mute", pts, tb))
        return self

    def automate_pan(self, points: Sequence[tuple[TimeSpec, int]], *, right: bool = False, timebase: str | None = None) -> TrackBuilder:
        """Add a multi-point pan automation lane."""
        tb, pts = self._resolve_auto_pos([(t, float(v)) for t, v in points], timebase)
        self._t.automation.append(("pan_right" if right else "pan_left", pts, tb))
        return self

    def automate_send(
        self, slot: SlotSpec, parameter: str, points: Sequence[tuple[TimeSpec, float]], *, timebase: str | None = None,
    ) -> TrackBuilder:
        """Add a multi-point send automation lane on *slot*."""
        tb, pts = self._resolve_auto_pos(points, timebase)
        self._t.send_automation.append((slot, parameter, pts, tb))
        return self

    def automate_plugin(
        self, slot: SlotSpec, param_id: str, points: Sequence[tuple[TimeSpec, float]],
        *, param_name: str | None = None, param_index: int = 0, timebase: str | None = None,
    ) -> TrackBuilder:
        """Add a multi-point plugin parameter automation lane (``0x260B``) on *slot*."""
        tb, pts = self._resolve_auto_pos(points, timebase)
        self._t.plugin_automation.append((slot, param_id, pts, param_name, param_index, tb))
        return self

    def add_playlist(self, playlist_name: str) -> TrackBuilder:
        """Add an empty alternate playlist to this Audio track."""
        self._t.playlists.append(playlist_name)
        return self


@dataclass
class PtxSessionSpec:
    """JSON-serializable declarative Pro Tools session/template specification."""

    sample_rate: int = 48000
    bit_depth: int = 24
    audio_format: str = "WAV"
    is_interleaved: bool = True
    tempo: float = 120.0
    meter: tuple[int, int] = (4, 4)
    fps: FpsSpec = "24"
    start_timecode: str = "01:00:00:00"
    main_out: str = "Out 1-2"
    io_preset: Literal["stereo", "5.1"] = "stereo"
    pull: PullSpec | None = None
    loop_playback: bool = False
    record_mode: str | int = 0
    deselect_all_tracks: bool = True
    tempo_map: list[dict[str, Any]] = field(default_factory=list)
    meter_map: list[dict[str, Any]] = field(default_factory=list)
    buses: list[dict[str, Any]] = field(default_factory=list)
    tracks: list[dict[str, Any]] = field(default_factory=list)
    markers: list[dict[str, Any]] = field(default_factory=list)
    groups: list[dict[str, Any]] = field(default_factory=list)
    key_signatures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this spec to a plain JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this spec to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_json_file(self, path: str | Path, *, indent: int | None = 2) -> Path:
        """Atomically write this spec as UTF-8 JSON to *path*."""
        dst = Path(path)
        atomic_write_bytes(dst, self.to_json(indent=indent).encode("utf-8"))
        return dst

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PtxSessionSpec:
        """Construct and validate a :class:`PtxSessionSpec` from a mapping."""
        if not isinstance(data, Mapping):
            raise PtxValidationError(f"PtxSessionSpec requires a mapping, got {type(data).__name__}")
        try:
            meter_raw = data.get("meter", (4, 4))
            if (
                not isinstance(meter_raw, (list, tuple))
                or len(meter_raw) != 2
                or isinstance(meter_raw[0], bool)
                or isinstance(meter_raw[1], bool)
            ):
                raise PtxValidationError(f"Invalid meter specification: {meter_raw!r}")
            sr_raw = data.get("sample_rate", 48000)
            bd_raw = data.get("bit_depth", 24)
            tempo_raw = data.get("tempo", 120.0)
            if isinstance(sr_raw, bool) or isinstance(bd_raw, bool) or isinstance(tempo_raw, bool):
                raise PtxValidationError("sample_rate, bit_depth, and tempo cannot be bool")
            tempo_f = float(tempo_raw)
            if not math.isfinite(tempo_f) or tempo_f <= 0.0:
                raise PtxValidationError(f"tempo must be finite and > 0, got {tempo_raw!r}")
            io_preset_raw = str(data.get("io_preset", "stereo"))
            if io_preset_raw not in ("stereo", "5.1"):
                raise PtxValidationError(f"Unsupported io_preset: {io_preset_raw!r}")
            io_preset: Literal["stereo", "5.1"] = "5.1" if io_preset_raw == "5.1" else "stereo"
            return cls(
                sample_rate=int(sr_raw),
                bit_depth=int(bd_raw),
                audio_format=str(data.get("audio_format", "WAV")),
                is_interleaved=bool(data.get("is_interleaved", True)),
                tempo=tempo_f,
                meter=(int(meter_raw[0]), int(meter_raw[1])),
                fps=data.get("fps", "24"),
                start_timecode=str(data.get("start_timecode", "01:00:00:00")),
                main_out=str(data.get("main_out", "Out 1-2")),
                io_preset=io_preset,
                pull=data.get("pull"),
                loop_playback=bool(data.get("loop_playback", False)),
                record_mode=data.get("record_mode", 0),
                deselect_all_tracks=bool(data.get("deselect_all_tracks", True)),
                tempo_map=list(data.get("tempo_map", ())),
                meter_map=list(data.get("meter_map", ())),
                buses=list(data.get("buses", ())),
                tracks=list(data.get("tracks", ())),
                markers=list(data.get("markers", ())),
                groups=list(data.get("groups", ())),
                key_signatures=list(data.get("key_signatures", ())),
            )
        except PtxValidationError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise PtxValidationError(f"Invalid PtxSessionSpec payload: {exc}") from exc

    @classmethod
    def from_json(cls, text: str) -> PtxSessionSpec:
        """Parse a :class:`PtxSessionSpec` from a JSON string."""
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PtxValidationError(f"Invalid JSON for PtxSessionSpec: {exc}") from exc
        return cls.from_dict(loaded)

    @classmethod
    def from_json_file(cls, path: str | Path) -> PtxSessionSpec:
        """Read and parse a :class:`PtxSessionSpec` from a UTF-8 JSON file on disk."""
        raw = read_file_bounded(path, max_bytes=64 * 1024 * 1024, label="PtxSessionSpec JSON")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PtxValidationError(f"Invalid UTF-8 in PtxSessionSpec file {path}: {exc}") from exc
        return cls.from_json(text)


class PtxSessionBuilder:
    """Ergonomic zero-donor Pro Tools ``.ptx`` / ``.ptxt`` synthesizer."""

    def __init__(
        self,
        *,
        sample_rate: int = 48000,
        bit_depth: int = 24,
        audio_format: str = "WAV",
        is_interleaved: bool = True,
        tempo: float = 120.0,
        meter: tuple[int, int] = (4, 4),
        fps: FpsSpec = "24",
        start_timecode: str = "01:00:00:00",
        main_out: str = "Out 1-2",
        io_preset: Literal["stereo", "5.1"] = "stereo",
        pull: PullSpec | None = None,
        loop_playback: bool = False,
        record_mode: str | int = 0,
        deselect_all_tracks: bool = True,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> None:
        if isinstance(sample_rate, bool) or isinstance(bit_depth, bool) or isinstance(tempo, bool):
            raise PtxValidationError("sample_rate, bit_depth, and tempo cannot be bool")
        try:
            tempo_val = float(tempo)
        except (TypeError, ValueError) as exc:
            raise PtxValidationError(f"tempo must be numeric, got {tempo!r}") from exc
        if not math.isfinite(tempo_val) or tempo_val <= 0.0:
            raise PtxValidationError(f"tempo must be finite and > 0, got {tempo!r}")
        if (
            not isinstance(meter, (tuple, list))
            or len(meter) != 2
            or isinstance(meter[0], bool)
            or isinstance(meter[1], bool)
            or not isinstance(meter[0], int)
            or not isinstance(meter[1], int)
            or meter[0] <= 0
            or meter[1] <= 0
        ):
            raise PtxValidationError(f"Invalid meter tuple: {meter!r}")
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth
        self.audio_format = audio_format
        self.is_interleaved = is_interleaved
        self.tempo_events: list[PtxTempoEvent] = [PtxTempoEvent(0, float(tempo))]
        self.meter_events: list[PtxMeterEvent] = [PtxMeterEvent(0, meter[0], meter[1], bar=1)]
        self.key_signatures: list[PtxKeySignature] = []
        self.fps_code = parse_fps_code(fps)
        self.start_timecode = start_timecode
        self.main_out = main_out
        self.io_preset: Literal["stereo", "5.1"] = io_preset
        self.pull_code = parse_pull_code(pull) if pull is not None else None
        self.loop_playback = loop_playback
        self.record_mode = parse_record_mode_code(record_mode)
        self.deselect_all_tracks = deselect_all_tracks
        self._catalog = catalog
        self._preset_library = preset_library
        self._buses: list[PtxBusRequest] = []
        self._tracks: list[_PlannedTrack] = []
        self._audio_files: list[AudioFileWriteSpec] = []
        self._markers: list[OfflineMarkerRequest] = []
        self._groups: list[OfflineGroupRequest] = []

    def __repr__(self) -> str:
        fps_lbl = FPS_CODE_MAP[self.fps_code][2]
        return (
            f"PtxSessionBuilder(sr={self.sample_rate}, bd={self.bit_depth}, fps={fps_lbl!r}, "
            f"tracks={len(self._tracks)}, buses={len(self._buses)})"
        )

    def _fps_rate(self) -> float:
        return FPS_CODE_MAP[self.fps_code][0]

    def _start_seconds(self) -> float:
        try:
            return _timecode_to_seconds(self.start_timecode, self._fps_rate(), start_seconds=0.0)
        except PtxValidationError:
            return 0.0

    def _active_timeline(self) -> PtxTimeline | None:
        if len(self.tempo_events) <= 1 and len(self.meter_events) <= 1:
            return None
        info = PtxSessionInfo(
            sample_rate=self.sample_rate, bit_depth=self.bit_depth,
            fps_code=self.fps_code, frame_rate=self._fps_rate(),
            start_timecode=self.start_timecode, start_seconds=self._start_seconds(),
        )
        return PtxTimeline(TimelineOverrideProxy(info, self.tempo_events, self.meter_events))

    def _to_samples(self, spec: TimeSpec, *, is_duration: bool = False) -> int:
        m0 = self.meter_events[0]
        return parse_time_to_samples(
            spec, sample_rate=self.sample_rate, tempo_bpm=self.tempo_events[0].bpm,
            meter=(m0.numerator, m0.denominator), timeline=self._active_timeline(),
            fps=self._fps_rate(), start_seconds=self._start_seconds(), is_duration=is_duration,
        )

    def _to_ticks(self, spec: TimeSpec, *, is_duration: bool = False) -> int:
        m0 = self.meter_events[0]
        return parse_time_to_ticks(
            spec, sample_rate=self.sample_rate, tempo_bpm=self.tempo_events[0].bpm,
            meter=(m0.numerator, m0.denominator), timeline=self._active_timeline(),
            fps=self._fps_rate(), start_seconds=self._start_seconds(), is_duration=is_duration,
        )

    def set_tempo(self, tempo: float | Sequence[PtxTempoEvent | tuple[TimeSpec, float]]) -> PtxSessionBuilder:
        """Set a constant BPM or multi-point tempo map."""
        if isinstance(tempo, bool):
            raise PtxValidationError(f"Tempo BPM must be numeric, got {tempo!r}")
        if isinstance(tempo, (int, float)):
            self.tempo_events = [PtxTempoEvent(0, float(tempo))]
            return self
        return self.set_tempo_map(tempo)

    def set_tempo_map(self, events: Sequence[PtxTempoEvent | tuple[TimeSpec, float]]) -> PtxSessionBuilder:
        """Configure a multi-point session tempo map."""
        parsed = [
            e if isinstance(e, PtxTempoEvent) else PtxTempoEvent(self._to_ticks(e[0]), float(e[1]))
            for e in events
        ]
        if not parsed:
            raise PtxValidationError("set_tempo_map requires at least one tempo event")
        self.tempo_events = sorted(parsed, key=lambda e: e.tick)
        return self

    def set_meter(
        self, numerator: int | Sequence[PtxMeterEvent | tuple[int, int, int]], denominator: int | None = None,
    ) -> PtxSessionBuilder:
        """Set a constant time signature or multi-point meter map."""
        if isinstance(numerator, bool) or isinstance(denominator, bool):
            raise PtxValidationError(f"Meter numerator/denominator cannot be bool: ({numerator!r}, {denominator!r})")
        if isinstance(numerator, int):
            if denominator is None:
                raise PtxValidationError("Provide denominator when calling set_meter(num, den)")
            self.meter_events = [PtxMeterEvent(0, numerator, denominator, bar=1)]
            return self
        return self.set_meter_map(numerator)

    def set_meter_map(self, events: Sequence[PtxMeterEvent | tuple[int, int, int]]) -> PtxSessionBuilder:
        """Configure a multi-point session meter map (list of ``PtxMeterEvent`` or ``(bar, num, den)``)."""
        self.meter_events = build_sequential_meter_events(events)
        return self

    def _register_audio_file(self, spec: AudioFileWriteSpec) -> int:
        key = spec.filename.lower()
        for idx, existing in enumerate(self._audio_files):
            if existing.filename.lower() == key:
                if (
                    existing.sample_rate != spec.sample_rate
                    or existing.channels != spec.channels
                    or existing.bit_depth != spec.bit_depth
                    or existing.length_samples != spec.length_samples
                ):
                    raise PtxValidationError(
                        f"Conflicting audio file metadata for duplicate filename {spec.filename!r}"
                    )
                return idx
        idx = len(self._audio_files)
        self._audio_files.append(spec)
        return idx

    def add_bus(self, name: str, *, format: str = "Stereo", create_subpaths: bool = True) -> BusHandle:
        """Create an internal bus path and return a reusable :class:`BusHandle`."""
        cleaned = name.strip()
        if not cleaned:
            raise PtxValidationError("Bus name cannot be empty")
        if any(b.name.lower() == cleaned.lower() for b in self._buses):
            raise PtxValidationError(f"Duplicate bus name in PtxSessionBuilder: {cleaned!r}")
        self._buses.append(PtxBusRequest(name=cleaned, track_format=format, create_subpaths=create_subpaths))
        return BusHandle(name=cleaned, track_format=format)

    def add_key_signature(self, key: KeySpec, *, bar: int = 1) -> PtxSessionBuilder:
        """Add a key signature event at *bar*."""
        sharps, is_major = parse_key_signature(key)
        self.key_signatures.append(PtxKeySignature(tick=self._to_ticks(f"bar:{bar}"), is_major=is_major, sharps=sharps))
        return self

    def set_key_signature(self, key: KeySpec, *, bar: int = 1) -> PtxSessionBuilder:
        """Replace the key signature ruler with a single key signature event at *bar*."""
        sharps, is_major = parse_key_signature(key)
        self.key_signatures = [PtxKeySignature(tick=self._to_ticks(f"bar:{bar}"), is_major=is_major, sharps=sharps)]
        return self

    def set_key_signatures(self, events: Sequence[PtxKeySignature | tuple[TimeSpec, KeySpec]]) -> PtxSessionBuilder:
        """Replace the key signature ruler with one or more key signature events."""
        parsed: list[PtxKeySignature] = []
        for item in events:
            if isinstance(item, PtxKeySignature):
                parsed.append(item)
            else:
                sharps, is_major = parse_key_signature(item[1])
                parsed.append(PtxKeySignature(tick=self._to_ticks(item[0]), is_major=is_major, sharps=sharps))
        self.key_signatures = sorted(parsed, key=lambda k: k.tick)
        return self

    def add_marker(self, name: str, *, at: TimeSpec, comment: str = "", color: ColorSpec | None = None) -> PtxSessionBuilder:
        """Add a Memory Location / Marker at *at*."""
        cidx = (
            0
            if color is None or (isinstance(color, str) and color.strip().lower() in ("", "none", "default"))
            else parse_color_index(color)
        )
        self._markers.append(
            OfflineMarkerRequest(name=name, start_pos=self._to_samples(at), comments=comment, color_index=cidx)
        )
        return self

    def _add_track(self, spec: _TrackInit) -> TrackBuilder:
        no_ch = spec.track_type in ("BasicFolder", "Vca", "Midi")
        nch = 0 if no_ch else resolve_track_format_codes(None, spec.format)[3]
        out_val: str | None | _UnsetType = spec.output.name if isinstance(spec.output, BusHandle) else spec.output
        planned = _PlannedTrack(
            name=spec.name, track_type=spec.track_type, track_format="None" if no_ch else spec.format, channels=nch,
            folder_name=spec.folder.name if isinstance(spec.folder, TrackBuilder) else spec.folder,
            input_bus=spec.input.name if isinstance(spec.input, BusHandle) else spec.input,
            output_bus=out_val,
            color_index=parse_color_index(spec.color) if spec.color is not None else 0xFFFE,
            volume_db=spec.volume_db, pan_left=spec.pan_left, pan_right=spec.pan_right,
            is_muted=spec.muted, is_soloed=spec.soloed, is_solo_safe=spec.solo_safe, is_hidden=spec.hidden,
            is_inactive=spec.inactive, is_folder_open=spec.folder_open, height=spec.height,
            user_delay_samples=spec.user_delay, timebase=spec.timebase, timebase_explicit=spec.timebase_explicit,
        )
        self._tracks.append(planned)
        return TrackBuilder(self, planned)

    def track(self, name_or_index: str | int) -> TrackBuilder:
        """Retrieve an already-added :class:`TrackBuilder` by name (case-insensitive) or 0-based index."""
        if isinstance(name_or_index, int) and not isinstance(name_or_index, bool):
            if not (0 <= name_or_index < len(self._tracks)):
                raise PtxNotFoundError(f"Track index {name_or_index} out of range (0..{len(self._tracks) - 1})")
            return TrackBuilder(self, self._tracks[name_or_index])
        low = str(name_or_index).lower()
        for tr in self._tracks:
            if tr.name.lower() == low:
                return TrackBuilder(self, tr)
        raise PtxNotFoundError(f"Track {name_or_index!r} not found in PtxSessionBuilder")

    def add_folder(
        self, name: str, *, routing: bool = True, format: str = "Stereo",
        input: BusHandle | str | None = None, output: OutputBusArg = _UNSET_BUS,
        parent: TrackBuilder | str | None = None, folder: TrackBuilder | str | None = None,
        color: ColorSpec | None = None, volume_db: float | None = None,
        pan_left: int | None = None, pan_right: int | None = None,
    ) -> TrackBuilder:
        """Add a Routing Folder (default) or Basic Folder track."""
        if parent is not None and folder is not None:
            raise PtxValidationError("Pass either parent= or folder= to add_folder(), not both")
        if not routing and (
            input is not None
            or not isinstance(output, _UnsetType)
            or volume_db is not None
            or pan_left is not None
            or pan_right is not None
        ):
            raise PtxValidationError(
                f"BasicFolder {name!r} does not support audio routing/volume/pan parameters; pass routing=True"
            )
        return self._add_track(_TrackInit(
            name, "RoutingFolder" if routing else "BasicFolder",
            format=format, folder=parent if parent is not None else folder, input=input, output=output,
            color=color, volume_db=volume_db, pan_left=pan_left, pan_right=pan_right,
        ))

    def add_audio_track(
        self, name: str, *, format: str = "Stereo", folder: TrackBuilder | str | None = None,
        input: BusHandle | str | None = None, output: OutputBusArg = _UNSET_BUS,
        color: ColorSpec | None = None, volume_db: float | None = None,
        pan_left: int | None = None, pan_right: int | None = None,
    ) -> TrackBuilder:
        """Add an Audio track."""
        return self._add_track(_TrackInit(
            name, "Audio", format=format, folder=folder, input=input, output=output,
            color=color, volume_db=volume_db, pan_left=pan_left, pan_right=pan_right,
        ))

    def add_aux_track(
        self, name: str, *, format: str = "Stereo", folder: TrackBuilder | str | None = None,
        input: BusHandle | str | None = None, output: OutputBusArg = _UNSET_BUS,
        color: ColorSpec | None = None, volume_db: float | None = None,
        pan_left: int | None = None, pan_right: int | None = None,
    ) -> TrackBuilder:
        """Add an Aux Input track."""
        return self._add_track(_TrackInit(
            name, "Aux", format=format, folder=folder, input=input, output=output,
            color=color, volume_db=volume_db, pan_left=pan_left, pan_right=pan_right,
        ))

    def add_master_track(
        self, name: str = "Master", *, format: str = "Stereo", output: OutputBusArg = _UNSET_BUS,
        color: ColorSpec | None = None, volume_db: float | None = None,
    ) -> TrackBuilder:
        """Add a Master Fader track."""
        return self._add_track(_TrackInit(name, "Master", format=format, output=output, color=color, volume_db=volume_db))

    def add_vca_track(self, name: str, *, folder: TrackBuilder | str | None = None, color: ColorSpec | None = None, volume_db: float | None = None) -> TrackBuilder:
        """Add a VCA Master track."""
        return self._add_track(_TrackInit(name, "Vca", format="None", folder=folder, color=color, volume_db=volume_db))

    def add_midi_track(self, name: str, *, folder: TrackBuilder | str | None = None, color: ColorSpec | None = None) -> TrackBuilder:
        """Add a MIDI track (Ticks timebase)."""
        return self._add_track(_TrackInit(name, "Midi", format="None", folder=folder, color=color, timebase="Ticks"))

    def add_instrument_track(
        self, name: str, *, format: str = "Stereo", folder: TrackBuilder | str | None = None,
        output: OutputBusArg = _UNSET_BUS, color: ColorSpec | None = None, volume_db: float | None = None,
        pan_left: int | None = None, pan_right: int | None = None,
    ) -> TrackBuilder:
        """Add an Instrument track (Ticks timebase)."""
        return self._add_track(_TrackInit(
            name, "Instrument", format=format, folder=folder, output=output, color=color,
            volume_db=volume_db, pan_left=pan_left, pan_right=pan_right, timebase="Ticks",
        ))

    def add_group(
        self, name: str, tracks: Sequence[TrackBuilder | str], *,
        group_type: str = "Mix/Edit", vca: TrackBuilder | str | None = None, active: bool = True,
        attributes: PtxGroupAttributes | None = None,
    ) -> PtxSessionBuilder:
        """Add an Edit/Mix/Mix-Edit group with optional VCA assignment and group attributes."""
        members = tuple(t.name if isinstance(t, TrackBuilder) else str(t) for t in tracks)
        vca_nm = vca.name if isinstance(vca, TrackBuilder) else vca
        self._groups.append(
            OfflineGroupRequest(
                name=name, action="create", member_tracks=members,
                vca_track=vca_nm, group_type=group_type, is_edit_active=active, is_mix_active=active,
                attributes=attributes,
            )
        )
        return self

    def _spec_plugin_name(self, plugin: Any) -> str:
        if isinstance(plugin, StockPluginSpec):
            return plugin.name
        if isinstance(plugin, AaxPluginVariant):
            return plugin.display_name or plugin.fourcc
        return str(plugin)

    def _spec_preset_value(self, preset: Any) -> str | None:
        if preset is None:
            return None
        if isinstance(preset, TfxPreset):
            return preset.name
        return str(preset)

    def _spec_key_sig_bar(self, tick: int) -> int:
        info = PtxSessionInfo(
            sample_rate=self.sample_rate, bit_depth=self.bit_depth,
            fps_code=self.fps_code, frame_rate=self._fps_rate(),
            start_timecode=self.start_timecode, start_seconds=self._start_seconds(),
        )
        tl = PtxTimeline(TimelineOverrideProxy(info, self.tempo_events, self.meter_events))
        return max(1, tl.ticks_to_bar_beat(tick).bar)

    def _track_to_spec_dict(self, tr: _PlannedTrack) -> dict[str, Any]:
        td: dict[str, Any] = {"name": tr.name, "type": tr.track_type, "format": tr.track_format}
        if tr.folder_name is not None:
            td["folder"] = tr.folder_name
        if tr.input_bus is not None:
            td["input"] = tr.input_bus
        if not isinstance(tr.output_bus, _UnsetType):
            td["output"] = tr.output_bus
        if tr.additional_outputs:
            td["additional_outputs"] = list(tr.additional_outputs)
        if tr.color_index != 0xFFFE:
            td["color"] = tr.color_index
        if tr.volume_db is not None:
            td["volume_db"] = tr.volume_db
        if tr.pan_left is not None:
            td["pan_left"] = tr.pan_left
        if tr.pan_right is not None:
            td["pan_right"] = tr.pan_right
        for flag_k, flag_v in (
            ("muted", tr.is_muted), ("soloed", tr.is_soloed), ("solo_safe", tr.is_solo_safe),
            ("hidden", tr.is_hidden), ("inactive", tr.is_inactive),
        ):
            if flag_v:
                td[flag_k] = True
        if tr.is_folder_open is not None:
            td["folder_open"] = tr.is_folder_open
        if tr.height is not None:
            td["height"] = tr.height
        if tr.timebase_explicit:
            td["timebase"] = tr.timebase
        if tr.user_delay_samples:
            td["user_delay"] = tr.user_delay_samples
        if tr.playlists:
            td["playlists"] = list(tr.playlists)
        if tr.sends:
            td["sends"] = [
                {
                    "slot": s.slot, "bus": s.bus_name, "db": s.level_db, "pre_fader": s.is_pre_fader,
                    **({"muted": True} if s.is_muted else {}),
                    **({"inactive": True} if s.is_inactive else {}),
                    **({"pan_left": s.pan_left} if s.pan_left is not None else {}),
                    **({"pan_right": s.pan_right} if s.pan_right is not None else {}),
                }
                for s in tr.sends
            ]
        if tr.inserts:
            td["inserts"] = [
                {
                    "slot": i.slot, "plugin": self._spec_plugin_name(i.plugin),
                    **({"params": i.params} if i.params is not None else {}),
                    **({"preset": pv} if (pv := self._spec_preset_value(i.preset)) is not None else {}),
                    **({"sidechain_bus": i.sidechain_bus} if i.sidechain_bus is not None else {}),
                    **({"bypassed": True} if i.is_bypassed else {}),
                    **({"active": False} if not i.is_active else {}),
                    **({"multi_mono": True} if i.multi_mono else {}),
                }
                for i in tr.inserts
            ]
        return td

    def to_spec(self) -> PtxSessionSpec:
        """Export this builder's declarative session template layout as a :class:`PtxSessionSpec`.

        Covers session metadata, transport/pull settings, tempo/meter/key-signature rulers,
        buses, tracks (routing, mixer state, playlists, sends, inserts), markers, and groups.
        Audio clips, MIDI clips, and automation curves are outside the JSON template schema.
        """
        m0 = self.meter_events[0]
        tempo_map = [{"tick": e.tick, "bpm": e.bpm} for e in self.tempo_events] if len(self.tempo_events) > 1 else []
        meter_map = (
            [{"tick": e.tick, "bar": e.bar, "numerator": e.numerator, "denominator": e.denominator} for e in self.meter_events]
            if len(self.meter_events) > 1
            else []
        )
        return PtxSessionSpec(
            sample_rate=self.sample_rate, bit_depth=self.bit_depth, audio_format=self.audio_format,
            is_interleaved=self.is_interleaved, tempo=self.tempo_events[0].bpm, meter=(m0.numerator, m0.denominator),
            fps=FPS_CODE_MAP[self.fps_code][2], start_timecode=self.start_timecode, main_out=self.main_out,
            io_preset=self.io_preset, pull=self.pull_code, loop_playback=self.loop_playback,
            record_mode=self.record_mode, deselect_all_tracks=self.deselect_all_tracks,
            tempo_map=tempo_map, meter_map=meter_map,
            buses=[{"name": b.name, "format": b.track_format, "create_subpaths": b.create_subpaths} for b in self._buses],
            tracks=[self._track_to_spec_dict(tr) for tr in self._tracks],
            markers=[{"name": mk.name, "at": mk.start_pos, "comment": mk.comments, "color": mk.color_index} for mk in self._markers],
            groups=[
                {
                    "name": g.name, "tracks": list(g.member_tracks), "type": g.group_type, "vca": g.vca_track,
                    **({"active": False} if not (g.is_edit_active and g.is_mix_active) else {}),
                    **({"attributes": asdict(g.attributes)} if g.attributes is not None else {}),
                }
                for g in self._groups
            ],
            key_signatures=[{"key": format_key_signature(k.sharps, k.is_major), "bar": self._spec_key_sig_bar(k.tick)} for k in self.key_signatures],
        )

    @staticmethod
    def _hydrate_track_from_spec(b: PtxSessionBuilder, tr: Mapping[str, Any]) -> None:
        ttype = str(tr.get("type", "Audio"))
        default_tb: Literal["Samples", "Ticks"] = "Ticks" if ttype in ("Midi", "Instrument") else "Samples"
        tb_explicit = "timebase" in tr and tr["timebase"] is not None
        tb_val = normalize_timebase(str(tr["timebase"])) if tb_explicit else default_tb
        out_arg: OutputBusArg = tr["output"] if "output" in tr else _UNSET_BUS
        tb = b._add_track(_TrackInit(
            tr["name"], ttype, format=tr.get("format", "Stereo"),
            folder=tr.get("folder"), input=tr.get("input"), output=out_arg,
            color=tr.get("color"), volume_db=tr.get("volume_db"),
            pan_left=tr.get("pan_left"), pan_right=tr.get("pan_right"),
            muted=bool(tr.get("muted", False)), soloed=bool(tr.get("soloed", False)),
            solo_safe=bool(tr.get("solo_safe", False)), hidden=bool(tr.get("hidden", False)),
            inactive=bool(tr.get("inactive", False)), folder_open=tr.get("folder_open"),
            height=tr.get("height"), user_delay=int(tr.get("user_delay", 0)),
            timebase=tb_val, timebase_explicit=tb_explicit,
        ))
        if tr.get("additional_outputs"):
            tb._t.additional_outputs = [str(x) for x in tr["additional_outputs"]]
        for pl in tr.get("playlists", ()):
            tb.add_playlist(str(pl))
        for s in tr.get("sends", ()):
            tb.add_send(
                s["slot"], s["bus"], db=float(s.get("db", 0.0)), pre_fader=bool(s.get("pre_fader", False)),
                muted=bool(s.get("muted", False)), inactive=bool(s.get("inactive", False)),
                pan_left=s.get("pan_left"), pan_right=s.get("pan_right"),
            )
        for ins in tr.get("inserts", ()):
            tb.add_insert(
                ins["slot"], ins["plugin"], preset=ins.get("preset"), params=ins.get("params"),
                sidechain_bus=ins.get("sidechain_bus"), multi_mono=bool(ins.get("multi_mono", False)),
                bypassed=bool(ins.get("bypassed", False)), active=bool(ins.get("active", True)),
            )

    @classmethod
    def from_spec(
        cls,
        spec: PtxSessionSpec,
        *,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> PtxSessionBuilder:
        """Construct a :class:`PtxSessionBuilder` from a declarative :class:`PtxSessionSpec`."""
        try:
            b = cls(
                sample_rate=spec.sample_rate, bit_depth=spec.bit_depth, audio_format=spec.audio_format,
                is_interleaved=spec.is_interleaved, tempo=spec.tempo, meter=spec.meter,
                fps=spec.fps, start_timecode=spec.start_timecode, main_out=spec.main_out,
                io_preset=spec.io_preset, pull=spec.pull, loop_playback=spec.loop_playback,
                record_mode=spec.record_mode, deselect_all_tracks=spec.deselect_all_tracks,
                catalog=catalog, preset_library=preset_library,
            )
            if spec.tempo_map:
                b.set_tempo_map([PtxTempoEvent(int(e["tick"]), float(e["bpm"])) for e in spec.tempo_map])
            if spec.meter_map:
                b.set_meter_map([
                    PtxMeterEvent(int(e["tick"]), int(e["numerator"]), int(e["denominator"]), bar=int(e.get("bar", 1)))
                    for e in spec.meter_map
                ])
            for bus in spec.buses:
                b.add_bus(bus["name"], format=bus.get("format", "Stereo"), create_subpaths=bus.get("create_subpaths", True))
            for ks in spec.key_signatures:
                b.add_key_signature(ks["key"], bar=int(ks.get("bar", 1)))
            for mk in spec.markers:
                b.add_marker(mk["name"], at=mk.get("at", 0), comment=mk.get("comment", ""), color=mk.get("color"))
            for tr in spec.tracks:
                cls._hydrate_track_from_spec(b, tr)
            for grp in spec.groups:
                raw_attrs = grp.get("attributes")
                attrs_obj: PtxGroupAttributes | None = None
                if isinstance(raw_attrs, Mapping):
                    attrs_dict = dict(raw_attrs)
                    if "extra_mix_flags" in attrs_dict and isinstance(attrs_dict["extra_mix_flags"], Mapping):
                        attrs_dict["extra_mix_flags"] = {int(k): int(v) for k, v in attrs_dict["extra_mix_flags"].items()}
                    attrs_obj = PtxGroupAttributes(**attrs_dict)
                elif raw_attrs is not None:
                    raise PtxValidationError(f"Group attributes must be a mapping, got {type(raw_attrs).__name__}")
                b.add_group(
                    grp["name"], grp.get("tracks", ()), group_type=grp.get("type", "Mix/Edit"),
                    vca=grp.get("vca"), active=bool(grp.get("active", True)), attributes=attrs_obj,
                )
            return b
        except PtxValidationError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise PtxValidationError(f"Invalid PtxSessionSpec field: {exc}") from exc

    def _resolve_output_bus(self, tr: _PlannedTrack, *, has_audio_out: bool) -> str | None:
        if not has_audio_out:
            return None
        if isinstance(tr.output_bus, _UnsetType):
            return self.main_out
        return tr.output_bus

    def _build_write_request(self) -> OfflinePtxWriteRequest:
        audio_reqs: list[OfflineAudioTrackRequest] = []
        extra_reqs: list[OfflineNonAudioTrackRequest] = []
        volumes: dict[str, float] = {}
        states: dict[str, PtxTrackStatePatch] = {}
        fades: list[OfflineFadeRequest] = []
        for tr in self._tracks:
            if tr.track_type == "Audio":
                audio_reqs.append(
                    OfflineAudioTrackRequest(
                        track_name=tr.name, track_format=tr.track_format, parent_folder_name=tr.folder_name,
                        output_bus_name=self._resolve_output_bus(tr, has_audio_out=True), color_index=tr.color_index,
                        clips=tuple(tr.clips),
                    )
                )
            else:
                has_out = tr.track_type in ("Aux", "RoutingFolder", "Master", "Instrument")
                extra_reqs.append(
                    OfflineNonAudioTrackRequest(
                        track_name=tr.name, track_type=tr.track_type,
                        track_format=None if tr.channels == 0 else tr.track_format,
                        parent_folder_name=tr.folder_name,
                        output_bus_name=self._resolve_output_bus(tr, has_audio_out=has_out),
                        color_index=tr.color_index,
                        is_folder_open=True if tr.is_folder_open is None else tr.is_folder_open,
                    )
                )
            if tr.volume_db is not None:
                volumes[tr.name] = tr.volume_db
            tb_patch = tr.timebase if tr.timebase_explicit else None
            if any((tr.is_muted, tr.is_soloed, tr.is_solo_safe, tr.is_hidden, tr.is_inactive, tr.is_folder_open is not None, tr.height is not None, tb_patch is not None)):
                states[tr.name] = PtxTrackStatePatch(
                    is_muted=tr.is_muted or None, is_soloed=tr.is_soloed or None,
                    is_solo_safe=tr.is_solo_safe or None, is_hidden=tr.is_hidden or None,
                    is_inactive=tr.is_inactive or None, is_folder_open=tr.is_folder_open,
                    height=tr.height, timebase=tb_patch,
                )
            fades.extend(tr.fades)
        return OfflinePtxWriteRequest(
            sample_rate=self.sample_rate, bit_depth=self.bit_depth, audio_format=self.audio_format,
            is_interleaved=self.is_interleaved, audio_files=tuple(self._audio_files),
            tracks=tuple(audio_reqs), extra_tracks=tuple(extra_reqs),
            track_volumes_db=volumes, track_states=states,
            fades=tuple(fades), markers=tuple(self._markers), group_requests=tuple(self._groups),
            deselect_all_tracks=self.deselect_all_tracks,
            track_order=tuple(tr.name for tr in self._tracks),
        )

    def _apply_builder_post_patches_on_buffer(self, ptx_buf: PtxBuffer) -> PtxBuffer:
        pb = PtxPatchBuilder.from_buffer(ptx_buf)
        if len(self.tempo_events) > 1:
            pb.set_tempo_map(self.tempo_events)
        if len(self.meter_events) > 1:
            pb.set_meter_map(self.meter_events)
        for tr in self._tracks:
            if tr.input_bus is not None:
                pb.set_track_io(tr.name, input_bus=tr.input_bus)
            if tr.additional_outputs:
                pb.set_track_io(tr.name, additional_outputs=tr.additional_outputs)
            if tr.user_delay_samples != 0:
                pb.set_track_user_delay({tr.name: tr.user_delay_samples})
            if tr.pan_left is not None:
                pb.set_track_automation(tr.name, "pan_left", [(0, float(tr.pan_left))], timebase=tr.timebase)
            if tr.pan_right is not None:
                pb.set_track_automation(tr.name, "pan_right", [(0, float(tr.pan_right))], timebase=tr.timebase)
            for start_smp, gain_db in tr.clip_gains:
                pb.set_clip_gain_at(tr.name, start_smp, gain_db)
            for s in tr.sends:
                pb.set_send(tr.name, s.slot, s)
            for ins in tr.inserts:
                pb.add_insert(ins, catalog=self._catalog, preset_library=self._preset_library)
            for mc in tr.midi_clips:
                pb.add_midi_clip(mc)
            for param, pts, tb in tr.automation:
                pb.set_track_automation(tr.name, param, pts, timebase=tb)
            for slot, param, pts, tb in tr.send_automation:
                pb.set_send_automation(tr.name, slot, param, pts, timebase=tb)
            for slot, pid, pts, pname, pidx, tb in tr.plugin_automation:
                pb.set_plugin_automation(tr.name, slot, pid, pts, param_name=pname, param_index=pidx, timebase=tb)
            for pl_nm in tr.playlists:
                pb.add_playlist(tr.name, pl_nm)
        if not pb.has_pending_changes:
            return ptx_buf
        out_buf, _summary = pb.build_buffer(validate=True)
        return out_buf

    def to_bytes(self) -> bytes:
        """Synthesize and return the complete validated encrypted ``.ptx`` bytes in a single buffer pass."""
        plain, delta, k0 = create_blank_ptx_decrypted(
            sample_rate=self.sample_rate, bit_depth=self.bit_depth, audio_format=self.audio_format,
            is_interleaved=self.is_interleaved, fps_code=self.fps_code, start_timecode=self.start_timecode,
            tempo_bpm=self.tempo_events[0].bpm, meter=(self.meter_events[0].numerator, self.meter_events[0].denominator),
            key_signatures=self.key_signatures, pull_code=self.pull_code, main_out_name=self.main_out,
            buses=self._buses, io_preset=self.io_preset, loop_playback=self.loop_playback, record_mode=self.record_mode,
        )
        mid_buf, _res = build_offline_ptx_buffer(PtxBuffer(plain, delta, k0), self._build_write_request())
        final_buf = self._apply_builder_post_patches_on_buffer(mid_buf)
        return final_buf.to_encrypted()

    def save(self, output_path: str | Path) -> Path:
        """Synthesize and atomically write a ``.ptx`` session or ``.ptxt`` template to *output_path*."""
        dst = Path(output_path)
        atomic_write_bytes(dst, self.to_bytes())
        return dst
