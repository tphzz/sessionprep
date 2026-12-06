"""Ergonomic fluent editor for transactional surgical edits on existing Pro Tools ``.ptx`` / ``.ptxt`` files.

Usage::

    with PtxSession.open("Template.ptxt").edit() as ed:
        ed.set_tempo(128.0).add_bus("Drums Bus", format="Stereo")
        kick = ed.track("Kick")
        kick.set_volume(-3.0).set_output("Drums Bus").set_send("A", "Verb", db=-12.0)
        kick.set_insert("A", "EQ3 7-Band", params={"d_frq2": 80.0, "d_gai2": 2.5})
        ed.save("Mix_Prepped.ptx")
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace as dc_replace
import math
from pathlib import Path
from typing import Any, ClassVar, Self
import warnings

from ._document import UNSET as _UNSET, PtxBuffer
from .aax_catalog import AaxPluginCatalog, AaxPluginVariant
from .codec import atomic_write_bytes, read_file_bounded
from .models import (
    FPS_CODE_MAP,
    RC_BASE_MAP,
    PtxBusRequest,
    PtxClipAttributesPatch,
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
    PtxPatchResult,
    PtxSendPatch,
    PtxSessionSettings,
    PtxTempoEvent,
    PtxTrackStatePatch,
    PtxValidationError,
    TrackRef,
)
from .parser import PtxSession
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
    normalize_timebase,
    parse_color_index,
    parse_fps_code,
    parse_key_signature,
    parse_note_number,
    parse_pull_code,
    parse_time_to_samples,
    parse_time_to_ticks,
)


@dataclass(frozen=True)
class BusHandle:
    """Lightweight handle returned by ``add_bus()`` that works anywhere a bus name string is accepted."""

    name: str
    track_format: str = "Stereo"

    def __str__(self) -> str:
        return self.name


def _bus_name(ref: BusHandle | str | None) -> str | None:
    if ref is None:
        return None
    return ref.name if isinstance(ref, BusHandle) else str(ref)


class ClipEditor:
    """Fluent handle for editing one audio clip placement on a track."""

    def __init__(self, track_editor: TrackEditor, start_sample: int) -> None:
        self._track = track_editor
        self._start = start_sample

    def __repr__(self) -> str:
        return f"ClipEditor(track={self._track.name!r}, start_sample={self._start})"

    def _ed(self) -> PtxSessionEditor:
        return self._track._ed

    def set_gain(self, gain_db: float) -> ClipEditor:
        """Set static Clip Gain (dB) on this clip placement."""
        self._ed()._builder.set_clip_gain_at(self._track.name, self._start, gain_db)
        return self

    def automate_gain(
        self, points: Sequence[tuple[TimeSpec, float]], *, timebase: str = "Samples",
    ) -> ClipEditor:
        """Write a multi-point Clip Gain curve (relative to clip start) onto this clip."""
        tb = normalize_timebase(timebase)
        resolved = [(self._ed()._to_pos(t, tb, is_duration=True), float(v)) for t, v in points]
        self._ed()._builder.set_clip_gain_curve_at(self._track.name, self._start, resolved, timebase=tb)
        return self

    def set_mute(self, muted: bool = True) -> ClipEditor:
        """Mute or unmute this clip placement."""
        self._ed()._builder.set_clip_attributes(
            self._track.name, self._start, PtxClipAttributesPatch(is_muted=muted),
        )
        return self

    def set_time_locked(self, locked: bool = True) -> ClipEditor:
        """Lock or unlock timeline position on this clip placement."""
        self._ed()._builder.set_clip_attributes(
            self._track.name, self._start, PtxClipAttributesPatch(is_time_locked=locked),
        )
        return self

    def set_edit_locked(self, locked: bool = True) -> ClipEditor:
        """Lock or unlock edit boundaries on this clip placement."""
        self._ed()._builder.set_clip_attributes(
            self._track.name, self._start, PtxClipAttributesPatch(is_edit_locked=locked),
        )
        return self

    def set_color(self, color: ColorSpec) -> ClipEditor:
        """Assign a palette color to this clip placement."""
        self._ed()._builder.set_clip_attributes(
            self._track.name, self._start, PtxClipAttributesPatch(color_index=parse_color_index(color)),
        )
        return self

    def set_loop(self, loop: PtxClipLoop | None = None, *, count: int | None = None) -> ClipEditor:
        """Attach or clear (``None``) a ``0x242B`` clip loop on this clip placement."""
        resolved = loop if loop is not None else (PtxClipLoop(count=count) if count is not None else None)
        self._ed()._builder.set_clip_loop(self._track.name, self._start, resolved)
        return self

    def set_sync_point(self, offset: TimeSpec) -> ClipEditor:
        """Set (or clear with ``0``) the sync point offset relative to clip start."""
        smp = self._ed()._to_samples(offset, is_duration=True)
        self._ed()._builder.set_clip_sync_point_at(self._track.name, self._start, smp)
        return self

    def _resolve_fade_len(
        self, length: TimeSpec | None, *, ms: float | None, samples: int | None, seconds: float | None,
    ) -> int:
        provided = sum(v is not None for v in (length, ms, samples, seconds))
        if provided == 0:
            raise PtxValidationError("Provide fade length via positional TimeSpec or ms=/samples=/seconds=")
        if provided > 1:
            raise PtxValidationError("Specify only one of length, ms=, samples=, or seconds= for fade duration")
        if length is not None:
            smp = self._ed()._to_samples(length, is_duration=True)
        elif ms is not None:
            if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(float(ms)) or ms <= 0:
                raise PtxValidationError(f"Fade ms must be finite and > 0, got {ms!r}")
            smp = int(round(float(ms) * self._ed()._sr() / 1000.0))
        elif samples is not None:
            if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
                raise PtxValidationError(f"Fade samples must be a positive int, got {samples!r}")
            smp = samples
        else:
            assert seconds is not None
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or seconds <= 0:
                raise PtxValidationError(f"Fade seconds must be finite and > 0, got {seconds!r}")
            smp = int(round(float(seconds) * self._ed()._sr()))
        if smp <= 0:
            raise PtxValidationError(f"Fade duration must resolve to >= 1 sample, got {smp}")
        return smp

    def set_fade_in(
        self,
        length: TimeSpec | None = None,
        *,
        ms: float | None = None,
        samples: int | None = None,
        seconds: float | None = None,
        shape: str = "standard",
    ) -> ClipEditor:
        """Add a fade-in at the start of this clip."""
        smp = self._resolve_fade_len(length, ms=ms, samples=samples, seconds=seconds)
        self._ed()._builder.add_fade(self._track.name, "in", self._start, smp, shape=shape)
        return self

    def set_fade_out(
        self,
        length: TimeSpec | None = None,
        *,
        ms: float | None = None,
        samples: int | None = None,
        seconds: float | None = None,
        shape: str = "standard",
    ) -> ClipEditor:
        """Add a fade-out aligned to the end of this clip."""
        smp = self._resolve_fade_len(length, ms=ms, samples=samples, seconds=seconds)
        self._ed()._builder.add_clip_fade_out(self._track.name, self._start, smp, shape=shape)
        return self

    def split(self, at: TimeSpec) -> tuple[ClipEditor, ClipEditor]:
        """Split this clip at *at*, returning ``(left_clip, right_clip)`` handles."""
        at_smp = self._ed()._to_samples(at)
        self._ed()._builder.split_clip(self._track.name, self._start, at_smp)
        return self, ClipEditor(self._track, at_smp)

    def move_to(self, at: TimeSpec) -> ClipEditor:
        """Move this clip placement (and attached fades) to *at*."""
        target = self._ed()._to_samples(at)
        self._ed()._builder.move_clip(self._track.name, self._start, target)
        self._start = target
        return self

    def trim(self, *, start: TimeSpec, end: TimeSpec) -> ClipEditor:
        """Trim this clip placement to ``[start, end)``."""
        s_smp = self._ed()._to_samples(start)
        e_smp = self._ed()._to_samples(end)
        self._ed()._builder.trim_clip(self._track.name, self._start, s_smp, e_smp)
        self._start = s_smp
        return self

    def duplicate_to(self, at: TimeSpec) -> ClipEditor:
        """Duplicate this clip placement onto *at* and return a new :class:`ClipEditor` for the duplicate."""
        target = self._ed()._to_samples(at)
        self._ed()._builder.place_clip(self._track.name, self._start, target)
        return ClipEditor(self._track, target)

    def delete(self) -> TrackEditor:
        """Remove this clip placement from the track timeline."""
        self._ed()._builder.delete_clip(self._track.name, self._start)
        return self._track


class TrackEditor:
    """Fluent handle for editing a single track's mixer state, routing, sends, inserts, automation, and clips."""

    def __init__(self, editor: PtxSessionEditor, name: str) -> None:
        self._ed = editor
        self.name = name

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"TrackEditor(name={self.name!r})"

    def _effective_timebase(self, explicit: str | None) -> str:
        if explicit is not None:
            return normalize_timebase(explicit)
        return self._ed._track_timebases.get(self.name.lower(), "Samples")

    def set_volume(self, db: float) -> TrackEditor:
        """Set static main-fader volume in dB (``-144.0..+12.0``)."""
        self._ed._builder.set_track_volumes({self.name: db})
        return self

    def set_pan(
        self, left: int, right: int | None = None, *, overwrite_automation: bool = False,
    ) -> TrackEditor:
        """Set static pan (``-100..+100``), guarding against overwriting multi-point pan automation."""
        self._ed._builder.set_track_pan(self.name, left, right, overwrite_automation=overwrite_automation)
        return self

    def set_mute(self, muted: bool = True) -> TrackEditor:
        """Mute or unmute the track."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(is_muted=muted)})
        return self

    def set_solo(self, soloed: bool = True) -> TrackEditor:
        """Solo or unsolo the track."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(is_soloed=soloed)})
        return self

    def set_solo_safe(self, solo_safe: bool = True) -> TrackEditor:
        """Enable or disable Solo Safe on the track."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(is_solo_safe=solo_safe)})
        return self

    def set_hidden(self, hidden: bool = True) -> TrackEditor:
        """Hide or show the track."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(is_hidden=hidden)})
        return self

    def set_inactive(self, inactive: bool = True) -> TrackEditor:
        """Make the track inactive or active."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(is_inactive=inactive)})
        return self

    def set_folder_open(self, is_open: bool = True) -> TrackEditor:
        """Open or collapse a folder track."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(is_folder_open=is_open)})
        return self

    def set_color(self, color: ColorSpec) -> TrackEditor:
        """Assign a track color (palette index, hex RGB, or color name)."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(color_index=parse_color_index(color))})
        return self

    def set_height(self, height: str | int) -> TrackEditor:
        """Set track height preset name (e.g. ``'Medium'``) or pixel value."""
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(height=height)})
        return self

    def set_timebase(self, timebase: str) -> TrackEditor:
        """Set track timebase to ``'Samples'`` or ``'Ticks'``."""
        tb = normalize_timebase(timebase)
        self._ed._track_timebases[self.name.lower()] = tb
        self._ed._builder.set_track_states({self.name: PtxTrackStatePatch(timebase=tb)})
        return self

    def rename(self, new_name: str) -> TrackEditor:
        """Rename this track and update this handle."""
        if not isinstance(new_name, str) or not new_name.strip():
            raise PtxValidationError(f"New track name must be a non-empty string, got {new_name!r}")
        old_name = self.name
        old_key = old_name.lower()
        new_key = new_name.lower()
        if new_key != old_key and any(nm.lower() == new_key for nm in self._ed._track_names):
            raise PtxValidationError(f"Track name {new_name!r} already exists in session")
        tb = self._ed._track_timebases.pop(old_key, "Samples")
        parent = self._ed._track_folders.pop(old_key, None)
        self._ed._builder.rename_tracks({old_name: new_name})
        self.name = new_name
        self._ed._track_timebases[new_key] = tb
        self._ed._track_folders[new_key] = parent
        for k, v in list(self._ed._track_folders.items()):
            if v is not None and v.lower() == old_key:
                self._ed._track_folders[k] = new_name
        for idx, nm in enumerate(self._ed._track_names):
            if nm.lower() == old_key:
                self._ed._track_names[idx] = new_name
                break
        return self

    def set_input(self, bus: BusHandle | str | None) -> TrackEditor:
        """Assign or clear (``None``) this track's input bus/path."""
        self._ed._builder.set_track_io(self.name, input_bus=_bus_name(bus))
        return self

    def clear_input(self) -> TrackEditor:
        """Clear this track's assigned input path to ``No Input``."""
        self._ed._builder.clear_track_inputs([self.name])
        return self

    def set_output(
        self,
        bus: BusHandle | str | None,
        *,
        additional: Sequence[BusHandle | str] | None = None,
    ) -> TrackEditor:
        """Assign main output (pass ``None`` for No Output) and optional additional multi-out buses."""
        out_name = _bus_name(bus)
        kw: dict[str, Any] = {"output_bus": out_name}
        if additional is not None:
            kw["additional_outputs"] = [bn for b in additional if (bn := _bus_name(b))]
        elif out_name is None:
            kw["additional_outputs"] = None
        self._ed._builder.set_track_io(self.name, **kw)
        return self

    def set_user_delay(self, samples: int) -> TrackEditor:
        """Set track user delay / time-adjuster offset in samples."""
        self._ed._builder.set_track_user_delay({self.name: samples})
        return self

    def set_folder(self, folder: TrackEditor | str | None) -> TrackEditor:
        """Move this track into *folder* (or top-level when ``None``)."""
        fname = folder.name if isinstance(folder, TrackEditor) else folder
        self._ed._builder.set_track_folder(self.name, fname)
        self._ed._track_folders[self.name.lower()] = fname
        return self

    def set_send(
        self,
        slot: SlotSpec,
        bus: BusHandle | str | None = None,
        *,
        db: float | None = None,
        pre_fader: bool | None = None,
        muted: bool | None = None,
        inactive: bool | None = None,
        pan_left: int | None = None,
        pan_right: int | None = None,
        overwrite_automation: bool = False,
    ) -> TrackEditor:
        """Create or surgically patch a mixer send on Slot A..J, preserving any unspecified fields."""
        patch = PtxSendPatch(
            bus_name=_bus_name(bus), level_db=db, is_pre_fader=pre_fader,
            is_muted=muted, is_inactive=inactive, pan_left=pan_left, pan_right=pan_right,
        )
        self._ed._builder.set_send(self.name, slot, patch, overwrite_automation=overwrite_automation)
        return self

    def add_send(
        self,
        slot: SlotSpec,
        bus: BusHandle | str | None = None,
        *,
        db: float | None = None,
        pre_fader: bool | None = None,
        muted: bool | None = None,
        inactive: bool | None = None,
        pan_left: int | None = None,
        pan_right: int | None = None,
        overwrite_automation: bool = False,
    ) -> TrackEditor:
        """Ergonomic alias for :meth:`set_send` (matching :class:`TrackBuilder`)."""
        return self.set_send(
            slot, bus, db=db, pre_fader=pre_fader, muted=muted, inactive=inactive,
            pan_left=pan_left, pan_right=pan_right, overwrite_automation=overwrite_automation,
        )

    def clear_send(self, slot: SlotSpec) -> TrackEditor:
        """Remove the send assigned to *slot*."""
        self._ed._builder.clear_send(self.name, slot)
        return self

    def set_insert(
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
    ) -> TrackEditor:
        """Insert a stock Avid or locally cached AAX plugin on Slot A..J."""
        merged = dict(params or {})
        if gain_db is not None and "gain_db" not in merged:
            merged["gain_db"] = gain_db
        req = PtxInsertRequest(
            track_name=self.name, slot=slot, plugin=plugin, preset=preset,
            params=merged or None, sidechain_bus=_bus_name(sidechain_bus),
            is_bypassed=bypassed, is_active=active, multi_mono=multi_mono,
        )
        self._ed._builder.add_insert(
            req, catalog=self._ed._catalog, preset_library=self._ed._preset_library,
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
    ) -> TrackEditor:
        """Ergonomic alias for :meth:`set_insert` (matching :class:`TrackBuilder`)."""
        return self.set_insert(
            slot, plugin, preset=preset, params=params, gain_db=gain_db,
            sidechain_bus=sidechain_bus, multi_mono=multi_mono, bypassed=bypassed, active=active,
        )

    def set_insert_param(self, slot: SlotSpec, param_name: str, value: Any) -> TrackEditor:
        """Update one parameter on an existing ``elck`` (Complete Controls State) insert."""
        self._ed._builder.set_insert_params(self.name, slot, {param_name: value})
        return self

    def set_insert_state(self, slot: SlotSpec, *, bypassed: bool | None = None, active: bool | None = None) -> TrackEditor:
        """Toggle bypass and/or active state on an existing insert."""
        self._ed._builder.set_insert_state(self.name, slot, is_bypassed=bypassed, is_active=active)
        return self

    def remove_insert(self, slot: SlotSpec) -> TrackEditor:
        """Remove the insert in *slot*."""
        self._ed._builder.remove_insert(self.name, slot)
        return self

    def automate_volume(self, points: Sequence[tuple[TimeSpec, float]], *, timebase: str | None = None) -> TrackEditor:
        """Write a multi-point track volume automation curve."""
        tb = self._effective_timebase(timebase)
        resolved = [(self._ed._to_pos(t, tb), float(v)) for t, v in points]
        self._ed._builder.set_track_automation(self.name, "volume", resolved, timebase=tb)
        return self

    def automate_mute(self, points: Sequence[tuple[TimeSpec, bool | int]], *, timebase: str | None = None) -> TrackEditor:
        """Write a multi-point track mute automation curve."""
        tb = self._effective_timebase(timebase)
        resolved = [(self._ed._to_pos(t, tb), 1.0 if v else 0.0) for t, v in points]
        self._ed._builder.set_track_automation(self.name, "mute", resolved, timebase=tb)
        return self

    def automate_pan(self, points: Sequence[tuple[TimeSpec, int]], *, right: bool = False, timebase: str | None = None) -> TrackEditor:
        """Write a multi-point pan automation curve (left or right channel)."""
        tb = self._effective_timebase(timebase)
        resolved = [(self._ed._to_pos(t, tb), float(v)) for t, v in points]
        self._ed._builder.set_track_automation(self.name, "pan_right" if right else "pan_left", resolved, timebase=tb)
        return self

    def automate_send(self, slot: SlotSpec, parameter: str, points: Sequence[tuple[TimeSpec, float]], *, timebase: str | None = None) -> TrackEditor:
        """Write a multi-point send automation curve on *slot*."""
        tb = self._effective_timebase(timebase)
        resolved = [(self._ed._to_pos(t, tb), float(v)) for t, v in points]
        self._ed._builder.set_send_automation(self.name, slot, parameter, resolved, timebase=tb)
        return self

    def automate_plugin(
        self, slot: SlotSpec, param_id: str, points: Sequence[tuple[TimeSpec, float]],
        *, param_name: str | None = None, param_index: int = 0, timebase: str | None = None,
    ) -> TrackEditor:
        """Write a multi-point plugin parameter automation lane (``0x260B``) on *slot*."""
        tb = self._effective_timebase(timebase)
        resolved = [(self._ed._to_pos(t, tb), float(v)) for t, v in points]
        self._ed._builder.set_plugin_automation(
            self.name, slot, param_id, resolved, param_name=param_name, param_index=param_index, timebase=tb,
        )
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
    ) -> TrackEditor:
        """Append a MIDI clip with notes, controllers, pitch bend, and SysEx onto a MIDI/Instrument track."""
        parsed_notes = tuple(
            n if isinstance(n, PtxMidiNote) else PtxMidiNote(
                self._ed._to_ticks(n[0]), parse_note_number(n[1]), self._ed._to_ticks(n[2], is_duration=True), int(n[3]),
            )
            for n in notes
        )
        lanes: list[PtxMidiControlLane] = []
        if pitch_bend:
            lanes.append(PtxMidiControlLane(1, "pitch_bend", 0, [PtxMidiControlEvent(self._ed._to_ticks(t), int(v)) for t, v in pitch_bend]))
        for cc_num, pts in (cc or {}).items():
            lanes.append(PtxMidiControlLane(2, "cc", int(cc_num), [PtxMidiControlEvent(self._ed._to_ticks(t), int(v)) for t, v in pts]))
        sx = tuple(PtxMidiSysEx(self._ed._to_ticks(t), bytes(d)) for t, d in sysex)
        req = PtxMidiClipRequest(
            track_name=self.name, name=name, start_tick=self._ed._to_ticks(at),
            length_ticks=self._ed._to_ticks(length, is_duration=True),
            notes=parsed_notes, control_lanes=tuple(lanes), sysex=sx, is_muted=muted, clip_loop=loop,
        )
        self._ed._builder.add_midi_clip(req)
        return self

    def empty_midi(self) -> TrackEditor:
        """Clear all MIDI placements on this MIDI/Instrument track."""
        self._ed._builder.empty_midi_track(self.name)
        return self

    def add_playlist(self, playlist_name: str) -> TrackEditor:
        """Append a new empty alternate playlist for this Audio track."""
        self._ed._builder.add_playlist(self.name, playlist_name)
        return self

    def add_crossfade(
        self,
        *,
        at: TimeSpec,
        length: TimeSpec,
        pre_length: TimeSpec | None = None,
        link: str = "equal_power",
    ) -> TrackEditor:
        """Add a crossfade at *at* with total *length* and optional *pre_length*."""
        at_smp = self._ed._to_samples(at)
        tot_smp = self._ed._to_samples(length, is_duration=True)
        pre_smp = self._ed._to_samples(pre_length, is_duration=True) if pre_length is not None else None
        self._ed._builder.add_fade(
            self.name, "crossfade", at_smp, tot_smp, pre_samples=pre_smp, crossfade_link=link,
        )
        return self

    def group_clips(self, *, start: TimeSpec, end: TimeSpec, name: str) -> TrackEditor:
        """Bundle clip placements inside ``[start, end)`` into a named Clip Group."""
        self._ed._builder.create_clip_group(self.name, self._ed._to_samples(start), self._ed._to_samples(end), name)
        return self

    def dissolve_clip_group(self, name_or_start: TimeSpec) -> TrackEditor:
        """Dissolve a clip group by its group name or timeline start position."""
        if isinstance(name_or_start, str):
            known_groups = {c.name for c in self._ed._session.compound_clips}
            if name_or_start in known_groups:
                key: str | int = name_or_start
            else:
                try:
                    key = self._ed._to_samples(name_or_start)
                except PtxValidationError:
                    key = name_or_start
        else:
            key = self._ed._to_samples(name_or_start)
        self._ed._builder.dissolve_clip_group(self.name, key)
        return self

    def clip_at(self, position: TimeSpec) -> ClipEditor:
        """Return a fluent :class:`ClipEditor` handle for the clip placement at *position*."""
        return ClipEditor(self, self._ed._to_samples(position))


class PtxSessionEditor:
    """Transactional fluent editor over an existing Pro Tools ``.ptx`` / ``.ptxt`` session."""

    _session_cls: ClassVar[type[PtxSession]] = PtxSession
    _patch_builder_cls: ClassVar[type[PtxPatchBuilder]] = PtxPatchBuilder

    def __init__(
        self,
        session: PtxSession,
        raw_bytes: bytes | None = None,
        *,
        save_to: str | Path | None = None,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> None:
        self._session = session
        self._save_to = Path(save_to) if save_to is not None else None
        self._catalog = catalog
        self._preset_library = preset_library
        self._tempo_events_override: list[PtxTempoEvent] | None = None
        self._meter_events_override: list[PtxMeterEvent] | None = None
        self._sr_override: int | None = None
        self._fps_override: float | None = None
        self._fps_code_override: int | None = None
        self._start_frames_override: int | None = None
        self._start_seconds_override: float | None = None
        self._track_timebases: dict[str, str] = {t.name.lower(): t.timebase for t in session.tracks}
        self._track_names: list[str] = [t.name for t in session.tracks]
        self._track_folders: dict[str, str | None] = {t.name.lower(): t.parent_folder_name for t in session.tracks}
        self._saved_step_count = 0
        if raw_bytes is not None:
            self._builder = self._patch_builder_cls.from_bytes(raw_bytes)
        else:
            buf_cls = self._patch_builder_cls._buffer_cls
            buf = buf_cls(
                bytearray(session.decrypted),
                session.info.xor_delta,
                session._k0,
                session=session,
                session_cls=type(session),
            )
            self._builder = self._patch_builder_cls.from_buffer(buf)

    @property
    def session(self) -> PtxSession:
        """Return the base parsed :class:`PtxSession` opened by this editor."""
        return self._session

    @classmethod
    def from_session(
        cls,
        session: PtxSession,
        *,
        save_to: str | Path | None = None,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> Self:
        """Construct an editor directly from a parsed :class:`PtxSession` (zero re-encryption)."""
        return cls(session, save_to=save_to, catalog=catalog, preset_library=preset_library)

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        save_to: str | Path | None = None,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> Self:
        """Open a ``.ptx``/``.ptxt`` file on disk directly into a transactional editor (single decrypt/parse)."""
        raw = read_file_bounded(path, label=".ptx file")
        return cls(
            cls._session_cls.from_bytes(raw, file_path=str(path)),
            save_to=save_to,
            catalog=catalog,
            preset_library=preset_library,
        )

    def __repr__(self) -> str:
        return (
            f"PtxSessionEditor(tracks={len(self._track_names)}, "
            f"pending={self.has_pending_changes}, unsaved={self.has_unsaved_changes})"
        )

    @property
    def has_pending_changes(self) -> bool:
        """Return ``True`` when edits are queued on this editor."""
        return self._builder.has_pending_changes

    @property
    def has_unsaved_changes(self) -> bool:
        """Return ``True`` when queued edits have not yet been written via ``save()``/``to_bytes()``."""
        return self._builder.step_count > self._saved_step_count

    def discard(self) -> Self:
        """Clear all queued edits and reset pending overrides."""
        self._builder.clear_steps()
        self._tempo_events_override = None
        self._meter_events_override = None
        self._sr_override = None
        self._fps_override = None
        self._fps_code_override = None
        self._start_frames_override = None
        self._start_seconds_override = None
        self._track_timebases = {t.name.lower(): t.timebase for t in self._session.tracks}
        self._track_names = [t.name for t in self._session.tracks]
        self._track_folders = {t.name.lower(): t.parent_folder_name for t in self._session.tracks}
        self._saved_step_count = 0
        return self

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None or not self.has_unsaved_changes:
            return None
        if self._save_to is not None:
            self.save(self._save_to)
            return None
        warnings.warn(
            "PtxSessionEditor exited with unsaved pending changes; call .save(path), .to_bytes(), or .discard(), "
            "or pass save_to=path to edit().",
            ResourceWarning,
            stacklevel=2,
        )
        return None

    def _sr(self) -> int:
        return self._sr_override or self._session.info.sample_rate or 48000

    def _fps(self) -> float:
        return self._fps_override or self._session.info.frame_rate or 24.0

    def _bpm(self) -> float:
        if self._tempo_events_override:
            return min(self._tempo_events_override, key=lambda e: e.tick).bpm
        return self._session.info.tempo_bpm or 120.0

    def _meter(self) -> tuple[int, int]:
        if self._meter_events_override:
            m0 = min(self._meter_events_override, key=lambda e: e.tick)
            return m0.numerator, m0.denominator
        if self._session.meter_events:
            m0 = self._session.meter_events[0]
            return m0.numerator, m0.denominator
        return (4, 4)

    def _start_seconds(self) -> float:
        if self._start_seconds_override is not None:
            return self._start_seconds_override
        return self._session.info.start_seconds or 0.0

    def _refresh_start_seconds_override(self) -> None:
        rc = self._fps_code_override if self._fps_code_override is not None else self._session.info.fps_code
        if self._start_frames_override is not None:
            if rc is not None and rc in FPS_CODE_MAP:
                rc_base = RC_BASE_MAP.get(rc, rc)
                base_fps = FPS_CODE_MAP.get(rc_base, FPS_CODE_MAP[rc])[0]
                self._start_seconds_override = round(self._start_frames_override / base_fps, 6)
            return
        if self._fps_code_override is not None and self._fps_code_override in FPS_CODE_MAP:
            tc = self._session.info.start_timecode
            if tc:
                try:
                    self._start_seconds_override = round(
                        _timecode_to_seconds(tc, FPS_CODE_MAP[self._fps_code_override][0], start_seconds=0.0), 6,
                    )
                except PtxValidationError:
                    self._start_seconds_override = self._session.info.start_seconds or 0.0

    def _active_timeline(self) -> PtxTimeline:
        if (
            self._tempo_events_override is None
            and self._meter_events_override is None
            and self._sr_override is None
            and self._fps_override is None
            and self._start_seconds_override is None
            and self._start_frames_override is None
        ):
            return self._session.timeline
        info = self._session.info
        if (
            self._sr_override is not None
            or self._fps_override is not None
            or self._fps_code_override is not None
            or self._start_frames_override is not None
            or self._start_seconds_override is not None
        ):
            info = dc_replace(
                info,
                sample_rate=self._sr_override if self._sr_override is not None else info.sample_rate,
                fps_code=self._fps_code_override if self._fps_code_override is not None else info.fps_code,
                frame_rate=self._fps_override if self._fps_override is not None else info.frame_rate,
                start_frames=self._start_frames_override if self._start_frames_override is not None else info.start_frames,
                start_seconds=self._start_seconds_override if self._start_seconds_override is not None else info.start_seconds,
            )
        proxy = TimelineOverrideProxy(
            info=info,
            tempo_events=self._tempo_events_override if self._tempo_events_override is not None else self._session.tempo_events,
            meter_events=self._meter_events_override if self._meter_events_override is not None else self._session.meter_events,
        )
        return PtxTimeline(proxy)

    def _to_samples(self, spec: TimeSpec, *, is_duration: bool = False) -> int:
        return parse_time_to_samples(
            spec, sample_rate=self._sr(), tempo_bpm=self._bpm(), meter=self._meter(),
            timeline=self._active_timeline(), fps=self._fps(),
            start_seconds=self._start_seconds(), is_duration=is_duration,
        )

    def _to_ticks(self, spec: TimeSpec, *, is_duration: bool = False) -> int:
        return parse_time_to_ticks(
            spec, sample_rate=self._sr(), tempo_bpm=self._bpm(), meter=self._meter(),
            timeline=self._active_timeline(), fps=self._fps(),
            start_seconds=self._start_seconds(), is_duration=is_duration,
        )

    def _to_pos(self, spec: TimeSpec, timebase: str | None, *, is_duration: bool = False) -> int:
        return self._to_ticks(spec, is_duration=is_duration) if timebase == "Ticks" else self._to_samples(spec, is_duration=is_duration)

    def track(self, name_or_index: str | int) -> TrackEditor:
        """Return a fluent :class:`TrackEditor` for *name_or_index* (fail-fast; reflects queued renames/removals)."""
        if isinstance(name_or_index, int) and not isinstance(name_or_index, bool):
            if not (0 <= name_or_index < len(self._track_names)):
                raise PtxNotFoundError(f"Track index {name_or_index} out of range (0..{len(self._track_names) - 1})")
            name = self._track_names[name_or_index]
        else:
            needle = str(name_or_index)
            exact = next((nm for nm in self._track_names if nm == needle), None)
            if exact is None:
                low = needle.lower()
                exact = next((nm for nm in self._track_names if nm.lower() == low), None)
            if exact is None:
                raise PtxNotFoundError(f"Track {name_or_index!r} not found in session")
            name = exact
        return TrackEditor(self, name)

    def add_bus(self, name: str, *, format: str = "Stereo", create_subpaths: bool = True) -> BusHandle:
        """Add an internal Pro Tools bus path in ``0x2603`` and return a reusable :class:`BusHandle`."""
        self._builder.add_buses([PtxBusRequest(name=name, track_format=format, create_subpaths=create_subpaths)])
        return BusHandle(name=name, track_format=format)

    def rename_bus(self, old_name: str, new_name: str) -> Self:
        """Rename an existing internal bus and update all track/send references."""
        self._builder.rename_bus(old_name, new_name)
        return self

    def set_session_settings(
        self,
        settings: PtxSessionSettings | None = None,
        *,
        sample_rate: int | None = None,
        bit_depth: int | None = None,
        audio_format: str | None = None,
        is_interleaved: bool | None = None,
        audio_pull_rate: str | None = None,
        video_pull_rate: str | None = None,
        fps_code: FpsSpec | None = None,
        start_frames: int | None = None,
        feet_frames_rate: str | None = None,
        session_length: str | None = None,
        main_counter_format: str | None = None,
        sub_counter_format: str | None = None,
        edit_mode: str | None = None,
        grid_relative: bool | None = None,
        edit_tool: str | None = None,
        smart_tool_enabled: bool | None = None,
        pre_roll_enabled: bool | None = None,
        pre_roll_samples: int | None = None,
        post_roll_enabled: bool | None = None,
        post_roll_samples: int | None = None,
        timeline_in_sample: int | None = None,
        timeline_out_sample: int | None = None,
        pull_code: PullSpec | None = None,
        loop_playback: bool | None = None,
        record_mode: str | int | None = None,
    ) -> Self:
        """Patch session audio format, timecode, pull, transport, and UI settings."""
        norm_fps = parse_fps_code(fps_code) if fps_code is not None else None
        norm_pull = parse_pull_code(pull_code) if pull_code is not None else None
        eff_sr = sample_rate if sample_rate is not None else (settings.sample_rate if settings is not None else None)
        if eff_sr is not None and not isinstance(eff_sr, bool) and eff_sr > 0:
            self._sr_override = int(eff_sr)
        eff_fps = norm_fps if norm_fps is not None else (settings.fps_code if settings is not None else None)
        if eff_fps is not None and not isinstance(eff_fps, bool) and eff_fps in FPS_CODE_MAP:
            self._fps_code_override = eff_fps
            self._fps_override = FPS_CODE_MAP[eff_fps][0]
        eff_sf = start_frames if start_frames is not None else (settings.start_frames if settings is not None else None)
        if eff_sf is not None and not isinstance(eff_sf, bool) and eff_sf >= 0:
            self._start_frames_override = int(eff_sf)
        if eff_fps is not None or eff_sf is not None:
            self._refresh_start_seconds_override()
        self._builder.set_session_settings(
            settings,
            sample_rate=sample_rate, bit_depth=bit_depth, audio_format=audio_format,
            is_interleaved=is_interleaved, audio_pull_rate=audio_pull_rate,
            video_pull_rate=video_pull_rate, fps_code=norm_fps, start_frames=start_frames,
            feet_frames_rate=feet_frames_rate, session_length=session_length,
            main_counter_format=main_counter_format, sub_counter_format=sub_counter_format,
            edit_mode=edit_mode, grid_relative=grid_relative, edit_tool=edit_tool,
            smart_tool_enabled=smart_tool_enabled, pre_roll_enabled=pre_roll_enabled,
            pre_roll_samples=pre_roll_samples, post_roll_enabled=post_roll_enabled,
            post_roll_samples=post_roll_samples, timeline_in_sample=timeline_in_sample,
            timeline_out_sample=timeline_out_sample, pull_code=norm_pull,
            loop_playback=loop_playback, record_mode=record_mode,
        )
        return self

    def set_tempo(
        self, tempo: float | Sequence[PtxTempoEvent | tuple[TimeSpec, float]], *, conductor: bool | None = None,
    ) -> Self:
        """Replace the session tempo map with a constant BPM or multi-event tempo map."""
        if isinstance(tempo, bool):
            raise PtxValidationError(f"Tempo BPM must be numeric, got {tempo!r}")
        if isinstance(tempo, (int, float)):
            events = [PtxTempoEvent(0, float(tempo))]
        else:
            events = [
                e if isinstance(e, PtxTempoEvent) else PtxTempoEvent(self._to_ticks(e[0]), float(e[1]))
                for e in tempo
            ]
        self._builder.set_tempo_map(events, conductor_enabled=conductor)
        if events:
            self._tempo_events_override = list(events)
        return self

    def set_tempo_map(
        self, events: Sequence[PtxTempoEvent | tuple[TimeSpec, float]], *, conductor: bool | None = None,
    ) -> Self:
        """Ergonomic alias for :meth:`set_tempo` with a multi-event tempo map."""
        self.set_tempo(events, conductor=conductor)
        return self

    def set_meter(
        self, numerator: int | Sequence[PtxMeterEvent | tuple[int, int, int]], denominator: int | None = None,
    ) -> Self:
        """Replace the session meter map with a constant signature or multi-event meter list."""
        if isinstance(numerator, bool) or isinstance(denominator, bool):
            raise PtxValidationError(f"Meter numerator/denominator cannot be bool: ({numerator!r}, {denominator!r})")
        if isinstance(numerator, int):
            if denominator is None:
                raise PtxValidationError("Provide denominator when calling set_meter(num, den)")
            events = [PtxMeterEvent(0, numerator, denominator, bar=1)]
        else:
            events = build_sequential_meter_events(numerator)
        self._builder.set_meter_map(events)
        if events:
            self._meter_events_override = list(events)
        return self

    def set_meter_map(self, events: Sequence[PtxMeterEvent | tuple[int, int, int]]) -> Self:
        """Ergonomic alias for :meth:`set_meter` with a multi-event meter map."""
        self.set_meter(events)
        return self

    def set_key_signature(self, key: KeySpec, *, bar: int = 1) -> Self:
        """Replace the key signature ruler with a single key signature event at *bar*."""
        sharps, is_major = parse_key_signature(key)
        self._builder.set_key_signatures([PtxKeySignature(tick=self._to_ticks(f"bar:{bar}"), is_major=is_major, sharps=sharps)])
        return self

    def set_key_signatures(self, events: Sequence[PtxKeySignature | tuple[TimeSpec, KeySpec]]) -> Self:
        """Replace the key signature ruler with one or more key signature events."""
        parsed: list[PtxKeySignature] = []
        for item in events:
            if isinstance(item, PtxKeySignature):
                parsed.append(item)
            else:
                sharps, is_major = parse_key_signature(item[1])
                parsed.append(PtxKeySignature(tick=self._to_ticks(item[0]), is_major=is_major, sharps=sharps))
        self._builder.set_key_signatures(parsed)
        return self

    def set_timecode(self, *, fps: FpsSpec | None = None, pull: PullSpec | None = None) -> Self:
        """Set SMPTE frame rate and/or audio pull code."""
        if fps is not None:
            code = parse_fps_code(fps)
            self._fps_code_override = code
            self._fps_override = FPS_CODE_MAP[code][0]
            self._refresh_start_seconds_override()
        self._builder.set_timeline_transport(fps=fps, pull=pull)
        return self

    def set_transport(self, *, loop_playback: bool | None = None, record_mode: str | int | None = None) -> Self:
        """Set loop playback and/or Pro Tools record mode."""
        self._builder.set_timeline_transport(loop_playback=loop_playback, record_mode=record_mode)
        return self

    def add_marker(self, name: str, *, at: TimeSpec, comment: str = "", color: ColorSpec | None = None) -> Self:
        """Add a Memory Location / Marker at *at*."""
        smp = self._to_samples(at)
        cidx = (
            0
            if color is None or (isinstance(color, str) and color.strip().lower() in ("", "none", "default"))
            else parse_color_index(color)
        )
        self._builder.add_marker(name, smp, comments=comment, color_index=cidx)
        return self

    def delete_marker(self, number_or_name: int | str) -> Self:
        """Delete a Memory Location / Marker resolved dynamically by 1-based number or name."""
        self._builder.delete_marker_by_ref(number_or_name)
        return self

    def add_group(
        self, name: str, tracks: Sequence[TrackEditor | TrackRef], *, group_type: str = "Mix/Edit",
        vca: TrackEditor | TrackRef | None = None, active: bool = True,
        attributes: PtxGroupAttributes | None = None,
    ) -> Self:
        """Create a new Edit/Mix/Mix-Edit group with optional VCA assignment."""
        members: list[TrackRef] = [t.name if isinstance(t, TrackEditor) else t for t in tracks]
        vca_name: TrackRef | None = vca.name if isinstance(vca, TrackEditor) else vca
        self._builder.add_group(
            name, members, group_type=group_type, vca_track=vca_name,
            is_edit_active=active, is_mix_active=active, attributes=attributes,
        )
        return self

    def modify_group(
        self,
        name: str,
        *,
        new_name: str | None = None,
        tracks: Sequence[TrackEditor | TrackRef] | None = None,
        add_tracks: Sequence[TrackEditor | TrackRef] | None = None,
        remove_tracks: Sequence[TrackEditor | TrackRef] | None = None,
        vca: TrackEditor | TrackRef | None = _UNSET,
        group_type: str | None = None,
        active: bool | None = None,
    ) -> Self:
        """Modify an existing group's name, members, VCA assignment, or active state."""
        m = [t.name if isinstance(t, TrackEditor) else t for t in tracks] if tracks is not None else None
        a = [t.name if isinstance(t, TrackEditor) else t for t in add_tracks] if add_tracks is not None else None
        r = [t.name if isinstance(t, TrackEditor) else t for t in remove_tracks] if remove_tracks is not None else None
        kw: dict[str, Any] = {
            "new_name": new_name, "member_tracks": m, "add_tracks": a, "remove_tracks": r,
            "group_type": group_type, "is_edit_active": active, "is_mix_active": active,
        }
        if vca is not _UNSET:
            kw["vca_track"] = vca.name if isinstance(vca, TrackEditor) else vca
        self._builder.modify_group(name, **kw)
        return self

    def delete_group(self, name: str) -> Self:
        """Delete an existing group and clear any linked VCA assignment."""
        self._builder.delete_group(name)
        return self

    def rename_clips(self, renames: Mapping[str, str]) -> Self:
        """Batch-rename clips in ``0x262A``."""
        self._builder.rename_clips(renames)
        return self

    def remove_tracks(self, tracks: Sequence[TrackEditor | TrackRef], *, cascade_folder_children: bool = False) -> Self:
        """Remove one or more tracks from the session (keeping ``track(index)`` in sync)."""
        refs: list[TrackRef] = [t.name if isinstance(t, TrackEditor) else t for t in tracks]
        self._builder.remove_tracks(refs, cascade_folder_children=cascade_folder_children)
        removed_low: set[str] = set()
        for r in refs:
            if isinstance(r, int) and not isinstance(r, bool):
                if 0 <= r < len(self._track_names):
                    removed_low.add(self._track_names[r].lower())
            else:
                removed_low.add(str(r).lower())
        if cascade_folder_children:
            changed = True
            while changed:
                changed = False
                for nm_low, parent in list(self._track_folders.items()):
                    if nm_low not in removed_low and parent is not None and parent.lower() in removed_low:
                        removed_low.add(nm_low)
                        changed = True
        self._track_names = [nm for nm in self._track_names if nm.lower() not in removed_low]
        for key in removed_low:
            self._track_timebases.pop(key, None)
            self._track_folders.pop(key, None)
        return self

    def fix_anonymous_playlists(self) -> Self:
        """Repair anonymous (empty-name) ``0x1052`` lanes from their owning ``0x1014`` playlist names."""
        self._builder.fix_anonymous_playlists()
        return self

    def deselect_all_tracks(self) -> Self:
        """Clear track selection flags across the session."""
        self._builder.deselect_all_tracks()
        return self

    def set_window_view(
        self,
        *,
        active_window: str | None = None,
        edit_scroll_y: int | None = None,
    ) -> Self:
        """Set initial foreground window (``'Edit'`` / ``'Mix'``) and/or Edit vertical scroll (pixels)."""
        self._builder.set_window_view(active_window=active_window, edit_scroll_y=edit_scroll_y)
        return self

    def to_bytes(self) -> bytes:
        """Execute queued edits, validate structure, and return encrypted ``.ptx`` bytes."""
        patched, _summary = self._builder.build()
        self._saved_step_count = self._builder.step_count
        return patched

    def build_buffer(self) -> PtxBuffer:
        """Execute queued edits, validate structure, and return the decrypted ``PtxBuffer``."""
        buf, _summary = self._builder.build_buffer()
        self._saved_step_count = self._builder.step_count
        return buf

    def save(self, output_path: str | Path) -> PtxPatchResult:
        """Execute queued edits, validate structure, and atomically write to *output_path*."""
        res = self._builder.build_result()
        atomic_write_bytes(Path(output_path), res.patched_bytes)
        self._saved_step_count = self._builder.step_count
        return res
