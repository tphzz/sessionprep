"""Fluent transactional batch patcher wrapping validated ``.ptx`` write operations on a single ``PtxBuffer``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from pathlib import Path
from typing import Any, ClassVar, Self

from ._document import UNSET as _UNSET, PtxBuffer, resolve_track, validate_decrypted_ptx_pair
from .aax_catalog import AaxPluginCatalog
from .codec import atomic_write_bytes, read_file_bounded
from .models import (
    PatchSummary,
    PtxAutomationPoint,
    PtxBusRequest,
    PtxClipAttributesPatch,
    PtxClipLoop,
    PtxCorruptFileError,
    PtxGroupAttributes,
    PtxInsertRequest,
    PtxKeySignature,
    PtxMeterEvent,
    PtxMidiClipRequest,
    PtxNotFoundError,
    PtxPatchResult,
    PtxSendPatch,
    PtxSendRequest,
    PtxSessionSettings,
    PtxTempoEvent,
    PtxTrackStatePatch,
    PtxValidationError,
    TrackRef,
)
from .patch_automation import (
    patch_clip_gain_curve_on_buffer,
    patch_plugin_automation_on_buffer,
    patch_send_automation_on_buffer,
    patch_track_automation_on_buffer,
)
from .patch_clip_ops import (
    patch_add_playlist_on_buffer,
    patch_clip_loop_on_buffer,
    patch_create_clip_group_on_buffer,
    patch_delete_clip_on_buffer,
    patch_dissolve_clip_group_on_buffer,
    patch_fix_anonymous_playlists_on_buffer,
    patch_move_clip_on_buffer,
    patch_place_clip_on_buffer,
    patch_set_sync_point_on_buffer,
    patch_split_clip_on_buffer,
    patch_trim_clip_on_buffer,
)
from .patch_clips import (
    patch_add_fade_on_buffer,
    patch_add_fades_on_buffer,
    patch_clip_attributes_on_buffer,
    patch_rename_clips_on_buffer,
)
from .patch_inserts import (
    patch_add_insert_on_buffer,
    patch_insert_state_on_buffer,
    patch_remove_insert_on_buffer,
    patch_set_insert_params_on_buffer,
)
from .patch_midi import (
    patch_add_midi_clip_on_buffer,
    patch_empty_midi_track_on_buffer,
)
from .patch_routing import (
    patch_add_buses_on_buffer,
    patch_remove_tracks_on_buffer,
    patch_rename_bus_on_buffer,
    patch_set_track_folder_on_buffer,
    patch_track_io_on_buffer,
    patch_track_sends_on_buffer,
    patch_track_user_delay_on_buffer,
)
from .patch_session import (
    patch_add_marker_on_buffer,
    patch_delete_marker_on_buffer,
    patch_session_settings_on_buffer,
    patch_window_view_on_buffer,
)
from .patch_timing import (
    patch_key_signatures_on_buffer,
    patch_meter_map_on_buffer,
    patch_tempo_map_on_buffer,
    patch_timeline_transport_on_buffer,
)
from .patch_tracks import (
    patch_deselect_all_tracks_on_buffer,
    patch_rename_tracks_on_buffer,
    patch_track_states_on_buffer,
)
from .patcher import (
    patch_add_group_on_buffer,
    patch_clear_track_inputs_on_buffer,
    patch_clip_gain_at_on_buffer,
    patch_clip_gains_on_buffer,
    patch_delete_group_on_buffer,
    patch_modify_group_on_buffer,
    patch_track_volumes_on_buffer,
)
from .plugin_trim import patch_slot_a_trim_gains_on_buffer
from .tfx_presets import AaxPresetLibrary
from .units import FpsSpec, KeySpec, PullSpec, SlotSpec
from .writer_specs import OfflineFadeRequest

_StepFn = Callable[[PtxBuffer, PatchSummary], None]


def _resolve_track_name(ptx_buf: PtxBuffer, ref: TrackRef) -> str:
    if isinstance(ref, int) and not isinstance(ref, bool):
        return resolve_track(ptx_buf, ref).name
    return str(ref)


def empty_patch_summary() -> PatchSummary:
    """Return a freshly initialized ``PtxPatchBuilder`` summary dictionary."""
    return {
        "cleared_inputs": {},
        "clip_gains": {},
        "slot_a_trims": {},
        "volumes": {},
        "groups": [],
        "session_settings": {},
        "track_states": {},
        "renamed_tracks": {},
        "renamed_clips": {},
        "clip_attributes": [],
        "fades": [],
        "markers": [],
        "deselected_tracks": 0,
        "buses": [],
        "routing": [],
        "sends": [],
        "user_delays": {},
        "folders": [],
        "removed_tracks": [],
        "timing": [],
        "automation": [],
        "midi": [],
        "clip_ops": [],
        "inserts": [],
    }


def _merge_track_summary(dest: dict[str, Any], updates: Mapping[str, Any]) -> None:
    for key, val in updates.items():
        if key in dest and isinstance(dest[key], dict) and isinstance(val, dict):
            merged = dict(val)
            for prev_key in ("previous_db", "previous_gain_db"):
                if prev_key in dest[key]:
                    merged[prev_key] = dest[key][prev_key]
            dest[key] = merged
        else:
            dest[key] = val


class PtxPatchBuilder:
    """Queue multiple validated ``.ptx`` mutations and apply them in one decrypt/validate/encrypt pass."""

    _buffer_cls: ClassVar[type[PtxBuffer]] = PtxBuffer

    def __init__(
        self,
        *,
        raw_bytes: bytes | None = None,
        file_path: str | Path | None = None,
        ptx_buffer: PtxBuffer | None = None,
    ) -> None:
        sources = sum(x is not None for x in (raw_bytes, file_path, ptx_buffer))
        if sources != 1:
            raise PtxValidationError("Provide exactly one of raw_bytes, file_path, or ptx_buffer to PtxPatchBuilder")
        self._raw_bytes = raw_bytes
        self._file_path = Path(file_path) if file_path is not None else None
        self._ptx_buffer = ptx_buffer
        self._steps: list[_StepFn] = []

    @classmethod
    def from_bytes(cls, raw_bytes: bytes) -> Self:
        """Create a patch builder from encrypted ``.ptx`` bytes."""
        return cls(raw_bytes=raw_bytes)

    @classmethod
    def from_file(cls, file_path: str | Path) -> Self:
        """Create a patch builder targeting a ``.ptx``/``.ptxt`` file on disk."""
        return cls(file_path=file_path)

    @classmethod
    def from_buffer(cls, ptx_buffer: PtxBuffer) -> Self:
        """Create a builder operating directly on an already-decrypted ``PtxBuffer``."""
        return cls(ptx_buffer=ptx_buffer)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def __repr__(self) -> str:
        src = str(self._file_path) if self._file_path else ("buffer" if self._ptx_buffer else "bytes")
        return f"PtxPatchBuilder(source={src!r}, pending_steps={len(self._steps)})"

    def clear_steps(self) -> Self:
        """Discard all queued patch steps."""
        self._steps.clear()
        return self

    @property
    def step_count(self) -> int:
        return len(self._steps)

    @property
    def has_pending_changes(self) -> bool:
        return bool(self._steps)

    def clear_track_inputs(self, track_names: Sequence[TrackRef]) -> Self:
        """Clear assigned audio inputs to ``No Input`` on the specified tracks."""
        refs = list(track_names)
        if not refs:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            names = [_resolve_track_name(ptx_buf, r) for r in refs]
            _merge_track_summary(summary["cleared_inputs"], patch_clear_track_inputs_on_buffer(ptx_buf, names))

        self._steps.append(_step)
        return self

    def set_clip_gains(
        self, track_clip_gains_db: Mapping[str, float], *, skip_empty_tracks: bool = False
    ) -> Self:
        gains = dict(track_clip_gains_db)
        if not gains:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            _merge_track_summary(
                summary["clip_gains"],
                patch_clip_gains_on_buffer(ptx_buf, gains, skip_empty_tracks=skip_empty_tracks),
            )

        self._steps.append(_step)
        return self

    def set_slot_a_trim_gains(
        self,
        track_trims_db: Mapping[str, float],
        *,
        activate_if_inactive: bool = True,
        unbypass_if_bypassed: bool = False,
        allow_auto_insert: bool = True,
        preferred_plugin_id: str = "auto",
        allow_donorless_synthesis: bool = False,
    ) -> Self:
        trims = dict(track_trims_db)
        if not trims:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            res = patch_slot_a_trim_gains_on_buffer(
                ptx_buf, trims,
                activate_if_inactive=activate_if_inactive,
                unbypass_if_bypassed=unbypass_if_bypassed,
                allow_auto_insert=allow_auto_insert,
                preferred_plugin_id=preferred_plugin_id,
                allow_donorless_synthesis=allow_donorless_synthesis,
            )
            _merge_track_summary(summary["slot_a_trims"], res)

        self._steps.append(_step)
        return self

    def set_track_volumes[K: TrackRef](self, track_volumes_db: Mapping[K, float]) -> Self:
        """Set static track fader levels (dB) by track name or 0-based index."""
        vols: list[tuple[TrackRef, float]] = list(track_volumes_db.items())
        if not vols:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            resolved = {_resolve_track_name(ptx_buf, ref): db for ref, db in vols}
            _merge_track_summary(summary["volumes"], patch_track_volumes_on_buffer(ptx_buf, resolved))

        self._steps.append(_step)
        return self

    def add_group(
        self,
        name: str,
        member_tracks: Sequence[TrackRef],
        *,
        vca_track: TrackRef | None = None,
        group_type: str = "Mix/Edit",
        id_letter: str | None = None,
        is_edit_active: bool = True,
        is_mix_active: bool = True,
        follow_globals: bool | None = None,
        include_rulers: bool | None = None,
        attributes: PtxGroupAttributes | None = None,
        color_index: int = 0xFFFE,
    ) -> Self:
        members = list(member_tracks)
        attrs_copy = copy.deepcopy(attributes) if attributes is not None else None

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            info = patch_add_group_on_buffer(
                ptx_buf, name, members, vca_track=vca_track, group_type=group_type,
                id_letter=id_letter, is_edit_active=is_edit_active, is_mix_active=is_mix_active,
                follow_globals=follow_globals, include_rulers=include_rulers,
                attributes=attrs_copy, color_index=color_index,
            )
            summary["groups"].append(info)

        self._steps.append(_step)
        return self

    def modify_group(
        self,
        name: str,
        *,
        new_name: str | None = None,
        member_tracks: Sequence[TrackRef] | None = None,
        add_tracks: Sequence[TrackRef] | None = None,
        remove_tracks: Sequence[TrackRef] | None = None,
        vca_track: Any = _UNSET,
        group_type: str | None = None,
        is_edit_active: bool | None = None,
        is_mix_active: bool | None = None,
        follow_globals: bool | None = None,
        include_rulers: bool | None = None,
    ) -> Self:
        m_tracks = list(member_tracks) if member_tracks is not None else None
        a_tracks = list(add_tracks) if add_tracks is not None else None
        r_tracks = list(remove_tracks) if remove_tracks is not None else None

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            kw: dict[str, Any] = {
                "new_name": new_name, "member_tracks": m_tracks, "add_tracks": a_tracks,
                "remove_tracks": r_tracks, "group_type": group_type,
                "is_edit_active": is_edit_active, "is_mix_active": is_mix_active,
                "follow_globals": follow_globals, "include_rulers": include_rulers,
            }
            if vca_track is not _UNSET:
                kw["vca_track"] = vca_track
            summary["groups"].append(patch_modify_group_on_buffer(ptx_buf, name, **kw))

        self._steps.append(_step)
        return self

    def delete_group(self, name: str) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["groups"].append(patch_delete_group_on_buffer(ptx_buf, name))

        self._steps.append(_step)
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
        fps_code: int | None = None,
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
        pull_code: int | None = None,
        loop_playback: bool | None = None,
        record_mode: str | int | None = None,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            res = patch_session_settings_on_buffer(
                ptx_buf, settings,
                sample_rate=sample_rate, bit_depth=bit_depth, audio_format=audio_format,
                is_interleaved=is_interleaved, audio_pull_rate=audio_pull_rate,
                video_pull_rate=video_pull_rate, fps_code=fps_code, start_frames=start_frames,
                feet_frames_rate=feet_frames_rate, session_length=session_length,
                main_counter_format=main_counter_format, sub_counter_format=sub_counter_format,
                edit_mode=edit_mode, grid_relative=grid_relative, edit_tool=edit_tool,
                smart_tool_enabled=smart_tool_enabled, pre_roll_enabled=pre_roll_enabled,
                pre_roll_samples=pre_roll_samples, post_roll_enabled=post_roll_enabled,
                post_roll_samples=post_roll_samples, timeline_in_sample=timeline_in_sample,
                timeline_out_sample=timeline_out_sample, pull_code=pull_code,
                loop_playback=loop_playback, record_mode=record_mode,
            )
            summary["session_settings"].update(res)

        self._steps.append(_step)
        return self

    def set_track_states[K: TrackRef](
        self, track_states: Mapping[K, PtxTrackStatePatch | Mapping[str, Any]]
    ) -> Self:
        """Patch mute/solo/color/height/timebase/folder states by track name or 0-based index."""
        copied: list[tuple[TrackRef, PtxTrackStatePatch | dict[str, Any]]] = [
            (k, (v if isinstance(v, PtxTrackStatePatch) else dict(v)))
            for k, v in track_states.items()
        ]
        if not copied:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            resolved = {_resolve_track_name(ptx_buf, ref): st for ref, st in copied}
            for k, v in patch_track_states_on_buffer(ptx_buf, resolved).items():
                summary["track_states"].setdefault(k, {}).update(v)

        self._steps.append(_step)
        return self

    def rename_tracks[K: TrackRef](self, renames: Mapping[K, str]) -> Self:
        """Rename one or more tracks by name or 0-based index."""
        copied: list[tuple[TrackRef, str]] = list(renames.items())
        if not copied:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            resolved = {_resolve_track_name(ptx_buf, ref): new_name for ref, new_name in copied}
            summary["renamed_tracks"].update(patch_rename_tracks_on_buffer(ptx_buf, resolved))

        self._steps.append(_step)
        return self

    def rename_clips(self, renames: Mapping[str, str]) -> Self:
        copied = dict(renames)
        if not copied:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["renamed_clips"].update(patch_rename_clips_on_buffer(ptx_buf, copied))

        self._steps.append(_step)
        return self

    def set_clip_attributes(
        self,
        track_name: str,
        start_sample: int,
        attrs: PtxClipAttributesPatch | None = None,
        *,
        is_muted: bool | None = None,
        is_time_locked: bool | None = None,
        is_edit_locked: bool | None = None,
        color_index: int | None = None,
        clip_name: str | None = None,
        clip_index: int | None = None,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            info = patch_clip_attributes_on_buffer(
                ptx_buf, track_name, start_sample, attrs,
                is_muted=is_muted, is_time_locked=is_time_locked,
                is_edit_locked=is_edit_locked, color_index=color_index,
                clip_name=clip_name, clip_index=clip_index,
            )
            summary["clip_attributes"].append(info)

        self._steps.append(_step)
        return self

    def add_fade(
        self,
        track_name: str,
        fade_type: str,
        start_sample: int,
        total_samples: int,
        *,
        pre_samples: int | None = None,
        shape: str = "standard",
        crossfade_link: str = "equal_power",
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            info = patch_add_fade_on_buffer(
                ptx_buf, track_name, fade_type, start_sample, total_samples,
                pre_samples=pre_samples, shape=shape, crossfade_link=crossfade_link,
            )
            summary["fades"].append(info)

        self._steps.append(_step)
        return self

    def add_clip_fade_out(
        self,
        track_name: str,
        clip_start_sample: int,
        total_samples: int,
        *,
        shape: str = "standard",
    ) -> Self:
        """Add a fade-out aligned to the end of the clip starting at *clip_start_sample*."""
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            trk = ptx_buf.session.track(track_name)
            clip_plc = next((c for c in trk.clips if c.start_sample == clip_start_sample), None)
            if clip_plc is None:
                raise PtxNotFoundError(f"No clip at sample {clip_start_sample} on track {track_name!r}")
            fade_start = max(clip_start_sample, clip_start_sample + clip_plc.length_samples - total_samples)
            info = patch_add_fade_on_buffer(ptx_buf, track_name, "out", fade_start, total_samples, shape=shape)
            summary["fades"].append(info)

        self._steps.append(_step)
        return self

    def set_clip_gain_at(self, track_name: str, clip_start_sample: int, gain_db: float) -> Self:
        """Set clip gain (dB) on the clip starting at *clip_start_sample* (allocating a dedicated curve if needed)."""
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            _merge_track_summary(
                summary["clip_gains"],
                patch_clip_gain_at_on_buffer(ptx_buf, track_name, clip_start_sample, gain_db),
            )

        self._steps.append(_step)
        return self

    def set_clip_gain_curve_at(
        self,
        track_name: str,
        clip_start_sample: int,
        points: Sequence[tuple[int, float]],
        *,
        timebase: str = "Samples",
    ) -> Self:
        """Write a multi-point clip-gain curve onto the clip at *clip_start_sample*."""
        pts = list(points)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            if not pts:
                raise PtxValidationError("Clip gain curve requires at least one breakpoint")
            first_db = float(pts[0][1])
            res = patch_clip_gain_at_on_buffer(ptx_buf, track_name, clip_start_sample, first_db)
            first_entry: dict[str, Any] = next(iter(res.values()), {})
            curve_idxs: list[int] = list(first_entry.get("curve_indices", []))
            if not curve_idxs:
                # 0.0 dB on an unlinked clip skips allocation; force allocation via non-zero then overwrite.
                res = patch_clip_gain_at_on_buffer(ptx_buf, track_name, clip_start_sample, 0.1)
                first_entry = next(iter(res.values()), {})
                curve_idxs = list(first_entry.get("curve_indices", []))
            if not curve_idxs:
                raise PtxCorruptFileError(
                    f"Could not allocate clip gain curve at sample {clip_start_sample} on track {track_name!r}"
                )
            for cv in curve_idxs:
                summary["automation"].append(patch_clip_gain_curve_on_buffer(ptx_buf, cv, pts, timebase=timebase))

        self._steps.append(_step)
        return self

    def set_clip_sync_point_at(
        self, track_name: str, clip_start_sample: int, sync_offset_samples: int,
    ) -> Self:
        """Set the sync point on all channel clips of the placement at *clip_start_sample*."""
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            trk = ptx_buf.session.track(track_name)
            plcs = [c for c in trk.clips if not c.is_compound and c.start_sample == clip_start_sample]
            if not plcs:
                raise PtxNotFoundError(f"No clip at sample {clip_start_sample} on track {track_name!r}")
            for ci in sorted({p.clip_index for p in plcs}, reverse=True):
                summary["clip_ops"].append(patch_set_sync_point_on_buffer(ptx_buf, ci, sync_offset_samples))

        self._steps.append(_step)
        return self

    def delete_marker_by_ref(self, number_or_name: int | str) -> Self:
        """Delete a marker resolved dynamically by 1-based number or name."""
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            if isinstance(number_or_name, int) and not isinstance(number_or_name, bool):
                num = number_or_name
            else:
                needle = str(number_or_name).strip().lower()
                match = next((m for m in ptx_buf.session.markers if m.name.strip().lower() == needle), None)
                if match is None:
                    raise PtxNotFoundError(f"Marker {number_or_name!r} not found in .ptx session")
                num = match.number
            summary["markers"].append(patch_delete_marker_on_buffer(ptx_buf, num))

        self._steps.append(_step)
        return self

    def set_track_pan(
        self,
        track_ref: TrackRef,
        left: int,
        right: int | None = None,
        *,
        overwrite_automation: bool = False,
    ) -> Self:
        """Set static pan on *track_ref*, guarding against accidental multi-point pan automation loss."""
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            trk = ptx_buf.session.track(track_ref)
            if not overwrite_automation:
                if trk.pan_left_automation and len(trk.pan_left_automation.points) > 1:
                    raise PtxValidationError(
                        f"Track {trk.name!r} has multi-point pan_left automation; pass overwrite_automation=True to replace"
                    )
                if right is not None and trk.pan_right_automation and len(trk.pan_right_automation.points) > 1:
                    raise PtxValidationError(
                        f"Track {trk.name!r} has multi-point pan_right automation; pass overwrite_automation=True to replace"
                    )
            tb = trk.timebase if trk.timebase in ("Samples", "Ticks") else "Samples"
            summary["automation"].append(
                patch_track_automation_on_buffer(ptx_buf, trk.name, "pan_left", [PtxAutomationPoint(0, float(left))], timebase=tb)
            )
            if right is not None:
                summary["automation"].append(
                    patch_track_automation_on_buffer(ptx_buf, trk.name, "pan_right", [PtxAutomationPoint(0, float(right))], timebase=tb)
                )

        self._steps.append(_step)
        return self

    def add_fades(self, fades: Sequence[OfflineFadeRequest]) -> Self:
        """Queue a batch of fade requests applied in a single O(F) ``0x2630``/``0x1054`` pass."""
        batch = tuple(fades)
        if not batch:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["fades"].extend(patch_add_fades_on_buffer(ptx_buf, batch))

        self._steps.append(_step)
        return self

    def add_marker(
        self,
        name: str,
        start_pos: int,
        *,
        number: int | None = None,
        end_pos: int | None = None,
        reference: str = "Absolute",
        time_properties: str = "Marker",
        comments: str = "",
        color_index: int = 0,
        color_rgb: tuple[int, int, int] | None = None,
        track: TrackRef | None = None,
        zoom_settings: bool = False,
        pre_post_roll_times: bool = False,
        track_visibility: bool = False,
        track_heights: bool = False,
        group_enables: bool = False,
        window_configuration: bool = False,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            info = patch_add_marker_on_buffer(
                ptx_buf, name, start_pos,
                number=number, end_pos=end_pos, reference=reference,
                time_properties=time_properties, comments=comments,
                color_index=color_index, color_rgb=color_rgb, track=track,
                zoom_settings=zoom_settings, pre_post_roll_times=pre_post_roll_times,
                track_visibility=track_visibility, track_heights=track_heights,
                group_enables=group_enables, window_configuration=window_configuration,
            )
            summary["markers"].append(info)

        self._steps.append(_step)
        return self

    def delete_marker(self, number: int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["markers"].append(patch_delete_marker_on_buffer(ptx_buf, number))

        self._steps.append(_step)
        return self

    def deselect_all_tracks(self) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["deselected_tracks"] = int(summary.get("deselected_tracks", 0)) + patch_deselect_all_tracks_on_buffer(ptx_buf)

        self._steps.append(_step)
        return self

    def set_window_view(
        self,
        *,
        active_window: str | None = None,
        edit_scroll_y: int | None = None,
    ) -> Self:
        """Set initial foreground window (``'Edit'`` / ``'Mix'``) and/or Edit vertical scroll (pixels)."""
        if active_window is None and edit_scroll_y is None:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            res = patch_window_view_on_buffer(
                ptx_buf, active_window=active_window, edit_scroll_y=edit_scroll_y,
            )
            summary["session_settings"].update(res)

        self._steps.append(_step)
        return self

    def add_buses(self, buses: Sequence[PtxBusRequest]) -> Self:
        items = list(buses)
        if not items:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["buses"].append(patch_add_buses_on_buffer(ptx_buf, items))

        self._steps.append(_step)
        return self

    def rename_bus(self, old_name: str, new_name: str) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["buses"].append(patch_rename_bus_on_buffer(ptx_buf, old_name, new_name))

        self._steps.append(_step)
        return self

    def set_track_user_delay(self, track_delays_samples: Mapping[str, int]) -> Self:
        delays = dict(track_delays_samples)
        if not delays:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["user_delays"].update(patch_track_user_delay_on_buffer(ptx_buf, delays))

        self._steps.append(_step)
        return self

    def set_track_io(
        self,
        track_ref: TrackRef,
        *,
        input_bus: Any = _UNSET,
        output_bus: Any = _UNSET,
        additional_outputs: Any = _UNSET,
    ) -> Self:
        """Assign or clear track input bus, main output bus, and/or additional outputs."""
        extra: Any = (
            _UNSET
            if additional_outputs is _UNSET
            else (list(additional_outputs) if additional_outputs is not None else None)
        )

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            kw: dict[str, Any] = {}
            if input_bus is not _UNSET:
                kw["input_bus"] = input_bus
            if output_bus is not _UNSET:
                kw["output_bus"] = output_bus
            if extra is not _UNSET:
                kw["additional_outputs"] = extra
            summary["routing"].append(patch_track_io_on_buffer(ptx_buf, track_ref, **kw))

        self._steps.append(_step)
        return self

    def set_send(
        self,
        track_ref: TrackRef,
        slot: SlotSpec,
        spec: PtxSendRequest | PtxSendPatch | None,
        *,
        overwrite_automation: bool = False,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["sends"].append(
                patch_track_sends_on_buffer(ptx_buf, track_ref, slot, spec, overwrite_automation=overwrite_automation)
            )

        self._steps.append(_step)
        return self

    def clear_send(self, track_ref: TrackRef, slot: SlotSpec) -> Self:
        return self.set_send(track_ref, slot, None)

    def set_track_folder(self, track_ref: TrackRef, folder_name: str | None) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["folders"].append(patch_set_track_folder_on_buffer(ptx_buf, track_ref, folder_name))

        self._steps.append(_step)
        return self

    def remove_tracks(
        self, track_refs: Sequence[TrackRef], *, cascade_folder_children: bool = False
    ) -> Self:
        refs = list(track_refs)
        if not refs:
            return self

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["removed_tracks"].append(
                patch_remove_tracks_on_buffer(ptx_buf, refs, cascade_folder_children=cascade_folder_children)
            )

        self._steps.append(_step)
        return self

    def set_tempo_map(
        self, events: Sequence[PtxTempoEvent], *, conductor_enabled: bool | None = None
    ) -> Self:
        evs = list(events)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["timing"].append(patch_tempo_map_on_buffer(ptx_buf, evs, conductor_enabled=conductor_enabled))

        self._steps.append(_step)
        return self

    def set_meter_map(self, events: Sequence[PtxMeterEvent]) -> Self:
        evs = list(events)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["timing"].append(patch_meter_map_on_buffer(ptx_buf, evs))

        self._steps.append(_step)
        return self

    def set_key_signatures(
        self, events: Sequence[PtxKeySignature | tuple[int, KeySpec]]
    ) -> Self:
        """Replace the session key signature ruler (``0x2433``)."""
        evs = list(events)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["timing"].append(patch_key_signatures_on_buffer(ptx_buf, evs))

        self._steps.append(_step)
        return self

    def set_timeline_transport(
        self,
        *,
        fps: FpsSpec | None = None,
        pull: PullSpec | None = None,
        loop_playback: bool | None = None,
        record_mode: str | int | None = None,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["timing"].append(
                patch_timeline_transport_on_buffer(
                    ptx_buf, fps=fps, pull=pull, loop_playback=loop_playback, record_mode=record_mode,
                )
            )

        self._steps.append(_step)
        return self

    def set_track_automation(
        self,
        track_ref: TrackRef,
        parameter: str,
        points: Sequence[PtxAutomationPoint | tuple[int, float]],
        *,
        timebase: str | None = None,
    ) -> Self:
        pts = list(points)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["automation"].append(
                patch_track_automation_on_buffer(ptx_buf, track_ref, parameter, pts, timebase=timebase)
            )

        self._steps.append(_step)
        return self

    def set_send_automation(
        self,
        track_ref: TrackRef,
        slot: SlotSpec,
        parameter: str,
        points: Sequence[PtxAutomationPoint | tuple[int, float]],
        *,
        timebase: str | None = None,
    ) -> Self:
        pts = list(points)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["automation"].append(
                patch_send_automation_on_buffer(ptx_buf, track_ref, slot, parameter, pts, timebase=timebase)
            )

        self._steps.append(_step)
        return self

    def set_clip_gain_curve(
        self,
        curve_index: int,
        points: Sequence[tuple[int, float]],
        *,
        timebase: str = "Samples",
    ) -> Self:
        pts = list(points)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["automation"].append(
                patch_clip_gain_curve_on_buffer(ptx_buf, curve_index, pts, timebase=timebase)
            )

        self._steps.append(_step)
        return self

    def set_plugin_automation(
        self,
        track_ref: TrackRef,
        slot: SlotSpec,
        param_id: str,
        points: Sequence[PtxAutomationPoint | tuple[int, float]],
        *,
        param_name: str | None = None,
        param_index: int = 0,
        timebase: str | None = None,
        meta4: bytes | None = None,
        discrete_steps: int | None = None,
    ) -> Self:
        pts = list(points)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["automation"].append(
                patch_plugin_automation_on_buffer(
                    ptx_buf, track_ref, slot, param_id, pts,
                    param_name=param_name, param_index=param_index,
                    timebase=timebase, meta4=meta4, discrete_steps=discrete_steps,
                )
            )

        self._steps.append(_step)
        return self

    def add_midi_clip(self, req: PtxMidiClipRequest) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["midi"].append(patch_add_midi_clip_on_buffer(ptx_buf, req))

        self._steps.append(_step)
        return self

    def empty_midi_track(self, track_ref: TrackRef) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["midi"].append(patch_empty_midi_track_on_buffer(ptx_buf, track_ref))

        self._steps.append(_step)
        return self

    def set_clip_loop(self, track_ref: TrackRef, start_sample: int, loop: PtxClipLoop | None) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_clip_loop_on_buffer(ptx_buf, track_ref, start_sample, loop))

        self._steps.append(_step)
        return self

    def set_sync_point(self, clip_index: int, sync_offset_samples: int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_set_sync_point_on_buffer(ptx_buf, clip_index, sync_offset_samples))

        self._steps.append(_step)
        return self

    def move_clip(self, track_ref: TrackRef, from_sample: int, to_sample: int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_move_clip_on_buffer(ptx_buf, track_ref, from_sample, to_sample))

        self._steps.append(_step)
        return self

    def delete_clip(self, track_ref: TrackRef, start_sample: int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_delete_clip_on_buffer(ptx_buf, track_ref, start_sample))

        self._steps.append(_step)
        return self

    def place_clip(self, track_ref: TrackRef, from_sample: int, to_sample: int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_place_clip_on_buffer(ptx_buf, track_ref, from_sample, to_sample))

        self._steps.append(_step)
        return self

    def trim_clip(
        self, track_ref: TrackRef, start_sample: int, new_start_sample: int, new_end_sample: int
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(
                patch_trim_clip_on_buffer(ptx_buf, track_ref, start_sample, new_start_sample, new_end_sample)
            )

        self._steps.append(_step)
        return self

    def split_clip(self, track_ref: TrackRef, start_sample: int, split_at_sample: int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_split_clip_on_buffer(ptx_buf, track_ref, start_sample, split_at_sample))

        self._steps.append(_step)
        return self

    def add_playlist(self, track_ref: TrackRef, playlist_name: str) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_add_playlist_on_buffer(ptx_buf, track_ref, playlist_name))

        self._steps.append(_step)
        return self

    def fix_anonymous_playlists(self) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_fix_anonymous_playlists_on_buffer(ptx_buf))

        self._steps.append(_step)
        return self

    def create_clip_group(
        self, track_ref: TrackRef, start_sample: int, end_sample: int, group_name: str
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(
                patch_create_clip_group_on_buffer(ptx_buf, track_ref, start_sample, end_sample, group_name)
            )

        self._steps.append(_step)
        return self

    def dissolve_clip_group(self, track_ref: TrackRef, group_name_or_start: str | int) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["clip_ops"].append(patch_dissolve_clip_group_on_buffer(ptx_buf, track_ref, group_name_or_start))

        self._steps.append(_step)
        return self

    def add_insert(
        self,
        req: PtxInsertRequest,
        *,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["inserts"].append(
                patch_add_insert_on_buffer(ptx_buf, req, catalog=catalog, preset_library=preset_library)
            )

        self._steps.append(_step)
        return self

    def remove_insert(self, track_ref: TrackRef, slot: SlotSpec) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["inserts"].append(patch_remove_insert_on_buffer(ptx_buf, track_ref, slot))

        self._steps.append(_step)
        return self

    def set_insert_state(
        self,
        track_ref: TrackRef,
        slot: SlotSpec,
        *,
        is_bypassed: bool | None = None,
        is_active: bool | None = None,
    ) -> Self:
        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["inserts"].append(
                patch_insert_state_on_buffer(ptx_buf, track_ref, slot, is_bypassed=is_bypassed, is_active=is_active)
            )

        self._steps.append(_step)
        return self

    def set_insert_params(
        self, track_ref: TrackRef, slot: SlotSpec, params: Mapping[str, Any]
    ) -> Self:
        copied = dict(params)

        def _step(ptx_buf: PtxBuffer, summary: PatchSummary) -> None:
            summary["inserts"].append(patch_set_insert_params_on_buffer(ptx_buf, track_ref, slot, copied))

        self._steps.append(_step)
        return self

    def _execute_on_buffer(
        self,
        ptx_buf: PtxBuffer,
        *,
        validate: bool,
        orig_session: Any = None,
    ) -> tuple[PtxBuffer, PatchSummary]:
        orig_dec = bytes(ptx_buf.data)
        summary = empty_patch_summary()
        if not self._steps:
            return ptx_buf, summary
        for step in self._steps:
            step(ptx_buf, summary)
        if validate:
            validate_decrypted_ptx_pair(
                orig_dec, ptx_buf.xor_delta, bytes(ptx_buf.data), ptx_buf.xor_delta,
                allow_track_count_change=bool(summary["removed_tracks"]),
                orig_session=orig_session,
            )
        return ptx_buf, summary

    def build_buffer(self, *, validate: bool = True) -> tuple[PtxBuffer, PatchSummary]:
        """Execute queued steps on a single decrypted ``PtxBuffer`` and return ``(buffer, summary)``."""
        orig_session = None
        if self._ptx_buffer is not None:
            orig_session = self._ptx_buffer._session
            buf_cls = type(self._ptx_buffer) if isinstance(self._ptx_buffer, self._buffer_cls) else self._buffer_cls
            upgraded = buf_cls is not type(self._ptx_buffer)
            init_sess = (
                orig_session
                if (not upgraded or isinstance(orig_session, buf_cls._default_session_cls))
                else None
            )
            ptx_buf = buf_cls(
                bytearray(self._ptx_buffer.data),
                self._ptx_buffer.xor_delta,
                self._ptx_buffer.k0,
                session=init_sess,
                session_cls=buf_cls._default_session_cls if upgraded else self._ptx_buffer._session_cls,
            )
        elif self._raw_bytes is not None:
            ptx_buf = self._buffer_cls.from_encrypted(self._raw_bytes)
        elif self._file_path is not None:
            ptx_buf = self._buffer_cls.from_encrypted(read_file_bounded(self._file_path, label=".ptx file"))
        else:
            raise PtxValidationError("PtxPatchBuilder has no source")
        return self._execute_on_buffer(ptx_buf, validate=validate, orig_session=orig_session)

    def build_result(self) -> PtxPatchResult:
        """Apply queued patches in one pass, validate structure, and return a typed ``PtxPatchResult``."""
        orig_session = None
        if self._raw_bytes is not None:
            source = self._raw_bytes
            ptx_buf = self._buffer_cls.from_encrypted(source) if self._steps else None
        elif self._file_path is not None:
            source = read_file_bounded(self._file_path, label=".ptx file")
            ptx_buf = self._buffer_cls.from_encrypted(source) if self._steps else None
        elif self._ptx_buffer is not None:
            source = self._ptx_buffer.to_encrypted()
            orig_session = self._ptx_buffer._session
            buf_cls = type(self._ptx_buffer) if isinstance(self._ptx_buffer, self._buffer_cls) else self._buffer_cls
            upgraded = buf_cls is not type(self._ptx_buffer)
            init_sess = (
                orig_session
                if (not upgraded or isinstance(orig_session, buf_cls._default_session_cls))
                else None
            )
            ptx_buf = (
                buf_cls(
                    bytearray(self._ptx_buffer.data),
                    self._ptx_buffer.xor_delta,
                    self._ptx_buffer.k0,
                    session=init_sess,
                    session_cls=buf_cls._default_session_cls if upgraded else self._ptx_buffer._session_cls,
                )
                if self._steps
                else None
            )
        else:
            raise PtxValidationError("PtxPatchBuilder has no source")
        if not self._steps or ptx_buf is None:
            return PtxPatchResult(patched_bytes=source, original_bytes=source, summary=empty_patch_summary())
        out_buf, summary = self._execute_on_buffer(ptx_buf, validate=True, orig_session=orig_session)
        return PtxPatchResult(patched_bytes=out_buf.to_encrypted(), original_bytes=source, summary=summary)

    def build(self) -> tuple[bytes, PatchSummary]:
        """Apply queued patches in memory, validate structure, and return ``(patched_bytes, summary)``."""
        if not self._steps:
            if self._raw_bytes is not None:
                return self._raw_bytes, empty_patch_summary()
            if self._file_path is not None:
                return read_file_bounded(self._file_path, label=".ptx file"), empty_patch_summary()
            if self._ptx_buffer is not None:
                return self._ptx_buffer.to_encrypted(), empty_patch_summary()
            raise PtxValidationError("PtxPatchBuilder has no source")
        out_buf, summary = self.build_buffer(validate=True)
        return out_buf.to_encrypted(), summary

    def commit(self) -> tuple[bytes, PatchSummary]:
        """Atomically apply queued patches to ``file_path``, clear the queue, and return ``(original_bytes, summary)``."""
        if self._file_path is None:
            raise PtxValidationError("commit() requires PtxPatchBuilder.from_file(path); use build() for in-memory bytes")
        if not self._steps:
            return read_file_bounded(self._file_path, label=".ptx file"), empty_patch_summary()
        res = self.build_result()
        atomic_write_bytes(self._file_path, res.patched_bytes)
        self._steps.clear()
        return res.original_bytes, res.summary
