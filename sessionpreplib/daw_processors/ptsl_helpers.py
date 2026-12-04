"""Generic, reusable PTSL helper functions.

Stateless functions that wrap individual Pro Tools Scripting Library
(PTSL) commands.  They operate on a connected py-ptsl ``Engine`` and
plain Python data — no knowledge of SessionContext, DawProcessor, or
transfer phases.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any
from uuid import uuid4

import logging

from sessionpreplib.log import dbg

log = logging.getLogger(__name__)

# Private PTSL volume breakpoint writes are temporarily disabled.
VOLUME_AUTOMATION_ENABLED = False

PTSL_COMMAND_ID_FALLBACKS: dict[str, int] = {
    # Core & Pro Tools 2025.06 subclip / edit additions.
    "CId_Clear": 23,
    "CId_SelectTracksByName": 73,
    "CId_SetTimelineSelection": 81,
    "CId_SetMainCounterFormat": 100,
    "CId_GetMainCounterFormat": 102,
    "CId_SpotClipsByID": 124,
    "CId_CreateAudioClips": 127,
    # Pro Tools 2025.10 additions.
    "CId_CreateSignalPath": 146,
    "CId_SetTrackMainOutputAssignments": 147,
    "CId_SetTrackColor": 153,
    "CId_GetTrackPlaylists": 154,
    "CId_SetTrackTimebase": 155,
    "CId_GetColorPalette": 156,
    "CId_DeleteTracks": 157,
    "CId_WriteSelectedTranscriptionToJSONFile": 159,
    # Pro Tools 2026.04 additions.
    "CId_SetTrackHeight": 160,
    "CId_ClearTrackMainOutputAssignments": 161,
    "CId_ShowRendererWindow": 162,
    "CId_GetRendererOutSignalPath": 163,
    "CId_DeleteSignalPaths": 164,
    "CId_GetTrackMainOutputAssignments": 165,
}


def command_id(command: int | str) -> int:
    """Resolve a PTSL command name or numeric ID to an integer enum value.

    Newer Pro Tools servers accept the numeric command ID in the request
    header even when the installed py-ptsl generated enum wrapper is stale.
    The fallback IDs are sourced from the current PTSL changelog/proto.
    """
    if isinstance(command, int):
        return command
    if not isinstance(command, str):
        raise TypeError(f"PTSL command must be int or str, got {type(command)!r}")

    from ptsl import PTSL_pb2 as pt

    try:
        return int(getattr(pt.CommandId, command))
    except AttributeError:
        pass

    try:
        return PTSL_COMMAND_ID_FALLBACKS[command]
    except KeyError as exc:
        raise ValueError(
            f"Unknown PTSL command {command!r}; update "
            "PTSL_COMMAND_ID_FALLBACKS from the current PTSL proto if this "
            "command is newer than py-ptsl."
        ) from exc


# ── Low-level request / response ─────────────────────────────────────

def run_command(engine, command, body: dict,
                batch_job_id: str | None = None,
                progress: int = 0) -> dict | None:
    """Send a PTSL command, optionally within a batch job.

    py-ptsl's ``Client._send_sync_request`` does not populate the
    ``versioned_request_header_json`` field required for batch job
    headers, so this helper constructs the ``Request`` protobuf
    directly and talks to ``raw_client``.

    Args:
        engine: A connected py-ptsl ``Engine`` instance.
        command: PTSL ``CommandId`` enum value, raw numeric ID, or command
            name string. Newer command names can be resolved through
            ``PTSL_COMMAND_ID_FALLBACKS`` when py-ptsl is stale.
        body: Request body dict (will be JSON-serialised).
        batch_job_id: If set, includes the batch job header.
        progress: Batch job progress percentage (0-100).

    Returns:
        Parsed response dict, or ``None`` for empty responses.

    Raises:
        RuntimeError: On ``Failed`` or unexpected response status.
    """
    from ptsl import PTSL_pb2 as pt
    from google.protobuf import json_format

    resolved_command_id = command_id(command)
    header_kwargs: dict[str, Any] = {
        "task_id": "",
        "session_id": engine.client.session_id,
        "command": resolved_command_id,
        "version": 2025,
        "version_minor": 10,
        "version_revision": 0,
    }
    if batch_job_id is not None:
        header_kwargs["versioned_request_header_json"] = json.dumps(
            {"batch_job_header": {"id": batch_job_id,
                                  "progress": progress}})

    request = pt.Request(
        header=pt.RequestHeader(**header_kwargs),
        request_body_json=json.dumps(body),
    )
    response = engine.client.raw_client.SendGrpcRequest(request)

    if response.header.status == pt.Failed:
        err_json = response.response_error_json
        try:
            err_obj = json_format.Parse(err_json, pt.ResponseError())
            errors = list(err_obj.errors)
            if errors:
                e = errors[0]
                msg = (f"ErrType {e.command_error_type}: "
                       f"{pt.CommandErrorType.Name(e.command_error_type)}"
                       f" ({e.command_error_message})")
            else:
                msg = err_json
        except Exception:
            msg = err_json
        raise RuntimeError(msg)

    if response.header.status == pt.Completed:
        if len(response.response_body_json) > 0:
            return json.loads(response.response_body_json)
        return None

    status_name = pt.TaskStatus.Name(response.header.status)
    raise RuntimeError(
        f"Unexpected response status {response.header.status} "
        f"({status_name})")


# ── Response helpers ─────────────────────────────────────────────────

def extract_clip_ids(resp: dict) -> list[str]:
    """Extract all clip IDs from a CId_ImportAudioToClipList response.

    Stereo files produce two clip IDs (L + R); mono files produce one.
    All must be passed to CId_SpotClipsByID for correct placement.

    Expected path:
      resp['file_list'][0]['destination_file_list'][0]['clip_id_list']
    """
    try:
        ids = resp['file_list'][0]['destination_file_list'][0][
            'clip_id_list']
        if not ids:
            raise ValueError("clip_id_list is empty")
        return list(ids)
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise RuntimeError(
            f"Failed to extract clip_ids from import response: {resp}"
        ) from e


def extract_track_id(resp: dict) -> str:
    """Extract the track ID from a CId_CreateNewTracks response.

    Expected path: resp['created_track_ids'][0]
    """
    try:
        return resp['created_track_ids'][0]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(
            f"Failed to extract track_id from create response: {resp}"
        ) from e

def extract_track_name(resp: dict, fallback: str = "") -> str:
    """Extract the created track name from a CId_CreateNewTracks response."""
    try:
        return resp['created_track_names'][0] or fallback
    except (KeyError, IndexError, TypeError):
        return fallback


def extract_created_track(resp: dict, fallback_name: str = "") -> tuple[str, str]:
    """Extract the created track ID and display name from a create response."""
    return extract_track_id(resp), extract_track_name(resp, fallback_name)


# ── Session queries ──────────────────────────────────────────────────

def _only_no_open_session(error) -> bool:
    from ptsl import PTSL_pb2 as pt
    return bool(error.error_responses) and all(
        item.command_error_type == pt.PT_NoOpenedSession for item in error.error_responses)


def is_session_open(engine) -> bool:
    """Return False only when Pro Tools explicitly reports that no session is open."""
    from ptsl.errors import CommandError
    try:
        name = engine.session_name()
    except CommandError as exc:
        if _only_no_open_session(exc):
            return False
        raise
    if not name:
        raise RuntimeError("Pro Tools returned an empty session name. Cannot verify the open session.")
    return True


def session_matches_path(engine, expected_path: str) -> bool:
    """Check ownership before saving or closing a session created by a transfer."""
    from ptsl.errors import CommandError

    try:
        current_path = engine.session_path()
    except CommandError as exc:
        if not _only_no_open_session(exc):
            raise
        return False
    if not current_path:
        return False
    if os.path.normcase(os.path.abspath(current_path)) == os.path.normcase(os.path.abspath(expected_path)):
        return True
    try:
        return os.path.samefile(current_path, expected_path)
    except OSError:
        return False

def wait_for_host_ready(engine, timeout: float = 25.0, sleep_time: float = 0.5) -> bool:
    """
    Poll the Pro Tools HostReadyCheck endpoint.
    Returns True if the host is ready, False if the timeout is reached.
    """
    import time
    from ptsl import ops

    dbg(f"PTSL HostReadyCheck polling start: timeout={timeout:.1f}s sleep={sleep_time:.2f}s")
    start_time = time.time()
    attempt = 0
    last_log_second = -1
    while time.time() - start_time < timeout:
        attempt += 1
        op = ops.HostReadyCheck()
        try:
            # We run the operation directly through the client so we can inspect the response
            engine.client.run(op)
            if op.response and getattr(op.response, "is_host_ready", False):
                dbg(
                    "PTSL HostReadyCheck ready: "
                    f"attempt={attempt} elapsed={time.time() - start_time:.1f}s"
                )
                return True
        except Exception as exc:
            # Ignore temporary gRPC errors, timeout, or parsing failures while waking up
            elapsed = time.time() - start_time
            elapsed_second = int(elapsed)
            if elapsed_second != last_log_second and elapsed_second % 5 == 0:
                dbg(
                    "PTSL HostReadyCheck temporary failure: "
                    f"attempt={attempt} elapsed={elapsed:.1f}s error={exc}"
                )
                last_log_second = elapsed_second

        time.sleep(sleep_time)

    dbg(
        "PTSL HostReadyCheck timed out: "
        f"attempts={attempt} elapsed={time.time() - start_time:.1f}s timeout={timeout:.1f}s"
    )
    return False

def get_color_palette(engine, target: str = "CPTarget_Tracks") -> list[str]:
    """Fetch the Pro Tools color palette.  Returns ``[]`` on failure."""
    try:
        resp = run_command(
            engine, "CId_GetColorPalette",
            {"color_palette_target": target})
        return (resp or {}).get("color_list", [])
    except Exception:
        return []


def get_selected_track_names(engine) -> list[str]:
    """Return names of explicitly selected tracks in Pro Tools.

    Only returns tracks the user directly selected (``SetExplicitly``),
    not implicit children of selected folders (``SetImplicitly``).
    """
    from ptsl import PTSL_pb2 as pt
    resp = run_command(engine, pt.CommandId.CId_GetTrackList,
                       {"pagination_request": {"limit": 0, "offset": 0}})
    return [track["name"] for track in (resp or {}).get("track_list", [])
            if track.get("track_attributes", {}).get("is_selected") in ("SetExplicitly", "TAState_SetExplicitly")]


def deselect_all_tracks(
    engine,
    *,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> None:
    """Clear all track selections in the open Pro Tools session via ``CId_SelectTracksByName``."""
    run_command(
        engine,
        "CId_SelectTracksByName",
        {"track_names": [], "selection_mode": "SM_Replace"},
        batch_job_id=batch_job_id,
        progress=progress,
    )


def get_session_audio_dir(engine) -> str:
    """Return the session's ``Audio Files`` folder path."""
    session_ptx = engine.session_path()
    return os.path.join(os.path.dirname(session_ptx), "Audio Files")


# ── Session lifecycle ────────────────────────────────────────────────

def create_session_from_template(  # pylint: disable=too-many-positional-arguments
    engine, session_name: str, session_location: str,
    template_group: str, template_name: str,
    sample_rate: str = "SR_48000",
    bit_depth: str = "Bit24",
    timeout: float = 60.0,
) -> None:
    """Create a new Pro Tools session from a template.

    Paths use native OS separators. CId_CreateSession automatically opens the session.
    """
    from ptsl import PTSL_pb2 as pt

    location = os.path.abspath(session_location)
    if not session_name or session_name in (".", "..") or any(char in session_name for char in "/\\:"):
        raise ValueError("Choose a Pro Tools project name without path separators.")
    session_dir = os.path.join(location, session_name)
    session_path = os.path.join(session_dir, f"{session_name}.ptx")
    if os.path.lexists(session_dir):
        raise RuntimeError(f"The Pro Tools project directory already exists at '{session_dir}'. Choose a different project name.")
    write_probe = os.path.join(location, f".sessionprep-write-{uuid4().hex}")
    try:
        os.makedirs(location, exist_ok=True)
        # tempfile.mkdtemp can retry PermissionError on Windows when os.access
        # says the directory is writable even though its ACL denies new folders.
        os.mkdir(write_probe)
        os.rmdir(write_probe)
    except OSError as exc:
        raise RuntimeError(
            f"The Pro Tools session directory '{location}' is not writable. "
            "Choose a writable directory in Preferences or Phase 2."
        ) from exc

    body = {
        "session_name": session_name,
        "session_location": location,
        "create_from_template": True,
        "template_group": template_group,
        "template_name": template_name,
        "file_type": "FT_WAVE",
        "sample_rate": sample_rate,
        "bit_depth": bit_depth,
        "input_output_settings": "IO_StereoMix",
        "is_interleaved": True,
        "is_cloud_project": False,
    }

    dbg(
        "PTSL create_session_from_template start: "
        f"name={session_name!r}, location={location!r}, "
        f"template={template_group!r}/{template_name!r}, "
        f"sample_rate={sample_rate!r}, bit_depth={bit_depth!r}, timeout={timeout:.1f}s"
    )

    # 1. Create the session (Pro Tools automatically opens it as well)
    run_command(engine, pt.CommandId.CId_CreateSession, body)
    dbg(f"PTSL CId_CreateSession returned for {session_name!r}")
    _wait_for_session_file(session_path, template_group, template_name, timeout)


def _wait_for_session_file(session_path: str, template_group: str, template_name: str, timeout: float) -> None:
    """Wait until Pro Tools writes the PTX document on disk."""
    import time

    dbg(f"Waiting for Pro Tools session file: {session_path!r}")
    start_time = time.monotonic()
    last_log_second = -1
    while time.monotonic() - start_time < timeout:
        if os.path.isfile(session_path):
            dbg(f"Pro Tools session file appeared: elapsed={time.monotonic() - start_time:.1f}s path={session_path!r}")
            return
        elapsed = time.monotonic() - start_time
        elapsed_second = int(elapsed)
        if elapsed_second != last_log_second and elapsed_second % 5 == 0:
            dbg(f"Still waiting for Pro Tools session file: elapsed={elapsed:.1f}s timeout={timeout:.1f}s path={session_path!r}")
            last_log_second = elapsed_second
        time.sleep(0.5)

    elapsed = time.monotonic() - start_time
    dbg(f"Timed out waiting for Pro Tools session file: elapsed={elapsed:.1f}s timeout={timeout:.1f}s path={session_path!r}")
    raise RuntimeError(
        f"Pro Tools failed to create the session at '{session_path}' within {timeout:g} seconds. "
        f"Check the destination and template '{template_group} / {template_name}' in Pro Tools."
    )

def close_session(engine, save_on_close: bool = False, delay: float = 0.5) -> None:
    """Close the current Pro Tools session."""
    from ptsl import PTSL_pb2 as pt
    import time
    run_command(engine, pt.CommandId.CId_CloseSession, {"save_on_close": save_on_close})
    # Give the host a breather to physically close the document
    time.sleep(delay)


def save_session(engine) -> None:
    """Save the current Pro Tools session without closing it."""
    from ptsl import PTSL_pb2 as pt
    run_command(engine, pt.CommandId.CId_SaveSession, {})


# ── Batch job lifecycle ──────────────────────────────────────────────

def create_batch_job(engine, name: str, description: str,
                     timeout: int = 30000) -> str | None:
    """Create a PTSL batch job.  Returns the job ID, or ``None``."""
    from ptsl import PTSL_pb2 as pt
    try:
        resp = run_command(
            engine, pt.CommandId.CId_CreateBatchJob,
            {"job": {
                "name": name,
                "description": description,
                "timeout": timeout,
                "is_cancelable": True,
                "cancel_on_failure": False,
            }})
        job_id = (resp or {}).get("id")
        log.debug(f"Batch job created: {job_id}")
        return job_id
    except Exception as exc:
        log.debug(f"Batch job creation failed: {exc}")
        return None


def complete_batch_job(engine, batch_job_id: str) -> None:
    """Complete a PTSL batch job."""
    from ptsl import PTSL_pb2 as pt
    run_command(engine, pt.CommandId.CId_CompleteBatchJob, {"id": batch_job_id})
    log.debug("Batch job completed")


def cancel_batch_job(engine, batch_job_id: str) -> None:
    """Cancel a PTSL batch job (silent on failure)."""
    from ptsl import PTSL_pb2 as pt
    try:
        run_command(engine, pt.CommandId.CId_CancelBatchJob,
                    {"id": batch_job_id})
    except Exception:
        pass


# ── Audio import ─────────────────────────────────────────────────────

def batch_import_audio(
    engine, filepaths: list[str],
    batch_job_id: str | None = None, progress: int = 0,
) -> dict | None:
    """Import audio files into the clip list.

    Calls ``CId_ImportAudioToClipList`` with the given file paths.
    Returns the raw response dict (caller parses clip IDs).
    """
    from ptsl import PTSL_pb2 as pt
    log.debug(f"batch_import_audio: {len(filepaths)} files")
    return run_command(
        engine, pt.CommandId.CId_ImportAudioToClipList,
        {"file_list": filepaths},
        batch_job_id=batch_job_id, progress=progress)


# ── Track operations ─────────────────────────────────────────────────

def create_track_with_name(  # pylint: disable=too-many-positional-arguments
    engine, name: str, track_format: str,
    track_type: str = "TT_Audio",
    timebase: str = "TTB_Samples",
    folder_name: str | None = None,
    batch_job_id: str | None = None, progress: int = 0,
    insertion_point_track_name: str | None = None,
    insertion_point_position: str | None = None,
) -> tuple[str, str]:
    """Create a new track and return ``(track_id, created_track_name)``.

    When *folder_name* is given the track is inserted as the last child
    of that folder.  Explicit insertion point arguments can override this
    for order-sensitive workflows.
    """
    from ptsl import PTSL_pb2 as pt
    body: dict[str, Any] = {
        "number_of_tracks": 1,
        "track_name": name,
        "track_format": track_format,
        "track_type": track_type,
        "track_timebase": timebase,
    }
    if insertion_point_track_name is not None:
        body["insertion_point_track_name"] = insertion_point_track_name
        body["insertion_point_position"] = (
            insertion_point_position or "TIPoint_Last"
        )
    elif folder_name is not None:
        body["insertion_point_track_name"] = folder_name
        body["insertion_point_position"] = "TIPoint_Last"
    resp = run_command(
        engine, pt.CommandId.CId_CreateNewTracks, body,
        batch_job_id=batch_job_id, progress=progress)
    return extract_created_track(resp or {}, name)


def create_track(  # pylint: disable=too-many-positional-arguments
    engine, name: str, track_format: str,
    track_type: str = "TT_Audio",
    timebase: str = "TTB_Samples",
    folder_name: str | None = None,
    batch_job_id: str | None = None, progress: int = 0,
    insertion_point_track_name: str | None = None,
    insertion_point_position: str | None = None,
) -> str:
    """Create a new track and return its track ID.

    When *folder_name* is given the track is inserted as the last child
    of that folder.  Explicit insertion point arguments can override this
    for order-sensitive workflows.
    """
    track_id, _ = create_track_with_name(
        engine,
        name,
        track_format,
        track_type=track_type,
        timebase=timebase,
        folder_name=folder_name,
        batch_job_id=batch_job_id,
        progress=progress,
        insertion_point_track_name=insertion_point_track_name,
        insertion_point_position=insertion_point_position,
    )
    return track_id


def spot_clips(
    engine, clip_ids: list[str], track_id: str,
    batch_job_id: str | None = None, progress: int = 0,
    start_sample: int = 0,
) -> None:
    """Spot clips on a track at *start_sample* (default sample 0)."""
    run_command(
        engine, "CId_SpotClipsByID",
        {
            "src_clips": clip_ids,
            "dst_track_id": track_id,
            "dst_location_data": {
                "location_type": "SLType_Start",
                "location": {
                    "location": str(int(start_sample)),
                    "time_type": "TLType_Samples",
                },
            },
        },
        batch_job_id=batch_job_id, progress=progress)


def create_audio_clips(
    engine,
    file_id: str | list[str] | tuple[str, ...],
    regions: list[tuple[int, int]],
    *,
    base_name: str,
    channels: int,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> list[list[str]]:
    """Create non-destructive mono/stereo subclips via ``CId_CreateAudioClips`` (PT >= 2025.06)."""
    if channels not in (1, 2):
        raise ValueError(f"Unsupported channel count for CId_CreateAudioClips: {channels}")
    file_ids = [file_id] if isinstance(file_id, str) else [str(f) for f in file_id if f]
    if not file_ids:
        raise ValueError("Missing destination file_id for CId_CreateAudioClips")
    fmt = "SFormat_Stereo" if channels == 2 else "SFormat_Mono"
    multi_mono = len(file_ids) == channels and channels > 1
    clip_list = []
    for idx, (start_smp, end_smp) in enumerate(regions, start=1):
        clip_info = [
            {
                "file_id": file_ids[ch_i] if multi_mono else file_ids[0],
                "src_start_point": {"position": int(start_smp), "time_type": "BTType_Samples"},
                "src_end_point": {"position": int(end_smp), "time_type": "BTType_Samples"},
                "src_channel": {"index": 0 if multi_mono else ch_i},
            }
            for ch_i in range(channels)
        ]
        clip_list.append({
            "name": f"{base_name}-{idx:02d}",
            "channel_format": fmt,
            "clip_info": clip_info,
        })
    resp = run_command(
        engine, "CId_CreateAudioClips", {"clip_list": clip_list},
        batch_job_id=batch_job_id, progress=progress,
    )
    return [list(item.get("clip_ids") or ()) for item in (resp or {}).get("clip_list", ())]


def clear_silent_gaps_fallback(
    engine,
    track_name: str,
    regions: list[tuple[int, int]],
    total_samples: int,
    *,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> None:
    """Fallback for Pro Tools < 2025.06: switch counter to Samples, select track, and Clear gaps."""
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for start_smp, end_smp in regions:
        if start_smp > cursor:
            gaps.append((cursor, start_smp))
        cursor = max(cursor, end_smp)
    if cursor < total_samples:
        gaps.append((cursor, total_samples))
    if not gaps:
        return
    prev_setting: str | None = None
    prev_type: str | None = None
    try:
        cur_resp = run_command(engine, "CId_GetMainCounterFormat", {}, batch_job_id=batch_job_id, progress=progress)
        prev_setting = (cur_resp or {}).get("current_setting")
        prev_type = (cur_resp or {}).get("current_type")
    except Exception:
        prev_setting = None
        prev_type = None
    run_command(
        engine, "CId_SetMainCounterFormat", {"time_scale": "Samples"},
        batch_job_id=batch_job_id, progress=progress,
    )
    try:
        run_command(
            engine, "CId_SelectTracksByName",
            {"track_names": [track_name], "selection_mode": "SM_Replace"},
            batch_job_id=batch_job_id, progress=progress,
        )
        for gap_start, gap_end in gaps:
            run_command(
                engine, "CId_SetTimelineSelection",
                {"in_time": str(int(gap_start)), "out_time": str(int(gap_end))},
                batch_job_id=batch_job_id, progress=progress,
            )
            run_command(engine, "CId_Clear", {}, batch_job_id=batch_job_id, progress=progress)
    finally:
        restore_body: dict[str, Any] | None = None
        if prev_setting and prev_setting not in ("Samples", "TOOptions_Samples"):
            restore_body = {"time_scale": prev_setting}
        elif prev_type and prev_type != "TLType_Samples":
            restore_body = {"location_type": prev_type}
        if restore_body is not None:
            try:
                run_command(
                    engine, "CId_SetMainCounterFormat", restore_body,
                    batch_job_id=batch_job_id, progress=progress,
                )
            except Exception:
                pass


def colorize_tracks(
    engine, track_names: list[str], color_index: int,
    batch_job_id: str | None = None, progress: int = 0,
) -> None:
    """Set the color of one or more tracks by palette index."""
    from ptsl import PTSL_pb2 as pt
    run_command(
        engine, pt.CommandId.CId_SetTrackColor,
        {"track_names": track_names, "color_index": color_index},
        batch_job_id=batch_job_id, progress=progress)


# ── IMPORTANT: How PTSL fader control works ──────────────────────────
#
# Pro Tools 2025.10 introduced CId_SetTrackControlBreakpoints (command
# 150) which writes AUTOMATION BREAKPOINTS, not live fader positions.
#
# Key behaviours discovered through empirical testing:
#
#   1. The command writes automation data into the track's volume
#      automation lane.  A single breakpoint at sample 0 effectively
#      sets a flat automation value across the entire timeline.
#
#   2. Faders do NOT visually move when the command is issued.  They
#      only snap to the written value when the TRANSPORT PLAYS and
#      Pro Tools reads the automation.  This is expected behaviour,
#      not a bug.
#
#   3. The value is ACTUAL dB (empirically verified 2025-03-03).
#      Despite the proto documentation claiming a -1.0 to +1.0 range
#      for TCType_Volume, testing confirms that the float value maps
#      directly to dB.  No transfer function is needed.
#        +12.0  →  +12 dB  (fader fully up)
#          0.0  →    0 dB  (unity gain)
#         -6.0  →   -6 dB
#        -18.0  →  -18 dB  (SessionPrep target RMS)
#        -80.0  →  -80 dB  (near silence)
#      The proto's -1.0/+1.0 range likely applies only to pan, mute,
#      LFE, and plugin parameter controls — not volume.
#
#   4. Both track_id (GUID string) and track_name (display name) are
#      accepted for track identification.  Either field can be used,
#      the proto defines them as alternatives.
#
#   5. The command can be wrapped in a batch job (CId_CreateBatchJob /
#      CId_CompleteBatchJob) which shows a modal progress dialog in
#      Pro Tools and blocks user interaction during the operation.
#
#   6. As of Pro Tools 2025.12, only TCType_Volume (and sends) work.
#      TCType_Pan, TCType_Mute, TCType_Lfe, TCType_PluginParameter
#      return "Not yet implemented" from the server.
#
# Reference: PTSL SDK 2025.10 documentation, Chapter 3 (Batch Jobs)
#            and SetTrackControlBreakpointsRequestBody in PTSL.proto.
# ─────────────────────────────────────────────────────────────────────


def set_track_volume(
    engine, track_id: str, volume_db: float,
    batch_job_id: str | None = None, progress: int = 0,
) -> None:
    """Set a track's fader volume via automation breakpoint (by track_id).

    Writes a single automation breakpoint at sample 0 using
    ``CId_SetTrackControlBreakpoints`` with ``TCType_Volume`` on
    ``TSId_MainOut``.

    .. important::

        This writes **automation data**, not a live fader position.
        The fader only visually moves when the transport plays and
        Pro Tools reads the automation.

    Args:
        track_id:     Pro Tools track GUID, e.g.
                      ``"{00000000-2a000000-eead9701-ea871516}"``.
        volume_db:    Fader value in **actual dB**.  Pro Tools range is
                      roughly ``-inf`` to ``+12.0``.  E.g. ``0.0`` = unity,
                      ``-6.0`` = −6 dB, ``+12.0`` = fader fully up.
        batch_job_id: Optional batch job ID (from ``create_batch_job``).
        progress:     Batch job progress percentage (0–100).

    Introduced in Pro Tools 2025.10. The host must allow the private
    volume automation command for this connection.
    """
    from ptsl import PTSL_pb2 as pt
    log.debug(f"set_track_volume: id={track_id}, value={volume_db}")
    try:
        run_command(
            engine, pt.CommandId.CId_SetTrackControlBreakpoints,
            {
                "track_id": track_id,
                "control_id": {
                    "section": "TSId_MainOut",
                    "control_type": "TCType_Volume",
                },
                "breakpoints": [{
                    "time": {
                        "location": "0",
                        "time_type": "TLType_Samples",
                    },
                    "value": volume_db,
                }]
            },
            batch_job_id=batch_job_id, progress=progress)
    except Exception as e:
        log.debug(f"Error in set_track_volume ({track_id}, {volume_db}): {e}")
        raise


def set_track_volume_by_trackname(
    engine, track_name: str, volume: float,
    batch_job_id: str | None = None, progress: int = 0,
) -> None:
    """Set a track's fader volume via automation breakpoint (by track_name).

    Identical to :func:`set_track_volume` but identifies the track by
    its display name instead of its GUID.  See that function's docstring
    for full details on behaviour, value range, and caveats.

    Args:
        track_name:   Pro Tools track display name, e.g. ``"Audio 1"``.
        volume:       Fader value in **actual dB** (see :func:`set_track_volume`).
        batch_job_id: Optional batch job ID (from ``create_batch_job``).
        progress:     Batch job progress percentage (0–100).

    Introduced in Pro Tools 2025.10. The host must allow the private
    volume automation command for this connection.
    """
    from ptsl import PTSL_pb2 as pt
    log.debug(f"set_track_volume_by_trackname: name={track_name}, value={volume}")
    try:
        run_command(
            engine, pt.CommandId.CId_SetTrackControlBreakpoints,
            {
                "track_name": track_name,
                "control_id": {
                    "section": "TSId_MainOut",
                    "control_type": "TCType_Volume",
                },
                "breakpoints": [{
                    "time": {
                        "location": "0",
                        "time_type": "TLType_Samples",
                    },
                    "value": volume,
                }]
            },
            batch_job_id=batch_job_id, progress=progress)
    except Exception as e:
        log.debug(f"Error in set_track_volume_by_trackname ({track_name}, {volume}): {e}")
        raise


# ── Color helpers ────────────────────────────────────────────────────


def parse_argb(argb: str) -> tuple[int, int, int]:
    """Parse '#ffRRGGBB' ARGB hex string to (R, G, B) ints."""
    h = argb.lstrip("#")
    if len(h) == 8:
        return int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16)
    if len(h) == 6:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 128, 128, 128


def srgb_to_linear(c: float) -> float:
    """Convert sRGB channel [0..1] to linear."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def rgb_to_lab(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Convert sRGB (0-255) to CIE L*a*b* (D65 illuminant)."""
    rl = srgb_to_linear(r / 255.0)
    gl = srgb_to_linear(g / 255.0)
    bl = srgb_to_linear(b / 255.0)
    x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047
    y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883

    def f(t: float) -> float:
        if t > 0.008856:
            return t ** (1.0 / 3.0)
        return 7.787 * t + 16.0 / 116.0

    L = 116.0 * f(y) - 16.0
    a = 500.0 * (f(x) - f(y))
    b_ = 200.0 * (f(y) - f(z))
    return L, a, b_


def closest_palette_index(
    target_argb: str,
    palette: list[str],
) -> int | None:
    """Find the palette index whose colour is perceptually closest.

    Uses CIE L*a*b* Euclidean distance.  Returns ``None`` if palette
    is empty.
    """
    if not palette:
        return None
    tr, tg, tb = parse_argb(target_argb)
    tL, ta, tb_ = rgb_to_lab(tr, tg, tb)
    best_idx = 0
    best_dist = float("inf")
    for idx, entry in enumerate(palette):
        pr, pg, pb = parse_argb(entry)
        pL, pa, pb2 = rgb_to_lab(pr, pg, pb)
        dist = math.sqrt((tL - pL) ** 2 + (ta - pa) ** 2 + (tb_ - pb2) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


# ── Track color ──────────────────────────────────────────────────────


def set_track_color(
    engine,
    color_index: int,
    track_names: list[str] | None = None,
    track_ids: list[str] | None = None,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> dict | None:
    """Set the color of one or more tracks by palette index.

    Either *track_names* or *track_ids* must be provided.
    Returns the raw response dict.
    """
    body: dict[str, Any] = {"color_index": color_index}
    if track_names:
        body["track_names"] = track_names
    if track_ids:
        body["track_ids"] = track_ids
    return run_command(
        engine, "CId_SetTrackColor", body,
        batch_job_id=batch_job_id, progress=progress)


def set_track_height(
    engine,
    height: str,
    track_names: list[str] | None = None,
    track_ids: list[str] | None = None,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> dict | None:
    """Set the edit/mix window height for one or more tracks."""
    body: dict[str, Any] = {"height": height}
    if track_names:
        body["track_names"] = track_names
    if track_ids:
        body["track_ids"] = track_ids
    return run_command(
        engine, "CId_SetTrackHeight", body,
        batch_job_id=batch_job_id, progress=progress)


def set_track_main_output_assignments(
    engine,
    signalpath_ids: list[str],
    track_names: list[str] | None = None,
    track_ids: list[str] | None = None,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> dict | None:
    """Set one or more tracks' main output paths to signal path IDs."""
    body: dict[str, Any] = {"signalpath_ids": signalpath_ids}
    if track_names:
        body["track_names"] = track_names
    if track_ids:
        body["track_ids"] = track_ids
    return run_command(
        engine, "CId_SetTrackMainOutputAssignments", body,
        batch_job_id=batch_job_id, progress=progress)


def get_track_main_output_assignments(
    engine,
    track_ids: list[str],
    batch_job_id: str | None = None,
    progress: int = 0,
) -> list[str]:
    """Return signal path IDs assigned to the track's main output.

    ``CId_GetTrackMainOutputAssignments`` was added in PTSL 2026.04 and may
    not be present in older py-ptsl generated enum wrappers.
    """
    resp = run_command(
        engine, "CId_GetTrackMainOutputAssignments",
        {"track_ids": track_ids},
        batch_job_id=batch_job_id, progress=progress)
    return list((resp or {}).get("signalpath_ids", []))


def open_session(engine, session_path: str) -> None:
    """Open an existing Pro Tools ``.ptx`` session via ``CId_OpenSession``."""
    run_command(engine, "CId_OpenSession", {"session_path": os.path.abspath(session_path)})


def delete_tracks(
    engine,
    *,
    track_ids: list[str] | None = None,
    track_names: list[str] | None = None,
    keep_folder_members: bool = True,
    keep_alternate_playlists: bool = False,
    coalesce_automation: bool = False,
    batch_job_id: str | None = None,
    progress: int = 0,
) -> int:
    """Delete tracks via ``CId_DeleteTracks`` (PTSL 2025.10+) and return ``success_count``."""
    body: dict[str, Any] = {
        "delete_track_behavior_options": {
            "keep_folder_members": keep_folder_members,
            "keep_alternate_playlists": keep_alternate_playlists,
            "coalesce_automation": coalesce_automation,
        },
    }
    if track_ids:
        body["track_ids"] = list(track_ids)
    if track_names:
        body["track_names"] = list(track_names)
    if not body.get("track_ids") and not body.get("track_names"):
        return 0
    resp = run_command(
        engine, "CId_DeleteTracks", body,
        batch_job_id=batch_job_id, progress=progress,
    )
    return int((resp or {}).get("success_count", 0))


_NON_OUTPUT_TRACK_TYPES = frozenset({
    "TType_Vca", "Vca", "TT_Vca",
    "TType_BasicFolder", "BasicFolder", "TT_BasicFolder",
    "TType_Master", "Master", "TT_Master",
    "TType_Tempo", "TType_Markers", "TType_Meter",
    "TType_KeySignature", "TType_ChordSymbols",
    "TType_Midi", "Midi", "TT_Midi",
    "TType_Video", "Video", "TT_Video",
})


def _live_track_attr(track: Any, field: str, default: str = "") -> str:
    if isinstance(track, dict):
        return str(track.get(field, default) or default)
    return str(getattr(track, field, default) or default)


def calibrate_signalpath_base(
    engine,
    ptx: Any,
    live_tracks: list[Any],
) -> tuple[int, int, list[str]]:
    """Calibrate ``live_signalpath_id == hex(base + ptx_0x2603_index)`` via consensus voting.

    Returns ``(base_int, verified_track_count, warnings)``.
    Raises ``RuntimeError`` if no routed tracks can be matched between PTSL and ``ptx``.
    """
    ptx_by_uuid = {t.uuid_braced.lower(): t for t in ptx.tracks if t.uuid_braced}
    votes: dict[int, list[str]] = {}
    for lt in live_tracks:
        track_id = _live_track_attr(lt, "id")
        track_name = _live_track_attr(lt, "name")
        ptx_track = ptx_by_uuid.get(track_id.lower())
        if (
            ptx_track is None
            or ptx_track.track_type in _NON_OUTPUT_TRACK_TYPES
            or ptx_track.main_output is None
            or ptx_track.main_output.ptsl_index is None
        ):
            continue
        try:
            sp_ids = get_track_main_output_assignments(engine, [track_id])
        except Exception:
            continue
        if len(sp_ids) != 1 or not isinstance(sp_ids[0], str):
            continue
        try:
            live_int = int(sp_ids[0], 16)
        except (ValueError, TypeError):
            continue
        cand_base = live_int - ptx_track.main_output.ptsl_index
        if cand_base < 0:
            continue
        votes.setdefault(cand_base, []).append(track_name)

    if not votes:
        raise RuntimeError(
            "Could not calibrate PTSL signalpath base: no routed tracks matched between live PTSL and .ptx."
        )
    max_votes = max(len(tracks) for tracks in votes.values())
    top_bases = [base for base, tracks in votes.items() if len(tracks) == max_votes]
    if len(top_bases) > 1:
        raise RuntimeError(
            f"Ambiguous PTSL signalpath base calibration: tied consensus across {[hex(b) for b in top_bases]}."
        )
    best_base = top_bases[0]
    agreed = votes[best_base]
    warnings = [
        f"{len(tracks)} track(s) ({tracks[:4]}) disagree with consensus base {hex(best_base)} (got {hex(base)})."
        for base, tracks in votes.items()
        if base != best_base
    ]
    return best_base, len(agreed), warnings
