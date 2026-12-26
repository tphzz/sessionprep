"""Offline Pro Tools session creation runner bridging creation plans, media staging, and PTX writing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import os
from pathlib import Path
import uuid

from ptxlib.lowlevel import AudioFileWriteSpec
from ..daw_processor import StageProgress
from ..ptx import (
    OfflineAudioTrackRequest,
    OfflineClipSpec,
    OfflineFadeRequest,
    OfflineGroupRequest,
    OfflinePtxWriteRequest,
    OfflinePtxWriteResult,
    PtxPatchBuilder,
    PtxTrackStatePatch,
    write_offline_ptx_session,
)
from ..strip_silence import (
    StripPeakEnvelope,
    StripRegion,
    compute_peak_envelopes_parallel,
    compute_strip_regions_for_file,
    compute_strip_regions_from_envelope,
)
from .project_io import (
    canonical_project_path,
    cleanup_dir_safe,
    commit_project_dir_atomic,
    is_link_or_junction,
    path_lexists,
    staged_project_dir,
)
from .protools_ptx_media import (
    StagedSessionDir,
    get_volume_info,
    stage_session_audio_files,
    validate_session_name,
)
from .protools_ptx_plan import PlannedAudioTrack, ProToolsCreationPlan


@dataclass(frozen=True)
class OfflineProToolsSessionOutput:
    """Completed offline Pro Tools session creation output."""

    plan: ProToolsCreationPlan
    staged: StagedSessionDir
    write_result: OfflinePtxWriteResult
    strip_warnings: tuple[str, ...] = ()


def _unique_clip_base_name(filename: str, track_name: str, used_clip_names: set[str]) -> str:
    base_clip = Path(filename).stem
    if base_clip.lower() in used_clip_names:
        base_clip = track_name
    suffix = 2
    clip_name = base_clip
    while clip_name.lower() in used_clip_names:
        clip_name = f"{base_clip}_{suffix}"
        suffix += 1
    used_clip_names.add(clip_name.lower())
    return clip_name


def _collect_subclips_and_fades(
    pt: PlannedAudioTrack,
    sf_idx: int,
    sf_len: int,
    clip_name: str,
    regions: tuple[StripRegion, ...],
    fade_reqs: list[OfflineFadeRequest],
) -> tuple[OfflineClipSpec, ...]:
    subclips: list[OfflineClipSpec] = []
    for idx, reg in enumerate(regions, start=1):
        end_smp = min(sf_len, reg.end_sample)
        length = end_smp - reg.start_sample
        if length <= 0:
            continue
        subclips.append(
            OfflineClipSpec(
                audio_file_index=sf_idx,
                clip_base_name=f"{clip_name}-{idx:02d}",
                length_samples=length,
                timeline_start_sample=reg.start_sample,
                source_start_sample=reg.start_sample,
            )
        )
        if reg.fade_in_samples > 0:
            fade_reqs.append(OfflineFadeRequest(pt.track_name, "in", reg.start_sample, reg.fade_in_samples))
        if reg.fade_out_samples > 0:
            fade_reqs.append(
                OfflineFadeRequest(pt.track_name, "out", end_smp - reg.fade_out_samples, reg.fade_out_samples)
            )
    return tuple(subclips)


def _build_stripped_track_request(
    pt: PlannedAudioTrack,
    sf_idx: int,
    sf_dest: str | Path,
    sf_len: int,
    clip_name: str,
    fade_reqs: list[OfflineFadeRequest],
    strip_warnings: list[str],
    *,
    envelope: StripPeakEnvelope | None = None,
) -> tuple[OfflineAudioTrackRequest, bool]:
    """Return ``(track_request, has_placed_clips)`` for a Strip Silence-enabled track."""
    assert pt.strip_decision is not None
    if envelope is not None:
        res = compute_strip_regions_from_envelope(
            envelope, pt.strip_decision.params, gain_db=pt.staging.clip_gain_db,
        )
    else:
        res = compute_strip_regions_for_file(
            sf_dest, pt.strip_decision.params, gain_db=pt.staging.clip_gain_db,
        )
    if res.all_below_threshold and res.kept_whole_fallback:
        strip_warnings.append(
            f"Strip Silence: {pt.track_name!r} remained entirely below "
            f"{pt.strip_decision.params.threshold_db:.1f} dB; kept whole clip untouched."
        )
    if not res.regions:
        return (
            OfflineAudioTrackRequest(
                track_name=pt.track_name, channels=pt.channels,
                parent_folder_uuid_hex=pt.parent_folder_uuid or None,
                output_bus_name=pt.output_bus_name, color_index=pt.color_index,
            ),
            False,
        )
    if len(res.regions) == 1 and res.regions[0].start_sample == 0 and res.regions[0].end_sample == sf_len:
        return (
            OfflineAudioTrackRequest(
                track_name=pt.track_name, channels=pt.channels,
                parent_folder_uuid_hex=pt.parent_folder_uuid or None,
                output_bus_name=pt.output_bus_name, color_index=pt.color_index,
                audio_file_index=sf_idx, length_samples=sf_len, clip_base_name=clip_name,
            ),
            True,
        )
    subclips = _collect_subclips_and_fades(pt, sf_idx, sf_len, clip_name, res.regions, fade_reqs)
    return (
        OfflineAudioTrackRequest(
            track_name=pt.track_name, channels=pt.channels,
            parent_folder_uuid_hex=pt.parent_folder_uuid or None,
            output_bus_name=pt.output_bus_name, color_index=pt.color_index,
            clips=subclips, parent_clip_base_name=clip_name,
        ),
        bool(subclips),
    )


def _build_track_and_clip_gain_requests(
    plan: ProToolsCreationPlan,
    staged: StagedSessionDir,
) -> tuple[tuple[OfflineAudioTrackRequest, ...], dict[str, float], tuple[OfflineFadeRequest, ...], tuple[str, ...]]:
    file_index_by_dest = {sf.dest_path: idx for idx, sf in enumerate(staged.staged_files)}
    strip_paths: list[str] = []
    for pt in plan.tracks:
        if pt.strip_decision is not None and pt.strip_decision.enabled:
            sf = staged.lookup(pt.source_filepath)
            if sf is not None:
                strip_paths.append(str(sf.dest_path))
    envelopes = compute_peak_envelopes_parallel(strip_paths) if strip_paths else {}

    track_reqs: list[OfflineAudioTrackRequest] = []
    clip_gains: dict[str, float] = {}
    fade_reqs: list[OfflineFadeRequest] = []
    strip_warnings: list[str] = []
    used_clip_names: set[str] = set()
    for pt in plan.tracks:
        sf = staged.lookup(pt.source_filepath)
        if sf is None:
            raise RuntimeError(f"Staged audio file missing for {pt.track_name!r}: {pt.source_filepath}")
        clip_name = _unique_clip_base_name(sf.filename, pt.track_name, used_clip_names)
        sf_idx = file_index_by_dest[sf.dest_path]
        if pt.strip_decision is not None and pt.strip_decision.enabled:
            treq, has_clips = _build_stripped_track_request(
                pt, sf_idx, sf.dest_path, sf.length_samples, clip_name, fade_reqs, strip_warnings,
                envelope=envelopes.get(str(sf.dest_path)),
            )
        else:
            treq = OfflineAudioTrackRequest(
                track_name=pt.track_name,
                channels=pt.channels,
                parent_folder_uuid_hex=pt.parent_folder_uuid or None,
                output_bus_name=pt.output_bus_name,
                audio_file_index=sf_idx,
                length_samples=sf.length_samples,
                clip_base_name=clip_name,
                color_index=pt.color_index,
            )
            has_clips = True
        track_reqs.append(treq)
        if has_clips and abs(pt.staging.clip_gain_db) >= 0.05:
            clip_gains[pt.track_name] = round(pt.staging.clip_gain_db, 1)
    return tuple(track_reqs), clip_gains, tuple(fade_reqs), tuple(strip_warnings)


def _build_expand_track_states(
    expand_folder_names: tuple[str, ...],
    delete_names: tuple[str, ...],
) -> dict[str, PtxTrackStatePatch]:
    delete_lc = {name.lower() for name in delete_names}
    seen_lc: set[str] = set()
    states: dict[str, PtxTrackStatePatch] = {}
    for folder_name in expand_folder_names:
        key_lc = folder_name.lower()
        if key_lc in delete_lc or key_lc in seen_lc:
            continue
        seen_lc.add(key_lc)
        states[folder_name] = PtxTrackStatePatch(is_folder_open=True)
    return states


def _build_write_request(
    plan: ProToolsCreationPlan,
    staged: StagedSessionDir,
    *,
    final_session_dir: Path | None = None,
) -> tuple[OfflinePtxWriteRequest, tuple[str, ...]]:
    audio_files = tuple(
        AudioFileWriteSpec(
            filename=sf.filename,
            sample_rate=sf.sample_rate,
            channels=sf.channels,
            bit_depth=sf.bit_depth,
            length_samples=sf.length_samples,
            file_id8=sf.file_id8,
            smpte_umid32=sf.smpte_umid32,
            filetime_u64=sf.filetime_u64,
        )
        for sf in staged.staged_files
    )
    track_reqs, clip_gains, fade_reqs, strip_warnings = _build_track_and_clip_gain_requests(plan, staged)
    delete_names = tuple(
        [t.name for t in plan.cleanup_plan.empty_folders]
        + [t.name for t in plan.cleanup_plan.unused_vcas]
        + [t.name for t in plan.cleanup_plan.orphaned_auxes]
    )
    group_reqs = tuple(
        OfflineGroupRequest(
            name=ga.group_name,
            action="create" if ga.op == "add" else "add_members",
            member_tracks=tuple(ga.member_tracks),
            vca_track=ga.vca_track,
            group_type=ga.group_type,
        )
        for ga in plan.group_actions
        if ga.op in ("add", "modify")
    )
    track_states = _build_expand_track_states(plan.expand_folder_names, delete_names)
    vol_serial, vol_label = get_volume_info(staged.session_dir)
    embedded_session_dir = final_session_dir if final_session_dir is not None else staged.session_dir
    return (
        OfflinePtxWriteRequest(
            ptxt_path=Path(plan.ptxt_path),
            output_ptx_path=staged.ptx_path,
            session_dir=embedded_session_dir,
            sample_rate=staged.spec.sample_rate,
            bit_depth=staged.spec.bit_depth,
            audio_files=audio_files,
            tracks=track_reqs,
            delete_track_names=delete_names,
            clip_gains_db=clip_gains,
            slot_a_trims_db={},
            slot_a_trim_plugin=plan.trim_plugin,
            allow_donorless_trim_synthesis=plan.allow_donorless_trim_synthesis,
            track_volumes_db=dict(plan.recommended_faders_db),
            track_states=track_states,
            fades=fade_reqs,
            group_requests=group_reqs,
            volume_serial_u32=vol_serial,
            volume_label=vol_label,
            active_window="Edit",
            edit_scroll_y=0,
        ),
        strip_warnings,
    )


def _apply_offline_slot_a_trims(plan: ProToolsCreationPlan, ptx_path: Path, write_result: OfflinePtxWriteResult) -> None:
    if not plan.recommended_slot_a_trims_db and not plan.replace_slot_a_trim_tracks:
        return
    with PtxPatchBuilder.from_file(ptx_path) as builder:
        for rep_track in plan.replace_slot_a_trim_tracks:
            builder.remove_insert(rep_track, "A")
        if plan.recommended_slot_a_trims_db:
            builder.set_slot_a_trim_gains(
                dict(plan.recommended_slot_a_trims_db),
                activate_if_inactive=True,
                unbypass_if_bypassed=True,
                allow_auto_insert=True,
                preferred_plugin_id=plan.trim_plugin,
                allow_donorless_synthesis=plan.allow_donorless_trim_synthesis,
            )
        _orig, trim_summary = builder.commit()
    write_result.patch_summary["slot_a_trims"].update(trim_summary.get("slot_a_trims", {}))
    if trim_summary.get("inserts"):
        write_result.patch_summary["inserts"].extend(trim_summary["inserts"])


def _remap_staged_to_final(staged: StagedSessionDir, final_session_dir: Path) -> StagedSessionDir:
    final_audio_dir = final_session_dir / "Audio Files"
    remapped_files = tuple(replace(sf, dest_path=str(final_audio_dir / sf.filename)) for sf in staged.staged_files)
    by_norm = {k: replace(sf, dest_path=str(final_audio_dir / sf.filename)) for k, sf in staged.by_source_norm.items()}
    return StagedSessionDir(
        session_dir=final_session_dir,
        audio_files_dir=final_audio_dir,
        ptx_path=final_session_dir / staged.ptx_path.name,
        spec=staged.spec,
        staged_files=remapped_files,
        by_source_norm=by_norm,
    )


def _write_and_publish_ptx(
    plan: ProToolsCreationPlan,
    req: OfflinePtxWriteRequest,
    staged_dir: Path,
    staged_ptx: Path,
    final_session_dir: Path,
    *,
    replace_existing: bool,
) -> OfflinePtxWriteResult:
    """Write ``.ptx``, apply Slot A trims, and publish *staged_dir* atomically.

    When overwriting a live symlink/junction, parks the link aside before ``write_offline_ptx_session``
    so embedded ``0x1004`` audio paths resolve to *final_session_dir* rather than the old link target.
    """
    link_backup: Path | None = None
    if replace_existing and is_link_or_junction(final_session_dir):
        link_backup = final_session_dir.with_name(
            f".{final_session_dir.name}.sp_old_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        )
        cleanup_dir_safe(link_backup)
        try:
            os.replace(final_session_dir, link_backup)
        except PermissionError as exc:
            raise PermissionError(
                f"Cannot replace existing Pro Tools project folder '{final_session_dir}' because one or more "
                "files inside it are open in another application (such as your DAW). "
                "Close the project and try again."
            ) from exc
    try:
        write_result = write_offline_ptx_session(req)
        _apply_offline_slot_a_trims(plan, staged_ptx, write_result)
        commit_project_dir_atomic(
            staged_dir,
            final_session_dir,
            replace_existing=replace_existing if link_backup is None else False,
            daw_label="Pro Tools",
        )
    except BaseException:
        if link_backup is not None and path_lexists(link_backup) and not path_lexists(final_session_dir):
            try:
                os.replace(link_backup, final_session_dir)
            except OSError:
                pass
        raise
    if link_backup is not None and path_lexists(link_backup):
        try:
            cleanup_dir_safe(link_backup)
        except OSError:
            pass
    return write_result


def execute_offline_ptx_creation(
    plan: ProToolsCreationPlan,
    project_dir: str | Path,
    *,
    replace_existing: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> OfflineProToolsSessionOutput:
    """Stage audio media and write a complete ``.ptx`` session offline with atomic publish/rollback."""
    clean_name = validate_session_name(plan.session_name)
    parent = Path(project_dir)
    if not parent.is_dir():
        raise FileNotFoundError(f"Pro Tools project directory does not exist: {parent}")
    final_session_dir = parent / clean_name
    if not replace_existing and path_lexists(final_session_dir):
        raise FileExistsError(f"Output Pro Tools project already exists: {final_session_dir}")

    progress = StageProgress(progress_cb)
    progress.emit(0.02, f"Staging {len(plan.source_audio_paths)} audio files\u2026")
    with staged_project_dir(final_session_dir) as staged_dir:
        staged = stage_session_audio_files(
            project_dir, clean_name, plan.source_audio_paths, plan.audio_spec,
            progress_cb=progress.sub_callback(0.05, 0.60),
            staging_dir=staged_dir,
        )
        progress.emit(0.64, "Preparing tracks and Strip Silence clips\u2026")
        canonical_final = canonical_project_path(final_session_dir)
        req, strip_warnings = _build_write_request(plan, staged, final_session_dir=canonical_final)
        progress.emit(0.80, f"Writing {staged.ptx_path.name}\u2026")
        write_result = _write_and_publish_ptx(
            plan, req, staged_dir, staged.ptx_path, final_session_dir,
            replace_existing=replace_existing,
        )
        final_staged = _remap_staged_to_final(staged, final_session_dir)
        write_result = replace(write_result, ptx_path=final_staged.ptx_path)
        progress.emit(1.0, f"Saved {final_staged.ptx_path.name}")
    return OfflineProToolsSessionOutput(
        plan=plan, staged=final_staged, write_result=write_result, strip_warnings=strip_warnings,
    )
