"""Behavior tests for weighted Phase 3 progress reporting across offline DAW processors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processor import StageProgress
from sessionpreplib.daw_processors.cubase import BLANK_CUBASE_INSTANCE_ID, CubaseDawProcessor
from sessionpreplib.daw_processors.dawproject import BLANK_DAWPROJECT_INSTANCE_ID, DawProjectDawProcessor
from sessionpreplib.daw_processors.logic import BLANK_LOGIC_INSTANCE_ID, LogicDawProcessor
from sessionpreplib.daw_processors.protools import BLANK_PROTOOLS_INSTANCE_ID, ProToolsDawProcessor
from sessionpreplib.daw_processors.reaper import BLANK_REAPER_INSTANCE_ID, ReaperDawProcessor
from sessionpreplib.daw_processors.studiopro import BLANK_STUDIOPRO_INSTANCE_ID, StudioProDawProcessor
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry


def _make_session_with_wavs(tmp_path: Path, folder_name: str) -> SessionContext:
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    tracks: list[TrackContext] = []
    manifest: list[TransferEntry] = []
    for idx, (stem, freq) in enumerate((("Kick", 60.0), ("Bass", 110.0), ("Vocal", 440.0))):
        wav_path = tmp_path / f"{stem}.wav"
        mono = 0.25 * np.sin(2.0 * np.pi * freq * t)
        stereo = np.column_stack((mono, mono))
        sf.write(wav_path, stereo, sr, subtype="PCM_24")
        tc = TrackContext(
            filename=wav_path.name,
            filepath=str(wav_path),
            audio_data=stereo,
            samplerate=sr,
            channels=2,
            bitdepth="24-bit",
            duration_sec=len(mono) / sr,
            total_samples=len(mono),
            subtype="PCM_24",
            status="OK",
            group=folder_name,
        )
        tracks.append(tc)
        eid = f"entry_{idx}"
        manifest.append(
            TransferEntry(
                entry_id=eid,
                output_filename=wav_path.name,
                daw_track_name=stem,
                group=folder_name,
            )
        )

    return SessionContext(
        tracks=tracks,
        output_tracks=list(tracks),
        transfer_manifest=manifest,
        project_name="ProgressTestSong",
        config={},
    )


def _assert_granular_monotonic_progress(events: list[tuple[int, int, str]]) -> None:
    assert len(events) >= 5, f"Expected >= 5 progress updates, got {events!r}"
    ratios = [cur / total for cur, total, _msg in events]
    assert all(total > 0 and 0 <= cur <= total for cur, total, _msg in events)
    assert ratios == sorted(ratios), f"Progress went backwards: {events!r}"
    assert ratios[0] < 0.25, f"First update started too late: {events[0]!r}"
    assert ratios[-1] == pytest.approx(1.0), f"Final update did not reach 100%: {events[-1]!r}"
    distinct_messages = {msg for _c, _t, msg in events if msg}
    assert len(distinct_messages) >= 4, f"Expected descriptive multi-stage labels, got {distinct_messages!r}"


def test_stage_progress_clamps_enforces_monotonicity_and_maps_sub_callbacks() -> None:
    """StageProgress keeps percentages monotonic, bounded, and forwards child callbacks."""
    seen: list[tuple[int, int, str]] = []
    sp = StageProgress(lambda c, t, m: seen.append((c, t, m)), scale=1000)
    sp.emit(-0.2, "Start")
    sp.step(0.10, 0.50, 1, 2, "Halfway")
    # Attempting to regress must hold previous high-water mark.
    sp.emit(0.15, "Stale step")
    sp.emit(float("nan"), "Ignored NaN")
    sub_zero = sp.sub_callback(0.50, 0.90, prefix="Zero: ")
    assert sub_zero is not None
    sub_zero(0, 0, "Indeterminate start")
    sub = sp.sub_callback(0.50, 0.90, prefix="SF: ")
    assert sub is not None
    sub(1, 2, "Summing bus")
    sp.emit(1.5, "Done")

    assert seen == [
        (0, 1000, "Start"),
        (300, 1000, "Halfway"),
        (300, 1000, "Stale step"),
        (500, 1000, "Zero: Indeterminate start"),
        (700, 1000, "SF: Summing bus"),
        (1000, 1000, "Done"),
    ]
    assert StageProgress(None).sub_callback(0.0, 1.0) is None


@pytest.mark.parametrize(
    ("factory", "daw_id", "suffix"),
    [
        (lambda: CubaseDawProcessor(instance_id=BLANK_CUBASE_INSTANCE_ID, is_blank_project=True), BLANK_CUBASE_INSTANCE_ID, ".cpr"),
        (lambda: StudioProDawProcessor(instance_id=BLANK_STUDIOPRO_INSTANCE_ID, is_blank_project=True), BLANK_STUDIOPRO_INSTANCE_ID, ".song"),
        (lambda: ReaperDawProcessor(instance_id=BLANK_REAPER_INSTANCE_ID, is_blank_project=True), BLANK_REAPER_INSTANCE_ID, ".rpp"),
        (lambda: DawProjectDawProcessor(is_blank_project=True), BLANK_DAWPROJECT_INSTANCE_ID, ".dawproject"),
        (lambda: ProToolsDawProcessor(is_blank_project=True), BLANK_PROTOOLS_INSTANCE_ID, ""),
        (lambda: LogicDawProcessor(is_blank_project=True), BLANK_LOGIC_INSTANCE_ID, ".logicx"),
    ],
)
def test_offline_daw_processors_emit_granular_monotonic_progress(
    tmp_path: Path, factory, daw_id: str, suffix: str,
) -> None:
    """Every offline Phase 3 DAW processor emits granular monotonic 0..100% stage progress."""
    proc = factory()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    session = _make_session_with_wavs(src_dir, "Drums")
    proc.configure(session.config)
    proc.fetch(session)
    folders = session.daw_state.get(proc.id, {}).get("folders") or []
    assert folders, f"Expected blank folders from {daw_id}"
    fid = folders[0]["id"]
    session.daw_state.setdefault(proc.id, {})["folders"] = folders
    session.daw_state[proc.id]["assignments"] = {e.entry_id: fid for e in session.transfer_manifest}
    out_path = str(out_root / f"ProgressTestSong{suffix}") if suffix else str(out_root)

    events: list[tuple[int, int, str]] = []
    results = proc.transfer(session, out_path, progress_cb=lambda c, t, m: events.append((c, t, m)))
    assert results and all(r.success for r in results), f"{daw_id} failed: {results!r}"
    _assert_granular_monotonic_progress(events)
