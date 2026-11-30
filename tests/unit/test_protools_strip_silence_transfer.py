"""Unit tests for Pro Tools Strip Silence transfer (Offline .ptx + Live PTSL + legacy group migration)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.daw_processors import ptsl_helpers as ptslh
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor, _rescale_strip_result
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.ptx import PtxSession
from sessionpreplib.strip_silence import (
    STRIP_ALL_SILENT_KEEP_WHOLE,
    STRIP_ALL_SILENT_SKIP_EMPTY,
    STRIP_OVERRIDE_CUSTOM,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_FORCE_ON,
    STRIP_SCOPE_GROUP_OPT_IN,
    StripRegion,
    StripSilenceResult,
)
from sessionprepgui.settings import normalize_group_entries
from tests.unit.test_ptx_writer import _build_clean_template_ptxt


def _write_burst_wav(
    path: Path, sr: int = 48000, channels: int = 1, bursts: tuple[tuple[float, float], ...] = ((0.5, 0.8), (3.0, 3.3))
) -> Path:
    total = int(5.0 * sr)
    t = np.arange(total, dtype=np.float64) / sr
    sig = np.zeros(total, dtype=np.float32)
    for s0, s1 in bursts:
        i0, i1 = int(s0 * sr), int(s1 * sr)
        sig[i0:i1] = (0.35 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])).astype(np.float32)
    data = sig if channels == 1 else np.column_stack([sig, sig * 0.8])
    sf.write(str(path), data, sr, format="WAV", subtype="PCM_24")
    return path


def _make_track_ctx(path: Path, *, group: str, channels: int = 1, gain_db: float = 3.0) -> TrackContext:
    info = sf.info(str(path))
    tc = TrackContext(
        filename=path.name, filepath=str(path), audio_data=None,
        samplerate=int(info.samplerate), channels=channels, total_samples=int(info.frames),
        bitdepth="PCM_24", subtype="PCM_24", duration_sec=float(info.duration),
        group=group, status="OK",
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", gain_db=gain_db, classification="Transient", method="Peak",
    )
    return tc


def _build_offline_fixture(tmp_path: Path) -> tuple[Path, ProToolsDawProcessor, SessionContext]:
    ptxt_path = tmp_path / "tpl.ptxt"
    ptxt_path.write_bytes(_build_clean_template_ptxt())
    proj_dir = tmp_path / "Projects"
    proj_dir.mkdir()

    t_snare = _make_track_ctx(_write_burst_wav(tmp_path / "Snare_Top.wav", channels=1), group="Snare", channels=1, gain_db=4.0)
    t_room = _make_track_ctx(_write_burst_wav(tmp_path / "Room_Amb.wav", channels=2), group="Room", channels=2, gain_db=-2.0)
    t_silent = _make_track_ctx(_write_burst_wav(tmp_path / "Quiet_Vox.wav", channels=1, bursts=()), group="VOX", channels=1, gain_db=0.0)

    tpl_ptx = PtxSession.from_file(ptxt_path)
    kik_folder, vox_folder = tpl_ptx.track_by_name("KIK"), tpl_ptx.track_by_name("VOX")
    assert kik_folder is not None and vox_folder is not None

    dp = ProToolsDawProcessor(instance_index=0, instance_name="tpl", instance_ptxt_path=str(ptxt_path))
    session = SessionContext(
        tracks=[t_snare, t_room, t_silent],
        project_name="StripMix",
        output_tracks=[t_snare, t_room, t_silent],
        transfer_manifest=[
            TransferEntry(entry_id="e_snare", output_filename=t_snare.filename, daw_track_name="Snare_Top", group="Snare"),
            TransferEntry(entry_id="e_room", output_filename=t_room.filename, daw_track_name="Room_Amb", group="Room"),
            TransferEntry(entry_id="e_silent", output_filename=t_silent.filename, daw_track_name="Quiet_Vox", group="VOX"),
        ],
        config={"gui": {"groups": [
            {"name": "Snare", "strip_silence": True},
            {"name": "Room", "strip_silence": False},
            {"name": "VOX", "strip_silence": True},
        ], "colors": []}},
        daw_state={dp.id: {
            "folders": [{"id": kik_folder.uuid_braced, "name": "KIK"}, {"id": vox_folder.uuid_braced, "name": "VOX"}],
            "assignments": {"e_snare": kik_folder.uuid_braced, "e_room": kik_folder.uuid_braced, "e_silent": vox_folder.uuid_braced},
            "strip_overrides": {"e_room": {"mode": STRIP_OVERRIDE_FORCE_ON}},
        }},
    )
    return proj_dir, dp, session


def test_offline_ptx_transfer_keep_whole_group_opt_in_and_force_on(tmp_path: Path):
    proj_dir, dp, session = _build_offline_fixture(tmp_path)
    dp.configure({
        "protools_enabled": True, "protools_transfer_backend": "offline_ptx",
        "protools_project_dir": str(proj_dir), "protools_strip_scope": STRIP_SCOPE_GROUP_OPT_IN,
        "protools_strip_threshold_db": -60.0, "protools_strip_min_duration_ms": 1500,
        "protools_strip_start_pad_ms": 25, "protools_strip_end_pad_ms": 100,
        "protools_strip_micro_fade_ms": 3.0, "protools_strip_all_silent_policy": STRIP_ALL_SILENT_KEEP_WHOLE,
        "protools_stage_bus_faders": False,
    })
    results = dp.transfer(session, str(proj_dir))
    assert all(r.success for r in results), [r.error for r in results if not r.success]

    out_ptx = PtxSession.from_file(proj_dir / "StripMix" / "StripMix.ptx")
    snare_trk = out_ptx.track_by_name("Snare_Top")
    room_trk = out_ptx.track_by_name("Room_Amb")
    silent_trk = out_ptx.track_by_name("Quiet_Vox")
    assert snare_trk is not None and room_trk is not None and silent_trk is not None
    assert len(snare_trk.clips) == 2
    assert all(out_ptx.clips[pl.clip_index].gain_db == pytest.approx(4.0, abs=0.1) for pl in snare_trk.clips)
    assert len(room_trk.clips) == 4
    assert len(silent_trk.clips) == 1
    assert len(out_ptx.fades) > 0


def test_offline_ptx_transfer_skip_empty_force_off_and_custom(tmp_path: Path):
    proj_dir, dp, session = _build_offline_fixture(tmp_path)
    dp.configure({
        "protools_enabled": True, "protools_transfer_backend": "offline_ptx",
        "protools_project_dir": str(proj_dir), "protools_strip_scope": STRIP_SCOPE_GROUP_OPT_IN,
        "protools_strip_all_silent_policy": STRIP_ALL_SILENT_SKIP_EMPTY, "protools_stage_bus_faders": False,
    })
    session.project_name = "StripMixSkip"
    session.daw_state[dp.id]["strip_overrides"] = {
        "e_snare": {"mode": STRIP_OVERRIDE_FORCE_OFF},
        "e_room": {"mode": STRIP_OVERRIDE_CUSTOM, "params": {"threshold_db": -50.0, "min_duration_ms": 1000}},
    }
    res = dp.transfer(session, str(proj_dir))
    assert all(r.success for r in res), [r.error for r in res if not r.success]
    out_ptx = PtxSession.from_file(proj_dir / "StripMixSkip" / "StripMixSkip.ptx")
    assert len(out_ptx.track_by_name("Snare_Top").clips) == 1
    assert len(out_ptx.track_by_name("Room_Amb").clips) == 4
    assert len(out_ptx.track_by_name("Quiet_Vox").clips) == 0


def test_live_ptsl_create_audio_clips_and_pre_2025_06_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snare_wav = _write_burst_wav(tmp_path / "Snare_Live.wav", channels=1)
    t_snare = _make_track_ctx(snare_wav, group="Snare", channels=1, gain_db=0.0)
    dp = ProToolsDawProcessor(instance_index=0, instance_name="tpl")
    dp.configure({
        "protools_enabled": True, "protools_transfer_backend": "ptsl_hybrid",
        "protools_strip_scope": STRIP_SCOPE_GROUP_OPT_IN, "protools_strip_threshold_db": -60.0,
        "protools_strip_min_duration_ms": 1500,
    })
    session = SessionContext(
        tracks=[t_snare], project_name="LiveStrip", output_tracks=[t_snare],
        transfer_manifest=[TransferEntry(entry_id="e1", output_filename=snare_wav.name, daw_track_name="Snare_Live", group="Snare")],
        config={"gui": {"groups": [{"name": "Snare", "strip_silence": True}], "colors": []}},
        daw_state={dp.id: {"folders": [{"id": "f1", "name": "KIK"}], "assignments": {"e1": "f1"}}},
    )
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(ptslh, "create_audio_clips", lambda _e, fid, regs, **kw: (calls.append(("create", (fid, len(regs)))), [[f"sub_{i}"] for i in range(len(regs))])[1])
    monkeypatch.setattr(ptslh, "spot_clips", lambda _e, cids, tid, *, start_sample=0, **_kw: calls.append(("spot", (list(cids), tid, start_sample))))

    staging = dp._ordered_transfer_work(session, session.daw_state[dp.id], lambda *_a, **_k: None)[1][0][1]
    fades: list[Any] = []
    strip_res = dp._compute_live_strip_result(session, "e1", "Snare", staging, src_sr=48000, session_sr=48000)
    assert strip_res is not None and len(strip_res.regions) == 2

    # 1. PT >= 2025.06 path
    from sessionpreplib.daw_processors.protools import _LiveSpotItem

    spot_item = _LiveSpotItem("Snare_Live", "tid_1", t_snare, ["whole_1"], ["file_uuid_1"])
    dp._spot_one_live_track(object(), spot_item, strip_res, "bj1", 50, fades)
    assert calls[0] == ("create", (["file_uuid_1"], 2))
    assert [c[0] for c in calls[1:]] == ["spot", "spot"]
    assert len(fades) > 0

    # 2. PT < 2025.06 fallback path: switches main counter to Samples, selects via run_command (batch_job_id), omits location_type
    calls.clear()
    fades.clear()
    monkeypatch.setattr(ptslh, "create_audio_clips", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("PT_UnsupportedCommand")))

    def _fake_run(_eng, cmd, body, **kw):
        calls.append((str(cmd), body, kw.get("batch_job_id")))
        return {"current_setting": "BarsBeats"} if cmd == "CId_GetMainCounterFormat" else {}

    monkeypatch.setattr(ptslh, "run_command", _fake_run)
    dp._spot_one_live_track(object(), spot_item, strip_res, "bj1", 50, fades)
    assert calls[0] == ("spot", (["whole_1"], "tid_1", 0))
    assert ("CId_SetMainCounterFormat", {"time_scale": "Samples"}, "bj1") in calls
    assert ("CId_SelectTracksByName", {"track_names": ["Snare_Live"], "selection_mode": "SM_Replace"}, "bj1") in calls
    sel_calls = [c for c in calls if c[0] == "CId_SetTimelineSelection"]
    assert len(sel_calls) == 3 and all("location_type" not in c[1] for c in sel_calls)
    assert ("CId_SetMainCounterFormat", {"time_scale": "BarsBeats"}, "bj1") in calls

    # Also verify PT >= 2025.06 current_type restores via location_type
    calls.clear()
    monkeypatch.setattr(
        ptslh,
        "run_command",
        lambda _e, cmd, body, **kw: (
            calls.append((str(cmd), body)),
            {"current_type": "TLType_BarsBeats"} if cmd == "CId_GetMainCounterFormat" else {},
        )[1],
    )
    ptslh.clear_silent_gaps_fallback(object(), "Snare_Live", [(100, 200)], 400, batch_job_id="bj1")
    assert ("CId_SetMainCounterFormat", {"location_type": "TLType_BarsBeats"}) in calls


def test_live_ptsl_mixed_sample_rate_rescale():
    orig = StripSilenceResult(
        regions=(StripRegion(44100, 88200, fade_in_samples=132, fade_out_samples=132),),
        total_samples=220500, kept_samples=44100, stripped_ratio=0.8,
        all_below_threshold=False, kept_whole_fallback=False,
    )
    scaled = _rescale_strip_result(orig, 44100, 48000)
    assert scaled.total_samples == 240000
    assert scaled.regions[0].start_sample == 48000
    assert scaled.regions[0].end_sample == 96000
    assert scaled.regions[0].fade_in_samples == 144


def test_legacy_group_migration_backfills_conservative_strip_silence_defaults():
    legacy = [
        {"name": "Kick", "color": "Guardsman Red", "gain_linked": True},
        {"name": "Room", "color": "Purple", "gain_linked": False},
        {"name": "MyCustomLegacy", "color": "Java", "gain_linked": False},
        {"name": "ExplicitOn", "color": "Java", "gain_linked": False, "strip_silence": True},
    ]
    migrated = normalize_group_entries(legacy)
    by_name = {g["name"]: g["strip_silence"] for g in migrated}
    assert by_name == {"Kick": True, "Room": False, "MyCustomLegacy": False, "ExplicitOn": True}


def test_live_ptsl_deselect_all_tracks_helper_and_parallel_envelopes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sessionpreplib.strip_silence import compute_peak_envelope_for_file, compute_peak_envelopes_parallel

    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(ptslh, "run_command", lambda _e, cmd, body, **_kw: calls.append((str(cmd), body)))
    ptslh.deselect_all_tracks(object())
    assert calls == [("CId_SelectTracksByName", {"track_names": [], "selection_mode": "SM_Replace"})]

    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    _write_burst_wav(wav_a, channels=1)
    _write_burst_wav(wav_b, channels=2)
    par = compute_peak_envelopes_parallel([wav_a, wav_b, wav_a])
    assert set(par.keys()) == {str(wav_a), str(wav_b)}
    for p in (wav_a, wav_b):
        seq = compute_peak_envelope_for_file(p)
        np.testing.assert_array_equal(par[str(p)].block_peaks_linear, seq.block_peaks_linear)

    # Error isolation: corrupt file is skipped cleanly when ignore_errors=True.
    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"not a wav file")
    isolated = compute_peak_envelopes_parallel([wav_a, bad_wav, wav_b], ignore_errors=True)
    assert set(isolated.keys()) == {str(wav_a), str(wav_b)}
