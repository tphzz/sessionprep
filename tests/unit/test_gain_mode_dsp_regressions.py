"""Regression tests for Q2 DSP safety, container promotion, end-to-end Off mode,
and Phase 2 -> Phase 3 stale traceability invariants.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from qt_helpers import dispose_window
from sessionprepgui import settings
from sessionprepgui.detail.report import render_fader_table_html
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionpreplib.audio import load_track
from sessionpreplib.config import default_config
from sessionpreplib.daw_processor import resolve_transfer_audio, track_has_baked_gain
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.detectors import default_detectors
from sessionpreplib.gain_staging import apply_group_gains, sync_output_track_gain_state
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    SessionContext,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors import default_processors
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.repairs import RepairRecipe, render_corrected
from sessionpreplib.reports import generate_report, save_json
from sessionpreplib.signal_flow.math import (
    GAIN_MODE_CLIP_AND_FADER,
    resolve_track_staging,
)
from sessionpreplib.signal_flow.models import (
    PROTOOLS_GAIN_LIMITS,
    MixerSession,
    MixerTrack,
)
from sessionpreplib.signal_flow.solver import build_signal_flow
from sessionpreplib.strip_silence import STRIP_REF_POST_GAIN, StripSilenceParams
from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_legacy_baked_wav_cannot_leak_gain_in_off_mode(tmp_path) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    src_path = tmp_path / "Vocal.wav"
    sf.write(src_path, 0.05 * np.sin(2 * np.pi * 200 * t), sr, subtype="PCM_24")
    trk = load_track(str(src_path))
    config = default_config()
    session = SessionContext([trk], config)
    pipeline = Pipeline(default_detectors(), default_processors(), config, max_workers=1)
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    pipeline.prepare(session, str(tmp_path / "prepared"), bake_gain=True)
    out = session.output_tracks[0]
    assert track_has_baked_gain(out)

    # Switching to Off must never silently route the +11 dB baked WAV at 0.0 dB.
    session.set_gain_staging_mode(GAIN_STAGING_OFF)
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
    sync_output_track_gain_state(session)

    # Without active repairs, automatic routing falls back to verified dry source (0.0 dB).
    plan = resolve_track_staging(session, out, GAIN_MODE_CLIP_AND_FADER)
    assert Path(plan.filepath) == src_path
    assert plan.clip_gain_db == 0.0 and plan.fader_db == 0.0 and plan.baked_gain_db == 0.0
    np.testing.assert_allclose(sf.read(plan.filepath)[0], trk.audio_data, atol=1e-7)

    # With explicit _use_processed=True (including legacy empty applied_processors) or active repairs, Off fails closed.
    session.config["_use_processed"] = True
    with pytest.raises(ValueError, match="baked gain"):
        resolve_transfer_audio(session, out)
    out.applied_processors = []
    out.prepared_fader_db = -8.0
    with pytest.raises(ValueError, match="baked gain"):
        resolve_transfer_audio(session, out)
    session.config.pop("_use_processed")
    trk.repair_recipe = RepairRecipe(dc_remove=True)
    out.repair_recipe = RepairRecipe(dc_remove=True)
    out.applied_processors = ["dc_remove", "bimodal_normalize"]
    with pytest.raises(ValueError, match="baked gain"):
        resolve_transfer_audio(session, out)


def test_linked_group_apply_respects_allow_disk_reload_false(tmp_path, monkeypatch) -> None:
    import sessionpreplib.processors.peak_capped_rms as pcr

    sr = 48000
    t = np.arange(sr) / sr
    tracks = []
    for name, amp in (("KickA.wav", 0.55), ("KickB.wav", 0.60)):
        p = tmp_path / name
        sf.write(p, amp * np.sin(2 * np.pi * 100 * t), sr, subtype="PCM_24")
        tr = load_track(str(p))
        tr.group = "Drums"
        tracks.append(tr)
    proc = PeakCappedRmsProcessor()
    proc.configure({})
    session = SessionContext(tracks, default_config(), processors=[proc])
    for tr in tracks:
        tr.processor_results[proc.id] = proc.process(tr)
        tr.audio_data = None
        tr.processor_results[proc.id].data.pop("source_true_peak_db", None)
    tracks[0].manual_gain_db = 0.0
    tracks[1].manual_gain_db = 1.0

    reloads: list[str] = []
    monkeypatch.setattr(pcr, "load_track", lambda path, *a, **kw: reloads.append(str(path)))
    apply_group_gains(
        session, linked_groups={"Drums"}, headroom_db=8.0, anchor=None, allow_disk_reload=False,
    )
    assert reloads == []


def test_execute_and_reports_record_zero_gain_in_off_mode_with_manual_override(tmp_path) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    src_path = tmp_path / "Tone.wav"
    sig = 0.1 * np.sin(2 * np.pi * 440 * t)
    sf.write(src_path, sig, sr, subtype="FLOAT")
    trk = load_track(str(src_path))
    trk.manual_gain_db = 6.0
    config = default_config()
    session = SessionContext([trk], config, gain_staging_mode=GAIN_STAGING_OFF)
    pipeline = Pipeline(default_detectors(), default_processors(), config, max_workers=1)
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    out_dir = tmp_path / "exec_out"
    pipeline.execute(session, str(out_dir))

    written, _ = sf.read(out_dir / "Tone.wav")
    np.testing.assert_allclose(written, sig, atol=1e-6)
    receipt = session.execution_receipts.executed_files["Tone.wav"]
    assert receipt["gain_db"] == 0.0 and receipt["fader_db"] == 0.0

    report_txt = tmp_path / "report.txt"
    report_json = tmp_path / "report.json"
    generate_report(session, config, str(report_txt), [])
    save_json(session, config, str(report_json), [])
    data = json.loads(report_json.read_text(encoding="utf-8"))
    t_entry = data["tracks"][0]["processing"]
    assert t_entry["gain_applied_db"] == 0.0
    assert t_entry["planned_gain_db"] == 0.0
    assert t_entry["fader_db"] == 0.0


def test_sync_output_gain_preserves_unity_fader_and_multi_source_and_clean_fader_zero(tmp_path) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    p_clean = tmp_path / "Clean.wav"
    p_bias = tmp_path / "Bias.wav"
    p_left = tmp_path / "Left.wav"
    p_right = tmp_path / "Right.wav"
    sf.write(p_clean, 0.1 * np.sin(2 * np.pi * 440 * t), sr, subtype="PCM_24")
    sf.write(p_bias, 0.08 + 0.1 * np.sin(2 * np.pi * 200 * t), sr, subtype="PCM_24")
    sf.write(p_left, 0.05 * np.sin(2 * np.pi * 300 * t), sr, subtype="PCM_24")
    sf.write(p_right, 0.25 * np.sin(2 * np.pi * 500 * t), sr, subtype="PCM_24")

    tracks = [load_track(str(p)) for p in (p_clean, p_bias, p_left, p_right)]
    tracks[1].repair_overrides = {"dc_remove": True}
    topo = TopologyMapping([
        TopologyEntry("Clean.wav", 1, [TopologySource("Clean.wav", [ChannelRoute(0, 0)])]),
        TopologyEntry("Bias.wav", 1, [TopologySource("Bias.wav", [ChannelRoute(0, 0)])]),
        TopologyEntry(
            "Stereo.wav",
            2,
            [
                TopologySource("Left.wav", [ChannelRoute(0, 0)]),
                TopologySource("Right.wav", [ChannelRoute(0, 1)]),
            ],
        ),
    ])
    config = default_config()
    session = SessionContext(tracks, config, topology=topo)
    pipeline = Pipeline(default_detectors(), default_processors(), config, max_workers=1)
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    pipeline.prepare(session, str(tmp_path / "prepared"))

    out_map = {ot.filename: ot for ot in session.output_tracks}
    # Untouched Clean.wav must have 0.0 dB TransferAudio.fader_db and 0.0 dB prepared_fader_db.
    clean_media = resolve_transfer_audio(session, out_map["Clean.wav"])
    assert clean_media.fader_db == 0.0
    assert resolve_track_staging(session, out_map["Clean.wav"], GAIN_MODE_CLIP_AND_FADER).prepared_fader_db == 0.0

    # Round-trip Preserve Mix -> Unity -> Preserve Mix must keep unity prepared_fader_db == 0.0
    # and report zero multi_source_conflict on unity-gain routed Stereo.wav.
    for mode in (GAIN_STAGING_UNITY, GAIN_STAGING_OFF, GAIN_STAGING_PRESERVE_MIX):
        session.set_gain_staging_mode(mode)
        apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None, allow_disk_reload=False)
        conflict = sync_output_track_gain_state(session)
        assert conflict is False
        assert out_map["Bias.wav"].prepared_fader_db == 0.0
        assert resolve_transfer_audio(session, out_map["Bias.wav"]).fader_db == 0.0


def test_error_and_silent_tracks_stay_visible_and_fader_table_shows_off_in_off_mode(tmp_path) -> None:
    sr = 48000
    p_nan = tmp_path / "NaN.wav"
    p_sil = tmp_path / "Silent.wav"
    p_ok = tmp_path / "Ok.wav"
    sf.write(p_nan, np.array([0.1, np.nan, 0.2], dtype=np.float64), sr, subtype="FLOAT")
    sf.write(p_sil, np.zeros(sr), sr, subtype="PCM_24")
    sf.write(p_ok, 0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr), sr, subtype="PCM_24")

    tracks = [load_track(str(p)) for p in (p_nan, p_sil, p_ok)]
    proc = PeakCappedRmsProcessor()
    proc.configure({})
    session = SessionContext(tracks, default_config(), processors=[proc], gain_staging_mode=GAIN_STAGING_OFF)
    pipeline = Pipeline(default_detectors(), [proc], session.config, max_workers=1)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    tracks[0].processor_results[proc.id] = proc.process(tracks[0])
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)

    html_nan = proc.render_html(tracks[0].processor_results[proc.id], tracks[0], show_balance_toggle=True)
    html_sil = proc.render_html(tracks[1].processor_results[proc.id], tracks[1], show_balance_toggle=True)
    html_ok = proc.render_html(tracks[2].processor_results[proc.id], tracks[2], show_balance_toggle=True)
    assert "Error" in html_nan and "Gain Staging: Off" not in html_nan
    assert "Silent" in html_sil and "Gain Staging: Off" not in html_sil
    assert "Gain Staging: Off" in html_ok

    fader_html = render_fader_table_html(session)
    assert ">Off<" in fader_html
    assert ">Silent<" in fader_html


@pytest.mark.parametrize(
    ("ext", "fmt", "subtype"),
    [
        (".wav", "WAV", "PCM_16"),
        (".wav", "WAV", "PCM_24"),
        (".wav", "WAV", "ULAW"),
        (".wav", "WAV", "ALAW"),
        (".wav", "WAV", "IMA_ADPCM"),
        (".wav", "WAV", "MS_ADPCM"),
        (".aif", "AIFF", "PCM_16"),
        (".aiff", "AIFF", "PCM_24"),
    ],
)
def test_unity_prepare_promotes_overshoot_across_wav_aif_aiff_and_encoded_subtypes(
    tmp_path, ext, fmt, subtype
) -> None:
    sr = 48000
    step = np.full(sr, -0.875)
    step[sr // 2 :] = 0.75
    src_path = tmp_path / f"Hot{ext}"
    sf.write(src_path, step, sr, format=fmt, subtype=subtype)
    trk = load_track(str(src_path))
    trk.repair_overrides = {"dc_remove": True}
    config = default_config()
    session = SessionContext([trk], config)
    pipeline = Pipeline(default_detectors(), default_processors(), config, max_workers=1)
    pipeline.plan(session)

    out_dir = tmp_path / "prepared"
    pipeline.prepare(session, str(out_dir))
    assert session.prepare_state == "ready", session.config.get("_prepare_errors")
    out = session.output_tracks[0]
    assert out.subtype == "FLOAT"
    assert out.bitdepth == "32-bit Float"
    info = sf.info(out.processed_filepath)
    assert info.subtype == "FLOAT"
    expected = render_corrected(trk.audio_data, sr, trk.repair_recipe)
    np.testing.assert_allclose(sf.read(out.processed_filepath)[0], expected, atol=1e-5)


def test_unity_prepare_fails_closed_for_flac_overshoot_nan_and_float32_max(tmp_path) -> None:
    sr = 48000
    step = np.full(sr, -0.875)
    step[sr // 2 :] = 0.75
    flac_path = tmp_path / "Hot.flac"
    sf.write(flac_path, step, sr, format="FLAC", subtype="PCM_16")
    trk_flac = load_track(str(flac_path))
    trk_flac.repair_recipe = RepairRecipe(dc_remove=True)
    session_flac = SessionContext([trk_flac], {})
    Pipeline([]).prepare(session_flac, str(tmp_path / "prep_flac"))
    assert session_flac.prepare_state != "ready"
    assert session_flac.config["_prepare_errors"]

    # Non-finite and > float32.max (on fixed-point promotion to FLOAT) must fail closed even on .wav.
    huge = float(np.finfo(np.float32).max) * 2.0
    for name, arr, subtype in [
        ("Nan.wav", np.array([0.1, np.nan, 0.2]), "DOUBLE"),
        ("Huge.wav", np.array([huge, -huge]), "PCM_16"),
    ]:
        p = tmp_path / name
        sf.write(p, arr, sr, subtype="DOUBLE")
        tr = load_track(str(p))
        tr.subtype = subtype
        tr.repair_recipe = RepairRecipe(dc_remove=True)
        sess = SessionContext([tr], {})
        Pipeline([]).prepare(sess, str(tmp_path / f"prep_{name}"))
        assert sess.prepare_state != "ready"
        assert sess.config["_prepare_errors"]


def test_orphan_prepared_ignored_missing_applied_rejected_and_rerouted_not_baked(tmp_path) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    src = tmp_path / "Src.wav"
    orphan = tmp_path / "OldPrepared.wav"
    sf.write(src, 0.1 * np.sin(2 * np.pi * 440 * t), sr, subtype="PCM_24")
    sf.write(orphan, 0.9 * np.sin(2 * np.pi * 440 * t), sr, subtype="PCM_24")
    trk = load_track(str(src))
    trk.processed_filepath = str(orphan)
    sess = SessionContext([trk], {}, output_tracks=[trk], prepare_state="none")
    assert Path(resolve_transfer_audio(sess, trk).filepath) == src

    # Active repair missing from applied_processors must be rejected even if prepare_state == "ready".
    trk.repair_recipe = RepairRecipe(dc_remove=True)
    trk.applied_processors = []
    sess.prepare_state = "ready"
    with pytest.raises(ValueError, match="out of date"):
        resolve_transfer_audio(sess, trk)

    # Rerouted unity-gain non-repaired WAV with legacy _use_processed=True must keep normalization gain.
    stereo_path = tmp_path / "Stereo.wav"
    sf.write(stereo_path, np.column_stack([0.05 * np.sin(2 * np.pi * 300 * t), np.zeros(sr)]), sr, subtype="PCM_24")
    st = load_track(str(stereo_path))
    topo = TopologyMapping([TopologyEntry("MonoOut.wav", 1, [TopologySource("Stereo.wav", [ChannelRoute(0, 0)])])])
    cfg = default_config()
    sess2 = SessionContext([st], cfg, topology=topo)
    pipe = Pipeline(default_detectors(), default_processors(), cfg, max_workers=1)
    pipe.analyze_phase1(sess2)
    pipe.analyze_phase2(sess2)
    pipe.plan(sess2)
    pipe.prepare(sess2, str(tmp_path / "prep_mono"))
    sess2.config["_use_processed"] = True
    out_mono = sess2.output_tracks[0]
    plan = resolve_track_staging(sess2, out_mono, GAIN_MODE_CLIP_AND_FADER)
    assert plan.baked_gain_db == 0.0
    assert plan.clip_gain_db == pytest.approx(st.processor_results["bimodal_normalize"].gain_db)


def test_signal_flow_off_summary_and_ptsl_max_bit_depth() -> None:
    mixer = MixerSession(
        sample_rate=48000,
        tracks=[
            MixerTrack(name="MixBus", track_type="Aux", format="Stereo", index=0, input_bus="MixIn", output_bus="Out"),
        ],
    )
    graph = build_signal_flow(
        mixer,
        host_limits=PROTOOLS_GAIN_LIMITS,
        stage_bus_faders=False,
        attenuate_only=False,
    )
    assert graph.balance_validation["summary"] == "Gain staging off (0 busses staged)"

    # Live PTSL session specs must choose max(depths) so 32-bit float repaired WAVs never clip.
    pt = ProToolsDawProcessor(instance_index=0, instance_group="Mix", instance_name="Studio")
    t24_a = TrackContext("A.wav", "", None, 48000, 1, 48000, "24-bit", "PCM_24", 1.0)
    t24_b = TrackContext("B.wav", "", None, 48000, 1, 48000, "24-bit", "PCM_24", 1.0)
    t32 = TrackContext("C.wav", "", None, 48000, 1, 48000, "32-bit Float", "FLOAT", 1.0)
    sr_str, depth_str = pt._get_optimal_session_specs(SessionContext([t24_a, t24_b, t32], {}, output_tracks=[t24_a, t24_b, t32]))
    assert sr_str == "SR_48000" and depth_str == "Bit32Float"


def _configure_offline_ptx_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "get_app_dir", lambda: str(tmp_path / "settings"))
    cfg = settings.build_defaults()
    pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_transfer_backend"] = "offline_ptx"
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]
    settings.save_config(cfg)


def test_phase2_repair_edit_after_prepare_updates_phase3_summary_tooltip_and_strip_cache(qapp, tmp_path, monkeypatch) -> None:
    _configure_offline_ptx_settings(monkeypatch, tmp_path)
    win = SessionPrepWindow()
    try:
        sr = 48000
        raw_p = tmp_path / "Kick.wav"
        rep_p = tmp_path / "sp_02_prepared" / "Kick.wav"
        rep_p.parent.mkdir()
        sf.write(raw_p, 0.08 + 0.1 * np.sin(2 * np.pi * 120 * np.arange(sr) / sr), sr, subtype="PCM_24")
        sf.write(rep_p, 0.1 * np.sin(2 * np.pi * 120 * np.arange(sr) / sr), sr, subtype="PCM_24")
        trk = load_track(str(raw_p))
        trk.processed_filepath = str(rep_p)
        trk.applied_processors = ["dc_remove"]
        trk.repair_recipe = RepairRecipe(dc_remove=True)
        entry = TransferEntry("Kick.wav", "Kick.wav", "Kick")
        session = SessionContext(
            tracks=[trk],
            output_tracks=[trk],
            config={},
            processors=[PeakCappedRmsProcessor()],
            transfer_manifest=[entry],
            prepare_state="ready",
        )
        _ = win.daw_controller
        dp = win.state.active_daw_processor
        session.daw_state[dp.id] = {
            "folders": [{"id": "f1", "name": "Drums", "index": 0, "folder_type": "routing", "parent_id": None}],
            "assignments": {"Kick.wav": "f1"},
            "track_order": {"f1": ["Kick.wav"]},
        }
        win.state.session = session
        win.daw_controller.sync_protools_ui_mode()
        win.track_table_controller.populate_setup_table()
        win.daw_controller.populate_folder_tree()
        assert "Repaired 1/1" in win.daw_controller.page.ptx_summary_label.text()
        assert "auto-routed" in win.daw_controller.page.ptx_summary_label.toolTip()

        # Simulate toggling a repair in Phase 2 -> mark_prepare_stale() must propagate to Phase 3!
        win.daw_controller.strip_ctrl._envelopes[("dummy", 1)] = None  # type: ignore[assignment]
        win.analysis_controller.mark_prepare_stale()
        win.track_table_controller.populate_setup_table()
        assert "Repaired 1/1 (re-Prepare)" in win.daw_controller.page.ptx_summary_label.text()
        assert "re-Prepare needed" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert not win.daw_controller.strip_ctrl._envelopes
        assert "Pending Prepare" in win.daw_controller.page.setup_table.item(0, 2).toolTip()

        # In Gain Staging: Off, Strip Silence post-gain detection ref must report 0.0 dB clip gain.
        win.analysis_controller.set_gain_staging_mode(GAIN_STAGING_OFF)
        params = StripSilenceParams(detection_ref=STRIP_REF_POST_GAIN)
        assert win.daw_controller.strip_ctrl._entry_clip_gain_db(entry, params) == 0.0
    finally:
        dispose_window(win)


def test_end_to_end_protools_ptx_and_dawproject_off_mode_with_repairs_and_overrides(tmp_path) -> None:
    import zipfile
    from sessionpreplib.daw_processors.dawproject_signal_flow import preview_dawproject_signal_flow
    from sessionpreplib.daw_processors.protools_ptx_plan import build_protools_creation_plan
    from sessionpreplib.daw_processors.protools_ptx_preview import preview_protools_signal_flow
    from sessionpreplib.signal_flow.math import GAIN_MODE_TRIM_AND_FADER
    from tests.unit.test_dawproject_signal_flow import (
        CUBASE_MIX_TEMPLATE_XML,
        _make_trackcontrol_vstpreset,
    )
    from tests.unit.test_ptx_signal_flow import _build_console_ptx

    sr = 48000
    t = np.arange(sr) / sr
    src = tmp_path / "Lead.wav"
    sf.write(src, 0.08 + 0.05 * np.sin(2 * np.pi * 440 * t), sr, subtype="PCM_24")
    trk = load_track(str(src))
    trk.repair_overrides = {"dc_remove": True}
    cfg = default_config()
    session = SessionContext([trk], cfg, gain_staging_mode=GAIN_STAGING_OFF)
    pipe = Pipeline(default_detectors(), default_processors(), cfg, max_workers=1)
    pipe.analyze_phase1(session)
    pipe.analyze_phase2(session)
    pipe.plan(session)
    pipe.prepare(session, str(tmp_path / "prepared"))
    assert session.prepare_state == "ready"
    out = session.output_tracks[0]
    assert out.processed_filepath is not None

    # 1. Pro Tools PTX plan + signal-flow preview in Off mode with bus_fader_overrides
    ptx_path = tmp_path / "Console.ptxt"
    ptx_path.write_bytes(_build_console_ptx())
    session.transfer_manifest = [TransferEntry("Lead.wav", "Lead.wav", "Lead")]
    pt_folders = [{"id": "KIK", "name": "KIK"}]
    pt_assign = {"Lead.wav": "KIK"}
    pt_graph = preview_protools_signal_flow(
        ptx_path, session, pt_assign, pt_folders,
        gain_mode=GAIN_MODE_CLIP_AND_FADER,
        stage_bus_faders=True,
        bus_fader_overrides={"cKIK": -6.0},
    )
    assert pt_graph.balance_validation["summary"] == "Gain staging off (0 busses staged)"
    assert all(not n.staged and n.recommended_trim_db == 0.0 and n.net_gain_delta_db == 0.0
               for n in pt_graph.nodes.values() if n.track_type in ("Aux", "RoutingFolder"))
    plan = build_protools_creation_plan(
        ptx_path, session, pt_assign, pt_folders,
        gain_mode=GAIN_MODE_CLIP_AND_FADER,
        stage_bus_faders=True,
        bus_fader_overrides={"cKIK": -6.0},
    )
    assert len(plan.tracks) == 1
    assert Path(plan.tracks[0].source_filepath) == Path(out.processed_filepath)
    assert plan.tracks[0].staging.clip_gain_db == 0.0 and plan.tracks[0].staging.fader_db == 0.0
    assert plan.recommended_faders_db == {} and plan.recommended_slot_a_trims_db == {}

    # 2. DAWproject signal-flow preview in Off mode with bus_fader_overrides
    dp_tpl = tmp_path / "Template.dawproject"
    with zipfile.ZipFile(dp_tpl, "w") as zf:
        zf.writestr("project.xml", CUBASE_MIX_TEMPLATE_XML)
        zf.writestr("plugins/tc_vox.vstpreset", _make_trackcontrol_vstpreset(0.0))
        zf.writestr("plugins/tc_mix.vstpreset", _make_trackcontrol_vstpreset(0.0))
    dp_folders = [{"id": "f_vox", "name": "Vocals"}]
    dp_assign = {"Lead.wav": "f_vox"}
    dp_graph = preview_dawproject_signal_flow(
        dp_tpl, session, dp_assign, dp_folders,
        gain_mode=GAIN_MODE_TRIM_AND_FADER,
        stage_bus_faders=True,
        bus_fader_overrides={"VOX BUS": -4.0},
    )
    assert dp_graph.balance_validation["summary"] == "Gain staging off (0 busses staged)"
    assert all(not n.staged and n.recommended_fader_db == 0.0 and n.recommended_trim_db == 0.0
               for n in dp_graph.nodes.values() if n.track_type in ("Aux", "RoutingFolder"))
