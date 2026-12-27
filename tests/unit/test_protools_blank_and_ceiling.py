"""Unit tests for Blank Pro Tools Project synthesis and per-template Fader Ceiling (dB)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config, validate_structured_config
from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.daw_processors.protools_blank import (
    BLANK_PROTOOLS_DISPLAY_NAME,
    BLANK_PROTOOLS_INSTANCE_ID,
    build_blank_protools_folders,
    build_blank_protools_ptx_bytes,
)
from sessionpreplib.daw_processors.protools_ptx import resolve_protools_track_staging
from sessionpreplib.daw_processors.protools_ptx_preview import preview_protools_signal_flow
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.ptx import PtxSession
from sessionpreplib.signal_flow import protools_host_limits


def _write_test_wav(path: Path, amp: float = 0.25, sr: int = 48000, channels: int = 1) -> TrackContext:
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = amp * np.sin(2.0 * np.pi * 220.0 * t)
    data = np.column_stack([sig, sig]) if channels == 2 else sig
    sf.write(str(path), data.astype(np.float32), sr, subtype="PCM_24")
    return TrackContext(
        filename=path.name,
        filepath=str(path),
        audio_data=data,
        samplerate=sr,
        channels=channels,
        total_samples=len(t),
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=0.5,
    )


def _make_session(tmp_path: Path) -> SessionContext:
    kick = _write_test_wav(tmp_path / "Kick.wav", amp=0.20, channels=1)
    kick.group = "Kick"
    kick.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        classification="RMS",
        gain_db=-9.0,
        method="rms",
        data={"gain_db": -9.0, "fader_offset": 9.0},
    )
    fx = _write_test_wav(tmp_path / "FX_Riser.wav", amp=0.10, channels=2)
    fx.group = ""
    fx.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        classification="RMS",
        gain_db=4.0,
        method="rms",
        data={"gain_db": 4.0, "fader_offset": -4.0},
    )
    cfg = default_config()
    cfg["gui"] = {
        "groups": [{"name": "Kick", "color": "Red"}, {"name": "Bass", "color": "Blue"}],
        "colors": [{"name": "Red", "argb": "#ffff2020"}, {"name": "Blue", "argb": "#ff2040ff"}],
    }
    return SessionContext(
        tracks=[kick, fx],
        output_tracks=[kick, fx],
        config=cfg,
        project_name="BlankPTDemo",
        transfer_manifest=[
            TransferEntry("e_kick", "Kick.wav", "Kick_In", group="Kick"),
            TransferEntry("e_fx", "FX_Riser.wav", "FX_Riser", group=""),
        ],
    )


def test_protools_blank_project_enabled_by_default_and_togglable():
    instances_default = ProToolsDawProcessor.create_instances({})
    assert len(instances_default) == 1
    blank = instances_default[0]
    assert blank.id == BLANK_PROTOOLS_INSTANCE_ID
    assert blank.is_blank_project is True
    assert blank.name == f"Pro Tools \u2013 {BLANK_PROTOOLS_DISPLAY_NAME}"
    assert blank.fader_ceiling_db == 12.0
    assert blank.template_identity == ("protools", "__blank__")

    instances_off = ProToolsDawProcessor.create_instances({"protools_enable_blank_project": False})
    assert instances_off == []

    # Per-template fader_ceiling_db parsed & clamped cleanly (0.0..+12.0 dB, default 12.0)
    mixed = ProToolsDawProcessor.create_instances({
        "protools_enable_blank_project": True,
        "protools_templates": [
            {"name": "DefaultCeil", "group": "Mix"},
            {"name": "SixDb", "group": "Mix", "fader_ceiling_db": 6.0},
            {"name": "OverMax", "group": "Mix", "fader_ceiling_db": 24.0},
        ],
    })
    assert [p.fader_ceiling_db for p in mixed] == [12.0, 6.0, 12.0, 12.0]


def test_protools_blank_project_fetches_auto_folders_and_writes_parseable_ptx(tmp_path: Path):
    sess = _make_session(tmp_path)
    out_parent = tmp_path / "ProToolsOut"
    out_parent.mkdir()

    proc = ProToolsDawProcessor(is_blank_project=True)
    proc.configure({**sess.config, "protools_project_dir": str(out_parent)})
    ok, msg = proc.check_connectivity()
    assert ok and "Blank" in msg

    proc.fetch(sess)
    folders = sess.daw_state[proc.id]["folders"]
    folder_names = [f["name"] for f in folders]
    assert folder_names == ["Kick", "Bass", "Ungrouped"]
    assert all(f["is_blank_auto"] and f["folder_type"] == "routing" for f in folders)

    by_name = {f["name"]: f["id"] for f in folders}
    sess.daw_state[proc.id]["assignments"] = {
        "e_kick": by_name["Kick"],
        "e_fx": by_name["Ungrouped"],
    }

    results = proc.transfer(sess, str(out_parent))
    assert results and all(r.success for r in results), [(r.command.command_type, r.error) for r in results if not r.success]

    ptx_path = out_parent / "BlankPTDemo" / "BlankPTDemo.ptx"
    assert ptx_path.is_file()
    ptx = PtxSession.from_file(ptx_path)
    track_by_name = {t.name: t for t in ptx.tracks}
    assert "Kick_In" in track_by_name and track_by_name["Kick_In"].track_type == "Audio"
    assert "FX_Riser" in track_by_name and track_by_name["FX_Riser"].track_type == "Audio"
    assert "Kick" in track_by_name and track_by_name["Kick"].track_type == "RoutingFolder"
    # Unused auto-created Bass folder is cleanly pruned during export
    assert "Bass" not in track_by_name
    assert track_by_name["Kick_In"].main_output is not None
    assert track_by_name["Kick_In"].main_output.name == "Kick"


def test_protools_blank_project_signal_flow_preview_computes_without_ptxt_file(tmp_path: Path):
    sess = _make_session(tmp_path)
    folders = build_blank_protools_folders(sess)
    by_name = {f["name"]: f["id"] for f in folders}
    graph = preview_protools_signal_flow(
        None,
        sess,
        {"e_kick": by_name["Kick"], "e_fx": by_name["Ungrouped"]},
        folders,
        is_blank_project=True,
        fader_ceiling_db=12.0,
    )
    assert "Kick_In" in graph.nodes
    assert "Kick" in graph.nodes
    assert "FX_Riser" in graph.nodes


def test_protools_per_template_fader_ceiling_clamps_track_staging_and_signal_flow(tmp_path: Path):
    sess = _make_session(tmp_path)
    kick = sess.output_tracks[0]  # gain_db = -9.0 -> desired inverse fader = +9.0 dB

    assert protools_host_limits(6.0).fader_max_db == 6.0
    assert protools_host_limits(99.0).fader_max_db == 12.0
    assert protools_host_limits(-5.0).fader_max_db == 0.0

    # At +12.0 dB ceiling: full -9.0 dB clip gain + +9.0 dB inverse fader
    s12 = resolve_protools_track_staging(sess, kick, gain_mode="clip_gain_and_fader", fader_ceiling_db=12.0)
    assert s12.clip_gain_db == pytest.approx(-9.0)
    assert s12.fader_db == pytest.approx(9.0)

    # At +6.0 dB ceiling: fader clamps to +6.0 dB and Clip Gain pulls back to -6.0 dB (0.0 dB balance drift!)
    s6 = resolve_protools_track_staging(sess, kick, gain_mode="clip_gain_and_fader", fader_ceiling_db=6.0)
    assert s6.clip_gain_db == pytest.approx(-6.0)
    assert s6.fader_db == pytest.approx(6.0)
    assert protools_host_limits(True).fader_max_db == 12.0  # type: ignore[arg-type]

    # Signal Flow solver honors per-template fader_ceiling_db (+6.0 dB vs +12.0 dB) with zero balance drift!
    folders = build_blank_protools_folders(sess)
    by_name = {f["name"]: f["id"] for f in folders}
    assignments = {"e_kick": by_name["Kick"], "e_fx": by_name["Ungrouped"]}
    g12 = preview_protools_signal_flow(None, sess, assignments, folders, is_blank_project=True, fader_ceiling_db=12.0)
    g6 = preview_protools_signal_flow(None, sess, assignments, folders, is_blank_project=True, fader_ceiling_db=6.0)
    assert g12.nodes["Kick_In"].recommended_fader_db == pytest.approx(4.8, abs=0.1)
    assert g6.nodes["Kick_In"].recommended_fader_db == pytest.approx(2.4, abs=0.1)
    assert g6.nodes["Kick_In"].recommended_fader_db < g12.nodes["Kick_In"].recommended_fader_db
    assert g6.balance_validation["max_balance_spread_db"] <= 0.1

    # End-to-end .ptx export honors +6.0 dB ceiling on leaf track fader & clip gain!
    out_parent = tmp_path / "CeilOut"
    out_parent.mkdir()
    proc6 = ProToolsDawProcessor(is_blank_project=True, fader_ceiling_db=6.0)
    proc6.configure({**sess.config, "protools_project_dir": str(out_parent)})
    proc6.fetch(sess)
    b6 = {f["name"]: f["id"] for f in sess.daw_state[proc6.id]["folders"]}
    sess.daw_state[proc6.id]["assignments"] = {"e_kick": b6["Kick"], "e_fx": b6["Ungrouped"]}
    res = proc6.transfer(sess, str(out_parent))
    assert res and all(r.success for r in res)
    ptx6 = PtxSession.from_file(out_parent / "BlankPTDemo" / "BlankPTDemo.ptx")
    kick_ptx = next(t for t in ptx6.tracks if t.name == "Kick_In")
    assert kick_ptx.volume_db == pytest.approx(g6.nodes["Kick_In"].recommended_fader_db, abs=0.1)
    assert kick_ptx.clips
    kick_clip = next(c for c in ptx6.clips if c.index == kick_ptx.clips[0].clip_index)
    assert kick_clip.gain_db == pytest.approx(g6.nodes["Kick_In"].clip_gain_db, abs=0.1)

    # Config validation & create_instances sanitize bool/NaN/Inf/out-of-range ceilings
    errs = validate_structured_config({
        "daw_processors": {
            "protools": {
                "protools_templates": [{"name": "Bad", "group": "Mix", "fader_ceiling_db": float("nan")}],
            }
        }
    })
    assert any("protools_templates[0].fader_ceiling_db" in e.key for e in errs)
    sanitized = ProToolsDawProcessor.create_instances({
        "protools_enable_blank_project": False,
        "protools_templates": [
            {"name": "BoolT", "group": "Mix", "fader_ceiling_db": True},
            {"name": "NanT", "group": "Mix", "fader_ceiling_db": float("nan")},
            {"name": "NegT", "group": "Mix", "fader_ceiling_db": -5.0},
        ],
    })
    assert [p.fader_ceiling_db for p in sanitized] == [12.0, 12.0, 0.0]


def test_protools_blank_pan_depth_snapping_and_defensive_folder_guards(tmp_path: Path):
    sess = _make_session(tmp_path)
    # Continuous pan_law_db values snap cleanly to VALID_PROTOOLS_PAN_DEPTHS without crashing
    for pan_val in (0.0, -2.0, -3.5, -4.0, float("nan"), True):
        raw = build_blank_protools_ptx_bytes(sess, pan_law_db=pan_val)  # type: ignore[arg-type]
        ptx = PtxSession.from_bytes(raw)
        assert ptx.tracks

    # Duplicate hand-crafted folder names deduplicate cleanly
    dup_raw = build_blank_protools_ptx_bytes(sess, folders=[{"name": "Drums"}, {"name": "Drums"}])
    dup_names = [t.name for t in PtxSession.from_bytes(dup_raw).tracks if t.track_type == "RoutingFolder"]
    assert dup_names == ["Drums", "Drums (2)"]

    # Non-mapping gui config never raises AttributeError
    sess.config["gui"] = None
    assert build_blank_protools_folders(sess)


def test_protools_blank_phase3_lifecycle_refreshes_folders_strip_overrides_and_setup_ceiling(tmp_path: Path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.mainwindow import SessionPrepWindow
    from tests.unit.qt_helpers import dispose_window

    app = QApplication.instance() or QApplication([])
    sess = _make_session(tmp_path)
    saved_manifest = list(sess.transfer_manifest)
    sess.transfer_manifest = []  # Simulate Phase 1 / Phase 2 pre-Prepare state
    win = SessionPrepWindow()
    try:
        proc = ProToolsDawProcessor(is_blank_project=True)
        proc.configure(sess.config)
        win._state.session = sess
        win._state.active_daw_processor = proc
        win._state.session_groups = list(sess.config["gui"]["groups"])

        # Pre-Prepare sync must NOT prematurely freeze ["Tracks"]
        win.daw_controller.sync_protools_ui_mode()
        assert not (sess.daw_state.get(proc.id) or {}).get("folders")

        # After Prepare populates manifest, entering Phase 3 auto-builds folders and enables Auto-Assign
        sess.transfer_manifest = saved_manifest
        win.daw_controller.on_prepare_completed()
        win.daw_controller.on_phase_entered()
        win.daw_controller._refresh_offline_ptx_readiness()
        app.processEvents()

        assert not win.daw_controller.page.fetch_action.isEnabled()
        assert win.daw_controller.page.auto_assign_action.isEnabled()
        assert win.daw_controller.page.reset_manifest_action.isEnabled()
        assert win.daw_controller.page.right_stack.currentIndex() == 1
        assert win.daw_controller.page.daw_check_label.text() == "\u25cf Blank project ready"
        assert "Blank \u00b7 Clip + Fader \u00b7 Bus +12.0 dB" in win.daw_controller.page.ptx_summary_label.text()
        assert "Pro Tools (Offline Blank)" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert [f["name"] for f in sess.daw_state[proc.id]["folders"]] == ["Kick", "Bass", "Ungrouped"]

        # Adding a Phase 2 group refreshes folders on re-entry while preserving strip_overrides
        sess.daw_state[proc.id]["strip_overrides"] = {"e_kick": {"mode": "force_off"}}
        win._state.session_groups.append({"name": "Vocals", "color": "Red"})
        win.daw_controller.on_phase_entered()
        assert [f["name"] for f in sess.daw_state[proc.id]["folders"]] == ["Kick", "Bass", "Vocals", "Ungrouped"]
        assert sess.daw_state[proc.id]["strip_overrides"] == {"e_kick": {"mode": "force_off"}}

        # Switching to an unfetched template restores the Fetch placeholder (index 0)
        tpl_proc = ProToolsDawProcessor(instance_index=0, instance_group="Mix", instance_name="T1", fader_ceiling_db=6.0)
        win._state.active_daw_processor = tpl_proc
        win.daw_controller.populate_folder_tree()
        assert win.daw_controller.page.right_stack.currentIndex() == 0

        # Phase 3 Setup Table is a pure 6-col assignment table; Signal Flow honors per-template fader_ceiling_db (+6.0 dB)
        win.daw_controller.sync_protools_ui_mode()
        win.track_table_controller.populate_setup_table()
        assert win.daw_controller.page.setup_table.columnCount() == 6
        assert win.daw_controller.page.setup_table.item(0, 4).text() == "Kick"
        assert win.daw_controller._protools_ptx_options()["fader_ceiling_db"] == pytest.approx(6.0)
        assert win.daw_controller.page.signal_flow_panel._fader_ceiling_db == pytest.approx(6.0)
    finally:
        dispose_window(win)
