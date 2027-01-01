"""Unit tests for Blank DAWproject synthesis, XSD 1.0 compliance, fail-closed staging, and Phase 3 UI."""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
from sessionpreplib.daw_processors.dawproject_blank import (
    BLANK_DAWPROJECT_DISPLAY_NAME,
    BLANK_DAWPROJECT_INSTANCE_ID,
    build_blank_dawproject_bytes,
    build_blank_dawproject_folders,
)
from sessionpreplib.daw_processors.dawproject_signal_flow import (
    audit_dawproject_template,
    preview_dawproject_signal_flow,
)
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from tests.unit.dawproject_xsd_helper import assert_valid_dawproject_xml


def _write_test_wav(path: Path, amp: float = 0.25, sr: int = 48000, channels: int = 2) -> TrackContext:
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = amp * np.sin(2.0 * np.pi * 180.0 * t)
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


def _make_session(tmp_path: Path, *, gain_mode: str = "trim_and_fader") -> SessionContext:
    kick = _write_test_wav(tmp_path / "Kick.wav", amp=0.22, channels=1)
    kick.group = "Kick"
    kick.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        classification="RMS",
        gain_db=4.2,
        method="rms",
        data={"gain_db": 4.2, "fader_offset": -4.2},
    )
    fx = _write_test_wav(tmp_path / "FX_Riser.wav", amp=0.12, channels=2)
    fx.group = ""
    fx.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        classification="RMS",
        gain_db=-1.5,
        method="rms",
        data={"gain_db": -1.5, "fader_offset": 1.5},
    )
    cfg = default_config()
    cfg["dawproject_gain_mode"] = gain_mode
    cfg["dawproject_trim_plugin"] = "auto"
    cfg["gui"] = {
        "groups": [{"name": "Kick", "color": "Red"}, {"name": "Bass", "color": "Blue"}],
        "colors": [{"name": "Red", "argb": "#ffff2020"}, {"name": "Blue", "argb": "#ff2040ff"}],
    }
    return SessionContext(
        tracks=[kick, fx],
        output_tracks=[kick, fx],
        config=cfg,
        project_name="BlankDPDemo",
        transfer_manifest=[
            TransferEntry("e_kick", "Kick.wav", "Kick_In", group="Kick"),
            TransferEntry("e_fx", "FX_Riser.wav", "FX_Riser", group=""),
        ],
    )


def test_dawproject_blank_project_enabled_by_default_and_togglable():
    instances = DawProjectDawProcessor.create_instances({})
    assert len(instances) == 1
    blank = instances[0]
    assert blank.id == BLANK_DAWPROJECT_INSTANCE_ID
    assert blank.is_blank_project is True
    assert blank.name == f"DAWproject \u2013 {BLANK_DAWPROJECT_DISPLAY_NAME}"
    assert blank.fader_ceiling_db == 6.0
    assert blank.template_identity == ("dawproject", "__blank__")

    off = DawProjectDawProcessor.create_instances({"dawproject_enable_blank_project": False})
    assert off == []


def test_dawproject_blank_project_exports_xsd_valid_archive_with_auto_submix_folders(tmp_path: Path):
    sess = _make_session(tmp_path, gain_mode="clip_gain_and_fader")
    proc = DawProjectDawProcessor(is_blank_project=True)
    proc.configure(sess.config)

    ok, msg = proc.check_connectivity()
    assert ok and "Blank" in msg
    audit = proc.audit_template(sess)
    assert audit.is_valid and audit.is_blank_project

    proc.fetch(sess)
    folders = sess.daw_state[proc.id]["folders"]
    assert [f["name"] for f in folders] == ["Kick", "Bass", "Ungrouped"]
    by_name = {f["name"]: f["id"] for f in folders}
    sess.daw_state[proc.id]["assignments"] = {
        "e_kick": by_name["Kick"],
        "e_fx": by_name["Ungrouped"],
    }

    out_path = tmp_path / "BlankDPDemo.dawproject"
    results = proc.transfer(sess, str(out_path))
    assert results and all(r.success for r in results), [(r.command.command_type, r.error) for r in results if not r.success]
    assert out_path.is_file()

    with zipfile.ZipFile(out_path, "r") as zf:
        proj_xml = zf.read("project.xml")
        assert_valid_dawproject_xml(proj_xml)
        text = proj_xml.decode("utf-8")
        assert 'name="Kick_In"' in text
        assert 'name="FX_Riser"' in text
        # Unused Bass submix folder was pruned cleanly
        assert 'name="Bass"' not in text


def test_dawproject_blank_project_auto_trim_synthesizes_trackcontrol_and_clip_gain_stages(tmp_path: Path):
    # Auto (Template / TrackControl) synthesizes calibrated TrackControl on Blank DAWproject (+4.2 dB trim; v13 places fader at 0.0 dB unity)!
    sess_auto = _make_session(tmp_path, gain_mode="trim_and_fader")
    proc_auto = DawProjectDawProcessor(is_blank_project=True)
    proc_auto.configure(sess_auto.config)
    proc_auto.fetch(sess_auto)
    by_name = {f["name"]: f["id"] for f in sess_auto.daw_state[proc_auto.id]["folders"]}
    sess_auto.daw_state[proc_auto.id]["assignments"] = {"e_kick": by_name["Kick"]}

    out_auto = tmp_path / "BlankAuto.dawproject"
    res_auto = proc_auto.transfer(sess_auto, str(out_auto))
    assert res_auto and all(r.success for r in res_auto)
    add_res = next(r for r in res_auto if r.command.command_type == "add_track")
    trim_res = next(
        r for r in res_auto
        if r.command.command_type == "set_slot_a_trim" and r.command.params.get("scope") == "track"
    )
    assert trim_res.command.params["trim_db"] == pytest.approx(4.2)
    assert add_res.command.params["fader_db"] == pytest.approx(0.0)
    with zipfile.ZipFile(out_auto, "r") as zf:
        proj_bytes = zf.read("project.xml")
        assert_valid_dawproject_xml(proj_bytes)
        assert b"TrackControl" in proj_bytes

    # Switching to Clip Gain + Inverse Fader stages +4.2 dB clip gain (v13 places fader at 0.0 dB unity; legacy_p100 at -4.2 dB)
    sess_clip = _make_session(tmp_path, gain_mode="clip_gain_and_fader")
    proc_clip = DawProjectDawProcessor(is_blank_project=True)
    proc_clip.configure(sess_clip.config)
    proc_clip.fetch(sess_clip)
    by_name_c = {f["name"]: f["id"] for f in sess_clip.daw_state[proc_clip.id]["folders"]}
    sess_clip.daw_state[proc_clip.id]["assignments"] = {"e_kick": by_name_c["Kick"]}

    out_clip = tmp_path / "BlankClip.dawproject"
    res_clip = proc_clip.transfer(sess_clip, str(out_clip))
    assert res_clip and all(r.success for r in res_clip)
    add_clip = next(r for r in res_clip if r.command.command_type == "add_track")
    cg_clip = next(r for r in res_clip if r.command.command_type == "set_clip_gain")
    assert cg_clip.command.params["clip_gain_db"] == pytest.approx(4.2)
    assert add_clip.command.params["fader_db"] == pytest.approx(0.0)

    sess_clip.config["_rebalance_solver_mode"] = "legacy_p100"
    res_clip_leg = proc_clip.transfer(sess_clip, str(tmp_path / "BlankClipLegacy.dawproject"))
    assert res_clip_leg and all(r.success for r in res_clip_leg)
    add_clip_leg = next(r for r in res_clip_leg if r.command.command_type == "add_track")
    assert add_clip_leg.command.params["fader_db"] == pytest.approx(-4.2)


def test_dawproject_blank_project_signal_flow_preview_and_phase3_ui_banner(tmp_path: Path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.mainwindow import SessionPrepWindow
    from tests.unit.qt_helpers import dispose_window

    sess = _make_session(tmp_path, gain_mode="trim_and_fader")
    folders = build_blank_dawproject_folders(sess)
    by_name = {f["name"]: f["id"] for f in folders}
    graph = preview_dawproject_signal_flow(
        None,
        sess,
        {"e_kick": by_name["Kick"], "e_fx": by_name["Ungrouped"]},
        folders,
        is_blank_project=True,
        fader_ceiling_db=6.0,
    )
    assert "Kick_In" in graph.nodes
    assert "Kick" in graph.nodes
    assert graph.nodes["Kick_In"].recommended_fader_db == pytest.approx(-3.8, abs=0.1)
    assert graph.balance_validation["max_balance_spread_db"] <= 0.1

    app = QApplication.instance() or QApplication([])
    win = SessionPrepWindow()
    try:
        proc = DawProjectDawProcessor(is_blank_project=True)
        proc.configure(sess.config)
        saved_manifest = list(sess.transfer_manifest)
        sess.transfer_manifest = []
        win._state.session = sess
        win._state.session_overrides["daw_processors.dawproject.dawproject_track_gain_method"] = "trim"
        win._state.session_overrides["daw_processors.dawproject.dawproject_trim_plugin"] = "auto"
        win._state.active_daw_processor = proc
        win._state.session_groups = list(sess.config["gui"]["groups"])

        # Pre-Prepare sync does not freeze ["Tracks"]
        win.daw_controller.sync_protools_ui_mode()
        assert not (sess.daw_state.get(proc.id) or {}).get("folders")

        sess.transfer_manifest = saved_manifest
        win.daw_controller.on_prepare_completed()
        win.daw_controller.on_phase_entered()
        app.processEvents()

        assert not win.daw_controller.page.fetch_action.isEnabled()
        assert win.daw_controller.page.daw_check_label.text() == "\u25cf Blank project ready"
        assert "Blank \u00b7 Trim + Fader" in win.daw_controller.page.ptx_summary_label.text()
        assert "DAWproject (Blank)" in win.daw_controller.page.ptx_summary_label.toolTip()
        assert not win.daw_controller.page.no_donor_banner.isVisibleTo(win.daw_controller.page)
        assert [f["name"] for f in sess.daw_state[proc.id]["folders"]] == ["Kick", "Bass", "Ungrouped"]
    finally:
        dispose_window(win)


def test_dawproject_blank_audit_warnings_connectivity_sanitization_and_ceiling_pullback(tmp_path: Path):
    # Auto (Template / TrackControl), Clip Gain, and explicit TrackControl all produce zero missing-donor warnings
    a_auto = audit_dawproject_template("", is_blank_project=True, gain_mode="trim_and_fader", trim_plugin="auto")
    assert a_auto.warnings == () and a_auto.has_calibrated_donor and a_auto.donor_plugin_name == "TrackControl"
    a_clip = audit_dawproject_template(
        "", is_blank_project=True, gain_mode="clip_gain_and_fader", insert_track_trim=True, trim_plugin="auto",
    )
    assert not any("0.0 dB" in w for w in a_clip.warnings)
    a_tc = audit_dawproject_template("", is_blank_project=True, gain_mode="trim_and_fader", trim_plugin="trackcontrol")
    assert a_tc.warnings == ()

    # Connectivity allows not-yet-created project_dir (created on export), rejects existing regular file
    proc = DawProjectDawProcessor(is_blank_project=True)
    proc.configure({**default_config(), "dawproject_project_dir": str(tmp_path / "NotYetCreated")})
    assert proc.check_connectivity()[0] is True
    blocking_file = tmp_path / "regular_file"
    blocking_file.write_text("x", encoding="utf-8")
    proc.configure({**default_config(), "dawproject_project_dir": str(blocking_file)})
    assert proc.check_connectivity()[0] is False

    # Ceiling sanitization rejects bool/NaN/Inf/negative values cleanly
    insts = DawProjectDawProcessor.create_instances({
        "dawproject_enable_blank_project": False,
        "dawproject_templates": [
            {"name": "B", "template_path": "a.dawproject", "fader_ceiling_db": True},
            {"name": "N", "template_path": "b.dawproject", "fader_ceiling_db": float("nan")},
            {"name": "L", "template_path": "c.dawproject", "fader_ceiling_db": -3.0},
            {"name": "H", "template_path": "d.dawproject", "fader_ceiling_db": 99.0},
        ],
    })
    assert [p.fader_ceiling_db for p in insts] == [6.0, 6.0, 0.0, 48.0]

    # Colliding XML folder ID ("id3") + gui=None still produces XSD-valid archive
    sess = _make_session(tmp_path, gain_mode="clip_gain_and_fader")
    raw = build_blank_dawproject_bytes(sess, folders=[{"id": "id3", "name": "Drums"}])
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        assert_valid_dawproject_xml(zf.read("project.xml"))
    sess.config["gui"] = None
    assert build_blank_dawproject_folders(sess)

    # +6.0 dB ceiling: v13 keeps -9 dB insert target with 0.0 dB ride-room fader; legacy_p100 pulls back (-6 / +6)
    sess_hi = _make_session(tmp_path, gain_mode="clip_gain_and_fader")
    sess_hi.output_tracks[0].processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=-9.0, method="rms",
        data={"gain_db": -9.0, "fader_offset": 9.0},
    )
    proc_hi = DawProjectDawProcessor(is_blank_project=True, template_fader_ceiling_db=6.0)
    proc_hi.configure(sess_hi.config)
    proc_hi.fetch(sess_hi)
    by_name = {f["name"]: f["id"] for f in sess_hi.daw_state[proc_hi.id]["folders"]}
    sess_hi.daw_state[proc_hi.id]["assignments"] = {"e_kick": by_name["Kick"]}
    res_hi = proc_hi.transfer(sess_hi, str(tmp_path / "Ceil6.dawproject"))
    assert res_hi and all(r.success for r in res_hi)
    add_hi = next(r for r in res_hi if r.command.command_type == "add_track")
    cg_hi = next(r for r in res_hi if r.command.command_type == "set_clip_gain")
    assert cg_hi.command.params["clip_gain_db"] == pytest.approx(-9.0)
    assert add_hi.command.params["fader_db"] == pytest.approx(0.0)
    assert add_hi.command.params["fader_db"] <= 6.0

    sess_hi.config["_rebalance_solver_mode"] = "legacy_p100"
    res_leg = proc_hi.transfer(sess_hi, str(tmp_path / "Ceil6Legacy.dawproject"))
    assert res_leg and all(r.success for r in res_leg)
    add_leg = next(r for r in res_leg if r.command.command_type == "add_track")
    cg_leg = next(r for r in res_leg if r.command.command_type == "set_clip_gain")
    assert cg_leg.command.params["clip_gain_db"] == pytest.approx(-6.0)
    assert add_leg.command.params["fader_db"] == pytest.approx(6.0)
