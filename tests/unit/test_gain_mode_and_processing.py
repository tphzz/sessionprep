"""Comprehensive unit, DSP, CLI, and GUI tests for Q2: 3-way Gain Staging,
Gain Mode column, per-track multi-select Processing menu, and automatic
unity-gain repaired WAV routing without 'Use Processed'.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from qt_helpers import dispose_window
from sessionprepgui import settings
from sessionprepgui.controls import GainStagingSelector
from sessionprepgui.mainwindow import SessionPrepWindow
from sessionprepgui.session.io import (
    CURRENT_VERSION,
    deserialize_session_state,
    serialize_session_state,
)
from sessionpreplib.audio import load_track
from sessionpreplib.config import default_config
from sessionpreplib.daw_processor import (
    is_repaired_transfer_track,
    resolve_transfer_audio,
    track_has_baked_gain,
)
from sessionpreplib.detectors import default_detectors
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    DetectorResult,
    ProcessorResult,
    SessionContext,
    Severity,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors import default_processors
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.repairs import RepairRecipe, render_corrected
from sessionpreplib.signal_flow.math import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_NONE,
    GAIN_MODE_TRIM_AND_FADER,
    planned_normalization_gains,
    resolve_effective_gain_mode,
    resolve_track_staging,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _make_track(name: str, gain_db: float, *, sr: int = 48000, filepath: str = "") -> TrackContext:
    trk = TrackContext(
        filename=name,
        filepath=filepath or f"/tmp/{name}",
        audio_data=None,
        samplerate=sr,
        channels=1,
        total_samples=sr,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=1.0,
    )
    trk.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize",
        gain_db=gain_db,
        classification="Auto (RMS)",
        method="Peak-Capped RMS",
        data={
            "gain_db_individual": gain_db,
            "fader_offset": -gain_db,
            "rms_db": -18.0 - gain_db,
            "detected_peak_db": -12.0 - gain_db,
            "governing": "RMS",
            "group_limited": False,
        },
    )
    return trk


def test_gain_staging_selector_three_way_keyboard_and_space_isolation(qapp) -> None:
    selector = GainStagingSelector()
    events: list[str] = []
    selector.mode_changed.connect(events.append)

    assert len(selector.buttons) == 3
    assert [b.text() for b in selector.buttons] == ["Preserve Mix", "Unity", "Off"]
    assert selector.mode() == GAIN_STAGING_PRESERVE_MIX
    assert selector.preserve_balance() is True

    key_right = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
    selector.eventFilter(selector.buttons[0], key_right)
    assert selector.mode() == GAIN_STAGING_UNITY

    selector.eventFilter(selector.buttons[1], key_right)
    assert selector.mode() == GAIN_STAGING_OFF
    assert selector.preserve_balance() is False

    key_home = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Home, Qt.KeyboardModifier.NoModifier)
    selector.eventFilter(selector.buttons[2], key_home)
    assert selector.mode() == GAIN_STAGING_PRESERVE_MIX

    key_end = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_End, Qt.KeyboardModifier.NoModifier)
    selector.eventFilter(selector.buttons[0], key_end)
    assert selector.mode() == GAIN_STAGING_OFF

    # Space on active segment stays consumed via ShortcutOverride (does not leak to transport).
    from PySide6.QtCore import QEvent
    key_space_override = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    assert selector.eventFilter(selector.buttons[2], key_space_override) is True
    assert key_space_override.isAccepted()
    assert selector.mode() == GAIN_STAGING_OFF

    assert events == [GAIN_STAGING_UNITY, GAIN_STAGING_OFF, GAIN_STAGING_PRESERVE_MIX, GAIN_STAGING_OFF]

    # Programmatic update must not emit.
    selector.set_mode(GAIN_STAGING_UNITY)
    assert selector.mode() == GAIN_STAGING_UNITY
    assert len(events) == 4


def test_gain_staging_off_mode_math_and_lossless_roundtrip(tmp_path) -> None:
    proc = PeakCappedRmsProcessor()
    proc.configure({})
    wav = tmp_path / "Lead.wav"
    sf.write(wav, np.zeros(8000), 8000, subtype="PCM_24")
    trk = _make_track("Lead.wav", +5.5, sr=8000, filepath=str(wav))
    trk.classification_override = "RMS"
    trk.manual_gain_db = +4.2
    session = SessionContext(tracks=[trk], config={}, processors=[proc], gain_staging_mode=GAIN_STAGING_PRESERVE_MIX)

    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
    saved_gain = trk.processor_results[proc.id].gain_db
    saved_fader = trk.processor_results[proc.id].data["fader_offset"]
    assert saved_gain == pytest.approx(4.2)
    assert saved_fader == pytest.approx(-4.2)

    # Switch to Off: effective gain/fader = 0.0 dB, user overrides preserved.
    session.set_gain_staging_mode(GAIN_STAGING_OFF)
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
    pr_off = trk.processor_results[proc.id]
    assert pr_off.gain_db == 0.0
    assert pr_off.data["fader_offset"] == 0.0
    assert pr_off.data["gain_staging_off"] is True
    assert trk.classification_override == "RMS"
    assert trk.manual_gain_db == pytest.approx(4.2)
    assert planned_normalization_gains(session, trk) == (0.0, 0.0)
    assert resolve_effective_gain_mode(GAIN_MODE_CLIP_AND_FADER, gain_staging_mode=GAIN_STAGING_OFF) == GAIN_MODE_NONE
    assert resolve_effective_gain_mode(GAIN_MODE_TRIM_AND_FADER, gain_staging_mode=GAIN_STAGING_OFF) == GAIN_MODE_NONE

    pt_plan = resolve_track_staging(session, trk, GAIN_MODE_CLIP_AND_FADER)
    assert pt_plan.clip_gain_db == 0.0 and pt_plan.fader_db == 0.0 and pt_plan.baked_gain_db == 0.0

    # Round-trip back to Preserve Mix restores original gain & inverse fader losslessly.
    session.set_gain_staging_mode(GAIN_STAGING_PRESERVE_MIX)
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
    pr_restored = trk.processor_results[proc.id]
    assert pr_restored.gain_db == pytest.approx(saved_gain)
    assert pr_restored.data["fader_offset"] == pytest.approx(saved_fader)
    assert not pr_restored.data.get("gain_staging_off")


def _configure_offline_ptx_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "get_app_dir", lambda: str(tmp_path / "settings"))
    cfg = settings.build_defaults()
    pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_transfer_backend"] = "offline_ptx"
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]
    settings.save_config(cfg)


def test_phase2_gain_mode_disabled_in_off_mode_while_processing_stays_active(qapp, tmp_path, monkeypatch) -> None:
    _configure_offline_ptx_settings(monkeypatch, tmp_path)
    win = SessionPrepWindow()
    try:
        assert win.phase2_page.track_table.horizontalHeaderItem(3).text() == "Gain Mode"
        proc = PeakCappedRmsProcessor()
        proc.configure({})
        wav = tmp_path / "Bass.wav"
        sf.write(wav, 0.1 * np.sin(2 * np.pi * 80 * np.arange(8000) / 8000), 8000, subtype="PCM_24")
        trk = _make_track("Bass.wav", +4.0, sr=8000, filepath=str(wav))
        trk.classification_override = "Peak"
        session = SessionContext(tracks=[trk], output_tracks=[trk], config={}, processors=[proc])
        apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
        win.state.session = session
        win.state.summary = {"clean_count": 1, "total_ok": 1}
        win._phase_tabs.setTabEnabled(1, True)
        win.track_table_controller.rebuild_track_table_rows(session.tracks)
        win.track_table_controller.populate_table(session)

        # Switch to Off via Phase 1 selector
        win.topology_controller.page.gain_staging_selector.buttons[2].click()
        assert win.state.gain_staging_mode == GAIN_STAGING_OFF
        tbl = win.phase2_page.track_table
        mode_combo = tbl.cellWidget(0, 3)
        gain_spin = tbl.cellWidget(0, 4)
        anchor_combo = tbl.cellWidget(0, 5)
        proc_btn = tbl.cellWidget(0, 7)
        assert not mode_combo.isEnabled() and mode_combo.currentText() == "Off"
        assert not gain_spin.isEnabled() and gain_spin.value() == pytest.approx(0.0)
        assert not anchor_combo.isEnabled()
        assert proc_btn.isEnabled() and proc_btn.text() == "None"
        assert trk.classification_override == "Peak"

        # Switch back to Preserve Mix: Gain Mode, Gain, Anchor re-enable with prior override preserved.
        win.topology_controller.page.gain_staging_selector.buttons[0].click()
        mode_combo = tbl.cellWidget(0, 3)
        gain_spin = tbl.cellWidget(0, 4)
        assert mode_combo.isEnabled() and gain_spin.isEnabled()
        assert trk.classification_override == "Peak"
    finally:
        dispose_window(win)


def test_processing_dropdown_multiselect_tags_sr_gate_and_batch_toggle(qapp) -> None:
    from PySide6.QtWidgets import QTableWidgetItem
    from sessionprepgui.state import WorkspaceState
    from sessionprepgui.tracks.table_controller import TrackTableController
    from sessionprepgui.widgets import BatchEditTableWidget

    t44 = _make_track("Drum44.wav", 0.0, sr=44100)
    t44.detector_results["dc_offset"] = DetectorResult("dc_offset", Severity.ATTENTION, "DC", {"dc_warn": True})
    t96 = _make_track("Synth96.wav", 0.0, sr=96000)
    t96.detector_results["ultrasonic"] = DetectorResult(
        "ultrasonic", Severity.INFO, "Ultra", {"regions": [[0, 1000, 0]]}
    )
    session = SessionContext([t44, t96], {}, processors=[PeakCappedRmsProcessor()])
    state = WorkspaceState()
    state.session = session

    statuses: list[str] = []
    toggled: list[tuple[list[str], str, bool]] = []
    table = BatchEditTableWidget()
    table.setColumnCount(8)
    table.setRowCount(2)
    for row, trk in enumerate((t44, t96)):
        table.setItem(row, 0, QTableWidgetItem(trk.filename))
    shell = SimpleNamespace(show_status=statuses.append)
    ctrl = TrackTableController(state, shell, track_table=table)
    ctrl.track_repairs_toggled.connect(
        lambda targets, key, enabled: toggled.append(([t.filename for t in targets], key, enabled))
    )
    ctrl.create_processing_button(0, t44)
    ctrl.create_processing_button(1, t96)

    btn44 = table.cellWidget(0, 7)
    btn96 = table.cellWidget(1, 7)
    assert all("Peak-Capped RMS" not in a.text() for a in btn44.menu().actions())
    assert "recommended" in btn44.repair_actions["dc_remove"].text()
    assert not btn44.repair_actions["ultrasonic"].isEnabled()
    assert "50 kHz" in btn44.repair_actions["ultrasonic"].text()
    assert btn96.repair_actions["ultrasonic"].isEnabled()
    assert "recommended" in btn96.repair_actions["ultrasonic"].text()

    # Compact button label matrix
    for recipe, expected_label in [
        (RepairRecipe(), "None"),
        (RepairRecipe(dc_remove=True), "DC"),
        (RepairRecipe(low_cut_hz=12.0), "Sub"),
        (RepairRecipe(ultrasonic=True), "Ultra"),
        (RepairRecipe(dc_remove=True, low_cut_hz=12.0), "DC+Sub"),
        (RepairRecipe(dc_remove=True, ultrasonic=True), "DC+Ultra"),
        (RepairRecipe(low_cut_hz=12.0, ultrasonic=True), "Sub+Ultra"),
        (RepairRecipe(dc_remove=True, low_cut_hz=12.0, ultrasonic=True), "3 active"),
    ]:
        t96.repair_recipe = recipe
        ctrl.update_processing_button_label(btn96, t96)
        assert btn96.text() == expected_label

    # Batch toggle Ultrasonic across mixed 44.1 kHz + 96 kHz selection skips 44.1 kHz track.
    from PySide6.QtWidgets import QAbstractItemView
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
    table.selectRow(0)
    table.selectRow(1)
    btn96.setProperty("_batch_mode", True)
    ctrl.on_repair_action_toggled(True, btn96.repair_actions["ultrasonic"])
    assert toggled == [(["Synth96.wav"], "ultrasonic", True)]
    assert any("below 50 kHz" in msg for msg in statuses)


def test_unity_gain_prepare_skips_untouched_promotes_overshoot_and_auto_routes(tmp_path) -> None:
    rate = 48000
    t = np.arange(rate) / rate
    clean_path = tmp_path / "Clean.wav"
    dc_path = tmp_path / "Bias.wav"
    hot_path = tmp_path / "HotStep.wav"
    sf.write(clean_path, 0.1 * np.sin(2 * np.pi * 440 * t), rate, subtype="PCM_24")
    sf.write(dc_path, 0.08 + 0.1 * np.sin(2 * np.pi * 300 * t), rate, subtype="PCM_16")
    step = np.full(rate, -0.875)
    step[rate // 2 :] = 0.75
    sf.write(hot_path, step, rate, subtype="PCM_16")

    tracks = [load_track(str(p)) for p in (clean_path, dc_path, hot_path)]
    tracks[1].repair_overrides = {"dc_remove": True}
    tracks[2].repair_overrides = {"dc_remove": True}
    config = default_config()
    session = SessionContext(tracks, config)
    pipeline = Pipeline(default_detectors(), default_processors(), config, max_workers=1)
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)

    prepared_dir = tmp_path / "sp_02_prepared"
    pipeline.prepare(session, str(prepared_dir))
    assert session.prepare_state == "ready"
    assert not session.config["_prepare_errors"]

    out_map = {tr.filename: tr for tr in session.output_tracks}
    # Clean track skipped disk write and auto-routes original WAV.
    assert out_map["Clean.wav"].processed_filepath is None
    assert not (prepared_dir / "Clean.wav").exists()
    assert not is_repaired_transfer_track(session, out_map["Clean.wav"])
    assert Path(resolve_transfer_audio(session, out_map["Clean.wav"]).filepath) == clean_path

    # Repaired tracks wrote unity-gain WAVs (never gain-baked).
    for name, src in (("Bias.wav", tracks[1]), ("HotStep.wav", tracks[2])):
        out = out_map[name]
        assert out.processed_filepath is not None and Path(out.processed_filepath).is_file()
        assert not track_has_baked_gain(out)
        assert is_repaired_transfer_track(session, out)
        expected_unity = render_corrected(src.audio_data, rate, src.repair_recipe)
        tol = 1e-6 if name == "HotStep.wav" else 2**-15
        np.testing.assert_allclose(sf.read(out.processed_filepath)[0], expected_unity, atol=tol)
        chosen = resolve_transfer_audio(session, out)
        assert Path(chosen.filepath) == Path(out.processed_filepath) and chosen.fader_db == 0.0
        # Non-destructive Clip Gain + inverse fader still active on unity-gain repaired WAV!
        staging = resolve_track_staging(session, out, GAIN_MODE_CLIP_AND_FADER)
        assert staging.baked_gain_db == 0.0
        assert staging.clip_gain_db == pytest.approx(out.processor_results["bimodal_normalize"].gain_db)

    # Fixed-point PCM_16 filter overshoot auto-promoted losslessly to 32-bit FLOAT.
    assert sf.info(out_map["HotStep.wav"].processed_filepath).subtype == "FLOAT"

    # Stale prepare_state fails loud on repaired tracks but untouched tracks remain routable.
    session.prepare_state = "stale"
    with pytest.raises(ValueError, match="out of date"):
        resolve_transfer_audio(session, out_map["Bias.wav"])
    assert Path(resolve_transfer_audio(session, out_map["Clean.wav"]).filepath) == clean_path

    # Disabling repair on Bias.wav and re-Preparing retires obsolete repaired WAV cleanly.
    tracks[1].repair_overrides = {"dc_remove": False}
    pipeline.plan(session)
    pipeline.prepare(session, str(prepared_dir))
    assert session.prepare_state == "ready"
    assert not (prepared_dir / "Bias.wav").exists()
    assert not is_repaired_transfer_track(session, next(t for t in session.output_tracks if t.filename == "Bias.wav"))


def test_phase3_repaired_traceability_no_use_processed_and_strip_silence_source(qapp, tmp_path, monkeypatch) -> None:
    _configure_offline_ptx_settings(monkeypatch, tmp_path)
    win = SessionPrepWindow()
    try:
        assert not hasattr(win.daw_controller.page, "use_processed_cb")
        rate = 8000
        raw_clean = tmp_path / "Clean.wav"
        raw_bias = tmp_path / "Bias.wav"
        rep_bias = tmp_path / "sp_02_prepared" / "Bias.wav"
        rep_bias.parent.mkdir()
        sf.write(raw_clean, np.zeros(rate), rate, subtype="PCM_16")
        sf.write(raw_bias, np.full(rate, 0.1), rate, subtype="PCM_16")
        sf.write(rep_bias, np.zeros(rate), rate, subtype="PCM_16")

        t_clean = _make_track("Clean.wav", +2.0, sr=rate, filepath=str(raw_clean))
        t_bias = _make_track("Bias.wav", +3.0, sr=rate, filepath=str(raw_bias))
        t_bias.repair_recipe = RepairRecipe(dc_remove=True)
        t_bias.processed_filepath = str(rep_bias)
        t_bias.applied_processors = ["dc_remove"]

        entries = [
            TransferEntry("Clean.wav", "Clean.wav", "Clean"),
            TransferEntry("Bias.wav", "Bias.wav", "Bias"),
        ]
        session = SessionContext(
            tracks=[t_clean, t_bias],
            output_tracks=[t_clean, t_bias],
            config={},
            processors=[PeakCappedRmsProcessor()],
            transfer_manifest=entries,
            prepare_state="ready",
        )
        dp = win.state.active_daw_processor
        session.daw_state[dp.id] = {
            "folders": [{"id": "f1", "name": "Vox", "index": 0, "folder_type": "routing", "parent_id": None}],
            "assignments": {"Clean.wav": "f1", "Bias.wav": "f1"},
            "track_order": {"f1": ["Clean.wav", "Bias.wav"]},
        }
        win.state.session = session
        win.track_table_controller.populate_setup_table()
        win.daw_controller.populate_folder_tree()

        tbl = win.daw_controller.page.setup_table
        files = {tbl.item(r, 2).text(): tbl.item(r, 2).toolTip() for r in range(tbl.rowCount())}
        assert "Clean.wav" in files
        assert "Bias.wav  [R]" in files
        assert "DC removal" in files["Bias.wav  [R]"]

        # Routing tree displays (repaired WAV) cue
        root_item = win.daw_controller.page.folder_tree.topLevelItem(0)
        child_texts = [root_item.child(i).text(0) for i in range(root_item.childCount())]
        assert any("(repaired WAV)" in text for text in child_texts)
        assert not any("Clean" in text and "(repaired WAV)" in text for text in child_texts)

        # Summary fragment reports 1/2 auto-routed, and re-Prepare needed when stale.
        assert win.daw_controller._repaired_wav_summary_fragment() == "Repaired WAVs: 1/2 auto-routed"
        assert win.daw_controller.strip_ctrl._resolve_audio_path(entries[1]) == str(rep_bias)
        session.prepare_state = "stale"
        assert win.daw_controller._repaired_wav_summary_fragment() == "Repaired WAVs: 1/2 (re-Prepare needed)"
        assert win.daw_controller.strip_ctrl._resolve_audio_path(entries[1]) == str(raw_bias)
    finally:
        dispose_window(win)


def test_session_io_v9_to_v10_migration_off_mode_roundtrip_and_cli_flag(tmp_path) -> None:
    assert CURRENT_VERSION >= 10
    v9_unity = {
        "version": 9,
        "source_dir": str(tmp_path),
        "preserve_incoming_balance": False,
        "use_processed": True,
        "tracks": {},
        "output_tracks": {},
        "session_groups": [],
        "daw_state": {},
    }
    migrated = deserialize_session_state(v9_unity)
    assert migrated["gain_staging_mode"] == GAIN_STAGING_UNITY
    assert migrated["preserve_incoming_balance"] is False
    assert migrated["use_processed"] is True

    v10_payload = serialize_session_state({
        "source_dir": str(tmp_path),
        "gain_staging_mode": GAIN_STAGING_OFF,
    })
    assert v10_payload["version"] == CURRENT_VERSION
    assert v10_payload["gain_staging_mode"] == GAIN_STAGING_OFF
    assert v10_payload["preserve_incoming_balance"] is False
    assert "use_processed" not in v10_payload
    restored = deserialize_session_state(v10_payload)
    assert restored["gain_staging_mode"] == GAIN_STAGING_OFF
    assert "use_processed" not in restored

    with pytest.raises(ValueError, match="gain_staging_mode"):
        deserialize_session_state({**v10_payload, "gain_staging_mode": "invalid"})

    # CLI --gain-staging-off runs analysis + repairs without baking Peak-Capped RMS gain.
    audio_dir = tmp_path / "cli_audio"
    audio_dir.mkdir()
    rate = 16000
    t = np.arange(3 * rate) / rate
    sig = 0.08 + 0.1 * np.sin(2 * np.pi * 400 * t)
    sf.write(audio_dir / "Bias.wav", sig, rate, subtype="FLOAT")
    report_path = tmp_path / "report.json"
    script = Path(__file__).resolve().parents[2] / "sessionprep.py"
    env = {**os.environ, "SP_LOG_LEVEL": "NONE", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            str(audio_dir),
            "--gain-staging-off",
            "--fix",
            "dc",
            "--output_folder",
            "cli_out",
            "--json",
            str(report_path),
            "-x",
        ],
        cwd=script.parent,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["session"]["config"]["gain_staging_mode"] == GAIN_STAGING_OFF
    expected = render_corrected(sig, rate, RepairRecipe(dc_remove=True))
    np.testing.assert_allclose(sf.read(audio_dir / "cli_out" / "Bias.wav")[0], expected, atol=1e-6)
