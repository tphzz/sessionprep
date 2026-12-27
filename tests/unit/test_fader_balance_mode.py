"""Unit tests for Phase 1 Faders: Preserve Mix vs Unity mode across library, CLI, and GUI."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox

from tests.unit.qt_helpers import dispose_window

from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.reports import _report_fader_lines
from sessionpreplib.signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_FADER_ONLY,
    GAIN_MODE_NONE,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    resolve_effective_gain_mode,
    resolve_track_staging,
)
from sessionprepgui.controls import ElidingStatusLabel, FaderBalanceSelector
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.report import render_summary_html
from sessionprepgui.prefs.signal_chain_preview import (
    build_dawproject_signal_chain_preview,
    build_protools_signal_chain_preview,
)
from sessionprepgui.session.io import (
    CURRENT_VERSION,
    deserialize_session_state,
    serialize_session_state,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_track(filename: str, gain_db: float, *, group: str | None = None, peak_db: float = -12.0) -> TrackContext:
    proc = PeakCappedRmsProcessor()
    sr = 48000
    samples = np.zeros((sr, 1), dtype=np.float64)
    t = TrackContext(
        filename=filename,
        filepath=f"/tmp/{filename}",
        audio_data=samples,
        samplerate=sr,
        channels=1,
        total_samples=sr,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=1.0,
        group=group,
    )
    t.processor_results[proc.id] = ProcessorResult(
        processor_id=proc.id,
        gain_db=gain_db,
        classification="Auto (RMS)",
        method="RMS",
        data={
            "gain_db_individual": gain_db,
            "mode": "Auto",
            "governing": "RMS",
            "detected_peak_db": peak_db,
            "detected_rms_db": -18.0 - gain_db,
            "target_peak": -6.0,
            "target_rms": -18.0,
            "post_peak_db": peak_db + gain_db,
            "post_rms_db": -18.0,
        },
    )
    return t


def test_resolve_effective_gain_mode_maps_preserve_vs_unity() -> None:
    # Session Gain Staging strictly governs fader & bypass behavior over any track method / legacy alias
    assert resolve_effective_gain_mode("clip_gain", preserve_balance=True) == GAIN_MODE_CLIP_AND_FADER
    assert resolve_effective_gain_mode("trim", preserve_balance=True) == GAIN_MODE_TRIM_AND_FADER
    assert resolve_effective_gain_mode(GAIN_MODE_CLIP_UNITY, preserve_balance=True) == GAIN_MODE_CLIP_AND_FADER
    assert resolve_effective_gain_mode(GAIN_MODE_TRIM_UNITY, preserve_balance=True) == GAIN_MODE_TRIM_AND_FADER
    assert resolve_effective_gain_mode(GAIN_MODE_FADER_ONLY, preserve_balance=True) == GAIN_MODE_CLIP_AND_FADER
    assert resolve_effective_gain_mode(GAIN_MODE_NONE, preserve_balance=True) == GAIN_MODE_CLIP_AND_FADER

    assert resolve_effective_gain_mode("clip_gain", preserve_balance=False) == GAIN_MODE_CLIP_UNITY
    assert resolve_effective_gain_mode("trim", preserve_balance=False) == GAIN_MODE_TRIM_UNITY
    assert resolve_effective_gain_mode(GAIN_MODE_CLIP_AND_FADER, preserve_balance=False) == GAIN_MODE_CLIP_UNITY
    assert resolve_effective_gain_mode(GAIN_MODE_TRIM_AND_FADER, preserve_balance=False) == GAIN_MODE_TRIM_UNITY
    assert resolve_effective_gain_mode("clip_gain", gain_staging_mode="off") == GAIN_MODE_NONE
    assert resolve_effective_gain_mode("trim", gain_staging_mode="off") == GAIN_MODE_NONE


def test_apply_group_gains_unity_preserves_linked_group_gain_and_zeroes_faders() -> None:
    proc = PeakCappedRmsProcessor()
    kick_in = _make_track("Kick_In.wav", +2.0, group="Drums")
    kick_out = _make_track("Kick_Out.wav", +8.0, group="Drums")
    lead_vox = _make_track("Lead_Vox.wav", -10.0)
    session = SessionContext(
        tracks=[kick_in, kick_out, lead_vox],
        config={"_fader_ceiling_db": 12.0},
        processors=[proc],
        preserve_incoming_balance=False,
    )

    apply_group_gains(session, linked_groups={"Drums"}, headroom_db=8.0, anchor=None)

    assert kick_in.processor_results[proc.id].gain_db == pytest.approx(2.0)
    assert kick_out.processor_results[proc.id].gain_db == pytest.approx(2.0)
    assert kick_out.processor_results[proc.id].data["group_limited"] is True
    assert kick_out.processor_results[proc.id].data["group_governing_track"] == "Kick_In.wav"
    assert lead_vox.processor_results[proc.id].gain_db == pytest.approx(-10.0)

    for trk in (kick_in, kick_out, lead_vox):
        pr = trk.processor_results[proc.id]
        assert pr.data["fader_offset"] == 0.0
        assert pr.data["balance_ignored"] is True
        assert "fader_rebalance_shift" not in pr.data

    summary = session.gain_staging[proc.id]
    assert summary.balance_preserved is False
    assert summary.fader_rebalance_shift == 0.0
    assert summary.anchor_offset == 0.0


def test_resolve_track_staging_unity_ignores_prepared_fader_offset(tmp_path) -> None:
    raw_file = tmp_path / "Lead.wav"
    prep_file = tmp_path / "Lead_prep.wav"
    raw_file.write_bytes(b"RIFF")
    prep_file.write_bytes(b"RIFF")

    trk = _make_track("Lead.wav", +6.0)
    trk.filepath = str(raw_file)
    trk.processed_filepath = str(prep_file)
    trk.prepared_fader_db = -6.0

    session = SessionContext(
        tracks=[trk],
        config={"_use_processed": True},
        prepare_state="ready",
        preserve_incoming_balance=False,
    )

    plan_clip = resolve_track_staging(session, trk, GAIN_MODE_CLIP_AND_FADER)
    assert plan_clip.fader_db == 0.0
    assert plan_clip.clip_gain_db == 0.0
    assert plan_clip.baked_gain_db == pytest.approx(6.0)

    plan_fader = resolve_track_staging(session, trk, GAIN_MODE_FADER_ONLY)
    assert plan_fader.fader_db == 0.0
    assert plan_fader.baked_gain_db == pytest.approx(6.0)

    session.config["_use_processed"] = False
    plan_raw = resolve_track_staging(session, trk, GAIN_MODE_CLIP_AND_FADER)
    assert plan_raw.clip_gain_db == pytest.approx(6.0)
    assert plan_raw.fader_db == 0.0


def test_peak_capped_rms_html_and_summary_render_symmetric_balance_links() -> None:
    proc = PeakCappedRmsProcessor()
    proc.configure({})
    trk = _make_track("Lead_Vox.wav", +5.0)
    session = SessionContext(tracks=[trk], config={}, processors=[proc], preserve_incoming_balance=True)
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)

    file_preserve = proc.render_html(trk.processor_results[proc.id], trk, show_balance_toggle=True)
    assert "gain_staging:unity" in file_preserve
    assert "gain_staging:off" in file_preserve

    summary_preserve = render_summary_html({"clean_count": 1, "total_ok": 1}, session=session)
    assert "Gain Staging: Preserve Mix" in summary_preserve
    assert "gain_staging:unity" in summary_preserve
    assert "gain_staging:off" in summary_preserve

    session.set_gain_staging_mode("unity")
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)

    file_unity = proc.render_html(trk.processor_results[proc.id], trk, show_balance_toggle=True)
    assert "Gain Staging: Unity (0.0 dB" in file_unity
    assert "gain_staging:preserve_mix" in file_unity
    assert "gain_staging:off" in file_unity

    summary_unity = render_summary_html({"clean_count": 1, "total_ok": 1}, session=session)
    assert "Gain Staging: Unity" in summary_unity
    assert "gain_staging:preserve_mix" in summary_unity

    session.set_gain_staging_mode("off")
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)

    file_off = proc.render_html(trk.processor_results[proc.id], trk, show_balance_toggle=True)
    assert "Gain Staging: Off" in file_off
    assert "gain_staging:preserve_mix" in file_off
    assert "gain_staging:unity" in file_off

    summary_off = render_summary_html({"clean_count": 1, "total_ok": 1}, session=session)
    assert "Gain Staging: Off" in summary_off
    assert "gain_staging:preserve_mix" in summary_off


def test_session_io_v8_to_v9_migration_and_unity_roundtrip() -> None:
    assert CURRENT_VERSION >= 10
    v8_raw = {
        "version": 8,
        "source_dir": "/tmp/session",
        "tracks": {},
        "output_tracks": {},
        "session_groups": [],
        "daw_state": {},
    }
    migrated = deserialize_session_state(v8_raw)
    assert migrated["preserve_incoming_balance"] is True
    assert migrated["gain_staging_mode"] == "preserve_mix"

    payload = serialize_session_state({
        "source_dir": "/tmp/session",
        "preserve_incoming_balance": False,
    })
    assert payload["version"] == CURRENT_VERSION
    assert payload["preserve_incoming_balance"] is False
    assert payload["gain_staging_mode"] == "unity"
    assert "use_processed" not in payload
    restored = deserialize_session_state(payload)
    assert restored["preserve_incoming_balance"] is False
    assert restored["gain_staging_mode"] == "unity"

    bad = dict(payload, preserve_incoming_balance="no")
    with pytest.raises(ValueError, match="preserve_incoming_balance"):
        deserialize_session_state(bad)


def test_fader_balance_selector_keyboard_and_eliding_label(qapp) -> None:
    selector = FaderBalanceSelector()
    events: list[bool] = []
    selector.preserve_balance_changed.connect(events.append)

    assert selector.preserve_balance() is True
    key_right = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
    selector.eventFilter(selector.buttons[0], key_right)
    assert selector.preserve_balance() is False
    assert events == [False]

    key_left = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier)
    selector.eventFilter(selector.buttons[1], key_left)
    assert selector.preserve_balance() is True
    assert events == [False, True]

    # Programmatic update must not re-emit
    selector.set_preserve_balance(False)
    assert selector.preserve_balance() is False
    assert events == [False, True]

    lbl = ElidingStatusLabel("128 input -> 128 output tracks")
    lbl.resize(80, 24)
    assert lbl.fullText() == "128 input -> 128 output tracks"
    assert lbl.toolTip() == "128 input -> 128 output tracks"
    assert lbl.minimumWidth() == 0

    browser = ReportBrowser({})
    toggles: list[bool] = []
    browser.balanceToggleRequested.connect(toggles.append)
    browser.activate_report_link(QUrl("balance:unity"))
    browser.activate_report_link(QUrl("balance:preserve"))
    assert toggles == [False, True]


def test_signal_chain_preview_reflects_unity_without_mutating_preset_combo(qapp) -> None:
    pt_trim = QComboBox()
    pt_trim.addItem("Auto", "auto")
    pt_bus = QCheckBox()
    pt_bus.setChecked(True)
    pt_pan = QDoubleSpinBox()
    pt_pan.setValue(-3.0)

    pt_preview = build_protools_signal_chain_preview([
        ("protools_trim_plugin", pt_trim),
        ("protools_stage_bus_faders", pt_bus),
        ("protools_pan_law_db", pt_pan),
    ])

    preserve_flag = [False]
    pt_preview.set_caption_context("session")
    pt_preview.set_preserve_balance_provider(lambda: preserve_flag[0])
    stage_labels = [label for label, _active in pt_preview.stages]
    assert "Clip Gain (+g)" in stage_labels
    assert "Track Fader (0 dB)" in stage_labels
    assert any("Mix Bus" in lbl and "0 dB" in lbl for lbl in stage_labels)
    assert not pt_preview._balance_notice.isHidden()
    assert "Unity (0.0 dB faders)" in pt_preview._balance_notice.text()
    assert "preset dropdown unchanged" not in pt_preview._balance_notice.text()

    dp_method = QComboBox()
    dp_method.addItem("Slot 1 VST3 Trim", "trim")
    dp_trim = QComboBox()
    dp_trim.addItem("Auto", "auto")
    dp_apply = QCheckBox()
    dp_apply.setChecked(True)
    dp_bus = QCheckBox()
    dp_bus.setChecked(True)
    dp_pan = QDoubleSpinBox()
    dp_pan.setValue(-3.0)

    dp_preview = build_dawproject_signal_chain_preview([
        ("dawproject_track_gain_method", dp_method),
        ("dawproject_trim_plugin", dp_trim),
        ("dawproject_apply_trim_gain", dp_apply),
        ("dawproject_stage_bus_faders", dp_bus),
        ("dawproject_pan_law_db", dp_pan),
    ])
    dp_preview.set_preserve_balance_provider(lambda: preserve_flag[0])
    dp_labels = [label for label, _active in dp_preview.stages]
    assert "Track Fader (0 dB)" in dp_labels
    assert any("Mix Bus" in lbl and "0 dB" in lbl for lbl in dp_labels)
    assert dp_method.currentData() == "trim"

    preserve_flag[0] = True
    pt_preview.refresh()
    assert not pt_preview._balance_notice.isHidden()
    assert "Preserve Mix (inverse faders)" in pt_preview._balance_notice.text()
    assert "Track Fader (\u2212g)" in [label for label, _ in pt_preview.stages]


def test_cli_unity_faders_report_heading() -> None:
    trk = _make_track("Kick.wav", +4.0)
    session = SessionContext(tracks=[trk], config={}, preserve_incoming_balance=False)
    outcomes = {
        "Kick.wav": {
            "status": "written",
            "gain_applied_db": 4.0,
            "fader_db": 0.0,
            "classification": "Auto (RMS)",
            "applied_repairs": [],
            "planned_repairs": [],
            "boundary_settling": [],
        }
    }
    lines = _report_fader_lines(session, outcomes)
    assert any("Unity 0.0 dB" in line for line in lines)


def test_mainwindow_balance_toggle_syncs_phases_and_keeps_prepare_ready(qapp, tmp_path) -> None:
    from sessionpreplib.models import TransferEntry
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        proc = PeakCappedRmsProcessor()
        proc.configure({})
        wav_path = tmp_path / "Lead.wav"
        wav_path.write_bytes(b"RIFF")
        trk = _make_track("Lead.wav", +5.0)
        trk.filepath = str(wav_path)
        entry = TransferEntry(entry_id="e1", output_filename="Lead.wav", daw_track_name="Lead")
        win.state.session_overrides.update({
            "analysis.fader_headroom_mode": "custom",
            "analysis.fader_headroom_db": 0.0,
        })
        session = SessionContext(
            tracks=[trk],
            output_tracks=[trk],
            config={"_fader_ceiling_db": 12.0, "fader_headroom_mode": "custom", "fader_headroom_db": 0.0},
            processors=[proc],
            transfer_manifest=[entry],
            prepare_state="ready",
            preserve_incoming_balance=True,
        )
        apply_group_gains(session, linked_groups=set(), headroom_db=0.0, anchor=None)
        win.state.session = session
        win.state.summary = {"clean_count": 1, "total_ok": 1}
        win.state.current_track = trk

        # Switch to Unity via Phase 1 selector
        win.topology_controller.page.balance_selector.buttons[1].click()
        assert win.state.preserve_incoming_balance is False
        assert session.preserve_incoming_balance is False
        assert trk.processor_results[proc.id].data["fader_offset"] == 0.0
        assert session.prepare_state == "ready"  # non-destructive toggle

        # Phase 3 setup table stays a pure 6-column assignment sources table
        setup_tbl = win.daw_controller.page.setup_table
        assert setup_tbl.rowCount() == 1
        assert setup_tbl.columnCount() == 6
        assert setup_tbl.item(0, 0).text() == "Lead"

        # Toggle back via Phase 2 Summary link -> syncs Phase 1 switch back to Preserve Mix
        win.phase2_page.summary_view.activate_report_link(QUrl("balance:preserve"))
        assert win.state.preserve_incoming_balance is True
        assert win.topology_controller.page.balance_selector.preserve_balance() is True
        assert trk.processor_results[proc.id].data["fader_offset"] == pytest.approx(-5.0)
    finally:
        dispose_window(win)


def test_daw_controller_fader_only_unity_warning_and_summary(qapp) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        assert not hasattr(win.daw_controller.page, "use_processed_cb")
        assert not hasattr(win.daw_controller.page, "gain_staging_warning_banner")
        assert not hasattr(win.daw_controller.page, "set_gain_staging_warning")
        assert not hasattr(win.daw_controller, "_sync_fader_only_warning")

        win.analysis_controller.set_gain_staging_mode("unity")
        opts = win.daw_controller._protools_ptx_options()
        assert opts["track_gain_method"] == "clip_gain"
        assert opts["gain_mode"] == GAIN_MODE_CLIP_UNITY

        win.analysis_controller.set_gain_staging_mode("off")
        opts_off = win.daw_controller._protools_ptx_options()
        assert opts_off["gain_mode"] == GAIN_MODE_NONE
        assert opts_off["stage_bus_faders"] is False
    finally:
        dispose_window(win)


def test_real_audio_peak_capped_rms_bit_exact_invariance_between_preserve_and_unity() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Kick In (loud transient), Kick Out (quiet, linked in Drums), Lead Vox (quiet RMS), ISP burst, NaN track
    kick_in_sig = (0.35 * np.sin(2 * np.pi * 60.0 * t))[:, None]
    kick_out_sig = (0.04 * np.sin(2 * np.pi * 80.0 * t))[:, None]
    vox_sig = (0.025 * np.sin(2 * np.pi * 440.0 * t))[:, None]
    nan_sig = np.array([[0.1], [np.nan], [0.1], [0.0]], dtype=np.float64)

    def _run_session(preserve: bool) -> tuple[SessionContext, dict[str, np.ndarray]]:
        proc = PeakCappedRmsProcessor()
        proc.configure({"target_rms": -18.0, "target_peak": -6.0, "max_gain_db": 24.0})
        specs = [
            ("Kick_In.wav", kick_in_sig.copy(), "Drums"),
            ("Kick_Out.wav", kick_out_sig.copy(), "Drums"),
            ("Lead_Vox.wav", vox_sig.copy(), None),
            ("Corrupt.wav", nan_sig.copy(), None),
        ]
        tracks: list[TrackContext] = []
        for fn, sig, grp in specs:
            trk = TrackContext(
                filename=fn, filepath=f"/tmp/{fn}", audio_data=sig,
                samplerate=sr, channels=1, total_samples=len(sig),
                bitdepth="24-bit", subtype="PCM_24", duration_sec=len(sig) / sr,
                group=grp,
            )
            trk.processor_results[proc.id] = proc.process(trk)
            tracks.append(trk)
        session = SessionContext(
            tracks=tracks,
            config={"_fader_ceiling_db": 12.0},
            processors=[proc],
            preserve_incoming_balance=preserve,
        )
        apply_group_gains(session, linked_groups={"Drums"}, headroom_db=8.0, anchor=None)
        rendered: dict[str, np.ndarray] = {}
        for trk in tracks:
            pr = trk.processor_results[proc.id]
            if not pr.error:
                out = proc.apply(trk, pr)
                assert np.all(np.isfinite(out))
                rendered[trk.filename] = out
        return session, rendered

    s_pres, out_pres = _run_session(True)
    s_unity, out_unity = _run_session(False)

    assert set(out_pres) == set(out_unity)
    for fn in out_pres:
        assert np.array_equal(out_pres[fn], out_unity[fn])

    by_pres = {t.filename: t.processor_results["bimodal_normalize"] for t in s_pres.tracks}
    by_unity = {t.filename: t.processor_results["bimodal_normalize"] for t in s_unity.tracks}

    # Linked Drums group keeps identical governing gain in both modes
    assert by_unity["Kick_In.wav"].gain_db == pytest.approx(by_pres["Kick_In.wav"].gain_db)
    assert by_unity["Kick_Out.wav"].gain_db == pytest.approx(by_unity["Kick_In.wav"].gain_db)
    assert by_unity["Kick_Out.wav"].data["group_limited"] is True
    assert by_unity["Lead_Vox.wav"].gain_db == pytest.approx(by_pres["Lead_Vox.wav"].gain_db)

    # Corrupt NaN track quarantined cleanly in both modes
    assert by_unity["Corrupt.wav"].error is not None
    assert by_unity["Corrupt.wav"].gain_db == 0.0

    # Unity zeroes all faders without negative zero; Preserve Mix sets non-zero inverse faders
    for pr in by_unity.values():
        fader = float(pr.data["fader_offset"])
        assert fader == 0.0 and not np.signbit(fader)
        assert pr.data["balance_ignored"] is True
    assert abs(float(by_pres["Lead_Vox.wav"].data["fader_offset"])) > 1.0


def test_signal_flow_multi_bus_unity_uses_trim_only_and_zero_bus_faders() -> None:
    from sessionpreplib.signal_flow import (
        LeafAudioInput,
        MixerInsert,
        MixerSession,
        MixerTrack,
        TrimPluginInfo,
        build_signal_flow,
        signal_flow_attenuate_only,
    )

    # Verify signal_flow_attenuate_only across all modes
    for mode in (
        GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_CLIP_UNITY,
        GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY,
        GAIN_MODE_FADER_ONLY, GAIN_MODE_NONE,
    ):
        assert signal_flow_attenuate_only(mode, preserve_balance=False) is False
    assert signal_flow_attenuate_only(GAIN_MODE_CLIP_AND_FADER, preserve_balance=True) is True
    assert signal_flow_attenuate_only(GAIN_MODE_TRIM_AND_FADER, preserve_balance=True) is True
    assert signal_flow_attenuate_only(GAIN_MODE_FADER_ONLY, preserve_balance=True) is True
    assert signal_flow_attenuate_only(GAIN_MODE_CLIP_UNITY, preserve_balance=True) is False
    assert signal_flow_attenuate_only(GAIN_MODE_TRIM_UNITY, preserve_balance=True) is False

    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    # Two tracks into Drums Bus + a third Pad directly into Mix Bus -> BOTH busses require Slot A Trim
    sig_a = (0.35 * np.sin(2 * np.pi * 110.0 * t))[:, None]
    sig_b = (0.35 * np.sin(2 * np.pi * 220.0 * t))[:, None]
    sig_pad = (0.35 * np.sin(2 * np.pi * 330.0 * t))[:, None]

    trim_info = TrimPluginInfo(
        plugin_id="trim", plugin_name="Avid Trim", gain_db=0.0,
        min_db=-12.0, max_db=12.0, is_active=True, is_bypassed=False, is_clean_donor=True,
    )
    mixer = MixerSession(
        tracks=(
            MixerTrack(name="Kick", track_type="Audio", format="Mono", index=0, output_bus="Drums Bus", volume_db=0.0),
            MixerTrack(name="Snare", track_type="Audio", format="Mono", index=1, output_bus="Drums Bus", volume_db=0.0),
            MixerTrack(name="Pad", track_type="Audio", format="Mono", index=2, output_bus="Mix Bus", volume_db=0.0),
            MixerTrack(
                name="Drums Bus", track_type="Aux", format="Stereo", index=3, input_bus="Drums Bus",
                output_bus="Mix Bus", volume_db=0.0,
                inserts=(
                    MixerInsert(slot_index=0, plugin_name="Avid Trim", plugin_identifier="trim"),
                    MixerInsert(slot_index=1, plugin_name="SSL Bus Comp", plugin_identifier="ssl"),
                ),
                slot_a_trim=trim_info,
            ),
            MixerTrack(
                name="Mix Bus", track_type="Aux", format="Stereo", index=4, input_bus="Mix Bus",
                output_bus="Out 1-2", volume_db=0.0,
                inserts=(
                    MixerInsert(slot_index=0, plugin_name="Avid Trim", plugin_identifier="trim"),
                    MixerInsert(slot_index=1, plugin_name="SSL Bus Comp", plugin_identifier="ssl"),
                ),
                slot_a_trim=trim_info,
            ),
        ),
    )
    leaves = {
        "kick": LeafAudioInput(samples=sig_a, samplerate=sr),
        "snare": LeafAudioInput(samples=sig_b, samplerate=sr),
        "pad": LeafAudioInput(samples=sig_pad, samplerate=sr),
    }

    for preset in (GAIN_MODE_CLIP_AND_FADER, GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_FADER_ONLY, GAIN_MODE_NONE):
        eff = resolve_effective_gain_mode(preset, preserve_balance=False)
        graph = build_signal_flow(
            mixer, None, {"target_rms": -18.0, "target_peak": -6.0},
            stage_bus_faders=True,
            attenuate_only=signal_flow_attenuate_only(eff, preserve_balance=False),
            strict_slot_a=False,
            allow_leaf_convergence=False,
            leaf_loader=lambda name: leaves.get(name.lower()),
            leaf_gains={"Kick": (0.0, 0.0), "Snare": (0.0, 0.0), "Pad": (0.0, 0.0)},
        )
        for bus_name in ("Drums Bus", "Mix Bus"):
            node = graph.nodes[bus_name]
            assert node.staging_strategy == "trim_only"
            assert node.recommended_fader_db == 0.0
            assert abs(node.recommended_trim_db) > 0.1
        assert graph.balance_validation["status"] == "verified"
        assert graph.balance_validation["converged"] is True


def test_post_prepare_bidirectional_toggle_and_multi_source_conflict(tmp_path) -> None:
    from sessionpreplib.gain_staging import sync_output_track_gain_state
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource

    proc = PeakCappedRmsProcessor()
    proc.configure({})
    raw_a = tmp_path / "A.wav"
    prep_a = tmp_path / "A_prep.wav"
    raw_b = tmp_path / "B.wav"
    prep_ab = tmp_path / "AB_prep.wav"
    for p in (raw_a, prep_a, raw_b, prep_ab):
        p.write_bytes(b"RIFF")

    trk_a = _make_track("A.wav", +6.0)
    trk_a.filepath = str(raw_a)
    trk_a.processed_filepath = str(prep_a)
    trk_a.applied_processors = ["bimodal_normalize"]
    trk_a.prepared_fader_db = 0.0  # prepared with baked gain while in Unity mode

    trk_b = _make_track("B.wav", -4.0)
    trk_b.filepath = str(raw_b)

    out_1to1 = _make_track("A.wav", +6.0)
    out_1to1.filepath = str(raw_a)
    out_1to1.processed_filepath = str(prep_a)
    out_1to1.applied_processors = ["bimodal_normalize"]
    out_1to1.prepared_fader_db = 0.0

    out_multi = _make_track("AB.wav", +6.0)
    out_multi.filepath = str(prep_ab)
    out_multi.processed_filepath = str(prep_ab)
    out_multi.applied_processors = ["bimodal_normalize"]
    out_multi.prepared_fader_db = 0.0

    topo = TopologyMapping(entries=[
        TopologyEntry(
            output_filename="A.wav", output_channels=1,
            sources=[TopologySource("A.wav", [ChannelRoute(0, 0)])],
        ),
        TopologyEntry(
            output_filename="AB.wav", output_channels=2,
            sources=[
                TopologySource("A.wav", [ChannelRoute(0, 0)]),
                TopologySource("B.wav", [ChannelRoute(0, 1)]),
            ],
        ),
    ])
    session = SessionContext(
        tracks=[trk_a, trk_b],
        output_tracks=[out_1to1, out_multi],
        config={"_fader_ceiling_db": 12.0, "_use_processed": True},
        processors=[proc],
        topology=topo,
        prepare_state="ready",
        preserve_incoming_balance=True,
    )
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
    conflict = sync_output_track_gain_state(session)
    assert conflict is True
    expected_fader_a = float(trk_a.processor_results[proc.id].data["fader_offset"])
    assert expected_fader_a < -1.0
    assert out_1to1.prepared_fader_db == pytest.approx(expected_fader_a)
    plan_pres = resolve_track_staging(session, out_1to1, GAIN_MODE_CLIP_AND_FADER)
    assert plan_pres.fader_db == pytest.approx(expected_fader_a)
    assert plan_pres.prepared_fader_db == pytest.approx(expected_fader_a)

    # Toggling back to Unity zeroes both fader_db and prepared_fader_db with no conflict
    session.preserve_incoming_balance = False
    apply_group_gains(session, linked_groups=set(), headroom_db=8.0, anchor=None)
    conflict_unity = sync_output_track_gain_state(session)
    assert conflict_unity is False
    assert out_1to1.prepared_fader_db == 0.0
    plan_unity = resolve_track_staging(session, out_1to1, GAIN_MODE_CLIP_AND_FADER)
    assert plan_unity.fader_db == 0.0
    assert plan_unity.prepared_fader_db == 0.0


def test_batch_rehydrate_preserves_unity_fader_mode(tmp_path) -> None:
    from types import SimpleNamespace
    from sessionprepgui.batch.manager import BatchManager

    mgr = BatchManager(SimpleNamespace(config={}))
    session = mgr._rehydrate_session(
        {
            "source_dir": str(tmp_path),
            "tracks": [],
            "output_tracks": [],
            "preserve_incoming_balance": False,
            "daw_state": {},
        },
    )
    assert session.preserve_incoming_balance is False


def test_topology_toolbar_eliding_label_visible_and_space_key_isolated(qapp) -> None:
    from PySide6.QtCore import QEvent
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        win.resize(1280, 800)
        win.show()
        win.topology_controller.page.status_label.setText("24 input \u2192 24 output tracks")
        qapp.processEvents()
        assert win.topology_controller.page.status_label.width() > 0
        assert win.topology_controller.page.status_label.text() != ""

        win.resize(1600, 900)
        qapp.processEvents()
        assert win.topology_controller.page.status_label.width() > 0

        selector = win.topology_controller.page.balance_selector
        override_ev = QKeyEvent(
            QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier,
        )
        handled = selector.eventFilter(selector.buttons[0], override_ev)
        assert handled is True
        assert override_ev.isAccepted() is True
    finally:
        dispose_window(win)


def test_config_preview_auto_refreshes_and_repair_worker_preserves_unity_mode(qapp) -> None:
    from sessionprepgui.analysis.worker import RepairPlanWorker
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        for daw_label in ("Pro Tools", "DAWproject", "REAPER", "Logic Pro", "Fender Studio Pro", "Cubase / Nuendo"):
            assert win.config_controller.select_daw_processor_page(daw_label)
        assert len(win.config_controller._signal_chain_previews) == 6
        win.state.preserve_incoming_balance = False
        qapp.processEvents()
        for prev in win.config_controller._signal_chain_previews:
            assert not prev._balance_notice.isHidden()
            assert "Unity (0.0 dB faders)" in prev._balance_notice.text()

        win.state.preserve_incoming_balance = True
        qapp.processEvents()
        for prev in win.config_controller._signal_chain_previews:
            assert not prev._balance_notice.isHidden()
            assert "Preserve Mix (inverse faders)" in prev._balance_notice.text()

        trk = _make_track("Vox.wav", +4.0)
        session = SessionContext(tracks=[trk], config={}, preserve_incoming_balance=False)
        worker = RepairPlanWorker(session, [trk], {})
        assert worker.preserve_incoming_balance is False
    finally:
        dispose_window(win)


def test_report_browser_enter_activates_balance_link_and_daw_clear_clears_warning(qapp) -> None:
    from PySide6.QtGui import QTextCursor
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionprepgui.prefs.signal_chain_preview import compute_dawproject_signal_chain

    browser = ReportBrowser({})
    toggles: list[bool] = []
    browser.balanceToggleRequested.connect(toggles.append)
    browser.setHtml('<a href="balance:unity">Switch to Unity</a>')
    cursor = browser.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    cursor.movePosition(QTextCursor.MoveOperation.Right)
    browser.setTextCursor(cursor)
    ret_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    browser.keyPressEvent(ret_ev)
    assert toggles == [False]

    # Truthful fader fallback in DAWproject signal chain when apply_trim_gain=False
    stages_fallback = compute_dawproject_signal_chain(
        gain_mode=GAIN_MODE_TRIM_AND_FADER,
        insert_track_trim=True,
        trim_plugin="auto",
        apply_trim_gain=False,
        stage_bus_faders=True,
        pan_law_db=-3.0,
        preserve_balance=False,
    )
    assert any("fader fallback" in lbl for lbl, _ in stages_fallback)
    assert not any("0 dB faders" in lbl for lbl, _ in stages_fallback)

    win = SessionPrepWindow()
    try:
        assert not hasattr(win.daw_controller.page, "gain_staging_warning_banner")
        win.daw_controller.clear_workspace()
    finally:
        dispose_window(win)


def test_cli_unity_faders_args_generate_report_and_save_json(tmp_path, monkeypatch) -> None:
    import json
    import sys
    from pathlib import Path

    root_dir = Path(__file__).resolve().parents[2]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import sessionprep as cli_mod
    from sessionpreplib.reports import generate_report, save_json

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", str(tmp_path), "--unity-faders"])
    ns1 = cli_mod.parse_arguments()
    assert ns1.unity_faders is True
    monkeypatch.setattr(sys, "argv", ["sessionprep.py", str(tmp_path), "--ignore-balance"])
    ns2 = cli_mod.parse_arguments()
    assert ns2.unity_faders is True

    trk = _make_track("Kick.wav", +4.0)
    session = SessionContext(tracks=[trk], config={}, preserve_incoming_balance=False)
    session.execution_receipts.executed_files["Kick.wav"] = {
        "gain_db": 4.0,
        "fader_db": 0.0,
        "classification": "Auto (RMS)",
        "applied_processors": ["bimodal_normalize"],
    }
    report_path = tmp_path / "report.txt"
    generate_report(session, {}, str(report_path), [])
    report_txt = report_path.read_text(encoding="utf-8")
    assert "Unity 0.0 dB" in report_txt
    assert "Leave track faders at 0.0 dB unity" in report_txt

    json_path = tmp_path / "report.json"
    save_json(session, {}, str(json_path), [])
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["session"]["config"]["preserve_incoming_balance"] is False


def test_signal_flow_tab_chrome_truthful_fader_fallback(qapp) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        win.state.preserve_incoming_balance = False
        panel = win.daw_controller.page.signal_flow_panel
        panel.set_daw_context("protools")
        # When bus faders are all 0.0 dB, status pill truthfully reports Unity 0 dB
        unity_graph = {
            "recommended_bus_faders": {"Drums": 0.0},
            "recommended_slot_a_trims": {"Drums": -4.0},
            "balance_validation": {"status": "verified", "summary": "Unity-fader staging active (1 busses staged)"},
            "nodes": {
                "Drums": {
                    "track_name": "Drums", "track_type": "Aux", "classification": "Transient",
                    "staged": True, "recommended_fader_db": 0.0, "auto_fader_db": 0.0,
                    "slot_a_trim_plugin": "TrackControl", "recommended_trim_db": -4.0,
                    "staging_strategy": "trim_only", "net_gain_delta_db": -4.0,
                },
            },
        }
        panel.show_graph(unity_graph, staging_enabled=True)
        assert "Unity 0 dB" in panel.status_pill.text()
        assert "Slot A Trim \u00b7 0 dB Faders" in panel.table.item(0, 0).text()

        # Non-Pro Tools Slot-1 DAWs (e.g. default Blank REAPER on clean CI) report Slot 1 Trim
        panel.set_daw_context("reaper")
        panel.show_graph(unity_graph, staging_enabled=True)
        assert "Unity 0 dB" in panel.status_pill.text()
        assert "Slot 1 Trim \u00b7 0 dB Faders" in panel.table.item(0, 0).text()
        panel.set_daw_context("protools")

        # When a bus falls back to non-zero fader attenuation, do NOT falsely claim Unity 0 dB
        panel.show_graph(
            {
                "recommended_bus_faders": {"Drums": -6.0},
                "recommended_slot_a_trims": {},
                "balance_validation": {"status": "verified", "summary": "Unity-fader staging active (1 busses staged)"},
                "nodes": {
                    "Drums": {
                        "track_name": "Drums", "track_type": "Aux", "classification": "Transient",
                        "staged": True, "recommended_fader_db": -6.0, "auto_fader_db": -6.0,
                        "staging_strategy": "fader_only", "net_gain_delta_db": -6.0,
                    },
                },
            },
            staging_enabled=True,
        )
        assert "Unity 0 dB" not in panel.status_pill.text()
        assert "Balance verified" not in panel.status_pill.text()
        assert "Bus staging" in panel.status_pill.text()
        assert "Inverse Fader" not in panel.table.item(0, 0).text()
        drums_row = panel._row_by_node["Drums"]
        assert panel.table.item(drums_row, 8).text() == "-6.0"
        assert win.daw_controller.page.right_tabs.tabText(1) == "Signal Flow"
    finally:
        dispose_window(win)


def test_sync_output_track_gain_state_handles_split_stereo_and_active_plus_skip_conflict(tmp_path) -> None:
    from sessionpreplib.gain_staging import sync_output_track_gain_state
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource

    proc = PeakCappedRmsProcessor()
    proc.configure({})

    # 1. Split-stereo 1:1 output (Guitar_LR.wav -> Guitar_L.wav) prepared in Unity, toggled to Preserve Mix
    src_gtr = _make_track("Guitar_LR.wav", +6.0)
    out_gtr_l = _make_track("Guitar_L.wav", +6.0)
    out_gtr_l.processor_results[proc.id].data["fader_offset"] = 0.0
    out_gtr_l.processor_results[proc.id].data["balance_ignored"] = True
    out_gtr_l.applied_processors = ["bimodal_normalize"]
    out_gtr_l.prepared_fader_db = 0.0

    # 2. Multi-source output combining active (+6 dB) with Skip (0 dB) -> must flag conflict
    src_a = _make_track("A.wav", +6.0)
    src_skip = _make_track("B_Skip.wav", 0.0)
    src_skip.processor_results[proc.id].classification = "Skip"
    src_skip.processor_results[proc.id].gain_db = 0.0
    out_skip_mix = _make_track("AB_Skip.wav", +6.0)
    out_skip_mix.applied_processors = ["bimodal_normalize"]
    out_skip_mix.prepared_fader_db = 0.0

    # 3. Multi-source output combining active (+6 dB) with Silent -> no conflict, restores -6 dB
    src_sil = _make_track("C_Silent.wav", 0.0)
    src_sil.processor_results[proc.id].classification = "Silent"
    src_sil.processor_results[proc.id].gain_db = 0.0
    out_sil_mix = _make_track("AC_Silent.wav", +6.0)
    out_sil_mix.applied_processors = ["bimodal_normalize"]
    out_sil_mix.prepared_fader_db = 0.0

    topo_clean = TopologyMapping(entries=[
        TopologyEntry(
            "Guitar_L.wav", 1, [TopologySource("Guitar_LR.wav", [ChannelRoute(0, 0)])],
        ),
        TopologyEntry(
            "AC_Silent.wav", 2, [
                TopologySource("A.wav", [ChannelRoute(0, 0)]),
                TopologySource("C_Silent.wav", [ChannelRoute(0, 1)]),
            ],
        ),
    ])
    session = SessionContext(
        tracks=[src_gtr, src_a, src_skip, src_sil],
        output_tracks=[out_gtr_l, out_sil_mix],
        config={"_fader_ceiling_db": 12.0},
        processors=[proc],
        topology=topo_clean,
        preserve_incoming_balance=True,
    )
    apply_group_gains(session, linked_groups=set(), headroom_db=0.0, anchor=None)
    assert sync_output_track_gain_state(session) is False
    assert out_gtr_l.processor_results[proc.id].data["fader_offset"] == pytest.approx(-6.0)
    assert out_gtr_l.processor_results[proc.id].data["balance_ignored"] is False
    assert out_gtr_l.prepared_fader_db == pytest.approx(-6.0)
    assert out_sil_mix.prepared_fader_db == pytest.approx(-6.0)

    # Adding active + Skip multi-source route MUST flag conflict
    session.topology.entries.append(
        TopologyEntry(
            "AB_Skip.wav", 2, [
                TopologySource("A.wav", [ChannelRoute(0, 0)]),
                TopologySource("B_Skip.wav", [ChannelRoute(0, 1)]),
            ],
        )
    )
    session.output_tracks.append(out_skip_mix)
    assert sync_output_track_gain_state(session) is True
