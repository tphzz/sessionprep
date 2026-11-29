"""GUI unit tests for Pro Tools Strip Silence (Preferences, Groups, Phase 3 live preview, Phase 2 boundary)."""

from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication
import pytest
import soundfile as sf

from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionpreplib.strip_silence import (
    DEFAULT_STRIP_OPT_IN_GROUPS,
    STRIP_OVERRIDE_FOLLOW,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_FORCE_ON,
    STRIP_SCOPE_OFF,
    StripRegion,
)
from sessionprepgui.daw.controller import DawTransferController
from sessionprepgui.daw.gap_mode_selector import (
    GAP_MODE_PLAY,
    GAP_MODE_SKIP,
    GAP_MODE_STOP,
)
from sessionprepgui.daw.strip_controller import (
    active_clip_end_sample,
    next_kept_playback_sample,
    resolve_playback_start,
)
from sessionprepgui.prefs.config_pages import GroupsTableWidget
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.param_form import SliderSpinWidget
from sessionprepgui.session.io import _validate_daw_state, _validate_editable_fields
from sessionprepgui.settings import _DEFAULT_GROUPS, build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.tracks.groups_controller import GroupsController
from sessionprepgui.tracks.phase2_page import Phase2Page
from sessionprepgui.tracks.table_controller import TrackTableController
from sessionprepgui.tracks.table_widgets import _PHASE_SETUP


class _DummyShell:
    def __init__(self, parent=None) -> None:
        self._parent = parent
        self.statuses: list[str] = []

    def dialog_parent(self):
        return self._parent

    def current_phase(self) -> int:
        return _PHASE_SETUP

    def register_phase_progress_layout(self, _phase: int, _layout) -> None:
        pass

    def is_batch_mode(self) -> bool:
        return False

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass

    def show_status(self, msg: str) -> None:
        self.statuses.append(msg)

    def progress_start(self, _msg: str) -> None:
        pass

    def progress_message(self, _msg: str) -> None:
        pass

    def progress_value(self, _cur: int, _total: int) -> None:
        pass

    def progress_finish(self, _msg: str) -> None:
        pass

    def progress_fail(self, _msg: str) -> None:
        pass


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _spin_until(qapp: QApplication, predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for async GUI condition"


def _write_burst_wav(path: Path, sr: int = 48000, *, silent: bool = False) -> None:
    n = sr * 6
    audio = np.zeros((n, 1), dtype=np.float32)
    if not silent:
        t1 = np.arange(int(0.5 * sr), dtype=np.float32) / sr
        burst = (0.5 * np.sin(2.0 * np.pi * 220.0 * t1)).astype(np.float32)
        audio[int(0.5 * sr) : int(1.0 * sr), 0] = burst
        audio[int(3.5 * sr) : int(4.0 * sr), 0] = burst
    sf.write(str(path), audio, sr, subtype="PCM_24")


def _build_phase3_fixture(tmp_path: Path):
    kick_wav, snare_wav = tmp_path / "01_Kick.wav", tmp_path / "02_Snare.wav"
    bass_wav, quiet_wav = tmp_path / "03_Bass.wav", tmp_path / "04_Quiet.wav"
    _write_burst_wav(kick_wav)
    _write_burst_wav(snare_wav)
    _write_burst_wav(bass_wav)
    _write_burst_wav(quiet_wav, silent=True)

    cfg = build_defaults()
    pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_transfer_backend"] = "offline_ptx"
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]

    state = WorkspaceState(config=cfg)
    state.source_dir = str(tmp_path)
    state.session_groups = [dict(g) for g in _DEFAULT_GROUPS]
    tracks = [
        TrackContext(filename=p.name, filepath=str(p), audio_data=None, channels=1, samplerate=48000, bitdepth=24, subtype="PCM_24", duration_sec=6.0, total_samples=48000 * 6, group=g)
        for p, g in ((kick_wav, "Kick"), (snare_wav, "Kick"), (bass_wav, "Bass"), (quiet_wav, "VOX"))
    ]
    manifest = [
        TransferEntry(entry_id=t.filename, output_filename=t.filename, daw_track_name=t.filename[:-4], group=t.group)
        for t in tracks
    ]
    state.session = SessionContext(config={}, tracks=list(tracks), output_tracks=list(tracks), transfer_manifest=manifest, daw_state={})
    shell = _DummyShell()
    daw_ctrl = DawTransferController(
        state, shell, on_capture_session_state=lambda: {}, on_enqueue_batch_item=lambda _i: False, on_is_prepare_running=lambda: False,
    )
    tbl_ctrl = TrackTableController(state, shell, track_table=daw_ctrl.page.setup_table, setup_table=daw_ctrl.page.setup_table)  # type: ignore[arg-type]
    tbl_ctrl.setup_table_populated.connect(daw_ctrl.strip_ctrl.refresh_setup_table_cells)
    assert isinstance(state.active_daw_processor, ProToolsDawProcessor)
    daw_ctrl.sync_protools_ui_mode()
    tbl_ctrl.populate_setup_table()
    return state, shell, daw_ctrl, tbl_ctrl


def test_preferences_groups_default_opt_ins_and_new_group_defaults_true(qapp):
    table = GroupsTableWidget(color_provider=lambda: ([], lambda _n: None))
    try:
        table.set_groups(_DEFAULT_GROUPS)
        assert table._table.columnCount() == 7
        by_name = {g["name"].lower(): g["strip_silence"] for g in table.get_groups()}
        for name in DEFAULT_STRIP_OPT_IN_GROUPS:
            assert by_name[name] is True
        assert by_name["bass"] is False and by_name["oh"] is False and by_name["room"] is False

        modified_hits: list[bool] = []
        table.groups_changed.connect(lambda: modified_hits.append(True))
        table._on_add()
        updated = table.get_groups()
        assert len(updated) == len(_DEFAULT_GROUPS) + 1
        assert updated[-1]["strip_silence"] is True and modified_hits
        assert table.apply_filter("kick") >= 1
    finally:
        table.deleteLater()


def test_preferences_protools_strip_silence_card_help_and_slider_guards(qapp):
    dlg = PreferencesDialog(build_defaults(), initial_preset_section="daw_processors.protools")
    try:
        dlg.resize(1280, 760)
        dlg.show()
        qapp.processEvents()
        widgets = dict(dlg._cfg_widgets["daw_processors.protools"])
        thr = widgets["protools_strip_threshold_db"]
        assert isinstance(thr, SliderSpinWidget) and thr.value() == pytest.approx(-60.0)
        assert thr.spin.suffix() == " dB"

        # Unfocused wheel ignored; Space ShortcutOverride accepted
        thr.slider.clearFocus()
        wheel = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPointF(0, 120).toPoint(), QPointF(0, 120).toPoint(), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(thr.slider, wheel)
        assert thr.value() == pytest.approx(-60.0)
        sp_ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(thr.slider, sp_ev)
        assert sp_ev.isAccepted()

        # Help controller unwraps SliderSpinWidget children for focus/F1
        assert thr.slider in dlg._preset_help_ctrl._editor_to_entry
        assert thr.spin in dlg._preset_help_ctrl._editor_to_entry
        dlg._preset_help_ctrl.show_help_for_widget(thr._param_spec, thr)
        assert dlg._preset_help_ctrl.is_help_visible()

        # Narrow container (<340 px) hides slider; Scope = Off disables 7 dependent rows
        standalone = SliderSpinWidget(thr._param_spec, -60.0)
        standalone.show()
        standalone.resize(260, 28)
        qapp.processEvents()
        assert not standalone.slider.isVisible() and standalone.spin.isVisible()
        standalone.close()
        standalone.deleteLater()

        scope_combo = widgets["protools_strip_scope"]
        scope_combo.setCurrentIndex(scope_combo.findData("off"))
        qapp.processEvents()
        assert not thr.isEnabled()
        scope_combo.setCurrentIndex(scope_combo.findData("group_opt_in"))
        qapp.processEvents()
        assert thr.isEnabled()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_phase2_has_zero_strip_silence_ui_and_preserves_group_flag(qapp):
    p2 = Phase2Page(detector_help={})
    try:
        headers = [p2.track_table.horizontalHeaderItem(c).text() for c in range(p2.track_table.columnCount())]
        assert not any("strip" in h.lower() for h in headers)
        assert not hasattr(p2, "strip_bar") and not hasattr(p2, "strip_toggle_btn")

        state = WorkspaceState(config=build_defaults())
        state.session_groups = [dict(g) for g in _DEFAULT_GROUPS]
        ctrl = GroupsController(state, _DummyShell(), track_table=p2.track_table)
        try:
            assert ctrl.page.table.columnCount() == 6
            ctrl.populate_groups_tab()
            ctrl.add_group_row()
            ctrl.sync_session_groups()
            by_name = {g["name"]: g["strip_silence"] for g in state.session_groups}
            assert by_name["Kick"] is True and by_name["Bass"] is False
            assert state.session_groups[-1]["strip_silence"] is True
        finally:
            ctrl.page.deleteLater()
    finally:
        p2.deleteLater()


def test_phase3_live_preview_slider_all_silent_and_space_guards(qapp, tmp_path):
    state, _shell, daw_ctrl, _tbl = _build_phase3_fixture(tmp_path)
    page = daw_ctrl.page
    page.resize(1500, 860)
    page.show()
    qapp.processEvents()
    try:
        # Auto-expands by default in Phase 3 when >= 1 track has Strip Silence = On
        assert page.wf_panel.is_expanded()
        assert not page.setup_table.isColumnHidden(7) and page.wf_panel._play_mode_combo.count() >= 2
        assert page.gap_mode_selector.mode() == GAP_MODE_SKIP and not page.gap_mode_selector.isHidden()

        _spin_until(qapp, lambda: "· 2" in (page.setup_table.item(0, 7).text() if page.setup_table.item(0, 7) else "") and "All below thr" in (page.setup_table.item(3, 7).text() if page.setup_table.item(3, 7) else ""))
        assert "Auto (On)" in page.setup_table.item(0, 7).text()
        assert page.setup_table.item(2, 7).text() == "Auto (Off)"
        assert "Strip Silence:" in page.ptx_summary_label.text()

        _spin_until(qapp, lambda: page.wf_panel.play_btn.isEnabled() and page.wf_panel.waveform._strip_overlay is not None)
        assert "2 subclips" in page.strip_badge_label.text()

        # Live slider drag -> immediate all-silent banner -> Lower Threshold (-6 dB) -> Force Off
        page.strip_bar.threshold_ctrl.slider.setValue(page.strip_bar.threshold_ctrl.slider.maximum())
        qapp.processEvents()
        dp_id = state.active_daw_processor.id
        assert state.session.daw_state[dp_id]["strip_overrides"]["01_Kick.wav"]["params"]["threshold_db"] == pytest.approx(-6.0)
        assert page.strip_bar.all_silent_banner.isVisible()

        page.strip_bar.lower_thr_btn.click()
        qapp.processEvents()
        assert state.session.daw_state[dp_id]["strip_overrides"]["01_Kick.wav"]["params"]["threshold_db"] == pytest.approx(-12.0)

        page.strip_bar.force_off_btn.click()
        qapp.processEvents()
        assert state.session.daw_state[dp_id]["strip_overrides"]["01_Kick.wav"]["mode"] == STRIP_OVERRIDE_FORCE_OFF
        assert not page.strip_bar.all_silent_banner.isVisible()

        # Space ShortcutOverride accepted on interactive Phase 3 Strip Silence controls,
        # but NEVER stolen by the 3-way gap mode selector so Spacebar playback works immediately.
        for w in (page.strip_toggle_btn, page.strip_bar.override_combo):
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(w, ev)
            assert ev.isAccepted()
        for btn in page.gap_mode_selector.buttons:
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(btn, ev)
            assert not ev.isAccepted()
    finally:
        daw_ctrl.dispose()
        page.deleteLater()


def test_phase3_apply_to_group_save_session_default_wrap_and_non_protools_hide(qapp, tmp_path):
    state, _shell, daw_ctrl, _tbl = _build_phase3_fixture(tmp_path)
    page, strip_ctrl = daw_ctrl.page, daw_ctrl.strip_ctrl
    page.resize(1500, 860)
    page.show()
    qapp.processEvents()
    try:
        dp_id = state.active_daw_processor.id
        page.setup_table.selectRow(0)
        strip_ctrl.set_entries_override(["02_Snare.wav"], STRIP_OVERRIDE_FORCE_OFF)
        strip_ctrl.set_entries_override(["01_Kick.wav"], STRIP_OVERRIDE_FOLLOW)
        page.strip_bar.threshold_ctrl.set_value(-48.0)
        strip_ctrl._on_params_changed()
        page.strip_bar.apply_group_btn.click()
        qapp.processEvents()
        overrides = state.session.daw_state[dp_id]["strip_overrides"]
        assert overrides["02_Snare.wav"]["mode"] == STRIP_OVERRIDE_FORCE_OFF
        assert overrides["01_Kick.wav"]["params"]["threshold_db"] == pytest.approx(-48.0)

        # Save as Session Default updates active_daw_processor immediately without mutating global config
        global_before = state.config["config_presets"]["Default"]["daw_processors"]["protools"].get("protools_strip_threshold_db", -60.0)
        page.strip_bar.save_default_btn.click()
        qapp.processEvents()
        assert state.session_overrides["daw_processors.protools.protools_strip_threshold_db"] == pytest.approx(-48.0)
        assert state.active_daw_processor._strip_params.threshold_db == pytest.approx(-48.0)
        assert state.config["config_presets"]["Default"]["daw_processors"]["protools"].get("protools_strip_threshold_db", -60.0) == pytest.approx(global_before)

        # Scope=off summary still counts Force On overrides
        state.session_overrides["daw_processors.protools.protools_strip_scope"] = STRIP_SCOPE_OFF
        strip_ctrl.set_entries_override(["01_Kick.wav"], STRIP_OVERRIDE_FORCE_ON)
        assert "1/4 tracks" in strip_ctrl.format_summary_fragment()

        # Responsive wrap (<1400 px -> 2 rows, >=1400 px -> 1 row) & non-Pro-Tools DAW hide
        page.wf_toggle.setChecked(True)
        page.resize(1200, 860)
        qapp.processEvents()
        assert page.strip_bar._two_row_mode is True
        page.resize(1500, 860)
        qapp.processEvents()
        assert page.strip_bar._two_row_mode is False
        page.set_daw_mode("dawproject")
        assert page.setup_table.isColumnHidden(7) and not page.strip_bar.isVisible() and not page.gap_mode_selector.isVisible()
    finally:
        daw_ctrl.dispose()
        page.deleteLater()


def test_skip_stripped_gaps_cursor_jump_logic():
    regions = (StripRegion(1000, 2000), StripRegion(5000, 7000))
    assert next_kept_playback_sample(0, regions) == 1000
    assert next_kept_playback_sample(1500, regions) is None
    assert next_kept_playback_sample(2000, regions) == 5000
    assert next_kept_playback_sample(6500, regions) is None
    assert next_kept_playback_sample(7000, regions) == -1


def test_session_io_validates_strip_overrides_and_group_flag():
    daw_state = {
        "protools": {
            "assignments": {"01_Kick.wav": "f1"},
            "strip_overrides": {
                "01_Kick.wav": {"mode": "custom", "params": {"threshold_db": -51.0}},
                "02_Snare.wav": {"mode": "force_off"},
            },
        }
    }
    _validate_daw_state(daw_state)
    _validate_editable_fields({
        "session_groups": [
            {"name": "Kick", "color": "Dark Red", "matchers": ["kick"], "strip_silence": True},
            {"name": "Bass", "color": "Blue", "matchers": ["bass"], "strip_silence": False},
        ],
        "daw_state": daw_state,
    })


def test_phase3_missing_file_clears_cached_audio_and_visible_strip_slice_bounds(qapp, tmp_path: Path):
    from sessionprepgui.waveform.widget import WaveformWidget

    wf = WaveformWidget()
    regs = (
        StripRegion(100, 200),
        StripRegion(500, 600),
        StripRegion(900, 1000),
    )
    starts = tuple(r.start_sample for r in regs)
    wf._total_samples = 1200

    wf._view_start, wf._view_end = 0, 1200
    assert wf._visible_strip_slice((), ()) == (0, 0)
    wf._view_start, wf._view_end = 0, 50
    assert wf._visible_strip_slice(regs, starts) == (0, 0)
    wf._view_start, wf._view_end = 250, 450
    assert wf._visible_strip_slice(regs, starts) == (1, 1)
    wf._view_start, wf._view_end = 520, 580
    assert wf._visible_strip_slice(regs, starts) == (1, 2)
    wf._view_start, wf._view_end = 1050, 1200
    assert wf._visible_strip_slice(regs, starts) == (3, 3)

    state, _shell, daw_ctrl, _tbl = _build_phase3_fixture(tmp_path)
    ctrl = daw_ctrl.strip_ctrl
    page = daw_ctrl.page
    try:
        orig_path = state.session.output_tracks[0].filepath
        page.wf_panel.set_expanded(True)
        ctrl._active_entry_id = state.session.transfer_manifest[0].entry_id
        ctrl._load_active_entry_audio(force=True)
        _spin_until(qapp, lambda: ctrl._cached_audio is not None)
        assert ctrl._cached_audio is not None and ctrl._loaded_source_key is not None

        # Missing file clears stale cached audio & source key immediately.
        state.session.output_tracks[0].filepath = str(tmp_path / "does_not_exist.wav")
        ctrl._load_active_entry_audio(force=False)
        assert ctrl._cached_audio is None and ctrl._loaded_source_key is None
        assert not page.wf_panel.play_btn.isEnabled()

        # Restoring valid file reloads immediately from bounded audio cache.
        state.session.output_tracks[0].filepath = orig_path
        ctrl._load_active_entry_audio(force=False)
        assert ctrl._cached_audio is not None and ctrl._loaded_source_key is not None
        assert page.wf_panel.play_btn.isEnabled()
    finally:
        ctrl.dispose()
        page.deleteLater()
        wf.deleteLater()
        qapp.processEvents()


def test_phase3_auto_expand_selects_first_stripped_track_and_respects_manual_collapse(qapp, tmp_path: Path):
    bass_wav, snare_wav = tmp_path / "01_Bass.wav", tmp_path / "02_Snare.wav"
    _write_burst_wav(bass_wav)
    _write_burst_wav(snare_wav)

    cfg = build_defaults()
    pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_transfer_backend"] = "offline_ptx"
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]

    state = WorkspaceState(config=cfg)
    state.source_dir = str(tmp_path)
    state.session_groups = [dict(g) for g in _DEFAULT_GROUPS]
    tracks = [
        TrackContext(filename="01_Bass.wav", filepath=str(bass_wav), audio_data=None, channels=1, samplerate=48000, bitdepth=24, subtype="PCM_24", duration_sec=6.0, total_samples=48000 * 6, group="Bass"),
        TrackContext(filename="02_Snare.wav", filepath=str(snare_wav), audio_data=None, channels=1, samplerate=48000, bitdepth=24, subtype="PCM_24", duration_sec=6.0, total_samples=48000 * 6, group="Snare"),
    ]
    manifest = [
        TransferEntry(entry_id=t.filename, output_filename=t.filename, daw_track_name=t.filename[:-4], group=t.group)
        for t in tracks
    ]
    state.session = SessionContext(config={}, tracks=list(tracks), output_tracks=list(tracks), transfer_manifest=manifest, daw_state={})

    class _PhaseShell(_DummyShell):
        def __init__(self) -> None:
            super().__init__()
            self.phase = 1  # Phase 2 initially

        def current_phase(self) -> int:
            return self.phase

    shell = _PhaseShell()
    daw_ctrl = DawTransferController(
        state, shell, on_capture_session_state=lambda: {}, on_enqueue_batch_item=lambda _i: False, on_is_prepare_running=lambda: False,
    )
    tbl_ctrl = TrackTableController(state, shell, track_table=daw_ctrl.page.setup_table, setup_table=daw_ctrl.page.setup_table)  # type: ignore[arg-type]
    tbl_ctrl.setup_table_populated.connect(daw_ctrl.strip_ctrl.refresh_setup_table_cells)
    try:
        daw_ctrl.sync_protools_ui_mode()
        tbl_ctrl.populate_setup_table()
        # Still in Phase 2 -> must not prematurely auto-expand
        assert not daw_ctrl.page.wf_panel.is_expanded()

        # Enter Phase 3 -> auto-expands and selects row 1 (02_Snare.wav, first Strip-On track)
        shell.phase = _PHASE_SETUP
        daw_ctrl.on_phase_entered()
        assert daw_ctrl.page.wf_panel.is_expanded()
        assert daw_ctrl.strip_ctrl._active_entry_id == "02_Snare.wav"

        # User manually collapses -> refreshes & re-entries must NOT re-expand
        daw_ctrl.page.wf_toggle.setChecked(False)
        qapp.processEvents()
        assert not daw_ctrl.page.wf_panel.is_expanded()
        assert daw_ctrl.strip_ctrl._user_manually_collapsed is True
        daw_ctrl.strip_ctrl.refresh_setup_table_cells()
        daw_ctrl.on_phase_entered()
        daw_ctrl.sync_protools_ui_mode()
        assert not daw_ctrl.page.wf_panel.is_expanded()

        # Explicit preview_entry overrides manual collapse
        daw_ctrl.strip_ctrl.preview_entry("02_Snare.wav")
        assert daw_ctrl.page.wf_panel.is_expanded()
        assert daw_ctrl.strip_ctrl._user_manually_collapsed is False

        # clear_workspace resets session memory and collapses without flagging manual collapse
        daw_ctrl.strip_ctrl.clear_workspace()
        assert not daw_ctrl.page.wf_panel.is_expanded()
        assert daw_ctrl.strip_ctrl._user_manually_collapsed is False
        assert daw_ctrl.strip_ctrl._auto_expanded_this_session is False
        daw_ctrl.on_phase_entered()
        assert daw_ctrl.page.wf_panel.is_expanded()
    finally:
        daw_ctrl.dispose()
        daw_ctrl.page.deleteLater()
        qapp.processEvents()


def test_phase3_stays_collapsed_when_all_tracks_strip_off(qapp, tmp_path: Path):
    bass_wav = tmp_path / "01_Bass.wav"
    _write_burst_wav(bass_wav)
    cfg = build_defaults()
    pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_transfer_backend"] = "offline_ptx"
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]

    state = WorkspaceState(config=cfg)
    state.source_dir = str(tmp_path)
    state.session_groups = [dict(g) for g in _DEFAULT_GROUPS]
    track = TrackContext(filename="01_Bass.wav", filepath=str(bass_wav), audio_data=None, channels=1, samplerate=48000, bitdepth=24, subtype="PCM_24", duration_sec=6.0, total_samples=48000 * 6, group="Bass")
    state.session = SessionContext(
        config={},
        tracks=[track],
        output_tracks=[track],
        transfer_manifest=[TransferEntry(entry_id="01_Bass.wav", output_filename="01_Bass.wav", daw_track_name="01_Bass", group="Bass")],
        daw_state={},
    )
    shell = _DummyShell()
    daw_ctrl = DawTransferController(
        state, shell, on_capture_session_state=lambda: {}, on_enqueue_batch_item=lambda _i: False, on_is_prepare_running=lambda: False,
    )
    tbl_ctrl = TrackTableController(state, shell, track_table=daw_ctrl.page.setup_table, setup_table=daw_ctrl.page.setup_table)  # type: ignore[arg-type]
    tbl_ctrl.setup_table_populated.connect(daw_ctrl.strip_ctrl.refresh_setup_table_cells)
    try:
        daw_ctrl.sync_protools_ui_mode()
        tbl_ctrl.populate_setup_table()
        daw_ctrl.on_phase_entered()
        assert not daw_ctrl.page.wf_panel.is_expanded()
        assert daw_ctrl.page.wf_panel.maximumHeight() == 32
    finally:
        daw_ctrl.dispose()
        daw_ctrl.page.deleteLater()
        qapp.processEvents()


def test_gap_mode_selector_keyboard_compaction_and_phase_boundaries(qapp, tmp_path: Path):
    from PySide6.QtGui import QFocusEvent
    from sessionprepgui.topology.page import TopologyPage

    state, _shell, daw_ctrl, _tbl = _build_phase3_fixture(tmp_path)
    page = daw_ctrl.page
    sel = page.gap_mode_selector
    p1 = TopologyPage()
    p2 = Phase2Page(detector_help={})
    try:
        # Strictly Phase 3 only: Phase 1 and Phase 2 transport bars never mount gap_mode_selector
        assert not p1.wf_panel._extra_transport_widgets
        assert not p2.wf_panel._extra_transport_widgets

        assert sel.mode() == GAP_MODE_SKIP
        modes: list[str] = []
        sel.mode_changed.connect(modes.append)

        # Left / Home / Right / End navigation
        QApplication.sendEvent(sel.buttons[2], QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
        assert sel.mode() == GAP_MODE_STOP
        QApplication.sendEvent(sel.buttons[1], QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Home, Qt.KeyboardModifier.NoModifier))
        assert sel.mode() == GAP_MODE_PLAY
        QApplication.sendEvent(sel.buttons[0], QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_End, Qt.KeyboardModifier.NoModifier))
        assert sel.mode() == GAP_MODE_SKIP
        assert modes == [GAP_MODE_STOP, GAP_MODE_PLAY, GAP_MODE_SKIP]

        # Keyboard focus ring shows on Tab focus, clears on FocusOut; modifier/Escape keys don't paint ring
        QApplication.sendEvent(sel.buttons[2], QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
        assert sel.property("keyboardFocus") is True
        QApplication.sendEvent(sel.buttons[2], QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.OtherFocusReason))
        assert sel.property("keyboardFocus") is False
        for mod_key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Escape):
            QApplication.sendEvent(sel.buttons[2], QKeyEvent(QEvent.Type.KeyPress, mod_key, Qt.KeyboardModifier.NoModifier))
            assert sel.property("keyboardFocus") is False

        # Monotonic 3-tier transport compaction without oscillation
        from sessionprepgui.daw.gap_mode_selector import StrippedGapsModeSelector
        from sessionprepgui.waveform import WaveformPanel

        wf_panel = WaveformPanel(analysis_mode=False)
        compact_sel = StrippedGapsModeSelector(wf_panel)
        wf_panel.add_transport_control(compact_sel)
        try:
            wf_panel.show()
            qapp.processEvents()
            t0 = wf_panel._transport_needed_width(icon_only=False, extra_tier=0)
            t1 = wf_panel._transport_needed_width(icon_only=True, extra_tier=1)
            assert t0 > t1
            wf_panel.resize(t0 + 40, 220)
            qapp.processEvents()
            assert compact_sel.prefix_tier() == 0 and compact_sel.prefix_label.text() == "Stripped gaps:"
            assert wf_panel.play_btn.text() == "Play"

            wf_panel.resize(max(t1 + 4, (t0 + t1) // 2), 220)
            qapp.processEvents()
            assert compact_sel.prefix_tier() == 1 and compact_sel.prefix_label.text() == "Gaps:"
            assert wf_panel.play_btn.text() == ""

            wf_panel.resize(max(320, t1 - 20), 220)
            qapp.processEvents()
            assert compact_sel.prefix_tier() == 2 and compact_sel.prefix_label.isHidden()
            assert wf_panel.time_label.sizeHint().width() > 0

            # Hysteresis: staying just above t1 keeps tier 2 until t1 + hysteresis
            wf_panel.resize(t1 + 2, 220)
            qapp.processEvents()
            assert compact_sel.prefix_tier() == 2

            wf_panel.resize(t0 + 40, 220)
            qapp.processEvents()
            assert compact_sel.prefix_tier() == 0 and wf_panel.play_btn.text() == "Play"
        finally:
            wf_panel.close()
            wf_panel.deleteLater()
    finally:
        daw_ctrl.dispose()
        page.deleteLater()
        p1.deleteLater()
        p2.deleteLater()
        qapp.processEvents()


def test_three_way_gap_playback_state_machine_stop_skip_play_and_mid_switch(qapp, tmp_path: Path):
    from sessionpreplib.strip_silence import StripSilenceResult

    regions = (StripRegion(1000, 2000), StripRegion(5000, 7000))
    assert active_clip_end_sample(500, regions) is None
    assert active_clip_end_sample(1500, regions) == 2000
    assert active_clip_end_sample(2000, regions) is None
    assert resolve_playback_start(0, regions, GAP_MODE_STOP) == (1000, 2000)
    assert resolve_playback_start(1400, regions, GAP_MODE_STOP) == (1400, 2000)
    assert resolve_playback_start(2000, regions, GAP_MODE_STOP) == (5000, 7000)
    assert resolve_playback_start(7000, regions, GAP_MODE_STOP) == (1000, 2000)
    assert resolve_playback_start(0, regions, GAP_MODE_PLAY) == (0, None)
    assert resolve_playback_start(0, (), GAP_MODE_STOP) == (0, None)

    class _FakePlayback:
        def __init__(self) -> None:
            self.is_playing = False
            self.play_start_sample = 0
            self.plays: list[int] = []
            self.stops = 0

        def play(self, _audio, _sr, start: int, **_kw) -> None:
            self.is_playing = True
            self.play_start_sample = start
            self.plays.append(start)

        def stop(self) -> None:
            self.is_playing = False
            self.stops += 1

    state, _shell, daw_ctrl, _tbl = _build_phase3_fixture(tmp_path)
    ctrl = daw_ctrl.strip_ctrl
    page = daw_ctrl.page
    fake = _FakePlayback()
    ctrl._playback = fake  # type: ignore[assignment]
    audio = np.zeros((10000, 1), dtype=np.float32)
    ctrl._cached_audio = ("fake.wav", audio, 48000)
    ctrl._current_result = StripSilenceResult(
        regions=regions, total_samples=10000, kept_samples=3000, stripped_ratio=0.7,
        all_below_threshold=False, kept_whole_fallback=False,
    )
    page.wf_panel.waveform.set_audio(audio, 48000)
    try:
        # 1. Stop on stripped gaps: clip-by-clip Spacebar auditioning
        page.gap_mode_selector.set_mode(GAP_MODE_STOP)
        page.wf_panel.waveform.set_cursor(0)
        ctrl.play_preview()
        assert fake.plays[-1] == 1000 and ctrl._active_clip_end == 2000
        ctrl._on_cursor_updated(2120)  # timer tick overshoots Clip 1 end
        assert not ctrl._playing and page.wf_panel.waveform._cursor_sample == 2000

        # Pressing Play again from gap start (2000) jumps to Clip 2 (5000..7000)
        ctrl.play_preview()
        assert fake.plays[-1] == 5000 and ctrl._active_clip_end == 7000
        ctrl._on_cursor_updated(7050)
        assert not ctrl._playing and page.wf_panel.waveform._cursor_sample == 7000

        # Pressing Play from trailing silence (7000) wraps cleanly to Clip 1 (1000)
        ctrl.play_preview()
        assert fake.plays[-1] == 1000 and ctrl._active_clip_end == 2000
        # Manual Stop inside clip returns cursor to play start
        ctrl._on_cursor_updated(1500)
        ctrl.stop_preview(return_to_start=True)
        assert page.wf_panel.waveform._cursor_sample == 1000

        # Seek while playing in Stop mode: into Clip 2 updates boundary; into gap stops cleanly
        ctrl.play_preview()
        ctrl._on_wf_seek(5400)
        assert ctrl._playing and fake.plays[-1] == 5400 and ctrl._active_clip_end == 7000
        ctrl._on_wf_seek(3000)
        assert not ctrl._playing and page.wf_panel.waveform._cursor_sample == 3000

        # 2. Play through stripped gaps: plays continuously across gaps + mid-playback switches
        page.gap_mode_selector.set_mode(GAP_MODE_PLAY)
        page.wf_panel.waveform.set_cursor(0)
        ctrl.play_preview()
        assert fake.plays[-1] == 0 and ctrl._active_clip_end is None
        ctrl._on_cursor_updated(3200)
        assert ctrl._playing and page.wf_panel.waveform._cursor_sample == 3200

        # Mid-playback Play -> Stop while inside a gap stops at current playhead
        page.gap_mode_selector.set_mode(GAP_MODE_STOP)
        assert not ctrl._playing and page.wf_panel.waveform._cursor_sample == 3200

        # Mid-playback Play -> Skip while inside a gap jumps to next kept clip (5000)
        page.gap_mode_selector.set_mode(GAP_MODE_PLAY)
        page.wf_panel.waveform.set_cursor(3200)
        ctrl.play_preview()
        page.gap_mode_selector.set_mode(GAP_MODE_SKIP)
        assert ctrl._playing and fake.plays[-1] == 5000 and page.wf_panel.waveform._cursor_sample == 5000
        ctrl._on_cursor_updated(7050)
        assert not ctrl._playing and page.wf_panel.waveform._cursor_sample == 7000

        # 3. Zero-gap / skip_empty track (regions == ()): plays continuously, selector stays enabled
        ctrl._current_result = StripSilenceResult(
            regions=(), total_samples=10000, kept_samples=0, stripped_ratio=1.0,
            all_below_threshold=True, kept_whole_fallback=False,
        )
        assert page.gap_mode_selector.isEnabled()
        page.gap_mode_selector.set_mode(GAP_MODE_STOP)
        page.wf_panel.waveform.set_cursor(1200)
        ctrl.play_preview()
        assert ctrl._playing and fake.plays[-1] == 1200 and ctrl._active_clip_end is None
        ctrl._on_cursor_updated(4500)
        assert ctrl._playing and page.wf_panel.waveform._cursor_sample == 4500

        # 4. Unchecking Strip Silence or switching DAW away from Pro Tools clears stale result & stop boundary
        ctrl._current_result = StripSilenceResult(
            regions=regions, total_samples=10000, kept_samples=3000, stripped_ratio=0.7,
            all_below_threshold=False, kept_whole_fallback=False,
        )
        page.wf_panel.waveform.set_cursor(1200)
        ctrl.play_preview()
        assert ctrl._active_clip_end == 2000
        page.strip_toggle_btn.setChecked(False)
        qapp.processEvents()
        assert ctrl._current_result is None and ctrl._active_clip_end is None
        ctrl._on_cursor_updated(3200)  # now plays continuously with Strip Silence unchecked
        assert ctrl._playing and page.wf_panel.waveform._cursor_sample == 3200

        page.strip_toggle_btn.setChecked(True)
        qapp.processEvents()
        ctrl._current_result = StripSilenceResult(
            regions=regions, total_samples=10000, kept_samples=3000, stripped_ratio=0.7,
            all_below_threshold=False, kept_whole_fallback=False,
        )
        ctrl._active_clip_end = 2000
        ctrl.on_daw_mode_deactivated()
        assert ctrl._current_result is None and ctrl._active_clip_end is None
    finally:
        daw_ctrl.dispose()
        page.deleteLater()
        qapp.processEvents()


def test_phase3_daw_switch_dawproject_to_protools_preserves_auto_select_and_overlay(qapp, tmp_path: Path):
    bass_wav, snare_wav = tmp_path / "01_Bass.wav", tmp_path / "02_Snare.wav"
    _write_burst_wav(bass_wav)
    _write_burst_wav(snare_wav)

    cfg = build_defaults()
    dp_cfg = cfg["config_presets"]["Default"]["daw_processors"]["dawproject"]
    dp_cfg["dawproject_enabled"] = True
    dp_cfg["dawproject_templates"] = [{"name": "Studio", "template_path": str(tmp_path / "t.dawproject")}]
    pt_cfg = cfg["config_presets"]["Default"]["daw_processors"]["protools"]
    pt_cfg["protools_enabled"] = True
    pt_cfg["protools_transfer_backend"] = "offline_ptx"
    pt_cfg["protools_templates"] = [{"group": "Templates", "name": "Mix"}]

    state = WorkspaceState(config=cfg)
    state.source_dir = str(tmp_path)
    state.session_groups = [dict(g) for g in _DEFAULT_GROUPS]
    tracks = [
        TrackContext(filename="01_Bass.wav", filepath=str(bass_wav), audio_data=None, channels=1, samplerate=48000, bitdepth=24, subtype="PCM_24", duration_sec=6.0, total_samples=48000 * 6, group="Bass"),
        TrackContext(filename="02_Snare.wav", filepath=str(snare_wav), audio_data=None, channels=1, samplerate=48000, bitdepth=24, subtype="PCM_24", duration_sec=6.0, total_samples=48000 * 6, group="Snare"),
    ]
    manifest = [
        TransferEntry(entry_id=t.filename, output_filename=t.filename, daw_track_name=t.filename[:-4], group=t.group)
        for t in tracks
    ]
    state.session = SessionContext(config={}, tracks=list(tracks), output_tracks=list(tracks), transfer_manifest=manifest, daw_state={})
    shell = _DummyShell()
    daw_ctrl = DawTransferController(
        state, shell, on_capture_session_state=lambda: {}, on_enqueue_batch_item=lambda _i: False, on_is_prepare_running=lambda: False,
    )
    tbl_ctrl = TrackTableController(state, shell, track_table=daw_ctrl.page.setup_table, setup_table=daw_ctrl.page.setup_table)  # type: ignore[arg-type]
    daw_ctrl.setup_table_refresh_requested.connect(tbl_ctrl.populate_setup_table)
    tbl_ctrl.setup_table_populated.connect(daw_ctrl.strip_ctrl.refresh_setup_table_cells)
    try:
        # Start on DAWproject -> waveform stays collapsed, gap selector hidden
        dp_idx = next(i for i in range(daw_ctrl.page.daw_combo.count()) if "dawproject" in daw_ctrl.page.daw_combo.itemText(i).lower())
        pt_idx = next(i for i in range(daw_ctrl.page.daw_combo.count()) if "pro tools" in daw_ctrl.page.daw_combo.itemText(i).lower())
        daw_ctrl.page.daw_combo.setCurrentIndex(dp_idx)
        qapp.processEvents()
        assert not daw_ctrl.page.wf_panel.is_expanded()
        assert daw_ctrl.page.gap_mode_selector.isHidden()

        # Switch to Pro Tools -> table rebuilds, auto-expands, keeps row 1 (02_Snare.wav) selected + overlay live!
        daw_ctrl.page.daw_combo.setCurrentIndex(pt_idx)
        _spin_until(
            qapp,
            lambda: daw_ctrl.page.wf_panel.is_expanded()
            and daw_ctrl.strip_ctrl._active_entry_id == "02_Snare.wav"
            and daw_ctrl.page.wf_panel.waveform._strip_overlay is not None,
        )
        assert daw_ctrl.strip_ctrl._selected_entry_ids() == ["02_Snare.wav"]
        assert not daw_ctrl.page.gap_mode_selector.isHidden()
    finally:
        daw_ctrl.dispose()
        daw_ctrl.page.deleteLater()
        qapp.processEvents()


def test_phase3_live_slider_edit_updates_stop_boundary_during_playback(qapp, tmp_path: Path):
    state, _shell, daw_ctrl, _tbl = _build_phase3_fixture(tmp_path)
    ctrl, page = daw_ctrl.strip_ctrl, daw_ctrl.page
    page.resize(1400, 800)
    page.show()
    try:
        _spin_until(qapp, lambda: page.wf_panel.play_btn.isEnabled() and ctrl._current_result is not None and bool(ctrl._current_result.regions))
        class _FakePlayback:
            def __init__(self) -> None:
                self.is_playing = False
                self.play_start_sample = 0

            def play(self, _audio, _sr, start: int, **_kw) -> None:
                self.is_playing = True
                self.play_start_sample = start

            def stop(self) -> None:
                self.is_playing = False

        ctrl._playback = _FakePlayback()  # type: ignore[assignment]
        page.gap_mode_selector.set_mode(GAP_MODE_STOP)
        first_reg = ctrl._current_result.regions[0]
        page.wf_panel.waveform.set_cursor(first_reg.start_sample + 100)
        ctrl.play_preview()
        assert ctrl._playing and ctrl._active_clip_end == first_reg.end_sample

        # Drag threshold all the way up -> all-below-threshold (keep_whole_warn keeps whole clip) or boundary shifts
        page.strip_bar.threshold_ctrl.slider.setValue(page.strip_bar.threshold_ctrl.slider.maximum())
        qapp.processEvents()
        assert ctrl._current_result is not None
        if ctrl._current_result.regions:
            assert ctrl._active_clip_end == active_clip_end_sample(
                page.wf_panel.waveform._cursor_sample, ctrl._current_result.regions
            )
    finally:
        daw_ctrl.dispose()
        page.deleteLater()
        qapp.processEvents()
