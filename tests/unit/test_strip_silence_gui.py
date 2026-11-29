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
from sessionprepgui.daw.strip_controller import next_kept_playback_sample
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
        assert not page.wf_panel.is_expanded() and page.wf_panel.maximumHeight() == 32
        assert not page.setup_table.isColumnHidden(7) and page.wf_panel._play_mode_combo.count() >= 2

        _spin_until(qapp, lambda: "· 2" in (page.setup_table.item(0, 7).text() if page.setup_table.item(0, 7) else "") and "All below thr" in (page.setup_table.item(3, 7).text() if page.setup_table.item(3, 7) else ""))
        assert "Auto (On)" in page.setup_table.item(0, 7).text()
        assert page.setup_table.item(2, 7).text() == "Auto (Off)"
        assert "Strip Silence:" in page.ptx_summary_label.text()

        page.setup_table.selectRow(0)
        page.wf_toggle.setChecked(True)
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

        # Space ShortcutOverride accepted on interactive Phase 3 Strip Silence controls
        for w in (page.skip_gaps_cb, page.strip_toggle_btn, page.strip_bar.override_combo):
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(w, ev)
            assert ev.isAccepted()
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
        assert page.setup_table.isColumnHidden(7) and not page.strip_bar.isVisible() and not page.skip_gaps_cb.isVisible()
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
