"""GUI unit tests for DAWproject Strip Silence parity and Phase 3 template readiness/audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import zipfile
import zlib

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest
import soundfile as sf

from sessionpreplib.daw_processors.dawproject_vst3 import VstPresetChunk, VstPresetData, build_vstpreset
from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.strip_silence import (
    STRIP_REF_POST_GAIN,
    STRIP_SCOPE_ALL_TRACKS,
    STRIP_SCOPE_GROUP_OPT_IN,
    STRIP_SCOPE_OFF,
    StripSilenceParams,
)
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.prefs.config_pages import GroupsTableWidget
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.section_card import SettingsSectionCard
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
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


def _write_burst_wav(path: Path, sr: int = 48000) -> None:
    n = sr * 6
    audio = np.zeros((n, 1), dtype=np.float32)
    t1 = np.arange(int(0.5 * sr), dtype=np.float32) / sr
    burst = (0.5 * np.sin(2.0 * np.pi * 220.0 * t1)).astype(np.float32)
    audio[int(0.5 * sr) : int(1.0 * sr), 0] = burst
    audio[int(3.5 * sr) : int(4.0 * sr), 0] = burst
    sf.write(str(path), audio, sr, subtype="PCM_24")


def _make_trackcontrol_vstpreset() -> bytes:
    payload = json.dumps({"settings": {"currentAB": 0}, "ab": [{"parameters": "default"}]}).encode()
    comp = b"DMGAHDR\x00DGCT\x00\x00\x00\x00ZIP " + zlib.compress(payload)
    return build_vstpreset(
        VstPresetData(
            version=1,
            class_id="565354444D4741547243740000000001",
            chunks=(VstPresetChunk(b"Comp", comp), VstPresetChunk(b"Info", b"<MetaInfo/>")),
        )
    )


def _write_template_dawproject(
    path: Path, *, sample_rate: int | None = None, with_donor: bool = True, app_name: str = "TestDAW",
) -> Path:
    donor_xml = (
        '<Devices><Vst3Plugin id="vst3_trim" name="TrackControl" deviceName="TrackControl" '
        'deviceVendor="DMG Audio" deviceID="56535444-4D47-4154-7243-740000000001" deviceRole="audioFX" loaded="true">'
        '<Enabled id="vst3_trim_en" value="true"/><State path="plugins/tc.vstpreset"/></Vst3Plugin></Devices>'
        if with_donor
        else ""
    )
    sr_xml = (
        f'<Lanes><Clips><Clip time="0.0" duration="1.0"><Audio sampleRate="{sample_rate}" channels="1" duration="1.0">'
        '<File path="audio/ref.wav"/></Audio></Clip></Clips></Lanes>'
        if sample_rate is not None
        else "<Lanes/>"
    )
    project_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Project version="1.0">'
        f'<Application name="{app_name}" version="16.0.5"/>'
        '<Transport><Tempo value="120.0" unit="bpm"/></Transport>'
        '<Structure>'
        '<Track id="t_master" name="Master" contentType="audio" loaded="true">'
        '<Channel id="ch_master" role="master" audioChannels="2">'
        '<Volume id="v_master" value="1.0" unit="linear"/></Channel></Track>'
        '<Track id="f_drums" name="Drums" contentType="tracks" loaded="true">'
        '<Channel id="ch_drums" role="group" audioChannels="2" destination="ch_master">'
        '<Volume id="v_drums" value="1.0" unit="linear"/></Channel>'
        f'<Track id="t_donor" name="Donor" contentType="audio" loaded="true">'
        f'<Channel id="ch_donor" role="regular" audioChannels="1" destination="ch_drums">{donor_xml}</Channel>'
        f'</Track></Track></Structure>'
        f'<Arrangement id="arr_1">{sr_xml}</Arrangement></Project>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("metadata.xml", '<?xml version="1.0" encoding="UTF-8"?><MetaData/>')
        zf.writestr("project.xml", project_xml)
        if with_donor:
            zf.writestr("plugins/tc.vstpreset", _make_trackcontrol_vstpreset())
    return path


def _build_dawproject_controller(
    tmp_path: Path,
    template_path: Path,
    *,
    trim_plugin: str = "auto",
    apply_trim_gain: bool = False,
    gain_mode: str = "trim_and_fader",
):
    wav_snr = tmp_path / "Snare_Top.wav"
    wav_oh = tmp_path / "OH_L.wav"
    _write_burst_wav(wav_snr, sr=48000)
    _write_burst_wav(wav_oh, sr=48000)

    state = WorkspaceState()
    state.config = build_defaults()
    dp_cfg = state.config["config_presets"]["Default"]["daw_processors"]["dawproject"]
    dp_cfg["dawproject_enabled"] = True
    dp_cfg["dawproject_templates"] = [{"name": "Test Mix", "template_path": str(template_path), "fader_ceiling_db": 6.0}]
    dp_cfg["dawproject_track_gain_method"] = "clip_gain" if "clip_gain" in gain_mode else "trim"
    dp_cfg["dawproject_trim_plugin"] = trim_plugin
    dp_cfg["dawproject_apply_trim_gain"] = apply_trim_gain
    dp_cfg["dawproject_strip_scope"] = STRIP_SCOPE_GROUP_OPT_IN
    state.config["config_presets"]["Default"]["daw_processors"]["protools"]["protools_enabled"] = False
    state.session_groups = [
        {"name": "SNR", "color": "Red", "gain_linked": False, "strip_silence": True, "daw_target": "Drums"},
        {"name": "OH", "color": "Blue", "gain_linked": False, "strip_silence": False, "daw_target": "Drums"},
    ]

    tc_snr = TrackContext(
        filename="Snare_Top.wav", filepath=str(wav_snr), audio_data=None, channels=1, samplerate=48000,
        total_samples=48000 * 6, bitdepth="24", subtype="PCM_24", duration_sec=6.0, group="SNR",
        processor_results={
            PeakCappedRmsProcessor.id: ProcessorResult(
                processor_id=PeakCappedRmsProcessor.id, classification="rms_target", method="rms", gain_db=5.0
            )
        },
    )
    tc_oh = TrackContext(
        filename="OH_L.wav", filepath=str(wav_oh), audio_data=None, channels=1, samplerate=48000,
        total_samples=48000 * 6, bitdepth="24", subtype="PCM_24", duration_sec=6.0, group="OH",
    )
    state.session = SessionContext(
        tracks=[tc_snr, tc_oh],
        output_tracks=[tc_snr, tc_oh],
        transfer_manifest=[
            TransferEntry(entry_id="Snare_Top.wav", output_filename="Snare_Top.wav", daw_track_name="Snare_Top", group="SNR"),
            TransferEntry(entry_id="OH_L.wav", output_filename="OH_L.wav", daw_track_name="OH_L", group="OH"),
        ],
        daw_state={},
        config=state.flat_config(),
    )
    shell = _DummyShell()
    ctrl = SessionAssemblyController(
        state, shell, on_capture_session_state=lambda: {}, on_enqueue_batch_item=lambda _i: False, on_is_prepare_running=lambda: False,
    )
    state.session.daw_state["dawproject_0"] = {
        "folders": [{"id": "f_drums", "name": "Drums", "folder_type": "routing", "parent_id": None, "index": 0}],
        "assignments": {"Snare_Top.wav": "f_drums"},
        "track_order": {"f_drums": ["Snare_Top.wav"]},
    }
    tbl_ctrl = TrackTableController(
        state, shell, track_table=ctrl.page.setup_table, setup_table=ctrl.page.setup_table  # type: ignore[arg-type]
    )
    ctrl.setup_table_refresh_requested.connect(tbl_ctrl.populate_setup_table)
    tbl_ctrl.setup_table_populated.connect(ctrl.strip_ctrl.refresh_setup_table_cells)
    tbl_ctrl.populate_setup_table()
    ctrl.refresh_from_config()
    ctrl.page.right_stack.setCurrentIndex(1)
    return state, shell, ctrl


def test_preferences_dawproject_strip_silence_card_and_scope_wiring(qapp):
    dlg = PreferencesDialog(build_defaults(), initial_preset_section="daw_processors.dawproject")
    try:
        widgets = dict(dlg._cfg_widgets.get("daw_processors.dawproject", []))
        assert "dawproject_strip_scope" in widgets
        assert "dawproject_strip_threshold_db" in widgets
        assert "dawproject_strip_detection_ref" in widgets
        assert "dawproject_strip_all_silent_policy" in widgets

        scope_combo = widgets["dawproject_strip_scope"]
        thr = widgets["dawproject_strip_threshold_db"]
        parent = scope_combo.parentWidget()
        while parent is not None and not isinstance(parent, SettingsSectionCard):
            parent = parent.parentWidget()
        card = parent
        assert isinstance(card, SettingsSectionCard) and card._badge_label.text() == "Group Opt-In"

        page_w = card.parentWidget()
        card_titles = list(getattr(page_w, "_section_cards", {}).keys())
        assert card_titles == [
            "General & Mix Templates",
            "Gain Staging & Slot 1 VST3 Trim",
            "Bus Staging & Cleanup",
            "Strip Silence (Subclip Placement)",
        ]

        scope_combo.setCurrentIndex(scope_combo.findData(STRIP_SCOPE_OFF))
        assert not thr.isEnabled() and card._badge_label.text() == "Off"
        scope_combo.setCurrentIndex(scope_combo.findData(STRIP_SCOPE_ALL_TRACKS))
        assert thr.isEnabled() and card._badge_label.text() == "All Tracks"

        groups_tbl = GroupsTableWidget(lambda: (["Red"], lambda _n: "#ffff0000"))
        tip = groups_tbl.table.horizontalHeaderItem(3).toolTip()
        assert "Pro Tools" in tip and "DAWproject" in tip
    finally:
        dlg.close()


def test_dawproject_phase3_strip_silence_column_auto_expand_and_save_session_default(qapp, tmp_path):
    tpl = _write_template_dawproject(tmp_path / "mix.dawproject", sample_rate=48000, with_donor=True)
    state, shell, ctrl = _build_dawproject_controller(tmp_path, tpl)
    try:
        assert ctrl.strip_ctrl.is_dawproject_active() and ctrl.strip_ctrl.is_strip_silence_supported()
        assert not ctrl.page.setup_table.isColumnHidden(7)
        assert ctrl.page.wf_panel.is_expanded()
        _spin_until(qapp, lambda: "Auto (On) · 2" in (ctrl.page.setup_table.item(0, 7).text() if ctrl.page.setup_table.item(0, 7) else ""))
        assert "Strip 1/2" in ctrl.page.ptx_summary_label.text()
        assert "1/2 tracks (2 subclips)" in ctrl.page.ptx_summary_label.toolTip()

        ctrl.page.strip_bar.threshold_ctrl.set_value(-48.0)
        ctrl.strip_ctrl._on_save_session_default()
        assert state.session_overrides["daw_processors.dawproject.dawproject_strip_threshold_db"] == pytest.approx(-48.0)
        assert "daw_processors.protools.protools_strip_threshold_db" not in state.session_overrides
        assert any("DAWproject defaults" in s for s in shell.statuses)
    finally:
        ctrl.dispose()


def test_dawproject_phase3_strip_silence_post_gain_respects_apply_trim_flag(qapp, tmp_path):
    tpl = _write_template_dawproject(tmp_path / "mix.dawproject", sample_rate=48000, with_donor=True)
    state, _shell, ctrl = _build_dawproject_controller(tmp_path, tpl, apply_trim_gain=False)
    try:
        entry = state.session.transfer_manifest[0]
        params = StripSilenceParams(detection_ref=STRIP_REF_POST_GAIN)
        assert ctrl.strip_ctrl._entry_clip_gain_db(entry, params) == pytest.approx(0.0)

        state.session_overrides["daw_processors.dawproject.dawproject_apply_trim_gain"] = True
        assert ctrl.strip_ctrl._entry_clip_gain_db(entry, params) == pytest.approx(5.0)

        # Turning Session Gain Staging Off fails closed to 0.0 dB in post-gain preview
        state.gain_staging_mode = "off"
        state.session.set_gain_staging_mode("off")
        assert ctrl.strip_ctrl._entry_clip_gain_db(entry, params) == pytest.approx(0.0)
    finally:
        ctrl.dispose()

    # Donorless template with apply_trim_gain=True must also fail closed to 0.0 dB
    tpl_no_donor = _write_template_dawproject(tmp_path / "no_donor.dawproject", sample_rate=48000, with_donor=False)
    state_nd, _shell_nd, ctrl_nd = _build_dawproject_controller(tmp_path, tpl_no_donor, apply_trim_gain=True)
    try:
        entry_nd = state_nd.session.transfer_manifest[0]
        assert ctrl_nd.strip_ctrl._entry_clip_gain_db(entry_nd, StripSilenceParams(detection_ref=STRIP_REF_POST_GAIN)) == pytest.approx(0.0)
    finally:
        ctrl_nd.dispose()

    # Clip Gain mode feeds clip_gain_db into post_gain Strip Silence preview even without a VST3 donor
    state_cg, _shell_cg, ctrl_cg = _build_dawproject_controller(
        tmp_path, tpl_no_donor, apply_trim_gain=False, gain_mode="clip_gain_and_fader",
    )
    try:
        entry_cg = state_cg.session.transfer_manifest[0]
        assert ctrl_cg.strip_ctrl._entry_clip_gain_db(entry_cg, StripSilenceParams(detection_ref=STRIP_REF_POST_GAIN)) == pytest.approx(5.0)
    finally:
        ctrl_cg.dispose()


def test_dawproject_phase3_template_readiness_ready_audit_warnings_and_not_ready(qapp, tmp_path):
    tpl_ok = _write_template_dawproject(tmp_path / "ready.dawproject", sample_rate=48000, with_donor=True)
    _state, _shell, ctrl = _build_dawproject_controller(tmp_path, tpl_ok)
    try:
        assert ctrl.page.daw_check_label.text() == "\u25cf Template ready"
        assert not ctrl.page.offline_not_ready_banner.isVisibleTo(ctrl.page)
        assert not ctrl.page.no_donor_banner.isVisibleTo(ctrl.page)
        assert ctrl.page.transfer_action.isEnabled()
    finally:
        ctrl.dispose()

    # Explicit Protility auto-synthesizes on TrackControl-only template (only SR mismatch warns = 1)
    tpl_warn = _write_template_dawproject(
        tmp_path / "warn44k.dawproject", sample_rate=44100, with_donor=True, app_name="Cubase",
    )
    _state_w, _shell_w, ctrl_w = _build_dawproject_controller(tmp_path, tpl_warn, trim_plugin="protility")
    try:
        assert ctrl_w.page.daw_check_label.text() == "\u25b2 Template audit (1)"
        assert ctrl_w.page.no_donor_banner.isVisibleTo(ctrl_w.page)
        assert "44.1" in ctrl_w.page.no_donor_label.text()
        assert "44100 Hz" in ctrl_w.page.no_donor_banner.details_label.text()
        assert "Protility" not in ctrl_w.page.no_donor_label.text()
    finally:
        ctrl_w.dispose()

    # Cubase template + Clip Gain mode + SR mismatch produces 2 non-blocking audit warnings
    _state_cg, _shell_cg, ctrl_cg = _build_dawproject_controller(
        tmp_path, tpl_warn, gain_mode="clip_gain_and_fader",
    )
    try:
        assert ctrl_cg.page.daw_check_label.text() == "\u25b2 Template audit (2)"
        assert not ctrl_cg.page.offline_not_ready_banner.isVisibleTo(ctrl_cg.page)
        assert ctrl_cg.page.no_donor_banner.isVisibleTo(ctrl_cg.page)
        assert "44.1" in ctrl_cg.page.no_donor_label.text() and "Cubase" in ctrl_cg.page.no_donor_label.text()
        assert "44100 Hz" in ctrl_cg.page.no_donor_banner.details_label.text()
        assert ctrl_cg.page.transfer_action.isEnabled()
    finally:
        ctrl_cg.dispose()

    _state_bad, _shell_bad, ctrl_bad = _build_dawproject_controller(tmp_path, tmp_path / "missing.dawproject")
    try:
        assert ctrl_bad.page.daw_check_label.text() == "\u25b2 Template not ready"
        assert ctrl_bad.page.offline_not_ready_banner.isVisibleTo(ctrl_bad.page)
        assert ctrl_bad.page.open_pt_settings_btn.text() == "Open DAWproject Settings\u2026"
        assert not ctrl_bad.page.transfer_action.isEnabled()
    finally:
        ctrl_bad.dispose()


def test_dawproject_readiness_refreshes_on_reopen_reset_manifest_and_remove_duplicate(qapp, tmp_path):
    tpl_44k = _write_template_dawproject(tmp_path / "tpl44k.dawproject", sample_rate=44100, with_donor=True)
    state, _shell, ctrl = _build_dawproject_controller(tmp_path, tpl_44k)
    try:
        # Simulate .spsession reopen: session restored after populate_daw_combo, then sync_protools_ui_mode()
        state.session.daw_state["dawproject_0"]["assignments"] = {}
        ctrl.sync_protools_ui_mode()
        assert ctrl.page.daw_check_label.text() == "\u25cf Template ready"

        dup = TransferEntry(entry_id="Snare_Top.wav:dup1", output_filename="Snare_Top.wav", daw_track_name="Snare_Dup", group="SNR")
        state.session.transfer_manifest.append(dup)
        state.session.daw_state["dawproject_0"]["assignments"] = {"Snare_Top.wav:dup1": "f_drums"}
        ctrl.sync_protools_ui_mode()
        assert ctrl.page.daw_check_label.text() == "\u25b2 Template audit (1)"

        # Removing the mismatched duplicate clears the stale audit warning immediately
        ctrl.remove_transfer_entry("Snare_Top.wav:dup1")
        assert ctrl.page.daw_check_label.text() == "\u25cf Template ready"

        # Resetting manifest after assigning a mismatched track also clears the audit warning
        state.session.base_transfer_manifest = [state.session.transfer_manifest[1]]
        state.session.daw_state["dawproject_0"]["assignments"] = {"Snare_Top.wav": "f_drums"}
        ctrl.sync_protools_ui_mode()
        assert ctrl.page.daw_check_label.text() == "\u25b2 Template audit (1)"
        ctrl.reset_manifest()
        assert ctrl.page.daw_check_label.text() == "\u25cf Template ready"
    finally:
        ctrl.dispose()


def test_switching_from_unready_dawproject_to_ready_protools_reenables_create(qapp, tmp_path, monkeypatch):
    from sessionpreplib.daw_processors import protools as _pt_mod

    monkeypatch.setattr(_pt_mod, "PROTOOLS_PTSL_UI_ENABLED", True)
    state, _shell, ctrl = _build_dawproject_controller(tmp_path, tmp_path / "missing.dawproject")
    try:
        assert ctrl._dawproject_ready is False
        assert not ctrl.page.transfer_action.isEnabled()

        # Enable a Live PTSL Pro Tools processor with an assignment and switch to it
        pt_cfg = state.config["config_presets"]["Default"]["daw_processors"]["protools"]
        pt_cfg["protools_enabled"] = True
        pt_cfg["protools_transfer_backend"] = "ptsl_hybrid"
        pt_cfg["protools_templates"] = [{"group": "Mix", "name": "LiveTpl"}]
        ctrl.refresh_from_config()
        pt_idx = next(i for i in range(ctrl.page.daw_combo.count()) if "pro tools" in ctrl.page.daw_combo.itemText(i).lower())
        pt_id = next(dp.id for dp in state.daw_processors if dp.id.startswith("protools"))
        state.session.daw_state[pt_id] = {
            "folders": [{"id": "f_pt", "name": "Drums", "folder_type": "routing", "parent_id": None, "index": 0}],
            "assignments": {"Snare_Top.wav": "f_pt"},
        }
        ctrl.page.daw_combo.setCurrentIndex(pt_idx)
        assert ctrl._dawproject_ready is None
        assert not ctrl.page.offline_not_ready_banner.isVisibleTo(ctrl.page)
        assert ctrl.page.transfer_action.isEnabled()
    finally:
        ctrl.dispose()
