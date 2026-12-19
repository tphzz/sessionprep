"""Regression tests for Phase 3 folder-tree deepcopy hoisting and mode-switch repolish guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication
import pytest

from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, GAIN_STAGING_UNITY, ProcessorResult, SessionContext, TrackContext, TransferEntry
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState


@pytest.fixture
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


class _StubShell:
    def __init__(self) -> None:
        self.phase = 2

    def current_phase(self) -> int:
        return self.phase

    def register_phase_progress_layout(self, *_a: Any) -> None:
        pass

    def is_batch_mode(self) -> bool:
        return False

    def show_status(self, *_a: Any) -> None:
        pass

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass


def test_populate_folder_tree_hoists_flat_config_once_and_skips_unchanged_rebuilds(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = build_defaults()
    state = WorkspaceState(config=cfg)
    tracks = []
    manifest = []
    assignments = {}
    folders = [{"id": f"f{i}", "name": f"Bus_{i}", "folder_type": "routing", "parent_id": None} for i in range(10)]
    for i in range(25):
        fn = f"Track_{i:02d}.wav"
        tc = TrackContext(
            filename=fn, filepath=str(tmp_path / fn), audio_data=None,
            samplerate=48000, channels=1, total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0,
        )
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            processor_id="bimodal_normalize", classification="RMS", gain_db=2.0, method="rms",
            data={"gain_db": 2.0, "fader_offset": -2.0},
        )
        tracks.append(tc)
        manifest.append(TransferEntry(entry_id=fn, output_filename=fn, daw_track_name=f"Track_{i:02d}"))
        assignments[fn] = f"f{i % len(folders)}"

    proc = CubaseDawProcessor(is_blank_project=True)
    proc.configure(state.flat_config())
    sess = SessionContext(tracks=tracks, output_tracks=tracks, config=cfg)
    sess.transfer_manifest = manifest
    sess.daw_state[proc.id] = {"folders": folders, "assignments": assignments}
    state.session = sess

    ctrl = SessionAssemblyController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        on_capture_session_state=dict,
        on_enqueue_batch_item=lambda _item: False,
        on_is_prepare_running=lambda: False,
    )
    try:
        state.active_daw_processor = proc
        ctrl.page.set_daw_mode("cubase", is_blank_project=True)
        flat_calls = 0
        orig_flat = state.flat_config

        def counting_flat() -> dict[str, Any]:
            nonlocal flat_calls
            flat_calls += 1
            return orig_flat()

        monkeypatch.setattr(state, "flat_config", counting_flat)

        # Populating 10 folders + 25 tracks calls flat_config() exactly ONCE (not 35x)
        ctrl.populate_folder_tree()
        assert flat_calls == 1
        assert ctrl.page.folder_tree.topLevelItemCount() == 10
        first_item = ctrl.page.folder_tree.topLevelItem(0)

        # Re-entering unchanged skips tree rebuild completely (same item instance preserved)
        ctrl.populate_folder_tree()
        assert ctrl.page.folder_tree.topLevelItem(0) is first_item

        # Mutating gain staging mode changes signature and immediately rebuilds tree
        state.gain_staging_mode = GAIN_STAGING_UNITY
        ctrl.populate_folder_tree()
        assert ctrl.page.folder_tree.topLevelItem(0) is not first_item
        assert state.gain_staging_mode == GAIN_STAGING_UNITY
        state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        qapp.processEvents()


def test_set_daw_mode_skips_redundant_repolish_and_preserves_expanded_audit_banner(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sessionprepgui.daw.page import SessionAssemblyPage

    page = SessionAssemblyPage()
    try:
        style_calls = 0
        orig_set_style = page.right_tabs.setStyleSheet

        def counting_style(css: str) -> None:
            nonlocal style_calls
            style_calls += 1
            orig_set_style(css)

        monkeypatch.setattr(page.right_tabs, "setStyleSheet", counting_style)

        page.set_daw_mode("cubase", is_blank_project=False)
        assert style_calls == 1

        page.set_audit_warnings(("Sample-rate mismatch: 44100 Hz",))
        page.no_donor_banner.set_expanded(True)
        assert page.no_donor_banner.is_expanded() is True

        # Repeat call with identical (mode, is_blank_project) skips repolish and keeps user-expanded banner open
        page.set_daw_mode("cubase", is_blank_project=False)
        assert style_calls == 1
        assert page.no_donor_banner.is_expanded() is True

        # Switching to another enriched mode updates headers without redundant identical pane stylesheet repolish
        page.set_daw_mode("reaper", is_blank_project=False)
        assert style_calls == 1
        assert page.no_donor_banner.is_expanded() is False

        # Switching to basic mode updates pane border CSS and collapses enriched controls
        page.set_daw_mode("basic", is_blank_project=False)
        assert style_calls == 2
        assert page.folder_tree.columnCount() == 1
    finally:
        page.deleteLater()
        qapp.processEvents()


def test_populate_folder_tree_refreshes_on_processor_skip_and_manual_gain_edits(
    qapp: QApplication, tmp_path: Path
) -> None:
    cfg = build_defaults()
    state = WorkspaceState(config=cfg)
    wav = tmp_path / "Kick.wav"
    wav.write_bytes(b"RIFF")
    tc = TrackContext(
        filename="Kick.wav", filepath=str(wav), audio_data=None,
        samplerate=48000, channels=1, total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=4.0, method="rms",
        data={"gain_db": 4.0, "fader_offset": -4.0},
    )
    proc = CubaseDawProcessor(is_blank_project=True)
    proc.configure(state.flat_config())
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg)
    sess.transfer_manifest = [TransferEntry(entry_id="Kick.wav", output_filename="Kick.wav", daw_track_name="Kick")]
    sess.daw_state[proc.id] = {
        "folders": [{"id": "f0", "name": "KIK", "folder_type": "routing", "parent_id": None}],
        "assignments": {"Kick.wav": "f0"},
    }
    state.session = sess

    ctrl = SessionAssemblyController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        on_capture_session_state=dict,
        on_enqueue_batch_item=lambda _item: False,
        on_is_prepare_running=lambda: False,
    )
    try:
        state.active_daw_processor = proc
        ctrl.page.set_daw_mode("cubase", is_blank_project=True)
        ctrl.populate_folder_tree()
        child = ctrl.page.folder_tree.topLevelItem(0).child(0)
        assert child is not None and "+4.0 dB" in child.text(2)

        # Skipping normalization on the track must invalidate signature and update gain column
        tc.processor_skip.add("bimodal_normalize")
        ctrl.populate_folder_tree()
        child = ctrl.page.folder_tree.topLevelItem(0).child(0)
        assert child is not None and "+0.0 dB" in child.text(2)

        # Switching to manual gain without bimodal result must also refresh immediately
        tc.processor_skip.clear()
        tc.processor_results.clear()
        tc.manual_gain_db = -2.5
        ctrl.populate_folder_tree()
        child = ctrl.page.folder_tree.topLevelItem(0).child(0)
        assert child is not None and "-2.5 dB" in child.text(2)
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        qapp.processEvents()


def test_signal_flow_cancel_from_busy_and_error_recovery_restore_graph_content(
    qapp: QApplication,
) -> None:
    from sessionprepgui.daw.signal_flow_panel import _STACK_BUSY, _STACK_CONTENT, _STACK_ERROR

    cfg = build_defaults()
    state = WorkspaceState(config=cfg)
    proc = CubaseDawProcessor(is_blank_project=True)
    proc.configure(state.flat_config())
    graph_dict: dict[str, Any] = {
        "master_id": "m",
        "nodes": {
            "m": {
                "node_id": "m",
                "name": "Stereo Out",
                "kind": "master",
                "tier": 0,
                "pre_peak_db": -12.0,
                "pre_rms_db": -20.0,
                "auto_fader_db": 0.0,
                "applied_fader_db": 0.0,
                "post_peak_db": -12.0,
                "post_rms_db": -20.0,
                "channels": 2,
            }
        },
        "edges": [],
        "warnings": [],
    }
    sess = SessionContext(tracks=[], output_tracks=[], config=cfg)
    sess.daw_state[proc.id] = {
        "folders": [{"id": "f0", "name": "KIK", "folder_type": "routing", "parent_id": None}],
        "assignments": {"Kick.wav": "f0"},
        "signal_flow": graph_dict,
    }
    state.session = sess

    ctrl = SessionAssemblyController(
        state,
        _StubShell(),  # type: ignore[arg-type]
        on_capture_session_state=dict,
        on_enqueue_batch_item=lambda _item: False,
        on_is_prepare_running=lambda: False,
    )
    try:
        state.active_daw_processor = proc
        sf = ctrl.signal_flow_ctrl
        sf.sync_from_session()
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == _STACK_CONTENT

        # Entering Busy then cancelling must restore _STACK_CONTENT rather than skipping show_graph
        ctrl.page.signal_flow_panel.show_busy(0, 0, "Summing…")
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == _STACK_BUSY
        sf.cancel_preview(wait=False, restore_ui=True, user_initiated=True)
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == _STACK_CONTENT

        # Transient error state must also recover to _STACK_CONTENT on sync_from_session
        ctrl.page.signal_flow_panel.show_error("Transient failure", "Retry later")
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == _STACK_ERROR
        sf.sync_from_session()
        assert ctrl.page.signal_flow_panel.stack.currentIndex() == _STACK_CONTENT
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        qapp.processEvents()
