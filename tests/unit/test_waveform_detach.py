"""Unit tests for generic WaveformPanel Detach/Re-attach across Phases 1–3 and General pan-law UI."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit, QSplitter, QWidget

from sessionprepgui.daw.page import SessionAssemblyPage
from sessionprepgui.daw.strip_controller import StripSilencePreviewController
from sessionprepgui.detail.controller import TrackDetailController
from sessionprepgui.prefs.page_general import GeneralPage
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.topology.controller import TopologyController
from sessionprepgui.tracks.phase2_page import Phase2Page
from sessionprepgui.tracks.table_widgets import _TAB_FILE, _TAB_SUMMARY
from sessionprepgui.waveform import DetachedWaveformWindow, WaveformDetachController, WaveformPanel
from sessionprepgui.waveform.detach import _clamp_geometry_to_screens
from sessionpreplib.param_help import impact_scope_label, resolve_param_help


class _MinimalShell:
    def __init__(self) -> None:
        self.parent_widget = QWidget()
        self.status_messages: list[str] = []

    def show_status(self, message: str) -> None:
        self.status_messages.append(message)

    def show_status_prompt(self, *_args, **_kwargs) -> None:
        pass

    def dismiss_status_prompt(self, *_args, **_kwargs) -> None:
        pass

    def dialog_parent(self) -> QWidget:
        return self.parent_widget

    def set_phase_enabled(self, _phase: int, _enabled: bool) -> None:
        pass

    def current_phase(self) -> int:
        return 0

    def register_phase_progress_layout(self, _phase: int, _layout) -> None:
        pass


class _MinimalPlayback:
    def __init__(self) -> None:
        self.is_playing = False
        self.play_start_sample = 0
        self.stop_calls = 0

    @property
    def cursor_updated(self):
        return _DummySignal()

    @property
    def playback_finished(self):
        return _DummySignal()

    def play(self, *_args, **_kwargs) -> None:
        self.is_playing = True

    def stop(self) -> None:
        self.is_playing = False
        self.stop_calls += 1


class _DummySignal:
    def connect(self, _slot) -> None:
        pass


def test_detach_and_reattach_preserves_live_panel_geometry_and_close_semantics(_font_app):
    splitter = QSplitter(Qt.Orientation.Vertical)
    top_pane = QWidget()
    panel = WaveformPanel(analysis_mode=False)
    splitter.addWidget(top_pane)
    splitter.addWidget(panel)
    splitter.setStretchFactor(0, 3)
    splitter.setStretchFactor(1, 1)
    splitter.resize(1000, 700)
    splitter.setSizes([400, 300])
    splitter.show()
    _font_app.processEvents()

    space_hits: list[int] = []
    ctrl = WaveformDetachController(
        panel,
        splitter,
        phase_title="Track Layout",
        on_toggle_playback=lambda: space_hits.append(1),
    )
    try:
        # Load audio and zoom/cursor before detaching
        audio = np.zeros((4800, 2), dtype=np.float64)
        panel.waveform.set_audio(audio, 48000)
        panel.waveform.set_cursor(1200)
        panel.set_expanded(False)

        # Detaching from collapsed auto-expands, moves exact live panel, inserts 32 px placeholder
        ctrl.detach()
        _font_app.processEvents()
        assert ctrl.is_detached
        assert panel.is_detached()
        assert panel.is_expanded()
        assert not panel.disclosure_button.isVisible()
        assert ctrl.placeholder is not None and ctrl.placeholder.height() == 32
        assert splitter.indexOf(ctrl.placeholder) == 1
        assert isinstance(ctrl.window, DetachedWaveformWindow)
        assert ctrl.window.windowTitle() == "SessionPrep \u2014 Waveform Preview (Track Layout)"
        assert panel.waveform._cursor_sample == 1200

        # Programmatic collapse is ignored while detached
        panel.set_expanded(False)
        assert panel.is_expanded()

        # Real Key_Space toggles playback on waveform, is ignored on text input, and activates focused buttons natively
        panel.waveform.setFocus()
        _font_app.processEvents()
        QTest.keyClick(panel.waveform, Qt.Key.Key_Space)
        assert space_hits == [1]

        edit = QLineEdit(ctrl.window)
        edit.show()
        edit.setFocus()
        _font_app.processEvents()
        QTest.keyClick(edit, Qt.Key.Key_Space)
        assert space_hits == [1]

        # Focused detach/re-attach button receives Space natively (re-attaches without toggling playback)
        target_geom = QRect(60, 80, 720, 360)
        ctrl.window.setGeometry(target_geom)
        panel.detach_btn.setFocus()
        _font_app.processEvents()
        QTest.keyClick(panel.detach_btn, Qt.Key.Key_Space)
        _font_app.processEvents()
        assert space_hits == [1]
        assert not ctrl.is_detached
        assert not panel.is_detached()
        assert panel.disclosure_button.isVisible()
        assert splitter.indexOf(panel) == 1
        assert panel.sizePolicy().verticalStretch() == 1
        assert ctrl.placeholder is None and ctrl.window is None
        assert panel.waveform._cursor_sample == 1200

        # Re-detaching restores remembered geometry; window X also re-attaches cleanly
        ctrl.detach()
        _font_app.processEvents()
        assert ctrl.window is not None
        assert ctrl.window.geometry().size() == target_geom.size()
        ctrl.window.close()
        _font_app.processEvents()
        assert not ctrl.is_detached

        # Oversized / off-screen geometry clamps cleanly
        assert _clamp_geometry_to_screens(QRect(-99999, -99999, 720, 360)) is None
        clamped = _clamp_geometry_to_screens(QRect(0, 0, 50000, 50000))
        assert clamped is not None and clamped.width() <= 50000
    finally:
        ctrl.dispose()
        splitter.close()
        splitter.deleteLater()
        _font_app.processEvents()


def test_active_phase_following_across_all_three_phases_and_phase2_file_tab(_font_app):
    state = WorkspaceState(config=build_defaults())
    shell = _MinimalShell()
    pb = _MinimalPlayback()

    topo = TopologyController(state, shell, pb)
    p2_page = Phase2Page(detector_help={})
    detail = TrackDetailController(
        state,
        shell,
        summary_view=p2_page.summary_view,
        file_report=p2_page.file_report,
        file_review=p2_page.file_review,
        repair_editor=p2_page.repair_editor,
        detail_tabs=p2_page.detail_tabs,
        track_table=p2_page.track_table,
        wf_panel=p2_page.wf_panel,
        playback=pb,
    )
    daw_page = SessionAssemblyPage()
    strip = StripSilencePreviewController(state, shell, daw_page, playback=pb)
    try:
        # Phase 1: detach, switch away (hides), return (restores)
        topo.set_phase_active(True)
        topo.detach_ctrl.detach()
        _font_app.processEvents()
        assert topo.detach_ctrl.window is not None and topo.detach_ctrl.window.isVisible()
        topo.set_phase_active(False)
        assert not topo.detach_ctrl.window.isVisible()
        topo.set_phase_active(True)
        assert topo.detach_ctrl.window.isVisible()

        # Phase 2: full-width waveform persists across all 4 detail tabs (Summary/File/Groups/Config)
        # and follows the active main phase tab.
        assert detail.detach_ctrl is not None
        p2_page.detail_tabs.setTabEnabled(_TAB_FILE, True)
        p2_page.detail_tabs.setCurrentIndex(_TAB_FILE)
        detail.set_phase_active(True)
        detail.detach_ctrl.detach()
        _font_app.processEvents()
        assert detail.detach_ctrl.window is not None and detail.detach_ctrl.window.isVisible()
        p2_page.detail_tabs.setCurrentIndex(_TAB_SUMMARY)
        assert detail.detach_ctrl.window.isVisible()
        p2_page.detail_tabs.setCurrentIndex(_TAB_FILE)
        assert detail.detach_ctrl.window.isVisible()
        detail.set_phase_active(False)
        assert not detail.detach_ctrl.window.isVisible()

        # Phase 3: detach preserves Strip Silence controls and follows active phase
        strip.set_phase_active(True)
        strip.detach_ctrl.detach()
        _font_app.processEvents()
        assert strip.detach_ctrl.window is not None and strip.detach_ctrl.window.isVisible()
        assert daw_page.strip_bar.parentWidget() is daw_page.wf_panel._body
        strip.set_phase_active(False)
        assert not strip.detach_ctrl.window.isVisible()
    finally:
        topo.dispose()
        detail.dispose()
        strip.dispose()
        assert not topo.detach_ctrl.is_detached
        assert not detail.detach_ctrl.is_detached
        assert not strip.detach_ctrl.is_detached
        topo.page.deleteLater()
        p2_page.deleteLater()
        daw_page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_general_preferences_pan_law_loads_commits_and_exposes_canonical_help(_font_app):
    page = GeneralPage()
    try:
        cfg = build_defaults()
        page.load(cfg)
        assert page.current_values()["monitor_pan_law_db"] == "-3"

        # Switch to 0 dB and commit back
        cfg["app"]["monitor_pan_law_db"] = "0"
        page.load(cfg)
        assert page.current_values()["monitor_pan_law_db"] == "0"
        out_cfg = build_defaults()
        page.commit(out_cfg)
        assert out_cfg["app"]["monitor_pan_law_db"] == "0"

        # Verify canonical ParamHelp metadata matches approved Preferences Help Dock spec
        from sessionprepgui.prefs.page_general import _APP_PARAMS

        spec = next(p for p in _APP_PARAMS if p.key == "monitor_pan_law_db")
        assert spec.group == "Waveform & Reports"
        assert list(spec.choices or ()) == ["-3", "0", "-6"]
        assert spec.choice_labels == {
            "-3": "-3 dB (Equal Power)",
            "0": "0 dB (Unity / Reaper)",
            "-6": "-6 dB (Linear)",
        }
        resolved = resolve_param_help(spec)
        assert resolved is not None
        assert impact_scope_label(resolved.impact_scope) == "Display only"
        assert set(resolved.option_effects.keys()) == {"-3", "0", "-6"}
        assert "sample-peak" in resolved.what_it_controls
        assert "-60 dBFS" in resolved.what_it_controls
    finally:
        page.deleteLater()
        _font_app.processEvents()
