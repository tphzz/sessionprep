"""Comprehensive unit tests for detachable & re-attachable Setting and Detector Help windows."""

from __future__ import annotations

import json
from urllib.parse import quote

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QRect, Qt, QUrl
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from sessionpreplib.models import DetectorResult, SessionContext, Severity, TrackContext
from sessionprepgui import settings as settings_mod
from sessionprepgui.analysis.config_controller import SessionConfigController
from sessionprepgui.detail import report
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.file_review import FileReviewPane
from sessionprepgui.detail.help_panel import FileReportPane
from sessionprepgui.help_window import (
    DEFAULT_HELP_WINDOW_HEIGHT,
    DEFAULT_HELP_WINDOW_WIDTH,
    HELP_FAMILY_DETECTOR,
    HELP_FAMILY_SETTING,
    HelpWindowStore,
    clamp_help_geometry,
    default_help_geometry,
)
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.help_controller import NARROW_POPOVER_BREAKPOINT
from sessionprepgui.settings import build_defaults, load_config, sanitize_window_rect, update_app_ui_preferences
from sessionprepgui.state import WorkspaceState
from sessionprepgui.tracks.phase2_page import Phase2Page
from sessionprepgui.tracks.table_widgets import _TAB_FILE, _TAB_SESSION
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp(_font_app):
    return _font_app


class _TableDetector:
    """Synthetic detector with a two-column HTML table and scrollable help body."""

    def __init__(self, key: str = "dc_offset", *, long_help: bool = True) -> None:
        self.id = key
        self.name = "DC Offset & Subsonic Check"
        paras = 24 if long_help else 2
        table = (
            "<table>"
            "<tr><td>Metric</td><td style='padding-left:12px;'>Meaning in mix prep</td></tr>"
            "<tr><td>Peak</td><td style='padding-left:12px;'>Maximum sample amplitude</td></tr>"
            "</table>"
        )
        self._help = (
            "<h3>Description</h3>"
            + table
            + "".join(
                f"<p>Passage {i}: inspect this detector finding before preparing the mix session.</p>"
                for i in range(paras)
            )
        )

    def effective_severity(self, result: DetectorResult) -> Severity:
        return result.severity

    def render_html(self, result: DetectorResult, current: TrackContext) -> str:
        return f"<tr><td>Rich result {self.id}</td></tr>"

    def html_help(self) -> str:
        return self._help


class _StubShell:
    def show_status(self, message: str) -> None:
        pass

    def show_status_prompt(self, *args, **kwargs) -> None:
        pass

    def dismiss_status_prompt(self, *args, **kwargs) -> None:
        pass

    def progress_start(self, *args, **kwargs) -> None:
        pass

    def progress_message(self, *args, **kwargs) -> None:
        pass

    def progress_value(self, *args, **kwargs) -> None:
        pass

    def progress_finish(self, *args, **kwargs) -> None:
        pass

    def progress_fail(self, *args, **kwargs) -> None:
        pass

    def clear_progress(self) -> None:
        pass

    def set_phase_enabled(self, *args, **kwargs) -> None:
        pass

    def switch_to_phase(self, *args, **kwargs) -> None:
        pass

    def current_phase(self) -> int:
        return 1

    def is_phase_enabled(self, *args, **kwargs) -> bool:
        return True

    def register_phase_progress_layout(self, *args, **kwargs) -> None:
        pass

    def dialog_parent(self) -> QWidget | None:
        return None

    def is_batch_mode(self) -> bool:
        return False

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass

    def set_window_title(self, *args, **kwargs) -> None:
        pass


def _settle(qapp: QApplication, widget: QWidget | None = None, rounds: int = 3) -> None:
    if widget is not None and widget.layout() is not None:
        widget.layout().activate()
    for _ in range(rounds):
        qapp.processEvents()


def _make_detector_session(filename: str = "Kick.wav", key: str = "dc_offset") -> tuple[SessionContext, TrackContext]:
    track = TrackContext(filename, "missing.wav", None, 48000, 1, 96000, "24-bit", "PCM_24", 2.0)
    det = _TableDetector(key, long_help=True)
    track.detector_results[det.id] = DetectorResult(
        det.id,
        Severity.PROBLEM,
        "DC offset detected (+1.2%)",
        {"dc_offset_db": -38.0, "dc_warn": True},
        hint="Remove DC offset before dynamics processing.",
    )
    return SessionContext([track], {}, detectors=[det]), track


def _open_detector_help(pane: FileReportPane, key: str, qapp: QApplication) -> None:
    pane.report.activate_report_link(QUrl("report-help:" + quote(key, safe="")))
    _settle(qapp, pane)


def test_help_geometry_sanitization_clamping_and_orthogonal_disk_persistence(qapp, tmp_path, monkeypatch):
    assert sanitize_window_rect(None) is None
    assert sanitize_window_rect([100, 100, 0, 400]) is None  # non-positive width
    assert sanitize_window_rect([100, 100, 400, -10]) is None  # negative height
    assert sanitize_window_rect([True, 100, 440, 560]) is None  # bool rejected
    assert sanitize_window_rect(["100", 100, 440, 560]) is None
    assert sanitize_window_rect([120, 140, 440, 560]) == [120, 140, 440, 560]

    # Too-small and disconnected/far-offscreen rects fail clamping and fall back cleanly
    assert clamp_help_geometry(QRect(100, 100, 200, 400)) is None  # width < 320
    assert clamp_help_geometry(QRect(100, 100, 400, 200)) is None  # height < 340
    assert clamp_help_geometry(QRect(999999, 999999, 440, 560)) is None
    default_rect = default_help_geometry(None)
    assert default_rect.width() <= DEFAULT_HELP_WINDOW_WIDTH
    assert default_rect.height() <= DEFAULT_HELP_WINDOW_HEIGHT
    assert default_rect.width() >= 320 and default_rect.height() >= 340

    # Partially offscreen rect is clamped into an intersecting screen
    avail = qapp.primaryScreen().availableGeometry()
    clamped = clamp_help_geometry(QRect(avail.right() - 80, avail.bottom() - 80, 440, 560))
    assert clamped is not None
    assert avail.contains(clamped)

    # Orthogonal disk persistence preserves unrelated config and sanitizes corrupt geometry on reload
    cfg_file = tmp_path / "sessionprep.config.json"
    monkeypatch.setattr(settings_mod, "config_path", lambda: str(cfg_file))
    initial = build_defaults()
    initial["app"]["default_project_dir"] = "/studio/stems"
    settings_mod.save_config(initial)

    update_app_ui_preferences(
        {"setting_help_detached": True, "setting_help_geometry": [120, 140, 460, 580]}
    )
    reloaded = load_config()
    assert reloaded["app"]["default_project_dir"] == "/studio/stems"
    assert reloaded["app"]["setting_help_detached"] is True
    assert reloaded["app"]["setting_help_geometry"] == [120, 140, 460, 580]

    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    raw["app"]["setting_help_geometry"] = ["corrupt", 10, 10, 10]
    cfg_file.write_text(json.dumps(raw), encoding="utf-8")
    sanitized = load_config()
    assert sanitized["app"]["setting_help_geometry"] is None


def test_detector_help_detach_reclaims_width_unstacks_tables_and_reattaches(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    store = HelpWindowStore()
    browser = ReportBrowser({})
    pane = FileReportPane(browser, help_store=store)
    try:
        pane.resize(400, 540)
        pane.show()
        session, track = _make_detector_session()
        pane.report.present_track(track, session)
        _settle(qapp, pane)

        _open_detector_help(pane, "dc_offset", qapp)
        assert not pane._help_dock.isHidden()
        assert pane._help_panel.width() == 160
        assert pane._help_stacked is True
        assert pane._narrow_header is True
        # Narrow 2-row fallback places help_title in row 2 and keeps buttons inside header
        assert pane._header_root_layout.indexOf(pane.help_title) >= 0
        assert pane.close_button.geometry().right() <= pane._help_panel.width()
        docked_report_w = pane.report.width()
        assert docked_report_w < 250

        # Scroll down, then detach
        pane.help_browser.verticalScrollBar().setValue(180)
        _settle(qapp, pane)
        before_anchor = pane._capture_help_anchor()
        pane.detach_button.click()
        _settle(qapp, pane)

        win = pane.floating_window
        assert win is not None and win.isVisible()
        assert bool(win.windowFlags() & Qt.WindowType.Tool)
        assert pane.is_detached is True
        assert store.is_detached(HELP_FAMILY_DETECTOR) is True
        assert pane._help_dock.isHidden()
        assert pane.report.width() == pane.width()
        assert pane.close_button.isHidden()
        assert pane.detach_button.text() == ""
        assert "Re-attach" in pane.detach_button.accessibleName()
        assert pane._help_stacked is False
        assert pane._narrow_header is False
        assert before_anchor is not None
        after_anchor = pane._capture_help_anchor()
        assert after_anchor is not None and after_anchor[0] == before_anchor[0]

        # Re-attach via symbol-only button restores docked 160 px narrow 2-row header + stacked tables
        pane.detach_button.click()
        _settle(qapp, pane)
        assert pane.is_detached is False
        assert store.is_detached(HELP_FAMILY_DETECTOR) is False
        assert not win.isVisible()
        assert not pane._help_dock.isHidden()
        assert not pane.close_button.isHidden()
        assert pane._help_stacked is True
        assert pane._narrow_header is True
        assert pane.report.width() == docked_report_w
    finally:
        pane.dispose()
        dispose_window(pane)


def test_detector_help_close_and_escape_keep_detached_preference_and_keyboard_contracts(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    store = HelpWindowStore()
    browser = ReportBrowser({})
    pane = FileReportPane(browser, help_store=store)
    try:
        pane.resize(960, 560)
        pane.show()
        pane.activateWindow()
        session, track = _make_detector_session()
        pane.report.present_track(track, session)
        _settle(qapp, pane)

        _open_detector_help(pane, "dc_offset", qapp)
        # Docked Tab order: detach -> close -> help_browser, and Space ShortcutOverride accepted
        assert qapp.focusWidget() is pane.help_browser
        QTest.keyClick(pane.help_browser, Qt.Key.Key_Backtab)
        _settle(qapp, pane)
        assert qapp.focusWidget() is pane.close_button
        QTest.keyClick(pane.close_button, Qt.Key.Key_Backtab)
        _settle(qapp, pane)
        assert qapp.focusWidget() is pane.detach_button
        QTest.keyClick(pane.detach_button, Qt.Key.Key_Tab)
        _settle(qapp, pane)
        assert qapp.focusWidget() is pane.close_button
        for btn in (pane.detach_button, pane.close_button):
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
            assert btn.event(ev) is True and ev.isAccepted()
            alt_ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.AltModifier)
            assert not alt_ev.isAccepted()

        pane.detach_help()
        _settle(qapp, pane)
        win = pane.floating_window
        assert win is not None and win.isVisible()

        # OS title-bar close returns True (closeAllWindows safe) and keeps detached preference
        assert win.close() is True
        _settle(qapp, pane)
        assert not win.isVisible()
        assert pane._help_dock.isHidden()
        assert pane.active_detector_id is None
        assert store.is_detached(HELP_FAMILY_DETECTOR) is True

        # Next Help click reopens detached automatically
        _open_detector_help(pane, "dc_offset", qapp)
        assert win.isVisible()
        assert pane._help_dock.isHidden()

        # Esc inside floating window closes Help completely and keeps detached preference
        QTest.keyClick(pane.help_browser, Qt.Key.Key_Escape)
        _settle(qapp, pane)
        assert not win.isVisible()
        assert pane.active_detector_id is None
        assert store.is_detached(HELP_FAMILY_DETECTOR) is True
    finally:
        pane.dispose()
        dispose_window(pane)


def test_detector_help_auto_hides_on_owner_inactive_repair_editor_and_track_change(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    store = HelpWindowStore()
    browser = ReportBrowser({})
    pane = FileReportPane(browser, help_store=store)
    review = FileReviewPane(pane)
    try:
        review.resize(960, 560)
        review.show()
        session, track = _make_detector_session("Kick.wav")
        pane.report.present_track(track, session)
        _settle(qapp, review)

        _open_detector_help(pane, "dc_offset", qapp)
        pane.detach_help()
        _settle(qapp, review)
        win = pane.floating_window
        assert win is not None and win.isVisible()

        # Owner tab/phase switch hides detached window and restores it on return
        pane.set_owner_active(False)
        _settle(qapp, review)
        assert not win.isVisible()
        pane.set_owner_active(True)
        _settle(qapp, review)
        assert win.isVisible()

        # Entering TrackRepairEditor hides detached Detector Help; returning restores it
        review.open_track(track, session, "dc_offset")
        _settle(qapp, review)
        assert review.currentWidget() is review.scroll
        assert not win.isVisible()
        review.back_to_findings()
        _settle(qapp, review)
        assert review.currentWidget() is pane
        assert win.isVisible()

        # Switching to another track closes stale detached Help
        session2, track2 = _make_detector_session("Snare.wav")
        pane.report.present_track(track2, session2)
        _settle(qapp, review)
        assert not win.isVisible()
        assert pane.active_detector_id is None
    finally:
        pane.dispose()
        dispose_window(review)


def test_setting_help_dock_and_narrow_popover_detach_reattach_and_live_follow(qapp):
    store = HelpWindowStore()
    dlg = PreferencesDialog(build_defaults(), initial_preset_section="analysis", help_store=store)
    try:
        dlg.resize(1200, 720)
        dlg.show()
        _settle(qapp, dlg)
        ctrl = dlg._preset_help_ctrl
        widgets = dict(dlg._cfg_widgets["analysis"])
        win_spin = widgets["window"]
        pct_spin = widgets["rms_percentile"]

        # Open docked Help then detach via header button
        win_spin._param_help_button.click()
        _settle(qapp, dlg)
        assert ctrl.dock.isVisible()
        ctrl.dock.panel.detach_button.click()
        _settle(qapp, dlg)

        win = ctrl.floating_window
        body = ctrl.floating_body
        assert win is not None and win.isVisible()
        assert body is not None
        assert not ctrl.dock.isVisible()
        assert dlg._preset_help_btn.isChecked()
        assert body.close_button.isHidden()
        assert body.detach_button.text() == ""
        assert store.is_detached(HELP_FAMILY_SETTING) is True
        assert "window" in body.browser.toPlainText()

        # Clicking / focusing another row updates detached window live without stealing focus
        dlg.activateWindow()
        _settle(qapp, dlg)
        QTest.mouseClick(pct_spin._param_row_container, Qt.MouseButton.LeftButton)
        pct_spin.setFocus(Qt.FocusReason.OtherFocusReason)
        _settle(qapp, dlg)
        assert "rms_percentile" in body.browser.toPlainText()
        assert pct_spin.hasFocus()

        # Narrowing below 900 px keeps detached window open and updates Re-attach tooltip
        dlg.resize(NARROW_POPOVER_BREAKPOINT - 120, 720)
        _settle(qapp, dlg)
        assert win.isVisible()
        assert "popover" in body.detach_button.toolTip().lower()

        # Re-attaching while < 900 px falls back cleanly to ParamHelpPopover (even if row filtered out)
        ctrl.apply_filter("nonexistent_xyz_setting")
        _settle(qapp, dlg)
        body.detach_button.click()
        _settle(qapp, dlg)
        assert not win.isVisible()
        assert store.is_detached(HELP_FAMILY_SETTING) is False
        assert ctrl.popover.isVisible()

        # Detaching from narrow Popover promotes cleanly without _on_popover_closed unchecking '?'
        ctrl.popover.panel.detach_button.click()
        _settle(qapp, dlg)
        assert not ctrl.popover.isVisible()
        assert win.isVisible()
        assert dlg._preset_help_btn.isChecked()
        assert store.is_detached(HELP_FAMILY_SETTING) is True
    finally:
        dispose_window(dlg)


def test_setting_help_close_preserves_detached_preference_and_esc_never_dismisses_dialog(qapp):
    store = HelpWindowStore()
    dlg = PreferencesDialog(build_defaults(), initial_preset_section="analysis", help_store=store)
    try:
        dlg.resize(1200, 720)
        dlg.show()
        _settle(qapp, dlg)
        ctrl = dlg._preset_help_ctrl
        win_spin = dict(dlg._cfg_widgets["analysis"])["window"]

        # Regression guard: Esc while docked Help browser itself has focus closes Dock without ambiguity
        win_spin._param_help_button.click()
        _settle(qapp, dlg)
        ctrl.dock.panel.browser.setFocus(Qt.FocusReason.OtherFocusReason)
        _settle(qapp, dlg)
        QTest.keyClick(ctrl.dock.panel.browser, Qt.Key.Key_Escape)
        _settle(qapp, dlg)
        assert dlg.isVisible() and not ctrl.dock.isVisible()

        # Detach, then toggle closed via same-row '?' button -> keeps detached preference
        win_spin._param_help_button.click()
        _settle(qapp, dlg)
        ctrl.detach_help()
        _settle(qapp, dlg)
        win = ctrl.floating_window
        assert win is not None and win.isVisible()
        win_spin._param_help_button.click()
        _settle(qapp, dlg)
        assert not win.isVisible()
        assert not dlg._preset_help_btn.isChecked()
        assert store.is_detached(HELP_FAMILY_SETTING) is True

        # Header '?' button reopens directly in detached floating window
        dlg._preset_help_btn.click()
        _settle(qapp, dlg)
        assert win.isVisible() and dlg._preset_help_btn.isChecked()

        # Esc inside focused floating window closes Help, keeps dialog open & detached preference True
        assert ctrl.floating_body is not None
        QTest.keyClick(ctrl.floating_body.browser, Qt.Key.Key_Escape)
        _settle(qapp, dlg)
        assert dlg.isVisible()
        assert not win.isVisible()
        assert not dlg._preset_help_btn.isChecked()
        assert store.is_detached(HELP_FAMILY_SETTING) is True

        # F1 reopens detached Help; Esc inside PreferencesDialog closes Help without dismissing dialog
        QTest.keyClick(dlg._preset_tree, Qt.Key.Key_F1)
        _settle(qapp, dlg)
        assert win.isVisible()
        QTest.keyClick(dlg._preset_tree, Qt.Key.Key_Escape)
        _settle(qapp, dlg)
        assert dlg.isVisible() and not win.isVisible()
        assert store.is_detached(HELP_FAMILY_SETTING) is True
    finally:
        dispose_window(dlg)


def test_preferences_dialog_shares_single_floating_window_across_global_and_presets_tabs(qapp):
    store = HelpWindowStore()
    dlg = PreferencesDialog(build_defaults(), help_store=store)
    try:
        dlg.resize(1200, 720)
        dlg.show()
        _settle(qapp, dlg)

        # Open & detach on Global tab
        dlg._global_help_btn.click()
        _settle(qapp, dlg)
        dlg._global_help_ctrl.detach_help()
        _settle(qapp, dlg)
        shared = dlg._shared_help_window
        assert shared.isVisible()
        assert dlg._global_help_btn.isChecked()
        assert not dlg._preset_help_btn.isChecked()

        # Switch to Config Presets tab -> same single window stays visible and transfers cleanly
        dlg._tabs.setCurrentIndex(dlg._preset_tab_index)
        _settle(qapp, dlg)
        assert dlg._preset_help_ctrl.floating_window is shared
        assert shared.isVisible()
        assert not dlg._global_help_btn.isChecked()
        assert dlg._preset_help_btn.isChecked()

        # Re-attaching from Config Presets docks into Preset dock and hides shared window
        assert dlg._preset_help_ctrl.floating_body is not None
        dlg._preset_help_ctrl.floating_body.detach_button.click()
        _settle(qapp, dlg)
        assert not shared.isVisible()
        assert dlg._preset_help_ctrl.dock.isVisible()
        assert not dlg._global_help_ctrl.dock.isVisible()
        assert store.is_detached(HELP_FAMILY_SETTING) is False
    finally:
        dispose_window(dlg)


def test_setting_help_persistence_is_orthogonal_to_preferences_save_and_cancel(qapp, tmp_path, monkeypatch):
    cfg_file = tmp_path / "sessionprep.config.json"
    monkeypatch.setattr(settings_mod, "config_path", lambda: str(cfg_file))
    live_cfg = build_defaults()
    settings_mod.save_config(live_cfg)
    store = HelpWindowStore.from_config(live_cfg, persist_to_disk=True)

    # Detaching & moving inside Preferences does NOT dirty Preferences and survives Cancel
    dlg1 = PreferencesDialog(live_cfg, help_store=store)
    try:
        dlg1.resize(1200, 720)
        dlg1.show()
        _settle(qapp, dlg1)
        dlg1._global_help_btn.click()
        _settle(qapp, dlg1)
        dlg1._global_help_ctrl.detach_help()
        _settle(qapp, dlg1)
        dlg1._shared_help_window.setGeometry(QRect(160, 140, 480, 600))
        _settle(qapp, dlg1)
        assert dlg1._save_btn.property("dirtyMarker") in (None, False)
        dlg1.reject()
        _settle(qapp, dlg1)
    finally:
        dispose_window(dlg1)

    assert live_cfg["app"]["setting_help_detached"] is True
    assert live_cfg["app"]["setting_help_geometry"] == [160, 140, 480, 600]
    disk_after_cancel = load_config()
    assert disk_after_cancel["app"]["setting_help_detached"] is True
    assert disk_after_cancel["app"]["setting_help_geometry"] == [160, 140, 480, 600]

    # Re-attaching inside a second Preferences session is preserved when Save commits config
    dlg2 = PreferencesDialog(live_cfg, help_store=store)
    try:
        dlg2.resize(1200, 720)
        dlg2.show()
        _settle(qapp, dlg2)
        dlg2._global_help_btn.click()
        _settle(qapp, dlg2)
        assert dlg2._shared_help_window.isVisible()
        dlg2._global_help_ctrl.reattach_help()
        _settle(qapp, dlg2)
        dlg2._on_save()
        _settle(qapp, dlg2)
        assert dlg2.saved is True
        saved_cfg = dlg2.result_config()
    finally:
        dispose_window(dlg2)

    assert saved_cfg["app"]["setting_help_detached"] is False
    assert load_config()["app"]["setting_help_detached"] is False


def test_phase2_hosts_suspend_and_restore_detached_help_across_tabs_phases_and_modals(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    cfg = build_defaults()
    store = HelpWindowStore.from_config(cfg, persist_to_disk=False)
    host = QWidget()
    layout = QVBoxLayout(host)
    state = WorkspaceState(host, config=cfg)
    phase2 = Phase2Page({}, parent=host)
    phase2.file_report_pane.set_help_store(store, window_parent=host)
    config_ctrl = SessionConfigController(
        state,
        _StubShell(),
        detail_tabs=phase2.detail_tabs,
        help_store=store,
        window_parent=host,
        parent=host,
    )
    phase2.add_groups_tab(QWidget())
    phase2.add_config_tab(config_ctrl.page)
    layout.addWidget(phase2)
    try:
        host.resize(1200, 760)
        host.show()
        phase2.detail_tabs.setTabEnabled(_TAB_FILE, True)
        phase2.detail_tabs.setTabEnabled(_TAB_SESSION, True)
        phase2.set_phase_active(True)
        config_ctrl.set_phase_active(True)

        # Detach Setting Help on Phase 2 Config tab
        phase2.detail_tabs.setCurrentIndex(_TAB_SESSION)
        _settle(qapp, host)
        config_ctrl.help_toggle_btn.click()
        _settle(qapp, host)
        config_ctrl.help_controller.detach_help()
        _settle(qapp, host)
        cfg_win = config_ctrl.help_controller.floating_window
        assert cfg_win is not None and cfg_win.isVisible()

        # Switching to File tab auto-hides Config detached Help
        phase2.detail_tabs.setCurrentIndex(_TAB_FILE)
        _settle(qapp, host)
        assert not cfg_win.isVisible()

        # Detach Detector Help on File tab
        session, track = _make_detector_session()
        phase2.file_report.present_track(track, session)
        _settle(qapp, host)
        _open_detector_help(phase2.file_report_pane, "dc_offset", qapp)
        phase2.file_report_pane.detach_help()
        _settle(qapp, host)
        det_win = phase2.file_report_pane.floating_window
        assert det_win is not None and det_win.isVisible()

        # Modal Preferences suspension hides Detector Help; changing setting_help_detached does not break it
        phase2.set_modal_suspended(True)
        config_ctrl.set_modal_suspended(True)
        _settle(qapp, host)
        assert not det_win.isVisible()
        store.set_detached(HELP_FAMILY_SETTING, False)
        phase2.set_modal_suspended(False)
        config_ctrl.set_modal_suspended(False)
        _settle(qapp, host)
        assert det_win.isVisible()

        # Returning to Config tab respects setting_help_detached == False (does not wrongly pop back up)
        phase2.detail_tabs.setCurrentIndex(_TAB_SESSION)
        _settle(qapp, host)
        assert not det_win.isVisible()
        assert not cfg_win.isVisible()
        assert not config_ctrl.help_toggle_btn.isChecked()
    finally:
        phase2.file_report_pane.dispose()
        config_ctrl.dispose()
        dispose_window(host)


def test_detector_help_switching_finding_preserves_unsaved_moved_geometry(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    store = HelpWindowStore()
    browser = ReportBrowser({})
    pane = FileReportPane(browser, help_store=store)
    try:
        pane.resize(960, 560)
        pane.show()
        track = TrackContext("Kick.wav", "missing.wav", None, 48000, 1, 96000, "24-bit", "PCM_24", 2.0)
        d1 = _TableDetector("dc_offset", long_help=False)
        d2 = _TableDetector("subsonic", long_help=False)
        for det in (d1, d2):
            track.detector_results[det.id] = DetectorResult(
                det.id, Severity.PROBLEM, f"{det.id} detected", {}, hint="Inspect before mixing."
            )
        session = SessionContext([track], {}, detectors=[d1, d2])
        pane.report.present_track(track, session)
        _settle(qapp, pane)

        _open_detector_help(pane, "dc_offset", qapp)
        pane.detach_help()
        _settle(qapp, pane)
        win = pane.floating_window
        assert win is not None and win.isVisible()

        # Move/resize floating window and IMMEDIATELY switch finding before the 300 ms debounce fires
        moved = QRect(180, 150, 500, 610)
        win.setGeometry(moved)
        _settle(qapp, pane)
        _open_detector_help(pane, "subsonic", qapp)
        assert win.geometry() == moved
        assert pane.active_detector_id == "subsonic"
    finally:
        pane.dispose()
        dispose_window(pane)


def test_detached_setting_help_close_preserves_followed_row_and_cross_host_dock_sync(qapp):
    store = HelpWindowStore()
    dlg = PreferencesDialog(build_defaults(), initial_preset_section="analysis", help_store=store)
    try:
        dlg.resize(1200, 720)
        dlg.show()
        _settle(qapp, dlg)
        ctrl = dlg._preset_help_ctrl
        widgets = dict(dlg._cfg_widgets["analysis"])
        win_spin = widgets["window"]
        pct_spin = widgets["rms_percentile"]

        # Open on row 1, detach, click row 2 to live-track, then close floating window via Esc
        win_spin._param_help_button.click()
        _settle(qapp, dlg)
        ctrl.detach_help()
        _settle(qapp, dlg)
        dlg.activateWindow()
        _settle(qapp, dlg)
        QTest.mouseClick(pct_spin._param_row_container, Qt.MouseButton.LeftButton)
        _settle(qapp, dlg)
        assert pct_spin._param_row_container.property("selectedRow") is True
        assert ctrl.floating_window is not None
        QTest.keyClick(ctrl.floating_window, Qt.Key.Key_Escape)
        _settle(qapp, dlg)
        # Selection must stay on row 2 (rms_percentile), NOT snap back to row 1 (window)
        assert pct_spin._param_row_container.property("selectedRow") is True
        assert win_spin._param_row_container.property("selectedRow") is False

        # Cross-host docked -> detached flip hides stale ParamHelpDock when returning to owner
        store.set_detached(HELP_FAMILY_SETTING, False)
        win_spin._param_help_button.click()
        _settle(qapp, dlg)
        assert ctrl.dock.isVisible()
        ctrl.set_owner_active(False)
        store.set_detached(HELP_FAMILY_SETTING, True)
        ctrl.set_owner_active(True)
        _settle(qapp, dlg)
        assert not ctrl.dock.isVisible()
        assert not dlg._preset_help_btn.isChecked()
    finally:
        dispose_window(dlg)
