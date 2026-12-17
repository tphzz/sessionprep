"""Focused unit tests for the collapsible Peak-Capped RMS card and compact File metadata."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QUrl
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from qt_helpers import dispose_window
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.help_panel import FileReportPane
from sessionprepgui.detail.report import (
    _format_track_duration,
    prepare_track_report,
    render_prepared_track_report,
)
from sessionprepgui.detail.report_normalization import DISCLOSURE_DOWN_URI, DISCLOSURE_RIGHT_URI
from sessionpreplib.models import DetectorResult, ProcessorResult, SessionContext, Severity, TrackContext
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_track(
    filename: str,
    *,
    sr: int = 44100,
    channels: int = 2,
    duration_sec: float = 162.80,
    total_samples: int = 7179335,
    mode: str = "Auto",
    governing: str = "Peak",
    gain_db: float = -6.0,
    post_peak_db: float = -6.0,
    post_rms_db: float = -19.6,
    post_true_peak_db: float | None = None,
    peak_warning_level: str = "none",
    classification: str | None = None,
    gain_staging_off: bool = False,
    group: str | None = None,
    group_limited: bool = False,
    gain_db_individual: float | None = None,
    error: str | None = None,
) -> tuple[TrackContext, PeakCappedRmsProcessor]:
    proc = PeakCappedRmsProcessor()
    proc.configure({})
    track = TrackContext(
        filename=filename,
        filepath=f"/tmp/{filename}",
        audio_data=None,
        samplerate=sr,
        channels=channels,
        total_samples=total_samples,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=duration_sec,
        group=group,
    )
    cls_text = classification or (f"{mode} ({governing})" if mode == "Auto" else mode)
    data = {
        "mode": mode,
        "governing": governing,
        "detected_peak_db": post_peak_db - gain_db,
        "detected_rms_db": post_rms_db - gain_db,
        "target_peak": -6.0,
        "target_rms": -18.0,
        "gain_for_peak": -6.0 - (post_peak_db - gain_db),
        "gain_for_rms": -18.0 - (post_rms_db - gain_db),
        "gain_db_individual": gain_db if gain_db_individual is None else gain_db_individual,
        "post_peak_db": post_peak_db,
        "post_rms_db": post_rms_db,
        "post_true_peak_db": post_true_peak_db,
        "peak_warning_level": peak_warning_level,
        "governing_peak_sample": 4083219,
        "governing_peak_time_s": 92.59,
        "next_peak_db": -0.2,
        "next_peak_exclusion_ms": 100.0,
        "balance_ignored": True,
        "gain_staging_off": gain_staging_off,
        "group_limited": group_limited,
        "group_governing_track": "KickOut.wav" if group_limited else None,
        "group_governing_constraint": "Peak" if group_limited else None,
    }
    track.processor_results[proc.id] = ProcessorResult(
        proc.id, gain_db, cls_text, f"{governing} → target", data, error=error,
    )
    track.detector_results["clipping"] = DetectorResult(
        "clipping", Severity.PROBLEM, "2 clipped ranges detected",
        {"runs": 2}, hint="request reprint / check limiting",
    )
    return track, proc


def test_single_line_metadata_and_default_collapsed_peak_capped_rms_card(qapp: QApplication) -> None:
    track, proc = _make_track("11_ElecGtr1.wav")
    sess = SessionContext([track], {}, processors=[proc])
    data = prepare_track_report(track, sess)

    collapsed_html = render_prepared_track_report(data, normalization_expanded=False)
    assert "44,100 Hz / 24-bit / 2ch" in collapsed_html
    assert "02:42.8" in collapsed_html
    assert "7,179,335 samples" not in collapsed_html
    assert "Peak-Capped RMS" in collapsed_html
    assert "Auto (Peak)" in collapsed_html
    assert DISCLOSURE_RIGHT_URI in collapsed_html
    assert "background-color:#242424; border:1px solid #3a3a3a;" in collapsed_html
    assert "Details</a>" in collapsed_html
    assert "Measure" not in collapsed_html
    assert "report-details:" not in collapsed_html
    # Compact uses a distinct 2-row wrapping header, separate from Wide's 1-row header
    assert data["header_collapsed_compact"] != data["header_collapsed"]
    assert 'colspan="2"' in data["header_collapsed_compact"]
    assert 'colspan="2"' not in data["header_collapsed"]

    expanded_html = render_prepared_track_report(data, normalization_expanded=True)
    assert DISCLOSURE_DOWN_URI in expanded_html
    assert "Hide</a>" in expanded_html
    assert "Measure" in expanded_html
    assert "Governs" in expanded_html
    assert "7,179,335 samples" in expanded_html
    assert 'href="peak:4083219"' in expanded_html
    assert 'href="gain_staging:preserve_mix"' in expanded_html

    # Duration formatting handles >= 1 hour and non-finite inputs safely
    assert _format_track_duration(3661.25) == "1:01:01.2"
    assert _format_track_duration(float("nan")) == "00:00.0"
    assert _format_track_duration(float("inf")) == "00:00.0"

    # True-peak unverified notice stays inside expanded details, keeping healthy collapsed cards 1-line
    unver_tr, unver_p = _make_track("Unverified.wav")
    unver_tr.processor_results[unver_p.id].data["true_peak_unverified"] = True
    unver_data = prepare_track_report(unver_tr, SessionContext([unver_tr], {}, processors=[unver_p]))
    assert "True peak check pending" not in render_prepared_track_report(unver_data, normalization_expanded=False)
    assert "True peak check pending" in render_prepared_track_report(unver_data, normalization_expanded=True)


def test_sticky_session_disclosure_persists_across_tracks_and_resets_on_new_session(qapp: QApplication) -> None:
    t1, proc = _make_track("11_ElecGtr1.wav")
    t2, _ = _make_track("12_ElecGtr2.wav", governing="RMS", gain_db=+2.5, post_peak_db=-8.2, post_rms_db=-18.0)
    sess1 = SessionContext([t1, t2], {}, processors=[proc])
    sess2 = SessionContext([t1], {}, processors=[proc])
    browser = ReportBrowser({})
    try:
        browser.present_track(t1, sess1)
        assert browser.is_normalization_expanded() is False
        assert "Measure" not in browser.toPlainText()

        # Expand on Track 1 -> stays expanded on Track 2
        browser.activate_report_link(QUrl("report-normalization:toggle"))
        assert browser.is_normalization_expanded() is True
        assert "Measure" in browser.toPlainText()

        browser.present_track(t2, sess1)
        assert browser.is_normalization_expanded() is True
        assert "Auto (RMS)" in browser.toPlainText()
        assert "Measure" in browser.toPlainText()

        # Collapse on Track 2 -> stays collapsed back on Track 1
        browser.activate_report_link(QUrl("report-normalization:toggle"))
        assert browser.is_normalization_expanded() is False
        browser.present_track(t1, sess1)
        assert browser.is_normalization_expanded() is False

        # Re-open, then switch to a new session -> resets to collapsed default
        browser.activate_report_link(QUrl("report-normalization:toggle"))
        assert browser.is_normalization_expanded() is True
        browser.present_track(t1, sess2)
        assert browser.is_normalization_expanded() is False

        # Re-open, then clear() -> resets sticky state cleanly
        browser.activate_report_link(QUrl("report-normalization:toggle"))
        assert browser.is_normalization_expanded() is True
        browser.clear()
        browser.present_track(t1, sess2)
        assert browser.is_normalization_expanded() is False
    finally:
        dispose_window(browser)


def test_headroom_warnings_auto_expand_without_mutating_sticky_state_and_keep_callout_when_collapsed(
    qapp: QApplication,
) -> None:
    healthy, proc = _make_track("11_ElecGtr1.wav")
    red_warn, _ = _make_track(
        "04_LeadVox_Dry.wav", sr=48000, channels=1, duration_sec=194.2, total_samples=9321600,
        mode="RMS", governing="RMS", gain_db=+4.8, post_peak_db=+1.4, post_rms_db=-18.0,
        post_true_peak_db=+1.8, peak_warning_level="red",
    )
    amber_warn, _ = _make_track(
        "05_SynthLead.wav", mode="RMS", governing="RMS", gain_db=+2.1,
        post_peak_db=-0.4, post_rms_db=-18.0, post_true_peak_db=-0.2, peak_warning_level="amber",
    )
    sess = SessionContext([healthy, red_warn, amber_warn], {}, processors=[proc])
    browser = ReportBrowser({})
    try:
        browser.present_track(healthy, sess)
        assert browser.is_normalization_expanded() is False

        # Red warning track auto-expands with red stripe and warning callout
        browser.present_track(red_warn, sess)
        assert browser.is_normalization_expanded() is True
        html_red = browser.toHtml()
        assert "#ff4444" in html_red
        assert "over 0 dBFS into first insert" in browser.toPlainText()
        assert "Measure" in browser.toPlainText()

        # Switching back to healthy track keeps sticky state collapsed
        browser.present_track(healthy, sess)
        assert browser.is_normalization_expanded() is False

        # Manually collapsing a red-warning track hides table but keeps inline warning callout + red stripe
        browser.present_track(red_warn, sess)
        assert browser.is_normalization_expanded() is True
        browser.activate_report_link(QUrl("report-normalization:toggle"))
        assert browser.is_normalization_expanded() is False
        assert "Measure" not in browser.toPlainText()
        assert "over 0 dBFS into first insert" in browser.toPlainText()
        assert "#ff4444" in browser.toHtml()

        # Amber track still auto-expands independently
        browser.present_track(amber_warn, sess)
        assert browser.is_normalization_expanded() is True
        assert "#ffaa00" in browser.toHtml()
        assert "headroom notice" in browser.toPlainText()

        # Sticky expanded on healthy track -> switching to warned track -> SINGLE Hide click collapses
        browser.present_track(healthy, sess)
        browser.activate_report_link(QUrl("report-normalization:toggle"))
        assert browser.is_normalization_expanded() is True
        browser.present_track(amber_warn, sess)
        assert browser.is_normalization_expanded() is True
        browser.activate_report_link(QUrl("report-normalization:toggle-action"))
        assert browser.is_normalization_expanded() is False
        assert "Measure" not in browser.toPlainText()
        assert "headroom notice" in browser.toPlainText()

        # If a warning clears on re-analysis and later returns, the prior manual collapse does not linger
        amber_warn.processor_results[proc.id].data["peak_warning_level"] = "none"
        browser.present_track(amber_warn, sess)
        assert browser.is_normalization_expanded() is False
        amber_warn.processor_results[proc.id].data["peak_warning_level"] = "amber"
        browser.present_track(amber_warn, sess)
        assert browser.is_normalization_expanded() is True
    finally:
        dispose_window(browser)


def test_inactive_states_and_gain_staging_off_wcag_and_group_summary(qapp: QApplication) -> None:
    # Gain Staging: Off remains collapsible so Peak jump & Switch links remain reachable
    off_track, proc = _make_track("01_Off.wav", gain_db=0.0, gain_staging_off=True)
    off_data = prepare_track_report(off_track, SessionContext([off_track], {}, processors=[proc]))
    assert off_data["normalization_collapsible"] is True
    off_collapsed = render_prepared_track_report(off_data, normalization_expanded=False)
    assert "Gain Staging: Off" in off_collapsed
    assert "#888888" not in off_collapsed  # WCAG AA on #242424 forbids #888888
    assert 'href="report-normalization:toggle"' in off_collapsed
    off_expanded = render_prepared_track_report(off_data, normalization_expanded=True)
    assert 'href="peak:4083219"' in off_expanded
    assert 'href="gain_staging:preserve_mix"' in off_expanded

    # Pure single-line inactive states omit dead disclosure chevrons/links while preserving heading & samples
    for cls_name, err, expected_heading in (
        ("Skip", None, "Peak-Capped RMS"),
        ("Silent", None, "Peak-Capped RMS"),
        ("Noise Floor", None, "Peak-Capped RMS"),
        ("Error", "Decode failed", "Peak-Capped RMS"),
        ("Unknown", "I/O timeout", "Peak-Capped RMS"),
    ):
        t_in, p_in = _make_track(f"{cls_name}.wav", classification=cls_name, gain_db=0.0, error=err)
        d_in = prepare_track_report(t_in, SessionContext([t_in], {}, processors=[p_in]))
        assert d_in["normalization_collapsible"] is False
        html_in = render_prepared_track_report(d_in)
        assert expected_heading in html_in
        assert "7,179,335 samples" in html_in
        assert 'href="report-normalization:toggle"' not in html_in
        assert "#888888" not in html_in
        if err is not None:
            assert d_in["normalization_has_warning"] is True
            assert "#ff4444" in html_in
            assert err in html_in

    # Linked-group collapsed card shows Auto (Grp) + compact Group delta (and tolerates None gain_db_individual)
    grp_track, p_grp = _make_track(
        "Drums_OH.wav", governing="RMS", gain_db=+4.1, gain_db_individual=+5.3,
        post_peak_db=-8.4, post_rms_db=-19.2, group="Drums", group_limited=True,
    )
    grp_data = prepare_track_report(grp_track, SessionContext([grp_track], {}, processors=[p_grp]))
    grp_html = render_prepared_track_report(grp_data, normalization_expanded=False)
    assert "Auto (Grp)" in grp_html
    assert "Group: <b>Drums</b>" in grp_html
    assert "&Delta; &minus;1.2 dB" in grp_html

    grp_track.processor_results[p_grp.id].data["gain_db_individual"] = None
    grp_track.processor_results[p_grp.id].data["original_gain_db"] = None
    grp_none_html = render_prepared_track_report(
        prepare_track_report(grp_track, SessionContext([grp_track], {}, processors=[p_grp])),
        normalization_expanded=False,
    )
    assert "Group: <b>Drums</b>" in grp_none_html


def test_keyboard_space_and_enter_toggle_normalization_card_with_focus_preservation(qapp: QApplication) -> None:
    track, proc = _make_track("11_ElecGtr1.wav")
    sess = SessionContext([track], {}, processors=[proc])
    browser = ReportBrowser({})
    try:
        browser.resize(900, 600)
        browser.show()
        browser.present_track(track, sess)
        assert browser.is_normalization_expanded() is False

        # Space ShortcutOverride only claims Space when focused on a normalization toggle link
        browser.setFocus(Qt.FocusReason.TabFocusReason)
        browser.setTextCursor(browser.cursorForPosition(QPointF(1, 1).toPoint()))
        unfocused_space = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        browser.event(unfocused_space)
        assert not unfocused_space.isAccepted()

        browser.focus_report_link("report-normalization", "toggle", select=True)
        qapp.processEvents()
        focused_space = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        assert browser.event(focused_space) is True
        assert focused_space.isAccepted()

        enter_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
        browser.keyPressEvent(enter_ev)
        assert browser.is_normalization_expanded() is True
        assert browser._focused_toggle_href() == "report-normalization:toggle"

        # Activating via the right-aligned Details/Hide link preserves focus right on toggle-action
        browser.focus_report_link("report-normalization", "toggle-action", select=True)
        qapp.processEvents()
        space_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        browser.keyPressEvent(space_ev)
        assert browser.is_normalization_expanded() is False
        assert browser._focused_toggle_href() == "report-normalization:toggle-action"
    finally:
        dispose_window(browser)


def test_pointer_toggle_scroll_anchoring_and_narrow_help_dock_fit(qapp: QApplication) -> None:
    track, proc = _make_track("11_ElecGtr1.wav")

    class _StubDet:
        id = "clipping"
        name = "Digital Clipping"
        html_help = "<h3>Clipping</h3><p>Clipped samples exceeded 0 dBFS.</p>"

        @staticmethod
        def effective_severity(r):
            return r.severity

        @staticmethod
        def render_html(r, _track):
            return f"<tr><td>{r.summary}</td></tr>"

        @staticmethod
        def format_summary(r):
            return r.summary

    sess = SessionContext([track], {}, detectors=[_StubDet()], processors=[proc])
    pane = FileReportPane(ReportBrowser({"clipping": _StubDet.html_help}))
    try:
        # 1) Narrow 400 px pane with Help dock open stays free of horizontal scrolling collapsed & expanded
        pane.resize(400, 460)
        pane.show()
        pane.report.present_track(track, sess)
        pane.report.activate_report_link(QUrl("report-help:clipping"))
        for _ in range(3):
            qapp.processEvents()
        assert pane.help_browser.isVisible()
        assert pane.report.horizontalScrollBar().maximum() == 0
        pane.report.activate_report_link(QUrl("report-normalization:toggle"))
        for _ in range(3):
            qapp.processEvents()
        assert pane.report.horizontalScrollBar().maximum() == 0

        # 2) Pointer click & double-click toggle cleanly with zero stale selection
        pane.close_help()
        pane.resize(900, 220)
        for _ in range(3):
            qapp.processEvents()
        ac = pane.report._anchor_cursor(href="report-normalization:toggle-action")
        assert ac is not None
        pt = QPointF(pane.report.cursorRect(ac).center())
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress, pt, pt, Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        rel = QMouseEvent(
            QEvent.Type.MouseButtonRelease, pt, pt, Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
        pane.report.mousePressEvent(press)
        pane.report.mouseReleaseEvent(rel)
        assert pane.report.is_normalization_expanded() is False
        assert not pane.report.textCursor().hasSelection()

        dbl = QMouseEvent(
            QEvent.Type.MouseButtonDblClick, pt, pt, Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        pane.report.mouseDoubleClickEvent(dbl)
        pane.report.mouseReleaseEvent(rel)
        assert pane.report.is_normalization_expanded() is True
        assert not pane.report.textCursor().hasSelection()

        # 3) Toggling while scrolled pins the normalization header in place instead of jumping off-screen
        pane.report.activate_report_link(QUrl("report-normalization:toggle"))
        pane.report.verticalScrollBar().setValue(18)
        qapp.processEvents()
        before_c = pane.report._anchor_cursor(name="report-processors")
        assert before_c is not None
        before_top = pane.report.cursorRect(before_c).top()
        pane.report.activate_report_link(QUrl("report-normalization:toggle"))
        qapp.processEvents()
        after_c = pane.report._anchor_cursor(name="report-processors")
        assert after_c is not None
        after_top = pane.report.cursorRect(after_c).top()
        assert abs(after_top - before_top) <= 4

        # 4) restore_reading_anchor from scroll == 0 brings an anchored finding back if pushed off-screen
        pane.report.verticalScrollBar().setValue(0)
        pane.report.activate_report_link(QUrl("report-normalization:toggle"))
        qapp.processEvents()
        zero_anchor = pane.report.capture_reading_anchor()
        assert zero_anchor is not None and zero_anchor.scroll == 0 and zero_anchor.detector_id == "clipping"
        pane.report.activate_report_link(QUrl("report-normalization:toggle"))
        qapp.processEvents()
        pane.report.restore_reading_anchor(zero_anchor)
        qapp.processEvents()
        clip_cursor = pane.report._reading_cursor("clipping")
        assert clip_cursor is not None
        assert 0 <= pane.report.cursorRect(clip_cursor).top() < pane.report.viewport().height()
    finally:
        dispose_window(pane)
