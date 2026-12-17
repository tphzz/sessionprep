"""Focused tests for the Phase 2 flat Detector Finding Cards."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QApplication

from sessionpreplib.detectors import default_detectors
from sessionpreplib.models import (
    CorrectedAnalysis,
    DetectorResult,
    IssueLocation,
    SessionContext,
    Severity,
    TrackContext,
)
from sessionpreplib.triage import TRIAGE_DAW_WORK, set_detection_triage
from sessionprepgui.detail import report
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.help_panel import FileReportPane
from sessionprepgui.detail.report_cards import build_card_metrics_line, build_card_scope_pill, format_timecode


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_rich_track() -> tuple[TrackContext, SessionContext]:
    track = TrackContext(
        filename="Carousel Key Bass.wav",
        filepath="Carousel Key Bass.wav",
        audio_data=None,
        samplerate=48000,
        channels=2,
        total_samples=48000 * 140,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=140.0,
    )
    detectors = default_detectors()
    for det in detectors:
        det.configure({})
    track.detector_results["clipping"] = DetectorResult(
        "clipping",
        Severity.PROBLEM,
        "6 clipped ranges",
        {"is_clipped": True, "runs": 6, "peak_dbfs": 0.0, "ranges": [(1421312, 1462271, 0)]},
        hint="Request a clean reprint or check limiting.",
        issues=[IssueLocation(1421312, 1462271, 0, Severity.PROBLEM, "clipping", "Clipped")],
    )
    track.detector_results["stereo_compat"] = DetectorResult(
        "stereo_compat",
        Severity.ATTENTION,
        "20 phase regions",
        {
            "lr_corr": 0.02,
            "min_window_corr": -1.0,
            "mono_loss_db": 2.9,
            "max_window_mono_loss_db": 26.1,
            "has_low_end": True,
            "spectral_freq_range_hz": (28.0, 7100.0),
        },
        hint="Mono/crossover low end below ~150 Hz.",
        issues=[
            IssueLocation(1421312, 1462271, None, Severity.ATTENTION, "phase", "Phase cancel", 28.0, 125.0),
            IssueLocation(1500000, 1550000, None, Severity.ATTENTION, "phase", "Phase cancel", 40.0, 200.0),
        ],
    )
    track.detector_results["dc_offset"] = DetectorResult(
        "dc_offset",
        Severity.ATTENTION,
        "DC offset -32.4 dBFS",
        {"dc_warn": True, "dc_db": -32.4, "signed_dc": [0.024, 0.0]},
        hint="Consider DC removal.",
        issues=[IssueLocation(0, track.total_samples - 1, 0, Severity.ATTENTION, "dc", "DC offset")],
    )
    track.detector_results["subsonic"] = DetectorResult(
        "subsonic",
        Severity.INFO,
        "Subsonic energy -14.8 dB",
        {"subsonic_warn": True, "subsonic_ratio_db": -14.8},
        hint="Consider HPF ~30 Hz.",
        issues=[IssueLocation(48000, 96000, 0, Severity.INFO, "subsonic", "Subsonic")],
    )
    session = SessionContext([track], {"dc_offset_warn_db": -40.0, "subsonic_hz": 30, "subsonic_warn_ratio_db": -20.0}, detectors=detectors)
    set_detection_triage(
        session.detection_triage,
        track.filename,
        "subsonic",
        status=TRIAGE_DAW_WORK,
        comment="High-pass at 35 Hz in DAW",
    )
    return track, session


def test_flat_cards_have_zero_disclosure_and_zero_raw_sample_dumps(monkeypatch) -> None:
    monkeypatch.setattr(report, "chunk_sizes", lambda _p: [])
    track, session = _make_rich_track()
    data = report.prepare_track_report(track, session, show_clean=False)
    for compact, narrow in ((False, False), (True, False), (False, True)):
        html = report.render_prepared_track_report(data, compact=compact, narrow=narrow)
        assert "report-details:" not in html
        assert "Samples 1421312" not in html
        assert "1421312" not in html
        assert "6 ranges" in html
        assert "2 regions · 28 Hz–7.1 kHz" in html
        assert "Whole track" in html
        assert "High-pass at 35 Hz in DAW" in html


def test_wide_cards_align_title_and_action_rails_vertically(qapp, monkeypatch) -> None:
    monkeypatch.setattr(report, "chunk_sizes", lambda _p: [])
    track, session = _make_rich_track()
    browser = ReportBrowser({})
    try:
        # Wide enough for full 4-rail layout under both native and offscreen bitmap fonts.
        browser.resize(1360, 700)
        browser.show()
        browser.present_track(track, session, show_clean=False)
        qapp.processEvents()
        assert browser._layout == "wide"
        assert browser.horizontalScrollBar().maximum() == 0

        doc = browser.document()
        def _start_x(cursor):
            c = cursor
            c.setPosition(c.selectionStart())
            return browser.cursorRect(c).left()

        title_xs = [
            _start_x(doc.find(title))
            for title in ("Digital Clipping", "Stereo Compatibility", "DC Offset", "Subsonic Content")
        ]
        assert max(title_xs) - min(title_xs) <= 1, f"Titles misaligned across badge widths: {title_xs}"

        vis_xs = [
            _start_x(browser._anchor_cursor(href=f"report-visualize:{det_id}", select=True))
            for det_id in ("clipping", "stereo_compat", "dc_offset", "subsonic")
        ]
        assert max(vis_xs) - min(vis_xs) <= 1, f"Visualize links misaligned across repair availability: {vis_xs}"

        help_xs = [
            _start_x(browser._anchor_cursor(href=f"report-help:{det_id}", select=True))
            for det_id in ("clipping", "stereo_compat", "dc_offset", "subsonic")
        ]
        assert max(help_xs) - min(help_xs) <= 1, f"Help links misaligned: {help_xs}"

        from sessionprepgui.detail.report_triage import encode_triage_set_target

        triage_xs = [
            _start_x(
                browser._anchor_cursor(
                    href=f"report-triage-set:{encode_triage_set_target(track.filename, det_id, 'accepted')}",
                    select=True,
                )
            )
            for det_id in ("clipping", "stereo_compat", "dc_offset", "subsonic")
        ]
        assert max(triage_xs) - min(triage_xs) <= 1, f"Triage strips misaligned across cards: {triage_xs}"
    finally:
        browser.close()


def test_narrow_pane_with_help_dock_never_overflows_horizontally(qapp, monkeypatch) -> None:
    monkeypatch.setattr(report, "chunk_sizes", lambda _p: [])
    track, session = _make_rich_track()
    pane = FileReportPane(ReportBrowser({}))
    try:
        pane.setMinimumSize(1, 1)
        pane.resize(400, 620)
        pane.show()
        pane.report.present_track(track, session, show_clean=False)
        pane.report.activate_report_link(QUrl("report-help:stereo_compat"))
        qapp.processEvents()
        assert pane.report._layout == "narrow"
        assert pane.report.horizontalScrollBar().maximum() == 0
        assert pane.active_detector_id == "stereo_compat"
        html = pane.report.toHtml()
        assert "#282e37" in html.lower()
    finally:
        pane.close()


def test_scope_pills_and_metrics_cover_all_eleven_detectors() -> None:
    track, _session = _make_rich_track()
    assert format_timecode(48000 * 65 + 24000, 48000) == "01:05.5"

    single_clip = DetectorResult(
        "clipping",
        Severity.PROBLEM,
        "1 clipped range",
        {"is_clipped": True, "runs": 1, "peak_dbfs": -0.0},
        issues=[IssueLocation(48000 * 12, 48000 * 12 + 4800, 1, Severity.PROBLEM, "clipping", "Clip")],
    )
    assert build_card_scope_pill("clipping", single_clip, track) == "00:12.0–00:12.1 · Ch 2"
    assert "1 clipped range detected" in build_card_metrics_line("clipping", single_clip, track, {}, "fallback")

    dual_mono = DetectorResult("dual_mono", Severity.INFO, "Identical channels", {"dual_mono": True})
    assert build_card_scope_pill("dual_mono", dual_mono, track) == "Whole track · L=R"

    silence = DetectorResult("silence", Severity.ATTENTION, "Track is silent", {"is_silent": True})
    assert build_card_scope_pill("silence", silence, track) == "Whole track"

    one_sided = DetectorResult("one_sided_silence", Severity.ATTENTION, "Right silent", {"l_rms_db": -18.0, "r_rms_db": -96.0})
    metrics = build_card_metrics_line("one_sided_silence", one_sided, track, {}, "fallback")
    assert "Left RMS" in metrics and "Right RMS" in metrics

    ultra = DetectorResult("ultrasonic", Severity.INFO, "Ultrasonic", {"band_dbfs": -38.4, "ratio_db": -16.2})
    assert "Energy > 24.1 kHz" in build_card_metrics_line("ultrasonic", ultra, track, {}, "fallback")

    fmt = DetectorResult("format_consistency", Severity.INFO, "44.1k vs 48k", {})
    assert build_card_scope_pill("format_consistency", fmt, track) == "Session-wide"

    length = DetectorResult("length_consistency", Severity.INFO, "Length mismatch", {})
    assert build_card_scope_pill("length_consistency", length, track) == "Session-wide"


def test_paired_verification_special_states_render_clean_card_badges(monkeypatch) -> None:
    monkeypatch.setattr(report, "chunk_sizes", lambda _p: [])
    track, session = _make_rich_track()
    track._cache["repair_verification_pending"] = True
    data_pending = report.prepare_track_report(track, session, show_clean=False)
    html_pending = report.render_prepared_track_report(data_pending)
    assert "Checking…" in html_pending

    track._cache["repair_verification_pending"] = False
    from dataclasses import replace

    track.repair_recipe = replace(track.repair_recipe, dc_remove=True)
    track.corrected_analysis = CorrectedAnalysis(
        "verified",
        {
            "dc_offset": DetectorResult("dc_offset", Severity.CLEAN, "Cleared", {"dc_warn": False, "dc_db": -82.0}),
            "subsonic": DetectorResult("subsonic", Severity.INFO, "", {}, error="Decode timeout"),
        },
    )
    data_done = report.prepare_track_report(track, session, show_clean=False)
    html_done = report.render_prepared_track_report(data_done)
    assert "✓ Correction applied" in html_done
    assert "Whole track → Cleared" in html_done
    assert "Unable to verify" in html_done
    assert "report-retry:subsonic" in html_done


def test_tail_exceedance_uses_flat_card_without_legacy_table_or_duplicate_summary(monkeypatch) -> None:
    monkeypatch.setattr(report, "chunk_sizes", lambda _p: [])
    track, session = _make_rich_track()
    track.detector_results["tail_exceedance"] = DetectorResult(
        "tail_exceedance",
        Severity.ATTENTION,
        "3 tail region(s) exceed anchor by >3 dB",
        {"exceedance_count": 3, "max_exceedance_db": 4.2},
        hint="Check for section-based riding.",
        issues=[IssueLocation(48000 * 100, 48000 * 105, None, Severity.ATTENTION, "tail_exceedance", "Tail")],
    )
    data = report.prepare_track_report(track, session, show_clean=False)
    tail_row = next(r for r in data["rows"] if r["id"] == "tail_exceedance")
    assert tail_row.get("custom_fragment", "") == ""
    html = report.render_prepared_track_report(data)
    assert "detector:tail_exceedance" not in html
    assert html.count("3 tail region(s) exceed anchor by &gt;3 dB") == 1


def test_paired_cards_never_wrap_titles_vertically_or_overflow_horizontally(qapp, monkeypatch) -> None:
    from dataclasses import replace

    monkeypatch.setattr(report, "chunk_sizes", lambda _p: [])
    track, session = _make_rich_track()
    track.repair_recipe = replace(track.repair_recipe, dc_remove=True, low_cut_hz=30.0)
    track.corrected_analysis = CorrectedAnalysis(
        "verified",
        {
            "dc_offset": DetectorResult("dc_offset", Severity.CLEAN, "Cleared", {"dc_warn": False, "dc_db": -82.0}),
            "subsonic": DetectorResult("subsonic", Severity.CLEAN, "Cleared", {"subsonic_warn": False, "subsonic_ratio_db": -31.2}),
            "clipping": track.detector_results["clipping"],
            "stereo_compat": track.detector_results["stereo_compat"],
        },
    )
    browser = ReportBrowser({})
    try:
        browser.show()
        for width in (1280, 1160, 900, 650, 480):
            browser.resize(width, 700)
            browser.present_track(track, session, show_clean=False, corrected=True)
            qapp.processEvents()
            assert browser.horizontalScrollBar().maximum() == 0, f"Horizontal overflow at {width} px ({browser._layout})"
            doc = browser.document()
            for title in ("Digital Clipping", "Stereo Compatibility", "DC Offset", "Subsonic Content"):
                cur = doc.find(title)
                assert not cur.isNull(), f"Missing {title}"
                start_y = browser.cursorRect(cur).top()
                cur_end = doc.find(title)
                cur_end.setPosition(cur_end.selectionStart())
                cur_end.setPosition(cur.selectionEnd())
                end_y = browser.cursorRect(cur_end).top()
                assert abs(end_y - start_y) <= 2, f"Title {title!r} wrapped vertically at {width} px ({browser._layout})"
    finally:
        browser.close()
