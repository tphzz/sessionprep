"""Measure the content gutters and report insets in the running Qt widgets."""
from urllib.parse import quote

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QSignalBlocker, QUrl
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QSplitter, QTableWidgetItem, QToolBar

from qt_helpers import dispose_window
from sessionprepgui import mainwindow, settings
from sessionprepgui.detail import report
from sessionprepgui.detail.browser import ReportBrowser
from sessionprepgui.detail.help_panel import FileReportPane
from sessionprepgui.theme import CONTENT_INSET, REPORT_INSET
from sessionprepgui.tracks.table_layout import calculate_track_table_layout
from sessionprepgui.tracks.table_widgets import (
    DETAIL_TAB_INSET, _TAB_FILE, _TAB_GROUPS, _TAB_SESSION, _TAB_SUMMARY)
from sessionpreplib.detectors.clipping import ClippingDetector
from sessionpreplib.models import DetectorResult, ProcessorResult, SessionContext, Severity, TrackContext
from sessionpreplib.processors import default_processors
from sessionpreplib.rendering import build_diagnostic_summary

GAP = 8  # report-to-Help-dock gap


def test_content_insets_in_logical_pixels():
    assert DETAIL_TAB_INSET == CONTENT_INSET == 6
    assert REPORT_INSET == 12


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    return app


def _settle(qapp, widget):
    if widget.layout() is not None:
        widget.layout().activate()
    qapp.processEvents()
    qapp.processEvents()


def _track(filename):
    current = TrackContext(filename, "missing-" + filename, None, 48000, 1,
                           96000, "24-bit", "PCM_24", 2.0)
    current.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", 0.0, "Transient", "peak",
        {"detected_peak_db": -6.0, "detected_rms_db": -18.0,
         "rms_anchor_label": "p95", "target_peak": -6.0, "target_rms": -16.0,
         "gain_for_peak": 0.0, "gain_for_rms": 0.0, "fader_offset": 0.0})
    current.detector_results["clipping"] = DetectorResult(
        "clipping", Severity.PROBLEM, "clipping detected (1 clipped range)",
        {"is_clipped": True, "runs": 1, "ranges": [(1000, 1004, 0)]},
        hint="request reprint / check limiting")
    return current


@pytest.fixture
def window(qapp, monkeypatch):
    from sessionprepgui.daw import SessionAssemblyController
    monkeypatch.setattr(mainwindow, "load_config", settings.build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *args: None)
    monkeypatch.setattr(SessionAssemblyController, "configure_daw_processors",
                        lambda self: setattr(self._state, "daw_processors", []))
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    owner = mainwindow.SessionPrepWindow()
    # No audio, devices or DAW services are involved in this layout test.
    monkeypatch.setattr(owner.detail_controller, "load_waveform", lambda track: None)
    tracks = [_track("A file.wav"), _track("B file.wav")]
    detector = ClippingDetector()
    detector.configure({})
    processors = default_processors()
    for processor in processors:
        processor.configure({})
    session = SessionContext(tracks, {}, detectors=[detector], processors=processors)
    owner.state.session = session
    owner.state.summary = build_diagnostic_summary(session)
    with QSignalBlocker(owner.phase2_page.track_table):
        owner.phase2_page.track_table.setRowCount(len(tracks))
        for row, current in enumerate(tracks):
            owner.phase2_page.track_table.setItem(row, 0, QTableWidgetItem(current.filename))
        owner.track_table_controller.populate_table(session)
    owner.detail_controller.render_summary()
    for index in range(owner.phase2_page.detail_tabs.count()):
        owner.phase2_page.detail_tabs.setTabEnabled(index, True)
    owner._phase_tabs.setTabEnabled(1, True)
    owner._phase_tabs.setCurrentIndex(1)
    owner.resize(1600, 900)
    owner.show()
    qapp.processEvents()
    yield owner, tracks
    dispose_window(owner)


def _show_tab(qapp, owner, index):
    owner.phase2_page.detail_tabs.setCurrentIndex(index)
    _settle(qapp, owner)
    return owner.phase2_page.detail_tabs.currentWidget()


def _root_margins(browser):
    fmt = browser.document().rootFrame().frameFormat()
    return (fmt.leftMargin(), fmt.topMargin(), fmt.rightMargin(), fmt.bottomMargin())


def _first_text_origin(browser, page):
    """Top-left of the first laid-out text block, in tab-page coordinates."""
    document = browser.document()
    rect = document.documentLayout().blockBoundingRect(document.begin())
    origin = browser.viewport().mapTo(page, QPoint(0, 0))
    scroll = browser.verticalScrollBar().value()
    return origin.x() + round(rect.left()), origin.y() + round(rect.top()) - scroll


def test_summary_and_file_reports_inset_text_on_every_side(qapp, window):
    owner, tracks = window
    summary_page = _show_tab(qapp, owner, _TAB_SUMMARY)
    assert _root_margins(owner.phase2_page.summary_view) == (REPORT_INSET,) * 4
    summary_origin = _first_text_origin(owner.phase2_page.summary_view, summary_page)

    owner.phase2_page.detail_tabs.setTabEnabled(_TAB_FILE, True)
    owner.phase2_page.file_report.present_track(tracks[0], owner.state.session)
    file_page = _show_tab(qapp, owner, _TAB_FILE)
    assert _root_margins(owner.phase2_page.file_report) == (REPORT_INSET,) * 4
    file_origin = _first_text_origin(owner.phase2_page.file_report, file_page)

    # The report widgets are flush with the tab page (Summary sits directly
    # beneath the sticky triage header when trackable findings exist).
    header = owner.phase2_page.summary_triage_header
    header_offset = header.height() if not header.isHidden() else 0
    assert owner.phase2_page.summary_tab is summary_page
    assert owner.phase2_page.summary_view.mapTo(summary_page, QPoint(0, 0)) == QPoint(0, header_offset)
    assert owner.phase2_page.file_report.mapTo(file_page, QPoint(0, 0)) == QPoint(0, 0)
    frame = owner.phase2_page.summary_view.frameWidth()
    assert owner.phase2_page.summary_view.viewport().mapTo(summary_page, QPoint(0, 0)) == QPoint(
        frame, header_offset + frame
    )
    assert owner.phase2_page.file_report.viewport().mapTo(file_page, QPoint(0, 0)) == QPoint(frame, frame)
    assert summary_origin == (frame + REPORT_INSET, header_offset + frame + REPORT_INSET)
    assert file_origin == (frame + REPORT_INSET,) * 2


def test_report_message_path_keeps_the_same_inset(qapp, window):
    owner, _tracks = window
    owner.phase2_page.summary_triage_header.setVisible(False)
    owner.phase2_page.summary_view.setHtml(owner._wrap_html(
        '<div style="font-weight:bold;">Analysis Error</div><div>Message</div>'))
    page = _show_tab(qapp, owner, _TAB_SUMMARY)
    frame = owner.phase2_page.summary_view.frameWidth()
    assert _root_margins(owner.phase2_page.summary_view) == (REPORT_INSET,) * 4
    assert _first_text_origin(owner.phase2_page.summary_view, page) == (frame + REPORT_INSET,) * 2


def test_report_header_minimum_width_follows_the_shared_inset(qapp, window, monkeypatch):
    import sessionprepgui.detail.browser as browser_module

    owner, tracks = window
    browser = owner.phase2_page.file_report
    browser.present_track(tracks[0], owner.state.session)
    minimum = browser.minimum_header_width()
    browser._minimum_header_cache = None
    monkeypatch.setattr(browser_module, "REPORT_INSET", REPORT_INSET + 10)
    # Help-width give-back measures the header with the same left/right inset.
    assert browser.minimum_header_width() == minimum + 20


@pytest.mark.parametrize("tab", [_TAB_GROUPS, _TAB_SESSION])
def test_groups_and_config_pages_inset_every_edge(qapp, window, tab):
    owner, _tracks = window
    page = _show_tab(qapp, owner, tab)
    description = next(w for w in page.findChildren(QLabel)
                       if w.text().startswith("Session-local") and w.parentWidget() is page)
    assert description.mapTo(page, QPoint(0, 0)) == QPoint(CONTENT_INSET, CONTENT_INSET)
    revert = next(b for b in page.findChildren(QPushButton)
                  if b.text() == "Revert to Preset")
    right = revert.mapTo(page, QPoint(revert.width(), 0)).x()
    assert right == page.width() - CONTENT_INSET
    if tab == _TAB_SESSION:
        bottom_control = owner.config_controller.session_stack
    else:
        bottom_control = next(b for b in page.findChildren(QPushButton)
                              if b.text() == "Add")
        table = owner.groups_controller.page.table
        assert table.mapTo(page, QPoint()).x() == CONTENT_INSET
        assert table.width() == page.width() - 2 * CONTENT_INSET
    bottom = bottom_control.mapTo(page, QPoint(0, bottom_control.height())).y()
    assert bottom == page.height() - CONTENT_INSET


def test_waveform_preview_stays_full_width_across_phase2_tabs(qapp, window):
    owner, tracks = window
    owner.phase2_page.file_report.present_track(tracks[0], owner.state.session)
    panel = owner.phase2_page.wf_panel
    for tab in (_TAB_SUMMARY, _TAB_FILE, _TAB_GROUPS, _TAB_SESSION):
        _show_tab(qapp, owner, tab)
        assert panel.isVisibleTo(owner.phase2_page)
        assert panel.mapTo(owner.phase2_page, QPoint(0, 0)).x() == 0
        assert panel.width() == owner.phase2_page.width()


# ── Help dock ────────────────────────────────────────────────────────────


class _Detector:
    id = "d00"
    name = "Detector d00"

    def effective_severity(self, result):
        return result.severity

    def render_html(self, result, current):
        return "<tr><td>Rich result</td></tr>"

    def html_help(self):
        return "<h3>Description</h3><p>Help body.</p>"


@pytest.fixture
def pane(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    view = FileReportPane(ReportBrowser({}))
    view.resize(1069, 620)
    view.show()
    _settle(qapp, view)
    current = TrackContext("Lead Vocal.wav", "missing.wav", None, 48000, 1, 96000,
                           "24-bit", "PCM_24", 2.0)
    detector = _Detector()
    current.detector_results[detector.id] = DetectorResult(
        detector.id, Severity.PROBLEM, "Review the source recording", {},
        hint="Review the original audio.")
    view.report.present_track(current, SessionContext([current], {}, detectors=[detector]))
    _settle(qapp, view)
    yield view
    view.close()


def _open_help(qapp, pane):
    pane.report.activate_report_link(QUrl("report-help:" + quote("d00", safe="")))
    _settle(qapp, pane)


def _panel_rect(pane):
    panel = pane._help_panel
    top_left = panel.mapTo(pane, QPoint(0, 0))
    return top_left.x(), top_left.y(), top_left.x() + panel.width(), top_left.y() + panel.height()


def test_help_dock_keeps_the_inset_from_top_right_and_bottom(qapp, pane):
    _open_help(qapp, pane)
    assert pane.help_browser.isVisible()
    left, top, right, bottom = _panel_rect(pane)
    assert (top, pane.width() - right, pane.height() - bottom) == (REPORT_INSET,) * 3
    assert pane._help_panel.width() == 360
    report_right = pane.report.mapTo(pane, QPoint(pane.report.width(), 0)).x()
    assert left - report_right == GAP
    # The report keeps the full height and its own text inset.
    assert pane.report.mapTo(pane, QPoint(0, 0)) == QPoint(0, 0)
    assert pane.report.height() == pane.height()


def test_closing_help_returns_the_dock_inset_to_the_report(qapp, pane):
    width = pane.report.width()
    _open_help(qapp, pane)
    assert pane.report.width() < width
    pane.close_help()
    _settle(qapp, pane)
    assert not pane._help_dock.isVisible()
    assert pane.report.width() == width == pane.width()


def test_help_width_gives_back_gap_and_header_minimum(qapp, pane, monkeypatch):
    monkeypatch.setattr(pane.report, "minimum_header_width", lambda: 500)
    _open_help(qapp, pane)
    pane.resize(800, 620)
    _settle(qapp, pane)
    assert pane._help_panel.width() == 800 - GAP - REPORT_INSET - 500


def test_constrained_help_dock_keeps_its_inset_and_minimum(qapp, pane, monkeypatch):
    monkeypatch.setattr(pane.report, "minimum_header_width", lambda: 5000)
    _open_help(qapp, pane)
    _settle(qapp, pane)
    left, top, right, bottom = _panel_rect(pane)
    assert pane._help_panel.width() == 140
    assert pane._help_dock.width() == 140 + REPORT_INSET
    assert (top, pane.width() - right, pane.height() - bottom) == (REPORT_INSET,) * 3
    report_right = pane.report.mapTo(pane, QPoint(pane.report.width(), 0)).x()
    assert left - report_right == GAP


def test_scrolling_report_keeps_text_inset_inside_the_viewport(qapp, monkeypatch):
    monkeypatch.setattr(report, "chunk_sizes", lambda path: [])
    current = TrackContext("Long.wav", "missing.wav", None, 48000, 1, 96000,
                           "24-bit", "PCM_24", 2.0)
    detectors = []
    for index in range(30):
        detector = _Detector()
        detector.id = f"d{index:02}"
        detectors.append(detector)
        current.detector_results[detector.id] = DetectorResult(
            detector.id, Severity.PROBLEM, "Review the source recording", {},
            hint="Review the original audio.")
    browser = ReportBrowser({})
    browser.resize(900, 300)
    browser.show()
    browser.present_track(current, SessionContext([current], {}, detectors=detectors))
    _settle(qapp, browser)
    bar = browser.verticalScrollBar()
    assert bar.isVisible()
    viewport = browser.viewport()
    frame = browser.frameWidth()
    assert viewport.mapTo(browser, QPoint(0, 0)) == QPoint(frame, frame)
    # The text keeps its inset inside the viewport when the scroll rail appears.
    assert bar.mapTo(browser, QPoint(0, 0)).x() >= viewport.width() + frame
    document = browser.document()
    rect = document.documentLayout().blockBoundingRect(document.begin())
    assert round(rect.left()) == REPORT_INSET
    assert round(document.textWidth()) == viewport.width()
    assert _root_margins(browser) == (REPORT_INSET,) * 4
    bar.setValue(bar.maximum())
    _settle(qapp, browser)
    assert _root_margins(browser) == (REPORT_INSET,) * 4
    browser.close()


def test_cleared_report_keeps_the_inset(qapp):
    browser = ReportBrowser({})
    browser.clear()
    assert _root_margins(browser) == (REPORT_INSET,) * 4


def test_narrow_help_header_wraps_instead_of_clipping(qapp, pane, monkeypatch):
    from PySide6.QtWidgets import QLabel

    monkeypatch.setattr(pane.report, "minimum_header_width", lambda: 5000)
    context = pane._help_panel.findChild(QLabel, "detectorHelpContext")
    # Pin a small pixel font: the offscreen platform draws every glyph as a
    # 12 px box, so real-font word widths cannot be assumed here.
    font = context.font()
    font.setPixelSize(7)
    context.setFont(font)
    _open_help(qapp, pane)
    _settle(qapp, pane)
    assert pane._help_panel.width() == 140
    assert context.wordWrap() and pane.help_title.wordWrap()
    # Every word of the kicker fits inside the label's width (no clipping).
    widest = max(context.fontMetrics().horizontalAdvance(w) for w in context.text().split())
    assert widest <= context.width()
    assert context.heightForWidth(context.width()) <= context.height()


def test_phase2_config_tree_and_form_have_matching_splitter_gutters(qapp, window):
    owner, _tracks = window
    _show_tab(qapp, owner, _TAB_SESSION)
    splitter = owner.config_controller.session_tree.parentWidget().parentWidget()
    assert isinstance(splitter, QSplitter)
    scroll = owner.config_controller.session_stack.currentWidget()
    left = owner.config_controller.session_tree.mapTo(splitter, QPoint(owner.config_controller.session_tree.width(), 0)).x()
    divider = splitter.widget(1).x() - splitter.handleWidth()
    start = scroll.widget().layout().contentsMargins().left()
    right = scroll.widget().mapTo(splitter, QPoint(start, 0)).x()
    assert (divider - left, splitter.handleWidth(), right - divider - 1) == (6, 1, 6)
    assert owner.config_controller.session_tree.width() == owner.config_controller.session_tree.maximumWidth()


def _assert_centered_splitter_gutters(splitter, left, right):
    left_end = left.mapTo(splitter, QPoint(left.width(), 0)).x()
    right_start = right.mapTo(splitter, QPoint()).x()
    divider = splitter.widget(1).x() - splitter.handleWidth()
    assert (divider - left_end, splitter.handleWidth(), right_start - divider - 1) == (6, 1, 6)
    assert left.mapTo(splitter, QPoint()).x() == CONTENT_INSET
    assert right_start + right.width() == splitter.width() - CONTENT_INSET


def test_track_layout_panes_keep_centered_splitter_gutters(qapp, window):
    owner, _tracks = window
    owner._phase_tabs.setCurrentIndex(0)
    _settle(qapp, owner)
    splitter = owner.topology_controller.page.input_tree.parentWidget().parentWidget()
    page = owner._phase_tabs.currentWidget()
    toolbar = page.findChild(QToolBar)
    assert splitter.mapTo(page, QPoint()).y() == toolbar.geometry().bottom() + 1
    _assert_centered_splitter_gutters(splitter, owner.topology_controller.page.input_tree, owner.topology_controller.page.output_tree)


def _assert_flush_track_table(splitter, table):
    assert table.mapTo(splitter, QPoint()) == QPoint()
    assert table.height() == splitter.height()
    assert table.horizontalHeader().mapTo(splitter, QPoint()).y() == 0
    assert splitter.widget(1).x() == table.width() + 1
    scrollbar = table.verticalScrollBar()
    assert scrollbar.isVisible()
    assert scrollbar.mapTo(splitter, QPoint(scrollbar.width(), 0)).x() == table.width()


def test_phase2_table_and_detail_tabs_start_at_the_toolbar(qapp, window):
    owner, _tracks = window
    owner.phase2_page.track_table.setRowCount(80)
    _settle(qapp, owner)
    splitter = owner.phase2_page.main_splitter
    page = owner._phase_tabs.currentWidget()
    assert splitter.mapTo(page, QPoint()).y() == owner.phase2_page.toolbar.geometry().bottom() + 1
    _assert_flush_track_table(splitter, owner.phase2_page.track_table)
    tab_bar = owner.phase2_page.detail_tabs.tabBar()
    assert tab_bar.mapTo(splitter, QPoint()) == QPoint(splitter.widget(1).x(), 0)
    assert tab_bar.width() == splitter.widget(1).width()


def test_phase2_keeps_the_split_while_reanalysis_hides_the_table(qapp, window):
    owner, _tracks = window
    splitter = owner.phase2_page.main_splitter
    detail_x = splitter.widget(1).x()
    owner.phase2_page.track_table.hide()
    _settle(qapp, owner)
    assert splitter.handle(1).isVisible()
    assert splitter.widget(1).x() == detail_x

    owner.phase2_page.track_table.show()
    _settle(qapp, owner)
    assert splitter.widget(1).x() == detail_x
    assert owner.phase2_page.track_table.mapTo(splitter, QPoint()) == QPoint()


@pytest.mark.parametrize("routing_visible", [False, True], ids=["offline", "routing"])
def test_transfer_table_is_flush_and_the_right_pane_keeps_insets(qapp, window, routing_visible):
    owner, _tracks = window
    owner._phase_tabs.setTabEnabled(2, True)
    owner._phase_tabs.setCurrentIndex(2)
    owner.daw_controller.page.right_stack.setCurrentIndex(int(routing_visible))
    owner.daw_controller.page.setup_table.setRowCount(80)
    _settle(qapp, owner)
    splitter = owner.daw_controller.page.splitter
    page = owner._phase_tabs.currentWidget()
    assert splitter.mapTo(page, QPoint()).y() == owner.daw_controller.page.toolbar.geometry().bottom() + 1
    _assert_flush_track_table(splitter, owner.daw_controller.page.setup_table)
    right = owner.daw_controller.page.right_stack.currentWidget()
    assert right.layout().contentsRect() == right.rect().adjusted(6, 6, -6, -6)
    if routing_visible:
        tree = owner.daw_controller.page.folder_tree
        tree_x = tree.mapTo(right, QPoint()).x()
        assert tree_x == CONTENT_INSET
        assert tree_x + tree.width() == right.width() - CONTENT_INSET
        project_row = owner.daw_controller.page.project_name_edit.parentWidget()
        assert project_row.pos() == QPoint(CONTENT_INSET, CONTENT_INSET)


def test_phase2_auto_fit_shows_every_column_with_the_scrollbar_visible(qapp, window):
    owner, _tracks = window
    table = owner.phase2_page.track_table
    owner.resize(2100, owner.height())
    table.setRowCount(80)
    _settle(qapp, owner)
    owner.track_table_controller.auto_fit_track_table()
    _settle(qapp, owner)
    assert table.width() == calculate_track_table_layout(table).table_width
    assert table.verticalScrollBar().maximum() > 0
    assert table.horizontalScrollBar().maximum() == 0
