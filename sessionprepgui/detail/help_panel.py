"""The File report's on-demand, independently scrolling detector Help pane."""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut, QTextOption
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QTextBrowser, QVBoxLayout, QWidget,
)
from shiboken6 import isValid

from ..help_window import (
    DetachedHelpWindow,
    HELP_FAMILY_DETECTOR,
    HelpHeaderToolButton,
    HelpWindowStore,
)
from ..icons import icon
from ..theme import COLORS
from ..theme import REPORT_INSET
from .report_style import configure_report_browser

# Report-to-dock gap; the report's own text inset sits inside the report.
_HELP_GAP = 8
# Below this Help body width, two-column Help tables stack (term, then meaning).
_HELP_STACK_BELOW = 240

# One table cell that holds no nested cell, row or table.
_CELL = r"<td\b[^>]*>(?:(?!<td\b|</?tr\b|<table\b|</td>).)*</td>"
_TWO_CELL_ROW = re.compile(rf"<tr>\s*({_CELL})\s*({_CELL})\s*</tr>", re.S | re.I)
_LEFT_PADDING = re.compile(r"padding-left\s*:\s*[^;'\"]*;?", re.I)
_SEPARATOR = re.compile(r"border-bottom\s*:\s*[^;'\"]*;?", re.I)
_BREAKS_BEFORE_TABLE = re.compile(r"(?:<br\s*/?>\s*)+(?=<table\b)", re.I)
_BREAKS_AFTER_TABLE = re.compile(r"(?<=</table>)(?:\s*<br\s*/?>)+", re.I)
_TABLE_TAG = re.compile(r"<table\b[^>]*>", re.I)
_CELL_TAG = re.compile(r"<(t[dh])\b([^>]*)>", re.I)
_STYLE_ATTR = re.compile(r"""\sstyle\s*=\s*(['"])(.*?)\1""", re.I | re.S)


def normalize_help_tables(html: str) -> str:
    """Give detector Help tables the approved Help-body rhythm.

    No blank line before or after a table, 8 px above and below it, body-size
    text and a 1 px separator under every row. Detector HTML stays untouched.
    """
    html = _BREAKS_BEFORE_TABLE.sub("", html)
    html = _BREAKS_AFTER_TABLE.sub("", html)
    html = _TABLE_TAG.sub(
        '<table width="100%" cellspacing="0" cellpadding="0"'
        ' style="margin-top:8px; margin-bottom:8px; border-collapse:collapse;">', html)

    def cell(match):
        tag, attrs = match.group(1), match.group(2)
        style = _STYLE_ATTR.search(attrs)
        # An existing separator is replaced rather than duplicated.
        existing = _SEPARATOR.sub("", style.group(2)).strip().rstrip(";") if style else ""
        existing = f"{existing}; " if existing else ""
        attrs = _STYLE_ATTR.sub("", attrs)
        separator = f"border-bottom:1px solid {COLORS['accent']}; padding-top:4px; padding-bottom:4px;"
        quote = "'" if '"' in existing else '"'   # keep quoted values intact
        return f"<{tag}{attrs} style={quote}{existing}{separator}{quote}>"
    return _CELL_TAG.sub(cell, html)


def stack_two_column_rows(html: str) -> str:
    """Put the second cell of each simple two-cell table row on its own row.

    Rows with nested tables or another cell count are left unchanged; the
    stacked meaning loses its side padding so it aligns with the term.
    """
    def stacked(match):
        term, meaning = match.group(1), match.group(2)
        opening = meaning[:meaning.index(">") + 1]
        meaning = _LEFT_PADDING.sub("", opening) + meaning[len(opening):]
        # One separator per stacked pair: under the meaning, not the term.
        term_open = term[:term.index(">") + 1]
        term = _SEPARATOR.sub("", term_open) + term[len(term_open):]
        return f"<tr>{term}</tr><tr>{meaning}</tr>"
    return _TWO_CELL_ROW.sub(stacked, html)


class FileReportPane(QWidget):
    """Keep the original report browser beside one contextual, detachable Help panel."""

    detached_changed = Signal(bool)

    def __init__(
        self,
        report,
        parent=None,
        *,
        help_store: HelpWindowStore | None = None,
        window_parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.report = report
        self._active_detector_id = None
        self._help_generation = None
        self._content_signature = None
        self._help_stacked = False
        self._narrow_header = False
        self._help_anchor = None  # (block text, occurrence, top) across a width change
        self._help_store: HelpWindowStore = help_store or HelpWindowStore()
        self._window_parent: QWidget | None = window_parent
        self._owner_active: bool = True
        self._in_repair_editor: bool = False
        self._is_detached: bool = False
        self._floating_window: DetachedHelpWindow | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(_HELP_GAP)
        layout.addWidget(report, 1)

        self._help_panel = self._build_help_panel()
        self._help_dock = QWidget()
        self._dock_layout = QVBoxLayout(self._help_dock)
        self._dock_layout.setContentsMargins(0, REPORT_INSET, REPORT_INSET, REPORT_INSET)
        self._dock_layout.setSpacing(0)
        self._dock_layout.addWidget(self._help_panel)
        layout.addWidget(self._help_dock)
        self._help_dock.hide()
        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self._help_panel)
        self._escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._escape.activated.connect(self._on_panel_escape)

        report.helpRequested.connect(self._show_help)
        report.reportChanged.connect(self._report_changed)
        self.setFocusProxy(report)
        self.refresh_fonts()
        self._fit_help_width()

    def set_help_store(
        self,
        store: HelpWindowStore,
        *,
        window_parent: QWidget | None = None,
    ) -> None:
        """Bind an application-wide HelpWindowStore and owning window after construction."""
        self._help_store = store
        if window_parent is not None:
            self._window_parent = window_parent

    @property
    def is_detached(self) -> bool:
        return self._is_detached

    @property
    def floating_window(self) -> DetachedHelpWindow | None:
        return self._floating_window

    def _build_help_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("detectorHelpPanel")
        panel.setAccessibleName("Detector help")
        panel.setProperty("detachedWindow", False)
        panel.setStyleSheet(f"""
            QFrame#detectorHelpPanel {{
                background:{COLORS["surface"]}; border:1px solid {COLORS["border"]};
            }}
            QFrame#detectorHelpPanel[detachedWindow="true"] {{
                border:0;
            }}
            QFrame#detectorHelpHeader {{
                background:{COLORS["surface"]}; border:0;
                border-bottom:1px solid {COLORS["border"]};
            }}
            QTextBrowser#detectorHelpBody {{
                background:{COLORS["surface"]}; color:{COLORS["text"]}; border:0;
            }}
            QToolButton#detectorHelpDetach, QToolButton#detectorHelpClose {{
                background:transparent; border:1px solid transparent; border-radius:3px; padding:0;
            }}
            QToolButton#detectorHelpDetach:hover, QToolButton#detectorHelpClose:hover {{
                background:{COLORS["accent"]};
            }}
            QToolButton#detectorHelpDetach[keyboardFocus="true"]:focus,
            QToolButton#detectorHelpClose[keyboardFocus="true"]:focus {{
                border-color:{COLORS["information"]};
            }}
        """)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(0)
        panel_layout.addWidget(self._build_help_header())

        self.help_browser = QTextBrowser()
        self.help_browser.setObjectName("detectorHelpBody")
        self.help_browser.setAccessibleName("Detector explanation")
        self.help_browser.setOpenLinks(False)
        self.help_browser.setOpenExternalLinks(False)
        self.help_browser.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.help_browser.document().setDocumentMargin(16)
        panel_layout.addWidget(self.help_browser, 1)
        self.help_browser.installEventFilter(self)

        QWidget.setTabOrder(self.detach_button, self.close_button)
        QWidget.setTabOrder(self.close_button, self.help_browser)
        return panel

    def _build_help_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("detectorHelpHeader")
        self._header_root_layout = QVBoxLayout(header)
        self._header_root_layout.setContentsMargins(16, 14, 14, 14)
        self._header_root_layout.setSpacing(4)

        self._header_top_row = QHBoxLayout()
        self._header_top_row.setContentsMargins(0, 0, 0, 0)
        self._header_top_row.setSpacing(8)

        self._header_titles_layout = QVBoxLayout()
        self._header_titles_layout.setContentsMargins(0, 0, 0, 0)
        self._header_titles_layout.setSpacing(4)
        self._header_context_label = QLabel("Detector help")
        self._header_context_label.setObjectName("detectorHelpContext")
        self._header_context_label.setWordWrap(True)
        self._header_context_label.setStyleSheet(f"color:{COLORS['metadata']};")
        self.help_title = QLabel()
        self.help_title.setTextFormat(Qt.TextFormat.PlainText)
        self.help_title.setWordWrap(True)
        title_font = QFont(self.help_title.font())
        title_font.setWeight(QFont.Weight.DemiBold)
        self.help_title.setFont(title_font)
        self._header_titles_layout.addWidget(self._header_context_label)
        self._header_titles_layout.addWidget(self.help_title)
        self._header_top_row.addLayout(self._header_titles_layout, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(4)
        self.detach_button = HelpHeaderToolButton(
            icon_name="detach",
            size=32,
            glyph_size=16,
            object_name="detectorHelpDetach",
            tooltip="Detach detector help into a floating window",
            accessible_name="Detach detector help",
            parent=header,
        )
        self.detach_button.clicked.connect(self._on_detach_button_clicked)
        actions.addWidget(self.detach_button, 0, Qt.AlignmentFlag.AlignTop)

        self.close_button = HelpHeaderToolButton(
            icon_name="close",
            size=32,
            glyph_size=16,
            object_name="detectorHelpClose",
            tooltip="Close detector help (Esc)",
            accessible_name="Close detector help",
            parent=header,
        )
        self.close_button.clicked.connect(lambda: self.close_help())
        actions.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        self._header_top_row.addLayout(actions, 0)
        self._header_root_layout.addLayout(self._header_top_row)
        return header

    def _apply_header_mode(self, *, narrow: bool, detached: bool) -> None:
        use_narrow = bool(narrow and not detached)
        self._narrow_header = use_narrow
        self.close_button.setVisible(not detached)
        if hasattr(self, "_escape"):
            self._escape.setEnabled(not detached)
        if detached:
            self._header_root_layout.setContentsMargins(16, 10, 14, 10)
            self._place_title_in_narrow_row(False)
            self.detach_button.setFixedSize(32, 32)
            self.detach_button.setIcon(icon("attach"))
            self.detach_button.setIconSize(QSize(16, 16))
            self.detach_button.setToolTip("Dock detector help back into panel")
            self.detach_button.setAccessibleName("Re-attach detector help")
        elif use_narrow:
            self._header_root_layout.setContentsMargins(10, 8, 8, 8)
            self._place_title_in_narrow_row(True)
            for btn, name in ((self.detach_button, "detach"), (self.close_button, "close")):
                btn.setFixedSize(28, 28)
                btn.setIcon(icon(name))
                btn.setIconSize(QSize(15, 15))
            self.detach_button.setToolTip("Detach detector help into a floating window")
            self.detach_button.setAccessibleName("Detach detector help")
        else:
            self._header_root_layout.setContentsMargins(16, 14, 14, 14)
            self._place_title_in_narrow_row(False)
            for btn, name in ((self.detach_button, "detach"), (self.close_button, "close")):
                btn.setFixedSize(32, 32)
                btn.setIcon(icon(name))
                btn.setIconSize(QSize(16, 16))
            self.detach_button.setToolTip("Detach detector help into a floating window")
            self.detach_button.setAccessibleName("Detach detector help")
        if bool(self._help_panel.property("detachedWindow")) != detached:
            self._help_panel.setProperty("detachedWindow", detached)
            self._help_panel.style().unpolish(self._help_panel)
            self._help_panel.style().polish(self._help_panel)
            self._help_panel.update()

    def _place_title_in_narrow_row(self, narrow_row: bool) -> None:
        in_root = self._header_root_layout.indexOf(self.help_title) >= 0
        if narrow_row and not in_root:
            self._header_titles_layout.removeWidget(self.help_title)
            self._header_root_layout.addWidget(self.help_title)
        elif not narrow_row and in_root:
            self._header_root_layout.removeWidget(self.help_title)
            self._header_titles_layout.addWidget(self.help_title)

    def _on_detach_button_clicked(self) -> None:
        if self._is_detached:
            self.reattach_help()
        else:
            self.detach_help()

    def _on_panel_escape(self) -> None:
        if self._is_detached:
            self._on_floating_user_closed()
        else:
            self.close_help(restore_focus=True)

    @property
    def active_detector_id(self):
        return self._active_detector_id

    def capture_help_position(self):
        if self._active_detector_id is None:
            return None
        return (self._active_detector_id, self._capture_help_anchor(),
                self.help_browser.horizontalScrollBar().value())

    def restore_help_position(self, position):
        if position is not None and position[0] == self._active_detector_id:
            self._help_anchor = None
            self._apply_help_anchor(position[1])
            self.help_browser.horizontalScrollBar().setValue(position[2])

    def refresh_fonts(self, screen=None):
        cursor = self.help_browser.cursorForPosition(QPoint(0, 0))
        top = self.help_browser.cursorRect(cursor).top()
        configure_report_browser(self.help_browser, screen, content_scale=1.0)
        self._fit_help_width()
        self.layout().activate()
        self.help_browser.document().documentLayout().documentSize()
        bar = self.help_browser.verticalScrollBar()
        bar.setValue(bar.value() + self.help_browser.cursorRect(cursor).top() - top)

    def _fit_help_width(self):
        if self._is_detached:
            body_w = (
                self._floating_window.width()
                if (self._floating_window is not None and isValid(self._floating_window))
                else self._help_panel.width()
            )
            self._update_stacked_state(body_w < _HELP_STACK_BELOW)
            self._apply_header_mode(narrow=False, detached=True)
            return
        # Preserve the approved 360 px dock at desktop widths, retaining report
        # space when the user makes the File region narrower.
        preferred = min(360, max(140, round(self.width() * 0.4)))
        if self._active_detector_id is not None:
            available = (self.width() - _HELP_GAP - REPORT_INSET
                         - self.report.minimum_header_width())
            preferred = min(preferred, max(140, available))
        # The panel's 1 px border on each side surrounds the Help body.
        stacked = preferred - 2 < _HELP_STACK_BELOW
        restack = stacked != self._help_stacked and self._content_signature is not None
        if restack:
            self._help_anchor = self._capture_help_anchor()
        self._apply_header_mode(narrow=stacked, detached=False)
        self._help_panel.setFixedWidth(preferred)
        if stacked != self._help_stacked:
            self._help_stacked = stacked
            if restack:
                self._render_help(keep_scroll=True)

    def _update_stacked_state(self, stacked: bool) -> None:
        restack = stacked != self._help_stacked and self._content_signature is not None
        if restack:
            self._help_anchor = self._capture_help_anchor()
        if stacked != self._help_stacked:
            self._help_stacked = stacked
            if restack:
                self._render_help(keep_scroll=True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_help_width()

    def _set_content(self, row):
        signature = (row["title"], row["help"])
        if signature != self._content_signature:
            self.help_title.setText(row["title"])
            self.help_browser.setAccessibleName(f'Help for {row["title"]}')
            self._content_signature = signature
            self._help_anchor = None
            self._render_help(keep_scroll=False)

    def _render_help(self, *, keep_scroll):
        help_html = normalize_help_tables(self._content_signature[1])
        if self._help_stacked:
            help_html = stack_two_column_rows(help_html)
        self.help_browser.setHtml(
            f'<body style="background-color:{COLORS["surface"]};'
            f' color:{COLORS["text"]};">{help_html}</body>')
        self.help_browser.document().setDocumentMargin(16)
        self.help_browser.document().documentLayout().documentSize()
        if keep_scroll:
            self._apply_help_anchor(self._help_anchor)
        else:
            self.help_browser.verticalScrollBar().setValue(0)

    def _capture_help_anchor(self):
        """The first visible text block and its offset from the body top."""
        browser = self.help_browser
        block = browser.cursorForPosition(QPoint(0, 0)).block()
        while block.isValid() and not block.text().strip():
            block = block.next()
        if not block.isValid():
            return None
        text = block.text()
        occurrence, previous = 0, block.previous()
        while previous.isValid():
            occurrence += previous.text() == text
            previous = previous.previous()
        cursor = browser.textCursor()
        cursor.setPosition(block.position())
        return text, occurrence, browser.cursorRect(cursor).top()

    def _apply_help_anchor(self, anchor):
        if anchor is None:
            return
        browser = self.help_browser
        text, occurrence, top = anchor
        document = browser.document()
        document.documentLayout().documentSize()
        block = document.begin()
        while block.isValid():
            if block.text() == text:
                if not occurrence:
                    break
                occurrence -= 1
            block = block.next()
        if not block.isValid():
            return  # the passage is gone; keep the current position
        cursor = browser.textCursor()
        cursor.setPosition(block.position())
        bar = browser.verticalScrollBar()
        bar.setValue(bar.value() + browser.cursorRect(cursor).top() - top)

    def _apply_pending_help_anchor(self):
        anchor, self._help_anchor = self._help_anchor, None
        if self._content_signature is not None:
            self._apply_help_anchor(anchor)

    def eventFilter(self, watched, event):
        if (watched is self.help_browser and event.type() == QEvent.Resize
                and self._help_anchor is not None):
            # Re-apply after the browser has laid the document out at its new width.
            QTimer.singleShot(0, self._apply_pending_help_anchor)
        return super().eventFilter(watched, event)

    def _resolve_owner_window(self) -> QWidget | None:
        if self._window_parent is not None and isValid(self._window_parent):
            return self._window_parent
        win = self.window()
        return win if (win is not None and isValid(win)) else None

    def _ensure_floating_window(self) -> DetachedHelpWindow:
        if self._floating_window is None or not isValid(self._floating_window):
            win = DetachedHelpWindow("SessionPrep \u2014 Detector Help", parent=self._resolve_owner_window())
            win.user_closed.connect(self._on_floating_user_closed)
            win.geometry_committed.connect(self._on_floating_geometry_committed)
            self._floating_window = win
        return self._floating_window

    def _on_floating_geometry_committed(self, rect: QRect) -> None:
        self._help_store.set_geometry(HELP_FAMILY_DETECTOR, rect, persist=True)

    def _on_floating_user_closed(self) -> None:
        self.close_help(restore_focus=True, activate_owner=True)

    def _move_panel_to_floating(self) -> DetachedHelpWindow:
        win = self._ensure_floating_window()
        if not self._is_detached:
            self._dock_layout.removeWidget(self._help_panel)
            self._help_dock.hide()
            self._help_panel.setMinimumWidth(0)
            self._help_panel.setMaximumWidth(16777215)
            win.set_body(self._help_panel)
            self._is_detached = True
            self.detached_changed.emit(True)
        self._apply_header_mode(narrow=False, detached=True)
        if not win.isVisible():
            win.apply_geometry(self._help_store.geometry(HELP_FAMILY_DETECTOR), self)
        self._update_stacked_state(win.width() < _HELP_STACK_BELOW)
        return win

    def detach_help(self) -> None:
        """Detach Detector Help into a floating Qt.Tool window and reclaim 100% report width."""
        if self._active_detector_id is None:
            return
        report_anchor = self.report.capture_reading_anchor()
        help_anchor = self._capture_help_anchor()
        self._help_store.set_detached(HELP_FAMILY_DETECTOR, True)
        win = self._move_panel_to_floating()
        lay = self.layout()
        if lay is not None:
            lay.activate()
        self.report.restore_reading_anchor(report_anchor)
        if self._effective_owner_active():
            win.show()
            win.raise_()
            win.activateWindow()
        self._help_anchor = help_anchor
        self._apply_pending_help_anchor()
        help_scroll = self.help_browser.verticalScrollBar().value()
        self.help_browser.setFocus(Qt.FocusReason.OtherFocusReason)
        self.help_browser.verticalScrollBar().setValue(help_scroll)

    def reattach_help(self) -> None:
        """Dock live Detector Help back into the File report pane and persist docked preference."""
        self._help_store.set_detached(HELP_FAMILY_DETECTOR, False)
        if not self._is_detached:
            return
        report_anchor = self.report.capture_reading_anchor()
        help_anchor = self._capture_help_anchor()
        win = self._floating_window
        if win is not None and isValid(win):
            geom = win.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_DETECTOR, geom, persist=True)
            win.take_body(self._help_panel)
            win.hide()
        self._is_detached = False
        self._dock_layout.addWidget(self._help_panel)
        self._help_panel.show()
        self._fit_help_width()
        if self._active_detector_id is not None:
            self._help_dock.show()
        lay = self.layout()
        if lay is not None:
            lay.activate()
        self.report.restore_reading_anchor(report_anchor)
        self._help_anchor = help_anchor
        self._apply_pending_help_anchor()
        if self._active_detector_id is not None:
            owner = self._resolve_owner_window()
            if owner is not None and owner.isVisible():
                owner.activateWindow()
            help_scroll = self.help_browser.verticalScrollBar().value()
            self.help_browser.setFocus(Qt.FocusReason.OtherFocusReason)
            self.help_browser.verticalScrollBar().setValue(help_scroll)
        self.detached_changed.emit(False)

    def _effective_owner_active(self) -> bool:
        return self._owner_active and not self._in_repair_editor

    def set_in_repair_editor(self, active: bool) -> None:
        """Auto-hide detached Detector Help while TrackRepairEditor obscures findings."""
        self._in_repair_editor = bool(active)
        self._sync_floating_visibility()

    def set_owner_active(self, active: bool) -> None:
        """Auto-hide detached Detector Help when leaving Phase 2 File or opening modal dialogs."""
        self._owner_active = bool(active)
        self._sync_floating_visibility()

    def _sync_floating_visibility(self) -> None:
        win = self._floating_window
        if not self._is_detached or win is None or not isValid(win):
            return
        if self._effective_owner_active() and self._active_detector_id is not None:
            if not win.isVisible():
                win.apply_geometry(self._help_store.geometry(HELP_FAMILY_DETECTOR), self)
                win.show()
            win.raise_()
        elif win.isVisible():
            geom = win.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_DETECTOR, geom, persist=True)
            win.hide()

    def dispose(self) -> None:
        """Save floating geometry and dispose any floating Detector Help window on shutdown."""
        win = self._floating_window
        self._floating_window = None
        if win is not None and isValid(win):
            geom = win.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_DETECTOR, geom, persist=True)
            if self._is_detached and isValid(self._help_panel) and isValid(self._help_dock):
                win.take_body(self._help_panel)
                self._dock_layout.addWidget(self._help_panel)
                self._help_panel.hide()
            win.close_for_teardown()
            win.deleteLater()
        self._is_detached = False

    def _show_help(self, key):
        row = self.report.help_row(key)
        if row is None:
            return
        anchor = self.report.capture_reading_anchor()
        same = (self._help_generation == self.report.context_generation
                and self._active_detector_id == key)
        self._active_detector_id = key
        self._help_generation = self.report.context_generation
        if not same:
            self._content_signature = None
        self._set_content(row)
        if self._help_store.is_detached(HELP_FAMILY_DETECTOR):
            win = self._move_panel_to_floating()
            self.layout().activate()
            self.report.set_active_help(key)
            self.report.restore_reading_anchor(anchor)
            if self._effective_owner_active():
                win.show()
                win.raise_()
                win.activateWindow()
        else:
            if self._is_detached:
                self.reattach_help()
            self._fit_help_width()
            self._help_dock.show()
            self.layout().activate()
            self.report.set_active_help(key)
            self.report.restore_reading_anchor(anchor)
        help_scroll = self.help_browser.verticalScrollBar().value()
        self.help_browser.setFocus(Qt.FocusReason.OtherFocusReason)
        self.help_browser.verticalScrollBar().setValue(help_scroll)

    def _report_changed(self):
        if self._active_detector_id is None:
            return
        row = self.report.help_row(self._active_detector_id)
        if self._help_generation != self.report.context_generation or row is None:
            self.close_help(restore_focus=False)
        else:
            self._set_content(row)
            self._fit_help_width()
            self.layout().activate()

    def close_help(self, *, restore_focus=True, activate_owner=False):
        if self._active_detector_id is None:
            return
        key = self._active_detector_id
        same_context = self._help_generation == self.report.context_generation
        anchor = self.report.capture_reading_anchor()
        self._active_detector_id = None
        self._help_generation = None
        self._content_signature = None
        self._help_anchor = None
        if self._is_detached and self._floating_window is not None and isValid(self._floating_window):
            geom = self._floating_window.capture_geometry()
            if geom is not None:
                self._help_store.set_geometry(HELP_FAMILY_DETECTOR, geom, persist=True)
            self._floating_window.hide()
        self._help_dock.hide()
        self.help_browser.clear()
        self.help_title.clear()
        self.layout().activate()
        self.report.set_active_help(None)
        self.report.restore_reading_anchor(anchor)
        if restore_focus and same_context:
            if activate_owner:
                owner = self._resolve_owner_window()
                if owner is not None and owner.isVisible():
                    owner.activateWindow()
            self.report.focus_report_link("report-help", key)
