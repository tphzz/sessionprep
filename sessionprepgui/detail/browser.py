"""Interactive cached reports; detector Help is presented separately."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from urllib.parse import quote, unquote

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import (
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextImageFormat,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QToolTip

from sessionpreplib.triage import (
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_DAW_WORK,
    VALID_TRIAGE_STATUSES,
    EffectiveTriage,
    collect_summary_triage_items,
    matches_triage_filter,
)

from ..controls import FormActionButton
from ..helpers import esc
from ..theme import COLORS, REPORT_INSET
from ..tracks.table_widgets import _HelpBrowser
from .report import prepare_track_report, render_prepared_track_report, render_summary_html, select_report_source
from .report_cards import compute_card_columns, min_compact_header_width, min_wide_title_scope_width
from .report_normalization import resolve_disclosure_icon_svg
from .report_style import REPORT_CONTENT_SCALE, configure_report_browser, wrap_report_html
from .report_triage import (
    decode_triage_set_target,
    decode_triage_target,
    encode_triage_set_target,
    encode_triage_target,
    resolve_triage_icon_path,
    triage_button_specs,
    triage_note_spec,
)

@lru_cache(maxsize=64)
def _render_cached_triage_qimage(uri: str, dpr_key: int) -> QImage | None:
    svg_path = resolve_triage_icon_path(uri)
    if svg_path is None:
        return None
    scale = dpr_key / 100.0
    px = max(24, round(24 * scale))
    renderer = QSvgRenderer(str(svg_path))
    if not renderer.isValid():
        return None
    img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(px), float(px)))
    painter.end()
    img.setDevicePixelRatio(scale)
    return img


def _cached_triage_qimage(uri: str, dpr: float) -> QImage | None:
    if resolve_triage_icon_path(uri) is None:
        return None
    return _render_cached_triage_qimage(uri, max(100, round(dpr * 100)))


@lru_cache(maxsize=16)
def _render_cached_disclosure_qimage(uri: str, dpr_key: int) -> QImage | None:
    svg_bytes = resolve_disclosure_icon_svg(uri)
    if svg_bytes is None:
        return None
    scale = dpr_key / 100.0
    px = max(12, round(12 * scale))
    renderer = QSvgRenderer(svg_bytes)
    if not renderer.isValid():
        return None
    img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(px), float(px)))
    painter.end()
    img.setDevicePixelRatio(scale)
    return img


def _cached_disclosure_qimage(uri: str, dpr: float) -> QImage | None:
    if resolve_disclosure_icon_svg(uri) is None:
        return None
    return _render_cached_disclosure_qimage(uri, max(100, round(dpr * 100)))

# File report layouts by viewport width: wide (>= 860 standard / >= 980 paired),
# compact below wide, narrow (stacked cards) below 460 px (exits at 476 px so a
# scrollbar appearing/disappearing cannot oscillate the layout).
COMPACT_BELOW = 860
PAIRED_COMPACT_BELOW = 980
SUMMARY_COMPACT_BELOW = 760
NARROW_BELOW = 460
NARROW_EXIT_AT = 476


def _scan_document(document):
    """Return (finding-role ranges, anchor hrefs, anchor names) of a report document."""
    inherited, hrefs, names = [], {}, {}
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            if fragment.isValid():
                char = fragment.charFormat()
                # Keyword-sized text (title/section roles) keeps its size.
                if (char.fontPointSize() <= 0 and char.font().pixelSize() < 0
                        and not char.hasProperty(QTextFormat.FontSizeAdjustment)):
                    inherited.append((fragment.position(), fragment.length()))
                if char.anchorHref():
                    href = char.anchorHref()
                    start = fragment.position()
                    end = start + fragment.length()
                    if href not in hrefs:
                        hrefs[href] = (start, end)
                    elif hrefs[href][1] == start:
                        hrefs[href] = (hrefs[href][0], end)
                for name in char.anchorNames():
                    names.setdefault(name, fragment.position())
            iterator += 1
        block = block.next()
    # Processor bodies (normalization) and findings use the finding body role.
    starts = [names[name] for name in ("report-processors", "report-findings") if name in names]
    start = min(starts) if starts else None
    ranges = [r for r in inherited if start is not None and r[0] >= start]
    return ranges, hrefs, names


def _apply_point_size(document, ranges, size):
    if size <= 0 or not ranges:
        return
    fmt = QTextCharFormat()
    fmt.setFontPointSize(size)
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    for position, length in ranges:
        cursor.setPosition(position)
        cursor.setPosition(position + length, QTextCursor.KeepAnchor)
        cursor.mergeCharFormat(fmt)
    cursor.endEditBlock()


def _apply_report_inset(document):
    """Inset report text by the shared detail-tab inset on every side."""
    root = document.rootFrame()
    fmt = root.frameFormat()
    if (
        fmt.leftMargin() == REPORT_INSET
        and fmt.rightMargin() == REPORT_INSET
        and fmt.topMargin() == REPORT_INSET
        and fmt.bottomMargin() == REPORT_INSET
    ):
        return
    fmt.setLeftMargin(REPORT_INSET)
    fmt.setRightMargin(REPORT_INSET)
    fmt.setTopMargin(REPORT_INSET)
    fmt.setBottomMargin(REPORT_INSET)
    root.setFrameFormat(fmt)


@dataclass(frozen=True)
class _ReadingAnchor:
    generation: int
    detector_id: str | None
    position: int
    top: int
    scroll: int


class ReportBrowser(_HelpBrowser):
    """Render prepared content; retain disclosure by session, file and detector."""

    reviewRequested = Signal(str)
    helpRequested = Signal(str)
    visualizeRequested = Signal(str)
    sourceLocationsRequested = Signal(str, bool)
    verificationRetryRequested = Signal()
    repairRequested = Signal(str)
    peakJumpRequested = Signal(int)
    balanceToggleRequested = Signal(bool)
    gainStagingModeRequested = Signal(str)
    outlierToggleRequested = Signal()
    triageToggleRequested = Signal(str, str, str)
    triageNoteRequested = Signal(str, str, QPoint)
    copyPunchListRequested = Signal()
    reportChanged = Signal()

    def __init__(self, help_map, parent=None):
        super().__init__(help_map, parent)
        self.document().setDocumentMargin(REPORT_INSET)
        self.report_session = None
        self.report_track = None
        self._mode = None
        self._track_key = None
        self._prepared = None
        self._summary_data = None
        self._summary_show_clean = True
        self._summary_triage_filter = TRIAGE_FILTER_ALL
        self._last_click_global: QPoint | None = None
        self._last_link_from_keyboard: bool = False
        self._pressed_triage_href: str | None = None
        self._hovered_triage_href: str = ""
        self._states = {}
        self._review_files = set()
        self._anchor_positions = {}
        self._named_positions = {}
        self._finding_font_ranges = []
        self._minimum_header_cache = None
        self._generation = 0
        self._layout = "wide"  # "wide", "compact" or "narrow"
        self._active_help = None
        self._normalization_expanded = False
        self._normalization_warn_collapsed: set[str] = set()
        self._repair_buttons = {}
        self.repairs_button = self._make_repair_button("report-repairs:track", "Track repairs…")
        self._focused_repair = ""
        self.cursorPositionChanged.connect(self._update_repair_link_focus)
        self.selectionChanged.connect(self._update_repair_link_focus)
        self.anchorClicked.connect(self.activate_report_link)
        self.setAccessibleName("Analysis report")

    @property
    def context_generation(self):
        return self._generation

    @property
    def track_filename(self):
        return self._track_key if self._mode == "file" else None

    @property
    def last_link_from_keyboard(self) -> bool:
        return self._last_link_from_keyboard

    def visualization_labels(self, key):
        if self._mode == "file" and self._prepared:
            return next((r.get("visualize_labels", ()) for r in self._prepared["rows"]
                         if r["id"] == key), ())
        return ()

    def help_row(self, key):
        if self._mode == "file" and self._prepared:
            return next((r for r in self._prepared["rows"]
                         if r["id"] == key and r["help"]), None)
        return None

    def _use_session(self, session):
        if session is not self.report_session:
            self._states.clear()
            self._normalization_expanded = False
            self._normalization_warn_collapsed.clear()
        self.report_session = session

    def is_normalization_expanded(self) -> bool:
        """Return whether the active File track's normalization card is currently expanded."""
        if self._mode != "file" or not self._prepared:
            return False
        if not self._prepared.get("normalization_collapsible"):
            return False
        if self._normalization_expanded:
            return True
        if self._prepared.get("normalization_has_warning"):
            return self._track_key not in self._normalization_warn_collapsed
        return False

    def _active_headers(self) -> tuple[str, str, str]:
        assert self._prepared is not None
        if self.is_normalization_expanded():
            wide = self._prepared["header"]
            compact = self._prepared.get("header_compact", wide)
            narrow = self._prepared.get("header_narrow", compact)
            return wide, compact, narrow
        wide = self._prepared.get("header_collapsed", self._prepared["header"])
        compact = self._prepared.get("header_collapsed_compact", self._prepared.get("header_compact", wide))
        narrow = self._prepared.get("header_collapsed_narrow", self._prepared.get("header_narrow", compact))
        return wide, compact, narrow

    def clear(self):
        self._generation += 1
        self.report_session = None
        self.report_track = None
        self._track_key = None
        self._states.clear()
        self._normalization_expanded = False
        self._normalization_warn_collapsed.clear()
        self._mode = None
        self._prepared = None
        self._summary_data = None
        self._active_help = None
        self._last_link_from_keyboard = False
        self._pressed_triage_href = None
        self._hovered_triage_href = ""
        self._review_files.clear()
        self._anchor_positions.clear()
        self._named_positions.clear()
        self._finding_font_ranges.clear()
        self._minimum_header_cache = None
        self._sync_repair_buttons()
        super().clear()
        _apply_report_inset(self.document())
        self.reportChanged.emit()

    def setHtml(self, html):
        """External loading/error messages invalidate interactive content."""
        self.clear()
        super().setHtml(html)
        _apply_report_inset(self.document())

    def present_track(self, track, session, *, show_clean=True, verbose=False, corrected=False):
        same = session is self.report_session and track is self.report_track
        anchor = self.capture_reading_anchor() if same else None
        focused = self.textCursor().charFormat().anchorHref() if same and self.hasFocus() else ""
        if not same:
            self._generation += 1
            if self.report_track is not track and self.track_filename == track.filename:
                self._states.pop(track.filename, None)
        self._use_session(session)
        self.report_track = track
        self._mode = "file"
        self._track_key = track.filename
        self._review_files.clear()
        self._prepared = prepare_track_report(
            track, session, show_clean=show_clean, verbose=verbose)
        self._corrected = corrected
        select_report_source(self._prepared, corrected)
        expanded = self._states.setdefault(self._track_key, set())
        expanded.intersection_update(r["id"] for r in self._prepared["rows"])
        if not self._prepared.get("normalization_has_warning"):
            self._normalization_warn_collapsed.discard(self._track_key)
        self.reportChanged.emit()
        self._layout = self._wanted_layout()
        self._render_track()
        if self.hasFocus():
            if focused.startswith(("report-repair:", "report-repairs:")):
                url = QUrl(focused)
                if not self.focus_report_link(url.scheme(), url.path()):
                    self.focus_report_link("report-repairs", "track")
            elif self._is_inline_triage_href(focused) or focused.startswith("report-normalization:"):
                self._focus_exact_href(focused)
        if anchor is not None:
            self.restore_reading_anchor(anchor)
        else:
            self.verticalScrollBar().setValue(0)

    def set_report_source(self, corrected):
        if self._mode != "file" or self._corrected == corrected:
            return
        anchor = self.capture_reading_anchor()
        self._corrected = corrected
        select_report_source(self._prepared, corrected)
        self._render_track()
        self.restore_reading_anchor(anchor)

    def present_summary(self, summary, session, *, show_clean=True, triage_filter: str = TRIAGE_FILTER_ALL):
        same_session = session is self.report_session
        focused = self.textCursor().charFormat().anchorHref() if same_session and self.hasFocus() else ""
        self._generation += 1
        self._use_session(session)
        self._mode = "summary"
        self.report_track = None
        self._prepared = None
        self._summary_data = summary
        self._summary_show_clean = show_clean
        self._summary_triage_filter = triage_filter
        self._active_help = None
        self.reportChanged.emit()
        current_files = {track.filename for track in session.tracks}
        self._review_files = {
            ref["filename"]
            for category in ("problems", "attention", "information", "clean")
            if category != "clean" or show_clean
            for group in summary.get(category) or []
            for ref in group.get("item_refs") or []
            if ref.get("filename") in current_files
        }
        for it in collect_summary_triage_items(summary, session):
            if it.track_filename in current_files:
                self._review_files.add(it.track_filename)
        scroll = self.verticalScrollBar().value() if same_session else 0
        self._layout = self._wanted_layout()
        self._render_summary()
        if self.hasFocus() and self._is_inline_triage_href(focused):
            self._focus_exact_href(focused)
        self.verticalScrollBar().setValue(scroll)

    def _render_summary(self):
        if self._mode == "summary" and self._summary_data is not None and self.report_session is not None:
            self._set_document(render_summary_html(
                self._summary_data,
                show_faders=False,
                show_clean=self._summary_show_clean,
                session=self.report_session,
                triage_filter=self._summary_triage_filter,
                compact=self._layout == "compact",
                narrow=self._layout == "narrow",
            ))

    def loadResource(self, resource_type, name):
        if resource_type == int(QTextDocument.ResourceType.ImageResource):
            uri = name.toString() if isinstance(name, QUrl) else str(name)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            img = _cached_triage_qimage(uri, dpr) or _cached_disclosure_qimage(uri, dpr)
            if img is not None:
                return img
        return super().loadResource(resource_type, name)

    def patch_triage_row_in_place(
        self,
        track_filename: str | None,
        finding_id: str,
        effective: EffectiveTriage,
    ) -> bool:
        """Swap the 4+1 triage button icons/tooltips on one Summary row without full setHtml()."""
        if (
            self._mode != "summary"
            or self._summary_triage_filter == TRIAGE_FILTER_DAW_WORK
            or not matches_triage_filter(effective.status, self._summary_triage_filter)
        ):
            return False
        updates: list[tuple[str, int, int, str, str, str]] = []
        for status_key, icon_uri, alt, tip in triage_button_specs(effective):
            href = f"report-triage-set:{encode_triage_set_target(track_filename, finding_id, status_key)}"
            span = self._anchor_positions.get(href)
            if span is None or span[1] - span[0] != 1:
                return False
            updates.append((href, span[0], span[1], icon_uri, alt, tip))
        note_href = f"report-triage-note:{encode_triage_target(track_filename, finding_id)}"
        note_span = self._anchor_positions.get(note_href)
        if note_span is None or note_span[1] - note_span[0] != 1:
            return False
        note_uri, note_alt, note_tip = triage_note_spec(effective)
        updates.append((note_href, note_span[0], note_span[1], note_uri, note_alt, note_tip))

        doc = self.document()
        char_count = doc.characterCount()
        formats: list[tuple[int, int, QTextImageFormat]] = []
        probe = QTextCursor(doc)
        for _href, start, end, icon_uri, alt, tip in updates:
            if end >= char_count:
                return False
            probe.setPosition(start)
            probe.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            fmt = probe.charFormat().toImageFormat()
            if not fmt.isImageFormat():
                return False
            fmt.setName(icon_uri)
            fmt.setProperty(QTextFormat.Property.ImageAltText, alt)
            fmt.setToolTip(tip)
            formats.append((start, end, fmt))

        cursor = QTextCursor(doc)
        cursor.beginEditBlock()
        try:
            for start, end, fmt in formats:
                cursor.setPosition(start)
                cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                cursor.setCharFormat(fmt)
        finally:
            cursor.endEditBlock()
        if self._hovered_triage_href in {u[0] for u in updates}:
            self._hovered_triage_href = ""
            QToolTip.hideText()
        return True

    def _set_document(self, html):
        self._anchor_positions.clear()
        self._pressed_triage_href = None
        if self._hovered_triage_href:
            self._hovered_triage_href = ""
            QToolTip.hideText()
        super().setHtml(wrap_report_html(html))
        _apply_report_inset(self.document())
        ranges, hrefs, names = _scan_document(self.document())
        self._anchor_positions = hrefs
        self._named_positions = names
        self._finding_font_ranges = ranges
        self._apply_finding_font()
        self._sync_repair_buttons()

    def _apply_finding_font(self):
        # Qt's HTML subset ignores em sizes. Use the native UI role without
        # changing faces, emphasis, or explicit custom-renderer font sizes.
        _apply_point_size(self.document(), self._finding_font_ranges,
                          self.font().pointSizeF() / REPORT_CONTENT_SCALE)

    def _finding_font_metrics(self) -> QFontMetrics:
        font = QFont(self.font())
        if font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() / REPORT_CONTENT_SCALE)
        return QFontMetrics(font)

    def _render_track(self):
        if self._mode == "file" and self._prepared is not None:
            self._set_document(render_prepared_track_report(
                self._prepared, expanded=self._states[self._track_key],
                compact=self._layout == "compact", narrow=self._layout == "narrow",
                active_help=self._active_help, action_size=self._repair_action_size,
                font_metrics=self._finding_font_metrics(),
                normalization_expanded=self.is_normalization_expanded()))

    def _make_repair_button(self, href, label):
        button = FormActionButton(label, self.viewport())
        button.setFont(QApplication.font())
        button.setMinimumWidth(137 if href == "report-repairs:track" else 126)
        # Its document link is the single tab stop in report reading order.
        button.setFocusPolicy(Qt.NoFocus)
        button.clicked.connect(lambda: self.activate_report_link(QUrl(href)))
        button.hide()
        self._repair_buttons[href] = button
        return button

    def _repair_action_size(self, scheme, key, label):
        href = scheme + ":" + quote(key, safe="")
        button = self._repair_buttons.get(href) or self._make_repair_button(href, label)
        size = button.sizeHint().expandedTo(button.minimumSize())
        if self._layout == "narrow":
            cap = max(108, self.viewport().width() - 48)
            if size.width() > cap:
                size = QSize(cap, size.height())
        return size

    def _sync_repair_buttons(self):
        for href in list(self._repair_buttons):
            if href.startswith("report-repair:") and href not in self._anchor_positions:
                button = self._repair_buttons.pop(href)
                button.hide()
                button.deleteLater()
        self._position_repair_buttons()

    def _position_repair_buttons(self):
        for href, button in self._repair_buttons.items():
            cursor = self._anchor_cursor(href=href)
            table = cursor.currentTable() if cursor is not None else None
            if table is None:
                button.hide()
                continue
            # The inline table reserves the native face in the flowing document.
            rect = self.document().documentLayout().frameBoundingRect(table).toAlignedRect()
            rect.translate(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
            size = button.sizeHint().expandedTo(button.minimumSize())
            if self._layout == "narrow":
                cap = max(108, self.viewport().width() - 48)
                if size.width() > cap:
                    size = QSize(cap, size.height())
            x = rect.left() if self._layout == "narrow" else rect.right() - size.width() + 1
            button.setGeometry(x, rect.center().y() - size.height() // 2, size.width(), size.height())
            button.setVisible(self.viewport().rect().intersects(button.geometry()))
        self._update_repair_link_focus()

    def _update_repair_link_focus(self):
        href = self.textCursor().charFormat().anchorHref() if self.hasFocus() else ""
        focused = href if href in self._repair_buttons and href in self._anchor_positions else ""
        if focused == self._focused_repair:
            return
        if self._focused_repair in self._repair_buttons:
            self._repair_buttons[self._focused_repair].setStyleSheet("")
        self._focused_repair = focused
        if focused:
            self._repair_buttons[focused].setStyleSheet(f"border:1px solid {COLORS['information']};")

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._update_repair_link_focus()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._update_repair_link_focus()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self._position_repair_buttons()

    def _anchor_cursor(self, *, name=None, href=None, select=False):
        if name is not None and name in self._named_positions:
            start = end = self._named_positions[name]
        elif href in self._anchor_positions:
            start, end = self._anchor_positions[href]
        else:
            return None
        cursor = QTextCursor(self.document())
        cursor.setPosition(start)
        if select:
            cursor.setPosition(end, QTextCursor.KeepAnchor)
        return cursor

    def _row_cursor(self, key):
        return self._anchor_cursor(href="report-details:" + quote(key, safe=""))

    def _reading_cursors(self, key):
        q = quote(key, safe="")
        return [
            c for c in (
                self._anchor_cursor(href="report-help:" + q),
                self._anchor_cursor(href="report-repair:" + q),
                self._anchor_cursor(href="report-visualize:" + q),
                self._anchor_cursor(name="finding-" + q),
                self._row_cursor(key),
            )
            if c is not None
        ]

    def _reading_cursor(self, key):
        cursors = self._reading_cursors(key)
        return cursors[0] if cursors else None

    def capture_reading_anchor(self):
        """Pin visible content, rather than pixels that change during reflow."""
        if not getattr(self, "_prepared", None):
            return None
        cursor = self.cursorForPosition(QPoint(1, 1))
        detector_id = None
        view_h = self.viewport().height()
        for row in self._prepared["rows"]:
            for candidate in self._reading_cursors(row["id"]):
                if 0 <= self.cursorRect(candidate).top() < view_h:
                    detector_id, cursor = row["id"], candidate
                    break
            if detector_id is not None:
                break
        return _ReadingAnchor(self._generation, detector_id, cursor.position(),
                              self.cursorRect(cursor).top(), self.verticalScrollBar().value())

    def restore_reading_anchor(self, anchor):
        if anchor is None or anchor.generation != self._generation or self._prepared is None:
            return
        bar = self.verticalScrollBar()
        cursor = self._reading_cursor(anchor.detector_id) if anchor.detector_id is not None else None
        if anchor.scroll == 0:
            bar.setValue(0)
            if cursor is None:
                return
            top = self.cursorRect(cursor).top()
            if 0 <= top < self.viewport().height():
                return
            bar.setValue(top - anchor.top)
            return
        if cursor is None:
            cursor = QTextCursor(self.document())
            cursor.setPosition(min(anchor.position, self.document().characterCount() - 1))
        bar.setValue(anchor.scroll)
        bar.setValue(bar.value() + self.cursorRect(cursor).top() - anchor.top)

    def minimum_header_width(self):
        """Measure cached metadata only; custom detector details may still scroll."""
        if self._mode != "file" or self._prepared is None:
            return 0
        # The narrow header is the narrowest layout the report renders.
        prepared = self._prepared
        return self._header_width(
            prepared.get("header_narrow", prepared.get("header_compact", prepared["header"])))

    def _header_width(self, header):
        """Widget width the cached header needs without horizontal scrolling."""
        key = (header, self.font().key())
        cache = self._minimum_header_cache if isinstance(self._minimum_header_cache, dict) else {}
        if key not in cache:
            if len(cache) >= 12:  # wide/compact/narrow headers at a few fonts
                cache.clear()
            document = QTextDocument()
            document.setDocumentMargin(REPORT_INSET)
            document.setDefaultFont(self.font())
            document.setDefaultTextOption(self.document().defaultTextOption())
            document.setHtml(wrap_report_html(header))
            _apply_report_inset(document)
            # Measure with the same finding body role the live document uses.
            _apply_point_size(document, _scan_document(document)[0],
                              self.font().pointSizeF() / REPORT_CONTENT_SCALE)
            document.setTextWidth(1)
            minimum = ceil(document.documentLayout().documentSize().width())
            cache[key] = minimum + 2 * self.frameWidth() + self.verticalScrollBar().sizeHint().width()
        self._minimum_header_cache = cache
        return cache[key]

    def _wanted_layout(self):
        """Pick the widest layout whose header and card rails fit without horizontal scroll."""
        viewport = self.viewport().width()
        file_report = self._mode == "file" and self._prepared is not None
        narrow_below = NARROW_EXIT_AT if self._layout == "narrow" else NARROW_BELOW
        rows = self._prepared["rows"] if file_report else []
        fm = self._finding_font_metrics()
        if file_report and rows:
            compact_cols = compute_card_columns(rows, compact=True, action_size=self._repair_action_size, font_metrics=fm)
            narrow_below = max(
                narrow_below,
                compact_cols.triage_w + compact_cols.repair_w + compact_cols.vis_w + compact_cols.help_w + 56,
                min_compact_header_width(rows, compact_cols.badge_w, fm),
            )
        if file_report:
            wide_hdr, compact_hdr, _ = self._active_headers()
        else:
            wide_hdr = compact_hdr = ""
        if viewport < narrow_below or (file_report and self.width() < self._header_width(compact_hdr)):
            return "narrow"
        if file_report:
            paired = any("comparison" in r for r in rows)
            compact_limit = PAIRED_COMPACT_BELOW if paired else COMPACT_BELOW
            if rows:
                wide_cols = compute_card_columns(rows, compact=False, action_size=self._repair_action_size, font_metrics=fm)
                mid_w = min_wide_title_scope_width(rows, fm)
                min_wide = wide_cols.badge_w + mid_w + wide_cols.triage_w + wide_cols.repair_w + wide_cols.vis_w + wide_cols.help_w + 68
                compact_limit = max(compact_limit, min_wide)
        else:
            compact_limit = SUMMARY_COMPACT_BELOW
        if viewport < compact_limit or (file_report and self.width() < self._header_width(wide_hdr)):
            return "compact"
        return "wide"

    def _update_layout(self):
        layout = self._wanted_layout()
        if layout != self._layout:
            self._layout = layout
            if self._mode == "summary":
                scroll = self.verticalScrollBar().value()
                self._render_summary()
                self.verticalScrollBar().setValue(scroll)
            else:
                self._render_track()

    def refresh_font(self, screen=None):
        anchor = self.capture_reading_anchor()
        configure_report_browser(self, screen)
        self._apply_finding_font()
        self._update_layout()
        self.document().documentLayout().documentSize()
        self.restore_reading_anchor(anchor)

    def set_active_help(self, key):
        if self._active_help != key:
            anchor = self.capture_reading_anchor()
            self._active_help = key
            self._render_track()
            self.restore_reading_anchor(anchor)

    def focus_report_link(self, scheme, key, *, select: bool = True):
        scroll = self.verticalScrollBar().value()
        cursor = self._anchor_cursor(href=scheme + ":" + quote(key, safe=""), select=select)
        if cursor is not None:
            self.setTextCursor(cursor)
        elif self.textCursor().charFormat().anchorHref() not in self._anchor_positions:
            self.setTextCursor(QTextCursor(self.document()))
        if select:
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.verticalScrollBar().setValue(scroll)
        return cursor is not None

    def resizeEvent(self, event):
        anchor = self.capture_reading_anchor()
        super().resizeEvent(event)
        self._update_layout()
        self._position_repair_buttons()
        self.restore_reading_anchor(anchor)

    def _focus_exact_href(self, href: str) -> bool:
        scroll = self.verticalScrollBar().value()
        cursor = self._anchor_cursor(href=href, select=True)
        if cursor is not None:
            self.setTextCursor(cursor)
        self.verticalScrollBar().setValue(scroll)
        return cursor is not None

    @staticmethod
    def _is_inline_triage_href(href: str) -> bool:
        return href.startswith(("report-triage-set:", "report-triage-note:"))

    @classmethod
    def _is_pointer_toggle_href(cls, href: str) -> bool:
        return cls._is_inline_triage_href(href) or href.startswith(
            ("report-normalization:", "report-visualize:")
        )

    def _handle_triage_press(self, event) -> bool:
        if event.button() == Qt.MouseButton.LeftButton:
            href = self.anchorAt(event.position().toPoint())
            if self._is_pointer_toggle_href(href):
                if self._hovered_triage_href:
                    self._hovered_triage_href = ""
                QToolTip.hideText()
                if self._is_pointer_toggle_href(self.textCursor().charFormat().anchorHref()):
                    scroll = self.verticalScrollBar().value()
                    self.setTextCursor(QTextCursor(self.document()))
                    self.verticalScrollBar().setValue(scroll)
                # Intercept pointer clicks/double-clicks on inline triage & disclosure controls so
                # QTextBrowser never selects the icon/text or paints a stale focus box.
                self._pressed_triage_href = href
                event.accept()
                return True
        self._pressed_triage_href = None
        return False

    def mousePressEvent(self, event):
        self._last_click_global = event.globalPosition().toPoint()
        if self._handle_triage_press(event):
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._last_click_global = event.globalPosition().toPoint()
        if self._handle_triage_press(event):
            return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pressed_triage_href is not None:
            pressed = self._pressed_triage_href
            self._pressed_triage_href = None
            released = self.anchorAt(event.position().toPoint())
            if released == pressed:
                self.activate_report_link(QUrl(pressed), from_keyboard=False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _show_triage_tooltip(self, anchor: str, viewport_pos: QPoint, global_pos: QPoint) -> bool:
        tip = self._anchor_tooltip(anchor, viewport_pos)
        if not tip:
            return False
        safe_tip = (
            f'<span style="white-space:pre-wrap;">{esc(tip)}</span>'
            if "<" in tip
            else tip
        )
        rect = self._anchor_viewport_rect(anchor, viewport_pos)
        self._hovered_triage_href = anchor
        QToolTip.showText(global_pos, safe_tip, self.viewport(), rect)
        return True

    def mouseMoveEvent(self, event):
        if self._hovered_triage_href:
            pos = event.position().toPoint()
            anchor = self.anchorAt(pos)
            if anchor != self._hovered_triage_href:
                if self._is_inline_triage_href(anchor) and QToolTip.isVisible():
                    self._show_triage_tooltip(anchor, pos, event.globalPosition().toPoint())
                else:
                    self._hovered_triage_href = ""
                    QToolTip.hideText()
        super().mouseMoveEvent(event)

    def viewportEvent(self, event):
        ev_type = event.type()
        if ev_type == QEvent.Type.Leave and self._hovered_triage_href:
            self._hovered_triage_href = ""
            QToolTip.hideText()
        elif ev_type == QEvent.Type.ToolTip:
            pos = event.pos()
            anchor = self.anchorAt(pos)
            if self._is_inline_triage_href(anchor):
                if self._show_triage_tooltip(anchor, pos, event.globalPos()):
                    return True
            if self._hovered_triage_href:
                self._hovered_triage_href = ""
                QToolTip.hideText()
        return super().viewportEvent(event)

    def _anchor_viewport_rect(self, href: str, fallback_pos: QPoint) -> QRect:
        ac = self._anchor_cursor(href=href)
        if ac is not None:
            start = QTextCursor(ac)
            start.setPosition(ac.selectionStart())
            end = QTextCursor(ac)
            end.setPosition(ac.selectionEnd())
            rect = self.cursorRect(start).united(self.cursorRect(end))
            if rect.width() < 20:
                rect.setWidth(24)
            if rect.height() < 20:
                rect.setHeight(24)
            return rect
        return QRect(fallback_pos.x() - 12, fallback_pos.y() - 12, 24, 24)

    def _anchor_tooltip(self, href: str, viewport_pos: QPoint) -> str:
        tip = self.cursorForPosition(viewport_pos).charFormat().toolTip()
        if tip:
            return tip
        ac = self._anchor_cursor(href=href)
        if ac is not None:
            probe = QTextCursor(ac)
            probe.setPosition(min(ac.selectionStart() + 1, max(0, self.document().characterCount() - 1)))
            return probe.charFormat().toolTip()
        return ""

    def _link_anchor_global(self, href: str, *, from_keyboard: bool) -> QPoint:
        cursor = self._anchor_cursor(href=href)
        if cursor is not None:
            start = QTextCursor(cursor)
            start.setPosition(cursor.selectionStart())
            rect = self.cursorRect(start)
            return self.viewport().mapToGlobal(QPoint(rect.left(), rect.bottom() + 6))
        if not from_keyboard and self._last_click_global is not None:
            return self._last_click_global
        return self.viewport().mapToGlobal(self.viewport().rect().center())

    def _focused_toggle_href(self) -> str:
        cursor = self.textCursor()
        href = cursor.charFormat().anchorHref()
        if not href:
            cursor.movePosition(
                QTextCursor.MoveOperation.NextCharacter, QTextCursor.MoveMode.KeepAnchor
            )
            href = cursor.charFormat().anchorHref()
        return href

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not event.modifiers():
            if self._focused_repair:
                self.activate_report_link(QUrl(self._focused_repair), from_keyboard=True)
                event.accept()
                return
            href = self._focused_toggle_href()
            if href.startswith("report-normalization:"):
                self.activate_report_link(QUrl(href), from_keyboard=True)
                event.accept()
                return
        # setHtml resets Qt's anchor focus; retain repeated keyboard activation.
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            href = self._focused_toggle_href()
            if QUrl(href).scheme() in {"report-review", "report-details", "report-help", "report-visualize",
                                       "report-repair", "report-repairs", "report-original", "report-corrected",
                                       "report-retry", "report-triage-set", "report-triage-note",
                                       "report-triage-note-edit", "report-copy-punchlist", "report-normalization",
                                       "peak", "balance", "gain_staging", "outlier"}:
                self.activate_report_link(QUrl(href), from_keyboard=True)
                event.accept()
                return
        super().keyPressEvent(event)

    def event(self, event):
        # Give focused native repair actions and normalization toggle Space ahead of playback.
        if event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_Space and not event.modifiers():
            if self._focused_repair or self._focused_toggle_href().startswith("report-normalization:"):
                event.accept()
                return True
        return super().event(event)

    def activate_report_link(self, url, *, from_keyboard: bool = False):
        self._last_link_from_keyboard = bool(from_keyboard)
        scheme = url.scheme()
        raw_path = url.path(QUrl.ComponentFormattingOption.FullyEncoded)
        key = unquote(raw_path)
        if scheme == "outlier":
            if key == "toggle":
                self.outlierToggleRequested.emit()
            return
        if scheme == "gain_staging":
            if key in ("preserve_mix", "unity", "off"):
                self.gainStagingModeRequested.emit(key)
                if key in ("preserve_mix", "unity"):
                    self.balanceToggleRequested.emit(key == "preserve_mix")
            return
        if scheme == "balance":
            if key in ("preserve", "unity"):
                mode = "preserve_mix" if key == "preserve" else "unity"
                self.gainStagingModeRequested.emit(mode)
                self.balanceToggleRequested.emit(key == "preserve")
            return
        if scheme == "report-triage-set":
            track_key, finding_id, status = decode_triage_set_target(raw_path)
            if finding_id and status in VALID_TRIAGE_STATUSES:
                self.triageToggleRequested.emit(track_key, finding_id, status)
            return
        if scheme in {"report-triage-note", "report-triage-note-edit"}:
            track_key, finding_id = decode_triage_target(raw_path)
            if finding_id:
                encoded_url = url.toString(QUrl.ComponentFormattingOption.FullyEncoded)
                pos = self._link_anchor_global(encoded_url, from_keyboard=from_keyboard)
                self.triageNoteRequested.emit(track_key, finding_id, pos)
            return
        if scheme == "report-copy-punchlist":
            self.copyPunchListRequested.emit()
            return
        if scheme == "report-review":
            if self._mode == "summary" and key in self._review_files:
                self.reviewRequested.emit(key)
            return
        if self._mode != "file" or not self._prepared:
            return
        if scheme == "report-help":
            if self.help_row(key) is not None:
                self.helpRequested.emit(key)
        elif scheme == "report-visualize":
            if self.visualization_labels(key):
                self.visualizeRequested.emit(key)
        elif scheme in {"report-original", "report-corrected"}:
            source = scheme.removeprefix("report-")
            if any(r["id"] == key and r.get("location_source") == source for r in self._prepared["rows"]):
                self.sourceLocationsRequested.emit(key, source == "corrected")
        elif scheme == "report-retry":
            if ((key == "track" and self._prepared.get("source_failure"))
                    or any(r.get("retry") and r["id"] == key for r in self._prepared["rows"])):
                self.verificationRetryRequested.emit()
        elif scheme == "report-repairs" and key == "track" and self._prepared.get("can_review_repairs"):
            self.repairRequested.emit("")
        elif scheme == "report-repair":
            if any(row["id"] == key and row.get("review_repair") for row in self._prepared["rows"]):
                self.repairRequested.emit(key)
        elif scheme == "peak":
            try:
                sample = int(key)
            except ValueError:
                return
            if sample >= 0:
                self.peakJumpRequested.emit(sample)
        elif scheme == "report-normalization" and key in {"toggle", "toggle-action"}:
            if self._prepared.get("normalization_collapsible"):
                self._toggle_normalization_disclosure(
                    from_keyboard=from_keyboard,
                    focused_href=f"report-normalization:{key}",
                )
        elif scheme == "report-details" and any(r["id"] == key for r in self._prepared["rows"]):
            anchor = self.capture_reading_anchor()
            self._states[self._track_key].symmetric_difference_update({key})
            self._render_track()
            self.restore_reading_anchor(anchor)
            self.focus_report_link(scheme, key, select=from_keyboard)

    def _toggle_normalization_disclosure(
        self,
        *,
        from_keyboard: bool,
        focused_href: str = "report-normalization:toggle",
    ) -> None:
        bar = self.verticalScrollBar()
        scroll = bar.value()
        old_cursor = self._anchor_cursor(name="report-processors") or self._anchor_cursor(href=focused_href)
        old_top = self.cursorRect(old_cursor).top() if old_cursor is not None else None
        has_warning = bool(self._prepared and self._prepared.get("normalization_has_warning"))
        if has_warning and not self._normalization_expanded:
            if self._track_key in self._normalization_warn_collapsed:
                self._normalization_warn_collapsed.discard(self._track_key)
            elif self._track_key is not None:
                self._normalization_warn_collapsed.add(self._track_key)
        else:
            self._normalization_expanded = not self._normalization_expanded
            if has_warning and not self._normalization_expanded and self._track_key is not None:
                self._normalization_warn_collapsed.add(self._track_key)
        self._layout = self._wanted_layout()
        self._render_track()
        if scroll == 0:
            bar.setValue(0)
        elif old_top is not None:
            new_cursor = self._anchor_cursor(name="report-processors") or self._anchor_cursor(href=focused_href)
            bar.setValue(scroll)
            if new_cursor is not None:
                bar.setValue(bar.value() + self.cursorRect(new_cursor).top() - old_top)
        if from_keyboard:
            self._focus_exact_href(focused_href)
