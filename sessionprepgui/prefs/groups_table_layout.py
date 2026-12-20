"""Shared content-driven column layout and scrollbar-gutter table for Groups editors."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QRect, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QWidget

from ..theme import COLORS, CONTENT_INSET

GROUPS_NAME_MIN_WIDTH = 72
GROUPS_COLOR_MIN_WIDTH = 72
GROUPS_DAW_TARGET_MIN_WIDTH = 72
GROUPS_MATCH_PATTERN_MIN_WIDTH = 160

GROUPS_CELL_HPAD = 18
GROUPS_HEADER_HPAD = 20
GROUPS_COLOR_BTN_HPAD = 34
GROUPS_COMBO_HPAD = 18
GROUPS_ROW_VPAD = 6


@dataclass(frozen=True)
class GroupsTableColumnSpec:
    """Column-role mapping for a Groups editor table."""

    name_col: int = 0
    color_col: int = 1
    checkbox_cols: tuple[int, ...] = (2,)
    daw_target_col: int = 3
    match_col: int = 4
    pattern_col: int = 5
    dirty_dot_pad: int = 0


@dataclass(frozen=True)
class GroupsTableLayout:
    """Calculated deterministic column widths and row height for a Groups table."""

    column_widths: dict[int, int]
    row_height: int


def _header_multiline_advance(fm: QFontMetrics, text: str) -> int:
    lines = text.splitlines() or [""]
    return max(fm.horizontalAdvance(line) for line in lines)


def _measure_color_column(
    table: QTableWidget,
    col: int,
    header_width: int,
    dirty_dot_pad: int,
) -> tuple[int, int]:
    width = max(header_width, GROUPS_COLOR_MIN_WIDTH)
    row_h = 0
    for row in range(table.rowCount()):
        widget = table.cellWidget(row, col)
        if widget is None:
            continue
        widget.ensurePolished()
        text = widget.text() if hasattr(widget, "text") else ""
        text_w = widget.fontMetrics().horizontalAdvance(str(text)) + GROUPS_COLOR_BTN_HPAD
        hint = widget.sizeHint()
        width = max(width, text_w + dirty_dot_pad, hint.width() + GROUPS_COMBO_HPAD + dirty_dot_pad)
        row_h = max(row_h, hint.height() + 4)
    return width, row_h


def _measure_combo_column(
    table: QTableWidget,
    col: int,
    header_width: int,
) -> tuple[int, int]:
    width = max(header_width, table.fontMetrics().horizontalAdvance("contains") + 60)
    row_h = 0
    for row in range(table.rowCount()):
        widget = table.cellWidget(row, col)
        if widget is None:
            continue
        widget.ensurePolished()
        hint = widget.sizeHint()
        min_hint = widget.minimumSizeHint()
        width = max(width, hint.width() + GROUPS_COMBO_HPAD, min_hint.width() + GROUPS_COMBO_HPAD)
        row_h = max(row_h, hint.height() + 4, min_hint.height() + 4)
    return width, row_h


def _measure_text_column(
    table: QTableWidget,
    col: int,
    header_width: int,
    min_width: int,
) -> int:
    fm = table.fontMetrics()
    width = max(header_width, min_width)
    for row in range(table.rowCount()):
        item = table.item(row, col)
        if item is not None:
            width = max(width, fm.horizontalAdvance(item.text()) + GROUPS_CELL_HPAD)
    return width


def calculate_groups_table_layout(
    table: QTableWidget,
    spec: GroupsTableColumnSpec,
) -> GroupsTableLayout:
    """Calculate idempotent content-fitted column widths and row height from live cell data."""
    table.ensurePolished()
    header = table.horizontalHeader()
    header.ensurePolished()
    header_fm = header.fontMetrics()
    row_height = table.fontMetrics().height() + GROUPS_ROW_VPAD
    widths: dict[int, int] = {}

    for col in range(table.columnCount()):
        hdr_item = table.horizontalHeaderItem(col)
        hdr_text = hdr_item.text() if hdr_item is not None else ""
        hdr_w = _header_multiline_advance(header_fm, hdr_text) + GROUPS_HEADER_HPAD

        if col == spec.name_col:
            widths[col] = _measure_text_column(table, col, hdr_w, GROUPS_NAME_MIN_WIDTH)
        elif col == spec.color_col:
            col_w, cell_h = _measure_color_column(table, col, hdr_w, spec.dirty_dot_pad)
            widths[col] = col_w
            row_height = max(row_height, cell_h)
        elif col in spec.checkbox_cols:
            widths[col] = max(hdr_w, 44)
        elif col == spec.daw_target_col:
            widths[col] = _measure_text_column(table, col, hdr_w, GROUPS_DAW_TARGET_MIN_WIDTH)
        elif col == spec.match_col:
            col_w, cell_h = _measure_combo_column(table, col, hdr_w)
            widths[col] = col_w
            row_height = max(row_height, cell_h)
        elif col == spec.pattern_col:
            widths[col] = max(hdr_w, GROUPS_MATCH_PATTERN_MIN_WIDTH)
        else:
            widths[col] = _measure_text_column(table, col, hdr_w, 60)

    row_height += 2
    return GroupsTableLayout(column_widths=widths, row_height=row_height)


class ScrollGutterTableWidget(QTableWidget):
    """QTableWidget with a ``CONTENT_INSET`` vertical scrollbar gutter and auto-fitting last column."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_col_min_width = GROUPS_MATCH_PATTERN_MIN_WIDTH
        self._fitting_last_col = False
        self._updating_geometries = False
        self._gutter_visible = False
        self._last_viewport_width = -1
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().sectionResized.connect(self._on_section_resized)
        self.verticalScrollBar().rangeChanged.connect(self._on_vscroll_range_changed)

    def set_last_column_min_width(self, width: int) -> None:
        self._last_col_min_width = max(40, int(width))

    def _want_vertical_gutter(self) -> bool:
        vbar = self.verticalScrollBar()
        return vbar.isVisible() or (self.isVisible() and vbar.maximum() > vbar.minimum())

    def _on_section_resized(self, logical_index: int, _old: int, _new: int) -> None:
        last_col = self.columnCount() - 1
        if last_col >= 0 and logical_index != last_col and not self._fitting_last_col and not self._updating_geometries:
            self.fit_last_column()

    def _on_vscroll_range_changed(self, _low: int, _high: int) -> None:
        if self._updating_geometries:
            return
        want_gutter = self._want_vertical_gutter()
        if want_gutter != self._gutter_visible:
            self.updateGeometries()
            self.fit_last_column()

    def _sync_horizontal_scrollbar(self, vp_w: int) -> None:
        header = self.horizontalHeader()
        hbar = self.horizontalScrollBar()
        total_w = header.length()
        if vp_w <= 0 or total_w <= vp_w:
            hbar.setRange(0, 0)
            return
        if self.horizontalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel:
            hbar.setPageStep(vp_w)
            hbar.setRange(0, total_w - vp_w)
            hbar.setSingleStep(max(vp_w // 20, 1))
            return
        visible_sizes = [
            header.sectionSize(header.logicalIndex(v))
            for v in range(header.count())
            if not header.isSectionHidden(header.logicalIndex(v))
        ]
        if not visible_sizes:
            hbar.setRange(0, 0)
            return
        acc = 0
        tail_fit = 0
        for sz in reversed(visible_sizes):
            if acc + sz <= vp_w:
                acc += sz
                tail_fit += 1
            else:
                break
        max_val = min(max(1, len(visible_sizes) - 1), max(1, len(visible_sizes) - tail_fit))
        hbar.setPageStep(max(1, tail_fit))
        hbar.setSingleStep(1)
        hbar.setRange(0, max_val)

    def _apply_right_gutter_and_hbar(self, want_gutter: bool) -> None:
        right_gutter = CONTENT_INSET if want_gutter else 0
        margins = self.viewportMargins()
        target_vp_w = self.viewport().width() - (right_gutter - margins.right())
        self._sync_horizontal_scrollbar(target_vp_w)
        # Always apply viewportMargins after updating hbar range so QAbstractScrollArea
        # immediately lays out horizontalScrollBar visibility in the same pass.
        self.setViewportMargins(margins.left(), margins.top(), right_gutter, margins.bottom())
        header = self.horizontalHeader()
        vp = self.viewport()
        if header.x() != vp.x() or header.width() != vp.width():
            header.setGeometry(vp.x(), header.y(), vp.width(), header.height())
        self._last_viewport_width = vp.width()

    def updateGeometries(self) -> None:
        if self._updating_geometries:
            return
        self._updating_geometries = True
        try:
            pre_h = self.viewport().height()
            super().updateGeometries()
            self._gutter_visible = self._want_vertical_gutter()
            self._apply_right_gutter_and_hbar(self._gutter_visible)
            if self.viewport().height() != pre_h:
                super().updateGeometries()
                self._gutter_visible = self._want_vertical_gutter()
                self._apply_right_gutter_and_hbar(self._gutter_visible)
            else:
                post_gutter = self._want_vertical_gutter()
                if post_gutter != self._gutter_visible:
                    self._gutter_visible = post_gutter
                    self._apply_right_gutter_and_hbar(post_gutter)
        finally:
            self._updating_geometries = False

    def fit_last_column(self) -> None:
        """Give the final column all remaining viewport width above ``_last_col_min_width``."""
        col_count = self.columnCount()
        if self._fitting_last_col or self._updating_geometries or col_count == 0:
            return
        last_col = col_count - 1
        header = self.horizontalHeader()
        if header.isSectionHidden(last_col):
            return
        others = sum(
            header.sectionSize(c)
            for c in range(last_col)
            if not header.isSectionHidden(c)
        )
        avail = self.viewport().width()
        target = max(self._last_col_min_width, avail - others) if avail > 0 else self._last_col_min_width
        if header.sectionSize(last_col) != target:
            self._fitting_last_col = True
            try:
                header.resizeSection(last_col, target)
            finally:
                self._fitting_last_col = False

    def event(self, ev: QEvent) -> bool:
        result = super().event(ev)
        if ev.type() == QEvent.Type.Paint:
            gutter_w = self.viewportMargins().right()
            if gutter_w > 0:
                vp = self.viewport().geometry()
                gutter = QRect(vp.right() + 1, 0, gutter_w, self.height())
                painter = QPainter(self)
                try:
                    painter.fillRect(gutter, QColor(COLORS["bg"]))
                finally:
                    painter.end()
        return result

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.updateGeometries()
        self.fit_last_column()

    def resizeEvent(self, event) -> None:
        prev_vp_w = self.viewport().width()
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width() or self.viewport().width() != prev_vp_w:
            self.fit_last_column()

    def viewportEvent(self, event) -> bool:
        result = super().viewportEvent(event)
        if event.type() == QEvent.Type.Resize and not self._updating_geometries:
            vp_w = self.viewport().width()
            if vp_w != self._last_viewport_width:
                self._last_viewport_width = vp_w
                self.fit_last_column()
        return result


def apply_groups_table_layout(
    table: QTableWidget,
    spec: GroupsTableColumnSpec,
) -> GroupsTableLayout:
    """Apply idempotent content-driven column widths and row height to a Groups table."""
    layout = calculate_groups_table_layout(table, spec)
    header = table.horizontalHeader()
    header.setStretchLastSection(False)
    header.setHighlightSections(False)
    header.setMinimumSectionSize(36)

    for col in spec.checkbox_cols:
        hdr_item = table.horizontalHeaderItem(col)
        if hdr_item is not None:
            hdr_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    if isinstance(table, ScrollGutterTableWidget):
        table._fitting_last_col = True
    try:
        for col, width in layout.column_widths.items():
            if col in spec.checkbox_cols or col == spec.match_col:
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            else:
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(col, width)
    finally:
        if isinstance(table, ScrollGutterTableWidget):
            table._fitting_last_col = False

    if isinstance(table, ScrollGutterTableWidget):
        table.set_last_column_min_width(layout.column_widths.get(spec.pattern_col, GROUPS_MATCH_PATTERN_MIN_WIDTH))
        table.updateGeometries()
        table.fit_last_column()

    vertical = table.verticalHeader()
    vertical.setMinimumSectionSize(layout.row_height)
    vertical.setDefaultSectionSize(layout.row_height)
    return layout
