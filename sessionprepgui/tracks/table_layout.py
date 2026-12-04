"""Layout helpers for the Phase 2 track table."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QHeaderView, QStyle, QTableWidget


# File keeps at least this width; when the pane is narrower than all columns
# the table scrolls horizontally (approved 2026-11-08).
TRACK_TABLE_FILE_MIN_WIDTH = 160
TRACK_TABLE_CELL_HPAD = 18
TRACK_TABLE_HEADER_HPAD = 22
TRACK_TABLE_ROW_VPAD = 6
# QTableWidget item padding (6 px per side) and the cell boundary surround editors.
TRACK_TABLE_EDITOR_HPAD = 14
TRACK_TABLE_RIGHT_MIN_WIDTH = 400
TRACK_TABLE_CLASSIFICATION_MIN_WIDTH = 124


@dataclass(frozen=True)
class TrackTableLayout:
    column_widths: dict[int, int]
    row_height: int
    content_width: int
    table_width: int


def track_table_extra_width(table: QTableWidget) -> int:
    """Return frame/header/scrollbar padding not included in column widths."""
    vertical = table.verticalHeader()
    vheader = vertical.width() if vertical.isVisible() else 0
    scrollbar = table.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
    frame = table.frameWidth() * 2
    return vheader + scrollbar + frame + 4


def calculate_track_table_layout(table: QTableWidget) -> TrackTableLayout:
    """Calculate stable Phase 2 track table column and row sizes."""
    table.ensurePolished()
    header = table.horizontalHeader()
    header.ensurePolished()
    header_fm = header.fontMetrics()
    table_fm = table.fontMetrics()
    # The header minimum is our previous output, not an intrinsic content size.
    # Reusing it here adds row padding again on every auto-fit.
    row_height = table_fm.height() + TRACK_TABLE_ROW_VPAD
    widths: dict[int, int] = {}

    for col in range(table.columnCount()):
        label = table.horizontalHeaderItem(col)
        header_text = label.text() if label else ""
        width = header_fm.horizontalAdvance(header_text) + TRACK_TABLE_HEADER_HPAD

        for row in range(table.rowCount()):
            widget = table.cellWidget(row, col)
            if widget is not None:
                widget.ensurePolished()
                hint = widget.sizeHint()
                min_hint = widget.minimumSizeHint()
                width = max(width, hint.width() + TRACK_TABLE_EDITOR_HPAD,
                            min_hint.width() + TRACK_TABLE_EDITOR_HPAD)
                row_height = max(row_height, hint.height() + 4, min_hint.height() + 4)
                continue

            item = table.item(row, col)
            if item is not None:
                width = max(
                    width,
                    table_fm.horizontalAdvance(item.text()) + TRACK_TABLE_CELL_HPAD,
                )

        widths[col] = width

    if 0 in widths:
        widths[0] = max(widths[0], TRACK_TABLE_FILE_MIN_WIDTH)
    if 3 in widths:
        widths[3] = max(widths[3], TRACK_TABLE_CLASSIFICATION_MIN_WIDTH)

    row_height += 2
    content_width = sum(widths.values())
    return TrackTableLayout(
        column_widths=widths,
        row_height=row_height,
        content_width=content_width,
        table_width=content_width + track_table_extra_width(table),
    )


def apply_track_table_layout(table: QTableWidget) -> TrackTableLayout:
    """Apply deterministic Phase 2 track table sizing."""
    layout = calculate_track_table_layout(table)
    header = table.horizontalHeader()

    for col, width in layout.column_widths.items():
        if col == 0:
            continue
        header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(col, width)

    if table.columnCount() > 0:
        header.setMinimumSectionSize(24)
        # File takes the free width but never less than its minimum (Stretch
        # would squeeze it); see _DraggableTrackTable.fit_file_column.
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)   # auto-fitted, not dragged
        header.resizeSection(0, layout.column_widths.get(0, TRACK_TABLE_FILE_MIN_WIDTH))
        if hasattr(table, "fit_file_column"):
            table.fit_file_column()

    vertical = table.verticalHeader()
    vertical.setMinimumSectionSize(layout.row_height)
    vertical.setDefaultSectionSize(layout.row_height)
    return layout
