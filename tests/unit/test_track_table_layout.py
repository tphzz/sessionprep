from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QHeaderView, QTableWidgetItem

from sessionprepgui.searchable_combo import SearchableBatchComboBox
from sessionprepgui.tracks.table_layout import (
    TRACK_TABLE_CLASSIFICATION_MIN_WIDTH,
    TRACK_TABLE_FILE_MIN_WIDTH,
    apply_track_table_layout,
    calculate_track_table_layout,
    track_table_extra_width,
)
from sessionprepgui.widgets import (
    BatchComboBox,
    BatchEditTableWidget,
    BatchToolButton,
    TableCellDoubleSpinBox,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    # Match the application entry point without relying on another test module.
    app.setStyle("Fusion")
    return app


def _track_table() -> BatchEditTableWidget:
    table = BatchEditTableWidget()
    table.setColumnCount(8)
    table.setHorizontalHeaderLabels([
        "File", "Ch", "Analysis", "Classification", "Gain",
        "RMS Anchor", "Group", "Processing",
    ])
    table.setRowCount(2)
    table.verticalHeader().setVisible(False)
    table.setItem(0, 0, QTableWidgetItem("01_Kick1.wav"))
    table.setItem(1, 0, QTableWidgetItem("32_Vox14.wav"))
    table.setItem(0, 1, QTableWidgetItem("1"))
    table.setItem(1, 1, QTableWidgetItem("2"))
    table.setItem(0, 2, QTableWidgetItem("OK"))
    table.setItem(1, 2, QTableWidgetItem("1A"))

    cls_combo = BatchComboBox()
    cls_combo.addItems(["Transient", "Sustained", "Skip"])
    cls_combo.setCurrentText("Sustained")
    table.setCellWidget(0, 3, cls_combo)

    gain_spin = TableCellDoubleSpinBox()
    gain_spin.setRange(-60.0, 60.0)
    gain_spin.setSuffix(" dB")
    gain_spin.setValue(2.9)
    table.setCellWidget(0, 4, gain_spin)

    anchor_combo = BatchComboBox()
    anchor_combo.addItems(["Default", "Max", "P99", "P95", "P90", "P85"])
    table.setCellWidget(0, 5, anchor_combo)

    group_combo = SearchableBatchComboBox()
    group_combo.addItems(["(None)", "Wide Background Vocals"])
    group_combo.setCurrentText("Wide Background Vocals")
    table.setCellWidget(0, 6, group_combo)

    processing = BatchToolButton()
    processing.setText("Default")
    table.setCellWidget(0, 7, processing)
    return table


def test_track_table_layout_fits_headers_widgets_and_rows(qapp):
    table = _track_table()

    layout = calculate_track_table_layout(table)

    assert layout.column_widths[0] >= TRACK_TABLE_FILE_MIN_WIDTH
    assert layout.column_widths[3] >= TRACK_TABLE_CLASSIFICATION_MIN_WIDTH
    for col in range(table.columnCount()):
        header_text = table.horizontalHeaderItem(col).text()
        header_width = (
            table.horizontalHeader().fontMetrics().horizontalAdvance(header_text)
            + 22
        )
        assert layout.column_widths[col] >= header_width
    for col in (3, 4, 5, 6, 7):
        widget = table.cellWidget(0, col)
        assert layout.column_widths[col] >= widget.sizeHint().width()
        assert layout.row_height >= widget.sizeHint().height()
    assert layout.table_width == layout.content_width + track_table_extra_width(table)


def test_apply_track_table_layout_fits_file_column_and_sizes_controls(qapp):
    table = _track_table()

    layout = apply_track_table_layout(table)
    header = table.horizontalHeader()

    # File is auto-fitted (fit_file_column), never narrower than its minimum.
    assert header.sectionResizeMode(0) == QHeaderView.Fixed
    assert header.sectionSize(0) >= TRACK_TABLE_FILE_MIN_WIDTH
    for col in range(1, table.columnCount()):
        assert header.sectionResizeMode(col) == QHeaderView.Interactive
        assert header.sectionSize(col) == layout.column_widths[col]
    assert table.verticalHeader().defaultSectionSize() == layout.row_height
    assert table.verticalHeader().minimumSectionSize() == layout.row_height


def test_themed_editor_geometry_keeps_complete_selector_values(qapp):
    from sessionprepgui.theme import apply_dark_theme
    table = _track_table()
    apply_dark_theme(table)
    table.resize(1300, 400)
    apply_track_table_layout(table)
    table.show()
    qapp.processEvents()
    for col in (3, 4, 5, 6, 7):
        widget = table.cellWidget(0, col)
        assert widget.width() >= widget.sizeHint().width()
    from PySide6.QtWidgets import QStyle, QStyleOptionSpinBox
    spin = table.cellWidget(0, 4)
    for value in (-60.0, 60.0, 2.9):
        spin.setValue(value)
        option = QStyleOptionSpinBox()
        spin.initStyleOption(option)
        field = spin.style().subControlRect(QStyle.CC_SpinBox, option, QStyle.SC_SpinBoxEditField, spin)
        assert field.width() >= spin.fontMetrics().horizontalAdvance(spin.text())
        for control in (QStyle.SC_SpinBoxUp, QStyle.SC_SpinBoxDown):
            button = spin.style().subControlRect(QStyle.CC_SpinBox, option, control, spin)
            assert not button.isEmpty()
            assert spin.rect().contains(button.center())
            assert not field.intersects(button)
    table.close()


@pytest.mark.parametrize("themed", [False, True])
def test_repeated_auto_fit_preserves_row_height(qapp, themed):
    table = _track_table()
    if themed:
        from sessionprepgui.theme import apply_dark_theme
        apply_dark_theme(table)
    table.resize(1300, 400)
    table.show()
    qapp.processEvents()
    try:
        first = apply_track_table_layout(table)
        for _ in range(40):
            current = apply_track_table_layout(table)
            assert current.row_height == first.row_height
            assert [table.rowHeight(row) for row in range(table.rowCount())] == [
                first.row_height] * table.rowCount()
    finally:
        table.close()


def test_auto_fit_recovers_from_previous_tall_rows(qapp):
    table = _track_table()
    expected = calculate_track_table_layout(table)
    table.verticalHeader().setMinimumSectionSize(120)
    table.verticalHeader().setDefaultSectionSize(120)
    try:
        current = apply_track_table_layout(table)
        assert current.row_height == expected.row_height
        assert table.verticalHeader().minimumSectionSize() == expected.row_height
        assert table.rowHeight(0) == expected.row_height
    finally:
        table.close()


def test_auto_fit_tracks_font_growth_and_shrink_without_retaining_old_minimum(qapp):
    table = _track_table()
    table.show()
    qapp.processEvents()
    original_font = table.font()
    baseline = apply_track_table_layout(table)
    larger = table.font()
    larger.setPointSizeF(max(9.0, larger.pointSizeF()) + 10)
    table.setFont(larger)
    qapp.processEvents()
    large = apply_track_table_layout(table)
    assert large.row_height > baseline.row_height
    table.setFont(original_font)
    qapp.processEvents()
    try:
        restored = apply_track_table_layout(table)
        assert restored.row_height == baseline.row_height
        assert table.rowHeight(0) == baseline.row_height
    finally:
        table.close()
