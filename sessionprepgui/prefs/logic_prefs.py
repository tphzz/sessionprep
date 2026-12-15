"""Logic Pro Preferences widgets and control wiring."""

from __future__ import annotations

from collections.abc import Callable
import math
import sys
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .protools_prefs import _set_param_row_enabled


class LogicTemplatesWidget(QWidget):
    """Editable table of Logic Pro ``.logicx`` mix templates (Name, .logicx Template Path, Fader Ceiling)."""

    templates_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel("<b>Mix Templates</b>"))

        self._table = QTableWidget()
        self._table.setProperty("formCellEditors", True)
        self._table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels(["Name", ".logicx Template Path", "Fader Ceiling (dB)"])
        gh = self._table.horizontalHeader()
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        gh.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(0, 180)
        gh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        gh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(2, 120)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.cellChanged.connect(lambda _r, _c: self.templates_changed.emit())
        layout.addWidget(self._table, 1)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._on_add)
        btn_row.addWidget(add_btn)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._on_remove)
        btn_row.addWidget(remove_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

    def set_templates(self, templates: list[dict[str, Any]]) -> None:
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._table.setRowCount(len(templates))
        for row, tpl in enumerate(templates):
            raw_ceil = tpl.get("fader_ceiling_db", 6.0)
            try:
                ceil_val = 6.0 if isinstance(raw_ceil, bool) else float(raw_ceil)
                if not math.isfinite(ceil_val):
                    ceil_val = 6.0
            except (TypeError, ValueError):
                ceil_val = 6.0
            self._populate_row(
                row,
                str(tpl.get("name", "")),
                str(tpl.get("template_path") or tpl.get("path") or ""),
                ceil_val,
            )
        self._table.blockSignals(False)

    def get_templates(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for row in range(self._table.rowCount()):
            name_item = self._table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            path = self._get_row_path(row)
            ceiling = self._get_row_ceiling(row)
            if name or path:
                result.append({
                    "name": name,
                    "template_path": path,
                    "fader_ceiling_db": ceiling,
                })
        return result

    def _populate_row(self, row: int, name: str, path: str, fader_ceiling_db: float = 6.0) -> None:
        self._table.setItem(row, 0, QTableWidgetItem(name))
        path_container = QWidget()
        h = QHBoxLayout(path_container)
        h.setContentsMargins(2, 2, 2, 2)
        h.setSpacing(4)
        path_edit = QLineEdit(path)
        path_edit.setPlaceholderText("Path to .logicx package")
        path_edit.textChanged.connect(lambda _t: self.templates_changed.emit())
        browse_btn = QPushButton("Browse\u2026")
        browse_btn.setFixedWidth(72)
        browse_btn.clicked.connect(lambda _checked=False, pe=path_edit: self._browse_bundle(pe))
        h.addWidget(path_edit, 1)
        h.addWidget(browse_btn)
        self._table.setCellWidget(row, 1, path_container)

        ceil_spin = QDoubleSpinBox()
        ceil_spin.setRange(0.0, 6.0)
        ceil_spin.setSingleStep(1.0)
        ceil_spin.setDecimals(1)
        ceil_spin.setPrefix("+")
        ceil_spin.setSuffix(" dB")
        ceil_spin.setValue(max(0.0, min(6.0, float(fader_ceiling_db))))
        ceil_spin.valueChanged.connect(lambda _v: self.templates_changed.emit())
        self._table.setCellWidget(row, 2, ceil_spin)

    def _get_row_path(self, row: int) -> str:
        container = self._table.cellWidget(row, 1)
        if container is None:
            return ""
        edit = container.findChild(QLineEdit)
        return edit.text().strip() if edit else ""

    def _get_row_ceiling(self, row: int) -> float:
        spin = self._table.cellWidget(row, 2)
        return round(float(spin.value()), 1) if isinstance(spin, QDoubleSpinBox) else 6.0

    def _browse_bundle(self, path_edit: QLineEdit) -> None:
        if sys.platform == "darwin":
            chosen, _flt = QFileDialog.getOpenFileName(
                self,
                "Select Logic Pro Template (.logicx)",
                path_edit.text(),
                "Logic Pro Projects (*.logicx)",
            )
        else:
            chosen = QFileDialog.getExistingDirectory(
                self,
                "Select Logic Pro Template (.logicx)",
                path_edit.text(),
            )
        if chosen:
            path_edit.setText(chosen)

    def _on_add(self) -> None:
        self._table.blockSignals(True)
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._populate_row(row, "", "", 6.0)
        self._table.blockSignals(False)
        self._table.setCurrentCell(row, 0)
        self.templates_changed.emit()

    def _on_remove(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self.templates_changed.emit()


def build_logic_trim_info_row() -> QWidget:
    """Read-only info row identifying Logic's built-in Apple Utility -> Gain plugin."""
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 2, 0, 2)
    h.setSpacing(8)
    lbl = QLabel("Bus / Slot 1 Trim")
    val = QLabel("Apple Utility \u2192 Gain (built-in \u00b7 Mono & Stereo)")
    val.setStyleSheet("color: #b8b8b8;")
    val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    h.addWidget(lbl)
    h.addStretch(1)
    h.addWidget(val)
    return row


def install_logic_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Enable ``logic_apply_trim_gain`` whenever bus staging or track Slot 1 Trim is active."""
    by_key = dict(widgets)
    mode_combo = by_key.get("logic_gain_mode")
    insert_cb = by_key.get("logic_insert_track_trim")
    apply_cb = by_key.get("logic_apply_trim_gain")
    bus_cb = by_key.get("logic_stage_bus_faders")

    def _sync(*, from_mode: bool = False) -> None:
        mode = str(mode_combo.currentData() or "") if isinstance(mode_combo, QComboBox) else ""
        if from_mode and mode in ("trim_and_fader", "trim_unity") and isinstance(insert_cb, QCheckBox):
            if not insert_cb.isChecked():
                insert_cb.setChecked(True)
        if not isinstance(apply_cb, QCheckBox):
            return
        ins_on = isinstance(insert_cb, QCheckBox) and insert_cb.isChecked()
        bus_on = isinstance(bus_cb, QCheckBox) and bus_cb.isChecked()
        uses_trim = bus_on or ins_on or mode in ("trim_and_fader", "trim_unity")
        _set_param_row_enabled(apply_cb, uses_trim)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _i: _sync(from_mode=True))
    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _c: _sync())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
