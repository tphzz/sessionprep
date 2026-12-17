"""Fender Studio Pro Preferences widgets and control wiring."""

from __future__ import annotations

from collections.abc import Callable
import math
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

from sessionpreplib.daw_processors.studiopro_audit import STUDIOPRO_FADER_MAX_DB

from .protools_prefs import _set_param_row_enabled


class StudioProTemplatesWidget(QWidget):
    """Editable table of Fender Studio Pro ``.song`` mix templates (Name, .song Path, Fader Ceiling)."""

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
        self._table.setHorizontalHeaderLabels(["Name", ".song Template Path", "Fader Ceiling (dB)"])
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
            raw_ceil = tpl.get("fader_ceiling_db", STUDIOPRO_FADER_MAX_DB)
            try:
                ceil_val = STUDIOPRO_FADER_MAX_DB if isinstance(raw_ceil, bool) else float(raw_ceil)
                if not math.isfinite(ceil_val):
                    ceil_val = STUDIOPRO_FADER_MAX_DB
            except (TypeError, ValueError):
                ceil_val = STUDIOPRO_FADER_MAX_DB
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

    def _populate_row(
        self,
        row: int,
        name: str,
        path: str,
        fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB,
    ) -> None:
        self._table.setItem(row, 0, QTableWidgetItem(name))
        path_container = QWidget()
        h = QHBoxLayout(path_container)
        h.setContentsMargins(2, 2, 2, 2)
        h.setSpacing(4)
        path_edit = QLineEdit(path)
        path_edit.setPlaceholderText("Path to .song file")
        path_edit.textChanged.connect(lambda _t: self.templates_changed.emit())
        browse_btn = QPushButton("Browse\u2026")
        browse_btn.setFixedWidth(72)
        browse_btn.clicked.connect(lambda _checked=False, pe=path_edit: self._browse_file(pe))
        h.addWidget(path_edit, 1)
        h.addWidget(browse_btn)
        self._table.setCellWidget(row, 1, path_container)

        ceil_spin = QDoubleSpinBox()
        ceil_spin.setRange(0.0, STUDIOPRO_FADER_MAX_DB)
        ceil_spin.setSingleStep(1.0)
        ceil_spin.setDecimals(1)
        ceil_spin.setPrefix("+")
        ceil_spin.setSuffix(" dB")
        ceil_spin.setValue(max(0.0, min(STUDIOPRO_FADER_MAX_DB, float(fader_ceiling_db))))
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
        return round(float(spin.value()), 1) if isinstance(spin, QDoubleSpinBox) else STUDIOPRO_FADER_MAX_DB

    def _browse_file(self, path_edit: QLineEdit) -> None:
        chosen, _flt = QFileDialog.getOpenFileName(
            self,
            "Select Fender Studio Pro Template (.song)",
            path_edit.text(),
            "Fender Studio Pro Song (*.song);;All Files (*)",
        )
        if chosen:
            path_edit.setText(chosen)

    def _on_add(self) -> None:
        self._table.blockSignals(True)
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._populate_row(row, "", "", STUDIOPRO_FADER_MAX_DB)
        self._table.blockSignals(False)
        self._table.setCurrentCell(row, 0)
        self.templates_changed.emit()

    def _on_remove(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self.templates_changed.emit()


def install_studiopro_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Synchronize Studio Pro gain-mode, track-trim, trim-mechanism, and apply-trim controls."""
    by_key = dict(widgets)
    mode_combo = by_key.get("studiopro_gain_mode")
    insert_cb = by_key.get("studiopro_insert_track_trim")
    trim_combo = by_key.get("studiopro_trim_plugin")
    apply_cb = by_key.get("studiopro_apply_trim_gain")
    bus_cb = by_key.get("studiopro_stage_bus_faders")

    def _sync(*, from_mode: bool = False) -> None:
        mode = str(mode_combo.currentData() or "") if isinstance(mode_combo, QComboBox) else ""
        is_trim_mode = mode in ("trim_and_fader", "trim_unity")
        if isinstance(insert_cb, QCheckBox):
            if is_trim_mode:
                if not insert_cb.isChecked():
                    insert_cb.setChecked(True)
                _set_param_row_enabled(insert_cb, False)
            else:
                _set_param_row_enabled(insert_cb, True)
        ins_on = is_trim_mode or (isinstance(insert_cb, QCheckBox) and insert_cb.isChecked())
        bus_on = isinstance(bus_cb, QCheckBox) and bus_cb.isChecked()
        uses_trim = bus_on or ins_on
        if isinstance(trim_combo, QComboBox):
            _set_param_row_enabled(trim_combo, uses_trim)
        if isinstance(apply_cb, QCheckBox):
            _set_param_row_enabled(apply_cb, uses_trim)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _i: _sync(from_mode=True))
    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _c: _sync())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
