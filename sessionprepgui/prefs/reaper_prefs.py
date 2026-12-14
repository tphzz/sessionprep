"""REAPER Preferences widgets and control wiring."""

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

from .protools_prefs import _set_param_row_enabled


class ReaperTemplatesWidget(QWidget):
    """Editable table of REAPER ``.rpp`` mix templates (Name, .rpp Template Path, Fader Ceiling)."""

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
        self._table.setHorizontalHeaderLabels(["Name", ".rpp Template Path", "Fader Ceiling (dB)"])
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
            raw_ceil = tpl.get("fader_ceiling_db", 12.0)
            try:
                ceil_val = 12.0 if isinstance(raw_ceil, bool) else float(raw_ceil)
                if not math.isfinite(ceil_val):
                    ceil_val = 12.0
            except (TypeError, ValueError):
                ceil_val = 12.0
            self._populate_row(
                row,
                str(tpl.get("name", "")),
                str(tpl.get("template_path", "")),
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

    def _populate_row(self, row: int, name: str, path: str, fader_ceiling_db: float = 12.0) -> None:
        self._table.setItem(row, 0, QTableWidgetItem(name))
        path_container = QWidget()
        h = QHBoxLayout(path_container)
        h.setContentsMargins(2, 2, 2, 2)
        h.setSpacing(4)
        path_edit = QLineEdit(path)
        path_edit.setPlaceholderText("Path to .rpp file")
        path_edit.textChanged.connect(lambda _t: self.templates_changed.emit())
        browse_btn = QPushButton("Browse\u2026")
        browse_btn.setFixedWidth(72)
        browse_btn.clicked.connect(lambda _checked=False, pe=path_edit: self._browse_file(pe))
        h.addWidget(path_edit, 1)
        h.addWidget(browse_btn)
        self._table.setCellWidget(row, 1, path_container)

        ceil_spin = QDoubleSpinBox()
        ceil_spin.setRange(0.0, 24.0)
        ceil_spin.setSingleStep(1.0)
        ceil_spin.setDecimals(1)
        ceil_spin.setPrefix("+")
        ceil_spin.setSuffix(" dB")
        ceil_spin.setValue(max(0.0, min(24.0, float(fader_ceiling_db))))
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
        return round(float(spin.value()), 1) if isinstance(spin, QDoubleSpinBox) else 12.0

    def _browse_file(self, path_edit: QLineEdit) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select REAPER Template (.rpp)",
            path_edit.text(),
            "REAPER Project (*.rpp);;All Files (*)",
        )
        if chosen:
            path_edit.setText(chosen)

    def _on_add(self) -> None:
        self._table.blockSignals(True)
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._populate_row(row, "", "", 12.0)
        self._table.blockSignals(False)
        self._table.setCurrentCell(row, 0)
        self.templates_changed.emit()

    def _on_remove(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self.templates_changed.emit()


def install_reaper_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Disable ``reaper_trim_plugin`` only when both Slot 1 Trim checkboxes are unchecked."""
    by_key = dict(widgets)
    trim_combo = by_key.get("reaper_trim_plugin")
    insert_cb = by_key.get("reaper_insert_track_trim")
    apply_cb = by_key.get("reaper_apply_trim_gain")

    def _sync() -> None:
        if not isinstance(trim_combo, QComboBox):
            return
        ins_on = isinstance(insert_cb, QCheckBox) and insert_cb.isChecked()
        app_on = isinstance(apply_cb, QCheckBox) and apply_cb.isChecked()
        _set_param_row_enabled(trim_combo, ins_on or app_on)

    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _c: _sync())
    if isinstance(apply_cb, QCheckBox):
        apply_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
