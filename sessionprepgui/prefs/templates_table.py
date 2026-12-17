"""Shared editable Mix Templates table used across all DAW Preferences pages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import QEvent, QLocale, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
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

from sessionpreplib.models import ParamSpec

from ..controls import FormBrowseButton, FormDoubleSpinBox
from .param_form import _PARAM_ROW_STYLE, _RowHelpButton, _build_tooltip

_EDITABLE_FLAGS = (
    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable
)


@dataclass(frozen=True)
class TemplateTableSpec:
    """Declarative configuration for one DAW's unified Mix Templates table."""

    help_spec: ParamSpec
    path_placeholder: str
    file_dialog_title: str
    file_dialog_filter: str = "All Files (*)"
    pick_directory_non_macos: bool = False
    fader_min_db: float = 0.0
    fader_max_db: float = 12.0
    fader_default_db: float = 6.0
    path_key: str = "template_path"
    omit_empty_path_key: bool = False
    include_template_group: bool = False
    group_tooltip: str = ""
    start_dir_resolver: Callable[[str, str], str] | None = None
    auto_group_resolver: Callable[[str], str] | None = None


def _coerce_ceiling(raw: Any, *, default: float, lo: float, hi: float) -> float:
    if isinstance(raw, bool):
        val = default
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = default
    if not math.isfinite(val):
        val = default
    return max(lo, min(hi, val))


class DawTemplatesTableWidget(QWidget):
    """Unified Mix Templates table with identical headers, regular header weight, and ``.`` spinboxes."""

    templates_changed = Signal()

    def __init__(self, spec: TemplateTableSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec = spec
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)

        header_row = self._build_header_row()
        layout.addWidget(header_row)

        self._table = self._build_table()
        layout.addWidget(self._table, 1)
        layout.addLayout(self._build_button_row())
        self._table.currentCellChanged.connect(lambda *_a: self._sync_remove_button())
        self._table.itemSelectionChanged.connect(self._sync_remove_button)
        self._sync_remove_button()

    def _build_header_row(self) -> QFrame:
        header_row = QFrame(self)
        header_row.setObjectName("paramRowContainer")
        header_row.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        header_row.setProperty("selectedRow", False)
        header_row.setStyleSheet(_PARAM_ROW_STYLE)
        hdr_lay = QHBoxLayout(header_row)
        hdr_lay.setContentsMargins(6, 4, 6, 4)
        hdr_lay.setSpacing(6)
        title_lbl = QLabel("<b>Mix Templates</b>", header_row)
        title_lbl.setStyleSheet("background: transparent;")
        help_btn = _RowHelpButton(self._spec.help_spec, header_row)
        tip = _build_tooltip(self._spec.help_spec)
        header_row.setToolTip(tip)
        title_lbl.setToolTip(tip)
        hdr_lay.addWidget(title_lbl, 0)
        hdr_lay.addWidget(help_btn, 0)
        hdr_lay.addStretch(1)

        self._param_spec = self._spec.help_spec
        self._param_row_container = header_row
        self._param_row_widgets = (title_lbl,)
        self._param_help_button = help_btn
        return header_row

    def _build_table(self) -> QTableWidget:
        table = QTableWidget()
        table.setProperty("formCellEditors", True)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        headers = ["Name", "Template Path", "Fader Ceiling (dB)"]
        if self._spec.include_template_group:
            headers.append("Template Group")
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        gh = table.horizontalHeader()
        gh.setHighlightSections(False)
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        gh.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(0, 180)
        gh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        gh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(2, 120)
        if self._spec.include_template_group:
            gh.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
            gh.resizeSection(3, 130)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setMinimumHeight(88)
        table.setMaximumHeight(160)
        table.cellChanged.connect(lambda _r, _c: self.templates_changed.emit())
        return table

    def _build_button_row(self) -> QHBoxLayout:
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self._add_btn = QPushButton("Add")
        self._add_btn.clicked.connect(self._on_add)
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.clicked.connect(self._on_remove)
        btn_row.addWidget(self._add_btn)
        btn_row.addWidget(self._remove_btn)
        btn_row.addStretch(1)
        return btn_row

    def set_templates(self, templates: list[dict[str, Any]]) -> None:
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._table.setRowCount(len(templates))
        for row, tpl in enumerate(templates):
            if not isinstance(tpl, dict):
                tpl = {}
            name = str(tpl.get("name", "") or "").strip()
            raw_path = tpl.get(self._spec.path_key) or tpl.get("template_path") or tpl.get("path") or ""
            path = str(raw_path).strip()
            ceil_val = _coerce_ceiling(
                tpl.get("fader_ceiling_db", self._spec.fader_default_db),
                default=self._spec.fader_default_db,
                lo=self._spec.fader_min_db,
                hi=self._spec.fader_max_db,
            )
            group = str(tpl.get("group", "") or "").strip()
            self._populate_row(row, name, path, ceil_val, group)
        self._table.blockSignals(False)
        self._sync_remove_button()

    def get_templates(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for row in range(self._table.rowCount()):
            name_item = self._table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            path = self._get_row_path(row)
            ceiling = self._get_row_ceiling(row)
            group = self._get_row_group(row) if self._spec.include_template_group else ""
            if not (name or path or group):
                continue
            entry: dict[str, Any] = {"name": name, "fader_ceiling_db": ceiling}
            if path or not self._spec.omit_empty_path_key:
                entry[self._spec.path_key] = path
            if self._spec.include_template_group:
                entry["group"] = group
            result.append(entry)
        return result

    def _populate_row(
        self,
        row: int,
        name: str,
        path: str,
        fader_ceiling_db: float,
        group: str = "",
    ) -> None:
        name_item = QTableWidgetItem(name)
        name_item.setFlags(_EDITABLE_FLAGS)
        self._table.setItem(row, 0, name_item)

        path_container = QWidget()
        h = QHBoxLayout(path_container)
        h.setContentsMargins(2, 0, 2, 0)
        h.setSpacing(4)
        path_edit = QLineEdit(path)
        path_edit.setPlaceholderText(self._spec.path_placeholder)
        path_edit.textChanged.connect(lambda _t: self.templates_changed.emit())
        path_edit.installEventFilter(self)
        browse_btn = FormBrowseButton()
        browse_btn.installEventFilter(self)
        browse_btn.clicked.connect(
            lambda _checked=False, pe=path_edit: self._browse_for_edit(pe),
        )
        h.addWidget(path_edit, 1)
        h.addWidget(browse_btn)
        self._table.setCellWidget(row, 1, path_container)

        ceil_spin = FormDoubleSpinBox()
        ceil_spin.setLocale(QLocale.c())
        ceil_spin.setRange(self._spec.fader_min_db, self._spec.fader_max_db)
        ceil_spin.setSingleStep(1.0)
        ceil_spin.setDecimals(1)
        ceil_spin.setPrefix("+")
        ceil_spin.setSuffix(" dB")
        ceil_spin.setValue(max(self._spec.fader_min_db, min(self._spec.fader_max_db, float(fader_ceiling_db))))
        ceil_spin.valueChanged.connect(lambda _v: self.templates_changed.emit())
        ceil_spin.installEventFilter(self)
        if ceil_spin.lineEdit() is not None:
            ceil_spin.lineEdit().installEventFilter(self)
        ceil_cell = QWidget()
        ceil_lay = QHBoxLayout(ceil_cell)
        ceil_lay.setContentsMargins(0, 0, 0, 0)
        ceil_lay.addWidget(ceil_spin, 1, Qt.AlignmentFlag.AlignVCenter)
        self._table.setCellWidget(row, 2, ceil_cell)

        if self._spec.include_template_group:
            grp_item = QTableWidgetItem(group)
            grp_item.setFlags(_EDITABLE_FLAGS)
            if self._spec.group_tooltip:
                grp_item.setToolTip(self._spec.group_tooltip)
            self._table.setItem(row, 3, grp_item)

    def _row_for_path_edit(self, path_edit: QLineEdit) -> int:
        for row in range(self._table.rowCount()):
            container = self._table.cellWidget(row, 1)
            if container is not None and container.findChild(QLineEdit) is path_edit:
                return row
        return -1

    def _get_row_path(self, row: int) -> str:
        container = self._table.cellWidget(row, 1)
        if container is None:
            return ""
        edit = container.findChild(QLineEdit)
        return edit.text().strip() if edit else ""

    def _get_row_ceiling(self, row: int) -> float:
        cell = self._table.cellWidget(row, 2)
        spin = cell if isinstance(cell, QDoubleSpinBox) else (
            cell.findChild(QDoubleSpinBox) if cell is not None else None
        )
        return (
            round(float(spin.value()), 1)
            if isinstance(spin, QDoubleSpinBox)
            else self._spec.fader_default_db
        )

    def _get_row_group(self, row: int) -> str:
        item = self._table.item(row, 3)
        return item.text().strip() if item else ""

    def _browse_for_edit(self, path_edit: QLineEdit) -> None:
        row = self._row_for_path_edit(path_edit)
        current = path_edit.text().strip()
        group = self._get_row_group(row) if (row >= 0 and self._spec.include_template_group) else ""
        start = (
            self._spec.start_dir_resolver(current, group)
            if self._spec.start_dir_resolver is not None
            else current
        )
        if self._spec.pick_directory_non_macos and sys.platform != "darwin":
            chosen = QFileDialog.getExistingDirectory(self, self._spec.file_dialog_title, start)
        else:
            chosen, _flt = QFileDialog.getOpenFileName(
                self, self._spec.file_dialog_title, start, self._spec.file_dialog_filter,
            )
        if not chosen:
            return
        path_edit.setText(chosen)
        if row >= 0:
            self._autofill_from_chosen_path(row, chosen)

    def _autofill_from_chosen_path(self, row: int, chosen: str) -> None:
        changed = False
        self._table.blockSignals(True)
        name_item = self._table.item(row, 0)
        if name_item is None or not name_item.text().strip():
            stem = Path(chosen).stem.strip()
            if stem:
                item = QTableWidgetItem(stem)
                item.setFlags(_EDITABLE_FLAGS)
                self._table.setItem(row, 0, item)
                changed = True
        if self._spec.include_template_group and self._spec.auto_group_resolver is not None:
            grp_item = self._table.item(row, 3)
            if grp_item is None or not grp_item.text().strip():
                inferred = self._spec.auto_group_resolver(chosen).strip()
                if inferred:
                    g_item = QTableWidgetItem(inferred)
                    g_item.setFlags(_EDITABLE_FLAGS)
                    if self._spec.group_tooltip:
                        g_item.setToolTip(self._spec.group_tooltip)
                    self._table.setItem(row, 3, g_item)
                    changed = True
        self._table.blockSignals(False)
        if changed:
            self.templates_changed.emit()

    def _row_col_for_widget(self, widget: QObject | None) -> tuple[int, int]:
        if not isinstance(widget, QWidget):
            return -1, -1
        for row in range(self._table.rowCount()):
            for col in (1, 2):
                cell = self._table.cellWidget(row, col)
                if cell is not None and (cell is widget or cell.isAncestorOf(widget)):
                    return row, col
        return -1, -1

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.FocusIn, QEvent.Type.MouseButtonPress):
            row, col = self._row_col_for_widget(obj)
            if row >= 0 and self._table.currentRow() != row:
                self._table.setCurrentCell(row, col)
        return super().eventFilter(obj, event)

    def _sync_remove_button(self) -> None:
        self._remove_btn.setEnabled(self._table.rowCount() > 0 and self._table.currentRow() >= 0)

    def _on_add(self) -> None:
        self._table.blockSignals(True)
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._populate_row(row, "", "", self._spec.fader_default_db, "")
        self._table.blockSignals(False)
        self._table.setCurrentCell(row, 0)
        self._sync_remove_button()
        self.templates_changed.emit()

    def _on_remove(self) -> None:
        focused_row, _col = self._row_col_for_widget(QApplication.focusWidget())
        row = focused_row if focused_row >= 0 else self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self._sync_remove_button()
            self.templates_changed.emit()
