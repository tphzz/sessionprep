"""SessionPrep-specific preference widgets and config-page builders.

Depends on sessionpreplib.  Not portable to other apps as-is.
"""

from __future__ import annotations

import re
from typing import Any, Protocol
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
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
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.strip_silence import default_group_strip_silence

from ..controls import FormBrowseButton, FormDoubleSpinBox
from ..widgets import ColorPickerButton

from .param_form import (
    SETTINGS_PAGE_MARGIN,
    _build_param_page,
    _read_widget,
    _set_widget_value,
)
from .protools_prefs import (
    ProToolsTemplatesWidget,
    _set_param_row_enabled,
    install_protools_mode_wiring,
    install_protools_strip_silence_wiring,
    install_protools_trim_plugin_wiring,
    install_strip_silence_wiring,
)
from .cubase_prefs import CubaseTemplatesWidget, build_cubase_trim_info_row, install_cubase_trim_wiring
from .logic_prefs import LogicTemplatesWidget, build_logic_trim_info_row, install_logic_trim_wiring
from .reaper_prefs import ReaperTemplatesWidget, install_reaper_trim_wiring
from .studiopro_prefs import StudioProTemplatesWidget, install_studiopro_trim_wiring
from .signal_chain_preview import (
    build_cubase_signal_chain_preview,
    build_dawproject_signal_chain_preview,
    build_logic_signal_chain_preview,
    build_reaper_signal_chain_preview,
    build_studiopro_signal_chain_preview,
)


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

# Returns (color_names, argb_lookup_by_name).
ColorProvider = Callable[[], tuple[list[str], Callable[[str], str | None]]]


class TemplateEditorWidget(Protocol):
    """Protocol shared by DAW template list editor widgets."""

    def set_templates(self, templates: list[dict[str, Any]]) -> None: ...
    def get_templates(self) -> list[dict[str, Any]]: ...


# ---------------------------------------------------------------------------
# GroupsTableWidget
# ---------------------------------------------------------------------------

class GroupsTableWidget(QWidget):
    """Reusable widget for editing a list of track groups.

    The *color_provider* callable must return
    ``(color_names, argb_lookup)`` where *color_names* is a list of
    available color names and *argb_lookup* maps a name to an ARGB hex
    string (or ``None``).
    """

    groups_changed = Signal()

    def __init__(self, color_provider: ColorProvider,
                 all_colors_provider: Callable[[], list[dict[str, str]]] | None = None,
                 parent=None):
        super().__init__(parent)
        self._color_provider = color_provider
        self._all_colors_provider = all_colors_provider
        self._init_ui()

    # ── UI setup ──────────────────────────────────────────────────────

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._table = QTableWidget()
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels(
            ["Name", "Color", "Gain-Linked", "Strip Silence", "DAW Target",
             "Match", "Match Pattern"])
        strip_hdr = self._table.horizontalHeaderItem(3)
        if strip_hdr is not None:
            strip_hdr.setToolTip(
                "Opt this group in to Strip Silence (Pro Tools & DAWproject) when scope is 'Opt-in by group'. "
                "Built-in presets enable spot mics/vocals conservatively; newly added groups start checked."
            )
        vh = self._table.verticalHeader()
        vh.setSectionsMovable(True)
        vh.sectionMoved.connect(self._on_row_moved)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        gh = self._table.horizontalHeader()
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        gh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        gh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(1, 160)
        gh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(2, 80)
        gh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(3, 88)
        gh.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(4, 130)
        gh.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(5, 108)
        gh.setSectionResizeMode(6, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(6, 190)
        self._table.cellChanged.connect(self._on_cell_changed)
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
        az_btn = QPushButton("Sort A\u2192Z")
        az_btn.clicked.connect(self._on_sort_az)
        btn_row.addWidget(az_btn)
        layout.addLayout(btn_row)

    # ── Public API ────────────────────────────────────────────────────

    def set_groups(self, groups: list[dict]):
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._table.setRowCount(len(groups))
        for row, g in enumerate(groups):
            name = g.get("name", "")
            strip_on = (
                bool(g["strip_silence"])
                if "strip_silence" in g
                else default_group_strip_silence(str(name), is_new_group=False)
            )
            self._set_row(
                row, name, g.get("color", ""),
                g.get("gain_linked", False), g.get("daw_target", ""),
                g.get("match_method", "contains"),
                g.get("match_pattern", ""),
                strip_silence=strip_on,
            )
        self._table.blockSignals(False)

    def get_groups(self) -> list[dict]:
        return self._read_groups()

    @property
    def table(self) -> QTableWidget:
        return self._table

    def apply_filter(self, query: str) -> int:
        """Filter visible group rows by name, color, DAW target, or match pattern."""
        q = query.strip().lower()
        matches = 0
        for row in range(self._table.rowCount()):
            name_item = self._table.item(row, 0)
            color_picker = self._table.cellWidget(row, 1)
            daw_item = self._table.item(row, 4)
            match_combo = self._table.cellWidget(row, 5)
            pattern_item = self._table.item(row, 6)
            haystack = " ".join(
                [
                    name_item.text() if name_item else "",
                    color_picker.currentColor() if hasattr(color_picker, "currentColor") else "",
                    daw_item.text() if daw_item else "",
                    match_combo.currentText() if isinstance(match_combo, QComboBox) else "",
                    pattern_item.text() if pattern_item else "",
                ]
            ).lower()
            matched = not q or q in haystack
            self._table.setRowHidden(row, not matched)
            if matched:
                matches += 1
        return matches

    # ── Row helpers ───────────────────────────────────────────────────

    def _make_centered_checkbox(self, checked: bool, accessible_name: str) -> QWidget:
        chk = QCheckBox()
        chk.setChecked(checked)
        chk.setAccessibleName(accessible_name)
        chk.toggled.connect(lambda *_: self.groups_changed.emit())
        container = QWidget()
        lay = QHBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(chk)
        return container

    def _set_row(self, row: int, name: str, color: str,
                 gain_linked: bool, daw_target: str = "",
                 match_method: str = "contains",
                 match_pattern: str = "",
                 *,
                 strip_silence: bool = False):
        # pylint: disable=too-many-positional-arguments
        self._table.setItem(row, 0, QTableWidgetItem(name))

        if self._all_colors_provider:
            colors = self._all_colors_provider()
        else:
            color_names, argb_lookup = self._color_provider()
            colors = [{"name": cn, "argb": argb_lookup(cn) or "#ff888888"}
                      for cn in color_names]
        color_picker = ColorPickerButton(colors, self._table)
        color_picker.setCurrentColor(color)
        color_picker.colorChanged.connect(lambda *_: self.groups_changed.emit())
        self._table.setCellWidget(row, 1, color_picker)

        self._table.setCellWidget(row, 2, self._make_centered_checkbox(gain_linked, f"Gain-Linked for {name}"))
        self._table.setCellWidget(row, 3, self._make_centered_checkbox(strip_silence, f"Strip Silence for {name}"))
        self._table.setItem(row, 4, QTableWidgetItem(daw_target))

        match_combo = QComboBox()
        match_combo.addItems(["contains", "regex"])
        mi = match_combo.findText(match_method)
        if mi >= 0:
            match_combo.setCurrentIndex(mi)
        match_combo.currentTextChanged.connect(
            lambda _text, combo=match_combo: self._validate_pattern_for_combo(combo))
        match_combo.currentTextChanged.connect(
            lambda *_: self.groups_changed.emit())
        self._table.setCellWidget(row, 5, match_combo)

        self._table.setItem(row, 6, QTableWidgetItem(match_pattern))
        self._validate_pattern_cell(row)

    def _validate_pattern_for_combo(self, combo: QWidget) -> None:
        for row in range(self._table.rowCount()):
            if self._table.cellWidget(row, 5) is combo:
                self._validate_pattern_cell(row)
                return

    def _read_row_dict(self, row: int) -> dict | None:
        name_item = self._table.item(row, 0)
        if not name_item:
            return None
        name = name_item.text().strip()
        if not name:
            return None
        color_picker = self._table.cellWidget(row, 1)
        color = color_picker.currentColor() if color_picker else ""
        gl_c = self._table.cellWidget(row, 2)
        gl_chk = gl_c.findChild(QCheckBox) if gl_c else None
        ss_c = self._table.cellWidget(row, 3)
        ss_chk = ss_c.findChild(QCheckBox) if ss_c else None
        daw_item = self._table.item(row, 4)
        match_combo = self._table.cellWidget(row, 5)
        pattern_item = self._table.item(row, 6)
        return {
            "name": name,
            "color": color,
            "gain_linked": gl_chk.isChecked() if gl_chk else False,
            "strip_silence": ss_chk.isChecked() if ss_chk else False,
            "daw_target": daw_item.text().strip() if daw_item else "",
            "match_method": match_combo.currentText() if match_combo else "contains",
            "match_pattern": pattern_item.text().strip() if pattern_item else "",
        }

    def _read_groups(self) -> list[dict]:
        return [g for r in range(self._table.rowCount()) if (g := self._read_row_dict(r)) is not None]

    def _read_groups_visual_order(self) -> list[dict]:
        vh = self._table.verticalHeader()
        visual_to_logical = sorted(range(self._table.rowCount()), key=vh.visualIndex)
        return [g for logical in visual_to_logical if (g := self._read_row_dict(logical)) is not None]

    # ── Live color refresh ────────────────────────────────────────────

    def refresh_colors(self):
        """Rebuild all ColorPickerButton widgets with fresh color data."""
        if self._all_colors_provider:
            colors = self._all_colors_provider()
        else:
            color_names, argb_lookup = self._color_provider()
            colors = [{"name": cn, "argb": argb_lookup(cn) or "#ff888888"}
                      for cn in color_names]
        # Build lookup maps for resolving stale names
        new_names = {c["name"] for c in colors if c["name"]}
        argb_to_name = {c.get("argb", ""): c["name"]
                        for c in colors if c["name"]}
        for row in range(self._table.rowCount()):
            old_picker = self._table.cellWidget(row, 1)
            current = old_picker.currentColor() if old_picker else ""
            # If the assigned name no longer exists, try ARGB fallback
            if current and current not in new_names and old_picker:
                old_argb = old_picker._argb_map.get(current)
                if old_argb and old_argb in argb_to_name:
                    current = argb_to_name[old_argb]
                else:
                    current = ""
            new_picker = ColorPickerButton(colors, self._table)
            new_picker.setCurrentColor(current)
            new_picker.colorChanged.connect(lambda *_: self.groups_changed.emit())
            self._table.setCellWidget(row, 1, new_picker)

    # ── Name dedup ────────────────────────────────────────────────────

    @staticmethod
    def _group_names_in_table(table: QTableWidget,
                              exclude_row: int = -1) -> set[str]:
        names: set[str] = set()
        for r in range(table.rowCount()):
            if r == exclude_row:
                continue
            item = table.item(r, 0)
            if item:
                n = item.text().strip()
                if n:
                    names.add(n)
        return names

    def _unique_name(self, base: str = "New Group") -> str:
        existing = self._group_names_in_table(self._table)
        if base not in existing:
            return base
        n = 2
        while f"{base} {n}" in existing:
            n += 1
        return f"{base} {n}"

    def _on_cell_changed(self, row: int, col: int):
        if col == 0:
            item = self._table.item(row, 0)
            if not item:
                return
            name = item.text().strip()
            others = self._group_names_in_table(self._table, exclude_row=row)
            if name in others:
                self._table.blockSignals(True)
                item.setText(self._unique_name(name))
                self._table.blockSignals(False)
        elif col == 6:
            self._validate_pattern_cell(row)
        self.groups_changed.emit()

    def _validate_pattern_cell(self, row: int):
        match_combo = self._table.cellWidget(row, 5)
        pattern_item = self._table.item(row, 6)
        if not pattern_item:
            return
        method = match_combo.currentText() if match_combo else "contains"
        pattern = pattern_item.text().strip()
        if method == "regex" and pattern:
            try:
                re.compile(pattern)
                pattern_item.setForeground(QColor("#4ec94e"))
                pattern_item.setToolTip("")
            except re.error as e:
                pattern_item.setForeground(QColor("#e05050"))
                pattern_item.setToolTip(f"Invalid regex: {e}")
        else:
            pattern_item.setForeground(QColor("#cccccc"))
            pattern_item.setToolTip("")

    # ── Row operations ────────────────────────────────────────────────

    def _on_add(self):
        row = self._table.rowCount()
        self._table.insertRow(row)
        color_names, _ = self._color_provider()
        default_color = color_names[0] if color_names else ""
        name = self._unique_name()
        self._set_row(
            row, name, default_color, False,
            strip_silence=default_group_strip_silence(name, is_new_group=True),
        )
        self._table.scrollToBottom()
        self._table.editItem(self._table.item(row, 0))
        self.groups_changed.emit()

    def _on_remove(self):
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self.groups_changed.emit()

    def _on_row_moved(self, logical: int, old_visual: int, new_visual: int):
        vh = self._table.verticalHeader()
        ordered = self._read_groups_visual_order()
        vh.blockSignals(True)
        self._table.blockSignals(True)
        for i in range(self._table.rowCount()):
            vh.moveSection(vh.visualIndex(i), i)
        self._table.setRowCount(0)
        self._table.setRowCount(len(ordered))
        for row, entry in enumerate(ordered):
            self._set_row(
                row, entry["name"], entry["color"],
                entry["gain_linked"], entry.get("daw_target", ""),
                entry.get("match_method", "contains"),
                entry.get("match_pattern", ""),
                strip_silence=bool(entry.get("strip_silence", False)),
            )
        self._table.blockSignals(False)
        vh.blockSignals(False)
        self.groups_changed.emit()

    def _on_sort_az(self):
        groups = self._read_groups()
        groups.sort(key=lambda g: g["name"].lower())
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._table.setRowCount(len(groups))
        for row, entry in enumerate(groups):
            self._set_row(
                row, entry["name"], entry["color"],
                entry["gain_linked"], entry.get("daw_target", ""),
                entry.get("match_method", "contains"),
                entry.get("match_pattern", ""),
                strip_silence=bool(entry.get("strip_silence", False)),
            )
        self._table.blockSignals(False)
        self.groups_changed.emit()


# ---------------------------------------------------------------------------
# DawProjectTemplatesWidget
# ---------------------------------------------------------------------------

class DawProjectTemplatesWidget(QWidget):
    """Editable table of DAWProject mix templates."""

    templates_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(QLabel("<b>Mix Templates</b>"))

        self._table = QTableWidget()
        self._table.setProperty("formCellEditors", True)
        self._table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels(
            ["Name", "Template Path", "Fader Ceiling (dB)"])
        gh = self._table.horizontalHeader()
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        gh.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(0, 180)
        gh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        gh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        gh.resizeSection(2, 120)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.cellChanged.connect(lambda r, c: self.templates_changed.emit())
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

    def set_templates(self, templates: list[dict]):
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._table.setRowCount(len(templates))
        for row, tpl in enumerate(templates):
            self._set_row(
                row, tpl.get("name", ""),
                tpl.get("template_path", ""),
                float(tpl.get("fader_ceiling_db", 6.0)))
        self._table.blockSignals(False)

    def get_templates(self) -> list[dict]:
        templates: list[dict] = []
        for row in range(self._table.rowCount()):
            name_item = self._table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            path = ""
            path_container = self._table.cellWidget(row, 1)
            if path_container:
                le = path_container.findChild(QLineEdit)
                if le:
                    path = le.text().strip()
            ceiling_cell = self._table.cellWidget(row, 2)
            ceiling_widget = ceiling_cell.findChild(QDoubleSpinBox) if ceiling_cell else None
            ceiling = ceiling_widget.value() if ceiling_widget else 24.0
            if name or path:
                templates.append({
                    "name": name,
                    "template_path": path,
                    "fader_ceiling_db": ceiling,
                })
        return templates

    def _set_row(self, row: int, name: str, template_path: str,
                 fader_ceiling_db: float = 6.0):
        self._table.setItem(row, 0, QTableWidgetItem(name))

        path_container = QWidget()
        path_layout = QHBoxLayout(path_container)
        path_layout.setContentsMargins(2, 0, 2, 0)
        path_layout.setSpacing(4)
        path_edit = QLineEdit(template_path)
        path_edit.setPlaceholderText("Path to .dawproject file")
        path_edit.textChanged.connect(lambda *_: self.templates_changed.emit())
        path_layout.addWidget(path_edit, 1)
        browse_btn = FormBrowseButton()
        browse_btn.clicked.connect(
            lambda _checked=False, le=path_edit: self._browse_template(le))
        path_layout.addWidget(browse_btn)
        self._table.setCellWidget(row, 1, path_container)

        ceiling_spin = FormDoubleSpinBox()
        ceiling_spin.setRange(0.0, 48.0)
        ceiling_spin.setDecimals(1)
        ceiling_spin.setSuffix(" dB")
        ceiling_spin.setValue(fader_ceiling_db)
        ceiling_spin.valueChanged.connect(lambda *_: self.templates_changed.emit())
        ceiling_cell = QWidget()
        ceiling_layout = QHBoxLayout(ceiling_cell)
        ceiling_layout.setContentsMargins(0, 0, 0, 0)
        ceiling_layout.addWidget(ceiling_spin, 1, Qt.AlignmentFlag.AlignVCenter)
        self._table.setCellWidget(row, 2, ceiling_cell)

    def _browse_template(self, line_edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select DAWProject Template",
            line_edit.text(),
            "DAWProject Files (*.dawproject);;All Files (*)")
        if path:
            line_edit.setText(path)
            self.templates_changed.emit()

    def _on_add(self):
        row = self._table.rowCount()
        self._table.setRowCount(row + 1)
        self._set_row(row, "", "", 6.0)
        self.templates_changed.emit()

    def _on_remove(self):
        row = self._table.currentRow()
        if row < 0:
            return
        self._table.removeRow(row)
        self.templates_changed.emit()


# ProToolsTemplatesWidget is implemented in .protools_prefs and re-exported above.


# ---------------------------------------------------------------------------
# Shared config page builder / loader / reader
# ---------------------------------------------------------------------------

def _config_section_values(preset: dict[str, Any], section: str) -> dict[str, Any]:
    if section == "_presentation":
        section = "presentation"
    category, _, component = section.partition(".")
    values = preset.get(category, {})
    return values.get(component, {}) if component else values


def _make_section_placeholder(message: str) -> QWidget:
    placeholder = QWidget()
    layout = QVBoxLayout(placeholder)
    layout.setContentsMargins(*(SETTINGS_PAGE_MARGIN,) * 4)
    layout.addWidget(QLabel(message))
    layout.addStretch()
    return placeholder


def _register_processor_pages(tree, build_page, register_page, repair_params) -> None:
    from sessionpreplib.processors import default_processors

    proc_parent = QTreeWidgetItem(tree, ["Processors"])
    proc_parent.setFont(0, QFont("", -1, QFont.Weight.Bold))
    register_page(
        proc_parent,
        _make_section_placeholder("Select a processor from the tree to configure."),
        "_processors",
    )
    for proc in default_processors():
        params = proc.config_params()
        if not params:
            continue
        child = QTreeWidgetItem(proc_parent, [proc.name])
        register_page(child, build_page(f"processors.{proc.id}", params), f"processors.{proc.id}")

    repair_item = QTreeWidgetItem(proc_parent, ["Corrective processing"])
    repairs = build_page("processors.corrective", repair_params)
    register_page(repair_item, repairs, "processors.corrective")


def install_stereo_compat_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Gate Stereo Compatibility windowed and low-end controls on their enabling checkboxes."""
    by_key = dict(widgets)
    win_cb = by_key.get("corr_windowed")
    low_cb = by_key.get("corr_low_end_enabled")
    windowed_keys = ("corr_window_ms", "corr_max_regions", "corr_low_end_enabled")
    low_end_keys = ("corr_low_end_hz", "corr_low_end_warn", "corr_low_end_mono_loss_db")

    def apply_state() -> None:
        win_on = not isinstance(win_cb, QCheckBox) or win_cb.isChecked()
        low_on = win_on and (not isinstance(low_cb, QCheckBox) or low_cb.isChecked())
        for key in windowed_keys:
            if (widget := by_key.get(key)) is not None:
                _set_param_row_enabled(widget, win_on)
        for key in low_end_keys:
            if (widget := by_key.get(key)) is not None:
                _set_param_row_enabled(widget, low_on)

    if isinstance(win_cb, QCheckBox):
        win_cb.toggled.connect(lambda _checked: apply_state())
    if isinstance(low_cb, QCheckBox):
        low_cb.toggled.connect(lambda _checked: apply_state())
    apply_state()
    return apply_state


def install_dawproject_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Disable ``dawproject_trim_plugin`` only when both Slot 1 Trim checkboxes are unchecked."""
    by_key = dict(widgets)
    trim_combo = by_key.get("dawproject_trim_plugin")
    insert_cb = by_key.get("dawproject_insert_track_trim")
    apply_cb = by_key.get("dawproject_apply_trim_gain")
    if trim_combo is None:
        return lambda: None

    def apply_state() -> None:
        enabled = bool(
            (isinstance(insert_cb, QCheckBox) and insert_cb.isChecked())
            or (isinstance(apply_cb, QCheckBox) and apply_cb.isChecked())
        )
        _set_param_row_enabled(trim_combo, enabled)

    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _checked: apply_state())
    if isinstance(apply_cb, QCheckBox):
        apply_cb.toggled.connect(lambda _checked: apply_state())
    apply_state()
    return apply_state


def _register_daw_pages(
    tree,
    preset: dict[str, Any],
    widgets_dict: dict,
    build_page,
    register_page,
) -> dict[str, TemplateEditorWidget]:
    from sessionpreplib.daw_processors import default_daw_processors

    daw_custom_widgets: dict[str, TemplateEditorWidget] = {}
    daw_parent = QTreeWidgetItem(tree, ["DAW Processors"])
    daw_parent.setFont(0, QFont("", -1, QFont.Weight.Bold))
    register_page(
        daw_parent,
        _make_section_placeholder("Select a DAW processor from the tree to configure."),
        "_daw_processors",
    )
    dp_sections = preset.get("daw_processors", {})
    for dp in default_daw_processors():
        params = dp.config_params()
        if not params:
            continue
        child = QTreeWidgetItem(daw_parent, [dp.name])
        section_key = f"daw_processors.{dp.id}"
        pg = build_page(section_key, params)
        if dp.id == "dawproject":
            tpl_widget = DawProjectTemplatesWidget()
            tpl_widget.set_templates(dp_sections.get(dp.id, {}).get("dawproject_templates", []))
            daw_custom_widgets["dawproject"] = tpl_widget
            cards = getattr(pg, "_section_cards", {})
            general_card = cards.get("General & Mix Templates")
            if general_card is not None:
                general_card.add_extra_widget(tpl_widget)
            else:
                pg.layout().insertWidget(pg.layout().count() - 1, tpl_widget)
            dp_widgets = widgets_dict.get(section_key, [])
            install_dawproject_trim_wiring(dp_widgets)
            install_strip_silence_wiring(pg, dp_widgets, prefix="dawproject_strip_")
            dp_preview = build_dawproject_signal_chain_preview(dp_widgets)
            gain_card = cards.get("Gain Staging & Slot 1 VST3 Trim")
            if gain_card is not None:
                gain_card.add_extra_widget(dp_preview)
            pg._signal_chain_preview = dp_preview
        elif dp.id == "protools":
            pt_widget = ProToolsTemplatesWidget()
            pt_widget.set_templates(dp_sections.get(dp.id, {}).get("protools_templates", []))
            daw_custom_widgets["protools"] = pt_widget
            pt_widgets = widgets_dict.get(section_key, [])
            install_protools_mode_wiring(pg, pt_widgets, pt_widget)
            install_protools_strip_silence_wiring(pg, pt_widgets)
            install_protools_trim_plugin_wiring(pg, pt_widgets)
        elif dp.id == "reaper":
            daw_custom_widgets["reaper"] = _attach_reaper_prefs_widgets(
                pg, dp_sections.get(dp.id, {}), widgets_dict.get(section_key, [])
            )
        elif dp.id == "logic":
            daw_custom_widgets["logic"] = _attach_logic_prefs_widgets(
                pg, dp_sections.get(dp.id, {}), widgets_dict.get(section_key, [])
            )
        elif dp.id == "studiopro":
            daw_custom_widgets["studiopro"] = _attach_studiopro_prefs_widgets(
                pg, dp_sections.get(dp.id, {}), widgets_dict.get(section_key, [])
            )
        elif dp.id == "cubase":
            daw_custom_widgets["cubase"] = _attach_cubase_prefs_widgets(
                pg, dp_sections.get(dp.id, {}), widgets_dict.get(section_key, [])
            )
        register_page(child, pg, section_key)
    return daw_custom_widgets


def _attach_reaper_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    rp_widgets: list[tuple[str, QWidget]],
) -> ReaperTemplatesWidget:
    rp_widget = ReaperTemplatesWidget()
    rp_widget.set_templates(section_cfg.get("reaper_templates", []))
    cards = getattr(pg, "_section_cards", {})
    general_card = cards.get("General & Mix Templates")
    if general_card is not None:
        general_card.add_extra_widget(rp_widget)
    else:
        pg_layout = pg.layout()
        if isinstance(pg_layout, QVBoxLayout):
            pg_layout.insertWidget(pg_layout.count() - 1, rp_widget)
    install_reaper_trim_wiring(rp_widgets)
    install_strip_silence_wiring(pg, rp_widgets, prefix="reaper_strip_")
    rp_preview = build_reaper_signal_chain_preview(rp_widgets)
    gain_card = cards.get("Gain Staging & Slot 1 Trim (JSFX / VST3)")
    if gain_card is not None:
        gain_card.add_extra_widget(rp_preview)
    pg._signal_chain_preview = rp_preview  # type: ignore[attr-defined]
    return rp_widget


def _attach_logic_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    lp_widgets: list[tuple[str, QWidget]],
) -> LogicTemplatesWidget:
    lp_widget = LogicTemplatesWidget()
    lp_widget.set_templates(section_cfg.get("logic_templates", []))
    cards = getattr(pg, "_section_cards", {})
    general_card = cards.get("General & Mix Templates")
    if general_card is not None:
        general_card.add_extra_widget(lp_widget)
    else:
        pg_layout = pg.layout()
        if isinstance(pg_layout, QVBoxLayout):
            pg_layout.insertWidget(pg_layout.count() - 1, lp_widget)
    install_logic_trim_wiring(lp_widgets)
    install_strip_silence_wiring(pg, lp_widgets, prefix="logic_strip_")
    lp_preview = build_logic_signal_chain_preview(lp_widgets)
    gain_card = cards.get("Gain Staging & Slot 1 Trim (Apple Utility \u2192 Gain)")
    if gain_card is not None:
        gain_card.add_extra_widget(build_logic_trim_info_row())
        gain_card.add_extra_widget(lp_preview)
    pg._signal_chain_preview = lp_preview  # type: ignore[attr-defined]
    return lp_widget


def _attach_studiopro_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    sp_widgets: list[tuple[str, QWidget]],
) -> StudioProTemplatesWidget:
    sp_widget = StudioProTemplatesWidget()
    sp_widget.set_templates(section_cfg.get("studiopro_templates", []))
    cards = getattr(pg, "_section_cards", {})
    general_card = cards.get("General & Mix Templates")
    if general_card is not None:
        general_card.add_extra_widget(sp_widget)
    else:
        pg_layout = pg.layout()
        if isinstance(pg_layout, QVBoxLayout):
            pg_layout.insertWidget(pg_layout.count() - 1, sp_widget)
    install_studiopro_trim_wiring(sp_widgets)
    install_strip_silence_wiring(pg, sp_widgets, prefix="studiopro_strip_")
    sp_preview = build_studiopro_signal_chain_preview(sp_widgets)
    gain_card = cards.get("Gain Staging & Pre-Insert Trim (InputFX / Mixtool)")
    if gain_card is not None:
        gain_card.add_extra_widget(sp_preview)
    pg._signal_chain_preview = sp_preview  # type: ignore[attr-defined]
    return sp_widget


def _attach_cubase_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    cb_widgets: list[tuple[str, QWidget]],
) -> CubaseTemplatesWidget:
    cb_widget = CubaseTemplatesWidget()
    cb_widget.set_templates(section_cfg.get("cubase_templates", []))
    cards = getattr(pg, "_section_cards", {})
    general_card = cards.get("General & Mix Templates")
    if general_card is not None:
        general_card.add_extra_widget(cb_widget)
    else:
        pg_layout = pg.layout()
        if isinstance(pg_layout, QVBoxLayout):
            pg_layout.insertWidget(pg_layout.count() - 1, cb_widget)
    install_cubase_trim_wiring(cb_widgets)
    install_strip_silence_wiring(pg, cb_widgets, prefix="cubase_strip_")
    cb_preview = build_cubase_signal_chain_preview(cb_widgets)
    gain_card = cards.get("Gain Staging & Pre-Gain (Channel Strip)")
    if gain_card is not None:
        gain_card.add_extra_widget(build_cubase_trim_info_row())
        gain_card.add_extra_widget(cb_preview)
    pg._signal_chain_preview = cb_preview  # type: ignore[attr-defined]
    return cb_widget


def build_config_pages(
    tree,
    preset: dict[str, Any],
    widgets_dict: dict,
    register_page: Callable[[QTreeWidgetItem, QWidget, str | None], None],
    *,
    on_reset: Callable[[str, QWidget], None] | None = None,
) -> dict[str, TemplateEditorWidget]:
    """Build the common config tree pages (Analysis, Detectors, Processors, DAW Processors)."""
    from sessionpreplib.config import ANALYSIS_PARAMS, PRESENTATION_PARAMS, REPAIR_PARAMS
    from sessionpreplib.detectors import default_detectors

    def build_page(section: str, params: list[Any]) -> QWidget:
        prefix = "presentation" if section == "_presentation" else section
        reset_cb: Callable[[str, QWidget], None] | None = None
        if on_reset is not None:
            reset_fn = on_reset

            def _reset(key: str, widget: QWidget) -> None:
                reset_fn(f"{prefix}.{key}", widget)

            reset_cb = _reset

        collapsible = frozenset({"PTSL Connection Settings"}) if section == "daw_processors.protools" else None
        page, widgets_dict[section] = _build_param_page(
            params,
            _config_section_values(preset, section),
            on_reset=reset_cb,
            collapsible_groups=collapsible,
        )
        return page

    item = QTreeWidgetItem(tree, ["Analysis"])
    item.setFont(0, QFont("", -1, QFont.Weight.Bold))
    register_page(item, build_page("analysis", ANALYSIS_PARAMS), "analysis")

    det_parent = QTreeWidgetItem(tree, ["Detectors"])
    det_parent.setFont(0, QFont("", -1, QFont.Weight.Bold))
    register_page(det_parent, build_page("_presentation", PRESENTATION_PARAMS), "_presentation")
    for det in default_detectors():
        params = det.config_params()
        if not params:
            continue
        child = QTreeWidgetItem(det_parent, [det.name])
        section_key = f"detectors.{det.id}"
        pg = build_page(section_key, params)
        if det.id == "stereo_compat":
            install_stereo_compat_wiring(widgets_dict.get(section_key, []))
        register_page(child, pg, section_key)

    _register_processor_pages(tree, build_page, register_page, REPAIR_PARAMS)
    return _register_daw_pages(tree, preset, widgets_dict, build_page, register_page)


def load_config_widgets(
    widgets_dict: dict,
    preset: dict[str, Any],
    daw_custom_widgets: dict[str, TemplateEditorWidget] | None = None,
    *,
    reference_preset: dict[str, Any] | None = None,
) -> None:
    """Load editor values and optionally refresh their selected-preset reference."""
    for section, widgets in widgets_dict.items():
        values = _config_section_values(preset, section)
        reference = (None if reference_preset is None
                     else _config_section_values(reference_preset, section))
        for key, widget in widgets:
            if reference is not None:
                widget._set_param_reference(
                    preset_value=reference.get(key, widget._param_spec.default))
            _set_widget_value(widget, values.get(key, widget._param_spec.default))

    for processor_id, widget in (daw_custom_widgets or {}).items():
        values = _config_section_values(preset, f"daw_processors.{processor_id}")
        widget.set_templates(values.get(f"{processor_id}_templates", []))


def read_config_widgets(
    widgets_dict: dict,
    daw_custom_widgets: dict[str, TemplateEditorWidget] | None = None,
) -> dict[str, Any]:
    """Read current widget values into a structured config dict."""
    from sessionpreplib.detectors import default_detectors
    from sessionpreplib.daw_processors import default_daw_processors

    if daw_custom_widgets is None:
        daw_custom_widgets = {}

    cfg: dict[str, Any] = {}

    analysis: dict[str, Any] = {}
    for key, widget in widgets_dict.get("analysis", []):
        analysis[key] = _read_widget(widget)
    cfg["analysis"] = analysis

    presentation: dict[str, Any] = {}
    for key, widget in widgets_dict.get("_presentation", []):
        presentation[key] = _read_widget(widget)
    cfg["presentation"] = presentation

    detectors: dict[str, dict] = {}
    for det in default_detectors():
        wkey = f"detectors.{det.id}"
        if wkey not in widgets_dict:
            continue
        section: dict[str, Any] = {}
        for key, widget in widgets_dict[wkey]:
            section[key] = _read_widget(widget)
        detectors[det.id] = section
    cfg["detectors"] = detectors

    cfg["processors"] = {
        section.removeprefix("processors."): {key: _read_widget(w) for key, w in fields}
        for section, fields in widgets_dict.items() if section.startswith("processors.")
    }

    daw_procs: dict[str, dict] = {}
    for dp in default_daw_processors():
        wkey = f"daw_processors.{dp.id}"
        if wkey not in widgets_dict:
            continue
        section = {}
        for key, widget in widgets_dict[wkey]:
            section[key] = _read_widget(widget)

        if dp.id == "dawproject" and "dawproject" in daw_custom_widgets:
            section["dawproject_templates"] = daw_custom_widgets["dawproject"].get_templates()
        elif dp.id == "protools" and "protools" in daw_custom_widgets:
            section["protools_templates"] = daw_custom_widgets["protools"].get_templates()
        elif dp.id == "reaper" and "reaper" in daw_custom_widgets:
            section["reaper_templates"] = daw_custom_widgets["reaper"].get_templates()
        elif dp.id == "logic" and "logic" in daw_custom_widgets:
            section["logic_templates"] = daw_custom_widgets["logic"].get_templates()
        elif dp.id == "studiopro" and "studiopro" in daw_custom_widgets:
            section["studiopro_templates"] = daw_custom_widgets["studiopro"].get_templates()
        elif dp.id == "cubase" and "cubase" in daw_custom_widgets:
            section["cubase_templates"] = daw_custom_widgets["cubase"].get_templates()

        daw_procs[dp.id] = section
    cfg["daw_processors"] = daw_procs

    return cfg
