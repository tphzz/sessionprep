"""SessionPrep-specific preference widgets and config-page builders.

Depends on sessionpreplib.  Not portable to other apps as-is.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Protocol
from collections.abc import Callable

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.audio_utils import default_group_strip_silence
from sessionpreplib.models import ParamHelp, ParamSpec

from ..widgets import ColorPickerButton, TableCellComboBox

from .groups_table_layout import (
    GroupsTableColumnSpec,
    ScrollGutterTableWidget,
    apply_groups_table_layout,
)

from .param_form import (
    SETTINGS_PAGE_MARGIN,
    HiddenParamStore,
    _build_param_page,
    _read_widget,
    _set_param_row_enabled,
    _set_widget_value,
    build_locked_param_row,
)
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

if TYPE_CHECKING:
    from .ardour_prefs import ArdourTemplatesWidget
    from .cubase_prefs import CubaseTemplatesWidget
    from .logic_prefs import LogicTemplatesWidget
    from .reaper_prefs import ReaperTemplatesWidget
    from .studiopro_prefs import StudioProTemplatesWidget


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

_PREFS_GROUPS_COL_SPEC = GroupsTableColumnSpec(
    name_col=0,
    color_col=1,
    checkbox_cols=(2, 3),
    daw_target_col=4,
    match_col=5,
    pattern_col=6,
    dirty_dot_pad=0,
)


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

        self._table = ScrollGutterTableWidget()
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels(
            ["Name", "Color", "Gain-\nLinked", "Strip\nSilence", "DAW Target",
             "Match", "Match Pattern"])
        gl_hdr = self._table.horizontalHeaderItem(2)
        if gl_hdr is not None:
            gl_hdr.setToolTip(
                "Gain-Linked: link Peak-Capped RMS normalization gain across all tracks in this group."
            )
        strip_hdr = self._table.horizontalHeaderItem(3)
        if strip_hdr is not None:
            strip_hdr.setToolTip(
                "Opt this group in to Strip Silence when scope is 'Opt-in by group'. "
                "Built-in presets enable spot mics and vocals conservatively; newly added groups start checked."
            )
        vh = self._table.verticalHeader()
        vh.setSectionsMovable(True)
        vh.sectionMoved.connect(self._on_row_moved)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        gh = self._table.horizontalHeader()
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        apply_groups_table_layout(self._table, _PREFS_GROUPS_COL_SPEC)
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
        self._apply_column_layout()

    def _apply_column_layout(self) -> None:
        apply_groups_table_layout(self._table, _PREFS_GROUPS_COL_SPEC)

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
        color_picker.colorChanged.connect(self._on_color_changed)
        self._table.setCellWidget(row, 1, color_picker)

        self._table.setCellWidget(row, 2, self._make_centered_checkbox(gain_linked, f"Gain-Linked for {name}"))
        self._table.setCellWidget(row, 3, self._make_centered_checkbox(strip_silence, f"Strip Silence for {name}"))
        self._table.setItem(row, 4, QTableWidgetItem(daw_target))

        match_combo = TableCellComboBox()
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

    def _on_color_changed(self, _name: str = "") -> None:
        self._apply_column_layout()
        self.groups_changed.emit()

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
            new_picker.colorChanged.connect(self._on_color_changed)
            self._table.setCellWidget(row, 1, new_picker)
        self._apply_column_layout()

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
            self._apply_column_layout()
        elif col == 4:
            self._apply_column_layout()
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
        with QSignalBlocker(self._table):
            if method == "regex" and pattern:
                try:
                    re.compile(pattern)
                    pattern_item.setForeground(QColor("#4ec94e"))
                    pattern_item.setToolTip(pattern)
                except re.error as e:
                    pattern_item.setForeground(QColor("#e05050"))
                    pattern_item.setToolTip(f"Invalid regex: {e}")
            else:
                pattern_item.setForeground(QColor("#cccccc"))
                pattern_item.setToolTip(pattern)

    # ── Row operations ────────────────────────────────────────────────

    def _on_add(self):
        row = self._table.rowCount()
        color_names, _ = self._color_provider()
        default_color = color_names[0] if color_names else ""
        name = self._unique_name()
        with QSignalBlocker(self._table):
            self._table.insertRow(row)
            self._set_row(
                row, name, default_color, False,
                strip_silence=default_group_strip_silence(name, is_new_group=True),
            )
        self._apply_column_layout()
        self._table.scrollToBottom()
        self._table.editItem(self._table.item(row, 0))
        self.groups_changed.emit()

    def _on_remove(self):
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self._apply_column_layout()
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
        self._apply_column_layout()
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
        self._apply_column_layout()
        self.groups_changed.emit()


# ---------------------------------------------------------------------------
# DawProjectTemplatesWidget
# ---------------------------------------------------------------------------

_DAWPROJECT_TEMPLATES_SPEC = ParamSpec(
    key="dawproject_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary="Named DAWproject mix templates (.dawproject) selectable in Phase 3, with per-template Fader Ceiling (dB).",
        what_it_controls=(
            "Configures the .dawproject mix templates offered in Phase 3 Session Assembly. "
            "Fader Ceiling (dB) caps track and bus fader levels (0.0 to +48.0 dB, default +6.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each DAWproject mix template you export into.",
            "Set Fader Ceiling (dB) to match your target DAW's mixer fader ceiling (default +6.0 dB for Cubase/Bitwig).",
        ),
        interactions=(
            "Enable Blank Project Choice above adds a zero-template 'Blank DAWproject' target (+6.0 dB default ceiling).",
        ),
        impact_scope="phase3",
    ),
)


class DawProjectTemplatesWidget(DawTemplatesTableWidget):
    """Unified DAWproject ``.dawproject`` Mix Templates table (Name, Template Path, Fader Ceiling)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_DAWPROJECT_TEMPLATES_SPEC,
                path_placeholder="Path to .dawproject file",
                file_dialog_title="Select DAWProject Template",
                file_dialog_filter="DAWProject Files (*.dawproject);;All Files (*)",
                fader_min_db=0.0,
                fader_max_db=48.0,
                fader_default_db=6.0,
            ),
            parent=parent,
        )


# ProToolsTemplatesWidget is implemented in .protools_prefs and re-exported above.


# ---------------------------------------------------------------------------
# Shared config page builder / loader / reader
# ---------------------------------------------------------------------------

GAIN_STAGING_ANALYSIS_KEYS: frozenset[str] = frozenset({
    "default_gain_staging_mode",
    "fader_headroom_mode",
    "fader_headroom_db",
    "fader_post_headroom_enabled",
    "fader_post_max_peak_db",
    "fader_rebalance_mode",
    "fader_outlier_headroom_db",
    "fader_rebalance_outlier_relax",
    "fader_strict_bus_relaxation",
})


def config_param_qualified_path(section: str, key: str) -> str:
    """Resolve the persisted dotted config path for *(section, key)* across composite sections."""
    if section == "_presentation":
        return f"presentation.{key}"
    if section == "gain_staging":
        return (
            f"analysis.{key}"
            if key in GAIN_STAGING_ANALYSIS_KEYS
            else f"processors.bimodal_normalize.{key}"
        )
    return f"{section}.{key}"


def analysis_measurement_params() -> list[ParamSpec]:
    """Return measurement-and-metering-only ParamSpecs shown on the Analysis page."""
    from sessionpreplib.config import ANALYSIS_PARAMS

    return [p for p in ANALYSIS_PARAMS if p.key not in GAIN_STAGING_ANALYSIS_KEYS]


def gain_staging_section_params() -> list[ParamSpec]:
    """Return unified Gain Staging ParamSpecs (Pre-Fader Targets + Post-Fader + Outliers)."""
    from sessionpreplib.config import ANALYSIS_PARAMS
    from sessionpreplib.processors import default_processors

    pre_params: list[ParamSpec] = []
    for proc in default_processors():
        if proc.id == "bimodal_normalize":
            pre_params.extend(proc.config_params())
    post_params = [p for p in ANALYSIS_PARAMS if p.key in GAIN_STAGING_ANALYSIS_KEYS]
    return pre_params + post_params


def config_preset_value_for_path(
    preset: dict[str, Any],
    path: str,
    default: Any = None,
) -> Any:
    """Read one value from *preset* by its persisted dotted *path* (unfiltered by UI grouping)."""
    section, _, key = path.rpartition(".")
    if not section:
        return preset.get(path, default)
    if section == "_presentation":
        section = "presentation"
    category, _, component = section.partition(".")
    bucket = preset.get(category, {})
    if component:
        bucket = bucket.get(component, {}) if isinstance(bucket, dict) else {}
    return bucket.get(key, default) if isinstance(bucket, dict) else default


def _config_section_values(preset: dict[str, Any], section: str) -> dict[str, Any]:
    if section == "_presentation":
        return dict(preset.get("presentation", {}))
    if section == "analysis":
        raw = preset.get("analysis", {})
        return {k: v for k, v in raw.items() if k not in GAIN_STAGING_ANALYSIS_KEYS}
    if section == "gain_staging":
        norm_vals = preset.get("processors", {}).get("bimodal_normalize", {})
        analysis_vals = preset.get("analysis", {})
        merged = dict(norm_vals)
        for k, v in analysis_vals.items():
            if k in GAIN_STAGING_ANALYSIS_KEYS:
                merged[k] = v
        return merged
    category, _, component = section.partition(".")
    values = preset.get(category, {})
    return values.get(component, {}) if component else values


def apply_section_values_to_preset(
    target_preset: dict[str, Any],
    section: str,
    values: dict[str, Any],
) -> None:
    """Write read-back *values* for *section* into *target_preset* without clobbering sibling keys."""
    if section == "analysis":
        analysis_bucket = target_preset.setdefault("analysis", {})
        for k, v in values.items():
            if k not in GAIN_STAGING_ANALYSIS_KEYS:
                analysis_bucket[k] = v
    elif section == "gain_staging":
        analysis_bucket = target_preset.setdefault("analysis", {})
        norm_bucket = target_preset.setdefault("processors", {}).setdefault("bimodal_normalize", {})
        for k, v in values.items():
            if k in GAIN_STAGING_ANALYSIS_KEYS:
                analysis_bucket[k] = v
            else:
                norm_bucket[k] = v
    elif section == "_presentation":
        target_preset["presentation"] = dict(values)
    elif section.startswith("detectors."):
        det_id = section.removeprefix("detectors.")
        target_preset.setdefault("detectors", {})[det_id] = dict(values)
    elif section.startswith("processors."):
        proc_id = section.removeprefix("processors.")
        target_preset.setdefault("processors", {})[proc_id] = dict(values)
    elif section.startswith("daw_processors."):
        dp_id = section.removeprefix("daw_processors.")
        target_preset.setdefault("daw_processors", {})[dp_id] = dict(values)


def _make_section_placeholder(message: str) -> QWidget:
    placeholder = QWidget()
    layout = QVBoxLayout(placeholder)
    layout.setContentsMargins(*(SETTINGS_PAGE_MARGIN,) * 4)
    layout.addWidget(QLabel(message))
    layout.addStretch()
    return placeholder


def _register_processor_pages(tree, build_page, register_page, repair_params) -> None:
    from sessionpreplib.processors import default_processors

    bold = QFont("", -1, QFont.Weight.Bold)
    repair_item = QTreeWidgetItem(tree, ["Corrective Processing"])
    repair_item.setFont(0, bold)
    repairs = build_page("processors.corrective", repair_params)
    register_page(repair_item, repairs, "processors.corrective")

    extra_procs = [p for p in default_processors() if p.id != "bimodal_normalize" and p.config_params()]
    for proc in extra_procs:
        child = QTreeWidgetItem(tree, [proc.name])
        child.setFont(0, bold)
        register_page(child, build_page(f"processors.{proc.id}", proc.config_params()), f"processors.{proc.id}")


def install_headroom_profile_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Gate Custom headroom, Max post-fader peak, and Strict bus protection on their toggles."""
    by_key = dict(widgets)
    mode_combo = by_key.get("fader_headroom_mode")
    custom_db = by_key.get("fader_headroom_db")
    post_cb = by_key.get("fader_post_headroom_enabled")
    post_peak_db = by_key.get("fader_post_max_peak_db")
    relax_cb = by_key.get("fader_rebalance_outlier_relax")
    strict_bus_cb = by_key.get("fader_strict_bus_relaxation")

    def apply_state() -> None:
        mode = (
            str(mode_combo.currentData() or "auto_balanced")
            if isinstance(mode_combo, QComboBox)
            else "auto_balanced"
        )
        if custom_db is not None:
            _set_param_row_enabled(custom_db, mode == "custom")
        post_on = not isinstance(post_cb, QCheckBox) or post_cb.isChecked()
        if post_peak_db is not None:
            _set_param_row_enabled(post_peak_db, post_on)
        relax_on = not isinstance(relax_cb, QCheckBox) or relax_cb.isChecked()
        if strict_bus_cb is not None:
            _set_param_row_enabled(strict_bus_cb, relax_on)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _idx: apply_state())
    if isinstance(post_cb, QCheckBox):
        post_cb.toggled.connect(lambda _checked: apply_state())
    if isinstance(relax_cb, QCheckBox):
        relax_cb.toggled.connect(lambda _checked: apply_state())
    if widgets:
        first_w = widgets[0][1]
        hooks = list(getattr(first_w, "_section_wiring_hooks", ()))
        hooks.append(apply_state)
        first_w._section_wiring_hooks = tuple(hooks)  # type: ignore[attr-defined]
    apply_state()
    return apply_state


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
    """Enable DAWproject Pre-Insert Trim whenever Track Gain Method is Pre-Insert Trim or bus staging is active."""
    by_key = dict(widgets)
    method_combo = by_key.get("dawproject_track_gain_method")
    trim_combo = by_key.get("dawproject_trim_plugin")
    bus_cb = by_key.get("dawproject_stage_bus_faders")

    def apply_state() -> None:
        method = str(method_combo.currentData() or "trim") if isinstance(method_combo, QComboBox) else "trim"
        bus_on = isinstance(bus_cb, QCheckBox) and bus_cb.isChecked()
        if isinstance(trim_combo, QComboBox):
            _set_param_row_enabled(trim_combo, (method == "trim") or bus_on)

    if isinstance(method_combo, QComboBox):
        method_combo.currentIndexChanged.connect(lambda _idx: apply_state())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _checked: apply_state())
    apply_state()
    return apply_state


def _build_locked_auto_route_row(
    daw_name: str,
    key: str,
    what_it_controls: str,
    *,
    session_local: bool = False,
) -> tuple[QWidget, QWidget]:
    """Build the locked Fusion checkbox row for DAWs where folder/stack containment inherently routes audio."""
    spec = ParamSpec(
        key=key,
        type=bool,
        default=True,
        label="Auto-route Tracks to Folder Bus",
        group="Routing, Cleanup & Colors",
        help=ParamHelp(
            summary=f"Always enabled in {daw_name}: placing a track inside a folder/stack inherently routes its audio through that bus.",
            what_it_controls=what_it_controls,
            impact_scope="phase3",
        ),
    )
    return build_locked_param_row(spec, daw_name=daw_name, session_local=session_local)


def _mount_daw_templates_table(
    pg: QWidget,
    cards: dict[str, Any],
    tpl_widget: QWidget,
) -> None:
    general_card = cards.get("General & Mix Templates")
    if general_card is not None:
        general_card.add_extra_widget(tpl_widget)
    else:
        pg_layout = pg.layout()
        if isinstance(pg_layout, QVBoxLayout):
            pg_layout.insertWidget(pg_layout.count() - 1, tpl_widget)


def _attach_dawproject_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    dp_widgets: list[tuple[str, QWidget]],
) -> DawProjectTemplatesWidget:
    from .protools_prefs import install_strip_silence_wiring
    from .signal_chain_preview import build_dawproject_signal_chain_preview

    tpl_widget = DawProjectTemplatesWidget()
    tpl_widget.set_templates(section_cfg.get("dawproject_templates", []))
    cards = getattr(pg, "_section_cards", {})
    session_local = bool(getattr(pg, "_session_local", False))
    extra_help: list[QWidget] = [tpl_widget]
    _mount_daw_templates_table(pg, cards, tpl_widget)
    install_dawproject_trim_wiring(dp_widgets)
    install_strip_silence_wiring(pg, dp_widgets, prefix="dawproject_strip_")
    dp_preview = build_dawproject_signal_chain_preview(dp_widgets)
    gain_card = cards.get("Gain Staging & Bus Calibration")
    if gain_card is not None:
        pan_w = dict(dp_widgets).get("dawproject_pan_law_db")
        pan_row = getattr(pan_w, "_param_row_container", None) if pan_w is not None else None
        if isinstance(pan_row, QWidget):
            idx = gain_card.body_layout.indexOf(pan_row)
            gain_card.add_subsection_divider(
                "DAWPROJECT PAN LAW", dependent_rows=[pan_row], index=idx if idx >= 0 else None,
            )
        gain_card.add_extra_widget(dp_preview)
    routing_card = cards.get("Routing, Cleanup & Colors")
    if routing_card is not None:
        ar_row, ar_ed = _build_locked_auto_route_row(
            "DAWproject",
            "dawproject_auto_route_locked",
            "In DAWproject, tracks placed inside a Submix Folder automatically route to that folder's submix channel (or nearest enclosing submix).",
            session_local=session_local,
        )
        routing_card.add_row(ar_row, index=0)
        extra_help.append(ar_ed)
    pg._extra_help_widgets = extra_help  # type: ignore[attr-defined]
    pg._signal_chain_preview = dp_preview  # type: ignore[attr-defined]
    return tpl_widget


def attach_daw_prefs_widgets(
    processor_id: str,
    pg: QWidget,
    section_cfg: dict[str, Any],
    dp_widgets: list[tuple[str, QWidget]],
) -> TemplateEditorWidget | None:
    """Attach templates table, trim/strip wiring, locked rows, and signal-chain preview for one DAW section."""
    if processor_id == "dawproject":
        return _attach_dawproject_prefs_widgets(pg, section_cfg, dp_widgets)
    if processor_id == "protools":
        from .protools_prefs import (
            ProToolsTemplatesWidget,
            install_protools_group_wiring,
            install_protools_mode_wiring,
            install_protools_strip_silence_wiring,
            install_protools_trim_plugin_wiring,
        )

        pt_widget = ProToolsTemplatesWidget()
        pt_widget.set_templates(section_cfg.get("protools_templates", []))
        install_protools_mode_wiring(pg, dp_widgets, pt_widget)
        install_protools_strip_silence_wiring(pg, dp_widgets)
        install_protools_trim_plugin_wiring(pg, dp_widgets)
        install_protools_group_wiring(dp_widgets)
        return pt_widget
    if processor_id == "reaper":
        return _attach_reaper_prefs_widgets(pg, section_cfg, dp_widgets)
    if processor_id == "logic":
        return _attach_logic_prefs_widgets(pg, section_cfg, dp_widgets)
    if processor_id == "studiopro":
        return _attach_studiopro_prefs_widgets(pg, section_cfg, dp_widgets)
    if processor_id == "cubase":
        return _attach_cubase_prefs_widgets(pg, section_cfg, dp_widgets)
    if processor_id == "ardour":
        return _attach_ardour_prefs_widgets(pg, section_cfg, dp_widgets)
    return None


def _register_daw_pages(
    tree,
    preset: dict[str, Any],
    widgets_dict: dict,
    build_page,
    register_page,
) -> dict[str, TemplateEditorWidget]:
    from sessionpreplib.daw_processors.config_specs import default_daw_config_specs

    daw_custom_widgets: dict[str, TemplateEditorWidget] = {}
    daw_parent = QTreeWidgetItem(tree, ["DAW Processors"])
    daw_parent.setFont(0, QFont("", -1, QFont.Weight.Bold))
    register_page(
        daw_parent,
        _make_section_placeholder("Select a DAW processor from the tree to configure."),
        "_daw_processors",
    )
    dp_sections = preset.get("daw_processors", {})
    for dp_id, dp_name, params in default_daw_config_specs():
        if not params:
            continue
        child = QTreeWidgetItem(daw_parent, [dp_name])
        section_key = f"daw_processors.{dp_id}"
        pg = build_page(section_key, params)
        custom = attach_daw_prefs_widgets(
            dp_id, pg, dp_sections.get(dp_id, {}), widgets_dict.get(section_key, [])
        )
        if custom is not None:
            daw_custom_widgets[dp_id] = custom
        register_page(child, pg, section_key)
    return daw_custom_widgets


def _attach_reaper_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    rp_widgets: list[tuple[str, QWidget]],
) -> ReaperTemplatesWidget:
    from .protools_prefs import install_strip_silence_wiring
    from .reaper_prefs import ReaperTemplatesWidget, install_reaper_trim_wiring
    from .signal_chain_preview import build_reaper_signal_chain_preview

    rp_widget = ReaperTemplatesWidget()
    rp_widget.set_templates(section_cfg.get("reaper_templates", []))
    cards = getattr(pg, "_section_cards", {})
    session_local = bool(getattr(pg, "_session_local", False))
    extra_help: list[QWidget] = [rp_widget]
    _mount_daw_templates_table(pg, cards, rp_widget)
    install_reaper_trim_wiring(rp_widgets)
    install_strip_silence_wiring(pg, rp_widgets, prefix="reaper_strip_")
    rp_preview = build_reaper_signal_chain_preview(rp_widgets)
    gain_card = cards.get("Gain Staging & Bus Calibration")
    if gain_card is not None:
        gain_card.add_extra_widget(rp_preview)
    routing_card = cards.get("Routing, Cleanup & Colors")
    if routing_card is not None:
        ar_row, ar_ed = _build_locked_auto_route_row(
            "REAPER",
            "reaper_auto_route_locked",
            "In REAPER, folder track nesting automatically routes child tracks through their parent folder bus via Parent Send.",
            session_local=session_local,
        )
        routing_card.add_row(ar_row, index=0)
        extra_help.append(ar_ed)
    pg._extra_help_widgets = extra_help  # type: ignore[attr-defined]
    pg._signal_chain_preview = rp_preview  # type: ignore[attr-defined]
    return rp_widget


def _attach_logic_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    lp_widgets: list[tuple[str, QWidget]],
) -> LogicTemplatesWidget:
    from .logic_prefs import LogicTemplatesWidget, build_logic_trim_locked_row
    from .protools_prefs import install_strip_silence_wiring
    from .signal_chain_preview import build_logic_signal_chain_preview

    lp_widget = LogicTemplatesWidget()
    lp_widget.set_templates(section_cfg.get("logic_templates", []))
    cards = getattr(pg, "_section_cards", {})
    session_local = bool(getattr(pg, "_session_local", False))
    extra_help: list[QWidget] = [lp_widget]
    _mount_daw_templates_table(pg, cards, lp_widget)
    install_strip_silence_wiring(pg, lp_widgets, prefix="logic_strip_")
    lp_preview = build_logic_signal_chain_preview(lp_widgets)
    gain_card = cards.get("Gain Staging & Bus Calibration")
    if gain_card is not None:
        trim_row, trim_ed = build_logic_trim_locked_row(session_local=session_local)
        gain_card.add_row(trim_row, index=1)
        gain_card.add_extra_widget(lp_preview)
        extra_help.append(trim_ed)
    routing_card = cards.get("Routing, Cleanup & Colors")
    if routing_card is not None:
        ar_row, ar_ed = _build_locked_auto_route_row(
            "Logic Pro",
            "logic_auto_route_locked",
            "In Logic Pro, tracks placed inside a Summing Track Stack automatically route to that stack's summing bus.",
            session_local=session_local,
        )
        routing_card.add_row(ar_row, index=0)
        extra_help.append(ar_ed)
    pg._extra_help_widgets = extra_help  # type: ignore[attr-defined]
    pg._signal_chain_preview = lp_preview  # type: ignore[attr-defined]
    return lp_widget


def _attach_studiopro_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    sp_widgets: list[tuple[str, QWidget]],
) -> StudioProTemplatesWidget:
    from .protools_prefs import install_strip_silence_wiring
    from .signal_chain_preview import build_studiopro_signal_chain_preview
    from .studiopro_prefs import StudioProTemplatesWidget, install_studiopro_trim_wiring

    sp_widget = StudioProTemplatesWidget()
    sp_widget.set_templates(section_cfg.get("studiopro_templates", []))
    cards = getattr(pg, "_section_cards", {})
    _mount_daw_templates_table(pg, cards, sp_widget)
    pg._extra_help_widgets = [sp_widget]  # type: ignore[attr-defined]
    install_studiopro_trim_wiring(sp_widgets)
    install_strip_silence_wiring(pg, sp_widgets, prefix="studiopro_strip_")
    sp_preview = build_studiopro_signal_chain_preview(sp_widgets)
    gain_card = cards.get("Gain Staging & Bus Calibration")
    if gain_card is not None:
        gain_card.add_extra_widget(sp_preview)
    pg._signal_chain_preview = sp_preview  # type: ignore[attr-defined]
    return sp_widget


def _attach_cubase_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    cb_widgets: list[tuple[str, QWidget]],
) -> CubaseTemplatesWidget:
    from .cubase_prefs import CubaseTemplatesWidget, build_cubase_trim_locked_row
    from .protools_prefs import install_strip_silence_wiring
    from .signal_chain_preview import build_cubase_signal_chain_preview

    cb_widget = CubaseTemplatesWidget()
    cb_widget.set_templates(section_cfg.get("cubase_templates", []))
    cards = getattr(pg, "_section_cards", {})
    session_local = bool(getattr(pg, "_session_local", False))
    extra_help: list[QWidget] = [cb_widget]
    _mount_daw_templates_table(pg, cards, cb_widget)
    install_strip_silence_wiring(pg, cb_widgets, prefix="cubase_strip_")
    cb_preview = build_cubase_signal_chain_preview(cb_widgets)
    gain_card = cards.get("Gain Staging & Bus Calibration")
    if gain_card is not None:
        trim_row, trim_ed = build_cubase_trim_locked_row(session_local=session_local)
        gain_card.add_row(trim_row, index=1)
        gain_card.add_extra_widget(cb_preview)
        extra_help.append(trim_ed)
    pg._extra_help_widgets = extra_help  # type: ignore[attr-defined]
    pg._signal_chain_preview = cb_preview  # type: ignore[attr-defined]
    return cb_widget


def _attach_ardour_prefs_widgets(
    pg: QWidget,
    section_cfg: dict[str, Any],
    ar_widgets: list[tuple[str, QWidget]],
) -> ArdourTemplatesWidget:
    from .ardour_prefs import ArdourTemplatesWidget, build_ardour_trim_locked_row
    from .protools_prefs import install_strip_silence_wiring
    from .signal_chain_preview import build_ardour_signal_chain_preview

    ar_widget = ArdourTemplatesWidget()
    ar_widget.set_templates(section_cfg.get("ardour_templates", []))
    cards = getattr(pg, "_section_cards", {})
    session_local = bool(getattr(pg, "_session_local", False))
    extra_help: list[QWidget] = [ar_widget]
    _mount_daw_templates_table(pg, cards, ar_widget)
    install_strip_silence_wiring(pg, ar_widgets, prefix="ardour_strip_")
    ar_preview = build_ardour_signal_chain_preview(ar_widgets)
    gain_card = cards.get("Gain Staging & Bus Calibration")
    if gain_card is not None:
        trim_row, trim_ed = build_ardour_trim_locked_row(session_local=session_local)
        gain_card.add_row(trim_row, index=1)
        gain_card.add_extra_widget(ar_preview)
        extra_help.append(trim_ed)
    pg._extra_help_widgets = extra_help  # type: ignore[attr-defined]
    pg._signal_chain_preview = ar_preview  # type: ignore[attr-defined]
    return ar_widget


def build_config_pages(
    tree,
    preset: dict[str, Any],
    widgets_dict: dict,
    register_page: Callable[[QTreeWidgetItem, QWidget, str | None], None],
    *,
    on_reset: Callable[[str, QWidget], None] | None = None,
    session_local: bool = False,
) -> dict[str, TemplateEditorWidget]:
    """Build the unified 5-root config tree (Analysis, Gain Staging, Detectors, Corrective Processing, DAW Processors)."""
    from sessionpreplib.config import PRESENTATION_PARAMS, REPAIR_PARAMS
    from sessionpreplib.detectors import default_detectors

    def build_page(section: str, params: list[Any]) -> QWidget:
        reset_cb: Callable[[str, QWidget], None] | None = None
        if on_reset is not None:
            reset_fn = on_reset

            def _reset(key: str, widget: QWidget) -> None:
                reset_fn(config_param_qualified_path(section, key), widget)

            reset_cb = _reset

        collapsible = frozenset({"PTSL Connection Settings"}) if section == "daw_processors.protools" else None
        hidden_keys = (
            frozenset({"default_gain_staging_mode"}) if (session_local and section == "gain_staging") else None
        )
        page, widgets_dict[section] = _build_param_page(
            params,
            _config_section_values(preset, section),
            on_reset=reset_cb,
            collapsible_groups=collapsible,
            hidden_keys=hidden_keys,
            session_local=session_local,
        )
        return page

    bold = QFont("", -1, QFont.Weight.Bold)
    item = QTreeWidgetItem(tree, ["Analysis"])
    item.setFont(0, bold)
    register_page(item, build_page("analysis", analysis_measurement_params()), "analysis")

    gs_item = QTreeWidgetItem(tree, ["Gain Staging"])
    gs_item.setFont(0, bold)
    gs_pg = build_page("gain_staging", gain_staging_section_params())
    install_headroom_profile_wiring(widgets_dict.get("gain_staging", []))
    register_page(gs_item, gs_pg, "gain_staging")

    det_parent = QTreeWidgetItem(tree, ["Detectors"])
    det_parent.setFont(0, bold)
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


def _section_hidden_store(widgets: list[tuple[str, QWidget]]) -> HiddenParamStore | None:
    for _key, widget in widgets:
        store = getattr(widget, "_section_hidden_store", None)
        if isinstance(store, HiddenParamStore):
            return store
    return None


def load_section_widgets(
    section: str,
    widgets: list[tuple[str, QWidget]],
    preset: dict[str, Any],
    custom_widget: TemplateEditorWidget | None = None,
    *,
    reference_preset: dict[str, Any] | None = None,
) -> None:
    """Load values and optional preset references for a single config section."""
    values = _config_section_values(preset, section)
    reference = None if reference_preset is None else _config_section_values(reference_preset, section)
    hidden_store = _section_hidden_store(widgets)
    if hidden_store is not None:
        hidden_store.load(values)
    for key, widget in widgets:
        if reference is not None:
            widget._set_param_reference(  # type: ignore[attr-defined]
                preset_value=reference.get(key, widget._param_spec.default)  # type: ignore[attr-defined]
            )
        _set_widget_value(widget, values.get(key, widget._param_spec.default))  # type: ignore[attr-defined]
    if widgets:
        for hook in getattr(widgets[0][1], "_section_wiring_hooks", ()):
            hook()
    if custom_widget is not None and section.startswith("daw_processors."):
        processor_id = section.removeprefix("daw_processors.")
        custom_widget.set_templates(values.get(f"{processor_id}_templates", []))


def load_config_widgets(
    widgets_dict: dict,
    preset: dict[str, Any],
    daw_custom_widgets: dict[str, TemplateEditorWidget] | None = None,
    *,
    reference_preset: dict[str, Any] | None = None,
) -> None:
    """Load editor values and optionally refresh their selected-preset reference."""
    built_w = getattr(widgets_dict, "built_items", None)
    widget_items = built_w() if callable(built_w) else widgets_dict.items()
    for section, widgets in widget_items:
        load_section_widgets(section, widgets, preset, reference_preset=reference_preset)

    if daw_custom_widgets:
        built_c = getattr(daw_custom_widgets, "built_items", None)
        custom_items = built_c() if callable(built_c) else daw_custom_widgets.items()
        for processor_id, widget in custom_items:
            values = _config_section_values(preset, f"daw_processors.{processor_id}")
            widget.set_templates(values.get(f"{processor_id}_templates", []))


def read_section_values(
    fields: list[tuple[str, QWidget]],
    *,
    custom_widget: TemplateEditorWidget | None = None,
    processor_id: str | None = None,
) -> dict[str, Any]:
    """Read widget values (plus hidden params and optional template table) for one section."""
    hidden_store = _section_hidden_store(fields)
    out: dict[str, Any] = hidden_store.dump() if hidden_store is not None else {}
    for key, widget in fields:
        out[key] = _read_widget(widget)
    if custom_widget is not None and processor_id:
        out[f"{processor_id}_templates"] = custom_widget.get_templates()
    return out


def merge_config_widgets(
    target_preset: dict[str, Any],
    widgets_dict: dict,
    daw_custom_widgets: dict[str, TemplateEditorWidget] | None = None,
) -> None:
    """Merge only built section widgets into *target_preset*, preserving unbuilt sections verbatim."""
    built_w = getattr(widgets_dict, "built_items", None)
    widget_items = list(built_w() if callable(built_w) else widgets_dict.items())
    built_c = getattr(daw_custom_widgets, "built_items", None) if daw_custom_widgets is not None else None
    custom_map: dict[str, TemplateEditorWidget] = (
        dict(built_c()) if callable(built_c) else dict(daw_custom_widgets or {})
    )

    for section, fields in widget_items:
        dp_id = section.removeprefix("daw_processors.") if section.startswith("daw_processors.") else None
        vals = read_section_values(
            fields,
            custom_widget=custom_map.get(dp_id) if dp_id is not None else None,
            processor_id=dp_id,
        )
        apply_section_values_to_preset(target_preset, section, vals)


def read_config_widgets(
    widgets_dict: dict,
    daw_custom_widgets: dict[str, TemplateEditorWidget] | None = None,
) -> dict[str, Any]:
    """Read current widget values into a structured config dict."""
    from sessionpreplib.daw_processors.config_specs import default_daw_config_specs
    from sessionpreplib.detectors import default_detectors

    if daw_custom_widgets is None:
        daw_custom_widgets = {}

    cfg: dict[str, Any] = {
        "analysis": {},
        "presentation": read_section_values(widgets_dict.get("_presentation", [])),
        "detectors": {},
        "processors": {},
        "daw_processors": {},
    }
    if "analysis" in widgets_dict:
        apply_section_values_to_preset(cfg, "analysis", read_section_values(widgets_dict["analysis"]))
    if "gain_staging" in widgets_dict:
        apply_section_values_to_preset(cfg, "gain_staging", read_section_values(widgets_dict["gain_staging"]))

    for det in default_detectors():
        wkey = f"detectors.{det.id}"
        if wkey in widgets_dict:
            cfg["detectors"][det.id] = read_section_values(widgets_dict[wkey])

    for section, fields in widgets_dict.items():
        if section.startswith("processors."):
            cfg["processors"][section.removeprefix("processors.")] = read_section_values(fields)

    for dp_id, _dp_name, _params in default_daw_config_specs():
        wkey = f"daw_processors.{dp_id}"
        if wkey not in widgets_dict:
            continue
        cfg["daw_processors"][dp_id] = read_section_values(
            widgets_dict[wkey],
            custom_widget=daw_custom_widgets.get(dp_id),
            processor_id=dp_id,
        )

    return cfg
