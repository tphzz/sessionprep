"""Pro Tools Preferences widgets: 3-column templates table and Transfer Mode PTSL wiring."""

from __future__ import annotations

from collections.abc import Callable
import os
import platform
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.daw_processors.protools import default_protools_templates_dir
from sessionpreplib.daw_processors.protools_ptx import PROTOOLS_TRIM_PLUGIN_LABELS
from sessionpreplib.models import ParamHelp, ParamSpec
from sessionpreplib.ptx.aax_catalog import AaxTrimAvailability, probe_supported_trim_plugins

from ..theme import COLORS
from .param_form import _PARAM_ROW_STYLE, _RowHelpButton, _build_tooltip
from .section_card import CollapsibleSectionCard, SettingsSectionCard
from .signal_chain_preview import build_protools_signal_chain_preview

_PROTOOLS_TEMPLATES_SPEC = ParamSpec(
    key="protools_templates",
    type=list,
    default=[],
    label="Pro Tools Templates",
    group="Transfer & Templates",
    help=ParamHelp(
        summary=(
            "Named Pro Tools mix templates (.ptxt) selectable in Phase 3. "
            "Group + Name resolves from ~/Documents/Pro Tools/Session Templates on Windows/macOS."
        ),
        what_it_controls=(
            "Configures the list of Pro Tools mix templates offered in Phase 3 DAW Transfer. "
            "On Windows and macOS, Group + Name resolves automatically from "
            "~/Documents/Pro Tools/Session Templates/<group>/<name>.ptxt unless an explicit "
            ".ptxt file path is set. On Linux, an explicit .ptxt path is required."
        ),
        when_to_adjust=(
            "Add one entry for each Pro Tools mix template you routinely start sessions from.",
            "Select a row and click Browse .ptxt\u2026 to point to a template stored outside the "
            "standard Pro Tools folder, or click Clear Path to return to automatic resolution.",
        ),
        interactions=(
            "Templates containing a supported gain plugin on Slot A can also act as donors "
            "during Offline .ptx creation.",
            "Leaving explicit paths empty keeps Config Presets portable across Windows and macOS.",
        ),
        impact_scope="phase3",
    ),
)

PTSL_ONLY_PARAM_KEYS: frozenset[str] = frozenset({
    "protools_temp_dir",
    "protools_company_name",
    "protools_application_name",
    "protools_host",
    "protools_port",
    "protools_command_delay",
    "protools_template_create_timeout",
})

STRIP_SILENCE_DEPENDENT_SUFFIXES: tuple[str, ...] = (
    "threshold_db",
    "min_duration_ms",
    "start_pad_ms",
    "end_pad_ms",
    "micro_fade_ms",
    "detection_ref",
    "all_silent_policy",
)

STRIP_SILENCE_DEPENDENT_KEYS: frozenset[str] = frozenset(
    f"protools_strip_{suffix}" for suffix in STRIP_SILENCE_DEPENDENT_SUFFIXES
)

_PATH_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_GROUP_ROLE = int(Qt.ItemDataRole.UserRole) + 2
_EDITABLE_FLAGS = (
    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable
)
_DISABLED_GROUP_FLAGS = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
_DISABLED_GROUP_PLACEHOLDER = "\u2014"
_DISABLED_GROUP_TOOLTIP = (
    "Template Group is not used when an explicit .ptxt file path is set. "
    "Click Clear Path to edit."
)


def _auto_ptxt_placeholder(group: str, name: str) -> str:
    if platform.system() not in ("Windows", "Darwin"):
        return "(Required on Linux \u2014 click Browse .ptxt\u2026)"
    g = group.strip() or "<group>"
    n = name.strip() or "<name>"
    return f"(Auto \u2014 ~/Documents/Pro Tools/Session Templates/{g}/{n}.ptxt)"


class ProToolsTemplatesWidget(QWidget):
    """Editable 3-column table of Pro Tools mix templates with optional ``.ptxt`` path."""

    templates_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(6)

        top_divider = QFrame()
        top_divider.setFrameShape(QFrame.Shape.HLine)
        top_divider.setStyleSheet(f"color: {COLORS['accent']};")
        layout.addWidget(top_divider)

        header_row = QFrame(self)
        header_row.setObjectName("paramRowContainer")
        header_row.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        header_row.setProperty("selectedRow", False)
        header_row.setStyleSheet(_PARAM_ROW_STYLE)
        hdr_lay = QHBoxLayout(header_row)
        hdr_lay.setContentsMargins(6, 4, 6, 4)
        hdr_lay.setSpacing(6)
        title_lbl = QLabel("<b>Pro Tools Templates</b>", header_row)
        title_lbl.setStyleSheet("background: transparent;")
        help_btn = _RowHelpButton(_PROTOOLS_TEMPLATES_SPEC, header_row)
        tip = _build_tooltip(_PROTOOLS_TEMPLATES_SPEC)
        header_row.setToolTip(tip)
        title_lbl.setToolTip(tip)
        hdr_lay.addWidget(title_lbl, 0)
        hdr_lay.addWidget(help_btn, 0)
        hdr_lay.addStretch(1)
        layout.addWidget(header_row)

        self._param_spec = _PROTOOLS_TEMPLATES_SPEC
        self._param_row_container = header_row
        self._param_row_widgets = (title_lbl,)
        self._param_help_button = help_btn

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self._add_btn = QPushButton("+ Add Template")
        self._browse_btn = QPushButton("Browse .ptxt\u2026")
        self._clear_btn = QPushButton("Clear Path")
        self._remove_btn = QPushButton("Remove")
        for btn in (self._add_btn, self._browse_btn, self._clear_btn, self._remove_btn):
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        self._add_btn.clicked.connect(self._on_add)
        self._browse_btn.clicked.connect(self._on_browse_ptxt)
        self._clear_btn.clicked.connect(self._on_clear_path)
        self._remove_btn.clicked.connect(self._on_remove)
        layout.addLayout(btn_row)

        self._table = self._build_table()
        layout.addWidget(self._table, 1)
        self._sync_selection_buttons()

    def _build_table(self) -> QTableWidget:
        table = QTableWidget()
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(
            ["Template Group", "Template Name", "Optional .ptxt File Path"]
        )
        gh = table.horizontalHeader()
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        gh.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(0, 120)
        gh.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        gh.resizeSection(1, 175)
        gh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setMinimumHeight(88)
        table.setMaximumHeight(160)
        table.itemSelectionChanged.connect(self._sync_selection_buttons)
        table.cellChanged.connect(self._on_cell_changed)
        return table

    def _selected_row(self) -> int:
        sel = self._table.selectionModel()
        if sel is None:
            return -1
        rows = sel.selectedRows()
        return rows[0].row() if rows else -1

    def _sync_selection_buttons(self) -> None:
        row = self._selected_row()
        has_sel = row >= 0
        self._browse_btn.setEnabled(has_sel)
        self._remove_btn.setEnabled(has_sel)
        has_path = bool(self._raw_ptxt_path(row)) if has_sel else False
        self._clear_btn.setEnabled(has_path)

    def _raw_ptxt_path(self, row: int) -> str:
        item = self._table.item(row, 2)
        if item is None:
            return ""
        raw = item.data(_PATH_ROLE)
        return str(raw).strip() if raw else ""

    def _raw_group(self, row: int) -> str:
        item = self._table.item(row, 0)
        if item is None:
            return ""
        raw = item.data(_GROUP_ROLE)
        if raw is not None:
            return str(raw).strip()
        return item.text().strip()

    def _apply_group_item(self, row: int, group: str, has_explicit_path: bool) -> None:
        cleaned = group.strip()
        item = self._table.item(row, 0)
        if item is None:
            item = QTableWidgetItem()
            self._table.setItem(row, 0, item)
        item.setData(_GROUP_ROLE, cleaned)
        if has_explicit_path:
            item.setText(cleaned or _DISABLED_GROUP_PLACEHOLDER)
            item.setFlags(_DISABLED_GROUP_FLAGS)
            item.setForeground(QColor(COLORS["metadata"]))
            item.setToolTip(_DISABLED_GROUP_TOOLTIP)
        else:
            item.setText(cleaned)
            item.setFlags(_EDITABLE_FLAGS)
            item.setData(Qt.ItemDataRole.ForegroundRole, None)
            item.setToolTip("")

    def _apply_path_item(self, row: int, group: str, name: str, raw_path: str) -> None:
        cleaned = raw_path.strip()
        item = self._table.item(row, 2)
        if item is None:
            item = QTableWidgetItem()
            self._table.setItem(row, 2, item)
        item.setData(_PATH_ROLE, cleaned)
        if cleaned:
            item.setText(cleaned)
            item.setData(Qt.ItemDataRole.ForegroundRole, None)
        else:
            item.setText(_auto_ptxt_placeholder(group, name))
            item.setForeground(QColor(COLORS["metadata"]))
        self._apply_group_item(row, group, bool(cleaned))

    def set_templates(self, templates: list[dict[str, Any]]) -> None:
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._table.setRowCount(len(templates))
        for row, tpl in enumerate(templates):
            group = str(tpl.get("group", "") or "").strip()
            name = str(tpl.get("name", "") or "").strip()
            ptxt_path = str(tpl.get("ptxt_path") or tpl.get("path") or "").strip()
            self._table.setItem(row, 1, QTableWidgetItem(name))
            self._apply_path_item(row, group, name, ptxt_path)
        self._table.blockSignals(False)
        self._sync_selection_buttons()

    def get_templates(self) -> list[dict[str, Any]]:
        templates: list[dict[str, Any]] = []
        for row in range(self._table.rowCount()):
            n_item = self._table.item(row, 1)
            group = self._raw_group(row)
            name = n_item.text().strip() if n_item else ""
            ptxt_path = self._raw_ptxt_path(row)
            if name or group or ptxt_path:
                entry: dict[str, Any] = {"group": group, "name": name}
                if ptxt_path:
                    entry["ptxt_path"] = ptxt_path
                templates.append(entry)
        return templates

    def _on_cell_changed(self, row: int, col: int) -> None:
        self._table.blockSignals(True)
        n_item = self._table.item(row, 1)
        name = n_item.text().strip() if n_item else ""
        if col == 2:
            group = self._raw_group(row)
            p_item = self._table.item(row, 2)
            entered = p_item.text().strip() if p_item else ""
            placeholder = _auto_ptxt_placeholder(group, name)
            raw = "" if (not entered or entered == placeholder or entered.startswith("(Auto \u2014 ") or entered.startswith("(Required on Linux")) else entered
            self._apply_path_item(row, group, name, raw)
        elif col == 0 and not self._raw_ptxt_path(row):
            g_item = self._table.item(row, 0)
            group = g_item.text().strip() if g_item else ""
            self._apply_path_item(row, group, name, "")
        elif not self._raw_ptxt_path(row):
            self._apply_path_item(row, self._raw_group(row), name, "")
        self._table.blockSignals(False)
        self._sync_selection_buttons()
        self.templates_changed.emit()

    def _on_add(self) -> None:
        row = self._table.rowCount()
        self._table.blockSignals(True)
        self._table.setRowCount(row + 1)
        self._table.setItem(row, 1, QTableWidgetItem(""))
        self._apply_path_item(row, "", "", "")
        self._table.blockSignals(False)
        self._table.setCurrentCell(row, 0)
        first_item = self._table.item(row, 0)
        if first_item is not None:
            self._table.editItem(first_item)
        self._sync_selection_buttons()
        self.templates_changed.emit()

    def _browse_start_dir(self, row: int) -> str:
        raw = self._raw_ptxt_path(row)
        if raw:
            try:
                return str(Path(raw).expanduser())
            except (OSError, RuntimeError, ValueError):
                return raw
        try:
            default_dir = default_protools_templates_dir()
        except (OSError, RuntimeError):
            return ""
        if default_dir is None:
            return ""
        group = self._raw_group(row)
        if group:
            try:
                base_resolved = default_dir.resolve()
                group_resolved = (default_dir / group).resolve()
                if group_resolved.is_relative_to(base_resolved) and group_resolved.is_dir():
                    return str(group_resolved)
            except (OSError, ValueError):
                pass
        for candidate in (default_dir, default_dir.parent, default_dir.parent.parent):
            try:
                if candidate.is_dir():
                    return str(candidate)
            except (OSError, ValueError):
                continue
        return ""

    def _on_browse_ptxt(self) -> None:
        row = self._selected_row()
        if row < 0:
            return
        start = self._browse_start_dir(row)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Pro Tools Template (.ptxt)",
            start,
            "Pro Tools Templates (*.ptxt *.ptx);;All Files (*)",
        )
        if not path:
            return
        self._table.blockSignals(True)
        n_item = self._table.item(row, 1)
        group = self._raw_group(row)
        name = n_item.text().strip() if n_item else ""
        if not name:
            name = os.path.splitext(os.path.basename(path))[0]
            self._table.setItem(row, 1, QTableWidgetItem(name))
        self._apply_path_item(row, group, name, path)
        self._table.blockSignals(False)
        self._sync_selection_buttons()
        self.templates_changed.emit()

    def _on_clear_path(self) -> None:
        row = self._selected_row()
        if row < 0 or not self._raw_ptxt_path(row):
            return
        self._table.blockSignals(True)
        n_item = self._table.item(row, 1)
        group = self._raw_group(row)
        name = n_item.text().strip() if n_item else ""
        self._apply_path_item(row, group, name, "")
        self._table.blockSignals(False)
        self._sync_selection_buttons()
        self.templates_changed.emit()

    def _on_remove(self) -> None:
        row = self._selected_row()
        if row < 0:
            return
        self._table.removeRow(row)
        self._sync_selection_buttons()
        self.templates_changed.emit()


def _set_param_row_enabled(widget: QWidget, enabled: bool) -> None:
    widget.setEnabled(enabled)
    for companion in getattr(widget, "_param_row_widgets", ()):
        companion.setEnabled(enabled)


def install_protools_mode_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
    templates_widget: ProToolsTemplatesWidget,
) -> None:
    """Mount templates table, live Signal Chain Preview, and collapsible PTSL Transfer Mode wiring."""
    by_key = dict(widgets)
    cards: dict[str, SettingsSectionCard] = getattr(page, "_section_cards", {})

    transfer_card = cards.get("Transfer & Templates")
    if transfer_card is not None:
        transfer_card.add_extra_widget(templates_widget)
    else:
        layout = page.layout()
        if isinstance(layout, QVBoxLayout):
            layout.insertWidget(min(3, layout.count()), templates_widget)
    page._extra_help_widgets = [templates_widget]  # type: ignore[attr-defined]

    gain_card = cards.get("Gain Staging & Bus Calibration")
    preview = build_protools_signal_chain_preview(widgets)
    if gain_card is not None:
        gain_card.add_extra_widget(preview)
    page._signal_chain_preview = preview  # type: ignore[attr-defined]

    ptsl_card = cards.get("PTSL Connection Settings")
    page._ptsl_section_card = ptsl_card  # type: ignore[attr-defined]
    mode_combo = by_key.get("protools_transfer_backend")
    ptsl_widgets = [by_key[k] for k in PTSL_ONLY_PARAM_KEYS if k in by_key]

    def apply_mode() -> None:
        backend = mode_combo.currentData() if isinstance(mode_combo, QComboBox) else "offline_ptx"
        is_offline = str(backend or "offline_ptx") == "offline_ptx"
        for w in ptsl_widgets:
            _set_param_row_enabled(w, not is_offline)
        if isinstance(ptsl_card, CollapsibleSectionCard):
            if is_offline:
                ptsl_card.set_badge("Inactive in Offline .ptx mode", tone="muted")
                ptsl_card.set_expanded(False)
            else:
                ptsl_card.set_badge("Active in Live PTSL mode", tone="info")
                ptsl_card.set_expanded(True)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _idx: apply_mode())
    apply_mode()


def install_strip_silence_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
    *,
    prefix: str = "protools_strip_",
) -> Callable[[], None]:
    """Bind dynamic scope badge and dependent-row enable state for Strip Silence."""
    by_key = dict(widgets)
    scope_combo = by_key.get(f"{prefix}scope")
    dependent = [
        by_key[k]
        for suffix in STRIP_SILENCE_DEPENDENT_SUFFIXES
        if (k := f"{prefix}{suffix}") in by_key
    ]
    cards = getattr(page, "_section_cards", {})
    strip_card = cards.get("Strip Silence (Subclip Placement)")

    def apply_scope() -> None:
        scope = str(scope_combo.currentData() or "group_opt_in") if isinstance(scope_combo, QComboBox) else "group_opt_in"
        is_off = scope == "off"
        for w in dependent:
            _set_param_row_enabled(w, not is_off)
        if isinstance(strip_card, SettingsSectionCard):
            if scope == "off":
                strip_card.set_badge("Off", tone="muted")
            elif scope == "all_tracks":
                strip_card.set_badge("All Tracks", tone="attention")
            else:
                strip_card.set_badge("Group Opt-In", tone="info")

    if isinstance(scope_combo, QComboBox):
        scope_combo.currentIndexChanged.connect(lambda _idx: apply_scope())
    apply_scope()
    return apply_scope


def install_protools_strip_silence_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
) -> Callable[[], None]:
    """Bind dynamic scope badge and dependent-row enable state for Pro Tools Strip Silence."""
    return install_strip_silence_wiring(page, widgets, prefix="protools_strip_")


_NO_CACHE_TOOLTIP_NOTE = (
    "Local Pro Tools AAX plugin cache not found on this machine; "
    "all supported gain plugins remain selectable."
)
_TRIM_WARNING_COMBO_STYLE = (
    f"QComboBox {{ border: 1px solid {COLORS['attention']}; color: {COLORS['attention']}; }} "
    f"QComboBox:focus {{ border: 2px solid {COLORS['information']}; color: {COLORS['attention']}; }}"
)
_TRIM_WARNING_BANNER_STYLE = (
    "QWidget#protoolsTrimWarningBanner { background-color: #2a251b; "
    f"border: 1px solid #4a3f29; border-left: 3px solid {COLORS['attention']}; border-radius: 3px; }}"
)


def _build_trim_warning_banner() -> tuple[QWidget, QLabel]:
    banner = QWidget()
    banner.setObjectName("protoolsTrimWarningBanner")
    banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    banner.setStyleSheet(_TRIM_WARNING_BANNER_STYLE)
    b_lay = QHBoxLayout(banner)
    b_lay.setContentsMargins(10, 6, 10, 6)
    label = QLabel("")
    label.setWordWrap(True)
    label.setStyleSheet("border: none; background: transparent; color: #f0c060; font-size: 9pt;")
    b_lay.addWidget(label, 1)
    banner.setVisible(False)
    return banner, label


def _find_param_row_layout(page: QWidget, target: QWidget) -> QVBoxLayout | None:
    direct = getattr(target, "_param_row_layout", None)
    if isinstance(direct, QVBoxLayout):
        return direct
    outer = page.layout()
    if not isinstance(outer, QVBoxLayout):
        return None
    companions: tuple[QWidget, ...] = tuple(getattr(target, "_param_row_widgets", ()))
    sub_label = companions[1] if len(companions) >= 2 else None
    for i in range(outer.count()):
        item = outer.itemAt(i)
        sub_lay = item.layout() if item is not None else None
        if not isinstance(sub_lay, QVBoxLayout):
            continue
        if sub_label is not None and sub_lay.indexOf(sub_label) >= 0:
            return sub_lay
    return None


def _apply_aax_trim_combo_items(
    combo: QComboBox,
    avail: AaxTrimAvailability,
    base_labels: dict[str, str],
) -> None:
    model = combo.model()
    std_model = model if isinstance(model, QStandardItemModel) else None
    for idx in range(combo.count()):
        pid = str(combo.itemData(idx) or "auto").strip().lower()
        base = base_labels.get(pid, combo.itemText(idx))
        item = std_model.item(idx) if std_model is not None else None
        if not avail.cache_available or avail.is_available(pid):
            combo.setItemText(idx, base)
            if item is not None:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
                if avail.cache_available and pid == "trim":
                    item.setToolTip("Avid Trim ships with Pro Tools and is always available.")
                elif avail.cache_available and pid in ("trackcontrol", "protility"):
                    item.setToolTip(f"{base} verified in local Pro Tools AAX plugin cache.")
                else:
                    item.setToolTip("")
        else:
            combo.setItemText(idx, f"{base} (not installed)")
            if item is not None:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setToolTip(f"{base} was not found in the local Pro Tools AAX plugin cache.")


def _install_no_cache_tooltip_hook(combo: QComboBox) -> None:
    orig_set_ref = getattr(combo, "_set_param_reference", None)

    def _append_no_cache_tip() -> None:
        tip = combo.toolTip()
        if _NO_CACHE_TOOLTIP_NOTE not in tip:
            sep = "<br/><br/>" if tip else ""
            combo.setToolTip(f"{tip}{sep}<i>{_NO_CACHE_TOOLTIP_NOTE}</i>")

    if callable(orig_set_ref):
        def _wrapped_set_ref(*args: Any, **kwargs: Any) -> None:
            orig_set_ref(*args, **kwargs)
            _append_no_cache_tip()

        combo._set_param_reference = _wrapped_set_ref  # type: ignore[attr-defined]
    _append_no_cache_tip()


def install_protools_trim_plugin_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
    *,
    availability: AaxTrimAvailability | None = None,
) -> Callable[[], None]:
    """Bind AAX cache cross-validation gating and inline recovery banner to ``protools_trim_plugin``."""
    combo = dict(widgets).get("protools_trim_plugin")
    if not isinstance(combo, QComboBox):
        return lambda: None
    avail = availability if availability is not None else probe_supported_trim_plugins()
    base_labels = {
        str(combo.itemData(i) or "auto").strip().lower(): (
            PROTOOLS_TRIM_PLUGIN_LABELS.get(str(combo.itemData(i) or "auto").strip().lower())
            or combo.itemText(i)
        )
        for i in range(combo.count())
    }
    _apply_aax_trim_combo_items(combo, avail, base_labels)
    if not avail.cache_available:
        _install_no_cache_tooltip_hook(combo)

    banner, banner_label = _build_trim_warning_banner()
    row_layout = _find_param_row_layout(page, combo)
    page_layout = page.layout()
    if row_layout is not None:
        row_layout.addWidget(banner)
    elif isinstance(page_layout, QVBoxLayout):
        page_layout.addWidget(banner)

    def sync_warning() -> None:
        pid = str(combo.currentData() or "auto").strip().lower()
        if avail.cache_available and not avail.is_available(pid):
            base = base_labels.get(pid, pid)
            banner_label.setText(
                f"\u26a0 {base} was not found in the local Pro Tools AAX plugin cache. "
                "Your saved setting is preserved; donor-free Slot A auto-insertion will be skipped "
                "unless the template provides a donor. Choose an installed plugin or click Reset to revert."
            )
            banner.setVisible(True)
            combo.setStyleSheet(_TRIM_WARNING_COMBO_STYLE)
        else:
            banner.setVisible(False)
            combo.setStyleSheet("")

    combo._trim_warning_banner = banner  # type: ignore[attr-defined]
    combo._aax_trim_availability = avail  # type: ignore[attr-defined]
    combo.currentIndexChanged.connect(lambda _idx: sync_warning())
    sync_warning()
    return sync_warning
