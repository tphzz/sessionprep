"""Phase 2 Groups controller: group editor tab, colors, auto-group, linked levels."""

from __future__ import annotations

from collections.abc import Callable
import copy
import os
import re
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QSignalBlocker, QSize, Qt, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from sessionpreplib.daw_processor import track_has_baked_gain
from sessionpreplib.gain_staging import apply_group_gains, sync_output_track_gain_state
from sessionpreplib.models import GAIN_STAGING_OFF
from sessionpreplib.strip_silence import default_group_strip_silence

from ..prefs.groups_table_layout import apply_groups_table_layout
from ..settings import build_defaults
from ..shell import MainWindowShell
from ..searchable_combo import SearchableBatchComboBox
from ..state import WorkspaceState
from ..theme import COLORS, PT_DEFAULT_COLORS
from ..widgets import BatchComboBox, ColorPickerButton, TableCellComboBox
from . import group_utils
from .groups_tab import SESSION_GROUPS_COL_SPEC, GroupsTabWidget
from .table_widgets import TrackCol, _SortableItem, _TAB_GROUPS

if TYPE_CHECKING:
    from PySide6.QtWidgets import QTabWidget
    from .table_widgets import _DraggableTrackTable

_GROUP_DIRTY_BG = QColor("#3a3121")
_GROUP_NONE_LABEL = group_utils.GROUP_NONE_LABEL


def match_track_to_group(filename: str, groups: list[dict[str, Any]]) -> str | None:
    """Match *filename* against ordered group rules, picking the longest match."""
    stem = os.path.splitext(filename)[0].lower()
    matched_group: str | None = None
    best_len = 0
    for group in groups:
        pattern = group.get("match_pattern", "").strip()
        if not pattern:
            continue
        method = group.get("match_method", "contains")
        if method == "regex":
            try:
                match = re.search(pattern, stem, re.IGNORECASE)
            except re.error:
                continue
            if match and (match.end() - match.start()) > best_len:
                best_len = match.end() - match.start()
                matched_group = group["name"]
        else:
            for tok in (t.strip().lower() for t in pattern.split(",") if t.strip()):
                if tok in stem and len(tok) > best_len:
                    best_len = len(tok)
                    matched_group = group["name"]
    return matched_group


class GroupsController(QObject):
    """Owns the session-local Groups tab, track group combos, auto-group, and linked gains."""

    groups_modified = Signal()
    setup_table_refresh_requested = Signal()
    file_tab_refresh_requested = Signal(object)
    mode_cells_refresh_requested = Signal()
    post_gain_rebalanced = Signal()
    track_gains_changed = Signal()
    prepare_stale_requested = Signal()
    detail_tab_dirty_changed = Signal(int, str, bool)
    auto_fit_requested = Signal()

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        track_table: _DraggableTrackTable,
        detail_tabs: QTabWidget | None = None,
        on_find_table_row: Callable[[str], int] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._track_table = track_table
        self._detail_tabs = detail_tabs
        self._on_find_table_row = on_find_table_row

        self.page = GroupsTabWidget()
        self.populate_group_preset_combo()
        self._connect_page_signals()

    def _connect_page_signals(self) -> None:
        p = self.page
        p.group_preset_combo.currentTextChanged.connect(self.on_group_preset_changed)
        p.revert_btn.clicked.connect(self.merge_groups_from_preset)
        p.table.verticalHeader().sectionMoved.connect(self._on_row_moved)
        p.table.cellChanged.connect(self._on_cell_changed)
        p.add_btn.clicked.connect(self.add_group_row)
        p.remove_btn.clicked.connect(self.remove_selected_group_row)
        p.sort_az_btn.clicked.connect(self.sort_groups_az)

    def clear_workspace(self) -> None:
        self.page.table.setRowCount(0)

    # ── Preset combo & colors ────────────────────────────────────────────

    def populate_group_preset_combo(self) -> None:
        combo = self.page.group_preset_combo
        presets = self._state.config.get(
            "group_presets", build_defaults().get("group_presets", {})
        )
        active = self._state.active_session_preset
        combo.blockSignals(True)
        combo.clear()
        for name in presets:
            combo.addItem(name)
        idx = combo.findText(active)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        elif combo.count() > 0:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def color_names_from_config(self) -> list[str]:
        return group_utils.color_names_from_config(self._state.config)

    def color_argb_by_name(self, name: str) -> str | None:
        return group_utils.color_argb_by_name(self._state.config, name)

    @staticmethod
    def color_swatch_icon(argb: str, size: int = 16) -> QIcon:
        return group_utils.color_swatch_icon(argb, size)

    def tint_group_color(
        self, group_name: str | None, gcm: dict[str, str] | None = None
    ) -> QColor | None:
        return group_utils.tint_group_color(self._state, group_name, gcm)

    def apply_row_group_color(
        self,
        row: int,
        group_name: str | None,
        gcm: dict[str, str] | None = None,
        table: Any = None,
    ) -> None:
        target = self._track_table if table is None else table
        group_utils.apply_row_group_color(target, self._state, row, group_name, gcm)

    def normalize_session_groups(self, groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return group_utils.normalize_session_groups(self._state.config, groups)

    # ── Group lookup maps ────────────────────────────────────────────────

    def group_combo_items(self) -> list[str]:
        return group_utils.group_combo_items(self._state)

    def gain_linked_map(self) -> dict[str, bool]:
        return group_utils.gain_linked_map(self._state)

    def group_display_name(self, name: str, glm: dict[str, bool] | None = None) -> str:
        return group_utils.group_display_name(self._state, name, glm)

    def group_rank_map(self) -> dict[str, int]:
        return group_utils.group_rank_map(self._state)

    def group_color_map(self) -> dict[str, str]:
        return group_utils.group_color_map(self._state)

    # ── Groups tab row operations ────────────────────────────────────────

    def _set_tab_row(
        self,
        row: int,
        name: str,
        color: str,
        gain_linked: bool,
        daw_target: str = "",
        match_method: str = "contains",
        match_pattern: str = "",
        *,
        strip_silence: bool | None = None,
        colors: list[dict[str, str]] | None = None,
    ) -> None:
        table = self.page.table
        name_item = QTableWidgetItem(name)
        name_item.setData(Qt.ItemDataRole.UserRole, name)
        eff_strip = (
            default_group_strip_silence(name, is_new_group=False)
            if strip_silence is None
            else bool(strip_silence)
        )
        name_item.setData(Qt.ItemDataRole.UserRole + 1, eff_strip)
        table.setItem(row, 0, name_item)

        palette = self._state.config.get("colors", PT_DEFAULT_COLORS) if colors is None else colors
        color_picker = ColorPickerButton(palette, table, initial_color=color)
        color_picker.colorChanged.connect(self._on_tab_color_changed)
        table.setCellWidget(row, 1, color_picker)

        chk = QCheckBox()
        chk.setChecked(gain_linked)
        chk.toggled.connect(lambda *_: self.sync_session_groups())
        chk_container = QWidget()
        chk_layout = QHBoxLayout(chk_container)
        chk_layout.setContentsMargins(0, 0, 0, 0)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk_layout.addWidget(chk)
        table.setCellWidget(row, 2, chk_container)

        table.setItem(row, 3, QTableWidgetItem(daw_target))

        match_combo = TableCellComboBox()
        match_combo.addItems(["contains", "regex"])
        mi = match_combo.findText(match_method)
        if mi >= 0:
            match_combo.setCurrentIndex(mi)
        match_combo.currentTextChanged.connect(
            lambda _t, combo=match_combo: self._validate_pattern_for_combo(combo)
        )
        match_combo.currentTextChanged.connect(lambda *_: self.sync_session_groups())
        table.setCellWidget(row, 4, match_combo)

        table.setItem(row, 5, QTableWidgetItem(match_pattern))
        self._validate_pattern(row)

    def _apply_groups_tab_layout(self) -> None:
        apply_groups_table_layout(self.page.table, SESSION_GROUPS_COL_SPEC)

    def _on_tab_color_changed(self, _name: str = "") -> None:
        self._apply_groups_tab_layout()
        self.sync_session_groups()

    def populate_groups_tab(self) -> None:
        self._state.session_groups = self.normalize_session_groups(self._state.session_groups)
        table = self.page.table
        colors = self._state.config.get("colors", PT_DEFAULT_COLORS)
        was_updates = table.updatesEnabled()
        table.setUpdatesEnabled(False)
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            table.setRowCount(len(self._state.session_groups))
            for row, g in enumerate(self._state.session_groups):
                self._set_tab_row(
                    row,
                    g["name"],
                    g.get("color", ""),
                    g.get("gain_linked", False),
                    g.get("daw_target", ""),
                    g.get("match_method", "contains"),
                    g.get("match_pattern", ""),
                    strip_silence=g.get("strip_silence"),
                    colors=colors,
                )
        finally:
            table.blockSignals(False)
            self._apply_groups_tab_layout()
            self.refresh_dirty_indicators()
            table.setUpdatesEnabled(was_updates)

    def read_session_groups(self) -> list[dict[str, Any]]:
        return _read_groups_table(self.page.table, range(self.page.table.rowCount()))

    @staticmethod
    def _group_names_in_table(table: QTableWidget, exclude_row: int = -1) -> set[str]:
        names: set[str] = set()
        for r in range(table.rowCount()):
            if r == exclude_row:
                continue
            item = table.item(r, 0)
            if item and (text := item.text().strip()):
                names.add(text)
        return names

    def _unique_group_name(self, base: str = "New Group") -> str:
        existing = self._group_names_in_table(self.page.table)
        if base not in existing:
            return base
        n = 2
        while f"{base} {n}" in existing:
            n += 1
        return f"{base} {n}"

    def _on_cell_changed(self, row: int, col: int) -> None:
        if col == 3:
            self._apply_groups_tab_layout()
            self.sync_session_groups()
            return
        if col == 5:
            self._validate_pattern(row)
            self.sync_session_groups()
            return
        if col != 0:
            return
        table = self.page.table
        item = table.item(row, 0)
        if not item:
            return
        name = item.text().strip()
        if name in self._group_names_in_table(table, exclude_row=row):
            table.blockSignals(True)
            item.setText(self._unique_group_name(name))
            table.blockSignals(False)
        old_name = item.data(Qt.ItemDataRole.UserRole)
        new_name = item.text().strip()
        if old_name != new_name:
            table.blockSignals(True)
            item.setData(Qt.ItemDataRole.UserRole, new_name)
            table.blockSignals(False)
            session = self._state.session
            if old_name and session:
                for members in (
                    session.tracks,
                    session.output_tracks,
                    session.transfer_manifest,
                    session.base_transfer_manifest,
                ):
                    for member in members:
                        if member.group == old_name:
                            member.group = new_name or None
        self._apply_groups_tab_layout()
        self.sync_session_groups()

    def _validate_pattern_for_combo(self, combo: QWidget) -> None:
        table = self.page.table
        for row in range(table.rowCount()):
            if table.cellWidget(row, 4) is combo:
                self._validate_pattern(row)
                return

    def _validate_pattern(self, row: int) -> None:
        table = self.page.table
        match_combo: Any = table.cellWidget(row, 4)
        pattern_item = table.item(row, 5)
        if not pattern_item:
            return
        method = match_combo.currentText() if match_combo else "contains"
        pattern = pattern_item.text().strip()
        with QSignalBlocker(table):
            if method == "regex" and pattern:
                try:
                    re.compile(pattern)
                    pattern_item.setForeground(QColor("#4ec94e"))
                    pattern_item.setToolTip(pattern)
                except re.error as exc:
                    pattern_item.setForeground(QColor("#e05050"))
                    pattern_item.setToolTip(f"Invalid regex: {exc}")
            else:
                pattern_item.setForeground(QColor("#cccccc"))
                pattern_item.setToolTip(pattern)

    def sync_session_groups(self) -> None:
        self._state.session_groups = self.read_session_groups()
        self.refresh_group_combos()
        self.refresh_dirty_indicators()
        self.groups_modified.emit()

    @Slot()
    def add_group_row(self) -> None:
        table = self.page.table
        row = table.rowCount()
        color_names = self.color_names_from_config()
        default_color = color_names[0] if color_names else ""
        new_name = self._unique_group_name()
        with QSignalBlocker(table):
            table.insertRow(row)
            self._set_tab_row(
                row, new_name, default_color, False,
                strip_silence=default_group_strip_silence(new_name, is_new_group=True),
            )
        self._apply_groups_tab_layout()
        table.scrollToBottom()
        item = table.item(row, 0)
        if item is not None:
            table.editItem(item)
        self.sync_session_groups()

    @Slot()
    def remove_selected_group_row(self) -> None:
        row = self.page.table.currentRow()
        if row >= 0:
            self.page.table.removeRow(row)
            self._apply_groups_tab_layout()
            self.sync_session_groups()

    def _on_row_moved(self, _logical: int, _old_visual: int, _new_visual: int) -> None:
        table = self.page.table
        vh = table.verticalHeader()
        n = table.rowCount()
        visual_to_logical = sorted(range(n), key=vh.visualIndex)
        ordered = _read_groups_table(table, visual_to_logical)

        vh.blockSignals(True)
        table.blockSignals(True)
        for i in range(n):
            vh.moveSection(vh.visualIndex(i), i)
        table.setRowCount(0)
        table.setRowCount(len(ordered))
        for row, entry in enumerate(ordered):
            self._set_tab_row(
                row,
                entry["name"],
                entry["color"],
                entry["gain_linked"],
                entry.get("daw_target", ""),
                entry.get("match_method", "contains"),
                entry.get("match_pattern", ""),
                strip_silence=entry.get("strip_silence"),
            )
        table.blockSignals(False)
        vh.blockSignals(False)
        self._apply_groups_tab_layout()
        self._state.session_groups = ordered
        self.refresh_group_combos()
        self.refresh_dirty_indicators()

    @Slot()
    def sort_groups_az(self) -> None:
        groups = self.read_session_groups()
        groups.sort(key=lambda g: g["name"].lower())
        self._state.session_groups = groups
        self.populate_groups_tab()
        self.refresh_group_combos()
        self.refresh_dirty_indicators()

    @Slot()
    def merge_groups_from_preset(self, *, refresh_table: bool = True) -> None:
        presets = self._state.config.get(
            "group_presets", build_defaults().get("group_presets", {})
        )
        preset = presets.get(self._state.active_session_preset, presets.get("Default", []))
        new_groups = self.normalize_session_groups(copy.deepcopy(preset))
        new_names = {g["name"].strip().lower() for g in new_groups}
        if self._state.session:
            for track in self._state.session.tracks:
                if track.group is not None and track.group.strip().lower() not in new_names:
                    track.group = None
        self._state.session_groups = new_groups
        self.populate_groups_tab()
        if refresh_table:
            self.refresh_group_combos()
        self.refresh_dirty_indicators()

    @Slot(str)
    def on_group_preset_changed(self, preset_name: str) -> None:
        presets = self._state.config.get(
            "group_presets", build_defaults().get("group_presets", {})
        )
        if preset_name not in presets:
            return
        self._state.active_session_preset = preset_name
        self.merge_groups_from_preset()

    # ── Dirty indicators ─────────────────────────────────────────────────

    def selected_group_preset_groups(self) -> list[dict[str, Any]]:
        presets = self._state.config.get(
            "group_presets", build_defaults().get("group_presets", {})
        )
        preset = presets.get(self._state.active_session_preset, presets.get("Default", []))
        return self.normalize_session_groups(preset)

    def groups_dirty_cells(self) -> dict[int, set[int]]:
        if not self._state.session:
            return {}
        current = self.normalize_session_groups(self.read_session_groups())
        preset = self.selected_group_preset_groups()
        dirty: dict[int, set[int]] = {}
        preset_by_name = {group["name"]: group for group in preset}
        keys_by_col = {
            0: "name",
            1: "color",
            2: "gain_linked",
            3: "daw_target",
            4: "match_method",
            5: "match_pattern",
        }
        for row, group in enumerate(current):
            if row < len(preset) and group == preset[row]:
                continue
            baseline = preset_by_name.get(group["name"])
            if baseline is None:
                dirty[row] = set(keys_by_col)
                continue
            changed = {col for col, key in keys_by_col.items() if group.get(key) != baseline.get(key)}
            if changed:
                dirty[row] = changed
        return dirty

    def groups_tab_is_dirty(self) -> bool:
        if not self._state.session:
            return False
        if (
            self._detail_tabs is not None
            and not self._detail_tabs.isTabEnabled(_TAB_GROUPS)
            and not self._state.session_groups
        ):
            return False
        current = self.normalize_session_groups(self.read_session_groups())
        return current != self.selected_group_preset_groups()

    def refresh_dirty_indicators(self) -> None:
        dirty_cells = self.groups_dirty_cells()
        table = self.page.table
        table.blockSignals(True)
        try:
            for row in range(table.rowCount()):
                for col in range(table.columnCount()):
                    self._set_cell_dirty(row, col, col in dirty_cells.get(row, set()))
        finally:
            table.blockSignals(False)
        self.detail_tab_dirty_changed.emit(_TAB_GROUPS, "Groups", self.groups_tab_is_dirty())

    def _set_cell_dirty(self, row: int, col: int, dirty: bool) -> None:
        table = self.page.table
        item = table.item(row, col)
        brush = QBrush(_GROUP_DIRTY_BG) if dirty else QBrush()
        if item is not None:
            item.setBackground(brush)
        widget = table.cellWidget(row, col)
        if widget is None:
            return
        if widget.property("sessionDirty") != dirty:
            widget.setProperty("sessionDirty", dirty)
        if isinstance(widget, ColorPickerButton):
            widget.setDirtyIndicator(dirty)
        else:
            css = f"background-color: {_GROUP_DIRTY_BG.name()};" if dirty else ""
            if widget.styleSheet() != css:
                widget.setStyleSheet(css)
        tip = "Changed from selected preset" if dirty else ""
        if widget.toolTip() != tip:
            widget.setToolTip(tip)

    # ── Auto-group ───────────────────────────────────────────────────────

    @Slot()
    def auto_group(self) -> None:
        session = self._state.session
        if not session:
            return
        ok_tracks = [t for t in session.tracks if t.status == "OK"]
        if not ok_tracks:
            return
        reply = QMessageBox.question(
            self._shell.dialog_parent(),
            "Auto-Group",
            f"Auto-Group will reassign all {len(ok_tracks)} tracks based on matching rules.\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        assigned = self._apply_auto_group_matches(ok_tracks)
        self.auto_fit_group_column()
        self.apply_linked_group_levels()
        self._shell.show_status(f"Auto-Group: assigned {assigned} of {len(ok_tracks)} tracks")

    def _apply_auto_group_matches(self, ok_tracks: list[Any]) -> int:
        glm = self.gain_linked_map()
        gcm = self.group_color_map()
        grm = self.group_rank_map()
        assigned = 0
        self._track_table.setSortingEnabled(False)
        for track in ok_tracks:
            matched = match_track_to_group(track.filename, self._state.session_groups)
            track.group = matched
            if matched:
                assigned += 1
            row = self._on_find_table_row(track.filename) if self._on_find_table_row else -1
            if row >= 0:
                self._update_track_group_cell(row, matched, glm, grm, gcm)
        self._track_table.setSortingEnabled(True)
        return assigned

    def _update_track_group_cell(
        self,
        row: int,
        group_name: str | None,
        glm: dict[str, bool],
        grm: dict[str, int],
        gcm: dict[str, str],
    ) -> None:
        w = self._track_table.cellWidget(row, TrackCol.GROUP)
        if isinstance(w, BatchComboBox):
            w.blockSignals(True)
            _select_combo_group(w, group_name)
            w.blockSignals(False)
        display = self.group_display_name(group_name, glm) if group_name else _GROUP_NONE_LABEL
        rank = grm.get(group_name, len(grm)) if group_name else len(grm)
        sort_item = self._track_table.item(row, TrackCol.GROUP)
        if isinstance(sort_item, _SortableItem):
            sort_item.setText(display)
            sort_item._sort_key = rank
        self.apply_row_group_color(row, group_name, gcm)

    # ── Track table Group column (col 6) ─────────────────────────────────

    def _populate_group_combo_widget(
        self, combo: BatchComboBox, glm: dict[str, bool], gcm: dict[str, str]
    ) -> None:
        combo.setIconSize(QSize(16, 16))
        combo.addItem(_GROUP_NONE_LABEL)
        combo.setItemData(0, None, Qt.ItemDataRole.UserRole)
        for i, gname in enumerate(g["name"] for g in self._state.session_groups):
            disp = self.group_display_name(gname, glm)
            argb = gcm.get(gname)
            if argb:
                combo.addItem(self.color_swatch_icon(argb), disp)
            else:
                combo.addItem(disp)
            combo.setItemData(i + 1, gname, Qt.ItemDataRole.UserRole)

    def create_group_combo(self, row: int, track: Any) -> None:
        glm = self.gain_linked_map()
        display = self.group_display_name(track.group, glm) if track.group else _GROUP_NONE_LABEL
        grm = self.group_rank_map()
        rank = grm.get(track.group, len(grm)) if track.group else len(grm)
        self._track_table.setItem(row, TrackCol.GROUP, _SortableItem(display, rank))

        combo = SearchableBatchComboBox(
            filter_placeholder="Filter groups\u2026",
            empty_text="No matching groups",
        )
        self._populate_group_combo_widget(combo, glm, self.group_color_map())
        combo.blockSignals(True)
        _select_combo_group(combo, track.group)
        combo.blockSignals(False)
        combo.setProperty("track_filename", track.filename)
        css = f"QComboBox {{ color: {COLORS['text']}; }}"
        if getattr(self._track_table, "_batch_depth", 0) > 0:
            combo.setProperty("_base_ss", css)
        else:
            combo.setStyleSheet(css)
        combo.textActivated.connect(lambda text, c=combo: self.on_group_changed(text, c))
        self._track_table.setCellWidget(row, TrackCol.GROUP, combo)

    def on_group_changed(self, text: str, combo: Any = None) -> None:
        if combo is None:
            combo = self.sender()
        session = self._state.session
        if not combo or not session:
            return
        fname = combo.property("track_filename")
        track = next((t for t in session.tracks if t.filename == fname), None) if fname else None
        if not track:
            return
        new_group = combo.currentData(Qt.ItemDataRole.UserRole)

        if getattr(combo, "batch_mode", False) or combo.property("_batch_mode"):
            combo.setProperty("_batch_mode", False)
            combo.batch_mode = False
            self._apply_batch_group_change(track, new_group, text)
        else:
            if track.group == new_group:
                return
            track.group = new_group
            grm = self.group_rank_map()
            rank = grm.get(new_group, len(grm)) if new_group else len(grm)
            row = self._on_find_table_row(fname) if self._on_find_table_row else -1
            if row >= 0:
                sort_item = self._track_table.item(row, TrackCol.GROUP)
                if isinstance(sort_item, _SortableItem):
                    sort_item.setText(text)
                    sort_item._sort_key = rank
                self.apply_row_group_color(row, new_group)
        self.auto_fit_group_column()
        self.apply_linked_group_levels()

    def _apply_batch_group_change(self, track: Any, new_group: str | None, display: str) -> None:
        session = self._state.session
        assert session is not None
        track.group = new_group
        batch_keys = self._track_table.batch_selected_keys()
        track_map = {t.filename: t for t in session.tracks}
        gcm = self.group_color_map()
        grm = self.group_rank_map()
        rank = grm.get(new_group, len(grm)) if new_group else len(grm)
        self._track_table.setSortingEnabled(False)
        for bfname in batch_keys:
            bt = track_map.get(bfname)
            if not bt or bt.status != "OK":
                continue
            bt.group = new_group
            row = self._on_find_table_row(bfname) if self._on_find_table_row else -1
            if row >= 0:
                w = self._track_table.cellWidget(row, TrackCol.GROUP)
                if isinstance(w, BatchComboBox):
                    w.blockSignals(True)
                    _select_combo_group(w, new_group)
                    w.blockSignals(False)
                sort_item = self._track_table.item(row, TrackCol.GROUP)
                if isinstance(sort_item, _SortableItem):
                    sort_item.setText(display)
                    sort_item._sort_key = rank
                self.apply_row_group_color(row, new_group, gcm)
        self._track_table.setSortingEnabled(True)
        self._track_table.restore_selection(batch_keys)

    def refresh_group_combos(self) -> None:
        gcm = self.group_color_map()
        grm = self.group_rank_map()
        glm = self.gain_linked_map()
        tracks = {t.filename: t for t in self._state.session.tracks} if self._state.session else {}
        sorting = self._track_table.isSortingEnabled()
        self._track_table.setSortingEnabled(False)
        for row in range(self._track_table.rowCount()):
            w = self._track_table.cellWidget(row, TrackCol.GROUP)
            if not isinstance(w, BatchComboBox):
                continue
            track = tracks.get(w.property("track_filename"))
            old_group = track.group if track else None
            w.blockSignals(True)
            w.clear()
            self._populate_group_combo_widget(w, glm, gcm)
            if not _select_combo_group(w, old_group):
                w.setCurrentIndex(0)
                if track:
                    track.group = None
            w.blockSignals(False)
            gname = w.currentData(Qt.ItemDataRole.UserRole)
            sort_item = self._track_table.item(row, TrackCol.GROUP)
            if isinstance(sort_item, _SortableItem):
                sort_item._sort_key = grm.get(gname, len(grm)) if gname else len(grm)
                sort_item.setText(w.currentText())
            self.apply_row_group_color(row, gname, gcm)
        self._track_table.setSortingEnabled(sorting)
        self.auto_fit_group_column()
        self.apply_linked_group_levels()

    def auto_fit_group_column(self) -> None:
        self.auto_fit_requested.emit()

    # ── Linked group levels ──────────────────────────────────────────────

    def _sync_rebalance_config_to_session(self, session: Any) -> None:
        self._state.sync_rebalance_config_to_session(session)

    def _refresh_track_table_gain_cells(self, session: Any, *, gs_off: bool) -> None:
        from .table_controller import apply_gain_spinbox_tooltip

        track_map = {t.filename: t for t in session.tracks}
        sorting = self._track_table.isSortingEnabled()
        self._track_table.setSortingEnabled(False)
        try:
            with self._track_table.batch_update():
                for row in range(self._track_table.rowCount()):
                    fname_item = self._track_table.item(row, TrackCol.FILE)
                    track = track_map.get(fname_item.text()) if fname_item else None
                    if not track or track.status != "OK":
                        continue
                    pr = next(iter(track.processor_results.values()), None)
                    if not pr:
                        continue
                    val = 0.0 if gs_off else pr.gain_db
                    spin = self._track_table.cellWidget(row, TrackCol.GAIN)
                    if isinstance(spin, QDoubleSpinBox):
                        if abs(spin.value() - val) > 1e-9:
                            spin.blockSignals(True)
                            spin.setValue(val)
                            spin.blockSignals(False)
                        apply_gain_spinbox_tooltip(spin, pr, gs_off=gs_off)
                    gain_sort = self._track_table.item(row, TrackCol.GAIN)
                    if isinstance(gain_sort, _SortableItem):
                        text = f"{val:+.1f}"
                        if gain_sort.text() != text:
                            gain_sort.setText(text)
                        gain_sort._sort_key = val
        finally:
            self._track_table.setSortingEnabled(sorting)

    def _compute_linked_group_levels(self, session: Any) -> tuple[bool, bool, bool, bool]:
        """Apply linked-group gains and fader rebalancing to *session* in memory."""
        self._sync_rebalance_config_to_session(session)
        prev_linked = session.config.get("_gain_linked_groups")
        prev_linked_snap = None if prev_linked is None else set(prev_linked)
        previous = [
            (pr, float(pr.gain_db), float(pr.data.get("fader_offset", 0.0)))
            for t in session.tracks
            for pr in t.processor_results.values()
        ]
        apply_group_gains(
            session,
            linked_groups={name for name, linked in self.gain_linked_map().items() if linked},
            headroom_db=session.config.get("fader_headroom_db", 8.0),
            anchor=session.config.get("anchor"),
            headroom_mode=session.config.get("fader_headroom_mode"),
            rebalance_mode=session.config.get("fader_rebalance_mode"),
            outlier_headroom_db=session.config.get("fader_outlier_headroom_db"),
            allow_outlier_relax=session.config.get("fader_rebalance_outlier_relax"),
            strict_bus_relaxation=session.config.get("fader_strict_bus_relaxation"),
            post_headroom_enabled=session.config.get("fader_post_headroom_enabled"),
            post_max_peak_db=session.config.get("fader_post_max_peak_db"),
            solver_mode=session.config.get("_rebalance_solver_mode"),
            allow_disk_reload=False,
        )
        stale_or_conflict = sync_output_track_gain_state(session)
        gains_changed = any(abs(float(pr.gain_db) - g) > 1e-9 for pr, g, _f in previous)
        faders_changed = any(
            abs(float(pr.data.get("fader_offset", 0.0)) - f) > 1e-9 for pr, _g, f in previous
        )
        linked_changed = prev_linked_snap != session.config.get("_gain_linked_groups")
        return stale_or_conflict, gains_changed, faders_changed, linked_changed

    def reconcile_session_groups_and_levels(self) -> None:
        """Drop stale track group names and apply linked-group gains before table rebuild."""
        session = self._state.session
        if not session:
            return
        valid_groups = {g["name"] for g in self._state.session_groups}
        for track in session.tracks:
            if track.group is not None and track.group not in valid_groups:
                track.group = None
        if session.processors:
            self._compute_linked_group_levels(session)

    @Slot()
    def apply_linked_group_levels(self) -> None:
        session = self._state.session
        if not session:
            return
        if session.processors:
            stale_or_conflict, gains_changed, faders_changed, linked_changed = (
                self._compute_linked_group_levels(session)
            )
            if stale_or_conflict or (
                (gains_changed or faders_changed)
                and any(track_has_baked_gain(t) for t in (*session.tracks, *session.output_tracks))
            ):
                self.prepare_stale_requested.emit()

            from PySide6.QtCore import SIGNAL

            if self.receivers(SIGNAL("mode_cells_refresh_requested()")) > 0:
                self.mode_cells_refresh_requested.emit()
            else:
                self._refresh_track_table_gain_cells(
                    session, gs_off=(session.effective_gain_staging_mode() == GAIN_STAGING_OFF),
                )
            if gains_changed:
                self.post_gain_rebalanced.emit()
            if gains_changed or faders_changed or linked_changed:
                self.track_gains_changed.emit()
        self.setup_table_refresh_requested.emit()
        if self._state.current_track and self._state.current_track.status == "OK":
            self.file_tab_refresh_requested.emit(self._state.current_track)


def _select_combo_group(combo: BatchComboBox, group_name: str | None) -> bool:
    if group_name is None:
        combo.setCurrentIndex(0)
        return True
    for idx in range(combo.count()):
        if combo.itemData(idx, Qt.ItemDataRole.UserRole) == group_name:
            combo.setCurrentIndex(idx)
            return True
    return False


def _read_groups_table(table: QTableWidget, row_indices: Any) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for row in row_indices:
        name_item = table.item(row, 0)
        if not name_item or not (name := name_item.text().strip()):
            continue
        color_picker: Any = table.cellWidget(row, 1)
        color = color_picker.currentColor() if color_picker else ""
        chk_container = table.cellWidget(row, 2)
        chk = chk_container.findChild(QCheckBox) if chk_container else None
        daw_item = table.item(row, 3)
        match_combo: Any = table.cellWidget(row, 4)
        pattern_item = table.item(row, 5)
        strip_data = name_item.data(Qt.ItemDataRole.UserRole + 1)
        strip_on = (
            bool(strip_data)
            if strip_data is not None
            else default_group_strip_silence(name, is_new_group=False)
        )
        groups.append({
            "name": name,
            "color": color,
            "gain_linked": chk.isChecked() if chk else False,
            "strip_silence": strip_on,
            "daw_target": daw_item.text().strip() if daw_item else "",
            "match_method": match_combo.currentText() if match_combo else "contains",
            "match_pattern": pattern_item.text().strip() if pattern_item else "",
        })
    return groups
