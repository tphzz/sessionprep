"""GroupsPage — named group presets with add/duplicate/rename/delete."""

from __future__ import annotations

import copy
from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .config_pages import GroupsTableWidget
from .param_form import SETTINGS_PAGE_MARGIN
from .preset_panel import NamedPresetPanel


class GroupsPage(QWidget):
    """Editable group preset list.

    Implements the standard page interface:
        load(config)   — populate from config["group_presets"]
        commit(config) — write back to config["group_presets"] and
                         config["app"]["active_group_preset"]

    Parameters
    ----------
    color_provider:
        Callable returning ``(color_names, argb_lookup)`` — delegated
        from ColorsPage so the group color dropdowns always reflect the
        live color table.
    """

    groupsChanged = Signal()

    def __init__(self, color_provider: Callable,
                 all_colors_provider: Callable | None = None, parent=None):
        super().__init__(parent)
        self._color_provider = color_provider
        self._all_colors_provider = all_colors_provider
        self._presets_data: dict[str, list[dict]] = {}
        self._filter_query = ""
        self._init_ui()

    # ── Page interface ────────────────────────────────────────────────

    def load(self, config: dict) -> None:
        from ..settings import build_defaults
        defaults = build_defaults()
        presets = config.get("group_presets", defaults.get("group_presets", {}))
        self._presets_data = copy.deepcopy(presets)
        active = config.get("app", {}).get("active_group_preset", "Default")
        if active not in self._presets_data:
            active = "Default"

        self._panel.reset(list(self._presets_data), current=active)
        self._load_preset(active)

    def commit(self, config: dict) -> None:
        self._save_current()
        config["group_presets"] = copy.deepcopy(self._presets_data)
        config.setdefault("app", {})["active_group_preset"] = (
            self._panel.current_name)

    def current_values(self) -> dict:
        """Return the current group preset state, including visible edits."""
        presets = copy.deepcopy(self._presets_data)
        current = self._panel.current_name
        if current:
            presets[current] = self._groups_widget.get_groups()
        return {
            "group_presets": presets,
            "active_group_preset": current,
        }

    def active_preset_name(self) -> str:
        return self._panel.current_name

    def apply_filter(self, query: str) -> int:
        """Filter visible rows in the active group preset table."""
        self._filter_query = query.strip()
        return self._groups_widget.apply_filter(self._filter_query)

    # ── UI setup ─────────────────────────────────────────────────────

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*(SETTINGS_PAGE_MARGIN,) * 4)
        layout.setSpacing(8)

        desc = QLabel(
            "Default track groups used when analyzing a session. "
            "Groups reference colors from the Colors page."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #888; font-size: 9pt;")
        layout.addWidget(desc)

        self._panel = NamedPresetPanel(
            [],
            label="Preset:",
            protected=frozenset({"Default"}),
        )
        self._panel.preset_switching.connect(self._on_switching)
        self._panel.preset_added.connect(self._on_added)
        self._panel.preset_duplicated.connect(self._on_duplicated)
        self._panel.preset_renamed.connect(self._on_renamed)
        self._panel.preset_deleted.connect(self._on_deleted)
        layout.addWidget(self._panel)

        reset_btn = self._panel.add_trailing_button("Restore Defaults")
        reset_btn.setToolTip(
            "Replace the current preset's groups with the built-in defaults")
        reset_btn.clicked.connect(self._on_reset_default)

        self._groups_widget = GroupsTableWidget(
            color_provider=self._color_provider,
            all_colors_provider=self._all_colors_provider)
        self._groups_widget.groups_changed.connect(self.groupsChanged.emit)
        layout.addWidget(self._groups_widget, 1)

    # ── Color refresh ─────────────────────────────────────────────────

    def refresh_colors(self):
        """Rebuild color pickers with the latest palette data."""
        self._groups_widget.refresh_colors()

    # ── Preset helpers ────────────────────────────────────────────────

    def _load_preset(self, name: str) -> None:
        groups = self._presets_data.get(name, [])
        self._groups_widget.set_groups(groups)
        if self._filter_query:
            self._groups_widget.apply_filter(self._filter_query)

    def _save_current(self) -> None:
        name = self._panel.current_name
        if name:
            self._presets_data[name] = self._groups_widget.get_groups()

    # ── Signal handlers ───────────────────────────────────────────────

    def _on_switching(self, old: str, new: str) -> None:
        if old and old in self._presets_data:
            self._presets_data[old] = self._groups_widget.get_groups()
        self._load_preset(new)
        self.groupsChanged.emit()

    def _on_added(self, name: str) -> None:
        self._presets_data[name] = []
        self._load_preset(name)
        self.groupsChanged.emit()

    def _on_duplicated(self, source: str, new: str) -> None:
        self._presets_data[new] = copy.deepcopy(
            self._presets_data.get(source, []))
        self._load_preset(new)
        self.groupsChanged.emit()

    def _on_renamed(self, old: str, new: str) -> None:
        self._presets_data[new] = self._presets_data.pop(old, [])
        self.groupsChanged.emit()

    def _on_deleted(self, name: str) -> None:
        self._presets_data.pop(name, None)
        self._load_preset(self._panel.current_name)
        self.groupsChanged.emit()

    def _on_reset_default(self) -> None:
        from ..settings import _DEFAULT_GROUPS
        from PySide6.QtWidgets import QMessageBox
        current = self._panel.current_name
        reply = QMessageBox.question(
            self, "Restore Defaults",
            f"Replace all groups in \u201c{current}\u201d with the "
            f"built-in defaults?\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._presets_data[current] = copy.deepcopy(_DEFAULT_GROUPS)
        self._load_preset(current)
        self.groupsChanged.emit()
