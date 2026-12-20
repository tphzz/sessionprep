"""Phase 2 Groups tab UI container."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from ..controls import FormActionButton
from ..prefs.groups_table_layout import (
    GroupsTableColumnSpec,
    ScrollGutterTableWidget,
    apply_groups_table_layout,
)
from .table_widgets import DETAIL_TAB_INSET

SESSION_GROUPS_COL_SPEC = GroupsTableColumnSpec(
    name_col=0,
    color_col=1,
    checkbox_cols=(2,),
    daw_target_col=3,
    match_col=4,
    pattern_col=5,
    dirty_dot_pad=14,
)


class GroupsTabWidget(QWidget):
    """Pure UI container for the session-local Groups editor tab."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAutoFillBackground(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            DETAIL_TAB_INSET, DETAIL_TAB_INSET, DETAIL_TAB_INSET, DETAIL_TAB_INSET
        )
        layout.setSpacing(6)

        desc = QLabel(
            "Session-local track groups. Changes here apply only to the current session."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #888; font-size: 9pt;")
        layout.addWidget(desc)

        layout.addLayout(self._build_header())
        self.table = self._build_table()
        layout.addWidget(self.table, 1)
        layout.addLayout(self._build_buttons())

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        header.addWidget(QLabel("Group Preset:"))
        self.group_preset_combo = QComboBox()
        self.group_preset_combo.setMinimumWidth(140)
        header.addWidget(self.group_preset_combo)
        header.addStretch()
        self.revert_btn = FormActionButton("Revert to Preset")
        self.revert_btn.setToolTip(
            "Replace session-local groups with the selected group preset"
        )
        header.addWidget(self.revert_btn)
        return header

    def _build_table(self) -> ScrollGutterTableWidget:
        table = ScrollGutterTableWidget()
        table.setColumnCount(6)
        table.setHorizontalHeaderLabels(
            ["Name", "Color", "Gain-\nLinked", "DAW Target", "Match", "Match Pattern"]
        )
        gl_hdr = table.horizontalHeaderItem(2)
        if gl_hdr is not None:
            gl_hdr.setToolTip(
                "Gain-Linked: link Peak-Capped RMS normalization gain across all tracks in this group."
            )
        table.verticalHeader().setSectionsMovable(True)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)

        gh = table.horizontalHeader()
        gh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        apply_groups_table_layout(table, SESSION_GROUPS_COL_SPEC)
        return table

    def _build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.add_btn = QPushButton("Add")
        row.addWidget(self.add_btn)
        self.remove_btn = QPushButton("Remove")
        row.addWidget(self.remove_btn)
        row.addStretch()
        self.sort_az_btn = QPushButton("Sort A→Z")
        row.addWidget(self.sort_az_btn)
        return row
