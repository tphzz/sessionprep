"""Tracks subpackage: track table controller, groups controller, and table widgets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .groups_controller import GroupsController as GroupsController
    from .groups_tab import GroupsTabWidget as GroupsTabWidget
    from .phase2_page import Phase2Page as Phase2Page
    from .table_controller import TrackTableController as TrackTableController
    from .table_widgets import (
        _PAGE_TABS as _PAGE_TABS,
        _PHASE_ANALYSIS as _PHASE_ANALYSIS,
        _PHASE_SETUP as _PHASE_SETUP,
        _PHASE_TOPOLOGY as _PHASE_TOPOLOGY,
        _SETUP_RIGHT_PLACEHOLDER as _SETUP_RIGHT_PLACEHOLDER,
        _SETUP_RIGHT_TREE as _SETUP_RIGHT_TREE,
        _TAB_FILE as _TAB_FILE,
        _TAB_GROUPS as _TAB_GROUPS,
        _TAB_SESSION as _TAB_SESSION,
        _TAB_SUMMARY as _TAB_SUMMARY,
        TrackCol as TrackCol,
        _DraggableTrackTable as _DraggableTrackTable,
        _FolderDropTree as _FolderDropTree,
        _HelpBrowser as _HelpBrowser,
        _SetupDragTable as _SetupDragTable,
        _SortableItem as _SortableItem,
        _make_analysis_cell as _make_analysis_cell,
    )

__all__ = [
    "TrackTableController",
    "GroupsController",
    "GroupsTabWidget",
    "Phase2Page",
    "TrackCol",
    "_HelpBrowser",
    "_DraggableTrackTable",
    "_SortableItem",
    "_make_analysis_cell",
    "_TAB_SUMMARY",
    "_TAB_FILE",
    "_TAB_GROUPS",
    "_TAB_SESSION",
    "_PAGE_TABS",
    "_PHASE_ANALYSIS",
    "_PHASE_TOPOLOGY",
    "_PHASE_SETUP",
    "_FolderDropTree",
    "_SetupDragTable",
    "_SETUP_RIGHT_PLACEHOLDER",
    "_SETUP_RIGHT_TREE",
]

_TABLE_WIDGET_EXPORTS = frozenset({
    "TrackCol",
    "_HelpBrowser",
    "_DraggableTrackTable",
    "_SortableItem",
    "_make_analysis_cell",
    "_TAB_SUMMARY",
    "_TAB_FILE",
    "_TAB_GROUPS",
    "_TAB_SESSION",
    "_PAGE_TABS",
    "_PHASE_ANALYSIS",
    "_PHASE_TOPOLOGY",
    "_PHASE_SETUP",
    "_FolderDropTree",
    "_SetupDragTable",
    "_SETUP_RIGHT_PLACEHOLDER",
    "_SETUP_RIGHT_TREE",
})


def __getattr__(name: str) -> Any:
    if name == "TrackTableController":
        from .table_controller import TrackTableController

        globals()[name] = TrackTableController
        return TrackTableController
    if name == "GroupsController":
        from .groups_controller import GroupsController

        globals()[name] = GroupsController
        return GroupsController
    if name == "GroupsTabWidget":
        from .groups_tab import GroupsTabWidget

        globals()[name] = GroupsTabWidget
        return GroupsTabWidget
    if name == "Phase2Page":
        from .phase2_page import Phase2Page

        globals()[name] = Phase2Page
        return Phase2Page
    if name in _TABLE_WIDGET_EXPORTS:
        from . import table_widgets as _table_widgets

        value = getattr(_table_widgets, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
