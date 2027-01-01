"""Standalone widget classes and helpers used by the main window."""

from __future__ import annotations

from enum import IntEnum
import json
import os

import shiboken6
from PySide6.QtCore import QEvent, QMimeData, QModelIndex, QPoint, QUrl, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QDrag, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QLabel,
    QStyle,
    QStyledItemDelegate,
    QTableWidgetItem,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
)

from ..theme import CONTENT_INSET, DROP_TARGET_BG, MONO_FONT_FAMILY
from ..widgets import BatchEditTableWidget

# ── Constants ────────────────────────────────────────────────────────────────


class TrackCol(IntEnum):
    """Column indices for the Phase 2 track table."""

    FILE = 0
    CHANNELS = 1
    ANALYSIS = 2
    CLASSIFICATION = 3
    MODE = 3
    GAIN = 4
    ANCHOR = 5
    GROUP = 6
    PROCESSING = 7


_TAB_SUMMARY = 0
_TAB_FILE = 1
_TAB_GROUPS = 2
_TAB_SESSION = 3

# Groups and Config use the regular pane inset.
DETAIL_TAB_INSET = CONTENT_INSET

_PAGE_TABS = 0

_PHASE_TOPOLOGY = 0
_PHASE_ANALYSIS = 1
_PHASE_SETUP = 2

_SETUP_RIGHT_PLACEHOLDER = 0
_SETUP_RIGHT_TREE = 1

_SEVERITY_SORT = {"PROBLEMS": 0, "Error": 0, "ATTENTION": 1, "OK": 2, "": 3}

_MIME_TRACKS = "application/x-sessionprep-tracks"


# ── Helper functions ─────────────────────────────────────────────────────────

_ANALYSIS_STYLE_NORMAL = (
    "QLabel { background: transparent; border: 1px solid transparent;"
    f" border-radius: 3px; font-size: 8pt; font-family: {MONO_FONT_FAMILY};"
    " padding: 0px 4px; margin: 2px 2px; }"
)
_ANALYSIS_CAPSULE_MARKER = "\n/* analysis-selected-capsule */"
_ANALYSIS_STYLE_SELECTED = (
    "QLabel { background-color: #1e1e1e; border: 1px solid #6ca8e6;"
    f" border-radius: 3px; color: #dddddd; font-size: 8pt; font-family: {MONO_FONT_FAMILY};"
    " padding: 0px 4px; margin: 2px 2px; }"
)


class AnalysisCellLabel(QLabel):
    """QLabel for the Analysis column with a high-contrast capsule when its row is selected."""

    def __init__(self, html: str, parent=None, *, defer_style: bool = False) -> None:
        super().__init__(html, parent)
        self._selected = False
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setProperty("preserveSemanticHtmlOnSelect", True)
        if defer_style:
            self.setProperty("_base_ss", _ANALYSIS_STYLE_NORMAL)
        else:
            self.setStyleSheet(_ANALYSIS_STYLE_NORMAL)

    @property
    def selected_capsule(self) -> bool:
        return self._selected

    def set_selected(self, selected: bool, *, force: bool = False) -> None:
        flag = bool(selected)
        if not force and flag == self._selected:
            return
        self._selected = flag
        current_ss = self.styleSheet()
        base = current_ss.split(_ANALYSIS_CAPSULE_MARKER, 1)[0]
        if not base:
            if not flag and self.property("_base_ss"):
                return
            base = self.property("_base_ss") or _ANALYSIS_STYLE_NORMAL
        target = (base + _ANALYSIS_CAPSULE_MARKER + _ANALYSIS_STYLE_SELECTED) if flag else base
        if current_ss != target:
            self.setStyleSheet(target)


def _make_analysis_cell(
    html: str, sort_key: int, tooltip: str = "", *, defer_style: bool = False,
) -> tuple[AnalysisCellLabel, _SortableItem]:
    """Create an AnalysisCellLabel + hidden sort item for the Analysis column."""
    lbl = AnalysisCellLabel(html, defer_style=defer_style)
    if tooltip:
        lbl.setToolTip(tooltip)
    item = _SortableItem("", sort_key)
    return lbl, item


# ── Widget classes ───────────────────────────────────────────────────────────

class _SortableItem(QTableWidgetItem):
    """QTableWidgetItem with a custom sort key."""

    def __init__(self, text: str, sort_key=None):
        super().__init__(text)
        self._sort_key = sort_key if sort_key is not None else text

    def __lt__(self, other):
        if isinstance(other, _SortableItem):
            return self._sort_key < other._sort_key
        return super().__lt__(other)


class _HelpBrowser(QTextBrowser):
    """QTextBrowser that shows detector help tooltips on hover."""

    def __init__(self, help_map: dict[str, str], parent=None):
        super().__init__(parent)
        self._help_map = help_map
        self._showing_detector_tooltip = False
        self.setOpenLinks(False)
        self.setMouseTracking(True)

    def mouseMoveEvent(self, event):
        anchor = self.anchorAt(event.position().toPoint())
        if anchor.startswith("detector:"):
            det_id = anchor[len("detector:"):]
            html = self._help_map.get(det_id)
            from PySide6.QtWidgets import QToolTip
            if html:
                QToolTip.showText(event.globalPosition().toPoint(), html, self)
                self._showing_detector_tooltip = True
            elif self._showing_detector_tooltip:
                QToolTip.hideText()
                self._showing_detector_tooltip = False
        elif self._showing_detector_tooltip:
            from PySide6.QtWidgets import QToolTip
            QToolTip.hideText()
            self._showing_detector_tooltip = False
        super().mouseMoveEvent(event)


class _DraggableTrackTable(BatchEditTableWidget):
    """BatchEditTableWidget with file-drag support for external applications."""

    # The File column takes the free width but never less than this; when the
    # pane is narrower than all columns the table scrolls horizontally.
    FILE_COLUMN_MIN_WIDTH = 160  # = table_layout.TRACK_TABLE_FILE_MIN_WIDTH

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setTextElideMode(Qt.ElideMiddle)   # long names keep their extension
        self._source_dir: str | None = None
        self._fitting_file_column = False

    def fit_file_column(self, *_args) -> None:
        """Give column 0 the remaining width, at least FILE_COLUMN_MIN_WIDTH."""
        if self._fitting_file_column or self.columnCount() == 0:
            return
        header = self.horizontalHeader()
        others = sum(header.sectionSize(c) for c in range(1, self.columnCount())
                     if not header.isSectionHidden(c))
        width = max(self.FILE_COLUMN_MIN_WIDTH, self.viewport().width() - others)
        if header.sectionSize(0) != width:
            self._fitting_file_column = True
            try:
                header.resizeSection(0, width)
            finally:
                self._fitting_file_column = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_file_column()

    def viewportEvent(self, event):
        # A vertical scroll bar appearing narrows the viewport, not the table.
        result = super().viewportEvent(event)
        if event.type() == QEvent.Resize:
            self.fit_file_column()
        return result

    def set_source_dir(self, path: str | None):
        self._source_dir = path

    def mimeTypes(self):
        return ["text/uri-list"]

    def mimeData(self, items):
        if not self._source_dir:
            return super().mimeData(items)
        filenames: set[str] = set()
        for item in items:
            if item.column() == 0 and item.text():
                filenames.add(item.text())
        if not filenames:
            return super().mimeData(items)
        urls = [QUrl.fromLocalFile(os.path.join(self._source_dir, f))
                for f in filenames]
        mime = QMimeData()
        mime.setUrls(urls)
        return mime

    def supportedDragActions(self):
        return Qt.CopyAction


def _make_clean_drag_pixmap() -> QPixmap:
    """Return a 1x1 transparent pixmap so Qt shows its clean drag cursor without a floating box."""
    pix = QPixmap(1, 1)
    pix.fill(Qt.GlobalColor.transparent)
    return pix


class _SetupDragTable(BatchEditTableWidget):
    """BatchEditTableWidget that produces custom MIME for internal drag."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setDefaultDropAction(Qt.CopyAction)

    def mimeTypes(self):
        return [_MIME_TRACKS]

    def mimeData(self, items):
        # Use entry_id from UserRole when available (transfer manifest),
        # fall back to cell text for backward compatibility.
        entry_ids: set[str] = set()
        for item in items:
            if item.column() == 0 and item.text():  # col 0 = Track Name
                eid = item.data(Qt.ItemDataRole.UserRole)
                entry_ids.add(eid if eid else item.text())
        if not entry_ids:
            return super().mimeData(items)
        mime = QMimeData()
        mime.setData(_MIME_TRACKS, json.dumps(sorted(entry_ids)).encode())
        return mime

    def supportedDragActions(self):
        return Qt.CopyAction

    def startDrag(self, supportedActions: Qt.DropAction) -> None:
        items = self.selectedItems()
        if not any(it.column() == 0 and it.text() for it in items):
            return
        mime = self.mimeData(items)
        if mime is None or not mime.hasFormat(_MIME_TRACKS):
            return
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(_make_clean_drag_pixmap())
        drag.setHotSpot(QPoint(0, 0))
        drag.exec(Qt.DropAction.CopyAction)


class _FolderDropHighlightDelegate(QStyledItemDelegate):
    """Paint the violet drop-target highlight on hovered folder rows without mutating item data."""

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        tree = self.parent()
        if isinstance(tree, _FolderDropTree) and tree._is_drop_target_index(index):
            option.state &= ~QStyle.StateFlag.State_Selected
            option.backgroundBrush = QBrush(DROP_TARGET_BG)


class _FolderDropTree(QTreeWidget):
    """QTreeWidget that accepts track drops onto folder items.

    Supports external drops from the setup table and internal
    drag-and-drop to reorder tracks within / across folders.
    """

    # (filenames, folder_id, insert_index)  -1 = append
    tracks_dropped = Signal(list, str, int)
    tracks_unassigned = Signal(list)  # [filenames]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QTreeWidget.DragDrop)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDropIndicatorShown(False)
        self._drop_target_item: QTreeWidgetItem | None = None
        self._insert_line_y: int | None = None
        self.setItemDelegate(_FolderDropHighlightDelegate(self))

    def clear(self) -> None:
        self._drop_target_item = None
        self._insert_line_y = None
        super().clear()

    # -- MIME production (for internal drag of track items) -----------------

    def mimeTypes(self):
        return [_MIME_TRACKS]

    def mimeData(self, items):
        filenames = [
            it.data(0, Qt.ItemDataRole.UserRole) for it in items
            if it.data(0, Qt.ItemDataRole.UserRole + 1) == "track"
        ]
        if not filenames:
            return None  # block drag of non-track items (folders)
        mime = QMimeData()
        mime.setData(_MIME_TRACKS, json.dumps(filenames).encode())
        return mime

    def startDrag(self, supportedActions: Qt.DropAction) -> None:
        items = self.selectedItems()
        if not items:
            return
        mime = self.mimeData(items)
        if mime is None:
            return
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(_make_clean_drag_pixmap())
        drag.setHotSpot(QPoint(0, 0))
        drag.exec(Qt.DropAction.MoveAction)

    def supportedDropActions(self):
        return Qt.CopyAction | Qt.MoveAction

    # -- Drop handling -----------------------------------------------------

    def _is_valid_mime(self, mimeData: QMimeData | None) -> bool:
        """Check that the MIME payload is a non-empty JSON list of track IDs."""
        if mimeData is None or not mimeData.hasFormat(_MIME_TRACKS):
            return False
        try:
            raw = bytes(mimeData.data(_MIME_TRACKS).data()).decode("utf-8")
            payload = json.loads(raw)
        except (UnicodeDecodeError, ValueError):
            return False
        return (
            isinstance(payload, list)
            and bool(payload)
            and all(isinstance(x, str) and bool(x) for x in payload)
        )

    def _resolve_drop(self, pos):
        """Return (folder_id, insert_index) for a drop at *pos*.

        Uses the item geometry to decide above / on / below placement.
        Returns (None, -1) if the drop target is invalid.
        """
        item = self.itemAt(pos)
        if not item:
            return None, -1
        kind = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if kind == "folder":
            return item.data(0, Qt.ItemDataRole.UserRole), -1
        if kind == "track":
            parent = item.parent()
            if not parent or parent.data(0, Qt.ItemDataRole.UserRole + 1) != "folder":
                return None, -1
            folder_id = parent.data(0, Qt.ItemDataRole.UserRole)
            idx = parent.indexOfChild(item)
            rect = self.visualItemRect(item)
            mid = rect.top() + rect.height() // 2
            if pos.y() > mid:
                idx += 1  # drop below → insert after
            return folder_id, idx
        return None, -1

    def dragEnterEvent(self, event):
        self._clear_drop_feedback()
        if self._is_valid_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if not self._is_valid_mime(event.mimeData()):
            self._clear_drop_feedback()
            event.ignore()
            return
        pos = event.position().toPoint()
        folder_id, _idx = self._resolve_drop(pos)
        if folder_id is not None:
            item = self.itemAt(pos)
            kind = item.data(0, Qt.ItemDataRole.UserRole + 1) if item is not None else None
            if kind == "folder" and item is not None:
                self._set_drop_target(item)
            elif kind == "track" and item is not None:
                self._clear_drop_target()
                self._update_insert_line(item, pos.y())
            else:
                self._clear_drop_feedback()
            event.acceptProposedAction()
        else:
            self._clear_drop_feedback()
            event.ignore()

    def dragLeaveEvent(self, event):
        self._clear_drop_feedback()
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._clear_drop_feedback()
        if not self._is_valid_mime(event.mimeData()):
            event.ignore()
            return
        pos = event.position().toPoint()
        folder_id, idx = self._resolve_drop(pos)
        if folder_id is None:
            event.ignore()
            return
        data = bytes(event.mimeData().data(_MIME_TRACKS)).decode("utf-8")
        filenames = json.loads(data)
        self.tracks_dropped.emit(filenames, folder_id, idx)
        event.acceptProposedAction()

    # -- Drop-target highlight & insert-position indicator ------------------

    def _is_drop_target_index(self, index: QModelIndex) -> bool:
        """Return True if *index* belongs to the currently hovered folder row."""
        target = self._drop_target_item
        if target is None:
            return False
        if not shiboken6.isValid(target):
            self._drop_target_item = None
            return False
        return self.itemFromIndex(index) is target

    def _set_drop_target(self, item: QTreeWidgetItem) -> None:
        """Highlight *item* as the current folder drop target and clear any insert line."""
        changed = False
        if self._insert_line_y is not None:
            self._insert_line_y = None
            changed = True
        if self._drop_target_item is not item:
            self._drop_target_item = item
            changed = True
        if changed:
            self.viewport().update()

    def _clear_drop_target(self) -> None:
        """Remove the folder drop-target highlight."""
        if self._drop_target_item is not None:
            self._drop_target_item = None
            self.viewport().update()

    def _clear_drop_feedback(self) -> None:
        """Clear both folder highlight and child-track insert indicator."""
        changed = self._drop_target_item is not None or self._insert_line_y is not None
        self._drop_target_item = None
        self._insert_line_y = None
        if changed:
            self.viewport().update()

    def _update_insert_line(self, item, pos_y: int) -> None:
        """Compute y-coordinate for the insert-position indicator."""
        if item is None:
            self._clear_insert_line()
            return
        rect = self.visualItemRect(item)
        mid = rect.top() + rect.height() // 2
        y = rect.top() if pos_y <= mid else rect.bottom()
        if y != self._insert_line_y:
            self._insert_line_y = y
            self.viewport().update()

    def _clear_insert_line(self) -> None:
        """Remove the insert-position indicator."""
        if self._insert_line_y is not None:
            self._insert_line_y = None
            self.viewport().update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._insert_line_y is not None:
            painter = QPainter(self.viewport())
            pen = QPen(QColor(255, 255, 255, 200), 2)
            painter.setPen(pen)
            w = self.viewport().width()
            painter.drawLine(0, self._insert_line_y, w, self._insert_line_y)
            painter.end()

    # -- Delete to unassign ------------------------------------------------

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            filenames = []
            for item in self.selectedItems():
                if item.data(0, Qt.ItemDataRole.UserRole + 1) == "track":
                    filenames.append(item.data(0, Qt.ItemDataRole.UserRole))
            if filenames:
                self.tracks_unassigned.emit(filenames)
            return
        super().keyPressEvent(event)
