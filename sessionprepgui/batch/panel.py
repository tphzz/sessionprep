from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import uuid

from PySide6.QtCore import Qt, Signal, Slot, QPoint
from PySide6.QtGui import QPainter, QPen, QColor, QDropEvent, QDrag, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from ..theme import COLORS, CONTENT_INSET
from ..widgets import ProgressPanel
from ..session.io import serialize_session_state, deserialize_session_state


@dataclass
class BatchItem:
    id: str
    project_name: str
    daw_processor_id: str
    daw_processor_name: str
    output_path: str
    session_state: dict[str, Any]
    status: str = "Pending"
    result_text: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "project_name": self.project_name,
            "daw_processor_id": self.daw_processor_id,
            "daw_processor_name": self.daw_processor_name,
            "output_path": self.output_path,
            "session_state": serialize_session_state(self.session_state),
            "status": self.status,
            "result_text": self.result_text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BatchItem:
        if not isinstance(data, dict):
            raise ValueError("Expected a batch item object.")
        for key in ("id", "project_name", "daw_processor_id", "daw_processor_name", "output_path", "result_text"):
            if key in data and not isinstance(data[key], str):
                raise ValueError(f"Invalid {key}.")
        if not data.get("project_name") or not data.get("daw_processor_id"):
            raise ValueError("Missing project name or DAW processor.")
        session_state = deserialize_session_state(data["session_state"])
        if not session_state["source_dir"]:
            raise ValueError("Missing source directory.")
        status = data.get("status", "Pending")
        result = data.get("result_text", "")
        if status == "Running":
            status = "Failed"
            result = "Session assembly was interrupted. Check the project destination before retrying."
        if status not in ("Pending", "Success", "Failed"):
            raise ValueError(f"Invalid batch status: {status}")
        return cls(
            id=data.get("id") or str(uuid.uuid4()),
            project_name=data.get("project_name", ""),
            daw_processor_id=data.get("daw_processor_id", ""),
            daw_processor_name=data.get("daw_processor_name", ""),
            output_path=data.get("output_path", ""),
            session_state=session_state,
            status=status,
            result_text=result,
        )


class _BatchTable(QTableWidget):
    """Table widget with internal drag-and-drop row reordering."""

    reordered = Signal(int, int)  # source_row, target_row

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDropIndicatorShown(False)

        self._insert_line_y: int | None = None

    def startDrag(self, supportedActions):
        selected = self.selectedItems()
        if not selected:
            return

        row = selected[0].row()

        # Calculate the bounding rect of the entire row
        rect = self.visualRect(self.model().index(row, 0))
        for col in range(1, self.columnCount()):
            rect = rect.united(self.visualRect(self.model().index(row, col)))

        # Render the row into a pixmap
        pixmap = QPixmap(rect.size())
        pixmap.fill(Qt.GlobalColor.transparent)
        self.viewport().render(pixmap, QPoint(0, 0), rect)

        # Create a new pixmap with 50% opacity
        transparent_pixmap = QPixmap(pixmap.size())
        transparent_pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(transparent_pixmap)
        painter.setOpacity(0.5)
        painter.drawPixmap(0, 0, pixmap)
        painter.end()

        # Start the drag operation
        drag = QDrag(self)
        mime = self.model().mimeData(self.selectedIndexes())
        drag.setMimeData(mime)
        drag.setPixmap(transparent_pixmap)

        # Get mouse position relative to the row's top-left so the drag image aligns correctly
        mouse_pos = self.viewport().mapFromGlobal(self.cursor().pos())
        hotspot = mouse_pos - rect.topLeft()
        drag.setHotSpot(hotspot)

        drag.exec_(supportedActions)

    def dragMoveEvent(self, event):
        if event.source() != self:
            event.ignore()
            return

        event.setDropAction(Qt.MoveAction)
        event.accept()

        pos = event.position().toPoint()
        row = self.rowAt(pos.y())

        if row == -1:
            # Hovering below the last row
            last_row = self.rowCount() - 1
            if last_row >= 0:
                rect = self.visualRect(self.model().index(last_row, 0))
                self._insert_line_y = rect.bottom()
            else:
                self._insert_line_y = None
        else:
            rect = self.visualRect(self.model().index(row, 0))
            mid = rect.top() + rect.height() // 2
            if pos.y() < mid:
                self._insert_line_y = rect.top()
            else:
                self._insert_line_y = rect.bottom()

        self.viewport().update()

    def dragEnterEvent(self, event):
        if event.source() == self:
            event.setDropAction(Qt.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._insert_line_y = None
        self.viewport().update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent):
        self._insert_line_y = None
        self.viewport().update()

        if event.source() != self:
            event.ignore()
            return

        selected = self.selectedItems()
        if not selected:
            event.ignore()
            return

        source_row = selected[0].row()
        pos = event.position().toPoint()
        target_row = self.rowAt(pos.y())

        if target_row == -1:
            target_row = self.rowCount()
        else:
            rect = self.visualRect(self.model().index(target_row, 0))
            mid = rect.top() + rect.height() // 2
            if pos.y() >= mid:
                target_row += 1

        # Adjust target if moving downwards because removing the source shifts everything up
        if target_row > source_row:
            target_row -= 1

        # Ignore at the Qt level to prevent the default QTableWidget item deletion,
        # but accept the event to stop propagation.
        event.setDropAction(Qt.DropAction.IgnoreAction)
        event.accept()

        if source_row != target_row:
            self.reordered.emit(source_row, target_row)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._insert_line_y is not None:
            painter = QPainter(self.viewport())
            pen = QPen(QColor(255, 255, 255, 200), 2)
            painter.setPen(pen)
            w = self.viewport().width()
            painter.drawLine(0, self._insert_line_y, w, self._insert_line_y)
            painter.end()


class BatchQueueDock(QDockWidget):
    """A dock widget that holds the queue of configured sessions for batch session assembly."""

    # Signals
    load_requested = Signal(object)  # Emits BatchItem
    run_batch_requested = Signal(list)  # Emits list[BatchItem]
    run_single_requested = Signal(object)  # Emits BatchItem
    open_project_requested = Signal(object) # Emits BatchItem

    def __init__(self, parent=None):
        super().__init__("Batch Queue", parent)
        self.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)

        self._items: list[BatchItem] = []
        self._is_running = False

        self._build_ui()

    def _build_ui(self):
        container = QWidget()
        container.setMinimumWidth(450)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(*(CONTENT_INSET,) * 4)

        # Table
        self._table = _BatchTable()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Project Name", "DAW", "Status", "Details"])
        self._table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_context_menu)
        self._table.reordered.connect(self._on_table_reordered)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(True)
        self._table.verticalHeader().setVisible(False)

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self._table)

        self._progress_panel = ProgressPanel(horizontal_inset=0)
        layout.addWidget(self._progress_panel)

        # Bottom bar
        bottom_layout = QHBoxLayout()
        self._status_label = QLabel("0 sessions queued")
        bottom_layout.addWidget(self._status_label)

        bottom_layout.addStretch()

        self._open_project_btn = QPushButton("Open Project Folder")
        self._open_project_btn.setEnabled(False)
        self._open_project_btn.clicked.connect(self._on_open_batch_project_folder)
        bottom_layout.addWidget(self._open_project_btn)

        self._clear_btn = QPushButton("Clear All")
        self._clear_btn.clicked.connect(self.clear_all)
        bottom_layout.addWidget(self._clear_btn)

        self._run_btn = QPushButton("Run Batch")
        self._run_btn.clicked.connect(self._on_run_batch)
        self._run_btn.setStyleSheet(f"background-color: {COLORS['accent']}; color: white; font-weight: bold;")
        bottom_layout.addWidget(self._run_btn)

        layout.addLayout(bottom_layout)
        self.setWidget(container)

        self._table.itemSelectionChanged.connect(self._on_table_selection_changed)

    @Slot()
    def _on_table_selection_changed(self):
        selected = self._table.selectedItems()
        self._open_project_btn.setEnabled(len(selected) > 0 and not self._is_running)

    @Slot()
    def _on_open_batch_project_folder(self):
        selected = self._table.selectedItems()
        if not selected:
            return

        row = selected[0].row()
        item_id = self._table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        item = next((i for i in self._items if i.id == item_id), None)
        if item:
            self.open_project_requested.emit(item)

    def add_item(self, item: BatchItem) -> bool:
        """Add a job to the queue. Returns False if duplicate project name."""
        for existing in self._items:
            if existing.project_name.lower() == item.project_name.lower():
                QMessageBox.warning(self, "Duplicate Project Name", f"A session named '{item.project_name}' is already in the queue.")
                return False

        self._items.append(item)
        self._refresh_table()
        return True

    def remove_item(self, item_id: str):
        self._items = [i for i in self._items if i.id != item_id]
        self._refresh_table()

    def clear_all(self):
        self._items.clear()
        self._refresh_table()

    def update_item(self, item_id: str, status: str, result_text: str = ""):
        """Update the status and result text of a specific item."""
        for item in self._items:
            if item.id == item_id:
                item.status = status
                item.result_text = result_text
                break
        self._refresh_table()

    def get_pending_items(self) -> list[BatchItem]:
        return [i for i in self._items if i.status in ("Pending", "Failed")]

    def set_running_state(self, is_running: bool):
        self._is_running = is_running
        if is_running:
            self._progress_panel.start("Batch processing...")
            self._progress_panel.set_progress(0, 1)
        else:
            self._progress_panel.setVisible(False)
        self._clear_btn.setEnabled(not is_running)
        self._run_btn.setEnabled(not is_running and len(self.get_pending_items()) > 0)

    def update_progress_message(self, message: str):
        self._progress_panel.set_message(message)

    def update_progress(self, current: int, total: int):
        self._progress_panel.set_progress(current, total)

    def _refresh_table(self):
        self._table.setRowCount(0)
        for i, item in enumerate(self._items):
            self._table.insertRow(i)

            name_item = QTableWidgetItem(item.project_name)
            name_item.setData(Qt.ItemDataRole.UserRole, item.id)
            self._table.setItem(i, 0, name_item)

            self._table.setItem(i, 1, QTableWidgetItem(item.daw_processor_name))

            status_item = QTableWidgetItem(item.status)
            if item.status == "Success":
                status_item.setForeground(Qt.green) # Use a generic green, or from theme if needed
            elif item.status == "Failed":
                status_item.setForeground(Qt.red)
            elif item.status == "Running":
                status_item.setForeground(Qt.blue)

            self._table.setItem(i, 2, status_item)

            details_item = QTableWidgetItem(item.result_text)
            details_item.setToolTip(item.result_text)
            self._table.setItem(i, 3, details_item)

        pending_count = len(self.get_pending_items())
        self._status_label.setText(f"{len(self._items)} queued ({pending_count} pending)")

        if not self._is_running:
            self._run_btn.setEnabled(pending_count > 0)

    @Slot(int, int)
    def _on_table_reordered(self, source_row: int, target_row: int):
        if self._is_running:
            return  # Prevent reordering while batch is executing

        item = self._items.pop(source_row)
        self._items.insert(target_row, item)
        self._refresh_table()

        # Reselect the moved item
        self._table.selectRow(target_row)

    @Slot()
    def _on_run_batch(self):
        pending = self.get_pending_items()
        if pending:
            self.run_batch_requested.emit(pending)

    @Slot(object)
    def _on_context_menu(self, pos):
        if self._is_running:
            return

        row = self._table.rowAt(pos.y())
        if row < 0:
            return

        item_id = self._table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        item = next((i for i in self._items if i.id == item_id), None)
        if not item:
            return

        menu = QMenu(self)

        load_act = menu.addAction("Load Session (Edit)")
        load_act.triggered.connect(lambda: self.load_requested.emit(item))

        run_act = menu.addAction("Run Individually")
        run_act.triggered.connect(lambda: self.run_single_requested.emit(item))

        menu.addSeparator()

        del_act = menu.addAction("Remove from Queue")
        del_act.triggered.connect(lambda: self.remove_item(item_id))

        menu.exec(self._table.viewport().mapToGlobal(pos))

    @property
    def has_items(self) -> bool:
        return len(self._items) > 0

    def get_state(self) -> list[dict]:
        return [item.to_dict() for item in self._items]

    def load_state(self, state: list[dict], append: bool = False):
        if self._is_running:
            raise ValueError("Wait for the current batch to finish before loading a queue.")
        items = list(self._items) if append else []
        ids = {item.id for item in items}
        names = {item.project_name.casefold() for item in items}
        for row, record in enumerate(state, 1):
            try:
                item = BatchItem.from_dict(record)
                if item.id in ids:
                    raise ValueError(f"Duplicate item ID '{item.id}'.")
                if item.project_name.casefold() in names:
                    raise ValueError(f"Duplicate project name '{item.project_name}'.")
            except (KeyError, ValueError, AttributeError, TypeError, IndexError) as exc:
                raise ValueError(f"Queue item {row}: {exc}") from exc
            items.append(item)
            ids.add(item.id)
            names.add(item.project_name.casefold())
        self._items = items
        self._refresh_table()
