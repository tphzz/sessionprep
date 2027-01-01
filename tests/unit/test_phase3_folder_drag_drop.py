"""Unit tests for Phase 3 left-to-right drag visual and folder drop-target highlighting."""

from __future__ import annotations

import json
from typing import Any

import shiboken6
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QStyle,
    QStyleOptionViewItem,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sessionprepgui.theme import DROP_TARGET_BG, apply_dark_theme
from sessionprepgui.tracks import table_widgets
from sessionprepgui.tracks.table_widgets import (
    _MIME_TRACKS,
    _FolderDropTree,
    _SetupDragTable,
)


def _track_mime(track_ids: list[str]) -> QMimeData:
    mime = QMimeData()
    mime.setData(_MIME_TRACKS, json.dumps(track_ids).encode("utf-8"))
    return mime


def _make_folder_tree(
    columns: int = 4,
) -> tuple[QWidget, _FolderDropTree, dict[str, QTreeWidgetItem]]:
    host = QWidget()
    apply_dark_theme(host)
    host.resize(720, 300)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)

    tree = _FolderDropTree(host)
    tree.setColumnCount(columns)
    headers = ["Folder / Track", "Folder / Bus", "Slot 1 Trim", "Routing & VCA"][:columns]
    tree.setHeaderLabels(headers)
    tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
    tree.setAlternatingRowColors(True)
    tree.setStyleSheet(
        "QTreeWidget::item:selected { background-color: rgba(42, 109, 181, 128); }"
    )
    layout.addWidget(tree)

    def _row_vals(name: str, is_folder: bool) -> list[str]:
        if columns == 1:
            return [name]
        if is_folder:
            return [name, "Folder Bus", "—", "Empty folder (pruned)"]
        return [name, "—", "Item Gain (-1.0 dB)", "Parent Send -> VOX"]

    vox = QTreeWidgetItem(tree, _row_vals("VOX", True))
    vox.setData(0, Qt.ItemDataRole.UserRole, "vox")
    vox.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")

    lead = QTreeWidgetItem(vox, _row_vals("Ch Lead_01.wav", False))
    lead.setData(0, Qt.ItemDataRole.UserRole, "Ch Lead_01.wav")
    lead.setData(0, Qt.ItemDataRole.UserRole + 1, "track")

    bg = QTreeWidgetItem(vox, _row_vals("Preco lead_01.wav", False))
    bg.setData(0, Qt.ItemDataRole.UserRole, "Preco lead_01.wav")
    bg.setData(0, Qt.ItemDataRole.UserRole + 1, "track")

    vox_sub = QTreeWidgetItem(vox, _row_vals("VOX_SUB", True))
    vox_sub.setData(0, Qt.ItemDataRole.UserRole, "vox_sub")
    vox_sub.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")

    hit = QTreeWidgetItem(tree, _row_vals("HIT", True))
    hit.setData(0, Qt.ItemDataRole.UserRole, "hit")
    hit.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")

    tree.expandAll()
    return host, tree, {"vox": vox, "lead": lead, "bg": bg, "vox_sub": vox_sub, "hit": hit}


def _install_fake_drag(monkeypatch) -> list[dict[str, Any]]:
    recorded: list[dict[str, Any]] = []

    class _FakeDrag:
        def __init__(self, parent) -> None:
            self._record: dict[str, Any] = {"parent": parent}
            recorded.append(self._record)

        def setMimeData(self, mime: QMimeData) -> None:
            self._record["mime"] = mime

        def setPixmap(self, pixmap: QPixmap) -> None:
            self._record["pixmap"] = pixmap

        def setHotSpot(self, hotspot: QPoint) -> None:
            self._record["hotspot"] = hotspot

        def exec(self, action: Qt.DropAction) -> Qt.DropAction:
            self._record["action"] = action
            return action

    monkeypatch.setattr(table_widgets, "QDrag", _FakeDrag)
    return recorded


def _is_fully_transparent(pixmap: QPixmap) -> bool:
    img = pixmap.toImage()
    return all(
        img.pixelColor(x, y).alpha() == 0
        for y in range(img.height())
        for x in range(img.width())
    )


def _send_drag_move(
    tree: _FolderDropTree,
    pos: QPoint,
    mime: QMimeData,
    action: Qt.DropAction = Qt.DropAction.CopyAction,
) -> QDragMoveEvent:
    ev = QDragMoveEvent(pos, action, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    tree.dragMoveEvent(ev)
    return ev


def test_setup_drag_table_uses_clean_transparent_drag_pixmap_and_copy_action(
    _font_app, monkeypatch
) -> None:
    recorded = _install_fake_drag(monkeypatch)
    table = _SetupDragTable()
    table.setColumnCount(2)
    table.setRowCount(3)
    it0 = QTableWidgetItem("Vocoder_01")
    it0.setData(Qt.ItemDataRole.UserRole, "Vocoder_01.wav")
    it1 = QTableWidgetItem("Bass_01")
    it1.setData(Qt.ItemDataRole.UserRole, "Bass_01.wav")
    it2 = QTableWidgetItem("")
    table.setItem(0, 0, it0)
    table.setItem(1, 0, it1)
    table.setItem(2, 0, it2)
    try:
        # Empty selection does not start a drag
        table.startDrag(Qt.DropAction.CopyAction)
        assert recorded == []

        # Row with empty track text does not start a drag
        it2.setSelected(True)
        table.startDrag(Qt.DropAction.CopyAction)
        assert recorded == []

        # Multi-track selection produces clean 1x1 transparent pixmap + CopyAction
        table.clearSelection()
        it0.setSelected(True)
        it1.setSelected(True)
        table.startDrag(Qt.DropAction.CopyAction)

        assert len(recorded) == 1
        drag = recorded[0]
        assert drag["action"] == Qt.DropAction.CopyAction
        assert drag["hotspot"] == QPoint(0, 0)
        pix = drag["pixmap"]
        assert isinstance(pix, QPixmap) and not pix.isNull()
        assert (pix.width(), pix.height()) == (1, 1)
        assert _is_fully_transparent(pix)
        payload = json.loads(bytes(drag["mime"].data(_MIME_TRACKS)).decode("utf-8"))
        assert payload == ["Bass_01.wav", "Vocoder_01.wav"]
    finally:
        table.deleteLater()
        _font_app.processEvents()


def test_folder_drop_tree_internal_start_drag_uses_clean_pixmap_and_blocks_folders(
    _font_app, monkeypatch
) -> None:
    recorded = _install_fake_drag(monkeypatch)
    host, tree, items = _make_folder_tree()
    try:
        # Folders alone cannot be dragged
        items["vox"].setSelected(True)
        tree.startDrag(Qt.DropAction.MoveAction)
        assert recorded == []

        # Track (even alongside a selected folder) starts clean MoveAction drag
        items["lead"].setSelected(True)
        tree.startDrag(Qt.DropAction.MoveAction)

        assert len(recorded) == 1
        drag = recorded[0]
        assert drag["action"] == Qt.DropAction.MoveAction
        assert drag["hotspot"] == QPoint(0, 0)
        pix = drag["pixmap"]
        assert (pix.width(), pix.height()) == (1, 1)
        assert _is_fully_transparent(pix)
        payload = json.loads(bytes(drag["mime"].data(_MIME_TRACKS)).decode("utf-8"))
        assert payload == ["Ch Lead_01.wav"]
    finally:
        host.deleteLater()
        _font_app.processEvents()


def test_folder_hover_highlights_folder_mutually_exclusively_with_track_insert_line(
    _font_app,
) -> None:
    host, tree, items = _make_folder_tree(columns=4)
    host.show()
    _font_app.processEvents()
    try:
        mime = _track_mime(["Vocoder_01.wav"])
        enter_ev = QDragEnterEvent(
            QPoint(10, 10),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        tree.dragEnterEvent(enter_ev)
        assert enter_ev.isAccepted()

        # Hover HIT folder -> violet target across all 4 columns, no insert line
        hit_rect = tree.visualItemRect(items["hit"])
        ev = _send_drag_move(tree, hit_rect.center(), mime)
        assert ev.isAccepted()
        assert tree._drop_target_item is items["hit"]
        assert tree._insert_line_y is None
        delegate = tree.itemDelegate()
        for col in range(4):
            idx = tree.indexFromItem(items["hit"], col)
            assert tree._is_drop_target_index(idx)
            opt = QStyleOptionViewItem()
            opt.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected
            delegate.initStyleOption(opt, idx)
            assert opt.backgroundBrush.color() == DROP_TARGET_BG
            assert not (opt.state & QStyle.StateFlag.State_Selected)
            assert items["hit"].data(col, Qt.ItemDataRole.BackgroundRole) is None
        assert not tree._is_drop_target_index(tree.indexFromItem(items["vox"], 0))

        # Hover nested subfolder -> transitions highlight to VOX_SUB
        sub_rect = tree.visualItemRect(items["vox_sub"])
        assert _send_drag_move(tree, sub_rect.center(), mime).isAccepted()
        assert tree._drop_target_item is items["vox_sub"]
        assert tree._insert_line_y is None

        # Hover child track top half and exact midpoint -> clears highlight, shows top insert line
        lead_rect = tree.visualItemRect(items["lead"])
        mid_y = lead_rect.top() + lead_rect.height() // 2
        assert _send_drag_move(tree, QPoint(lead_rect.center().x(), mid_y), mime).isAccepted()
        assert tree._drop_target_item is None
        assert tree._insert_line_y == lead_rect.top()

        # Hover child track below midpoint -> moves insert line to bottom
        bot_pt = QPoint(lead_rect.center().x(), mid_y + 1)
        assert _send_drag_move(tree, bot_pt, mime).isAccepted()
        assert tree._drop_target_item is None
        assert tree._insert_line_y == lead_rect.bottom()

        # Hover VOX folder again -> clears insert line, highlights VOX
        vox_rect = tree.visualItemRect(items["vox"])
        assert _send_drag_move(tree, vox_rect.center(), mime).isAccepted()
        assert tree._drop_target_item is items["vox"]
        assert tree._insert_line_y is None

        # Empty area below all items -> clears highlight and rejects drop
        empty_pt = QPoint(hit_rect.center().x(), tree.viewport().height() - 4)
        assert not _send_drag_move(tree, empty_pt, mime).isAccepted()
        assert tree._drop_target_item is None
        assert tree._insert_line_y is None

        # Foreign or malformed MIME payloads -> clear feedback and reject
        assert not tree._is_valid_mime(None)
        foreign_mime = QMimeData()
        foreign_mime.setText("plain text")
        for bad_payload in (None, b"not-json", b"[]", b'[""]', b'{"k": 1}', b"[123]"):
            assert _send_drag_move(tree, hit_rect.center(), mime).isAccepted()
            assert tree._drop_target_item is items["hit"]
            bad_mime = foreign_mime
            if bad_payload is not None:
                bad_mime = QMimeData()
                bad_mime.setData(_MIME_TRACKS, bad_payload)
            assert not _send_drag_move(tree, hit_rect.center(), bad_mime).isAccepted()
            assert tree._drop_target_item is None
            assert tree._insert_line_y is None
    finally:
        host.close()
        host.deleteLater()
        _font_app.processEvents()


def test_folder_drop_feedback_clears_on_leave_drop_clear_and_external_item_delete(
    _font_app,
) -> None:
    host, tree, items = _make_folder_tree(columns=1)
    host.show()
    _font_app.processEvents()
    dropped: list[tuple[list[str], str, int]] = []
    tree.tracks_dropped.connect(lambda fns, fid, idx: dropped.append((fns, fid, idx)))
    try:
        mime = _track_mime(["Vocoder_01.wav"])
        hit_rect = tree.visualItemRect(items["hit"])
        lead_rect = tree.visualItemRect(items["lead"])

        # dragLeaveEvent clears folder highlight
        assert _send_drag_move(tree, hit_rect.center(), mime).isAccepted()
        assert tree._drop_target_item is items["hit"]
        tree.dragLeaveEvent(QDragLeaveEvent())
        assert tree._drop_target_item is None
        assert tree._insert_line_y is None

        # dropEvent on folder clears highlight and emits append (-1)
        assert _send_drag_move(tree, hit_rect.center(), mime).isAccepted()
        drop_folder = QDropEvent(
            QPointF(hit_rect.center()),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        tree.dropEvent(drop_folder)
        assert drop_folder.isAccepted()
        assert tree._drop_target_item is None
        assert dropped[-1] == (["Vocoder_01.wav"], "hit", -1)

        # dropEvent on lower half of child track clears insert line and emits index 1
        bot_pt = QPoint(lead_rect.center().x(), lead_rect.bottom() - 2)
        assert _send_drag_move(tree, bot_pt, mime).isAccepted()
        assert tree._insert_line_y == lead_rect.bottom()
        drop_track = QDropEvent(
            QPointF(bot_pt),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        tree.dropEvent(drop_track)
        assert drop_track.isAccepted()
        assert tree._insert_line_y is None
        assert dropped[-1] == (["Vocoder_01.wav"], "vox", 1)

        # External C++ deletion of a hovered item is handled safely
        assert _send_drag_move(tree, hit_rect.center(), mime).isAccepted()
        taken = tree.takeTopLevelItem(tree.indexOfTopLevelItem(items["hit"]))
        assert taken is items["hit"]
        shiboken6.delete(taken)
        assert not tree._is_drop_target_index(tree.indexFromItem(items["vox"], 0))
        assert tree._drop_target_item is None

        # tree.clear() resets active drag state cleanly
        vox_rect = tree.visualItemRect(items["vox"])
        assert _send_drag_move(tree, vox_rect.center(), mime).isAccepted()
        assert tree._drop_target_item is items["vox"]
        tree.clear()
        assert tree._drop_target_item is None
        assert tree._insert_line_y is None
    finally:
        host.close()
        host.deleteLater()
        _font_app.processEvents()


def test_folder_drop_highlight_renders_violet_across_all_columns_for_unselected_and_selected_rows(
    _font_app,
) -> None:
    for columns in (1, 4):
        host, tree, items = _make_folder_tree(columns=columns)
        host.show()
        _font_app.processEvents()
        try:
            mime = _track_mime(["Vocoder_01.wav"])
            hit_rect = tree.visualItemRect(items["hit"])
            sample_y = hit_rect.center().y()
            sample_xs = (hit_rect.left() + 80, tree.viewport().width() - 30)

            baseline = tree.viewport().grab().toImage()
            base_pxs = [baseline.pixelColor(x, sample_y) for x in sample_xs]

            # Unselected folder hover renders violet tint across entire row width
            assert _send_drag_move(tree, hit_rect.center(), mime).isAccepted()
            _font_app.processEvents()
            hovered = tree.viewport().grab().toImage()
            hov_pxs = [hovered.pixelColor(x, sample_y) for x in sample_xs]
            for base_px, hov_px in zip(base_pxs, hov_pxs, strict=True):
                assert hov_px != base_px
                assert hov_px.red() > hov_px.green() + 10
                assert hov_px.blue() > hov_px.green() + 25

            # Selected folder hover still renders violet under cascaded app + tree stylesheets
            items["hit"].setSelected(True)
            tree.viewport().update()
            _font_app.processEvents()
            sel_hovered = tree.viewport().grab().toImage()
            assert items["hit"].isSelected()
            for x, hov_px in zip(sample_xs, hov_pxs, strict=True):
                assert sel_hovered.pixelColor(x, sample_y) == hov_px

            # Leaving clears highlight back to exact original unselected pixels
            items["hit"].setSelected(False)
            tree.dragLeaveEvent(QDragLeaveEvent())
            _font_app.processEvents()
            restored = tree.viewport().grab().toImage()
            for x, base_px in zip(sample_xs, base_pxs, strict=True):
                assert restored.pixelColor(x, sample_y) == base_px
        finally:
            host.close()
            host.deleteLater()
            _font_app.processEvents()
