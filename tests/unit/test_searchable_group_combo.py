"""Unit and integration tests for SearchableBatchComboBox and Phase 2 Group dropdown."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QCursor, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMainWindow, QTableWidgetItem, QToolButton, QWidget

from sessionpreplib.models import ProcessorResult, SessionContext, TrackContext
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionprepgui.searchable_combo import (
    PopupGeometryRequest,
    SearchableBatchComboBox,
    compute_searchable_popup_geometry,
)
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.theme import apply_dark_theme
from sessionprepgui.tracks.group_utils import GROUP_NONE_LABEL, LINK_INDICATOR, color_swatch_icon
from sessionprepgui.tracks.groups_controller import GroupsController
from sessionprepgui.tracks.table_widgets import TrackCol, _DraggableTrackTable


class _StubShell:
    def __init__(self) -> None:
        self.parent_widget = QWidget()
        self.status_messages: list[str] = []

    def show_status(self, message: str) -> None:
        self.status_messages.append(message)

    def progress_start(self, text: str, *, owner=None) -> None: pass
    def progress_message(self, text: str) -> None: pass
    def progress_value(self, current: int, total: int) -> None: pass
    def progress_finish(self, text: str) -> None: pass
    def progress_fail(self, text: str) -> None: pass
    def clear_progress(self) -> None: pass
    def set_phase_enabled(self, phase_index: int, enabled: bool) -> None: pass
    def switch_to_phase(self, phase_index: int) -> None: pass
    def current_phase(self) -> int: return 1
    def is_phase_enabled(self, phase_index: int) -> bool: return True
    def register_phase_progress_layout(self, phase_index: int, layout) -> None: pass
    def dialog_parent(self) -> QWidget: return self.parent_widget
    def is_batch_mode(self) -> bool: return False
    def is_closing_after_daw(self) -> bool: return False
    def resume_close_after_daw(self) -> None: pass
    def set_window_title(self, title: str) -> None: pass


def _make_group_combo(groups: list[tuple[str, bool]]) -> SearchableBatchComboBox:
    combo = SearchableBatchComboBox()
    combo.setIconSize(QSize(16, 16))
    combo.addItem(GROUP_NONE_LABEL)
    combo.setItemData(0, None, Qt.ItemDataRole.UserRole)
    for idx, (name, linked) in enumerate(groups, start=1):
        label = f"{name}{LINK_INDICATOR}" if linked else name
        combo.addItem(color_swatch_icon("#ff6d0f18"), label)
        combo.setItemData(idx, name, Qt.ItemDataRole.UserRole)
    return combo


def test_geometry_expands_downward_beyond_ten_rows_for_long_group_list():
    req = PopupGeometryRequest(
        anchor_rect=QRect(660, 260, 110, 24),
        avail_rect=QRect(0, 0, 1920, 1040),
        search_header_height=38,
        row_height=26,
        item_count=30,
        widest_item_width=180,
        scrollbar_width=14,
    )
    rect, needs_scroll = compute_searchable_popup_geometry(req)
    assert rect.top() == 284
    assert rect.bottom() <= 1040 - 12
    assert rect.height() > 38 + 20 * 26  # far beyond Qt's default 10-row cap
    assert needs_scroll is True
    assert rect.width() >= 210


def test_geometry_stays_compact_for_short_group_list_without_scrollbar():
    req = PopupGeometryRequest(
        anchor_rect=QRect(660, 260, 110, 24),
        avail_rect=QRect(0, 0, 1920, 1040),
        search_header_height=38,
        row_height=26,
        item_count=5,
        widest_item_width=150,
        scrollbar_width=14,
    )
    rect, needs_scroll = compute_searchable_popup_geometry(req)
    assert rect.top() == 284
    assert rect.height() == 38 + (5 * 26 + 4) + 2
    assert needs_scroll is False


def test_geometry_flips_upward_when_anchored_near_bottom_edge():
    req = PopupGeometryRequest(
        anchor_rect=QRect(660, 960, 110, 24),
        avail_rect=QRect(0, 0, 1920, 1040),
        search_header_height=38,
        row_height=26,
        item_count=25,
        widest_item_width=170,
        scrollbar_width=14,
    )
    rect, needs_scroll = compute_searchable_popup_geometry(req)
    assert rect.bottom() < 960
    assert rect.top() >= 12
    assert rect.height() == 38 + (25 * 26 + 4) + 2
    assert needs_scroll is False


def test_geometry_clamps_wide_popup_horizontally_within_screen():
    req = PopupGeometryRequest(
        anchor_rect=QRect(1820, 200, 90, 24),
        avail_rect=QRect(0, 0, 1920, 1040),
        search_header_height=38,
        row_height=26,
        item_count=8,
        widest_item_width=320,
        scrollbar_width=14,
    )
    rect, _ = compute_searchable_popup_geometry(req)
    assert rect.width() >= 322
    assert rect.right() <= 1920 - 12
    assert rect.left() >= 12


def test_lazy_popup_allocation_and_closed_size_hint_parity(_font_app):
    combos = [_make_group_combo([("Kick", True), ("Bass", False)]) for _ in range(25)]
    try:
        assert all(c._popup is None for c in combos)
        assert combos[0].sizeHint().width() < 210
    finally:
        for c in combos:
            c.deleteLater()
        _font_app.processEvents()


def test_filtering_ranks_canonical_user_role_over_linked_suffix_and_restores_on_clear(_font_app):
    groups = [
        ("Kick In", True),
        ("Kick", True),
        ("Lead Vox", False),
        ("BG Vox", False),
        ("Elec Gtr", False),
        ("Acoustic Gtr", False),
    ]
    combo = _make_group_combo(groups)
    apply_dark_theme(combo)
    combo.setCurrentIndex(combo.findData("Lead Vox"))
    combo.show()
    _font_app.processEvents()
    try:
        combo.showPopup()
        _font_app.processEvents()
        popup = combo._popup
        assert popup is not None and popup.isVisible()
        assert popup.filter_edit.hasFocus()
        opened_height = popup.height()

        # Exact match on canonical UserRole ("Kick") wins over earlier prefix ("Kick In") despite 🔗 suffix
        popup.filter_edit.setText("kick")
        _font_app.processEvents()
        assert popup.height() == opened_height  # stable height while filtering
        assert popup._proxy.rowCount() == 2
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "Kick"

        # Multi-token query matches across spaces; (None) is filtered out
        popup.filter_edit.setText("bg vox")
        _font_app.processEvents()
        assert popup._proxy.rowCount() == 1
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "BG Vox"

        # Clearing query (simulating Backspace or clear × button) restores highlight to Lead Vox, not (None)
        popup.filter_edit.setText("")
        _font_app.processEvents()
        assert popup._proxy.rowCount() == len(groups) + 1
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "Lead Vox"

        # Typing "none" still finds (None)
        popup.filter_edit.setText("none")
        _font_app.processEvents()
        assert popup._proxy.rowCount() == 1
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) is None
    finally:
        combo.hidePopup()
        combo.close()
        combo.deleteLater()
        _font_app.processEvents()


def test_keyboard_navigation_commit_empty_state_and_clear_then_close_escape(_font_app):
    groups = [("Kick", True), ("Snare", True), ("Elec Gtr", False), ("Lead Gtr", False)]
    combo = _make_group_combo(groups)
    combo.setCurrentIndex(combo.findData("Kick"))
    activated_texts: list[str] = []
    combo.textActivated.connect(activated_texts.append)
    combo.show()
    _font_app.processEvents()
    try:
        combo.showPopup()
        _font_app.processEvents()
        popup = combo._popup
        assert popup is not None

        # Empty match state: Enter is a safe no-op
        popup.filter_edit.setText("zzz")
        _font_app.processEvents()
        assert popup._body_stack.currentIndex() == 1
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Return)
        _font_app.processEvents()
        assert popup.isVisible()
        assert activated_texts == []
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "Kick"

        # First Escape clears filter and keeps popup open (re-highlighting Kick)
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Escape)
        _font_app.processEvents()
        assert popup.isVisible()
        assert popup.filter_edit.text() == ""
        assert popup._body_stack.currentIndex() == 0
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "Kick"

        # Second Escape closes popup without changing group
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Escape)
        _font_app.processEvents()
        assert not popup.isVisible()
        assert activated_texts == []
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "Kick"

        # Reopen, filter "gtr", press Down to Lead Gtr (focus stays in search), press Enter to commit
        combo.showPopup()
        _font_app.processEvents()
        popup.filter_edit.setText("gtr")
        _font_app.processEvents()
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Down)
        _font_app.processEvents()
        assert popup.filter_edit.hasFocus()
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Return)
        _font_app.processEvents()
        assert not popup.isVisible()
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "Lead Gtr"
        assert activated_texts == ["Lead Gtr"]
    finally:
        combo.hidePopup()
        combo.close()
        combo.deleteLater()
        _font_app.processEvents()


def test_filter_edit_isolates_space_and_l_from_window_shortcuts(_font_app):
    host = QWidget()
    space_fired: list[bool] = []
    loop_fired: list[bool] = []
    sc_space = QShortcut(QKeySequence(Qt.Key.Key_Space), host)
    sc_space.activated.connect(lambda: space_fired.append(True))
    sc_loop = QShortcut(QKeySequence(Qt.Key.Key_L), host)
    sc_loop.activated.connect(lambda: loop_fired.append(True))

    combo = _make_group_combo([("Lead Vox", False), ("BG Vox", False)])
    combo.setParent(host)
    host.resize(400, 200)
    host.show()
    _font_app.processEvents()
    try:
        combo.showPopup()
        _font_app.processEvents()
        popup = combo._popup
        assert popup is not None
        edit = popup.filter_edit

        for key, mod in (
            (Qt.Key.Key_L, Qt.KeyboardModifier.ShiftModifier),
            (Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier),
        ):
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, key, mod)
            QApplication.sendEvent(edit, ev)
            assert ev.isAccepted()

        QTest.keyClicks(edit, "Lead Vox")
        _font_app.processEvents()
        assert edit.text() == "Lead Vox"
        assert space_fired == []
        assert loop_fired == []
    finally:
        combo.hidePopup()
        host.close()
        host.deleteLater()
        _font_app.processEvents()


def test_alt_shift_batch_assignment_survives_filtering_and_resets_on_cancel(_font_app, monkeypatch):
    state = WorkspaceState(config=build_defaults())
    shell = _StubShell()
    table = _DraggableTrackTable()
    table.setColumnCount(8)
    proc = PeakCappedRmsProcessor()
    proc.configure({})

    tracks = [
        TrackContext(f"vox_{i}.wav", f"/tmp/vox_{i}.wav", None, 48000, 1, 48000, "24-bit", "PCM_24", 1.0)
        for i in range(3)
    ]
    for t in tracks:
        t.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", -4.0, "Sustained", "RMS", {"gain_db_individual": -4.0, "original_gain_db": -4.0}
        )
    state.session = SessionContext(tracks, {}, processors=[proc])
    state.session_groups = [
        {"name": "Kick", "color": "Red", "gain_linked": True, "daw_target": "KIK", "match_method": "contains", "match_pattern": "kick"},
        {"name": "Lead Vox", "color": "Blue", "gain_linked": False, "daw_target": "VOX", "match_method": "contains", "match_pattern": "vox"},
    ]
    table.setRowCount(3)
    for r, t in enumerate(tracks):
        table.setItem(r, 0, QTableWidgetItem(t.filename))

    ctrl = GroupsController(
        state,
        shell,
        track_table=table,
        on_find_table_row=lambda fn: next((i for i, tr in enumerate(tracks) if tr.filename == fn), -1),
    )
    try:
        for r, t in enumerate(tracks):
            ctrl.create_group_combo(r, t)
        combo0 = table.cellWidget(0, TrackCol.GROUP)
        assert isinstance(combo0, SearchableBatchComboBox)
        table.selectAll()

        # Real Alt+Shift mousePressEvent latches batch_mode, survives filtering, and commits all 3 rows
        alt_shift = Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ShiftModifier
        monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: alt_shift))
        QTest.mousePress(combo0, Qt.MouseButton.LeftButton, alt_shift, combo0.rect().center())
        monkeypatch.undo()
        _font_app.processEvents()
        popup = combo0._popup
        assert popup is not None and popup.isVisible()
        assert combo0.batch_mode is True
        popup.filter_edit.setText("lead")
        _font_app.processEvents()
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Return)
        _font_app.processEvents()
        assert [t.group for t in tracks] == ["Lead Vox", "Lead Vox", "Lead Vox"]
        assert combo0.batch_mode is False

        # Re-open with batch_mode latched, then cancel via Escape -> batch_mode resets so next edit affects only row 0
        combo0.batch_mode = True
        combo0.setProperty("_batch_mode", True)
        combo0.showPopup()
        _font_app.processEvents()
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Escape)
        _font_app.processEvents()
        assert combo0.batch_mode is False

        combo0.showPopup()
        _font_app.processEvents()
        popup.filter_edit.setText("kick")
        _font_app.processEvents()
        QTest.keyClick(popup.filter_edit, Qt.Key.Key_Return)
        _font_app.processEvents()
        assert [t.group for t in tracks] == ["Kick", "Lead Vox", "Lead Vox"]

        # Model clear and setModel close any open popup cleanly
        combo0.showPopup()
        _font_app.processEvents()
        assert combo0.is_popup_visible()
        ctrl.refresh_group_combos()
        _font_app.processEvents()
        assert not combo0.is_popup_visible()

        combo0.showPopup()
        _font_app.processEvents()
        assert combo0.is_popup_visible()
        combo0.setModel(combo0.model())
        _font_app.processEvents()
        assert not combo0.is_popup_visible()

        # Re-selecting an already-assigned group under Alt+Shift still batch-assigns selected rows
        table.selectAll()
        combo0.batch_mode = True
        combo0.setProperty("_batch_mode", True)
        combo0.showPopup()
        _font_app.processEvents()
        assert combo0._popup is not None
        QTest.keyClick(combo0._popup.filter_edit, Qt.Key.Key_Return)
        _font_app.processEvents()
        assert [t.group for t in tracks] == ["Kick", "Kick", "Kick"]
    finally:
        ctrl.page.deleteLater()
        table.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_single_click_commit_and_owner_click_toggle_close_guard(_font_app):
    combo = _make_group_combo([("Kick", True), ("Bass", False), ("VOX", False)])
    combo.show()
    _font_app.processEvents()
    try:
        combo.showPopup()
        _font_app.processEvents()
        popup = combo._popup
        assert popup is not None and popup.isVisible()

        # Single click on "Bass" commits immediately
        bass_proxy = popup._proxy.index(2, 0)
        rect = popup.list_view.visualRect(bass_proxy)
        QTest.mouseClick(popup.list_view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        _font_app.processEvents()
        assert not popup.isVisible()
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "Bass"

        # Toggle-close guard suppresses bounce reopen right after clicking the owning combo
        combo.showPopup()
        _font_app.processEvents()
        assert popup.isVisible()
        combo._mark_owner_click_close()
        combo.hidePopup()
        _font_app.processEvents()
        combo.showPopup()
        _font_app.processEvents()
        assert not popup.isVisible()
    finally:
        combo.hidePopup()
        combo.close()
        combo.deleteLater()
        _font_app.processEvents()


def test_selected_tinted_row_renders_border_muted_empty_surface_and_hides_clear_on_reopen(_font_app):
    win = QMainWindow()
    apply_dark_theme(win)
    table = _DraggableTrackTable(win)
    win.setCentralWidget(table)
    table.setColumnCount(2)
    table.setRowCount(1)
    table.setItem(0, 0, QTableWidgetItem("Other Drums_01.wav"))
    combo = _make_group_combo([("Kick", True), ("Loops", False)])
    combo.setStyleSheet("QComboBox { color: #dddddd; }")
    table.setCellWidget(0, 1, combo)
    table.selectRow(0)
    win.resize(500, 300)
    win.show()
    _font_app.processEvents()
    try:
        combo.showPopup()
        _font_app.processEvents()
        popup = combo._popup
        assert popup is not None
        assert popup.frameWidth() == 1

        popup.filter_edit.setText("zzz")
        _font_app.processEvents()
        assert "#888888" in popup.empty_label.styleSheet()
        img = popup.grab().toImage()
        assert img.pixelColor(img.width() // 2, 0).name() == "#555555"
        assert img.pixelColor(0, img.height() // 2).name() == "#555555"
        assert img.pixelColor(img.width() - 1, img.height() // 2).name() == "#555555"
        assert img.pixelColor(img.width() // 2, img.height() - 1).name() == "#555555"
        assert img.pixelColor(img.width() // 2, img.height() - 12).name() == "#2d2d2d"

        # Reopening clears query without blocking Qt's internal clear-button visibility slot
        combo.hidePopup()
        _font_app.processEvents()
        combo.showPopup()
        _font_app.processEvents()
        deadline = 75
        while deadline > 0:
            visible_clear = [b for b in popup.filter_edit.findChildren(QToolButton) if b.isVisible()]
            if not visible_clear:
                break
            QTest.qWait(20)
            _font_app.processEvents()
            deadline -= 1
        assert popup.filter_edit.text() == ""
        assert [b for b in popup.filter_edit.findChildren(QToolButton) if b.isVisible()] == []
    finally:
        combo.hidePopup()
        win.close()
        win.deleteLater()
        _font_app.processEvents()


def test_stationary_cursor_over_viewport_does_not_hijack_filter_or_clear_selection(_font_app, monkeypatch):
    cursor_pt = QPoint(100, 100)
    monkeypatch.setattr(QCursor, "pos", staticmethod(lambda: cursor_pt))
    groups = [("Kick In", True), ("Kick", True)] + [(f"Group {i:02d}", False) for i in range(3, 45)]
    combo = _make_group_combo(groups)
    combo.setCurrentIndex(combo.findData("Group 40"))
    combo.show()
    _font_app.processEvents()
    try:
        combo.showPopup()
        _font_app.processEvents()
        popup = combo._popup
        assert popup is not None
        assert popup._kb_nav_cursor_pos == cursor_pt

        # Stationary cursor firing synthetic entered() during filter & filter-clear scroll is ignored
        popup.filter_edit.setText("kick")
        _font_app.processEvents()
        assert popup._kb_nav_cursor_pos == cursor_pt
        popup.list_view.entered.emit(popup._proxy.index(0, 0))
        _font_app.processEvents()
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "Kick"

        popup.filter_edit.setText("")
        _font_app.processEvents()
        assert popup._kb_nav_cursor_pos == cursor_pt
        popup.list_view.entered.emit(popup._proxy.index(0, 0))
        _font_app.processEvents()
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "Group 40"

        # Once the cursor actually moves, hover tracking resumes
        cursor_pt = QPoint(100, 140)
        popup.list_view.entered.emit(popup._proxy.index(2, 0))
        _font_app.processEvents()
        cur_src = popup._proxy.mapToSource(popup.list_view.currentIndex()).row()
        assert combo.itemData(cur_src, Qt.ItemDataRole.UserRole) == "Kick"
    finally:
        combo.hidePopup()
        combo.close()
        combo.deleteLater()
        _font_app.processEvents()


def test_batch_mode_resets_even_when_slot_does_not_clear_it_or_combo_empty(_font_app):
    combo = SearchableBatchComboBox()
    combo.batch_mode = True
    combo.setProperty("_batch_mode", True)
    combo.showPopup()  # empty combo early return must reset batch_mode
    assert combo.batch_mode is False
    assert combo.property("_batch_mode") is False

    combo.addItem("Kick")
    combo.setItemData(0, "Kick", Qt.ItemDataRole.UserRole)
    seen_during_slot: list[bool] = []
    combo.textActivated.connect(lambda _t: seen_during_slot.append(combo.batch_mode))
    combo.batch_mode = True
    combo.setProperty("_batch_mode", True)
    combo._commit_popup_row(0, live_batch=False)
    assert seen_during_slot == [True]
    assert combo.batch_mode is False
    assert combo.property("_batch_mode") is False
    combo.deleteLater()
    _font_app.processEvents()
