"""Unit tests for content-driven Groups table layout and CONTENT_INSET scrollbar gutter."""

from __future__ import annotations

import copy
from typing import Any

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractItemView, QApplication, QStyle, QStyleOptionComboBox
import pytest

from sessionprepgui import mainwindow
from sessionprepgui.daw import SessionAssemblyController
from sessionprepgui.prefs.config_pages import GroupsTableWidget, _PREFS_GROUPS_COL_SPEC
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.groups_table_layout import (
    GROUPS_MATCH_PATTERN_MIN_WIDTH,
    ScrollGutterTableWidget,
    apply_groups_table_layout,
)
from sessionprepgui.settings import _DEFAULT_GROUPS, build_defaults
from sessionprepgui.theme import CONTENT_INSET, apply_dark_theme
from sessionprepgui.tracks.groups_tab import SESSION_GROUPS_COL_SPEC
from sessionprepgui.widgets import TableCellComboBox
from sessionpreplib.models import SessionContext


@pytest.fixture
def qapp() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    created = QApplication([])
    created.setStyle("Fusion")
    return created


def _dispose(widget: Any, qapp: QApplication) -> None:
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_groups_table_layout_fits_content_widths_and_reclaims_space_for_match_pattern(
    qapp: QApplication,
) -> None:
    short_colors = [
        {"name": "*DRM-TRK", "argb": "#ff5a0e16"},
        {"name": "*BAS-TRK", "argb": "#ff360966"},
    ]
    short_groups = copy.deepcopy(_DEFAULT_GROUPS)
    for idx, g in enumerate(short_groups):
        g["color"] = short_colors[idx % 2]["name"]
        g["daw_target"] = g["name"][:3].upper()

    cfg = build_defaults()
    cfg["colors"] = short_colors
    cfg["group_presets"]["Default"] = short_groups

    dlg = PreferencesDialog(cfg)
    try:
        apply_dark_theme(dlg)
        dlg.resize(1280, 740)
        dlg.show()
        dlg._global_tree.setCurrentItem(dlg._global_items["groups"])
        qapp.processEvents()
        qapp.processEvents()

        tbl = dlg._groups_page._groups_widget.table
        assert isinstance(tbl, ScrollGutterTableWidget)
        assert tbl.columnWidth(0) < 120
        assert tbl.columnWidth(1) < 120
        assert tbl.columnWidth(2) < 75
        assert tbl.columnWidth(3) < 75
        assert tbl.columnWidth(4) < 110
        assert tbl.columnWidth(6) >= 450

        assert tbl.horizontalHeaderItem(2).text() == "Gain-\nLinked"
        assert tbl.horizontalHeaderItem(3).text() == "Strip\nSilence"
        assert tbl.horizontalHeaderItem(2).textAlignment() == Qt.AlignmentFlag.AlignCenter
        assert tbl.horizontalHeaderItem(3).textAlignment() == Qt.AlignmentFlag.AlignCenter
        assert "Gain-Linked" in tbl.horizontalHeaderItem(2).toolTip()

        # Match cell uses TableCellComboBox with non-clipped "contains" and ignores closed wheel
        combo = tbl.cellWidget(0, 5)
        assert isinstance(combo, TableCellComboBox)
        opt = QStyleOptionComboBox()
        combo.initStyleOption(opt)
        edit_rect = combo.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, combo
        )
        assert edit_rect.width() >= combo.fontMetrics().horizontalAdvance("contains")
        before_idx = combo.currentIndex()
        wheel = QWheelEvent(
            QPointF(5, 5), QPointF(5, 5), QPointF(0, -120).toPoint(), QPointF(0, -120).toPoint(),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        )
        QApplication.sendEvent(combo, wheel)
        assert not wheel.isAccepted()
        assert combo.currentIndex() == before_idx
    finally:
        _dispose(dlg, qapp)


def test_groups_table_layout_is_idempotent_shrinks_and_emits_single_change_signal(
    qapp: QApplication,
) -> None:
    colors = [
        {"name": "*DRM-TRK", "argb": "#ff5a0e16"},
        {"name": "Electric Violet Lightest", "argb": "#ffbf00fc"},
    ]
    widget = GroupsTableWidget(
        color_provider=lambda: (
            [c["name"] for c in colors],
            lambda n: next((c["argb"] for c in colors if c["name"] == n), None),
        ),
        all_colors_provider=lambda: colors,
    )
    try:
        widget.set_groups([
            {
                "name": "Kick",
                "color": "*DRM-TRK",
                "gain_linked": True,
                "strip_silence": True,
                "daw_target": "KIK",
                "match_method": "contains",
                "match_pattern": "kick,kik",
            },
        ])
        tbl = widget.table
        first = apply_groups_table_layout(tbl, _PREFS_GROUPS_COL_SPEC)
        second = apply_groups_table_layout(tbl, _PREFS_GROUPS_COL_SPEC)
        assert first == second

        narrow_name_w = tbl.columnWidth(0)
        narrow_color_w = tbl.columnWidth(1)
        narrow_daw_w = tbl.columnWidth(4)

        widget.set_groups([
            {
                "name": "Kick",
                "color": "*DRM-TRK",
                "gain_linked": True,
                "strip_silence": True,
                "daw_target": "KIK",
                "match_method": "contains",
                "match_pattern": "kick,kik",
            },
            {
                "name": "Acoustic Lead Guitar",
                "color": "Electric Violet Lightest",
                "gain_linked": False,
                "strip_silence": False,
                "daw_target": "ALL_ACOUSTIC_BUS",
                "match_method": "regex",
                "match_pattern": "^ac_gtr.*",
            },
        ])
        assert tbl.columnWidth(0) > narrow_name_w
        assert tbl.columnWidth(1) > narrow_color_w
        assert tbl.columnWidth(4) > narrow_daw_w
        assert tbl.item(1, 6).toolTip() == "^ac_gtr.*"

        # Pattern edit and row add each emit groups_changed exactly once (no re-entrant storm)
        hits: list[int] = []
        widget.groups_changed.connect(lambda: hits.append(1))
        tbl.item(0, 6).setText("kick,kik,bd")
        assert len(hits) == 1
        hits.clear()
        widget._on_add()
        assert len(hits) == 1

        # Removing added + long rows shrinks columns back to compact width
        tbl.setCurrentCell(2, 0)
        widget._on_remove()
        tbl.setCurrentCell(1, 0)
        widget._on_remove()
        assert tbl.columnWidth(0) == narrow_name_w
        assert tbl.columnWidth(1) == narrow_color_w
        assert tbl.columnWidth(4) == narrow_daw_w
    finally:
        _dispose(widget, qapp)


def test_groups_table_scrollbar_gutter_surface_colors_overflow_and_resize_stability(
    qapp: QApplication,
) -> None:
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg)
    try:
        apply_dark_theme(dlg)
        dlg.resize(1280, 620)
        dlg.show()
        dlg._global_tree.setCurrentItem(dlg._global_items["groups"])
        qapp.processEvents()
        qapp.processEvents()

        tbl = dlg._groups_page._groups_widget.table
        assert tbl.verticalScrollBar().isVisible()
        vcontainer = tbl.verticalScrollBar().parentWidget()
        assert vcontainer is not None
        assert vcontainer.x() - (tbl.viewport().geometry().right() + 1) == CONTENT_INSET
        assert tbl.horizontalHeader().x() == tbl.viewport().x()
        assert tbl.horizontalHeader().width() == tbl.viewport().width()

        # Rendered surface stays #252525 while right gutter beside header and viewport is #1e1e1e
        img = tbl.grab().toImage()
        vp = tbl.viewport().geometry()
        assert img.pixelColor(vp.left() + 20, vp.top() + 5).name() == "#252525"
        assert img.pixelColor(vp.right() + 3, 10).name() == "#1e1e1e"
        assert img.pixelColor(vp.right() + 3, vp.top() + 20).name() == "#1e1e1e"

        # 1 px dialog resize emits at most one last-column resize (zero oscillation)
        resizes: list[tuple[int, int, int]] = []
        tbl.horizontalHeader().sectionResized.connect(lambda c, o, n: resizes.append((c, o, n)))
        dlg.resize(1279, 620)
        qapp.processEvents()
        qapp.processEvents()
        assert len(resizes) <= 1

        # Manual widening of Match Pattern sticks and shows horizontal scrollbar
        base_w = tbl.columnWidth(6)
        tbl.horizontalHeader().resizeSection(6, base_w + 140)
        qapp.processEvents()
        qapp.processEvents()
        assert tbl.columnWidth(6) == base_w + 140
        assert tbl.horizontalScrollBar().isVisible()

        # 1..6 px overflow triggers horizontal scrollbar in both ScrollPerItem and ScrollPerPixel
        for mode in (QAbstractItemView.ScrollMode.ScrollPerItem, QAbstractItemView.ScrollMode.ScrollPerPixel):
            tbl.setHorizontalScrollMode(mode)
            for ov in (0, 1, 3, 6, 73):
                others = sum(tbl.columnWidth(c) for c in range(6))
                tbl.horizontalHeader().resizeSection(6, max(160, tbl.viewport().width() - others + ov))
                qapp.processEvents()
                qapp.processEvents()
                hbar = tbl.horizontalScrollBar()
                if ov == 0:
                    assert hbar.maximum() == 0 and not hbar.isVisible()
                else:
                    assert hbar.maximum() > 0 and hbar.isVisible()
                    if mode == QAbstractItemView.ScrollMode.ScrollPerPixel:
                        assert hbar.maximum() == tbl.horizontalHeader().length() - tbl.viewport().width()
        tbl.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerItem)

        # Filtering hides scrollbar (gutter 0) and clearing restores gutter WITHOUT resizing
        dlg._global_filter_edit.setText("kick")
        qapp.processEvents()
        qapp.processEvents()
        assert not tbl.verticalScrollBar().isVisible()
        assert tbl.viewportMargins().right() == 0
        empty_img = tbl.grab().toImage()
        empty_vp = tbl.viewport().geometry()
        assert empty_img.pixelColor(empty_vp.left() + 20, empty_vp.bottom() - 20).name() == "#252525"

        dlg._global_filter_edit.clear()
        qapp.processEvents()
        qapp.processEvents()
        assert tbl.verticalScrollBar().isVisible()
        assert tbl.viewportMargins().right() == CONTENT_INSET

        # Narrow dialog never crushes Match Pattern below its minimum floor
        dlg.resize(700, 520)
        qapp.processEvents()
        qapp.processEvents()
        assert tbl.columnWidth(6) >= GROUPS_MATCH_PATTERN_MIN_WIDTH
    finally:
        _dispose(dlg, qapp)


def test_scroll_gutter_table_preserves_manual_width_on_height_resize_and_syncs_hbar_to_vbar_overflow(
    qapp: QApplication,
) -> None:
    # Part 1: Height-only resize keeps manually widened Match Pattern and horizontal scrollbar intact
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg)
    try:
        apply_dark_theme(dlg)
        dlg.resize(1280, 620)
        dlg.show()
        dlg._global_tree.setCurrentItem(dlg._global_items["groups"])
        qapp.processEvents()
        qapp.processEvents()
        tbl = dlg._groups_page._groups_widget.table
        widened = tbl.columnWidth(6) + 140
        tbl.horizontalHeader().resizeSection(6, widened)
        qapp.processEvents()
        qapp.processEvents()
        assert tbl.horizontalScrollBar().isVisible()

        dlg.resize(1280, 580)
        qapp.processEvents()
        qapp.processEvents()
        assert tbl.columnWidth(6) == widened
        assert tbl.horizontalScrollBar().isVisible()

        # Tall-to-short height-only resize crossing the vbar threshold refits Match Pattern (no spurious hbar)
        dlg.resize(1280, 900)
        qapp.processEvents()
        qapp.processEvents()
        assert not tbl.verticalScrollBar().isVisible()
        assert not tbl.horizontalScrollBar().isVisible()
        dlg.resize(1280, 500)
        qapp.processEvents()
        qapp.processEvents()
        assert tbl.verticalScrollBar().isVisible()
        assert not tbl.horizontalScrollBar().isVisible()
        assert tbl.viewportMargins().right() == CONTENT_INSET
        assert tbl.horizontalHeader().length() == tbl.viewport().width()
    finally:
        _dispose(dlg, qapp)

    # Part 2: Manual horizontal widening inside the ~14 px hbar vertical-overflow band enables vbar + 6 px gutter
    raw = ScrollGutterTableWidget()
    try:
        apply_dark_theme(raw)
        raw.setColumnCount(7)
        raw.setRowCount(6)
        raw.verticalHeader().setDefaultSectionSize(30)
        raw.set_last_column_min_width(120)
        for col in range(6):
            raw.setColumnWidth(col, 60)
        raw.resize(620, 220)
        raw.show()
        qapp.processEvents()
        rows_h = sum(raw.rowHeight(r) for r in range(raw.rowCount()))
        delta_h = (rows_h + 4) - raw.viewport().height()
        raw.resize(620, raw.height() + delta_h)
        qapp.processEvents()
        qapp.processEvents()
        assert not raw.verticalScrollBar().isVisible()
        assert not raw.horizontalScrollBar().isVisible()
        assert raw.viewportMargins().right() == 0

        raw.horizontalHeader().resizeSection(6, 500)
        qapp.processEvents()
        qapp.processEvents()
        assert raw.horizontalScrollBar().isVisible()
        assert raw.verticalScrollBar().isVisible()
        assert raw.verticalScrollBar().maximum() > 0
        assert raw.viewportMargins().right() == CONTENT_INSET

        # Narrowing back below viewport width hides both scrollbars and collapses gutter cleanly
        raw.horizontalHeader().resizeSection(6, 120)
        qapp.processEvents()
        qapp.processEvents()
        assert not raw.horizontalScrollBar().isVisible()
        assert not raw.verticalScrollBar().isVisible()
        assert raw.viewportMargins().right() == 0
    finally:
        _dispose(raw, qapp)


def test_phase2_groups_tab_shares_auto_sizing_gutter_dirty_dot_and_single_signal(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mainwindow, "load_config", build_defaults)
    monkeypatch.setattr(mainwindow, "save_config", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        SessionAssemblyController,
        "configure_daw_processors",
        lambda self: setattr(self._state, "daw_processors", []),
    )
    cfg = build_defaults()
    win = mainwindow.SessionPrepWindow()
    try:
        apply_dark_theme(win)
        win.state.session = SessionContext(tracks=[], output_tracks=[], config=cfg)
        win.state.session_groups = copy.deepcopy(cfg["group_presets"]["Default"])
        win.groups_controller.populate_groups_tab()
        win._phase_tabs.setTabEnabled(1, True)
        win._phase_tabs.setCurrentIndex(1)
        win.phase2_page.detail_tabs.setTabEnabled(2, True)
        win.phase2_page.detail_tabs.setCurrentIndex(2)
        win.resize(1400, 620)
        win.show()
        qapp.processEvents()
        qapp.processEvents()

        tbl = win.groups_controller.page.table
        assert isinstance(tbl, ScrollGutterTableWidget)
        assert tbl.horizontalHeaderItem(2).text() == "Gain-\nLinked"
        assert tbl.columnWidth(5) >= GROUPS_MATCH_PATTERN_MIN_WIDTH
        assert tbl.verticalScrollBar().isVisible()
        vcontainer = tbl.verticalScrollBar().parentWidget()
        assert vcontainer is not None
        assert vcontainer.x() - (tbl.viewport().geometry().right() + 1) == CONTENT_INSET

        # Phase 2 reserves extra width on Color for the trailing dirty indicator dot
        phase2_layout = apply_groups_table_layout(tbl, SESSION_GROUPS_COL_SPEC)
        prefs_equiv = apply_groups_table_layout(
            tbl,
            type(SESSION_GROUPS_COL_SPEC)(
                name_col=0, color_col=1, checkbox_cols=(2,),
                daw_target_col=3, match_col=4, pattern_col=5, dirty_dot_pad=0,
            ),
        )
        assert phase2_layout.column_widths[1] >= prefs_equiv.column_widths[1] + 14
        apply_groups_table_layout(tbl, SESSION_GROUPS_COL_SPEC)

        # Match Pattern edit and Add Row each emit groups_modified exactly once
        hits: list[int] = []
        win.groups_controller.groups_modified.connect(lambda: hits.append(1))
        tbl.item(0, 5).setText("kick,bd,edited")
        assert len(hits) == 1
        hits.clear()
        win.groups_controller.add_group_row()
        assert len(hits) == 1
    finally:
        win.daw_controller.dispose()
        _dispose(win, qapp)
