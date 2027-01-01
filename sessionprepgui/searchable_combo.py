"""Searchable, viewport-aware dropdown combo box for long table choice lists."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import shiboken6
from PySide6.QtCore import (
    QAbstractItemModel,
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QSortFilterProxyModel,
    Qt,
    Signal,
)
from PySide6.QtGui import QCursor, QFontMetrics, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QStackedWidget,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from .theme import COLORS
from .widgets import BatchComboBox

_DEFAULT_MIN_POPUP_WIDTH = 210
_DEFAULT_SCREEN_MARGIN = 12
_LIST_VERTICAL_PADDING = 4
_TOGGLE_CLOSE_GUARD_S = 0.08
_NON_SHIFT_MODIFIERS = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)
_FILTER_OVERRIDE_KEYS = frozenset({
    Qt.Key.Key_Space,
    Qt.Key.Key_L,
    Qt.Key.Key_Escape,
    Qt.Key.Key_Return,
    Qt.Key.Key_Enter,
    Qt.Key.Key_Up,
    Qt.Key.Key_Down,
    Qt.Key.Key_PageUp,
    Qt.Key.Key_PageDown,
    Qt.Key.Key_Tab,
    Qt.Key.Key_Backtab,
})


@dataclass(frozen=True)
class PopupGeometryRequest:
    """Measured inputs for computing screen-bounded searchable popup geometry."""

    anchor_rect: QRect
    avail_rect: QRect
    search_header_height: int
    row_height: int
    item_count: int
    widest_item_width: int
    scrollbar_width: int
    frame_chrome_h: int = 2
    frame_chrome_w: int = 2
    min_popup_width: int = _DEFAULT_MIN_POPUP_WIDTH
    screen_margin: int = _DEFAULT_SCREEN_MARGIN


def compute_searchable_popup_geometry(req: PopupGeometryRequest) -> tuple[QRect, bool]:
    """Compute screen-bounded global popup geometry and whether a vertical scrollbar is needed."""
    margin = max(0, req.screen_margin)
    avail = req.avail_rect
    anchor = req.anchor_rect
    row_h = max(20, req.row_height)
    desired_list_h = max(row_h, max(1, req.item_count) * row_h) + _LIST_VERTICAL_PADDING
    desired_total_h = req.search_header_height + desired_list_h + req.frame_chrome_h

    max_avail_h = max(1, avail.height() - 2 * margin)
    min_floor_h = min(desired_total_h, req.search_header_height + 2 * row_h + req.frame_chrome_h)
    space_below = max(0, avail.bottom() - anchor.bottom() - margin)
    space_above = max(0, anchor.top() - avail.top() - margin)

    if desired_total_h <= space_below:
        height = desired_total_h
        y = anchor.bottom() + 1
    elif space_below >= space_above:
        height = min(desired_total_h, space_below)
        y = anchor.bottom() + 1
    else:
        height = min(desired_total_h, space_above)
        y = anchor.top() - height

    height = max(min(min_floor_h, max_avail_h), min(height, max_avail_h))
    min_y = avail.top() + margin
    max_y = max(min_y, avail.bottom() - margin - height + 1)
    y = max(min_y, min(y, max_y))

    needs_vscroll = desired_total_h > height
    scroll_w = req.scrollbar_width if needs_vscroll else 0
    max_avail_w = max(anchor.width(), avail.width() - 2 * margin)
    content_w = req.widest_item_width + scroll_w + req.frame_chrome_w
    width = min(max(anchor.width(), req.min_popup_width, content_w), max_avail_w)

    min_x = avail.left() + margin
    max_x = max(min_x, avail.right() - margin - width + 1)
    x = max(min_x, min(anchor.left(), max_x))
    return QRect(x, y, width, height), needs_vscroll


def _canonical_row_text(model: QAbstractItemModel, row: int) -> str:
    """Return canonical UserRole string when present, falling back to DisplayRole."""
    idx = model.index(row, 0)
    if not idx.isValid():
        return ""
    user_val = model.data(idx, Qt.ItemDataRole.UserRole)
    if isinstance(user_val, str) and user_val.strip():
        return user_val.strip()
    display_val = model.data(idx, Qt.ItemDataRole.DisplayRole)
    return str(display_val or "").strip()


class _TokenFilterProxyModel(QSortFilterProxyModel):
    """Case-insensitive whitespace-tokenized filter preserving source model order."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._query: str = ""
        self._tokens: tuple[str, ...] = ()

    def set_query(self, query: str) -> None:
        normalized = query.strip().lower()
        if normalized == self._query:
            return
        if hasattr(self, "beginFilterChange") and hasattr(self, "endFilterChange"):
            self.beginFilterChange()
            self._query = normalized
            self._tokens = tuple(normalized.split()) if normalized else ()
            self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
        else:
            self._query = normalized
            self._tokens = tuple(normalized.split()) if normalized else ()
            self.invalidateFilter()

    def filterAcceptsRow(
        self, source_row: int, source_parent: QModelIndex | QPersistentModelIndex
    ) -> bool:
        del source_parent
        if not self._tokens:
            return True
        model = self.sourceModel()
        if model is None:
            return False
        haystack = _canonical_row_text(model, source_row).lower()
        return all(tok in haystack for tok in self._tokens)

    def best_match_row(self, query: str) -> int:
        """Return proxy row index: exact match -> prefix match -> first visible row."""
        count = self.rowCount()
        if count <= 0:
            return -1
        q = query.strip().lower()
        if not q:
            return 0
        model = self.sourceModel()
        if model is None:
            return 0
        prefix_row = -1
        for proxy_row in range(count):
            src_row = self.mapToSource(self.index(proxy_row, 0)).row()
            canon = _canonical_row_text(model, src_row).lower()
            if canon == q:
                return proxy_row
            if prefix_row < 0 and canon.startswith(q):
                prefix_row = proxy_row
        return prefix_row if prefix_row >= 0 else 0


class _SearchableComboFilterEdit(QLineEdit):
    """Filter input that isolates typing and navigation keys from window shortcuts."""

    step_requested = Signal(int)
    page_requested = Signal(int)
    commit_requested = Signal()
    escape_requested = Signal()
    close_requested = Signal()

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride and isinstance(ev, QKeyEvent):
            if not (ev.modifiers() & _NON_SHIFT_MODIFIERS) and ev.key() in _FILTER_OVERRIDE_KEYS:
                ev.accept()
                return True
        return super().event(ev)

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        key = ev.key()
        if key == Qt.Key.Key_Down:
            self.step_requested.emit(1)
            return
        if key == Qt.Key.Key_Up:
            self.step_requested.emit(-1)
            return
        if key == Qt.Key.Key_PageDown:
            self.page_requested.emit(1)
            return
        if key == Qt.Key.Key_PageUp:
            self.page_requested.emit(-1)
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.commit_requested.emit()
            return
        if key == Qt.Key.Key_Escape:
            self.escape_requested.emit()
            return
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            self.close_requested.emit()
            return
        super().keyPressEvent(ev)


class _SearchableComboPopup(QFrame):
    """Frameless searchable dropdown popup owned by a SearchableBatchComboBox."""

    def __init__(self, owner: SearchableBatchComboBox) -> None:
        super().__init__(owner, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self._owner = owner
        self._kb_nav_cursor_pos: QPoint | None = None
        self._suppress_filter_signal: bool = False
        self.setObjectName("searchableComboPopup")
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay, True)
        # Qt 6 skips ancestor QFrame stylesheet rules on direct QComboBox children.
        self.setStyleSheet(
            "QFrame#searchableComboPopup {"
            f" background-color: {COLORS['surface']};"
            f" border: 1px solid {COLORS['border']};"
            " border-radius: 2px; }"
        )

        self._proxy = _TokenFilterProxyModel(self)
        self._proxy.setSourceModel(owner.model())

        self._search_bar, self.filter_edit = self._build_search_bar(owner.filter_placeholder)
        self._body_stack, self.list_view, self.empty_label = self._build_body(owner.empty_text)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._search_bar, 0)
        root.addWidget(self._body_stack, 1)

        self._connect_signals()

    def _build_search_bar(self, placeholder: str) -> tuple[QWidget, _SearchableComboFilterEdit]:
        bar = QWidget(self)
        bar.setObjectName("searchableComboSearchBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(0)
        edit = _SearchableComboFilterEdit(bar)
        edit.setObjectName("searchableComboFilter")
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        # Shield Qt's internal clear QToolButton from BatchEditTableWidget's inline QToolButton rule.
        edit.setStyleSheet(
            "QLineEdit#searchableComboFilter QToolButton {"
            " background: transparent; border: none; padding: 0; color: #aaaaaa; }"
        )
        lay.addWidget(edit)
        return bar, edit

    def _build_body(self, empty_text: str) -> tuple[QStackedWidget, QListView, QLabel]:
        stack = QStackedWidget(self)
        view = QListView(stack)
        view.setObjectName("searchableComboList")
        view.setModel(self._proxy)
        view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view.setMouseTracking(True)
        view.setUniformItemSizes(True)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)

        empty = QLabel(empty_text, stack)
        empty.setObjectName("searchableComboEmpty")
        empty.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        empty.setWordWrap(True)
        # Shield muted empty-state text from BatchEditTableWidget's inline selected-row QLabel rule.
        empty.setStyleSheet(
            f"color: {COLORS['dim']}; background: transparent; padding: 10px 8px;"
        )

        stack.addWidget(view)
        stack.addWidget(empty)
        return stack, view, empty

    def _connect_signals(self) -> None:
        self.filter_edit.textChanged.connect(self._on_filter_text_changed)
        self.filter_edit.step_requested.connect(self._step_selection)
        self.filter_edit.page_requested.connect(self._page_selection)
        self.filter_edit.commit_requested.connect(self._on_commit)
        self.filter_edit.escape_requested.connect(self._on_escape)
        self.filter_edit.close_requested.connect(self.hide)
        self.list_view.entered.connect(self._on_item_entered)
        self.list_view.clicked.connect(self._on_item_clicked)
        self.list_view.viewport().installEventFilter(self)

    def eventFilter(self, watched: QObject, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.MouseMove and hasattr(self, "_kb_nav_cursor_pos"):
            list_view = getattr(self, "list_view", None)
            if (
                list_view is not None
                and shiboken6.isValid(list_view)
                and watched is list_view.viewport()
                and self._kb_nav_cursor_pos is not None
                and QCursor.pos() != self._kb_nav_cursor_pos
            ):
                self._kb_nav_cursor_pos = None
        return super().eventFilter(watched, ev)

    def _measure_popup_request(self) -> PopupGeometryRequest:
        owner = self._owner
        anchor = QRect(owner.mapToGlobal(QPoint(0, 0)), owner.size())
        screen = (
            QApplication.screenAt(anchor.center())
            or QApplication.screenAt(anchor.topLeft())
            or owner.screen()
            or QApplication.primaryScreen()
        )
        avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 1920, 1080)

        self.ensurePolished()
        self.list_view.ensurePolished()
        fm = QFontMetrics(self.list_view.font())
        icon_w = owner.iconSize().width()
        measured_row_h = self.list_view.sizeHintForRow(0) if owner.count() > 0 else -1
        row_h = max(measured_row_h, fm.height() + 8, 26)
        widest = 0
        for row in range(owner.count()):
            txt_w = fm.horizontalAdvance(owner.itemText(row))
            has_icon = not owner.itemIcon(row).isNull()
            widest = max(widest, txt_w + (icon_w + 8 if has_icon else 0) + 24)

        search_h = max(36, self._search_bar.sizeHint().height())
        sb_w = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, self.list_view)
        return PopupGeometryRequest(
            anchor_rect=anchor,
            avail_rect=avail,
            search_header_height=search_h,
            row_height=row_h,
            item_count=owner.count(),
            widest_item_width=widest,
            scrollbar_width=max(12, sb_w),
        )

    def open_for_owner(self) -> None:
        owner = self._owner
        if self._proxy.sourceModel() is not owner.model():
            self._proxy.setSourceModel(owner.model())
        self.list_view.setIconSize(owner.iconSize())
        self.list_view.setFont(owner.font())
        self._kb_nav_cursor_pos = QCursor.pos()

        self._suppress_filter_signal = True
        try:
            if self.filter_edit.text():
                self.filter_edit.clear()
        finally:
            self._suppress_filter_signal = False
        self._proxy.set_query("")
        self._body_stack.setCurrentIndex(0)

        rect, _needs_scroll = compute_searchable_popup_geometry(self._measure_popup_request())
        self.setGeometry(rect)
        self.show()
        self._select_owner_current_row()
        self.filter_edit.setFocus(Qt.FocusReason.PopupFocusReason)

    def _select_owner_current_row(self) -> None:
        count = self._proxy.rowCount()
        if count <= 0:
            return
        model = self._owner.model()
        src_row = self._owner.currentIndex()
        proxy_idx = (
            self._proxy.mapFromSource(model.index(src_row, 0))
            if model is not None and 0 <= src_row < self._owner.count()
            else QModelIndex()
        )
        if not proxy_idx.isValid():
            proxy_idx = self._proxy.index(0, 0)
        self.list_view.setCurrentIndex(proxy_idx)
        self.list_view.scrollTo(proxy_idx, QAbstractItemView.ScrollHint.PositionAtCenter)

    def _on_filter_text_changed(self, text: str) -> None:
        if self._suppress_filter_signal:
            return
        self._kb_nav_cursor_pos = QCursor.pos()
        self._proxy.set_query(text)
        if self._proxy.rowCount() <= 0:
            self._body_stack.setCurrentIndex(1)
            return
        self._body_stack.setCurrentIndex(0)
        if not text.strip():
            self._select_owner_current_row()
            return
        best_row = self._proxy.best_match_row(text)
        if best_row >= 0:
            idx = self._proxy.index(best_row, 0)
            self.list_view.setCurrentIndex(idx)
            self.list_view.scrollTo(idx, QAbstractItemView.ScrollHint.EnsureVisible)

    def _step_selection(self, delta: int) -> None:
        count = self._proxy.rowCount()
        if self._body_stack.currentIndex() != 0 or count <= 0:
            return
        self._kb_nav_cursor_pos = QCursor.pos()
        cur = self.list_view.currentIndex()
        row = cur.row() if cur.isValid() else -1
        target = max(0, min(count - 1, (0 if row < 0 else row + delta)))
        idx = self._proxy.index(target, 0)
        self.list_view.setCurrentIndex(idx)
        self.list_view.scrollTo(idx, QAbstractItemView.ScrollHint.EnsureVisible)

    def _page_selection(self, direction: int) -> None:
        row_h = max(20, self.list_view.sizeHintForRow(0))
        page_rows = max(1, (self.list_view.viewport().height() // row_h) - 1)
        self._step_selection(direction * page_rows)

    def _on_item_entered(self, proxy_idx: QModelIndex) -> None:
        if not proxy_idx.isValid():
            return
        if self._kb_nav_cursor_pos is not None and QCursor.pos() == self._kb_nav_cursor_pos:
            return
        self._kb_nav_cursor_pos = None
        self.list_view.setCurrentIndex(proxy_idx)

    def _on_item_clicked(self, proxy_idx: QModelIndex) -> None:
        if proxy_idx.isValid():
            self._commit_proxy_index(proxy_idx)

    def _on_commit(self) -> None:
        if self._body_stack.currentIndex() != 0 or self._proxy.rowCount() <= 0:
            return
        cur = self.list_view.currentIndex()
        if cur.isValid():
            self._commit_proxy_index(cur)

    def _commit_proxy_index(self, proxy_idx: QModelIndex) -> None:
        src_idx = self._proxy.mapToSource(proxy_idx)
        if not src_idx.isValid():
            return
        mods = QApplication.keyboardModifiers()
        live_batch = bool(
            (mods & Qt.KeyboardModifier.AltModifier)
            and (mods & Qt.KeyboardModifier.ShiftModifier)
        )
        self._owner._commit_popup_row(src_idx.row(), live_batch=live_batch)

    def _on_escape(self) -> None:
        if self.filter_edit.text():
            self.filter_edit.clear()
            return
        self.hide()

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        pos = ev.position().toPoint()
        if not self.rect().contains(pos) and shiboken6.isValid(self._owner):
            owner_rect = QRect(self._owner.mapToGlobal(QPoint(0, 0)), self._owner.size())
            if owner_rect.contains(ev.globalPosition().toPoint()):
                self._owner._mark_owner_click_close()
        super().mousePressEvent(ev)

    def hideEvent(self, ev: Any) -> None:
        super().hideEvent(ev)
        if shiboken6.isValid(self._owner):
            self._owner._on_popup_hidden()


class SearchableBatchComboBox(BatchComboBox):
    """BatchComboBox opening a tall, viewport-aware popup with integrated live search."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        filter_placeholder: str = "Filter groups\u2026",
        empty_text: str = "No matching groups",
    ) -> None:
        super().__init__(parent)
        self.filter_placeholder = filter_placeholder
        self.empty_text = empty_text
        self._popup: _SearchableComboPopup | None = None
        self._committing: bool = False
        self._last_popup_close: float = 0.0
        self._closed_by_owner_click: bool = False

    def is_popup_visible(self) -> bool:
        return bool(
            self._popup is not None
            and shiboken6.isValid(self._popup)
            and self._popup.isVisible()
        )

    def showPopup(self) -> None:
        if (
            self._closed_by_owner_click
            and (time.monotonic() - self._last_popup_close) < _TOGGLE_CLOSE_GUARD_S
        ):
            self._closed_by_owner_click = False
            self.batch_mode = False
            self.setProperty("_batch_mode", False)
            return
        self._closed_by_owner_click = False
        if self.count() == 0:
            self.batch_mode = False
            self.setProperty("_batch_mode", False)
            return
        if self._popup is None or not shiboken6.isValid(self._popup):
            self._popup = _SearchableComboPopup(self)
        self._popup.open_for_owner()

    def hidePopup(self) -> None:
        if self.is_popup_visible():
            assert self._popup is not None
            self._popup.hide()

    def clear(self) -> None:
        self.hidePopup()
        super().clear()

    def setModel(self, model: QAbstractItemModel) -> None:
        self.hidePopup()
        super().setModel(model)

    def hideEvent(self, ev: Any) -> None:
        self.hidePopup()
        super().hideEvent(ev)

    def wheelEvent(self, event: Any) -> None:
        if self.is_popup_visible():
            event.accept()
            return
        event.ignore()

    def _mark_owner_click_close(self) -> None:
        self._closed_by_owner_click = True

    def _commit_popup_row(self, src_row: int, *, live_batch: bool) -> None:
        if not (0 <= src_row < self.count()):
            self.hidePopup()
            return
        if live_batch:
            self.batch_mode = True
            self.setProperty("_batch_mode", True)
        self._committing = True
        try:
            self.hidePopup()
            self.setCurrentIndex(src_row)
            self.activated.emit(src_row)
            self.textActivated.emit(self.itemText(src_row))
        finally:
            self._committing = False
            if shiboken6.isValid(self):
                self.batch_mode = False
                self.setProperty("_batch_mode", False)

    def _on_popup_hidden(self) -> None:
        self._last_popup_close = time.monotonic()
        if not self._committing:
            self.batch_mode = False
            self.setProperty("_batch_mode", False)
        self.update()
