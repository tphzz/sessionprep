"""Phase 3 Signal Flow inspector panel, corrected calculation table, and DAG graph view."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import html
import math
from typing import Any

from PySide6.QtCore import QEvent, QLocale, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QHideEvent, QKeyEvent, QKeySequence, QPalette, QResizeEvent, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.audio_utils import dbfs_offset
from sessionpreplib.signal_flow import trace_signal_flow_path

from ..controls import FormActionButton
from ..icons import icon, icon_path
from ..prefs.param_form import ConfigResetButton
from ..theme import COLORS, FILE_COLOR_RMS_TARGET, FILE_COLOR_PEAK_CAPPED
from .capabilities import (
    SIGNAL_FLOW_STALE_LABELS,
    capabilities_for_mode,
    format_stale_reasons_short,
)
from .signal_flow_graph_view import SignalFlowGraphView
from .signal_flow_leaf import (
    LeafRenderContext,
    LeafTrackMeta,
    TIER0_TOGGLE_ROLE,
    Tier0HeaderSpec,
    UNASSIGNED_LEAF_ROLE,
    build_tier0_heading,
    build_unassigned_leaf_node,
    format_leaf_notes,
    graph_leaf_fader_shift_db,
    is_graph_gain_staging_off,
    is_graph_unity_mode,
    is_leaf_inactive_class,
    lookup_leaf_meta,
    resolve_col3_header,
    resolve_leaf_governing,
    resolve_leaf_in_levels,
    resolve_leaf_pre_gain,
)

_STACK_EMPTY = 0
_STACK_BUSY = 1
_STACK_ERROR = 2
_STACK_CONTENT = 3

_VIEW_TABLE = 0
_VIEW_GRAPH = 1

_AMBER_BG = "#2a251b"
_AMBER_BORDER = "#5c4a26"
_INFO_BG = "#1c2634"
_INFO_BORDER = "#2e5078"
_GREEN_BG = "#1b2920"
_GREEN_BORDER = "#2e5a3b"
_ERR_BG = "#2e1a1a"
_ERR_BORDER = "#6e3030"
_OVERRIDE_TINT = "#4a3b1f"
_TIER_BG = "#202226"
_MASTER_BG = "#222a30"
_BLOCKED_ROW_BG = "#2e1a1a"

_FOCUS_BTN_QSS = f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
_FLAT_LINK_QSS = (
    f"QPushButton {{ border: 2px solid transparent; background: transparent; "
    f"color: {COLORS['information']}; font-weight: bold; padding: 0px 2px; border-radius: 2px; }}"
    f"QPushButton:hover {{ text-decoration: underline; }}"
    f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
    f"QPushButton:disabled {{ color: {COLORS['dim']}; }}"
)
_TRIM_SHORT_TAG = {
    "TrackControl": "TC",
    "Protility": "Pr",
    "Trim": "Tr",
    "JS: Volume Adjustment": "JSFX",
    "Channel Input Trim": "InFX",
    "Mixtool": "Mxt",
    "Channel Pre-Gain": "Pre",
    "Input Trim": "Trim",
}
_PILL_WRAP_WIDTH = 640
_PILL_UNWRAP_WIDTH = 664
_CB_WRAP_WIDTH = 440
_CB_UNWRAP_WIDTH = 464
_PILL_POPOVER_MAX_W = 360


class _ControlsBarWidget(QWidget):
    """Responsive controls bar whose minimum width matches the compact primary row (<= 360 px)."""

    def __init__(self, primary_row_widgets: Callable[[], tuple[QWidget, ...]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._primary_widgets = primary_row_widgets

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        widgets = self._primary_widgets()
        if not widgets:
            return hint
        min_w = sum(w.minimumSizeHint().width() for w in widgets) + 6 * max(0, len(widgets) - 1) + 14
        return QSize(min(hint.width(), min_w, 340), hint.height())


class _PathBarWidget(QWidget):
    """On-demand contextual Path trace bar with explicit dismiss button."""

    def __init__(self, on_dismiss: Callable[[], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sfPathBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            f"QWidget#sfPathBar {{ background-color: #1c2430; border: 1px solid {_INFO_BORDER}; "
            f"border-left: 3px solid {COLORS['information']}; border-radius: 2px; }}"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 4, 4)
        lay.setSpacing(6)
        self._label = QLabel("")
        self._label.setWordWrap(True)
        self._label.setStyleSheet(f"border: none; background: transparent; color: {COLORS['text']};")
        lay.addWidget(self._label, 1)
        self.dismiss_btn = QToolButton()
        self.dismiss_btn.setText("\u00d7")
        self.dismiss_btn.setFixedSize(24, 24)
        self.dismiss_btn.setToolTip("Hide path trace")
        self.dismiss_btn.setAccessibleName("Hide path trace")
        self.dismiss_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.dismiss_btn.setStyleSheet(
            f"QToolButton {{ border: 1px solid transparent; background: transparent; "
            f"color: #88a8cc; font-weight: bold; border-radius: 2px; }}"
            f"QToolButton:hover {{ background-color: #27374b; color: #ffffff; }}"
            f'QToolButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
        )
        self.dismiss_btn.clicked.connect(on_dismiss)
        lay.addWidget(self.dismiss_btn)
        self.hide()

    def text(self) -> str:
        return self._label.text()

    def setText(self, text: str) -> None:
        self._label.setText(text)


def _pill_qss(bg: str, border: str, fg: str) -> str:
    return (
        f"QPushButton {{ background-color: {bg}; border: 1px solid {border}; color: {fg}; "
        f"border-radius: 12px; padding: 2px 10px; min-height: 20px; font-weight: 600; }}"
        f"QPushButton:hover:enabled {{ border-color: {COLORS['information']}; }}"
        f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; padding: 1px 9px; }}'
        f"QPushButton:disabled {{ background-color: #252525; border-color: #444444; color: {COLORS['metadata']}; }}"
    )


class _StatusPillPopover(QFrame):
    """Keyboard-accessible, screen-clamped <= 360 px detail popover for the Signal Flow status pill."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay, True)
        self.setObjectName("sfStatusPopover")
        self.setMaximumWidth(_PILL_POPOVER_MAX_W)
        self.setStyleSheet(
            f"QFrame#sfStatusPopover {{ background-color: #2b2b2b; border: 1px solid {COLORS['border']}; "
            f"border-radius: 3px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(0)
        self._body = QLabel("")
        self._body.setWordWrap(True)
        self._body.setTextFormat(Qt.TextFormat.RichText)
        self._body.setMaximumWidth(_PILL_POPOVER_MAX_W - 24)
        self._body.setStyleSheet(f"border: none; background: transparent; color: {COLORS['text']};")
        lay.addWidget(self._body)

    def show_below(self, anchor: QWidget, html_body: str, *, align_left: bool = False) -> None:
        self._body.setText(html_body)
        self.adjustSize()
        dx = 0 if align_left else (anchor.width() - self.width())
        pos = anchor.mapToGlobal(QPoint(dx, anchor.height() + 4))
        screen = anchor.screen() or QApplication.screenAt(pos) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left(), min(pos.x(), avail.right() - self.width() + 1))
            y = max(avail.top(), min(pos.y(), avail.bottom() - self.height() + 1))
            pos = QPoint(x, y)
        self.move(pos)
        self.show()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


class _SelectedWhiteTextDelegate(QStyledItemDelegate):
    """Guarantee pure #ffffff text across all cells when a table row is selected on #2a6db5."""

    def initStyleOption(self, option: Any, index: Any) -> None:
        super().initStyleOption(option, index)
        if option.state & QStyle.StateFlag.State_Selected:
            white = QColor("#ffffff")
            option.palette.setColor(QPalette.ColorRole.Text, white)
            option.palette.setColor(QPalette.ColorRole.HighlightedText, white)


class _CurrentPageStackedWidget(QStackedWidget):
    """Stacked widget whose size hints track only the active page."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.currentChanged.connect(lambda _index: self.updateGeometry())

    def minimumSizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else super().minimumSizeHint()

    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.sizeHint() if current is not None else super().sizeHint()


class _ShortcutSafeButton(QPushButton):
    """PushButton that claims Space via ShortcutOverride so global playback does not steal it."""

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride and isinstance(ev, QKeyEvent):
            if ev.key() == Qt.Key.Key_Space:
                ev.accept()
                return True
        return super().event(ev)


class _ViewModeToggle(QWidget):
    """Accessible [Table | Graph] segmented toggle with Left/Right/Space navigation and #4499ff focus."""

    mode_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = _VIEW_TABLE
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.table_btn = _ShortcutSafeButton("Table")
        self.graph_btn = _ShortcutSafeButton("Graph")
        for btn, mode, acc in (
            (self.table_btn, _VIEW_TABLE, "Table view"),
            (self.graph_btn, _VIEW_GRAPH, "Auto-routed graph view"),
        ):
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setAccessibleName(acc)
            btn.setMinimumHeight(24)
            btn.clicked.connect(lambda _c=False, m=mode: self.set_mode(m))
            lay.addWidget(btn)
        self._apply_styles()

    @property
    def mode(self) -> int:
        return self._mode

    def set_mode(self, mode: int, *, emit: bool = True) -> None:
        target = _VIEW_GRAPH if mode == _VIEW_GRAPH else _VIEW_TABLE
        changed = target != self._mode
        self._mode = target
        self._apply_styles()
        if emit and changed:
            self.mode_changed.emit(self._mode)

    def _apply_styles(self) -> None:
        self.table_btn.setChecked(self._mode == _VIEW_TABLE)
        self.graph_btn.setChecked(self._mode == _VIEW_GRAPH)
        base = (
            "QPushButton { padding: 1px 10px; border: 1px solid #444444; background-color: #2c2c2c; color: #cccccc; }"
            "QPushButton:hover { background-color: #3a3a3a; color: #ffffff; }"
            "QPushButton:checked { background-color: #2a6db5; border-color: #2a6db5; color: #ffffff; font-weight: bold; }"
            f'QPushButton[keyboardFocus="true"]:focus {{ padding: 0px 9px; border: 2px solid {COLORS["information"]}; }}'
        )
        self.table_btn.setStyleSheet(
            base + "QPushButton { border-right: none; border-top-left-radius: 3px; border-bottom-left-radius: 3px; }"
            f'QPushButton[keyboardFocus="true"]:focus {{ border-right: 2px solid {COLORS["information"]}; }}'
        )
        self.graph_btn.setStyleSheet(
            base + "QPushButton { border-top-right-radius: 3px; border-bottom-right-radius: 3px; }"
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Left:
            self.set_mode(_VIEW_TABLE)
            self.table_btn.setFocus(Qt.FocusReason.TabFocusReason)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.set_mode(_VIEW_GRAPH)
            self.graph_btn.setFocus(Qt.FocusReason.TabFocusReason)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            self.set_mode(_VIEW_GRAPH if self._mode == _VIEW_TABLE else _VIEW_TABLE)
            event.accept()
            return
        super().keyPressEvent(event)


class BusFaderSpinBox(QDoubleSpinBox):
    """StrongFocus 0.1 dB bus-fader editor that ignores unfocused wheel events."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.setProperty("tableNumericEditor", True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setKeyboardTracking(False)
        self.setRange(-144.0, 12.0)
        self.setSingleStep(0.1)
        self.setDecimals(1)
        self.setSuffix(" dB")
        self.setMinimumWidth(86)
        up_url = icon_path("spin-up").as_posix()
        dn_url = icon_path("spin-down").as_posix()
        self.setStyleSheet(
            f"QDoubleSpinBox {{ background-color: #3a3a3a; color: {COLORS['text']}; "
            f"border: 1px solid {COLORS['border']}; border-radius: 2px; padding: 1px 4px; }}"
            f"QDoubleSpinBox:focus {{ border: 2px solid {COLORS['information']}; }}"
            f"QDoubleSpinBox:disabled {{ background-color: #2b2b2b; color: {COLORS['dim']}; border-color: #3a3a3a; }}"
            f"QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ border: none; background: transparent; }}"
            f"QDoubleSpinBox::up-button:hover:enabled, QDoubleSpinBox::down-button:hover:enabled {{ background: #4a4a4a; }}"
            f"QDoubleSpinBox::up-button:pressed:enabled, QDoubleSpinBox::down-button:pressed:enabled {{ background: #2a6db5; }}"
            f"QDoubleSpinBox::up-arrow {{ image: url(\"{up_url}\"); width: 10px; height: 10px; }}"
            f"QDoubleSpinBox::down-arrow {{ image: url(\"{dn_url}\"); width: 10px; height: 10px; }}"
        )

    def wheelEvent(self, event: Any) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_PageUp:
            self.setValue(min(self.maximum(), round(self.value() + 1.0, 1)))
            return
        if event.key() == Qt.Key.Key_PageDown:
            self.setValue(max(self.minimum(), round(self.value() - 1.0, 1)))
            return
        super().keyPressEvent(event)


def _make_banner(
    bg: str, accent: str, border: str, *, action_label: str = "", flat_link: bool = False,
) -> tuple[QWidget, QLabel, QPushButton | None]:
    box = QWidget()
    box.setObjectName("sfBanner")
    box.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    box.setStyleSheet(
        f"QWidget#sfBanner {{ background-color: {bg}; border: 1px solid {border}; "
        f"border-left: 3px solid {accent}; border-radius: 2px; }}"
    )
    lay = QHBoxLayout(box)
    lay.setContentsMargins(8, 5, 8, 5)
    lay.setSpacing(8)
    lbl = QLabel("")
    lbl.setWordWrap(True)
    lbl.setStyleSheet(f"border: none; background: transparent; color: {COLORS['text']};")
    lay.addWidget(lbl, 1)
    btn: QPushButton | None = None
    if action_label:
        if flat_link:
            btn = QPushButton(action_label)
            btn.setFlat(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setStyleSheet(_FLAT_LINK_QSS)
        else:
            btn = FormActionButton(action_label)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setStyleSheet(_FOCUS_BTN_QSS)
        lay.addWidget(btn)
    box.hide()
    return box, lbl, btn


def _classify_tier(node: dict[str, Any]) -> int:
    ttype = str(node.get("track_type", ""))
    name_up = str(node.get("track_name", "")).upper()
    if ttype == "RoutingFolder":
        return 1
    if ttype == "Master" or node.get("is_terminal") or node.get("is_post_terminal") or name_up.startswith("MIX"):
        return 3
    return 2


def _tier_heading(
    tier: int,
    *,
    has_trims: bool,
    ignore_balance: bool = False,
    all_faders_unity: bool = False,
    daw_mode: str = "protools",
    fader_ceiling_db: float = 12.0,
) -> str:
    if tier == 1:
        if daw_mode == "reaper":
            return "TIER 1 \u00b7 FOLDER TRACKS (ISBUS)"
        if daw_mode == "logic":
            return "TIER 1 \u00b7 SUMMING STACKS"
        if daw_mode == "studiopro":
            return "TIER 1 \u00b7 BUS FOLDERS"
        if daw_mode == "cubase":
            return "TIER 1 \u00b7 FOLDER GROUP BUSES"
        if daw_mode == "ardour":
            return "TIER 1 \u00b7 GROUP & AUDIO BUSES"
        return "TIER 1 \u00b7 ROUTING FOLDERS"
    if tier == 3:
        if daw_mode in ("logic", "cubase"):
            return "TIER 3 \u00b7 MIX BUS & STEREO OUT"
        if daw_mode == "studiopro":
            return "TIER 3 \u00b7 MIX BUS & MAIN"
        return "TIER 3 \u00b7 MIX BUS & MASTER"
    if daw_mode in ("dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
        if daw_mode == "logic":
            bus_title = "AUX & STEM BUSES"
            trim_lbl = "Slot 1 Utility \u2192 Gain"
        elif daw_mode == "studiopro":
            bus_title = "GROUP & FX BUSES"
            trim_lbl = "Pre-Insert Trim"
        elif daw_mode == "cubase":
            bus_title = "GROUP & STEM BUSES"
            trim_lbl = "Channel Strip Pre-Gain"
        elif daw_mode == "ardour":
            bus_title = "SUBGROUP & STEM BUSES"
            trim_lbl = "Input Trim"
        else:
            bus_title = "SUBMIX & STEM BUSES" if daw_mode == "reaper" else "SUBMIX BUSES"
            trim_lbl = "Slot 1 Trim"
        if not has_trims:
            return f"TIER 2 \u00b7 {bus_title}"
        if ignore_balance:
            return (
                f"TIER 2 \u00b7 {bus_title} \u00b7 {trim_lbl} \u00b7 0 dB Faders"
                if all_faders_unity
                else f"TIER 2 \u00b7 {bus_title} \u00b7 {trim_lbl} \u00b7 Fader Staging"
            )
        return f"TIER 2 \u00b7 {bus_title} \u00b7 {trim_lbl} + Inverse Fader (\u2264 +{fader_ceiling_db:.1f} dB)"
    if not has_trims:
        return "TIER 2 \u00b7 SUBGROUP & STEM AUXES"
    if ignore_balance:
        return (
            "TIER 2 \u00b7 SUBGROUP & STEM AUXES \u00b7 Slot A Trim \u00b7 0 dB Faders"
            if all_faders_unity
            else "TIER 2 \u00b7 SUBGROUP & STEM AUXES \u00b7 Slot A Trim \u00b7 Fader Staging"
        )
    return "TIER 2 \u00b7 SUBGROUP & STEM AUXES \u00b7 Slot A Trim + Inverse Fader"


def _staging_balance_modes(graph_dict: dict[str, Any], gain_mode: str = "") -> tuple[bool, bool]:
    """Return ``(ignore_balance, all_faders_unity)`` truthfully separating balance mode from fader fallback."""
    ignore_balance = is_graph_unity_mode(graph_dict, gain_mode)
    rec = graph_dict.get("recommended_bus_faders") or {}
    all_faders_unity = all(abs(_safe_float(v)) < 0.05 for v in rec.values())
    return ignore_balance, all_faders_unity


def _make_table_item(
    text: str,
    color: str | QColor,
    *,
    bold: bool = False,
    blocked: bool = False,
    is_master: bool = False,
) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setForeground(QColor(color))
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    if blocked:
        it.setBackground(QColor(_BLOCKED_ROW_BG))
    elif is_master:
        it.setBackground(QColor(_MASTER_BG))
    return it


def _count_staged_buses(graph_dict: dict[str, Any], staging_enabled: bool) -> int:
    if not staging_enabled:
        return 0
    rec = graph_dict.get("recommended_bus_faders") or {}
    trims = graph_dict.get("recommended_slot_a_trims") or {}
    return len(set(rec) | set(trims))


def _master_peak_db(graph_dict: dict[str, Any]) -> float | None:
    nodes = graph_dict.get("nodes") or {}
    master = next((n for n in nodes.values() if isinstance(n, dict) and n.get("track_type") == "Master"), None)
    if master is None:
        return None
    pk = master.get("post_fader_peak_db")
    if pk is None:
        pk = master.get("pre_fader_peak_db")
    return None if pk is None else _safe_float(pk)


def _format_num(val: Any, *, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "\u2014"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "\u2014"
    if not math.isfinite(num):
        return "\u2014"
    if abs(num) < 0.05:
        return "0.0"
    return f"{num:+.1f}" if signed else f"{num:.1f}"


def _format_db(val: Any, offset: float = 0.0, *, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "\u2014"
    try:
        num = float(val) + float(offset)
    except (TypeError, ValueError):
        return "\u2014"
    if not math.isfinite(num):
        return "\u2014"
    if abs(num) < 0.05:
        return "0.0 dB"
    return f"{num:+.1f} dB" if signed else f"{num:.1f} dB"


def _format_pk_rms_pair(pk: Any, rms: Any, rms_off: float) -> str:
    if pk is None and rms is None:
        return "\u2014"
    try:
        p_f = None if pk is None or isinstance(pk, bool) else float(pk)
    except (TypeError, ValueError):
        p_f = None
    try:
        r_f = None if rms is None or isinstance(rms, bool) else float(rms)
    except (TypeError, ValueError):
        r_f = None
    p_s = "\u2014" if (p_f is None or not math.isfinite(p_f)) else f"{p_f:.1f}"
    r_s = "\u2014" if (r_f is None or not math.isfinite(r_f)) else f"{r_f + rms_off:.1f}"
    return f"{p_s} / {r_s}"


def _is_bus_staging_eligible(node: dict[str, Any]) -> bool:
    ttype = str(node.get("track_type", ""))
    if ttype not in ("RoutingFolder", "Aux") or node.get("is_parallel_parked"):
        return False
    if node.get("is_muted") or node.get("is_inactive"):
        return False
    ups = len(node.get("upstream_tracks") or [])
    if node.get("slot_a_trim_plugin") and not node.get("slot_a_trim_bypassed") and ups >= 1:
        return True
    return ups >= 1 if ttype == "RoutingFolder" else ups >= 2


def _format_non_staged_fader(node: dict[str, Any], staging_enabled: bool) -> str:
    if node.get("is_parallel_parked"):
        return "-\u221e dB (parked)"
    rec = node.get("recommended_fader_db")
    if rec is None:
        rec = node.get("template_fader_db", 0.0)
    db_txt = _format_db(rec, signed=True)
    if not staging_enabled and _is_bus_staging_eligible(node):
        return f"{db_txt} (staging off)"
    return f"{db_txt} (fixed)"


def _format_slot_a_cell(
    node: dict[str, Any], staging_enabled: bool, *, daw_mode: str = "protools",
) -> tuple[str, str, bool]:
    if node.get("slot_a_blocked_error"):
        slot_lbl = capabilities_for_mode(daw_mode).slot_label.upper()
        return f"{slot_lbl} BLOCKED", COLORS["problems"], True
    if node.get("is_post_terminal"):
        return "\u2014 (exempt)", COLORS["metadata"], False
    if not staging_enabled:
        return "\u2014", COLORS["metadata"], False
    strat = str(node.get("staging_strategy") or "")
    plug = node.get("slot_a_trim_plugin")
    if node.get("staged") and plug and strat in ("trim_and_fader", "trim_only"):
        trim_db = _safe_float(node.get("recommended_trim_db"))
        if node.get("slot_a_trim_replace"):
            tag = "repl"
        elif node.get("slot_a_trim_auto_insert"):
            tag = "auto"
        else:
            tag = _TRIM_SHORT_TAG.get(str(plug), str(plug)[:3])
        return f"{_format_db(trim_db, signed=True)} ({tag})", FILE_COLOR_PEAK_CAPPED.name(), True
    return "\u2014", COLORS["metadata"], False


def _node_notes(node: dict[str, Any], *, staging_enabled: bool = True, daw_mode: str = "protools") -> str:
    if node.get("slot_a_blocked_error"):
        return str(node["slot_a_blocked_error"])
    parts: list[str] = []
    ups = list(node.get("upstream_tracks") or [])
    if ups:
        parts.append(" + ".join(ups[:3]) + (f" (+{len(ups) - 3})" if len(ups) > 3 else ""))
    trim_plug = node.get("slot_a_trim_plugin")
    trim_names = {nm for nm in (trim_plug, node.get("slot_a_trim_replaced_plugin")) if nm}
    raw_ins = list(node.get("active_inserts") or ())
    if trim_names and raw_ins and raw_ins[0] in trim_names:
        raw_ins = raw_ins[1:]
    inserts = raw_ins
    if inserts:
        parts.append("insert: " + ", ".join(inserts[:2]) + (f" +{len(inserts) - 2}" if len(inserts) > 2 else ""))
    if node.get("track_type") == "Master":
        out_b = node.get("output_bus") or ""
        parts.append(f"Annotated only{f' \u00b7 {out_b}' if out_b else ''}")
    elif node.get("is_parallel_parked"):
        parts.append("Untouched (-144.0 dB template default)")
    elif staging_enabled:
        strat = str(node.get("staging_strategy") or "")
        if node.get("staged") and trim_plug and strat in ("trim_and_fader", "trim_only"):
            if node.get("slot_a_trim_replace"):
                prev = str(node.get("slot_a_trim_replaced_plugin") or "").strip()
                tag = f" (replace {prev})" if prev else " (replace)"
            elif node.get("slot_a_trim_auto_insert"):
                tag = " (auto-insert)"
            else:
                tag = ""
            if daw_mode == "cubase" and trim_plug == "Channel Pre-Gain":
                parts.append(f"Pre-Gain{tag}: {_format_db(_safe_float(node.get('recommended_trim_db')), signed=True)}")
            elif daw_mode == "ardour" and trim_plug == "Input Trim":
                parts.append(f"Input Trim{tag}: {_format_db(_safe_float(node.get('recommended_trim_db')), signed=True)}")
            else:
                slot_lbl = (
                    "InputFX"
                    if (daw_mode == "studiopro" and trim_plug == "Channel Input Trim")
                    else capabilities_for_mode(daw_mode).slot_label
                )
                parts.append(
                    f"{slot_lbl} {trim_plug}{tag}: {_format_db(_safe_float(node.get('recommended_trim_db')), signed=True)}"
                )
        elif node.get("staged") and not node.get("is_overridden") and abs(_safe_float(node.get("recommended_fader_db"))) >= 0.05:
            parts.append("auto-staged")
    return " \u00b7 ".join(parts)


def _collect_unsimulated_inserts(graph_dict: dict[str, Any]) -> tuple[list[str], int]:
    nodes = graph_dict.get("nodes") or {}
    items: list[str] = []
    plugin_count = 0
    for name, n in nodes.items():
        if not isinstance(n, dict) or n.get("track_type") in ("Audio", "Instrument"):
            continue
        if n.get("is_inactive") or n.get("is_muted") or n.get("is_parallel_parked") or n.get("pre_fader_peak_db") is None:
            continue
        unsim = list(n.get("active_inserts") or ())
        trim_names = {nm for nm in (n.get("slot_a_trim_plugin"), n.get("slot_a_trim_replaced_plugin")) if nm}
        if trim_names and unsim and unsim[0] in trim_names:
            unsim = unsim[1:]
        if unsim:
            plugin_count += len(unsim)
            items.append(f"{name} ({', '.join(str(p) for p in unsim)})")
    return items, plugin_count


class _SignalFlowTableWidget(QTableWidget):
    """Signal Flow table that toggles TIER 0 on Space/Enter without leaking Space to playback."""

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        on_tier0_toggle: Callable[[], None],
        tier0_row_getter: Callable[[], int | None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(rows, cols, parent)
        self._on_tier0_toggle = on_tier0_toggle
        self._tier0_row_getter = tier0_row_getter

    def _on_tier0_row(self) -> bool:
        t0 = self._tier0_row_getter()
        return t0 is not None and self.currentRow() == t0

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride and isinstance(ev, QKeyEvent):
            if ev.key() == Qt.Key.Key_Space and self._on_tier0_row():
                ev.accept()
                return True
        return super().event(ev)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._on_tier0_row() and event.key() in (
            Qt.Key.Key_Space,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
        ):
            self._on_tier0_toggle()
            event.accept()
            return
        super().keyPressEvent(event)


class SignalFlowPanel(QWidget):
    """Pure UI view for Phase 3 Signal Flow Table, Graph View, Validation Strip, and Path Bar."""

    compute_requested = Signal()
    cancel_requested = Signal()
    reset_all_overrides_requested = Signal()
    bus_override_changed = Signal(str, float)
    bus_override_reset = Signal(str)
    active_only_toggled = Signal(bool)
    tier0_collapsed_changed = Signal(bool)
    edit_config_requested = Signal()
    back_to_routing_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._populating = False
        self._last_graph: dict[str, Any] | None = None
        self._staging_enabled = True
        self._daw_mode = "protools"
        self._fader_ceiling_db = 12.0
        self._apply_trim_gain = True
        self._gain_mode = ""
        self._trim_plugin = ""
        self._selected_node: str | None = None
        self._pill_wrapped = False
        self._cb_wrapped = False
        self._pill_html = ""
        self._is_stale = False
        self._stale_args: tuple[str, tuple[str, ...], bool] | None = None
        self._is_updating = False
        self._updating_args: tuple[tuple[str, ...], bool] | None = None
        self._has_overrides = False
        self._fresh_pill_state: tuple[str, str, str, str, str, str] | None = None
        self._has_balance_banner = False
        self._status_popover = _StatusPillPopover(self)
        self._spin_by_bus: dict[str, BusFaderSpinBox] = {}
        self._row_reset_btns: list[QPushButton] = []
        self._row_by_node: dict[str, int] = {}
        self._leaf_meta: dict[str, LeafTrackMeta] = {}
        self._unassigned_leaves: tuple[LeafTrackMeta, ...] = ()
        self._tier0_collapsed: bool = False
        self._tier0_header_row: int | None = None
        self._tier0_track_rows: list[int] = []
        self._tier0_spec: Tier0HeaderSpec | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 6, 0, 0)
        root.setSpacing(6)

        self.controls_bar = self._build_controls_bar()
        root.addWidget(self.controls_bar)
        self._build_banners(root)

        self.stack = _CurrentPageStackedWidget()
        self.stack.addWidget(self._build_empty_page())
        self.stack.addWidget(self._build_busy_page())
        self.stack.addWidget(self._build_error_page())
        self.stack.addWidget(self._build_content_page())
        root.addWidget(self.stack, 1)

        self.path_bar = _PathBarWidget(self._dismiss_path_bar, self)
        root.addWidget(self.path_bar)

        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._esc_shortcut.setEnabled(False)
        self._esc_shortcut.activated.connect(self._on_escape_pressed)

    def _build_banners(self, root: QVBoxLayout) -> None:
        self.balance_banner, self._balance_lbl, self._balance_btn = _make_banner(
            _AMBER_BG, COLORS["attention"], _AMBER_BORDER, action_label="Action", flat_link=True,
        )
        assert self._balance_btn is not None
        self._balance_btn.hide()
        self._balance_btn.clicked.connect(self._on_balance_action_clicked)
        self._balance_action_kind = ""
        root.addWidget(self.balance_banner)

        self.stale_banner, self._stale_lbl, self._stale_btn = _make_banner(
            _ERR_BG, COLORS["problems"], _ERR_BORDER, action_label="Refresh",
        )
        assert self._stale_btn is not None
        self._stale_btn.clicked.connect(self.compute_requested.emit)
        root.addWidget(self.stale_banner)

        self.disabled_banner, self._disabled_lbl, self._disabled_btn = _make_banner(
            _INFO_BG, COLORS["information"], COLORS["accent"],
            action_label="Edit in Session Config", flat_link=True,
        )
        assert self._disabled_btn is not None
        self._disabled_btn.clicked.connect(self.edit_config_requested.emit)
        root.addWidget(self.disabled_banner)

        self.cycle_banner, self._cycle_lbl, _ = _make_banner(_AMBER_BG, COLORS["attention"], _AMBER_BORDER)
        root.addWidget(self.cycle_banner)

        self.excluded_banner, self._excluded_lbl, _ = _make_banner(_AMBER_BG, COLORS["attention"], _AMBER_BORDER)
        root.addWidget(self.excluded_banner)

    def path_text(self) -> str:
        """Return the current contextual Path trace text."""
        return self.path_bar.text()

    def _dismiss_path_bar(self) -> None:
        self._selected_node = None
        self._sync_table_selection(None)
        self.graph_view.select_node(None, emit=False)
        self.path_bar.hide()

    def _visible_action_btn(self) -> QPushButton:
        return self.cancel_inline_btn if self._is_updating else self.refresh_btn

    def is_updating(self) -> bool:
        """Return True while the panel is displaying non-blocking in-place update chrome."""
        return self._is_updating

    def _editors_locked(self) -> bool:
        return bool(self._is_updating and self._updating_args is not None and self._updating_args[1])

    def _set_row_editors_enabled(self, enabled: bool) -> None:
        for spin in self._spin_by_bus.values():
            spin.setEnabled(enabled)
        for rst in self._row_reset_btns:
            rst.setEnabled(enabled)

    def _clear_updating_visuals(self) -> None:
        self._is_updating = False
        self._updating_args = None
        self.cancel_inline_btn.hide()
        self.refresh_btn.show()
        self._set_row_editors_enabled(True)

    def _build_controls_bar(self) -> QWidget:
        bar = _ControlsBarWidget(lambda: (self.view_toggle, self._visible_action_btn(), self.reset_all_btn))
        bar.setObjectName("sfControlsBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setStyleSheet(
            f"QWidget#sfControlsBar {{ background-color: {COLORS['surface']}; "
            f"border: 1px solid {COLORS['accent']}; border-radius: 2px; }}"
        )
        self._ctrl_grid = QGridLayout(bar)
        self._ctrl_grid.setContentsMargins(6, 4, 8, 4)
        self._ctrl_grid.setHorizontalSpacing(6)
        self._ctrl_grid.setVerticalSpacing(4)

        self.view_toggle = _ViewModeToggle()
        self.view_toggle.mode_changed.connect(self._on_view_mode_changed)
        self._ctrl_grid.addWidget(self.view_toggle, 0, 0)

        self.refresh_btn = FormActionButton("Refresh")
        self.refresh_btn.setToolTip("Refresh Signal Flow preview")
        self.refresh_btn.setAccessibleName("Refresh Signal Flow preview")
        self.refresh_btn.setMinimumHeight(24)
        self.refresh_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.refresh_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.refresh_btn.clicked.connect(self.compute_requested.emit)
        self._ctrl_grid.addWidget(self.refresh_btn, 0, 1)

        self.cancel_inline_btn = FormActionButton("Cancel")
        self.cancel_inline_btn.setToolTip("Cancel Signal Flow update (Esc)")
        self.cancel_inline_btn.setAccessibleName("Cancel Signal Flow update")
        self.cancel_inline_btn.setMinimumHeight(24)
        self.cancel_inline_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_inline_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.cancel_inline_btn.clicked.connect(self.cancel_requested.emit)
        self.cancel_inline_btn.hide()
        self._ctrl_grid.addWidget(self.cancel_inline_btn, 0, 1)

        self.reset_all_btn = FormActionButton("Reset")
        self.reset_all_btn.setToolTip("Reset all manual bus fader overrides")
        self.reset_all_btn.setAccessibleName("Reset all manual bus fader overrides")
        self.reset_all_btn.setMinimumHeight(24)
        self.reset_all_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.reset_all_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.reset_all_btn.setEnabled(False)
        self.reset_all_btn.clicked.connect(self.reset_all_overrides_requested.emit)
        self._ctrl_grid.addWidget(self.reset_all_btn, 0, 2)

        self.active_only_cb = QCheckBox("Active only")
        self.active_only_cb.setChecked(True)
        self.active_only_cb.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.active_only_cb.setStyleSheet("border: none; background: transparent;")
        self.active_only_cb.setToolTip("Hide silent or -\u221e dB parked parallel aux tracks")
        self.active_only_cb.toggled.connect(self._on_active_only_changed)
        self._ctrl_grid.addWidget(self.active_only_cb, 0, 3)

        self._ctrl_grid.setColumnStretch(4, 1)

        self.status_pill = _ShortcutSafeButton("")
        self.status_pill.setObjectName("sfStatusPill")
        self.status_pill.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.status_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_pill.setMinimumWidth(0)
        self.status_pill.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.status_pill.clicked.connect(self._toggle_status_popover)
        self.status_pill.hide()
        self._ctrl_grid.addWidget(self.status_pill, 0, 5, Qt.AlignmentFlag.AlignRight)
        return bar

    def _toggle_status_popover(self) -> None:
        if self._status_popover.isVisible():
            self._status_popover.hide()
        elif self._pill_html:
            self._status_popover.show_below(self.status_pill, self._pill_html, align_left=self._pill_wrapped)

    def _sync_pill_wrap(self, width: int) -> None:
        left_w = (
            self.view_toggle.sizeHint().width()
            + self._visible_action_btn().sizeHint().width()
            + self.reset_all_btn.sizeHint().width()
            + self.active_only_cb.sizeHint().width()
            + 38
        )
        pill_w = self.status_pill.sizeHint().width() if self.status_pill.isVisible() else 0
        wrap_thr = max(_PILL_WRAP_WIDTH, left_w + pill_w + 16)
        unwrap_thr = max(_PILL_UNWRAP_WIDTH, wrap_thr + 24)
        want_pill = width < wrap_thr if not self._pill_wrapped else width < unwrap_thr
        want_cb = width < _CB_WRAP_WIDTH if not self._cb_wrapped else width < _CB_UNWRAP_WIDTH
        if want_pill == self._pill_wrapped and want_cb == self._cb_wrapped:
            return
        self._pill_wrapped = want_pill
        self._cb_wrapped = want_cb
        self._ctrl_grid.removeWidget(self.active_only_cb)
        self._ctrl_grid.removeWidget(self.status_pill)
        if want_cb:
            self._ctrl_grid.addWidget(self.active_only_cb, 1, 0, 1, 6, Qt.AlignmentFlag.AlignLeft)
            self._ctrl_grid.addWidget(self.status_pill, 2, 0, 1, 6, Qt.AlignmentFlag.AlignLeft)
        elif want_pill:
            self._ctrl_grid.addWidget(self.active_only_cb, 0, 3)
            self._ctrl_grid.addWidget(self.status_pill, 1, 0, 1, 6, Qt.AlignmentFlag.AlignLeft)
        else:
            self._ctrl_grid.addWidget(self.active_only_cb, 0, 3)
            self._ctrl_grid.addWidget(self.status_pill, 0, 5, Qt.AlignmentFlag.AlignRight)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._sync_pill_wrap(event.size().width())

    def hideEvent(self, event: QHideEvent) -> None:
        self._status_popover.hide()
        super().hideEvent(event)

    def _build_empty_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 24, 16, 24)
        lay.setSpacing(8)
        lay.addStretch(2)
        self.empty_title = QLabel("Assign at least one track to a Pro Tools template folder")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_title.setStyleSheet(f"color: {COLORS['heading']}; font-weight: bold;")
        self.empty_title.setWordWrap(True)
        lay.addWidget(self.empty_title)

        self.empty_detail = QLabel(
            "Drag tracks into Routing Folders or click Auto-Assign to enable offline Signal Flow preview."
        )
        self.empty_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_detail.setStyleSheet(f"color: {COLORS['metadata']};")
        self.empty_detail.setWordWrap(True)
        lay.addWidget(self.empty_detail)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.compute_empty_btn = FormActionButton("Compute Signal Flow Preview")
        self.compute_empty_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.compute_empty_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.compute_empty_btn.setEnabled(False)
        self.compute_empty_btn.clicked.connect(self.compute_requested.emit)
        btn_row.addWidget(self.compute_empty_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)
        lay.addStretch(3)
        return page

    def _build_busy_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 24, 16, 24)
        lay.setSpacing(10)
        lay.addStretch(1)

        self.busy_label = QLabel("Summing template signal flow\u2026")
        self.busy_label.setStyleSheet(f"color: {COLORS['heading']}; font-weight: bold;")
        self.busy_label.setWordWrap(True)
        lay.addWidget(self.busy_label)

        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 100)
        self.busy_bar.setFixedHeight(14)
        self.busy_bar.setTextVisible(False)
        lay.addWidget(self.busy_bar)

        foot = QHBoxLayout()
        hint = QLabel("Toolbar Create stays enabled (cancels preview cleanly) \u00b7 Press Escape to cancel")
        hint.setStyleSheet(f"color: {COLORS['metadata']};")
        hint.setWordWrap(True)
        foot.addWidget(hint, 1)
        self.cancel_busy_btn = FormActionButton("Cancel")
        self.cancel_busy_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_busy_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.cancel_busy_btn.setAccessibleName("Cancel Signal Flow preview")
        self.cancel_busy_btn.clicked.connect(self.cancel_requested.emit)
        foot.addWidget(self.cancel_busy_btn)
        lay.addLayout(foot)
        lay.addStretch(2)
        return page

    def _build_error_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 16, 12, 16)
        lay.setSpacing(10)

        card = QWidget()
        card.setObjectName("sfErrorCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        card.setStyleSheet(
            f"QWidget#sfErrorCard {{ background-color: {_ERR_BG}; border: 1px solid {_ERR_BORDER}; "
            f"border-left: 3px solid {COLORS['problems']}; border-radius: 2px; }}"
        )
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(4)
        self.error_title = QLabel("Offline Signal Flow preview unavailable")
        self.error_title.setStyleSheet(f"border: none; background: transparent; color: {COLORS['heading']}; font-weight: bold;")
        self.error_title.setWordWrap(True)
        c_lay.addWidget(self.error_title)
        self.error_detail = QLabel("")
        self.error_detail.setStyleSheet(f"border: none; background: transparent; color: {COLORS['metadata']};")
        self.error_detail.setWordWrap(True)
        c_lay.addWidget(self.error_detail)
        lay.addWidget(card)

        btn_row = QHBoxLayout()
        self.retry_btn = FormActionButton("Retry Template Scan")
        self.retry_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.retry_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.retry_btn.clicked.connect(self.compute_requested.emit)
        btn_row.addWidget(self.retry_btn)
        self.back_routing_btn = FormActionButton("Back to Routing && Folders")
        self.back_routing_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.back_routing_btn.setStyleSheet(_FOCUS_BTN_QSS)
        self.back_routing_btn.clicked.connect(self.back_to_routing_requested.emit)
        btn_row.addWidget(self.back_routing_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)
        lay.addStretch(1)
        return page

    def _build_content_page(self) -> QWidget:
        self.view_stack = QStackedWidget()
        self.table = self._build_table()
        self.graph_view = SignalFlowGraphView()
        self.graph_view.node_selected.connect(self._on_graph_node_selected)
        self.graph_view.selection_cleared.connect(self._on_graph_selection_cleared)
        self.graph_view.node_edit_requested.connect(self._open_bus_override_dialog)
        self.view_stack.addWidget(self.table)
        self.view_stack.addWidget(self.graph_view)
        return self.view_stack

    def _build_table(self) -> QTableWidget:
        tbl = _SignalFlowTableWidget(
            0,
            9,
            on_tier0_toggle=self.toggle_tier0_collapsed,
            tier0_row_getter=lambda: self._tier0_header_row,
        )
        tbl.setHorizontalHeaderLabels([
            "Node", "Governs", "In (Pk / RMS)", resolve_col3_header(self._daw_mode, self._gain_mode, self._trim_plugin),
            "To Inserts", "Fader", "Out (Pk / RMS)", "Net \u0394 (dB)", "Feeders / Notes",
        ])
        tbl.setItemDelegate(_SelectedWhiteTextDelegate(tbl))
        tbl.verticalHeader().setVisible(False)
        tbl.setAlternatingRowColors(True)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        tbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        tbl.itemSelectionChanged.connect(self._on_table_selection_changed)
        tbl.cellClicked.connect(self._on_table_cell_clicked)

        hdr = tbl.horizontalHeader()
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        widths = [118, 72, 114, 134, 108, 138, 114, 78, 220]
        for col, w in enumerate(widths):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            tbl.setColumnWidth(col, w)
        hdr.setStretchLastSection(True)
        return tbl

    def is_tier0_collapsed(self) -> bool:
        """Return True when TIER 0 · AUDIO TRACKS rows are collapsed."""
        return self._tier0_collapsed

    def set_tier0_collapsed(self, collapsed: bool, *, emit: bool = False) -> None:
        """Collapse or expand TIER 0 · AUDIO TRACKS rows in place without rebuilding the table."""
        target = bool(collapsed)
        changed = target != self._tier0_collapsed
        self._tier0_collapsed = target
        for r in self._tier0_track_rows:
            if 0 <= r < self.table.rowCount():
                self.table.setRowHidden(r, target)
        if self._tier0_header_row is not None and self._tier0_spec is not None:
            hdr_item = self.table.item(self._tier0_header_row, 0)
            if hdr_item is not None:
                hdr_item.setText(build_tier0_heading(self._tier0_spec, collapsed=target))
        if emit and changed:
            self.tier0_collapsed_changed.emit(target)

    def toggle_tier0_collapsed(self) -> None:
        """Toggle TIER 0 · AUDIO TRACKS collapsed state and notify observers."""
        if self._tier0_header_row is None:
            return
        self.set_tier0_collapsed(not self._tier0_collapsed, emit=True)

    def _on_table_cell_clicked(self, row: int, _col: int) -> None:
        if self._populating:
            return
        if self._tier0_header_row is not None and row == self._tier0_header_row:
            self.toggle_tier0_collapsed()
            return
        self._on_table_selection_changed()

    def _on_view_mode_changed(self, mode: int) -> None:
        self.view_stack.setCurrentIndex(mode)
        if mode == _VIEW_GRAPH and self._last_graph is not None:
            self.graph_view.select_node(self._selected_node, emit=False)

    def _on_balance_action_clicked(self) -> None:
        if self._balance_action_kind == "reset":
            self.reset_all_overrides_requested.emit()
        elif self._balance_action_kind == "config":
            self.edit_config_requested.emit()

    def _on_table_selection_changed(self) -> None:
        if self._populating or self._last_graph is None:
            return
        row = self.table.currentRow()
        if row < 0:
            return
        it = self.table.item(row, 0)
        if it is None or not (it.flags() & Qt.ItemFlag.ItemIsSelectable):
            return
        role_data = it.data(Qt.ItemDataRole.UserRole)
        if role_data == TIER0_TOGGLE_ROLE:
            return
        if role_data == UNASSIGNED_LEAF_ROLE:
            self._selected_node = None
            self.graph_view.select_node(None, emit=False)
            self.path_bar.hide()
            return
        name = it.text()
        self._selected_node = name
        self.graph_view.select_node(name, emit=False)
        self._update_path_bar(name)

    def _on_graph_node_selected(self, name: str) -> None:
        self._selected_node = name
        self._update_path_bar(name)
        self._sync_table_selection(name)

    def _on_graph_selection_cleared(self) -> None:
        self._selected_node = None
        self._sync_table_selection(None)
        self.path_bar.hide()

    def _sync_table_selection(self, name: str | None) -> None:
        self._populating = True
        try:
            row = self._row_by_node.get(name) if name else None
            if row is not None:
                self.table.selectRow(row)
            else:
                self.table.clearSelection()
        finally:
            self._populating = False

    def _effective_slot_label(self) -> str:
        if self._daw_mode == "studiopro":
            return "Slot 1" if self._trim_plugin == "mixtool" else "InputFX"
        return capabilities_for_mode(self._daw_mode).slot_label

    def set_daw_context(
        self,
        daw_mode: str,
        *,
        fader_ceiling_db: float = 12.0,
        apply_trim_gain: bool = True,
        gain_mode: str = "",
        trim_plugin: str = "",
    ) -> None:
        """Configure DAW-specific terminology, Slot 1 vs. Slot A / InputFX / Pre-Gain headers, and fader ceiling."""
        self._daw_mode = daw_mode if daw_mode in ("dawproject", "reaper", "logic", "studiopro", "cubase", "ardour") else "protools"
        caps = capabilities_for_mode(self._daw_mode)
        self._fader_ceiling_db = float(fader_ceiling_db) if math.isfinite(float(fader_ceiling_db)) else 12.0
        self._apply_trim_gain = bool(apply_trim_gain)
        self._gain_mode = str(gain_mode or "")
        self._trim_plugin = str(trim_plugin or "").strip().lower()
        col3_hdr = self.table.horizontalHeaderItem(3)
        if col3_hdr is not None:
            col3_hdr.setText(resolve_col3_header(self._daw_mode, self._gain_mode, self._trim_plugin))
        self.active_only_cb.setToolTip(
            "Hide unassigned tracks and silent or -\u221e dB parked submix buses"
            if self._daw_mode in ("dawproject", "reaper", "logic", "studiopro", "cubase", "ardour")
            else "Hide unassigned tracks and silent or -\u221e dB parked parallel aux tracks"
        )
        if self.stack.currentIndex() == _STACK_EMPTY:
            art = "an" if caps.display_name[:1].lower() in "aeiou" else "a"
            self.empty_title.setText(f"Assign at least one track to {art} {caps.display_name} folder")

    def _open_bus_override_dialog(self, bus_name: str) -> None:
        if self._last_graph is None or not self._staging_enabled or self._editors_locked():
            return
        node = (self._last_graph.get("nodes") or {}).get(bus_name)
        if not isinstance(node, dict) or not node.get("staged") or node.get("slot_a_blocked_error"):
            return
        dlg = QDialog(self)
        try:
            dlg.setWindowTitle(f"Bus Fader Override \u2014 {bus_name}")
            lay = QVBoxLayout(dlg)
            auto_db = _safe_float(node.get("auto_fader_db"))
            cur_db = _safe_float(node.get("recommended_fader_db"), auto_db)
            lay.addWidget(QLabel(f"Target bus fader for {bus_name} (auto: {_format_db(auto_db, signed=True)}):"))
            spin = BusFaderSpinBox(dlg)
            spin.setRange(-144.0, self._fader_ceiling_db)
            spin.setValue(cur_db)
            lay.addWidget(spin)
            btns = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok
                | QDialogButtonBox.StandardButton.Reset
                | QDialogButtonBox.StandardButton.Cancel
            )
            reset_clicked = [False]

            def _on_reset() -> None:
                reset_clicked[0] = True
                dlg.accept()

            btns.accepted.connect(dlg.accept)
            btns.rejected.connect(dlg.reject)
            rst_btn = btns.button(QDialogButtonBox.StandardButton.Reset)
            if rst_btn is not None:
                rst_btn.clicked.connect(_on_reset)
            lay.addWidget(btns)
            accepted = dlg.exec() == QDialog.DialogCode.Accepted
            val = round(spin.value(), 1)
        finally:
            dlg.deleteLater()
        if accepted and self._last_graph is not None and self._staging_enabled and not self._editors_locked():
            if reset_clicked[0]:
                self.bus_override_reset.emit(bus_name)
            else:
                self.bus_override_changed.emit(bus_name, val)

    def _on_escape_pressed(self) -> None:
        if self.stack.currentIndex() == _STACK_BUSY or self._is_updating:
            self.cancel_requested.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and (
            self.stack.currentIndex() == _STACK_BUSY or self._is_updating
        ):
            self.cancel_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def _re_render_current_graph_preserving_chrome(self) -> None:
        if self._last_graph is None:
            return
        was_updating = self._is_updating
        updating_args = self._updating_args
        was_stale = self._is_stale
        stale_args = self._stale_args
        self.show_graph(
            self._last_graph,
            staging_enabled=self._staging_enabled,
            leaf_meta=self._leaf_meta,
            unassigned_leaves=self._unassigned_leaves,
            tier0_collapsed=self._tier0_collapsed,
        )
        if was_updating and updating_args is not None:
            reasons, lock_editors = updating_args
            self.set_updating(True, reasons=reasons, lock_editors=lock_editors)
        elif was_stale and stale_args is not None:
            msg, reasons, has_ov = stale_args
            self.set_stale(True, msg, reasons=reasons, has_overrides=has_ov)

    def _on_active_only_changed(self, checked: bool) -> None:
        self.active_only_toggled.emit(checked)
        self._re_render_current_graph_preserving_chrome()

    def _spin_editor_has_focus(self) -> bool:
        fw = QApplication.focusWidget()
        if fw is None:
            return False
        return any(fw is spin or spin.isAncestorOf(fw) for spin in self._spin_by_bus.values())

    def update_leaf_metadata(
        self,
        leaf_meta: Mapping[str, LeafTrackMeta] | None,
        unassigned_leaves: Sequence[LeafTrackMeta] = (),
    ) -> None:
        """Refresh TIER 0 / Graph leaf annotations in place without re-summing audio or stealing spinbox focus."""
        new_meta = dict(leaf_meta) if leaf_meta is not None else {}
        new_unassigned = tuple(unassigned_leaves)
        if new_meta == self._leaf_meta and new_unassigned == self._unassigned_leaves:
            return
        self._leaf_meta = new_meta
        self._unassigned_leaves = new_unassigned
        if self._last_graph is None or self.stack.currentIndex() != _STACK_CONTENT:
            return
        if self._spin_editor_has_focus():
            return
        self._re_render_current_graph_preserving_chrome()

    def focus_bus_editor(self, bus_name: str) -> None:
        if self.view_stack.currentIndex() == _VIEW_GRAPH:
            self.graph_view.view.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        spin = self._spin_by_bus.get(bus_name)
        if spin is not None and spin.isEnabled():
            spin.setFocus(Qt.FocusReason.OtherFocusReason)

    def restore_focus_after_cancel(self) -> None:
        if self.refresh_btn.isEnabled():
            self.refresh_btn.setFocus(Qt.FocusReason.OtherFocusReason)
        elif self.compute_empty_btn.isEnabled():
            self.compute_empty_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    # ── State renderers ──────────────────────────────────────────────────

    def show_empty(self, *, assigned_count: int, folder_count: int, template_name: str = "") -> None:
        self._last_graph = None
        self._selected_node = None
        self._is_stale = False
        self._stale_args = None
        self._has_overrides = False
        self._fresh_pill_state = None
        self._has_balance_banner = False
        self._clear_updating_visuals()
        self._spin_by_bus.clear()
        self._row_reset_btns.clear()
        self._row_by_node.clear()
        self._leaf_meta.clear()
        self._unassigned_leaves = ()
        self._tier0_header_row = None
        self._tier0_track_rows.clear()
        self._tier0_spec = None
        self._esc_shortcut.setEnabled(False)
        self._hide_all_banners()
        self._status_popover.hide()
        self.status_pill.hide()
        self.path_bar.hide()
        self.refresh_btn.setEnabled(assigned_count > 0)
        self.reset_all_btn.setEnabled(False)
        if assigned_count <= 0:
            daw_label = capabilities_for_mode(self._daw_mode).display_name
            art = "an" if daw_label[:1].lower() in "aeiou" else "a"
            self.empty_title.setText(f"Assign at least one track to {art} {daw_label} template folder")
            self.empty_detail.setText(
                "Drag tracks into Routing Folders or click Auto-Assign to enable offline Signal Flow preview."
            )
            self.compute_empty_btn.setEnabled(False)
        else:
            tmpl = f" ({template_name})" if template_name else ""
            self.empty_title.setText(f"{assigned_count} track(s) assigned across {folder_count} template folder(s)")
            self.empty_detail.setText(f"Computes time-aligned float64 bus sums offline{tmpl}.")
            self.compute_empty_btn.setEnabled(True)
        self.stack.setCurrentIndex(_STACK_EMPTY)

    def show_busy(self, current: int, total: int, message: str) -> None:
        entering = self.stack.currentIndex() != _STACK_BUSY
        fw = QApplication.focusWidget()
        keep_focus = (
            self.cancel_busy_btn,
            self.view_toggle.table_btn,
            self.view_toggle.graph_btn,
            self.active_only_cb,
        )
        if fw is not None and self.isAncestorOf(fw) and fw not in keep_focus:
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._esc_shortcut.setEnabled(True)
        if entering:
            self._is_stale = False
            self._stale_args = None
            self._fresh_pill_state = None
            self._has_balance_banner = False
            self._clear_updating_visuals()
            self._hide_all_banners()
            self._status_popover.hide()
            self.path_bar.hide()
            self.refresh_btn.setEnabled(False)
            self.reset_all_btn.setEnabled(False)
            self._pill_html = ""
            self.status_pill.setCursor(Qt.CursorShape.ArrowCursor)
            self.status_pill.setText("Calculating\u2026")
            self.status_pill.setToolTip("")
            self.status_pill.setEnabled(False)
            self.status_pill.setStyleSheet(_pill_qss("#252525", "#444444", COLORS["metadata"]))
            self.status_pill.show()
            self._sync_pill_wrap(self.width())
        self.busy_label.setText(message)
        if total > 0:
            self.busy_bar.setRange(0, total)
            self.busy_bar.setValue(min(current, total))
        else:
            self.busy_bar.setRange(0, 0)
        self.stack.setCurrentIndex(_STACK_BUSY)

    def show_error(self, title: str, detail: str) -> None:
        self._last_graph = None
        self._selected_node = None
        self._is_stale = False
        self._stale_args = None
        self._has_overrides = False
        self._fresh_pill_state = None
        self._has_balance_banner = False
        self._clear_updating_visuals()
        self._spin_by_bus.clear()
        self._row_reset_btns.clear()
        self._row_by_node.clear()
        self._leaf_meta.clear()
        self._unassigned_leaves = ()
        self._tier0_header_row = None
        self._tier0_track_rows.clear()
        self._tier0_spec = None
        self._esc_shortcut.setEnabled(False)
        self._hide_all_banners()
        self._status_popover.hide()
        self.status_pill.hide()
        self.path_bar.hide()
        self.refresh_btn.setEnabled(True)
        self.reset_all_btn.setEnabled(False)
        self.error_title.setText(f"\u2715  {title}")
        self.error_detail.setText(detail)
        self.stack.setCurrentIndex(_STACK_ERROR)

    def _apply_status_pill(
        self,
        pill_txt: str,
        bg: str,
        bdr: str,
        fg: str,
        plain: str,
        rich: str,
    ) -> None:
        self._pill_html = rich
        self.status_pill.setEnabled(True)
        self.status_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_pill.setText(pill_txt)
        self.status_pill.setToolTip(plain)
        self.status_pill.setAccessibleName(pill_txt)
        self.status_pill.setAccessibleDescription(plain)
        self.status_pill.setStyleSheet(_pill_qss(bg, bdr, fg))
        self.status_pill.show()
        self._sync_pill_wrap(self.width())
        if self._status_popover.isVisible():
            self._status_popover.show_below(self.status_pill, rich, align_left=self._pill_wrapped)

    @staticmethod
    def _stale_pill_copy(reasons: Sequence[str], *, has_overrides: bool) -> tuple[str, str]:
        headline = "Signal Flow preview is out of date"
        bullets: list[str] = []
        for key in reasons:
            lbl = SIGNAL_FLOW_STALE_LABELS.get(key)
            if lbl and lbl not in bullets:
                bullets.append(lbl)
        if not bullets:
            bullets = [SIGNAL_FLOW_STALE_LABELS["external"]]
        bullet_plain = "\n".join(f"\u2022 {b}" for b in bullets)
        bullet_html = "<br/>".join(f"<span style='color:#dddddd;'>\u2022 {html.escape(b)}</span>" for b in bullets)
        prev_line = "Shown bus trims and faders reflect the previous calculation."
        create_line = "Create always recomputes fresh values."
        ov_suffix = " (manual overrides preserved)" if has_overrides else ""
        hint_line = f"Click Refresh to recalculate{ov_suffix}."
        plain = "\n".join([headline, bullet_plain, prev_line, create_line, hint_line])
        rich = (
            f"<div style='margin:0;'>"
            f"<b>{html.escape(headline)}</b><br/>"
            f"{bullet_html}<br/>"
            f"<span style='color:#cccccc;'>{html.escape(prev_line)}</span><br/>"
            f"<span style='color:#aaaaaa;'>{html.escape(create_line)}</span><br/>"
            f"<span style='color:#78b7ff;'>{html.escape(hint_line)}</span>"
            f"</div>"
        )
        return plain, rich

    def set_updating(
        self,
        updating: bool,
        *,
        reasons: Sequence[str] = (),
        lock_editors: bool = True,
    ) -> None:
        """Toggle non-blocking in-place updating chrome while keeping the current graph visible."""
        if updating and self._last_graph is not None:
            had_refresh_focus = QApplication.focusWidget() is self.refresh_btn
            reason_tuple = tuple(reasons)
            self._is_updating = True
            self._updating_args = (reason_tuple, bool(lock_editors))
            self._is_stale = False
            self._stale_args = None
            self.stale_banner.hide()
            self.balance_banner.hide()
            self._status_popover.hide()
            self.refresh_btn.hide()
            self.cancel_inline_btn.show()
            self.cancel_inline_btn.setEnabled(True)
            if had_refresh_focus:
                self.cancel_inline_btn.setFocus(Qt.FocusReason.OtherFocusReason)
            self.reset_all_btn.setEnabled(False)
            self._esc_shortcut.setEnabled(True)
            self._set_row_editors_enabled(not lock_editors)
            short = format_stale_reasons_short(reason_tuple)
            tip = f"Updating Signal Flow ({short})\u2026" if short else "Updating Signal Flow\u2026"
            self._pill_html = ""
            self.status_pill.setEnabled(True)
            self.status_pill.setCursor(Qt.CursorShape.ArrowCursor)
            self.status_pill.setText("\u27f3 Updating\u2026")
            self.status_pill.setToolTip(tip)
            self.status_pill.setAccessibleName("Updating Signal Flow")
            self.status_pill.setAccessibleDescription(tip)
            self.status_pill.setStyleSheet(_pill_qss(_INFO_BG, _INFO_BORDER, "#78b7ff"))
            self.status_pill.show()
            self._sync_pill_wrap(self.width())
            return
        was_updating = self._is_updating
        self._clear_updating_visuals()
        if self.stack.currentIndex() != _STACK_BUSY:
            self._esc_shortcut.setEnabled(False)
        if was_updating:
            self.reset_all_btn.setEnabled(self._has_overrides)
            self._sync_pill_wrap(self.width())

    def set_stale(
        self,
        stale: bool,
        message: str = "",
        *,
        reasons: Sequence[str] = (),
        has_overrides: bool = False,
    ) -> None:
        if self._is_updating:
            self.set_updating(False)
        if stale and self._last_graph is not None:
            reason_tuple = tuple(reasons)
            self._is_stale = True
            self._stale_args = (message, reason_tuple, bool(has_overrides))
            self.balance_banner.hide()
            if message:
                banner_txt = message
            else:
                short = format_stale_reasons_short(reason_tuple)
                ov_note = " (manual overrides preserved)" if has_overrides else ""
                reason_part = f" ({short})" if short else ""
                banner_txt = (
                    f"\u2715  Signal Flow is out of date{reason_part} "
                    f"\u2014 click Refresh to recalculate{ov_note}."
                )
            self._stale_lbl.setText(banner_txt)
            self.stale_banner.show()
            plain, rich = self._stale_pill_copy(reason_tuple, has_overrides=has_overrides)
            self._apply_status_pill(
                "\u2715 Out of date \u00b7 Refresh needed  \u24d8",
                _ERR_BG,
                _ERR_BORDER,
                "#ff8888",
                plain,
                rich,
            )
            return
        self._is_stale = False
        self._stale_args = None
        self.stale_banner.hide()
        if self._last_graph is not None:
            self.balance_banner.setVisible(self._has_balance_banner)
            if self._fresh_pill_state is not None:
                self._apply_status_pill(*self._fresh_pill_state)

    def _hide_all_banners(self) -> None:
        for b in (self.balance_banner, self.stale_banner, self.disabled_banner, self.cycle_banner, self.excluded_banner):
            b.hide()

    def show_graph(
        self,
        graph_dict: dict[str, Any],
        *,
        staging_enabled: bool = True,
        focus_bus: str | None = None,
        leaf_meta: Mapping[str, LeafTrackMeta] | None = None,
        unassigned_leaves: Sequence[LeafTrackMeta] = (),
        tier0_collapsed: bool | None = None,
    ) -> None:
        self._last_graph = graph_dict
        self._staging_enabled = staging_enabled
        self._leaf_meta = dict(leaf_meta) if leaf_meta is not None else {}
        self._unassigned_leaves = tuple(unassigned_leaves)
        if tier0_collapsed is not None:
            self._tier0_collapsed = bool(tier0_collapsed)
        self._clear_updating_visuals()
        self._esc_shortcut.setEnabled(False)
        self.refresh_btn.setEnabled(True)

        target_pk = _safe_float(graph_dict.get("target_peak_db", -6.0), -6.0)
        target_rms = _safe_float(graph_dict.get("target_rms_db", -18.0), -18.0)
        pan_law = _safe_float(graph_dict.get("pan_law_db", -3.0), -3.0)
        conv = str(graph_dict.get("dbfs_convention", "standard"))
        rms_off = dbfs_offset({"dbfs_convention": conv})
        ignore_balance, all_faders_unity = _staging_balance_modes(graph_dict, self._gain_mode)

        self._update_status_pill(
            graph_dict,
            target_pk=target_pk,
            target_rms=target_rms,
            pan_law=pan_law,
            rms_off=rms_off,
            conv=conv,
            staging_enabled=staging_enabled,
            ignore_balance=ignore_balance,
            all_faders_unity=all_faders_unity,
        )
        self._update_balance_strip(graph_dict, staging_enabled)
        self._update_graph_banners(graph_dict, staging_enabled)
        self._populate_table(
            graph_dict,
            target_pk,
            rms_off,
            staging_enabled,
            ignore_balance=ignore_balance,
            all_faders_unity=all_faders_unity,
        )

        if self._selected_node not in self._row_by_node:
            self._selected_node = None
        self._sync_table_selection(self._selected_node)
        self.graph_view.set_graph(
            graph_dict,
            active_only=self.active_only_cb.isChecked(),
            staging_enabled=staging_enabled,
            selected_node=self._selected_node,
            daw_mode=self._daw_mode,
            leaf_meta=self._leaf_meta,
            gain_mode=self._gain_mode,
            trim_plugin=self._trim_plugin,
        )
        self._update_path_bar(self._selected_node)
        self.stack.setCurrentIndex(_STACK_CONTENT)
        if focus_bus:
            self.focus_bus_editor(focus_bus)

    def _pill_badge_spec(
        self,
        graph_dict: dict[str, Any],
        *,
        staging_enabled: bool,
        ignore_balance: bool,
        all_faders_unity: bool,
    ) -> tuple[str, str, str, str, str]:
        val = graph_dict.get("balance_validation") or {}
        status = str(val.get("status", "verified"))
        staged_cnt = _count_staged_buses(graph_dict, staging_enabled)
        caps = capabilities_for_mode(self._daw_mode)
        plural = caps.bus_plural
        bus_word = "bus" if staged_cnt == 1 else plural
        master_pk = _master_peak_db(graph_dict)
        if master_pk is not None and abs(master_pk) < 0.05:
            master_pk = 0.0
        master_name = "Stereo Out" if self._daw_mode == "cubase" else "Master"
        master_s = f" \u00b7 {master_name} {master_pk:.1f} dBFS" if master_pk is not None else ""
        overridden = val.get("overridden_busses") or {}
        ov_cnt = len(overridden) if isinstance(overridden, dict) else 0
        drift = _safe_float(val.get("max_balance_spread_db"))

        if status == "error":
            return f"\u2715 Non-finite audio{master_s}  \u24d8", _ERR_BG, _ERR_BORDER, "#ff8888", str(val.get("summary") or "Non-finite audio quarantined")
        if status == "blocked":
            slot_lbl = caps.slot_label
            return f"\u2715 {slot_lbl} blocked{master_s}  \u24d8", _ERR_BG, _ERR_BORDER, "#ff8888", str(val.get("summary") or f"{slot_lbl} blocked")
        if not staging_enabled:
            return f"\u2139 Staging off{master_s}  \u24d8", _INFO_BG, _INFO_BORDER, "#78b7ff", "Bus staging disabled (read-only summed levels)"
        if status == "override_drift":
            ov_lbl = f"{ov_cnt} override" if ov_cnt == 1 else f"{ov_cnt} overrides"
            return f"\u25b2 {ov_lbl} \u00b7 Drift {drift:+.1f} dB{master_s}  \u24d8", _AMBER_BG, _AMBER_BORDER, "#f0c46c", str(val.get("summary") or f"{ov_lbl} active")
        if status in ("caveat", "unconverged"):
            return f"\u25b2 Attention \u00b7 {staged_cnt} staged{master_s}  \u24d8", _AMBER_BG, _AMBER_BORDER, "#f0c46c", str(val.get("summary") or "Signal Flow attention")
        if status == "converged_shifted":
            return f"\u25cf Balance shifted \u00b7 {staged_cnt} staged{master_s}  \u24d8", _INFO_BG, _INFO_BORDER, "#78b7ff", str(val.get("summary") or f"Balance converged ({staged_cnt} {bus_word} staged)")
        if ignore_balance:
            if all_faders_unity:
                return f"\u25cf Unity 0 dB \u00b7 {staged_cnt} staged{master_s}  \u24d8", _GREEN_BG, _GREEN_BORDER, "#9fe0b0", f"Unity-fader staging active ({staged_cnt} {bus_word} staged)"
            return f"\u25cf Bus staging \u00b7 {staged_cnt} staged{master_s}  \u24d8", _INFO_BG, _INFO_BORDER, "#78b7ff", f"Bus staging active ({staged_cnt} {bus_word} staged \u2014 fader fallback)"
        return f"\u25cf Balance verified \u00b7 {staged_cnt} staged{master_s}  \u24d8", _GREEN_BG, _GREEN_BORDER, "#9fe0b0", str(val.get("summary") or f"File-level balance verified ({staged_cnt} {bus_word} staged)")

    def _pill_detail_copy(
        self,
        graph_dict: dict[str, Any],
        headline: str,
        *,
        target_pk: float,
        target_rms: float,
        pan_law: float,
        rms_off: float,
        conv: str,
    ) -> tuple[str, str]:
        val = graph_dict.get("balance_validation") or {}
        caps = capabilities_for_mode(self._daw_mode)
        if self._daw_mode == "dawproject":
            headline = headline.replace("busses", "buses").replace("Slot A", "Slot 1")
            trim_lbl = "Calibrated" if self._apply_trim_gain else "Unity 0.0 dB"
            spec_line = f"Trim: {trim_lbl} \u00b7 Ceiling: +{self._fader_ceiling_db:.1f} dB \u00b7 Pan law: {pan_law:.1f} dB"
            write_line = caps.write_safety_note
        elif self._daw_mode in ("reaper", "logic", "studiopro", "cubase", "ardour"):
            slot_repl = "Pre-Gain" if self._daw_mode == "cubase" else ("Input Trim" if self._daw_mode == "ardour" else "Slot 1")
            headline = headline.replace("busses", "buses").replace("Slot A", slot_repl)
            pan_suffix = " (comp)" if (graph_dict.get("pan_law_compensated") and pan_law < 0.0) else ""
            spec_line = (
                f"Targets: {target_pk:.1f} pk / {target_rms + rms_off:.1f} RMS \u00b7 "
                f"Ceiling: +{self._fader_ceiling_db:.1f} dB \u00b7 Pan: {pan_law:.1f} dB{pan_suffix}"
            )
            write_line = caps.write_safety_note
        else:
            spec_line = f"Targets: {target_pk:.1f} dBFS pk / {target_rms + rms_off:.1f} dBFS RMS \u00b7 Pan law: {pan_law:.1f} dB"
            write_line = caps.write_safety_note
        unsim, plugin_count = _collect_unsimulated_inserts(graph_dict)
        total_ins = int(val.get("unsimulated_insert_count") or plugin_count)
        if total_ins > 0:
            ins_preview = ", ".join(unsim[:4]) + (" \u2026" if len(unsim) > 4 else "")
            ins_detail = f" ({ins_preview})" if ins_preview else ""
            est_line = f"Initial linear estimates \u2014 {total_ins} active template insert{'s' if total_ins != 1 else ''} unsimulated{ins_detail}."
        else:
            est_line = "Initial linear estimates (unity non-trim inserts, initial faders)."
        scale_txt = "AES17 RMS (+3.01 dB, peaks unshifted)" if conv == "aes17" else "Standard dBFS"
        scale_line = f"Scale: {scale_txt} \u00b7 {write_line}"
        hint_line = "Click or press Space on pill to pin \u00b7 Click any row to trace path."
        plain = "\n".join([headline, spec_line, est_line, scale_line, hint_line])
        rich = (
            f"<div style='margin:0;'>"
            f"<b>{html.escape(headline)}</b><br/>"
            f"<span style='color:#cccccc;'>{html.escape(spec_line)}</span><br/>"
            f"<span style='color:#cccccc;'>{html.escape(est_line)}</span><br/>"
            f"<span style='color:#aaaaaa;'>{html.escape(scale_line)}</span><br/>"
            f"<span style='color:#78b7ff;'>{html.escape(hint_line)}</span>"
            f"</div>"
        )
        return plain, rich

    def _update_status_pill(
        self,
        graph_dict: dict[str, Any],
        *,
        target_pk: float,
        target_rms: float,
        pan_law: float,
        rms_off: float,
        conv: str,
        staging_enabled: bool,
        ignore_balance: bool,
        all_faders_unity: bool,
    ) -> None:
        pill_txt, bg, bdr, fg, headline = self._pill_badge_spec(
            graph_dict, staging_enabled=staging_enabled, ignore_balance=ignore_balance, all_faders_unity=all_faders_unity,
        )
        plain, rich = self._pill_detail_copy(
            graph_dict, headline, target_pk=target_pk, target_rms=target_rms, pan_law=pan_law, rms_off=rms_off, conv=conv,
        )
        self._fresh_pill_state = (pill_txt, bg, bdr, fg, plain, rich)
        self._apply_status_pill(pill_txt, bg, bdr, fg, plain, rich)

    def _update_balance_strip(self, graph_dict: dict[str, Any], staging_enabled: bool) -> None:
        assert self._balance_btn is not None
        val = graph_dict.get("balance_validation") or {}
        status = str(val.get("status", "verified"))
        if status in ("verified", "converged_shifted") or (not staging_enabled and status not in ("blocked", "error")):
            self._has_balance_banner = False
            self.balance_banner.hide()
            return
        summary = str(val.get("summary") or "")
        if not summary:
            self._has_balance_banner = False
            self.balance_banner.hide()
            return
        palette_map = {
            "override_drift": (_AMBER_BG, COLORS["attention"], _AMBER_BORDER, "\u25b2", "Reset Overrides", "reset"),
            "caveat": (_AMBER_BG, COLORS["attention"], _AMBER_BORDER, "\u25b2", "", ""),
            "unconverged": (_AMBER_BG, COLORS["attention"], _AMBER_BORDER, "\u25b2", "Edit in Session Config", "config"),
            "blocked": (_ERR_BG, COLORS["problems"], _ERR_BORDER, "\u2715", "Edit in Session Config", "config"),
            "error": (_ERR_BG, COLORS["problems"], _ERR_BORDER, "\u2715", "", ""),
        }
        bg, acc, bdr, glyph, act_lbl, act_kind = palette_map.get(status, palette_map["caveat"])
        self.balance_banner.setStyleSheet(
            f"QWidget#sfBanner {{ background-color: {bg}; border: 1px solid {bdr}; "
            f"border-left: 3px solid {acc}; border-radius: 2px; }}"
        )
        slot_lbl = self._effective_slot_label()
        summary_display = (
            summary.replace("busses", "buses").replace("Slot A", slot_lbl)
            if self._daw_mode in ("dawproject", "reaper", "logic", "studiopro", "cubase", "ardour")
            else summary
        )
        self._balance_lbl.setText(f"{glyph}  {summary_display}")
        tips: list[str] = []
        blocked_map = val.get("blocked_busses") or {}
        if isinstance(blocked_map, dict) and blocked_map:
            tips.append(f"Blocked {slot_lbl} buses:\n" + "\n".join(f"{k}: {v}" for k, v in blocked_map.items()))
        for cav in val.get("pre_fader_send_caveats") or ():
            tips.append(f"Pre-fader send: {cav.get('source')} -> {cav.get('destination')} ({_safe_float(cav.get('shift_db')):+.1f} dB)")
        self.balance_banner.setToolTip("\n\n".join(tips))
        self._balance_action_kind = act_kind
        if act_lbl:
            self._balance_btn.setText(act_lbl)
            self._balance_btn.show()
        else:
            self._balance_btn.hide()
        self._has_balance_banner = True
        self.balance_banner.show()

    def _update_graph_banners(self, graph_dict: dict[str, Any], staging_enabled: bool) -> None:
        self.disabled_banner.setVisible(not staging_enabled)
        if not staging_enabled:
            self._disabled_lbl.setText(
                "\u2139  Bus fader staging is disabled \u2014 showing read-only summed levels (no bus faders modified on Create)."
            )
        cycles = graph_dict.get("cycles") or []
        if cycles:
            c_txt = "; ".join(" \u2192 ".join(c) for c in cycles[:2])
            self._cycle_lbl.setText(f"\u26a0  Routing cycle detected: {c_txt}. Cycle nodes skipped from bus staging.")
            self.cycle_banner.show()
        else:
            self.cycle_banner.hide()

        excluded = graph_dict.get("excluded_tracks") or {}
        if excluded:
            names = ", ".join(list(excluded.keys())[:3])
            self._excluded_lbl.setText(
                f"\u26a0  {len(excluded)} track(s) excluded from Signal Flow sum (unreadable audio): {names}"
            )
            self.excluded_banner.setToolTip("\n".join(f"{k}: {v}" for k, v in excluded.items()))
            self.excluded_banner.show()
        else:
            self.excluded_banner.hide()

    def _populate_table(
        self,
        graph_dict: dict[str, Any],
        target_pk: float,
        rms_off: float,
        staging_enabled: bool,
        *,
        ignore_balance: bool = False,
        all_faders_unity: bool = False,
    ) -> None:
        self._populating = True
        self._spin_by_bus.clear()
        self._row_reset_btns.clear()
        self._row_by_node.clear()
        self._tier0_header_row = None
        self._tier0_track_rows.clear()
        self._tier0_spec = None
        try:
            self.table.setRowCount(0)
            nodes_map: dict[str, dict[str, Any]] = graph_dict.get("nodes") or {}
            order: list[str] = list(graph_dict.get("topological_order") or nodes_map.keys())
            active_only = self.active_only_cb.isChecked()
            leaf_ctx = LeafRenderContext(
                daw_mode=self._daw_mode,
                gain_mode=self._gain_mode,
                trim_plugin=self._trim_plugin,
                rms_off=rms_off,
                target_pk=target_pk,
                staging_enabled=staging_enabled,
                gain_staging_off=is_graph_gain_staging_off(graph_dict),
                ignore_balance=ignore_balance,
                leaf_shift_db=graph_leaf_fader_shift_db(graph_dict),
            )
            self._append_tier0_section(graph_dict, nodes_map, order, leaf_ctx, active_only=active_only)

            has_trims = staging_enabled and any(
                n.get("slot_a_trim_plugin") or n.get("slot_a_blocked_error") for n in nodes_map.values()
            )
            tiers: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
            override_count = 0
            for name in order:
                node = nodes_map.get(name)
                if not node or node.get("track_type") in ("Audio", "Instrument"):
                    continue
                if active_only and node.get("classification") == "Silent" and not node.get("staged") and not node.get("slot_a_blocked_error"):
                    continue
                if node.get("is_overridden"):
                    override_count += 1
                tiers[_classify_tier(node)].append(node)
            self._has_overrides = bool(staging_enabled and override_count > 0)
            self.reset_all_btn.setEnabled(self._has_overrides)
            for tier_id in (1, 2, 3):
                rows = tiers[tier_id]
                if not rows:
                    continue
                self._append_tier_row(
                    _tier_heading(
                        tier_id,
                        has_trims=has_trims,
                        ignore_balance=ignore_balance,
                        all_faders_unity=all_faders_unity,
                        daw_mode=self._daw_mode,
                        fader_ceiling_db=self._fader_ceiling_db,
                    )
                )
                for node in rows:
                    self._append_bus_row(node, target_pk, rms_off, staging_enabled, ignore_balance=ignore_balance)
        finally:
            self._populating = False

    def _append_tier0_section(
        self,
        graph_dict: dict[str, Any],
        nodes_map: dict[str, dict[str, Any]],
        order: list[str],
        leaf_ctx: LeafRenderContext,
        *,
        active_only: bool,
    ) -> None:
        leaf_nodes: list[dict[str, Any]] = []
        for name in order:
            node = nodes_map.get(name)
            if not node or node.get("track_type") not in ("Audio", "Instrument"):
                continue
            is_silent_only = (
                node.get("classification") == "Silent"
                and node.get("pre_insert_peak_db") is None
                and node.get("pre_fader_peak_db") is None
                and not node.get("non_finite_error")
            )
            if active_only and (is_silent_only or node.get("is_inactive")):
                continue
            leaf_nodes.append(node)
        unassigned = () if active_only else self._unassigned_leaves
        if not leaf_nodes and not unassigned:
            return
        targets: dict[str, str] = {}
        for edge in graph_dict.get("edges") or ():
            if isinstance(edge, Mapping) and edge.get("kind", "main") == "main":
                targets.setdefault(str(edge.get("source") or ""), str(edge.get("target") or ""))
        peak_cnt, rms_cnt, net_vals = 0, 0, []
        for node in leaf_nodes:
            meta = lookup_leaf_meta(str(node.get("track_name") or ""), self._leaf_meta)
            gov, _col, _bold = resolve_leaf_governing(node, meta, gain_staging_off=leaf_ctx.gain_staging_off)
            if gov == "Peak":
                peak_cnt += 1
            elif gov == "RMS":
                rms_cnt += 1
            if not leaf_ctx.gain_staging_off and not is_leaf_inactive_class(node, meta) and node.get("classification") != "Error":
                net_vals.append(_safe_float(node.get("net_gain_delta_db")))
        spread = round(max(net_vals) - min(net_vals), 1) if len(net_vals) >= 2 else 0.0
        spec = Tier0HeaderSpec(
            daw_mode=self._daw_mode,
            gain_mode=self._gain_mode,
            active_count=len(leaf_nodes),
            unassigned_count=len(unassigned),
            peak_count=peak_cnt,
            rms_count=rms_cnt,
            ignore_balance=leaf_ctx.ignore_balance,
            gain_staging_off=leaf_ctx.gain_staging_off,
            leaf_fader_shift_db=leaf_ctx.leaf_shift_db,
            max_leaf_spread_db=spread,
        )
        self._tier0_spec = spec
        self._append_tier0_header(spec)
        use_trim = self._gain_mode in ("trim_and_fader", "trim_unity") or (
            self._daw_mode == "dawproject" and self._gain_mode not in ("clip_gain_and_fader", "clip_gain_unity")
        )
        for node in leaf_nodes:
            nm = str(node.get("track_name") or "")
            meta = lookup_leaf_meta(nm, self._leaf_meta)
            row = self._append_leaf_row(node, meta, leaf_ctx, target_folder=targets.get(nm, ""), unassigned=False)
            self._tier0_track_rows.append(row)
        for u_meta in unassigned:
            u_node = build_unassigned_leaf_node(u_meta, use_trim=use_trim)
            row = self._append_leaf_row(u_node, u_meta, leaf_ctx, target_folder="", unassigned=True)
            self._tier0_track_rows.append(row)
        for r in self._tier0_track_rows:
            self.table.setRowHidden(r, self._tier0_collapsed)

    def _append_tier0_header(self, spec: Tier0HeaderSpec) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setRowHeight(r, max(24, self.fontMetrics().height() + 10))
        self.table.setSpan(r, 0, 1, 9)
        item = QTableWidgetItem(build_tier0_heading(spec, collapsed=self._tier0_collapsed))
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        item.setData(Qt.ItemDataRole.UserRole, TIER0_TOGGLE_ROLE)
        item.setToolTip("Click or press Space/Enter to collapse or expand TIER 0 audio tracks")
        item.setForeground(QColor("#78b7ff"))
        item.setBackground(QColor(_INFO_BG))
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.table.setItem(r, 0, item)
        self._tier0_header_row = r

    @staticmethod
    def _leaf_fader_cell(
        node: dict[str, Any],
        ctx: LeafRenderContext,
        *,
        inactive: bool,
        unassigned: bool,
    ) -> tuple[str, str, bool, str]:
        fdr_val = 0.0 if ctx.gain_staging_off else _safe_float(node.get("recommended_fader_db"))
        txt = f"{_format_db(fdr_val, signed=True)} (fixed)"
        if unassigned or inactive:
            return txt, COLORS["dim"] if unassigned else COLORS["metadata"], False, ""
        if abs(ctx.leaf_shift_db) >= 0.05:
            base_fdr = fdr_val - ctx.leaf_shift_db
            tip = (
                f"Effective track fader: {_format_db(fdr_val, signed=True)} "
                f"(base {_format_db(base_fdr, signed=True)} + {_format_db(ctx.leaf_shift_db, signed=True)} headroom shift)"
            )
            return txt, COLORS["information"], True, tip
        return txt, COLORS["metadata"], False, ""

    @staticmethod
    def _leaf_net_delta_cell(
        node: dict[str, Any],
        ctx: LeafRenderContext,
        *,
        is_err: bool,
        inactive: bool,
        unassigned: bool,
    ) -> tuple[str, str, bool]:
        if is_err:
            return "Error", COLORS["problems"], True
        net_val = 0.0 if ctx.gain_staging_off else _safe_float(node.get("net_gain_delta_db"))
        base = _format_num(net_val, signed=True)
        if unassigned or inactive:
            return base, COLORS["dim"] if unassigned else COLORS["metadata"], False
        if ctx.ignore_balance:
            return base, "#bbbbbb", False
        if abs(ctx.leaf_shift_db) >= 0.05 and abs(net_val - ctx.leaf_shift_db) <= 0.15:
            return f"{base} \u2713", COLORS["information"], True
        if abs(net_val) <= 0.15:
            return f"{base} \u2713", COLORS["clean"], True
        return f"{base} \u25b2", COLORS["attention"], True

    def _set_leaf_level_cells(
        self,
        row: int,
        node: dict[str, Any],
        meta: LeafTrackMeta | None,
        ctx: LeafRenderContext,
        *,
        inactive: bool,
        unassigned: bool,
        meta_col: str,
    ) -> None:
        in_pk, in_rms = resolve_leaf_in_levels(node, meta)
        in_clip = not inactive and not unassigned and in_pk is not None and in_pk >= -0.05
        in_hot = not inactive and not unassigned and in_pk is not None and in_pk > ctx.target_pk + 0.05
        in_col = COLORS["problems"] if in_clip else (COLORS["attention"] if in_hot else meta_col)
        self.table.setItem(row, 2, _make_table_item(_format_pk_rms_pair(in_pk, in_rms, ctx.rms_off), in_col, bold=(in_clip or in_hot)))

        ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
        ins_hot = not inactive and not unassigned and ins_pk is not None and _safe_float(ins_pk, -999.0) > ctx.target_pk + 0.05
        ins_col = meta_col if (unassigned or inactive) else (
            COLORS["attention"] if ins_hot else (COLORS["clean"] if ins_pk is not None else COLORS["text"])
        )
        self.table.setItem(
            row, 4, _make_table_item(_format_pk_rms_pair(ins_pk, ins_rms, ctx.rms_off), ins_col, bold=(not unassigned and not inactive and ins_pk is not None)),
        )

        out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
        out_hot = not inactive and not unassigned and out_pk is not None and _safe_float(out_pk, -999.0) > ctx.target_pk + 0.05
        out_col = meta_col if (unassigned or is_leaf_inactive_class(node, meta)) else (
            COLORS["attention"] if out_hot else COLORS["text"]
        )
        self.table.setItem(row, 6, _make_table_item(_format_pk_rms_pair(out_pk, out_rms, ctx.rms_off), out_col, bold=out_hot))

    def _append_leaf_row(
        self,
        node: dict[str, Any],
        meta: LeafTrackMeta | None,
        ctx: LeafRenderContext,
        *,
        target_folder: str,
        unassigned: bool,
    ) -> int:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setRowHeight(r, max(26, self.fontMetrics().height() + 12))
        name = str(node.get("track_name") or "")
        if not unassigned:
            self._row_by_node[name] = r
        is_err = str(node.get("classification") or "") == "Error" or bool(node.get("non_finite_error")) or (
            meta is not None and meta.classification == "Error"
        )
        gs_off = meta.gain_staging_off if (unassigned and meta is not None) else ctx.gain_staging_off
        row_ctx = ctx if gs_off == ctx.gain_staging_off else LeafRenderContext(
            daw_mode=ctx.daw_mode, gain_mode=ctx.gain_mode, trim_plugin=ctx.trim_plugin,
            rms_off=ctx.rms_off, target_pk=ctx.target_pk, staging_enabled=ctx.staging_enabled,
            gain_staging_off=gs_off, ignore_balance=ctx.ignore_balance, leaf_shift_db=ctx.leaf_shift_db,
        )
        inactive = is_err or gs_off or is_leaf_inactive_class(node, meta)
        dim_row = unassigned or is_leaf_inactive_class(node, meta)
        name_col = COLORS["problems"] if is_err else (COLORS["dim"] if dim_row else COLORS["heading"])
        meta_col = COLORS["dim"] if dim_row else COLORS["metadata"]

        name_it = _make_table_item(name, name_col, bold=(not dim_row or is_err))
        if unassigned:
            name_it.setData(Qt.ItemDataRole.UserRole, UNASSIGNED_LEAF_ROLE)
        self.table.setItem(r, 0, name_it)

        gov_txt, gov_col, gov_bold = resolve_leaf_governing(node, meta, gain_staging_off=gs_off)
        self.table.setItem(r, 1, _make_table_item(gov_txt, COLORS["dim"] if unassigned else gov_col, bold=(gov_bold and not unassigned)))

        self._set_leaf_level_cells(r, node, meta, row_ctx, inactive=inactive, unassigned=unassigned, meta_col=meta_col)

        _tag, _sv, pre_txt, pre_col, pre_bold, pre_tip = resolve_leaf_pre_gain(
            node, meta, daw_mode=ctx.daw_mode, gain_mode=ctx.gain_mode, trim_plugin=ctx.trim_plugin, gain_staging_off=gs_off,
        )
        pre_it = _make_table_item(pre_txt, COLORS["dim"] if unassigned else pre_col, bold=(pre_bold and not unassigned))
        if pre_tip:
            pre_it.setToolTip(pre_tip)
        self.table.setItem(r, 3, pre_it)

        fdr_txt, fdr_col, fdr_bold, fdr_tip = self._leaf_fader_cell(node, row_ctx, inactive=inactive, unassigned=unassigned)
        fdr_it = _make_table_item(fdr_txt, fdr_col, bold=fdr_bold)
        if fdr_tip:
            fdr_it.setToolTip(fdr_tip)
        self.table.setItem(r, 5, fdr_it)

        net_txt, net_col, net_bold = self._leaf_net_delta_cell(node, row_ctx, is_err=is_err, inactive=inactive, unassigned=unassigned)
        self.table.setItem(r, 7, _make_table_item(net_txt, net_col, bold=net_bold))

        notes = format_leaf_notes(node, meta, target_folder=target_folder, unassigned=unassigned)
        notes_it = _make_table_item(notes, COLORS["problems"] if is_err else meta_col)
        if notes:
            notes_it.setToolTip(notes)
        self.table.setItem(r, 8, notes_it)
        return r

    def _append_tier_row(self, title: str) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setRowHeight(r, max(22, self.fontMetrics().height() + 8))
        self.table.setSpan(r, 0, 1, 9)
        item = QTableWidgetItem(title)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
        item.setForeground(QColor(COLORS["metadata"]))
        item.setBackground(QColor(_TIER_BG))
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.table.setItem(r, 0, item)

    def _format_net_delta_cell(
        self,
        node: dict[str, Any],
        *,
        blocked: bool,
        staged: bool,
        overridden: bool,
        ignore_balance: bool,
        meta_col: str,
    ) -> tuple[str, str, bool]:
        if blocked:
            return "BLOCKED", COLORS["problems"], True
        net_val = _safe_float(node.get("net_gain_delta_db"))
        base = _format_num(net_val, signed=True)
        if node.get("is_terminal") and abs(net_val) >= 0.05:
            return f"{base} T", COLORS["information"], True
        if overridden:
            return f"{base} \u25b2", COLORS["attention"], True
        if staged and not node.get("is_terminal") and abs(net_val) > 0.15:
            if ignore_balance:
                return base, "#bbbbbb", False
            return f"{base} \u25b2", COLORS["attention"], True
        if staged:
            return f"{base} \u2713", COLORS["clean"], True
        return base, meta_col, False

    def _append_bus_row(
        self,
        node: dict[str, Any],
        target_pk: float,
        rms_off: float,
        staging_enabled: bool,
        *,
        ignore_balance: bool = False,
    ) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setRowHeight(r, max(28, self.fontMetrics().height() + 14))
        name = str(node.get("track_name", ""))
        self._row_by_node[name] = r
        ttype = str(node.get("track_type", ""))
        cls = str(node.get("classification", "Silent"))
        staged, overridden, blocked = bool(node.get("staged")), bool(node.get("is_overridden")), bool(node.get("slot_a_blocked_error"))
        is_master = ttype == "Master"
        dim_row = cls == "Silent" and not staged and not blocked
        name_col = COLORS["dim"] if dim_row else (COLORS["heading"] if (staged or is_master or blocked) else COLORS["text"])
        meta_col = COLORS["dim"] if dim_row else COLORS["metadata"]
        gov = node.get("governing")
        if cls == "Error":
            gov_txt, gov_col, gov_bold = "Error", COLORS["problems"], True
        elif staged and gov in ("Peak", "RMS"):
            gov_txt, gov_col, gov_bold = str(gov), (FILE_COLOR_PEAK_CAPPED.name() if gov == "Peak" else FILE_COLOR_RMS_TARGET.name()), True
        else:
            gov_txt, gov_col, gov_bold = "\u2014", COLORS["dim"], False

        in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
        in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
        ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
        out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
        in_val = _safe_float(in_pk, -999.0)
        in_clip, in_hot = (in_pk is not None and in_val >= -0.05), (in_pk is not None and in_val > target_pk + 0.05)
        in_col = COLORS["problems"] if in_clip else (COLORS["attention"] if in_hot else meta_col)
        ins_hot = ins_pk is not None and _safe_float(ins_pk, -999.0) > target_pk + 0.05
        out_hot = out_pk is not None and _safe_float(out_pk, -999.0) > target_pk + 0.05

        self.table.setItem(r, 0, _make_table_item(name, name_col, bold=(staged or is_master or blocked), blocked=blocked, is_master=is_master))
        self.table.setItem(r, 1, _make_table_item(gov_txt, gov_col, bold=gov_bold, blocked=blocked, is_master=is_master))
        self.table.setItem(r, 2, _make_table_item(_format_pk_rms_pair(in_pk, in_rms, rms_off), in_col, bold=(in_clip or in_hot), blocked=blocked, is_master=is_master))

        trim_txt, trim_col, trim_bold = _format_slot_a_cell(node, staging_enabled, daw_mode=self._daw_mode)
        self.table.setItem(r, 3, _make_table_item(trim_txt, trim_col, bold=trim_bold, blocked=blocked, is_master=is_master))

        ins_col = COLORS["attention"] if ins_hot else (COLORS["clean"] if (staged and ins_pk is not None) else name_col)
        self.table.setItem(r, 4, _make_table_item(_format_pk_rms_pair(ins_pk, ins_rms, rms_off), ins_col, bold=(staged or ins_hot), blocked=blocked, is_master=is_master))

        if staged and staging_enabled and not blocked:
            self._set_fader_editor_cell(r, name, _safe_float(node.get("recommended_fader_db")), _safe_float(node.get("auto_fader_db")), overridden)
        else:
            self.table.setItem(r, 5, _make_table_item(_format_non_staged_fader(node, staging_enabled), meta_col, blocked=blocked, is_master=is_master))

        out_col = COLORS["attention"] if out_hot else (COLORS["clean"] if (is_master and out_pk is not None) else name_col)
        self.table.setItem(r, 6, _make_table_item(_format_pk_rms_pair(out_pk, out_rms, rms_off), out_col, bold=(out_hot or is_master), blocked=blocked, is_master=is_master))

        net_txt, net_col, net_bold = self._format_net_delta_cell(
            node, blocked=blocked, staged=staged, overridden=overridden, ignore_balance=ignore_balance, meta_col=meta_col,
        )
        self.table.setItem(r, 7, _make_table_item(net_txt, net_col, bold=net_bold, blocked=blocked, is_master=is_master))
        self.table.setItem(
            r, 8, _make_table_item(_node_notes(node, staging_enabled=staging_enabled, daw_mode=self._daw_mode), COLORS["problems"] if blocked else meta_col, blocked=blocked, is_master=is_master),
        )

    def _set_fader_editor_cell(
        self, row: int, bus_name: str, value_db: float, auto_db: float, overridden: bool,
    ) -> None:
        cell = QWidget()
        if overridden:
            cell.setObjectName("overrideCell")
            cell.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            cell.setStyleSheet(f"QWidget#overrideCell {{ background-color: {_OVERRIDE_TINT}; }}")
        lay = QHBoxLayout(cell)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(4)
        spin = BusFaderSpinBox(cell)
        spin.setRange(-144.0, self._fader_ceiling_db)
        spin.setAccessibleName(f"{bus_name} target fader (dB)")
        spin.setValue(value_db)
        spin.valueChanged.connect(lambda val, bn=bus_name: self._emit_override(bn, val))
        editor_h = max(22, spin.sizeHint().height())
        spin.setMinimumHeight(editor_h)
        lay.addWidget(spin)
        self._spin_by_bus[bus_name] = spin
        if overridden:
            rst = ConfigResetButton()
            rst.setIcon(icon("reset"))
            rst.setIconSize(QSize(14, 14))
            rst.setFixedSize(max(24, editor_h + 2), editor_h)
            rst.setAccessibleName(f"Reset {bus_name} fader override")
            rst.setToolTip(f"Reset {bus_name} to auto-calculated {_format_db(auto_db, signed=True)}")
            rst.setStyleSheet(
                f"QPushButton {{ background-color: #3a3a3a; border: 1px solid {COLORS['border']}; border-radius: 2px; }}"
                f"QPushButton:hover {{ background-color: #4a4a4a; }}"
                f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
            )
            rst.clicked.connect(lambda _c=False, bn=bus_name: self.bus_override_reset.emit(bn))
            self._row_reset_btns.append(rst)
            lay.addWidget(rst)
        else:
            spacer = QWidget()
            spacer.setFixedSize(max(24, editor_h + 2), editor_h)
            lay.addWidget(spacer)
        lay.addStretch(1)
        self.table.setRowHeight(row, max(self.table.rowHeight(row), editor_h + 6))
        self.table.setCellWidget(row, 5, cell)

    def _emit_override(self, bus_name: str, val: float) -> None:
        if not self._populating:
            self.bus_override_changed.emit(bus_name, round(val, 1))

    def _update_path_bar(self, node_name: str | None) -> None:
        if self._last_graph is None or not node_name:
            self.path_bar.hide()
            return
        if self._daw_mode == "reaper" and self._gain_mode in ("clip_gain_and_fader", "clip_gain_unity", ""):
            leaf_pre_lbl = "IG"
        elif self._daw_mode in ("logic", "ardour") and self._gain_mode in ("clip_gain_and_fader", "clip_gain_unity", ""):
            leaf_pre_lbl = "RG"
        elif self._daw_mode == "cubase" and self._gain_mode not in (
            "clip_gain_and_fader",
            "clip_gain_unity",
            "",
        ):
            leaf_pre_lbl = "Pre-Gain"
        elif self._daw_mode in ("dawproject", "reaper", "logic", "studiopro", "ardour") and self._gain_mode not in (
            "clip_gain_and_fader",
            "clip_gain_unity",
        ):
            leaf_pre_lbl = "Trim"
        else:
            leaf_pre_lbl = "CG"
        trace = trace_signal_flow_path(
            self._last_graph,
            node_name,
            leaf_pre_label=leaf_pre_lbl,
        )
        if not trace.equation_text:
            self.path_bar.hide()
            return
        if trace.total_delta_db is not None:
            sig_s = _format_db(trace.total_delta_db, signed=True)
            nodes = self._last_graph.get("nodes") or {}
            path_drifted = any(
                isinstance(nodes.get(n), dict)
                and (
                    nodes[n].get("is_overridden")
                    or nodes[n].get("slot_a_blocked_error")
                    or nodes[n].get("non_finite_error")
                    or _safe_float(nodes[n].get("trim_clamped_excess_db")) > 0.15
                )
                for n in trace.path_nodes
            )
            mark = "\u26a0" if path_drifted else "\u2713"
            self.path_bar.setText(f"Traced path ({node_name}): {trace.equation_text}   \u03a3 = {sig_s} {mark}")
        else:
            self.path_bar.setText(f"Traced path ({node_name}): {trace.equation_text}")
        self.path_bar.show()
