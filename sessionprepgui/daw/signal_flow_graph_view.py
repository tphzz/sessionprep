"""Auto-routed semantic-tier Signal Flow DAG QGraphicsView for Phase 3."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFocusEvent,
    QFont,
    QFontMetrics,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.audio_utils import dbfs_offset
from sessionpreplib.signal_flow import (
    GraphLayoutEdge,
    GraphLayoutNode,
    PathTraceResult,
    SignalFlowGraphLayout,
    compute_signal_flow_graph_layout,
    trace_signal_flow_path,
)

from ..theme import COLORS, FILE_COLOR_RMS_TARGET, FILE_COLOR_PEAK_CAPPED
from .signal_flow_leaf import (
    LeafRenderContext,
    LeafTrackMeta,
    build_graph_audio_tracks_subtitle,
    cut_badge_style,
    format_db,
    is_graph_gain_staging_off,
    is_graph_unity_mode,
    is_leaf_inactive_class,
    is_output_blocked_validation,
    lookup_leaf_meta,
    resolve_graph_headroom_context,
    resolve_leaf_governing,
    resolve_leaf_in_levels,
    resolve_leaf_pre_gain,
    resolve_node_cut_badge,
    resolve_post_headroom_context,
    resolve_tier0_shift_summary,
)
from .signal_flow_node_popover import (
    GraphNodeExplanation,
    GraphNodeHoverPopover,
    build_graph_node_explanation,
)

_HOVER_POPOVER_DELAY_MS = 400
_HOVER_DISMISS_GRACE_MS = 240
_POPOVER_LEAVE_GRACE_MS = 140
_ZOOM_MIN = 0.45
_ZOOM_MAX = 1.85
_ZOOM_STEP = 1.15
_OVERRIDE_BG = "#4a3b1f"
_OVERRIDE_BORDER = "#ffaa00"
_BLOCKED_BORDER = "#ff4444"
_ACTIVE_NODE_BORDER = "#ffe047"
_ACTIVE_NODE_BG = "#2d2a1a"

_ROLE_BG: dict[str, str] = {
    "leaf": "#23262b",
    "folder": "#23262b",
    "bus": "#242a32",
    "terminal": "#1f2c38",
    "exempt": "#23262b",
    "master": "#222a30",
    "blocked": "#2e1a1a",
}
_ROLE_BORDER: dict[str, str] = {
    "leaf": "#3a414c",
    "folder": "#3a414c",
    "bus": "#3e4c5e",
    "terminal": "#2a6db5",
    "exempt": "#3a414c",
    "master": "#3e5260",
    "blocked": _BLOCKED_BORDER,
}
_ZOOM_BTN_QSS = (
    f"QPushButton {{ background-color: {COLORS['bg_alt']}; color: {COLORS['text']}; "
    f"border: 1px solid {COLORS['border']}; border-radius: 2px; padding: 1px 6px; min-height: 22px; }}"
    f"QPushButton:hover {{ background-color: #3a3a3a; }}"
    f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _fmt_num(val: Any, offset: float = 0.0, *, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "\u2014"
    try:
        num = float(val) + float(offset)
    except (TypeError, ValueError):
        return "\u2014"
    if not math.isfinite(num):
        return "\u2014"
    if abs(num) < 0.05:
        return "0.0"
    return f"{num:+.1f}" if signed else f"{num:.1f}"


def _fmt_pair(pk: Any, rms: Any, rms_off: float) -> str:
    if pk is None and rms is None:
        return "\u2014"
    return f"{_fmt_num(pk)} / {_fmt_num(rms, rms_off)}"


def _role_badge(
    role: str,
    node: dict[str, Any],
    *,
    daw_mode: str = "protools",
    leaf_meta: LeafTrackMeta | None = None,
    gain_staging_off: bool = False,
) -> tuple[str, str]:
    if role == "blocked":
        if daw_mode == "cubase":
            return "PRE-GAIN BLOCKED", COLORS["problems"]
        if daw_mode == "ardour":
            return "INPUT TRIM BLOCKED", COLORS["problems"]
        return ("SLOT 1 BLOCKED" if daw_mode in ("dawproject", "reaper", "logic", "studiopro") else "SLOT A BLOCKED"), COLORS["problems"]
    if role == "leaf":
        gov_txt, gov_col, _bold = resolve_leaf_governing(node, leaf_meta, gain_staging_off=gain_staging_off)
        if gov_txt == "Error":
            return "ERR", COLORS["problems"]
        is_outlier = (
            bool(node.get("is_rebalance_outlier"))
            or (leaf_meta is not None and leaf_meta.rebalance_outlier)
        ) and not gain_staging_off
        if is_outlier:
            lbl = f"{gov_txt} \u00b7 Out" if gov_txt in ("Peak", "RMS") else "Outlier"
            return lbl, COLORS["attention"]
        if gov_txt in ("Peak", "RMS"):
            return gov_txt, gov_col
        return "", COLORS["metadata"]
    if node.get("is_overridden"):
        diff = _safe_float(node.get("recommended_fader_db")) - _safe_float(node.get("auto_fader_db"))
        return f"{_fmt_num(diff, signed=True)} \u26a0", _OVERRIDE_BORDER
    if role == "terminal":
        return "TERMINAL", COLORS["information"]
    if role == "exempt":
        return "POST-TERM", COLORS["metadata"]
    if role == "master":
        return ("STEREO OUT" if daw_mode in ("cubase", "logic") else ("MAIN" if daw_mode == "studiopro" else "MASTER")), COLORS["metadata"]
    if node.get("classification") == "Error":
        return "ERR", COLORS["problems"]
    gov = node.get("governing")
    if node.get("staged") and node.get("is_rebalance_outlier"):
        lbl = f"{gov} \u00b7 Out" if gov in ("Peak", "RMS") else "Outlier"
        return lbl, COLORS["attention"]
    if node.get("staged") and gov == "Peak":
        return "Peak", FILE_COLOR_PEAK_CAPPED.name()
    if node.get("staged") and gov == "RMS":
        return "RMS", FILE_COLOR_RMS_TARGET.name()
    return "", COLORS["metadata"]


def _leaf_metric_lines(
    node: dict[str, Any],
    ctx: LeafRenderContext,
    leaf_meta: LeafTrackMeta | None = None,
) -> list[tuple[str, str, str]]:
    """Build 4 unified metric lines (In, Pre/Fdr, Ins, Net) for an AUDIO TRACKS leaf card."""
    gs_off = ctx.gain_staging_off
    is_err = str(node.get("classification") or "") == "Error" or bool(node.get("non_finite_error"))
    inactive = is_err or gs_off or is_leaf_inactive_class(node, leaf_meta)
    in_pk, in_rms = resolve_leaf_in_levels(node, leaf_meta)
    in_clip = not inactive and in_pk is not None and in_pk >= -0.05
    in_hot = not inactive and in_pk is not None and in_pk > ctx.target_pk + 0.05
    in_col = COLORS["problems"] if in_clip else (COLORS["attention"] if in_hot else COLORS["metadata"])

    short_tag, short_val, _tbl_txt, _pre_col, _pre_bold, _tip = resolve_leaf_pre_gain(
        node,
        leaf_meta,
        daw_mode=ctx.daw_mode,
        gain_mode=ctx.gain_mode,
        trim_plugin=ctx.trim_plugin,
        gain_staging_off=gs_off,
    )
    fdr_val = 0.0 if gs_off else _safe_float(node.get("recommended_fader_db", 0.0))
    fdr_txt = _fmt_num(fdr_val, signed=True)
    pre_lbl = short_tag or "Gain"
    pre_line = f"{short_val} \u00b7 Fdr {fdr_txt}"
    expected_shift = (
        ctx.shift_summary.total_uniform_shift_db
        if ctx.shift_summary.is_shifted
        else ctx.leaf_shift_db
    )
    is_outlier = leaf_meta is not None and leaf_meta.rebalance_outlier
    pre_col = COLORS["information"] if (not inactive and (abs(expected_shift) >= 0.05 or is_outlier)) else (
        COLORS["metadata"] if inactive else COLORS["text"]
    )

    ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
    ins_hot = not inactive and ins_pk is not None and _safe_float(ins_pk, -999.0) > ctx.target_pk + 0.05
    ins_col = COLORS["metadata"] if inactive else (
        COLORS["attention"] if ins_hot else (COLORS["clean"] if ins_pk is not None else COLORS["text"])
    )

    net_val = 0.0 if gs_off else _safe_float(node.get("net_gain_delta_db", 0.0))
    base_net = f"{_fmt_num(net_val, signed=True)} dB"
    if is_err:
        net_txt, net_col = "Error", COLORS["problems"]
    elif inactive:
        net_txt, net_col = base_net, COLORS["metadata"]
    elif ctx.ignore_balance:
        net_txt, net_col = base_net, "#bbbbbb"
    elif abs(expected_shift) >= 0.05 and abs(net_val - expected_shift) <= 0.15:
        net_txt, net_col = f"{base_net} \u2713", COLORS["information"]
    elif abs(expected_shift) < 0.05 and abs(net_val) <= 0.15:
        net_txt, net_col = f"{base_net} \u2713", COLORS["clean"]
    else:
        net_txt, net_col = f"{base_net} \u25b2", COLORS["attention"]

    return [
        ("In", _fmt_pair(in_pk, in_rms, ctx.rms_off), in_col),
        (pre_lbl, pre_line, pre_col),
        ("Ins", _fmt_pair(ins_pk, ins_rms, ctx.rms_off), ins_col),
        ("Net", net_txt, net_col),
    ]


def _master_card_lines(
    node: dict[str, Any],
    rms_off: float,
    target_pk: float,
    graph_dict: Mapping[str, Any] | None = None,
) -> list[tuple[str, str, str]]:
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    hot = out_pk is not None and _safe_float(out_pk, -999.0) > target_pk + 0.05
    val = (graph_dict or {}).get("balance_validation") if isinstance(graph_dict, Mapping) else None
    if isinstance(val, Mapping) and str(val.get("solver_mode") or "") == "v13":
        if val.get("dry_output_verified"):
            dry_txt, dry_col = "Dry Output Verified", COLORS["clean"]
        elif val.get("true_peak_unverified"):
            dry_txt, dry_col = "True Peak Unverified", COLORS["attention"]
        elif val.get("dry_output_verified") is False:
            dry_txt, dry_col = "Dry Output Exceeded", COLORS["problems"]
        elif is_output_blocked_validation(val):
            dry_txt, dry_col = "Output Muted / Parked", COLORS["attention"]
        else:
            dry_txt, dry_col = "No dry signal", COLORS["metadata"]
        return [
            ("In", _fmt_pair(in_pk, in_rms, rms_off), COLORS["metadata"]),
            ("Post", _fmt_pair(out_pk, out_rms, rms_off), COLORS["attention"] if hot else COLORS["clean"]),
            ("Dry", dry_txt, dry_col),
        ]
    if is_output_blocked_validation(val):
        return [
            ("In", _fmt_pair(in_pk, in_rms, rms_off), COLORS["metadata"]),
            ("Post", _fmt_pair(out_pk, out_rms, rms_off), COLORS["attention"] if hot else COLORS["clean"]),
            ("Mode", "Output Muted / Parked", COLORS["attention"]),
        ]
    return [
        ("In", _fmt_pair(in_pk, in_rms, rms_off), COLORS["metadata"]),
        ("Post", _fmt_pair(out_pk, out_rms, rms_off), COLORS["attention"] if hot else COLORS["clean"]),
        ("Mode", "Annotated only", COLORS["metadata"]),
    ]


def _card_metric_lines(
    role: str,
    node: dict[str, Any],
    rms_off: float,
    target_pk: float,
    staging_enabled: bool,
    *,
    daw_mode: str = "protools",
    leaf_ctx: LeafRenderContext | None = None,
    leaf_meta: LeafTrackMeta | None = None,
    graph_dict: Mapping[str, Any] | None = None,
) -> list[tuple[str, str, str]]:
    """Return ``(label, value, color_hex)`` lines for one DAG node card."""
    is_slot1 = daw_mode in ("dawproject", "reaper", "logic", "studiopro")
    if role == "blocked":
        in_txt = _fmt_pair(node.get("pre_insert_peak_db"), node.get("pre_insert_rms_db"), rms_off)
        return [
            ("In", in_txt, COLORS["text"]),
            ("S1" if is_slot1 else "Slot A", "Occupied / Blocked", COLORS["problems"]),
            ("Action", "Move plugin to Slot 2" if is_slot1 else "Move plugin to Slot B", COLORS["attention"]),
        ]
    if role == "leaf":
        ctx = leaf_ctx if leaf_ctx is not None else LeafRenderContext(
            daw_mode=daw_mode, rms_off=rms_off, target_pk=target_pk, staging_enabled=staging_enabled,
        )
        return _leaf_metric_lines(node, ctx, leaf_meta)
    if role == "master":
        return _master_card_lines(node, rms_off, target_pk, graph_dict)
    in_pk = node.get("pre_insert_peak_db") if node.get("pre_insert_peak_db") is not None else node.get("pre_fader_peak_db")
    in_rms = node.get("pre_insert_rms_db") if node.get("pre_insert_rms_db") is not None else node.get("pre_fader_rms_db")
    out_pk, out_rms = node.get("post_fader_peak_db"), node.get("post_fader_rms_db")
    net_val = _safe_float(node.get("net_gain_delta_db"))
    if role in ("folder", "exempt"):
        return [
            ("In", _fmt_pair(in_pk, in_rms, rms_off), COLORS["text"]),
            ("Out", f"{_fmt_pair(out_pk, out_rms, rms_off)} ({_fmt_num(net_val, signed=True)})", COLORS["metadata"]),
        ]
    ins_pk, ins_rms = node.get("pre_fader_peak_db"), node.get("pre_fader_rms_db")
    ins_hot = ins_pk is not None and _safe_float(ins_pk, -999.0) > target_pk + 0.05
    strat = str(node.get("staging_strategy", "none"))
    if staging_enabled and node.get("staged") and strat in ("trim_and_fader", "trim_only"):
        trim_tag = " (repl)" if node.get("slot_a_trim_replace") else (" (auto)" if node.get("slot_a_trim_auto_insert") else "")
        trim_txt = f"{_fmt_num(node.get('recommended_trim_db', 0.0), signed=True)} dB{trim_tag}"
        trim_col = FILE_COLOR_PEAK_CAPPED.name()
    else:
        trim_txt, trim_col = "\u2014", COLORS["metadata"]
    fdr_txt = f"{_fmt_num(node.get('recommended_fader_db', 0.0), signed=True)} dB" + (" *" if node.get("is_overridden") else "")
    fdr_col = _OVERRIDE_BORDER if node.get("is_overridden") else COLORS["text"]
    in_p, out_p = node.get("in_cut_potential_db"), node.get("cut_potential_db")
    exp_net = (_safe_float(out_p) - _safe_float(in_p)) if (in_p is not None and out_p is not None) else 0.0
    net_col = (
        FILE_COLOR_PEAK_CAPPED.name() if role == "terminal"
        else (_OVERRIDE_BORDER if (node.get("is_overridden") or abs(net_val - exp_net) > 0.15) else COLORS["clean"])
    )
    in_col = COLORS["problems"] if (in_pk is not None and _safe_float(in_pk, -999.0) >= -0.05) else (
        COLORS["attention"] if (in_pk is not None and _safe_float(in_pk, -999.0) > target_pk + 0.05) else COLORS["metadata"]
    )
    trim_row_lbl = "Pre" if daw_mode == "cubase" else ("Trim" if daw_mode == "ardour" else ("S1" if is_slot1 else "Slot A"))
    return [
        ("In", _fmt_pair(in_pk, in_rms, rms_off), in_col),
        (trim_row_lbl, trim_txt, trim_col),
        ("Ins", _fmt_pair(ins_pk, ins_rms, rms_off), COLORS["attention"] if ins_hot else COLORS["clean"]),
        ("Fdr", fdr_txt, fdr_col),
        ("Out", f"{_fmt_num(out_pk)}/{_fmt_num(out_rms, rms_off)} \u0394{_fmt_num(net_val, signed=True)}", net_col),
    ]


class _NodeCardItem(QGraphicsRectItem):
    """Interactive semantic-tier node card rendered inside SignalFlowGraphView."""

    def __init__(
        self,
        layout_node: GraphLayoutNode,
        node_dict: dict[str, Any],
        *,
        render_ctx: LeafRenderContext,
        leaf_meta: LeafTrackMeta | None,
        graph_dict: Mapping[str, Any] | None = None,
        y_offset: float = 0.0,
        on_click: Any,
        on_double_click: Any,
        on_hover: Any,
    ) -> None:
        super().__init__(0.0, 0.0, layout_node.width, layout_node.height)
        self.setPos(layout_node.x, layout_node.y + y_offset)
        self.layout_node = layout_node
        self.node_dict = node_dict
        self.node_name = layout_node.name
        self._render_ctx = render_ctx
        self._leaf_meta = leaf_meta
        self._daw_mode = render_ctx.daw_mode
        self._lines = _card_metric_lines(
            layout_node.role,
            node_dict,
            render_ctx.rms_off,
            render_ctx.target_pk,
            render_ctx.staging_enabled,
            daw_mode=render_ctx.daw_mode,
            leaf_ctx=render_ctx,
            leaf_meta=leaf_meta,
            graph_dict=graph_dict,
        )
        self._badge_txt, self._badge_col = _role_badge(
            layout_node.role,
            node_dict,
            daw_mode=render_ctx.daw_mode,
            leaf_meta=leaf_meta,
            gain_staging_off=render_ctx.gain_staging_off,
        )
        self._cut_badge = cut_badge_style(resolve_node_cut_badge(node_dict))
        self._cut_highlight_color: str | None = None
        self._explanation = build_graph_node_explanation(
            layout_node.name,
            layout_node.role,
            node_dict,
            graph_dict,
            render_ctx=render_ctx,
            leaf_meta=leaf_meta,
        )
        self._on_click = on_click
        self._on_double_click = on_double_click
        self._on_hover = on_hover
        self._is_selected = False
        self._is_active_node = False
        self._is_highlighted = False
        self._is_dimmed = False
        self._is_focused = False
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def explanation(self) -> GraphNodeExplanation:
        return self._explanation

    def explanation_plain_text(self) -> str:
        """Return structured plain-text explanation used by GraphNodeHoverPopover and tests."""
        return self._explanation.plain_text

    def update_leaf_meta(
        self,
        leaf_meta: LeafTrackMeta | None,
        graph_dict: Mapping[str, Any] | None,
    ) -> None:
        """Refresh leaf tooltip metadata in place without rebuilding scene geometry."""
        self._leaf_meta = leaf_meta
        self._explanation = build_graph_node_explanation(
            self.layout_node.name,
            self.layout_node.role,
            self.node_dict,
            graph_dict,
            render_ctx=self._render_ctx,
            leaf_meta=leaf_meta,
        )

    def boundingRect(self) -> QRectF:
        return self.rect().adjusted(-4.0, -4.0, 4.0, 4.0)

    def set_visual_state(
        self,
        *,
        selected: bool,
        highlighted: bool,
        dimmed: bool,
        focused: bool,
        active_node: bool = False,
        cut_highlight_color: str | None = None,
    ) -> None:
        self._is_selected = selected
        self._is_active_node = active_node or selected
        self._is_highlighted = highlighted
        self._is_dimmed = dimmed
        self._is_focused = focused
        self._cut_highlight_color = cut_highlight_color
        self.setOpacity(0.42 if dimmed else 1.0)
        self.update()

    def hoverEnterEvent(self, event: Any) -> None:
        self._on_hover(self.node_name)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: Any) -> None:
        self._on_hover(None)
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_click(self.node_name)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_double_click(self.node_name)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _paint_header_badges(self, painter: QPainter, rect: QRectF) -> float:
        right_used = 0.0
        if self._badge_txt:
            b_font = QFont(painter.font())
            b_font.setPointSizeF(7.0)
            b_font.setBold(True)
            painter.setFont(b_font)
            badge_w = float(QFontMetrics(b_font).horizontalAdvance(self._badge_txt)) + 4.0
            painter.setPen(QColor(self._badge_col))
            painter.drawText(
                QRectF(rect.width() - badge_w - 6.0, 4.0, badge_w, 15.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._badge_txt,
            )
            right_used += badge_w + 4.0

        cut_txt, cut_fg, cut_bg, cut_bdr = self._cut_badge
        if cut_bg:
            c_font = QFont(painter.font())
            c_font.setPointSizeF(6.5)
            c_font.setBold(True)
            painter.setFont(c_font)
            cw = float(QFontMetrics(c_font).horizontalAdvance(cut_txt)) + 8.0
            cx = rect.width() - right_used - cw - 6.0
            if cx > 44.0:
                pill = QRectF(cx, 5.0, cw, 13.0)
                painter.setBrush(QBrush(QColor(cut_bg)))
                painter.setPen(QPen(QColor(cut_bdr), 0.9))
                painter.drawRoundedRect(pill, 2.5, 2.5)
                painter.setPen(QColor(cut_fg))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, cut_txt)
                right_used += cw + 5.0
        return right_used

    def paint(self, painter: QPainter, _option: Any, _widget: Any = None) -> None:
        painter.save()
        rect = self.rect()
        role = self.layout_node.role
        overridden = bool(self.node_dict.get("is_overridden")) and role != "blocked"
        base_bg = _OVERRIDE_BG if overridden else _ROLE_BG.get(role, "#23262b")
        is_active = self._is_active_node or self._is_selected
        bg = QColor(_ACTIVE_NODE_BG if (is_active and not overridden and role != "blocked") else base_bg)
        if is_active:
            border_col, border_w = QColor(_ACTIVE_NODE_BORDER), 2.5
        elif self._is_focused:
            border_col, border_w = QColor(_ACTIVE_NODE_BORDER), 2.0
        elif self._cut_highlight_color:
            border_col, border_w = QColor(self._cut_highlight_color), 2.0
        elif self._is_highlighted:
            border_col, border_w = QColor(COLORS["information"]), 1.5
        elif role == "blocked":
            border_col, border_w = QColor(_BLOCKED_BORDER), 2.0
        elif overridden:
            border_col, border_w = QColor(_OVERRIDE_BORDER), 1.5
        else:
            border_col, border_w = QColor(_ROLE_BORDER.get(role, "#3a414c")), 1.0

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QBrush(bg))
        painter.setPen(QPen(border_col, border_w))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 4.0, 4.0)

        right_used = self._paint_header_badges(painter, rect)
        hdr_font = QFont(painter.font())
        hdr_font.setPointSizeF(8.5)
        hdr_font.setBold(True)
        painter.setFont(hdr_font)
        painter.setPen(QColor(COLORS["heading"]))
        title_w = max(24.0, rect.width() - 14.0 - (right_used + 2.0 if right_used > 0 else 0.0))
        elided = painter.fontMetrics().elidedText(self.node_name, Qt.TextElideMode.ElideRight, int(title_w))
        painter.drawText(QRectF(7.0, 4.0, title_w, 15.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)

        painter.setPen(QPen(QColor("#333840"), 1.0))
        painter.drawLine(QPointF(6.0, 21.0), QPointF(rect.width() - 6.0, 21.0))

        body_font = QFont(painter.font())
        body_font.setPointSizeF(7.5)
        body_font.setBold(False)
        painter.setFont(body_font)
        y = 24.0
        step_y = 15.5 if len(self._lines) >= 4 else 16.5
        for lbl, val, col_hex in self._lines:
            painter.setPen(QColor(COLORS["metadata"]))
            painter.drawText(QRectF(7.0, y, 42.0, 14.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, lbl)
            painter.setPen(QColor(col_hex))
            val_elided = painter.fontMetrics().elidedText(val, Qt.TextElideMode.ElideRight, int(rect.width() - 54.0))
            painter.drawText(QRectF(48.0, y, rect.width() - 54.0, 14.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, val_elided)
            y += step_y
        painter.restore()


class _DagGraphicsView(QGraphicsView):
    """Pannable, zoomable, keyboard-accessible DAG viewport."""

    zoom_changed = Signal(int)
    node_focus_changed = Signal(str)
    node_activated = Signal(str)
    selection_cleared = Signal()
    focus_state_changed = Signal()
    interaction_started = Signal()

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self._zoom = 1.0
        self._order: list[str] = []
        self._nodes: dict[str, GraphLayoutNode] = {}
        self._focused_node: str | None = None
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(
            f"QGraphicsView {{ background-color: {COLORS['bg']}; border: 1px solid {COLORS['accent']}; border-radius: 2px; }}"
            f"QGraphicsView:focus {{ border: 2px solid {COLORS['information']}; }}"
        )

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride and isinstance(ev, QKeyEvent):
            if ev.key() in (Qt.Key.Key_Space, Qt.Key.Key_Escape):
                ev.accept()
                return True
        return super().event(ev)

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        self.focus_state_changed.emit()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        self.focus_state_changed.emit()

    def set_navigation_graph(self, order: list[str], nodes: dict[str, GraphLayoutNode]) -> None:
        self._order = [n for n in order if n in nodes]
        self._nodes = nodes
        if self._focused_node not in nodes:
            self._focused_node = self._order[0] if self._order else None

    @property
    def focused_node(self) -> str | None:
        return self._focused_node

    def set_focused_node(self, name: str | None, *, emit: bool = True) -> None:
        if name is None or name in self._nodes:
            self._focused_node = name
            if emit and name is not None:
                self.node_focus_changed.emit(name)

    def set_zoom(self, scale: float) -> None:
        clamped = max(_ZOOM_MIN, min(_ZOOM_MAX, float(scale)))
        self._zoom = clamped
        self.resetTransform()
        self.scale(clamped, clamped)
        self.zoom_changed.emit(int(round(clamped * 100)))

    def zoom_percent(self) -> int:
        return int(round(self._zoom * 100))

    def fit_contents(self) -> None:
        bounds = self.scene().itemsBoundingRect()
        if bounds.isEmpty():
            self.set_zoom(1.0)
            return
        self.fitInView(bounds.adjusted(-16, -16, 16, 16), Qt.AspectRatioMode.KeepAspectRatio)
        eff = max(_ZOOM_MIN, min(_ZOOM_MAX, self.transform().m11()))
        self._zoom = eff
        self.resetTransform()
        self.scale(eff, eff)
        self.zoom_changed.emit(int(round(eff * 100)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.interaction_started.emit()
        super().mousePressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.interaction_started.emit()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            self.set_zoom(self._zoom * (_ZOOM_STEP if delta > 0 else 1.0 / _ZOOM_STEP))
            event.accept()
            return
        super().wheelEvent(event)

    def _move_focus_direction(self, key: int) -> None:
        if not self._order:
            return
        if self._focused_node is None or self._focused_node not in self._nodes:
            self.set_focused_node(self._order[0])
            return
        cur = self._nodes[self._focused_node]
        cx, cy = cur.x + cur.width * 0.5, cur.y + cur.height * 0.5
        best_name, best_score = None, float("inf")
        for nm, cand in self._nodes.items():
            if nm == cur.name:
                continue
            dx = (cand.x + cand.width * 0.5) - cx
            dy = (cand.y + cand.height * 0.5) - cy
            if key == Qt.Key.Key_Right and dx <= 10.0:
                continue
            if key == Qt.Key.Key_Left and dx >= -10.0:
                continue
            if key == Qt.Key.Key_Down and (cand.column != cur.column or dy <= 4.0):
                continue
            if key == Qt.Key.Key_Up and (cand.column != cur.column or dy >= -4.0):
                continue
            score = abs(dx) + abs(dy) * (2.5 if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) else 0.5)
            if score < best_score:
                best_score, best_name = score, nm
        if best_name is not None:
            self.set_focused_node(best_name)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        if (mods & Qt.KeyboardModifier.ControlModifier) and key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.set_zoom(self._zoom * _ZOOM_STEP)
            event.accept()
            return
        if (mods & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_Minus:
            self.set_zoom(self._zoom / _ZOOM_STEP)
            event.accept()
            return
        if key == Qt.Key.Key_0 and (mods & Qt.KeyboardModifier.ControlModifier or mods == Qt.KeyboardModifier.NoModifier):
            self.set_zoom(1.0)
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            self._move_focus_direction(key)
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and self._focused_node:
            self.node_activated.emit(self._focused_node)
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.selection_cleared.emit()
            event.accept()
            return
        super().keyPressEvent(event)


def _build_edge_path(
    src: GraphLayoutNode,
    dst: GraphLayoutNode,
    edge: GraphLayoutEdge,
    *,
    y_offset: float = 0.0,
) -> tuple[QPainterPath, QPolygonF]:
    path = QPainterPath()
    if edge.is_intra_column:
        p1 = QPointF(src.x + src.width * 0.5, src.y + y_offset + src.height)
        p2 = QPointF(dst.x + dst.width * 0.5, dst.y + y_offset)
        path.moveTo(p1)
        path.lineTo(p2)
        arrow = QPolygonF([p2, QPointF(p2.x() - 4.0, p2.y() - 7.0), QPointF(p2.x() + 4.0, p2.y() - 7.0)])
        return path, arrow
    p1 = QPointF(src.x + src.width, src.y + y_offset + src.height * 0.5)
    p2 = QPointF(dst.x, dst.y + y_offset + dst.height * 0.5)
    dx = max(20.0, abs(p2.x() - p1.x()) * 0.45)
    path.moveTo(p1)
    path.cubicTo(QPointF(p1.x() + dx, p1.y()), QPointF(p2.x() - dx, p2.y()), p2)
    arrow = QPolygonF([p2, QPointF(p2.x() - 7.0, p2.y() - 4.0), QPointF(p2.x() - 7.0, p2.y() + 4.0)])
    return path, arrow


_GRAPH_COLUMN_REPLACEMENTS: dict[str, tuple[tuple[str, str], ...]] = {
    "dawproject": (("SUBGROUP AUXES", "SUBMIX BUSES"), ("STEM AUXES", "STEM BUSES")),
    "reaper": (
        ("SUBGROUP AUXES", "SUBMIX BUSES"),
        ("STEM AUXES", "STEM BUSES"),
        ("ROUTING FOLDERS", "FOLDER TRACKS"),
    ),
    "logic": (
        ("ROUTING FOLDERS", "SUMMING STACKS"),
        ("SUBGROUP AUXES", "AUX BUSES"),
        ("STEM AUXES", "STEM BUSES"),
        ("MASTER", "STEREO OUT"),
    ),
    "studiopro": (
        ("ROUTING FOLDERS", "BUS FOLDERS"),
        ("SUBGROUP AUXES", "GROUP / FX BUSES"),
        ("STEM AUXES", "STEM BUSES"),
        ("MASTER", "MAIN"),
    ),
    "cubase": (
        ("ROUTING FOLDERS", "FOLDER BUSES"),
        ("SUBGROUP AUXES", "GROUP BUSES"),
        ("STEM AUXES", "STEM BUSES"),
        ("MASTER", "STEREO OUT"),
    ),
    "ardour": (
        ("ROUTING FOLDERS", "GROUP & AUDIO BUSES"),
        ("SUBGROUP AUXES", "SUBGROUP BUSES"),
        ("STEM AUXES", "STEM BUSES"),
    ),
}


def _graph_column_title(title: str, daw_mode: str) -> str:
    col_title = title
    for src, dst in _GRAPH_COLUMN_REPLACEMENTS.get(daw_mode, ()):
        col_title = col_title.replace(src, dst)
    return col_title


_LEGEND_WRAP_WIDTH = 680
_HINT_HIDE_WIDTH = 1100


class _CutPillButton(QPushButton):
    """Hoverable/clickable cut legend pill for highlighting all members of a topological cut."""

    hovered = Signal(str)
    unhovered = Signal(str)

    def __init__(self, cut_id: str, label: str, *, fg: str, bg: str, border: str, parent: QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.cut_id = cut_id
        self.fg_color = fg
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(20)
        self.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 3px; padding: 1px 7px; font-size: 8pt; font-weight: 600; }}"
            f"QPushButton:hover {{ border-color: {fg}; }}"
            f"QPushButton:checked {{ border: 2px solid {fg}; padding: 0px 6px; }}"
            f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
        )

    def enterEvent(self, event: Any) -> None:
        self.hovered.emit(self.cut_id)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self.unhovered.emit(self.cut_id)
        super().leaveEvent(event)

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride and isinstance(ev, QKeyEvent):
            if ev.key() in (Qt.Key.Key_Space, Qt.Key.Key_Escape):
                ev.accept()
                return True
        return super().event(ev)


class _CutLegendStrip(QWidget):
    """Wrap-ready Topological Cuts legend bar above the Signal Flow DAG canvas."""

    cut_hover_changed = Signal(object)
    cut_pinned_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sfCutLegendStrip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            f"QWidget#sfCutLegendStrip {{ background-color: {COLORS['surface']}; "
            f"border: 1px solid {COLORS['accent']}; border-radius: 2px; }}"
        )
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(6, 3, 6, 3)
        self._grid.setHorizontalSpacing(5)
        self._grid.setVerticalSpacing(3)
        self._title = QLabel("Topological Cuts:")
        self._title.setStyleSheet(f"border: none; background: transparent; color: {COLORS['metadata']}; font-weight: 600;")
        self._pills: list[_CutPillButton] = []
        self._pinned_cut: str | None = None
        self._wrapped = False
        self.hide()

    def set_cuts(self, entries: list[tuple[str, str, str]]) -> None:
        """Populate cut pills from ``[(cut_id, badge_key, shift_text), ...]``."""
        self._pinned_cut = None
        for btn in self._pills:
            self._grid.removeWidget(btn)
            btn.deleteLater()
        self._pills.clear()
        if not entries:
            self.hide()
            return
        for cid, badge_key, label_txt in entries:
            _, fg, bg, bdr = cut_badge_style(badge_key)
            btn = _CutPillButton(cid, label_txt, fg=fg, bg=bg or "#24272c", border=bdr or "#48505a", parent=self)
            btn.setAccessibleName(f"Highlight topological cut {cid}")
            btn.hovered.connect(self._on_pill_hover)
            btn.unhovered.connect(self._on_pill_unhover)
            btn.clicked.connect(lambda _c=False, k=cid: self._on_pill_clicked(k))
            self._pills.append(btn)
        self._relayout(force=True)
        self.show()

    def _on_pill_hover(self, cid: str) -> None:
        self.cut_hover_changed.emit(cid)

    def _on_pill_unhover(self, cid: str) -> None:
        if self._pinned_cut != cid:
            self.cut_hover_changed.emit(None)

    def _on_pill_clicked(self, cid: str) -> None:
        self._pinned_cut = None if self._pinned_cut == cid else cid
        for btn in self._pills:
            btn.setChecked(btn.cut_id == self._pinned_cut)
        self.cut_pinned_changed.emit(self._pinned_cut)

    def has_pinned_cut(self) -> bool:
        return self._pinned_cut is not None

    def clear_pin(self) -> None:
        if self._pinned_cut is not None:
            self._pinned_cut = None
            for btn in self._pills:
                btn.setChecked(False)
            self.cut_pinned_changed.emit(None)

    def _relayout(self, *, force: bool = False) -> None:
        want_wrap = self.width() > 0 and self.width() < _LEGEND_WRAP_WIDTH
        if not force and want_wrap == self._wrapped:
            return
        self._wrapped = want_wrap
        self._grid.removeWidget(self._title)
        for btn in self._pills:
            self._grid.removeWidget(btn)
        self._grid.addWidget(self._title, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if want_wrap:
            row, col = 1, 0
            max_cols = 4
            for btn in self._pills:
                self._grid.addWidget(btn, row, col, Qt.AlignmentFlag.AlignLeft)
                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1
            self._grid.setColumnStretch(max_cols, 1)
        else:
            for idx, btn in enumerate(self._pills, start=1):
                self._grid.addWidget(btn, 0, idx, Qt.AlignmentFlag.AlignLeft)
            self._grid.setColumnStretch(len(self._pills) + 1, 1)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._pills:
            self._relayout()


class SignalFlowGraphView(QWidget):
    """Auto-routed Signal Flow DAG widget with zoom toolbar, path highlight, and node editing."""

    node_selected = Signal(str)
    selection_cleared = Signal()
    node_edit_requested = Signal(str)
    hover_popover_visibility_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._graph: dict[str, Any] | None = None
        self._layout: SignalFlowGraphLayout | None = None
        self._staging_enabled = True
        self._selected_node: str | None = None
        self._hovered_node: str | None = None
        self._hovered_cut: str | None = None
        self._pinned_cut: str | None = None
        self._cut_members_map: dict[str, set[str]] = {}
        self._pending_popover_node: str | None = None
        self._popover_reported_visible = False
        self._card_items: dict[str, _NodeCardItem] = {}
        self._edge_items: list[tuple[tuple[str, str], bool, QGraphicsPathItem, QGraphicsItem]] = []
        self._audio_subtitle_item: QGraphicsSimpleTextItem | None = None

        self._hover_popover = GraphNodeHoverPopover(self)
        self._hover_popover.pin_requested.connect(self._on_card_clicked)
        self._hover_popover.edit_requested.connect(self._on_card_double_clicked)
        self._hover_popover.hover_changed.connect(self._on_popover_hover_changed)
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(_HOVER_POPOVER_DELAY_MS)
        self._hover_timer.timeout.connect(self._on_hover_timer_timeout)
        self._dismiss_timer = QTimer(self)
        self._dismiss_timer.setSingleShot(True)
        self._dismiss_timer.setInterval(_HOVER_DISMISS_GRACE_MS)
        self._dismiss_timer.timeout.connect(self._on_dismiss_timer_timeout)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.toolbar = self._build_zoom_bar()
        root.addWidget(self.toolbar)

        self.cut_legend_bar = _CutLegendStrip(self)
        self.cut_legend_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.cut_legend_bar.cut_hover_changed.connect(self._on_cut_hover_changed)
        self.cut_legend_bar.cut_pinned_changed.connect(self._on_cut_pinned_changed)
        root.addWidget(self.cut_legend_bar)

        self.scene = QGraphicsScene(self)
        self.view = _DagGraphicsView(self.scene, self)
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view.zoom_changed.connect(self._on_view_zoom_changed)
        self.view.interaction_started.connect(self.dismiss_hover_popover)
        self.view.horizontalScrollBar().valueChanged.connect(self.dismiss_hover_popover)
        self.view.verticalScrollBar().valueChanged.connect(self.dismiss_hover_popover)
        self.view.node_focus_changed.connect(self._on_focus_changed)
        self.view.node_activated.connect(self._on_node_activated)
        self.view.selection_cleared.connect(self._on_view_selection_cleared)
        self.view.focus_state_changed.connect(lambda: self._apply_highlight(self._active_highlight_node()))
        root.addWidget(self.view, 1)

        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.applicationStateChanged.connect(self._on_app_state_changed)
            app.focusWindowChanged.connect(self._on_focus_window_changed)

    def _on_app_state_changed(self, state: Qt.ApplicationState) -> None:
        if state != Qt.ApplicationState.ApplicationActive:
            self.dismiss_hover_popover()

    def _on_focus_window_changed(self, window: Any) -> None:
        if window is not None and window is self._hover_popover.windowHandle():
            return
        host = self.window()
        host_handle = host.windowHandle() if host is not None else None
        if window is None or (host_handle is not None and window is not host_handle):
            self.dismiss_hover_popover()

    def _build_zoom_bar(self) -> QWidget:
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(4)

        self.zoom_out_btn = QPushButton("\u2212")
        self.zoom_out_btn.setAccessibleName("Zoom out signal flow graph")
        self.zoom_out_btn.setFixedWidth(26)
        self.zoom_out_btn.setStyleSheet(_ZOOM_BTN_QSS)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        lay.addWidget(self.zoom_out_btn)

        self.zoom_reset_btn = QPushButton("100%")
        self.zoom_reset_btn.setAccessibleName("Reset signal flow graph zoom to 100%")
        self.zoom_reset_btn.setFixedWidth(50)
        self.zoom_reset_btn.setStyleSheet(_ZOOM_BTN_QSS)
        self.zoom_reset_btn.clicked.connect(self.zoom_reset)
        lay.addWidget(self.zoom_reset_btn)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setAccessibleName("Zoom in signal flow graph")
        self.zoom_in_btn.setFixedWidth(26)
        self.zoom_in_btn.setStyleSheet(_ZOOM_BTN_QSS)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        lay.addWidget(self.zoom_in_btn)

        self.fit_btn = QPushButton("Fit")
        self.fit_btn.setAccessibleName("Fit signal flow graph to view")
        self.fit_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.fit_btn.setStyleSheet(_ZOOM_BTN_QSS)
        self.fit_btn.clicked.connect(self.fit_to_view)
        lay.addWidget(self.fit_btn)

        self.hint_label = QLabel("Hover node for math \u00b7 Click to trace \u00b7 Double-click bus to edit")
        self.hint_label.setStyleSheet(f"color: {COLORS['metadata']}; border: none; background: transparent;")
        self.hint_label.setMinimumWidth(0)
        self.hint_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.hint_label, 1)

        self.selected_swatch = QLabel(
            f"<span style='color:{_ACTIVE_NODE_BORDER};'>\u25a0</span> "
            f"<span style='color:{COLORS['metadata']};'>Selected</span>"
        )
        self.selected_swatch.setTextFormat(Qt.TextFormat.RichText)
        self.selected_swatch.setStyleSheet("border: none; background: transparent; font-size: 8pt;")
        self.selected_swatch.setToolTip("Currently selected or hovered graph node")
        lay.addWidget(self.selected_swatch, 0)
        lay.addStretch(0)
        return bar

    def minimumSizeHint(self) -> QSize:
        return QSize(260, 100)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        w = event.size().width()
        show_hint = w <= 0 or w >= _HINT_HIDE_WIDTH
        self.hint_label.setVisible(show_hint)
        lay = self.toolbar.layout()
        if isinstance(lay, QHBoxLayout) and lay.count() >= 6:
            lay.setStretch(lay.count() - 1, 0 if show_hint else 1)

    def has_pinned_cut(self) -> bool:
        return self.cut_legend_bar.has_pinned_cut()

    def clear_pinned_cut(self) -> None:
        self.cut_legend_bar.clear_pin()

    def _on_cut_hover_changed(self, cid: Any) -> None:
        self._hovered_cut = str(cid) if cid else None
        self._apply_highlight(self._active_highlight_node())

    def _on_cut_pinned_changed(self, cid: Any) -> None:
        self._pinned_cut = str(cid) if cid else None
        self._apply_highlight(self._active_highlight_node())

    def _populate_cut_legend(self, graph_dict: dict[str, Any]) -> None:
        self._hovered_cut = None
        self._pinned_cut = None
        self._cut_members_map.clear()
        cut_pots = graph_dict.get("cut_potentials") or {}
        raw_members = graph_dict.get("cut_members") or {}
        nodes = graph_dict.get("nodes") or {}
        entries: list[tuple[str, str, str]] = []
        ph_en, _ph_pk, ph_bindings = resolve_post_headroom_context(graph_dict)
        if isinstance(cut_pots, Mapping):
            for cid, pot in cut_pots.items():
                cid_s = str(cid)
                members = {str(m) for m in (raw_members.get(cid_s) or ()) if m in self._card_items}
                if not members:
                    members = {
                        nm for nm, nd in nodes.items()
                        if nm in self._card_items and isinstance(nd, Mapping) and str(nd.get("out_cut_id") or "") == cid_s
                    }
                if members:
                    self._cut_members_map[cid_s] = members
                    b_info = ph_bindings.get(cid_s) if ph_en else None
                    if isinstance(b_info, Mapping) and b_info.get("active"):
                        if b_info.get("clamped"):
                            lbl = f"{cid_s} ({format_db(pot, signed=True)}, rail-limited)"
                        else:
                            extra = _safe_float(b_info.get("extra_shift_db"))
                            lbl = (
                                f"{cid_s} ({format_db(pot, signed=True)}, incl. {format_db(extra, signed=True)} headroom)"
                                if extra <= -0.05
                                else f"{cid_s} ({format_db(pot, signed=True)})"
                            )
                    else:
                        lbl = f"{cid_s} ({format_db(pot, signed=True)})"
                    entries.append((cid_s, cid_s, lbl))
        term_members = {
            nm for nm, nd in nodes.items()
            if nm in self._card_items and isinstance(nd, Mapping) and nd.get("is_terminal")
        }
        if term_members and entries:
            self._cut_members_map["Term"] = term_members
            entries.append(("Term", "Term", "Term"))
        self.cut_legend_bar.set_cuts(entries)

    def _on_view_zoom_changed(self, pct: int) -> None:
        self.dismiss_hover_popover()
        self.zoom_reset_btn.setText(f"{pct}%")

    def _on_view_selection_cleared(self) -> None:
        self.dismiss_hover_popover()
        self.select_node(None, emit=True)

    def is_hover_popover_visible(self) -> bool:
        return self._hover_popover.isVisible()

    def dismiss_hover_popover(self) -> None:
        """Stop pending hover/dismiss timers and hide any visible graph node explanation popover."""
        self._hover_timer.stop()
        self._dismiss_timer.stop()
        self._pending_popover_node = None
        was_visible = self._popover_reported_visible or self._hover_popover.isVisible()
        self._popover_reported_visible = False
        self._hover_popover.dismiss()
        if was_visible:
            self.hover_popover_visibility_changed.emit(False)

    def _schedule_popover_dismiss(self, delay_ms: int = _HOVER_DISMISS_GRACE_MS) -> None:
        if not self._hover_popover.isVisible():
            self._hover_timer.stop()
            self._pending_popover_node = None
            return
        self._dismiss_timer.start(delay_ms)

    def _on_popover_hover_changed(self, hovered: bool) -> None:
        if hovered:
            self._dismiss_timer.stop()
        elif self._hovered_node != self._hover_popover.current_node:
            self._schedule_popover_dismiss(_POPOVER_LEAVE_GRACE_MS)

    def _on_dismiss_timer_timeout(self) -> None:
        if not self._hover_popover.isVisible():
            return
        cur = self._hover_popover.current_node
        if self._hover_popover.is_hovered or (cur is not None and self._hovered_node == cur):
            return
        if self._hover_popover.frameGeometry().contains(QCursor.pos()):
            self._dismiss_timer.start(_POPOVER_LEAVE_GRACE_MS)
            return
        self.dismiss_hover_popover()
        self._apply_highlight(self._active_highlight_node())

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.WindowDeactivate:
            self.dismiss_hover_popover()
        elif event.type() == QEvent.Type.Leave:
            if self._hover_popover.isVisible():
                self._schedule_popover_dismiss()
            else:
                self.dismiss_hover_popover()
        return super().event(event)

    def hideEvent(self, event: QHideEvent) -> None:
        self.dismiss_hover_popover()
        super().hideEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() in (QEvent.Type.ActivationChange, QEvent.Type.WindowDeactivate):
            self.dismiss_hover_popover()
        super().changeEvent(event)

    def _card_global_rect(self, card: _NodeCardItem) -> QRect:
        poly = self.view.mapFromScene(card.sceneBoundingRect())
        vp_rect = poly.boundingRect()
        tl = self.view.viewport().mapToGlobal(vp_rect.topLeft())
        br = self.view.viewport().mapToGlobal(vp_rect.bottomRight())
        return QRect(tl, br)

    def _on_hover_timer_timeout(self) -> None:
        name = self._pending_popover_node
        if not name or name != self._hovered_node or not self.isVisible():
            return
        card = self._card_items.get(name)
        if card is None:
            return
        anchor_rect = self._card_global_rect(card)
        self._hover_popover.show_for_node(name, card.explanation, anchor_rect, anchor_widget=self.view)
        self._popover_reported_visible = True
        self.hover_popover_visibility_changed.emit(True)

    def audio_tracks_subtitle_text(self) -> str:
        """Return the active AUDIO TRACKS column subtitle text (or empty string)."""
        return self._audio_subtitle_item.text() if self._audio_subtitle_item is not None else ""

    def zoom_in(self) -> None:
        self.dismiss_hover_popover()
        self.view.set_zoom(self.view._zoom * _ZOOM_STEP)

    def zoom_out(self) -> None:
        self.dismiss_hover_popover()
        self.view.set_zoom(self.view._zoom / _ZOOM_STEP)

    def zoom_reset(self) -> None:
        self.dismiss_hover_popover()
        self.view.set_zoom(1.0)

    def fit_to_view(self) -> None:
        self.dismiss_hover_popover()
        self.view.fit_contents()

    def set_graph(
        self,
        graph_dict: dict[str, Any],
        *,
        active_only: bool = True,
        staging_enabled: bool = True,
        selected_node: str | None = None,
        daw_mode: str = "protools",
        leaf_meta: Mapping[str, LeafTrackMeta] | None = None,
        gain_mode: str = "",
        trim_plugin: str = "",
    ) -> None:
        self.dismiss_hover_popover()
        self._graph = graph_dict
        self._staging_enabled = staging_enabled
        self._hovered_node = None
        self._layout = compute_signal_flow_graph_layout(graph_dict, active_only=active_only)
        conv = str(graph_dict.get("dbfs_convention", "standard"))
        shift_summary = resolve_tier0_shift_summary(graph_dict, gain_mode)
        ceil_db, hm_mode, hr_db, max_spread = resolve_graph_headroom_context(graph_dict, daw_mode)
        ph_en, ph_pk, ph_bindings = resolve_post_headroom_context(graph_dict)
        render_ctx = LeafRenderContext(
            daw_mode=daw_mode,
            gain_mode=gain_mode,
            trim_plugin=trim_plugin,
            rms_off=dbfs_offset({"dbfs_convention": conv}),
            target_pk=_safe_float(graph_dict.get("target_peak_db", -6.0), -6.0),
            staging_enabled=staging_enabled,
            gain_staging_off=is_graph_gain_staging_off(graph_dict),
            ignore_balance=is_graph_unity_mode(graph_dict, gain_mode),
            leaf_shift_db=shift_summary.total_uniform_shift_db,
            shift_summary=shift_summary,
            fader_ceiling_db=ceil_db,
            headroom_mode=hm_mode,
            fader_headroom_db=hr_db,
            max_balance_spread_db=max_spread,
            post_headroom_enabled=ph_en,
            post_max_peak_db=ph_pk,
            post_headroom_bindings=ph_bindings,
        )
        self._rebuild_scene(graph_dict, self._layout, render_ctx, leaf_meta)
        self._populate_cut_legend(graph_dict)
        order = list(graph_dict.get("topological_order") or self._layout.nodes.keys())
        self.view.set_navigation_graph(order, self._layout.nodes)
        target_sel = selected_node if selected_node in self._card_items else None
        self.select_node(target_sel, emit=False)

    def update_leaf_strip_metadata(self, leaf_meta: Mapping[str, LeafTrackMeta]) -> None:
        """Refresh leaf hover explanations in place when only Strip Silence text changed."""
        if self._graph is None or not self._card_items:
            return
        for name, card in self._card_items.items():
            if card.layout_node.role != "leaf":
                continue
            meta = lookup_leaf_meta(name, leaf_meta)
            if meta != card._leaf_meta:
                card.update_leaf_meta(meta, self._graph)

    def _rebuild_scene(
        self,
        graph_dict: dict[str, Any],
        layout: SignalFlowGraphLayout,
        render_ctx: LeafRenderContext,
        leaf_meta: Mapping[str, LeafTrackMeta] | None,
    ) -> None:
        self.scene.clear()
        self._card_items.clear()
        self._edge_items.clear()
        self._audio_subtitle_item = None
        nodes_map: dict[str, dict[str, Any]] = graph_dict.get("nodes") or {}

        subtitle_txt = build_graph_audio_tracks_subtitle(
            render_ctx.shift_summary,
            render_ctx.post_headroom_bindings if render_ctx.post_headroom_enabled else None,
        )
        has_audio_col = any(title == "AUDIO TRACKS" for _col, title, _cx, _cw in layout.columns)
        y_offset = 12.0 if (subtitle_txt and has_audio_col) else 0.0

        hdr_font = QFont()
        hdr_font.setPointSizeF(7.5)
        hdr_font.setBold(True)
        sub_font = QFont()
        sub_font.setPixelSize(9)
        sub_font.setBold(True)
        for _col, title, cx, _cw in layout.columns:
            lbl = QGraphicsSimpleTextItem(_graph_column_title(title, render_ctx.daw_mode))
            lbl.setFont(hdr_font)
            lbl.setBrush(QBrush(QColor(COLORS["metadata"])))
            lbl.setPos(cx, 12.0)
            self.scene.addItem(lbl)
            if title == "AUDIO TRACKS" and subtitle_txt:
                max_sub_w = int(_cw)
                elided_sub = QFontMetrics(sub_font).elidedText(subtitle_txt, Qt.TextElideMode.ElideRight, max_sub_w)
                sub_item = QGraphicsSimpleTextItem(elided_sub)
                sub_item.setFont(sub_font)
                sub_item.setBrush(QBrush(QColor(COLORS["information"])))
                sub_item.setToolTip(subtitle_txt)
                sub_item.setPos(cx, 25.0)
                self.scene.addItem(sub_item)
                self._audio_subtitle_item = sub_item

        for edge in layout.edges:
            src_n, dst_n = layout.nodes.get(edge.source), layout.nodes.get(edge.target)
            if src_n is None or dst_n is None:
                continue
            path, arrow_poly = _build_edge_path(src_n, dst_n, edge, y_offset=y_offset)
            base_col = QColor(_OVERRIDE_BORDER if edge.is_pre_fader else "#565e68")
            pen = QPen(base_col, 1.4, Qt.PenStyle.DashLine if edge.is_pre_fader else Qt.PenStyle.SolidLine)
            e_item = self.scene.addPath(path, pen)
            e_item.setZValue(1.0)
            a_item = self.scene.addPolygon(arrow_poly, QPen(Qt.PenStyle.NoPen), QBrush(base_col))
            a_item.setZValue(1.5)
            self._edge_items.append(((edge.source, edge.target), edge.is_pre_fader, e_item, a_item))

        for name, lnode in layout.nodes.items():
            ndict = nodes_map.get(name) or {"track_name": name}
            meta = lookup_leaf_meta(name, leaf_meta) if lnode.role == "leaf" else None
            card = _NodeCardItem(
                lnode,
                ndict,
                render_ctx=render_ctx,
                leaf_meta=meta,
                graph_dict=graph_dict,
                y_offset=y_offset,
                on_click=lambda nm=name: self._on_card_clicked(nm),
                on_double_click=self._on_card_double_clicked,
                on_hover=self._on_card_hover,
            )
            card.setZValue(2.0)
            self.scene.addItem(card)
            self._card_items[name] = card

        self.scene.setSceneRect(0.0, 0.0, layout.canvas_width, layout.canvas_height + y_offset)

    def _active_highlight_node(self) -> str | None:
        if self._hovered_node is not None:
            return self._hovered_node
        if self._hover_popover.isVisible() and self._hover_popover.current_node is not None:
            return self._hover_popover.current_node
        return self._selected_node

    def _on_card_clicked(self, name: str) -> None:
        self.dismiss_hover_popover()
        self.select_node(name, emit=True)

    def _on_card_hover(self, name: str | None) -> None:
        if name == self._hovered_node:
            return
        self._hovered_node = name
        if name is None:
            self._hover_timer.stop()
            self._pending_popover_node = None
            if self._hover_popover.isVisible():
                self._schedule_popover_dismiss()
            else:
                self._apply_highlight(self._active_highlight_node())
            return
        self._dismiss_timer.stop()
        if self._hover_popover.isVisible() and self._hover_popover.current_node == name:
            self._apply_highlight(self._active_highlight_node())
            return
        self.dismiss_hover_popover()
        self._apply_highlight(self._active_highlight_node())
        if self.isVisible():
            self._pending_popover_node = name
            self._hover_timer.start()

    def _on_card_double_clicked(self, name: str) -> None:
        self._hovered_node = None
        self.dismiss_hover_popover()
        self.select_node(name, emit=True)
        if self._staging_enabled and self._graph is not None:
            node = (self._graph.get("nodes") or {}).get(name)
            if isinstance(node, dict) and node.get("staged") and not node.get("slot_a_blocked_error"):
                self.node_edit_requested.emit(name)

    def _on_focus_changed(self, name: str) -> None:
        self._apply_highlight(self._active_highlight_node())
        card = self._card_items.get(name)
        if card is not None:
            self.view.ensureVisible(card, 24, 24)

    def _on_node_activated(self, name: str) -> None:
        if self._selected_node == name:
            self._on_card_double_clicked(name)
        else:
            self.select_node(name, emit=True)

    def select_node(self, name: str | None, *, emit: bool = True) -> PathTraceResult | None:
        self._selected_node = name if (name and name in self._card_items) else None
        if self._selected_node is not None:
            self.view.set_focused_node(self._selected_node, emit=False)
        trace = self._apply_highlight(self._active_highlight_node())
        if emit:
            if self._selected_node is not None:
                self.node_selected.emit(self._selected_node)
            else:
                self.selection_cleared.emit()
        return trace

    def _apply_highlight(self, active: str | None) -> PathTraceResult | None:
        active_cut = self._hovered_cut or self._pinned_cut
        if active_cut and active_cut in self._cut_members_map and not self._hovered_node:
            cut_nodes = self._cut_members_map[active_cut]
            cut_col = cut_badge_style(active_cut)[1]
            focused = self.view.focused_node if self.view.hasFocus() else None
            for nm, card in self._card_items.items():
                in_cut = nm in cut_nodes
                card.set_visual_state(
                    selected=(nm == self._selected_node),
                    active_node=(nm == active),
                    highlighted=in_cut,
                    dimmed=not in_cut,
                    focused=(nm == focused),
                    cut_highlight_color=(cut_col if in_cut else None),
                )
            for key, is_pre, e_item, a_item in self._edge_items:
                is_hi = key[0] in cut_nodes or key[1] in cut_nodes
                col = QColor(_OVERRIDE_BORDER) if is_pre else QColor(cut_col if is_hi else "#3a414b")
                e_item.setPen(QPen(col, 1.8 if is_hi else 1.2, Qt.PenStyle.DashLine if is_pre else Qt.PenStyle.SolidLine))
                e_item.setZValue(1.8 if is_hi else 1.0)
                if hasattr(a_item, "setBrush"):
                    a_item.setBrush(QBrush(col))
            return None

        trace: PathTraceResult | None = None
        if active and self._graph is not None:
            trace = trace_signal_flow_path(self._graph, active)
        hi_nodes = trace.highlighted_nodes if trace is not None else frozenset()
        hi_edges = trace.highlighted_edges if trace is not None else frozenset()
        focused = self.view.focused_node if self.view.hasFocus() else None

        for nm, card in self._card_items.items():
            card.set_visual_state(
                selected=(nm == self._selected_node),
                active_node=(nm == active),
                highlighted=(nm in hi_nodes),
                dimmed=(active is not None and nm not in hi_nodes),
                focused=(nm == focused),
                cut_highlight_color=None,
            )
        for key, is_pre, e_item, a_item in self._edge_items:
            is_hi = key in hi_edges
            if is_pre:
                col = QColor(_OVERRIDE_BORDER)
            else:
                col = QColor(COLORS["information"] if is_hi else ("#3a414b" if active is not None else "#565e68"))
            pen = QPen(col, 2.0 if is_hi else 1.3, Qt.PenStyle.DashLine if is_pre else Qt.PenStyle.SolidLine)
            e_item.setPen(pen)
            e_item.setZValue(1.8 if is_hi else 1.0)
            if isinstance(a_item, QGraphicsItem):
                a_item.setZValue(1.9 if is_hi else 1.2)
            if hasattr(a_item, "setBrush"):
                a_item.setBrush(QBrush(col))
        return trace
