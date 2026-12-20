"""Stateless painting and hit-testing for the on-canvas DAW Cycle/Locator loop region."""

from __future__ import annotations

from dataclasses import dataclass
import math

from PySide6.QtCore import QLineF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from .loop_state import WaveformLoopState

LOOP_BAR_HEIGHT_PX: int = 10
HANDLE_WIDTH_PX: int = 6
EDGE_HIT_TOL_PX: int = 5
DRAG_THRESHOLD_PX: int = 4
OVERLAY_QUICK_LOOP_PAD_SEC: float = 0.250

_ACTIVE_WASH_WF = QColor(68, 153, 255, 28)
_ACTIVE_WASH_SPEC = QColor(68, 153, 255, 18)
_ACTIVE_BAR_FILL = QColor(42, 109, 181, 232)
_ACTIVE_BAR_BORDER = QColor(102, 184, 255, 255)
_ACTIVE_LINE = QColor(92, 174, 255, 255)
_ACTIVE_HANDLE = QColor(124, 194, 255, 255)
_ACTIVE_HANDLE_HOVER = QColor(255, 255, 255, 255)
_ACTIVE_GRIP = QColor(184, 220, 255, 230)

_BYPASSED_WASH = QColor(140, 150, 168, 13)
_BYPASSED_BAR_FILL = QColor(60, 65, 74, 200)
_BYPASSED_BAR_BORDER = QColor(108, 115, 128, 230)
_BYPASSED_LINE = QColor(108, 115, 128, 220)
_BYPASSED_HANDLE = QColor(139, 147, 160, 235)
_BYPASSED_GRIP = QColor(166, 174, 188, 210)

_SPEC_KEYLINE = QColor(0, 0, 0, 218)
_DRAG_PILL_BG = QColor(20, 22, 26, 235)
_DRAG_PILL_TEXT = QColor(220, 238, 255, 255)


@dataclass(frozen=True, slots=True)
class LoopCanvasCtx:
    """Geometry and state snapshot for loop hit-testing and over-pixmap painting."""

    x0: int
    draw_w: int
    draw_h: int
    view_start: int
    view_end: int
    total_samples: int
    samplerate: int
    display_mode: str
    loop_state: WaveformLoopState
    hovered_part: str | None = None
    active_drag_mode: str | None = None
    drag_samples: tuple[int, int] | None = None


def _sample_to_px(sample: int, ctx: LoopCanvasCtx) -> float:
    view_len = ctx.view_end - ctx.view_start
    if view_len <= 0 or ctx.draw_w <= 0:
        return float(ctx.x0)
    return ctx.x0 + ((sample - ctx.view_start) / float(view_len)) * ctx.draw_w


def _visible_loop_bounds(ctx: LoopCanvasCtx) -> tuple[int, int, float, float] | None:
    if ctx.total_samples <= 0 or ctx.draw_w <= 0 or ctx.draw_h <= 0:
        return None
    if ctx.drag_samples is not None:
        s, e = ctx.drag_samples
        if s > e:
            s, e = e, s
    else:
        smp = ctx.loop_state.to_sample_range(ctx.total_samples, ctx.samplerate)
        if smp is None:
            return None
        s, e = smp
    if e <= s:
        return None
    lx0 = _sample_to_px(s, ctx)
    lx1 = _sample_to_px(e, ctx)
    return s, e, lx0, lx1


def hit_test_loop_region(mx: float, my: float, ctx: LoopCanvasCtx) -> str | None:
    """Return ``'resize_start'``, ``'resize_end'``, ``'move'``, or ``None`` for pointer ``(mx, my)``."""
    if not (0.0 <= my < ctx.draw_h):
        return None
    if not (ctx.x0 - EDGE_HIT_TOL_PX <= mx <= ctx.x0 + ctx.draw_w + EDGE_HIT_TOL_PX):
        return None
    vis = _visible_loop_bounds(ctx)
    if vis is None:
        return None
    _, _, lx0, lx1 = vis
    right_plot = ctx.x0 + ctx.draw_w
    if lx1 < ctx.x0 - EDGE_HIT_TOL_PX or lx0 > right_plot + EDGE_HIT_TOL_PX:
        return None
    d_start = abs(mx - lx0) if (ctx.x0 - EDGE_HIT_TOL_PX <= lx0 <= right_plot + EDGE_HIT_TOL_PX) else math.inf
    d_end = abs(mx - lx1) if (ctx.x0 - EDGE_HIT_TOL_PX <= lx1 <= right_plot + EDGE_HIT_TOL_PX) else math.inf
    if min(d_start, d_end) <= EDGE_HIT_TOL_PX:
        return "resize_start" if d_start < d_end else "resize_end"
    clamped_l = max(float(ctx.x0), lx0)
    clamped_r = min(float(right_plot), lx1)
    if 0.0 <= my <= LOOP_BAR_HEIGHT_PX + 2 and clamped_l < mx < clamped_r:
        return "move"
    return None


def _draw_locator_lines(
    painter: QPainter,
    lx0: float,
    lx1: float,
    ctx: LoopCanvasCtx,
    *,
    active: bool,
) -> None:
    is_spec = ctx.display_mode == "spectrogram"
    line_color = _ACTIVE_LINE if active else _BYPASSED_LINE
    pen_style = Qt.PenStyle.SolidLine if active else Qt.PenStyle.DashLine
    right_plot = float(ctx.x0 + ctx.draw_w)
    for edge_x in (lx0, lx1):
        if not (ctx.x0 - 2.0 <= edge_x <= right_plot + 2.0):
            continue
        cx = max(ctx.x0 + 0.75, min(right_plot - 0.75, edge_x))
        line = QLineF(cx, 0.0, cx, float(ctx.draw_h))
        if is_spec:
            painter.setPen(QPen(_SPEC_KEYLINE, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            painter.drawLine(line)
        painter.setPen(QPen(line_color, 1.5, pen_style, Qt.PenCapStyle.FlatCap))
        painter.drawLine(line)


def _draw_top_cycle_bar(
    painter: QPainter,
    lx0: float,
    lx1: float,
    ctx: LoopCanvasCtx,
    *,
    active: bool,
) -> None:
    right_plot = float(ctx.x0 + ctx.draw_w)
    bar_l = max(float(ctx.x0), lx0)
    bar_r = min(right_plot, lx1)
    bar_w = bar_r - bar_l
    if bar_w < 1.0:
        return
    bar_rect = QRectF(bar_l, 0.0, bar_w, float(LOOP_BAR_HEIGHT_PX))
    painter.fillRect(bar_rect, _ACTIVE_BAR_FILL if active else _BYPASSED_BAR_FILL)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(_ACTIVE_BAR_BORDER if active else _BYPASSED_BAR_BORDER, 1.0))
    painter.drawRect(QRectF(bar_l + 0.5, 0.5, max(0.0, bar_w - 1.0), float(LOOP_BAR_HEIGHT_PX - 1)))

    # Left & right 6x10 px resize handles (brighten to white on hover or active drag)
    hw = min(float(HANDLE_WIDTH_PX), bar_w / 2.0)
    base_handle = _ACTIVE_HANDLE if active else _BYPASSED_HANDLE
    if ctx.x0 - 1.0 <= lx0 <= right_plot and hw >= 2.0:
        hl = ctx.hovered_part == "resize_start" or ctx.active_drag_mode == "resize_start"
        painter.fillRect(QRectF(bar_l, 0.0, hw, float(LOOP_BAR_HEIGHT_PX)), _ACTIVE_HANDLE_HOVER if hl else base_handle)
    if ctx.x0 <= lx1 <= right_plot + 1.0 and hw >= 2.0:
        hr = ctx.hovered_part == "resize_end" or ctx.active_drag_mode == "resize_end"
        painter.fillRect(
            QRectF(bar_r - hw, 0.0, hw, float(LOOP_BAR_HEIGHT_PX)),
            _ACTIVE_HANDLE_HOVER if hr else base_handle,
        )

    # Centered 3-dot slide grip when wide enough
    if bar_w >= 34.0:
        mid_x = (bar_l + bar_r) / 2.0
        dot_color = _ACTIVE_HANDLE_HOVER if (ctx.hovered_part == "move" or ctx.active_drag_mode == "move") else (
            _ACTIVE_GRIP if active else _BYPASSED_GRIP
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        for dx in (-4.0, 0.0, 4.0):
            painter.drawEllipse(QRectF(mid_x + dx - 1.0, 4.0, 2.0, 2.0))


def _draw_live_drag_pill(
    painter: QPainter, start_s: int, end_s: int, lx0: float, lx1: float, ctx: LoopCanvasCtx
) -> None:
    text = WaveformLoopState.format_drag_readout(start_s, end_s, ctx.samplerate)
    if not text:
        return
    font = QFont("Consolas", 8)
    painter.setFont(font)
    fm = painter.fontMetrics()
    pw = float(fm.horizontalAdvance(text) + 14)
    ph = float(max(18, fm.height() + 6))
    if pw > ctx.draw_w - 8:
        return
    center_x = (max(float(ctx.x0), lx0) + min(float(ctx.x0 + ctx.draw_w), lx1)) / 2.0
    px = max(float(ctx.x0 + 4), min(center_x - pw / 2.0, float(ctx.x0 + ctx.draw_w) - pw - 4.0))
    py = float(LOOP_BAR_HEIGHT_PX + 6)
    if py + ph > ctx.draw_h - 4:
        return
    pill = QRectF(px, py, pw, ph)
    painter.setBrush(_DRAG_PILL_BG)
    painter.setPen(QPen(_ACTIVE_LINE, 1.0))
    painter.drawRoundedRect(pill, 3.0, 3.0)
    painter.setPen(_DRAG_PILL_TEXT)
    painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)


def paint_loop_region(painter: QPainter, ctx: LoopCanvasCtx) -> None:
    """Paint loop wash, cased/solid locator lines, top 10 px cycle bar, and 2 px ruler accent."""
    vis = _visible_loop_bounds(ctx)
    if vis is None:
        return
    start_s, end_s, lx0, lx1 = vis
    right_plot = float(ctx.x0 + ctx.draw_w)
    if lx1 < ctx.x0 or lx0 > right_plot:
        return

    is_dragging = ctx.active_drag_mode in ("creating", "resize_start", "resize_end", "move")
    active = True if ctx.active_drag_mode == "creating" else ctx.loop_state.is_active
    vis_l = max(float(ctx.x0), lx0)
    vis_r = min(right_plot, lx1)

    painter.save()
    painter.setClipRect(QRect(ctx.x0, 0, ctx.draw_w, ctx.draw_h))
    if vis_r > vis_l:
        if active:
            wash = _ACTIVE_WASH_SPEC if ctx.display_mode == "spectrogram" else _ACTIVE_WASH_WF
        else:
            wash = _BYPASSED_WASH
        painter.fillRect(QRectF(vis_l, 0.0, vis_r - vis_l, float(ctx.draw_h)), wash)
    _draw_locator_lines(painter, lx0, lx1, ctx, active=active)
    _draw_top_cycle_bar(painter, lx0, lx1, ctx, active=active)
    if is_dragging:
        _draw_live_drag_pill(painter, start_s, end_s, lx0, lx1, ctx)
    painter.restore()

    # 2 px bottom time-ruler highlight aligned along the top edge of the 20 px time axis
    if vis_r > vis_l:
        painter.save()
        painter.setClipRect(QRect(ctx.x0, ctx.draw_h, ctx.draw_w, 4))
        painter.fillRect(
            QRectF(vis_l, float(ctx.draw_h), vis_r - vis_l, 2.0),
            _ACTIVE_LINE if active else _BYPASSED_LINE,
        )
        painter.restore()
