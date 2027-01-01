"""Stateless overlay drawing helpers: issue overlays and time scale."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QLineF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from sessionpreplib.audio_utils import (
    FREQ_SCALE_LOG,
    hz_to_log_scalar as _hz_to_log,
    hz_to_mel_scalar as _hz_to_mel,
)
from ..theme import COLORS

_PILL_MIN_WIDTH_PX = 44.0
_PILL_MIN_HEIGHT_PX = 13.0
_PILL_BG = QColor(14, 16, 20, 235)
_FLOATING_PILL_GAP_PX = 3.0
_FLOATING_PILL_PAD_X = 4.0
_FLOATING_PILL_PAD_Y = 2.0
_SEVERITY_RANK = {"problem": 3, "attention": 2, "information": 1, "info": 1}


@dataclass(frozen=True, slots=True)
class _FloatingPillCandidate:
    box_rect: QRectF
    badge_text: str
    stroke: QColor
    severity_rank: int
    intensity: float

_SEVERITY_OVERLAY = {
    "problem": QColor(255, 68, 68, 55),
    "attention": QColor(255, 170, 0, 45),
    "information": QColor(68, 153, 255, 40),
    "info": QColor(68, 153, 255, 40),
}
_SEVERITY_BORDER = {
    "problem": QColor(255, 68, 68, 140),
    "attention": QColor(255, 170, 0, 120),
    "information": QColor(68, 153, 255, 100),
    "info": QColor(68, 153, 255, 100),
}
_SPEC_KEYLINE = QColor(0, 0, 0, 220)
_SPEC_SEVERITY_FILL = {
    "problem": QColor(255, 68, 68, 28),
    "attention": QColor(255, 196, 48, 26),
    "information": QColor(72, 184, 255, 26),
    "info": QColor(72, 184, 255, 26),
}
_SPEC_SEVERITY_STROKE = {
    "problem": QColor(255, 82, 82, 245),
    "attention": QColor(255, 210, 64, 245),
    "information": QColor(86, 200, 255, 245),
    "info": QColor(86, 200, 255, 245),
}


def issue_y_bounds(
    issue,
    height,
    mode,
    channels,
    axis_min,
    axis_max,
    linear,
    *,
    freq_scale: str = "mel",
    vscroll_px: int = 0,
    lane_height: float | None = None,
):
    """Return the visible half-open pixel interval for painting and hit testing."""
    h_int = max(0, int(height))
    if mode == "waveform" and issue.channel is not None:
        if not 0 <= issue.channel < channels or h_int <= 0:
            return 0, 0
        lh = lane_height if (lane_height is not None and lane_height > 0.0) else (height / channels)
        top = max(0, min(h_int, int(issue.channel * lh - vscroll_px)))
        bottom = max(0, min(h_int, int((issue.channel + 1) * lh - vscroll_px)))
        return (top, bottom) if bottom > top else (0, 0)
    if mode == "spectrogram" and axis_max > axis_min:
        def edge(hz, fallback):
            if hz is None:
                return fallback
            if linear:
                axis_value = hz
            else:
                axis_value = float(_hz_to_log(hz)) if freq_scale == FREQ_SCALE_LOG else float(_hz_to_mel(hz))
            return max(0, min(h_int, int(height * (axis_max - axis_value) / (axis_max - axis_min))))
        return edge(issue.freq_max_hz, 0), edge(issue.freq_min_hz, h_int)
    return 0, h_int


def _draw_waveform_issue(
    painter: QPainter,
    box: QRect,
    plot_rect: QRect,
    sev_val: str,
) -> None:
    x0, right_edge = plot_rect.x(), plot_rect.x() + plot_rect.width()
    if plot_rect.width() <= 0 or box.x() + box.width() <= x0 or box.x() >= right_edge:
        return
    # Clamp coordinates to avoid extreme integer values at deep sample zoom.
    left = max(x0 - 2, box.x())
    right = min(right_edge + 2, box.x() + box.width())
    clamped_w = max(2, right - left)
    fill = _SEVERITY_OVERLAY.get(sev_val, QColor(255, 255, 255, 30))
    border = _SEVERITY_BORDER.get(sev_val, QColor(255, 255, 255, 60))
    painter.fillRect(left, box.y(), clamped_w, box.height(), fill)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(border, 1))
    painter.drawRect(left, box.y(), clamped_w, box.height())


def _spec_colors_for_issue(sev_val: str, intensity: float | None) -> tuple[QColor, QColor]:
    base_fill = _SPEC_SEVERITY_FILL.get(sev_val, QColor(255, 255, 255, 20))
    base_stroke = _SPEC_SEVERITY_STROKE.get(sev_val, QColor(245, 245, 245, 240))
    if intensity is None:
        return base_fill, base_stroke
    t = max(0.0, min(1.0, float(intensity)))
    fill = QColor(base_fill)
    stroke = QColor(base_stroke)
    if sev_val == "attention":
        # Smooth warmth ramp: amber (#ffd240) -> warm coral (#ff6e30) at high intensity.
        g = int(round(210 - t * 100))
        b = int(round(64 - t * 16))
        stroke = QColor(255, g, b, 248)
        fill = QColor(255, g, b, int(round(24 + t * 30)))
    else:
        fill.setAlpha(int(round(22 + t * 28)))
    return fill, stroke


def _draw_inline_pill(
    painter: QPainter, vis_rect: QRectF, badge_text: str, stroke: QColor
) -> QRectF | None:
    if vis_rect.width() < _PILL_MIN_WIDTH_PX or vis_rect.height() < _PILL_MIN_HEIGHT_PX:
        return None
    pt_size = 7 if vis_rect.height() >= 17.0 else 6
    font = QFont("Consolas", pt_size, QFont.Weight.Bold)
    painter.setFont(font)
    fm = painter.fontMetrics()
    tw = fm.horizontalAdvance(badge_text)
    pw = min(vis_rect.width() - 4.0, float(tw + 8))
    ph = min(vis_rect.height() - 2.0, float(max(11, fm.height() + 2)))
    if pw < 20.0 or ph < 10.0:
        return None
    px = vis_rect.center().x() - pw / 2.0
    py = vis_rect.center().y() - ph / 2.0
    pill_rect = QRectF(px, py, pw, ph)
    painter.setBrush(_PILL_BG)
    painter.setPen(QPen(stroke, 1.0))
    painter.drawRoundedRect(pill_rect, 2.5, 2.5)
    painter.setPen(stroke)
    painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, badge_text)
    return pill_rect


def _draw_floating_pills(
    painter: QPainter,
    candidates: list[_FloatingPillCandidate],
    plot_rect: QRect,
    occupied: list[QRectF],
) -> None:
    """Place severity-prioritized non-overlapping floating loss pills above narrow 2D boxes."""
    if not candidates or plot_rect.width() < 32 or plot_rect.height() < 18:
        return
    ordered = sorted(
        candidates,
        key=lambda c: (-c.severity_rank, -c.intensity, -c.box_rect.width(), c.box_rect.left()),
    )
    font = QFont("Consolas", 7, QFont.Weight.Bold)
    painter.setFont(font)
    fm = painter.fontMetrics()
    ph = float(max(13, fm.height() + 2))
    plot_f = QRectF(plot_rect)

    for cand in ordered:
        pw = float(fm.horizontalAdvance(cand.badge_text) + 8)
        if pw > plot_f.width() - 4.0:
            continue
        px = max(
            plot_f.left() + 2.0,
            min(cand.box_rect.center().x() - pw / 2.0, plot_f.right() - pw - 2.0),
        )
        above_y = cand.box_rect.top() - _FLOATING_PILL_GAP_PX - ph
        below_y = cand.box_rect.bottom() + _FLOATING_PILL_GAP_PX
        # Flip below box when anchored near top plot edge (< ~24 px clearance).
        if above_y >= plot_f.top() + 2.0:
            py = above_y
        elif below_y + ph <= plot_f.bottom() - 2.0:
            py = below_y
        else:
            py = max(plot_f.top() + 2.0, min(above_y, plot_f.bottom() - ph - 2.0))
        pill_rect = QRectF(px, py, pw, ph)
        guard_rect = pill_rect.adjusted(
            -_FLOATING_PILL_PAD_X, -_FLOATING_PILL_PAD_Y, _FLOATING_PILL_PAD_X, _FLOATING_PILL_PAD_Y
        )
        if any(guard_rect.intersects(used) for used in occupied):
            continue
        painter.setBrush(_PILL_BG)
        painter.setPen(QPen(cand.stroke, 1.0))
        painter.drawRoundedRect(pill_rect, 2.5, 2.5)
        painter.setPen(cand.stroke)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, cand.badge_text)
        occupied.append(pill_rect)


def _draw_spectrogram_issue(
    painter: QPainter,
    box: QRect,
    plot_rect: QRect,
    sev_val: str,
    *,
    badge_text: str | None = None,
    intensity: float | None = None,
    occupied_pills: list[QRectF] | None = None,
    floating_candidates: list[_FloatingPillCandidate] | None = None,
) -> None:
    """Paint a high-contrast cased (dark-keyline + bright semantic stroke) region over a spectrogram."""
    x0, draw_w, h_int = plot_rect.x(), plot_rect.width(), max(1, plot_rect.height())
    rx, ry, rw, rh = box.x(), box.y(), box.width(), box.height()
    if draw_w <= 0 or rx + rw <= x0 or rx >= x0 + draw_w:
        return
    fill, stroke = _spec_colors_for_issue(sev_val, intensity)
    top_f = 1.5 if ry <= 0 else (ry + 0.5)
    bot_f = (h_int - 1.5) if (ry + rh) >= h_int else (ry + rh - 0.5)
    if bot_f <= top_f:
        mid = max(1.5, min(h_int - 1.5, ry + rh / 2.0))
        top_f, bot_f = mid - 0.5, mid + 0.5

    if rw <= 4:
        cx = max(x0 + 2.0, min(x0 + draw_w - 2.0, rx + rw / 2.0))
        v_top = 0.0 if ry <= 0 else float(ry)
        v_bot = float(h_int) if (ry + rh) >= h_int else float(ry + rh)
        line = QLineF(cx, v_top, cx, max(v_top + 1.0, v_bot))
        painter.setPen(QPen(_SPEC_KEYLINE, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        painter.drawLine(line)
        painter.setPen(QPen(stroke, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        painter.drawLine(line)
        if badge_text and floating_candidates is not None:
            floating_candidates.append(_FloatingPillCandidate(
                box_rect=QRectF(cx - 2.0, v_top, 4.0, max(2.0, v_bot - v_top)),
                badge_text=badge_text,
                stroke=stroke,
                severity_rank=_SEVERITY_RANK.get(sev_val, 0),
                intensity=float(intensity) if intensity is not None else 0.0,
            ))
        return

    right_edge = x0 + draw_w
    left_f = (x0 + 1.5) if rx == x0 else max(x0 - 4.0, rx + 0.5)
    right_f = (right_edge - 1.5) if (rx + rw) == right_edge else min(right_edge + 4.0, rx + rw - 0.5)
    rect_f = QRectF(left_f, top_f, max(1.0, right_f - left_f), bot_f - top_f)
    painter.fillRect(rect_f, fill)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    key_pen = QPen(_SPEC_KEYLINE, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin)
    stroke_pen = QPen(stroke, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin)
    painter.setPen(key_pen)
    painter.drawRect(rect_f)
    painter.setPen(stroke_pen)
    painter.drawRect(rect_f)
    if badge_text:
        vis_rect = rect_f.intersected(QRectF(plot_rect))
        drawn = _draw_inline_pill(painter, vis_rect, badge_text, stroke)
        if drawn is not None:
            if occupied_pills is not None:
                occupied_pills.append(drawn)
        elif floating_candidates is not None and not vis_rect.isEmpty():
            floating_candidates.append(_FloatingPillCandidate(
                box_rect=vis_rect,
                badge_text=badge_text,
                stroke=stroke,
                severity_rank=_SEVERITY_RANK.get(sev_val, 0),
                intensity=float(intensity) if intensity is not None else 0.0,
            ))


def draw_issue_overlays(
    painter: QPainter,
    x0: int,
    draw_w: int,
    draw_h: float,
    view_start: int,
    view_end: int,
    total_samples: int,
    issues: list,
    enabled_overlays: set,
    display_mode: str,
    num_channels: int,
    mel_view_min: float,
    mel_view_max: float,
    linear_frequency: bool = False,
    *,
    freq_scale: str = "mel",
    vscroll_px: int = 0,
    lane_height: float | None = None,
):  # pylint: disable=too-many-positional-arguments
    """Draw detector issue overlays.  Works in both waveform and spectrogram modes."""
    if not issues or not enabled_overlays:
        return

    view_len = view_end - view_start
    if view_len <= 0 or total_samples <= 0:
        return

    def _sample_to_x(sample: int) -> int:
        return x0 + int((sample - view_start) / view_len * draw_w)

    is_spec = display_mode == "spectrogram"
    plot_rect = QRect(x0, 0, max(0, draw_w), max(0, int(draw_h)))
    occupied_pills: list[QRectF] = []
    floating_candidates: list[_FloatingPillCandidate] = []
    painter.save()
    painter.setClipRect(plot_rect, Qt.ClipOperation.IntersectClip)
    try:
        for issue in issues:
            if issue.label not in enabled_overlays:
                continue
            sev_val = issue.severity.value if hasattr(issue.severity, "value") else str(issue.severity)
            ix1 = _sample_to_x(issue.sample_start)
            ix2 = _sample_to_x(issue.sample_end + 1) if issue.sample_end is not None else ix1
            rx, rw = ix1, max(ix2 - ix1, 2)
            ry, bottom = issue_y_bounds(
                issue, draw_h, display_mode, num_channels,
                mel_view_min, mel_view_max, linear_frequency,
                freq_scale=freq_scale, vscroll_px=vscroll_px, lane_height=lane_height,
            )
            rh = bottom - ry
            if rh <= 0:
                continue
            if is_spec:
                _draw_spectrogram_issue(
                    painter, QRect(rx, ry, rw, rh), plot_rect, sev_val,
                    badge_text=getattr(issue, "badge_text", None),
                    intensity=getattr(issue, "intensity", None),
                    occupied_pills=occupied_pills, floating_candidates=floating_candidates,
                )
            else:
                _draw_waveform_issue(painter, QRect(rx, ry, rw, rh), plot_rect, sev_val)
        if is_spec and floating_candidates:
            _draw_floating_pills(painter, floating_candidates, plot_rect, occupied_pills)
    finally:
        painter.restore()


_NICE_TIME_INTERVALS = (
    0.001, 0.002, 0.005,
    0.01, 0.02, 0.05,
    0.1, 0.2, 0.5,
    1, 2, 5, 10, 15, 30,
    60, 120, 300, 600, 1800, 3600,
)
_MIN_TIME_TICK_PX = 60


def _format_time_tick(t: float, interval: float) -> str:
    m = int(t) // 60
    if interval >= 1.0:
        return f"{m}:{int(t) % 60:02d}"
    s = t - m * 60
    if interval >= 0.1:
        return f"{m}:{s:04.1f}"
    if interval >= 0.01:
        return f"{m}:{s:05.2f}"
    return f"{m}:{s:06.3f}"


def draw_time_scale(
    painter: QPainter,
    x0: int,
    draw_w: int,
    draw_h: float,
    view_start: int,
    view_end: int,
    samplerate: int,
):  # pylint: disable=too-many-positional-arguments
    """Draw horizontal time axis with adaptive tick labels below the waveform."""
    if samplerate <= 0 or draw_w <= 0:
        return

    view_start_sec = view_start / samplerate
    view_end_sec = view_end / samplerate
    visible_dur = view_end_sec - view_start_sec
    if visible_dur <= 0:
        return

    interval = next(
        (ni for ni in _NICE_TIME_INTERVALS if ni / visible_dur * draw_w >= _MIN_TIME_TICK_PX),
        _NICE_TIME_INTERVALS[-1],
    )

    painter.setFont(QFont("Consolas", 7))
    fm = painter.fontMetrics()
    tick_pen = QPen(QColor(COLORS["dim"]), 1)
    grid_color = QColor(COLORS["accent"])
    grid_color.setAlpha(25)
    grid_pen = QPen(grid_color, 1, Qt.PenStyle.DotLine)

    first_tick = (int(view_start_sec / interval) + 1) * interval
    if abs(view_start_sec / interval - round(view_start_sec / interval)) < 1e-9:
        first_tick = round(view_start_sec / interval) * interval

    t = first_tick
    bottom_y = int(draw_h)
    while t <= view_end_sec + interval * 0.01:
        px = x0 + int((t - view_start_sec) / visible_dur * draw_w)
        if x0 <= px <= x0 + draw_w:
            painter.setPen(grid_pen)
            painter.drawLine(px, 0, px, bottom_y)
            painter.setPen(tick_pen)
            painter.drawLine(px, bottom_y, px, bottom_y + 4)
            label = _format_time_tick(t, interval)
            lx = px - fm.horizontalAdvance(label) // 2
            painter.drawText(int(lx), int(bottom_y + 4 + fm.ascent()), label)
        t += interval
