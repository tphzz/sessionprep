"""Spectrogram renderer: mel image, frequency scale, freq zoom, recompute worker."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen
from shiboken6 import isValid

from sessionpreplib.audio_utils import (
    DEFAULT_FREQ_SCALE,
    FREQ_SCALE_LOG,
    VALID_FREQ_SCALES,
    hz_to_log_scalar as _hz_to_log_scalar,
    hz_to_mel_scalar as _hz_to_mel_scalar,
    log_to_hz_scalar as _log_to_hz_scalar,
    mel_to_hz_scalar as _mel_to_hz_scalar,
)
from sessionpreplib.mix_bands import (
    MIX_BAND_CROSSOVERS,
    MIX_BANDS,
    MixBandState,
)
from ..theme import COLORS
from .constants import (
    SPEC_DB_FLOOR as _SPEC_DB_FLOOR,
    SPEC_F_MAX as _SPEC_F_MAX,
    SPEC_F_MIN as _SPEC_F_MIN,
    SPEC_N_FFT as _SPEC_N_FFT,
    SPECTROGRAM_COLORMAP_CONTROLS,
)

if TYPE_CHECKING:
    import numpy as np
    from .compute import SpectrogramRecomputeWorker

MIX_BAND_GUTTER_WIDTH = 124
_MIX_BAND_GUTTER_MIN_WIDGET_W = 480
_MIX_BAND_GUTTER_MIN_PLOT_H = 200
_GUTTER_BTN_SIZE = 18.0
_GUTTER_BTN_GAP = 4.0
_GUTTER_BTN_RIGHT_INSET = 6.0
_STREAM_PILL_MIN_PENDING_W = 260
_LOG_TICKS = (20, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 12000, 20000, 40000, 80000)
_MEL_TICKS = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000, 80000)


@dataclass(frozen=True, slots=True)
class GutterBandRowGeometry:
    """Pixel geometry for one interactive band row inside the 124 px right gutter."""

    band_index: int
    y_top: int
    y_bot: int
    solo_rect: QRectF
    mute_rect: QRectF


@dataclass
class SpecRenderCtx:
    """All data SpectrogramRenderer needs — snapshot from WaveformWidget."""
    x0: int
    draw_w: int
    draw_h: int
    view_start: int
    view_end: int
    total_samples: int
    samplerate: int
    gutter_width: int = 0


def _hz_to_mel(hz):
    if isinstance(hz, (int, float)):
        return _hz_to_mel_scalar(hz)
    from .compute import _hz_to_mel as _arr_hz_to_mel

    return _arr_hz_to_mel(hz)


def _mel_to_hz(val):
    if isinstance(val, (int, float)):
        return _mel_to_hz_scalar(val)
    from .compute import _mel_to_hz as _arr_mel_to_hz

    return _arr_mel_to_hz(val)


def _hz_to_log(hz):
    if isinstance(hz, (int, float)):
        return _hz_to_log_scalar(hz)
    from .compute import _hz_to_log as _arr_hz_to_log

    return _arr_hz_to_log(hz)


def _log_to_hz(val):
    if isinstance(val, (int, float)):
        return _log_to_hz_scalar(val)
    from .compute import _log_to_hz as _arr_log_to_hz

    return _arr_log_to_hz(val)


def _peak_pixels(values, centers, edges, axis):
    """Hold the maximum of every source cell intersecting each pixel interval."""
    import numpy as np

    boundaries = (centers[:-1] + centers[1:]) / 2
    first = np.searchsorted(boundaries, edges[:-1], side="right")
    last = np.searchsorted(boundaries, edges[1:], side="left")
    values = np.moveaxis(values, axis, 0)
    # A pixel edge can bisect a cell. Include that cell on both sides;
    # repeated start indices naturally extend a cell when zooming in.
    reduced = np.maximum.reduceat(values[:last[-1] + 1], first, axis=0)
    np.maximum(reduced, values[last], out=reduced)
    return np.moveaxis(reduced, 0, axis)


class SpectrogramRenderer:
    """Renders the mel spectrogram image, frequency scale, and frequency guide.

    Owns all spectrogram-specific state: image cache, FFT settings, mel view
    range, and the recompute worker.
    """

    def __init__(self):
        self._spec_db: np.ndarray | None = None
        self._spec_image: QImage | None = None
        self._spec_image_data = None          # prevent GC of numpy buffer
        self._spec_cache_key: tuple = ()
        self._spec_recompute_worker: SpectrogramRecomputeWorker | None = None
        self._spec_n_fft: int = _SPEC_N_FFT
        self._spec_window: str = "hann"
        self._spec_db_floor: float = _SPEC_DB_FLOOR
        self._spec_db_ceil: float = 0.0
        self._colormap: str = "magma"
        self._freq_scale: str = DEFAULT_FREQ_SCALE
        self._data_freq_scale: str = DEFAULT_FREQ_SCALE
        self._mel_view_min: float = float(self._scale_hz_to_axis(_SPEC_F_MIN, self._freq_scale))
        self._mel_view_max: float = float(self._scale_hz_to_axis(_SPEC_F_MAX, self._freq_scale))
        self._on_done_callback = None
        self._on_progress_callback = None
        self.band = "full"
        self._native_range = False
        self._frequencies = None
        self._column_times = None
        self._gutter_active: bool = False
        self._streaming_fraction: float | None = None

    @property
    def has_data(self) -> bool:
        return self._spec_db is not None

    @property
    def streaming_fraction(self) -> float | None:
        return self._streaming_fraction

    @staticmethod
    def _scale_hz_to_axis(hz, scale: str):
        return _hz_to_log(hz) if scale == FREQ_SCALE_LOG else _hz_to_mel(hz)

    @staticmethod
    def _scale_axis_to_hz(val, scale: str):
        return _log_to_hz(val) if scale == FREQ_SCALE_LOG else _mel_to_hz(val)

    @property
    def freq_scale(self) -> str:
        return self._freq_scale

    def _cancel_recompute_worker(self, *, notify_clear: bool = True) -> None:
        worker = self._spec_recompute_worker
        was_active = worker is not None or self._streaming_fraction is not None
        self._spec_recompute_worker = None
        self._streaming_fraction = None
        if worker is not None and isValid(worker):
            worker.cancel()
            try:
                worker.completed.disconnect()
            except RuntimeError:
                pass
            try:
                worker.spectrogram_progress.disconnect()
            except RuntimeError:
                pass
        if notify_clear and was_active and self._on_progress_callback is not None:
            self._on_progress_callback(None)

    def set_freq_scale(self, scale: str, samplerate: int = 44100) -> bool:
        """Switch full-range frequency scale ('log' | 'mel'), preserving visible Hz zoom."""
        if scale not in VALID_FREQ_SCALES or scale == self._freq_scale:
            return False
        if self.band == "full":
            self._cancel_recompute_worker()
            hz_lo = float(self._scale_axis_to_hz(self._mel_view_min, self._freq_scale))
            hz_hi = float(self._scale_axis_to_hz(self._mel_view_max, self._freq_scale))
            self._freq_scale = scale
            full_min, full_max = self._axis_bounds(samplerate)
            self._mel_view_min = max(full_min, float(self._scale_hz_to_axis(hz_lo, scale)))
            self._mel_view_max = min(full_max, float(self._scale_hz_to_axis(hz_hi, scale)))
            if self._mel_view_max <= self._mel_view_min:
                self._mel_view_min, self._mel_view_max = full_min, full_max
        else:
            self._freq_scale = scale
        self._spec_image = None
        self._spec_cache_key = ()
        return True

    def hz_to_axis(self, frequency):
        if self.band != "full":
            return frequency
        return self._scale_hz_to_axis(frequency, self._freq_scale)

    # ── Public API ──────────────────────────────────────────────────────────

    def reset(self, samplerate: int = 44100):
        """Clear spec data on track unload.  Resets mel view to full range."""
        self._cancel_recompute_worker()
        self._spec_db = None
        self._spec_image = None
        self._spec_image_data = None
        self._spec_cache_key = ()
        self.band = "full"
        self._native_range = False
        self._frequencies = None
        self._column_times = None
        self._streaming_fraction = None
        self._data_freq_scale = self._freq_scale
        self._mel_view_min = float(self._scale_hz_to_axis(_SPEC_F_MIN, self._freq_scale))
        self._mel_view_max = float(self._scale_hz_to_axis(min(_SPEC_F_MAX, samplerate / 2.0), self._freq_scale))

    def set_spec_data(self, spec_db, *, freq_scale: str | None = None):
        """Set new spectrogram data and invalidate image cache."""
        if spec_db is None:
            self._cancel_recompute_worker()
        self._spec_db = spec_db
        self._streaming_fraction = None
        if freq_scale in VALID_FREQ_SCALES:
            self._data_freq_scale = str(freq_scale)
        self._spec_image = None
        self._spec_image_data = None
        self._spec_cache_key = ()

    def set_streaming_data(self, spec_db: np.ndarray, meta: dict, fraction: float, *, preserve_view: bool = False) -> None:
        """Apply a progressive left-to-right spectrogram snapshot during background rendering."""
        band = str(meta.get("inspection_band", "full"))
        native = bool(meta.get("native_range", False))
        same = preserve_view and self.band == band and self._native_range == native
        self.band = band
        self._native_range = native
        self._frequencies = meta.get("spec_freq")
        self._column_times = meta.get("spec_times")
        if meta.get("spec_freq_scale") in VALID_FREQ_SCALES:
            self._data_freq_scale = str(meta["spec_freq_scale"])
        if not same and meta.get("samplerate"):
            self.reset_freq_view(int(meta["samplerate"]))
        self._spec_db = spec_db
        self._streaming_fraction = max(0.0, min(1.0, float(fraction)))
        self._spec_image = None
        self._spec_image_data = None
        self._spec_cache_key = ()

    def set_inspection(self, result, preserve=False):
        band = result.get("inspection_band", "full")
        same = preserve and self.band == band and self._native_range
        self.band = band
        self._native_range = True
        self._frequencies = result.get("spec_freq")
        self._column_times = result.get("spec_times")
        if result.get("spec_freq_scale") in VALID_FREQ_SCALES:
            self._data_freq_scale = str(result["spec_freq_scale"])
        if not same:
            self.reset_freq_view(result["samplerate"])
        self.set_spec_data(result.get("spec_db"))

    def _axis_bounds(self, samplerate):
        if self.band != "full" and self._frequencies is not None:
            return float(self._frequencies[0]), float(self._frequencies[-1])
        upper = samplerate / 2 if self._native_range else min(_SPEC_F_MAX, samplerate / 2)
        return float(self._scale_hz_to_axis(_SPEC_F_MIN, self._freq_scale)), float(
            self._scale_hz_to_axis(upper, self._freq_scale)
        )

    def hz_for_axis(self, value):
        return float(self._scale_axis_to_hz(value, self._freq_scale)) if self.band == "full" else value

    def _band_label(self, frequency):
        return f"{frequency / 1000:.4g} kHz" if self.band == "high" else f"{frequency:.3g} Hz"

    def axis_margin(self):
        if self.band == "full":
            return 0
        fm = QFontMetrics(QFont("Consolas", 7))
        return max(fm.horizontalAdvance(self._band_label(hz)) for hz in
                   (self._mel_view_min, self._mel_view_max, (self._mel_view_min + self._mel_view_max) / 2)) + 7

    def invalidate(self):
        """Force image rebuild on next paint (e.g. resize)."""
        self._spec_image = None
        self._spec_image_data = None
        self._spec_cache_key = ()

    def paint(self, painter: QPainter, ctx: SpecRenderCtx):
        """Paint spectrogram image and frequency scale."""
        if self._spec_db is None:
            painter.setPen(QPen(QColor(COLORS["dim"])))
            painter.drawText(ctx.x0, int(ctx.draw_h / 2),
                             "Spectrogram not available (audio too short)")
            return
        cache_key = (ctx.view_start, ctx.view_end, ctx.draw_w,
                     int(ctx.draw_h), self._colormap, self._freq_scale,
                     self._mel_view_min, self._mel_view_max,
                     self._spec_db_floor, self._spec_db_ceil,
                     self._streaming_fraction)
        if self._spec_cache_key != cache_key or self._spec_image is None:
            self._build_spec_image(ctx)
            self._spec_cache_key = cache_key
        if self._spec_image is not None:
            painter.drawImage(ctx.x0, 0, self._spec_image)
        if self._streaming_fraction is not None and 0.0 <= self._streaming_fraction < 1.0:
            self._draw_streaming_overlay(painter, ctx, self._streaming_fraction)
        self._draw_freq_scale(painter, ctx)

    def _draw_streaming_overlay(self, painter: QPainter, ctx: SpecRenderCtx, fraction: float) -> None:
        if ctx.total_samples <= 0 or ctx.draw_w <= 0 or ctx.draw_h <= 0:
            return
        done_sample = int(round(fraction * ctx.total_samples))
        view_len = max(1, ctx.view_end - ctx.view_start)
        sweep_x = ctx.x0 + int(round((done_sample - ctx.view_start) / view_len * ctx.draw_w))
        clamped_x = max(ctx.x0, min(ctx.x0 + ctx.draw_w, sweep_x))
        if ctx.x0 < clamped_x < ctx.x0 + ctx.draw_w:
            painter.setPen(QPen(QColor("#4499ff"), 1))
            painter.drawLine(clamped_x, 0, clamped_x, ctx.draw_h)
        pending_w = (ctx.x0 + ctx.draw_w) - clamped_x
        if pending_w < _STREAM_PILL_MIN_PENDING_W:
            return
        pct = max(0, min(99, int(round(fraction * 100))))
        text = f"\u25cf Rendering spectrogram\u2026 {pct}%"
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        fm = painter.fontMetrics()
        pw = fm.horizontalAdvance(text) + 20
        ph = max(22, fm.height() + 8)
        px = clamped_x + (pending_w - pw) / 2.0
        py = (ctx.draw_h - ph) / 2.0
        pill = QRectF(px, py, float(pw), float(ph))
        painter.setBrush(QColor(24, 28, 34, 232))
        painter.setPen(QPen(QColor("#35608a"), 1))
        painter.drawRoundedRect(pill, 4.0, 4.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor("#a6d4ff"))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

    def is_freq_unzoomed(self, samplerate: int) -> bool:
        """Return True when the vertical frequency axis spans the full unzoomed range."""
        if samplerate <= 0:
            return True
        full_min, full_max = self._axis_bounds(samplerate)
        return (
            abs(self._mel_view_min - full_min) <= 1e-5
            and abs(self._mel_view_max - full_max) <= 1e-5
        )

    def _min_gutter_row_height(self, plot_h: int) -> int:
        """Return the shortest visible band row height in pixels for *plot_h*."""
        min_bh: int | None = None
        for band in MIX_BANDS:
            bh = self._freq_to_y(band.low_hz, plot_h) - self._freq_to_y(band.high_hz, plot_h)
            if bh <= 1:
                continue
            min_bh = bh if min_bh is None else min(min_bh, bh)
        return min_bh or 0

    def is_interactive_gutter_eligible(
        self, widget_w: int, plot_h: int, samplerate: int, *, show_gutter: bool
    ) -> bool:
        """Interactive 124 px right gutter requires loaded unzoomed Log full-range >= 480×200 px."""
        if (
            not show_gutter
            or self._spec_db is None
            or self.band != "full"
            or self._freq_scale != FREQ_SCALE_LOG
            or not self.is_freq_unzoomed(samplerate)
            or int(widget_w) < _MIX_BAND_GUTTER_MIN_WIDGET_W
            or int(plot_h) < _MIX_BAND_GUTTER_MIN_PLOT_H
        ):
            return False
        return self._min_gutter_row_height(int(plot_h)) >= _GUTTER_BTN_SIZE

    def gutter_width(
        self, widget_w: int, plot_h: int = _MIX_BAND_GUTTER_MIN_PLOT_H,
        samplerate: int = 44100, *, show_gutter: bool,
    ) -> int:
        """Return reserved right-hand interactive Mix-Band Gutter width when eligible."""
        if self.is_interactive_gutter_eligible(widget_w, plot_h, samplerate, show_gutter=show_gutter):
            return MIX_BAND_GUTTER_WIDTH
        return 0

    def draw_freq_guide(self, painter: QPainter, ctx: SpecRenderCtx, my: float):
        """Draw frequency readout at mouse position (called from paintEvent)."""
        if self._spec_db is None or ctx.draw_h <= 0:
            return
        mel_range = self._mel_view_max - self._mel_view_min
        if mel_range <= 0:
            return
        frac = max(0.0, min(1.0 - my / ctx.draw_h, 1.0))
        freq = self.hz_for_axis(self._mel_view_min + frac * mel_range)
        freq_label = f"{freq / 1000:.1f} kHz" if freq >= 1000 else f"{freq:.0f} Hz"
        painter.setFont(QFont("Consolas", 7))
        label_color = QColor(180, 180, 180, 120)
        painter.setPen(label_color)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(freq_label)
        label_y = int(my) + fm.ascent() // 2
        painter.drawText(ctx.x0 + 4, label_y, freq_label)
        # When ctx.gutter_width > 0, ctx.draw_w already stops at the left edge of the gutter.
        inset = MIX_BAND_GUTTER_WIDTH + 4 if (self._gutter_active and ctx.gutter_width == 0) else 0
        right_edge = ctx.x0 + ctx.draw_w - inset
        painter.drawText(right_edge - tw - 4, label_y, freq_label)

    def _freq_to_y(self, hz: float, draw_h: int) -> int:
        axis_min, axis_max = self._mel_view_min, self._mel_view_max
        span = axis_max - axis_min
        if span <= 0.0 or draw_h <= 0:
            return 0
        if math.isinf(hz):
            return 0
        if hz <= 0.0:
            return draw_h
        val = float(self.hz_to_axis(hz))
        frac = (val - axis_min) / span
        return max(0, min(draw_h, int(round(draw_h * (1.0 - frac)))))

    def gutter_rows(self, gx: int, gw: int, draw_h: int) -> tuple[GutterBandRowGeometry, ...]:
        """Compute unified row and S/M button hit-test rects for all 8 mix bands."""
        rows: list[GutterBandRowGeometry] = []
        mute_x = gx + gw - _GUTTER_BTN_RIGHT_INSET - _GUTTER_BTN_SIZE
        solo_x = mute_x - _GUTTER_BTN_GAP - _GUTTER_BTN_SIZE
        for band in MIX_BANDS:
            y_top = self._freq_to_y(band.high_hz, draw_h)
            y_bot = self._freq_to_y(band.low_hz, draw_h)
            bh = y_bot - y_top
            if bh <= 1:
                continue
            by = y_top + (bh - _GUTTER_BTN_SIZE) / 2.0
            rows.append(GutterBandRowGeometry(
                band_index=band.index,
                y_top=y_top,
                y_bot=y_bot,
                solo_rect=QRectF(solo_x, by, _GUTTER_BTN_SIZE, _GUTTER_BTN_SIZE),
                mute_rect=QRectF(mute_x, by, _GUTTER_BTN_SIZE, _GUTTER_BTN_SIZE),
            ))
        return tuple(rows)

    def hit_test_gutter(self, x: float, y: float, ctx: SpecRenderCtx) -> tuple[int, str] | None:
        """Return ``(band_index, 'solo' | 'mute' | 'row')`` inside the active right gutter."""
        if ctx.gutter_width <= 0 or ctx.draw_h <= 0:
            return None
        gx = ctx.x0 + ctx.draw_w
        if not (gx <= x < gx + ctx.gutter_width and 0.0 <= y < ctx.draw_h):
            return None
        for row in self.gutter_rows(gx, ctx.gutter_width, ctx.draw_h):
            if row.solo_rect.contains(x, y):
                return (row.band_index, "solo")
            if row.mute_rect.contains(x, y):
                return (row.band_index, "mute")
            if row.y_top <= y < row.y_bot:
                return (row.band_index, "row")
        return None

    def paint_mix_band_overlays(
        self,
        painter: QPainter,
        ctx: SpecRenderCtx,
        state: MixBandState,
        *,
        show_gutter: bool = False,
        hovered_hit: tuple[int, str] | None = None,
    ) -> None:
        """Paint unheard-band dimming veil, crossover dividers, and interactive 124 px gutter."""
        gutter_on = ctx.gutter_width > 0 and self.band == "full" and show_gutter
        self._gutter_active = gutter_on
        if self._spec_db is None or ctx.draw_h <= 0 or ctx.draw_w <= 0:
            return
        if not state.has_override and not gutter_on:
            return

        painter.save()
        clip_w = ctx.draw_w + (ctx.gutter_width if gutter_on else 0)
        painter.setClipRect(ctx.x0, 0, clip_w, ctx.draw_h)
        if state.has_override:
            veil = QColor(10, 12, 16, 155)
            for band in MIX_BANDS:
                if state.is_audible(band.index):
                    continue
                y_top = self._freq_to_y(band.high_hz, ctx.draw_h)
                y_bot = self._freq_to_y(band.low_hz, ctx.draw_h)
                if y_bot > y_top:
                    painter.fillRect(ctx.x0, y_top, ctx.draw_w, y_bot - y_top, veil)

        axis_min, axis_max = self._mel_view_min, self._mel_view_max
        for idx, fc in enumerate(MIX_BAND_CROSSOVERS):
            val = float(self.hz_to_axis(fc))
            if not (axis_min < val < axis_max):
                continue
            y = self._freq_to_y(fc, ctx.draw_h)
            boundary_active = state.has_override and (state.is_audible(idx) != state.is_audible(idx + 1))
            color = QColor(68, 153, 255, 195) if boundary_active else QColor(255, 255, 255, 36)
            style = Qt.PenStyle.SolidLine if boundary_active else Qt.PenStyle.DotLine
            painter.setPen(QPen(color, 1, style))
            painter.drawLine(ctx.x0, y, ctx.x0 + ctx.draw_w, y)

        if gutter_on:
            gx = ctx.x0 + ctx.draw_w
            self._paint_mix_band_gutter(painter, gx, ctx.gutter_width, ctx.draw_h, state, hovered_hit)
        painter.restore()

    @staticmethod
    def _paint_gutter_button(
        painter: QPainter,
        rect: QRectF,
        tag: str,
        *,
        active: bool,
        hovered: bool,
        audible: bool,
    ) -> None:
        if active and tag == "S":
            bg, border, fg = QColor("#2a6db5"), QColor("#5caeff"), QColor("#ffffff")
        elif active and tag == "M":
            bg, border, fg = QColor("#9e2f2f"), QColor("#ff6b6b"), QColor("#ffffff")
        elif hovered:
            bg, border, fg = QColor("#3d414a"), QColor("#6b7280"), QColor("#ffffff")
        elif audible:
            bg, border, fg = QColor("#2e3137"), QColor("#454952"), QColor("#cccccc")
        else:
            bg, border, fg = QColor("#222429"), QColor("#353840"), QColor("#6e737c")
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, 2.5, 2.5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        painter.setPen(fg)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, tag)

    def _paint_mix_band_gutter(
        self,
        painter: QPainter,
        gx: int,
        gw: int,
        draw_h: int,
        state: MixBandState,
        hovered_hit: tuple[int, str] | None = None,
    ) -> None:
        painter.fillRect(gx, 0, gw, draw_h, QColor(24, 26, 30, 245))
        painter.setPen(QPen(QColor(255, 255, 255, 42), 1))
        painter.drawLine(gx, 0, gx, draw_h)

        label_font = QFont("Consolas", 7, QFont.Weight.Bold)
        for row in self.gutter_rows(gx, gw, draw_h):
            band = MIX_BANDS[row.band_index]
            bh = row.y_bot - row.y_top
            audible = state.is_audible(band.index)
            is_solo = state.is_solo(band.index)
            is_mute = state.is_muted(band.index)
            row_hovered = hovered_hit is not None and hovered_hit[0] == band.index
            accent = QColor(band.accent_hex)
            if is_solo and audible:
                tint = QColor(accent)
                tint.setAlpha(28)
                painter.fillRect(gx + 1, row.y_top, gw - 1, bh, tint)
            elif not audible:
                painter.fillRect(gx + 1, row.y_top, gw - 1, bh, QColor(10, 12, 16, 130))
            elif row_hovered:
                painter.fillRect(gx + 1, row.y_top, gw - 1, bh, QColor(255, 255, 255, 10))
            bar = QColor(accent)
            bar.setAlpha(240 if audible else 55)
            painter.fillRect(gx + 1, row.y_top, 3, bh, bar)
            if row.y_top > 0:
                painter.setPen(QPen(QColor(255, 255, 255, 28), 1))
                painter.drawLine(gx + 1, row.y_top, gx + gw, row.y_top)
            painter.setFont(label_font)
            fm = painter.fontMetrics()
            text_y = row.y_top + (bh + fm.ascent() - fm.descent()) // 2
            txt_col = QColor(accent if audible else "#6a6f78")
            if not audible:
                txt_col.setAlpha(165)
            painter.setPen(txt_col)
            painter.drawText(gx + 7, text_y, band.short_name)
            self._paint_gutter_button(
                painter,
                row.solo_rect,
                "S",
                active=is_solo,
                hovered=(hovered_hit == (band.index, "solo")),
                audible=audible,
            )
            self._paint_gutter_button(
                painter,
                row.mute_rect,
                "M",
                active=is_mute,
                hovered=(hovered_hit == (band.index, "mute")),
                audible=audible,
            )

    def freq_zoom(self, factor: float, anchor_mel: float | None,
                  samplerate: int = 44100):
        """Zoom the mel frequency range by factor around anchor_mel."""
        mel_range = self._mel_view_max - self._mel_view_min
        mel_full_min, mel_full_max = self._axis_bounds(samplerate)
        if anchor_mel is not None:
            anchor = max(self._mel_view_min, min(anchor_mel, self._mel_view_max))
            frac = (anchor - self._mel_view_min) / mel_range if mel_range > 0 else 0.5
        else:
            anchor = (self._mel_view_min + self._mel_view_max) / 2.0
            frac = 0.5
        if self.band == "full" and self._freq_scale == FREQ_SCALE_LOG:
            minimum = 0.25
        else:
            minimum = 1.0 if self.band == "low" else 50.0
        new_range = min(mel_full_max - mel_full_min, max(mel_range * factor, minimum))
        new_min = anchor - frac * new_range
        new_max = anchor + (1.0 - frac) * new_range
        if new_min < mel_full_min:
            new_min = mel_full_min
            new_max = new_min + new_range
        if new_max > mel_full_max:
            new_max = mel_full_max
            new_min = new_max - new_range
        self._mel_view_min = max(new_min, mel_full_min)
        self._mel_view_max = min(new_max, mel_full_max)
        self._spec_image = None
        self._spec_cache_key = ()

    def scroll_freq(self, delta_mel: float, samplerate: int = 44100):
        """Pan the frequency view by delta_mel mels."""
        mel_full_min, mel_full_max = self._axis_bounds(samplerate)
        mel_range = self._mel_view_max - self._mel_view_min
        new_min = self._mel_view_min + delta_mel
        new_max = self._mel_view_max + delta_mel
        if new_min < mel_full_min:
            new_min = mel_full_min
            new_max = new_min + mel_range
        if new_max > mel_full_max:
            new_max = mel_full_max
            new_min = new_max - mel_range
        self._mel_view_min = max(new_min, mel_full_min)
        self._mel_view_max = min(new_max, mel_full_max)
        self._spec_image = None
        self._spec_cache_key = ()

    def reset_freq_view(self, samplerate: int):
        """Reset mel frequency view to full range (used by zoom_fit)."""
        self._mel_view_min, self._mel_view_max = self._axis_bounds(samplerate)
        self._spec_image = None
        self._spec_cache_key = ()

    def recompute(
        self,
        channels: list,
        sr: int,
        *,
        on_done,
        on_progress=None,
        parent=None,
        preserve_existing: bool = False,
    ):
        """Launch background spectrogram recompute.  Calls on_done() when done."""
        self._cancel_recompute_worker(notify_clear=False)
        if not preserve_existing:
            self._spec_db = None
        self._streaming_fraction = 0.0
        self._spec_image = None
        self._spec_cache_key = ()
        self._on_done_callback = on_done
        self._on_progress_callback = on_progress
        from .compute import SpectrogramRecomputeWorker

        worker = SpectrogramRecomputeWorker(
            channels, sr,
            n_fft=self._spec_n_fft, window=self._spec_window,
            freq_scale=self._freq_scale,
            parent=parent,
        )
        worker.spectrogram_progress.connect(
            lambda frac, partial, w=worker: self._on_spec_recompute_progress(frac, partial, w)
        )
        worker.completed.connect(lambda data, w=worker: self._on_spec_recomputed(data, w))
        worker.finished.connect(worker.deleteLater)
        self._spec_recompute_worker = worker
        worker.start()

    def set_colormap(self, name: str):
        if name not in SPECTROGRAM_COLORMAP_CONTROLS:
            return
        self._colormap = name
        self._spec_image = None
        self._spec_cache_key = ()

    def set_n_fft(self, n_fft: int):
        self._spec_n_fft = n_fft

    def set_window(self, window: str):
        self._spec_window = window

    def set_db_floor(self, val: float):
        self._spec_db_floor = val
        self._spec_image = None
        self._spec_cache_key = ()

    def set_db_ceil(self, val: float):
        self._spec_db_ceil = val
        self._spec_image = None
        self._spec_cache_key = ()

    @property
    def mel_view_min(self) -> float:
        return self._mel_view_min

    @property
    def mel_view_max(self) -> float:
        return self._mel_view_max

    @property
    def spec_n_fft(self) -> int:
        return self._spec_n_fft

    @property
    def spec_window(self) -> str:
        return self._spec_window

    # ── Internal helpers ────────────────────────────────────────────────────

    def _on_spec_recompute_progress(
        self, fraction: float, partial_db: np.ndarray, worker: SpectrogramRecomputeWorker | None = None
    ) -> None:
        if worker is not None and worker is not self._spec_recompute_worker:
            return
        computed_scale = getattr(worker, "_freq_scale", self._freq_scale) if worker is not None else self._freq_scale
        if computed_scale != self._freq_scale:
            return
        clamped = max(0.0, min(1.0, float(fraction)))
        if self._streaming_fraction is not None and clamped < self._streaming_fraction:
            return
        self._spec_db = partial_db
        self._native_range = False
        self._frequencies = None
        self._column_times = None
        self._data_freq_scale = computed_scale
        self._streaming_fraction = clamped
        self._spec_image = None
        self._spec_cache_key = ()
        if self._on_progress_callback is not None:
            self._on_progress_callback(self._streaming_fraction)

    def _on_spec_recomputed(self, spec_db, worker: SpectrogramRecomputeWorker | None = None):
        if worker is not None and worker is not self._spec_recompute_worker:
            return
        computed_scale = getattr(worker, "_freq_scale", self._freq_scale) if worker is not None else self._freq_scale
        self._spec_recompute_worker = None
        if computed_scale != self._freq_scale:
            self._streaming_fraction = None
            if self._on_progress_callback is not None:
                self._on_progress_callback(None)
            return
        self._spec_db = spec_db
        self._native_range = False
        self._frequencies = None
        self._column_times = None
        self._data_freq_scale = computed_scale
        self._streaming_fraction = None
        self._spec_image = None
        self._spec_cache_key = ()
        if self._on_progress_callback is not None:
            self._on_progress_callback(None)
        if self._on_done_callback is not None:
            self._on_done_callback()

    def _build_spec_image(self, ctx: SpecRenderCtx):
        """Render the visible portion of the spectrogram to a cached QImage."""
        spec = self._spec_db
        if spec is None or ctx.draw_w <= 0 or ctx.draw_h <= 0:
            self._spec_image = None
            return
        rows, columns = spec.shape
        if not rows or not columns:
            self._spec_image = None
            return
        import numpy as np
        from .compute import SPECTROGRAM_COLORMAPS

        centers = self._column_times
        if centers is None:
            centers = (np.arange(columns) + 0.5) * ctx.total_samples / (columns * ctx.samplerate)
        time_edges = np.linspace(ctx.view_start, ctx.view_end, ctx.draw_w + 1) / ctx.samplerate
        view_spec = _peak_pixels(spec, centers, time_edges, axis=1)
        if self.band != "full" and self._frequencies is not None:
            freq_centers = self._frequencies
        elif self._frequencies is not None and len(self._frequencies) == rows:
            freq_centers = np.asarray(self._scale_hz_to_axis(self._frequencies, self._freq_scale), dtype=np.float64)
        else:
            upper = ctx.samplerate / 2 if self._native_range else min(_SPEC_F_MAX, ctx.samplerate / 2)
            d_min = float(self._scale_hz_to_axis(_SPEC_F_MIN, self._data_freq_scale))
            d_max = float(self._scale_hz_to_axis(upper, self._data_freq_scale))
            data_hz = self._scale_axis_to_hz(np.linspace(d_min, d_max, rows), self._data_freq_scale)
            freq_centers = np.asarray(self._scale_hz_to_axis(data_hz, self._freq_scale), dtype=np.float64)
        freq_edges = np.linspace(self._mel_view_min, self._mel_view_max, ctx.draw_h + 1)
        view_spec = _peak_pixels(view_spec, freq_centers, freq_edges, axis=0)
        db_floor = self._spec_db_floor
        db_ceil = self._spec_db_ceil
        pending_mask = np.isnan(view_spec)
        safe_spec = np.where(pending_mask, db_floor, view_spec)
        norm = np.clip((safe_spec - db_floor) / max(db_ceil - db_floor, 1.0), 0.0, 1.0)
        norm = norm[::-1, :]  # low freq at bottom
        pending_flipped = pending_mask[::-1, :]
        lut = SPECTROGRAM_COLORMAPS.get(self._colormap)
        if lut is None:
            lut = SPECTROGRAM_COLORMAPS.get("magma", np.zeros((256, 4), np.uint8))
        indices = (norm * 255).astype(np.uint8)
        rgba = np.ascontiguousarray(lut[indices])
        if pending_flipped.any():
            rgba[pending_flipped] = (22, 24, 28, 255)
        self._spec_image_data = rgba
        self._spec_image = QImage(rgba.data, ctx.draw_w, ctx.draw_h, rgba.strides[0],
                                  QImage.Format.Format_RGBA8888)

    def _draw_freq_scale(self, painter: QPainter, ctx: SpecRenderCtx):
        """Draw frequency scale on left/right margins for spectrogram mode."""
        if self._spec_db is None or ctx.draw_h <= 0:
            return
        ticks = _LOG_TICKS if self._freq_scale == FREQ_SCALE_LOG else _MEL_TICKS
        _MIN_TICK_SPACING = 20
        mel_min = self._mel_view_min
        mel_max = self._mel_view_max
        mel_range = mel_max - mel_min
        if mel_range <= 0:
            return
        scale_font = QFont("Consolas", 7)
        painter.setFont(scale_font)
        fm = painter.fontMetrics()
        text_h = fm.height()
        label_color = QColor(COLORS["dim"])
        tick_pen = QPen(label_color, 1)
        grid_color = QColor(COLORS["accent"])
        grid_color.setAlpha(35)
        grid_pen = QPen(grid_color, 1, Qt.PenStyle.DotLine)
        used_ys: list[int] = []
        tick_values: list[float] = (
            [mel_min, 0.5 * (mel_min + mel_max), mel_max]
            if self.band != "full"
            else [float(v) for v in ticks if mel_min - 1e-6 <= float(self.hz_to_axis(v)) <= mel_max + 1e-6]
        )
        if self.band == "full" and self._freq_scale == FREQ_SCALE_LOG and len(tick_values) >= 2:
            # Place boundary ticks (e.g. 20 Hz, 20k Hz) first so edge labels stay visible.
            tick_values = [tick_values[0], tick_values[-1], *tick_values[1:-1]]
        for freq in tick_values:
            mel = float(self.hz_to_axis(freq)) if self.band == "full" else freq
            frac = max(0.0, min(1.0, (mel - mel_min) / mel_range))
            y = int(ctx.draw_h * (1.0 - frac))
            if self.band != "full" or self._freq_scale == FREQ_SCALE_LOG:
                y = max(text_h // 2 + 1, min(y, ctx.draw_h - text_h // 2 - 1))
            elif y < text_h or y > ctx.draw_h - text_h:
                continue
            if any(abs(uy - y) < _MIN_TICK_SPACING for uy in used_ys):
                continue
            used_ys.append(y)
            if self.band == "full":
                label = f"{freq / 1000:g}k" if freq >= 1000 else f"{freq:g}"
            else:
                label = self._band_label(freq)
            painter.setPen(grid_pen)
            painter.drawLine(ctx.x0, y, ctx.x0 + ctx.draw_w, y)
            painter.setPen(tick_pen)
            tw = fm.horizontalAdvance(label)
            painter.drawText(ctx.x0 - 5 - tw, y + fm.ascent() // 2, label)
            painter.drawLine(ctx.x0 - 3, y, ctx.x0, y)
            if ctx.gutter_width == 0:
                painter.drawText(ctx.x0 + ctx.draw_w + 5, y + fm.ascent() // 2, label)
                painter.drawLine(ctx.x0 + ctx.draw_w, y, ctx.x0 + ctx.draw_w + 3, y)
