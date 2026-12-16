"""Spectrogram renderer: mel image, frequency scale, freq zoom, recompute worker."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen
from shiboken6 import isValid

from sessionpreplib.mix_bands import (
    MIX_BAND_CROSSOVERS,
    MIX_BANDS,
    MixBandState,
)
from ..theme import COLORS
from .compute import (
    DEFAULT_FREQ_SCALE,
    FREQ_SCALE_LOG,
    SPECTROGRAM_COLORMAPS,
    VALID_FREQ_SCALES,
    SpectrogramRecomputeWorker,
    _SPEC_DB_FLOOR,
    _SPEC_F_MAX,
    _SPEC_F_MIN,
    _SPEC_N_FFT,
    _hz_to_log,
    _hz_to_mel,
    _log_to_hz,
    _mel_to_hz,
)

MIX_BAND_GUTTER_WIDTH = 96
_MIX_BAND_GUTTER_MIN_PLOT_W = 260
_LOG_TICKS = (20, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 12000, 20000, 40000, 80000)
_MEL_TICKS = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000, 80000)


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


def _peak_pixels(values, centers, edges, axis):
    """Hold the maximum of every source cell intersecting each pixel interval."""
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
        self.band = "full"
        self._native_range = False
        self._frequencies = None
        self._column_times = None
        self._gutter_active: bool = False

    @staticmethod
    def _scale_hz_to_axis(hz, scale: str):
        return _hz_to_log(hz) if scale == FREQ_SCALE_LOG else _hz_to_mel(hz)

    @staticmethod
    def _scale_axis_to_hz(val, scale: str):
        return _log_to_hz(val) if scale == FREQ_SCALE_LOG else _mel_to_hz(val)

    @property
    def freq_scale(self) -> str:
        return self._freq_scale

    def _cancel_recompute_worker(self) -> None:
        worker = self._spec_recompute_worker
        self._spec_recompute_worker = None
        if worker is not None and isValid(worker):
            worker.cancel()
            try:
                worker.completed.disconnect()
            except RuntimeError:
                pass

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
        self._data_freq_scale = self._freq_scale
        self._mel_view_min = float(self._scale_hz_to_axis(_SPEC_F_MIN, self._freq_scale))
        self._mel_view_max = float(self._scale_hz_to_axis(min(_SPEC_F_MAX, samplerate / 2.0), self._freq_scale))

    def set_spec_data(self, spec_db, *, freq_scale: str | None = None):
        """Set new spectrogram data and invalidate image cache."""
        self._spec_db = spec_db
        if freq_scale in VALID_FREQ_SCALES:
            self._data_freq_scale = str(freq_scale)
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
                     self._spec_db_floor, self._spec_db_ceil)
        if self._spec_cache_key != cache_key or self._spec_image is None:
            self._build_spec_image(ctx)
            self._spec_cache_key = cache_key
        if self._spec_image is not None:
            painter.drawImage(ctx.x0, 0, self._spec_image)
        self._draw_freq_scale(painter, ctx)

    def gutter_width(self, available_w: int, *, show_gutter: bool) -> int:
        """Return reserved right-hand Mix-Band Gutter width when active in full-range mode."""
        if show_gutter and self.band == "full" and available_w >= _MIX_BAND_GUTTER_MIN_PLOT_W + MIX_BAND_GUTTER_WIDTH:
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

    def paint_mix_band_overlays(
        self,
        painter: QPainter,
        ctx: SpecRenderCtx,
        state: MixBandState,
        *,
        show_gutter: bool = False,
    ) -> None:
        """Paint unheard-band dimming veil, crossover dividers, and read-only right gutter."""
        dedicated_gutter = ctx.gutter_width > 0 and self.band == "full" and show_gutter
        overlay_gutter = (
            not dedicated_gutter
            and bool(show_gutter and self.band == "full" and ctx.draw_w >= _MIX_BAND_GUTTER_MIN_PLOT_W)
        )
        gutter_on = dedicated_gutter or overlay_gutter
        self._gutter_active = gutter_on
        if self._spec_db is None or ctx.draw_h <= 0 or ctx.draw_w <= 0:
            return
        if not state.has_override and not gutter_on:
            return

        painter.save()
        clip_w = ctx.draw_w + (ctx.gutter_width if dedicated_gutter else 0)
        painter.setClipRect(ctx.x0, 0, clip_w, ctx.draw_h)
        veil_w = ctx.draw_w - (MIX_BAND_GUTTER_WIDTH if overlay_gutter else 0)
        if state.has_override and veil_w > 0:
            veil = QColor(10, 12, 16, 155)
            for band in MIX_BANDS:
                if state.is_audible(band.index):
                    continue
                y_top = self._freq_to_y(band.high_hz, ctx.draw_h)
                y_bot = self._freq_to_y(band.low_hz, ctx.draw_h)
                if y_bot > y_top:
                    painter.fillRect(ctx.x0, y_top, veil_w, y_bot - y_top, veil)

        axis_min, axis_max = self._mel_view_min, self._mel_view_max
        for idx, fc in enumerate(MIX_BAND_CROSSOVERS):
            val = float(self.hz_to_axis(fc))
            if not (axis_min < val < axis_max):
                continue
            y = self._freq_to_y(fc, ctx.draw_h)
            boundary_active = state.has_override and (state.is_audible(idx) != state.is_audible(idx + 1))
            color = QColor(255, 255, 255, 115 if boundary_active else 36)
            style = Qt.PenStyle.SolidLine if boundary_active else Qt.PenStyle.DotLine
            painter.setPen(QPen(color, 1, style))
            painter.drawLine(ctx.x0, y, ctx.x0 + max(0, veil_w), y)

        if gutter_on:
            gx = ctx.x0 + ctx.draw_w if dedicated_gutter else (ctx.x0 + ctx.draw_w - MIX_BAND_GUTTER_WIDTH)
            gw = ctx.gutter_width if dedicated_gutter else MIX_BAND_GUTTER_WIDTH
            self._paint_mix_band_gutter(painter, gx, gw, ctx.draw_h, state)
        painter.restore()

    def _paint_mix_band_gutter(
        self, painter: QPainter, gx: int, gw: int, draw_h: int, state: MixBandState
    ) -> None:
        painter.fillRect(gx, 0, gw, draw_h, QColor(18, 20, 24, 240))
        painter.setPen(QPen(QColor(255, 255, 255, 42), 1))
        painter.drawLine(gx, 0, gx, draw_h)

        label_font = QFont("Consolas", 7, QFont.Weight.Bold)
        for band in MIX_BANDS:
            y_top = self._freq_to_y(band.high_hz, draw_h)
            y_bot = self._freq_to_y(band.low_hz, draw_h)
            bh = y_bot - y_top
            if bh <= 1:
                continue
            audible = state.is_audible(band.index)
            accent = QColor(band.accent_hex)
            if state.is_solo(band.index) and audible:
                tint = QColor(accent)
                tint.setAlpha(30)
                painter.fillRect(gx + 1, y_top, gw - 1, bh, tint)
            elif not audible:
                painter.fillRect(gx + 1, y_top, gw - 1, bh, QColor(10, 12, 16, 115))
            bar = QColor(accent)
            bar.setAlpha(240 if audible else 55)
            painter.fillRect(gx + 1, y_top, 3, bh, bar)
            if y_top > 0:
                painter.setPen(QPen(QColor(255, 255, 255, 28), 1))
                painter.drawLine(gx + 1, y_top, gx + gw, y_top)
            if bh >= 12:
                painter.setFont(label_font)
                fm = painter.fontMetrics()
                text_y = y_top + (bh + fm.ascent() - fm.descent()) // 2
                txt_col = QColor(accent if audible else "#6a6f78")
                if not audible:
                    txt_col.setAlpha(150)
                painter.setPen(txt_col)
                painter.drawText(gx + 7, text_y, band.short_name)
                if state.is_muted(band.index) or state.is_solo(band.index):
                    tag = "M" if state.is_muted(band.index) else "S"
                    pill_bg = QColor("#9e2f2f" if tag == "M" else "#2a6db5")
                    pill_border = QColor("#ff6b6b" if tag == "M" else "#5caeff")
                    pill_rect = QRectF(gx + gw - 19.0, y_top + (bh - 14.0) / 2.0, 14.0, 14.0)
                    painter.setBrush(pill_bg)
                    painter.setPen(QPen(pill_border, 1.0))
                    painter.drawRoundedRect(pill_rect, 2.5, 2.5)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
                    painter.setPen(QColor("#ffffff"))
                    painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, tag)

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

    def recompute(self, channels: list, sr: int, *, on_done, parent=None, preserve_existing: bool = False):
        """Launch background spectrogram recompute.  Calls on_done() when done."""
        self._cancel_recompute_worker()
        if not preserve_existing:
            self._spec_db = None
        self._spec_image = None
        self._spec_cache_key = ()
        self._on_done_callback = on_done
        worker = SpectrogramRecomputeWorker(
            channels, sr,
            n_fft=self._spec_n_fft, window=self._spec_window,
            freq_scale=self._freq_scale,
            parent=parent,
        )
        worker.completed.connect(lambda data, w=worker: self._on_spec_recomputed(data, w))
        worker.finished.connect(worker.deleteLater)
        self._spec_recompute_worker = worker
        worker.start()

    def set_colormap(self, name: str):
        if name not in SPECTROGRAM_COLORMAPS:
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

    def _on_spec_recomputed(self, spec_db, worker: SpectrogramRecomputeWorker | None = None):
        if worker is not None and worker is not self._spec_recompute_worker:
            return
        computed_scale = getattr(worker, "_freq_scale", self._freq_scale) if worker is not None else self._freq_scale
        self._spec_recompute_worker = None
        if computed_scale != self._freq_scale:
            return
        self._spec_db = spec_db
        self._native_range = False
        self._frequencies = None
        self._column_times = None
        self._data_freq_scale = computed_scale
        self._spec_image = None
        self._spec_cache_key = ()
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
        norm = np.clip((view_spec - db_floor) / max(db_ceil - db_floor, 1.0), 0.0, 1.0)
        norm = norm[::-1, :]  # low freq at bottom
        lut = SPECTROGRAM_COLORMAPS.get(self._colormap)
        if lut is None:
            lut = SPECTROGRAM_COLORMAPS.get("magma", np.zeros((256, 4), np.uint8))
        indices = (norm * 255).astype(np.uint8)
        rgba = np.ascontiguousarray(lut[indices])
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
            [float(v) for v in np.linspace(mel_min, mel_max, 3)]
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
