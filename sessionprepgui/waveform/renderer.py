"""Waveform renderer: peaks, RMS envelope, dB scale, and markers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QLinearGradient, QPainter,
                           QPen, QPolygonF)

from ..theme import COLORS
from .peakcache import PeakData, query_peaks_fast

if TYPE_CHECKING:
    import numpy as np

_CHANNEL_COLORS = [
    "#44aa44", "#44aaaa", "#aa44aa", "#aaaa44",
    "#4488cc", "#cc8844", "#88cc44", "#cc4488",
]

_FALLBACK_CHANNEL_LABELS: dict[int, tuple[str, ...]] = {
    2: ("L", "R"),
    3: ("L", "R", "C"),
    4: ("L", "R", "BL", "BR"),
    5: ("L", "R", "C", "Ls", "Rs"),
    6: ("L", "R", "C", "LFE", "BL", "BR"),
    8: ("L", "R", "C", "LFE", "BL", "BR", "SL", "SR"),
}

WAVEFORM_AMPLITUDE_FILL: float = 0.94
COMPACT_DB_SCALE_MIN_LANE_PX: float = 48.0
_DB_TICKS: tuple[int, ...] = (0, -3, -6, -12, -18, -24, -36, -48, -60)
_MIN_TICK_SPACING: int = 18

log = logging.getLogger(__name__)


_BG_COLOR = QColor(COLORS["bg"])


def _blend_opaque(color: QColor, bg: QColor, alpha: int) -> QColor:
    """Pre-blend *color* at *alpha* (0..255) over *bg* into an opaque QColor."""
    a = alpha / 255.0
    inv = 1.0 - a
    return QColor(
        round(color.red() * a + bg.red() * inv),
        round(color.green() * a + bg.green() * inv),
        round(color.blue() * a + bg.blue() * inv),
        255,
    )


def _visible_lane_range(nch: int, lane_h: float, draw_h: int, vscroll_px: int) -> tuple[int, int]:
    """Return half-open channel index range ``[first, last)`` intersecting ``[0, draw_h)``."""
    if nch <= 0 or lane_h <= 0.0 or draw_h <= 0:
        return 0, 0
    first = max(0, int(vscroll_px // lane_h))
    last = min(nch, int(math.ceil((vscroll_px + draw_h) / lane_h)))
    return first, max(first, last)


@dataclass
class WaveformRenderCtx:
    """All data WaveformRenderer needs — immutable snapshot from WaveformWidget."""
    x0: int
    draw_w: int
    draw_h: int
    margin_right: int
    view_start: int
    view_end: int
    vscale: float
    channels: list
    num_channels: int
    show_rms_lr: bool
    show_rms_avg: bool
    show_markers: bool
    wf_antialias: bool
    wf_line_width: int
    vscroll_px: int = 0
    lane_height: float = 0.0
    channel_labels: tuple[str, ...] = ()
    channel_color_indices: tuple[int, ...] = ()


class WaveformRenderer:
    """Draws per-channel audio waveforms with RMS overlays and peak markers."""

    def __init__(self):
        self._peaks_cache: list[tuple[np.ndarray, np.ndarray]] = []
        self._cached_view: tuple[int, int, int] = (0, 0, 0)
        self._rms_envelope: list[np.ndarray] = []
        self._rms_combined: np.ndarray | list = []
        self._rms_cache_key: tuple[int, int, int] = (0, 0, 0)
        self._rms_cumsums: list[np.ndarray] = []
        self._rms_window_samples: int = 0
        self._channels: list[np.ndarray] = []
        self._peak_data: PeakData | None = None
        self._peak_sample: int = -1
        self._peak_channel: int = -1
        self._peak_db: float = float('-inf')
        self._peak_amplitude: float = 0.0
        self._peak_dirty: bool = False
        self._rms_max_sample: int = -1
        self._rms_max_db: float = float('-inf')
        self._rms_max_amplitude: float = 0.0
        self._rms_max_dirty: bool = False

    def reset(self):
        """Clear all state on track unload / set_loading."""
        self._peaks_cache = []
        self._cached_view = (0, 0, 0)
        self._rms_envelope = []
        self._rms_combined = []
        self._rms_cache_key = (0, 0, 0)
        self._rms_cumsums = []
        self._rms_window_samples = 0
        self._channels = []
        self._peak_data = None
        self._peak_sample = -1
        self._peak_channel = -1
        self._peak_db = float('-inf')
        self._peak_amplitude = 0.0
        self._peak_dirty = False
        self._rms_max_sample = -1
        self._rms_max_db = float('-inf')
        self._rms_max_amplitude = 0.0
        self._rms_max_dirty = False

    def set_track_data(self, channels: list, *,
                       peak_sample: int = -1, peak_channel: int = -1,
                       peak_db: float = float('-inf'),
                       peak_amplitude: float = 0.0,
                       peak_dirty: bool = False,
                       rms_cumsums: list | None = None,
                       rms_window: int = 0,
                       rms_max_sample: int = -1,
                       rms_max_db: float = float('-inf'),
                       rms_max_amplitude: float = 0.0,
                       rms_max_dirty: bool = False):
        """Set per-track data.  Resets caches.  Called from set_audio / set_precomputed."""
        self._channels = channels
        self._peak_sample = peak_sample
        self._peak_channel = peak_channel
        self._peak_db = peak_db
        self._peak_amplitude = peak_amplitude
        self._peak_dirty = peak_dirty
        self._rms_cumsums = rms_cumsums or []
        self._rms_window_samples = rms_window
        self._rms_max_sample = rms_max_sample
        self._rms_max_db = rms_max_db
        self._rms_max_amplitude = rms_max_amplitude
        self._rms_max_dirty = rms_max_dirty
        self._peak_data = None
        self._peaks_cache = []
        self._cached_view = (0, 0, 0)
        self._rms_envelope = []
        self._rms_combined = []
        self._rms_cache_key = (0, 0, 0)

    def set_rms_window(self, window_samples: int):
        """Update RMS window size and reset RMS caches + dirty flags."""
        self._rms_window_samples = max(window_samples, 0)
        self._rms_envelope = []
        self._rms_combined = []
        self._rms_cache_key = (0, 0, 0)
        self._rms_max_sample = -1
        self._rms_max_db = float('-inf')
        self._rms_max_amplitude = 0.0
        self._rms_max_dirty = bool(self._channels and window_samples > 0)

    def set_peak_data(self, peak_data: PeakData | None):
        """Set pre-computed peak mipmap data for fast rendering."""
        self._peak_data = peak_data
        self._peaks_cache = []
        self._cached_view = (0, 0, 0)

    def invalidate(self):
        """Invalidate peak and RMS caches (zoom change, resize, large scroll)."""
        self._peaks_cache = []
        self._cached_view = (0, 0, 0)
        self._rms_envelope = []
        self._rms_combined = []
        self._rms_cache_key = (0, 0, 0)

    def invalidate_rms_only(self):
        """Invalidate RMS envelope cache but keep peaks for incremental updates."""
        self._rms_envelope = []
        self._rms_combined = []
        self._rms_cache_key = (0, 0, 0)

    def paint(self, painter: QPainter, ctx: WaveformRenderCtx):
        """Full waveform draw pass: envelope + dB scale + RMS + labels + markers."""
        # Adaptive Antialiasing: High channel counts pack polygons into just a few pixels.
        # Sub-pixel rendering at that density takes 1000ms+ and provides no visual benefit.
        use_aa = ctx.wf_antialias and (ctx.num_channels <= 12)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, use_aa)

        self._build_peaks(ctx)
        if ctx.show_rms_lr or ctx.show_rms_avg:
            self._build_rms_envelope(ctx)
        nch = ctx.num_channels
        if nch == 0 or ctx.draw_h <= 0:
            return
        lane_h = ctx.lane_height if ctx.lane_height > 0.0 else (ctx.draw_h / nch)
        first_ch, last_ch = _visible_lane_range(nch, lane_h, ctx.draw_h, ctx.vscroll_px)
        self._draw_db_scale(painter, ctx, first_ch, last_ch, lane_h)
        self._draw_waveform_channels(painter, ctx, nch, first_ch, last_ch, lane_h)
        if ctx.show_rms_lr or ctx.show_rms_avg:
            self._draw_rms_overlay(painter, ctx, first_ch, last_ch, lane_h)
        self._draw_channel_labels(painter, ctx, nch, first_ch, last_ch, lane_h)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if ctx.show_markers:
            self._draw_markers(painter, ctx, nch, first_ch, last_ch, lane_h)

    def draw_db_guide(self, painter: QPainter, ctx: WaveformRenderCtx,
                      nch: int, lane_h: float, my: float):
        # pylint: disable=too-many-positional-arguments
        """Draw dBFS readout labels at mouse y position (called from paintEvent)."""
        if lane_h <= 0 or nch <= 0 or ctx.draw_h <= 0:
            return
        mouse_ch = int((my + ctx.vscroll_px) / lane_h)
        mouse_ch = max(0, min(mouse_ch, nch - 1))
        ch_y_off = mouse_ch * lane_h - ctx.vscroll_px
        ch_mid_y = ch_y_off + lane_h / 2.0
        ch_scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
        if ch_scale > 0:
            amp = abs(ch_mid_y - my) / ch_scale
            db_label = f"{20.0 * math.log10(amp):.1f}" if amp > 0 else "-\u221e"
            painter.setFont(QFont("Consolas", 7))
            label_color = QColor(180, 180, 180, 150)
            painter.setPen(label_color)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(db_label)
            text_y = max(fm.ascent() + 1, min(int(ch_y_off) + fm.ascent() + 1, ctx.draw_h - 2))
            painter.drawText(ctx.x0 - 5 - tw, text_y, db_label)
            painter.drawText(ctx.x0 + ctx.draw_w + 5, text_y, db_label)

    @property
    def peak_sample(self) -> int:
        return self._peak_sample

    @property
    def peak_db(self) -> float:
        return self._peak_db

    @property
    def rms_max_sample(self) -> int:
        return self._rms_max_sample

    @property
    def rms_max_db(self) -> float:
        return self._rms_max_db

    @property
    def rms_max_amplitude(self) -> float:
        return self._rms_max_amplitude

    # ── Internal helpers ───────────────────────────────────────────────────

    def _sample_to_x(self, sample: int, ctx: WaveformRenderCtx) -> int:
        view_len = ctx.view_end - ctx.view_start
        if view_len <= 0:
            return 0
        return int((sample - ctx.view_start) / view_len * ctx.draw_w)

    @staticmethod
    def _peaks_for_view(ch_data, vs, ve, width):
        """Compute (mins, maxs) arrays for one channel over samples [vs:ve]."""
        import numpy as np

        view_data = ch_data[vs:ve]
        n = len(view_data)
        if n == 0 or width <= 0:
            return np.zeros(max(0, width), dtype=np.float64), np.zeros(max(0, width), dtype=np.float64)
        if n >= width:
            starts = np.arange(width, dtype=np.int64) * n // width
            maxs = np.maximum.reduceat(view_data, starts).astype(np.float64)
            mins = np.minimum.reduceat(view_data, starts).astype(np.float64)
        elif n == 1:
            val = np.full(width, float(view_data[0]), dtype=np.float64)
            return val, val.copy()
        else:
            # Sample-level zoom (< 1 sample/pixel): interpolate continuously instead of zero-padding.
            px_pos = (np.arange(width, dtype=np.float64) + 0.5) * n / width - 0.5
            interp = np.interp(px_pos, np.arange(n, dtype=np.float64), view_data.astype(np.float64, copy=False))
            return interp, interp.copy()
        return mins, maxs

    def _try_build_peaks_from_cache(self, ctx: WaveformRenderCtx) -> bool:
        if self._peak_data is None or not self._peak_data.levels:
            return False
        vs, ve, width = ctx.view_start, ctx.view_end, ctx.draw_w
        if ve - vs <= 0:
            self._peaks_cache = []
            return True
        if self._peak_data.channels != ctx.num_channels:
            log.warning(
                "Ignoring waveform peak cache with %d channels for %d-channel view",
                self._peak_data.channels,
                ctx.num_channels,
            )
            return False
        finest_spb = self._peak_data.levels[0].samples_per_bin
        has_raw_audio = bool(ctx.channels and all(len(ch) > 0 for ch in ctx.channels))
        if has_raw_audio and (ve - vs) / width < finest_spb:
            return False
        cache_key = (width, vs, ve)
        if self._cached_view == cache_key and len(self._peaks_cache) == ctx.num_channels:
            return True
        peak_cache = query_peaks_fast(self._peak_data, vs, ve, width)
        if len(peak_cache) == ctx.num_channels:
            self._peaks_cache = peak_cache
            self._cached_view = cache_key
            return True
        log.warning(
            "Ignoring waveform peak cache result with %d channels for %d-channel view",
            len(peak_cache),
            ctx.num_channels,
        )
        return False

    def _try_incremental_peaks_shift(
        self, channels, vs: int, ve: int, width: int, view_len: int
    ) -> bool:
        old_w, old_vs, old_ve = self._cached_view
        if not (
            self._peaks_cache
            and old_w == width
            and (old_ve - old_vs) == view_len
            and vs != old_vs
            and len(self._peaks_cache) == len(channels)
        ):
            return False
        shift_bins = int(round((vs - old_vs) * width / view_len))
        if not (0 < abs(shift_bins) < width):
            return False
        import numpy as np

        new_cache = []
        for ch_idx, ch_data in enumerate(channels):
            old_mins, old_maxs = self._peaks_cache[ch_idx]
            mins = np.empty(width, dtype=np.float64)
            maxs = np.empty(width, dtype=np.float64)
            if shift_bins > 0:
                keep = width - shift_bins
                mins[:keep], maxs[:keep] = old_mins[shift_bins:], old_maxs[shift_bins:]
                new_vs = vs + keep * view_len // width
                mins[keep:], maxs[keep:] = self._peaks_for_view(ch_data, new_vs, ve, width - keep)
            else:
                sb = -shift_bins
                keep = width - sb
                mins[sb:], maxs[sb:] = old_mins[:keep], old_maxs[:keep]
                new_ve = vs + sb * view_len // width
                mins[:sb], maxs[:sb] = self._peaks_for_view(ch_data, vs, new_ve, sb)
            new_cache.append((mins, maxs))
        self._peaks_cache = new_cache
        self._cached_view = (width, vs, ve)
        return True

    def _build_peaks(self, ctx: WaveformRenderCtx):
        """Downsample audio to peak envelope, with incremental scroll updates."""
        width = ctx.draw_w
        if width <= 0:
            self._peaks_cache = []
            return
        if self._try_build_peaks_from_cache(ctx):
            return
        channels = ctx.channels
        if not channels:
            self._peaks_cache = []
            return
        vs, ve = ctx.view_start, ctx.view_end
        cache_key = (width, vs, ve)
        if self._cached_view == cache_key and self._peaks_cache:
            return
        view_len = ve - vs
        if view_len <= 0:
            self._peaks_cache = []
            return
        if self._try_incremental_peaks_shift(channels, vs, ve, width, view_len):
            return
        self._peaks_cache = [self._peaks_for_view(ch_data, vs, ve, width) for ch_data in channels]
        self._cached_view = cache_key

    @staticmethod
    def _draw_zoomed_sample_channel(
        painter: QPainter,
        ctx: WaveformRenderCtx,
        ch_data: np.ndarray,
        y_off: float,
        lane_h: float,
        color: QColor,
    ) -> None:
        """Draw a continuous sample-exact curve (and discrete dots) when zoomed < 1 sample/px."""
        vs, ve = ctx.view_start, ctx.view_end
        view_len = ve - vs
        if view_len <= 0 or len(ch_data) == 0:
            return
        import numpy as np

        mid_y = y_off + lane_h / 2.0
        scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
        s_lo = max(0, vs - 1)
        s_hi = min(len(ch_data), ve + 1)
        samples = ch_data[s_lo:s_hi].astype(np.float64, copy=False)
        if samples.size == 0:
            return
        indices = np.arange(s_lo, s_hi, dtype=np.float64)
        xs = ctx.x0 + ((indices - vs) + 0.5) / view_len * ctx.draw_w
        ys = mid_y - samples * scale
        pts = [QPointF(float(xs[i]), float(ys[i])) for i in range(len(xs))]

        fill_pts = [QPointF(float(xs[0]), mid_y), *pts, QPointF(float(xs[-1]), mid_y)]
        grad = QLinearGradient(0, y_off, 0, y_off + lane_h)
        color_edge, color_mid = QColor(color), QColor(color)
        color_edge.setAlpha(35)
        color_mid.setAlpha(120)
        grad.setColorAt(0.0, color_edge)
        grad.setColorAt(0.5, color_mid)
        grad.setColorAt(1.0, color_edge)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawPolygon(QPolygonF(fill_pts))

        outline = QColor(color).lighter(122)
        outline.setAlpha(255)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(outline, max(1.5, float(ctx.wf_line_width))))
        painter.drawPolyline(QPolygonF(pts))

        if ctx.draw_w / view_len >= 6.0:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(outline)
            for idx_pos, pt in zip(range(s_lo, s_hi), pts):
                if vs <= idx_pos < ve:
                    painter.drawEllipse(pt, 2.0, 2.0)

    @staticmethod
    def _draw_envelope_channel(
        painter: QPainter,
        ctx: WaveformRenderCtx,
        peaks: tuple[np.ndarray, np.ndarray],
        y_off: float,
        lane_h: float,
        color: QColor,
        spp: float,
    ) -> None:
        import numpy as np

        mid_y = y_off + lane_h / 2.0
        scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
        mins, maxs = peaks
        n_pts = len(mins)
        xs = (np.arange(n_pts, dtype=np.float64) + ctx.x0).tolist()
        top_pts = list(map(QPointF, xs, (mid_y - maxs * scale).tolist()))
        bot_pts = list(map(QPointF, xs, (mid_y - mins * scale).tolist()))
        env_poly = QPolygonF(top_pts + bot_pts[::-1])

        grad = QLinearGradient(0, y_off, 0, y_off + lane_h)
        color_edge = _blend_opaque(color, _BG_COLOR, 30)
        color_mid = _blend_opaque(color, _BG_COLOR, 140)
        grad.setColorAt(0.0, color_edge)
        grad.setColorAt(0.5, color_mid)
        grad.setColorAt(1.0, color_edge)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawPolygon(env_poly)

        outline = QColor(color)
        outline.setAlpha(max(100, min(200, int(200 - spp * 0.1))))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(outline, ctx.wf_line_width))
        painter.drawPolyline(QPolygonF(top_pts))
        painter.drawPolyline(QPolygonF(bot_pts))

    def _draw_waveform_channels(
        self,
        painter: QPainter,
        ctx: WaveformRenderCtx,
        nch: int,
        first_ch: int,
        last_ch: int,
        lane_h: float,
    ):
        """Draw filled waveform envelopes and centre lines for visible channels."""
        widget_w = ctx.x0 + ctx.draw_w + ctx.margin_right
        view_len = ctx.view_end - ctx.view_start
        spp = view_len / max(ctx.draw_w, 1)

        for ch in range(first_ch, last_ch):
            y_off = ch * lane_h - ctx.vscroll_px
            mid_y = y_off + lane_h / 2.0
            clip_top = max(0, int(y_off))
            clip_bot = min(ctx.draw_h, int(y_off + lane_h))
            if clip_bot <= clip_top:
                continue
            painter.setClipRect(ctx.x0, clip_top, ctx.draw_w, clip_bot - clip_top)

            color_idx = ctx.channel_color_indices[ch] if ch < len(ctx.channel_color_indices) else ch
            color = QColor(_CHANNEL_COLORS[color_idx % len(_CHANNEL_COLORS)])
            raw_ch = ctx.channels[ch] if ch < len(ctx.channels) else None
            if view_len < ctx.draw_w and raw_ch is not None and len(raw_ch) > 0:
                self._draw_zoomed_sample_channel(painter, ctx, raw_ch, y_off, lane_h, color)
            elif ch < len(self._peaks_cache):
                self._draw_envelope_channel(painter, ctx, self._peaks_cache[ch], y_off, lane_h, color, spp)
            else:
                log.warning(
                    "Skipping waveform channel %d because peak cache has only %d channel(s)",
                    ch, len(self._peaks_cache),
                )
                painter.setClipping(False)
                continue

            painter.setPen(QPen(QColor(160, 100, 220, 160), 2, Qt.PenStyle.DotLine))
            painter.drawLine(ctx.x0, int(mid_y), ctx.x0 + ctx.draw_w, int(mid_y))
            painter.setClipping(False)

            if ch < nch - 1:
                sep_y = int(y_off + lane_h)
                if 0 < sep_y < ctx.draw_h:
                    painter.setPen(QPen(QColor("#555555"), 1))
                    painter.drawLine(0, sep_y, widget_w, sep_y)

    def _draw_rms_overlay(
        self,
        painter: QPainter,
        ctx: WaveformRenderCtx,
        first_ch: int,
        last_ch: int,
        lane_h: float,
    ):
        """Draw per-channel and combined RMS envelope lines for visible channels."""
        if not self._rms_envelope:
            return
        import numpy as np

        lw = ctx.wf_line_width
        ch_pen = QPen(QColor(255, 220, 60, 200), float(lw))
        comb_pen = QPen(QColor(255, 100, 40, 220), float(lw) * 1.5)
        for ch in range(first_ch, last_ch):
            if ch >= len(self._rms_envelope):
                break
            y_off = ch * lane_h - ctx.vscroll_px
            mid_y = y_off + lane_h / 2.0
            scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
            clip_top = max(0, int(y_off))
            clip_bot = min(ctx.draw_h, int(y_off + lane_h))
            if clip_bot <= clip_top:
                continue
            painter.setClipRect(ctx.x0, clip_top, ctx.draw_w, clip_bot - clip_top)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if ctx.show_rms_lr:
                ch_env = self._rms_envelope[ch]
                n_rms = len(ch_env)
                rxs = np.arange(n_rms, dtype=np.float64) + ctx.x0
                rys = mid_y - ch_env * scale
                painter.setPen(ch_pen)
                painter.drawPolyline(QPolygonF(
                    [QPointF(rxs[i], rys[i]) for i in range(n_rms)]))
            if ctx.show_rms_avg and len(self._rms_combined) > 0:
                comb = np.asarray(self._rms_combined, dtype=np.float64)
                n_comb = len(comb)
                cxs = np.arange(n_comb, dtype=np.float64) + ctx.x0
                cys = mid_y - comb * scale
                painter.setPen(comb_pen)
                painter.drawPolyline(QPolygonF(
                    [QPointF(cxs[i], cys[i]) for i in range(n_comb)]))
            painter.setClipping(False)

    @staticmethod
    def _resolve_lane_label(ctx: WaveformRenderCtx, nch: int, ch: int) -> str:
        if ch < len(ctx.channel_labels) and ctx.channel_labels[ch]:
            return ctx.channel_labels[ch]
        if nch <= 1:
            return ""
        fallback = _FALLBACK_CHANNEL_LABELS.get(nch)
        if fallback and ch < len(fallback):
            return fallback[ch]
        return f"Ch {ch}"

    def _draw_channel_labels(
        self,
        painter: QPainter,
        ctx: WaveformRenderCtx,
        nch: int,
        first_ch: int,
        last_ch: int,
        lane_h: float,
    ) -> None:
        """Render subtle top-left per-lane channel/track labels inside visible lanes."""
        if lane_h < 24.0 or ctx.draw_w < 60:
            return
        font = QFont("Consolas", 7)
        painter.setFont(font)
        fm = painter.fontMetrics()
        pill_h = fm.height() + 2
        max_text_w = max(24, min(260, ctx.draw_w - 18))
        bg_color = QColor(20, 20, 20, 208)
        fg_color = QColor(204, 204, 204, 230)

        painter.save()
        try:
            for ch in range(first_ch, last_ch):
                raw = self._resolve_lane_label(ctx, nch, ch)
                if not raw:
                    continue
                y_off = ch * lane_h - ctx.vscroll_px
                clip_top = max(0, int(y_off))
                clip_bot = min(ctx.draw_h, int(y_off + lane_h))
                if clip_bot - clip_top < pill_h + 2:
                    continue
                text = fm.elidedText(raw, Qt.TextElideMode.ElideRight, max_text_w)
                tw = fm.horizontalAdvance(text)
                pill_y = max(clip_top + 2, int(y_off) + 2)
                if pill_y + pill_h > clip_bot:
                    continue
                painter.setClipRect(ctx.x0, clip_top, ctx.draw_w, clip_bot - clip_top)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(bg_color)
                painter.drawRoundedRect(QRectF(ctx.x0 + 4, pill_y, tw + 8, pill_h), 2.0, 2.0)
                painter.setPen(fg_color)
                painter.drawText(ctx.x0 + 8, pill_y + fm.ascent() + 1, text)
                painter.setClipping(False)
        finally:
            painter.restore()

    @staticmethod
    def _collect_visible_db_ticks(
        lane_top: int,
        lane_bot: int,
        mid_y: float,
        lane_h: float,
        scale: float,
        text_h: int,
    ) -> list[tuple[int, float, float]]:
        """Collect non-colliding symmetric dB tick positions for one lane."""
        visible: list[tuple[int, float, float]] = []
        used_ys: list[float] = []
        for db_val in _DB_TICKS:
            pixel_offset = (10.0 ** (db_val / 20.0)) * scale
            if pixel_offset >= lane_h / 2.0:
                continue
            y_top = mid_y - pixel_offset
            y_bot = mid_y + pixel_offset
            if y_top < lane_top + text_h or y_bot > lane_bot - text_h:
                continue
            if db_val != 0 and (y_bot - y_top) < _MIN_TICK_SPACING:
                continue
            if any(
                abs(uy - y_top) < _MIN_TICK_SPACING or (db_val != 0 and abs(uy - y_bot) < _MIN_TICK_SPACING)
                for uy in used_ys
            ):
                continue
            visible.append((db_val, y_top, y_bot))
            used_ys.append(y_top)
            if db_val != 0:
                used_ys.append(y_bot)
        return visible

    def _draw_db_scale(
        self,
        painter: QPainter,
        ctx: WaveformRenderCtx,
        first_ch: int,
        last_ch: int,
        lane_h: float,
    ):
        """Draw non-colliding dB scale on left/right margins for tall (>= 48 px) lanes."""
        if lane_h < COMPACT_DB_SCALE_MIN_LANE_PX:
            return
        painter.setFont(QFont("Consolas", 7))
        fm = painter.fontMetrics()
        text_h = fm.height()
        grid_color = QColor(COLORS["accent"])
        grid_color.setAlpha(35)
        grid_pen = QPen(grid_color, 1, Qt.PenStyle.DotLine)
        tick_pen = QPen(QColor(COLORS["dim"]), 1)
        conn_pen = QPen(QColor(45, 45, 45), 1)
        full_right = ctx.x0 + ctx.draw_w + ctx.margin_right
        for ch in range(first_ch, last_ch):
            y_off = ch * lane_h - ctx.vscroll_px
            mid_y = y_off + lane_h / 2.0
            scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
            lane_top, lane_bot = int(y_off), int(y_off + lane_h)
            clip_top, clip_bot = max(0, lane_top), min(ctx.draw_h, lane_bot)
            if clip_bot <= clip_top:
                continue
            painter.setClipRect(0, clip_top, full_right, clip_bot - clip_top)
            ticks = self._collect_visible_db_ticks(lane_top, lane_bot, mid_y, lane_h, scale, text_h)
            for db_val, y_top, y_bot in ticks:
                label = str(db_val)
                lx = int(ctx.x0 - 5 - fm.horizontalAdvance(label))
                rx = int(ctx.x0 + ctx.draw_w + 5)
                ys = (y_top,) if db_val == 0 else (y_top, y_bot)
                for y in ys:
                    yi = int(y)
                    painter.setPen(conn_pen)
                    painter.drawLine(ctx.x0, yi, ctx.x0 + ctx.draw_w, yi)
                    painter.setPen(grid_pen)
                    painter.drawLine(ctx.x0, yi, ctx.x0 + ctx.draw_w, yi)
                    painter.setPen(tick_pen)
                    painter.drawText(lx, int(y + text_h / 3), label)
                    painter.drawText(rx, int(y + text_h / 3), label)
                    painter.drawLine(ctx.x0 - 3, yi, ctx.x0, yi)
                    painter.drawLine(ctx.x0 + ctx.draw_w, yi, ctx.x0 + ctx.draw_w + 3, yi)
            painter.setClipping(False)

    def _ensure_peak_computed(self):
        if not self._peak_dirty:
            return
        self._peak_dirty = False
        if not self._channels:
            return
        import numpy as np

        if len(self._channels) == 1:
            self._peak_sample = int(np.argmax(np.abs(self._channels[0])))
            self._peak_channel = 0
        else:
            abs_cols = np.column_stack([np.abs(ch) for ch in self._channels])
            max_per_sample = np.max(abs_cols, axis=1)
            self._peak_sample = int(np.argmax(max_per_sample))
            self._peak_channel = int(np.argmax(abs_cols[self._peak_sample]))
        peak_lin = abs(float(self._channels[self._peak_channel][self._peak_sample]))
        self._peak_db = 20.0 * math.log10(peak_lin) if peak_lin > 0 else float('-inf')
        self._peak_amplitude = float(self._channels[self._peak_channel][self._peak_sample])

    def _ensure_rms_max_computed(self):
        if not self._rms_max_dirty:
            return
        self._rms_max_dirty = False
        self._compute_rms_max_sample()

    def _compute_rms_max_sample(self):
        """Find the sample position of the maximum momentary RMS window."""
        from sessionpreplib.audio import max_momentary_rms, squared_sample_prefix

        prefixes = self._rms_cumsums
        if len(prefixes) != len(self._channels):
            prefixes = [squared_sample_prefix(channel) for channel in self._channels]
        self._rms_max_sample, self._rms_max_db, self._rms_max_amplitude = (
            max_momentary_rms(prefixes, self._rms_window_samples))

    def _draw_markers(
        self,
        painter: QPainter,
        ctx: WaveformRenderCtx,
        nch: int,
        first_ch: int,
        last_ch: int,
        lane_h: float,
    ):
        """Draw peak and max RMS marker vertical lines."""
        self._ensure_peak_computed()
        self._ensure_rms_max_computed()
        marker_font = QFont("Consolas", 7, QFont.Weight.Bold)
        _CROSS_HALF = 6
        if self._peak_sample >= 0:
            px = ctx.x0 + self._sample_to_x(self._peak_sample, ctx)
            if ctx.x0 <= px <= ctx.x0 + ctx.draw_w:
                peak_color = QColor(180, 50, 220, 250)
                painter.setPen(QPen(peak_color, 1))
                painter.drawLine(px, 0, px, ctx.draw_h)
                painter.setFont(marker_font)
                painter.setPen(peak_color)
                painter.drawText(px + 3, 12, "P")
                if first_ch <= self._peak_channel < min(nch, last_ch):
                    ch = self._peak_channel
                    amp = self._peak_amplitude
                    y_off = ch * lane_h - ctx.vscroll_px
                    mid_y = y_off + lane_h / 2.0
                    scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
                    cy = int(mid_y - amp * scale)
                    if 0 <= cy < ctx.draw_h:
                        painter.setPen(QPen(peak_color, 1))
                        painter.drawLine(px - _CROSS_HALF, cy, px + _CROSS_HALF, cy)
        if self._rms_max_sample >= 0:
            rx = ctx.x0 + self._sample_to_x(self._rms_max_sample, ctx)
            if ctx.x0 <= rx <= ctx.x0 + ctx.draw_w:
                rms_color = QColor(40, 160, 220, 250)
                painter.setPen(QPen(rms_color, 1))
                painter.drawLine(rx, 0, rx, ctx.draw_h)
                painter.setFont(marker_font)
                painter.setPen(rms_color)
                painter.drawText(rx + 3, 24, "R")
                amp = self._rms_max_amplitude
                if amp > 0:
                    painter.setPen(QPen(rms_color, 1))
                    for ch in range(first_ch, last_ch):
                        y_off = ch * lane_h - ctx.vscroll_px
                        mid_y = y_off + lane_h / 2.0
                        scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * ctx.vscale
                        cy = int(mid_y - amp * scale)
                        if 0 <= cy < ctx.draw_h:
                            painter.drawLine(rx - _CROSS_HALF, cy, rx + _CROSS_HALF, cy)

    def _build_rms_envelope(self, ctx: WaveformRenderCtx):
        """Compute per-channel AND combined RMS envelopes for ctx.draw_w pixels."""
        win = self._rms_window_samples
        width = ctx.draw_w
        if not ctx.channels or width <= 0 or win <= 0:
            self._rms_envelope = []
            self._rms_combined = []
            return
        win = min(win, len(ctx.channels[0]))
        if not win:
            return
        cache_key = (width, ctx.view_start, ctx.view_end)
        if self._rms_cache_key == cache_key and self._rms_envelope:
            return
        vs, ve = ctx.view_start, ctx.view_end
        view_len = ve - vs
        if view_len <= 0:
            self._rms_envelope = []
            self._rms_combined = []
            return
        import numpy as np
        from sessionpreplib.audio import squared_sample_prefix

        half_win = win // 2
        have_cumsums = len(self._rms_cumsums) == len(ctx.channels)
        ch_wms: list[np.ndarray] = []
        wm_offset = 0
        for ch_idx, ch_data in enumerate(ctx.channels):
            n = len(ch_data)
            n_wm_total = n - win + 1
            if have_cumsums:
                cs = self._rms_cumsums[ch_idx]
            else:
                cs = squared_sample_prefix(ch_data)
            wm_lo = max(0, vs - half_win - win)
            wm_hi = min(n_wm_total, ve + half_win + win)
            wm_offset = wm_lo
            ch_wms.append((cs[wm_lo + win: wm_hi + win] - cs[wm_lo: wm_hi]) / win)
        min_len = min(len(wm) for wm in ch_wms)
        if len(ch_wms) > 1:
            combined_wm = np.mean(
                np.column_stack([wm[:min_len] for wm in ch_wms]), axis=1)
        elif ch_wms:
            combined_wm = ch_wms[0][:min_len].copy()
        else:
            combined_wm = np.zeros(1, dtype=np.float64)

        def _downsample(wm: np.ndarray, offset: int) -> np.ndarray:
            n_wm = len(wm)
            if n_wm == 0:
                return np.zeros(width)
            pixel_edges = np.arange(width + 1)
            s_edges = vs + pixel_edges * view_len // width
            local_edges = np.clip(s_edges - half_win - offset, 0, n_wm)
            starts = np.minimum(local_edges[:-1], n_wm - 1)
            stop = max(int(local_edges[-1]), int(starts[-1]) + 1)
            peaks = np.maximum.reduceat(wm[:stop], starts)
            return np.sqrt(np.maximum(peaks, 0.0))

        self._rms_envelope = [_downsample(wm, wm_offset) for wm in ch_wms]
        self._rms_combined = _downsample(combined_wm, wm_offset)
        self._rms_cache_key = cache_key
