"""Waveform display widget with per-channel rendering and issue overlays."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QToolTip, QWidget

from sessionpreplib.mix_bands import NEUTRAL_MIX_BANDS, MixBandState
from ..theme import COLORS
from .compute import WaveformLoadWorker, _mel_to_hz  # noqa: F401 (re-export)
from .overlay import draw_issue_overlays, draw_time_scale, issue_y_bounds
from .renderer import WAVEFORM_AMPLITUDE_FILL, WaveformRenderCtx, WaveformRenderer
from .spectrogram import SpecRenderCtx, SpectrogramRenderer


@dataclass(frozen=True, slots=True)
class _KeptRegionPaintSpec:
    x0: int
    draw_w: int
    y0: int
    draw_h: int
    lo: int
    hi: int
    start_pad_smp: int
    end_pad_smp: int
    base_name: str


class WaveformWidget(QWidget):
    """Draws per-channel audio waveforms with issue overlays and playback cursor."""

    position_clicked = Signal(int)  # sample index
    vertical_scroll_changed = Signal(int, int, int)  # (value_px, page_step_px, max_scroll_px)
    spec_range_changed = Signal()

    _MARGIN_LEFT = 38
    _MARGIN_RIGHT = 38
    _MARGIN_BOTTOM = 20
    _MIN_LANE_HEIGHT = 40

    def __init__(self, parent=None):
        super().__init__(parent)
        # Renderer objects (composition)
        self._wf_renderer = WaveformRenderer()
        self._spec_renderer = SpectrogramRenderer()
        # View / audio state
        self._channels: list[np.ndarray] = []
        self._num_channels: int = 0
        self._samplerate: int = 44100
        self._total_samples: int = 0
        self._cursor_sample: int = 0
        self._cursor_y_value: float | None = None
        self._cursor_y_channel: int = 0
        self._issues: list = []
        self._view_start: int = 0
        self._view_end: int = 0
        self._fit_vscale: float = 1.0
        self._vscale: float = 1.0
        # RMS / overlay / marker toggles
        self._rms_window_samples: int = 0
        self._show_rms_lr: bool = False
        self._show_rms_avg: bool = False
        self._enabled_overlays: set[str] = set()
        self._show_markers: bool = False
        self._governing_peak_sample: int = -1
        self._governing_peak_db: float | None = None
        # Optional Phase 3 Strip Silence live preview overlay (pure read-only paint)
        self._strip_overlay: tuple[Any, float, float, float, str, tuple[int, ...]] | None = None
        self._lane_strip_overlays: tuple[
            tuple[int, int, Any, float, float, float, str, tuple[int, ...]], ...
        ] = ()
        # Loading / display state
        self._loading: bool = False
        self._display_mode: str = "waveform"
        self._wf_antialias: bool = False
        self._wf_line_width: int = 1
        self._mix_band_state: MixBandState = NEUTRAL_MIX_BANDS
        self._mix_band_gutter_visible: bool = False
        # Mouse crosshair
        self._mouse_x: int = -1
        self._mouse_y: int = -1
        # Offscreen rendering cache
        self._bg_pixmap = None
        # Fast resize debounce
        self._is_resizing: bool = False
        self._stale_pixmap = None
        self._resize_timer: QTimer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(150)
        self._resize_timer.timeout.connect(self._flush_resize)
        # Scroll inversion & vertical lane scroll
        self._invert_h: bool = False
        self._invert_v: bool = False
        self._vscroll_px: int = 0
        self._channel_labels: tuple[str, ...] = ()
        self._channel_color_indices: tuple[int, ...] = ()
        self._last_vscroll_state: tuple[int, int, int] = (0, 0, 0)
        # Scroll throttle
        self._scroll_pending: bool = False
        self._scroll_timer: QTimer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(8)
        self._scroll_timer.timeout.connect(self._flush_scroll)
        self.setMinimumHeight(80)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ── Data management ────────────────────────────────────────────────────

    def set_audio(self, audio_data: np.ndarray | None, samplerate: int):
        """Load raw audio data.  Peak finding is deferred to first paint."""
        self._corrected = False
        self._loading = False
        self._fit_vscale = 1.
        if audio_data is None or audio_data.size == 0:
            self._channels = []
            self._num_channels = 0
            self._total_samples = 0
        else:
            if audio_data.ndim == 1:
                self._channels = [np.ascontiguousarray(audio_data)]
            else:
                self._channels = [
                    np.ascontiguousarray(audio_data[:, ch])
                    for ch in range(audio_data.shape[1])
                ]
            self._num_channels = len(self._channels)
            self._total_samples = len(self._channels[0])
        self._samplerate = samplerate
        self._cursor_sample = 0
        self._cursor_y_value = None
        self._view_start = 0
        self._view_end = self._total_samples
        self._vscale = 1.0
        self._vscroll_px = 0
        self._channel_labels = ()
        self._channel_color_indices = ()
        self._issues = []
        self._governing_peak_sample = -1
        self._governing_peak_db = None
        self._strip_overlay = None
        self._lane_strip_overlays = ()
        self._rms_window_samples = 0
        self._wf_renderer.set_track_data(
            self._channels,
            peak_dirty=bool(self._channels),
        )
        self._spec_renderer.reset(samplerate)
        self._sync_vertical_scroll()
        self._invalidate_bg()
        self.spec_range_changed.emit()

    def _peak_data_matches_current_waveform(self, peak_data) -> bool:
        """Return True when *peak_data* is usable for the current waveform."""
        if peak_data is None or self._num_channels <= 0 or self._total_samples <= 0:
            return True
        actual = (
            getattr(peak_data, "channels", None),
            getattr(peak_data, "total_samples", None),
            getattr(peak_data, "samplerate", None),
        )
        expected = (self._num_channels, self._total_samples, self._samplerate)
        if actual == expected:
            return True

        import logging
        logging.getLogger(__name__).warning(
            "Rejected waveform peak cache metadata mismatch: "
            "expected channels=%d samples=%d sr=%d, got channels=%r samples=%r sr=%r",
            self._num_channels, self._total_samples, self._samplerate,
            actual[0], actual[1], actual[2],
        )
        return False

    def set_peak_data(self, peak_data) -> bool:
        """Set pre-computed peak mipmap data for fast rendering.

        Can be called before or after set_audio / set_precomputed.
        When set, the renderer uses mip-level lookups instead of
        downsampling raw samples on each paint.  Returns ``False`` if
        metadata shows the peak cache belongs to a different waveform.
        """
        if getattr(self, "_corrected", False) or not self._peak_data_matches_current_waveform(peak_data):
            self._wf_renderer.set_peak_data(None)
            self._invalidate_bg()
            return False
        self._wf_renderer.set_peak_data(peak_data)
        self._invalidate_bg()
        return True

    @property
    def is_loading(self) -> bool:
        return self._loading

    def set_loading(self, loading: bool, *, preserve_view=False):
        """Show or hide a 'Loading waveform…' placeholder."""
        self._loading = loading
        if loading and not preserve_view:
            self._channels = []
            self._num_channels = 0
            self._total_samples = 0
            self._vscroll_px = 0
            self._channel_labels = ()
            self._channel_color_indices = ()
            self._wf_renderer.reset()
        self._sync_vertical_scroll()
        self._invalidate_bg()

    def set_unavailable(self):
        """Remove stale samples and peaks, retaining the viewport for a retry."""
        self._loading = False
        self._channels = []
        self._num_channels = self._total_samples = 0
        self._vscroll_px = 0
        self._channel_labels = ()
        self._channel_color_indices = ()
        self._governing_peak_sample = -1
        self._governing_peak_db = None
        self._wf_renderer.reset()
        self._spec_renderer.set_spec_data(None)
        self._sync_vertical_scroll()
        self._invalidate_bg()

    def set_preview_mode(self, channels_count: int, total_samples: int,
                         samplerate: int, peak_data: object) -> bool:
        """Instantly prepare widget for rendering using only peak cache metadata."""
        import time
        import logging
        t0 = time.perf_counter()
        log = logging.getLogger(__name__)

        channels_count = max(1, channels_count)
        self._corrected = False
        self._fit_vscale = 1.
        self._channels = [np.array([], dtype=np.float32) for _ in range(channels_count)]
        self._num_channels = channels_count
        self._total_samples = total_samples
        self._samplerate = samplerate
        self._cursor_sample = 0
        self._cursor_y_value = None
        self._view_start = 0
        self._view_end = max(1, self._total_samples)
        self._vscale = 1.0
        self._vscroll_px = 0
        self._channel_labels = ()
        self._channel_color_indices = ()
        self._rms_window_samples = 0

        self._wf_renderer.set_track_data(
            self._channels,
            peak_sample=-1,
            peak_channel=-1,
            peak_db=0.0,
            peak_amplitude=0.0,
            rms_cumsums=[],
            rms_window=0,
            rms_max_sample=-1,
            rms_max_db=float('-inf'),
            rms_max_amplitude=0.0,
        )
        self._spec_renderer.reset(samplerate)
        if not self.set_peak_data(peak_data):
            self.set_loading(True)
            return False
        self._loading = False
        self._sync_vertical_scroll()
        self._invalidate_bg()
        self.spec_range_changed.emit()
        log.debug("[Trace] WaveformWidget.set_preview_mode finished in %.2f ms", (time.perf_counter() - t0) * 1000)
        return True

    def set_precomputed(self, result: dict, *, preserve_view=False):
        """Apply pre-computed waveform data from a WaveformLoadWorker."""
        import time
        import logging
        t0 = time.perf_counter()
        log = logging.getLogger(__name__)

        self._channels = result["channels"]
        self._num_channels = len(self._channels)
        self._total_samples = result["total_samples"]
        self._samplerate = result["samplerate"]
        self._corrected = result.get("corrected", False)
        audition = result.get("audition")
        self._fit_vscale = 10 ** (audition.monitor_gain_db / 20) if audition is not None else 1.
        if not preserve_view:
            self._cursor_sample = 0
            self._cursor_y_value = None
            self._view_start = 0
            self._view_end = self._total_samples
            self._vscale = self._fit_vscale
            self._vscroll_px = 0
        self._rms_window_samples = result["rms_window_samples"]
        self._wf_renderer.set_track_data(
            self._channels,
            peak_sample=result["peak_sample"],
            peak_channel=result["peak_channel"],
            peak_db=result["peak_db"],
            peak_amplitude=result["peak_amplitude"],
            rms_cumsums=result.get("rms_cumsums", []),
            rms_window=result["rms_window_samples"],
            rms_max_sample=result["rms_max_sample"],
            rms_max_db=result["rms_max_db"],
            rms_max_amplitude=result["rms_max_amplitude"],
        )
        if audition is not None:
            self._spec_renderer.set_inspection(result, preserve_view)
        else:
            self._spec_renderer.reset(result["samplerate"])
            self._spec_renderer.set_spec_data(
                result.get("spec_db"), freq_scale=result.get("spec_freq_scale")
            )
        self._loading = False
        self._sync_vertical_scroll()
        self._invalidate_bg()
        self.spec_range_changed.emit()
        log.debug("[Trace] WaveformWidget.set_precomputed finished in %.2f ms", (time.perf_counter() - t0) * 1000)

    def set_issues(self, issues: list):
        """Set the list of IssueLocation objects to overlay on the waveform."""
        self._issues = list(issues)

    def set_governing_peak(self, sample_index: int | None, peak_db: float | None = None) -> None:
        """Set or clear the Peak-Capped RMS governing-peak vertical marker."""
        self._governing_peak_sample = int(sample_index) if sample_index is not None and sample_index >= 0 else -1
        self._governing_peak_db = peak_db
        self.update()

    def center_on_sample(self, sample_index: int) -> None:
        """Scroll the viewport if needed so *sample_index* is visible."""
        if self._total_samples <= 0:
            return
        pos = max(0, min(int(sample_index), self._total_samples - 1))
        view_len = self._view_end - self._view_start
        if view_len < self._total_samples and not (self._view_start <= pos < self._view_end):
            new_start = max(0, min(pos - view_len // 2, self._total_samples - view_len))
            self._view_start = new_start
            self._view_end = min(self._total_samples, new_start + view_len)
            self._wf_renderer.invalidate()
            self._invalidate_bg()

    def _invalidate_bg(self):
        """Invalidate the static background render cache."""
        self._bg_pixmap = None
        self.update()

    def set_cursor(self, sample_index: int):
        """Update the playback cursor position, auto-paging if needed."""
        self._cursor_sample = max(0, min(sample_index, self._total_samples))
        if self._cursor_sample >= self._view_end and self._view_end < self._total_samples:
            view_len = self._view_end - self._view_start
            self._view_start = self._cursor_sample
            self._view_end = min(self._cursor_sample + view_len, self._total_samples)
            self._wf_renderer.invalidate()
            self._invalidate_bg()
        else:
            self.update()

    # ── Coordinate helpers ─────────────────────────────────────────────────

    def _mix_band_gutter_width(self, raw_w: int) -> int:
        if self._display_mode != "spectrogram":
            return 0
        return self._spec_renderer.gutter_width(raw_w, show_gutter=self._mix_band_gutter_visible)

    def _draw_area(self) -> tuple[int, int]:
        """Return (x0, draw_w) for the waveform/spectrogram plot area (excluding flush-right gutter)."""
        margin = self._spec_renderer.axis_margin() if self._display_mode == "spectrogram" else 0
        left = max(margin, self._MARGIN_LEFT)
        gutter_w = self._mix_band_gutter_width(max(1, self.width() - left))
        if gutter_w > 0:
            return left, max(1, self.width() - left - gutter_w)
        right = max(margin, self._MARGIN_RIGHT)
        return left, max(1, self.width() - left - right)

    def _sample_to_x(self, sample: int, w: int) -> int:
        view_len = self._view_end - self._view_start
        if view_len <= 0:
            return 0
        return int((sample - self._view_start) / view_len * w)

    def _x_to_sample(self, x: float, w: int) -> int:
        view_len = self._view_end - self._view_start
        if w <= 0 or view_len <= 0:
            return 0
        offset = max(0, min(int(x / w * view_len), view_len - 1))
        return self._view_start + offset

    def _lane_layout(self, draw_h: float) -> tuple[float, int]:
        """Return ``(lane_h, content_h)`` enforcing ``_MIN_LANE_HEIGHT`` in Waveform mode."""
        dh = max(0.0, float(draw_h))
        if self._display_mode != "waveform" or self._num_channels <= 0 or dh <= 0.0:
            return dh, int(dh)
        lane_h = max(float(self._MIN_LANE_HEIGHT), dh / self._num_channels)
        content_h = int(math.ceil(lane_h * self._num_channels))
        return lane_h, content_h

    def _compute_vertical_scroll_state(self, draw_h: int | None = None) -> tuple[int, int, int]:
        page_step = max(0, (self.height() - self._MARGIN_BOTTOM) if draw_h is None else int(draw_h))
        if self._loading or self._display_mode != "waveform" or self._num_channels <= 0 or page_step <= 0:
            return 0, page_step, 0
        _, content_h = self._lane_layout(page_step)
        max_scroll = max(0, content_h - page_step)
        value = max(0, min(self._vscroll_px, max_scroll))
        return value, page_step, max_scroll

    def _sync_vertical_scroll(self, draw_h: int | None = None) -> None:
        value, page_step, max_scroll = self._compute_vertical_scroll_state(draw_h)
        self._vscroll_px = value
        state = (value, page_step, max_scroll)
        if state != self._last_vscroll_state:
            self._last_vscroll_state = state
            self.vertical_scroll_changed.emit(value, page_step, max_scroll)

    @property
    def vertical_scroll_state(self) -> tuple[int, int, int]:
        """Current ``(value_px, page_step_px, max_scroll_px)`` vertical scroll metrics."""
        return self._compute_vertical_scroll_state()

    def set_vertical_scroll(self, px: int) -> None:
        """Scroll multi-channel waveform lanes vertically to pixel offset *px*."""
        _, page_step, max_scroll = self._compute_vertical_scroll_state()
        clamped = max(0, min(int(px), max_scroll))
        changed = clamped != self._vscroll_px
        self._vscroll_px = clamped
        state = (clamped, page_step, max_scroll)
        if state != self._last_vscroll_state:
            self._last_vscroll_state = state
            self.vertical_scroll_changed.emit(clamped, page_step, max_scroll)
        if changed:
            self._invalidate_bg()

    def set_channel_labels(self, labels: list[str] | tuple[str, ...] | None) -> None:
        """Set optional per-lane labels rendered subtly in the top-left of each lane."""
        new_labels = tuple(str(lbl) for lbl in labels) if labels else ()
        if new_labels != self._channel_labels:
            self._channel_labels = new_labels
            self._invalidate_bg()

    def set_channel_color_indices(self, indices: list[int] | tuple[int, ...] | None) -> None:
        """Set optional per-lane hue indices so stereo pairs of a track share one hue."""
        new_idx = tuple(int(i) for i in indices) if indices else ()
        if new_idx != self._channel_color_indices:
            self._channel_color_indices = new_idx
            self._invalidate_bg()

    def _make_wf_ctx(self, x0: int, draw_w: int, draw_h: int) -> WaveformRenderCtx:
        lane_h, _ = self._lane_layout(draw_h)
        return WaveformRenderCtx(
            x0=x0, draw_w=draw_w, draw_h=draw_h,
            margin_right=self._MARGIN_RIGHT,
            view_start=self._view_start, view_end=self._view_end,
            vscale=self._vscale,
            channels=self._channels, num_channels=self._num_channels,
            show_rms_lr=self._show_rms_lr, show_rms_avg=self._show_rms_avg,
            show_markers=self._show_markers,
            wf_antialias=self._wf_antialias, wf_line_width=self._wf_line_width,
            vscroll_px=self._vscroll_px, lane_height=lane_h,
            channel_labels=self._channel_labels,
            channel_color_indices=self._channel_color_indices,
        )

    def _make_spec_ctx(self, x0: int, draw_w: int, draw_h: int) -> SpecRenderCtx:
        margin = self._spec_renderer.axis_margin() if self._display_mode == "spectrogram" else 0
        left = max(margin, self._MARGIN_LEFT)
        gutter_w = self._mix_band_gutter_width(max(1, self.width() - left))
        return SpecRenderCtx(
            x0=x0, draw_w=draw_w, draw_h=draw_h,
            view_start=self._view_start, view_end=self._view_end,
            total_samples=self._total_samples, samplerate=self._samplerate,
            gutter_width=gutter_w,
        )

    # ── paintEvent ─────────────────────────────────────────────────────────

    def _update_bg_pixmap(self, w: int, h: int):
        import time
        import logging
        t0 = time.perf_counter()
        log = logging.getLogger(__name__)

        from PySide6.QtGui import QPixmap
        sz = self.size()
        dpr = self.devicePixelRatio()
        self._bg_pixmap = QPixmap(sz * dpr)
        self._bg_pixmap.setDevicePixelRatio(dpr)
        self._bg_pixmap._logical_size = sz

        bg_painter = QPainter(self._bg_pixmap)
        bg_painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bg_painter.fillRect(0, 0, w, h, QColor(COLORS["bg"]))

        if self._loading:
            bg_painter.setPen(QPen(QColor(COLORS["dim"])))
            bg_painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading waveform\u2026")
            bg_painter.end()
            return

        if not self._channels or self._total_samples == 0:
            bg_painter.setPen(QPen(QColor(COLORS["dim"])))
            bg_painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No waveform")
            bg_painter.end()
            return

        x0, draw_w = self._draw_area()
        draw_h = max(0, h - self._MARGIN_BOTTOM)
        self._sync_vertical_scroll(draw_h)
        lane_h, _ = self._lane_layout(draw_h)

        if self._display_mode == "spectrogram":
            spec_ctx = self._make_spec_ctx(x0, draw_w, draw_h)
            self._spec_renderer.paint(bg_painter, spec_ctx)
            self._spec_renderer.paint_mix_band_overlays(
                bg_painter,
                spec_ctx,
                self._mix_band_state,
                show_gutter=self._mix_band_gutter_visible,
            )
        else:
            self._wf_renderer.paint(bg_painter, self._make_wf_ctx(x0, draw_w, draw_h))

        draw_issue_overlays(
            bg_painter, x0, draw_w, draw_h,
            self._view_start, self._view_end, self._total_samples,
            self._issues, self._enabled_overlays,
            self._display_mode, self._num_channels,
            self._spec_renderer.mel_view_min, self._spec_renderer.mel_view_max,
            self._spec_renderer.band != "full",
            freq_scale=self._spec_renderer.freq_scale,
            vscroll_px=self._vscroll_px,
            lane_height=lane_h if self._display_mode == "waveform" else None,
        )
        draw_time_scale(bg_painter, x0, draw_w, draw_h,
                        self._view_start, self._view_end, self._samplerate)
        bg_painter.end()
        log.debug("[Trace] WaveformWidget._update_bg_pixmap rendered in %.2f ms", (time.perf_counter() - t0) * 1000)

    def paintEvent(self, event):
        w = max(1, self.width())
        h = max(1, self.height())
        sz = self.size()

        if self._loading or not self._channels or self._total_samples == 0:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor(COLORS["bg"]))
            painter.setPen(QPen(QColor(COLORS["dim"])))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Loading waveform…" if self._loading else "No waveform",
            )
            painter.end()
            return

        if (not self._is_resizing or self._stale_pixmap is None) and (
            self._bg_pixmap is None or getattr(self._bg_pixmap, "_logical_size", None) != sz
        ):
            self._update_bg_pixmap(w, h)

        painter = QPainter(self)
        if self._is_resizing and self._stale_pixmap is not None:
            painter.drawPixmap(self.rect(), self._stale_pixmap)
        elif self._bg_pixmap is not None:
            painter.drawPixmap(0, 0, self._bg_pixmap)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        x0, draw_w = self._draw_area()
        draw_h = h - self._MARGIN_BOTTOM
        self._paint_strip_silence_overlay(painter, x0, draw_w, draw_h)
        self._paint_governing_peak(painter, x0, draw_w, draw_h)
        self._paint_playback_cursor(painter, x0, draw_w, draw_h)
        if self._mouse_y >= 0:
            self._paint_mouse_crosshair(painter, w, x0, draw_w, draw_h)
        painter.end()

    def set_strip_silence_overlay(
        self,
        result: Any | None,
        *,
        threshold_db: float = -60.0,
        start_pad_ms: float = 25.0,
        end_pad_ms: float = 100.0,
        clip_base_name: str = "",
    ) -> None:
        """Set or update live Strip Silence overlay without rebuilding the waveform pixmap (<1 ms)."""
        self._lane_strip_overlays = ()
        if result is None:
            self._strip_overlay = None
        else:
            regions = getattr(result, "regions", ())
            starts = tuple(r.start_sample for r in regions)
            self._strip_overlay = (
                result,
                float(threshold_db),
                float(start_pad_ms),
                float(end_pad_ms),
                str(clip_base_name or ""),
                starts,
            )
        self.update()

    def set_multi_strip_silence_overlays(
        self,
        entries: list[tuple[int, int, Any, float, float, float, str]],
    ) -> None:
        """Set independent per-track Strip Silence overlays across stacked channel bands."""
        self._strip_overlay = None
        built: list[tuple[int, int, Any, float, float, float, str, tuple[int, ...]]] = []
        for ch_start, ch_end, result, thr_db, start_pad_ms, end_pad_ms, base_name in entries:
            if result is None or ch_end <= ch_start:
                continue
            regions = getattr(result, "regions", ())
            starts = tuple(r.start_sample for r in regions)
            built.append((
                int(ch_start),
                int(ch_end),
                result,
                float(thr_db),
                float(start_pad_ms),
                float(end_pad_ms),
                str(base_name or ""),
                starts,
            ))
        self._lane_strip_overlays = tuple(built)
        self.update()

    def clear_strip_silence_overlay(self) -> None:
        if self._strip_overlay is not None or self._lane_strip_overlays:
            self._strip_overlay = None
            self._lane_strip_overlays = ()
            self.update()

    def _paint_strip_silence_overlay(
        self, painter: QPainter, x0: int, draw_w: int, draw_h: float
    ) -> None:
        if self._total_samples <= 0 or draw_w <= 0 or draw_h <= 0:
            return
        if self._lane_strip_overlays:
            self._paint_multi_lane_strip_overlays(painter, x0, draw_w, draw_h)
            return
        if self._strip_overlay is None:
            return
        self._paint_strip_band(
            painter, x0, draw_w, 0, int(draw_h), draw_h,
            self._strip_overlay,
            ch_range=(0, self._num_channels),
        )

    def _paint_multi_lane_strip_overlays(
        self, painter: QPainter, x0: int, draw_w: int, draw_h: float
    ) -> None:
        if self._display_mode == "spectrogram":
            return
        lane_h, _ = self._lane_layout(draw_h)
        if lane_h <= 0.0:
            return
        for ch_s, ch_e, result, thr_db, s_pad, e_pad, base_name, starts in self._lane_strip_overlays:
            band_top = ch_s * lane_h - self._vscroll_px
            band_bot = ch_e * lane_h - self._vscroll_px
            if band_bot <= 0 or band_top >= draw_h:
                continue
            y0 = max(0, int(round(band_top)))
            y1 = min(int(draw_h), int(round(band_bot)))
            if y1 <= y0:
                continue
            self._paint_strip_band(
                painter, x0, draw_w, y0, y1 - y0, draw_h,
                (result, thr_db, s_pad, e_pad, base_name, starts),
                ch_range=(ch_s, ch_e),
            )

    def _paint_strip_band(
        self,
        painter: QPainter,
        x0: int,
        draw_w: int,
        y0: int,
        band_h: int,
        total_draw_h: float,
        overlay: tuple[Any, float, float, float, str, tuple[int, ...]],
        *,
        ch_range: tuple[int, int],
    ) -> None:
        result, thr_db, start_pad_ms, end_pad_ms, base_name, starts = overlay
        regions = getattr(result, "regions", ())
        sr = max(1, int(self._samplerate))
        start_pad_smp = int(round(start_pad_ms * sr / 1000.0))
        end_pad_smp = int(round(end_pad_ms * sr / 1000.0))

        painter.save()
        painter.setClipRect(x0, y0, draw_w, band_h)
        lo, hi = self._visible_strip_slice(regions, starts)
        spec = _KeptRegionPaintSpec(x0, draw_w, y0, band_h, lo, hi, start_pad_smp, end_pad_smp, base_name)
        self._paint_stripped_gaps(painter, regions, spec, sr)
        self._paint_kept_regions(painter, regions, spec)
        self._paint_strip_threshold_lines(
            painter, x0, draw_w, total_draw_h, thr_db, ch_range=ch_range, badge_y=y0 + 4,
        )
        painter.restore()

    def _visible_strip_slice(self, regions: Any, starts: tuple[int, ...]) -> tuple[int, int]:
        from bisect import bisect_left, bisect_right

        n = len(regions)
        if n == 0:
            return 0, 0
        lo = max(0, bisect_right(starts, self._view_start) - 1)
        if lo < n and regions[lo].end_sample <= self._view_start:
            lo += 1
        hi = bisect_left(starts, self._view_end)
        return lo, hi

    def _paint_stripped_gaps(
        self, painter: QPainter, regions: Any, spec: _KeptRegionPaintSpec, sr: int,
    ) -> None:
        x0, draw_w, y0, dh, lo, hi = spec.x0, spec.draw_w, spec.y0, spec.draw_h, spec.lo, spec.hi
        gaps: list[tuple[int, int]] = []
        cursor = regions[lo - 1].end_sample if lo > 0 else 0
        for idx in range(lo, hi):
            reg = regions[idx]
            if reg.start_sample > cursor:
                gaps.append((cursor, reg.start_sample))
            cursor = max(cursor, reg.end_sample)
        next_start = regions[hi].start_sample if hi < len(regions) else self._total_samples
        if cursor < next_start:
            gaps.append((cursor, next_start))
        veil = QColor(10, 12, 16, 155)
        painter.setFont(QFont("Consolas", 7))
        badge_left = x0 + draw_w - 138
        for gs, ge in gaps:
            if ge <= self._view_start or gs >= self._view_end:
                continue
            gx0 = max(x0, x0 + self._sample_to_x(max(gs, self._view_start), draw_w))
            gx1 = min(x0 + draw_w, x0 + self._sample_to_x(min(ge, self._view_end), draw_w))
            gw = gx1 - gx0
            if gw <= 0:
                continue
            painter.fillRect(int(gx0), y0, int(gw), dh, veil)
            if gw >= 76 and dh >= 28:
                dur_s = (ge - gs) / float(sr)
                label_y = y0 + (28 if (gx0 + 84 > badge_left and dh >= 44) else 13)
                painter.setPen(QColor(150, 160, 175, 170))
                painter.drawText(int(gx0 + 5), label_y, f"STRIPPED {dur_s:.1f}s")

    def _paint_kept_regions(
        self, painter: QPainter, regions: Any, spec: _KeptRegionPaintSpec,
    ) -> None:
        x0, draw_w, y0, dh = spec.x0, spec.draw_w, spec.y0, spec.draw_h
        lo, hi = spec.lo, spec.hi
        start_pad_smp, end_pad_smp, base_name = spec.start_pad_smp, spec.end_pad_smp, spec.base_name
        keep_fill = QColor(68, 204, 204, 26)
        keep_border = QPen(QColor(68, 204, 204, 190), 1)
        start_fill = QColor(85, 165, 255, 45)
        end_fill = QColor(230, 162, 60, 45)
        label_pen = QColor(150, 235, 235, 225)
        painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        fm = painter.fontMetrics()
        badge_left = x0 + draw_w - 138
        for idx in range(lo, hi):
            reg = regions[idx]
            rx0 = max(x0, x0 + self._sample_to_x(max(reg.start_sample, self._view_start), draw_w))
            rx1 = min(x0 + draw_w, x0 + self._sample_to_x(min(reg.end_sample, self._view_end), draw_w))
            rw = rx1 - rx0
            if rw <= 0:
                continue
            painter.fillRect(int(rx0), y0, int(rw), dh, keep_fill)
            if start_pad_smp > 0 and reg.start_sample > 0:
                px1 = min(rx1, x0 + self._sample_to_x(min(reg.start_sample + start_pad_smp, reg.end_sample), draw_w))
                if px1 > rx0:
                    painter.fillRect(int(rx0), y0, int(px1 - rx0), dh, start_fill)
            if end_pad_smp > 0 and reg.end_sample < self._total_samples:
                px0 = max(rx0, x0 + self._sample_to_x(max(reg.end_sample - end_pad_smp, reg.start_sample), draw_w))
                if rx1 > px0:
                    painter.fillRect(int(px0), y0, int(rx1 - px0), dh, end_fill)
            painter.setPen(keep_border)
            painter.drawRect(int(rx0), y0, max(1, int(rw) - 1), dh - 1)
            if rw >= 42 and dh >= 28 and base_name:
                lbl = f"{base_name}-{idx + 1:02d}"
                elided = fm.elidedText(lbl, Qt.TextElideMode.ElideMiddle, max(0, int(rw) - 8))
                text_w = fm.horizontalAdvance(elided)
                label_y = y0 + (28 if (rx0 + 4 + text_w > badge_left and dh >= 44) else 12)
                painter.setPen(label_pen)
                painter.drawText(int(rx0 + 4), label_y, elided)

    def _paint_strip_threshold_lines(
        self,
        painter: QPainter,
        x0: int,
        draw_w: int,
        draw_h: float,
        thr_db: float,
        *,
        ch_range: tuple[int, int] | None = None,
        badge_y: int = 4,
    ) -> None:
        if self._display_mode == "spectrogram" or self._num_channels <= 0 or draw_h <= 0:
            return
        thr_lin = float(10.0 ** (thr_db / 20.0))
        lane_h, _ = self._lane_layout(draw_h)
        pen = QPen(QColor(230, 162, 60, 175), 1, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        c_start, c_end = ch_range if ch_range is not None else (0, self._num_channels)
        for ch in range(max(0, c_start), min(self._num_channels, c_end)):
            y_off = ch * lane_h - self._vscroll_px
            if y_off + lane_h <= 0 or y_off >= draw_h:
                continue
            mid_y = y_off + lane_h / 2.0
            dy = thr_lin * (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * self._vscale
            y_hi = max(y_off + 1, min(y_off + lane_h - 1, mid_y - dy))
            y_lo = max(y_off + 1, min(y_off + lane_h - 1, mid_y + dy))
            if 0 <= y_hi < draw_h:
                painter.drawLine(x0, int(round(y_hi)), x0 + draw_w, int(round(y_hi)))
            if 0 <= y_lo < draw_h:
                painter.drawLine(x0, int(round(y_lo)), x0 + draw_w, int(round(y_lo)))
        lbl = f"\u00b1Threshold: {thr_db:.1f} dB"
        painter.setFont(QFont("Consolas", 7))
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(lbl) + 8
        rx = x0 + draw_w - tw - 6
        painter.fillRect(int(rx), badge_y, int(tw), 14, QColor(30, 24, 14, 210))
        painter.setPen(QColor(240, 192, 96, 235))
        painter.drawText(int(rx + 4), badge_y + 10, lbl)

    def _paint_governing_peak(self, painter: QPainter, x0: int, draw_w: int, draw_h: float) -> None:
        if self._total_samples <= 0 or self._governing_peak_sample < 0:
            return
        if not (self._view_start <= self._governing_peak_sample <= self._view_end):
            return
        px = x0 + self._sample_to_x(self._governing_peak_sample, draw_w)
        if not (x0 <= px <= x0 + draw_w):
            return
        color = QColor("#cc77ff")
        painter.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
        painter.drawLine(px, 0, px, int(draw_h))
        painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        painter.setPen(color)
        label = "Peak"
        lw = painter.fontMetrics().horizontalAdvance(label)
        lx = px + 3 if px + 3 + lw <= x0 + draw_w else px - 3 - lw
        painter.drawText(int(lx), 12, label)

    def _paint_playback_cursor(self, painter: QPainter, x0: int, draw_w: int, draw_h: float) -> None:
        if self._total_samples <= 0:
            return
        cursor_x = x0 + self._sample_to_x(self._cursor_sample, draw_w)
        if not (x0 <= cursor_x <= x0 + draw_w):
            return
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.drawLine(cursor_x, 0, cursor_x, int(draw_h))
        if self._cursor_y_value is None:
            return
        cursor_y, cursor_label = self._cursor_y_readout(draw_h)
        if not (0 <= cursor_y <= int(draw_h)):
            return
        painter.setPen(QPen(QColor(255, 255, 255, 80), 1, Qt.PenStyle.DotLine))
        painter.drawLine(x0, cursor_y, x0 + draw_w, cursor_y)
        if not cursor_label:
            return
        painter.setFont(QFont("Consolas", 7))
        painter.setPen(QColor(255, 255, 255, 180))
        cfm = painter.fontMetrics()
        clw = cfm.horizontalAdvance(cursor_label)
        lx = cursor_x + 6 if cursor_x + 6 + clw <= x0 + draw_w else cursor_x - 6 - clw
        ly = cursor_y - 4 if cursor_y - 4 - cfm.ascent() >= 0 else cursor_y + cfm.ascent() + 4
        painter.drawText(int(lx), int(ly), cursor_label)

    def _cursor_y_readout(self, draw_h: float) -> tuple[int, str]:
        if self._display_mode == "spectrogram":
            mel_min = self._spec_renderer.mel_view_min
            mel_range = self._spec_renderer.mel_view_max - mel_min
            if mel_range > 0 and draw_h > 0:
                frac = (self._cursor_y_value - mel_min) / mel_range
                freq = self._spec_renderer.hz_for_axis(self._cursor_y_value)
                label = f"{freq / 1000:.1f} kHz" if freq >= 1000 else f"{freq:.0f} Hz"
                return int(draw_h * (1.0 - frac)), label
            return -1, ""
        nch = self._num_channels
        if nch > 0 and draw_h > 0 and self._cursor_y_value is not None:
            lane_h, _ = self._lane_layout(draw_h)
            ch = min(self._cursor_y_channel, nch - 1)
            mid_y = ch * lane_h - self._vscroll_px + lane_h / 2.0
            scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * self._vscale
            amp = abs(self._cursor_y_value)
            label = f"{20.0 * np.log10(amp):.1f} dBFS" if amp > 0 else "-\u221e dBFS"
            return int(mid_y - self._cursor_y_value * scale), label
        return -1, ""

    def _paint_mouse_crosshair(
        self, painter: QPainter, w: int, x0: int, draw_w: int, draw_h: float
    ) -> None:
        mx, my = self._mouse_x, self._mouse_y
        if my >= draw_h:
            return
        painter.setPen(QPen(QColor(200, 200, 200, 60), 1, Qt.PenStyle.DashLine))
        painter.drawLine(0, my, w, my)
        if mx >= 0:
            painter.drawLine(mx, 0, mx, int(draw_h))
            sample = self._x_to_sample(mx - x0, draw_w)
            if self._samplerate > 0:
                secs = sample / self._samplerate
                m = int(secs) // 60
                s = secs - m * 60
                time_label = f"{m}:{s:05.2f} ({sample:,})"
                painter.setFont(QFont("Consolas", 7))
                painter.setPen(QColor(200, 200, 200, 180))
                tfm = painter.fontMetrics()
                ttw = tfm.horizontalAdvance(time_label)
                lx = max(x0, min(mx - ttw // 2, x0 + draw_w - ttw))
                painter.drawText(int(lx), tfm.ascent() + 2, time_label)
        if self._display_mode == "spectrogram":
            self._spec_renderer.draw_freq_guide(painter, self._make_spec_ctx(x0, draw_w, int(draw_h)), my)
        elif self._num_channels > 0 and draw_h > 0:
            lane_h, _ = self._lane_layout(draw_h)
            self._wf_renderer.draw_db_guide(
                painter, self._make_wf_ctx(x0, draw_w, int(draw_h)), self._num_channels, lane_h, my
            )

    # ── Qt event handlers ──────────────────────────────────────────────────

    def resizeEvent(self, event):
        if not self._is_resizing:
            self._is_resizing = True
            self._stale_pixmap = self._bg_pixmap
        self._sync_vertical_scroll()
        self._resize_timer.start()
        # Invalidate deferred to _flush_resize for fast-draft dragging
        super().resizeEvent(event)

    def _flush_resize(self):
        """Called when the 150ms debounce timer expires after a resize drag."""
        self._is_resizing = False
        self._stale_pixmap = None
        self._wf_renderer.invalidate()
        self._spec_renderer.invalidate()
        self._invalidate_bg()

    def mousePressEvent(self, event):
        self.setFocus()
        if self._total_samples > 0 and event.button() == Qt.LeftButton:
            x0, draw_w = self._draw_area()
            h = self.height()
            draw_h = h - self._MARGIN_BOTTOM
            my = event.position().y()
            sample = self._x_to_sample(event.position().x() - x0, draw_w)
            self._cursor_sample = sample
            if self._display_mode == "spectrogram":
                mel_min = self._spec_renderer.mel_view_min
                mel_max = self._spec_renderer.mel_view_max
                mel_range = mel_max - mel_min
                if draw_h > 0 and mel_range > 0:
                    frac = max(0.0, min(1.0 - my / draw_h, 1.0))
                    self._cursor_y_value = mel_min + frac * mel_range
                else:
                    self._cursor_y_value = None
            else:
                nch = self._num_channels
                if nch > 0 and draw_h > 0 and 0 <= my < draw_h:
                    lane_h, _ = self._lane_layout(draw_h)
                    ch = int((my + self._vscroll_px) / lane_h) if lane_h > 0 else 0
                    ch = max(0, min(ch, nch - 1))
                    mid_y = ch * lane_h - self._vscroll_px + lane_h / 2.0
                    scale = (lane_h / 2.0) * WAVEFORM_AMPLITUDE_FILL * self._vscale
                    if scale > 0:
                        self._cursor_y_value = (mid_y - my) / scale
                        self._cursor_y_channel = ch
                    else:
                        self._cursor_y_value = None
                else:
                    self._cursor_y_value = None
            # The playhead and its readout are painted over the cached plot.
            self.update()
            self.position_clicked.emit(sample)

    def mouseMoveEvent(self, event):
        """Show tooltip when hovering over an issue region or marker."""
        self._mouse_x = int(event.position().x())
        self._mouse_y = int(event.position().y())
        self.update()
        if self._total_samples <= 0:
            QToolTip.hideText()
            return
        x0, draw_w = self._draw_area()
        h = self.height()
        draw_h = h - self._MARGIN_BOTTOM
        mx = event.position().x()
        my = event.position().y()
        nch = self._num_channels
        sample = self._x_to_sample(mx - x0, draw_w)
        view_len = self._view_end - self._view_start
        tolerance = int(view_len / max(draw_w, 1) * 5)
        tips: list[str] = []
        _MARKER_PX_TOL = 6
        if self._governing_peak_sample >= 0:
            gp_px = x0 + self._sample_to_x(self._governing_peak_sample, draw_w)
            if abs(mx - gp_px) <= _MARKER_PX_TOL:
                pk_s = f"{self._governing_peak_db:.1f} dBFS" if self._governing_peak_db is not None else ""
                tips.append(f"Governing peak: {pk_s}".strip())
        if self._display_mode == "waveform":
            if self._show_markers and self._wf_renderer.peak_sample >= 0:
                peak_px = x0 + self._sample_to_x(self._wf_renderer.peak_sample, draw_w)
                if abs(mx - peak_px) <= _MARKER_PX_TOL:
                    tips.append(f"Peak: {self._wf_renderer.peak_db:.1f} dBFS")
            if self._show_markers and self._wf_renderer.rms_max_sample >= 0:
                rms_px = x0 + self._sample_to_x(self._wf_renderer.rms_max_sample, draw_w)
                if abs(mx - rms_px) <= _MARKER_PX_TOL:
                    tips.append(f"Max RMS: {self._wf_renderer.rms_max_db:.1f} dBFS")
        lane_h, _ = self._lane_layout(draw_h)
        for issue in self._issues:
            if issue.label not in self._enabled_overlays:
                continue
            s_start = issue.sample_start
            s_end = issue.sample_end if issue.sample_end is not None else s_start
            if sample < s_start - tolerance or sample > s_end + tolerance:
                continue
            top, bottom = issue_y_bounds(
                issue,
                draw_h,
                self._display_mode,
                nch,
                self._spec_renderer.mel_view_min,
                self._spec_renderer.mel_view_max,
                self._spec_renderer.band != "full",
                freq_scale=self._spec_renderer.freq_scale,
                vscroll_px=self._vscroll_px,
                lane_height=lane_h if self._display_mode == "waveform" else None,
            )
            if not top <= my < bottom or not x0 <= mx < x0 + draw_w:
                continue
            tip_title = getattr(issue, "tooltip_title", None)
            tip_detail = getattr(issue, "tooltip_detail", None)
            if tip_title and tip_detail:
                tips.append(f"{tip_title}\n{tip_detail}")
            else:
                tips.append(issue.description)
        if tips:
            QToolTip.showText(event.globalPosition().toPoint(), "\n".join(tips), self)
        else:
            QToolTip.hideText()

    def leaveEvent(self, event):
        self._mouse_x = -1
        self._mouse_y = -1
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if self._total_samples <= 0:
            event.ignore()
            return
        mods = event.modifiers()
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta == 0:
            event.ignore()
            return
        ctrl = bool(mods & Qt.ControlModifier)
        shift = bool(mods & Qt.ShiftModifier)
        alt = bool(mods & Qt.AltModifier)
        if ctrl and shift:
            self._wheel_vertical_zoom(event, delta)
        elif ctrl:
            self._wheel_horizontal_zoom(event, delta)
        elif shift and alt:
            self._wheel_freq_scroll(delta)
        elif shift:
            self._wheel_horizontal_scroll(delta)
        elif self._wheel_vertical_lane_scroll(delta):
            pass
        else:
            event.ignore()
            return
        event.accept()

    def _wheel_vertical_lane_scroll(self, delta: int) -> bool:
        if self._display_mode != "waveform":
            return False
        _, _, max_scroll = self._compute_vertical_scroll_state()
        if max_scroll <= 0:
            return False
        step = max(self._MIN_LANE_HEIGHT, int(round(abs(delta) / 120.0 * self._MIN_LANE_HEIGHT * 1.5)))
        # Wheel down (delta < 0) scrolls down (+step); wheel up (delta > 0) scrolls up (-step)
        offset = -step if delta > 0 else step
        if self._invert_v:
            offset = -offset
        self.set_vertical_scroll(self._vscroll_px + offset)
        return True

    def _wheel_vertical_zoom(self, event, delta: int) -> None:
        if self._display_mode == "spectrogram":
            draw_h = self.height() - self._MARGIN_BOTTOM
            mel_range = self._spec_renderer.mel_view_max - self._spec_renderer.mel_view_min
            anchor_mel = None
            if draw_h > 0 and mel_range > 0:
                frac = max(0.0, min(1.0 - event.position().y() / draw_h, 1.0))
                anchor_mel = self._spec_renderer.mel_view_min + frac * mel_range
            self._spec_renderer.freq_zoom(2 / 3 if delta > 0 else 3 / 2, anchor_mel, self._samplerate)
        else:
            self._vscale = min(self._vscale * 1.25, 20.0) if delta > 0 else max(self._vscale / 1.25, 0.1)
        self._invalidate_bg()

    def _wheel_horizontal_zoom(self, event, delta: int) -> None:
        x0, draw_w = self._draw_area()
        mx = event.position().x()
        frac = max(0.0, min((mx - x0) / max(draw_w, 1), 1.0))
        anchor_sample = max(self._view_start, min(self._x_to_sample(mx - x0, draw_w), self._view_end))
        view_len = self._view_end - self._view_start
        new_len = (
            max(view_len * 2 // 3, 100)
            if delta > 0
            else min(view_len * 3 // 2, self._total_samples)
        )
        if new_len == view_len:
            return
        new_start = int(anchor_sample - frac * new_len)
        new_end = new_start + new_len
        if new_start < 0:
            new_start, new_end = 0, min(new_len, self._total_samples)
        if new_end > self._total_samples:
            new_end = self._total_samples
            new_start = max(0, new_end - new_len)
        self._view_start = new_start
        self._view_end = new_end
        self._wf_renderer.invalidate()
        self._invalidate_bg()

    def _wheel_freq_scroll(self, delta: int) -> None:
        if self._display_mode != "spectrogram":
            return
        mel_range = self._spec_renderer.mel_view_max - self._spec_renderer.mel_view_min
        scroll = mel_range / 8
        if delta < 0:
            scroll = -scroll
        if self._invert_v:
            scroll = -scroll
        self._spec_renderer.scroll_freq(scroll, self._samplerate)
        self._invalidate_bg()

    def _wheel_horizontal_scroll(self, delta: int) -> None:
        view_len = self._view_end - self._view_start
        scroll_amount = max(1, view_len // 8)
        if delta < 0:
            scroll_amount = -scroll_amount
        if self._invert_h:
            scroll_amount = -scroll_amount
        new_start = self._view_start + scroll_amount
        new_end = self._view_end + scroll_amount
        if new_start < 0:
            new_start, new_end = 0, min(view_len, self._total_samples)
        if new_end > self._total_samples:
            new_end = self._total_samples
            new_start = max(0, new_end - view_len)
        self._view_start = new_start
        self._view_end = new_end
        self._wf_renderer.invalidate_rms_only()
        if not self._scroll_pending:
            self._scroll_pending = True
            self._scroll_timer.start()

    def _flush_scroll(self):
        self._scroll_pending = False
        self._invalidate_bg()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_R:
            self._zoom_at_guide(zoom_in=True)
        elif key == Qt.Key_T:
            self._zoom_at_guide(zoom_in=False)
        else:
            super().keyPressEvent(event)

    def _zoom_at_guide(self, zoom_in: bool):
        if self._total_samples <= 0:
            return
        view_len = self._view_end - self._view_start
        x0, draw_w = self._draw_area()
        if self._mouse_x >= 0:
            frac = max(0.0, min((self._mouse_x - x0) / max(draw_w, 1), 1.0))
            anchor = max(self._view_start,
                         min(self._x_to_sample(self._mouse_x - x0, draw_w),
                             self._view_end))
        else:
            anchor = max(self._view_start, min(self._cursor_sample, self._view_end))
            frac = (anchor - self._view_start) / max(view_len, 1)
        new_len = (max(view_len * 2 // 3, 100) if zoom_in
                   else min(view_len * 3 // 2, self._total_samples))
        if new_len == view_len:
            return
        new_start = int(anchor - frac * new_len)
        new_end = new_start + new_len
        if new_start < 0:
            new_start = 0
            new_end = min(new_len, self._total_samples)
        if new_end > self._total_samples:
            new_end = self._total_samples
            new_start = max(0, new_end - new_len)
        self._view_start = new_start
        self._view_end = new_end
        self._wf_renderer.invalidate()
        self._invalidate_bg()

    # ── Zoom / vertical-scale public API ───────────────────────────────────

    def zoom_fit(self):
        """Reset horizontal zoom and vertical scale to show the entire file."""
        self._view_start = 0
        self._view_end = self._total_samples
        self._vscale = self._fit_vscale
        self._spec_renderer.reset_freq_view(self._samplerate)
        self._wf_renderer.invalidate()
        self._invalidate_bg()

    def zoom_in(self):
        """Zoom in 2× centered on the cursor."""
        view_len = self._view_end - self._view_start
        if view_len <= 100:
            return
        center = max(self._view_start, min(self._cursor_sample, self._view_end))
        new_len = max(view_len // 2, 100)
        new_start = center - new_len // 2
        new_end = new_start + new_len
        if new_start < 0:
            new_start = 0
            new_end = new_len
        if new_end > self._total_samples:
            new_end = self._total_samples
            new_start = max(0, new_end - new_len)
        self._view_start = new_start
        self._view_end = new_end
        self._wf_renderer.invalidate()
        self._invalidate_bg()

    def zoom_out(self):
        """Zoom out 2× centered on the cursor."""
        view_len = self._view_end - self._view_start
        if view_len >= self._total_samples:
            return
        center = max(self._view_start, min(self._cursor_sample, self._view_end))
        new_len = min(view_len * 2, self._total_samples)
        new_start = center - new_len // 2
        new_end = new_start + new_len
        if new_start < 0:
            new_start = 0
            new_end = min(new_len, self._total_samples)
        if new_end > self._total_samples:
            new_end = self._total_samples
            new_start = max(0, new_end - new_len)
        self._view_start = new_start
        self._view_end = new_end
        self._wf_renderer.invalidate()
        self._invalidate_bg()

    def scale_up(self):
        """Increase vertical amplitude scale / zoom freq in (spectrogram)."""
        if self._display_mode == "spectrogram":
            self._spec_renderer.freq_zoom(
                2 / 3, self._cursor_y_value, self._samplerate)
        else:
            self._vscale = min(self._vscale * 1.5, 20.0)
        self._invalidate_bg()

    def scale_down(self):
        """Decrease vertical amplitude scale / zoom freq out (spectrogram)."""
        if self._display_mode == "spectrogram":
            self._spec_renderer.freq_zoom(
                3 / 2, self._cursor_y_value, self._samplerate)
        else:
            self._vscale = max(self._vscale / 1.5, 0.1)
        self._invalidate_bg()

    # ── Public setters ─────────────────────────────────────────────────────

    def set_rms_data(self, window_samples: int):
        """Set the RMS window size."""
        self._rms_window_samples = max(window_samples, 0)
        self._wf_renderer.set_rms_window(window_samples)
        self._invalidate_bg()

    def toggle_markers(self, on: bool):
        self._show_markers = on
        self._invalidate_bg()

    def toggle_rms_lr(self, on: bool):
        self._show_rms_lr = on
        self._invalidate_bg()

    def toggle_rms_avg(self, on: bool):
        self._show_rms_avg = on
        self._invalidate_bg()

    def set_enabled_overlays(self, labels: set[str]):
        self._enabled_overlays = set(labels)
        self._invalidate_bg()

    def set_display_mode(self, mode: str):
        if mode not in ("waveform", "spectrogram"):
            return
        self._display_mode = mode
        self._spec_renderer.invalidate()
        self._sync_vertical_scroll()
        self._invalidate_bg()

    def set_invert_scroll(self, mode: str):
        self._invert_h = mode in ("horizontal", "both")
        self._invert_v = mode in ("vertical", "both")

    def set_wf_antialias(self, enabled: bool):
        self._wf_antialias = enabled
        self._invalidate_bg()

    def set_wf_line_width(self, width: int):
        self._wf_line_width = max(1, min(width, 3))
        self._invalidate_bg()

    def set_colormap(self, name: str):
        self._spec_renderer.set_colormap(name)
        self._invalidate_bg()

    def set_spec_fft(self, n_fft: int):
        if n_fft == self._spec_renderer.spec_n_fft:
            return
        self._spec_renderer.set_n_fft(n_fft)
        self._recompute_spectrogram()

    def set_spec_window(self, window: str):
        if window == self._spec_renderer.spec_window:
            return
        self._spec_renderer.set_window(window)
        self._recompute_spectrogram()

    def set_spec_db_floor(self, val: float):
        self._spec_renderer.set_db_floor(val)
        self._invalidate_bg()

    def set_spec_db_ceil(self, val: float):
        self._spec_renderer.set_db_ceil(val)
        self._invalidate_bg()

    def set_spec_freq_scale(self, scale: str, *, recompute: bool = True) -> bool:
        changed = self._spec_renderer.set_freq_scale(scale, self._samplerate)
        if changed:
            if recompute and self._channels and self._spec_renderer.band == "full":
                self._recompute_spectrogram(preserve_existing=True)
            else:
                self._invalidate_bg()
        return changed

    @property
    def spec_freq_scale(self) -> str:
        return self._spec_renderer.freq_scale

    def set_mix_band_overlay(
        self,
        state: MixBandState,
        *,
        gutter_visible: bool | None = None,
    ) -> None:
        new_gutter = self._mix_band_gutter_visible if gutter_visible is None else bool(gutter_visible)
        if state == self._mix_band_state and new_gutter == self._mix_band_gutter_visible:
            return
        self._mix_band_state = state
        self._mix_band_gutter_visible = new_gutter
        self._invalidate_bg()

    @property
    def spec_n_fft(self) -> int:
        return self._spec_renderer.spec_n_fft

    @property
    def spec_window(self) -> str:
        return self._spec_renderer.spec_window

    def _recompute_spectrogram(self, *, preserve_existing: bool = False):
        if not self._channels:
            return
        self._spec_renderer.recompute(
            self._channels, self._samplerate,
            on_done=self._invalidate_bg, parent=self,
            preserve_existing=preserve_existing,
        )
        self._invalidate_bg()
