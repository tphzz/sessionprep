"""Reusable waveform panel: preview header (with view controls) + WaveformWidget + transport bar."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QMargins, QPointF, QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPalette, QPixmap, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QBoxLayout,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QStyle,
    QStyleOptionToolButton,
    QStylePainter,
    QSplitter,
    QSizePolicy,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from sessionpreplib.audio_utils import (
    DEFAULT_FREQ_SCALE,
    FREQ_SCALE_LOG,
    VALID_FREQ_SCALES,
    format_duration,
)
from sessionpreplib.mix_bands import NEUTRAL_MIX_BANDS, MixBandState
from ..controls import FormActionButton
from ..helpers import fmt_time
from ..icons import icon, icon_path
from ..theme import COLORS, CONTENT_INSET, MONO_FONT_FAMILY
from .constants import spectrogram_colormap_rgb
from .loop_state import NEUTRAL_LOOP_STATE, WaveformLoopState
from .mix_band_strip import MixBandStrip
from .widget import WaveformWidget
from .source_selector import AuditionSourceSelector


_PREVIEW_CHEVRON_SIZE = 16


class _PreviewDisclosureButton(QToolButton):
    """Keep keyboard focus visible without making pointer clicks look selected."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("waveformPreviewDisclosure")
        self.setProperty("keyboardFocus", False)

    def paintEvent(self, _event):
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        if not option.icon.isNull():
            artwork = option.icon.pixmap(option.iconSize, self.devicePixelRatioF())
            scale = artwork.devicePixelRatio()
            aligned = QPixmap(artwork.size())
            aligned.setDevicePixelRatio(scale)
            aligned.fill(Qt.GlobalColor.transparent)
            # The shared menu centerline is one logical pixel below the
            # disclosure artwork's default Fusion placement.
            with QPainter(aligned) as painter:
                painter.drawPixmap(QPointF(0, round(scale) / scale), artwork)
            option.icon = QIcon(aligned)
        with QStylePainter(self) as painter:
            painter.drawComplexControl(QStyle.CC_ToolButton, option)

    def _set_keyboard_focus(self, enabled: bool) -> None:
        if self.property("keyboardFocus") == enabled:
            return
        self.setProperty("keyboardFocus", enabled)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def focusInEvent(self, event):
        self._set_keyboard_focus(event.reason() in (
            Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason))
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._set_keyboard_focus(False)
        super().focusOutEvent(event)

    def mousePressEvent(self, event):
        self._set_keyboard_focus(False)
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        self._set_keyboard_focus(True)
        super().keyPressEvent(event)


class _ViewControlRow(QWidget):
    """Waveform view controls in the preview header row, with a » overflow menu.

    The panel decides which controls are wanted (display mode, analysis mode);
    the row decides which of those fit. Controls that do not fit move, from the
    end, into the » menu: dropdowns become submenus and toggles checkable items
    that click the real button, so every existing signal path is kept.
    """

    SPACING = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self._controls: list[QWidget] = []
        self._wanted: dict[QWidget, bool] = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(self.SPACING, 0, self.SPACING, 0)
        layout.setSpacing(self.SPACING)
        self.more_button = QToolButton(self)
        self.more_button.setText("\u00bb")
        self.more_button.setToolTip("More view controls")
        self.more_button.setAccessibleName("More view controls")
        self.more_button.setAutoRaise(True)
        self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more_button.setObjectName("waveformMoreViewControls")
        # "»" already says "more"; no extra menu arrow (approved design).
        self.more_button.setStyleSheet(
            "QToolButton#waveformMoreViewControls::menu-indicator { image: none; width: 0; }")
        self.more_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.more_menu = QMenu(self.more_button)
        self.more_menu.setToolTipsVisible(True)
        self.more_menu.aboutToShow.connect(self._fill_menu)
        self.more_button.setMenu(self.more_menu)
        self.more_button.hide()
        layout.addWidget(self.more_button)
        layout.addStretch(1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def add_control(self, control: QWidget) -> None:
        layout = self.layout()
        if isinstance(layout, QBoxLayout):
            idx = layout.indexOf(self.more_button)
            if isinstance(control, QLabel):
                layout.insertWidget(idx, control, 0, Qt.AlignmentFlag.AlignVCenter)
            else:
                layout.insertWidget(idx, control)
        self._controls.append(control)
        self._wanted[control] = True

    @property
    def controls(self) -> list[QWidget]:
        return list(self._controls)

    def set_wanted(self, control: QWidget, wanted: bool) -> None:
        """Show or hide a control by panel logic (it may still overflow)."""
        self._wanted[control] = bool(wanted)
        self.updateGeometry()  # sizeHint depends on the wanted controls
        self._relayout()

    def is_wanted(self, control: QWidget) -> bool:
        return self._wanted.get(control, False)

    def overflowed(self) -> list[QWidget]:
        """Wanted controls currently moved into the » menu."""
        return [c for c in self._controls if self._wanted[c] and c.isHidden()]

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        margins = self.layout().contentsMargins()
        return QSize(margins.left() + self.more_button.sizeHint().width() + margins.right(),
                     hint.height())

    def sizeHint(self):
        hint = super().sizeHint()
        margins = self.layout().contentsMargins()
        wanted = [c for c in self._controls if self._wanted[c]]
        width = sum(c.sizeHint().width() for c in wanted) + self.SPACING * max(0, len(wanted) - 1)
        return QSize(margins.left() + width + margins.right(), hint.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout()

    def event(self, event):
        # A control's text change (e.g. "Detector Overlays (n)") posts a layout
        # request without resizing the row: re-check what fits.
        result = super().event(event)
        if event.type() == QEvent.LayoutRequest:
            self._relayout()
        return result

    def _relayout(self) -> None:
        layout = self.layout()
        margins = layout.contentsMargins() if layout is not None else QMargins()
        available = self.width() - margins.left() - margins.right()
        wanted = [c for c in self._controls if self._wanted[c]]
        widths = [c.sizeHint().width() for c in wanted]
        total = sum(widths) + self.SPACING * max(0, len(wanted) - 1)
        fits = len(wanted)
        if total > available:
            # Reserve the » button, then keep the leading controls that fit.
            room = available - self.more_button.sizeHint().width()
            used, fits = 0, 0
            for width in widths:
                needed = used + width + self.SPACING
                if needed > room:
                    break
                used, fits = needed, fits + 1
        shown = set(wanted[:fits])
        # Show » first so focus leaving an overflowing control can land on it.
        overflow = fits < len(wanted)
        self.more_button.setVisible(overflow)
        focused = QApplication.focusWidget()
        for control in self._controls:
            visible = control in shown
            if control.isHidden() == visible:
                control.setVisible(visible)
        if overflow and focused and any(
                c.isHidden() and (c is focused or c.isAncestorOf(focused)) for c in self._controls):
            self.more_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _fill_menu(self) -> None:
        # PySide's QMenu.clear() can destroy a borrowed QAction, including a
        # submenu's menuAction(). The toolbar still needs those on the next track.
        for action in self.more_menu.actions():
            if action.parent() is not self.more_menu:
                self.more_menu.removeAction(action)
        self.more_menu.clear()
        for control in self.overflowed():
            if isinstance(control, AuditionSourceSelector):
                action = QWidgetAction(self.more_menu)
                group = QWidget(self.more_menu)
                layout = QVBoxLayout(group)
                layout.setContentsMargins(12, 5, 12, 7)
                layout.setSpacing(4)
                layout.addWidget(QLabel("Audition source", group))
                selector = AuditionSourceSelector(group)
                layout.addWidget(selector, 0, Qt.AlignmentFlag.AlignLeft)
                selector.set_corrected(control.buttons[1].isChecked())
                selector.buttons[1].setEnabled(control.buttons[1].isEnabled())
                selector.buttons[1].setToolTip(control.buttons[1].toolTip())
                selector.selected.connect(control.selected)
                control.selected.connect(selector.set_corrected)
                group.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                group.setFocusProxy(selector)
                action.setText("Audition source")
                action.setDefaultWidget(group)
                self.more_menu.addAction(action)
                self.more_menu.addSeparator()
                continue
            if control.objectName() == "spectrogramRange":
                self._menu_label("Spectrogram range")
                if isinstance(control, (QPushButton, QToolButton)):
                    spec_menu = control.menu()
                    if spec_menu is not None:
                        self.more_menu.addActions(spec_menu.actions())
                self._menu_label(control.property("legendText"), secondary=True)
                self.more_menu.addSeparator()
                continue
            if not isinstance(control, (QPushButton, QToolButton)):
                continue
            menu = control.menu()
            if menu is not None:
                menu.setTitle(control.text())
                menu_action = self.more_menu.addMenu(menu)
            else:
                menu_action = self.more_menu.addAction(control.text())
                menu_action.setCheckable(control.isCheckable())
                menu_action.setChecked(control.isChecked())
                menu_action.triggered.connect(lambda _checked=False, c=control: c.click())
            menu_action.setEnabled(control.isEnabled())
            menu_action.setToolTip(control.toolTip())

    def _menu_label(self, text, *, secondary=False):
        action = QWidgetAction(self.more_menu)
        action.setText(text)
        label = QLabel(text)
        label.setContentsMargins(12, 3, 12, 3)
        if secondary:
            label.setStyleSheet(f"color: {COLORS['metadata']};")
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        action.setDefaultWidget(label)
        self.more_menu.addAction(action)


class _TransportBar(QWidget):
    """Transport bar whose minimum width reflects its most compact tier."""

    def __init__(self, panel: WaveformPanel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._panel = panel

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        min_w = self._panel._transport_min_width()
        return QSize(min_w if min_w > 0 else hint.width(), hint.height())


class WaveformPanel(QWidget):
    """Composite widget: preview header + WaveformWidget + transport bar.

    The view controls sit in the preview header row after the disclosure (one
    row in both phases); controls that do not fit move into a » menu.

    Parameters
    ----------
    analysis_mode : bool
        When True, analysis-specific toolbar controls (Detector Overlays,
        Peak/RMS Max, RMS L/R, RMS AVG) are visible. When False they are
        hidden — suitable for Phase 1 or other contexts without analysis data.
    """

    # Signals forwarded from inner widgets / transport
    play_clicked = Signal()
    stop_clicked = Signal()
    position_clicked = Signal(int)
    display_mode_changed = Signal(str)
    audition_source_changed = Signal(bool)
    inspection_band_changed = Signal(str)
    spec_freq_scale_changed = Signal(str)
    mono_fold_changed = Signal(bool)
    mix_bands_changed = Signal(object)
    loop_changed = Signal(object)  # WaveformLoopState
    loop_region_committed = Signal(int)  # loop_start sample after drag-create / overlay quick-loop
    preview_retry = Signal()
    detach_requested = Signal()

    def __init__(self, analysis_mode: bool = True, parent=None):
        super().__init__(parent)
        self._analysis_mode = analysis_mode
        self._multi_track_mode = False
        self._expanded = True
        self._detached = False
        self._detachable = False
        self._content_available = False
        self._show_audition_source = False
        self.corrected = False
        self.inspection_band = "full"
        self._inspection_samplerate: int | None = None
        self._expanded_splitter_sizes: list[int] | None = None
        self._button_labelled_widths: dict[QPushButton, int] = {}
        self._updating_transport_compact: bool = False
        self._time_readout_args: tuple[int, int, int, bool] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.waveform = WaveformWidget()
        self.waveform.position_clicked.connect(self.position_clicked)
        self.waveform.spec_range_changed.connect(self._refresh_freq_scale_pill)
        self.waveform.spec_range_changed.connect(self._sync_loop_controls)
        self.waveform.mix_band_solo_toggled.connect(self._on_gutter_solo_toggled)
        self.waveform.mix_band_mute_toggled.connect(self._on_gutter_mute_toggled)
        self.waveform.gutter_eligibility_changed.connect(self._sync_mix_band_surface)
        self.waveform.spec_progress_changed.connect(self.set_spectrogram_progress)
        self.waveform.loop_state_changed.connect(self._on_waveform_loop_state_changed)
        self.waveform.loop_toggle_requested.connect(self.toggle_loop)
        self.waveform.loop_region_committed.connect(self.loop_region_committed)
        self.preview_header = self._build_preview_header()
        layout.addWidget(self.preview_header)
        self._body = QWidget()
        body_layout = QVBoxLayout(self._body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        self._view_toolbar = self._build_toolbar()
        header_layout = self.preview_header.layout()
        if isinstance(header_layout, QBoxLayout):
            header_layout.insertWidget(1, self._view_toolbar, 1)
        self._set_header_tab_order()
        self._spec_progress_row, self._spec_progress_bar = self._build_spec_progress_bar()
        body_layout.addWidget(self._spec_progress_row)
        if analysis_mode:
            self.preview_notice = QWidget()
            notice = QHBoxLayout(self.preview_notice)
            notice.setContentsMargins(CONTENT_INSET, 1, CONTENT_INSET, 1)
            self.preview_message = QLabel()
            self.preview_message.setWordWrap(True)
            notice.addWidget(self.preview_message, 1)
            self.preview_retry_button = FormActionButton("Retry")
            self.preview_retry_button.clicked.connect(self.preview_retry)
            notice.addWidget(self.preview_retry_button)
            self.preview_notice.hide()
            body_layout.addWidget(self.preview_notice)
        body_layout.addWidget(self._build_plot_area(), 1)
        self.mix_band_strip = MixBandStrip()
        self.mix_band_strip.hide()
        self.mix_band_strip.state_changed.connect(self._on_mix_bands_changed)
        self._legend_row = self._build_legend_footer(analysis_mode)
        body_layout.addWidget(self._legend_row)
        body_layout.addWidget(self.mix_band_strip)
        body_layout.addWidget(self._build_transport())
        self._header_badge: QWidget | None = None
        self._extra_transport_widgets: list[QWidget] = []
        self._body_layout = body_layout
        layout.addWidget(self._body, 1)
        self.disclosure_button.toggled.connect(self.set_expanded)

    def _build_spec_progress_bar(self) -> tuple[QWidget, QProgressBar]:
        row = QWidget(self)
        row.setObjectName("spectrogramProgressRow")
        row.setFixedHeight(3)
        row.setStyleSheet("QWidget#spectrogramProgressRow { background-color: #181a1e; }")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        bar = QProgressBar(row)
        bar.setObjectName("spectrogramProgressBar")
        bar.setRange(0, 1000)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(3)
        bar.setStyleSheet(
            "QProgressBar#spectrogramProgressBar { background-color: #181a1e; border: none; }"
            "QProgressBar#spectrogramProgressBar::chunk { background-color: #4499ff; }"
        )
        row_layout.addWidget(bar, 1)
        bar.hide()
        row.hide()
        return row, bar

    def _sync_spec_progress_margins(self) -> None:
        if not hasattr(self, "_spec_progress_row"):
            return
        lay = self._spec_progress_row.layout()
        if lay is not None:
            left_m, right_m = self.waveform.spectrogram_plot_horizontal_margins()
            lay.setContentsMargins(left_m, 0, right_m, 0)

    def _build_legend_footer(self, analysis_mode: bool) -> QWidget:
        row_widget = QWidget(self)
        row_widget.setObjectName("waveformLegendFooter")
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(32, 1, 6, 1)
        row.setSpacing(6)
        if analysis_mode:
            self.power_legend = QLabel(row_widget)
            self.power_legend.setStyleSheet(f"color: {COLORS['metadata']};")
            row.addWidget(self.power_legend, 1)
            for group in (self.cmap_group, self.floor_group, self.ceil_group):
                group.triggered.connect(self._update_power_legend)
        else:
            row.addStretch(1)
        self.gutter_reset_btn = QToolButton(row_widget)
        self.gutter_reset_btn.setObjectName("mixBandGutterResetBtn")
        self.gutter_reset_btn.setText("Reset bands")
        self.gutter_reset_btn.setFixedHeight(20)
        self.gutter_reset_btn.setEnabled(False)
        self.gutter_reset_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.gutter_reset_btn.installEventFilter(self)
        self.gutter_reset_btn.setAccessibleName("Reset mix-band filters")
        self.gutter_reset_btn.setToolTip("Reset all mix-band Solo/Mute filters (bit-exact neutral bypass)")
        self.gutter_reset_btn.setStyleSheet(
            "QToolButton#mixBandGutterResetBtn { background-color: #2f333a; color: #dddddd;"
            " border: 1px solid #4a4e56; border-radius: 3px; padding: 0 8px; font-size: 8pt; }"
            "QToolButton#mixBandGutterResetBtn:hover:enabled { background-color: #3d424b; color: #ffffff; }"
            "QToolButton#mixBandGutterResetBtn:disabled { background-color: #232529; color: #666a70;"
            " border-color: #34373d; }"
        )
        self.gutter_reset_btn.clicked.connect(self.mix_band_strip.reset)
        self.gutter_reset_btn.hide()
        row.addWidget(self.gutter_reset_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if analysis_mode:
            self._update_power_legend()
        else:
            row_widget.hide()
        return row_widget

    def set_spectrogram_progress(self, fraction: float | None) -> None:
        """Show or hide the 3 px plot-aligned streaming progress bar and compact header pill."""
        if fraction is None or not (0.0 <= float(fraction) < 1.0):
            self._spec_progress_bar.hide()
            self._spec_progress_row.hide()
            self.spec_progress_label.hide()
            return
        clamped = max(0.0, min(1.0, float(fraction)))
        self._sync_spec_progress_margins()
        self._spec_progress_bar.setValue(int(round(clamped * 1000)))
        self._spec_progress_row.setVisible(self._expanded)
        self._spec_progress_bar.setVisible(self._expanded)
        pct = max(0, min(99, int(round(clamped * 100))))
        self.spec_progress_label.setText(f"Rendering\u2026 {pct}%")
        self.spec_progress_label.setVisible(self._expanded and self.width() >= 560)

    def _build_plot_area(self) -> QWidget:
        """Build the horizontal plot row: WaveformWidget + auto-hiding vertical scrollbar."""
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        row_layout.addWidget(self.waveform, 1)

        self._vscroll_container = QWidget()
        self._vscroll_container.setObjectName("waveformVerticalScrollContainer")
        # Use QPalette rather than setStyleSheet so child QScrollBar keeps _DesktopStyle painting.
        pal = self._vscroll_container.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg"]))
        self._vscroll_container.setPalette(pal)
        self._vscroll_container.setAutoFillBackground(True)
        sb_layout = QVBoxLayout(self._vscroll_container)
        sb_layout.setContentsMargins(0, 0, 0, WaveformWidget._MARGIN_BOTTOM)
        sb_layout.setSpacing(0)
        self._vscroll_bar = QScrollBar(Qt.Orientation.Vertical)
        self._vscroll_bar.setObjectName("waveformVerticalScrollBar")
        self._vscroll_bar.setSingleStep(WaveformWidget._MIN_LANE_HEIGHT)
        self._vscroll_bar.valueChanged.connect(self.waveform.set_vertical_scroll)
        sb_layout.addWidget(self._vscroll_bar, 1)
        self._vscroll_container.setVisible(False)
        row_layout.addWidget(self._vscroll_container, 0)

        self.waveform.vertical_scroll_changed.connect(self._on_waveform_vscroll_changed)
        return row_widget

    def _on_waveform_vscroll_changed(self, value: int, page_step: int, max_scroll: int) -> None:
        self._vscroll_bar.blockSignals(True)
        self._vscroll_bar.setRange(0, max(0, max_scroll))
        self._vscroll_bar.setPageStep(max(1, page_step))
        self._vscroll_bar.setValue(max(0, min(value, max(0, max_scroll))))
        self._vscroll_bar.blockSignals(False)
        self._vscroll_container.setVisible(max_scroll > 0)

    def add_header_tool_button(self, button: QToolButton) -> None:
        """Append a checkable tool button into the canonical header's overflow-aware control row."""
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.installEventFilter(self)
        self._view_toolbar.add_control(button)
        self._set_header_tab_order()

    @staticmethod
    def make_multi_track_badge(parent: QWidget | None = None) -> QLabel:
        """Create the canonical right-aligned blue multi-track summary pill."""
        badge = QLabel("", parent)
        badge.setObjectName("multiTrackSummaryBadge")
        badge.setProperty("wantedVisible", False)
        badge.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        badge.setStyleSheet(
            "QLabel#multiTrackSummaryBadge { background-color: #1b3550; color: #a6d4ff; "
            "border: 1px solid #35608a; border-radius: 10px; padding: 2px 9px; "
            "margin-right: 6px; font-size: 8.5pt; }"
        )
        return badge

    def set_header_status_badge(self, widget: QWidget) -> None:
        """Place a compact status pill directly before the 5 zoom buttons in the header."""
        header_row = self.preview_header.layout()
        if isinstance(header_row, QHBoxLayout):
            widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            first_zoom_idx = header_row.indexOf(self._zoom_buttons[0]) if self._zoom_buttons else -1
            insert_idx = first_zoom_idx if first_zoom_idx >= 0 else max(1, header_row.count())
            header_row.insertWidget(insert_idx, widget, 0, Qt.AlignmentFlag.AlignVCenter)
            self._header_badge = widget
            widget.setVisible(self._expanded and bool(widget.property("wantedVisible")))

    def insert_body_banner(self, widget: QWidget) -> None:
        """Insert a strip/banner widget at the top of the collapsible body above the waveform."""
        self._body_layout.insertWidget(0, widget)

    def add_transport_control(self, widget: QWidget) -> None:
        """Insert an extra transport control beside ``_play_mode_combo`` before ``time_label``."""
        t_lay = self._transport.layout()
        if isinstance(t_lay, QHBoxLayout):
            idx = t_lay.indexOf(self.time_label)
            if idx >= 0:
                t_lay.insertWidget(idx, widget)
            else:
                t_lay.addWidget(widget)
            self._extra_transport_widgets.append(widget)
            widget.installEventFilter(self)
            set_tier = getattr(widget, "set_prefix_tier", None)
            if callable(set_tier):
                set_tier(getattr(self, "_transport_tier", 0))
            self._transport.updateGeometry()
            self.updateGeometry()
            self._update_transport_compact()

    def set_header_control_wanted(self, control: QWidget, wanted: bool) -> None:
        """Show or hide a view-toolbar control cleanly through the public API."""
        self._view_toolbar.set_wanted(control, wanted)

    def set_transport_control_visible(self, widget: QWidget, visible: bool) -> None:
        """Show or hide an extra transport control and recalculate compact Play/Stop width."""
        widget.setVisible(visible)
        self._transport.updateGeometry()
        self.updateGeometry()
        self._update_transport_compact()

    def _build_preview_header(self) -> QWidget:
        header = QWidget()
        header.setObjectName("waveformPreviewHeader")
        header.setFixedHeight(32)
        header.setStyleSheet("""
            #waveformPreviewHeader { background: #2d2d2d; border-bottom: 1px solid #555; }
            QToolButton { color: #ddd; background: transparent; border: 2px solid transparent;
                          padding: 0 6px; }
            QToolButton:hover { background: #3a3a3a; }
            QToolButton[keyboardFocus="true"]:focus { border-color: #4499ff; }
            QToolButton#waveformPreviewDisclosure:focus { border-color: transparent; }
            QToolButton#waveformPreviewDisclosure[keyboardFocus="true"]:focus {
                border-color: #4499ff;
            }
            QToolButton:disabled { color: #aaa; }
        """)
        row = QHBoxLayout(header)
        row.setContentsMargins(CONTENT_INSET, 0, CONTENT_INSET, 0)
        row.setSpacing(0)
        self.disclosure_button = _PreviewDisclosureButton()
        self.disclosure_button.setText("Waveform preview")
        self.disclosure_button.setAccessibleName("Waveform preview")
        self.disclosure_button.setToolTip("Show or hide the waveform preview")
        self.disclosure_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.disclosure_button.setIcon(icon("chevron-down"))
        self.disclosure_button.setIconSize(QSize(_PREVIEW_CHEVRON_SIZE, _PREVIEW_CHEVRON_SIZE))
        self.disclosure_button.setCheckable(True)
        self.disclosure_button.setChecked(True)
        self.disclosure_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.disclosure_button.setFixedHeight(32)
        row.addWidget(self.disclosure_button)
        # The view-control row (inserted at index 1, stretch 1) takes the free
        # width; while it is hidden (collapsed) this stretch keeps the
        # disclosure left and the zoom group packed at the right.
        row.addStretch()
        self.spec_progress_label = QLabel("", header)
        self.spec_progress_label.setObjectName("spectrogramProgressPill")
        self.spec_progress_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.spec_progress_label.setStyleSheet(
            "QLabel#spectrogramProgressPill { background-color: #1b3550; color: #a6d4ff;"
            " border: 1px solid #35608a; border-radius: 10px; padding: 2px 9px;"
            " margin-right: 6px; font-size: 8.5pt; }"
        )
        self.spec_progress_label.hide()
        row.addWidget(self.spec_progress_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self._zoom_buttons: list[QToolButton] = []
        for name, tooltip, callback in (
            ("fit", "Fit waveform", self.waveform.zoom_fit),
            ("zoom-in", "Zoom in at cursor", self.waveform.zoom_in),
            ("zoom-out", "Zoom out at cursor", self.waveform.zoom_out),
            ("scale-up", "Scale up (vertical)", self.waveform.scale_up),
            ("scale-down", "Scale down (vertical)", self.waveform.scale_down),
        ):
            button = QToolButton()
            button.setIcon(icon(name))
            button.setIconSize(QSize(20, 20))
            button.setFixedSize(32, 32)
            button.setToolTip(tooltip)
            button.setAccessibleName(tooltip)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.installEventFilter(self)
            button.clicked.connect(callback)
            row.addWidget(button)
            self._zoom_buttons.append(button)

        self.detach_btn = QToolButton()
        self.detach_btn.setObjectName("waveformDetachButton")
        self.detach_btn.setIcon(icon("detach"))
        self.detach_btn.setIconSize(QSize(20, 20))
        self.detach_btn.setFixedSize(32, 32)
        self.detach_btn.setToolTip("Detach waveform preview into a separate window")
        self.detach_btn.setAccessibleName("Detach waveform preview")
        self.detach_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.detach_btn.installEventFilter(self)
        self.detach_btn.clicked.connect(self.detach_requested)
        self.detach_btn.setVisible(False)
        row.addWidget(self.detach_btn)
        return header

    def _set_header_tab_order(self) -> None:
        """Keyboard order follows the row: disclosure, view controls, », zoom, detach."""
        chain = [self.disclosure_button, *self._view_toolbar.controls,
                 self._view_toolbar.more_button, *self._zoom_buttons, self.detach_btn]
        self._view_toolbar.more_button.installEventFilter(self)
        for control in self._view_toolbar.controls:
            if isinstance(control, QAbstractButton):
                control.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                control.installEventFilter(self)
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    def set_detachable(self, detachable: bool) -> None:
        """Show or hide the right-edge Detach/Re-attach button."""
        self._detachable = bool(detachable)
        self.detach_btn.setVisible(self._detachable)

    def _set_vertical_policy_preserving_stretch(self, policy: QSizePolicy.Policy) -> None:
        sp = self.sizePolicy()
        sp.setHorizontalPolicy(QSizePolicy.Policy.Preferred)
        sp.setVerticalPolicy(policy)
        self.setSizePolicy(sp)

    def set_detached_ui(self, detached: bool) -> None:
        """Adapt header controls for detached floating-window vs docked state."""
        self._detached = bool(detached)
        self.disclosure_button.setVisible(not self._detached)
        if self._detached:
            self.detach_btn.setIcon(icon("attach"))
            self.detach_btn.setToolTip("Re-attach waveform preview to main window")
            self.detach_btn.setAccessibleName("Re-attach waveform preview")
            self.setMaximumHeight(16777215)
            self._set_vertical_policy_preserving_stretch(QSizePolicy.Policy.Expanding)
        else:
            self.detach_btn.setIcon(icon("detach"))
            self.detach_btn.setToolTip("Detach waveform preview into a separate window")
            self.detach_btn.setAccessibleName("Detach waveform preview")
        self.detach_btn.setVisible(self._detachable)

    def is_detached(self) -> bool:
        return self._detached

    def is_expanded(self) -> bool:
        return self._expanded

    def set_audition_available(self, available: bool, reason="", *, show=True):
        self._show_audition_source = show
        self._view_toolbar.set_wanted(
            self.source_selector, show and self._analysis_mode and not self._multi_track_mode
        )
        self.source_selector.buttons[1].setEnabled(available)
        self.source_selector.buttons[1].setToolTip("" if available else reason)
        if not available:
            self.set_corrected(False)

    def set_corrected(self, corrected: bool):
        self.corrected = corrected
        self.source_selector.set_corrected(corrected)

    def _choose_source(self, corrected):
        if self.corrected != corrected:
            self.set_corrected(corrected)
            self.audition_source_changed.emit(corrected)

    def set_preview_notice(self, text="", *, retry=False):
        self.preview_message.setText(text)
        self.preview_retry_button.setVisible(retry)
        self.preview_notice.setVisible(bool(text))

    def _update_power_legend(self):
        floor = self.floor_group.checkedAction().data()
        ceil = self.ceil_group.checkedAction().data()
        cmap_name = str(self.cmap_group.checkedAction().data())
        labels = []
        for level in sorted({floor, ceil, *(db for db in (-60, -30) if floor < db < ceil)}):
            idx = max(0, min(255, round(255 * (level - floor) / max(1, ceil - floor))))
            r, g, b = spectrogram_colormap_rgb(cmap_name, idx)
            labels.append(f'<span style="color:#{r:02x}{g:02x}{b:02x}">■</span> {level:g}')
        self.power_legend.setText("dBFS &nbsp; " + " &nbsp; ".join(labels))
        description = f"dBFS  {floor:g} … {ceil:g} · both sources"
        self.power_legend.setAccessibleName(description)
        self.band_btn.setProperty("legendText", description)
        if hasattr(self, "mix_bands_toggle"):
            self._sync_mix_band_surface()
        else:
            self._sync_legend_footer_visibility()

    def _sync_legend_footer_visibility(self) -> None:
        show_legend = bool(
            hasattr(self, "power_legend")
            and self._analysis_mode
            and self.spec_action.isChecked()
            and self.width() > 400
        )
        if hasattr(self, "power_legend"):
            self.power_legend.setVisible(show_legend)
        show_gutter_reset = bool(
            hasattr(self, "gutter_reset_btn")
            and hasattr(self, "mix_bands_toggle")
            and self.mix_bands_toggle.isChecked()
            and self.waveform.is_interactive_gutter_active()
        )
        if hasattr(self, "gutter_reset_btn"):
            self.gutter_reset_btn.setVisible(show_gutter_reset)
            self.gutter_reset_btn.setEnabled(self.mix_band_strip.state.has_override)
        if hasattr(self, "_legend_row"):
            self._legend_row.setVisible(show_legend or show_gutter_reset)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_mix_band_surface()
        self._sync_spec_progress_margins()

    def set_inspection_rate(self, samplerate):
        self._inspection_samplerate = int(samplerate) if samplerate else None
        high = self.band_actions["high"]
        high.setEnabled(samplerate > 40000)
        if self.inspection_band == "high" and not high.isEnabled():
            self._choose_band("full")
        if hasattr(self, "freq_scale_pill"):
            self._update_freq_scale_pill(
                self.waveform.spec_freq_scale,
                samplerate=samplerate,
                native=self._analysis_mode,
            )

    def _choose_band(self, band):
        self.inspection_band = band
        self.band_actions[band].setChecked(True)
        self.band_btn.setText(self.band_actions[band].text())
        for menu in self._spec_transform_menus:
            menu.setEnabled(band == "full")
        if hasattr(self, "freq_scale_pill"):
            self._view_toolbar.set_wanted(self.freq_scale_pill, self.spec_action.isChecked() and band == "full")
        self._sync_mix_band_surface()
        self.inspection_band_changed.emit(band)

    def set_spec_freq_scale(
        self, scale: str, *, emit: bool = False, recompute_if_loaded: bool = False
    ) -> None:
        """Select full-range spectrogram frequency scale ('log' | 'mel') in UI & renderer."""
        if scale not in VALID_FREQ_SCALES:
            return
        for act in self.freq_scale_group.actions():
            if act.data() == scale:
                act.setChecked(True)
                break
        self._update_freq_scale_pill(scale)
        recompute = bool(
            recompute_if_loaded
            and self.waveform._display_mode == "spectrogram"
            and self.waveform._channels
        )
        self.waveform.set_spec_freq_scale(scale, recompute=recompute)
        if emit:
            self.spec_freq_scale_changed.emit(scale)

    def _refresh_freq_scale_pill(self) -> None:
        self._inspection_samplerate = None
        if hasattr(self, "freq_scale_pill"):
            self._update_freq_scale_pill(self.waveform.spec_freq_scale)

    def _update_freq_scale_pill(
        self,
        scale: str,
        *,
        samplerate: int | None = None,
        native: bool | None = None,
    ) -> None:
        sr = int(
            samplerate
            if samplerate is not None
            else (self._inspection_samplerate or getattr(self.waveform, "_samplerate", 0) or 0)
        )
        is_native = bool(
            native
            if native is not None
            else (
                getattr(self.waveform._spec_renderer, "_native_range", False)
                or (self._analysis_mode and self._inspection_samplerate is not None)
            )
        )
        if sr > 50000 and is_native:
            upper_lbl = f"{sr / 2000:g} kHz"
        elif 0 < sr < 40000:
            upper_lbl = f"{sr / 2000:g} kHz"
        else:
            upper_lbl = "20 kHz"
        prefix = "Log" if scale == FREQ_SCALE_LOG else "Mel"
        self.freq_scale_pill.setText(f"{prefix} \u00b7 20 Hz\u2013{upper_lbl}")

    def _on_spec_freq_scale_triggered(self, action: QAction) -> None:
        scale = str(action.data())
        if scale not in VALID_FREQ_SCALES:
            return
        self._update_freq_scale_pill(scale)
        self.spec_freq_scale_changed.emit(scale)

    def set_content_available(self, available: bool) -> None:
        """Update data availability without overriding the user's disclosure."""
        self._content_available = available
        self.disclosure_button.setAccessibleDescription(
            "Audio preview available" if available else "No preview audio available")
        if not available:
            self.play_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)
        self._sync_loop_controls()

    def set_expanded(self, expanded: bool) -> None:
        """Change visibility only; retain the waveform, workers and viewport."""
        expanded = bool(expanded)
        if self._detached and not expanded:
            return
        if self._expanded == expanded:
            return
        parent = self.parentWidget()
        splitter = parent if isinstance(parent, QSplitter) else None
        index = splitter.indexOf(self) if splitter else -1
        if splitter and index >= 0:
            splitter.setCollapsible(index, False)
        if not expanded and splitter and index >= 0:
            self._expanded_splitter_sizes = splitter.sizes()
        self._expanded = expanded
        self.disclosure_button.setChecked(expanded)
        self.disclosure_button.setIcon(icon("chevron-down" if expanded else "chevron-up"))
        self._body.setVisible(expanded)
        self._view_toolbar.setVisible(expanded)
        if self._header_badge is not None:
            self._header_badge.setVisible(expanded and bool(self._header_badge.property("wantedVisible")))
        self.setMaximumHeight(16777215 if expanded else 32)
        self._set_vertical_policy_preserving_stretch(
            QSizePolicy.Policy.Expanding if expanded else QSizePolicy.Policy.Fixed
        )
        if not expanded and splitter and index >= 0 and self._expanded_splitter_sizes is not None:
            sizes = list(self._expanded_splitter_sizes)
            header_height = self.preview_header.height()
            remaining = max(0, sum(sizes) - header_height)
            other_height = max(1, sum(size for i, size in enumerate(sizes) if i != index))
            splitter.setSizes([
                header_height if i == index else round(size * remaining / other_height)
                for i, size in enumerate(sizes)
            ])
        if expanded and splitter and index >= 0:
            saved_sizes = self._expanded_splitter_sizes
            if saved_sizes is None:
                cur_sizes = splitter.sizes()
                total = sum(cur_sizes)
                height = min(280, max(180, total // 3))
                others = max(1, total - cur_sizes[index])
                target_sizes = [max(0, round(size * (total - height) / others))
                                if i != index else height for i, size in enumerate(cur_sizes)]
            else:
                target_sizes = list(saved_sizes)
            available = sum(splitter.sizes())
            previous = sum(target_sizes)
            if available > 0 and previous > 0:
                target_sizes = [round(size * available / previous) for size in target_sizes]
            splitter.setSizes(target_sizes)
        if not expanded:
            self.spec_progress_label.hide()
        self.updateGeometry()

    def _build_toolbar(self) -> _ViewControlRow:
        toolbar = _ViewControlRow()
        toggle_style = (
            "QToolButton:checked { background-color: #2a6db5;"
            " color: #ffffff; }"
        )
        chevron = icon_path("chevron-down").as_posix()
        dropdown_style = (
            "QToolButton { padding-right: 21px; }"
            "QToolButton::menu-indicator { subcontrol-position: right center;"
            " subcontrol-origin: padding; right: 7px; top: 2px;"
            f" width: {_PREVIEW_CHEVRON_SIZE}px; height: {_PREVIEW_CHEVRON_SIZE}px;"
            f' image: url("{chevron}"); }}'
        )

        if self._analysis_mode:
            self.source_selector = AuditionSourceSelector()
            self.source_selector.selected.connect(self._choose_source)
            toolbar.add_control(self.source_selector)
            toolbar.set_wanted(self.source_selector, False)

        self._build_display_mode_control(toolbar, dropdown_style)
        self._build_spec_settings_control(toolbar, dropdown_style)
        self._build_wf_settings_control(toolbar, dropdown_style)
        self._build_analysis_overlay_controls(toolbar, dropdown_style, toggle_style)

        if not self._analysis_mode:
            for control in self._analysis_controls():
                toolbar.set_wanted(control, False)
        toolbar.setFixedHeight(32)
        return toolbar

    def _build_display_mode_control(self, toolbar: _ViewControlRow, dropdown_style: str) -> None:
        self.display_mode_btn = QToolButton()
        self.display_mode_btn.setText("Waveform")
        self.display_mode_btn.setToolTip("Switch between Waveform and Spectrogram display")
        self.display_mode_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.display_mode_btn.setAutoRaise(True)
        self.display_mode_btn.setStyleSheet(dropdown_style)
        display_menu = QMenu(self.display_mode_btn)
        self.wf_action = display_menu.addAction("Waveform")
        self.spec_action = display_menu.addAction("Spectrogram")
        self.wf_action.setCheckable(True)
        self.wf_action.setChecked(True)
        self.spec_action.setCheckable(True)
        self._display_group = QActionGroup(self)
        self._display_group.addAction(self.wf_action)
        self._display_group.addAction(self.spec_action)
        self._display_group.triggered.connect(self._on_display_mode_changed)
        self.display_mode_btn.setMenu(display_menu)
        self.display_mode_btn.setAccessibleName("Waveform display mode")
        toolbar.add_control(self.display_mode_btn)

    def _add_choice_submenu(
        self,
        menu: QMenu,
        title: str,
        choices: list[tuple[str, object]],
        default: object,
    ) -> tuple[QMenu, QActionGroup]:
        submenu = menu.addMenu(title)
        group = QActionGroup(self)
        for label, value in choices:
            act = submenu.addAction(label)
            act.setCheckable(True)
            act.setData(value)
            if value == default:
                act.setChecked(True)
            group.addAction(act)
        return submenu, group

    def _build_spec_settings_control(self, toolbar: _ViewControlRow, dropdown_style: str) -> None:
        self.spec_settings_btn = QToolButton()
        self.spec_settings_btn.setText("Display")
        self.spec_settings_btn.setToolTip("Configure spectrogram display parameters")
        self.spec_settings_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.spec_settings_btn.setAutoRaise(True)
        self.spec_settings_btn.setStyleSheet(dropdown_style)
        spec_menu = QMenu(self.spec_settings_btn)

        if self._analysis_mode:
            self._build_band_control(toolbar, dropdown_style)

        scale_menu, self.freq_scale_group = self._add_choice_submenu(
            spec_menu,
            "Frequency Scale",
            [("Logarithmic (20 Hz\u201320 kHz)", "log"), ("Mel", "mel")],
            DEFAULT_FREQ_SCALE,
        )
        self.freq_scale_group.triggered.connect(self._on_spec_freq_scale_triggered)
        fft_menu, self.fft_group = self._add_choice_submenu(
            spec_menu, "FFT Size", [(str(sz), sz) for sz in (512, 1024, 2048, 4096, 8192)], 2048
        )
        win_menu, self.win_group = self._add_choice_submenu(
            spec_menu,
            "Window",
            [("Hann", "hann"), ("Hamming", "hamming"), ("Blackman-Harris", "blackmanharris")],
            "hann",
        )
        self._spec_transform_menus = [scale_menu, fft_menu, win_menu]
        _, self.cmap_group = self._add_choice_submenu(
            spec_menu,
            "Color Theme",
            [(name, name.lower()) for name in ("Magma", "Viridis", "Grayscale")],
            "magma",
        )
        floor_default = -100 if self._analysis_mode else -80
        _, self.floor_group = self._add_choice_submenu(
            spec_menu,
            "dB Floor",
            [(f"{val} dB", val) for val in (-120, -100, -80, -60, -50, -40, -30, -20)],
            floor_default,
        )
        if self._analysis_mode:
            self.waveform.set_spec_db_floor(-100)
        _, self.ceil_group = self._add_choice_submenu(
            spec_menu,
            "dB Ceiling",
            [(f"{val} dB", val) for val in (-30, -20, -10, -5, 0)],
            0,
        )

        self.spec_settings_btn.setMenu(spec_menu)
        self.spec_settings_btn.setAccessibleName("Spectrogram display options")
        toolbar.add_control(self.spec_settings_btn)
        toolbar.set_wanted(self.spec_settings_btn, False)

        self.freq_scale_pill = QLabel("Log \u00b7 20 Hz\u201320 kHz")
        self.freq_scale_pill.setObjectName("spectrogramFreqScalePill")
        self.freq_scale_pill.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.freq_scale_pill.setStyleSheet(
            "QLabel#spectrogramFreqScalePill { color: #9ea4ad; background: #232528; "
            "border: 1px solid #3c3f45; border-radius: 3px; padding: 2px 7px; font-size: 8pt; }"
        )
        toolbar.add_control(self.freq_scale_pill)
        toolbar.set_wanted(self.freq_scale_pill, False)

    def _build_band_control(self, toolbar: _ViewControlRow, dropdown_style: str) -> None:
        self.band_btn = QToolButton()
        self.band_btn.setObjectName("spectrogramRange")
        self.band_btn.setText("Full range")
        self.band_btn.setAccessibleName("Spectrogram range")
        self.band_btn.setToolTip("Select the frequency range for both sources")
        self.band_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.band_btn.setAutoRaise(True)
        self.band_btn.setStyleSheet(dropdown_style)
        band_menu = QMenu(self.band_btn)
        self.band_btn.setMenu(band_menu)
        toolbar.add_control(self.band_btn)
        toolbar.set_wanted(self.band_btn, False)
        group = QActionGroup(band_menu)
        self.band_actions = {}
        for key, label in (("full", "Full range"), ("low", "0–100 Hz"), ("high", "20 kHz–Nyquist")):
            action = band_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(key == "full")
            action.setData(key)
            group.addAction(action)
            self.band_actions[key] = action
        group.triggered.connect(lambda action: self._choose_band(action.data()))

    def _build_wf_settings_control(self, toolbar: _ViewControlRow, dropdown_style: str) -> None:
        self.wf_settings_btn = QToolButton()
        self.wf_settings_btn.setText("Display")
        self.wf_settings_btn.setToolTip("Configure waveform display parameters")
        self.wf_settings_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.wf_settings_btn.setAutoRaise(True)
        self.wf_settings_btn.setStyleSheet(dropdown_style)
        wf_menu = QMenu(self.wf_settings_btn)

        self.wf_aa_action = wf_menu.addAction("Anti-Aliased Lines")
        self.wf_aa_action.setCheckable(True)
        self.wf_aa_action.setChecked(False)
        self.wf_aa_action.toggled.connect(self.waveform.set_wf_antialias)

        _, self.wf_thick_group = self._add_choice_submenu(
            wf_menu, "Line Thickness", [("Thin (1px)", 1), ("Normal (2px)", 2)], 1
        )
        self.wf_thick_group.triggered.connect(
            lambda a: self.waveform.set_wf_line_width(int(a.data()))
        )

        self.wf_settings_btn.setMenu(wf_menu)
        self.wf_settings_btn.setAccessibleName("Waveform display options")
        toolbar.add_control(self.wf_settings_btn)

    def _build_analysis_overlay_controls(
        self, toolbar: _ViewControlRow, dropdown_style: str, toggle_style: str
    ) -> None:
        self.overlay_btn = QToolButton()
        self.overlay_btn.setText("Detector Overlays")
        self.overlay_btn.setToolTip("Select detector overlays to display on the waveform")
        self.overlay_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.overlay_btn.setAutoRaise(True)
        self.overlay_btn.setStyleSheet(dropdown_style)
        self.overlay_menu = QMenu(self.overlay_btn)
        self.overlay_btn.setMenu(self.overlay_menu)
        self.overlay_btn.setAccessibleName("Detector overlays")
        toolbar.add_control(self.overlay_btn)

        def _make_toggle(text: str, tooltip: str, accessible: str, slot) -> QToolButton:
            btn = QToolButton()
            btn.setText(text)
            btn.setToolTip(tooltip)
            btn.setCheckable(True)
            btn.setChecked(False)
            btn.setAutoRaise(True)
            btn.setStyleSheet(toggle_style)
            btn.toggled.connect(slot)
            btn.setAccessibleName(accessible)
            toolbar.add_control(btn)
            return btn

        self.markers_toggle = _make_toggle(
            "Peak / RMS Max",
            "Toggle peak and maximum RMS markers on the waveform",
            "Peak / RMS Max markers",
            self.waveform.toggle_markers,
        )
        self.rms_lr_toggle = _make_toggle(
            "RMS L/R",
            "Toggle per-channel RMS envelope overlay",
            "RMS L/R envelopes",
            self.waveform.toggle_rms_lr,
        )
        self.rms_avg_toggle = _make_toggle(
            "RMS AVG",
            "Toggle combined (average) RMS envelope overlay",
            "RMS AVG envelope",
            self.waveform.toggle_rms_avg,
        )

    def _analysis_controls(self) -> tuple[QToolButton, ...]:
        return (self.overlay_btn, self.markers_toggle, self.rms_lr_toggle, self.rms_avg_toggle)

    # ------------------------------------------------------------------
    # Transport bar
    # ------------------------------------------------------------------

    _COMBO_MIN_WIDTH = 120
    _ICON_ONLY_WIDTH = 32
    _COMPACT_HYSTERESIS = 8
    _TRANSPORT_STYLE = (
        "#wfTransport { background-color: #2d2d2d; border-top: 1px solid #555; }"
        "QPushButton#waveformMonoToggle, QPushButton#waveformMixBandsToggle,"
        " QPushButton#waveformLoopToggle {"
        " padding: 0 8px; border: 1px solid #4a4e56; border-radius: 3px;"
        " background-color: #35383e; color: #dddddd; }"
        "QPushButton#waveformLoopToggle[iconOnly=\"true\"] { padding: 0; }"
        "QPushButton#waveformMonoToggle:hover:enabled,"
        " QPushButton#waveformMixBandsToggle:hover:enabled,"
        " QPushButton#waveformLoopToggle:hover:enabled {"
        " background-color: #41454d; border-color: #5f6570; color: #ffffff; }"
        "QPushButton#waveformMonoToggle:checked,"
        " QPushButton#waveformLoopToggle:checked {"
        " background-color: #2a6db5; border-color: #5caeff; color: #ffffff; }"
        "QPushButton#waveformMonoToggle:checked:hover:enabled,"
        " QPushButton#waveformLoopToggle:checked:hover:enabled {"
        " background-color: #357cc7; border-color: #7cc0ff; color: #ffffff; }"
        "QPushButton#waveformMixBandsToggle:checked,"
        " QPushButton#waveformMixBandsToggle[bandsActive=\"true\"] {"
        " background-color: #233c5a; border-color: #4499ff; color: #cce6ff; }"
        "QPushButton#waveformMixBandsToggle:checked:hover:enabled,"
        " QPushButton#waveformMixBandsToggle[bandsActive=\"true\"]:hover:enabled {"
        " background-color: #2c4c70; border-color: #66b0ff; color: #ffffff; }"
        "QPushButton#waveformMonoToggle:disabled,"
        " QPushButton#waveformLoopToggle:disabled {"
        " background-color: #282a2e; border-color: #383b41; color: #6c7078; }"
        "QWidget#waveformLoopSpanChip {"
        " background-color: #1b3550; border: 1px solid #35608a; border-radius: 11px; }"
        "QWidget#waveformLoopSpanChip[bypassed=\"true\"] {"
        " background-color: #26282d; border-color: #444850; }"
        "QToolButton#waveformLoopSpanBtn {"
        " background: transparent; border: none; color: #a6d4ff;"
        f" font-family: {MONO_FONT_FAMILY}; font-size: 8.5pt; padding: 1px 0 0 0; }}"
        "QToolButton#waveformLoopSpanBtn:hover { color: #ffffff; }"
        "QToolButton#waveformLoopSpanBtn[bypassed=\"true\"] { color: #9aa0aa; }"
        "QToolButton#waveformLoopClearBtn {"
        " background: transparent; border: none; border-radius: 9px;"
        " color: #7fb8ee; font-size: 10pt; font-weight: bold; padding: 0 0 1px 0; }"
        "QToolButton#waveformLoopClearBtn:hover { background-color: #35608a; color: #ffffff; }"
        "QToolButton#waveformLoopClearBtn[bypassed=\"true\"] { color: #9aa0aa; }"
        "QToolButton#waveformLoopClearBtn[bypassed=\"true\"]:hover {"
        " background-color: #3d424b; color: #ffffff; }"
        "QLabel#mixBandStatusPill {"
        " background-color: #1b3550; color: #a6d4ff; border: 1px solid #35608a;"
        " border-radius: 11px; padding: 0 9px; font-size: 8.5pt; }"
        "QLabel#mixBandStatusPill[mutedOnly=\"true\"] {"
        " background-color: #421f1f; color: #ffb3b3; border: 1px solid #7d3636; }"
    )

    def _build_transport(self) -> QWidget:
        transport = _TransportBar(self)
        transport.setObjectName("wfTransport")
        transport.installEventFilter(self)
        self._transport = transport
        self._transport_compact = False
        self._transport_tier = 0
        transport.setFixedHeight(32)
        transport.setStyleSheet(self._TRANSPORT_STYLE)
        layout = QHBoxLayout(transport)
        layout.setContentsMargins(CONTENT_INSET, 2, CONTENT_INSET, 2)
        layout.setSpacing(4)

        btn_h = 24
        self.play_btn = QPushButton("Play")
        self.play_btn.setFixedHeight(btn_h)
        self.play_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.play_btn.installEventFilter(self)
        self.play_btn.setIcon(icon("play"))
        self.play_btn.setIconSize(QSize(16, 16))
        self.play_btn.setAccessibleName("Play")
        self.play_btn.setToolTip("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self.play_clicked)
        layout.addWidget(self.play_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setFixedHeight(btn_h)
        self.stop_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.stop_btn.installEventFilter(self)
        self.stop_btn.setIcon(icon("stop"))
        self.stop_btn.setIconSize(QSize(16, 16))
        self.stop_btn.setAccessibleName("Stop")
        self.stop_btn.setToolTip("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_clicked)
        layout.addWidget(self.stop_btn)

        self.loop_btn = QPushButton("Loop")
        self.loop_btn.setObjectName("waveformLoopToggle")
        self.loop_btn.setProperty("iconOnly", False)
        self.loop_btn.setCheckable(True)
        self.loop_btn.setFixedHeight(btn_h)
        self.loop_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.loop_btn.installEventFilter(self)
        self.loop_btn.setIcon(icon("loop"))
        self.loop_btn.setIconSize(QSize(16, 16))
        self.loop_btn.setAccessibleName("Loop playback")
        self.loop_btn.setToolTip(
            "Toggle loop playback (L) — drag on waveform to set region, or click to loop current view"
        )
        self.loop_btn.setEnabled(False)
        self.loop_btn.clicked.connect(self._on_loop_btn_clicked)
        layout.addWidget(self.loop_btn)

        self._play_mode_combo = QComboBox()
        self._play_mode_combo.setFixedHeight(btn_h)
        self._play_mode_combo.setToolTip("Select playback channel routing")
        self._play_mode_combo.setMinimumWidth(self._COMBO_MIN_WIDTH)
        self._play_mode_combo.addItem("All channels", ("as_is", None))
        self._play_mode_combo.currentIndexChanged.connect(self._on_play_mode_changed)
        layout.addWidget(self._play_mode_combo)

        self._build_mix_band_transport_controls(layout, btn_h)
        return transport

    def _build_loop_span_chip(self) -> QWidget:
        chip = QWidget(self)
        chip.setObjectName("waveformLoopSpanChip")
        chip.setProperty("bypassed", False)
        chip.setFixedHeight(22)
        chip.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(chip)
        row.setContentsMargins(8, 0, 2, 0)
        row.setSpacing(3)

        self.loop_span_btn = QToolButton(chip)
        self.loop_span_btn.setObjectName("waveformLoopSpanBtn")
        self.loop_span_btn.setProperty("bypassed", False)
        self.loop_span_btn.setFixedHeight(20)
        self.loop_span_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.loop_span_btn.setIcon(icon("loop-chip-active"))
        self.loop_span_btn.setIconSize(QSize(12, 12))
        self.loop_span_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.loop_span_btn.installEventFilter(self)
        self.loop_span_btn.setToolTip("Click to zoom waveform to loop region")
        self.loop_span_btn.setAccessibleName("Zoom to loop region")
        self.loop_span_btn.clicked.connect(self.waveform.zoom_to_loop)
        row.addWidget(self.loop_span_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self.loop_clear_btn = QToolButton(chip)
        self.loop_clear_btn.setObjectName("waveformLoopClearBtn")
        self.loop_clear_btn.setProperty("bypassed", False)
        self.loop_clear_btn.setText("\u00d7")
        self.loop_clear_btn.setFixedSize(18, 18)
        self.loop_clear_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.loop_clear_btn.installEventFilter(self)
        self.loop_clear_btn.setToolTip("Clear loop region (Esc)")
        self.loop_clear_btn.setAccessibleName("Clear loop region")
        self.loop_clear_btn.clicked.connect(self.clear_loop)
        row.addWidget(self.loop_clear_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        chip.hide()
        return chip

    def _build_mix_band_transport_controls(self, layout: QHBoxLayout, btn_h: int) -> None:
        self.mono_toggle = QPushButton("\u25ce Mono")
        self.mono_toggle.setObjectName("waveformMonoToggle")
        self.mono_toggle.setCheckable(True)
        self.mono_toggle.setFixedHeight(btn_h)
        self.mono_toggle.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.mono_toggle.installEventFilter(self)
        self.mono_toggle.setAccessibleName("Mono fold-down")
        self.mono_toggle.setToolTip("Fold playback to mono ((L+R)/2) live without restarting playback")
        self.mono_toggle.toggled.connect(self._on_mono_toggled)
        layout.addWidget(self.mono_toggle)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setStyleSheet(
            f"color: #888888; font-family: {MONO_FONT_FAMILY}; font-size: 9pt; padding: 0 6px;"
        )
        layout.addWidget(self.time_label)

        self.loop_span_chip = self._build_loop_span_chip()
        layout.addWidget(self.loop_span_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch()

        self.mix_band_status_pill = QLabel("")
        self.mix_band_status_pill.setObjectName("mixBandStatusPill")
        self.mix_band_status_pill.setProperty("mutedOnly", False)
        self.mix_band_status_pill.setFixedHeight(22)
        self.mix_band_status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mix_band_status_pill.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.mix_band_status_pill.hide()
        layout.addWidget(self.mix_band_status_pill, 0, Qt.AlignmentFlag.AlignVCenter)

        self.mix_bands_toggle = QPushButton("Mix Bands")
        self.mix_bands_toggle.setObjectName("waveformMixBandsToggle")
        self.mix_bands_toggle.setCheckable(True)
        self.mix_bands_toggle.setFixedHeight(btn_h)
        self.mix_bands_toggle.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.mix_bands_toggle.installEventFilter(self)
        self.mix_bands_toggle.setProperty("bandsActive", False)
        self.mix_bands_toggle.setAccessibleName("Mix Bands")
        self.mix_bands_toggle.setToolTip(
            "Show or hide the 8-band monitoring crossover strip "
            "(48 dB/oct LR8, monitoring only; never alters exported audio)"
        )
        self.mix_bands_toggle.toggled.connect(self._on_mix_bands_toggled)
        layout.addWidget(self.mix_bands_toggle)

    def _uses_compact_time_readout(self, tier: int, show_samples: bool) -> bool:
        if tier >= 2:
            return True
        if tier == 1:
            return show_samples or any(
                not w.isHidden() for w in getattr(self, "_extra_transport_widgets", ())
            )
        return False

    def _format_time_readout_text(self, tier: int) -> str | None:
        if self._time_readout_args is None:
            return None
        sample_pos, total_samples, sr, show_samples = self._time_readout_args
        if total_samples <= 0 or sr <= 0:
            return "00:00 / 00:00"
        if self._uses_compact_time_readout(tier, show_samples):
            cur_s = max(0, int(sample_pos // sr))
            tot_s = max(0, int(total_samples // sr))
            return f"{cur_s // 60:02d}:{cur_s % 60:02d} / {tot_s // 60:02d}:{tot_s % 60:02d}"
        if show_samples:
            return f"{fmt_time(sample_pos / sr)} / {fmt_time(total_samples / sr)}  \u2022  {sample_pos:,}"
        return f"{format_duration(sample_pos, sr)} / {format_duration(total_samples, sr)}"

    def set_time_readout(
        self, sample_pos: int, total_samples: int, samplerate: int, *, show_samples: bool = False
    ) -> None:
        """Update transport timecode, compacting Phase 2 sample counters cleanly in Tiers 1–2."""
        prev_shape = self._time_readout_args[1:] if self._time_readout_args is not None else None
        new_shape = (int(total_samples), int(samplerate), bool(show_samples))
        self._time_readout_args = (int(sample_pos), *new_shape)
        text = self._format_time_readout_text(getattr(self, "_transport_tier", 0))
        if text is not None and text != self.time_label.text():
            self.time_label.setText(text)
        if prev_shape != new_shape:
            self._update_transport_compact()

    def _time_width_for_tier(self, tier: int) -> int:
        if self._time_readout_args is None:
            return self.time_label.sizeHint().width()
        _, total_samples, sr, show_samples = self._time_readout_args
        if total_samples <= 0 or sr <= 0:
            sample_text = "00:00 / 00:00"
        elif self._uses_compact_time_readout(tier, show_samples):
            tot_s = max(0, int(total_samples // sr))
            tot_str = f"{tot_s // 60:02d}:{tot_s % 60:02d}"
            sample_text = f"{tot_str} / {tot_str}"
        elif show_samples:
            tot_str = fmt_time(total_samples / sr)
            sample_text = f"{tot_str} / {tot_str}  \u2022  {total_samples:,}"
        else:
            tot_str = format_duration(total_samples, sr)
            sample_text = f"{tot_str} / {tot_str}"
        fm = self.time_label.fontMetrics()
        return fm.horizontalAdvance(sample_text) + 20

    def _loop_chip_width_for_tier(self, tier: int) -> int:
        state = self.waveform.loop_state
        if not state.has_region or tier >= 2:
            return 0
        span = state.format_span(
            self.waveform._total_samples, self.waveform._samplerate, compact=(tier == 1)
        )
        if not span:
            return 0
        fm = self.loop_span_btn.fontMetrics()
        return fm.horizontalAdvance(span) + 62

    def _transport_min_width(self) -> int:
        """Minimum width at the most compact tier (icon-only Play/Stop/Loop, Tier 2 extras)."""
        layout = self._transport.layout() if hasattr(self, "_transport") else None
        if layout is None or not hasattr(self, "time_label"):
            return 0
        margins = layout.contentsMargins()
        extra_w = sum(
            w.minimumSizeHint().width()
            for w in getattr(self, "_extra_transport_widgets", ())
            if not w.isHidden()
        )
        # Base Tier 2 visible widgets: Play, Stop, Loop, combo, Mono, time_label, Mix Bands (+ extras).
        visible_widgets = 7 + sum(
            1 for w in getattr(self, "_extra_transport_widgets", ()) if not w.isHidden()
        )
        time_w = self._time_width_for_tier(2)
        return (
            margins.left()
            + margins.right()
            + layout.spacing() * max(0, visible_widgets - 1)
            + self._ICON_ONLY_WIDTH * 3
            + self._COMBO_MIN_WIDTH
            + 30  # compact Mono glyph ("◎")
            + 62  # compact Mix Bands button ("Bands")
            + extra_w
            + time_w
        )

    def _transport_needed_width(self, *, icon_only: bool, extra_tier: int) -> int:
        """Compute stable transport width for a compaction tier from live hints."""
        layout = self._transport.layout()
        if layout is None:
            return 0
        margins = layout.contentsMargins()
        buttons = (
            self._ICON_ONLY_WIDTH * 3
            if icon_only
            else sum(self._labelled_width(b) for b in (self.play_btn, self.stop_btn, self.loop_btn))
        )
        extra_w = 0
        extra_count = 0
        for w in getattr(self, "_extra_transport_widgets", ()):
            if w.isHidden():
                continue
            extra_count += 1
            width_fn = getattr(w, "width_for_tier", None)
            extra_w += int(width_fn(extra_tier)) if callable(width_fn) else w.sizeHint().width()
        combo_w = max(self._COMBO_MIN_WIDTH, min(self._play_mode_combo.sizeHint().width(), 180))
        pill_needed = self.mix_band_strip.state.has_override or self.mono_fold
        pill_w = (
            self.mix_band_status_pill.sizeHint().width()
            if (extra_tier < 2 and pill_needed)
            else 0
        )
        chip_w = self._loop_chip_width_for_tier(extra_tier)
        visible_widgets = 7 + extra_count + (1 if pill_w > 0 else 0) + (1 if chip_w > 0 else 0)
        return (
            margins.left()
            + margins.right()
            + layout.spacing() * max(0, visible_widgets - 1)
            + buttons
            + combo_w
            + self._tier_toggle_width(self.mono_toggle)
            + self._tier_toggle_width(self.mix_bands_toggle)
            + pill_w
            + chip_w
            + extra_w
            + self._time_width_for_tier(extra_tier)
        )

    def _transport_full_width(self) -> int:
        """Width the transport needs with labelled Play/Stop/Loop buttons and full extra controls."""
        return self._transport_needed_width(icon_only=False, extra_tier=0)

    def _labelled_width(self, button: QPushButton) -> int:
        if not self._transport_compact:
            self._button_labelled_widths[button] = button.sizeHint().width()
        return self._button_labelled_widths.get(button, button.sizeHint().width())

    def _tier_toggle_width(self, button: QPushButton) -> int:
        live = button.sizeHint().width()
        if getattr(self, "_transport_tier", 0) < 2:
            self._button_labelled_widths[button] = live
            return live
        return max(self._button_labelled_widths.get(button, live), live)

    def _update_transport_compact(self) -> None:
        """Progressively compact Play/Stop/Loop and tiered extra controls with hysteresis."""
        if self._updating_transport_compact:
            return
        width = self._transport.width()
        if width <= 0:
            return
        self._updating_transport_compact = True
        try:
            tier0_need = self._transport_needed_width(icon_only=False, extra_tier=0)
            tier1_need = self._transport_needed_width(icon_only=True, extra_tier=1)
            hyst = self._COMPACT_HYSTERESIS
            cur = getattr(self, "_transport_tier", int(self._transport_compact))
            if width >= tier0_need + (hyst if cur > 0 else 0):
                target = 0
            elif width >= tier1_need + (hyst if cur > 1 else 0):
                target = 1
            else:
                target = 2
            if target == cur:
                time_text = self._format_time_readout_text(cur)
                if time_text is not None and time_text != self.time_label.text():
                    self.time_label.setText(time_text)
                return
            self._transport_tier = target
            compact = target > 0
            if compact != self._transport_compact:
                self._transport_compact = compact
                for button, label in (
                    (self.play_btn, "Play"),
                    (self.stop_btn, "Stop"),
                    (self.loop_btn, "Loop"),
                ):
                    if compact:
                        button.setText("")
                        button.setFixedWidth(self._ICON_ONLY_WIDTH)
                    else:
                        button.setMinimumWidth(0)
                        button.setMaximumWidth(16777215)
                        button.setText(label)
                self._set_widget_prop(self.loop_btn, "iconOnly", compact)
            for w in getattr(self, "_extra_transport_widgets", ()):
                set_tier = getattr(w, "set_prefix_tier", None)
                if callable(set_tier):
                    set_tier(target)
            time_text = self._format_time_readout_text(target)
            if time_text is not None:
                self.time_label.setText(time_text)
            self._sync_mix_band_indicators()
            self._sync_loop_controls()
        finally:
            self._updating_transport_compact = False

    @staticmethod
    def _set_widget_prop(widget: QWidget, name: str, value: object) -> None:
        if widget.property(name) == value:
            return
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    @property
    def loop_state(self) -> WaveformLoopState:
        return self.waveform.loop_state

    def effective_loop_samples(self) -> tuple[int, int] | None:
        """Return active sample loop ``(start, end)`` for the loaded waveform, or ``None``."""
        return self.waveform.loop_state.effective_loop_samples(
            self.waveform._total_samples, self.waveform._samplerate
        )

    def resolve_play_start(self, cursor: int, total_samples: int | None = None, samplerate: int | None = None) -> int:
        """Resolve playback start sample honoring pre-roll (< loop_start) and jump (>= loop_end)."""
        total = self.waveform._total_samples if total_samples is None else int(total_samples)
        sr = self.waveform._samplerate if samplerate is None else int(samplerate)
        return self.waveform.loop_state.resolve_play_start(cursor, total, sr)

    def set_loop_state(self, state: WaveformLoopState, *, emit: bool = True) -> None:
        self.waveform.set_loop_state(state, emit=False)
        self._sync_loop_controls()
        self._update_transport_compact()
        if emit:
            self.loop_changed.emit(self.waveform.loop_state)

    def clear_loop(self, *, emit: bool = True) -> None:
        """Clear any active or bypassed loop region."""
        if not self.waveform.loop_state.has_region:
            self._sync_loop_controls()
            return
        self.set_loop_state(NEUTRAL_LOOP_STATE, emit=emit)

    def toggle_loop(self) -> None:
        """Toggle Loop ON/OFF preserving bounds; creates viewport/track loop if none exists."""
        total = self.waveform._total_samples
        sr = self.waveform._samplerate
        if total <= 0 or sr <= 0:
            self._sync_loop_controls()
            return
        cur = self.waveform.loop_state
        if cur.has_region:
            self.set_loop_state(cur.with_enabled(not cur.enabled), emit=True)
            return
        vs = max(0, self.waveform._view_start)
        ve = min(total, self.waveform._view_end if self.waveform._view_end > vs else total)
        created = WaveformLoopState.from_samples(vs, ve, sr, enabled=True)
        if not created.has_region:
            created = WaveformLoopState.from_samples(0, total, sr, enabled=True)
        if created.has_region:
            self.set_loop_state(created, emit=True)
        else:
            self._sync_loop_controls()

    def _on_loop_btn_clicked(self) -> None:
        self.toggle_loop()

    def _on_waveform_loop_state_changed(self, _state: object) -> None:
        self._sync_loop_controls()
        self._update_transport_compact()
        self.loop_changed.emit(self.waveform.loop_state)

    def _sync_loop_controls(self) -> None:
        if not hasattr(self, "loop_btn"):
            return
        state = self.waveform.loop_state
        total = self.waveform._total_samples
        sr = self.waveform._samplerate
        can_loop = total > 0 and sr > 0
        self.loop_btn.setEnabled(can_loop)
        full_span = state.format_span(total, sr, compact=False) if (state.has_region and can_loop) else ""
        active = state.is_active and can_loop and bool(full_span)
        self.loop_btn.blockSignals(True)
        self.loop_btn.setChecked(active)
        self.loop_btn.blockSignals(False)
        self.loop_btn.setIcon(icon("loop-active" if active else "loop"))
        if full_span:
            status_lbl = "Loop ON" if active else "Loop OFF (preserved)"
            self.loop_btn.setToolTip(f"{status_lbl} \u00b7 {full_span} \u00b7 L toggle \u00b7 Esc clear")
        else:
            self.loop_btn.setToolTip(
                "Toggle loop playback (L) \u2014 drag on waveform to set region, or click to loop current view"
            )

        tier = getattr(self, "_transport_tier", 0)
        show_chip = bool(full_span) and tier < 2
        if show_chip:
            bypassed = not active
            chip_text = state.format_span(total, sr, compact=(tier == 1))
            self.loop_span_btn.setText(chip_text)
            self.loop_span_btn.setIcon(icon("loop-chip-muted" if bypassed else "loop-chip-active"))
            self._set_widget_prop(self.loop_span_chip, "bypassed", bypassed)
            self._set_widget_prop(self.loop_span_btn, "bypassed", bypassed)
            self._set_widget_prop(self.loop_clear_btn, "bypassed", bypassed)
            self.loop_span_btn.updateGeometry()
            self.loop_span_chip.adjustSize()
            self.loop_span_chip.updateGeometry()
        self.loop_span_chip.setVisible(show_chip)

    def _on_mono_toggled(self, checked: bool) -> None:
        self._sync_mix_band_indicators()
        self._update_transport_compact()
        self.mono_fold_changed.emit(bool(checked and self.mono_toggle.isEnabled()))

    def _on_gutter_solo_toggled(self, index: int) -> None:
        self.mix_band_strip.toggle_solo(index)

    def _on_gutter_mute_toggled(self, index: int) -> None:
        self.mix_band_strip.toggle_mute(index)

    def _sync_mix_band_surface(self, _eligible: bool | None = None) -> None:
        """Show either the interactive 124 px right gutter OR the bottom MixBandStrip, never both."""
        if not hasattr(self, "mix_bands_toggle"):
            return
        if getattr(self, "_syncing_mix_band_surface", False):
            self._mix_band_surface_dirty = True
            return
        self._syncing_mix_band_surface = True
        try:
            for _ in range(3):
                self._mix_band_surface_dirty = False
                checked = bool(self.mix_bands_toggle.isChecked())
                use_gutter = (
                    checked and self.inspection_band == "full" and self.waveform.is_interactive_gutter_active()
                )
                self.mix_band_strip.setVisible(checked and not use_gutter)
                self._sync_legend_footer_visibility()
                self._sync_spec_progress_margins()
                if not self._mix_band_surface_dirty:
                    break
        finally:
            self._syncing_mix_band_surface = False

    def _on_mix_bands_toggled(self, checked: bool) -> None:
        self.waveform.set_mix_band_overlay(self.mix_band_strip.state, gutter_visible=bool(checked))
        self._sync_mix_band_surface()
        self._sync_mix_band_indicators()
        self._update_transport_compact()

    def _on_mix_bands_changed(self, state: MixBandState) -> None:
        self.waveform.set_mix_band_overlay(state, gutter_visible=self.mix_bands_toggle.isChecked())
        self._sync_mix_band_surface()
        self._sync_mix_band_indicators()
        self._update_transport_compact()
        self.mix_bands_changed.emit(state)

    def _sync_mix_band_indicators(self) -> None:
        state = self.mix_band_strip.state
        active = state.has_override
        mono_active = self.mono_fold
        tier = getattr(self, "_transport_tier", 0)
        compact_badge = state.compact_badge()
        self.mono_toggle.setText("\u25ce" if tier >= 2 else "\u25ce Mono")
        show_badge_on_btn = active and (tier >= 2 or not self.mix_bands_toggle.isChecked())
        base_label = "Bands" if tier >= 2 else "Mix Bands"
        self.mix_bands_toggle.setText(
            f"{base_label} ({compact_badge})" if (show_badge_on_btn and compact_badge) else base_label
        )
        if self.mix_bands_toggle.property("bandsActive") != active:
            self.mix_bands_toggle.setProperty("bandsActive", active)
            self.mix_bands_toggle.style().unpolish(self.mix_bands_toggle)
            self.mix_bands_toggle.style().polish(self.mix_bands_toggle)

        parts = [p for p in (state.summary_text() if active else "", "Mono" if mono_active else "") if p]
        show_pill = bool(parts) and tier < 2
        if show_pill:
            self.mix_band_status_pill.setText(f"\u25cf {' \u00b7 '.join(parts)}")
            muted_only = active and ((state.solo_mask == 0) or (state.audible_mask == 0))
            if self.mix_band_status_pill.property("mutedOnly") != muted_only:
                self.mix_band_status_pill.setProperty("mutedOnly", muted_only)
                self.mix_band_status_pill.style().unpolish(self.mix_band_status_pill)
                self.mix_band_status_pill.style().polish(self.mix_band_status_pill)
        self.mix_band_status_pill.setVisible(show_pill)

    @property
    def mix_band_state(self) -> MixBandState:
        return self.mix_band_strip.state

    def reset_mix_bands(self) -> None:
        """Reset Mix-Band Solo/Mute to neutral bypass (called automatically on track switch)."""
        if self.mix_band_strip.state.has_override:
            self.mix_band_strip.reset()
        else:
            self.waveform.set_mix_band_overlay(NEUTRAL_MIX_BANDS, gutter_visible=self.mix_bands_toggle.isChecked())
            self._sync_mix_band_indicators()

    @property
    def mono_fold(self) -> bool:
        """True when live Mono fold-down is active on a multi-channel track."""
        return bool(self.mono_toggle.isEnabled() and self.mono_toggle.isChecked())

    @property
    def play_route(self) -> tuple[str, int | None]:
        """Channel routing selection independent of live Mono fold-down."""
        data = self._play_mode_combo.currentData()
        if data is None:
            return ("as_is", None)
        return data

    def eventFilter(self, watched, event):
        if watched is getattr(self, "_transport", None) and event.type() == QEvent.Resize:
            self._update_transport_compact()
        elif watched in getattr(self, "_extra_transport_widgets", ()) and event.type() in (
            QEvent.Type.Show,
            QEvent.Type.Hide,
            QEvent.Type.ShowToParent,
            QEvent.Type.HideToParent,
        ):
            self._update_transport_compact()
        elif (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(watched, QAbstractButton)
            and watched is not getattr(self, "disclosure_button", None)
            and watched.hasFocus()
        ):
            watched.clearFocus()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        if (
            event.key() == Qt.Key.Key_L
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and not event.isAutoRepeat()
            and not isinstance(
                QApplication.focusWidget(),
                (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox),
            )
        ):
            self.toggle_loop()
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Play-mode helpers
    # ------------------------------------------------------------------

    def _on_play_mode_changed(self, index: int):
        pass  # nothing extra needed; play_mode reads current data directly

    @property
    def play_mode(self) -> tuple[str, int | None]:
        """Return effective playback mode combining channel route and live Mono state."""
        mode, channel = self.play_route
        if self.mono_fold:
            if mode == "channel_as_is" and channel is not None:
                return ("channel_mono", channel)
            return ("mono", None)
        return (mode, channel)

    # Microsoft WAV channel order labels for common layouts
    _CHANNEL_LABELS: dict[int, list[str]] = {
        1: ["M"],
        2: ["L", "R"],
        4: ["L", "R", "BL", "BR"],
        6: ["L", "R", "C", "LFE", "BL", "BR"],
        8: ["L", "R", "C", "LFE", "BL", "BR", "SL", "SR"],
    }

    @staticmethod
    def _channel_name(n_channels: int, ch: int) -> str:
        """Return a display label for channel *ch* in an *n_channels* file."""
        labels = WaveformPanel._CHANNEL_LABELS.get(n_channels)
        if labels and ch < len(labels):
            return f"Ch {ch} ({labels[ch]})"
        return f"Ch {ch}"

    @staticmethod
    def format_track_channel_labels(
        name: str,
        orig_n_ch: int,
        channels_to_keep: list[int] | None = None,
    ) -> list[str]:
        """Return per-lane display labels for a track or selected channel subset."""
        names = WaveformPanel._CHANNEL_LABELS.get(orig_n_ch)
        if channels_to_keep is not None:
            return [
                f"{name} ({names[c]})" if names and c < len(names) else f"{name} (Ch{c})"
                for c in channels_to_keep
            ]
        return [
            f"{name} ({names[c]})" if names and c < len(names) else f"{name} (Ch{c})"
            for c in range(orig_n_ch)
        ]

    def update_play_mode_channels(
        self,
        n_channels: int,
        labels: list[str] | None = None,
        color_indices: list[int] | None = None,
    ):
        """Rebuild per-channel entries in the play-mode combo.

        Parameters
        ----------
        n_channels : int
            Total number of display channels.
        labels : list[str] or None
            Custom per-channel labels (e.g. for multi-track stacked display).
            If *None*, uses standard Microsoft WAV channel labels.
        """
        # Remember current channel route selection
        current = self.play_route

        self._play_mode_combo.blockSignals(True)

        # Keep first item ("All channels"), remove per-channel entries
        while self._play_mode_combo.count() > 1:
            self._play_mode_combo.removeItem(self._play_mode_combo.count() - 1)

        if n_channels > 1:
            # QComboBox has no real separator — use a disabled item as divider
            self._play_mode_combo.addItem("─────")
            sep_idx = self._play_mode_combo.count() - 1
            model = self._play_mode_combo.model()
            if isinstance(model, QStandardItemModel):
                sep_item = model.item(sep_idx)
                if sep_item is not None:
                    sep_item.setEnabled(False)

            for ch in range(n_channels):
                if labels and ch < len(labels):
                    name = f"Ch {ch} ({labels[ch]})"
                else:
                    name = self._channel_name(n_channels, ch)
                self._play_mode_combo.addItem(name, ("channel_as_is", ch))

        # Try to restore previous channel route
        restored = False
        for i in range(self._play_mode_combo.count()):
            if self._play_mode_combo.itemData(i) == current:
                self._play_mode_combo.setCurrentIndex(i)
                restored = True
                break
        if not restored:
            self._play_mode_combo.setCurrentIndex(0)

        self._play_mode_combo.blockSignals(False)

        is_mono_track = n_channels <= 1
        self.mono_toggle.setEnabled(not is_mono_track)
        self.mono_toggle.setToolTip(
            "Track is already mono"
            if is_mono_track
            else "Fold playback to mono ((L+R)/2) live without restarting playback"
        )
        if is_mono_track and self.mono_toggle.isChecked():
            self.mono_toggle.blockSignals(True)
            self.mono_toggle.setChecked(False)
            self.mono_toggle.blockSignals(False)

        self.waveform.set_channel_labels(labels)
        self.waveform.set_channel_color_indices(color_indices)
        self._sync_mix_band_indicators()
        self._update_transport_compact()

    # ------------------------------------------------------------------
    # Display mode (internal)
    # ------------------------------------------------------------------

    def _on_display_mode_changed(self, action: QAction):
        """Switch waveform display mode and toggle toolbar controls."""
        is_waveform = action == self.wf_action
        mode = "waveform" if is_waveform else "spectrogram"
        self.display_mode_btn.setText(action.text())
        self.waveform.set_display_mode(mode)

        # Hide waveform-only toolbar controls in spectrogram mode
        row = self._view_toolbar
        single_analysis = self._analysis_mode and not self._multi_track_mode
        row.set_wanted(self.wf_settings_btn, is_waveform)
        if hasattr(self, "band_btn"):
            row.set_wanted(self.band_btn, single_analysis and not is_waveform)
            self._update_power_legend()
        if self._analysis_mode:
            row.set_wanted(self.markers_toggle, single_analysis and is_waveform)
            row.set_wanted(self.rms_lr_toggle, single_analysis and is_waveform)
            row.set_wanted(self.rms_avg_toggle, single_analysis and is_waveform)
        # Show spectrogram-only controls
        row.set_wanted(self.spec_settings_btn, not is_waveform)
        if hasattr(self, "freq_scale_pill"):
            row.set_wanted(self.freq_scale_pill, not is_waveform and self.inspection_band == "full")
        if is_waveform:
            self.set_spectrogram_progress(None)
        self._sync_mix_band_surface()
        self.display_mode_changed.emit(mode)

    # ------------------------------------------------------------------
    # analysis_mode / multi-track mode setters
    # ------------------------------------------------------------------

    def set_multi_track_mode(self, enabled: bool) -> None:
        """Auto-hide single-track-only analysis controls while 2+ tracks are stacked."""
        flag = bool(enabled)
        if self._multi_track_mode == flag:
            return
        self._multi_track_mode = flag
        self._sync_analysis_toolbar_visibility()

    def set_analysis_mode(self, enabled: bool):
        """Show or hide analysis-specific toolbar controls."""
        self._analysis_mode = enabled
        self._sync_analysis_toolbar_visibility()

    def _sync_analysis_toolbar_visibility(self) -> None:
        single_analysis = self._analysis_mode and not self._multi_track_mode
        waveform_mode = self.wf_action.isChecked()
        if hasattr(self, "band_btn"):
            self._view_toolbar.set_wanted(
                self.source_selector, single_analysis and self._show_audition_source
            )
            self._view_toolbar.set_wanted(self.band_btn, single_analysis and not waveform_mode)
            self._update_power_legend()
        if hasattr(self, "freq_scale_pill"):
            self._view_toolbar.set_wanted(
                self.freq_scale_pill, not waveform_mode and self.inspection_band == "full"
            )
        for control in self._analysis_controls():
            # Waveform-only toggles stay hidden in spectrogram mode.
            wanted = single_analysis and (control is self.overlay_btn or waveform_mode)
            self._view_toolbar.set_wanted(control, wanted)
