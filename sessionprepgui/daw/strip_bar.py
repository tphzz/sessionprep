"""Responsive 2-tier Phase 3 Strip Silence live preview sub-bar and all-silent recovery banner."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QLocale, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.strip_silence import (
    STRIP_OVERRIDE_CUSTOM,
    STRIP_OVERRIDE_FOLLOW,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_FORCE_ON,
    StripSilenceParams,
)

from ..controls import FormActionButton, FormDoubleSpinBox, FormSpinBox
from ..theme import COLORS

_WRAP_BREAKPOINT_PX = 1400

_FOCUS_RING_STYLE = f"""
    QPushButton[keyboardFocus="true"]:focus, QComboBox:focus, QSlider:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 2px solid {COLORS['information']};
    }}
"""


class _SpaceSafeButton(FormActionButton):
    """Prevent global playback Space shortcut from firing while this button has focus."""

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_Space
        ):
            event.accept()
            return True
        return super().event(event)


class _LiveSliderGroup(QWidget):
    """Compact labeled slider + Fusion spinbox with clean step sizes and unfocused wheel ignore."""

    valueChanged = Signal()

    def __init__(
        self,
        label: str,
        *,
        lo: float,
        hi: float,
        step: float,
        default: float,
        suffix: str,
        is_float: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._lo = lo
        self._hi = hi
        self._step = step
        self._steps = max(1, int(round((hi - lo) / step)))
        self._is_float = is_float
        self._syncing = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        lbl = QLabel(label, self)
        lbl.setStyleSheet(f"color: {COLORS['metadata']}; background: transparent;")
        lay.addWidget(lbl, 0)

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, self._steps)
        self.slider.setMinimumWidth(68)
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.slider.installEventFilter(self)
        lay.addWidget(self.slider, 1)

        self.spin: QSpinBox | QDoubleSpinBox
        if is_float:
            dsb = FormDoubleSpinBox(self)
            dsb.setDecimals(1)
            dsb.setLocale(QLocale.c())
            dsb.setRange(lo, hi)
            dsb.setSingleStep(step)
            dsb.setSuffix(suffix)
            self.spin = dsb
        else:
            isb = FormSpinBox(self)
            isb.setRange(int(lo), int(hi))
            isb.setSingleStep(int(step))
            isb.setSuffix(suffix)
            self.spin = isb
        self.spin.setFixedWidth(84)
        self.spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.spin.installEventFilter(self)
        lay.addWidget(self.spin, 0)

        self.set_value(default)
        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched in (self.slider, self.spin):
            if event.type() == QEvent.Type.Wheel and not watched.hasFocus():
                event.ignore()
                return True
            if (
                event.type() == QEvent.Type.ShortcutOverride
                and isinstance(event, QKeyEvent)
                and event.key() == Qt.Key.Key_Space
            ):
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def value(self) -> float:
        return float(self.spin.value())

    def set_value(self, val: float) -> None:
        self._syncing = True
        try:
            clamped = max(self._lo, min(self._hi, float(val)))
            if isinstance(self.spin, QDoubleSpinBox):
                self.spin.setValue(round(clamped, 1))
            else:
                self.spin.setValue(int(round(clamped)))
            pos = int(round((clamped - self._lo) / self._step))
            self.slider.setValue(max(0, min(self._steps, pos)))
        finally:
            self._syncing = False

    def _on_slider(self, pos: int) -> None:
        if self._syncing:
            return
        val = max(self._lo, min(self._hi, self._lo + pos * self._step))
        self._syncing = True
        try:
            if isinstance(self.spin, QDoubleSpinBox):
                self.spin.setValue(round(val, 1))
            else:
                self.spin.setValue(int(round(val)))
        finally:
            self._syncing = False
        self.valueChanged.emit()

    def _on_spin(self, _val: Any) -> None:
        if self._syncing:
            return
        cur = float(self.spin.value())
        pos = int(round((cur - self._lo) / self._step))
        self._syncing = True
        try:
            self.slider.setValue(max(0, min(self._steps, pos)))
        finally:
            self._syncing = False
        self.valueChanged.emit()


class StripSilenceSubBar(QFrame):
    """2-tier responsive Strip Silence controls bar + amber all-silent recovery banner."""

    params_changed = Signal()
    override_mode_changed = Signal(str)
    reset_to_group_clicked = Signal()
    apply_to_group_clicked = Signal()
    save_session_default_clicked = Signal()
    lower_threshold_clicked = Signal()
    force_off_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("stripSilenceSubBar")
        self.setStyleSheet(
            "QFrame#stripSilenceSubBar { background-color: #222325; border-bottom: 1px solid #3a3d42; }"
            + _FOCUS_RING_STYLE
        )
        self._two_row_mode: bool | None = None
        self._syncing_override = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 5, 10, 5)
        outer.setSpacing(5)

        outer.addLayout(self._build_tier_a())
        self._tier_b_container = self._build_tier_b()
        outer.addWidget(self._tier_b_container)
        self.all_silent_banner = self._build_all_silent_banner()
        outer.addWidget(self.all_silent_banner)
        self.setMinimumWidth(360)
        self._apply_tier_b_layout(two_rows=True)

    def _build_tier_a(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.track_label = QLabel("No track selected", self)
        self.track_label.setStyleSheet(f"color: {COLORS['text']}; font-weight: bold; background: transparent;")
        self.track_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.track_label.setMinimumWidth(140)
        row.addWidget(self.track_label, 1)

        ov_lbl = QLabel("Override:", self)
        ov_lbl.setStyleSheet(f"color: {COLORS['metadata']}; background: transparent;")
        row.addWidget(ov_lbl, 0)

        self.override_combo = QComboBox(self)
        self.override_combo.setMinimumWidth(150)
        self.override_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.override_combo.installEventFilter(self)
        self.override_combo.addItem("Follow Group", STRIP_OVERRIDE_FOLLOW)
        self.override_combo.addItem("Force On", STRIP_OVERRIDE_FORCE_ON)
        self.override_combo.addItem("Force Off", STRIP_OVERRIDE_FORCE_OFF)
        self.override_combo.addItem("Custom Parameters", STRIP_OVERRIDE_CUSTOM)
        self.override_combo.currentIndexChanged.connect(self._on_override_index_changed)
        row.addWidget(self.override_combo, 0)

        self.reset_group_btn = _SpaceSafeButton("Reset to Group", self)
        self.reset_group_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.reset_group_btn.clicked.connect(self.reset_to_group_clicked.emit)
        row.addWidget(self.reset_group_btn, 0)

        self.apply_group_btn = _SpaceSafeButton("Apply to Group", self)
        self.apply_group_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.apply_group_btn.clicked.connect(self.apply_to_group_clicked.emit)
        row.addWidget(self.apply_group_btn, 0)

        self.save_default_btn = _SpaceSafeButton("Save as Session Default", self)
        self.save_default_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.save_default_btn.setToolTip("Save current Strip Silence parameters to session-local DAW config overrides")
        self.save_default_btn.clicked.connect(self.save_session_default_clicked.emit)
        row.addWidget(self.save_default_btn, 0)
        return row

    def _build_tier_b(self) -> QWidget:
        box = QWidget(self)
        self._tier_b_vbox = QVBoxLayout(box)
        self._tier_b_vbox.setContentsMargins(0, 0, 0, 0)
        self._tier_b_vbox.setSpacing(4)
        self._tier_b_row1 = QHBoxLayout()
        self._tier_b_row1.setContentsMargins(0, 0, 0, 0)
        self._tier_b_row1.setSpacing(12)
        self._tier_b_row2 = QHBoxLayout()
        self._tier_b_row2.setContentsMargins(0, 0, 0, 0)
        self._tier_b_row2.setSpacing(12)
        self._tier_b_vbox.addLayout(self._tier_b_row1)
        self._tier_b_vbox.addLayout(self._tier_b_row2)

        self.threshold_ctrl = _LiveSliderGroup("Threshold:", lo=-96.0, hi=-6.0, step=0.5, default=-60.0, suffix=" dB", is_float=True, parent=box)
        self.min_strip_ctrl = _LiveSliderGroup("Min Strip:", lo=10.0, hi=10000.0, step=25.0, default=1500.0, suffix=" ms", is_float=False, parent=box)
        self.start_pad_ctrl = _LiveSliderGroup("Start Pad:", lo=0.0, hi=2000.0, step=5.0, default=25.0, suffix=" ms", is_float=False, parent=box)
        self.end_pad_ctrl = _LiveSliderGroup("End Pad:", lo=0.0, hi=5000.0, step=5.0, default=100.0, suffix=" ms", is_float=False, parent=box)
        self.micro_fade_ctrl = _LiveSliderGroup("Micro-Fade:", lo=0.0, hi=50.0, step=0.5, default=3.0, suffix=" ms", is_float=True, parent=box)
        self._slider_groups = (
            self.threshold_ctrl, self.min_strip_ctrl, self.start_pad_ctrl,
            self.end_pad_ctrl, self.micro_fade_ctrl,
        )
        for ctrl in self._slider_groups:
            ctrl.valueChanged.connect(self.params_changed.emit)
        return box

    def _build_all_silent_banner(self) -> QFrame:
        banner = QFrame(self)
        banner.setObjectName("stripAllSilentBanner")
        banner.setStyleSheet(
            "QFrame#stripAllSilentBanner { background-color: #2a2212; "
            f"border: 1px solid #6b4d18; border-left: 3px solid {COLORS['attention']}; border-radius: 3px; }}"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(8)
        self.all_silent_label = QLabel("", banner)
        self.all_silent_label.setWordWrap(True)
        self.all_silent_label.setStyleSheet("color: #f5d27a; background: transparent; border: none;")
        lay.addWidget(self.all_silent_label, 1)
        self.lower_thr_btn = _SpaceSafeButton("Lower Threshold (-6 dB)", banner)
        self.lower_thr_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.lower_thr_btn.clicked.connect(self.lower_threshold_clicked.emit)
        lay.addWidget(self.lower_thr_btn, 0)
        self.force_off_btn = _SpaceSafeButton("Force Off", banner)
        self.force_off_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.force_off_btn.clicked.connect(self.force_off_clicked.emit)
        lay.addWidget(self.force_off_btn, 0)
        banner.hide()
        return banner

    def _apply_tier_b_layout(self, *, two_rows: bool) -> None:
        if self._two_row_mode is two_rows:
            return
        self._two_row_mode = two_rows
        for layout in (self._tier_b_row1, self._tier_b_row2):
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget() if item is not None else None
                if w is not None:
                    w.setParent(self._tier_b_container)
        if two_rows:
            for ctrl in self._slider_groups[:2]:
                self._tier_b_row1.addWidget(ctrl, 1)
            self._tier_b_row1.addStretch(1)
            for ctrl in self._slider_groups[2:]:
                self._tier_b_row2.addWidget(ctrl, 1)
        else:
            for ctrl in self._slider_groups:
                self._tier_b_row1.addWidget(ctrl, 1)

    def minimumSizeHint(self) -> Any:
        hint = super().minimumSizeHint()
        hint.setWidth(min(hint.width(), 400))
        return hint

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        w = self.width()
        if w > 0:
            self._apply_tier_b_layout(two_rows=(w < _WRAP_BREAKPOINT_PX))

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched is self.override_combo:
            if (
                event.type() == QEvent.Type.ShortcutOverride
                and isinstance(event, QKeyEvent)
                and event.key() == Qt.Key.Key_Space
            ):
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def set_override_mode(self, mode: str, *, reset_enabled: bool | None = None) -> None:
        """Programmatically sync the override combo without re-emitting ``override_mode_changed``."""
        self._syncing_override = True
        try:
            idx = self.override_combo.findData(mode)
            if idx >= 0:
                self.override_combo.setCurrentIndex(idx)
            if reset_enabled is not None:
                self.reset_group_btn.setEnabled(reset_enabled)
        finally:
            self._syncing_override = False

    def _on_override_index_changed(self, _idx: int) -> None:
        if self._syncing_override:
            return
        mode = str(self.override_combo.currentData() or STRIP_OVERRIDE_FOLLOW)
        self.override_mode_changed.emit(mode)

    def set_track_context(
        self,
        *,
        track_name: str,
        channel_text: str,
        group_name: str,
        group_opt_in: bool,
        override_mode: str,
        params: StripSilenceParams,
        sliders_enabled: bool,
    ) -> None:
        if group_name:
            opt_txt = "On" if group_opt_in else "Off"
            self.track_label.setText(f"{track_name}  \u00b7  {channel_text}  \u00b7  Group: {group_name} (Opt-in: {opt_txt})")
            self.apply_group_btn.setText(f"Apply to {group_name} Group")
            self.apply_group_btn.setEnabled(sliders_enabled)
        else:
            self.track_label.setText(f"{track_name}  \u00b7  {channel_text}  \u00b7  No Group")
            self.apply_group_btn.setText("Apply to Group")
            self.apply_group_btn.setEnabled(False)
        self.reset_group_btn.setEnabled(override_mode != STRIP_OVERRIDE_FOLLOW)
        self._syncing_override = True
        try:
            idx = self.override_combo.findData(override_mode)
            if idx >= 0:
                self.override_combo.setCurrentIndex(idx)
        finally:
            self._syncing_override = False
        self.set_params(params)
        for ctrl in self._slider_groups:
            ctrl.setEnabled(sliders_enabled)

    def set_params(self, params: StripSilenceParams) -> None:
        self.threshold_ctrl.set_value(params.threshold_db)
        self.min_strip_ctrl.set_value(params.min_strip_duration_ms)
        self.start_pad_ctrl.set_value(params.start_pad_ms)
        self.end_pad_ctrl.set_value(params.end_pad_ms)
        self.micro_fade_ctrl.set_value(params.micro_fade_ms)

    def read_params(self, base: StripSilenceParams) -> StripSilenceParams:
        return StripSilenceParams(
            threshold_db=self.threshold_ctrl.value(),
            min_strip_duration_ms=self.min_strip_ctrl.value(),
            start_pad_ms=self.start_pad_ctrl.value(),
            end_pad_ms=self.end_pad_ctrl.value(),
            micro_fade_ms=self.micro_fade_ctrl.value(),
            detection_ref=base.detection_ref,
            all_silent_policy=base.all_silent_policy,
        ).validated()

    def set_all_silent_warning(self, track_name: str, threshold_db: float, visible: bool) -> None:
        if visible:
            self.all_silent_label.setText(
                f"\u26a0  {track_name} is entirely below {threshold_db:.1f} dB \u2014 whole clip kept untouched."
            )
        self.all_silent_banner.setVisible(visible)
