"""Collapsible 8-band Mix-Band monitoring Solo/Mute strip for WaveformPanel."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.mix_bands import (
    MIX_BANDS,
    NEUTRAL_MIX_BANDS,
    MixBandSpec,
    MixBandState,
)
from ..theme import MONO_FONT_FAMILY

_WIDE_THRESHOLD = 1220
_SHORT_NAME_THRESHOLD = 760
_TWO_ROW_THRESHOLD = 560

_COMPACT_NAMES: tuple[str, ...] = ("SUB", "BASS", "UBAS", "LMID", "MIDS", "UMID", "TRBL", "UTRB")

_STRIP_STYLE = f"""
#mixBandStrip {{
    background-color: #232528;
    border-top: 1px solid #444444;
}}
QFrame#mixBandCell {{
    background-color: #2b2d31;
    border: 1px solid #3c3f45;
    border-radius: 3px;
}}
QFrame#mixBandCell[audible="false"] {{
    background-color: #1e2023;
    border: 1px solid #303237;
}}
QFrame#mixBandCell[soloed="true"] {{
    background-color: #232f3e;
    border: 1px solid #4499ff;
}}
QPushButton#mixBandSoloBtn, QPushButton#mixBandMuteBtn {{
    background-color: #34373d;
    color: #cccccc;
    border: 1px solid #4a4e56;
    border-radius: 2px;
    font-family: {MONO_FONT_FAMILY};
    font-size: 8pt;
    font-weight: 600;
    padding: 0px;
}}
QPushButton#mixBandSoloBtn:hover, QPushButton#mixBandMuteBtn:hover {{
    background-color: #42464e;
    color: #ffffff;
}}
QPushButton#mixBandSoloBtn:checked {{
    background-color: #2a6db5;
    color: #ffffff;
    border: 1px solid #5caeff;
}}
QPushButton#mixBandMuteBtn:checked {{
    background-color: #9e2f2f;
    color: #ffffff;
    border: 1px solid #ff6b6b;
}}
QToolButton#mixBandResetBtn {{
    background-color: #32353b;
    color: #dddddd;
    border: 1px solid #4a4e56;
    border-radius: 3px;
    padding: 2px 8px;
    font-size: 8.5pt;
}}
QToolButton#mixBandResetBtn:hover:enabled {{
    background-color: #3f434b;
    color: #ffffff;
}}
QToolButton#mixBandResetBtn:disabled {{
    background-color: #26282b;
    color: #666a70;
    border-color: #35383e;
}}
"""


class _MixBandCell(QFrame):
    """One frequency-band cell with colored top bar, label, and S/M toggles."""

    solo_toggled = Signal(int)
    mute_toggled = Signal(int)

    def __init__(self, spec: MixBandSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.setObjectName("mixBandCell")
        self.setProperty("audible", True)
        self.setProperty("soloed", False)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._accent_bar = QFrame(self)
        self._accent_bar.setFixedHeight(2)
        self._accent_bar.setStyleSheet(f"background-color: {spec.accent_hex}; border: none;")
        outer.addWidget(self._accent_bar)

        row = QHBoxLayout()
        row.setContentsMargins(4, 3, 3, 3)
        row.setSpacing(3)

        self._title_lbl = QLabel(spec.name, self)
        self._title_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._title_lbl.setStyleSheet(
            f"color: {spec.accent_hex}; font-size: 7pt; font-weight: 700; padding: 0;"
        )
        row.addWidget(self._title_lbl)

        self._range_lbl = QLabel(spec.range_label, self)
        self._range_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._range_lbl.setStyleSheet(
            f"color: #9aa0a8; font-family: {MONO_FONT_FAMILY}; font-size: 6.5pt;"
        )
        row.addWidget(self._range_lbl)

        row.addStretch(1)
        self._build_sm_buttons(row, spec)
        outer.addLayout(row)

    def _build_sm_buttons(self, row: QHBoxLayout, spec: MixBandSpec) -> None:
        self.solo_btn = QPushButton("S", self)
        self.solo_btn.setObjectName("mixBandSoloBtn")
        self.solo_btn.setCheckable(True)
        self.solo_btn.setFixedSize(18, 18)
        self.solo_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.solo_btn.setAccessibleName(f"Solo {spec.name}")
        self.solo_btn.setToolTip(
            f"Solo {spec.name} ({spec.range_label} Hz) — monitoring only "
            "(48 dB/oct LR8 crossover, ~1.6 ms @ 1 kHz group delay; never alters exported audio)"
        )
        self.solo_btn.clicked.connect(lambda _checked=False: self.solo_toggled.emit(spec.index))
        row.addWidget(self.solo_btn)

        self.mute_btn = QPushButton("M", self)
        self.mute_btn.setObjectName("mixBandMuteBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedSize(18, 18)
        self.mute_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.mute_btn.setAccessibleName(f"Mute {spec.name}")
        self.mute_btn.setToolTip(
            f"Mute {spec.name} ({spec.range_label} Hz) — Mute overrides Solo "
            "(monitoring only; never alters exported audio)"
        )
        self.mute_btn.clicked.connect(lambda _checked=False: self.mute_toggled.emit(spec.index))
        row.addWidget(self.mute_btn)

    def apply_state(self, state: MixBandState) -> None:
        solo = state.is_solo(self.spec.index)
        mute = state.is_muted(self.spec.index)
        audible = state.is_audible(self.spec.index)
        self.solo_btn.blockSignals(True)
        self.solo_btn.setChecked(solo)
        self.solo_btn.blockSignals(False)
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(mute)
        self.mute_btn.blockSignals(False)

        self.setProperty("audible", audible)
        self.setProperty("soloed", solo and audible)
        title_color = self.spec.accent_hex if audible else "#6a6f78"
        bar_color = self.spec.accent_hex if audible else "#45484f"
        self._accent_bar.setStyleSheet(f"background-color: {bar_color}; border: none;")
        self._title_lbl.setStyleSheet(
            f"color: {title_color}; font-size: 7pt; font-weight: 700; padding: 0;"
        )
        self._range_lbl.setStyleSheet(
            f"color: {'#9aa0a8' if audible else '#585c63'}; font-family: {MONO_FONT_FAMILY}; font-size: 6.5pt;"
        )
        self.style().unpolish(self)
        self.style().polish(self)

    def apply_density(self, *, mode: str) -> None:
        if mode == "wide":
            self._title_lbl.setText(self.spec.name)
            self._range_lbl.setVisible(True)
        elif mode == "compact":
            self._title_lbl.setText(_COMPACT_NAMES[self.spec.index])
            self._range_lbl.setVisible(False)
        else:
            self._title_lbl.setText(self.spec.short_name)
            self._range_lbl.setVisible(False)


class MixBandStrip(QWidget):
    """Responsive 8-band Mix-Band Solo/Mute monitoring strip."""

    state_changed = Signal(object)  # MixBandState

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("mixBandStrip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(_STRIP_STYLE)
        self._state: MixBandState = NEUTRAL_MIX_BANDS
        self._layout_mode: str = ""

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 3, 8, 3)
        root.setSpacing(6)

        self._grid_host = QWidget(self)
        self._grid_host.setMinimumWidth(0)
        self._grid_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(4)
        self._grid.setVerticalSpacing(4)
        root.addWidget(self._grid_host, 1)

        self.cells: list[_MixBandCell] = []
        for spec in MIX_BANDS:
            cell = _MixBandCell(spec, self._grid_host)
            cell.solo_btn.installEventFilter(self)
            cell.mute_btn.installEventFilter(self)
            cell.solo_toggled.connect(self._on_solo_clicked)
            cell.mute_toggled.connect(self._on_mute_clicked)
            self.cells.append(cell)

        self.reset_btn = QToolButton(self)
        self.reset_btn.setObjectName("mixBandResetBtn")
        self.reset_btn.setText("Reset")
        self.reset_btn.setEnabled(False)
        self.reset_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.reset_btn.installEventFilter(self)
        self.reset_btn.setAccessibleName("Reset mix-band filters")
        self.reset_btn.setToolTip("Reset all mix-band Solo/Mute filters (bit-exact neutral bypass)")
        self.reset_btn.clicked.connect(self.reset)
        root.addWidget(self.reset_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self._apply_layout_mode("wide")
        self._sync_ui()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(watched, QAbstractButton)
            and watched.hasFocus()
        ):
            watched.clearFocus()
        return super().eventFilter(watched, event)

    @property
    def state(self) -> MixBandState:
        return self._state

    @property
    def layout_mode(self) -> str:
        return self._layout_mode

    def set_state(self, state: MixBandState, *, emit: bool = False) -> None:
        if state == self._state:
            return
        self._state = state
        self._sync_ui()
        if emit:
            self.state_changed.emit(self._state)

    def reset(self) -> None:
        if self._state.has_override:
            self.set_state(NEUTRAL_MIX_BANDS, emit=True)

    def toggle_solo(self, index: int) -> None:
        """Toggle Solo on band *index* (used by both strip cells and right gutter)."""
        self._on_solo_clicked(index)

    def toggle_mute(self, index: int) -> None:
        """Toggle Mute on band *index* (used by both strip cells and right gutter)."""
        self._on_mute_clicked(index)

    def _on_solo_clicked(self, index: int) -> None:
        self.set_state(self._state.toggle_solo(index), emit=True)

    def _on_mute_clicked(self, index: int) -> None:
        self.set_state(self._state.toggle_mute(index), emit=True)

    def _sync_ui(self) -> None:
        for cell in self.cells:
            cell.apply_state(self._state)
        self.reset_btn.setEnabled(self._state.has_override)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        w = self.width()
        if w < _TWO_ROW_THRESHOLD:
            mode = "two_row"
        elif w < _SHORT_NAME_THRESHOLD:
            mode = "compact"
        elif w < _WIDE_THRESHOLD:
            mode = "short"
        else:
            mode = "wide"
        if mode != self._layout_mode:
            self._apply_layout_mode(mode)

    def _apply_layout_mode(self, mode: str) -> None:
        self._layout_mode = mode
        for cell in self.cells:
            self._grid.removeWidget(cell)
        for col in range(8):
            self._grid.setColumnStretch(col, 0)
        if mode == "two_row":
            for idx, cell in enumerate(self.cells):
                cell.apply_density(mode="two_row")
                self._grid.addWidget(cell, idx // 4, idx % 4)
            for col in range(4):
                self._grid.setColumnStretch(col, 1)
        else:
            for idx, cell in enumerate(self.cells):
                cell.apply_density(mode=mode)
                self._grid.addWidget(cell, 0, idx)
                self._grid.setColumnStretch(idx, 1)
        self.updateGeometry()
