"""Live read-only Signal Chain Preview strip for Pro Tools and DAWproject Gain Staging cards."""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import Any

import shiboken6
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.signal_flow import resolve_effective_gain_mode

from ..theme import COLORS

_TRIM_SHORT_LABELS: dict[str, str] = {
    "auto": "Auto",
    "trim": "Avid Trim",
    "trackcontrol": "TrackControl",
    "protility": "Protility",
}

_PREVIEW_STYLE = """
    QFrame#signalChainPreview {
        background-color: #1e2228;
        border: 1px solid #354150;
        border-radius: 3px;
    }
"""


def compute_protools_signal_chain(
    *,
    gain_mode: str,
    trim_plugin: str,
    stage_bus_faders: bool,
    pan_law_db: float,
    preserve_balance: bool = True,
) -> list[tuple[str, bool]]:
    """Return ``[(stage_label, is_active), ...]`` for Pro Tools gain staging."""
    raw_mode = (gain_mode or "clip_gain_and_fader").strip().lower()
    mode = resolve_effective_gain_mode(raw_mode, preserve_balance=preserve_balance)
    trim_name = _TRIM_SHORT_LABELS.get((trim_plugin or "auto").strip().lower(), trim_plugin or "Auto")
    pan_str = f"{pan_law_db:+.1f} dB" if pan_law_db != 0 else "0.0 dB"

    if mode == "clip_gain_and_fader":
        clip_stage = ("Clip Gain (+g)", True)
        fader_stage = ("Track Fader (\u2212g)", True)
    elif mode == "clip_gain_unity":
        clip_stage = ("Clip Gain (+g)", True)
        fader_stage = ("Track Fader (0 dB)", False)
    elif mode == "fader_only":
        clip_stage = ("Clip Gain (0 dB)", False)
        fader_stage = ("Track Fader (0 dB / \u2212g if prepared)", True)
    else:
        clip_stage = ("Clip Gain (off)", False)
        fader_stage = ("Track Fader (0 dB)", False)

    if not stage_bus_faders:
        bus_fader_label, bus_fader_active = "Bus Fader (template)", False
    elif not preserve_balance or mode == "clip_gain_unity":
        bus_fader_label, bus_fader_active = "Bus Fader (0 dB)", False
    else:
        bus_fader_label, bus_fader_active = "Bus Fader (staged)", True

    bus_stages = [
        (f"Pan Law ({pan_str})", stage_bus_faders),
        (f"Bus Slot A ({trim_name})", stage_bus_faders),
        (bus_fader_label, bus_fader_active),
    ]
    return [
        ("Source WAV", True),
        clip_stage,
        ("Track Inserts", True),
        fader_stage,
        *bus_stages,
    ]


def compute_dawproject_signal_chain(
    *,
    gain_mode: str,
    insert_track_trim: bool,
    trim_plugin: str,
    apply_trim_gain: bool,
    stage_bus_faders: bool,
    pan_law_db: float,
    preserve_balance: bool = True,
) -> list[tuple[str, bool]]:
    """Return ``[(stage_label, is_active), ...]`` for DAWproject gain staging."""
    raw_mode = (gain_mode or "trim_and_fader").strip().lower()
    mode = resolve_effective_gain_mode(raw_mode, preserve_balance=preserve_balance)
    trim_name = _TRIM_SHORT_LABELS.get((trim_plugin or "auto").strip().lower(), trim_plugin or "Auto")
    pan_str = f"{pan_law_db:+.1f} dB" if pan_law_db != 0 else "0.0 dB"

    if insert_track_trim:
        if apply_trim_gain and mode in ("trim_and_fader", "trim_unity"):
            slot1_stage = (f"Slot 1 {trim_name} (+g)", True)
        else:
            slot1_stage = (f"Slot 1 {trim_name} (0 dB)", True)
    else:
        slot1_stage = ("Slot 1 Trim (off)", False)

    is_clip_mode = mode in ("clip_gain_and_fader", "clip_gain_unity")
    if mode == "trim_and_fader":
        if insert_track_trim and apply_trim_gain:
            fader_stage = ("Track Fader (\u2212g)", True)
        else:
            fader_stage = ("Track Fader (0 dB / \u2212g if prepared)", False)
    elif mode == "clip_gain_and_fader":
        fader_stage = ("Track Fader (\u2212g)", True)
    elif mode in ("trim_unity", "clip_gain_unity"):
        fader_stage = ("Track Fader (0 dB)", False)
    elif mode == "fader_only":
        fader_stage = ("Track Fader (0 dB / \u2212g if prepared)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    if not stage_bus_faders:
        bus_stage = "Submix Bus (template)"
    elif not preserve_balance or mode in ("trim_unity", "clip_gain_unity"):
        bus_stage = (
            f"Submix Bus ({pan_str}, 0 dB faders)"
            if apply_trim_gain
            else f"Submix Bus ({pan_str}, fader fallback)"
        )
    else:
        bus_stage = f"Submix Bus ({pan_str}, staged)"
    stages: list[tuple[str, bool]] = [("Source WAV", True)]
    if is_clip_mode:
        stages.append(("Clip Gain (+g)", True))
    stages.extend([
        slot1_stage,
        ("Track Inserts", True),
        fader_stage,
        (bus_stage, stage_bus_faders),
    ])
    return stages


def _render_chain_html(stages: list[tuple[str, bool]]) -> str:
    parts: list[str] = []
    for idx, (label, active) in enumerate(stages):
        if idx > 0:
            parts.append(f'<span style="color:{COLORS["dim"]};"> &rarr; </span>')
        safe_label = escape(label)
        if active:
            parts.append(
                f'<span style="color:{COLORS["text"]}; background-color:#2a3442; '
                f'border:1px solid #3c5470; padding:1px 6px;">{safe_label}</span>'
            )
        else:
            parts.append(
                f'<span style="color:{COLORS["dim"]}; background-color:#232323; '
                f'border:1px solid #353535; padding:1px 6px;">{safe_label}</span>'
            )
    return "".join(parts)


class SignalChainPreviewWidget(QFrame):
    """Compact read-only signal-flow strip that updates live as Gain Staging controls change."""

    balance_switch_requested = Signal()

    def __init__(self, title: str = "Live Signal Chain Preview", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stages: list[tuple[str, bool]] = []
        self._preserve_balance_getter: Callable[[], bool] | None = None
        self._refresh_cb: Callable[[], None] | None = None
        self.setObjectName("signalChainPreview")
        self.setStyleSheet(_PREVIEW_STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 8)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        kicker = QLabel(title.upper(), self)
        kicker.setStyleSheet(
            f"color:{COLORS['hints']}; font-size:7.5pt; font-weight:600; "
            "letter-spacing:0.5px; background:transparent;"
        )
        hdr.addWidget(kicker, 1)
        layout.addLayout(hdr)

        self._flow_label = QLabel("", self)
        self._flow_label.setTextFormat(Qt.TextFormat.RichText)
        self._flow_label.setWordWrap(True)
        self._flow_label.setStyleSheet("background:transparent; font-size:8.5pt;")
        layout.addWidget(self._flow_label)

        self._balance_notice = QLabel("", self)
        self._balance_notice.setObjectName("signalChainBalanceNotice")
        self._balance_notice.setTextFormat(Qt.TextFormat.RichText)
        self._balance_notice.setWordWrap(True)
        self._balance_notice.setStyleSheet(
            f"background:transparent; color:{COLORS['metadata']}; font-size:8.5pt; padding-top:2px;"
        )
        self._balance_notice.linkActivated.connect(lambda _href: self.balance_switch_requested.emit())
        self._balance_notice.hide()
        layout.addWidget(self._balance_notice)

    @property
    def stages(self) -> list[tuple[str, bool]]:
        return list(self._stages)

    def set_stages(self, stages: list[tuple[str, bool]]) -> None:
        self._stages = list(stages)
        self._flow_label.setText(_render_chain_html(self._stages))

    def set_balance_override_notice(self, active: bool) -> None:
        if not active:
            self._balance_notice.setText("")
            self._balance_notice.hide()
            return
        self._balance_notice.setText(
            f'Faders: Unity (0.0 dB) active for this session &mdash; preset dropdown unchanged &middot; '
            f'<a href="balance:preserve" style="color:{COLORS["information"]}; text-decoration:none;">'
            f'Switch to Preserve Mix</a>'
        )
        self._balance_notice.show()

    def set_preserve_balance_provider(self, getter: Callable[[], bool] | None) -> None:
        self._preserve_balance_getter = getter
        self.refresh()

    def preserve_balance_active(self) -> bool:
        return True if self._preserve_balance_getter is None else bool(self._preserve_balance_getter())

    def refresh(self) -> None:
        if self._refresh_cb is not None:
            self._refresh_cb()


def _connect_preview_signals(widgets: list[QWidget | None], callback: Any) -> None:
    for w in widgets:
        if isinstance(w, QComboBox):
            w.currentIndexChanged.connect(lambda _i: callback())
        elif isinstance(w, QCheckBox):
            w.toggled.connect(lambda _c: callback())
        elif isinstance(w, QDoubleSpinBox):
            w.valueChanged.connect(lambda _v: callback())


def build_protools_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the Pro Tools Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live Pro Tools Signal Chain")
    mode_w = by_key.get("protools_gain_mode")
    trim_w = by_key.get("protools_trim_plugin")
    bus_w = by_key.get("protools_stage_bus_faders")
    pan_w = by_key.get("protools_pan_law_db")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        mode = str(mode_w.currentData() or "clip_gain_and_fader") if isinstance(mode_w, QComboBox) and shiboken6.isValid(mode_w) else "clip_gain_and_fader"
        trim = str(trim_w.currentData() or "auto") if isinstance(trim_w, QComboBox) and shiboken6.isValid(trim_w) else "auto"
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        pan = float(pan_w.value()) if isinstance(pan_w, QDoubleSpinBox) and shiboken6.isValid(pan_w) else -3.0
        preserve = preview.preserve_balance_active()
        preview.set_stages(
            compute_protools_signal_chain(
                gain_mode=mode,
                trim_plugin=trim,
                stage_bus_faders=bus,
                pan_law_db=pan,
                preserve_balance=preserve,
            )
        )
        preview.set_balance_override_notice(not preserve)

    preview._refresh_cb = refresh
    _connect_preview_signals([mode_w, trim_w, bus_w, pan_w], refresh)
    refresh()
    return preview


def build_dawproject_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the DAWproject Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live DAWproject Signal Chain")
    mode_w = by_key.get("dawproject_gain_mode")
    insert_w = by_key.get("dawproject_insert_track_trim")
    trim_w = by_key.get("dawproject_trim_plugin")
    apply_w = by_key.get("dawproject_apply_trim_gain")
    bus_w = by_key.get("dawproject_stage_bus_faders")
    pan_w = by_key.get("dawproject_pan_law_db")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        mode = str(mode_w.currentData() or "trim_and_fader") if isinstance(mode_w, QComboBox) and shiboken6.isValid(mode_w) else "trim_and_fader"
        ins = insert_w.isChecked() if isinstance(insert_w, QCheckBox) and shiboken6.isValid(insert_w) else True
        trim = str(trim_w.currentData() or "auto") if isinstance(trim_w, QComboBox) and shiboken6.isValid(trim_w) else "auto"
        app = apply_w.isChecked() if isinstance(apply_w, QCheckBox) and shiboken6.isValid(apply_w) else True
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        pan = float(pan_w.value()) if isinstance(pan_w, QDoubleSpinBox) and shiboken6.isValid(pan_w) else -3.0
        preserve = preview.preserve_balance_active()
        preview.set_stages(
            compute_dawproject_signal_chain(
                gain_mode=mode,
                insert_track_trim=ins,
                trim_plugin=trim,
                apply_trim_gain=app,
                stage_bus_faders=bus,
                pan_law_db=pan,
                preserve_balance=preserve,
            )
        )
        preview.set_balance_override_notice(not preserve)

    preview._refresh_cb = refresh
    _connect_preview_signals([mode_w, insert_w, trim_w, apply_w, bus_w, pan_w], refresh)
    refresh()
    return preview
