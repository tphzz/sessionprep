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

from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
)
from sessionpreplib.signal_flow import (
    TRACK_GAIN_METHOD_CLIP,
    TRACK_GAIN_METHOD_TRIM,
    normalize_track_gain_method,
    resolve_effective_gain_mode,
)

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


def _unified_mix_bus_stage(
    *,
    pan_label: str,
    trim_label: str,
    stage_bus_faders: bool,
    gs_off: bool,
    eff_preserve: bool,
    apply_trim_gain: bool = True,
) -> tuple[str, bool]:
    """Return the unified 5th-stage ``Mix Bus (...)`` pill text and active flag."""
    eff_bus = stage_bus_faders and not gs_off
    if not eff_bus:
        return ("Mix Bus (0 dB)" if gs_off else "Mix Bus (template)"), False
    if not eff_preserve:
        suffix = f"{trim_label} \u00b7 0 dB" if apply_trim_gain else "fader fallback"
        return f"Mix Bus ({pan_label} \u00b7 {suffix})", True
    suffix = f"{trim_label} \u00b7 staged" if apply_trim_gain else "faders only"
    return f"Mix Bus ({pan_label} \u00b7 {suffix})", True


def compute_protools_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_CLIP,
    trim_plugin: str,
    stage_bus_faders: bool,
    pan_law_db: float = -3.0,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for Pro Tools gain staging."""
    del gain_mode, pan_law_db
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    mode = resolve_effective_gain_mode(
        TRACK_GAIN_METHOD_CLIP, gain_staging_mode=gs_mode, default_method=TRACK_GAIN_METHOD_CLIP,
    )
    trim_name = _TRIM_SHORT_LABELS.get((trim_plugin or "auto").strip().lower(), trim_plugin or "Auto")

    if mode == "clip_gain_and_fader":
        track_stage = ("Clip Gain (+g)", True)
        fader_stage = ("Track Fader (\u2212g)", True)
    elif mode == "clip_gain_unity":
        track_stage = ("Clip Gain (+g)", True)
        fader_stage = ("Track Fader (0 dB)", False)
    else:
        track_stage = ("Clip Gain (off)", False)
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label="Project Pan Law",
        trim_label=f"Slot A {trim_name}",
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


def compute_dawproject_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_TRIM,
    insert_track_trim: bool | None = None,
    trim_plugin: str = "auto",
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    pan_law_db: float = -3.0,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for DAWproject gain staging."""
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_TRIM)
    mode = resolve_effective_gain_mode(
        method, gain_staging_mode=gs_mode, default_method=TRACK_GAIN_METHOD_TRIM,
    )
    eff_insert_trim = (
        (mode in ("trim_and_fader", "trim_unity"))
        if insert_track_trim is None
        else (bool(insert_track_trim) and not gs_off)
    )
    trim_name = _TRIM_SHORT_LABELS.get((trim_plugin or "auto").strip().lower(), trim_plugin or "Auto")
    pan_str = f"{pan_law_db:+.1f} dB".replace("-", "\u2212") if pan_law_db != 0 else "0.0 dB"

    if gs_off:
        track_stage = ("Clip Gain (off)" if method == TRACK_GAIN_METHOD_CLIP else "Slot 1 Trim (off)", False)
    elif mode in ("clip_gain_and_fader", "clip_gain_unity"):
        track_stage = ("Clip Gain (+g)", True)
    elif eff_insert_trim and apply_trim_gain:
        track_stage = (f"Slot 1 Trim ({trim_name} \u00b7 +g)", True)
    elif eff_insert_trim:
        track_stage = (f"Slot 1 Trim ({trim_name} \u00b7 0 dB)", True)
    else:
        track_stage = ("Slot 1 Trim (off)", False)

    if mode == "clip_gain_and_fader" or (mode == "trim_and_fader" and eff_insert_trim and apply_trim_gain):
        fader_stage = ("Track Fader (\u2212g)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label=f"{pan_str} Pan Law",
        trim_label=f"{trim_name} Trim",
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
        apply_trim_gain=apply_trim_gain,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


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
    gain_staging_switch_requested = Signal(str)

    def __init__(self, title: str = "Live Signal Chain Preview", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stages: list[tuple[str, bool]] = []
        self._preserve_balance_getter: Callable[[], bool] | None = None
        self._gain_staging_mode_getter: Callable[[], str] | None = None
        self._refresh_cb: Callable[[], None] | None = None
        self._caption_context: str = "preset"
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
        self._balance_notice.linkActivated.connect(self._on_notice_link_activated)
        self._balance_notice.hide()
        layout.addWidget(self._balance_notice)

    def _on_notice_link_activated(self, href: str) -> None:
        if href.startswith("gain_staging:"):
            target = href.removeprefix("gain_staging:")
            self.gain_staging_switch_requested.emit(target)
            if target == GAIN_STAGING_PRESERVE_MIX:
                self.balance_switch_requested.emit()
            return
        self.gain_staging_switch_requested.emit(GAIN_STAGING_PRESERVE_MIX)
        self.balance_switch_requested.emit()

    @property
    def stages(self) -> list[tuple[str, bool]]:
        return list(self._stages)

    def set_stages(self, stages: list[tuple[str, bool]]) -> None:
        self._stages = list(stages)
        self._flow_label.setText(_render_chain_html(self._stages))

    def set_caption_context(self, context: str) -> None:
        """Select caption phrasing: ``"preset"`` (Preferences) or ``"session"`` (Phase 2 Session Config)."""
        self._caption_context = "session" if context == "session" else "preset"
        self.refresh()

    def set_gain_staging_caption(self, mode: str) -> None:
        """Display a neutral caption showing which Gain Staging policy drives the preview."""
        if self._caption_context == "session":
            captions = {
                GAIN_STAGING_PRESERVE_MIX: "Session Gain Staging: Preserve Mix (inverse faders) \u00b7 synced with Phase 1",
                GAIN_STAGING_UNITY: "Session Gain Staging: Unity (0.0 dB faders) \u00b7 synced with Phase 1",
                GAIN_STAGING_OFF: "Session Gain Staging: Off (0.0 dB) \u00b7 synced with Phase 1",
            }
            text = escape(captions.get(mode, captions[GAIN_STAGING_PRESERVE_MIX]))
            dot = f'<span style="color:{COLORS["information"]};">&#9679;</span> '
            self._balance_notice.setText(dot + text)
        else:
            captions = {
                GAIN_STAGING_PRESERVE_MIX: "Previewing Preset Default: Preserve Mix \u00b7 overridden per session in Phase 1 / Session Config",
                GAIN_STAGING_UNITY: "Previewing Preset Default: Unity (0.0 dB faders) \u00b7 overridden per session in Phase 1 / Session Config",
                GAIN_STAGING_OFF: "Previewing Preset Default: Off (0.0 dB) \u00b7 overridden per session in Phase 1 / Session Config",
            }
            self._balance_notice.setText(escape(captions.get(mode, captions[GAIN_STAGING_PRESERVE_MIX])))
        self._balance_notice.show()

    def set_balance_override_notice(self, active: bool, *, mode: str | None = None) -> None:
        eff_mode = mode if mode is not None else (GAIN_STAGING_UNITY if active else GAIN_STAGING_PRESERVE_MIX)
        self.set_gain_staging_caption(eff_mode)

    def set_gain_staging_mode_provider(self, getter: Callable[[], str] | None) -> None:
        self._gain_staging_mode_getter = getter
        self.refresh()

    def set_preserve_balance_provider(self, getter: Callable[[], bool] | None) -> None:
        self._preserve_balance_getter = getter
        self.refresh()

    def gain_staging_mode_active(self) -> str:
        if self._gain_staging_mode_getter is not None:
            return str(self._gain_staging_mode_getter())
        return GAIN_STAGING_PRESERVE_MIX if self.preserve_balance_active() else GAIN_STAGING_UNITY

    def preserve_balance_active(self) -> bool:
        if self._gain_staging_mode_getter is not None:
            return self._gain_staging_mode_getter() == GAIN_STAGING_PRESERVE_MIX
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
    trim_w = by_key.get("protools_trim_plugin")
    bus_w = by_key.get("protools_stage_bus_faders")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        trim = str(trim_w.currentData() or "auto") if isinstance(trim_w, QComboBox) and shiboken6.isValid(trim_w) else "auto"
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_protools_signal_chain(
                trim_plugin=trim,
                stage_bus_faders=bus,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([trim_w, bus_w], refresh)
    refresh()
    return preview


def compute_reaper_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_CLIP,
    insert_track_trim: bool | None = None,
    trim_plugin: str = "jsfx_volume",
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    pan_law_db: float = 0.0,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for REAPER gain staging."""
    del pan_law_db
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_CLIP)
    mode = resolve_effective_gain_mode(method, gain_staging_mode=gs_mode)
    eff_insert_trim = (
        (mode in ("trim_and_fader", "trim_unity"))
        if insert_track_trim is None
        else (bool(insert_track_trim) and not gs_off)
    )
    trim_labels = {
        "jsfx_volume": "JSFX",
        "auto": "Auto",
        "trackcontrol": "TrackControl",
        "protility": "Protility",
    }
    trim_name = trim_labels.get((trim_plugin or "jsfx_volume").strip().lower(), trim_plugin or "JSFX")

    if gs_off:
        track_stage = ("Slot 1 Trim (off)" if method == TRACK_GAIN_METHOD_TRIM else "Item Gain (off)", False)
    elif mode in ("clip_gain_and_fader", "clip_gain_unity"):
        track_stage = ("Item Gain (+g)", True)
    elif eff_insert_trim and apply_trim_gain:
        track_stage = (f"Slot 1 Trim ({trim_name} \u00b7 +g)", True)
    elif eff_insert_trim:
        track_stage = (f"Slot 1 Trim ({trim_name} \u00b7 0 dB)", True)
    else:
        track_stage = ("Slot 1 Trim (off)", False)

    if mode == "clip_gain_and_fader" or (mode == "trim_and_fader" and eff_insert_trim and apply_trim_gain):
        fader_stage = ("Track Fader (\u2212g)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label="Project Pan Law",
        trim_label=f"{trim_name} Trim",
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
        apply_trim_gain=apply_trim_gain,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


def build_reaper_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the REAPER Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live REAPER Signal Chain")
    method_w = by_key.get("reaper_track_gain_method")
    trim_w = by_key.get("reaper_trim_plugin")
    bus_w = by_key.get("reaper_stage_bus_faders")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        method = str(method_w.currentData() or TRACK_GAIN_METHOD_CLIP) if isinstance(method_w, QComboBox) and shiboken6.isValid(method_w) else TRACK_GAIN_METHOD_CLIP
        trim = str(trim_w.currentData() or "jsfx_volume") if isinstance(trim_w, QComboBox) and shiboken6.isValid(trim_w) else "jsfx_volume"
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_reaper_signal_chain(
                gain_mode=method,
                trim_plugin=trim,
                stage_bus_faders=bus,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([method_w, trim_w, bus_w], refresh)
    refresh()
    return preview


def compute_logic_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_CLIP,
    insert_track_trim: bool | None = None,
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    pan_law_db: float = -3.0,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for Logic Pro gain staging."""
    del pan_law_db
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_CLIP)
    mode = resolve_effective_gain_mode(method, gain_staging_mode=gs_mode)
    eff_insert_trim = (
        (mode in ("trim_and_fader", "trim_unity"))
        if insert_track_trim is None
        else (bool(insert_track_trim) and not gs_off)
    )

    if gs_off:
        track_stage = ("Slot 1 Utility \u2192 Gain (off)" if method == TRACK_GAIN_METHOD_TRIM else "Region Gain (off)", False)
    elif mode in ("clip_gain_and_fader", "clip_gain_unity"):
        track_stage = ("Region Gain (+g \u00b7 0.1 dB)", True)
    elif eff_insert_trim and apply_trim_gain:
        track_stage = ("Slot 1 Utility \u2192 Gain (+g)", True)
    elif eff_insert_trim:
        track_stage = ("Slot 1 Utility \u2192 Gain (0 dB)", True)
    else:
        track_stage = ("Slot 1 Utility \u2192 Gain (off)", False)

    if mode == "clip_gain_and_fader" or (mode == "trim_and_fader" and eff_insert_trim and apply_trim_gain):
        fader_stage = ("Track Fader (\u2212g)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label="Project Pan Law",
        trim_label="Utility \u2192 Gain",
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
        apply_trim_gain=apply_trim_gain,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


def build_logic_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the Logic Pro Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live Logic Pro Signal Chain")
    method_w = by_key.get("logic_track_gain_method")
    bus_w = by_key.get("logic_stage_bus_faders")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        method = str(method_w.currentData() or TRACK_GAIN_METHOD_CLIP) if isinstance(method_w, QComboBox) and shiboken6.isValid(method_w) else TRACK_GAIN_METHOD_CLIP
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_logic_signal_chain(
                gain_mode=method,
                stage_bus_faders=bus,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([method_w, bus_w], refresh)
    refresh()
    return preview


def compute_studiopro_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_CLIP,
    insert_track_trim: bool | None = None,
    trim_plugin: str = "input_fx",
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for Fender Studio Pro gain staging."""
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_CLIP)
    mode = resolve_effective_gain_mode(method, gain_staging_mode=gs_mode)
    eff_insert_trim = (
        (mode in ("trim_and_fader", "trim_unity"))
        if insert_track_trim is None
        else ((bool(insert_track_trim) or mode in ("trim_and_fader", "trim_unity")) and not gs_off)
    )
    trim_lbl = "Slot 1 Mixtool" if (trim_plugin or "").strip().lower() == "mixtool" else "Input Trim"

    if gs_off:
        track_stage = (f"{trim_lbl} (off)" if method == TRACK_GAIN_METHOD_TRIM else "Clip Gain (off)", False)
    elif mode in ("clip_gain_and_fader", "clip_gain_unity"):
        track_stage = ("Clip Gain (+g)", True)
    elif eff_insert_trim and apply_trim_gain:
        track_stage = (f"{trim_lbl} (+g)", True)
    elif eff_insert_trim:
        track_stage = (f"{trim_lbl} (0 dB)", True)
    else:
        track_stage = (f"{trim_lbl} (off)", False)

    if mode == "clip_gain_and_fader" or (mode == "trim_and_fader" and eff_insert_trim and apply_trim_gain):
        fader_stage = ("Track Fader (\u2212g)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label="Project Pan Law",
        trim_label=trim_lbl,
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
        apply_trim_gain=apply_trim_gain,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


def build_studiopro_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the Fender Studio Pro Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live Fender Studio Pro Signal Chain")
    method_w = by_key.get("studiopro_track_gain_method")
    trim_w = by_key.get("studiopro_trim_plugin")
    bus_w = by_key.get("studiopro_stage_bus_faders")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        method = str(method_w.currentData() or TRACK_GAIN_METHOD_CLIP) if isinstance(method_w, QComboBox) and shiboken6.isValid(method_w) else TRACK_GAIN_METHOD_CLIP
        trim_p = str(trim_w.currentData() or "input_fx") if isinstance(trim_w, QComboBox) and shiboken6.isValid(trim_w) else "input_fx"
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_studiopro_signal_chain(
                gain_mode=method,
                trim_plugin=trim_p,
                stage_bus_faders=bus,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([method_w, trim_w, bus_w], refresh)
    refresh()
    return preview


def compute_cubase_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_CLIP,
    insert_track_trim: bool | None = None,
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for Cubase / Nuendo gain staging."""
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_CLIP)
    mode = resolve_effective_gain_mode(method, gain_staging_mode=gs_mode)
    eff_insert_trim = (
        (mode in ("trim_and_fader", "trim_unity"))
        if insert_track_trim is None
        else ((bool(insert_track_trim) or mode in ("trim_and_fader", "trim_unity")) and not gs_off)
    )

    if gs_off:
        track_stage = ("Pre-Gain (off)" if method == TRACK_GAIN_METHOD_TRIM else "Clip Gain (off)", False)
    elif mode in ("clip_gain_and_fader", "clip_gain_unity"):
        track_stage = ("Clip Gain (+g)", True)
    elif eff_insert_trim and apply_trim_gain:
        track_stage = ("Pre-Gain (+g)", True)
    elif eff_insert_trim:
        track_stage = ("Pre-Gain (0 dB)", True)
    else:
        track_stage = ("Pre-Gain (off)", False)

    if mode == "clip_gain_and_fader" or (mode == "trim_and_fader" and eff_insert_trim and apply_trim_gain):
        fader_stage = ("Track Fader (\u2212g)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label="Project Pan Law",
        trim_label="Pre-Gain",
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
        apply_trim_gain=apply_trim_gain,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


def build_cubase_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the Cubase / Nuendo Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live Cubase / Nuendo Signal Chain")
    method_w = by_key.get("cubase_track_gain_method")
    bus_w = by_key.get("cubase_stage_bus_faders")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        method = (
            str(method_w.currentData() or TRACK_GAIN_METHOD_CLIP)
            if isinstance(method_w, QComboBox) and shiboken6.isValid(method_w)
            else TRACK_GAIN_METHOD_CLIP
        )
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_cubase_signal_chain(
                gain_mode=method,
                stage_bus_faders=bus,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([method_w, bus_w], refresh)
    refresh()
    return preview


def compute_ardour_signal_chain(
    *,
    gain_mode: str = TRACK_GAIN_METHOD_CLIP,
    insert_track_trim: bool | None = None,
    apply_trim_gain: bool = True,
    stage_bus_faders: bool = True,
    preserve_balance: bool = True,
    gain_staging_mode: str | None = None,
) -> list[tuple[str, bool]]:
    """Return unified 5-stage ``[(stage_label, is_active), ...]`` for Ardour gain staging."""
    gs_mode = gain_staging_mode or (GAIN_STAGING_PRESERVE_MIX if preserve_balance else GAIN_STAGING_UNITY)
    gs_off = gs_mode == GAIN_STAGING_OFF
    eff_preserve = gs_mode == GAIN_STAGING_PRESERVE_MIX
    method = normalize_track_gain_method(gain_mode, default=TRACK_GAIN_METHOD_CLIP)
    mode = resolve_effective_gain_mode(method, gain_staging_mode=gs_mode)
    eff_insert_trim = (
        (mode in ("trim_and_fader", "trim_unity"))
        if insert_track_trim is None
        else ((bool(insert_track_trim) or mode in ("trim_and_fader", "trim_unity")) and not gs_off)
    )

    if gs_off:
        track_stage = ("Input Trim (off)" if method == TRACK_GAIN_METHOD_TRIM else "Region Gain (off)", False)
    elif mode in ("clip_gain_and_fader", "clip_gain_unity"):
        track_stage = ("Region Gain (+g)", True)
    elif eff_insert_trim and apply_trim_gain:
        track_stage = ("Input Trim (+g)", True)
    elif eff_insert_trim:
        track_stage = ("Input Trim (0 dB)", True)
    else:
        track_stage = ("Input Trim (off)", False)

    if mode == "clip_gain_and_fader" or (mode == "trim_and_fader" and eff_insert_trim and apply_trim_gain):
        fader_stage = ("Track Fader (\u2212g)", True)
    else:
        fader_stage = ("Track Fader (0 dB)", False)

    bus_stage = _unified_mix_bus_stage(
        pan_label="\u22123.0 dB Pan Law",
        trim_label="Input Trim",
        stage_bus_faders=stage_bus_faders,
        gs_off=gs_off,
        eff_preserve=eff_preserve,
        apply_trim_gain=apply_trim_gain,
    )
    return [
        ("Source WAV", True),
        track_stage,
        ("Track Inserts", True),
        fader_stage,
        bus_stage,
    ]


def build_ardour_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the Ardour Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live Ardour Signal Chain")
    method_w = by_key.get("ardour_track_gain_method")
    bus_w = by_key.get("ardour_stage_bus_faders")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        method = (
            str(method_w.currentData() or TRACK_GAIN_METHOD_CLIP)
            if isinstance(method_w, QComboBox) and shiboken6.isValid(method_w)
            else TRACK_GAIN_METHOD_CLIP
        )
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_ardour_signal_chain(
                gain_mode=method,
                stage_bus_faders=bus,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([method_w, bus_w], refresh)
    refresh()
    return preview


def build_dawproject_signal_chain_preview(
    widgets: list[tuple[str, QWidget]],
) -> SignalChainPreviewWidget:
    """Create and live-wire the DAWproject Gain Staging Signal Chain Preview strip."""
    by_key = dict(widgets)
    preview = SignalChainPreviewWidget("Live DAWproject Signal Chain")
    method_w = by_key.get("dawproject_track_gain_method")
    trim_w = by_key.get("dawproject_trim_plugin")
    bus_w = by_key.get("dawproject_stage_bus_faders")
    pan_w = by_key.get("dawproject_pan_law_db")

    def refresh() -> None:
        if not shiboken6.isValid(preview):
            return
        method = str(method_w.currentData() or TRACK_GAIN_METHOD_TRIM) if isinstance(method_w, QComboBox) and shiboken6.isValid(method_w) else TRACK_GAIN_METHOD_TRIM
        trim = str(trim_w.currentData() or "auto") if isinstance(trim_w, QComboBox) and shiboken6.isValid(trim_w) else "auto"
        bus = bus_w.isChecked() if isinstance(bus_w, QCheckBox) and shiboken6.isValid(bus_w) else True
        pan = float(pan_w.value()) if isinstance(pan_w, QDoubleSpinBox) and shiboken6.isValid(pan_w) else -3.0
        gs_mode = preview.gain_staging_mode_active()
        preview.set_stages(
            compute_dawproject_signal_chain(
                gain_mode=method,
                trim_plugin=trim,
                stage_bus_faders=bus,
                pan_law_db=pan,
                gain_staging_mode=gs_mode,
            )
        )
        preview.set_gain_staging_caption(gs_mode)

    preview._refresh_cb = refresh
    _connect_preview_signals([method_w, trim_w, bus_w, pan_w], refresh)
    refresh()
    return preview
