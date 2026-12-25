"""Compact single-line Phase 3 summary strip and collapsible template audit banner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
import re
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.models import GAIN_STAGING_OFF, GAIN_STAGING_PRESERVE_MIX

from ..controls import ElidingBannerLabel
from ..theme import COLORS

_SEP = " \u00b7 "
_WARN_PREFIX = "\u26a0  "
_AMBER_DETAIL_TEXT = "#e8c488"
_AMBER_FILL_RGBA = "rgba(230, 162, 60, 26)"
_AMBER_BORDER_RGBA = "rgba(230, 162, 60, 115)"
_AMBER_DIVIDER_RGBA = "rgba(230, 162, 60, 64)"

_SR_MISMATCH_RE = re.compile(
    r"(\d+)\s*Hz.*?(?:assigned tracks use|tracks use)\s+(\d+\s*Hz(?:\s*,\s*\d+\s*Hz)*)",
    re.I,
)
_EXT_REFS_RE = re.compile(r"references\s+(\d+)\s+external\s+file", re.I)
_PAN_LAW_RE = re.compile(r"PANLAW\s+(.+?)\s+while\b", re.I)
_ALTS_RE = re.compile(r"contains\s+(\d+)\s+Project\s+Alternatives.*?alternative\s+'([^']+)'", re.I)
_SLOT1_OCC_RE = re.compile(
    r"non-Mixtool\s+insert\s+on\s+bus\(es\):\s*(.+?)(?:\.\s+Switch\b|\.\s*$|$)",
    re.I,
)
_NO_CAL_NAMED_RE = re.compile(r"no\s+calibrated\s+(\S+)\s+VST3\s+donor", re.I)
_PLUGIN_DISPLAY_NAMES: dict[str, str] = {
    "trackcontrol": "TrackControl",
    "protility": "Protility",
}


def _format_rate_khz(hz_text: str) -> str:
    """Format a Hz rate string concisely (e.g. ``48000 Hz`` -> ``48 kHz``, ``44100 Hz`` -> ``44.1 kHz``)."""
    m = re.search(r"(\d+)", hz_text)
    if not m:
        return hz_text.strip()
    hz = int(m.group(1))
    if hz >= 1000 and hz % 100 == 0:
        khz = hz / 1000.0
        return f"{int(khz)} kHz" if khz.is_integer() else f"{khz:.1f} kHz"
    return f"{hz} Hz"


def _format_rate_pair(tpl_hz: str, tracks_hz: str) -> str:
    tpl_s = _format_rate_khz(tpl_hz)
    track_vals = [_format_rate_khz(part) for part in tracks_hz.split(",") if part.strip()]
    if tpl_s.endswith(" kHz") and track_vals and all(v.endswith(" kHz") for v in track_vals):
        tpl_num = tpl_s[:-4]
        track_nums = ", ".join(v[:-4] for v in track_vals)
        return f"Sample-rate mismatch ({tpl_num} vs {track_nums} kHz)"
    return f"Sample-rate mismatch ({tpl_s} vs {', '.join(track_vals)})"


def summarize_audit_warning(warning: str) -> str:
    """Distill a verbose template audit warning sentence into a crisp single-line headline."""
    text = " ".join((warning or "").split())
    if not text:
        return ""
    lc = text.lower()
    if "ignores dawproject clip-gain" in lc or "cubase/nuendo template with clip gain mode" in lc:
        return "Cubase ignores Clip Gain"
    if "no vst3 trim donor" in lc or "no template vst3 donor" in lc:
        return "No VST3 Trim donor"
    if "no calibrated vst3 trim donor" in lc:
        return "No calibrated VST3 Trim donor"
    m_named = _NO_CAL_NAMED_RE.search(text)
    if m_named:
        raw_plug = m_named.group(1)
        plug_lbl = _PLUGIN_DISPLAY_NAMES.get(raw_plug.lower(), raw_plug)
        return f"No calibrated {plug_lbl} donor"
    if "no main master output channel" in lc:
        return "No Master output channel"
    if "sample-rate mismatch" in lc:
        m_sr = _SR_MISMATCH_RE.search(text)
        return _format_rate_pair(m_sr.group(1), m_sr.group(2)) if m_sr else "Sample-rate mismatch"
    if "mixed/non-standard track sample rates" in lc:
        return "Mixed sample rates (resampling)"
    m_ext = _EXT_REFS_RE.search(text)
    if m_ext:
        n = int(m_ext.group(1))
        return f"{n} external file {'ref' if n == 1 else 'refs'}"
    if "exceed 2 channels" in lc or "exceed stereo" in lc:
        return ">2ch tracks (stereo approx.)"
    m_pan = _PAN_LAW_RE.search(text)
    if m_pan:
        return f"Pan law uses template ({m_pan.group(1).strip()})"
    m_alt = _ALTS_RE.search(text)
    if m_alt:
        return f"{m_alt.group(1)} Project Alternatives (alt {m_alt.group(2)})"
    m_occ = _SLOT1_OCC_RE.search(text)
    if m_occ:
        return f"Slot 1 occupied ({m_occ.group(1).strip()})"
    if "direct routing summing mode is active" in lc:
        return "Direct Routing summing active"
    if "bus width detected" in lc:
        return ">2ch bus width (stereo approx.)"
    if "folder name contains '/'" in lc:
        return "Folder name contains '/'"
    if "duplicate template folder path" in lc:
        return "Duplicate folder path"
    if "no user folder tracks or group channels" in lc:
        return "No template folders or groups"
    if "duplicate template audiobus name" in lc:
        return "Duplicate AudioBus name"
    if "duplicate template routegroup name" in lc:
        return "Duplicate RouteGroup name"
    if "no audiobuses or routegroups" in lc:
        return "No template buses or groups"
    if "plugin state sidecars in plugins/" in lc:
        return "Plugin sidecars in plugins/"
    first = re.split(r"\s+\u2014\s+|\s+-\s+|;\s+|\.\s+", text, maxsplit=1)[0].strip().rstrip(".")
    return first if len(first) <= 52 else f"{first[:49].rstrip()}\u2026"


def format_audit_banner_header(warnings: Sequence[str], *, is_blank_project: bool = False) -> str:
    """Format the collapsed single-line audit banner text (with double-space ``⚠  `` prefix)."""
    cleaned = [w.strip() for w in warnings if w and w.strip()]
    if not cleaned:
        return ""
    headlines = [summarize_audit_warning(w) for w in cleaned]
    joined = _SEP.join(h for h in headlines if h)
    if is_blank_project:
        lead = "Blank project" if len(cleaned) == 1 else f"Blank project ({len(cleaned)})"
    else:
        lead = "Template audit" if len(cleaned) == 1 else f"Template audit ({len(cleaned)})"
    return f"{_WARN_PREFIX}{lead}: {joined}"


def format_audit_tooltip_html(warnings: Sequence[str], *, is_blank_project: bool = False) -> str:
    """Build a structured rich-HTML hover tooltip listing all full template audit warnings."""
    cleaned = [w.strip() for w in warnings if w and w.strip()]
    if not cleaned:
        return ""
    n = len(cleaned)
    word = "warning" if n == 1 else "warnings"
    title = f"Blank project ({n} {word})" if is_blank_project else f"Template audit ({n} {word})"
    rows = "".join(
        f'<div style="margin-top:3px; color:{COLORS["text"]};">&bull; {escape(w)}</div>'
        for w in cleaned
    )
    return (
        f'<div style="color:{COLORS["attention"]}; font-weight:600;">{escape(title)}</div>'
        f"{rows}"
    )


def format_compact_gain_mode(daw_mode: str, opts: Mapping[str, Any]) -> str:
    """Return a concise human-readable gain-mode token with zero raw snake_case slugs."""
    gs_mode = str(opts.get("gain_staging_mode", GAIN_STAGING_PRESERVE_MIX))
    if gs_mode == GAIN_STAGING_OFF:
        return "Gain: Off"
    eff = str(opts.get("gain_mode", ""))
    clip_lbl = "Item" if daw_mode == "reaper" else ("Region" if daw_mode in ("logic", "ardour") else "Clip")
    trim_lbl = "Pre-Gain" if daw_mode == "cubase" else ("Input Trim" if daw_mode == "ardour" else "Trim")
    mapping = {
        "clip_gain_and_fader": f"{clip_lbl} + Fader",
        "clip_gain_unity": f"{clip_lbl} (Unity)",
        "trim_and_fader": f"{trim_lbl} + Fader",
        "trim_unity": f"{trim_lbl} (Unity)",
        "none": "Gain: Off",
    }
    return mapping.get(eff, eff.replace("_", " ").title())


def format_full_gain_mode_label(daw_mode: str, opts: Mapping[str, Any]) -> str:
    """Return a full descriptive gain-mode string for structured hover tooltips."""
    gs_mode = str(opts.get("gain_staging_mode", GAIN_STAGING_PRESERVE_MIX))
    if gs_mode == GAIN_STAGING_OFF:
        return "Off (0.0 dB pre-insert & faders)"
    eff = str(opts.get("gain_mode", ""))
    clip_lbl = "Item Gain" if daw_mode == "reaper" else ("Region Gain" if daw_mode in ("logic", "ardour") else "Clip Gain")
    trim_lbl = (
        "Channel Strip Pre-Gain" if daw_mode == "cubase"
        else ("Input Trim (Built-in)" if daw_mode == "ardour"
              else ("Pre-Insert Trim" if daw_mode == "studiopro" else "Slot 1 Trim"))
    )
    mapping = {
        "clip_gain_and_fader": f"{clip_lbl} + Inverse Fader",
        "clip_gain_unity": f"{clip_lbl} (Unity Faders)",
        "trim_and_fader": f"{trim_lbl} + Inverse Fader",
        "trim_unity": f"{trim_lbl} (Unity Faders)",
        "none": "Off (0.0 dB pre-insert & faders)",
    }
    return mapping.get(eff, eff)


def format_compact_bus_token(
    opts: Mapping[str, Any],
    *,
    can_trim_bus: bool = True,
) -> tuple[str | None, str]:
    """Return ``(compact_bus_token, full_bus_detail)`` for the active DAW configuration."""
    if str(opts.get("gain_staging_mode", GAIN_STAGING_PRESERVE_MIX)) == GAIN_STAGING_OFF:
        return None, "Off (Gain Staging: Off)"
    if not opts.get("stage_bus_faders", True):
        return "Bus Off", "Off"
    ceil_db = float(opts.get("fader_ceiling_db", 6.0))
    is_unity = (not opts.get("preserve_balance", True)) or str(opts.get("gain_mode", "")) in (
        "trim_unity",
        "clip_gain_unity",
    )
    if is_unity and can_trim_bus:
        return "Bus 0 dB", "On (0 dB unity bus faders)"
    if is_unity:
        return f"Bus +{ceil_db:.1f} dB", f"On (fader fallback, +{ceil_db:.1f} dB ceiling)"
    return f"Bus +{ceil_db:.1f} dB", f"On (+{ceil_db:.1f} dB ceiling)"


@dataclass(frozen=True)
class CompactSummarySpec:
    """Inputs for building a single-line DAW config strip and its full hover tooltip."""

    target_title: str
    is_blank_project: bool
    mode_token: str
    mode_detail: str
    tokens: tuple[str, ...]
    detail_rows: tuple[tuple[str, str], ...]


def build_compact_daw_summary(spec: CompactSummarySpec) -> tuple[str, str]:
    """Build ``(single_line_text, rich_html_tooltip)`` from a :class:`CompactSummarySpec`."""
    parts: list[str] = []
    if spec.is_blank_project:
        parts.append("Blank")
    parts.append(spec.mode_token)
    parts.extend(tok for tok in spec.tokens if tok)
    single_line = _SEP.join(parts)

    rows = [("Gain Mode", spec.mode_detail), *spec.detail_rows]
    row_html = "".join(
        f'<div style="margin-top:2px;">'
        f'<span style="color:{COLORS["metadata"]};">{escape(label)}:</span> '
        f'<span style="color:{COLORS["text"]};">{escape(val).replace(chr(10), "<br/>")}</span></div>'
        for label, val in rows
        if val
    )
    tooltip_html = (
        f'<div style="color:{COLORS["text"]}; font-weight:600; margin-bottom:2px;">'
        f"{escape(spec.target_title)}</div>"
        f"{row_html}"
    )
    return single_line, tooltip_html


class SpaceSafeLinkButton(QPushButton):
    """Flat inline action/toggle link that accepts Space ShortcutOverride while focused."""

    def __init__(
        self,
        text: str,
        *,
        color: str = COLORS["information"],
        font_weight: str = "bold",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"QPushButton {{ border: 2px solid transparent; background: transparent; "
            f"color: {color}; font-weight: {font_weight}; padding: 0px 2px; border-radius: 2px; }}"
            f"QPushButton:hover {{ text-decoration: underline; }}"
            f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
            f"QPushButton:disabled {{ color: {COLORS['dim']}; }}"
        )

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_Space
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)


class CollapsibleAuditBanner(QWidget):
    """Single-line amber Template audit banner with hover tooltip and zero-shift click-to-expand."""

    expanded_changed = Signal(bool)

    def __init__(self, object_name: str = "dawNoDonorBanner", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._warnings: tuple[str, ...] = ()
        self._expanded = False
        self.setObjectName(object_name)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            f"QWidget#{object_name} {{ background-color: {_AMBER_FILL_RGBA}; "
            f"border: 1px solid {_AMBER_BORDER_RGBA}; "
            f"border-left: 3px solid {COLORS['attention']}; border-radius: 2px; }}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)
        self.header_row, self.summary_label, self.toggle_btn = self._build_header_row()
        self.header_row.installEventFilter(self)
        self.summary_label.installEventFilter(self)
        outer.addWidget(self.header_row)

        self.divider, self.details_container, self.details_label = self._build_details_panel()
        outer.addWidget(self.divider)
        outer.addWidget(self.details_container)
        self.hide()

    def _build_header_row(self) -> tuple[QWidget, ElidingBannerLabel, SpaceSafeLinkButton]:
        row = QWidget(self)
        row.setFixedHeight(26)
        row.setCursor(Qt.CursorShape.PointingHandCursor)
        row.setStyleSheet("border: none; background: transparent;")
        h_lay = QHBoxLayout(row)
        h_lay.setContentsMargins(7, 0, 7, 0)
        h_lay.setSpacing(8)
        summary = ElidingBannerLabel("", row)
        summary.setCursor(Qt.CursorShape.PointingHandCursor)
        summary.setStyleSheet(f"border: none; background: transparent; color: {COLORS['attention']};")
        h_lay.addWidget(summary, 1)
        btn = SpaceSafeLinkButton("Details \u25be", color=COLORS["attention"], font_weight="600", parent=row)
        btn.setObjectName("auditBannerToggleBtn")
        btn.clicked.connect(self.toggle_expanded)
        h_lay.addWidget(btn, 0)
        return row, summary, btn

    def _build_details_panel(self) -> tuple[QFrame, QWidget, QLabel]:
        divider = QFrame(self)
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"border: none; background-color: {_AMBER_DIVIDER_RGBA};")
        divider.hide()
        container = QWidget(self)
        container.setStyleSheet("border: none; background: transparent;")
        d_lay = QVBoxLayout(container)
        d_lay.setContentsMargins(7, 5, 7, 6)
        d_lay.setSpacing(0)
        details = QLabel("", container)
        details.setWordWrap(True)
        details.setTextFormat(Qt.TextFormat.RichText)
        details.setStyleSheet(f"border: none; background: transparent; color: {_AMBER_DETAIL_TEXT};")
        d_lay.addWidget(details)
        container.hide()
        return divider, container, details

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched in (self.header_row, self.summary_label)
            and isinstance(watched, QWidget)
            and isinstance(event, QMouseEvent)
            and event.type() == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
            and self.isEnabled()
            and bool(self._warnings)
            and watched.rect().contains(event.position().toPoint())
        ):
            self.toggle_expanded()
            return True
        return super().eventFilter(watched, event)

    def is_expanded(self) -> bool:
        return self._expanded

    def warnings(self) -> tuple[str, ...]:
        return self._warnings

    def set_expanded(self, expanded: bool) -> None:
        want = bool(expanded) and bool(self._warnings)
        if want == self._expanded and (not self.details_container.isHidden()) == want:
            return
        self._expanded = want
        self.toggle_btn.setText("Hide \u25b4" if want else "Details \u25be")
        self.divider.setVisible(want)
        self.details_container.setVisible(want)
        self.expanded_changed.emit(want)

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def collapse(self) -> None:
        self.set_expanded(False)

    def set_audit_warnings(
        self, warnings: Sequence[str], *, is_blank_project: bool = False
    ) -> None:
        """Display structured template/blank audit warnings (collapsing automatically when empty)."""
        cleaned = tuple(w.strip() for w in warnings if w and w.strip())
        self._warnings = cleaned
        if not cleaned:
            self.summary_label.setText("")
            self.summary_label.setToolTip("")
            self.header_row.setToolTip("")
            self.details_label.setText("")
            self.collapse()
            self.hide()
            return
        header = format_audit_banner_header(cleaned, is_blank_project=is_blank_project)
        tip_html = format_audit_tooltip_html(cleaned, is_blank_project=is_blank_project)
        bullets_html = "".join(
            f'<div style="margin-top:{0 if idx == 0 else 3}px; color:{_AMBER_DETAIL_TEXT};">'
            f"&bull; {escape(w)}</div>"
            for idx, w in enumerate(cleaned)
        )
        self.summary_label.setText(header)
        self.summary_label.setToolTip(tip_html)
        self.header_row.setToolTip(tip_html)
        self.details_label.setText(bullets_html)
        self.toggle_btn.show()
        self.show()

    def set_plain_warning(self, message: str, *, is_blank_project: bool = False) -> None:
        """Display a single non-empty warning string, or clear and hide when empty."""
        msg = (message or "").strip()
        if not msg:
            self.set_audit_warnings(())
            return
        self.set_audit_warnings((msg,), is_blank_project=is_blank_project)
