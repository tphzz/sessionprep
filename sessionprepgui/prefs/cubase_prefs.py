"""Cubase / Nuendo Preferences widgets and control wiring."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QWidget

from sessionpreplib.daw_processors.cubase_audit import (
    CUBASE_DEFAULT_FADER_CEILING_DB,
    CUBASE_FADER_MAX_DB,
)
from sessionpreplib.models import ParamHelp, ParamSpec

from .protools_prefs import _set_param_row_enabled
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

_CUBASE_TEMPLATES_SPEC = ParamSpec(
    key="cubase_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary="Named Cubase / Nuendo 12+ mix templates (.cpr) selectable in Phase 3.",
        what_it_controls=(
            "Configures the Cubase / Nuendo .cpr mix templates offered in Phase 3 Session Assembly. "
            "Fader Ceiling (dB) caps leaf and bus fader staging (0.0 to +12.0 dB, default +6.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each Cubase / Nuendo .cpr template you start mixes from.",
            "Set Fader Ceiling (dB) to +6.0 dB (standard) or up to +12.0 dB if your MixConsole uses extended fader gain.",
        ),
        interactions=(
            "Enable Blank Project Choice above adds a zero-template 'Blank Cubase / Nuendo Project' target (+6.0 dB default ceiling).",
        ),
        impact_scope="phase3",
    ),
)


class CubaseTemplatesWidget(DawTemplatesTableWidget):
    """Unified Cubase / Nuendo ``.cpr`` Mix Templates table (Name, Template Path, Fader Ceiling)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_CUBASE_TEMPLATES_SPEC,
                path_placeholder="Path to .cpr file",
                file_dialog_title="Select Cubase / Nuendo Template (.cpr)",
                file_dialog_filter="Cubase / Nuendo Projects (*.cpr);;All Files (*)",
                fader_min_db=0.0,
                fader_max_db=CUBASE_FADER_MAX_DB,
                fader_default_db=CUBASE_DEFAULT_FADER_CEILING_DB,
            ),
            parent=parent,
        )


def build_cubase_trim_info_row() -> QWidget:
    """Read-only info row identifying Cubase / Nuendo's built-in Channel Strip Pre-Gain stage."""
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 2, 0, 2)
    h.setSpacing(8)
    lbl = QLabel("Channel Strip Pre-Gain")
    val = QLabel("Built-in Pre-Gain (\u00b148.0 dB \u00b7 pre-Slot 1 \u00b7 zero insert slots)")
    val.setStyleSheet("color: #b8b8b8;")
    val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    h.addWidget(lbl)
    h.addStretch(1)
    h.addWidget(val)
    return row


def install_cubase_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Enable ``cubase_apply_trim_gain`` whenever Channel Strip Pre-Gain track method or bus staging is active."""
    by_key = dict(widgets)
    method_combo = by_key.get("cubase_track_gain_method")
    apply_cb = by_key.get("cubase_apply_trim_gain")
    bus_cb = by_key.get("cubase_stage_bus_faders")

    def _sync() -> None:
        if not isinstance(apply_cb, QCheckBox):
            return
        method = str(method_combo.currentData() or "clip_gain") if isinstance(method_combo, QComboBox) else "clip_gain"
        bus_on = isinstance(bus_cb, QCheckBox) and bus_cb.isChecked()
        _set_param_row_enabled(apply_cb, (method == "trim") or bus_on)

    if isinstance(method_combo, QComboBox):
        method_combo.currentIndexChanged.connect(lambda _i: _sync())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
