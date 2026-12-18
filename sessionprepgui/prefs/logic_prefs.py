"""Logic Pro Preferences widgets and control wiring."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QWidget

from sessionpreplib.models import ParamHelp, ParamSpec

from .protools_prefs import _set_param_row_enabled
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

_LOGIC_TEMPLATES_SPEC = ParamSpec(
    key="logic_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary="Named Logic Pro mix templates (.logicx) selectable in Phase 3, with per-template Fader Ceiling (dB).",
        what_it_controls=(
            "Configures the Logic Pro .logicx mix templates offered in Phase 3 Session Assembly. "
            "Fader Ceiling (dB) caps leaf and bus fader staging (0.0 to +6.0 dB, default +6.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each Logic Pro mix template package (.logicx) you use.",
            "Lower Fader Ceiling (dB) below +6.0 dB if you prefer extra manual fader headroom.",
        ),
        interactions=(
            "Enable Blank Project Choice above adds a zero-template 'Blank Logic Pro Project' target (+6.0 dB default ceiling).",
        ),
        impact_scope="phase3",
    ),
)


class LogicTemplatesWidget(DawTemplatesTableWidget):
    """Unified Logic Pro ``.logicx`` Mix Templates table (Name, Template Path, Fader Ceiling)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_LOGIC_TEMPLATES_SPEC,
                path_placeholder="Path to .logicx package",
                file_dialog_title="Select Logic Pro Template (.logicx)",
                file_dialog_filter="Logic Pro Projects (*.logicx)",
                pick_directory_non_macos=True,
                fader_min_db=0.0,
                fader_max_db=6.0,
                fader_default_db=6.0,
            ),
            parent=parent,
        )


def build_logic_trim_info_row() -> QWidget:
    """Read-only info row identifying Logic's built-in Apple Utility -> Gain plugin."""
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 2, 0, 2)
    h.setSpacing(8)
    lbl = QLabel("Bus / Slot 1 Trim")
    val = QLabel("Apple Utility \u2192 Gain (built-in \u00b7 Mono & Stereo)")
    val.setStyleSheet("color: #b8b8b8;")
    val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    h.addWidget(lbl)
    h.addStretch(1)
    h.addWidget(val)
    return row


def install_logic_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Enable ``logic_apply_trim_gain`` whenever bus staging or track Slot 1 Trim is active."""
    by_key = dict(widgets)
    mode_combo = by_key.get("logic_gain_mode")
    insert_cb = by_key.get("logic_insert_track_trim")
    apply_cb = by_key.get("logic_apply_trim_gain")
    bus_cb = by_key.get("logic_stage_bus_faders")

    def _sync(*, from_mode: bool = False) -> None:
        mode = str(mode_combo.currentData() or "") if isinstance(mode_combo, QComboBox) else ""
        if from_mode and mode in ("trim_and_fader", "trim_unity") and isinstance(insert_cb, QCheckBox):
            if not insert_cb.isChecked():
                insert_cb.setChecked(True)
        if not isinstance(apply_cb, QCheckBox):
            return
        ins_on = isinstance(insert_cb, QCheckBox) and insert_cb.isChecked()
        bus_on = isinstance(bus_cb, QCheckBox) and bus_cb.isChecked()
        uses_trim = bus_on or ins_on or mode in ("trim_and_fader", "trim_unity")
        _set_param_row_enabled(apply_cb, uses_trim)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _i: _sync(from_mode=True))
    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _c: _sync())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
