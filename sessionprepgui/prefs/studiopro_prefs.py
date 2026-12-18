"""Fender Studio Pro Preferences widgets and control wiring."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QCheckBox, QComboBox, QWidget

from sessionpreplib.daw_processors.studiopro_audit import STUDIOPRO_FADER_MAX_DB
from sessionpreplib.models import ParamHelp, ParamSpec

from .protools_prefs import _set_param_row_enabled
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

_STUDIOPRO_TEMPLATES_SPEC = ParamSpec(
    key="studiopro_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary="Named Fender Studio Pro / Studio One mix templates (.song) selectable in Phase 3.",
        what_it_controls=(
            "Configures the .song mix templates offered in Phase 3 Session Assembly. "
            "Fader Ceiling (dB) caps leaf and bus fader staging (0.0 to +10.0 dB, default +10.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each Studio Pro / Studio One .song template you use.",
            "Lower Fader Ceiling (dB) below +10.0 dB if you prefer extra manual fader headroom.",
        ),
        interactions=(
            "Enable Blank Project Choice above adds a zero-template 'Blank Fender Studio Pro Project' target (+10.0 dB default ceiling).",
        ),
        impact_scope="phase3",
    ),
)


class StudioProTemplatesWidget(DawTemplatesTableWidget):
    """Unified Fender Studio Pro ``.song`` Mix Templates table (Name, Template Path, Fader Ceiling)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_STUDIOPRO_TEMPLATES_SPEC,
                path_placeholder="Path to .song file",
                file_dialog_title="Select Fender Studio Pro Template (.song)",
                file_dialog_filter="Fender Studio Pro Song (*.song);;All Files (*)",
                fader_min_db=0.0,
                fader_max_db=STUDIOPRO_FADER_MAX_DB,
                fader_default_db=STUDIOPRO_FADER_MAX_DB,
            ),
            parent=parent,
        )


def install_studiopro_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Synchronize Studio Pro gain-mode, track-trim, trim-mechanism, and apply-trim controls."""
    by_key = dict(widgets)
    mode_combo = by_key.get("studiopro_gain_mode")
    insert_cb = by_key.get("studiopro_insert_track_trim")
    trim_combo = by_key.get("studiopro_trim_plugin")
    apply_cb = by_key.get("studiopro_apply_trim_gain")
    bus_cb = by_key.get("studiopro_stage_bus_faders")

    def _sync(*, from_mode: bool = False) -> None:
        del from_mode
        mode = str(mode_combo.currentData() or "") if isinstance(mode_combo, QComboBox) else ""
        is_trim_mode = mode in ("trim_and_fader", "trim_unity")
        if isinstance(insert_cb, QCheckBox):
            if is_trim_mode:
                if not insert_cb.isChecked():
                    insert_cb.setChecked(True)
                _set_param_row_enabled(insert_cb, False)
            else:
                _set_param_row_enabled(insert_cb, True)
        ins_on = is_trim_mode or (isinstance(insert_cb, QCheckBox) and insert_cb.isChecked())
        bus_on = isinstance(bus_cb, QCheckBox) and bus_cb.isChecked()
        uses_trim = bus_on or ins_on
        if isinstance(trim_combo, QComboBox):
            _set_param_row_enabled(trim_combo, uses_trim)
        if isinstance(apply_cb, QCheckBox):
            _set_param_row_enabled(apply_cb, uses_trim)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _i: _sync(from_mode=True))
    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _c: _sync())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
