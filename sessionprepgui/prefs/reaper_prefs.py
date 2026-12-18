"""REAPER Preferences widgets and control wiring."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QCheckBox, QComboBox, QWidget

from sessionpreplib.models import ParamHelp, ParamSpec

from .protools_prefs import _set_param_row_enabled
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

_REAPER_TEMPLATES_SPEC = ParamSpec(
    key="reaper_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary="Named REAPER mix templates (.rpp) selectable in Phase 3, with per-template Fader Ceiling (dB).",
        what_it_controls=(
            "Configures the REAPER .rpp mix templates offered in Phase 3 Session Assembly. "
            "Fader Ceiling (dB) caps leaf and bus fader staging (0.0 to +24.0 dB, default +12.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each REAPER mix template you use in production.",
            "Match Fader Ceiling (dB) to your REAPER project's volume fader range.",
        ),
        interactions=(
            "Enable Blank Project Choice above adds a zero-template 'Blank REAPER Project' target (+12.0 dB default ceiling).",
        ),
        impact_scope="phase3",
    ),
)


class ReaperTemplatesWidget(DawTemplatesTableWidget):
    """Unified REAPER ``.rpp`` Mix Templates table (Name, Template Path, Fader Ceiling)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_REAPER_TEMPLATES_SPEC,
                path_placeholder="Path to .rpp file",
                file_dialog_title="Select REAPER Template (.rpp)",
                file_dialog_filter="REAPER Project (*.rpp);;All Files (*)",
                fader_min_db=0.0,
                fader_max_db=24.0,
                fader_default_db=12.0,
            ),
            parent=parent,
        )


def install_reaper_trim_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Disable ``reaper_trim_plugin`` only when both Slot 1 Trim checkboxes are unchecked."""
    by_key = dict(widgets)
    trim_combo = by_key.get("reaper_trim_plugin")
    insert_cb = by_key.get("reaper_insert_track_trim")
    apply_cb = by_key.get("reaper_apply_trim_gain")

    def _sync() -> None:
        if not isinstance(trim_combo, QComboBox):
            return
        ins_on = isinstance(insert_cb, QCheckBox) and insert_cb.isChecked()
        app_on = isinstance(apply_cb, QCheckBox) and apply_cb.isChecked()
        _set_param_row_enabled(trim_combo, ins_on or app_on)

    if isinstance(insert_cb, QCheckBox):
        insert_cb.toggled.connect(lambda _c: _sync())
    if isinstance(apply_cb, QCheckBox):
        apply_cb.toggled.connect(lambda _c: _sync())
    _sync()
    return _sync
