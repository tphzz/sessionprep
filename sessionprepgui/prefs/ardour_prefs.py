"""Ardour 7 / 8 / 9 Preferences widgets and locked Input Trim row wiring."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from sessionpreplib.daw_processors.ardour_audit import (
    ARDOUR_DEFAULT_FADER_CEILING_DB,
    ARDOUR_FADER_MAX_DB,
)
from sessionpreplib.models import ParamHelp, ParamSpec

from .param_form import build_locked_param_row
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

_ARDOUR_TEMPLATES_SPEC = ParamSpec(
    key="ardour_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary="Named Ardour 7 / 8 / 9 sessions (.ardour) or templates (.template) selectable in Phase 3.",
        what_it_controls=(
            "Configures the Ardour 7 / 8 / 9 .ardour sessions and .template session templates offered in "
            "Phase 3 Session Assembly. Fader Ceiling (dB) caps leaf and bus fader staging (0.0 to +12.0 dB, "
            "default +6.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each Ardour .ardour session or .template file you start mixes from.",
            "Set Fader Ceiling (dB) to +6.0 dB (standard Ardour fader ceiling) or up to +12.0 dB if needed.",
        ),
        interactions=(
            "Enable Blank Project Choice above adds a zero-template 'Blank Ardour Project' target (+6.0 dB default ceiling).",
            "Legacy Ardour <= 6 files (version < 7000) and Harrison Mixbus sessions/templates are rejected during template audit.",
        ),
        impact_scope="phase3",
    ),
)


class ArdourTemplatesWidget(DawTemplatesTableWidget):
    """Unified Ardour ``.ardour`` / ``.template`` Mix Templates table (Name, Template Path, Fader Ceiling)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_ARDOUR_TEMPLATES_SPEC,
                path_placeholder="Path to .ardour or .template file",
                file_dialog_title="Select Ardour Session or Template (.ardour / .template)",
                file_dialog_filter="Ardour Sessions & Templates (*.ardour *.template);;All Files (*)",
                fader_min_db=0.0,
                fader_max_db=ARDOUR_FADER_MAX_DB,
                fader_default_db=ARDOUR_DEFAULT_FADER_CEILING_DB,
            ),
            parent=parent,
        )


_ARDOUR_TRIM_LOCKED_SPEC = ParamSpec(
    key="ardour_trim_plugin_locked",
    type=str,
    default="Input Trim (Built-in \u00b7 \u00b120 dB)",
    label="Pre-Insert Trim",
    group="Gain Staging & Bus Calibration",
    help=ParamHelp(
        summary="Ardour always uses its built-in pre-Slot 1 Input Trim stage (\u00b120.0 dB, zero third-party plugins).",
        what_it_controls=(
            "Ardour provides a built-in \u00b120.0 dB Input Trim processor directly before Slot 1 inserts "
            "on every AudioTrack and AudioBus, consuming zero insert slots and never blocked by existing "
            "LV2/VST3/AU/CLAP bus plugins."
        ),
        interactions=(
            "Used automatically for AudioBus calibration and for audio tracks whenever Track Gain Method is set to Pre-Insert Trim (Built-in).",
        ),
        impact_scope="phase3",
    ),
)


def build_ardour_trim_locked_row(*, session_local: bool = False) -> tuple[QWidget, QWidget]:
    """Build the locked Fusion row for Ardour's built-in \u00b120 dB Input Trim stage."""
    return build_locked_param_row(
        _ARDOUR_TRIM_LOCKED_SPEC,
        daw_name="Ardour",
        fixed_value_text="Input Trim (Built-in \u00b7 \u00b120 dB)",
        session_local=session_local,
    )
