"""Cubase / Nuendo Preferences widgets and control wiring."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from sessionpreplib.daw_processors.cubase_audit import (
    CUBASE_DEFAULT_FADER_CEILING_DB,
    CUBASE_FADER_MAX_DB,
)
from sessionpreplib.models import ParamHelp, ParamSpec

from .param_form import build_locked_param_row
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


_CUBASE_TRIM_LOCKED_SPEC = ParamSpec(
    key="cubase_trim_plugin_locked",
    type=str,
    default="Channel Strip Pre-Gain (Built-in)",
    label="Pre-Insert Trim",
    group="Gain Staging & Bus Calibration",
    help=ParamHelp(
        summary="Cubase / Nuendo always uses its built-in Channel Strip Pre-Gain stage (\u00b148 dB, pre-Slot 1).",
        what_it_controls=(
            "Cubase / Nuendo provides a native \u00b148.0 dB Channel Strip Pre-Gain stage directly "
            "before Slot 1 on every audio track and Group Channel, consuming zero insert slots."
        ),
        interactions=(
            "Used automatically for Group Channel bus calibration and for audio tracks whenever Track Gain Method is set to Pre-Insert Trim.",
        ),
        impact_scope="phase3",
    ),
)


def build_cubase_trim_locked_row(*, session_local: bool = False) -> tuple[QWidget, QWidget]:
    """Build the locked Fusion row for Cubase / Nuendo's built-in Channel Strip Pre-Gain stage."""
    return build_locked_param_row(
        _CUBASE_TRIM_LOCKED_SPEC,
        daw_name="Cubase / Nuendo",
        fixed_value_text="Channel Strip Pre-Gain (Built-in)",
        session_local=session_local,
    )
