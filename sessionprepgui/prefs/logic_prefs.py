"""Logic Pro Preferences widgets and control wiring."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from sessionpreplib.models import ParamHelp, ParamSpec

from .param_form import build_locked_param_row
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
            "Fader Ceiling (dB) caps track and bus fader levels (0.0 to +6.0 dB, default +6.0 dB)."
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


_LOGIC_TRIM_LOCKED_SPEC = ParamSpec(
    key="logic_trim_plugin_locked",
    type=str,
    default="Apple Utility \u2192 Gain (Built-in)",
    label="Pre-Insert Trim",
    group="Gain Staging & Bus Calibration",
    help=ParamHelp(
        summary="Logic Pro always uses Apple's built-in Utility \u2192 Gain plugin in Slot 1 (Mono & Stereo).",
        what_it_controls=(
            "Logic Pro ships with Apple's built-in Utility \u2192 Gain plugin (\u221296 to +24 dB smooth "
            "continuous range), so SessionPrep uses it directly for Summing Stack / Aux bus calibration "
            "and for audio tracks whenever Track Gain Method is set to Pre-Insert Trim."
        ),
        interactions=(
            "Requires zero third-party plugins and works across every Logic Pro installation.",
        ),
        impact_scope="phase3",
    ),
)


def build_logic_trim_locked_row(*, session_local: bool = False) -> tuple[QWidget, QWidget]:
    """Build the locked Fusion row for Logic Pro's built-in Apple Utility -> Gain stage."""
    return build_locked_param_row(
        _LOGIC_TRIM_LOCKED_SPEC,
        daw_name="Logic Pro",
        fixed_value_text="Apple Utility \u2192 Gain (Built-in)",
        session_local=session_local,
    )
