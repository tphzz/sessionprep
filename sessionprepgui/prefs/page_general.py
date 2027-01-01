"""GeneralPage — application-level settings (app + waveform prefs)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QVBoxLayout,
    QSpinBox,
    QWidget,
)

from sessionpreplib.models import ParamHelp, ParamSpec
from sessionpreplib.monitor import DEFAULT_MONITOR_PAN_LAW, VALID_MONITOR_PAN_LAWS
from sessionpreplib.raw_sum import VALID_RAW_SUM_FORMATS, VALID_RAW_SUM_PAN_LAW_MODES
from sessionprepgui.settings import DEFAULT_SCALE_FACTOR

from .param_form import (
    _build_param_page,
    _read_widget,
    _set_param_row_enabled,
    _set_widget_value,
    sanitize_output_folder,
)

# ---------------------------------------------------------------------------
# Page-level param specs (data, not UI)
# ---------------------------------------------------------------------------

_APP_PARAMS = [
    ParamSpec(
        key="default_project_dir", type=str, default="",
        label="Default project directory",
        description=(
            "When set, the Open Folder dialog starts in this directory. "
            "Leave empty to use the system default."
        ),
        widget_hint="path_picker_folder",
        group="Folders & Output Paths",
        help=ParamHelp(
            summary="Starting folder shown when you click Open Folder to load a session.",
            what_it_controls=(
                "Sets the initial directory for the Open Folder dialog so you can jump straight "
                "to your studio's incoming-stems or client-projects drive. Leave empty to use "
                "the operating system's default folder."
            ),
            when_to_adjust=(
                "Point to your main client stems or active mixes directory to save browsing clicks.",
                "Leave empty if you work across multiple changing external drives.",
            ),
            impact_scope="display",
        ),
    ),
    ParamSpec(
        key="phase1_output_folder", type=str, default="sp_01_tracklayout",
        label="Phase 1: track layout folder name",
        description=(
            "Name of the subfolder (relative to the project directory) "
            "where track-layout audio files are written after "
            "applying channel layout changes. "
            "Must be a simple folder name without path separators."
        ),
        group="Folders & Output Paths",
        help=ParamHelp(
            summary="Subfolder inside the project directory where Phase 1 track-layout audio is written.",
            what_it_controls=(
                "Names the relative subfolder created when Phase 1 applies stereo splits, dual-mono "
                "collapses, or channel layout changes. Must be a single safe folder name without "
                "slashes or reserved OS characters."
            ),
            when_to_adjust=(
                "Keep 'sp_01_tracklayout' so Phase 1 and Phase 2 folders sort cleanly in order.",
                "Customize only to match an existing studio folder-naming convention.",
            ),
            interactions=(
                "Applies on the next Phase 1 Track Layout export; existing folders are never renamed.",
            ),
            impact_scope="phase1",
        ),
    ),
    ParamSpec(
        key="phase2_output_folder", type=str, default="sp_02_prepared",
        label="Phase 2: prepared folder name",
        description=(
            "Name of the subfolder (relative to the project directory) "
            "where processed audio files are written after "
            "applying analysis processors (e.g. normalization). "
            "Must be a simple folder name without path separators."
        ),
        group="Folders & Output Paths",
        help=ParamHelp(
            summary="Subfolder inside the project directory where Phase 2 repaired audio is written.",
            what_it_controls=(
                "Names the relative subfolder created when Phase 2 Prepare renders repaired "
                "audio stems (DC removal, Subsonic filter, Ultrasonic filter). "
                "Must be a single safe folder name without path separators."
            ),
            when_to_adjust=(
                "Keep 'sp_02_prepared' to distinguish repaired stems cleanly from untouched source files.",
                "Customize to fit a studio archival structure if needed.",
            ),
            interactions=(
                "Applies on the next Phase 2 Prepare render; Phase 3 automatically routes repaired WAVs from this folder.",
            ),
            impact_scope="phase2",
        ),
    ),
    ParamSpec(
        key="scale_factor", type=(int, float), default=DEFAULT_SCALE_FACTOR,
        min=0.5, max=4.0,
        label="HiDPI scale factor",
        description=(
            "Scale factor for the application UI. "
            "Requires a restart to take effect."
        ),
        group="Display & Scaling",
        help=ParamHelp(
            summary="Global UI zoom multiplier for SessionPrep's interface (requires restart).",
            what_it_controls=(
                "Scales SessionPrep's interface independently of your OS display scaling so "
                "tables, waveforms, and controls stay crisp and comfortable on 4K or ultrawide monitors."
            ),
            effect_low="Smaller, denser UI (0.75–1.0); fits more tracks and columns on screen.",
            effect_high="Larger, easier-to-read text and controls (1.25–2.0) on HiDPI screens.",
            when_to_adjust=(
                "Increase to 1.25 or 1.5 on 4K displays if text or buttons feel small.",
                "Decrease toward 1.0 on compact laptops where vertical room is tight.",
            ),
            interactions=(
                "Restart SessionPrep after saving for the new scale factor to take effect.",
            ),
            impact_scope="restart",
        ),
    ),
    ParamSpec(
        key="spectrogram_colormap", type=str, default="magma",
        choices=["magma", "viridis", "grayscale"],
        choice_labels={
            "magma": "Magma (dark violet \u2192 bright gold)",
            "viridis": "Viridis (blue \u2192 green \u2192 yellow)",
            "grayscale": "Grayscale (monochrome)",
        },
        label="Spectrogram color theme",
        description="Color palette used for the spectrogram display.",
        group="Display & Scaling",
        help=ParamHelp(
            summary="Color palette used to map spectral energy in the File Detail spectrogram.",
            what_it_controls=(
                "Selects the color scale used to display low-to-high energy "
                "across frequency and time in the spectrogram view."
            ),
            option_effects={
                "magma": "High-contrast dark-background ramp (black -> violet -> orange -> white); makes subsonic/ultrasonic artifacts pop.",
                "viridis": "Colorblind-friendly blue -> teal -> yellow ramp with softer contrast.",
                "grayscale": "Neutral monochrome intensity scale for distraction-free inspection.",
            },
            when_to_adjust=(
                "Keep Magma for maximum contrast on dark themes.",
                "Switch to Viridis or Grayscale for color-vision accessibility or neutral viewing.",
            ),
            impact_scope="display",
        ),
    ),
    ParamSpec(
        key="report_verbosity", type=str, default="normal",
        choices=["normal", "verbose"],
        choice_labels={
            "normal": "Normal (concise)",
            "verbose": "Verbose (extended metrics)",
        },
        label="Report verbosity",
        description=(
            "Controls the level of detail shown in track reports. "
            "Verbose mode includes additional level and gain-staging details."
        ),
        group="Waveform & Reports",
        help=ParamHelp(
            summary="Controls whether File Reports show concise summaries or extended level and gain-staging details.",
            what_it_controls=(
                "Adjusts the amount of analytical detail rendered in per-track File Reports without "
                "changing any detection thresholds or gain-staging calculations."
            ),
            option_effects={
                "normal": "Shows key peak/RMS values, governing gain mode, and actionable detector findings.",
                "verbose": "Adds extended diagnostic metrics, intermediate gain calculations, and extra level details.",
            },
            when_to_adjust=(
                "Keep Normal for fast daily mix prep.",
                "Switch to Verbose when debugging why a track hit peak vs. RMS governance or inspecting borderline detections.",
            ),
            impact_scope="display",
        ),
    ),
    ParamSpec(
        key="invert_scroll", type=str, default="default",
        choices=["default", "horizontal", "vertical", "both"],
        choice_labels={
            "default": "Default",
            "horizontal": "Horizontal (timeline pan)",
            "vertical": "Vertical (lanes & frequency)",
            "both": "Both axes",
        },
        label="Invert mouse-wheel scrolling",
        description=(
            "Reverses the scroll direction in the waveform/spectrogram view. "
            "'horizontal' inverts Shift+wheel (timeline panning), "
            "'vertical' inverts multi-channel lane scrolling and Shift+Alt+wheel (frequency panning), "
            "'both' inverts both axes."
        ),
        group="Waveform & Reports",
        help=ParamHelp(
            summary="Reverses mouse-wheel scrolling and panning direction in waveform and spectrogram views.",
            what_it_controls=(
                "Matches SessionPrep's waveform channel-lane scrolling, Shift+wheel timeline panning, "
                "and Shift+Alt+wheel spectrogram frequency panning to your OS trackpad ('Natural Scrolling') "
                "or mouse preference."
            ),
            option_effects={
                "default": "Standard desktop scroll direction on both horizontal and vertical axes.",
                "horizontal": "Reverses Shift+wheel timeline panning only.",
                "vertical": "Reverses multi-channel waveform lane scrolling and Shift+Alt+wheel spectrogram frequency panning.",
                "both": "Reverses both horizontal timeline panning and vertical lane/frequency scrolling.",
            },
            when_to_adjust=(
                "Set to Horizontal or Both if you use macOS Natural Scrolling or inverted trackpad gestures.",
            ),
            impact_scope="display",
        ),
    ),
    ParamSpec(
        key="monitor_pan_law_db", type=str, default=DEFAULT_MONITOR_PAN_LAW,
        choices=list(VALID_MONITOR_PAN_LAWS),
        choice_labels={
            "-3": "-3 dB (Equal Power)",
            "0": "0 dB (Unity / Reaper)",
            "-6": "-6 dB (Linear)",
        },
        label="Multi-track mono pan law",
        description=(
            "Centering gain applied to mono tracks when auditioning multiple tracks "
            "together in stereo."
        ),
        group="Waveform & Reports",
        help=ParamHelp(
            summary="Mono-to-stereo centering pan law used when auditioning multiple tracks together.",
            what_it_controls=(
                "Centers mono tracks into L/R when auditioning multiple tracks together. "
                "Paired with uniform -1.0 dBFS sample-peak leveling (up to +12 dB boost on quiet "
                "sums, noise-floor gated below -60 dBFS) so stereo imaging and relative track "
                "balance stay true."
            ),
            option_effects={
                "-3": "Equal-power mono-in-stereo centering (-3 dB per side). Balanced default for mixed mono + stereo sessions.",
                "0": "Unity center sum (0 dB per side), matching Reaper's default pan law.",
                "-6": "Linear center attenuation (-6 dB per side) for softer mono stems against wide stereo buses.",
            },
            when_to_adjust=(
                "Keep -3 dB (Equal Power) for natural loudness balance between mono and stereo stems.",
                "Switch to 0 dB (Unity / Reaper) to match Reaper's default unity center sum.",
                "Switch to -6 dB (Linear) if mono stems feel too forward against wide stereo buses.",
            ),
            impact_scope="display",
        ),
    ),
    ParamSpec(
        key="export_reference_sum_on_create", type=bool, default=False,
        label="Export unaltered reference sum on Phase 3 Create",
        description=(
            "Automatically writes <ProjectName>_Unaltered_Sum.wav alongside every "
            "assembled DAW project (interactive Create and Batch Mode)."
        ),
        group="Reference Sum Export",
        help=ParamHelp(
            summary="Automatically exports a pure, unaltered stereo WAV sum alongside each assembled DAW session.",
            what_it_controls=(
                "When enabled, Phase 3 Create and Batch Mode write <ProjectName>_Unaltered_Sum.wav "
                "immediately after DAW assembly succeeds, summing only the exact tracks exported to "
                "that DAW directly from raw, unrepaired, 0.0 dB source audio."
            ),
            when_to_adjust=(
                "Enable if you routinely run polarity-inverted DAW null tests against your staged "
                "session or keep a delivered rough-balance reference track in every project.",
                "Keep Off if you only need an unaltered sum occasionally via File \u203a Export Unaltered Sum\u2026",
            ),
            interactions=(
                "Writes inside the project folder for folder-based DAWs (Pro Tools, REAPER, Cubase/Nuendo, "
                "Fender Studio Pro, Ardour) and beside .logicx / .dawproject bundles.",
                "If companion export fails (e.g., mixed sample rates or >2 ch tracks), the assembled DAW "
                "project stays intact and a non-destructive warning is reported.",
            ),
            impact_scope="phase3",
        ),
    ),
    ParamSpec(
        key="reference_sum_format", type=str, default="float32",
        choices=list(VALID_RAW_SUM_FORMATS),
        choice_labels={
            "float32": "32-bit Float WAV (Recommended)",
            "float64": "64-bit Float WAV",
            "pcm24": "24-bit PCM WAV",
        },
        label="Reference sum format",
        description="Output bit depth and sample encoding for automatic companion unaltered sum exports.",
        group="Reference Sum Export",
        help=ParamHelp(
            summary="Output WAV sample encoding for automatic Phase 3 companion unaltered sum files.",
            what_it_controls=(
                "Selects the file encoding written after internal 64-bit float summation. "
                "Container switches automatically from WAV to RF64 above 3.9 GB."
            ),
            option_effects={
                "float32": "32-bit IEEE float WAV (recommended). Preserves full headroom above 0 dBFS without clipping (< -140 dB null residual relative to peak).",
                "float64": "64-bit IEEE float WAV for maximum double-precision null-test archival (< -300 dB relative to peak; 2x file size).",
                "pcm24": "24-bit fixed-point PCM WAV. Clips sums exceeding 0 dBFS to [-1.0, 1.0]; choose 32-bit Float for lossless null testing.",
            },
            when_to_adjust=(
                "Keep 32-bit Float WAV for virtually every studio workflow and DAW null test.",
                "Choose 64-bit Float WAV only for ultra-strict double-precision verification.",
            ),
            interactions=(
                "Only active when 'Export unaltered reference sum on Phase 3 Create' is enabled.",
            ),
            impact_scope="phase3",
        ),
    ),
    ParamSpec(
        key="reference_sum_pan_law", type=str, default="match_daw",
        choices=list(VALID_RAW_SUM_PAN_LAW_MODES),
        choice_labels={
            "match_daw": "Match active DAW / template (Recommended)",
            "0.0": "0.0 dB (Pure unweighted)",
            "-2.5": "\u22122.5 dB",
            "-3.0": "\u22123.0 dB",
            "-4.5": "\u22124.5 dB",
            "-6.0": "\u22126.0 dB",
        },
        label="Mono pan law",
        description="Center gain applied to mono tracks in automatic companion unaltered sum exports.",
        group="Reference Sum Export",
        help=ParamHelp(
            summary="Mono center pan law applied when exporting automatic Phase 3 companion reference sums.",
            what_it_controls=(
                "Sets how mono tracks are summed into stereo L/R so your unaltered sum matches the "
                "target DAW's pan-law center gain during polarity-inverted null tests. Stereo tracks "
                "always sum at exact 0.0 dB unity."
            ),
            option_effects={
                "match_daw": "Auto-resolves the active DAW or template pan law (including compensated laws like Logic Pro -3.0 dB compensated -> 0.0 dB center unity).",
                "0.0": "Pure unweighted unity sum (0.0 dB center gain on mono tracks).",
                "-2.5": "-2.5 dB center attenuation on mono tracks (classic Pro Tools / analog console option).",
                "-3.0": "-3.0 dB equal-power center attenuation on mono tracks.",
                "-4.5": "-4.5 dB center attenuation on mono tracks (SSL-style compromise).",
                "-6.0": "-6.0 dB linear center attenuation on mono tracks.",
            },
            when_to_adjust=(
                "Keep 'Match active DAW / template' so every DAW project's companion WAV nulls cleanly out of the box.",
                "Pick a fixed pan law only if you want identical pan-law weighting across different DAWs.",
            ),
            interactions=(
                "Only active when 'Export unaltered reference sum on Phase 3 Create' is enabled.",
                "Has no effect on sessions containing only stereo tracks.",
            ),
            impact_scope="phase3",
        ),
    ),
]


class GeneralPage(QWidget):
    """App-level preference form.

    Implements the standard page interface:
        load(config)   — populate from config["app"]
        commit(config) — write back to config["app"]
        validate()     — returns error string or None
    """

    preferencesChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._widgets: list[tuple[str, QWidget]] = []
        self._init_ui()

    # ── Page interface ────────────────────────────────────────────────

    def load(self, config: dict) -> None:
        values = config.get("app", {})
        for key, widget in self._widgets:
            if key in values:
                _set_widget_value(widget, values[key])
        self._sync_reference_sum_enabled()

    def commit(self, config: dict) -> None:
        app = config.setdefault("app", {})
        app.update(self.current_values())

    def current_values(self) -> dict:
        """Return the current app preference values managed by this page."""
        return {key: _read_widget(widget) for key, widget in self._widgets}

    def validate(self) -> str | None:
        """Return an error message if any output folder name is invalid."""
        for key, widget in self._widgets:
            if key in ("phase1_output_folder", "phase2_output_folder"):
                raw = _read_widget(widget)
                if sanitize_output_folder(str(raw)) is None:
                    label = ("Phase 1 track layout" if "phase1" in key
                             else "Phase 2 prepared")
                    return (
                        f"The {label} folder name is invalid.\n\n"
                        "It must be a simple folder name without path "
                        "separators, special characters, or reserved names."
                    )
        return None

    # ── UI setup ─────────────────────────────────────────────────────

    def _init_ui(self) -> None:
        self._param_page, self._widgets = _build_param_page(_APP_PARAMS, {})
        param_layout = self._param_page.layout()
        if param_layout is not None:
            param_layout.setContentsMargins(0, 0, 0, 0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._param_page)
        for _key, widget in self._widgets:
            self._connect_change_signal(widget)
        by_key = dict(self._widgets)
        toggle = by_key.get("export_reference_sum_on_create")
        if isinstance(toggle, QCheckBox):
            toggle.toggled.connect(lambda _checked: self._sync_reference_sum_enabled())
        self._sync_reference_sum_enabled()

    def _sync_reference_sum_enabled(self) -> None:
        by_key = dict(self._widgets)
        toggle = by_key.get("export_reference_sum_on_create")
        enabled = isinstance(toggle, QCheckBox) and toggle.isChecked()
        for dep_key in ("reference_sum_format", "reference_sum_pan_law"):
            dep_widget = by_key.get(dep_key)
            if dep_widget is not None:
                _set_param_row_enabled(dep_widget, enabled)

    @property
    def param_page(self) -> QWidget:
        return self._param_page

    @property
    def param_widgets(self) -> list[tuple[str, QWidget]]:
        return list(self._widgets)

    def _connect_change_signal(self, widget: QWidget) -> None:
        if hasattr(widget, "path_changed"):
            widget.path_changed.connect(lambda *_: self.preferencesChanged.emit())
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(
                lambda *_: self.preferencesChanged.emit())
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(lambda *_: self.preferencesChanged.emit())
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(lambda *_: self.preferencesChanged.emit())
        elif isinstance(widget, QLineEdit):
            widget.textChanged.connect(lambda *_: self.preferencesChanged.emit())
