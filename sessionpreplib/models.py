from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from numbers import Real
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class RepairRecipe:
    """The resolved corrections for one routed source, in signal order."""

    dc_remove: bool = False
    low_cut_hz: float | None = None
    ultrasonic: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.dc_remove, bool) or not isinstance(self.ultrasonic, bool):
            raise ValueError("DC and ultrasonic selections must be true or false")
        if self.low_cut_hz is not None:
            if not isinstance(self.low_cut_hz, Real) or not 5 <= self.low_cut_hz <= 40:
                raise ValueError("Low cut must be between 5 and 40 Hz")

    @property
    def active(self) -> bool:
        return self.dc_remove or self.low_cut_hz is not None or self.ultrasonic

    def applied_ids(self) -> list[str]:
        return [name for name, selected in (
            ("dc_remove", self.dc_remove), ("low_cut", self.low_cut_hz is not None),
            ("ultrasonic", self.ultrasonic)) if selected]


GAIN_STAGING_PRESERVE_MIX = "preserve_mix"
GAIN_STAGING_UNITY = "unity"
GAIN_STAGING_OFF = "off"
VALID_GAIN_STAGING_MODES: frozenset[str] = frozenset({
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    GAIN_STAGING_OFF,
})

TRIAGE_OPEN = "open"
TRIAGE_ACCEPTED = "accepted"
TRIAGE_DAW_WORK = "daw_work"
TRIAGE_FALSE_DETECTION = "false_detection"
TRIAGE_STATUS_ORDER: tuple[str, ...] = (
    TRIAGE_OPEN,
    TRIAGE_ACCEPTED,
    TRIAGE_DAW_WORK,
    TRIAGE_FALSE_DETECTION,
)
VALID_TRIAGE_STATUSES: frozenset[str] = frozenset(TRIAGE_STATUS_ORDER)

TriageKey = tuple[str | None, str]


@dataclass(frozen=True, slots=True)
class DetectionTriageEntry:
    """Persisted user triage decision and optional note for one finding."""

    status: str = TRIAGE_OPEN
    comment: str = ""
    override_auto: bool = False

    def __post_init__(self) -> None:
        if self.status not in VALID_TRIAGE_STATUSES:
            raise ValueError(f"Invalid triage status: {self.status!r}")

    def is_default(self) -> bool:
        """Return True when the entry carries no user decision or comment."""
        return self.status == TRIAGE_OPEN and not self.comment and not self.override_auto


class ConfigError(Exception):
    """Raised when configuration validation fails."""


VALID_PARAM_IMPACT_SCOPES: frozenset[str] = frozenset({
    "phase1",
    "phase2",
    "phase3",
    "new_session",
    "display",
    "restart",
})

PARAM_IMPACT_LABELS: dict[str, str] = {
    "phase1": "Re-runs Phase 1",
    "phase2": "Re-runs Phase 2",
    "phase3": "Applies in Phase 3",
    "new_session": "New sessions",
    "display": "Display only",
    "restart": "Requires restart",
}


@dataclass(frozen=True)
class ParamHelp:
    """Structured user-facing behavioral documentation for a :class:`ParamSpec`.

    Pure data (GUI-agnostic) consumed by Preferences and Session Config help
    docks, popovers, tooltips, and documentation generators.
    """

    summary: str
    what_it_controls: str
    option_effects: dict[Any, str] | None = None
    effect_low: str | None = None
    effect_high: str | None = None
    when_to_adjust: tuple[str, ...] = ()
    interactions: tuple[str, ...] = ()
    impact_scope: str = ""


@dataclass(frozen=True)
class ParamSpec:
    """Declarative specification for a single configuration parameter.

    Used by detectors, processors, and the shared analysis / session
    sections to describe their parameters — including type, default,
    valid range, allowed values, and human-readable labels.
    """
    key: str
    type: builtins.type | tuple[builtins.type, ...]  # expected Python type(s)
    default: Any
    label: str                       # short UI label
    description: str = ""            # longer tooltip / help text
    min: float | int | None = None   # inclusive lower bound (unless min_exclusive)
    max: float | int | None = None   # inclusive upper bound (unless max_exclusive)
    min_exclusive: bool = False
    max_exclusive: bool = False
    choices: list[Any] | None = None      # allowed string values
    choice_labels: dict[Any, str] | None = None  # optional GUI display labels per choice (never read by library)
    item_type: builtins.type | None = None    # element type for list fields
    nullable: bool = False           # True if None is valid
    presentation_only: bool = False  # True → changing this key never requires re-analysis
    widget_hint: str | None = None   # rendering hint for the GUI widget factory (never read by the library)
    group: str | None = None         # optional semantic section card title in GUI
    help: ParamHelp | None = None    # optional structured behavioral documentation
    gui_hidden: bool = False         # True → omitted from GUI forms while preserved in config/presets


class Severity(Enum):
    CLEAN = "clean"
    INFO = "info"
    ATTENTION = "attention"
    PROBLEM = "problem"


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class LifecyclePhase(Enum):
    """Defines when a detector or processor runs in the pipeline."""
    PHASE1 = "topology"  # Structural and format checks
    PHASE2 = "analysis"  # Acoustic and content-based DSP


@dataclass
class IssueLocation:
    """A detected issue at a specific position or region in the waveform.

    Attributes:
        sample_start: Start sample position (inclusive).
        sample_end:   End sample position (inclusive). None for point issues.
        channel:      Channel index (0 = first/left, 1 = second/right, …).
                      None means the issue affects all channels together.
        severity:     Severity of this specific issue.
        label:        Machine-readable tag, e.g. "clipping", "tail_exceedance".
        description:  Human-readable text shown in tooltips / overlays.
    """
    sample_start: int
    sample_end: int | None
    channel: int | None
    severity: Severity
    label: str
    description: str
    freq_min_hz: float | None = None
    freq_max_hz: float | None = None
    badge_text: str | None = None
    intensity: float | None = None
    tooltip_title: str | None = None
    tooltip_detail: str | None = None


@dataclass
class DetectorResult:
    detector_id: str
    severity: Severity
    summary: str
    data: dict[str, Any]
    detail_lines: list[str] = field(default_factory=list)
    hint: str | None = None
    error: str | None = None
    issues: list[IssueLocation] = field(default_factory=list)
    applicable: bool = True


@dataclass(frozen=True)
class CorrectedAnalysis:
    """Detector evidence measured on one complete repair at unity gain."""

    key: str
    results: dict[str, DetectorResult]
    support_results: dict[str, DetectorResult] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True)
class RmsMeasurementKey:
    """Analysis settings under which a Peak-Capped RMS measurement was taken."""

    window_ms: int
    stereo_mode: str
    gate_relative_db: float
    anchor_spec: str


class NormalizationData(TypedDict, total=False):
    """Typed payload carried in PeakCappedRmsProcessor ``ProcessorResult.data``."""

    gain_db_individual: float
    mode: str
    governing: str
    is_manual_override: bool
    forced_by_pattern: bool
    rms_anchor_active: bool
    boost_clamped: bool
    noise_floor_held: bool
    target_peak: float
    target_rms: float
    max_gain_db: float
    detected_peak_db: float
    detected_rms_db: float
    rms_max_db: float
    rms_anchor_label: str
    effective_window_ms: float
    governing_peak_sample: int | None
    governing_peak_time_s: float | None
    next_peak_db: float | None
    next_peak_sample: int | None
    next_peak_time_s: float | None
    next_peak_exclusion_ms: float
    gain_for_peak: float
    gain_for_rms: float
    effective_crest_db: float
    stereo_mode: str
    rms_weighting: str
    source_true_peak_db: float | None
    post_peak_db: float
    post_rms_db: float
    post_true_peak_db: float | None
    true_peak_unverified: bool
    peak_warning_level: str
    fader_offset: float
    fader_rebalance_shift: float
    rebalance_mode: str
    rebalance_outlier: bool
    rebalance_auto_outlier: bool
    outlier_relaxed_db: float
    gain_db_before_outlier_relax: float
    balance_ignored: bool
    gain_staging_off: bool
    group_limited: bool
    group_governing_track: str | None
    group_governing_constraint: str | None


class ProToolsDawState(TypedDict, total=False):
    """Persisted per-instance state for Pro Tools templates in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


class DawprojectDawState(TypedDict, total=False):
    """Persisted per-instance state for DAWproject templates in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


class ReaperDawState(TypedDict, total=False):
    """Persisted per-instance state for REAPER templates / Blank Project in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


class LogicDawState(TypedDict, total=False):
    """Persisted per-instance state for Logic Pro templates / Blank Project in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


class StudioProDawState(TypedDict, total=False):
    """Persisted per-instance state for Fender Studio Pro templates / Blank Project in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


class CubaseDawState(TypedDict, total=False):
    """Persisted per-instance state for Cubase / Nuendo templates / Blank Project in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


class ArdourDawState(TypedDict, total=False):
    """Persisted per-instance state for Ardour templates / Blank Project in ``SessionContext.daw_state``."""

    folders: list[dict[str, Any]]
    assignments: dict[str, str]
    track_order: dict[str, list[str]]
    bus_fader_overrides: dict[str, float]
    bus_outlier_overrides: dict[str, bool]
    strip_overrides: dict[str, dict[str, Any]]
    signal_flow: dict[str, Any] | None
    template_path: str
    output_path: str


@dataclass
class ProcessorResult:
    processor_id: str
    gain_db: float
    classification: str
    method: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    measurement_key: RmsMeasurementKey | None = None


@dataclass
class DawCommand:
    """A single operation to perform against a DAW.

    Plain data object — the DawProcessor that created it is responsible
    for execution.  undo_params captures the state needed to reverse
    the operation (e.g. the previous fader value).
    """
    command_type: str
    target: str
    params: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    undo_params: dict[str, Any] | None = None


@dataclass
class DawCommandResult:
    """Outcome of executing a single DawCommand."""
    command: DawCommand
    success: bool
    error: str | None = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class TrackContext:
    filename: str
    filepath: str
    audio_data: np.ndarray | None
    samplerate: int
    channels: int
    total_samples: int
    bitdepth: str
    subtype: str
    duration_sec: float
    status: str = "OK"
    detector_results: dict[str, DetectorResult] = field(default_factory=dict)
    processor_results: dict[str, ProcessorResult] = field(default_factory=dict)
    group: str | None = None
    classification_override: str | None = None
    rms_anchor_override: str | None = None
    chunk_ids: list[str] = field(default_factory=list)
    processed_filepath: str | None = None
    applied_processors: list[str] = field(default_factory=list)
    processor_skip: set[str] = field(default_factory=set)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)
    repair_overrides: dict[str, bool | float] = field(default_factory=dict)
    repair_recipe: RepairRecipe = field(default_factory=RepairRecipe)
    repair_measurements: dict[str, Any] = field(default_factory=dict)
    manual_gain_db: float | None = None
    rebalance_outlier_override: bool | None = None
    prepared_fader_db: float | None = None
    prepared_file_signature: tuple[int, int] | None = None
    prepared_file_revision: str | None = None
    source_file_signature: tuple[int, int] | None = None
    detector_analysis_key: str | None = None
    corrected_analysis: CorrectedAnalysis | None = None
    source_file_revision: str | None = None
    detector_sample_digest: str | None = None
    source_sample_digest: str | None = None
    layout_analysis_key: str | None = None


@dataclass
class TransferEntry:
    """A logical DAW track. Multiple entries can reference the same output file.

    Used by the transfer manifest to allow N:1 mapping from DAW tracks to
    physical output files (e.g. guitar doubling with the same clip on
    multiple tracks).
    """
    entry_id: str              # unique identifier (e.g. UUID or sequential)
    output_filename: str       # references a TopologyEntry.output_filename
    daw_track_name: str        # name shown in DAW (defaults to output filename stem)
    group: str | None = None   # group for DAW folder assignment (inherits from source)


@dataclass
class FormatConsensus:
    """Session-wide dominant format and length consensus."""
    most_common_sr: int | None = None
    most_common_bd: str | None = None
    most_common_len: int | None = None
    most_common_len_fmt: str | None = None


@dataclass
class GainStagingSummary:
    """Session-wide fader rebalance and anchor offsets for one audio processor.

    Sign convention: ``fader_rebalance_shift`` is stored as the **signed** Phase 2
    provisional Cut 0 shift added to each track's raw inverse fader
    (``fader_offset = -gain_db + fader_rebalance_shift``; negative pulls hot banks
    down, positive lifts quiet banks toward 0 dB unity). ``anchor_offset`` remains
    the raw inverse fader of the named anchor track (subtracted so the anchor sits
    at 0.0 dB).
    """
    fader_rebalance_shift: float = 0.0
    anchor_offset: float = 0.0
    balance_preserved: bool = True
    gain_staging_enabled: bool = True
    headroom_mode: str = "auto_balanced"
    rebalance_mode: str = "p100"
    outlier_relax_enabled: bool = False
    strict_bus_relaxation: bool = False
    solver_mode: str = "v13"
    outlier_headroom_db: float = 2.0
    rebalance_unit_count: int = 0
    rebalance_driver_tracks: tuple[str, ...] = ()
    rebalance_outlier_tracks: tuple[str, ...] = ()
    relaxed_outlier_tracks: tuple[str, ...] = ()
    anchor_track: str | None = None
    fader_ceiling_db: float = 12.0
    headroom_db: float = 8.0
    target_max_fader_db: float = 0.0
    outlier_fader_cap_db: float = 0.0
    median_fader_db: float | None = None
    mean_abs_fader_db: float | None = None
    comfort_band_pct: float | None = None
    comfort_band_low_db: float = -6.0
    comfort_band_high_db: float = 2.4
    taper_health_unit_count: int = 0
    reduced_allowance_disclosed: bool = False
    post_headroom_enabled: bool = True
    post_max_peak_db: float = -1.0
    post_headroom_active: bool = False
    post_headroom_extra_shift_db: float = 0.0
    post_headroom_driver: str | None = None
    post_headroom_driver_peak_db: float | None = None
    post_headroom_clamped: bool = False


@dataclass
class ExecutionReceipts:
    """Runtime receipts and error records from Prepare / Execute passes."""
    executed_files: dict[str, dict[str, Any]] = field(default_factory=dict)
    execute_errors: list[tuple[str, str]] = field(default_factory=list)
    prepared_files: list[str] = field(default_factory=list)


@dataclass
class SessionContext:
    tracks: list[TrackContext]
    config: dict[str, Any]
    groups: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    detectors: list[Any] = field(default_factory=list)
    processors: list[Any] = field(default_factory=list)
    daw_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    daw_command_log: list[DawCommandResult] = field(default_factory=list)
    prepare_state: str = "none"
    # Channel topology: None means "not yet configured" (use build_default_topology)
    topology: Any = None  # TopologyMapping | None — acyclic bottom-layer model
    output_tracks: list[TrackContext] = field(default_factory=list)
    transfer_manifest: list[TransferEntry] = field(default_factory=list)
    base_transfer_manifest: list[TransferEntry] = field(default_factory=list)
    project_name: str = ""
    session_detector_results: dict[str, list[DetectorResult]] = field(default_factory=dict)
    format_consensus: FormatConsensus = field(default_factory=FormatConsensus)
    gain_staging: dict[str, GainStagingSummary] = field(default_factory=dict)
    execution_receipts: ExecutionReceipts = field(default_factory=ExecutionReceipts)
    preserve_incoming_balance: bool = True
    gain_staging_mode: str = GAIN_STAGING_PRESERVE_MIX
    detection_triage: dict[TriageKey, DetectionTriageEntry] = field(default_factory=dict)
    strict_phase_groups: list[dict[str, Any]] = field(default_factory=list)
    dry_null_config: dict[str, Any] = field(default_factory=dict)
    stem_print_taps: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.gain_staging_mode not in VALID_GAIN_STAGING_MODES:
            raise ValueError(f"Invalid gain_staging_mode: {self.gain_staging_mode!r}")
        if self.gain_staging_mode == GAIN_STAGING_PRESERVE_MIX and not self.preserve_incoming_balance:
            self.gain_staging_mode = GAIN_STAGING_UNITY
        else:
            self.preserve_incoming_balance = self.gain_staging_mode == GAIN_STAGING_PRESERVE_MIX

    @property
    def gain_staging_enabled(self) -> bool:
        """Return False when session-wide Peak-Capped RMS gain staging is set to Off."""
        return self.effective_gain_staging_mode() != GAIN_STAGING_OFF

    def effective_gain_staging_mode(self) -> str:
        """Return the effective 3-way gain staging mode, honoring legacy bool mutations."""
        if self.gain_staging_mode == GAIN_STAGING_OFF:
            return GAIN_STAGING_OFF
        if not self.preserve_incoming_balance:
            return GAIN_STAGING_UNITY
        return self.gain_staging_mode

    def set_gain_staging_mode(self, mode: str) -> None:
        """Set the 3-way gain staging mode and keep ``preserve_incoming_balance`` synchronized."""
        if mode not in VALID_GAIN_STAGING_MODES:
            raise ValueError(f"Invalid gain_staging_mode: {mode!r}")
        self.gain_staging_mode = mode
        self.preserve_incoming_balance = mode == GAIN_STAGING_PRESERVE_MIX


@dataclass
class SessionResult:
    session: SessionContext
    daw_commands: list[DawCommand] = field(default_factory=list)
    diagnostic_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionJob:
    job_id: str
    source_dir: str
    config: dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    priority: int = 0
    result: SessionResult | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
