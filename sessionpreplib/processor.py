from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from .models import ParamSpec
from .models import ProcessorResult, TrackContext


# Processor phase constants
PHASE_PRE_LAYOUT = "pre_layout"
PHASE_POST_LAYOUT = "post_layout"

# Priority band constants
PRIORITY_RESTORE = -100
PRIORITY_CLEANUP = 0
PRIORITY_NORMALIZE = 100
PRIORITY_POST = 200
PRIORITY_FINALIZE = 900


class AudioProcessor(ABC):
    """
    Transforms audio data. Runs after detectors.
    process() computes what to do (pure analysis, no side effects).
    apply() performs the transformation on audio data.
    """
    id: str = ""
    name: str = ""
    shorthand: str = ""  # short abbreviation for compact UI labels, e.g. "BN"
    priority: int = PRIORITY_NORMALIZE
    phase: str = PHASE_POST_LAYOUT

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        """Base returns the enabled toggle. Subclasses call super() + [...]."""
        return [
            ParamSpec(
                key=f"{cls.id}_enabled",
                type=bool,
                default=True,
                label="Enabled",
                description=(
                    "Whether this audio processor is active during analysis "
                    "and preparation. Disable to skip it entirely."
                ),
            ),
            ParamSpec(
                key=f"{cls.id}_default",
                type=bool,
                default=True,
                label="Selected by default",
                description=(
                    "When enabled, this processor is pre-selected for all "
                    "tracks when a folder is opened. Uncheck to start with "
                    "it deselected — users can still enable it per-track in "
                    "the Processing column."
                ),
                presentation_only=True,
            ),
        ]

    def configure(self, config: dict[str, Any]) -> None:
        """Read config values. Subclasses should call super().configure(config)."""
        self._enabled: bool = config.get(f"{self.id}_enabled", True)
        self._default: bool = config.get(f"{self.id}_default", True)

    @property
    def enabled(self) -> bool:
        """Whether this processor is active."""
        return self._enabled

    @property
    def default(self) -> bool:
        """Whether this processor is pre-selected for tracks by default."""
        return self._default

    @abstractmethod
    def process(self, track: TrackContext) -> ProcessorResult:
        """
        Decide what to do. Reads detector_results.
        Does NOT mutate audio_data. Returns a ProcessorResult.
        Used in both dry-run and execute mode.
        """

    def render_html(self, result: ProcessorResult, track: TrackContext | None = None,
                    *, verbose: bool = False, compact: bool = False,
                    narrow: bool = False) -> str:
        """Return an HTML fragment for this processor's result.

        Override in subclasses for richer output (e.g. comparison tables).
        The default renders classification, method, and gain.

        Parameters
        ----------
        result : ProcessorResult
        track : TrackContext | None
            The full track context (with detector and processor results)
            so that the processor can decide its own rendering relevance.
        verbose : bool
            When True, include additional analytical detail.
        compact : bool
            When True, render a narrow-width variant (no wide fixed columns).
        narrow : bool
            When True, render the narrowest variant (a single stacked column,
            about 200 px). Overrides without this keyword get the compact one.
        """
        cls_text = result.classification or "Unknown"
        return (
            f'<div>'
            f'Classification: <b>{cls_text}</b>'
            f' &nbsp;&middot;&nbsp; {result.method}'
            f' &nbsp;&middot;&nbsp; {result.gain_db:+.1f} dB'
            f'</div>'
        )

    @abstractmethod
    def apply(self, track: TrackContext, result: ProcessorResult) -> np.ndarray:
        """
        Apply the transformation to track.audio_data.
        Returns the modified audio array.
        Only called in execute mode.
        """
