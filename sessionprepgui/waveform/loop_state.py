"""Time-based DAW Cycle/Locator loop region state and playback start-position rules."""

from __future__ import annotations

from dataclasses import dataclass
import math

from sessionpreplib.audio_utils import MIN_LOOP_SECONDS, min_loop_samples, monitor_fade_length


def format_loop_time(seconds: float, *, decimals: int = 1) -> str:
    """Format a non-negative timestamp with fixed decimal precision using dot separators."""
    if not math.isfinite(seconds) or seconds < 0.0:
        seconds = 0.0
    scale = 10 ** max(0, decimals)
    rounded = round(seconds * scale) / scale
    total_int = int(rounded)
    frac = rounded - total_int
    mins, secs = divmod(total_int, 60)
    hours, mins = divmod(mins, 60)
    sec_val = secs + frac
    width = 3 + decimals if decimals > 0 else 2
    sec_str = f"{sec_val:0{width}.{decimals}f}"
    if hours > 0:
        return f"{hours}:{mins:02d}:{sec_str}"
    return f"{mins:02d}:{sec_str}"


def format_loop_duration(seconds: float) -> str:
    """Format a loop duration compactly (e.g. ``12.4s`` or ``0.25s``)."""
    dur = max(0.0, float(seconds)) if math.isfinite(seconds) else 0.0
    return f"{dur:.2f}s" if dur < 1.0 else f"{dur:.1f}s"


def _effective_min_samples(samplerate: int) -> int:
    return max(min_loop_samples(samplerate), 2 * monitor_fade_length(samplerate))


@dataclass(frozen=True, slots=True)
class WaveformLoopState:
    """Immutable DAW Cycle/Locator loop state stored in seconds for cross-track persistence."""

    bounds_sec: tuple[float, float] | None = None
    enabled: bool = False

    def __post_init__(self) -> None:
        if self.bounds_sec is not None:
            s, e = float(self.bounds_sec[0]), float(self.bounds_sec[1])
            if not (math.isfinite(s) and math.isfinite(e)):
                object.__setattr__(self, "bounds_sec", None)
                object.__setattr__(self, "enabled", False)
                return
            if s > e:
                s, e = e, s
            s = max(0.0, s)
            e = max(s, e)
            if e - s < MIN_LOOP_SECONDS - 1e-6:
                object.__setattr__(self, "bounds_sec", None)
                object.__setattr__(self, "enabled", False)
                return
            object.__setattr__(self, "bounds_sec", (s, e))
        elif self.enabled:
            object.__setattr__(self, "enabled", False)

    @property
    def has_region(self) -> bool:
        return self.bounds_sec is not None

    @property
    def is_active(self) -> bool:
        return bool(self.enabled and self.bounds_sec is not None)

    @classmethod
    def from_samples(
        cls, start_sample: int, end_sample: int, samplerate: int, *, enabled: bool = True
    ) -> WaveformLoopState:
        """Create a loop state from sample indices, returning neutral if shorter than 50 ms."""
        if samplerate <= 0:
            return NEUTRAL_LOOP_STATE
        s, e = int(start_sample), int(end_sample)
        if s > e:
            s, e = e, s
        s = max(0, s)
        if e - s < _effective_min_samples(samplerate):
            return NEUTRAL_LOOP_STATE
        return cls((s / samplerate, e / samplerate), enabled=enabled)

    def to_sample_range(self, total_samples: int, samplerate: int) -> tuple[int, int] | None:
        """Project stored seconds onto ``[0, total_samples]`` for the active track."""
        if self.bounds_sec is None or total_samples <= 0 or samplerate <= 0:
            return None
        min_smp = _effective_min_samples(samplerate)
        if total_samples < min_smp:
            return None
        s_sec, e_sec = self.bounds_sec
        start = max(0, min(int(round(s_sec * samplerate)), total_samples))
        if total_samples - start < min_smp:
            return None
        end = max(0, min(int(round(e_sec * samplerate)), total_samples))
        if end - start == min_smp - 1 and start + min_smp <= total_samples:
            end = start + min_smp
        if end - start < min_smp:
            return None
        return (start, end)

    def effective_loop_samples(self, total_samples: int, samplerate: int) -> tuple[int, int] | None:
        """Return active sample loop bounds ``(start, end)`` when Loop is ON, else ``None``."""
        if not self.enabled:
            return None
        return self.to_sample_range(total_samples, samplerate)

    def reproject_for_track(self, total_samples: int, samplerate: int) -> WaveformLoopState:
        """Preserve stored bounds across track switches; auto-clear if track is too short."""
        if self.bounds_sec is None or total_samples <= 0 or samplerate <= 0:
            return self
        if self.to_sample_range(total_samples, samplerate) is None:
            return NEUTRAL_LOOP_STATE
        return self

    def resolve_play_start(self, cursor: int, total_samples: int, samplerate: int) -> int:
        """Resolve playback start sample honoring pre-roll (< loop_start) and jump-to-start (>= loop_end)."""
        if total_samples <= 0:
            return 0
        clamped = max(0, min(int(cursor), total_samples - 1))
        bounds = self.effective_loop_samples(total_samples, samplerate)
        if bounds is None:
            return clamped
        loop_start, loop_end = bounds
        if clamped >= loop_end:
            return loop_start
        return clamped

    def with_enabled(self, enabled: bool) -> WaveformLoopState:
        """Return a copy with toggled enabled flag (preserving bounds)."""
        if self.bounds_sec is None:
            return NEUTRAL_LOOP_STATE
        return WaveformLoopState(self.bounds_sec, enabled=bool(enabled))

    def format_span(
        self, total_samples: int = 0, samplerate: int = 0, *, compact: bool = False
    ) -> str:
        """Format loop span for the transport chip (full or Tier 1 compact)."""
        if self.bounds_sec is None:
            return ""
        if total_samples > 0 and samplerate > 0:
            smp = self.to_sample_range(total_samples, samplerate)
            if smp is None:
                return ""
            s_sec, e_sec = smp[0] / samplerate, smp[1] / samplerate
        else:
            s_sec, e_sec = self.bounds_sec
        dur_txt = format_loop_duration(e_sec - s_sec)
        if compact:
            return dur_txt
        return f"{format_loop_time(s_sec, decimals=1)}\u2013{format_loop_time(e_sec, decimals=1)} ({dur_txt})"

    @staticmethod
    def format_drag_readout(start_sample: int, end_sample: int, samplerate: int) -> str:
        """Format transient live drag readout pill text (``MM:SS.dd – MM:SS.dd · X.XXs``)."""
        if samplerate <= 0:
            return ""
        s, e = (start_sample, end_sample) if start_sample <= end_sample else (end_sample, start_sample)
        s_sec = max(0.0, s / samplerate)
        e_sec = max(s_sec, e / samplerate)
        return (
            f"{format_loop_time(s_sec, decimals=2)} \u2013 "
            f"{format_loop_time(e_sec, decimals=2)} \u00b7 {e_sec - s_sec:.2f}s"
        )


NEUTRAL_LOOP_STATE = WaveformLoopState()
