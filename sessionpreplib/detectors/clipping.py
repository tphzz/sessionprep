from __future__ import annotations

from ..models import ParamSpec
from ..detector import TrackDetector
from ..models import DetectorResult, IssueLocation, Severity, TrackContext
from ..audio import clipping_evidence, is_silent


class ClippingDetector(TrackDetector):
    id = "clipping"
    name = "Digital Clipping"
    shorthand = "CL"
    depends_on = ["silence"]

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + [
            ParamSpec(
                key="clip_consecutive", type=int, default=3, min=1,
                label="Consecutive clipped samples",
                description="Minimum consecutive near-full-scale samples to count as a clipping run.",
            ),
            ParamSpec(
                key="clip_report_max_ranges", type=int, default=10, min=1,
                label="Max reported clipping ranges",
                description="Maximum number of clipping ranges to report per track.",
            ),
        ]

    @classmethod
    def html_help(cls) -> str:
        return (
            "<b>Description</b><br/>"
            "Detects runs of samples at or near full scale, including either rail "
            "of an 8-bit PCM file. A configurable minimum run length avoids false "
            "positives from isolated full-scale samples."
            "<br/><br/>"
            "<b>Results</b><br/>"
            "<b>OK</b> – No clipping detected.<br/>"
            "<b>PROBLEM</b> – Clipping runs found, with count and locations."
            "<br/><br/>"
            "<b>Interpretation</b><br/>"
            "Digital clipping truncates the waveform at the ceiling, causing "
            "audible distortion. Request a reprint at lower levels or review "
            "the limiter / master-bus settings."
        )

    def configure(self, config):
        super().configure(config)
        self.consecutive = config.get("clip_consecutive", 3)
        self.max_ranges = config.get("clip_report_max_ranges", 10)

    def analyze(self, track: TrackContext) -> DetectorResult:
        data = track.audio_data
        if is_silent(track) or data is None:
            return DetectorResult(
                detector_id=self.id,
                severity=Severity.CLEAN,
                summary="silent track",
                applicable=False,
                data={"is_clipped": False, "runs": 0, "ranges": []},
            )

        runs, ranges, channels = clipping_evidence(
            data, self.consecutive, self.max_ranges, subtype=track.subtype
        )

        if runs == 0:
            return DetectorResult(
                detector_id=self.id,
                severity=Severity.CLEAN,
                summary="no clipping",
                data={"is_clipped": False, "runs": 0, "ranges": []},
            )

        detail = [f"samples {s}-{e} ch={ch}" for s, e, ch in ranges]
        issues = [
            IssueLocation(
                sample_start=s,
                sample_end=e,
                channel=ch,
                severity=Severity.PROBLEM,
                label="clipping",
                description=f"clipping at samples {s}\u2013{e}"
                            + (f" (ch {ch})" if ch is not None else ""),
            )
            for s, e, ch in ranges
        ]
        return DetectorResult(
            detector_id=self.id,
            severity=Severity.PROBLEM,
            summary=f"clipping detected ({runs} clipped ranges)",
            data={"is_clipped": True, "runs": runs, "ranges": ranges, "affected_channels": channels},
            detail_lines=detail,
            hint="request reprint / check limiting",
            issues=issues,
        )

    def clean_message(self) -> str | None:
        return "No digital clipping detected"
