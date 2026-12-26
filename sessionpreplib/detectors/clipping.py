from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..models import ParamSpec
from ..detector import TrackDetector
from ..models import DetectorResult, IssueLocation, Severity, TrackContext

if TYPE_CHECKING:
    from ..audio import ClippingAnalysis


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
                description="Minimum consecutive flat-topped full-scale samples to count as a clipping run.",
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
            "Detects flat-topped digital clipping runs at or above full scale (separating "
            "positive and negative rails and handling 8-bit through 32-bit PCM as well as "
            "pre-clipped floating-point files). Smooth, unclipped 32-bit/64-bit float peaks "
            "above 0 dBFS are reported separately as informational headroom notes rather than "
            "digital clipping."
            "<br/><br/>"
            "<b>Results</b><br/>"
            "<b>OK</b> – No flat-topped clipping or float overs detected.<br/>"
            "<b>INFO</b> – Smooth, unclipped floating-point peaks above 0 dBFS (losslessly "
            "recovered by negative Clip Gain / Peak-Capped RMS).<br/>"
            "<b>PROBLEM</b> – True flat-topped digital clipping runs (or corrupted/invalid audio samples) found."
            "<br/><br/>"
            "<b>Interpretation</b><br/>"
            "Flat-topped digital clipping permanently truncates the waveform and causes audible "
            "distortion; request a clean reprint or check limiter/converter headroom. Unclipped "
            "floating-point peaks above 0 dBFS preserve the intact waveform and require no reprint "
            "when attenuated via Clip Gain."
        )

    def configure(self, config):
        super().configure(config)
        self.consecutive = config.get("clip_consecutive", 3)
        self.max_ranges = config.get("clip_report_max_ranges", 10)

    def _build_clip_result(self, res: ClippingAnalysis) -> DetectorResult:
        detail = [f"samples {s}-{e} ch={ch}" for s, e, ch in res.clip_ranges]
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
            for s, e, ch in res.clip_ranges
        ]
        payload: dict[str, object] = {
            "is_clipped": True,
            "runs": res.clip_runs,
            "ranges": res.clip_ranges,
            "affected_channels": res.clip_channels,
            "float_over_0dbfs": res.float_over_runs > 0,
            "float_over_runs": res.float_over_runs,
        }
        if res.float_over_peak_linear > 0.0:
            payload["float_over_peak_db"] = round(20.0 * math.log10(res.float_over_peak_linear), 2)
        noun = "clipped range" if res.clip_runs == 1 else "clipped ranges"
        return DetectorResult(
            detector_id=self.id,
            severity=Severity.PROBLEM,
            summary=f"clipping detected ({res.clip_runs} {noun})",
            data=payload,
            detail_lines=detail,
            hint="request reprint / check limiting",
            issues=issues,
        )

    def _build_float_over_result(self, res: ClippingAnalysis) -> DetectorResult:
        peak_db = 20.0 * math.log10(max(1.0, res.float_over_peak_linear))
        detail = [
            f"samples {s}-{e} ch={ch} peak={20.0 * math.log10(max(1.0, pk)):+.2f} dBFS"
            for s, e, ch, pk in res.float_over_ranges
        ]
        issues = [
            IssueLocation(
                sample_start=s,
                sample_end=e,
                channel=ch,
                severity=Severity.INFO,
                label="float > 0 dBFS",
                description=(
                    f"unclipped float peak {20.0 * math.log10(max(1.0, pk)):+.1f} dBFS "
                    f"at samples {s}\u2013{e}"
                    + (f" (ch {ch})" if ch is not None else "")
                ),
            )
            for s, e, ch, pk in res.float_over_ranges
        ]
        noun = "range" if res.float_over_runs == 1 else "ranges"
        return DetectorResult(
            detector_id=self.id,
            severity=Severity.INFO,
            summary=f"float peaks above 0 dBFS ({peak_db:+.1f} dBFS, {res.float_over_runs} {noun}; unclipped)",
            data={
                "is_clipped": False,
                "runs": 0,
                "ranges": [],
                "float_over_0dbfs": True,
                "float_over_runs": res.float_over_runs,
                "float_over_ranges": [(s, e, ch) for s, e, ch, _ in res.float_over_ranges],
                "float_over_peak_db": round(peak_db, 2),
                "affected_channels": res.float_over_channels,
            },
            detail_lines=detail,
            hint="Unclipped float headroom \u2014 recovered losslessly by negative Clip Gain / Peak-Capped RMS",
            issues=issues,
        )

    def analyze(self, track: TrackContext) -> DetectorResult:
        from ..audio import analyze_clipping_and_overs, is_silent

        data = track.audio_data
        if is_silent(track) or data is None:
            return DetectorResult(
                detector_id=self.id,
                severity=Severity.CLEAN,
                summary="silent track",
                applicable=False,
                data={"is_clipped": False, "runs": 0, "ranges": [], "float_over_0dbfs": False, "float_over_runs": 0},
            )

        res = analyze_clipping_and_overs(
            data, self.consecutive, self.max_ranges, subtype=track.subtype
        )
        if res.clip_runs > 0:
            return self._build_clip_result(res)
        if res.float_over_runs > 0:
            return self._build_float_over_result(res)
        return DetectorResult(
            detector_id=self.id,
            severity=Severity.CLEAN,
            summary="no clipping",
            data={"is_clipped": False, "runs": 0, "ranges": [], "float_over_0dbfs": False, "float_over_runs": 0},
        )

    def clean_message(self) -> str | None:
        return "No digital clipping detected"
