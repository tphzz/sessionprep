from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..models import ParamSpec
from ..detector import TrackDetector, detector_badge_cell_html
from ..models import DetectorResult, IssueLocation, Severity, TrackContext
from ..paths import DEFAULT_STEREO_WINDOW_MS

if TYPE_CHECKING:
    from .stereo_spectral import SpectralStereoRegion

_DEFAULT_LOW_END_HZ = 150.0


_STEREO_COMPAT_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        key="corr_warn", type=(int, float), default=-0.3,
        min=-1.0, max=1.0,
        label="Stereo correlation warning threshold",
        description=(
            "Correlation below this value triggers a stereo-compatibility "
            "warning. Values near +1 indicate highly correlated (mono-"
            "compatible) stereo; values near 0 indicate wide stereo; "
            "negative values indicate phase cancellation."
        ),
    ),
    ParamSpec(
        key="mono_loss_warn_db", type=(int, float), default=6.0,
        min=0.0, min_exclusive=True,
        label="Mono folddown loss warning (dB)",
        description=(
            "Mono fold-down loss above this level triggers a warning. "
            "This measures how much RMS level is lost when summing "
            "stereo to mono via (L+R)/2."
        ),
    ),
    ParamSpec(
        key="corr_windowed", type=bool, default=True,
        label="Windowed analysis",
        description=(
            "When enabled, stereo compatibility is analyzed per window and "
            "across 1/3-octave frequency bands to localize regions in both "
            "time and frequency. The whole-file summary is always computed."
        ),
    ),
    ParamSpec(
        key="corr_window_ms", type=int, default=DEFAULT_STEREO_WINDOW_MS,
        min=100, max=5000,
        label="Analysis window (ms)",
        description=(
            "Window length for windowed stereo analysis. 250 ms gives "
            "roughly 16th-note resolution at moderate tempos — short "
            "enough to catch reverb tails and widener artifacts, long "
            "enough for stable correlation values."
        ),
    ),
    ParamSpec(
        key="corr_max_regions", type=int, default=20,
        min=1, max=200,
        label="Max reported regions",
        description="Maximum number of low-correlation regions to report per file.",
    ),
    ParamSpec(
        key="corr_low_end_enabled", type=bool, default=True,
        label="Stricter low-end threshold",
        description=(
            "Apply stricter phase-correlation and mono fold-down loss "
            "thresholds to 1/3-octave bands below the low-end crossover."
        ),
    ),
    ParamSpec(
        key="corr_low_end_hz", type=(int, float), default=_DEFAULT_LOW_END_HZ,
        min=40.0, max=500.0,
        label="Low-end crossover frequency (Hz)",
        description=(
            "Upper frequency boundary for stricter low-end stereo "
            "compatibility checks (1/3-octave bands centered below this "
            "frequency use the low-end thresholds)."
        ),
    ),
    ParamSpec(
        key="corr_low_end_warn", type=(int, float), default=0.0,
        min=-1.0, max=1.0,
        label="Low-end correlation threshold",
        description=(
            "Minimum acceptable phase correlation below the low-end "
            "crossover frequency. 0.0 flags any negative low-end correlation."
        ),
    ),
    ParamSpec(
        key="corr_low_end_mono_loss_db", type=(int, float), default=4.0,
        min=0.0, min_exclusive=True, max=20.0,
        label="Low-end mono folddown loss (dB)",
        description=(
            "Maximum acceptable mono fold-down loss (dB) below the low-end "
            "crossover frequency. Values above 3.01 dB avoid false alarms "
            "on hard-panned signals."
        ),
    ),
)


def _subtract_intervals(
    start: int, end: int, covered: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Return uncovered sub-intervals of inclusive ``[start, end]``."""
    if not covered:
        return [(start, end)]
    spans: list[tuple[int, int]] = []
    cursor = start
    for c_start, c_end in sorted(covered):
        if c_end < cursor:
            continue
        if c_start > end:
            break
        if c_start > cursor:
            spans.append((cursor, c_start - 1))
        cursor = max(cursor, c_end + 1)
        if cursor > end:
            break
    if cursor <= end:
        spans.append((cursor, end))
    return spans


def _subspan_extrema(
    win_results: list[tuple[int, int, float, float]],
    u_start: int,
    u_end: int,
    fallback_corr: float | None,
    fallback_loss: float,
) -> tuple[float | None, float]:
    """Recompute extrema for a split broadband sub-span from its overlapping raw windows."""
    min_c: float | None = None
    max_l: float | None = None
    for ws, we, corr, loss in win_results:
        if ws > u_end:
            break
        if we < u_start:
            continue
        if not math.isnan(corr) and (min_c is None or corr < min_c):
            min_c = corr
        if not math.isnan(loss) and (max_l is None or loss > max_l):
            max_l = loss
    return (
        min_c if max_l is not None else fallback_corr,
        max_l if max_l is not None else fallback_loss,
    )


def _reconcile_regions(
    spectral_regions: tuple[SpectralStereoRegion, ...],
    broadband_regions: list[dict],
    n_fft: int,
    min_remainder_samples: int = 1,
    win_results: list[tuple[int, int, float, float]] | None = None,
) -> list[dict]:
    """Merge spectral 2D boxes with uncovered broadband fallback spans."""
    half_fft = n_fft // 2
    s_to_b: list[list[int]] = [[] for _ in spectral_regions]
    b_to_s: list[list[int]] = [[] for _ in broadband_regions]
    for si, sr in enumerate(spectral_regions):
        for bi, br in enumerate(broadband_regions):
            if sr.sample_start <= br["sample_end"] and br["sample_start"] <= sr.sample_end:
                s_to_b[si].append(bi)
                b_to_s[bi].append(si)

    combined: list[dict] = []
    final_spectral_spans: list[tuple[int, int]] = []
    for si, sr in enumerate(spectral_regions):
        s_start, s_end = int(sr.sample_start), int(sr.sample_end)
        if len(s_to_b[si]) == 1 and len(b_to_s[s_to_b[si][0]]) == 1:
            br = broadband_regions[s_to_b[si][0]]
            b_start, b_end = int(br["sample_start"]), int(br["sample_end"])
            can_snap = (not sr.is_low_end) or (b_start <= s_start and b_end >= s_end)
            if can_snap and abs(s_start - b_start) <= half_fft and abs(s_end - b_end) <= half_fft:
                s_start, s_end = b_start, b_end
        final_spectral_spans.append((s_start, s_end))
        combined.append({
            "sample_start": s_start, "sample_end": s_end,
            "min_corr": sr.min_corr, "max_mono_loss_db": sr.max_mono_loss_db,
            "freq_min_hz": float(sr.freq_min_hz), "freq_max_hz": float(sr.freq_max_hz),
            "is_low_end": bool(sr.is_low_end), "has_upper": bool(sr.has_upper),
        })

    for bi, br in enumerate(broadband_regions):
        b_start, b_end = int(br["sample_start"]), int(br["sample_end"])
        covered = [final_spectral_spans[si] for si in b_to_s[bi]]
        uncovered = [(b_start, b_end)] if not covered else [
            sp for sp in _subtract_intervals(b_start, b_end, covered)
            if (sp[1] - sp[0] + 1) >= min_remainder_samples
        ]
        for u_start, u_end in uncovered:
            u_corr, u_loss = (
                _subspan_extrema(win_results, u_start, u_end, br["min_corr"], br["max_mono_loss_db"])
                if (covered and win_results)
                else (br["min_corr"], br["max_mono_loss_db"])
            )
            combined.append({
                "sample_start": u_start, "sample_end": u_end,
                "min_corr": u_corr, "max_mono_loss_db": u_loss,
                "freq_min_hz": None, "freq_max_hz": None,
                "is_low_end": False, "has_upper": False,
            })
    return combined


def _format_loss_badge(loss_db: float) -> str | None:
    if not isinstance(loss_db, (int, float)) or math.isnan(loss_db) or loss_db <= 0.05:
        return None
    if math.isinf(loss_db) or loss_db >= 99.5:
        return "\u2212\u221e dB"
    if loss_db >= 10.0:
        return f"\u2212{loss_db:.0f} dB"
    return f"\u2212{loss_db:.1f} dB"


def _region_intensity(loss_db: float, min_corr: float | None) -> float:
    if math.isinf(loss_db) or loss_db >= 24.0:
        loss_norm = 1.0
    elif math.isnan(loss_db) or loss_db <= 2.0:
        loss_norm = 0.0
    else:
        loss_norm = min(1.0, (loss_db - 2.0) / 20.0)
    corr_norm = min(1.0, max(0.0, -float(min_corr))) if (min_corr is not None and not math.isnan(min_corr)) else 0.0
    return max(loss_norm, corr_norm)


def _format_region_tooltip(reg: dict, samplerate: int) -> tuple[str, str]:
    f_lo, f_hi = reg.get("freq_min_hz"), reg.get("freq_max_hz")
    is_low_only = bool(reg.get("is_low_end") and not reg.get("has_upper"))
    title = "Phase Cancellation \u00b7 Low End" if is_low_only else "Stereo Compatibility"
    lines: list[str] = []
    if f_lo is not None and f_hi is not None:
        from ..mix_bands import overlapping_mix_bands
        from .stereo_spectral import format_freq_range

        freq_str = format_freq_range(float(f_lo), float(f_hi))
        bands = overlapping_mix_bands(float(f_lo), float(f_hi))
        band_str = ", ".join(b.name for b in bands)
        lines.append(f"Range: {freq_str} ({band_str})" if band_str else f"Range: {freq_str}")
    t_start = reg["sample_start"] / samplerate
    t_end = reg["sample_end"] / samplerate
    lines.append(f"Time: {_fmt_time(t_start)}\u2013{_fmt_time(t_end)}")
    metrics = [f"Min corr {_format_correlation(reg['min_corr']).removeprefix('corr ')}"]
    loss = reg["max_mono_loss_db"]
    if isinstance(loss, (int, float)) and not math.isnan(loss) and loss > 0.01:
        metrics.insert(0, f"Mono loss {format_mono_loss(loss)}")
    lines.append(" \u00b7 ".join(metrics))
    return title, "\n".join(lines)


def _format_region_description(reg: dict, samplerate: int) -> str:
    corr_str = _format_correlation(reg["min_corr"])
    loss = reg["max_mono_loss_db"]
    loss_str = f" / mono loss {format_mono_loss(loss)}" if loss > 0.01 else ""
    t_start = reg["sample_start"] / samplerate
    t_end = reg["sample_end"] / samplerate
    time_str = f"{_fmt_time(t_start)}\u2013{_fmt_time(t_end)}"
    f_lo, f_hi = reg.get("freq_min_hz"), reg.get("freq_max_hz")
    if f_lo is not None and f_hi is not None:
        from .stereo_spectral import format_freq_range

        freq_str = format_freq_range(float(f_lo), float(f_hi))
        zone = " (Low end)" if (reg.get("is_low_end") and not reg.get("has_upper")) else ""
        return f"{freq_str}{zone}: {corr_str}{loss_str} ({time_str})"
    return f"{corr_str}{loss_str} ({time_str})"


class StereoCompatDetector(TrackDetector):
    id = "stereo_compat"
    name = "Stereo Compatibility"
    shorthand = "SC"
    depends_on = ["silence"]

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + list(_STEREO_COMPAT_PARAMS)

    @classmethod
    def html_help(cls) -> str:
        return (
            "<b>Description</b><br/>"
            "Analyzes stereo compatibility by computing the Pearson correlation "
            "coefficient between left and right channels and measuring mono "
            "fold-down loss ((L+R)/2 vs. stereo RMS), both broadband and across "
            "IEC 61260-1 base-2 1/3-octave spectral bands."
            "<br/><br/>"
            "<b>Correlation values</b><br/>"
            "<table style='margin:4px 0; font-size:8pt;'>"
            "<tr><td><b>+1.0</b></td><td style='padding-left:8px;'>"
            "Perfect positive correlation; channel levels may differ.</td></tr>"
            "<tr><td><b>+0.5 to +1.0</b></td><td style='padding-left:8px;'>"
            "Typical stereo \u2014 good mono compatibility</td></tr>"
            "<tr><td><b>0.0</b></td><td style='padding-left:8px;'>"
            "Uncorrelated \u2014 wide stereo, ~3 dB mono loss</td></tr>"
            "<tr><td><b>&lt; 0</b></td><td style='padding-left:8px;'>"
            "Out of phase \u2014 mono cancellation, level loss or full "
            "cancellation</td></tr>"
            "</table>"
            "<br/>"
            "<b>Mono folddown loss</b><br/>"
            "Measures how much RMS level is lost when summing L+R to mono. "
            "High loss means significant cancellation affecting phone speakers, "
            "mono PA systems, and broadcast."
            "<br/><br/>"
            "<b>Windowed &amp; spectral analysis</b> (optional)<br/>"
            "When enabled, phase correlation and mono fold-down loss are "
            "localized in both time and 1/3-octave frequency bands so problem "
            "areas appear as exact time &times; frequency boxes on the "
            "Spectrogram. Low-end bands below the configured crossover can use "
            "stricter thresholds to catch hidden sub-bass cancellation masked "
            "by in-phase mids and highs."
            "<br/><br/>"
            "<b>Results</b><br/>"
            "<b>OK</b> \u2013 Stereo compatibility is acceptable.<br/>"
            "<b>INFO</b> \u2013 Whole-file correlation or mono loss exceeds threshold.<br/>"
            "<b>ATTENTION</b> \u2013 Localized time/frequency regions with poor mono compatibility."
            "<br/><br/>"
            "<b>Interpretation</b><br/>"
            "For low-end cancellations (sub/bass), consider a crossover split, "
            "M/S Side high-pass filter, or replacing the low end with a mono sub. "
            "For mid/high cancellations, review stereo widening, alignment, or "
            "mid/side processing and check the mix in mono."
        )

    def configure(self, config):
        super().configure(config)
        self.corr_warn = config.get("corr_warn", -0.3)
        self.mono_loss_warn_db = config.get("mono_loss_warn_db", 6.0)
        self.windowed = config.get("corr_windowed", True)
        self.window_ms = config.get("corr_window_ms", DEFAULT_STEREO_WINDOW_MS)
        self.max_regions = config.get("corr_max_regions", 20)
        self.low_end_enabled = bool(config.get("corr_low_end_enabled", True))
        self.low_end_hz = float(config.get("corr_low_end_hz", _DEFAULT_LOW_END_HZ))
        self.low_end_corr_warn = float(config.get("corr_low_end_warn", 0.0))
        self.low_end_mono_loss_db = float(config.get("corr_low_end_mono_loss_db", 4.0))

    def _non_applicable(self, summary: str) -> DetectorResult:
        return DetectorResult(
            detector_id=self.id,
            severity=Severity.CLEAN,
            summary=summary,
            applicable=False,
            data={"lr_corr": None, "mono_loss_db": None,
                  "corr_warn": False, "mono_warn": False},
        )

    def _build_issue_result(
        self,
        track: TrackContext,
        severity: Severity,
        result_data: dict,
        whole_mono_loss: float,
        has_attention_regions: bool,
        issues: list[IssueLocation],
        detail_lines: list[str],
    ) -> DetectorResult:
        corr_threshold = float(self.corr_warn)
        mono_threshold = float(self.mono_loss_warn_db)
        corr_warn = bool(result_data.get("corr_warn"))
        mono_warn = bool(result_data.get("mono_warn"))
        summary_parts: list[str] = []
        if corr_warn and result_data["lr_corr"] is not None:
            summary_parts.append(f"corr {result_data['lr_corr']:.2f} (< {corr_threshold:g})")
        if mono_warn and result_data["mono_loss_db"] is not None:
            summary_parts.append(
                f"mono loss {format_mono_loss(whole_mono_loss)} (> {mono_threshold:g} dB)"
            )
        if has_attention_regions and not summary_parts:
            from .stereo_spectral import format_optional_freq_range

            mc = result_data.get("min_window_corr")
            freq_text = format_optional_freq_range(result_data.get("spectral_freq_range_hz"))
            freq_tag = f" ({freq_text})" if freq_text else ""
            if mc is not None:
                summary_parts.append(f"regions{freq_tag}: min corr {mc:.2f}")
            elif result_data.get("max_window_mono_loss_db") is not None:
                ml = float(result_data["max_window_mono_loss_db"])
                summary_parts.append(f"regions{freq_tag}: mono loss {format_mono_loss(ml)}")

        summary = ", ".join(summary_parts) if summary_parts else "stereo compat issue"
        if not issues:
            issues.append(IssueLocation(
                sample_start=0,
                sample_end=track.total_samples - 1,
                channel=None,
                severity=severity,
                label=self.id,
                description=summary,
            ))

        hint_parts = self._build_hints(result_data, corr_warn, mono_warn, has_attention_regions)

        return DetectorResult(
            detector_id=self.id,
            severity=severity,
            summary=summary,
            data=result_data,
            detail_lines=detail_lines,
            hint=", ".join(hint_parts) if hint_parts else None,
            issues=issues,
        )

    def _build_hints(
        self,
        result_data: dict,
        corr_warn: bool,
        mono_warn: bool,
        has_attention_regions: bool,
    ) -> list[str]:
        hint_parts: list[str] = []
        has_low = bool(result_data.get("has_low_end"))
        has_upper = bool(result_data.get("has_upper"))
        cutoff = int(round(self.low_end_hz if self.low_end_enabled else _DEFAULT_LOW_END_HZ))
        if has_low and not has_upper:
            hint_parts.append(
                f"mono/crossover low end below ~{cutoff} Hz "
                "(e.g. M/S Side HPF or split bass track)"
            )
        elif has_low and has_upper:
            hint_parts.append(
                f"mono/crossover low end below ~{cutoff} Hz; "
                "review stereo widening / alignment above"
            )
        elif corr_warn or has_attention_regions:
            hint_parts.append("review stereo widening / mid-side processing")
        if mono_warn:
            hint_parts.append("check mix in mono")
        return hint_parts

    def analyze(self, track: TrackContext) -> DetectorResult:
        from ..audio import is_silent, windowed_stereo_correlation

        if is_silent(track):
            return self._non_applicable("silent track")

        data = track.audio_data
        if data is None or data.ndim < 2 or data.shape[1] < 2:
            return self._non_applicable("not stereo")
        if data.shape[1] > 2:
            return self._non_applicable("multichannel (>2ch), skipped")

        whole_corr, whole_mono_loss, win_results = windowed_stereo_correlation(
            data[:, 0], data[:, 1], track.samplerate,
            window_ms=int(self.window_ms), include_windows=self.windowed,
        )
        corr_threshold = float(self.corr_warn)
        mono_threshold = float(self.mono_loss_warn_db)
        corr_warn = not math.isnan(whole_corr) and whole_corr < corr_threshold
        mono_warn = whole_mono_loss > mono_threshold

        result_data: dict = {
            "lr_corr": whole_corr if not math.isnan(whole_corr) else None,
            "mono_loss_db": None if math.isnan(whole_mono_loss) else whole_mono_loss,
            "corr_warn": corr_warn,
            "mono_warn": mono_warn,
        }

        issues: list[IssueLocation] = []
        detail_lines: list[str] = []
        has_attention_regions = False
        if self.windowed and win_results:
            result_data.update(self._windowed_analysis(
                track, win_results, corr_threshold, mono_threshold,
                issues, detail_lines,
            ))
            has_attention_regions = bool(issues)

        if has_attention_regions:
            severity = Severity.ATTENTION
        elif corr_warn or mono_warn:
            severity = Severity.INFO
        else:
            return DetectorResult(
                detector_id=self.id,
                severity=Severity.CLEAN,
                summary="stereo compatibility OK",
                data=result_data,
            )

        return self._build_issue_result(
            track, severity, result_data, whole_mono_loss,
            has_attention_regions, issues, detail_lines,
        )

    # ------------------------------------------------------------------
    # Windowed analysis helper
    # ------------------------------------------------------------------

    def _windowed_analysis(  # pylint: disable=too-many-positional-arguments
        self,
        track: TrackContext,
        win_results: list[tuple[int, int, float, float]],
        corr_threshold: float,
        mono_threshold: float,
        issues: list[IssueLocation],
        detail_lines: list[str],
    ) -> dict:
        """Merge broadband windows and 1/3-octave spectral bands into localized regions."""
        from .stereo_spectral import (
            SpectralStereoOptions,
            choose_spectral_fft_size,
            spectral_stereo_correlation,
        )

        audio = track.audio_data
        if audio is None:
            return {"windowed_regions": []}
        bb_regions = self._merge_regions(win_results, corr_threshold, mono_threshold)
        spectral_opts = SpectralStereoOptions(
            window_ms=int(self.window_ms),
            corr_warn=corr_threshold,
            mono_loss_warn_db=mono_threshold,
            low_end_enabled=self.low_end_enabled,
            low_end_hz=self.low_end_hz,
            low_end_corr_warn=self.low_end_corr_warn,
            low_end_mono_loss_db=self.low_end_mono_loss_db,
        )
        spectral = spectral_stereo_correlation(audio[:, 0], audio[:, 1], track.samplerate, spectral_opts)
        min_rem = max(1, int(round(track.samplerate * int(self.window_ms) / 2000.0)))
        all_regions = _reconcile_regions(
            spectral.regions, bb_regions, choose_spectral_fft_size(track.samplerate), min_rem, win_results
        )
        if not all_regions:
            return {"windowed_regions": []}

        min_corr = min((r["min_corr"] for r in all_regions if r["min_corr"] is not None), default=None)
        max_loss = max(r["max_mono_loss_db"] for r in all_regions)
        freq_range: list[float] | None = (
            [float(min(r.freq_min_hz for r in spectral.regions)), float(max(r.freq_max_hz for r in spectral.regions))]
            if spectral.regions
            else None
        )
        has_broadband_fallback = any(r["freq_min_hz"] is None for r in all_regions)
        all_regions.sort(key=lambda r: (
            r["max_mono_loss_db"] != math.inf,
            r["min_corr"] if r["min_corr"] is not None else math.inf,
            -r["max_mono_loss_db"],
        ))
        regions = all_regions[:int(self.max_regions)]
        self._populate_region_issues(track.samplerate, regions, freq_range, issues, detail_lines)
        return {
            "windowed_regions": regions,
            "min_window_corr": min_corr,
            "max_window_mono_loss_db": max_loss,
            "low_end_min_corr": spectral.low_end_min_corr,
            "low_end_max_mono_loss_db": spectral.low_end_max_mono_loss_db,
            "spectral_freq_range_hz": freq_range,
            "has_low_end": spectral.has_low_end,
            "has_upper": spectral.has_upper or has_broadband_fallback,
        }

    def _populate_region_issues(
        self,
        samplerate: int,
        regions: list[dict],
        freq_range: list[float] | None,
        issues: list[IssueLocation],
        detail_lines: list[str],
    ) -> None:
        for reg in regions:
            tip_title, tip_detail = _format_region_tooltip(reg, samplerate)
            issues.append(IssueLocation(
                sample_start=reg["sample_start"],
                sample_end=reg["sample_end"],
                channel=None,
                severity=Severity.ATTENTION,
                label=self.id,
                description=_format_region_description(reg, samplerate),
                freq_min_hz=reg.get("freq_min_hz"),
                freq_max_hz=reg.get("freq_max_hz"),
                badge_text=_format_loss_badge(reg["max_mono_loss_db"]),
                intensity=_region_intensity(reg["max_mono_loss_db"], reg.get("min_corr")),
                tooltip_title=tip_title,
                tooltip_detail=tip_detail,
            ))
        if not regions:
            return
        from .stereo_spectral import format_freq_range

        freq_suffix = (
            f" ({format_freq_range(freq_range[0], freq_range[1])})"
            if freq_range is not None
            else ""
        )
        detail_lines.append(
            f"Windowed: {len(regions)} region(s) with poor stereo compat{freq_suffix}"
        )
        worst = regions[0]
        f_lo, f_hi = worst.get("freq_min_hz"), worst.get("freq_max_hz")
        worst_freq = f"{format_freq_range(float(f_lo), float(f_hi))}, " if (f_lo is not None and f_hi is not None) else ""
        loss_part = f" / mono loss {format_mono_loss(worst['max_mono_loss_db'])}"
        t_s = worst["sample_start"] / samplerate
        t_e = worst["sample_end"] / samplerate
        detail_lines.append(
            f"Worst: {worst_freq}{_format_correlation(worst['min_corr'])}{loss_part} "
            f"at {_fmt_time(t_s)}\u2013{_fmt_time(t_e)}"
        )

    @staticmethod
    def _merge_regions(
        win_results: list[tuple[int, int, float, float]],
        corr_threshold: float,
        mono_threshold: float,
    ) -> list[dict]:
        """Merge contiguous windows that exceed either threshold."""
        regions: list[dict] = []
        current: dict | None = None
        for s_start, s_end, corr, mono_loss in win_results:
            if corr < corr_threshold or mono_loss > mono_threshold:
                if current is None:
                    current = {
                        "sample_start": s_start,
                        "sample_end": s_end,
                        "min_corr": None if math.isnan(corr) else corr,
                        "max_mono_loss_db": mono_loss,
                    }
                else:
                    current["sample_end"] = s_end
                    if not math.isnan(corr) and (current["min_corr"] is None or corr < current["min_corr"]):
                        current["min_corr"] = corr
                    current["max_mono_loss_db"] = max(current["max_mono_loss_db"], mono_loss)
            else:
                if current is not None:
                    regions.append(current)
                    current = None
        if current is not None:
            regions.append(current)
        return regions

    # ------------------------------------------------------------------
    # HTML rendering
    # ------------------------------------------------------------------

    def render_html(self, result: DetectorResult,
                    track: TrackContext | None = None) -> str:
        eff = self.effective_severity(result)
        if eff is None:
            return ""
        if not self.is_relevant(result, track):
            return ""

        sev = eff.value
        sev_color, sev_label = {
            "problem":     ("#ff4444", "PROBLEM"),
            "attention":   ("#ffaa00", "ATTENTION"),
            "information": ("#4499ff", "INFO"),
            "info":        ("#4499ff", "INFO"),
            "clean":       ("#44cc44", "OK"),
        }.get(sev, ("#4499ff", "INFO"))

        d = result.data or {}
        parts: list[str] = []

        lr_corr = d.get("lr_corr")
        if lr_corr is not None:
            parts.append(f"corr {lr_corr:.2f}")

        mono_loss = d.get("mono_loss_db")
        if mono_loss is not None and not math.isnan(mono_loss):
            parts.append(f"mono loss {format_mono_loss(mono_loss)}")

        from .stereo_spectral import format_optional_freq_range

        freq_text = format_optional_freq_range(d.get("spectral_freq_range_hz"))
        if freq_text is not None:
            parts.append(freq_text)

        regions = d.get("windowed_regions", [])
        if regions:
            parts.append(f"{len(regions)} region(s)")

        summary = " \u00b7 ".join(parts) if parts else str(result.summary)

        return (
            f'<tr>'
            f'{detector_badge_cell_html(sev_color, sev_label)}'
            f'<td style="padding-left:6px; white-space:nowrap;">'
            f'<a href="detector:{self.id}" style="color:#dddddd;'
            f' text-decoration:none;"><b>{self.id}</b></a></td>'
            f'<td style="padding-left:6px; color:#888888;">'
            f'{summary}</td>'
            f'</tr>'
        )

    def clean_message(self) -> str | None:
        return "No stereo compatibility issues detected"


def format_mono_loss(value: float) -> str:
    return "∞ dB" if value == math.inf else f"{value:.1f} dB"


def _format_correlation(value: float | None) -> str:
    if value is None:
        return "correlation unavailable"
    cleaned = 0.0 if abs(value) < 0.005 else value
    return f"corr {cleaned:.2f}"


def _fmt_time(seconds: float) -> str:
    """Format seconds as M:SS.s"""
    m = int(seconds) // 60
    s = seconds - m * 60
    return f"{m}:{s:04.1f}"
