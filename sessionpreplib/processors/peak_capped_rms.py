from __future__ import annotations

from dataclasses import dataclass, replace
import html
import math
import re
from typing import TYPE_CHECKING, Any

from ..audio_utils import (
    INACTIVE_NORMALIZATION_CLASSIFICATIONS,
    NOISE_FLOOR_PEAK_DB,
    compute_peak_capped_gain,
    db_to_linear,
    dbfs_offset,
    legacy_patterns_to_regex,
    migrate_legacy_override,
    parse_rms_anchor_override,
)
from ..models import NormalizationData, ParamSpec, ProcessorResult, RmsMeasurementKey, TrackContext
from ..processor import AudioProcessor, PRIORITY_NORMALIZE

if TYPE_CHECKING:
    import numpy as np

NEXT_PEAK_EXCLUSION_MS = 100.0
# Covers +3.01 dB fs/4 sine ISPs and +4.46 dB 4-sample transient ISPs against -1.0 dBTP Amber
# while keeping default -6.0 dBFS peak-ceiling tracks lazy-skipped.
TRUE_PEAK_CHECK_THRESHOLD_DB = -5.5

_PRESERVED_SOURCE_KEYS = (
    "detected_peak_db",
    "detected_rms_db",
    "rms_max_db",
    "rms_anchor_label",
    "effective_window_ms",
    "governing_peak_sample",
    "governing_peak_time_s",
    "next_peak_db",
    "next_peak_sample",
    "next_peak_time_s",
    "next_peak_exclusion_ms",
    "source_true_peak_db",
)


@dataclass(frozen=True, slots=True)
class NormalizationCardSections:
    """Structured sections for rendering a collapsible normalization card."""

    heading: str
    summary_html: str
    warning_level: str
    warning_html: str
    details_html: str
    collapsible: bool


def _safe_db(value: Any, default: float = float("-inf")) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _matches_force_peak(filename: str, pattern: str | list[str]) -> bool:
    expr = legacy_patterns_to_regex(pattern)
    if not expr:
        return False
    try:
        return bool(re.search(expr, filename, re.IGNORECASE))
    except re.error:
        return expr.lower() in filename.lower()


def _format_peak_timestamp(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0.0:
        return "00:00.00"
    total_cs = round(seconds * 100.0)
    mins, rem_cs = divmod(total_cs, 6000)
    secs, cs = divmod(rem_cs, 100)
    return f"{mins:02d}:{secs:02d}.{cs:02d}"


def compute_peak_warning_level(post_peak_db: float, post_true_peak_db: float | None) -> str:
    """Classify post-gain headroom risk from sample peak and optional lazy true peak."""
    peaks = [p for p in (post_peak_db, post_true_peak_db) if p is not None and math.isfinite(p)]
    if not peaks:
        return "none"
    worst = max(peaks)
    if worst > 0.0 + 1e-9:
        return "red"
    if worst > -1.0 + 1e-9:
        return "amber"
    return "none"


def load_track(filepath: str) -> TrackContext:
    """Lazy proxy to :func:`sessionpreplib.audio.load_track` (keeps module NumPy/soundfile-free)."""
    from ..audio import load_track as _load_track

    return _load_track(filepath)


def _resolve_source_audio_for_true_peak(
    track: TrackContext | None,
    source_audio: np.ndarray | None,
    *,
    allow_disk_reload: bool,
) -> tuple[np.ndarray | None, int]:
    if source_audio is not None and track is not None:
        return source_audio, track.samplerate
    if track is None or not allow_disk_reload:
        return None, 0
    recipe = track.repair_recipe
    repair_active = bool(recipe.active)
    if track.audio_data is not None:
        if repair_active:
            from ..repairs import render_corrected

            return render_corrected(track.audio_data, track.samplerate, recipe), track.samplerate
        return track.audio_data, track.samplerate
    if track.filepath:
        try:
            loaded = load_track(track.filepath)
        except Exception:
            return None, 0
        if loaded.audio_data is None:
            return None, 0
        if repair_active:
            from ..repairs import render_corrected

            audio = render_corrected(loaded.audio_data, loaded.samplerate, recipe)
        else:
            audio = loaded.audio_data
        return audio, loaded.samplerate
    return None, 0


def update_post_gain_metrics(
    result: ProcessorResult,
    track: TrackContext | None,
    effective_gain_db: float,
    *,
    source_audio: np.ndarray | None = None,
    allow_disk_reload: bool = True,
) -> None:
    """Recompute post-gain sample peak, RMS, lazy BS.1770 true peak, and warning state."""
    d = result.data
    peak_db = _safe_db(d.get("detected_peak_db"))
    rms_db = _safe_db(d.get("detected_rms_db"))
    if not math.isfinite(effective_gain_db):
        d["post_peak_db"] = float("nan")
        d["post_rms_db"] = float("nan")
        d["post_true_peak_db"] = None
        d["true_peak_unverified"] = False
        d["peak_warning_level"] = "red"
        return

    post_peak = peak_db + effective_gain_db if math.isfinite(peak_db) else float("-inf")
    post_rms = rms_db + effective_gain_db if math.isfinite(rms_db) else float("-inf")
    post_tp: float | None = None
    tp_unverified = False
    if math.isfinite(post_peak) and post_peak > TRUE_PEAK_CHECK_THRESHOLD_DB:
        src_tp = d.get("source_true_peak_db")
        if src_tp is None:
            pcm, sr = _resolve_source_audio_for_true_peak(
                track, source_audio, allow_disk_reload=allow_disk_reload,
            )
            if pcm is not None and sr > 0:
                from ..audio import measure_true_peak_db

                src_tp = measure_true_peak_db(pcm, sr)
                d["source_true_peak_db"] = src_tp
            else:
                tp_unverified = True
        if src_tp is not None and math.isfinite(float(src_tp)):
            post_tp = float(src_tp) + effective_gain_db

    d["post_peak_db"] = float(post_peak)
    d["post_rms_db"] = float(post_rms)
    d["post_true_peak_db"] = post_tp
    d["true_peak_unverified"] = tp_unverified
    d["peak_warning_level"] = compute_peak_warning_level(post_peak, post_tp)


class PeakCappedRmsProcessor(AudioProcessor):
    """Peak-Capped RMS track normalizer (pure broadband scalar gain).

    Latency: 0 samples (no filtering, look-ahead, or delay).
    Worst-case output for full-scale (0 dBFS) input:
      - ``Auto`` / ``Peak`` modes (unrelaxed): held ``<= target_peak`` (``<= 0.0 dBFS``).
      - ``Auto`` / ``Peak`` peak-relaxed outlier (Preserve Mix P95/P90 non-destructive DAW):
        strictly bounded by ``<= min(-2.0, target_peak + 4.0) dBFS`` sample peak,
        ``<= -1.0 dBTP`` verified true peak (or ``<= -5.5 dBFS`` fail-closed when unverified),
        ``<= target_rms + 3.0 dB`` RMS, and ``<= 0.0 dB`` gain (never turns cuts into boosts).
      - ``RMS`` override: up to ``+max_gain_db`` (max ``+36.0 dB``) sustained;
        guarded by oversampled true-peak warnings (``> -1.0`` / ``> 0.0 dBTP``)
        and Prepare output-headroom checks.
      - Noise Floor Hold: tracks at or below ``-70.0 dBFS`` peak hold at ``0.0 dB``.
    """

    id = "bimodal_normalize"
    name = "Peak-Capped RMS"
    shorthand = "BN"
    priority = PRIORITY_NORMALIZE

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        base_params = super().config_params()
        base_hidden = [replace(spec, gui_hidden=True) for spec in base_params]
        return base_hidden + [
            ParamSpec(
                key="target_rms", type=(int, float), default=-18.0,
                min=-80.0, max=0.0,
                label="Target RMS (dBFS)",
                description=(
                    "Target operating RMS level (anchored to gated loud sections). "
                    "Dense tracks and busses hit this level."
                ),
            ),
            ParamSpec(
                key="target_peak", type=(int, float), default=-6.0,
                min=-80.0, max=0.0,
                label="Peak ceiling (dBFS)",
                description=(
                    "Maximum allowed sample peak level. "
                    "High-crest tracks stop here before reaching target RMS."
                ),
            ),
            ParamSpec(
                key="max_gain_db", type=(int, float), default=24.0,
                min=0.0, max=36.0,
                label="Max boost (dB)",
                description=(
                    "Maximum automatic boost applied to quiet stems. "
                    "Tracks at or below -70.0 dBFS peak hold at 0.0 dB."
                ),
            ),
            ParamSpec(
                key="force_peak", type=str, default="",
                label="Force peak pattern",
                description=(
                    "Optional track-name pattern that always targets the peak ceiling "
                    "(separate multiple keywords with |, e.g. kick|snare|tom)."
                ),
            ),
        ]

    def configure(self, config: dict[str, Any]) -> None:
        super().configure(config)
        self.target_rms = float(config.get("target_rms", -18.0))
        self.target_peak = float(config.get("target_peak", -6.0))
        self.max_gain_db = float(config.get("max_gain_db", 24.0))
        self.force_peak = config.get("force_peak", "")
        if not self.force_peak and config.get("force_transient"):
            self.force_peak = config["force_transient"]
        self.window_ms = int(config.get("window", 400))
        self.stereo_mode = str(config.get("stereo_mode", "avg"))
        self.rms_anchor_mode = str(config.get("rms_anchor", "percentile"))
        self.rms_percentile = float(config.get("rms_percentile", 95.0))
        self.gate_relative_db = float(config.get("gate_relative_db", 40.0))
        self._db_offset = dbfs_offset(config)
        self._rms_anchor_label = (
            "max" if self.rms_anchor_mode == "max" else f"p{self.rms_percentile:g}"
        )

    def _no_gain_result(
        self,
        classification: str,
        *,
        mode: str = "Auto",
        governing: str = "None",
        method: str = "None",
        error: str | None = None,
        extra: dict[str, Any] | None = None,
        measurement_key: RmsMeasurementKey | None = None,
    ) -> ProcessorResult:
        data: NormalizationData = {
            "gain_db_individual": 0.0,
            "mode": mode,
            "governing": governing,
            "is_manual_override": mode in ("Peak", "RMS", "Skip"),
            "forced_by_pattern": False,
            "rms_anchor_active": False,
            "boost_clamped": False,
            "noise_floor_held": governing == "NoiseFloor",
            "target_peak": self.target_peak,
            "target_rms": self.target_rms,
            "max_gain_db": self.max_gain_db,
            "post_peak_db": float("-inf"),
            "post_rms_db": float("-inf"),
            "post_true_peak_db": None,
            "peak_warning_level": "none",
            "stereo_mode": self.stereo_mode,
            "rms_weighting": "unweighted",
        }
        payload: dict[str, Any] = dict(data)
        if extra:
            payload.update(extra)
        return ProcessorResult(
            processor_id=self.id,
            gain_db=0.0,
            classification=classification,
            method=method,
            data=payload,
            error=error,
            measurement_key=measurement_key,
        )

    def _effective_anchor_spec(self, track: TrackContext) -> str:
        mode, pct = parse_rms_anchor_override(
            track.rms_anchor_override, self.rms_anchor_mode, self.rms_percentile,
        )
        return "max" if mode == "max" else f"p{pct:g}"

    def _resolve_mode_and_gain(
        self,
        filename: str,
        override: str | None,
        peak_db: float,
        rms_db: float,
    ) -> tuple[str, str, float, bool, bool, bool, str, str]:
        forced_by_pattern = override is None and _matches_force_peak(filename, self.force_peak)
        if override == "Peak" or forced_by_pattern:
            mode, is_manual = "Peak", override == "Peak"
        elif override == "RMS":
            mode, is_manual = "RMS", True
        else:
            mode, is_manual = "Auto", False
        governing, gain, clamped = compute_peak_capped_gain(
            peak_db, rms_db, self.target_peak, self.target_rms,
            max_gain_db=self.max_gain_db, mode=mode,
        )
        if mode == "Peak":
            classification, method = "Peak", f"Peak → {self.target_peak:.1f} dBFS"
        elif mode == "RMS":
            classification, method = "RMS", f"RMS (override) → {self.target_rms:.1f} dBFS"
        elif governing == "Peak":
            classification, method = "Auto (Peak)", f"Peak (ceiling) → {self.target_peak:.1f} dBFS"
        else:
            classification, method = "Auto (RMS)", f"RMS → {self.target_rms:.1f} dBFS"
        return mode, governing, gain, clamped, is_manual, forced_by_pattern, classification, method

    def _prior_source_snapshot(self, track: TrackContext) -> dict[str, Any]:
        prior = track.processor_results.get(self.id)
        if prior is None:
            return {}
        return {k: prior.data[k] for k in _PRESERVED_SOURCE_KEYS if k in prior.data}

    def _measure_inputs(self, track: TrackContext) -> tuple[dict[str, Any], dict[str, Any], float | None]:
        if track.audio_data is not None:
            from ..audio import find_governing_and_next_peak, resolve_rms_anchor

            peak_info = find_governing_and_next_peak(
                track.audio_data, track.samplerate, NEXT_PEAK_EXCLUSION_MS,
            )
            anchor = resolve_rms_anchor(
                track, self.window_ms, self.stereo_mode,
                self.gate_relative_db, self.rms_anchor_mode, self.rms_percentile,
            )
            return peak_info, anchor, None

        prior = track.processor_results.get(self.id)
        if prior and "detected_peak_db" in prior.data and "detected_rms_db" in prior.data:
            d = prior.data
            expected_key = RmsMeasurementKey(
                window_ms=self.window_ms,
                stereo_mode=self.stereo_mode,
                gate_relative_db=self.gate_relative_db,
                anchor_spec=self._effective_anchor_spec(track),
            )
            if prior.measurement_key is not None and prior.measurement_key != expected_key:
                raise ValueError("Cached Peak-Capped RMS metrics do not match current analysis settings")
            peak_info = {
                "peak_db": _safe_db(d["detected_peak_db"]),
                "peak_sample": d.get("governing_peak_sample"),
                "peak_time_s": d.get("governing_peak_time_s"),
                "next_peak_db": d.get("next_peak_db"),
                "next_peak_sample": d.get("next_peak_sample"),
                "next_peak_time_s": d.get("next_peak_time_s"),
                "exclusion_ms": d.get("next_peak_exclusion_ms", NEXT_PEAK_EXCLUSION_MS),
            }
            anchor = {
                "rms_anchor_db": _safe_db(d["detected_rms_db"]),
                "rms_max_db": _safe_db(d.get("rms_max_db", d["detected_rms_db"])),
                "rms_anchor_label": d.get("rms_anchor_label", self._rms_anchor_label),
                "effective_window_ms": float(d.get("effective_window_ms", self.window_ms)),
            }
            return peak_info, anchor, d.get("source_true_peak_db")
        raise ValueError("Audio samples unavailable for Peak-Capped RMS measurement")

    def _build_noise_floor_result(
        self,
        peak_info: dict[str, Any],
        anchor: dict[str, Any],
        peak_db: float,
        rms_anchor_db: float,
        anchor_label: str,
        anchor_spec: str,
    ) -> ProcessorResult:
        return self._no_gain_result(
            "Noise Floor",
            mode="Auto",
            governing="NoiseFloor",
            method="Noise Floor Hold",
            extra={
                "detected_peak_db": peak_db,
                "detected_rms_db": rms_anchor_db,
                "rms_anchor_label": anchor_label,
                "governing_peak_sample": peak_info["peak_sample"],
                "governing_peak_time_s": peak_info["peak_time_s"],
                "next_peak_db": peak_info["next_peak_db"],
                "next_peak_sample": peak_info["next_peak_sample"],
                "next_peak_time_s": peak_info["next_peak_time_s"],
                "next_peak_exclusion_ms": peak_info["exclusion_ms"],
                "effective_window_ms": anchor["effective_window_ms"],
                "post_peak_db": peak_db,
                "post_rms_db": rms_anchor_db,
            },
            measurement_key=RmsMeasurementKey(
                window_ms=self.window_ms,
                stereo_mode=self.stereo_mode,
                gate_relative_db=self.gate_relative_db,
                anchor_spec=anchor_spec,
            ),
        )

    def _maybe_attach_source_true_peak(
        self,
        data: NormalizationData,
        track: TrackContext,
        cached_src_tp: float | None,
        *,
        gain_db: float,
        peak_db: float,
    ) -> None:
        if cached_src_tp is not None:
            data["source_true_peak_db"] = cached_src_tp
        elif track.audio_data is not None and track.samplerate > 0 and (gain_db < 0.0 or peak_db > self.target_peak):
            from ..audio import measure_true_peak_db

            data["source_true_peak_db"] = measure_true_peak_db(track.audio_data, track.samplerate)

    def _build_measurement_key(self, anchor_spec: str) -> RmsMeasurementKey:
        return RmsMeasurementKey(
            window_ms=self.window_ms,
            stereo_mode=self.stereo_mode,
            gate_relative_db=self.gate_relative_db,
            anchor_spec=anchor_spec,
        )

    def process(self, track: TrackContext) -> ProcessorResult:
        silence_result = track.detector_results.get("silence")
        if silence_result and silence_result.data.get("is_silent"):
            return self._no_gain_result("Silent", governing="Silent")
        if track.audio_data is not None:
            import numpy as np
            from ..audio import is_silent

            if not np.all(np.isfinite(track.audio_data)):
                return self._no_gain_result("Error", governing="Error", error="Source contains non-finite samples")
            if is_silent(track):
                return self._no_gain_result("Silent", governing="Silent")

        override = migrate_legacy_override(track.classification_override)
        if override == "Skip":
            prior = track.processor_results.get(self.id)
            return self._no_gain_result(
                "Skip", mode="Skip", governing="Skip",
                extra=self._prior_source_snapshot(track),
                measurement_key=prior.measurement_key if prior is not None else None,
            )

        peak_info, anchor, cached_src_tp = self._measure_inputs(track)
        peak_db, rms_anchor_db = float(peak_info["peak_db"]), float(anchor["rms_anchor_db"])
        anchor_label = str(anchor.get("rms_anchor_label", self._rms_anchor_label))
        anchor_spec = self._effective_anchor_spec(track)
        if math.isnan(peak_db) or peak_db == float("inf") or math.isnan(rms_anchor_db) or rms_anchor_db == float("inf"):
            return self._no_gain_result("Error", governing="Error", error="Non-finite measured peak or RMS")
        if not math.isfinite(peak_db) or peak_db <= NOISE_FLOOR_PEAK_DB or not math.isfinite(rms_anchor_db):
            return self._build_noise_floor_result(peak_info, anchor, peak_db, rms_anchor_db, anchor_label, anchor_spec)

        gain_for_peak, gain_for_rms = self.target_peak - peak_db, self.target_rms - rms_anchor_db
        mode, governing, gain, boost_clamped, is_manual, forced_pat, classification, method = (
            self._resolve_mode_and_gain(track.filename, override, peak_db, rms_anchor_db)
        )
        if not math.isfinite(gain):
            return self._no_gain_result("Error", governing="Error", error="Computed normalization gain is non-finite")

        data: NormalizationData = {
            "gain_db_individual": float(gain), "mode": mode, "governing": governing,
            "is_manual_override": is_manual, "forced_by_pattern": forced_pat,
            "rms_anchor_active": governing == "RMS", "boost_clamped": boost_clamped,
            "noise_floor_held": False,
            "target_peak": self.target_peak, "target_rms": self.target_rms, "max_gain_db": self.max_gain_db,
            "detected_peak_db": peak_db, "detected_rms_db": rms_anchor_db,
            "rms_max_db": float(anchor.get("rms_max_db", rms_anchor_db)),
            "rms_anchor_label": anchor_label,
            "effective_window_ms": float(anchor.get("effective_window_ms", self.window_ms)),
            "governing_peak_sample": peak_info["peak_sample"], "governing_peak_time_s": peak_info["peak_time_s"],
            "next_peak_db": peak_info["next_peak_db"], "next_peak_sample": peak_info["next_peak_sample"],
            "next_peak_time_s": peak_info["next_peak_time_s"],
            "next_peak_exclusion_ms": float(peak_info["exclusion_ms"]),
            "gain_for_peak": float(gain_for_peak), "gain_for_rms": float(gain_for_rms),
            "effective_crest_db": float(peak_db - rms_anchor_db),
            "stereo_mode": self.stereo_mode, "rms_weighting": "unweighted",
        }
        self._maybe_attach_source_true_peak(data, track, cached_src_tp, gain_db=float(gain), peak_db=peak_db)
        result = ProcessorResult(
            processor_id=self.id, gain_db=float(gain), classification=classification,
            method=method, data=dict(data), measurement_key=self._build_measurement_key(anchor_spec),
        )
        update_post_gain_metrics(result, track, float(gain), source_audio=track.audio_data)
        return result

    def render_html(
        self,
        result: ProcessorResult,
        track: Any = None,
        *,
        verbose: bool = False,
        compact: bool = False,
        narrow: bool = False,
        show_balance_toggle: bool = False,
    ) -> str:
        """Render Peak-Capped RMS summary, 5-column table, governing peak, and warnings."""
        d = result.data
        cls_text = result.classification or "Unknown"
        metadata, muted = "#aaaaaa", "#888888"
        if result.error or cls_text in ("Error", "Silent"):
            return _render_inactive_html(cls_text, d, result.error, metadata, muted)
        if d.get("gain_staging_off"):
            return _render_gain_staging_off_html(
                d, self._db_offset, metadata, muted, show_balance_toggle=show_balance_toggle,
            )
        if cls_text in INACTIVE_NORMALIZATION_CLASSIFICATIONS:
            return _render_inactive_html(cls_text, d, result.error, metadata, muted)

        rms_off = self._db_offset
        mode = str(d.get("mode", "Auto"))
        governing = str(d.get("governing", "Peak" if "Peak" in cls_text else "RMS"))
        type_color = "#cc77ff" if governing == "Peak" else "#44cccc"

        header_label = _summary_mode_label(mode, governing, d)
        post_pk = _safe_db(d.get("post_peak_db"), _safe_db(d.get("detected_peak_db")) + result.gain_db)
        post_rms = _safe_db(d.get("post_rms_db"), _safe_db(d.get("detected_rms_db")) + result.gain_db)
        summary_line = (
            f'<div><span style="color:{type_color}; font-weight:bold;">{header_label}</span>'
            f' &nbsp;&middot;&nbsp; <b>{_fmt_rel_db(result.gain_db)} dB</b>'
            f' &nbsp;&middot;&nbsp; <span style="color:{metadata};">'
            f'Result: peak {_fmt_abs_db(post_pk, 0.0)} dBFS &middot; '
            f'RMS {_fmt_abs_db(post_rms, rms_off)} dBFS</span></div>'
        )
        table_html = _build_result_table_html(
            result, d, rms_off, mode, governing, type_color, metadata, compact=compact, narrow=narrow,
        )
        extras = _build_extras_html(
            result, d, rms_off, metadata,
            verbose=verbose, show_balance_toggle=show_balance_toggle,
        )
        return summary_line + table_html + extras

    def render_card_sections(
        self,
        result: ProcessorResult,
        track: Any = None,
        *,
        verbose: bool = False,
        compact: bool = False,
        narrow: bool = False,
        show_balance_toggle: bool = False,
    ) -> NormalizationCardSections:
        """Render structured summary, warning, and collapsible detail sections for the File card."""
        d = result.data
        cls_text = result.classification or "Unknown"
        metadata, inactive_fg = "#aaaaaa", "#dddddd"
        heading = "Normalization" if d.get("mode") in ("Peak", "RMS", "Skip") else self.name
        if result.error or cls_text in ("Error", "Silent"):
            warn_lvl = "red" if (result.error or cls_text == "Error") else "none"
            summary = _render_inactive_summary(cls_text, d, result.error, metadata, inactive_fg)
            return NormalizationCardSections(self.name, summary, warn_lvl, "", "", False)
        if d.get("gain_staging_off"):
            summary, details = _render_gain_staging_off_sections(
                d, self._db_offset, metadata, track=track, show_balance_toggle=show_balance_toggle,
            )
            return NormalizationCardSections("Gain Staging: Off", summary, "none", "", details, bool(details))
        if cls_text in INACTIVE_NORMALIZATION_CLASSIFICATIONS:
            summary = _render_inactive_summary(cls_text, d, result.error, metadata, inactive_fg)
            return NormalizationCardSections(heading, summary, "none", "", "", False)

        rms_off = self._db_offset
        mode = str(d.get("mode", "Auto"))
        governing = str(d.get("governing", "Peak" if "Peak" in cls_text else "RMS"))
        type_color = "#cc77ff" if governing == "Peak" else "#44cccc"
        warn = str(d.get("peak_warning_level", "none"))
        warn_lvl = warn if warn in ("red", "amber") else "none"
        summary = _build_card_summary_html(result, d, rms_off, mode, governing, type_color, metadata)
        warning_html = _build_warning_html(d)
        table_html = _build_result_table_html(
            result, d, rms_off, mode, governing, type_color, metadata, compact=compact, narrow=narrow,
        )
        detail_extras = _build_detail_extras_html(
            result, d, rms_off, metadata,
            track=track, verbose=verbose, show_balance_toggle=show_balance_toggle, include_samples=True,
        )
        return NormalizationCardSections(
            heading=heading,
            summary_html=summary,
            warning_level=warn_lvl,
            warning_html=warning_html,
            details_html=table_html + detail_extras,
            collapsible=True,
        )

    def apply(self, track: TrackContext, result: ProcessorResult) -> np.ndarray:
        assert track.audio_data is not None
        if not math.isfinite(result.gain_db):
            raise ValueError(f"Non-finite normalization gain: {result.gain_db}")
        if result.classification in INACTIVE_NORMALIZATION_CLASSIFICATIONS or result.gain_db == 0.0:
            return track.audio_data
        try:
            linear_gain = db_to_linear(float(result.gain_db))
        except OverflowError as exc:
            raise ValueError(f"Normalization gain {result.gain_db} dB overflows linear scale") from exc
        if not math.isfinite(linear_gain):
            raise ValueError(f"Normalization gain {result.gain_db} dB overflows linear scale")
        import numpy as np

        out = np.asarray(track.audio_data, dtype=np.float64) * linear_gain
        tiny = np.finfo(np.float64).tiny
        out = np.where(np.abs(out) < tiny, 0.0, out)
        if not np.all(np.isfinite(out)):
            raise ValueError("Normalization produced non-finite output samples")
        return out


def _fmt_inf(val: float) -> str:
    return "+&infin;" if val > 0 else "&minus;&infin;"


def _html_minus(text: str) -> str:
    return "&minus;" + text[1:] if text.startswith("-") else text


def _fmt_abs_db(val: float, offset: float, *, plus_sign: bool = False) -> str:
    if not math.isfinite(val):
        return _fmt_inf(val)
    v = val + offset
    fmt = f"{v:+.1f}" if (plus_sign and v > 0.0) else f"{v:.1f}"
    return _html_minus(fmt)


def _fmt_rel_db(val: float) -> str:
    if not math.isfinite(val):
        return _fmt_inf(val)
    return _html_minus(f"{val:+.1f}")


def _render_gain_staging_off_sections(
    d: dict[str, Any],
    rms_off: float,
    metadata: str,
    *,
    track: Any = None,
    show_balance_toggle: bool,
) -> tuple[str, str]:
    det_pk = _safe_db(d.get("detected_peak_db"))
    det_rms = _safe_db(d.get("detected_rms_db"))
    summary = (
        f'<b>0.0 dB</b>'
        f' &nbsp;&middot;&nbsp; <span style="color:{metadata};">'
        f'Detected: peak {_fmt_abs_db(det_pk, 0.0)} &middot; '
        f'RMS {_fmt_abs_db(det_rms, rms_off)} dBFS</span>'
    )
    details: list[str] = []
    pk_sample = d.get("governing_peak_sample")
    total_samples = int(getattr(track, "total_samples", 0) or 0) if track is not None else 0
    sample_suffix = f" &middot; {total_samples:,} samples" if total_samples > 0 else ""
    if pk_sample is not None:
        pk_time = _format_peak_timestamp(d.get("governing_peak_time_s"))
        details.append(
            f'<div style="margin-top:6px; color:{metadata};">'
            f'Peak at <a href="peak:{int(pk_sample)}" style="color:#4499ff;">{pk_time}</a>'
            f'{sample_suffix}</div>'
        )
    elif sample_suffix:
        details.append(f'<div style="margin-top:6px; color:{metadata};">{total_samples:,} samples</div>')
    if show_balance_toggle:
        details.append(
            f'<div style="margin-top:6px; color:{metadata};">'
            f'Bypassed in Phase 1 (Track Layout) &middot; Switch: '
            f'<a href="gain_staging:preserve_mix" style="color:#4499ff; text-decoration:none;">Preserve Mix</a>'
            f' &middot; '
            f'<a href="gain_staging:unity" style="color:#4499ff; text-decoration:none;">Unity</a></div>'
        )
    return summary, "".join(details)


def _render_gain_staging_off_html(
    d: dict[str, Any],
    rms_off: float,
    metadata: str,
    muted: str,
    *,
    show_balance_toggle: bool,
) -> str:
    det_pk = _safe_db(d.get("detected_peak_db"))
    det_rms = _safe_db(d.get("detected_rms_db"))
    parts = [
        f'<div><span style="color:{muted}; font-weight:bold;">Gain Staging: Off</span>'
        f' &nbsp;&middot;&nbsp; <b>0.0 dB</b>'
        f' &nbsp;&middot;&nbsp; <span style="color:{metadata};">'
        f'Detected: peak {_fmt_abs_db(det_pk, 0.0)} dBFS &middot; '
        f'RMS {_fmt_abs_db(det_rms, rms_off)} dBFS</span></div>'
    ]
    _, details = _render_gain_staging_off_sections(
        d, rms_off, metadata, show_balance_toggle=show_balance_toggle,
    )
    if details:
        parts.append(details)
    return "".join(parts)


def _render_inactive_summary(
    cls_text: str,
    d: dict[str, Any],
    error: str | None,
    metadata: str,
    title_fg: str,
) -> str:
    if error or cls_text == "Error":
        err_html = html.escape(str(error or "Failed"))
        return f'<span style="color:#ff4444; font-weight:bold;">Error</span> &middot; {err_html}'
    if cls_text == "Noise Floor":
        pk = _safe_db(d.get("detected_peak_db"))
        floor_txt = _html_minus(f"{NOISE_FLOOR_PEAK_DB:.1f}")
        return (
            f'<span style="color:#ffaa00; font-weight:bold;">Noise Floor Hold</span>'
            f' &nbsp;&middot;&nbsp; <span style="color:{metadata};">'
            f'Peak {_fmt_abs_db(pk, 0.0)} dBFS (&le; {floor_txt} dBFS) &mdash; held at 0.0 dB</span>'
        )
    return (
        f'<span style="color:{title_fg}; font-weight:bold;">{html.escape(cls_text)}</span>'
        f' &nbsp;&middot;&nbsp; <span style="color:{metadata};">No normalization</span>'
    )


def _render_inactive_html(
    cls_text: str,
    d: dict[str, Any],
    error: str | None,
    metadata: str,
    muted: str,
) -> str:
    return f"<div>{_render_inactive_summary(cls_text, d, error, metadata, muted)}</div>"


def _summary_mode_label(mode: str, governing: str, d: dict[str, Any], *, compact_group: bool = False) -> str:
    relaxed = _safe_db(d.get("outlier_relaxed_db"), 0.0)
    relax_tag = f" &middot; Outlier +{relaxed:.1f} dB" if relaxed >= 0.05 else ""
    if d.get("group_limited"):
        prefix = f"{mode} (Grp{relax_tag})" if mode in ("Peak", "RMS") else f"Auto (Grp{relax_tag})"
        if compact_group:
            return prefix
        src = html.escape(str(d.get("group_governing_track", "group")))
        gc = html.escape(str(d.get("group_governing_constraint", governing)).lower())
        return f"{prefix} &mdash; {src} ({gc})"
    if mode == "RMS":
        return "RMS (override)"
    if mode == "Peak":
        kind = "pattern" if d.get("forced_by_pattern") else "override"
        return f"Peak ({kind}{relax_tag})"
    return f"Auto ({html.escape(governing)}{relax_tag})"


def _build_card_summary_html(
    result: ProcessorResult,
    d: dict[str, Any],
    rms_off: float,
    mode: str,
    governing: str,
    type_color: str,
    metadata: str,
) -> str:
    header_label = _summary_mode_label(mode, governing, d, compact_group=True)
    relaxed = _safe_db(d.get("outlier_relaxed_db"), 0.0)
    badge_color = "#ffaa00" if relaxed >= 0.05 else type_color
    post_pk = _safe_db(d.get("post_peak_db"), _safe_db(d.get("detected_peak_db")) + result.gain_db)
    post_rms = _safe_db(d.get("post_rms_db"), _safe_db(d.get("detected_rms_db")) + result.gain_db)
    warn = str(d.get("peak_warning_level", "none"))
    post_tp = _safe_db(d.get("post_true_peak_db"), float("nan"))
    pk_plus = warn in ("red", "amber") and math.isfinite(post_pk) and post_pk > 0.0
    tp_frag = (
        f" ({_fmt_abs_db(post_tp, 0.0, plus_sign=True)} dBTP)"
        if warn in ("red", "amber") and math.isfinite(post_tp)
        else ""
    )
    return (
        f'<span style="color:{badge_color}; font-weight:bold;">{header_label}</span>'
        f' &nbsp;&middot;&nbsp; <b>{_fmt_rel_db(result.gain_db)} dB</b>'
        f' &nbsp;&middot;&nbsp; <span style="color:{metadata};">'
        f'Peak {_fmt_abs_db(post_pk, 0.0, plus_sign=pk_plus)}{tp_frag} &middot; '
        f'RMS {_fmt_abs_db(post_rms, rms_off)} dBFS</span>'
    )


def _fmt_peak_warn_cell(post_pk: float, post_tp: float | None, warn: str) -> str:
    color = "#ff4444" if warn == "red" else "#ffaa00"
    limit_val = 0.0 if warn == "red" else -1.0
    limit_str = "0" if warn == "red" else "&minus;1"
    if math.isfinite(post_pk) and post_pk > limit_val:
        txt = f"{_fmt_abs_db(post_pk, 0.0, plus_sign=True)} dBFS (&gt;{limit_str})"
    elif post_tp is not None and math.isfinite(post_tp):
        txt = f"{_fmt_abs_db(post_pk, 0.0)} dBFS ({_fmt_abs_db(post_tp, 0.0, plus_sign=True)} dBTP &gt;{limit_str})"
    else:
        txt = f"{_fmt_abs_db(post_pk, 0.0)} dBFS"
    return f'<span style="color:{color}; font-weight:600;">{txt}</span>'


def _fmt_delta_note(target: float, post: float, unit_noun: str, *, verb: str = "") -> str:
    delta = target - post
    if not math.isfinite(delta) or abs(delta) <= 0.05:
        return f"At {unit_noun}"
    prefix = f"{verb} " if verb else ""
    if delta > 0.05:
        return f"{prefix}{delta:.1f} dB below {unit_noun}"
    return f"{prefix}{-delta:.1f} dB above {unit_noun}"


def _relaxed_result_notes(
    result: ProcessorResult,
    d: dict[str, Any],
    governing: str,
    rms_off: float,
    metadata: str,
) -> tuple[str, str]:
    relaxed = _safe_db(d.get("outlier_relaxed_db"), 0.0)
    tgt_peak = _safe_db(d.get("target_peak"), -6.0)
    tgt_rms = _safe_db(d.get("target_rms"), -18.0)
    post_pk = _safe_db(d.get("post_peak_db"), _safe_db(d.get("detected_peak_db")) + result.gain_db)
    post_rms = _safe_db(d.get("post_rms_db"), _safe_db(d.get("detected_rms_db")) + result.gain_db)
    unrel_g = _safe_db(d.get("gain_db_before_outlier_relax"), result.gain_db - relaxed)
    if bool(d.get("group_limited", False)):
        if math.isfinite(post_pk) and post_pk > tgt_peak + 0.05:
            pk_note = (
                f'<span style="color:#ffaa00; font-weight:600;">'
                f'Relaxed +{relaxed:.1f} dB ({post_pk - tgt_peak:.1f} dB above ceiling)</span>'
            )
        else:
            pk_note = f'<span style="color:{metadata};">{_fmt_delta_note(tgt_peak, post_pk, "ceiling")}</span>'
        rms_note = (
            f'<span style="color:{metadata};">Group-limited &middot; '
            f'<span style="color:#ffaa00; font-weight:600;">Relaxed +{relaxed:.1f} dB</span> '
            f'({_fmt_rel_db(unrel_g)} &rarr; {_fmt_rel_db(result.gain_db)} dB) &middot; '
            f'{_fmt_delta_note(tgt_rms, post_rms, "target")}</span>'
        )
        return pk_note, rms_note
    if governing == "RMS":
        pk_note = f'<span style="color:{metadata};">{_fmt_delta_note(tgt_peak, post_pk, "ceiling")}</span>'
        above_rms = max(0.0, post_rms - tgt_rms) if math.isfinite(post_rms) else relaxed
        if above_rms > 0.05:
            rms_note = (
                f'<span style="color:#ffaa00; font-weight:600;">'
                f'Relaxed +{relaxed:.1f} dB ({above_rms:.1f} dB above target)</span>'
            )
        else:
            rms_note = (
                f'<span style="color:#ffaa00; font-weight:600;">Relaxed +{relaxed:.1f} dB</span> '
                f'<span style="color:{metadata};">({_fmt_delta_note(tgt_rms, post_rms, "target")})</span>'
            )
        return pk_note, rms_note
    above_pk = max(0.0, post_pk - tgt_peak) if math.isfinite(post_pk) else relaxed
    if above_pk > 0.05:
        pk_note = (
            f'<span style="color:#ffaa00; font-weight:600;">'
            f'Relaxed +{relaxed:.1f} dB ({above_pk:.1f} dB above ceiling)</span>'
        )
    else:
        pk_note = (
            f'<span style="color:#ffaa00; font-weight:600;">Relaxed +{relaxed:.1f} dB</span> '
            f'<span style="color:{metadata};">({_fmt_delta_note(tgt_peak, post_pk, "ceiling")})</span>'
        )
    rms_lim = tgt_rms + 3.0
    if math.isfinite(post_rms) and post_rms <= rms_lim + 0.05:
        rms_note = (
            f'<span style="color:#44cc44;">Within headroom '
            f'(post {_fmt_abs_db(post_rms, rms_off)} &le; {_fmt_abs_db(rms_lim, rms_off)} dBFS)</span>'
        )
    else:
        rms_note = f'<span style="color:{metadata};">{_fmt_delta_note(tgt_rms, post_rms, "target", verb="Lands")}</span>'
    return pk_note, rms_note


def _result_cell_notes(
    result: ProcessorResult,
    d: dict[str, Any],
    mode: str,
    governing: str,
    type_color: str,
    metadata: str,
    *,
    rms_off: float = 0.0,
) -> tuple[str, str]:
    tgt_peak = _safe_db(d.get("target_peak"), -6.0)
    tgt_rms = _safe_db(d.get("target_rms"), -18.0)
    det_pk = _safe_db(d.get("detected_peak_db"))
    det_rms = _safe_db(d.get("detected_rms_db"))
    post_pk = _safe_db(d.get("post_peak_db"), det_pk + result.gain_db)
    post_rms = _safe_db(d.get("post_rms_db"), det_rms + result.gain_db)
    post_tp = _safe_db(d.get("post_true_peak_db"), float("nan"))
    post_tp_opt = post_tp if math.isfinite(post_tp) else None
    warn = str(d.get("peak_warning_level", "none"))
    clamped = bool(d.get("boost_clamped", False))
    max_g = _safe_db(d.get("max_gain_db"), 24.0)
    relaxed = _safe_db(d.get("outlier_relaxed_db"), 0.0)

    if relaxed >= 0.05 and warn not in ("red", "amber"):
        return _relaxed_result_notes(result, d, governing, rms_off, metadata)
    if bool(d.get("group_limited", False)):
        pk_note = (
            _fmt_peak_warn_cell(post_pk, post_tp_opt, warn)
            if warn in ("red", "amber")
            else f'<span style="color:{metadata};">{_fmt_delta_note(tgt_peak, post_pk, "ceiling")}</span>'
        )
        rms_note = f'<span style="color:{metadata};">Group-limited &middot; {_fmt_delta_note(tgt_rms, post_rms, "target")}</span>'
        return pk_note, rms_note
    if mode == "RMS":
        pk_note = (
            _fmt_peak_warn_cell(post_pk, post_tp_opt, warn)
            if warn in ("red", "amber")
            else f'<span style="color:{metadata};">Ceiling bypassed</span>'
        )
        rms_txt = f"Clamped (+{max_g:.1f} dB max)" if clamped else "Governs"
        return pk_note, f'<span style="color:{type_color}; font-weight:600;">{rms_txt}</span>'
    if governing == "Peak":
        pk_note = (
            _fmt_peak_warn_cell(post_pk, post_tp_opt, warn)
            if warn in ("red", "amber")
            else f'<span style="color:{type_color}; font-weight:600;">'
                 f'{f"Clamped (+{max_g:.1f} dB max)" if clamped else "Governs"}</span>'
        )
        rms_note = f'<span style="color:{metadata};">{_fmt_delta_note(tgt_rms, post_rms, "target", verb="Lands")}</span>'
        return pk_note, rms_note
    pk_note = (
        _fmt_peak_warn_cell(post_pk, post_tp_opt, warn)
        if warn in ("red", "amber")
        else f'<span style="color:{metadata};">{_fmt_delta_note(tgt_peak, post_pk, "ceiling")}</span>'
    )
    rms_txt = f"Clamped (+{max_g:.1f} dB max)" if clamped else "Governs"
    return pk_note, f'<span style="color:{type_color}; font-weight:600;">{rms_txt}</span>'


def _build_relaxed_true_peak_row(
    result: ProcessorResult,
    d: dict[str, Any],
    metadata: str,
) -> tuple[str, tuple[str, str, str], bool, str]:
    src_tp = _safe_db(d.get("source_true_peak_db"), float("nan"))
    post_tp = _safe_db(d.get("post_true_peak_db"), float("nan"))
    if math.isfinite(src_tp) and not math.isfinite(post_tp):
        post_tp = src_tp + result.gain_db
    if math.isfinite(src_tp) and math.isfinite(post_tp):
        det_str = f"{_fmt_abs_db(src_tp, 0.0, plus_sign=(src_tp > 0.0))} dBTP"
        ok = post_tp <= -1.0 + 0.05
        col = "#44cc44" if ok else "#ffaa00"
        mark = " &#10003;" if ok else ""
        note = (
            f'<span style="color:{col};">Verified '
            f'{_fmt_abs_db(post_tp, 0.0, plus_sign=(post_tp > 0.0))} dBTP &le; &minus;1.0 dBTP{mark}</span>'
        )
        return ("True Peak", (det_str, "&le; &minus;1.0 dBTP", f"{_fmt_rel_db(result.gain_db)} dB applied"), False, note)
    return (
        "True Peak",
        ("&mdash;", "&le; &minus;5.5 dBFS", f"{_fmt_rel_db(result.gain_db)} dB applied"),
        False,
        f'<span style="color:{metadata};">Fail-closed sample cap (&le; &minus;5.5 dBFS)</span>',
    )


def _build_result_table_html(
    result: ProcessorResult,
    d: dict[str, Any],
    rms_off: float,
    mode: str,
    governing: str,
    type_color: str,
    metadata: str,
    *,
    compact: bool,
    narrow: bool,
) -> str:
    tgt_peak = _safe_db(d.get("target_peak"), -6.0)
    tgt_rms = _safe_db(d.get("target_rms"), -18.0)
    anchor_label = str(d.get("rms_anchor_label", "p95"))
    rms_metric = f"RMS ({anchor_label})" if anchor_label else "RMS"
    relaxed = _safe_db(d.get("outlier_relaxed_db"), 0.0)
    peak_active = governing == "Peak" and not d.get("group_limited")
    rms_active = governing == "RMS" and not d.get("group_limited")
    pk_note, rms_note = _result_cell_notes(
        result, d, mode, governing, type_color, metadata, rms_off=rms_off,
    )
    unrel_g = _safe_db(d.get("gain_db_before_outlier_relax"), result.gain_db - relaxed)
    applied_arrow = f"{_fmt_rel_db(unrel_g)} dB &rarr; {_fmt_rel_db(result.gain_db)} dB"
    pk_gain_txt = (
        applied_arrow if (relaxed >= 0.05 and peak_active)
        else f"{_fmt_rel_db(_safe_db(d.get('gain_for_peak'), 0.0))} dB"
    )
    rms_gain_txt = (
        applied_arrow if (relaxed >= 0.05 and rms_active)
        else f"{_fmt_rel_db(_safe_db(d.get('gain_for_rms'), 0.0))} dB"
    )
    det_pk = _safe_db(d.get("detected_peak_db"))
    # AES17 offset applies ONLY to RMS readouts/targets; sample peaks stay unshifted.
    peak_values = (
        f"{_fmt_abs_db(det_pk, 0.0, plus_sign=(math.isfinite(det_pk) and det_pk > 0.0))} dBFS",
        f"{_fmt_abs_db(tgt_peak, 0.0)} dBFS",
        pk_gain_txt,
    )
    rms_values = (
        f"{_fmt_abs_db(_safe_db(d.get('detected_rms_db')), rms_off)} dBFS",
        f"{_fmt_abs_db(tgt_rms, rms_off)} dBFS",
        rms_gain_txt,
    )
    rows: list[tuple[str, tuple[str, str, str], bool, str]] = [
        ("Peak", peak_values, peak_active, pk_note),
        (rms_metric, rms_values, rms_active, rms_note),
    ]
    if relaxed >= 0.05:
        rows.append(_build_relaxed_true_peak_row(result, d, metadata))
    return _render_comparison_table(rows, compact=compact, narrow=narrow)


def _build_fader_balance_html(
    result: ProcessorResult,
    d: dict[str, Any],
    metadata: str,
    *,
    show_balance_toggle: bool,
) -> str:
    rebalance = _safe_db(d.get("fader_rebalance_shift"), 0.0)
    if d.get("balance_ignored"):
        toggle = (
            ' &middot; Switch: '
            '<a href="gain_staging:preserve_mix" style="color:#4499ff; text-decoration:none;">Preserve Mix</a>'
            ' &middot; '
            '<a href="gain_staging:off" style="color:#4499ff; text-decoration:none;">Off</a>'
            if show_balance_toggle else ""
        )
        return (
            f'<div style="margin-top:6px; color:{metadata};">'
            f'Gain Staging: Unity (0.0 dB faders &mdash; incoming mix balance ignored){toggle}</div>'
        )
    reb_mode = str(d.get("rebalance_mode") or "").upper()
    mode_tag = f" ({reb_mode})" if reb_mode in ("P100", "P95", "P90") else ""
    is_outlier = bool(d.get("rebalance_outlier", False))
    relaxed = _safe_db(d.get("outlier_relaxed_db"), 0.0)
    outlier_frag = (
        f" &middot; Outlier peak relaxed +{relaxed:.1f} dB" if relaxed >= 0.05
        else (" &middot; Outlier" if is_outlier else "")
    )
    outlier_link = (
        f' &middot; <a href="outlier:toggle" style="color:#4499ff; text-decoration:none;">'
        f'{"Pin to bulk" if is_outlier else "Mark as outlier"}</a>'
        if (show_balance_toggle and reb_mode in ("P100", "P95", "P90")) else ""
    )
    toggle = (
        ' &middot; Switch: '
        '<a href="gain_staging:unity" style="color:#4499ff; text-decoration:none;">Unity</a>'
        ' &middot; '
        '<a href="gain_staging:off" style="color:#4499ff; text-decoration:none;">Off</a>'
        if show_balance_toggle else ""
    )
    ph_extra = _safe_db(d.get("post_headroom_extra_shift_db"), 0.0)
    ph_clamped = bool(d.get("post_headroom_clamped", False))
    ph_cap = _safe_db(d.get("post_max_peak_db"), -1.0)
    ph_drv = str(d.get("post_headroom_driver") or "")
    ph_frag = ""
    if ph_clamped:
        ph_frag = f" &middot; Post-fader headroom (&le; {ph_cap:+.1f} dBFS): rail-limited"
    elif ph_extra <= -0.05:
        drv_s = f" ({html.escape(ph_drv)})" if ph_drv else ""
        ph_frag = (
            f" &middot; Post-fader headroom (&le; {ph_cap:+.1f} dBFS): "
            f"{_fmt_rel_db(ph_extra)} dB{drv_s}"
        )
    if rebalance != 0.0:
        fader_off = _safe_db(d.get("fader_offset"), 0.0)
        return (
            f'<div style="margin-top:6px; color:{metadata};">'
            f'Fader rebalanced{mode_tag}: {_fmt_rel_db(rebalance)} dB shift'
            f' &rarr; fader offset {_fmt_rel_db(fader_off)} dB{ph_frag}{outlier_frag}{outlier_link}{toggle}</div>'
        )
    if show_balance_toggle or outlier_frag or ph_frag:
        fader_off = _safe_db(d.get("fader_offset"), -result.gain_db)
        return (
            f'<div style="margin-top:6px; color:{metadata};">'
            f'Gain Staging: Preserve Mix{mode_tag} (offset {_fmt_rel_db(fader_off)} dB)'
            f'{ph_frag}{outlier_frag}{outlier_link}{toggle}</div>'
        )
    return ""


def _build_warning_html(d: dict[str, Any]) -> str:
    warn = str(d.get("peak_warning_level", "none"))
    post_pk = _safe_db(d.get("post_peak_db"))
    post_tp = _safe_db(d.get("post_true_peak_db"), float("nan"))
    tp_frag = f" ({_fmt_abs_db(post_tp, 0.0, plus_sign=True)} dBTP)" if math.isfinite(post_tp) else ""
    if warn == "red":
        if math.isfinite(post_pk) and post_pk > 0.0:
            return (
                f'<div style="margin-top:6px; color:#ff4444; font-weight:600;">'
                f'&#9888; Peak reaches {_fmt_abs_db(post_pk, 0.0, plus_sign=True)} dBFS{tp_frag} '
                f'&mdash; over 0 dBFS into first insert; Prepare to fixed-point PCM would clip.</div>'
            )
        return (
            f'<div style="margin-top:6px; color:#ff4444; font-weight:600;">'
            f'&#9888; True peak reaches {_fmt_abs_db(post_tp, 0.0, plus_sign=True)} dBTP '
            f'(sample peak {_fmt_abs_db(post_pk, 0.0)} dBFS) '
            f'&mdash; inter-sample over (&gt; 0 dBTP) into oversampled inserts or DAC reconstruction.</div>'
        )
    if warn == "amber":
        return (
            f'<div style="margin-top:6px; color:#ffaa00;">'
            f'&#9888; Peak reaches {_fmt_abs_db(post_pk, 0.0)} dBFS{tp_frag} '
            f'(&gt; &minus;1.0 dBFS/dBTP headroom notice).</div>'
        )
    return ""


def _build_detail_extras_html(
    result: ProcessorResult,
    d: dict[str, Any],
    rms_off: float,
    metadata: str,
    *,
    track: Any = None,
    verbose: bool = False,
    show_balance_toggle: bool = False,
    include_samples: bool = False,
) -> str:
    parts: list[str] = []
    warn = str(d.get("peak_warning_level", "none"))
    if warn not in ("red", "amber") and d.get("true_peak_unverified"):
        post_pk = _safe_db(d.get("post_peak_db"))
        parts.append(
            f'<div style="margin-top:6px; color:{metadata};">'
            f'True peak check pending audio load (sample peak {_fmt_abs_db(post_pk, 0.0)} dBFS).</div>'
        )
    pk_sample = d.get("governing_peak_sample")
    pk_time = _format_peak_timestamp(d.get("governing_peak_time_s"))
    next_pk = _safe_db(d.get("next_peak_db"), float("nan"))
    next_str = f"{_fmt_abs_db(next_pk, 0.0)} dBFS" if math.isfinite(next_pk) else "&mdash;"
    total_samples = int(getattr(track, "total_samples", 0) or 0) if (include_samples and track is not None) else 0
    sample_frag = f" &middot; {total_samples:,} samples" if total_samples > 0 else ""
    if pk_sample is not None:
        parts.append(
            f'<div style="margin-top:6px; color:{metadata};">'
            f'Peak at <a href="peak:{int(pk_sample)}" style="color:#4499ff;">{pk_time}</a>'
            f' &middot; next {next_str} (&plusmn;{int(d.get("next_peak_exclusion_ms", NEXT_PEAK_EXCLUSION_MS))} ms)'
            f'{sample_frag}</div>'
        )
    elif sample_frag:
        parts.append(f'<div style="margin-top:6px; color:{metadata};">{total_samples:,} samples</div>')

    fader_html = _build_fader_balance_html(result, d, metadata, show_balance_toggle=show_balance_toggle)
    if fader_html:
        parts.append(fader_html)
    if verbose:
        parts.append(_render_verbose_metrics(d, rms_off, metadata))
    return "".join(parts)


def _build_extras_html(
    result: ProcessorResult,
    d: dict[str, Any],
    rms_off: float,
    metadata: str,
    *,
    verbose: bool,
    show_balance_toggle: bool = False,
) -> str:
    warn_html = _build_warning_html(d)
    detail_html = _build_detail_extras_html(
        result, d, rms_off, metadata,
        verbose=verbose, show_balance_toggle=show_balance_toggle,
    )
    return warn_html + detail_html


def _render_narrow_rows(
    rows: list[tuple[str, tuple[str, str, str], bool, str]],
    head: str,
    cell: str,
    text: str,
    metadata: str,
) -> tuple[str, str, str]:
    header = f'<td style="{head}">Measure<br>Detected &rarr; Target &middot; Gain</td>'
    body = ""
    for metric, values, active, row_note in rows:
        weight = " font-weight:bold;" if active else ""
        det, tgt, gain = (f"<nobr>{value}</nobr>" for value in values)
        body += (
            f'<tr><td style="{cell}"><span style="color:{metadata};">{metric}</span>'
            + (f"<br>{row_note}" if row_note else "")
            + f'<br><span style="color:{text};{weight}">'
            f'{det} &rarr; {tgt} &middot; {gain}</span></td></tr>'
        )
    return 'width="100%" ', header, body


def _render_comparison_table(
    rows: list[tuple[str, tuple[str, str, str], bool, str]],
    *,
    compact: bool,
    narrow: bool,
) -> str:
    surface, separator = "#2d2d2d", "#3a3a3a"
    text, metadata = "#dddddd", "#aaaaaa"
    hpad = 6 if narrow else 12
    head = (
        f'padding:4px {hpad}px; background-color:{surface}; color:{text};'
        f' border-bottom:1px solid {separator};'
    )
    cell = f'padding:4px {hpad}px; border-bottom:1px solid {separator};'

    def value_cells(values: tuple[str, str, str], active: bool, width_attrs: tuple[str, ...]) -> str:
        weight = " font-weight:bold;" if active else ""
        return "".join(
            f'<td{w} style="{cell} white-space:nowrap; color:{text};{weight}">{v}</td>'
            for v, w in zip(values, width_attrs)
        )

    if narrow:
        table_attrs, header, body = _render_narrow_rows(rows, head, cell, text, metadata)
    elif compact:
        c_widths = (' width="30%"', ' width="24%"', ' width="24%"', ' width="22%"')
        header = "".join(
            f'<td{w} style="{head}">{label}</td>'
            for label, w in zip(("Measure", "Detected", "Target", "Gain"), c_widths)
        )
        body = "".join(
            f'<tr><td{c_widths[0]} style="{cell} color:{metadata};">'
            f'{metric}{f"<br>{row_note}" if row_note else ""}</td>'
            + value_cells(values, active, c_widths[1:]) + '</tr>'
            for metric, values, active, row_note in rows
        )
        table_attrs = 'width="100%" '
    else:
        w_widths = (' width="112"', ' width="104"', ' width="104"', ' width="88"', ' width="160"')
        header = "".join(
            f'<td{w} style="{head}">{label}</td>'
            for label, w in zip(("Measure", "Detected", "Target", "Gain", "Result"), w_widths)
        )
        body = "".join(
            f'<tr><td{w_widths[0]} style="{cell} color:{metadata};">{metric}</td>'
            + value_cells(values, active, w_widths[1:4])
            + f'<td{w_widths[4]} style="{cell} white-space:nowrap;">{row_note or "&nbsp;"}</td></tr>'
            for metric, values, active, row_note in rows
        )
        table_attrs = ""

    return (
        f'<table {table_attrs}cellpadding="0" cellspacing="0"'
        f' style="margin-top:8px; border-collapse:collapse;">'
        f'<tr>{header}</tr>{body}</table>'
    )


def _render_verbose_metrics(d: dict[str, Any], rms_off: float, metadata: str) -> str:
    items: list[str] = []
    crest = _safe_db(d.get("effective_crest_db"), float("nan"))
    if math.isfinite(crest):
        items.append(f"Effective crest {crest:.1f} dB")
    eff_win = d.get("effective_window_ms")
    if eff_win is not None:
        ew = float(eff_win)
        ew_txt = f"{ew:.1f}" if ew < 10.0 else f"{ew:.0f}"
        items.append(f"Window {ew_txt} ms unweighted ({html.escape(str(d.get('stereo_mode', 'avg')))})")
    if rms_off != 0.0:
        items.append("AES17 RMS (+3.01 dB, peaks unshifted)")
    if not items:
        return ""
    return f'<div style="margin-top:6px; color:{metadata};">{" &middot; ".join(items)}</div>'
