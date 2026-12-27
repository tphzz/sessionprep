"""Phase 3: Strict phase-sensitive groups, Dry Null residuals, stem-print tap guards, and export readback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

import numpy as np

from ..fader_taper import (
    DRY_OUTPUT_TRUE_PEAK_CAP_DBTP,
    STEM_PRINT_PEAK_CAP_DB,
    TRUE_PEAK_METER_L1_BOUND_DB,
)
from .models import SignalFlowNode

_SAFETY_EPS_DB = 1e-9

VerificationBoundary = Literal["plan", "serialized", "imported_readback"]
TapPoint = Literal["pre_fader", "post_fader"]
CONTRIBUTION_CONVENTION_INDIVIDUAL_PATHS = "individual_routed_paths_before_cancellation"


@dataclass(frozen=True, slots=True)
class DryNullLimits:
    """Explicit user-configured residual limits (at least one required for strict verification)."""

    max_residual_peak_db: float | None = None
    max_residual_rms_db: float | None = None
    max_relative_energy_db: float | None = None

    @property
    def has_configured_limit(self) -> bool:
        return any(
            v is not None and math.isfinite(float(v))
            for v in (self.max_residual_peak_db, self.max_residual_rms_db, self.max_relative_energy_db)
        )


@dataclass(frozen=True, slots=True)
class StrictPhaseGroupSpec:
    """Strict phase-sensitive group contract (independent of ``fader_strict_bus_relaxation``)."""

    group_id: str
    members: tuple[str, ...]
    comparison_tap: str
    limits: DryNullLimits
    contribution_convention: str = CONTRIBUTION_CONVENTION_INDIVIDUAL_PATHS


@dataclass(frozen=True, slots=True)
class DryNullResult:
    """Measured gain-compensated Dry Null residual and strict verification verdict."""

    group_id: str
    comparison_tap: str
    members: tuple[str, ...]
    compensation_db: float
    actual_shift_db: float | None
    path_spread_db: float | None
    exact_path_alignment: bool
    aligned_frames: int
    channels: int
    contribution_convention: str
    residual_peak_linear: float
    residual_peak_db: float | None
    residual_rms_linear: float
    residual_rms_db: float | None
    reference_contrib_energy: float
    relative_energy_db: float | None
    relative_energy_available: bool
    exact_null: bool
    limits: DryNullLimits
    status: str  # "passed" | "failed" | "incomplete"
    failure_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StemPrintTapSpec:
    """Pre-fader or post-fader integer stem-print tap guard specification."""

    node_name: str
    tap_point: TapPoint = "post_fader"
    peak_limit_db: float = STEM_PRINT_PEAK_CAP_DB
    true_peak_limit_dbtp: float | None = DRY_OUTPUT_TRUE_PEAK_CAP_DBTP


@dataclass(frozen=True, slots=True)
class StemPrintTapResult:
    """Verification result for one pre-fader or post-fader integer stem-print tap."""

    node_name: str
    tap_point: str
    peak_limit_db: float
    true_peak_limit_dbtp: float | None
    measured_peak_db: float | None
    measured_true_peak_db: float | None
    true_peak_verified: bool
    passed: bool
    status: str  # "passed" | "failed" | "true_peak_unverified" | "unavailable"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReadbackControlDiff:
    """Comparison of one planned control value against its serialized/readback value."""

    node_name: str
    control_kind: str  # "fader" | "clip_gain" | "pre_gain" | "slot_a_trim"
    planned_db: float
    readback_db: float | None
    error_db: float | None
    within_tolerance: bool


@dataclass(frozen=True, slots=True)
class ExportReadbackReport:
    """Verification report across an explicit evidence boundary (plan / serialized / imported_readback)."""

    daw_mode: str
    verification_boundary: VerificationBoundary
    artifact_path: str
    passed: bool
    max_error_db: float
    tolerance_db: float
    checked_controls: int
    mismatches: tuple[ReadbackControlDiff, ...] = ()
    missing_nodes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_2d_f64(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a.reshape(-1, 1) if a.ndim == 1 else a


class StatefulDryNullAccumulator:
    """Streaming O(1)-memory accumulator for gain-compensated Dry Null residuals (§2.11)."""

    def __init__(self, compensation_db: float) -> None:
        self._phi_db = float(compensation_db)
        self._inv_gain = float(10.0 ** (-self._phi_db / 20.0))
        self._res_peak = 0.0
        self._res_energy = 0.0
        self._ref_contrib_energy = 0.0
        self._frames = 0
        self._channels = 0
        self._has_non_finite = False
        self._coherent_mismatch = False

    def mark_non_finite(self) -> None:
        """Flag non-finite samples encountered during streaming tap evaluation."""
        self._has_non_finite = True

    def push(
        self,
        actual_block: np.ndarray,
        reference_contributions: Sequence[np.ndarray],
        *,
        expected_reference_block: np.ndarray | None = None,
    ) -> None:
        """Accumulate one aligned audio block without retaining full-length signals."""
        act = _as_2d_f64(actual_block)
        if act.size == 0:
            return
        if not np.all(np.isfinite(act)):
            self._has_non_finite = True
            return
        n_frames, n_ch = act.shape
        self._frames += n_frames
        self._channels = max(self._channels, n_ch)

        ref_sum = np.zeros_like(act, dtype=np.float64)
        for contrib in reference_contributions:
            c2 = _as_2d_f64(contrib)
            if c2.shape != act.shape or not np.all(np.isfinite(c2)):
                self._has_non_finite = True
                return
            ref_sum += c2
            self._ref_contrib_energy += float(np.sum(np.square(c2, dtype=np.float64), dtype=np.float64))

        if expected_reference_block is not None:
            exp2 = _as_2d_f64(expected_reference_block)
            if exp2.shape != act.shape or not np.all(np.isfinite(exp2)):
                self._has_non_finite = True
                return
            ref_pk = float(np.max(np.abs(exp2))) if exp2.size else 0.0
            if float(np.max(np.abs(ref_sum - exp2))) > 1e-9 * max(1.0, ref_pk):
                self._coherent_mismatch = True

        err = self._inv_gain * act - ref_sum
        pk = float(np.max(np.abs(err)))
        if pk > self._res_peak:
            self._res_peak = pk
        self._res_energy += float(np.sum(np.square(err, dtype=np.float64), dtype=np.float64))

    @staticmethod
    def _evaluate_limits(
        spec: StrictPhaseGroupSpec,
        *,
        exact_path_alignment: bool,
        path_spread_db: float | None,
        res_pk_db: float | None,
        res_rms_db: float | None,
        rel_avail: bool,
        rel_db: float | None,
    ) -> tuple[bool, bool, list[str]]:
        reasons: list[str] = []
        failed, incomplete = False, False
        if not exact_path_alignment:
            failed = True
            spread_s = f" (spread {path_spread_db:.3f} dB)" if path_spread_db is not None else ""
            reasons.append(f"Strict group '{spec.group_id}' failed exact path alignment{spread_s}")
        lim = spec.limits
        if lim.max_residual_peak_db is not None and res_pk_db is not None and res_pk_db > lim.max_residual_peak_db + 1e-9:
            failed = True
            reasons.append(f"Residual peak {res_pk_db:+.2f} dBFS exceeds limit {lim.max_residual_peak_db:+.2f} dBFS")
        if lim.max_residual_rms_db is not None and res_rms_db is not None and res_rms_db > lim.max_residual_rms_db + 1e-9:
            failed = True
            reasons.append(f"Residual RMS {res_rms_db:+.2f} dBFS exceeds limit {lim.max_residual_rms_db:+.2f} dBFS")
        if lim.max_relative_energy_db is not None:
            if not rel_avail:
                incomplete = True
                reasons.append("Zero reference contribution energy — relative residual energy unavailable")
            elif rel_db is not None and rel_db > lim.max_relative_energy_db + 1e-9:
                failed = True
                reasons.append(f"Relative residual energy {rel_db:+.2f} dB exceeds limit {lim.max_relative_energy_db:+.2f} dB")
        return failed, incomplete, reasons

    def finalize(
        self,
        spec: StrictPhaseGroupSpec,
        *,
        exact_path_alignment: bool,
        actual_shift_db: float | None = None,
        path_spread_db: float | None = None,
    ) -> DryNullResult:
        """Produce the final strict-group Dry Null measurement and limit verdict."""
        reasons: list[str] = []
        incomplete = False
        if not spec.comparison_tap.strip():
            incomplete = True
            reasons.append("Missing comparison tap for strict phase group")
        if len(spec.members) < 2:
            incomplete = True
            reasons.append("Strict phase group requires at least 2 members")
        if not spec.limits.has_configured_limit:
            incomplete = True
            reasons.append("No residual limit configured for strict phase group")
        if self._has_non_finite:
            reasons.append("Non-finite audio samples encountered during Dry Null measurement")
        elif self._coherent_mismatch or self._frames <= 0 or self._channels <= 0:
            incomplete = True
            reasons.append(
                "Coherent reference sum did not match expected reference"
                if self._coherent_mismatch
                else "Invalid or empty audio interval for Dry Null measurement"
            )

        denom_samples = max(1, self._frames * max(1, self._channels))
        res_rms_lin = math.sqrt(self._res_energy / float(denom_samples)) if self._frames > 0 else 0.0
        res_pk_db = float(20.0 * math.log10(self._res_peak)) if self._res_peak > 0.0 else None
        res_rms_db = float(20.0 * math.log10(res_rms_lin)) if res_rms_lin > 0.0 else None
        rel_avail = self._ref_contrib_energy > 0.0 and not self._has_non_finite and self._frames > 0
        exact_null = rel_avail and self._res_energy == 0.0 and self._res_peak == 0.0
        rel_db = float(10.0 * math.log10(self._res_energy / self._ref_contrib_energy)) if (rel_avail and self._res_energy > 0.0) else None

        failed, lim_incomp, lim_reasons = self._evaluate_limits(
            spec, exact_path_alignment=exact_path_alignment, path_spread_db=path_spread_db,
            res_pk_db=res_pk_db, res_rms_db=res_rms_db, rel_avail=rel_avail, rel_db=rel_db,
        )
        incomplete = incomplete or lim_incomp
        reasons.extend(lim_reasons)
        status = "failed" if self._has_non_finite else ("incomplete" if incomplete else ("failed" if failed else "passed"))
        return DryNullResult(
            group_id=spec.group_id, comparison_tap=spec.comparison_tap, members=tuple(sorted(spec.members)),
            compensation_db=round(self._phi_db, 4),
            actual_shift_db=round(actual_shift_db, 4) if actual_shift_db is not None else None,
            path_spread_db=round(path_spread_db, 6) if path_spread_db is not None else None,
            exact_path_alignment=bool(exact_path_alignment),
            aligned_frames=self._frames, channels=self._channels,
            contribution_convention=spec.contribution_convention,
            residual_peak_linear=self._res_peak,
            residual_peak_db=round(res_pk_db, 4) if res_pk_db is not None else None,
            residual_rms_linear=res_rms_lin,
            residual_rms_db=round(res_rms_db, 4) if res_rms_db is not None else None,
            reference_contrib_energy=self._ref_contrib_energy,
            relative_energy_db=round(rel_db, 4) if rel_db is not None else None,
            relative_energy_available=rel_avail, exact_null=exact_null, limits=spec.limits,
            status=status, failure_reasons=tuple(reasons),
        )


def compute_dry_null_residual(
    spec: StrictPhaseGroupSpec,
    actual_signal: np.ndarray,
    reference_contributions: Sequence[np.ndarray],
    *,
    compensation_db: float,
    exact_path_alignment: bool,
    actual_shift_db: float | None = None,
    path_spread_db: float | None = None,
    expected_reference_signal: np.ndarray | None = None,
) -> DryNullResult:
    """Compute gain-compensated Dry Null residual e[n,c] = 10^(-Phi/20)*s_act - s_ref."""
    acc = StatefulDryNullAccumulator(compensation_db)
    acc.push(actual_signal, reference_contributions, expected_reference_block=expected_reference_signal)
    return acc.finalize(
        spec,
        exact_path_alignment=exact_path_alignment,
        actual_shift_db=actual_shift_db,
        path_spread_db=path_spread_db,
    )


def _node_field(node: SignalFlowNode | Mapping[str, Any], key: str) -> Any:
    return node.get(key) if isinstance(node, Mapping) else getattr(node, key, None)


def _finite_opt(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        fv = float(raw)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _resolve_tap_levels(
    node: SignalFlowNode | Mapping[str, Any],
    is_pre: bool,
    measured_peaks: tuple[float | None, float | None, float | None, float | None],
) -> tuple[float | None, float | None]:
    pre_pk, post_pk, pre_tp, post_tp = measured_peaks
    pk_db = _finite_opt(pre_pk if is_pre else post_pk)
    if pk_db is None:
        pk_db = _finite_opt(_node_field(node, "pre_fader_peak_db" if is_pre else "post_fader_peak_db"))
    if is_pre:
        tp_db = _finite_opt(pre_tp)
        if tp_db is None:
            tp_db = _finite_opt(_node_field(node, "pre_fader_true_peak_db"))
        if tp_db is None and _node_field(node, "true_peak_verified"):
            tp_db = _finite_opt(_node_field(node, "true_peak_db"))
        return pk_db, tp_db
    tp_db = _finite_opt(post_tp)
    if tp_db is None:
        tp_db = _finite_opt(_node_field(node, "post_fader_true_peak_db"))
    if tp_db is None and _node_field(node, "true_peak_verified"):
        base_tp = _finite_opt(_node_field(node, "true_peak_db"))
        if base_tp is not None:
            is_already_post = bool(_node_field(node, "is_terminal") or str(_node_field(node, "track_type") or "") == "Master")
            fdr = _finite_opt(_node_field(node, "recommended_fader_db")) or 0.0
            vca = _finite_opt(_node_field(node, "vca_offset_db")) or 0.0
            tp_db = base_tp if is_already_post else (base_tp + fdr + vca)
    return pk_db, tp_db


def evaluate_stem_print_tap(
    node: SignalFlowNode | Mapping[str, Any],
    spec: StemPrintTapSpec,
    *,
    measured_pre_fader_peak_db: float | None = None,
    measured_post_fader_peak_db: float | None = None,
    measured_pre_fader_tp_db: float | None = None,
    measured_post_fader_tp_db: float | None = None,
) -> StemPrintTapResult:
    """Evaluate a pre-fader or post-fader integer stem-print tap independently on exact float64 levels."""
    pk_db, tp_db = _resolve_tap_levels(
        node,
        spec.tap_point == "pre_fader",
        (measured_pre_fader_peak_db, measured_post_fader_peak_db, measured_pre_fader_tp_db, measured_post_fader_tp_db),
    )
    tp_lim = spec.true_peak_limit_dbtp if spec.true_peak_limit_dbtp is not None else DRY_OUTPUT_TRUE_PEAK_CAP_DBTP
    tp_ver = bool(tp_db is not None or (pk_db is not None and (pk_db + TRUE_PEAK_METER_L1_BOUND_DB) < tp_lim))

    if pk_db is None:
        if bool(_node_field(node, "is_cancellation_silent")):
            return StemPrintTapResult(
                spec.node_name, spec.tap_point, spec.peak_limit_db, spec.true_peak_limit_dbtp,
                None, None, True, True, "passed", "Cancellation-silent print tap (0 residual)",
            )
        return StemPrintTapResult(
            spec.node_name, spec.tap_point, spec.peak_limit_db, spec.true_peak_limit_dbtp,
            None, None, False, False, "unavailable",
            f"No measured level at {spec.tap_point} tap on {spec.node_name}",
        )

    if pk_db > spec.peak_limit_db + _SAFETY_EPS_DB:
        return StemPrintTapResult(
            spec.node_name, spec.tap_point, spec.peak_limit_db, spec.true_peak_limit_dbtp,
            round(pk_db, 2), round(tp_db, 2) if tp_db is not None else None, tp_ver, False, "failed",
            f"{spec.tap_point} print on {spec.node_name} reaches {pk_db:+.2f} dBFS (limit {spec.peak_limit_db:+.2f} dBFS)",
        )
    if spec.true_peak_limit_dbtp is not None:
        if tp_db is not None and tp_db > spec.true_peak_limit_dbtp + _SAFETY_EPS_DB:
            return StemPrintTapResult(
                spec.node_name, spec.tap_point, spec.peak_limit_db, spec.true_peak_limit_dbtp,
                round(pk_db, 2), round(tp_db, 2), True, False, "failed",
                f"{spec.tap_point} print on {spec.node_name} reaches {tp_db:+.2f} dBTP (limit {spec.true_peak_limit_dbtp:+.2f} dBTP)",
            )
        if not tp_ver:
            return StemPrintTapResult(
                spec.node_name, spec.tap_point, spec.peak_limit_db, spec.true_peak_limit_dbtp,
                round(pk_db, 2), None, False, False, "true_peak_unverified",
                f"True Peak unverified on {spec.tap_point} print tap {spec.node_name} ({pk_db:+.2f} dBFS)",
            )
    return StemPrintTapResult(
        spec.node_name, spec.tap_point, spec.peak_limit_db, spec.true_peak_limit_dbtp,
        round(pk_db, 2), round(tp_db, 2) if tp_db is not None else None, tp_ver, True, "passed",
        f"{spec.tap_point} print on {spec.node_name} verified ({pk_db:+.2f} dBFS <= {spec.peak_limit_db:+.2f} dBFS)",
    )


def verify_serialized_controls(
    *,
    daw_mode: str,
    artifact_path: str,
    planned_faders: Mapping[str, float],
    readback_faders: Mapping[str, float],
    planned_trims: Mapping[str, float] | None = None,
    readback_trims: Mapping[str, float] | None = None,
    planned_clip_gains: Mapping[str, float] | None = None,
    readback_clip_gains: Mapping[str, float] | None = None,
    boundary: VerificationBoundary = "serialized",
    tolerance_db: float = 0.15,
) -> ExportReadbackReport:
    """Compare planned controls against readback values extracted from a serialized DAW artifact."""
    mismatches: list[ReadbackControlDiff] = []
    missing: list[str] = []
    checked = 0
    max_err = 0.0
    tol = max(0.01, float(tolerance_db))

    def _compare(kind: str, planned: Mapping[str, float], actual: Mapping[str, float]) -> None:
        nonlocal checked, max_err
        actual_lc = {str(k).lower(): float(v) for k, v in actual.items() if math.isfinite(float(v))}
        for name, p_val in sorted(planned.items()):
            if not math.isfinite(float(p_val)):
                continue
            checked += 1
            a_val = actual_lc.get(str(name).lower())
            if a_val is None:
                missing.append(f"{name}:{kind}")
                mismatches.append(ReadbackControlDiff(name, kind, round(float(p_val), 2), None, None, False))
                continue
            err = abs(a_val - float(p_val))
            if err > max_err:
                max_err = err
            if err > tol + 1e-9:
                mismatches.append(ReadbackControlDiff(name, kind, round(float(p_val), 2), round(a_val, 2), round(err, 3), False))

    _compare("fader", planned_faders, readback_faders)
    if planned_trims:
        _compare("slot_a_trim", planned_trims, readback_trims or {})
    if planned_clip_gains:
        _compare("clip_gain", planned_clip_gains, readback_clip_gains or {})

    return ExportReadbackReport(
        daw_mode=daw_mode,
        verification_boundary=boundary,
        artifact_path=str(artifact_path),
        passed=(not mismatches and not missing),
        max_error_db=round(max_err, 4),
        tolerance_db=tol,
        checked_controls=checked,
        mismatches=tuple(mismatches),
        missing_nodes=tuple(missing),
    )
