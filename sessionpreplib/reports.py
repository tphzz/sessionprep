from __future__ import annotations

import json
import math
import os
from collections import Counter
from datetime import datetime
from typing import Any

import numpy as np

from .audio import INACTIVE_NORMALIZATION_CLASSIFICATIONS, format_duration
from .file_io import atomic_writer
from .models import GAIN_STAGING_OFF, GAIN_STAGING_PRESERVE_MIX, SessionContext
from .utils import protools_sort_key


def _report_db(value) -> float | None:
    return round(value, 2) if isinstance(value, (int, float)) and math.isfinite(value) else None


def format_boundary_settling(regions):
    """Present each affected channel and inclusive sample range at unity gain."""
    return [
        f"Boundary settling in previously silent audio · Ch {r['channel'] + 1} · "
        f"samples {r['start_sample']}–{r['end_sample']} · peak {r['peak_dbfs']:.1f} dBFS before gain"
        for r in regions
    ]


def _processing_outcomes(session: SessionContext) -> dict[str, dict[str, Any]]:
    """Report the last execution receipt separately from the current plan."""
    receipts = session.execution_receipts.executed_files or session.config.get("_executed_files", {})
    failures = dict(session.execution_receipts.execute_errors or session.config.get("_execute_errors", []))
    outcomes = {}
    for track in session.tracks:
        result = track.processor_results.get("bimodal_normalize")
        normalizing = (session.config.get("bimodal_normalize_enabled", True)
                       and result is not None and "bimodal_normalize" not in track.processor_skip
                       and result.classification not in INACTIVE_NORMALIZATION_CLASSIFICATIONS)
        error = failures.get(track.filename) or track._cache.get("repair_error")
        if track.status != "OK":
            error = error or track.status
        if normalizing and result is not None and result.error:
            error = error or result.error
        receipt = None if error else receipts.get(track.filename)
        evidence = receipt if receipt is not None else track.repair_measurements
        if not session.gain_staging_enabled:
            planned_gain = 0.0
        elif result is not None:
            planned_gain = result.gain_db if normalizing else 0.0
        else:
            planned_gain = track.manual_gain_db or 0.0
        outcomes[track.filename] = {
            "status": "failed" if error else "written" if receipt is not None else "planned",
            "error": error,
            "classification": result.classification if result else "Unknown",
            "mode": result.data.get("mode", "Auto") if result else "Unknown",
            "governing": result.data.get("governing") if result else None,
            "post_peak_db": _report_db(result.data.get("post_peak_db")) if result else None,
            "post_true_peak_db": _report_db(result.data.get("post_true_peak_db")) if result else None,
            "peak_warning_level": result.data.get("peak_warning_level", "none") if result else "none",
            "planned_repairs": track.repair_recipe.applied_ids(),
            "boundary_settling": evidence.get("boundary_settling", []),
            "applied_repairs": [p for p in receipt["applied_processors"]
                                if p in ("dc_remove", "low_cut", "ultrasonic")] if receipt else [],
            "planned_gain_db": _report_db(planned_gain),
            "gain_applied_db": _report_db(receipt["gain_db"]) if receipt else None,
            "fader_db": _report_db(receipt["fader_db"]) if receipt else None,
            "gain_individual_db": _report_db(result.data.get("gain_db_individual", planned_gain))
                                  if result else _report_db(planned_gain),
            "rebalance_outlier": bool(result.data.get("rebalance_outlier", False)) if result else False,
            "outlier_relaxed_db": _report_db(result.data.get("outlier_relaxed_db", 0.0)) if result else 0.0,
            "group": track.group,
        }
    return outcomes


def _report_group_lines(session: SessionContext, outcomes: dict[str, dict[str, Any]]) -> list[str]:
    grouped: dict[str, list[tuple[str, float | None]]] = {}
    for t in session.tracks:
        if t.group is not None:
            grouped.setdefault(t.group, []).append((t.filename, outcomes[t.filename]["gain_applied_db"]))
    if not grouped:
        return []
    lines = ["-" * 80, "TRACK GROUPS", "-" * 80, ""]
    for gid in sorted(grouped):
        members = grouped[gid]
        gains = {gain for _, gain in members}
        gain = next(iter(gains)) if len(gains) == 1 else None
        lines.append(f"{gid} | Group level {gain:+.2f} dB" if gain is not None else gid)
        lines.extend(f"  - {name}" for name in sorted((name for name, _ in members), key=protools_sort_key))
        lines.append("")
    return lines


def _report_fader_lines(session: SessionContext, outcomes: dict[str, dict[str, Any]]) -> list[str]:
    gs_mode = session.effective_gain_staging_mode()
    if gs_mode == GAIN_STAGING_OFF:
        heading = "FADER POSITIONS (Gain Staging: Off — 0.0 dB gain and faders)"
    elif gs_mode == GAIN_STAGING_PRESERVE_MIX:
        heading = "FADER POSITIONS (Set these in your DAW to restore original balance)"
    else:
        heading = "FADER POSITIONS (Unity 0.0 dB — incoming mix balance ignored)"
    lines = [
        "-" * 80,
        heading,
        "-" * 80, "",
        f"{'TRACK':<32} {'STATUS':<8} {'APPLIED GAIN':>12} {'FADER':>12}  TYPE / REPAIRS",
        "-" * 80,
    ]
    for t in session.tracks:
        outcome = outcomes[t.filename]
        gain, fader = outcome["gain_applied_db"], outcome["fader_db"]
        gain_str = f"{gain:+.2f} dB" if gain is not None else "—"
        fader_str = f"{fader:+.2f} dB" if fader is not None else "—"
        repairs = outcome["applied_repairs"] if outcome["status"] == "written" else outcome["planned_repairs"]
        tags = [outcome["classification"], *repairs]
        relaxed = outcome.get("outlier_relaxed_db") or 0.0
        if relaxed >= 0.05:
            tags.append(f"outlier +{relaxed:.1f} dB")
        elif outcome.get("rebalance_outlier"):
            tags.append("outlier")
        detail = ", ".join(tags)
        lines.append(f"{t.filename:<32} {outcome['status']:<8} {gain_str:>12} {fader_str:>12}  {detail}")
        lines.extend(f"  {warning}" for warning in format_boundary_settling(outcome["boundary_settling"]))
    return lines


def _report_tail_lines(session: SessionContext, config: dict[str, Any]) -> list[str]:
    rms_anchor = config.get("rms_anchor", "percentile")
    window = config.get("window", 400)
    rms_percentile = config.get("rms_percentile", 95.0)
    lines = [
        "", "-" * 80,
        "MOMENTARY RMS UPPER TAIL (Expected Windows Above Anchor)", "-" * 80,
        f"Default Anchor Mode: {rms_anchor} | Window: {window} ms"
        + (f" | Percentile: P{rms_percentile:g}" if rms_anchor == "percentile" else ""),
        f"Report Limit: {config.get('tail_max_regions', 20)} regions per file | "
        f"Min Exceed: {config.get('tail_min_exceed_db', 3.0)} dB | Hop: {config.get('tail_hop_ms', 10)} ms", "",
    ]
    measured = [
        (t, tail) for t in session.tracks
        if t.status == "OK" and (tail := t.detector_results.get("tail_exceedance")) and tail.applicable and not tail.error
    ]
    if not measured:
        return [*lines, "No applicable tail measurements. Tail reporting requires percentile anchoring.", ""]

    any_reported = False
    for t, tail_r in measured:
        regions = tail_r.data.get("tail_regions") or []
        if not regions:
            continue
        summary = tail_r.data.get("tail_summary") or {}
        norm = t.processor_results.get("bimodal_normalize")
        anchor_label = (
            tail_r.data.get("rms_anchor_label")
            or summary.get("anchor_label")
            or (norm.data.get("rms_anchor_label") if norm else None)
        )
        anchor_note = f" ({anchor_label})" if anchor_label else ""
        lines.extend([
            f"{t.filename}",
            f"  Anchor RMS: {summary.get('anchor_db', float('-inf')):.2f} dBFS{anchor_note}",
            f"  Tail Regions Reported: {int(summary.get('regions', 0))} | "
            f"Total Tail Duration: {summary.get('total_duration_sec', 0.0):.3f}s | "
            f"Max Exceed: +{summary.get('max_exceed_db', 0.0):.2f} dB",
        ])
        any_reported = True
        for i, reg in enumerate(regions, start=1):
            lines.append(
                f"  {i:>2}. {reg['start_time']} - {reg['end_time']} | "
                f"samples {reg['start_sample']}-{reg['end_sample'] - 1} | "
                f"max +{reg['max_exceed_db']:.2f} dB (RMS {reg['max_rms_db']:.2f} dBFS)"
            )
        lines.append("")
    if not any_reported:
        lines.extend(["No significant tail exceedances above threshold were found.", ""])
    return lines


def _report_overview_lines(session: SessionContext, outcomes: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "", "-" * 80, "FILE OVERVIEW", "-" * 80, "",
        f"{'TRACK':<25} {'SR(kHz)':>8} {'BIT':>8} {'DUR':>10}", "-" * 80,
    ]
    errors = []
    for t in session.tracks:
        if outcomes[t.filename]["error"]:
            errors.append((t.filename, outcomes[t.filename]["error"]))
        if t.status != "OK":
            continue
        lines.append(
            f"{t.filename[:23]:<25} {t.samplerate / 1000:>8.1f} {t.bitdepth:>8} "
            f"{format_duration(t.total_samples, t.samplerate):>10}"
        )
    if errors:
        lines.extend(["", "-" * 80, "FILES WITH ERRORS", "-" * 80])
        lines.extend(f"{name}: {status}" for name, status in errors)
    return lines


def _effective_rebalance_report_fields(
    session: SessionContext,
    config: dict[str, Any],
) -> tuple[str, str, Any, Any, bool, bool, str]:
    gs = session.gain_staging.get("bimodal_normalize")
    if gs is not None:
        return (
            str(gs.headroom_mode),
            str(gs.rebalance_mode),
            gs.headroom_db,
            gs.outlier_headroom_db,
            bool(gs.outlier_relax_enabled),
            bool(gs.strict_bus_relaxation),
            str(gs.solver_mode),
        )
    return (
        str(config.get("fader_headroom_mode", "auto_balanced")),
        str(config.get("fader_rebalance_mode", "p95")),
        config.get("fader_headroom_db", 8.0),
        config.get("fader_outlier_headroom_db", 2.0),
        bool(config.get("fader_rebalance_outlier_relax", True)),
        bool(config.get("fader_strict_bus_relaxation", False)),
        str(config.get("_rebalance_solver_mode", "v13")),
    )


def _taper_health_json(session: SessionContext) -> dict[str, Any] | None:
    gs = session.gain_staging.get("bimodal_normalize")
    if gs is None or gs.median_fader_db is None:
        return None
    return {
        "unit_count": int(gs.taper_health_unit_count or gs.rebalance_unit_count),
        "median_fader_db": _report_db(gs.median_fader_db),
        "mean_abs_fader_db": _report_db(gs.mean_abs_fader_db),
        "comfort_band_pct": _report_db(gs.comfort_band_pct),
        "comfort_band_low_db": _report_db(gs.comfort_band_low_db),
        "comfort_band_high_db": _report_db(gs.comfort_band_high_db),
        "signed_shift_db": _report_db(gs.fader_rebalance_shift),
        "reduced_allowance_disclosed": bool(gs.reduced_allowance_disclosed),
    }


def _report_signal_flow_verification_lines(session: SessionContext) -> list[str]:
    """Render Phase 3 verification diagnostics (strict groups, Dry Null, stem prints, boundary)."""
    lines: list[str] = []
    for dp_id, dp_state in sorted((session.daw_state or {}).items()):
        sf = dp_state.get("signal_flow") if isinstance(dp_state, dict) else None
        bv = sf.get("balance_validation") if isinstance(sf, dict) else None
        if not isinstance(bv, dict) or str(bv.get("solver_mode") or "") != "v13":
            continue
        b_lines: list[str] = []
        boundary = str(bv.get("verification_boundary") or "plan")
        b_lines.append(f"  Verification Boundary: {boundary}")
        if bv.get("reduced_allowance_disclosed"):
            b_lines.append("  Ride Room Reduced / Reduced Allowance: disclosed (host ceiling < preferred reserve)")
        if bv.get("optional_cuts_split"):
            b_lines.append("  Optional Cuts Split: yes (depth-merged cuts split into mandatory summing classes)")
        c_nodes = bv.get("cancellation_silent_nodes") or []
        if c_nodes:
            b_lines.append(f"  Cancellation-Silent Nodes: {', '.join(str(n) for n in c_nodes)}")
        for sg in bv.get("strict_group_results") or []:
            if not isinstance(sg, dict):
                continue
            tag = "Exact Path Alignment" if sg.get("exact_path_alignment") else "Path Alignment Failed"
            b_lines.append(
                f"  Strict Group {sg.get('group_id')} @ {sg.get('comparison_tap')}: "
                f"{tag} | status={sg.get('status')}"
            )
        for dn in bv.get("dry_null_results") or []:
            if not isinstance(dn, dict):
                continue
            pk = dn.get("residual_peak_db")
            rms = dn.get("residual_rms_db")
            rel = dn.get("relative_energy_db")
            phi = dn.get("compensation_db")
            pk_s = f"{float(pk):+.2f} dBFS" if pk is not None else "exact 0"
            rms_s = f"{float(rms):+.2f} dBFS" if rms is not None else "exact 0"
            rel_s = f"{float(rel):+.2f} dB" if rel is not None else ("exact 0" if dn.get("exact_null") else "unavailable")
            phi_s = f"{float(phi):+.3f} dB" if phi is not None else "n/a"
            b_lines.append(
                f"  Dry Null Measured ({dn.get('group_id')} @ {dn.get('comparison_tap')}): "
                f"status={dn.get('status')} | peak={pk_s} | rms={rms_s} | rel={rel_s} | comp={phi_s}"
            )
        for sp in bv.get("stem_print_results") or []:
            if not isinstance(sp, dict):
                continue
            b_lines.append(
                f"  Stem Print Tap {sp.get('node_name')} ({sp.get('tap_point')}): "
                f"status={sp.get('status')} | passed={bool(sp.get('passed'))}"
            )
        rb = bv.get("export_readback")
        if isinstance(rb, dict):
            b_lines.append(
                f"  Serialized Export Readback ({rb.get('daw_mode')}): "
                f"passed={bool(rb.get('passed'))} | max_err={float(rb.get('max_error_db') or 0.0):.3f} dB | "
                f"checked={int(rb.get('checked_controls') or 0)}"
            )
        if b_lines:
            lines.extend([f"DAW Signal Flow Verification ({dp_id}):", *b_lines, ""])
    return lines


def _safe_post_max_peak_db(raw: Any) -> float:
    if isinstance(raw, bool):
        return -1.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return -1.0
    return round(max(-24.0, min(0.0, val)), 2) if math.isfinite(val) else -1.0


def _effective_post_headroom_report_fields(
    session: SessionContext,
    config: dict[str, Any],
) -> tuple[bool, float]:
    gs = session.gain_staging.get("bimodal_normalize")
    if gs is not None:
        return bool(gs.post_headroom_enabled), _safe_post_max_peak_db(gs.post_max_peak_db)
    return (
        bool(config.get("fader_post_headroom_enabled", True)),
        _safe_post_max_peak_db(config.get("fader_post_max_peak_db", -1.0)),
    )


def _post_headroom_json_summary(session: SessionContext) -> dict[str, Any] | None:
    gs = session.gain_staging.get("bimodal_normalize")
    if gs is None or not (gs.post_headroom_active or gs.post_headroom_clamped):
        return None
    return {
        "active": bool(gs.post_headroom_active),
        "max_peak_db": _safe_post_max_peak_db(gs.post_max_peak_db),
        "extra_shift_db": round(float(gs.post_headroom_extra_shift_db), 2),
        "driver": gs.post_headroom_driver,
        "driver_peak_db": (
            round(float(gs.post_headroom_driver_peak_db), 2)
            if gs.post_headroom_driver_peak_db is not None and math.isfinite(gs.post_headroom_driver_peak_db)
            else None
        ),
        "clamped": bool(gs.post_headroom_clamped),
    }


def _format_post_headroom_text(session: SessionContext, post_hr_en: bool, post_max_pk: float) -> str:
    if not post_hr_en:
        return "off"
    gs = session.gain_staging.get("bimodal_normalize")
    base = f"<= {post_max_pk:+.1f} dBFS"
    if gs is None:
        return base
    if gs.post_headroom_clamped:
        return f"{base} (rail-limited)"
    if gs.post_headroom_active and gs.post_headroom_extra_shift_db <= -0.05:
        drv = f", driven by {gs.post_headroom_driver}" if gs.post_headroom_driver else ""
        return f"{base} ({gs.post_headroom_extra_shift_db:+.1f} dB extra shift{drv})"
    return base


def generate_report(
    session: SessionContext,
    config: dict[str, Any],
    output_path: str,
    warnings: list[str],
    diagnostic_summary_text: str | None = None,
) -> str:
    """Generate a text report with fader positions and diagnostics."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    outcomes = _processing_outcomes(session)
    reb_hm, reb_mode, reb_hr, reb_out_hr, reb_relax, reb_strict_bus, _solver = _effective_rebalance_report_fields(session, config)
    post_hr_en, post_max_pk = _effective_post_headroom_report_fields(session, config)
    post_hr_txt = _format_post_headroom_text(session, post_hr_en, post_max_pk)
    th = _taper_health_json(session)
    th_line = (
        f"Taper Health ({th['unit_count']} units): Med {th['median_fader_db']:+.1f} dB | "
        f"Mean |f| {th['mean_abs_fader_db']:.1f} dB | "
        f"{th['comfort_band_pct']:.0f}% in {th['comfort_band_low_db']:+.1f}..{th['comfort_band_high_db']:+.1f} dB"
        if th is not None and th["median_fader_db"] is not None and th["mean_abs_fader_db"] is not None and th["comfort_band_pct"] is not None
        else None
    )
    lines = [
        "=" * 80, "SessionPrep Report", "=" * 80,
        f"Generated: {timestamp}",
        f"Source Directory: {os.path.abspath(config.get('_source_dir', ''))}",
        f"Output Directory: {os.path.dirname(output_path)}",
        f"Target RMS: {config.get('target_rms', -18.0)} dBFS (unweighted) | "
        f"Peak Ceiling: {config.get('target_peak', -6.0)} dBFS | "
        f"Max Boost: +{config.get('max_gain_db', 24.0)} dB",
        f"Fader Rebalance: {str(reb_mode).upper()} | "
        f"Profile: {reb_hm} | "
        f"Headroom: {reb_hr} dB | "
        f"Post-Fader Headroom: {post_hr_txt} | "
        f"Outlier Headroom: {reb_out_hr} dB | "
        f"Outlier Peak Relax: {'on' if reb_relax else 'off'}"
        + (" | Strict Bus Protection: on" if reb_strict_bus else ""),
        *([th_line] if th_line else []),
        f"Clipping Detection Threshold: {config.get('clip_consecutive', 3)} consecutive flat-topped full-scale samples",
        "",
    ]
    if diagnostic_summary_text:
        lines.extend([diagnostic_summary_text, ""])
    lines.extend(_report_group_lines(session, outcomes))
    lines.extend(_report_fader_lines(session, outcomes))
    lines.extend(_report_tail_lines(session, config))
    lines.extend(_report_signal_flow_verification_lines(session))
    lines.extend(_report_overview_lines(session, outcomes))
    lines.extend([
        "", "=" * 80, "HOW TO USE:",
        "1. Import the files marked written into your DAW",
        *(
            [
                "2. Leave gain and faders at 0.0 dB (Gain Staging: Off)",
                "3. Only selected corrective audio repairs were applied",
            ]
            if session.effective_gain_staging_mode() == GAIN_STAGING_OFF
            else [
                "2. Apply the fader offsets (manually or via automation from the JSON export)",
                "3. These offsets compensate the normalization gain applied to the prepared audio",
            ]
            if session.effective_gain_staging_mode() == GAIN_STAGING_PRESERVE_MIX
            else [
                "2. Leave track faders at 0.0 dB unity (incoming mix balance ignored)",
                "3. Technical Peak-Capped RMS gain is already baked into the prepared audio",
            ]
        ),
        "=" * 80,
    ])
    report_text = "\n".join(lines)
    with atomic_writer(output_path) as f:
        f.write(report_text)
    return report_text


def _json_session_config(
    session: SessionContext,
    config: dict[str, Any],
) -> dict[str, Any]:
    reb_hm, reb_mode, reb_hr, reb_out_hr, reb_relax, reb_strict_bus, reb_solver = _effective_rebalance_report_fields(
        session, config,
    )
    post_hr_en, post_max_pk = _effective_post_headroom_report_fields(session, config)
    return {
        "target_rms": config.get("target_rms", -18.0),
        "target_peak": config.get("target_peak", -6.0),
        "max_gain_db": config.get("max_gain_db", 24.0),
        "force_peak": config.get("force_peak", ""),
        "dbfs_convention": config.get("dbfs_convention", "standard"),
        "stereo_mode": config.get("stereo_mode", "avg"),
        "window_ms": config.get("window", 400),
        "rms_anchor": config.get("rms_anchor", "percentile"),
        "rms_percentile": config.get("rms_percentile", 95.0),
        "tail_hop_ms": config.get("tail_hop_ms", 10),
        "preserve_incoming_balance": bool(session.preserve_incoming_balance),
        "gain_staging_mode": session.effective_gain_staging_mode(),
        "fader_headroom_mode": str(reb_hm),
        "fader_headroom_db": reb_hr,
        "fader_post_headroom_enabled": bool(post_hr_en),
        "fader_post_max_peak_db": post_max_pk,
        "fader_rebalance_mode": str(reb_mode),
        "fader_outlier_headroom_db": reb_out_hr,
        "fader_rebalance_outlier_relax": bool(reb_relax),
        "fader_strict_bus_relaxation": bool(reb_strict_bus),
        "solver_mode": str(reb_solver),
    }


def save_json(
    session: SessionContext,
    config: dict[str, Any],
    output_path: str,
    warnings: list[str],
) -> None:
    """Generate JSON output for automation tools."""
    source_dir = config.get("_source_dir", "")
    outcomes = _processing_outcomes(session)
    taper_health = _taper_health_json(session)
    post_hr_summary = _post_headroom_json_summary(session)
    tracks_data: list[dict[str, Any]] = []
    data: dict[str, Any] = {
        "schema_version": "3.0",
        "session": {
            "timestamp": datetime.now().isoformat(),
            "source_directory": os.path.abspath(source_dir),
            "warnings": warnings,
            "config": _json_session_config(session, config),
            **({"taper_health": taper_health} if taper_health is not None else {}),
            **({"post_headroom": post_hr_summary} if post_hr_summary is not None else {}),
        },
        "tracks": tracks_data,
    }

    sort_index = 0
    for t in session.tracks:
        clip_r = t.detector_results.get("clipping")
        sil_r = t.detector_results.get("silence")
        sc_r = t.detector_results.get("stereo_compat")

        is_clipped = bool(clip_r.data.get("is_clipped")) if clip_r else False
        is_silent = bool(sil_r.data.get("is_silent")) if sil_r else False
        mono_loss_db = sc_r.data.get("mono_loss_db") if sc_r else None
        mono_warn = bool(sc_r.data.get("mono_warn")) if sc_r else False

        tracks_data.append({
            "sort_index": sort_index,
            "filename": t.filename,
            "diagnostics": {
                "samplerate": int(t.samplerate),
                "bitdepth": t.bitdepth,
                "duration_sec": float(t.duration_sec),
                "samples": int(t.total_samples),
                "is_clipped": bool(is_clipped),
                "is_silent": bool(is_silent),
                "mono_loss_db": (float(mono_loss_db) if mono_loss_db is not None
                                 and math.isfinite(mono_loss_db) else None),
                "mono_fully_cancelled": bool(mono_loss_db == math.inf),
                "mono_loss_warn": bool(mono_warn),
            },
            "processing": outcomes[t.filename],
        })
        sort_index += 1

    signal_flows = {
        dp_id: _sanitize_json_value(dp_state["signal_flow"])
        for dp_id, dp_state in (session.daw_state or {}).items()
        if isinstance(dp_state, dict) and isinstance(dp_state.get("signal_flow"), dict)
    }
    if signal_flows:
        data["daw_signal_flow"] = signal_flows
    phase3_cfg = {
        "strict_phase_groups": list(getattr(session, "strict_phase_groups", None) or ()),
        "dry_null_config": dict(getattr(session, "dry_null_config", None) or {}),
        "stem_print_taps": list(getattr(session, "stem_print_taps", None) or ()),
    }
    if any(phase3_cfg.values()):
        data["phase3_verification_config"] = _sanitize_json_value(phase3_cfg)

    with atomic_writer(output_path) as f:
        json.dump(data, f, indent=4, ensure_ascii=False, allow_nan=False)


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for RFC 8259 JSON compliance."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def build_warnings(
    session: SessionContext,
    config: dict[str, Any],
) -> list[str]:
    """Build the warnings list from detector results (for JSON/report compat)."""
    warnings = list(session.warnings)

    ok_tracks = [t for t in session.tracks if t.status == "OK"]

    # SR mismatch warnings
    sr_counter = Counter(t.samplerate for t in ok_tracks)
    if len(sr_counter) > 1:
        most_common_sr = sr_counter.most_common(1)[0][0]
        warnings.append(f"Samplerate mismatch detected! Most common: {most_common_sr} Hz")
        for t in ok_tracks:
            if t.samplerate != most_common_sr:
                warnings.append(f"  - {t.filename} is {t.samplerate} Hz")

    # BD mismatch warnings
    bd_counter = Counter(t.bitdepth for t in ok_tracks)
    if len(bd_counter) > 1:
        most_common_bd = bd_counter.most_common(1)[0][0]
        warnings.append(f"Bit-depth mismatch detected! Most common: {most_common_bd}")
        for t in ok_tracks:
            if t.bitdepth != most_common_bd:
                warnings.append(f"  - {t.filename} is {t.bitdepth}")

    # Clipping warnings
    clipped = [t for t in ok_tracks
               if (t.detector_results.get("clipping") or
                   type('', (), {"data": {}})()).data.get("is_clipped")]
    if clipped:
        clip_consec = config.get("clip_consecutive", 3)
        warnings.append(f"Digital Clipping detected in source ({clip_consec} or more consecutive flat-topped full-scale samples):")
        for t in clipped:
            warnings.append(f"  - {t.filename}")

    # DC offset warnings
    dc_warn_tracks = [t for t in ok_tracks
                      if (t.detector_results.get("dc_offset") or
                          type('', (), {"data": {}})()).data.get("dc_warn")]
    if dc_warn_tracks:
        dc_thresh = config.get("dc_offset_warn_db", -40.0)
        warnings.append(f"DC offset detected (>{dc_thresh} dBFS):")
        for t in dc_warn_tracks:
            dc_r = t.detector_results.get("dc_offset")
            dc_db = dc_r.data.get("dc_db", float('-inf')) if dc_r else float('-inf')
            if np.isfinite(dc_db):
                warnings.append(f"  - {t.filename} is {dc_db:.1f} dBFS")
            else:
                warnings.append(f"  - {t.filename}")

    # Silent file warnings
    silent = [t for t in ok_tracks
              if (t.detector_results.get("silence") or
                  type('', (), {"data": {}})()).data.get("is_silent")]
    if silent:
        warnings.append("Silent files detected:")
        for t in silent:
            warnings.append(f"  - {t.filename}")

    return warnings
